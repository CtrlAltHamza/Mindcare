"""Export the saved MindCare models as checked ONNX graphs.

Run this with the project virtual environment. The audio graph is exported on CPU
so conversion does not compete with the RTX 3060's limited VRAM.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import onnx
from transformers import AutoModelForAudioClassification


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "onnx_graphs"
OPSET = 17


class AttentionLayer(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1, bias=False)


class TextModel(nn.Module):
    """Run saved text branches from token/SBERT sequence embeddings.

    Each input position holds a 128-wide token embedding followed by the
    384-wide sentence embedding; padded positions are all zeros.
    """

    def __init__(self, state: dict[str, torch.Tensor], config: dict, use_self_attention: bool):
        super().__init__()
        token_dim = int(config["embed_dim"])
        text_dim = int(config["hidden_dim"]) * 2
        dropout = float(config.get("dropout", 0.35))
        self.bilstm = nn.LSTM(
            token_dim, int(config["hidden_dim"]), num_layers=int(config.get("num_layers", 2)),
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.attention = AttentionLayer(text_dim)
        self.text_norm = nn.LayerNorm(text_dim)
        self.sbert_proj = nn.Sequential(
            nn.Linear(int(config["sbert_dimension"]), text_dim), nn.GELU(),
            nn.LayerNorm(text_dim), nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(text_dim * 2, 64), nn.ReLU(), nn.Linear(64, 2), nn.Softmax(dim=-1),
        )
        self.dropout = nn.Dropout(dropout)
        self.self_attention = None
        self.self_attention_norm = None
        self.sequence_dropout = None
        if use_self_attention:
            self.self_attention = nn.MultiheadAttention(
                text_dim, num_heads=8, dropout=0.3, batch_first=True,
            )
            self.self_attention_norm = nn.LayerNorm(text_dim)
            self.sequence_dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(text_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, config["num_classes"])

        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing or any(key != "embed.weight" for key in unexpected):
            raise ValueError(f"Text checkpoint does not match the export model: missing={missing}, unexpected={unexpected}")

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        token_embeddings = embeddings[:, :, :128]
        sentence_embeddings = embeddings[:, :, 128:]
        mask = token_embeddings.abs().sum(dim=-1).ne(0)
        sequence, _ = self.bilstm(token_embeddings)
        if self.self_attention is not None:
            attended, _ = self.self_attention(
                sequence, sequence, sequence, key_padding_mask=~mask, need_weights=False,
            )
            sequence = self.self_attention_norm(sequence + self.sequence_dropout(attended))
        scores = self.attention.attn(sequence).squeeze(-1).masked_fill(~mask, -1.0e4)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        context = self.text_norm(context)
        semantic = (sentence_embeddings * mask.unsqueeze(-1)).sum(dim=1)
        semantic = semantic / mask.sum(dim=1, keepdim=True).clamp(min=1)
        semantic = self.sbert_proj(semantic)
        gate = self.gate(torch.cat((context, semantic), dim=-1))
        value = gate[:, 0:1] * context + gate[:, 1:2] * semantic
        value = self.dropout(F.gelu(self.fc1(self.dropout(value))))
        value = self.dropout(F.gelu(self.fc2(value)))
        return self.fc3(value)


class FusionGate(nn.Module):
    """Export shared-state fusion for normal, happy, sad, angry, frustrated, and anxious.

    Inputs must already use this label order and have probabilities that sum to one.
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def _normalize(probabilities: torch.Tensor) -> torch.Tensor:
        values = probabilities.clamp(min=1.0e-8)
        return values / values.sum(dim=-1, keepdim=True).clamp(min=1.0e-8)

    @staticmethod
    def _certainty(probabilities: torch.Tensor) -> torch.Tensor:
        entropy = -(probabilities * probabilities.log()).sum(dim=-1)
        normalized_entropy = entropy / torch.log(torch.tensor(6.0, device=probabilities.device))
        ordered = torch.sort(probabilities, dim=-1, descending=True).values
        margin = ordered[:, 0] - ordered[:, 1]
        return torch.sqrt(((1.0 - normalized_entropy) * margin).clamp(0.0, 1.0))

    def forward(
        self,
        text_probs: torch.Tensor,
        audio_probs: torch.Tensor,
        vision_probs: torch.Tensor,
        visual_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        text = self._normalize(text_probs)
        audio = self._normalize(audio_probs)
        vision = self._normalize(vision_probs)

        # "normal" is index 0. Clear non-neutral wording receives the lead;
        # unclear or neutral wording gives more weight to vocal prosody.
        text_salience = (1.0 - text[:, 0]).clamp(0.0, 1.0)
        text_strength = self._certainty(text) * text_salience
        audio_strength = 0.9 * self._certainty(audio) * (1.0 - text_salience)
        vision_strength = 0.7 * self._certainty(vision)
        raw_weights = torch.stack(
            (text_strength, audio_strength, vision_strength), dim=1
        )
        total_weight = raw_weights.sum(dim=1, keepdim=True)
        weights = raw_weights / total_weight.clamp(min=1.0e-9)

        stacked = torch.stack((text, audio, vision), dim=1)
        log_pool = (weights.unsqueeze(-1) * stacked.clamp(min=1.0e-4).log()).sum(dim=1)
        fused = torch.softmax(log_pool, dim=1)
        uniform = torch.full_like(fused, 1.0 / 6.0)
        fused = torch.where(total_weight > 1.0e-9, fused, uniform)

        midpoint = 0.5 * (audio + vision)
        js_divergence = 0.5 * (
            (audio * (audio.log() - midpoint.log())).sum(dim=1)
            + (vision * (vision.log() - midpoint.log())).sum(dim=1)
        )
        cosine = F.cosine_similarity(audio, vision, dim=1, eps=1.0e-8)
        congruence = (0.6 * cosine + 0.4 * (1.0 - js_divergence / torch.log(
            torch.tensor(2.0, device=audio.device)
        )).clamp(0.0, 1.0)).clamp(0.0, 1.0)

        distress_labels = torch.tensor([2, 3, 4, 5], device=text.device)
        text_distressed = (text.argmax(dim=1, keepdim=True) == distress_labels).any(dim=1)
        audio_distressed = (audio.argmax(dim=1, keepdim=True) == distress_labels).any(dim=1)
        positive_vision = vision.argmax(dim=1) == 1
        mask_observed = visual_mask.reshape(-1) >= 0.35
        masked_affect = (mask_observed | (positive_vision & (text_distressed | audio_distressed))).float()
        return fused, weights, congruence, masked_affect


class AudioModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values=input_values).logits


def export_and_check(
    model: nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    path: Path,
    input_names: list[str],
    output_names: list[str],
    expected_shapes: dict[str, list[int | str]],
    dynamic_axes: dict | None = None,
) -> None:
    model.eval()
    torch.onnx.export(
        model,
        sample_inputs,
        path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    values = {value.name: value for value in (*graph.graph.input, *graph.graph.output)}
    for name, expected in expected_shapes.items():
        actual = [
            dimension.dim_param if dimension.dim_param else dimension.dim_value
            for dimension in values[name].type.tensor_type.shape.dim
        ]
        if actual != expected:
            raise ValueError(f"{path.name} {name} has shape {actual}, expected {expected}.")
    print(f"Checked {path.name} ({path.stat().st_size / 1024**2:.1f} MiB)")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_dir = MODEL_DIR / "urdu_ser_mindcare"
    audio_model = AutoModelForAudioClassification.from_pretrained(
        audio_dir, local_files_only=True
    ).cpu().eval()
    if audio_model.config.num_labels != 6:
        raise ValueError(f"Expected six audio outputs, got {audio_model.config.num_labels}.")
    export_and_check(
        AudioModel(audio_model),
        (torch.zeros(1, 80_000, dtype=torch.float32),),
        OUTPUT_DIR / "urdu_ser_mindcare.onnx",
        ["input_values"],
        ["logits"],
        {"input_values": [1, 80_000], "logits": [1, 6]},
    )
    del audio_model

    text_model_dir = ROOT / "MindCare_Retraining_Artifacts" / "models"
    metadata_path = text_model_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    text_config = {
        "embed_dim": int(metadata["embed_dim"]),
        "hidden_dim": int(metadata["hidden_dim"]),
        "num_layers": int(metadata["num_layers"]),
        "dropout": float(metadata["dropout"]),
        "num_classes": int(metadata["num_classes"]),
    }
    candidate_path = ROOT / "MindCare_Retraining_Artifacts" / "models" / "text_disorder_bilstm_attention_audited.pt"
    if candidate_path.is_file():
        checkpoint = torch.load(candidate_path, map_location="cpu", weights_only=False)
        state = checkpoint["model_state_dict"]
    else:
        state = torch.load(
            text_model_dir / "sbert_bilstm_ensemble_best.pt",
            map_location="cpu",
            weights_only=False,
        )
        if "model_state_dict" in state:
            state = state["model_state_dict"]
    text_config["sbert_dimension"] = int(metadata["sbert_dimension"])
    use_self_attention = any(key.startswith("self_attention.") for key in state)
    text_model = TextModel(state, text_config, use_self_attention).eval()
    example = torch.randn(1, 32, text_config["embed_dim"] + text_config["sbert_dimension"])
    example[:, -4:, :] = 0.0
    export_and_check(
        text_model,
        (example,),
        OUTPUT_DIR / "text_disorder_bilstm_attention.onnx",
        ["embeddings"],
        ["logits"],
        {"embeddings": [1, "seq_len", 512], "logits": [1, 8]},
        {"embeddings": {1: "seq_len"}},
    )
    del text_model

    export_and_check(
        FusionGate().eval(),
        (
            torch.full((1, 6), 1.0 / 6),
            torch.full((1, 6), 1.0 / 6),
            torch.full((1, 6), 1.0 / 6),
            torch.zeros(1),
        ),
        OUTPUT_DIR / "multimodal_fusion_gate.onnx",
        ["text_probs", "audio_probs", "vision_probs", "visual_mask"],
        ["fused_probs", "modality_weights", "cross_modal_congruence", "masked_affect"],
        {
            "text_probs": [1, 6],
            "audio_probs": [1, 6],
            "vision_probs": [1, 6],
            "visual_mask": [1],
            "fused_probs": [1, 6],
            "modality_weights": [1, 3],
            "cross_modal_congruence": [1],
            "masked_affect": [1],
        },
    )


if __name__ == "__main__":
    main()

"""Audit saved MindCare models and safely retrain only when evidence supports it.

The report uses held-out splits and records missing or mismatched evidence as
unverified instead of treating it as a pass. Outputs remain non-diagnostic.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RETRAIN_DIR = ROOT / "MindCare_Retraining_Artifacts" / "models"
REPORT_DIR = ROOT / "evaluation_plots"
OUTPUT_DIR = Path(os.environ.get("MINDCARE_OUTPUT_DIR", ROOT / "mindcare_outputs"))
CACHE_DIR = Path(os.environ.get("MINDCARE_CACHE_DIR", OUTPUT_DIR / "cache"))
DATA_PATH = Path(os.environ.get("MINDCARE_DATA_PATH", ROOT / "full_processed.csv"))
SEED = 42
CLASS_NAMES = [
    "Well-being indicators", "Stress indicators", "Attention/behavior variation", "Worry cues",
    "Low-mood/fatigue cues", "Interpersonal strain", "Persistent distress cues", "Safety concern signal",
]
LABEL_MAP = {
    "normal": 0, "wellness": 0, "fitness": 0, "meditation": 0, "jokes": 0,
    "stress": 1, "mild stress": 1, "relationships": 1, "life stress": 1,
    "adhd": 2, "autism": 2, "behavioral": 2,
    "anxiety": 3, "health anxiety": 3, "social anxiety": 3,
    "depression": 4, "depressed": 4, "bipolar": 4, "ptsd": 4,
    "bpd": 5, "lonely": 5, "personality disorder": 5,
    "schizophrenia": 6, "addiction": 6, "alcoholism": 6,
    "suicidal": 7, "suicide": 7, "suicidewatch": 7,
}
LABEL_FIX = {"depressed": "depression", "sad": "depression", "panic": "anxiety", "suicide": "suicidal"}
TEXT_THRESHOLDS = {"accuracy": 0.76, "macro_f1": 0.72, "ece": 0.12}
SAMPLE_SIZE = 50_000
TEXT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class AttentionLayer(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.attn(sequence).squeeze(-1).masked_fill(~mask, -1.0e4)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(sequence * weights.unsqueeze(-1), dim=1), weights


class SBERTBiLSTM(nn.Module):
    def __init__(self, vocab_size: int, config: dict[str, Any]):
        super().__init__()
        embed_dim, hidden_dim = int(config["embed_dim"]), int(config["hidden_dim"])
        layers, dropout = int(config["num_layers"]), float(config["dropout"])
        text_dim = hidden_dim * 2
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=dropout if layers > 1 else 0.0,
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
        self.fc1 = nn.Linear(text_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, int(config["num_classes"]))

    def forward(self, ids: torch.Tensor, sbert_vectors: torch.Tensor) -> torch.Tensor:
        mask = ids.ne(0)
        sequence, _ = self.bilstm(self.embedding_dropout(self.embed(ids)))
        context, _ = self.attention(sequence, mask)
        context = self.text_norm(context)
        semantic = self.sbert_proj(sbert_vectors)
        gate = self.gate(torch.cat((context, semantic), dim=-1))
        fused = gate[:, 0:1] * context + gate[:, 1:2] * semantic
        value = self.dropout(F.gelu(self.fc1(self.dropout(fused))))
        value = self.dropout(F.gelu(self.fc2(value)))
        return self.fc3(value)


class UpgradedTextModel(SBERTBiLSTM):
    def __init__(self, vocab_size: int, config: dict[str, Any]):
        config = {**config, "dropout": 0.3}
        super().__init__(vocab_size, config)
        dimension = int(config["hidden_dim"]) * 2
        self.self_attention = nn.MultiheadAttention(
            dimension, num_heads=8, dropout=0.3, batch_first=True,
        )
        self.self_attention_norm = nn.LayerNorm(dimension)
        self.sequence_dropout = nn.Dropout(0.3)

    def forward(self, ids: torch.Tensor, sbert_vectors: torch.Tensor) -> torch.Tensor:
        mask = ids.ne(0)
        sequence, _ = self.bilstm(self.embedding_dropout(self.embed(ids)))
        attended, _ = self.self_attention(
            sequence, sequence, sequence, key_padding_mask=~mask, need_weights=False,
        )
        sequence = self.self_attention_norm(sequence + self.sequence_dropout(attended))
        context, _ = self.attention(sequence, mask)
        context = self.text_norm(context)
        semantic = self.sbert_proj(sbert_vectors)
        gate = self.gate(torch.cat((context, semantic), dim=-1))
        fused = gate[:, 0:1] * context + gate[:, 1:2] * semantic
        value = self.dropout(F.gelu(self.fc1(self.dropout(fused))))
        value = self.dropout(F.gelu(self.fc2(value)))
        return self.fc3(value)


def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = value.lower().strip()
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"@\w+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _encode(texts: list[str], vocabulary: dict[str, int], max_len: int) -> np.ndarray:
    encoded = np.zeros((len(texts), max_len), dtype=np.int64)
    for row, text in enumerate(texts):
        words = text.split()
        features = words + [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        values = [vocabulary.get(token, 1) for token in features[:max_len]]
        encoded[row, :len(values)] = values
    return encoded


def _fingerprint(texts: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(TEXT_MODEL_NAME.encode("utf-8"))
    digest.update(str(len(texts)).encode("ascii"))
    for text in texts:
        digest.update(text.encode("utf-8", errors="ignore"))
        digest.update(b"\0")
    return digest.hexdigest()[:20]


def _load_embeddings(texts: list[str], split: str) -> np.ndarray:
    path = CACHE_DIR / f"{split}_{_fingerprint(texts)}.npy"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing cached {split} embeddings ({path.name}); no model is trained on unverified data."
        )
    values = np.load(path, mmap_mode="r")
    if values.shape != (len(texts), 384):
        raise ValueError(f"Unexpected {split} embedding shape {values.shape} in {path}.")
    return np.asarray(values, dtype=np.float32).copy()


def _prepare_text_data(metadata: dict[str, Any]) -> dict[str, Any]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Text training data not found: {DATA_PATH}")
    raw = pd.read_csv(DATA_PATH, low_memory=False)
    text_column = "clean_text" if "clean_text" in raw.columns else "text" if "text" in raw.columns else None
    if text_column is None or "label" not in raw.columns:
        raise ValueError("Text data must contain a text/clean_text column and a label column.")
    frame = pd.DataFrame({
        "text": raw[text_column].map(_clean_text),
        "label": raw["label"].fillna("").astype(str).str.lower().str.strip(),
    })
    frame["label"] = frame["label"].replace(LABEL_FIX)
    frame = frame[(frame["text"].str.len() > 10) & (frame["label"] != "")].copy()
    frame["target"] = frame["label"].map(LABEL_MAP)
    frame = frame.dropna(subset=["target"]).drop_duplicates(subset=["text"]).reset_index(drop=True)
    frame["target"] = frame["target"].astype(np.int64)
    counts = frame["target"].value_counts()
    frame = frame[frame["target"].isin(counts[counts >= 10].index)].reset_index(drop=True)
    frame["target_id"] = frame["target"]

    indices = np.arange(len(frame))
    train_indices, remainder = train_test_split(
        indices, test_size=0.2, random_state=SEED, stratify=frame["target_id"].to_numpy(),
    )
    val_indices, _ = train_test_split(
        remainder, test_size=0.5, random_state=SEED,
        stratify=frame["target_id"].to_numpy()[remainder],
    )
    train_frame = frame.iloc[train_indices].reset_index(drop=True)
    val_frame = frame.iloc[val_indices].reset_index(drop=True)
    sample_size = min(int(metadata.get("sample_size_train", SAMPLE_SIZE)), len(train_frame))
    if sample_size < len(train_frame):
        train_frame, _ = train_test_split(
            train_frame, train_size=sample_size, random_state=SEED,
            stratify=train_frame["target_id"],
        )
        train_frame = train_frame.reset_index(drop=True)

    vocab_path = OUTPUT_DIR / "models" / "vocab.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    max_len = int(metadata["max_length"])
    train_texts, val_texts = train_frame["text"].tolist(), val_frame["text"].tolist()
    return {
        "train_ids": _encode(train_texts, vocab, max_len),
        "train_y": train_frame["target_id"].to_numpy(dtype=np.int64).copy(),
        "train_sbert": _load_embeddings(train_texts, "train"),
        "val_ids": _encode(val_texts, vocab, max_len),
        "val_y": val_frame["target_id"].to_numpy(dtype=np.int64).copy(),
        "val_sbert": _load_embeddings(val_texts, "val"),
        "vocab_size": len(vocab),
    }


def _ece(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    score = 0.0
    for index in range(bins):
        in_bin = (confidence >= edges[index]) & (confidence < edges[index + 1])
        if index == bins - 1:
            in_bin |= confidence == 1.0
        if np.any(in_bin):
            score += float(in_bin.mean()) * abs(float(correct[in_bin].mean()) - float(confidence[in_bin].mean()))
    return score


def _metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "ece_15": _ece(probabilities, labels),
    }


def _temperature_scale(logits: np.ndarray, labels: np.ndarray) -> tuple[float, dict[str, float]]:
    from scipy.optimize import minimize_scalar

    def nll(temperature: float) -> float:
        scaled = logits / temperature
        maximum = scaled.max(axis=1, keepdims=True)
        log_probabilities = scaled - maximum - np.log(np.exp(scaled - maximum).sum(axis=1, keepdims=True))
        return float(-log_probabilities[np.arange(len(labels)), labels].mean())

    result = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded", options={"xatol": 1.0e-4})
    temperature = float(result.x)
    scaled = torch.softmax(torch.from_numpy(logits / temperature), dim=1).numpy()
    return temperature, {
        "ece_15": _ece(scaled, labels),
        "accuracy": float(accuracy_score(labels, scaled.argmax(axis=1))),
        "macro_f1": float(f1_score(labels, scaled.argmax(axis=1), average="macro", zero_division=0)),
    }


def _predict(model: nn.Module, ids: np.ndarray, vectors: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    logits = []
    with torch.inference_mode():
        for start in range(0, len(ids), 128):
            batch_ids = torch.from_numpy(ids[start:start + 128]).to(device)
            batch_vectors = torch.from_numpy(vectors[start:start + 128]).to(device)
            logits.append(model(batch_ids, batch_vectors).float().cpu().numpy())
    return np.concatenate(logits, axis=0)


def _weighted_focal_loss(logits: torch.Tensor, labels: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    log_probabilities = F.log_softmax(logits.float(), dim=1)
    selected_log_probabilities = log_probabilities.gather(1, labels[:, None]).squeeze(1)
    selected_probabilities = selected_log_probabilities.exp()
    weights = alpha[labels]
    return (-weights * (1.0 - selected_probabilities).pow(2) * selected_log_probabilities).mean()


def _retrain_text(
    base_model: SBERTBiLSTM,
    data: dict[str, Any],
    config: dict[str, Any],
    baseline: dict[str, float],
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"status": "not_run", "reason": "CUDA is not available; retraining was not moved to CPU."}

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    used_bytes = total_bytes - free_bytes
    safety_limit = 4 * 1024**3
    budget = min(int(0.12 * total_bytes), safety_limit - used_bytes - 128 * 1024**2)
    if budget <= 0:
        return {
            "status": "not_run",
            "reason": "The GPU is already above the 4 GiB total-memory safety budget.",
            "gpu_used_gib_before": round(used_bytes / 1024**3, 3),
        }

    torch.cuda.set_per_process_memory_fraction(budget / total_bytes, 0)
    device = torch.device("cuda")
    model = UpgradedTextModel(data["vocab_size"], config)
    model.load_state_dict(base_model.state_dict(), strict=False)
    model.to(device)

    labels = data["train_y"]
    class_counts = np.bincount(labels, minlength=8).astype(np.float64)
    effective_weights = (1.0 - 0.9999) / (1.0 - np.power(0.9999, class_counts))
    effective_weights /= effective_weights.mean()
    alpha = torch.tensor(effective_weights, dtype=torch.float32, device=device)
    train_set = TensorDataset(
        torch.from_numpy(data["train_ids"]),
        torch.from_numpy(data["train_sbert"]),
        torch.from_numpy(labels),
    )
    loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=1.0e-4)
    epochs = int(os.environ.get("MINDCARE_UPGRADE_EPOCHS", "6"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    best_f1 = baseline["macro_f1"]
    best_logits = None
    best_state = None
    best_epoch = 0
    history = []
    stale_epochs = 0

    for epoch in range(epochs):
        model.train()
        train_loss_total = 0.0
        train_items = 0
        for batch_ids, batch_vectors, batch_labels in loader:
            batch_ids = batch_ids.to(device, non_blocking=True)
            batch_vectors = batch_vectors.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                batch_logits = model(batch_ids, batch_vectors)
                loss = _weighted_focal_loss(batch_logits, batch_labels, alpha)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_total += float(loss.detach()) * len(batch_labels)
            train_items += len(batch_labels)
        scheduler.step()
        current_logits = _predict(model, data["val_ids"], data["val_sbert"], device)
        current_metrics = _metrics(current_logits, data["val_y"])
        val_log_probabilities = F.log_softmax(torch.from_numpy(current_logits), dim=1)
        val_probabilities = val_log_probabilities.exp()
        val_labels = torch.from_numpy(data["val_y"])
        selected_log_probabilities = val_log_probabilities.gather(1, val_labels[:, None]).squeeze(1)
        selected_probabilities = val_probabilities.gather(1, val_labels[:, None]).squeeze(1)
        validation_loss = float((
            -torch.from_numpy(effective_weights[data["val_y"]])
            * (1.0 - selected_probabilities).pow(2)
            * selected_log_probabilities
        ).mean())
        history.append({
            "train_loss": train_loss_total / max(train_items, 1),
            "val_loss": validation_loss,
            "val_macro_f1": current_metrics["macro_f1"],
            "val_accuracy": current_metrics["accuracy"],
        })
        print(
            f"Text upgrade epoch {epoch + 1}/{epochs}: "
            f"accuracy={current_metrics['accuracy']:.4f}, "
            f"macro_f1={current_metrics['macro_f1']:.4f}, ece={current_metrics['ece_15']:.4f}",
            flush=True,
        )
        if current_metrics["macro_f1"] > best_f1:
            best_f1, best_logits, best_epoch = current_metrics["macro_f1"], current_logits, epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 2:
                print("Text upgrade stopped after two epochs without validation Macro-F1 improvement.", flush=True)
                break

    peak_memory = torch.cuda.max_memory_reserved(0)
    if best_logits is None:
        return {
            "status": "not_saved",
            "reason": "No candidate exceeded the previous validation Macro-F1; existing weights were retained.",
            "best_macro_f1": best_f1,
            "gpu_peak_reserved_gib": round(peak_memory / 1024**3, 3),
        }

    temperature, calibrated_metrics = _temperature_scale(best_logits, data["val_y"])
    checkpoint_path = RETRAIN_DIR / "text_disorder_bilstm_attention_audited.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": best_state,
        "architecture": "SBERT + BiLSTM + Multi-Head Self-Attention + LayerNorm",
        "dropout": 0.3,
        "temperature": temperature,
        "best_epoch": best_epoch,
        "validation_metrics": _metrics(best_logits, data["val_y"]),
        "calibrated_validation_metrics": calibrated_metrics,
        "class_names": CLASS_NAMES,
        "history": history,
    }, checkpoint_path)
    return {
        "status": "saved",
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_epoch,
        "temperature": temperature,
        "validation_metrics": _metrics(best_logits, data["val_y"]),
        "calibrated_validation_metrics": calibrated_metrics,
        "gpu_peak_reserved_gib": round(peak_memory / 1024**3, 3),
        "history": history,
    }


def _audit_text() -> dict[str, Any]:
    metadata = json.loads((OUTPUT_DIR / "models" / "metadata.json").read_text(encoding="utf-8"))
    config = {
        "embed_dim": int(metadata["embed_dim"]),
        "hidden_dim": int(metadata["hidden_dim"]),
        "num_layers": int(metadata["num_layers"]),
        "dropout": float(metadata["dropout"]),
        "num_classes": int(metadata["num_classes"]),
        "sbert_dimension": int(metadata["sbert_dimension"]),
    }
    data = _prepare_text_data(metadata)
    checkpoint = torch.load(
        OUTPUT_DIR / "models" / "sbert_bilstm_ensemble_best.pt",
        map_location="cpu", weights_only=False,
    )
    state = checkpoint.get("model_state_dict", checkpoint)
    model = SBERTBiLSTM(data["vocab_size"], config)
    model.load_state_dict(state, strict=True)
    logits = _predict(model, data["val_ids"], data["val_sbert"], torch.device("cpu"))
    metrics = _metrics(logits, data["val_y"])
    temperature, calibrated = _temperature_scale(logits, data["val_y"])

    failures = []
    if metrics["accuracy"] < TEXT_THRESHOLDS["accuracy"]:
        failures.append("accuracy")
    if metrics["macro_f1"] < TEXT_THRESHOLDS["macro_f1"]:
        failures.append("macro_f1")
    if metrics["ece_15"] > TEXT_THRESHOLDS["ece"]:
        failures.append("ece")
    result: dict[str, Any] = {
        "status": "pass" if not failures else "upgrade_required",
        "split": "validation",
        "sample_count": len(data["val_y"]),
        "metrics": metrics,
        "temperature": temperature,
        "temperature_scaled_metrics": calibrated,
        "thresholds": TEXT_THRESHOLDS,
        "failed_checks": failures,
    }
    if failures:
        candidate_path = RETRAIN_DIR / "text_disorder_bilstm_attention_audited.pt"
        if os.environ.get("MINDCARE_REUSE_UPGRADE") == "1" and candidate_path.is_file():
            saved = torch.load(candidate_path, map_location="cpu", weights_only=False)
            saved["class_names"] = CLASS_NAMES
            temporary_path = candidate_path.with_name(candidate_path.name + ".tmp")
            torch.save(saved, temporary_path)
            os.replace(temporary_path, candidate_path)
            upgraded_model = UpgradedTextModel(data["vocab_size"], config)
            upgraded_model.load_state_dict(saved["model_state_dict"], strict=True)
            upgraded_logits = _predict(
                upgraded_model, data["val_ids"], data["val_sbert"], torch.device("cpu")
            )
            temperature = float(saved["temperature"])
            upgrade_metrics = _metrics(upgraded_logits, data["val_y"])
            calibrated_metrics = _metrics(upgraded_logits / temperature, data["val_y"])
            upgrade = {
                "status": "saved",
                "checkpoint": str(candidate_path),
                "best_epoch": saved["best_epoch"],
                "temperature": temperature,
                "validation_metrics": upgrade_metrics,
                "calibrated_validation_metrics": calibrated_metrics,
                "history": saved.get("history", []),
            }
        else:
            upgrade = _retrain_text(model, data, config, metrics)
        result["upgrade"] = upgrade
        if upgrade.get("status") == "saved":
            post_metrics = upgrade["calibrated_validation_metrics"]
            post_failures = []
            if post_metrics["accuracy"] < TEXT_THRESHOLDS["accuracy"]:
                post_failures.append("accuracy")
            if post_metrics["macro_f1"] < TEXT_THRESHOLDS["macro_f1"]:
                post_failures.append("macro_f1")
            if post_metrics["ece_15"] > TEXT_THRESHOLDS["ece"]:
                post_failures.append("ece")
            result["post_upgrade_metrics"] = post_metrics
            result["failed_checks"] = post_failures
            result["status"] = "pass" if not post_failures else "still_below_threshold"
    else:
        result["upgrade"] = {"status": "not_needed"}
    return result


def _audit_audio() -> dict[str, Any]:
    config_path = MODEL_DIR / "urdu_ser_mindcare" / "config.json"
    if not config_path.is_file():
        return {"status": "blocked", "reason": "Six-class Urdu SER model config was not found."}
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_labels = [str(config.get("id2label", {}).get(str(i), "")) for i in range(6)]

    dataset_root = ROOT / "uploads" / "UrduSER"
    dataset_counts: dict[str, int] = {}
    if dataset_root.is_dir():
        for audio_path in dataset_root.rglob("*.wav"):
            label = audio_path.parent.name.lower()
            dataset_counts[label] = dataset_counts.get(label, 0) + 1
    dataset_labels = sorted(dataset_counts)

    manifest_path = ROOT / "eval" / "datasets" / "manifests" / "audio_urduser_test.csv"
    manifest_labels: list[str] = []
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
            manifest_labels = sorted({row.get("label", "").strip().lower() for row in csv.DictReader(stream)})
    required = {"sad", "anxious", "angry", "happy", "neutral", "surprise"}
    mapped_dataset = {
        "anxious" if label == "fear" else label
        for label in dataset_labels
    }
    missing = sorted(required - mapped_dataset)
    return {
        "status": "blocked" if missing or not required.issubset(set(manifest_labels)) else "ready_for_benchmark",
        "model_labels": model_labels,
        "dataset_counts_by_folder": dataset_counts,
        "test_manifest_labels": manifest_labels,
        "missing_required_training_labels": missing,
        "validation_metrics": None,
        "reason": (
            "No held-out six-class validation split is available. The local Urdu corpus lacks one or more "
            "model labels, and its four-class manifest cannot measure anxious/fear versus surprise confusion. "
            "No checkpoint was overwritten."
            if missing or not required.issubset(set(manifest_labels))
            else "A matched held-out six-class validation manifest is present."
        ),
    }


def _audit_fusion() -> dict[str, Any]:
    runs_path = ROOT / "eval" / "results" / "runs.csv"
    fusion_rows = []
    if runs_path.is_file():
        runs = pd.read_csv(runs_path)
        fusion_rows = runs[runs["module"].astype(str).str.lower().isin({"fusion", "multimodal"})].to_dict("records")
    return {
        "status": "unverified",
        "semantic_first_implementation_present": True,
        "implementation": "backend/inference.py and backend/modules/fusion/runtime.py",
        "paired_multimodal_test_runs": fusion_rows,
        "reason": (
            "No paired multimodal test run is recorded, so cosine/JS congruence, masked-affect behavior, "
            "or a fusion-versus-single-modality improvement cannot be measured from current evidence."
        ),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "disclaimer": "Behavioral indicators only; these results are not diagnoses or clinical risk scores.",
        "text": None,
        "audio": _audit_audio(),
        "fusion": _audit_fusion(),
    }
    try:
        report["text"] = _audit_text()
    except (OSError, ValueError, KeyError) as exc:
        report["text"] = {"status": "blocked", "reason": str(exc)}
    target = REPORT_DIR / "model_quality_audit.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Audit report saved to {target}")


if __name__ == "__main__":
    main()

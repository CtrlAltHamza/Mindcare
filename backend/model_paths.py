import os
from pathlib import Path
from typing import Iterable, Optional


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def is_nonempty_file(path: str | Path) -> bool:
    candidate = Path(path)
    try:
        return candidate.is_file() and candidate.stat().st_size > 0
    except OSError:
        return False


def get_model_root(override_root: Optional[str | Path] = None) -> Path:
    if override_root:
        return Path(override_root).expanduser().resolve()
    env_root = os.getenv("MINDCARE_MODEL_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return (_default_repo_root() / "model_files").resolve()


class ModelPaths:
    def __init__(self, root: Optional[str | Path] = None) -> None:
        self.root = get_model_root(root)
        self.legacy_models = _default_repo_root() / "models"
        self.legacy_mp_models = Path(__file__).resolve().parent / "mp_models"
        self.knowledge_corpus = _default_repo_root() / "knowledge_base" / "corpus.json"

        # Vision
        self.vision_vit = self.root / "vision" / "vit_full_finetuned_opset17.onnx"
        self.vision_convnext = self.root / "vision" / "convnext_tiny_finetuned_opset17.onnx"
        self.vision_hf_dir = self.root / "vision" / "huggingface"
        self.vision_face_landmarker = self.root / "vision" / "face_landmarker.task"
        self.vision_face_detector = self.root / "vision" / "blaze_face_short_range.tflite"
        self.vision_pose_landmarker = self.root / "vision" / "pose_landmarker_lite.task"

        # Audio
        self.audio_fusion = self.root / "audio" / "audio_multimodal_fusion_opset17.onnx"
        self.audio_ser = self.root / "audio" / "urdu_ser_mindcare_opset17.onnx"
        self.audio_probe = self.root / "audio" / "urdu_ser_probe.joblib"
        self.audio_report = self.root / "audio" / "audio_report.json"
        self.audio_prosody_baseline = self.root / "audio" / "prosody_baseline_urdu_pk.json"
        self.audio_backbone = self.root / "audio" / "backbone"
        self.audio_urdu_hf_dir = self.root / "audio" / "urdu_ser_mindcare"
        self.audio_english_hf_dir = self.root / "audio" / "english_ser"
        self.audio_whisper_dir = self.root / "audio" / "whisper"

        # Text
        self.text_disorder_onnx = self.root / "text" / "text_disorder_bilstm_attention.onnx"
        self.text_disorder_pt = self.root / "text" / "text_disorder_bilstm_attention_audited.pt"
        self.text_sbert_bilstm = self.root / "text" / "sbert_bilstm_ensemble.onnx"
        self.text_bilstm_attn = self.root / "text" / "bilstm_attention.onnx"
        self.text_tokenizer_pkl = self.root / "text" / "expanded_tokenizer.pkl"
        self.text_labels_pkl = self.root / "text" / "expanded_labels.pkl"
        self.text_keras_h5 = self.root / "text" / "expanded_9disorder_model.h5"
        self.text_metadata_json = self.root / "text" / "metadata.json"
        self.text_vocab_json = self.root / "text" / "vocab.json"
        self.text_sbert_lr_pkl = self.root / "text" / "sbert_lr_model.pkl"
        self.text_bilstm_pt = self.root / "text" / "bilstm_attention_best.pt"
        self.text_ensemble_pt = self.root / "text" / "sbert_bilstm_ensemble_best.pt"
        self.text_xlmr_tokenizer = self.root / "text" / "text_xlmr_tokenizer.json"
        self.text_xlmr_dir = self.root / "text" / "xlmr"
        self.text_embedder_dir = self.root / "text" / "sentence_embedder"
        self.text_reranker_dir = self.root / "text" / "reranker"

        # Fusion
        self.fusion_gate = self.root / "fusion" / "multimodal_fusion_gate.onnx"
        self.fusion_stacker = self.root / "fusion" / "stacker.joblib"
        self.fusion_net = self.root / "fusion" / "fusion_net.pt"
        self.fusion_metadata = self.root / "fusion" / "fusion_meta.json"

    def require_files(self, paths: Iterable[Path]) -> None:
        missing_or_empty = [str(p) for p in paths if not is_nonempty_file(p)]
        if missing_or_empty:
            raise FileNotFoundError(
                f"Missing or empty artifacts under '{self.root}': {missing_or_empty}. "
                "Check that the files exist in model_files/ and run `git lfs pull`."
            )
"""
modules/image_emotion/config.py — Configuration for the multi-person image/video emotion module.
Centralizes canonical labels, 224x224 preprocessing, ONNX ensemble paths, and quality thresholds.
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from ..fusion.calibration import bounded_temperature

try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file

# Canonical 7-class order and alias map preventing label-index mismatches across datasets.
EMOTION_LABELS: List[str] = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOTION_TO_IDX: Dict[str, int] = {l: i for i, l in enumerate(EMOTION_LABELS)}
IDX_TO_EMOTION: Dict[int, str] = {i: l for l, i in EMOTION_TO_IDX.items()}

LABEL_ALIASES: Dict[str, Optional[str]] = {
    "anger": "anger", "angry": "anger",
    "disgust": "disgust", "disgusted": "disgust",
    "fear": "fear", "fearful": "fear", "afraid": "fear",
    "happy": "happy", "happiness": "happy", "joy": "happy",
    "neutral": "neutral", "calm": "neutral",
    "sad": "sad", "sadness": "sad",
    "surprise": "surprise", "surprised": "surprise",
    "contempt": None,  # Excluded because not all datasets include contempt consistently.
}


class LabelMismatchError(RuntimeError):
    """Raised when checkpoint class labels cannot be mapped cleanly to all 7 canonical emotions."""


def canonical_label(name) -> Optional[str]:
    """Normalize a raw label string to its canonical emotion name."""
    key = str(name).strip().lower()
    if key not in LABEL_ALIASES:
        raise KeyError(key)
    return LABEL_ALIASES[key]


def build_label_remap(id2label: Dict, override_order: Optional[str] = None) -> List[int]:
    """Validate checkpoint output labels and map each index to canonical EMOTION_LABELS."""
    n = len(id2label)
    names = [None] * n
    for k, v in id2label.items():
        names[int(k)] = str(v)
    if override_order:
        names = [s.strip() for s in override_order.split(",")]
        if len(names) != n:
            raise LabelMismatchError(
                f"MINDCARE_FACE_LABEL_ORDER has {len(names)} names but the model has {n} outputs.")
    remap: List[int] = []
    for i, nm in enumerate(names):
        try:
            c = canonical_label(nm)
        except KeyError:
            raise LabelMismatchError(
                f"Checkpoint output {i} is named '{nm}', which is not an emotion name. Generic names like "
                f"LABEL_{i} mean config.json lost the label order. Set MINDCARE_FACE_LABEL_ORDER to the order the "
                f"checkpoint was TRAINED with (e.g. '{','.join(EMOTION_LABELS)}'), or re-save the model with a "
                f"correct id2label.") from None
        remap.append(-1 if c is None else EMOTION_TO_IDX[c])
    used = [r for r in remap if r >= 0]
    if len(set(used)) != len(used):
        raise LabelMismatchError(f"Two checkpoint outputs map to the same emotion: {names}")
    missing = [label for label in EMOTION_LABELS if EMOTION_TO_IDX[label] not in used]
    if missing:
        raise LabelMismatchError(
            "Checkpoint is missing canonical emotion classes: "
            f"{', '.join(missing)}. A complete 7-class face checkpoint is required."
        )
    return remap


def build_class_to_idx(id2label: Dict, override_order: Optional[str] = None) -> Dict[str, int]:
    """Build a lookup dict mapping label aliases to model output indices."""
    remap = build_label_remap(id2label, override_order)
    canon_to_model = {c: m for m, c in enumerate(remap) if c >= 0}
    out: Dict[str, int] = {}
    for alias, canon in LABEL_ALIASES.items():
        if canon is not None and EMOTION_TO_IDX[canon] in canon_to_model:
            out[alias] = canon_to_model[EMOTION_TO_IDX[canon]]
    return out


# Shared 224x224 normalization contract so arbitrary input sizes match model expectations.
FACE_CROP_PADDING = float(os.environ.get("MINDCARE_FACE_CROP_PAD", "0.22"))
MODEL_INPUT_SIZE = int(os.environ.get("MINDCARE_FACE_INPUT_SIZE", "224"))
FACE_IMAGE_MEAN = [float(x) for x in os.environ.get("MINDCARE_FACE_MEAN", "0.5,0.5,0.5").split(",")]
FACE_IMAGE_STD = [float(x) for x in os.environ.get("MINDCARE_FACE_STD", "0.5,0.5,0.5").split(",")]
ONNX_CONVNEXT_IMAGE_MEAN = [
    float(x) for x in os.environ.get("MINDCARE_ONNX_CONVNEXT_MEAN", "0.485,0.456,0.406").split(",")
]
ONNX_CONVNEXT_IMAGE_STD = [
    float(x) for x in os.environ.get("MINDCARE_ONNX_CONVNEXT_STD", "0.229,0.224,0.225").split(",")
]

# Optional pre-detection enhancement flags (off by default to preserve facial texture).
ENHANCE_ENABLED = os.environ.get("MINDCARE_ENHANCE", "0") == "1"
ENHANCE_DENOISE = os.environ.get("MINDCARE_ENHANCE_DENOISE", "0") == "1"
ENHANCE_CLAHE = os.environ.get("MINDCARE_ENHANCE_CLAHE", "0") == "1"
ENHANCE_SHARPEN = os.environ.get("MINDCARE_ENHANCE_SHARPEN", "0") == "1"
ENHANCE_TARGET_BRIGHTNESS = float(os.environ.get("MINDCARE_ENHANCE_TARGET_BRIGHTNESS", "110.0"))

# Face detection and minimum crop size guards against tiny or noisy detections.
FACE_DETECTOR_CONFIDENCE_THRESHOLD = float(os.environ.get("MINDCARE_FACE_DET_CONF", "0.5"))
FACE_DETECTOR_MODEL_SELECTION = int(os.environ.get("MINDCARE_FACE_DET_MODEL", "1"))
MAX_PERSONS_PER_FRAME = int(os.environ.get("MINDCARE_MAX_PERSONS", "8"))
MIN_FACE_SIZE_PX = int(os.environ.get("MINDCARE_MIN_FACE_PX", "64"))
LOW_RESOLUTION_FACE_SIZE_PX = int(os.environ.get("MINDCARE_LOW_RES_FACE_PX", "96"))
FACE_DETECTOR_PREFER = os.environ.get("MINDCARE_FACE_DETECTOR_PREFER", "mediapipe").lower()

# ONNX opset-17 dual-ensemble paths and soft-voting weights (ConvNeXt + ViT).
IMAGE_EMOTION_MODEL_ID = os.environ.get("MINDCARE_IMAGE_EMOTION_MODEL", "trpakov/vit-face-expression")
_REPOSITORY_DIR = Path(__file__).resolve().parents[2].parent
_MODEL_PATHS = ModelPaths()

ONNX_VIT_MODEL_PATH = os.environ.get(
    "MINDCARE_ONNX_VIT_PATH",
    str(_MODEL_PATHS.vision_vit),
)
ONNX_CONVNEXT_MODEL_PATH = os.environ.get(
    "MINDCARE_ONNX_CONVNEXT_PATH",
    str(_MODEL_PATHS.vision_convnext),
)
USE_ONNX_ENSEMBLE = os.environ.get("MINDCARE_USE_ONNX_ENSEMBLE", "1") == "1"
ONNX_CONVNEXT_WEIGHT = float(os.environ.get("MINDCARE_ONNX_CONVNEXT_WEIGHT", "0.55"))
ONNX_VIT_WEIGHT = float(os.environ.get("MINDCARE_ONNX_VIT_WEIGHT", "0.45"))

_face_model_candidates = [
    os.environ.get("MINDCARE_FACE_MODEL_PATH"),
    str(_MODEL_PATHS.vision_hf_dir),
]
if not os.environ.get("MINDCARE_MODEL_ROOT"):
    _face_model_candidates.extend(
        str(_MODEL_PATHS.legacy_models / name) for name in ("face", "face_finetuned")
    )
FACE_MODEL_CANDIDATE_DIRS = [path for path in _face_model_candidates if path]
FACE_LABEL_ORDER_OVERRIDE = os.environ.get("MINDCARE_FACE_LABEL_ORDER")
USE_TTA_FLIP = os.environ.get("MINDCARE_USE_TTA", "1") == "1"


def _default_emotion_temperature() -> float:
    """Load bounded calibration temperature from env or checkpoint calibration metadata."""
    if "MINDCARE_EMOTION_TEMP" in os.environ:
        return bounded_temperature(os.environ["MINDCARE_EMOTION_TEMP"])
    for candidate in FACE_MODEL_CANDIDATE_DIRS:
        candidate_path = Path(candidate)
        if not candidate_path.is_absolute():
            candidate_path = _REPOSITORY_DIR / candidate_path
        if not is_nonempty_file(candidate_path / "config.json") or not any(
            is_nonempty_file(candidate_path / name)
            for name in ("model.safetensors", "pytorch_model.bin")
        ):
            continue
        try:
            model_config = json.loads((candidate_path / "config.json").read_text(encoding="utf-8"))
            build_label_remap(model_config.get("id2label", {}), FACE_LABEL_ORDER_OVERRIDE)
        except LabelMismatchError:
            continue
        except (OSError, ValueError, TypeError):
            continue
        calibration_path = candidate_path / "calibration.json"
        if is_nonempty_file(calibration_path):
            try:
                calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            if "temperature" not in calibration:
                raise ValueError(f"Calibration metadata is missing temperature: {calibration_path}")
            return bounded_temperature(calibration["temperature"])
        return bounded_temperature("1.0")
    return bounded_temperature("1.0")


EMOTION_TEMPERATURE = _default_emotion_temperature()
MIN_PREDICTION_CONFIDENCE = float(os.environ.get("MINDCARE_CONF_FLOOR", "0.16"))
AMBIGUITY_MARGIN_THRESHOLD = float(os.environ.get("MINDCARE_AMBIGUITY_MARGIN", "0.10"))
LOW_CONFIDENCE_THRESHOLD = float(os.environ.get("MINDCARE_LOW_CONFIDENCE", "0.45"))

# Pose and kinematics parameters.
POSE_MODEL_COMPLEXITY = int(os.environ.get("MINDCARE_POSE_COMPLEXITY", "1"))
POSE_MIN_DETECTION_CONF = float(os.environ.get("MINDCARE_POSE_DET_CONF", "0.5"))
POSE_MIN_TRACKING_CONF = float(os.environ.get("MINDCARE_POSE_TRACK_CONF", "0.5"))
POSE_CROP_PADDING_RATIO = float(os.environ.get("MINDCARE_POSE_PAD_RATIO", "0.6"))
POSE_VISIBILITY_FLOOR = float(os.environ.get("MINDCARE_POSE_VIS_FLOOR", "0.4"))

# Multi-frame tracking and smoothing parameters.
TRACK_IOU_MATCH_THRESHOLD = float(os.environ.get("MINDCARE_TRACK_IOU", "0.3"))
TRACK_MAX_MISSED_FRAMES = int(os.environ.get("MINDCARE_TRACK_MAX_MISSED", "8"))
TRACK_HISTORY_WINDOW = int(os.environ.get("MINDCARE_TRACK_HISTORY", "45"))
EMOTION_EMA_ALPHA = float(os.environ.get("MINDCARE_EMOTION_EMA_ALPHA", "0.35"))

# Crop quality thresholds for blur, brightness, and resolution.
_enhance_on = ENHANCE_ENABLED
MIN_BLUR_VARIANCE = float(os.environ.get("MINDCARE_MIN_BLUR_VAR", "15.0" if _enhance_on else "18.0"))
MIN_BRIGHTNESS = float(os.environ.get("MINDCARE_MIN_BRIGHTNESS", "15.0" if _enhance_on else "20.0"))
MAX_BRIGHTNESS = float(os.environ.get("MINDCARE_MAX_BRIGHTNESS", "245.0"))

VIDEO_SAMPLE_FPS = float(os.environ.get("MINDCARE_VIDEO_SAMPLE_FPS", "4.0"))
SUPPORTED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VIDEO_FORMATS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_IMAGE_SIZE_BYTES = int(os.environ.get("MINDCARE_MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))

IDENTITY_MATCH_ENABLED = os.environ.get(
    "IDENTITY_MATCH_ENABLED", "false"
).strip().lower() in {"1", "true", "yes", "on"}
NEUTRAL_BASELINE_MIN_CONFIDENCE = float(
    os.environ.get("NEUTRAL_BASELINE_MIN_CONFIDENCE", "0.22")
)

DIAGNOSTIC_DISCLAIMER = (
    "This module reports AI-OBSERVED FACIAL EXPRESSIONS, ACTION UNITS (AUs), and BODY KINEMATICS "
    "(posture angle, movement speed, pacing index, hand-to-face proximity) computed directly from "
    "detected image/video landmarks. These are descriptive signal-processing outputs, not a "
    "mental-health diagnosis or clinical risk score, and none of them alone or combined should be "
    "presented to a clinician as a finding — only as raw observational data for a qualified "
    "professional to interpret."
)
HF_CACHE_DIR = os.environ.get("MINDCARE_HF_CACHE", "./hf_cache")


# Action Unit (AU) and training augmentation/domain-generalization settings.
AU_ENABLED = os.environ.get("MINDCARE_AU_ENABLED", "1") == "1"
AU_FEAT_MODEL = os.environ.get("MINDCARE_AU_FEAT_MODEL", "retinaface")
AU_MIN_FACE_CONF = float(os.environ.get("MINDCARE_AU_MIN_FACE_CONF", "0.5"))
AU_DEVICE = os.environ.get("MINDCARE_AU_DEVICE", "cpu")
AU_ACTIVE_THRESHOLD = float(os.environ.get("MINDCARE_AU_ACTIVE_THRESHOLD", "0.5"))
AU_ACTIVE_MIN_INTENSITY = float(os.environ.get("MINDCARE_AU_ACTIVE_MIN_INTENSITY", "0.15"))
HAND_FACE_OCCLUSION_DISTANCE_THRESHOLD = float(
    os.environ.get("MINDCARE_HAND_FACE_OCCLUSION_DISTANCE", "0.65")
)

AUG_OCCLUSION_PROB = float(os.environ.get("MINDCARE_AUG_OCCLUSION_PROB", "0.25"))
AUG_FULLSCENE_PROB = float(os.environ.get("MINDCARE_AUG_FULLSCENE_PROB", "0.15"))
AUG_MULTISCALE_PROB = float(os.environ.get("MINDCARE_AUG_MULTISCALE_PROB", "0.30"))
DG_FEATURE_NOISE_STD = float(os.environ.get("MINDCARE_DG_FEATURE_NOISE_STD", "0.05"))
DG_GRL_MAX = float(os.environ.get("MINDCARE_DG_GRL_MAX", "1.0"))
DG_GRL_WARMUP_FRAC = float(os.environ.get("MINDCARE_DG_GRL_WARMUP_FRAC", "0.20"))
LABEL_SMOOTHING = float(os.environ.get("MINDCARE_LABEL_SMOOTHING", "0.10"))

"""
modules/text/urdu_sentiment.py — Comprehensive Urdu Text Sentiment & Mental Health Analysis Engine.

Supports:
  1. Kaggle Multi-Task mDeBERTa/Transformer bundles (`multitask_weights.pt` + `mindcare_model_config.json`)
  2. Standard Hugging Face `AutoModelForSequenceClassification` checkpoints
  3. Temperature-scaled model probabilities with entropy-based uncertainty metadata
  4. Crisis & self-harm detection with regional emergency hotlines
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..fusion.calibration import bounded_temperature
try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file

logger = logging.getLogger("mindcare.text.urdu_sentiment")

_XLMR_URDU_LOCK = threading.Lock()
_XLMR_URDU_LOADED = False
_XLMR_URDU: Optional[Dict[str, Any]] = None
_MINDCARE_EMOTIONS = ("sad", "anxious", "frustrated", "angry", "happy", "normal")
_DISTRESS_EMOTIONS = ("sad", "anxious", "frustrated", "angry")
_XAI_WORD_RE = re.compile(r"[A-Za-z0-9']+|[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+")

_EXPECTED_TRAINED_LABELS = ("sad", "anxious", "frustrated", "angry", "happy", "normal")
_XLMR_URDU_LABELS = list(_EXPECTED_TRAINED_LABELS)
_MAX_TOKENS = 128
_DEFAULT_HF_MODEL = "Khubaib01/roman-urdu-emotion-xlmr-v2"
_DEFAULT_HF_REVISION = "2c9fd36d16f5ffc19ecce35e59d353b09782a886"
_DEFAULT_MODEL_ROOT = Path(__file__).resolve().parents[3] / "model_files"
_DEFAULT_TRAINED_MODEL_DIR = Path(__file__).resolve().parents[3] / "urdu_6emotion_verified"

_EMOTION_ALIASES: Dict[str, str] = {
    "normal": "normal", "neutral": "normal", "none": "normal", "surprise": "normal",
    "happy": "happy", "happiness": "happy", "joy": "happy",
    "sad": "sad", "sadness": "sad",
    "angry": "angry", "anger": "angry",
    "frustrated": "frustrated", "frustration": "frustrated", "disgust": "frustrated",
    "anxious": "anxious", "anxiety": "anxious", "fear": "anxious",
}
_HF_V2_DOCUMENTED_ORDER = ("anger", "disgust", "fear", "happy", "sad", "surprise", "none")

_LABEL_DIRECTION_PROBES = {
    "distress_roman": "mujhe bohat udaas aur akela mehsoos ho raha hai",
    "positive_roman": "aaj main bohat khush hoon aur sab kuch acha lag raha hai",
    "distress_urdu": "مجھے بہت اداسی اور تنہائی محسوس ہو رہی ہے",
    "positive_urdu": "آج میں بہت خوش ہوں اور سب کچھ بہت اچھا لگ رہا ہے",
}
_VERIFICATION_TEXTS = (
    "mera haal kaafi kharab hai",
    "mujhe bohat udaas aur akela mehsoos ho raha hai, dil bilkul nahi lag raha",
    "مجھے بہت اداسی اور تنہائی محسوس ہو رہی ہے",
    "mujhe kal ke exam ki bohat fikar ho rahi hai, dil ghabra raha hai",
    "مجھے مستقبل کی بہت پریشانی اور گھبراہٹ ہو رہی ہے",
    "ye kaam baar baar kharab ho raha hai, main bilkul thak gaya hoon is se",
    "mujhe is baat par bohat sakht gussa aa raha hai, ye bilkul galat hai",
    "مجھے اس رویے پر بہت شدید غصہ آ رہا ہے",
    "aaj main bohat khush hoon, sab kuch bohat acha hai",
    "آج میں بہت خوش ہوں اور سب کچھ بہت اچھا لگ رہا ہے",
    "aaj mausam theek hai, main university ja kar apna kaam karunga",
    "آج موسم معمول کے مطابق ہے اور میں اپنا کام کر رہا ہوں",
)


# ── Small env helpers ────────────────────────────────────────────────────────
def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float, low: float = 0.0, high: float = 1.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring non-numeric %s=%r", name, raw)
        return default
    if not math.isfinite(value):
        return default
    return min(high, max(low, value))


# ── Label mapping ────────────────────────────────────────────────────────────
def _resolve_label_map(
    native_labels: Sequence[Any],
    explicit: Optional[Dict[str, str]] = None,
    allow_documented_hf_order: bool = False,
) -> Tuple[List[str], Dict[str, str]]:
    names = [str(label).strip().lower() for label in native_labels]
    if names and all(re.fullmatch(r"label_?\d+", name) for name in names):
        if allow_documented_hf_order and len(names) == len(_HF_V2_DOCUMENTED_ORDER):
            logger.warning(
                "Checkpoint exposes generic LABEL_n names; using documented order %s.",
                _HF_V2_DOCUMENTED_ORDER,
            )
            names = list(_HF_V2_DOCUMENTED_ORDER)
        else:
            raise ValueError(
                f"Checkpoint has generic label names {names!r}; provide label_map.json "
                "next to the weights mapping each class name to a MindCare emotion."
            )
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate label names in checkpoint: {names!r}")

    explicit = {str(k).strip().lower(): str(v).strip().lower() for k, v in (explicit or {}).items()}
    mapping: Dict[str, str] = {}
    for name in names:
        target = explicit.get(name) or _EMOTION_ALIASES.get(name)
        if target not in _MINDCARE_EMOTIONS:
            raise ValueError(
                f"Cannot map checkpoint label {name!r} to a MindCare emotion {_MINDCARE_EMOTIONS}."
            )
        mapping[name] = target
    unreachable = [e for e in _MINDCARE_EMOTIONS if e not in mapping.values()]
    if unreachable:
        logger.warning("Checkpoint labels never produce MindCare emotions: %s", unreachable)
    return names, mapping


# ── Pure-numpy probability and calibration core ──────────────────────────────
def _softmax(logits: Any, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _fold(probs: Any, native_labels: Sequence[str], label_map: Dict[str, str]) -> Dict[str, float]:
    out = {emotion: 0.0 for emotion in _MINDCARE_EMOTIONS}
    for prob, name in zip(np.asarray(probs, dtype=np.float64).reshape(-1), native_labels):
        out[label_map[name]] += float(prob)
    total = sum(out.values())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Model produced no usable emotion probability mass.")
    return {emotion: value / total for emotion, value in out.items()}


def _fold_independent(
    probs: Any, native_labels: Sequence[str], label_map: Dict[str, str]
) -> Dict[str, float]:
    out = {emotion: 0.0 for emotion in _MINDCARE_EMOTIONS}
    for prob, name in zip(np.asarray(probs, dtype=np.float64).reshape(-1), native_labels):
        out[label_map[name]] += float(prob)
    if any(not math.isfinite(value) for value in out.values()):
        raise ValueError("Model produced non-finite emotion probabilities.")
    return {emotion: min(1.0, max(0.0, value)) for emotion, value in out.items()}


def _probabilities_for_logits(logits: Any, xlmr: Dict[str, Any]) -> Dict[str, float]:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    temperature = bounded_temperature(xlmr.get("temperature", 1.0))
    if xlmr.get("multi_label"):
        scaled = np.clip(values / temperature, -60.0, 60.0)
        independent = 1.0 / (1.0 + np.exp(-scaled))
        return _fold_independent(independent, xlmr["native_labels"], xlmr["label_map"])
    return _fold(_softmax(values, temperature), xlmr["native_labels"], xlmr["label_map"])


def _split_emotion_sentences(text: str) -> List[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"[۔؟.!?]+\s*|\r?\n+", text)
        if sentence.strip()
    ]


def _aggregate_sentence_evidence(
    sentence_probabilities: Sequence[Dict[str, float]],
    full_window_probabilities: Dict[str, float],
    multi_label: bool,
    sentence_lengths: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, float], List[str], float]:
    if not sentence_probabilities:
        return dict(full_window_probabilities), [], max(full_window_probabilities.values(), default=0.0)
    if len(sentence_probabilities) == 1:
        aggregate = dict(full_window_probabilities)
    else:
        lengths = [
            max(1, int(length))
            for length in (
                sentence_lengths
                if sentence_lengths is not None
                else [1] * len(sentence_probabilities)
            )
        ]
        weights = [min(1.25, max(0.75, (length / np.mean(lengths)) ** 0.5)) for length in lengths]
        aggregate = {}
        for emotion in _MINDCARE_EMOTIONS:
            remaining = 1.0
            for sentence, weight in zip(sentence_probabilities, weights):
                evidence = min(0.999999, max(0.0, float(sentence.get(emotion, 0.0))))
                remaining *= (1.0 - evidence) ** weight
            context_evidence = min(
                0.999999,
                max(0.0, float(full_window_probabilities.get(emotion, 0.0))),
            )
            remaining *= 1.0 - context_evidence * 0.25
            aggregate[emotion] = 1.0 - remaining

    active_non_normal = [
        emotion for emotion in _MINDCARE_EMOTIONS
        if emotion != "normal" and aggregate.get(emotion, 0.0) > 0.30
    ]
    if active_non_normal:
        aggregate["normal"] = 0.0
    evidence_confidence = max(aggregate.values(), default=0.0)
    detected = [
        emotion for emotion in _MINDCARE_EMOTIONS
        if aggregate.get(emotion, 0.0) > 0.25
        and (emotion != "normal" or not active_non_normal)
    ]
    if not multi_label:
        total = sum(aggregate.values())
        if total > 0.0:
            aggregate = {emotion: value / total for emotion, value in aggregate.items()}
    return aggregate, detected, evidence_confidence


def _uncertainty_metrics(prob_dict: Dict[str, float]) -> Dict[str, float]:
    values = np.array([prob_dict[e] for e in _MINDCARE_EMOTIONS], dtype=np.float64)
    values = np.clip(values, 1e-12, None)
    values = values / values.sum()
    entropy = float(-(values * np.log(values)).sum())
    order = np.sort(values)[::-1]
    return {
        "entropy": entropy,
        "entropy_norm": entropy / math.log(len(values)),
        "top": float(order[0]),
        "margin": float(order[0] - order[1]),
    }


def _calibration_thresholds() -> Dict[str, float]:
    return {
        "entropy_max": _env_float("MINDCARE_URDU_CAL_ENTROPY_MAX", 0.75),
        "margin_min": _env_float("MINDCARE_URDU_CAL_MARGIN_MIN", 0.16),
        "top_min": _env_float("MINDCARE_URDU_CAL_TOP_MIN", 0.42),
    }


def calibrate_emotion_logits(
    logits: Any,
    native_labels: Sequence[str],
    label_map: Dict[str, str],
    temperature: float,
) -> Dict[str, Any]:
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    if logits.shape[0] != len(native_labels):
        raise ValueError(f"Got {logits.shape[0]} logits for {len(native_labels)} labels.")
    if not np.all(np.isfinite(logits)):
        raise ValueError("Model produced non-finite logits.")
    base_temp = bounded_temperature(temperature)

    calibrated = _fold(_softmax(logits, base_temp), native_labels, label_map)
    metrics = _uncertainty_metrics(calibrated)
    selected = max(_MINDCARE_EMOTIONS, key=calibrated.get)
    reasons: List[str] = []
    thresholds = _calibration_thresholds()
    if metrics["entropy_norm"] > thresholds["entropy_max"]:
        reasons.append("high_entropy")
    if metrics["margin"] < thresholds["margin_min"]:
        reasons.append("low_margin")
    if metrics["top"] < thresholds["top_min"]:
        reasons.append("low_top_probability")

    confidence = float(calibrated[selected])
    uncertain = bool(reasons)
    if uncertain:
        level = "low"
    elif confidence >= 0.78 and metrics["margin"] >= 0.45:
        level = "high"
    else:
        level = "medium"

    return {
        "probabilities": dict(calibrated),
        "raw_probabilities": dict(calibrated),
        "selected_emotion": selected,
        "raw_selected_emotion": selected,
        "confidence": confidence,
        "confidence_level": level,
        "uncertain": uncertain,
        "reasons": reasons,
        "happy_demoted": False,
        "distress_mass": float(sum(calibrated[e] for e in _DISTRESS_EMOTIONS)),
        "base_temperature": base_temp,
        "effective_temperature": base_temp,
        "raw_metrics": metrics,
        "final_metrics": metrics,
        "thresholds": thresholds,
    }


def _calibrate_multilabel_logits(
    logits: Any,
    native_labels: Sequence[str],
    label_map: Dict[str, str],
    temperature: float,
) -> Dict[str, Any]:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    if values.shape[0] != len(native_labels) or not np.all(np.isfinite(values)):
        raise ValueError("Model returned invalid multi-label logits.")
    base_temperature = bounded_temperature(temperature)
    probabilities = _fold_independent(
        1.0 / (1.0 + np.exp(-np.clip(values / base_temperature, -60.0, 60.0))),
        native_labels,
        label_map,
    )
    metrics = _uncertainty_metrics(probabilities)
    selected = max(_MINDCARE_EMOTIONS, key=probabilities.get)
    thresholds = _calibration_thresholds()
    reasons = []
    if metrics["entropy_norm"] > thresholds["entropy_max"]:
        reasons.append("high_entropy")
    if metrics["margin"] < thresholds["margin_min"]:
        reasons.append("low_margin")
    if probabilities[selected] < thresholds["top_min"]:
        reasons.append("low_top_probability")
    return {
        "probabilities": dict(probabilities),
        "raw_probabilities": dict(probabilities),
        "selected_emotion": selected,
        "raw_selected_emotion": selected,
        "confidence": float(probabilities[selected]),
        "confidence_level": "low" if reasons else "medium",
        "uncertain": bool(reasons),
        "reasons": reasons,
        "happy_demoted": False,
        "distress_mass": float(sum(probabilities[label] for label in _DISTRESS_EMOTIONS)),
        "base_temperature": base_temperature,
        "effective_temperature": base_temperature,
        "raw_metrics": metrics,
        "final_metrics": metrics,
        "thresholds": thresholds,
    }


# ── Input preparation ────────────────────────────────────────────────────────
_MODEL_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_URDU_VARIANTS = {
    "ي": "ی", "ى": "ی",
    "ك": "ک",
    "ه": "ہ", "ۀ": "ہ", "ة": "ہ",
    "أ": "ا", "إ": "ا", "آ": "آ",
    "٠": "۰", "١": "۱", "٢": "۲", "٣": "۳", "٤": "۴",
    "٥": "۵", "٦": "۶", "٧": "۷", "٨": "۸", "٩": "۹",
}
_STRIP_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f\ufeff]")


def normalize_urdu_script(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = "".join(_URDU_VARIANTS.get(c, c) for c in text)
    text = _STRIP_DIACRITICS.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _prepare_model_text(raw: str) -> str:
    """Consistent NFKC + Arabic/Urdu canonicalization + whitespace cleanup."""
    text = unicodedata.normalize("NFKC", str(raw))
    text = "".join(_URDU_VARIANTS.get(c, c) for c in text)
    text = _MODEL_INVISIBLE_RE.sub("", text)
    text = _STRIP_DIACRITICS.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _predict_logits(xlmr: Dict[str, Any], texts: Sequence[str]) -> np.ndarray:
    encoded = xlmr["tokenizer"](
        list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(xlmr.get("max_length", _MAX_TOKENS)),
    )
    with xlmr["torch"].inference_mode():
        if xlmr.get("is_multitask"):
            emo_logits, _, _ = xlmr["model"](
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            )
            logits = emo_logits
        else:
            output = xlmr["model"](**encoded)
            logits = getattr(output, "logits", None)
            if logits is None:
                logits = output[0]
    array = logits.detach().cpu().float().numpy()
    if array.ndim != 2 or array.shape[1] != len(xlmr["native_labels"]):
        raise ValueError(
            f"Model returned logits of shape {array.shape}; expected (batch, {len(xlmr['native_labels'])})."
        )
    return array


def _verify_label_direction(xlmr: Dict[str, Any]) -> Dict[str, Any]:
    """Reject inverted or collapsed classifiers before they serve predictions."""
    rows = _predict_logits(xlmr, list(_LABEL_DIRECTION_PROBES.values()))
    probabilities = {
        name: _probabilities_for_logits(row, xlmr)
        for name, row in zip(_LABEL_DIRECTION_PROBES, rows)
    }
    pairs = {
        script: (probabilities[f"distress_{script}"], probabilities[f"positive_{script}"])
        for script in ("roman", "urdu")
    }
    inverted = False
    collapsed_happy = False
    collapsed_head = False
    distress_evidence = (
        (lambda values: max(values[e] for e in _DISTRESS_EMOTIONS))
        if xlmr.get("multi_label")
        else (lambda values: sum(values[e] for e in _DISTRESS_EMOTIONS))
    )
    for distress_probs, positive_probs in pairs.values():
        distress_mass = distress_evidence(distress_probs)
        positive_distress_mass = distress_evidence(positive_probs)
        distress_inverted = distress_probs["happy"] > distress_mass
        positive_inverted = positive_distress_mass > positive_probs["happy"]
        distress_top = max(distress_probs, key=distress_probs.get)
        positive_top = max(positive_probs, key=positive_probs.get)
        inverted = inverted or distress_inverted or positive_inverted
        collapsed_happy = collapsed_happy or (
            distress_probs["happy"] > 0.70 and positive_probs["happy"] > 0.70
        )
        collapsed_head = collapsed_head or (
            distress_top == positive_top
            and distress_probs[distress_top] > 0.70
            and positive_probs[positive_top] > 0.70
        )

    distress_probs, positive_probs = pairs["roman"]
    distress_mass_on_distress = distress_evidence(distress_probs)
    distress_mass_on_positive = distress_evidence(positive_probs)
    urdu_distress_probs, urdu_positive_probs = pairs["urdu"]
    urdu_distress_mass = distress_evidence(urdu_distress_probs)
    urdu_positive_distress_mass = distress_evidence(urdu_positive_probs)
    distress_top = max(distress_probs, key=distress_probs.get)
    positive_top = max(positive_probs, key=positive_probs.get)

    summary = {
        "distress_probe_happy": round(distress_probs["happy"], 4),
        "distress_probe_distress_mass": round(distress_mass_on_distress, 4),
        "positive_probe_happy": round(positive_probs["happy"], 4),
        "positive_probe_distress_mass": round(distress_mass_on_positive, 4),
        "distress_probe_top": distress_top,
        "positive_probe_top": positive_top,
        "urdu_distress_probe_happy": round(urdu_distress_probs["happy"], 4),
        "urdu_distress_probe_distress_mass": round(urdu_distress_mass, 4),
        "urdu_positive_probe_happy": round(urdu_positive_probs["happy"], 4),
        "urdu_positive_probe_distress_mass": round(urdu_positive_distress_mass, 4),
        "inverted": bool(inverted),
        "collapsed_happy": bool(collapsed_happy),
        "collapsed_head": bool(collapsed_head),
    }
    if inverted:
        raise ValueError(
            f"Urdu emotion labels look INVERTED: {summary}. Verify config.json and label_mapping.json."
        )
    if collapsed_head:
        raise ValueError(f"Urdu emotion head is collapsed on {distress_top!r}: {summary}.")
    return summary


# ── Model loading (supports both Kaggle Multi-Task bundle & HF classifiers) ──
def _is_multitask_bundle(path: str) -> bool:
    return (
        is_nonempty_file(os.path.join(path, "multitask_weights.pt"))
        and is_nonempty_file(os.path.join(path, "mindcare_model_config.json"))
    )


def _has_weights(path: str) -> bool:
    if _is_multitask_bundle(path):
        return True
    return is_nonempty_file(os.path.join(path, "config.json")) and (
        is_nonempty_file(os.path.join(path, "model.safetensors"))
        or is_nonempty_file(os.path.join(path, "pytorch_model.bin"))
    )


def _build_multitask_inference_model(ref: str, torch_mod, AutoModel_cls):
    import torch.nn as nn

    with open(os.path.join(ref, "mindcare_model_config.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    emo_labels = list(meta.get("emotion_labels", ["sad", "anxious", "frustrated", "angry", "happy", "normal"]))
    sent_labels = list(meta.get("sentiment_labels", ["negative", "neutral", "positive"]))
    lang_labels = list(meta.get("language_labels", ["roman_urdu", "urdu", "english"]))

    class _MultitaskInferenceWrapper(nn.Module):
        def __init__(self, encoder_dir: str, n_emo: int, n_sent: int, n_lang: int):
            super().__init__()
            self.encoder = AutoModel_cls.from_pretrained(encoder_dir, local_files_only=True)
            h = self.encoder.config.hidden_size
            self.norm = nn.LayerNorm(h)
            self.dropout = nn.Dropout(0.0)
            self.emotion_head = nn.Linear(h, n_emo)
            self.sentiment_head = nn.Linear(h, n_sent)
            self.language_head = nn.Linear(h, n_lang)

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hf = out.last_hidden_state.float()
            m = attention_mask.unsqueeze(-1).expand(hf.size()).float()
            pooled = torch_mod.sum(hf * m, dim=1) / torch_mod.clamp(m.sum(dim=1), min=1.0)
            feat = self.norm(pooled)
            return self.emotion_head(feat), self.sentiment_head(feat), self.language_head(feat)

    wrapper = _MultitaskInferenceWrapper(ref, len(emo_labels), len(sent_labels), len(lang_labels))
    state = torch_mod.load(os.path.join(ref, "multitask_weights.pt"), map_location="cpu")
    wrapper.load_state_dict(state, strict=False)
    wrapper.eval()
    return wrapper, emo_labels


def _pick_local_checkpoint() -> Optional[Tuple[str, str]]:
    paths = ModelPaths()
    configured_root = Path(paths.root).expanduser().resolve()
    default_root = _DEFAULT_MODEL_ROOT.resolve()
    candidates: List[Tuple[str, Optional[str]]] = [
        ("env:MINDCARE_URDU_XLMR_DIR", os.environ.get("MINDCARE_URDU_XLMR_DIR")),
        (
            "model_root:urdu_6emotion_verified",
            os.fspath(configured_root / "urdu_6emotion_verified"),
        ),
        (
            "repo:urdu_6emotion_verified",
            os.fspath(_DEFAULT_TRAINED_MODEL_DIR),
        ),
        ("model_root:urdu_latest", os.fspath(configured_root / "urdu_latest")),
        ("model_root:urdu_newmodel", os.fspath(configured_root / "urdu_newmodel")),
    ]
    if configured_root != default_root:
        candidates.append(
            ("model_files:urdu_latest", os.fspath(default_root / "urdu_latest"))
        )
        candidates.append(
            ("model_files:urdu_newmodel", os.fspath(default_root / "urdu_newmodel"))
        )

    # Keep compatibility with the checkpoint directory name currently used in some worktrees.
    candidates.extend([
        ("model_root:urdu_new", os.fspath(configured_root / "urdu_new")),
        ("model_files:urdu_new", os.fspath(default_root / "urdu_new")),
        ("model_root:urdu_emotion", os.fspath(configured_root / "urdu_emotion")),
        ("model_root:urdu", os.fspath(configured_root / "urdu")),
        ("model_root:text_xlmr", os.fspath(paths.text_xlmr_dir)),
    ])
    if not os.environ.get("MINDCARE_MODEL_ROOT"):
        candidates.append(("legacy", os.fspath(paths.legacy_models / "text_xlmr")))
    for origin, path in candidates:
        if not path:
            continue
        absolute = os.path.abspath(path)
        if _has_weights(absolute):
            return origin, absolute
        if origin.startswith("env:"):
            logger.warning(
                "%s=%s has no valid checkpoint files; falling through.",
                origin.split(":", 1)[1],
                absolute,
            )
    return None


def _validate_trained_checkpoint_labels(ref: str, model) -> None:
    sidecar_path = os.path.join(ref, "label_mapping.json")
    if not os.path.isfile(sidecar_path):
        return
    expected_id2label = {str(index): label for index, label in enumerate(_EXPECTED_TRAINED_LABELS)}
    expected_label2id = {label: index for index, label in enumerate(_EXPECTED_TRAINED_LABELS)}
    with open(os.path.join(ref, "config.json"), "r", encoding="utf-8") as handle:
        config = json.load(handle)
    with open(sidecar_path, "r", encoding="utf-8") as handle:
        sidecar = json.load(handle)
    sidecar_orders = {
        f"sidecar.{key}": tuple(str(label).strip().lower() for label in sidecar[key])
        for key in ("classes", "labels")
        if key in sidecar
    }
    if not sidecar_orders:
        sidecar_orders["sidecar.classes"] = ()

    def normalized_id2label(mapping: Any) -> Dict[str, str]:
        if not isinstance(mapping, dict):
            return {}
        return {str(key): str(value).strip().lower() for key, value in mapping.items()}

    def normalized_label2id(mapping: Any) -> Dict[str, int]:
        if not isinstance(mapping, dict):
            return {}
        return {str(key).strip().lower(): int(value) for key, value in mapping.items()}

    checks = {
        "config.id2label": normalized_id2label(config.get("id2label")),
        "config.label2id": normalized_label2id(config.get("label2id")),
        "sidecar.id2label": normalized_id2label(sidecar.get("id2label")),
        "sidecar.label2id": normalized_label2id(sidecar.get("label2id")),
        **sidecar_orders,
        "model.config.id2label": normalized_id2label(model.config.id2label),
        "model.config.label2id": normalized_label2id(model.config.label2id),
    }
    if model.config.num_labels != len(_EXPECTED_TRAINED_LABELS):
        raise ValueError(f"Checkpoint has {model.config.num_labels} labels; expected 6.")
    for source, mapping in checks.items():
        expected = (
            expected_id2label if source.endswith("id2label")
            else expected_label2id if source.endswith("label2id")
            else _EXPECTED_TRAINED_LABELS
        )
        if mapping != expected:
            raise ValueError(
                f"Checkpoint {source} does not match required six-label order "
                f"{list(_EXPECTED_TRAINED_LABELS)}: {mapping!r}"
            )


def _load_xlmr_urdu() -> Optional[Dict[str, Any]]:
    mode = os.environ.get("MINDCARE_URDU_MODEL_SOURCE", "auto").strip().lower()
    if mode not in {"auto", "local", "hf"}:
        raise ValueError("MINDCARE_URDU_MODEL_SOURCE must be 'auto', 'local', or 'hf'.")

    local = _pick_local_checkpoint() if mode in {"auto", "local"} else None
    revision: Optional[str] = None
    if local:
        origin, ref = local
        is_local, local_only = True, True
    elif mode == "local":
        logger.error("MINDCARE_URDU_MODEL_SOURCE=local but no local Urdu checkpoint was found.")
        return None
    else:
        origin = "huggingface"
        ref = (os.environ.get("MINDCARE_URDU_HF_MODEL") or _DEFAULT_HF_MODEL).strip()
        is_local = False
        allow_download = os.environ.get("MINDCARE_URDU_ALLOW_HF_DOWNLOAD")
        local_only = allow_download is not None and not _truthy("MINDCARE_URDU_ALLOW_HF_DOWNLOAD")
        revision = os.environ.get("MINDCARE_URDU_HF_REVISION") or (
            _DEFAULT_HF_REVISION if ref.lower() == _DEFAULT_HF_MODEL.lower() else None
        )

    trust_remote_code = _truthy("MINDCARE_URDU_TRUST_REMOTE_CODE") or (
        not is_local and ref.lower() == _DEFAULT_HF_MODEL.lower()
    )

    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    kwargs: Dict[str, Any] = {"local_files_only": local_only, "trust_remote_code": trust_remote_code}
    if revision:
        kwargs["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(ref, **kwargs)
    is_multitask = is_local and _is_multitask_bundle(ref)
    if is_multitask:
        model, raw_labels = _build_multitask_inference_model(ref, torch, AutoModel)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(ref, **kwargs).to("cpu").eval()
        if is_local:
            _validate_trained_checkpoint_labels(ref, model)
        id2label = model.config.id2label
        raw_labels = [id2label.get(i, id2label.get(str(i), "")) for i in range(len(id2label))]

    explicit_map = None
    temperature = 1.0
    if is_local:
        label_map_path = os.path.join(ref, "label_map.json")
        if os.path.isfile(label_map_path):
            with open(label_map_path, "r", encoding="utf-8") as handle:
                explicit_map = json.load(handle)
        calibration_path = os.path.join(ref, "calibration.json")
        if os.path.isfile(calibration_path):
            try:
                with open(calibration_path, "r", encoding="utf-8") as handle:
                    temperature = bounded_temperature(json.load(handle).get("temperature", 1.0))
            except (OSError, ValueError, TypeError):
                temperature = 1.0
    override = os.environ.get("MINDCARE_URDU_TEMPERATURE")
    if override:
        temperature = bounded_temperature(override, default=temperature)

    native_labels, label_map = _resolve_label_map(
        raw_labels,
        explicit=explicit_map,
        allow_documented_hf_order=(not is_local and ref.lower().endswith("roman-urdu-emotion-xlmr-v2")),
    )
    xlmr: Dict[str, Any] = {
        "tokenizer": tokenizer,
        "model": model,
        "is_multitask": is_multitask,
        "multi_label": (
            not is_multitask
            and getattr(getattr(model, "config", None), "problem_type", None)
            == "multi_label_classification"
        ),
        "max_length": int(
            getattr(getattr(model, "config", None), "mindcare_max_length", _MAX_TOKENS)
        ),
        "temperature": temperature,
        "native_labels": native_labels,
        "label_map": label_map,
        "labels": list(_MINDCARE_EMOTIONS),
        "torch": torch,
        "source": {
            "origin": origin,
            "ref": ref,
            "is_multitask": is_multitask,
            "revision": revision,
            "trust_remote_code": trust_remote_code,
        },
    }
    xlmr["direction_check"] = _verify_label_direction(xlmr)
    logger.info(
        "Urdu emotion model ready: %s labels=%s direction=%s",
        xlmr["source"],
        label_map,
        xlmr["direction_check"],
    )
    return xlmr


def _get_xlmr_urdu() -> Optional[Dict[str, Any]]:
    global _XLMR_URDU_LOADED, _XLMR_URDU
    if _XLMR_URDU_LOADED:
        return _XLMR_URDU

    with _XLMR_URDU_LOCK:
        if _XLMR_URDU_LOADED:
            return _XLMR_URDU
        try:
            _XLMR_URDU = _load_xlmr_urdu()
        except (ImportError, OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
            _XLMR_URDU = None
            logger.exception("Could not load the Urdu emotion model: %s", exc)
        _XLMR_URDU_LOADED = True
        return _XLMR_URDU


def _compute_word_attributions(
    text: str, base_probs: Dict[str, float], target_emotion: str
) -> Dict[str, Any]:
    matches = list(_XAI_WORD_RE.finditer(text))
    if not matches:
        return {
            "attended_words": [],
            "discarded_words": [],
            "word_probabilities": [],
            "word_attributions": [],
            "semantic_weight_summary": {
                "total_positive_support_weight": 0.0,
                "total_negative_dampening_weight": 0.0,
                "net_semantic_distress_weight": 0.0,
            },
        }

    xlmr = _XLMR_URDU if _XLMR_URDU_LOADED else None
    if xlmr is None or target_emotion not in _MINDCARE_EMOTIONS:
        return {
            "attended_words": [],
            "discarded_words": [],
            "word_probabilities": [],
            "word_attributions": [],
            "semantic_weight_summary": {
                "total_positive_support_weight": 0.0,
                "total_negative_dampening_weight": 0.0,
                "net_semantic_distress_weight": 0.0,
            },
        }

    words = [match.group(0) for match in matches]
    leave_one_out = [
        re.sub(r"\s+", " ", text[:match.start()] + " " + text[match.end():]).strip()
        for match in matches
    ]
    try:
        combined_texts = words + leave_one_out
        folded_rows: List[Dict[str, float]] = []
        for start in range(0, len(combined_texts), 16):
            batch_logits = _predict_logits(xlmr, combined_texts[start:start + 16])
            folded_rows.extend(
                _probabilities_for_logits(row, xlmr)
                for row in batch_logits
            )
    except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
        logger.warning("Model-based Urdu word attribution failed: %s", exc)
        return {
            "attended_words": [],
            "discarded_words": [],
            "word_probabilities": [],
            "word_attributions": [],
            "semantic_weight_summary": {
                "total_positive_support_weight": 0.0,
                "total_negative_dampening_weight": 0.0,
                "net_semantic_distress_weight": 0.0,
            },
        }

    standalone = folded_rows[:len(words)]
    ablated = folded_rows[len(words):]
    baseline_distress = sum(float(base_probs.get(label, 0.0)) for label in _DISTRESS_EMOTIONS)
    word_probabilities = [
        {"word": word, "probabilities": probs}
        for word, probs in zip(words, standalone)
    ]
    word_attributions = []
    for word, removed_probs in zip(words, ablated):
        delta_distress = baseline_distress - sum(
            float(removed_probs.get(label, 0.0)) for label in _DISTRESS_EMOTIONS
        )
        delta_target = float(base_probs.get(target_emotion, 0.0)) - float(
            removed_probs.get(target_emotion, 0.0)
        )
        word_attributions.append({
            "word": word,
            "delta_distress": delta_distress,
            "delta_target_class": delta_target,
            "target_class": target_emotion,
            "role": "supports_distress" if delta_distress > 0 else "dampens_distress",
        })

    deltas = [item["delta_distress"] for item in word_attributions]
    positive_weight = float(sum(max(value, 0.0) for value in deltas))
    negative_weight = float(sum(min(value, 0.0) for value in deltas))
    summary = {
        "total_positive_support_weight": positive_weight,
        "total_negative_dampening_weight": negative_weight,
        "net_semantic_distress_weight": positive_weight + negative_weight,
        "full_sentence_distress_probability": baseline_distress,
        "full_sentence_target_probability": float(base_probs.get(target_emotion, 0.0)),
        "target_class": target_emotion,
    }

    attended = [
        {
            "word": item["word"],
            "weight": round(item["delta_target_class"], 4),
            "role": "amplifies" if item["delta_target_class"] > 0 else "opposes",
        }
        for item in sorted(
            word_attributions,
            key=lambda row: abs(row["delta_target_class"]),
            reverse=True,
        )[:6]
    ][:6]
    return {
        "attended_words": attended,
        "discarded_words": [],
        "word_probabilities": word_probabilities,
        "word_attributions": word_attributions,
        "semantic_weight_summary": summary,
    }


# ── Character & Script Patterns ──────────────────────────────────────────────
_URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_WORD_RE = re.compile(r"\b[a-zA-Z]+\b")
_ENGLISH_CHAR_NGRAMS = (
    "the", "ing", "ion", "and", "ent", "her", "for", "tha", "ere", "ter",
    "lec", "ect", "ctu", "tur", "ure", "sta", "tar", "art", "rts", "thi",
    "his", "aft", "fte", "ern", "rno", "noo", "oon", "cal", "alm", "fee",
    "eel", "foc", "ocu", "cus", "use", "sed", "day",
)

_ROMAN_URDU_MARKERS = {
    "mein", "main", "mujhe", "mera", "meri", "mere", "hum", "humein", "hamara",
    "hai", "hain", "tha", "thi", "the", "nahi", "nahin", "nhi", "bohat", "boht",
    "bht", "bohot", "zyada", "zada", "kam", "kuch", "koi", "dil", "dimagh",
    "udaas", "udasi", "khush", "khushi", "pareshan", "pareshani", "gussa",
    "darr", "khauf", "dard", "takleef", "rona", "roti", "aansu", "sukoon",
    "khatam", "zindagi", "marna", "jeena", "theek", "acha", "bura", "yar",
    "ma", "hu", "chahta", "chahti", "chalaang", "ghar", "kya", "karunga",
    "gayi", "gaya", "neend",
    # common function words / chat spellings that were missing (Roman Urdu has no standard spelling)
    "hun", "hoon", "aur", "raha", "rahi", "rahe", "lagta", "lagti", "kyun", "kyu", "lekin",
    "magar", "abhi", "phir", "sirf", "liye", "mujhy", "mjhe", "tumhe", "aap", "apna", "apni",
    "bahut", "soch", "kiya", "kia", "hota", "hoti", "hua", "hui", "karna", "karo", "bhi",
    "ko", "se", "ka", "ki", "ke", "ne", "wala", "wali", "mat", "sab", "bojh", "khudkushi",
    "merey", "ni", "karney", "hujayga",
}
# Words that are ALSO ordinary English. They never count towards Roman Urdu detection, otherwise English such as
# "the end", "main street" or "the truth about the matter" is routed to the Urdu engine.
_ROMAN_URDU_AMBIGUOUS = {"the", "main", "ma", "mat", "kam", "hum", "bas", "par", "ab", "ho", "sab", "ne", "se", "ko"}
_ROMAN_URDU_STRONG_MARKERS = {
    "hai", "hain", "mujhe", "merey", "mujhy", "mjhe", "kuch", "nahi", "nahin", "nhi",
    "ni", "raha", "rahi", "gaya", "gayi", "kya", "kyun", "kyu", "bohat", "bohot",
    "dil", "karney", "hujayga", "udaas", "pareshan", "gussa", "khush", "hun", "theek",
}

_URDU_CRISIS_RE = re.compile(
    r"(خود\s*کشی"
    r"|اپنی\s+جان\s+(?:لے|دے|دینا|لوں|دوں)"
    r"|مرنا\s+چاہت[ای]\s+ہوں"
    r"|مر\s*جانا\s+چاہت[ای]"
    r"|جینا\s+نہیں\s+چاہت[ای]"
    r"|زندہ\s+نہیں\s+رہنا\s+چاہت[ای]"
    r"|زندگی\s+ختم\s+کر"
    r"|اپنے\s+آپ\s+کو\s+(?:ختم|نقصان|زخمی)"
    r"|خود\s+کو\s+(?:ختم|نقصان|مار))"
)

_ROMAN_URDU_CRISIS_RE = re.compile(
    r"\b("
    r"khud[\s-]?kushi|khudkushi"
    r"|marna\s+chaht[ai]\s+ho?n?"
    r"|mar\s+jana\s+chaht[ai]"
    r"|jeena\s+nahi\s+chaht[ai]"
    r"|zinda\s+nahi\s+rehna\s+chaht[ai]"
    r"|jaan\s+de\s+d(?:e|u)n?"
    r"|apni\s+jaan\s+(?:le|de)\s*(?:l[ou]n|d[ou]n)?"
    r"|zindagi\s+khatam\s+kar"
    r"|apne\s+aap\s+ko\s+(?:khatam|nuqsan|zakhm[iy])"
    r"|khud\s+ko\s+(?:khatam|nuqsan)"
    r")\b",
    re.IGNORECASE,
)

URDU_SAFETY_NOTICE = (
    "اگر آپ خود کو نقصان پہنچانے یا زندگی ختم کرنے کے بارے میں سوچ رہے ہیں، "
    "تو براہ کرم فوری طور پر مدد حاصل کریں: پاکستان میں مفت ہیلپ لائن Umang پر رابطہ کریں "
    "(0317-4288665 / 0311-7786264) یا findahelpline.com پر رجوع کریں۔ آپ اکیلے نہیں ہیں، "
    "اور کسی بااعتماد انسان سے بات کرنا آپ کی مدد کر سکتا ہے۔"
)


_ENGLISH_COMMON_WORDS = {
    "i", "me", "my", "mine", "myself", "you", "your", "we", "our", "they", "their", "it", "its",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "a", "an", "the", "and", "or", "but", "not", "no", "yes", "if", "so", "because", "when", "while",
    "in", "on", "at", "to", "for", "of", "with", "from", "by", "about", "into", "over", "after",
    "this", "that", "these", "those", "here", "there", "very", "really", "too", "so", "just",
    "good", "great", "lovely", "nice", "happy", "sad", "angry", "anxious", "worried", "stressed",
    "tired", "fine", "okay", "ok", "bad", "hard", "day", "today", "night", "week", "feel", "feeling",
    "felt", "want", "need", "like", "love", "hate", "hope", "help", "work", "study", "sleep",
}

def detect_text_language(text: str) -> Dict[str, Any]:
    """Detect script/language conservatively; callers still run the multilingual classifier."""
    if not isinstance(text, str) or not text.strip():
        return {
            "language": "code_switched_or_roman_urdu",
            "language_name": "Ambiguous or code-switched",
            "language_confidence": 0.0,
            "language_source": "fallback",
        }

    has_urdu = bool(_URDU_SCRIPT_RE.search(text))
    latin_words = [word.lower() for word in _LATIN_WORD_RE.findall(text)]
    if has_urdu:
        mixed = bool(latin_words)
        return {
            "language": "code_switched_or_roman_urdu" if mixed else "ur",
            "language_name": "Code-switched / Urdu" if mixed else "Urdu",
            "language_confidence": 1.0,
            "language_source": "unicode_script",
        }

    strong_markers = set(latin_words) & _ROMAN_URDU_STRONG_MARKERS
    known_markers = set(latin_words) & _ROMAN_URDU_MARKERS
    if strong_markers or len(known_markers - _ROMAN_URDU_AMBIGUOUS) >= 2:
        return {
            "language": "ur-Latn",
            "language_name": "Roman Urdu",
            "language_confidence": 0.85 if len(strong_markers) == 1 else 0.95,
            "language_source": "roman_urdu_markers",
        }

    try:
        from langdetect import detect_langs
        from langdetect.lang_detect_exception import LangDetectException
    except ImportError:
        detect_langs = None
        LangDetectException = ValueError
    if detect_langs is not None:
        try:
            candidates = detect_langs(text)
        except (LangDetectException, ValueError, RuntimeError):
            candidates = []
        if candidates and candidates[0].prob >= 0.85:
            code = candidates[0].lang
            if code == "en":
                return {
                    "language": "en",
                    "language_name": "English",
                    "language_confidence": float(candidates[0].prob),
                    "language_source": "langdetect",
                }

    latin_text = " ".join(latin_words)
    ngram_hits = sum(latin_text.count(ngram) for ngram in _ENGLISH_CHAR_NGRAMS)
    distinct_hits = sum(ngram in latin_text for ngram in _ENGLISH_CHAR_NGRAMS)
    if len(latin_text) >= 12 and distinct_hits >= 2 and ngram_hits / len(latin_text) >= 0.08:
        return {
            "language": "en",
            "language_name": "English",
            "language_confidence": min(0.9, 0.65 + ngram_hits / len(latin_text)),
            "language_source": "character_ngrams",
        }

    # Short/ordinary English sentences without any Roman-Urdu markers (e.g. "I had a lovely day")
    if latin_words and not known_markers:
        english_hits = sum(1 for w in latin_words if w in _ENGLISH_COMMON_WORDS)
        if english_hits >= 2 or (len(latin_words) <= 3 and english_hits >= 1):
            return {
                "language": "en",
                "language_name": "English",
                "language_confidence": min(0.9, 0.70 + 0.05 * english_hits),
                "language_source": "english_lexicon",
            }

    return {
        "language": "code_switched_or_roman_urdu",
        "language_name": "Ambiguous or code-switched",
        "language_confidence": 0.0,
        "language_source": "fallback",
    }


def is_urdu_or_roman_urdu(text: str) -> bool:
    language = detect_text_language(text)["language"]
    return language in {"ur", "ur-Latn", "code_switched_or_roman_urdu"}


def is_urdu_text(text: str) -> bool:
    return is_urdu_or_roman_urdu(text)


def check_urdu_safety(text: str) -> Tuple[bool, Optional[str]]:
    """Self-harm / crisis check for Urdu, Roman Urdu and code-switched text.

    The canonical detector (modules.safety.crisis.detect) is authoritative: it is idiom- and denial-aware and covers spelling
    variants. The legacy phrases below are kept as EXTRA recall but are run on the text with idioms and explicit denials
    blanked, so "khudkushi nahi karunga" / "خودکشی کے خیالات نہیں آتے" no longer raise an alarm while a real crisis
    phrase elsewhere in the same message still does. If the canonical detector cannot be imported the legacy check is used
    unchanged, and this function never raises."""
    if not text:
        return False, None
    s = str(text)
    hit = False
    cleaned: Optional[str] = None
    try:
        from ..safety import crisis as _crisis

        hit = bool(_crisis.detect(s).get("hit"))
        cleaned = _crisis._blank(_crisis._blank(_crisis.normalize(s), _crisis.IDIOMS), _crisis.PROTECTIVE)
    except Exception as exc:  # noqa: BLE001 - a safety check must never raise
        logger.warning("Canonical crisis detector unavailable in check_urdu_safety: %s", exc)
    if not hit:
        urdu_view = normalize_urdu_script(cleaned if cleaned is not None else s)
        roman_view = cleaned if cleaned is not None else s
        hit = bool(_URDU_CRISIS_RE.search(urdu_view) or _ROMAN_URDU_CRISIS_RE.search(roman_view))
    if hit:
        return True, URDU_SAFETY_NOTICE
    return False, None


def analyze_urdu_sentiment(text: str) -> Dict[str, Any]:
    raw = str(text).strip()
    language_detection = detect_text_language(raw)
    language_code = language_detection["language"]
    has_urdu_script = bool(_URDU_SCRIPT_RE.search(raw))
    is_urdu = language_code in {"ur", "ur-Latn", "code_switched_or_roman_urdu"}
    normalized = normalize_urdu_script(raw) if has_urdu_script else raw.lower()

    is_urgent, safety_notice = check_urdu_safety(raw)

    if has_urdu_script:
        tokens = [t.strip("،۔؟!؛:") for t in normalized.split() if t.strip("،۔؟!؛:")]
    else:
        tokens = re.findall(r"\b[a-zA-Z']+\b", normalized.lower())

    all_emotions = list(_MINDCARE_EMOTIONS)
    xlmr = _get_xlmr_urdu()
    if xlmr is None:
        raise RuntimeError("The Urdu emotion model is unavailable.")

    model_text = _prepare_model_text(raw)
    if model_text:
        token_count = len(
            xlmr["tokenizer"](model_text, add_special_tokens=True, truncation=False)["input_ids"]
        )
        logits = _predict_logits(xlmr, [model_text])[0]
    else:
        token_count = 0
        logits = np.zeros(len(xlmr["native_labels"]))
    was_truncated = token_count > int(xlmr.get("max_length", _MAX_TOKENS))

    temperature = float(xlmr["temperature"])
    calibration_function = (
        _calibrate_multilabel_logits if xlmr.get("multi_label")
        else calibrate_emotion_logits
    )
    calibrated = calibration_function(
        logits, xlmr["native_labels"], xlmr["label_map"], temperature
    )

    model_probs = calibrated["probabilities"]
    raw_xlmr_probs = calibrated["raw_probabilities"]
    prob_dict = {emotion: float(model_probs[emotion]) for emotion in all_emotions}
    sentence_texts = _split_emotion_sentences(model_text)
    sentence_probabilities = []
    if len(sentence_texts) > 1:
        sentence_logits = _predict_logits(xlmr, sentence_texts)
        sentence_probabilities = [
            _probabilities_for_logits(sentence_logits[index], xlmr)
            for index in range(len(sentence_texts))
        ]
    else:
        sentence_probabilities = [prob_dict]
    prob_dict, detected_emotions, paragraph_confidence = _aggregate_sentence_evidence(
        sentence_probabilities,
        prob_dict,
        bool(xlmr.get("multi_label")),
        [len(sentence.split()) for sentence in sentence_texts],
    )
    selected_emotion = max(_MINDCARE_EMOTIONS, key=prob_dict.get)
    confidence = round(float(max(paragraph_confidence, prob_dict[selected_emotion])), 4)
    aggregate_metrics = _uncertainty_metrics(prob_dict)
    calibrated["selected_emotion"] = selected_emotion
    calibrated["confidence"] = confidence
    calibrated["final_metrics"] = aggregate_metrics
    calibrated["uncertain"] = bool(
        aggregate_metrics["entropy_norm"] > calibrated["thresholds"]["entropy_max"]
        or aggregate_metrics["margin"] < calibrated["thresholds"]["margin_min"]
        or prob_dict[selected_emotion] < calibrated["thresholds"]["top_min"]
    )
    calibrated["confidence_level"] = (
        "low" if calibrated["uncertain"]
        else "high" if confidence >= 0.78 and aggregate_metrics["margin"] >= 0.45
        else "medium"
    )
    urdu_model_used = "mdeberta-urdu-multitask" if xlmr.get("is_multitask") else "xlm-roberta-urdu"
    fusion_branch = "multitask_model_only" if xlmr.get("is_multitask") else "xlm_roberta_model_only"

    word_attributions = _compute_word_attributions(model_text, prob_dict, selected_emotion)
    semantic_weight_summary = word_attributions.get("semantic_weight_summary", {})
    words_with_explanations = [
        {
            "word": probability_item["word"],
            "probabilities": probability_item["probabilities"],
            "contextual_delta": attribution_item["delta_target_class"],
            "delta_distress": attribution_item["delta_distress"],
            "delta_target_class": attribution_item["delta_target_class"],
        }
        for probability_item, attribution_item in zip(
            word_attributions.get("word_probabilities", []),
            word_attributions.get("word_attributions", []),
        )
    ]
    uncertainty = {
        "uncertain": calibrated["uncertain"],
        "level": calibrated["confidence_level"],
        "reasons": calibrated["reasons"],
        "entropy_norm": round(calibrated["final_metrics"]["entropy_norm"], 4),
        "margin": round(calibrated["final_metrics"]["margin"], 4),
        "raw_entropy_norm": round(calibrated["raw_metrics"]["entropy_norm"], 4),
        "raw_margin": round(calibrated["raw_metrics"]["margin"], 4),
        "happy_demoted": calibrated["happy_demoted"],
        "distress_mass": round(calibrated["distress_mass"], 4),
        "base_temperature": round(calibrated["base_temperature"], 4),
        "effective_temperature": round(calibrated["effective_temperature"], 4),
    }
    explainability = {
        **word_attributions,
        "words": words_with_explanations,
        "detected_emotions": list(detected_emotions),
        "sentence_probabilities": [
            {
                "text": sentence,
                "probabilities": probabilities,
            }
            for sentence, probabilities in zip(sentence_texts, sentence_probabilities)
        ],
        "total_positive_weight": semantic_weight_summary.get(
            "total_positive_support_weight", 0.0
        ),
        "total_negative_weight": semantic_weight_summary.get(
            "total_negative_dampening_weight", 0.0
        ),
        "net_semantic_weight": semantic_weight_summary.get(
            "net_semantic_distress_weight", 0.0
        ),
        "confidence_trace": {
            "raw_xlmr_probs": {emotion: round(v, 4) for emotion, v in raw_xlmr_probs.items()},
            "raw_selected_emotion": calibrated["raw_selected_emotion"],
            "temperature": temperature,
            "rule_probs": None,
            "fusion_branch": fusion_branch,
            "final_probs": dict(prob_dict),
            "final_confidence": confidence,
            "uncertainty": dict(uncertainty),
        },
    }

    pos_score = prob_dict["happy"]
    neg_score = prob_dict["sad"] + prob_dict["angry"] + prob_dict["anxious"] + prob_dict["frustrated"]
    if selected_emotion == "normal" and not is_urgent and neg_score < 0.6:
        sentiment = "neutral"
        sentiment_score = 0.0
    elif pos_score > neg_score + 0.10:
        sentiment = "positive"
        sentiment_score = round(pos_score - neg_score, 3)
    elif neg_score > pos_score + 0.10:
        sentiment = "negative"
        sentiment_score = round(pos_score - neg_score, 3)
    else:
        sentiment = "neutral"
        sentiment_score = 0.0

    dep_score = min(0.98, prob_dict["sad"] * 1.3 + (0.3 if is_urgent else 0.0))
    anx_score = min(0.95, prob_dict["anxious"] * 1.2 + prob_dict["frustrated"] * 0.3)
    ptsd_score = min(0.92, (prob_dict["anxious"] + prob_dict["sad"]) * 0.55 + (0.4 if is_urgent else 0.0))
    bipolar_score = min(0.85, (prob_dict["happy"] * prob_dict["angry"]) * 2.0 + prob_dict["frustrated"] * 0.4)

    disorder_probabilities = {
        "adhd": round(min(0.85, prob_dict["frustrated"] * 0.6 + 0.05), 3),
        "anxiety_disorder": round(anx_score, 3),
        "aspergers": 0.04,
        "bipolar": round(bipolar_score, 3),
        "bpd": round(min(0.90, (prob_dict["sad"] + prob_dict["angry"]) * 0.45), 3),
        "depression": round(dep_score, 3),
        "ocd": round(min(0.80, prob_dict["anxious"] * 0.5 + 0.05), 3),
        "ptsd": round(ptsd_score, 3),
        "schizophrenia": round(min(0.70, (prob_dict["anxious"] + (0.3 if is_urgent else 0.0)) * 0.4), 3),
    }

    top_name = max(disorder_probabilities, key=disorder_probabilities.get)
    top_prob = disorder_probabilities[top_name]
    top_disorder = {"name": top_name, "probability": top_prob} if top_prob >= 0.50 else None

    if is_urgent:
        recs = {
            "title": "فوری مدد اور معاونت (Urgent Support)",
            "urgent": True,
            "consolation": "آپ کا تحفظ اور زندگی بے حد قیمتی ہے۔ اس مشکل گھڑی میں اکیلے نہ رہیں، ہمدرد افراد اور ماہرین آپ کی مدد کے لیے موجود ہیں۔",
            "steps": [
                "پاکستان میں مفت مینٹل ہیلتھ ہیلپ لائن Umang پر کال کریں: 0317-4288665",
                "اپنے کسی بااعتماد دوست، بہن بھائی یا والدین سے فوری بات کریں۔",
                "قریبی ہسپتال یا کلینک کے شعبہ ایمرجنسی سے رابطہ کریں۔",
                "اگر آپ بیرون ملک ہیں تو findahelpline.com پر اپنے ملک کی فری کرائسز سروس منتخب کریں۔",
            ],
        }
    elif selected_emotion in ("sad", "anxious", "frustrated"):
        recs = {
            "title": "ذہنی سکون اور بحالی کے اقدامات (Self-Care & Calm)",
            "urgent": False,
            "consolation": "ذہنی تناؤ یا اداسی کا احساس وقتی ہو سکتا ہے۔ اپنے آپ پر سختی نہ کریں اور آرام کو ترجیح دیں۔",
            "steps": [
                "گہری سانس لینے کی مشق (Deep Breathing): 4 سیکنڈ اندر، 4 سیکنڈ روکیں، اور 4 سیکنڈ باہر نکالیں۔",
                "کسی اچھے دوست یا قریبی ساتھی سے دل کی بات شیئر کریں۔",
                "روزانہ 20 منٹ کھلی ہوا میں چہل قدمی کریں اور نیند کا خیال رکھیں۔",
                "اگر اداسی طویل عرصے سے برقرار ہے تو مستند کونسلر یا سائیکالوجسٹ سے مشورہ لیں۔",
            ],
        }
    elif selected_emotion == "angry":
        recs = {
            "title": "غصے پر قابو اور جذباتی توازن (Emotional Regulation)",
            "urgent": False,
            "consolation": "غصہ ایک فطری جذبہ ہے، مگر اس کا مثبت طریقے سے اظہار آپ کی ذہنی صحت کو بہتر بناتا ہے۔",
            "steps": [
                "فوری ردعمل دینے سے گریز کریں اور 10 تک گنتی گن کر گہرا سانس لیں۔",
                "ٹھنڈا پانی پیئیں اور تھوڑی دیر کے لیے ماحول کو تبدیل کریں۔",
                "اپنے جذبات کو ڈائری میں لکھ کر باہر نکالیں۔",
            ],
        }
    else:
        recs = {
            "title": "مثبت توانائی اور توازن (Healthy Mindset)",
            "urgent": False,
            "consolation": "ماشاءاللہ آپ کا ذہنی مزاج مثبت اور متوازن نظر آ رہا ہے۔ اس کیفیت کو برقرار رکھیں۔",
            "steps": [
                "اپنی صحت بخش عادات، شکر گزاری اور معمولات کو جاری رکھیں۔",
                "دوسروں کے ساتھ خوشیاں بانٹیں اور ان کی ہمت بندھائیں۔",
            ],
        }

    emotion_styles = {
        "happy": {"icon": "😊", "color": "#22C55E"},
        "sad": {"icon": "😢", "color": "#3B82F6"},
        "angry": {"icon": "😠", "color": "#EF4444"},
        "anxious": {"icon": "😰", "color": "#A78BFA"},
        "frustrated": {"icon": "😤", "color": "#F97316"},
        "normal": {"icon": "😐", "color": "#64748B"},
    }
    style = emotion_styles.get(selected_emotion, {"icon": "🙂", "color": "#94A3B8"})

    return {
        "input_text": raw,
        "clean_text": normalized,
        "model_input": model_text,
        "clean_tokens": tokens,
        "token_ids": [1] * min(len(tokens), 50),
        "padded_length": 50,
        "truncated": was_truncated,
        "language": language_code,
        "language_name": language_detection["language_name"],
        "language_confidence": language_detection["language_confidence"],
        "language_source": language_detection["language_source"],
        "selected_emotion": selected_emotion,
        "emotion": selected_emotion,
        "raw_selected_emotion": calibrated["raw_selected_emotion"],
        "emotion_confidence": confidence,
        "confidence": confidence,
        "confidence_level": calibrated["confidence_level"],
        "uncertain": calibrated["uncertain"],
        "uncertainty": uncertainty,
        "sentiment": sentiment,
        "sentiment_score": sentiment_score,
        "icon": style["icon"],
        "color": style["color"],
        "emotion_probabilities": prob_dict,
        "detected_emotions": list(detected_emotions),
        "multi_label": bool(xlmr.get("multi_label")),
        "disorder_probabilities": disorder_probabilities,
        "trained_disorders": ["adhd", "aspergers", "depression", "ocd", "ptsd"],
        "untrained_disorders": ["anxiety_disorder", "bipolar", "bpd", "schizophrenia"],
        "top_disorder": top_disorder,
        "urgent": is_urgent,
        "safety_notice": safety_notice,
        "recommendations": recs,
        "model_used": "Urdu NLP Multilingual Emotion Engine",
        "urdu_model_used": urdu_model_used,
        "model_source": dict(xlmr["source"]),
        "label_mapping": {
            "native_labels": list(xlmr["native_labels"]),
            "to_mindcare": dict(xlmr["label_map"]),
        },
        "explainability": explainability,
        "is_urdu": is_urdu,
    }


def _verification_main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Verify the Urdu emotion model and its calibration.")
    parser.add_argument("texts", nargs="*", help="Sentences to test.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    xlmr = _get_xlmr_urdu()
    if xlmr is None:
        print("MODEL UNAVAILABLE: see the log above.")
        return 1

    print("checkpoint      :", json.dumps(xlmr["source"]))
    print("temperature     :", xlmr["temperature"])
    print("direction check :", json.dumps(xlmr["direction_check"]))
    print("raw id2label -> MindCare emotion")
    for index, name in enumerate(xlmr["native_labels"]):
        print(f"  {index}: {name:<12} -> {xlmr['label_map'][name]}")

    for text in (args.texts or list(_VERIFICATION_TEXTS)):
        model_text = _prepare_model_text(text)
        logits = _predict_logits(xlmr, [model_text])[0]
        native = _softmax(logits, xlmr["temperature"])
        calibrated = calibrate_emotion_logits(
            logits, xlmr["native_labels"], xlmr["label_map"], xlmr["temperature"]
        )
        diagnostics = _compute_word_attributions(
            model_text,
            calibrated["probabilities"],
            calibrated["selected_emotion"],
        )
        print("\n" + "=" * 72)
        print("input (json)    :", json.dumps(text))
        print("model input     :", json.dumps(model_text))
        print("native probabilities:", {n: round(float(p), 4) for n, p in zip(xlmr["native_labels"], native)})
        print("calibrated probs    :", {k: round(v, 4) for k, v in calibrated["probabilities"].items()})
        print(
            f"raw top = {calibrated['raw_selected_emotion']} -> final = {calibrated['selected_emotion']} "
            f"confidence = {calibrated['confidence']:.4f} ({calibrated['confidence_level']}) "
            f"uncertain = {calibrated['uncertain']} reasons = {calibrated['reasons']}"
        )
        print("word-level probabilities and contextual contributions:")
        for item, attribution in zip(
            diagnostics["word_probabilities"],
            diagnostics["word_attributions"],
        ):
            print(
                f"  {item['word']}: P={json.dumps(item['probabilities'], ensure_ascii=False)} "
                f"delta_distress={attribution['delta_distress']:+.5f} "
                f"delta_target_class={attribution['delta_target_class']:+.5f}"
            )
        totals = diagnostics["semantic_weight_summary"]
        print(f"Total Positive/Support Weight: {totals['total_positive_support_weight']:+.5f}")
        print(f"Total Negative/Dampening Weight: {totals['total_negative_dampening_weight']:+.5f}")
        print(f"Net Semantic Distress Weight: {totals['net_semantic_distress_weight']:+.5f}")
        print("Full-sentence class probabilities:", json.dumps(calibrated["probabilities"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_verification_main())
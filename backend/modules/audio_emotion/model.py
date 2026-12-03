"""
modules/audio_emotion/model.py — Language-routed Speech Emotion Recognition (4 classes: happy, neutral, sad, angry).

WHY URDU PREDICTIONS WERE "RANDOM"
-----------------------------------
The last-resort fallback was an ENGLISH RAVDESS-trained wav2vec2 head, silently used for Urdu clips whenever no Urdu
checkpoint loaded. English SER on Urdu phonetics is close to chance. Dedicated language checkpoints are preferred:
    urdu    : model_files/audio/urdu_ser_mindcare or an explicitly configured local checkpoint
    english : model_files/audio/backbone or a cached English model
Direct calls with no checkpoint return status="language_not_supported" and descriptive acoustic measurements.
The public predictor separately retries with cached English SER plus acoustic prosody as a graceful fallback.

LABEL SAFETY: checkpoint label names are normalised through _LABEL_ALIASES (anger->angry, joy->happy ...). Generic
names (LABEL_0...) raise AudioLabelError unless MINDCARE_AUDIO_LABEL_ORDER gives the TRUE training order, because a
wrong guess silently swaps classes (the audio equivalent of 'happy face -> sad').
"""
import json
import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional

import numpy as np

from .config import (
    ALLOW_MODEL_DOWNLOAD, AUDIO_EMOTION_MODEL_ID, AUDIO_LABEL_ORDER_OVERRIDE, DISABLE_MINDCARE_SER, EMOTION_TEMPERATURE,
    ENGLISH_SER_HUB_ID, ENGLISH_SER_LOCAL_DIR, HF_CACHE_DIR, NEURAL_CHUNK_SEC, SUPPORTED_SER_LANGUAGES, TARGET_SAMPLE_RATE,
    URDU_SER_LOCAL_DIR, URDU_SER_MINDCARE_DIR,
)
try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file
from .waveform_tone import TARGET_4_CLASSES, classify_waveform_tone

logger = logging.getLogger("mindcare.audio_emotion.model")

_LABEL_ALIASES = {
    "anger": "angry", "angry": "angry", "joy": "happy", "happiness": "happy", "happy": "happy",
    "sadness": "sad", "sad": "sad", "fear": "fearful", "fearful": "fearful", "surprise": "surprised",
    "surprised": "surprised", "disgust": "disgust", "neutral": "neutral", "calm": "calm", "boredom": "calm",
    "anxious": "anxious", "anxiety": "anxious",          # MindCare 6-class model (see semantic_fusion.SIX)
}


class AudioLabelError(RuntimeError):
    pass


_states: Dict[str, dict] = {}
_failed: Dict[str, str] = {}
_locks = {l: threading.Lock() for l in SUPPORTED_SER_LANGUAGES}


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _normalize_language(language: str) -> str:
    normalized = language.strip().lower()
    return "urdu" if normalized == "ur" else normalized


def _has_hf_weights(p: str) -> bool:
    return is_nonempty_file(os.path.join(p, "config.json")) and (
        is_nonempty_file(os.path.join(p, "model.safetensors"))
        or is_nonempty_file(os.path.join(p, "pytorch_model.bin"))
    )


def _names_from(id2label: Dict) -> List[str]:
    n = len(id2label)
    names = [str(id2label[i] if i in id2label else id2label[str(i)]).lower() for i in range(n)]
    if AUDIO_LABEL_ORDER_OVERRIDE:
        names = [s.strip().lower() for s in AUDIO_LABEL_ORDER_OVERRIDE.split(",")]
        if len(names) != n:
            raise AudioLabelError(f"MINDCARE_AUDIO_LABEL_ORDER has {len(names)} names; model has {n} outputs.")
    elif any(re.fullmatch(r"label_\d+", x) for x in names):
        raise AudioLabelError("Checkpoint labels are generic (LABEL_0...). Set MINDCARE_AUDIO_LABEL_ORDER to the exact "
                              "order used in training, e.g. 'anger,disgust,fear,joy,neutral,sadness,surprise'.")
    return names


def _load_hf(source: str, **kw) -> dict:
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
    dev = _device()
    try:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(source, **kw)
    except Exception:
        fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=TARGET_SAMPLE_RATE, padding_value=0.0,
                                      do_normalize=True, return_attention_mask=False)
    m = Wav2Vec2ForSequenceClassification.from_pretrained(source, **kw).to(dev).eval()
    names = _names_from(m.config.id2label)
    return {"model": m, "fe": fe, "device": dev, "source": source, "custom": False, "names": names}


def _checkpoint_labels(checkpoint: dict) -> Optional[List[str]]:
    for key in ("id2label", "labels", "canonical_labels"):
        labels = checkpoint.get(key)
        if isinstance(labels, dict):
            if all(str(k).isdigit() for k in labels):
                labels = [labels[k] if k in labels else labels[str(k)] for k in range(len(labels))]
            elif all(isinstance(v, int) for v in labels.values()):
                labels = [name for name, _ in sorted(labels.items(), key=lambda item: item[1])]
            else:
                continue
        if isinstance(labels, (list, tuple)) and labels:
            return [str(label) for label in labels]
    return None


def _load_urdu_checkpoint(directory: str) -> dict:
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

    checkpoint_path = os.path.join(directory, "checkpoint_best.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Urdu SER checkpoint is not a mapping: {checkpoint_path}")
    state = next((checkpoint.get(key) for key in ("model_state_dict", "state_dict", "model_state")
                  if isinstance(checkpoint.get(key), dict)), None)
    if state is None:
        raise RuntimeError(f"Urdu SER checkpoint has no model_state_dict/state_dict: {checkpoint_path}")

    backbone_directory = os.path.abspath(ENGLISH_SER_LOCAL_DIR)
    config = Wav2Vec2Config.from_pretrained(backbone_directory, local_files_only=True)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(backbone_directory, local_files_only=True)
    labels = _checkpoint_labels(checkpoint)
    conv_layers = []
    for key, tensor in state.items():
        match = re.fullmatch(r"wav2vec2\.feature_extractor\.conv_layers\.(\d+)\.conv\.weight", key)
        if match:
            conv_layers.append((int(match.group(1)), tensor))
    conv_layers.sort(key=lambda item: item[0])
    hidden = state.get("wav2vec2.feature_projection.projection.weight")
    classifier = state.get("classifier.weight")
    if not conv_layers or hidden is None or classifier is None:
        raise RuntimeError(f"Urdu SER checkpoint has an unsupported Wav2Vec2 state layout: {checkpoint_path}")
    if [index for index, _ in conv_layers] != list(range(len(conv_layers))):
        raise RuntimeError(f"Urdu SER checkpoint has non-contiguous feature-extractor layers: {checkpoint_path}")

    num_labels = int(classifier.shape[0])
    if labels is not None and len(labels) != num_labels:
        raise AudioLabelError(f"Urdu checkpoint has {len(labels)} labels but its classifier has {num_labels} outputs.")
    if labels is None:
        labels = [f"LABEL_{i}" for i in range(num_labels)]
    config.num_labels = num_labels
    config.id2label = {i: label for i, label in enumerate(labels)}
    config.label2id = {label: i for i, label in config.id2label.items()}

    config.hidden_size = int(hidden.shape[0])
    config.num_hidden_layers = 1 + max(
        int(match.group(1)) for key in state
        if (match := re.fullmatch(r"wav2vec2\.encoder\.layers\.(\d+)\..+", key))
    )
    if config.hidden_size % 64:
        raise RuntimeError(f"Unsupported Urdu SER hidden size {config.hidden_size}; expected 64-wide attention heads.")
    # This checkpoint has no config.json; Wav2Vec2 uses 64-dimensional attention heads.
    config.num_attention_heads = config.hidden_size // 64
    config.intermediate_size = int(state["wav2vec2.encoder.layers.0.feed_forward.intermediate_dense.weight"].shape[0])
    config.num_feat_extract_layers = len(conv_layers)
    config.conv_dim = [int(tensor.shape[0]) for _, tensor in conv_layers]
    config.conv_kernel = [int(tensor.shape[2]) for _, tensor in conv_layers]
    config.conv_bias = any(
        re.fullmatch(r"wav2vec2\.feature_extractor\.conv_layers\.\d+\.conv\.bias", key) for key in state
    )
    normalized_layers = {
        int(match.group(1)) for key in state
        if (match := re.fullmatch(
            r"wav2vec2\.feature_extractor\.conv_layers\.(\d+)\.(?:layer_norm|group_norm)\.weight", key
        ))
    }
    if normalized_layers == set(range(len(conv_layers))):
        config.feat_extract_norm = "layer"
    elif normalized_layers == {0}:
        config.feat_extract_norm = "group"
    else:
        raise RuntimeError(f"Unsupported Urdu SER feature-extractor normalization layout: {checkpoint_path}")
    if "projector.weight" in state:
        config.classifier_proj_size = int(state["projector.weight"].shape[0])

    model = Wav2Vec2ForSequenceClassification(config)
    model.load_state_dict(state)
    dev = _device()
    model = model.to(dev).eval()
    return {"model": model, "fe": fe, "device": dev, "source": checkpoint_path,
            "custom": False, "names": _names_from(config.id2label)}


def _mindcare_model_dir() -> str:
    if "MINDCARE_URDU_SER_MINDCARE_DIR" in os.environ:
        return URDU_SER_MINDCARE_DIR
    if _has_hf_weights(URDU_SER_MINDCARE_DIR):
        return URDU_SER_MINDCARE_DIR
    if os.environ.get("MINDCARE_MODEL_ROOT"):
        return URDU_SER_MINDCARE_DIR
    legacy_dir = os.fspath(ModelPaths().legacy_models / "urdu_ser_mindcare")
    if _has_hf_weights(legacy_dir):
        return legacy_dir
    return URDU_SER_MINDCARE_DIR


def mindcare_ser_present() -> bool:
    """True if the repository's MindCare Urdu SER folder holds fine-tuned Hugging Face weights."""
    return (not DISABLE_MINDCARE_SER) and _has_hf_weights(_mindcare_model_dir())


def _load_mindcare_ser(directory: str) -> dict:
    """Load the fine-tuned MindCare Urdu SER fully OFFLINE (AutoModelForAudioClassification + AutoFeatureExtractor,
    local_files_only=True). Its labels must map 1:1 onto sad/anxious/angry/happy/neutral/surprise or it is rejected."""
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    from .semantic_fusion import resolve_mindcare_labels

    fe = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
    model = AutoModelForAudioClassification.from_pretrained(directory, local_files_only=True)
    names = resolve_mindcare_labels(model.config.id2label, directory)      # raises MindCareLabelError on any mismatch
    dev = _device()
    model = model.to(dev).eval()
    half = dev.type == "cuda"
    if half:                                       # fp16 residency on the 6 GB GPU; shared with inference.SERBackend
        model = model.half()
    return {"model": model, "fe": fe, "device": dev, "source": f"urdu_ser_mindcare:{directory}",
            "custom": False, "names": names, "six_class": True, "half": half}


_mindcare_state: Optional[dict] = None
_mindcare_error: Optional[str] = None
_mindcare_lock = threading.Lock()


def _get_mindcare_state() -> Optional[dict]:
    """Load-once cache for the MindCare checkpoint. Success AND failure are each evaluated exactly once, so an unusable
    folder costs one warning (not one per request) and never blocks the fallback checkpoints."""
    global _mindcare_state, _mindcare_error
    if not mindcare_ser_present():
        return None
    if _mindcare_state is not None:
        return _mindcare_state
    if _mindcare_error is not None:
        return None
    with _mindcare_lock:
        if _mindcare_state is not None:
            return _mindcare_state
        if _mindcare_error is not None:
            return None
        try:
            model_dir = _mindcare_model_dir()
            if model_dir != URDU_SER_MINDCARE_DIR:
                logger.warning("MindCare Urdu SER is using the legacy model directory %s", model_dir)
            _mindcare_state = _load_mindcare_ser(model_dir)
            logger.info("MindCare Urdu SER loaded from %s labels=%s", model_dir, _mindcare_state["names"])
        except Exception as exc:
            _mindcare_error = str(exc)
            logger.warning("MindCare Urdu SER at %s is unusable (%s); falling back to the previous Urdu checkpoints.",
                           _mindcare_model_dir(), exc)
    return _mindcare_state


def mindcare_ser_ready() -> bool:
    """True only if the MindCare 6-class checkpoint exists AND loaded with fully aligned labels."""
    return _get_mindcare_state() is not None


def _load_legacy_english(d: str) -> Optional[dict]:
    f = os.path.join(d, "model.safetensors")
    if not is_nonempty_file(f):
        return None
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
    dev = _device()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(d, local_files_only=True)
    base = Wav2Vec2Model.from_pretrained(d, local_files_only=True).to(dev).eval()

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense, self.output = nn.Linear(1024, 1024), nn.Linear(1024, 8)

        def forward(self, x):
            return self.output(torch.tanh(self.dense(x)))
    head = Head().to(dev).eval()
    with safe_open(f, framework="pt") as sf_:
        for mod, k in ((head.dense, "classifier.dense"), (head.output, "classifier.output")):
            mod.weight.data.copy_(sf_.get_tensor(k + ".weight"))
            mod.bias.data.copy_(sf_.get_tensor(k + ".bias"))
    names = ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]

    def run(x):
        with torch.no_grad():
            return head(base(input_values=x).last_hidden_state.mean(dim=1))
    return {"model": run, "fe": fe, "device": dev, "source": f"legacy_english:{d}", "custom": True, "names": names}


def _try_load(lang: str, local_only: bool = False) -> Optional[dict]:
    kw_cache = dict(cache_dir=HF_CACHE_DIR, local_files_only=local_only or not ALLOW_MODEL_DOWNLOAD)
    if lang == "urdu":
        mindcare = _get_mindcare_state()                            # 1st choice: the fine-tuned MindCare checkpoint
        if mindcare is not None:
            return mindcare
        d = os.path.abspath(URDU_SER_LOCAL_DIR)
        checkpoint_path = os.path.join(d, "checkpoint_best.pt")
        if is_nonempty_file(checkpoint_path):
            try:
                return _load_urdu_checkpoint(d)
            except AudioLabelError:
                raise
            except Exception as exc:
                logger.warning("Local Urdu SER checkpoint failed (%s); trying local Hugging Face model.", exc)
        if _has_hf_weights(d):
            try:
                return _load_hf(d, local_files_only=True)
            except AudioLabelError:
                raise
            except Exception as exc:
                logger.warning("Local Urdu SER failed (%s); trying hub cache.", exc)
        return _load_hf(AUDIO_EMOTION_MODEL_ID, **kw_cache)
    local_dir = os.path.abspath(ENGLISH_SER_LOCAL_DIR)
    if _has_hf_weights(local_dir):
        try:
            with open(os.path.join(local_dir, "config.json"), encoding="utf-8") as config_file:
                architectures = json.load(config_file).get("architectures", [])
            if "Wav2Vec2ForSequenceClassification" in architectures:
                return _load_hf(local_dir, local_files_only=True)
        except AudioLabelError:
            raise
        except Exception as exc:
            logger.warning("Local English SER checkpoint failed (%s); trying cached model.", exc)
    try:
        st = _load_legacy_english(local_dir)
    except Exception as exc:
        logger.warning("Legacy English SER checkpoint failed (%s); trying cached model.", exc)
        st = None
    return st or _load_hf(ENGLISH_SER_HUB_ID, **kw_cache)


def _ensure_model(language: str, local_only: bool) -> bool:
    language = _normalize_language(language)
    if language not in SUPPORTED_SER_LANGUAGES:
        return False
    if language in _states:
        return True
    if language in _failed:
        return False
    with _locks[language]:
        if language in _states:
            return True
        if language in _failed:
            return False
        try:
            st = _try_load(language, local_only=local_only)
            if st is None:
                raise RuntimeError("no checkpoint found")
            unmapped = [n for n in st["names"] if n not in _LABEL_ALIASES]
            st["unmapped"] = unmapped
            if unmapped:
                logger.warning("SER labels not understood and dropped: %s", unmapped)
            _states[language] = st
            logger.info("SER[%s] loaded from %s labels=%s", language, st["source"], st["names"])
            return True
        except Exception as exc:
            _failed[language] = str(exc)
            logger.warning("No SER model for '%s': %s", language, exc)
            return False


def get_model(language: str = "urdu") -> bool:
    """True if an SER checkpoint for `language` is loaded. Never falls back to another language's model."""
    return _ensure_model(language, local_only=False)


def _get_cached_model(language: str) -> bool:
    """Load a language model only from local files, for graceful fallback paths."""
    return _ensure_model(language, local_only=True)


def model_status(language: Optional[str] = None) -> dict:
    langs = [_normalize_language(language)] if language else list(SUPPORTED_SER_LANGUAGES)
    return {l: ({"loaded": True, "source": _states[l]["source"], "labels": _states[l]["names"],
                 "unmapped_labels": _states[l].get("unmapped", [])} if l in _states else
                {"loaded": False, "error": _failed.get(l, "not loaded yet")}) for l in langs}


def map_8_to_4_classes(raw: Dict[str, float]) -> Dict[str, float]:
    happy = raw.get("happy", 0.0) + 0.6 * raw.get("surprised", 0.0)
    neutral = raw.get("neutral", 0.0) + raw.get("calm", 0.0)
    sad = raw.get("sad", 0.0) + 0.4 * raw.get("fearful", 0.0)
    angry = raw.get("angry", 0.0) + raw.get("disgust", 0.0) + 0.6 * raw.get("fearful", 0.0)
    tot = happy + neutral + sad + angry
    if tot <= 1e-6:
        return {c: 0.25 for c in TARGET_4_CLASSES}
    return {"happy": round(float(happy / tot), 4), "neutral": round(float(neutral / tot), 4),
            "sad": round(float(sad / tot), 4), "angry": round(float(angry / tot), 4)}


def _forward(st: dict, chunk: np.ndarray):
    import torch
    if len(chunk) < TARGET_SAMPLE_RATE:                         # wav2vec2 needs >= ~1 s of context
        chunk = np.pad(chunk, (0, TARGET_SAMPLE_RATE - len(chunk)))
    x = st["fe"](chunk, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt", padding=True)["input_values"].to(st["device"])
    if st.get("half"):
        x = x.half()
    with torch.no_grad():
        logits = st["model"](x) if st["custom"] else st["model"](x).logits
        return logits[0].float().cpu().numpy(), torch.softmax(logits / EMOTION_TEMPERATURE, dim=-1)[0].float().cpu().numpy()


def classify_neural(waveform: np.ndarray, language: str) -> Dict[str, float]:
    language = _normalize_language(language)
    st = _states[language]
    clen, mn = max(int(NEURAL_CHUNK_SEC * TARGET_SAMPLE_RATE), TARGET_SAMPLE_RATE), int(0.5 * TARGET_SAMPLE_RATE)
    chunks = [waveform[i:i + clen] for i in range(0, len(waveform), clen)]
    if len(chunks) > 1 and len(chunks[-1]) < mn:
        chunks = chunks[:-1]
    acc, w_tot = None, 0.0
    for ch in chunks:
        _, p = _forward(st, ch)
        acc = p * len(ch) if acc is None else acc + p * len(ch)
        w_tot += len(ch)
    probs = acc / max(w_tot, 1e-9)
    if st.get("six_class"):                                         # MindCare model: labels are already the six classes
        six = {name: float(p) for name, p in zip(st["names"], probs)}
        tot = sum(six.values()) or 1.0
        return {name: round(v / tot, 4) for name, v in six.items()}
    raw: Dict[str, float] = {}
    for name, p in zip(st["names"], probs):
        key = _LABEL_ALIASES.get(name)
        if key:
            raw[key] = raw.get(key, 0.0) + float(p)
    return map_8_to_4_classes(raw)


def debug_neural(waveform: np.ndarray, language: str, verbose: bool = True) -> dict:
    language = _normalize_language(language)
    if not get_model(language):
        return {"error": _failed.get(language, "model unavailable")}
    st = _states[language]
    logits, probs = _forward(st, waveform[: int(NEURAL_CHUNK_SEC * TARGET_SAMPLE_RATE)])
    info = {"language": language, "source": st["source"], "checkpoint_labels": st["names"],
            "logits": {n: round(float(v), 3) for n, v in zip(st["names"], logits)},
            "softmax": {n: round(float(v), 4) for n, v in zip(st["names"], probs)},
            "four_class": classify_neural(waveform, language), "unmapped_labels": st.get("unmapped", [])}
    if verbose:
        print("=" * 78 + "\nAUDIO DEBUG — neural\n" + "=" * 78)
        for k, v in info.items():
            print(f"{k:20s}: {v}")
    return info


def classify_waveform(waveform: np.ndarray, language: str = "urdu", tone_waveform: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """`waveform` = cleaned/normalised signal for the neural model; `tone_waveform` = raw signal for the DSP tone report
    (its thresholds use absolute loudness, so it must NOT see the normalised signal)."""
    language = _normalize_language(language)
    tone_src = tone_waveform if tone_waveform is not None else waveform
    dsp = classify_waveform_tone(tone_src, sr=TARGET_SAMPLE_RATE)
    common = {"waveform_tone_analysis": dsp["waveform_tone_analysis"], "tone_explanation": dsp["tone_explanation"],
              "language": language}
    if language not in SUPPORTED_SER_LANGUAGES:
        return {"status": "language_not_supported", "message": f"Speech-emotion models exist only for "
                f"{list(SUPPORTED_SER_LANGUAGES)}; detected '{language}'. Acoustic measurements are still reported.", **common}
    if not get_model(language):
        msg = (f"No {language} speech-emotion checkpoint is available ({_failed.get(language)}). ")
        if language == "urdu":
            msg += ("Train one with backend/modules/audio_emotion/train_urdu_ser.py and place its probe at "
                    "model_files/audio/urdu_ser_probe.joblib, "
                    "or set MINDCARE_AUDIO_ALLOW_DOWNLOAD=1 once "
                    "to fetch the hub model. An English model is deliberately NOT used for Urdu speech.")
            return {"status": "language_not_supported", "message": msg, **common}
        return {"status": "ok", "dominant_emotion": dsp["dominant_emotion"], "confidence": dsp["confidence"],
                "probabilities": dsp["probabilities"], "backend_used": "waveform_tone_acoustic_dsp", **common}
    try:
        neural = classify_neural(waveform, language)
    except Exception as exc:
        logger.warning("Neural forward failed: %s", exc)
        return {"status": "error", "message": f"SER inference failed: {exc}", **common}
    if _states[language].get("six_class"):
        # MindCare 6-class model: return its six classes as-is. No 4-class DSP blend here - prosody is applied later
        # only as a lightweight tie-breaker (semantic_fusion), and the DSP tone report is still attached via `common`.
        top = max(neural, key=neural.get)
        return {"status": "ok", "dominant_emotion": top, "confidence": neural[top], "probabilities": neural,
                "backend_used": "wav2vec2_urdu_mindcare", "neural_probabilities": neural, **common}
    legacy = _states[language]["source"].startswith("legacy_english")
    w = min(max(float(os.environ.get("MINDCARE_AUDIO_NEURAL_WEIGHT", "0.55" if legacy else "1.0")), 0.0), 1.0)
    fused = {c: w * neural.get(c, 0.0) + (1 - w) * dsp["probabilities"].get(c, 0.0) for c in TARGET_4_CLASSES}
    tot = sum(fused.values()) or 1.0
    fused = {c: round(v / tot, 4) for c, v in fused.items()}
    top = max(fused, key=fused.get)
    return {"status": "ok", "dominant_emotion": top, "confidence": fused[top], "probabilities": fused,
            "backend_used": f"wav2vec2_{language}" + ("_dsp_hybrid" if w < 1.0 else ""), "neural_probabilities": neural, **common}


def classify_heuristic(features: dict) -> Dict[str, float]:
    return classify_waveform_tone(np.zeros(16000, dtype=np.float32), sr=TARGET_SAMPLE_RATE)["probabilities"]

"""
MindCare turns shared text, sound, and video into descriptive behavioral signals.
This module keeps each input path separate and combines results only when evidence is usable.

inference.py — MindCare multimodal inference engine (v7).

Sections
  1. Core / config / terminal tracing banners
  2. Upload registry (persistent, never deletes anything)
  3. Text model (Keras dual-head, Unicode-safe: foreign-script words -> <UNK>, never a crash)
  4. VISION ENSEMBLE (MediaPipe Face Mesh + MediaPipe detector + OpenCV Haar frontal/profile,
     blur gating, unsharp mask, temporal interpolation, yaw/pitch/roll, rolling affine anchor projection)
  5. AUDIO / URDU engine (Whisper ur/transcribe + Librosa prosody)      [appended below]
  6. Multimodal fusion network + runtime + high-level analyzers          [appended below]

Heavy libraries (cv2, mediapipe, librosa, torch, tensorflow, whisper ...) are imported lazily, so
`import inference` always succeeds and each capability degrades independently with a clear reason.

Public text API (unchanged): predict_pipeline, predict_batch, load_artifacts, warm_up
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import threading
import time
import tempfile
import unicodedata
import urllib.request
import uuid
import warnings
import zlib
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file

logger = logging.getLogger("mindcare.inference")
MODEL_PATHS = ModelPaths()

# ══════════════════════════════════════════════════════════════════════════════
# 1. CORE
# ══════════════════════════════════════════════════════════════════════════════
UPLOAD_DIR = os.path.abspath(os.environ.get("MINDCARE_UPLOAD_DIR", "./uploads"))
HF_CACHE_DIR = os.environ.get(
    "MINDCARE_HF_CACHE",
    os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"),
)
MP_MODEL_DIR = os.environ.get("MINDCARE_MP_MODEL_CACHE", os.fspath(MODEL_PATHS.root / "vision"))
FUSION_DIR = os.path.abspath(os.environ.get("MINDCARE_FUSION_DIR", os.fspath(MODEL_PATHS.root / "fusion")))

DIAGNOSTIC_DISCLAIMER = (
    "These are AI-observed signals (facial expression, head pose, vocal prosody, transcript) for "
    "screening support only. They are NOT a diagnosis or clinical risk score and must be interpreted "
    "by a qualified professional."
)
BAR = "===================================="


def banner(title: str, **fields) -> None:
    """Terminal trace block required for upload hits, side-pose tracking and Urdu tone processing."""
    print(BAR, flush=True)
    print(f"[MindCare] {title}", flush=True)
    for k, v in fields.items():
        print(f"    {k:<20}: {v}", flush=True)
    print(BAR, flush=True)
    logger.info("%s | %s", title, ", ".join(f"{k}={v}" for k, v in fields.items()))


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite(x) -> Optional[float]:
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _cv2():
    import cv2
    return cv2


# ══════════════════════════════════════════════════════════════════════════════
# 2. UPLOAD REGISTRY — persistent; this module never removes a file
# ══════════════════════════════════════════════════════════════════════════════
ALLOWED_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".bmp", ".webp"},
    "video": {".mp4", ".mov", ".avi", ".mkv", ".webm"},
    "audio": {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm", ".aac"},
}
_ALL_MEDIA_EXT = set().union(*ALLOWED_EXTENSIONS.values())


def kind_from_extension(ext: str) -> Optional[str]:
    ext = ext.lower()
    for kind in ("video", "image", "audio"):          # .webm resolves to video when scanning
        if ext in ALLOWED_EXTENSIONS[kind]:
            return kind
    return None


class UploadRegistry:
    """Central mapping asset_id -> {original_name, stored_name, relpath, kind, labels, ...} stored in
    <UPLOAD_DIR>/registry.json (atomic writes). Thread-safe."""
    FILENAME = "registry.json"

    def __init__(self, root: str = UPLOAD_DIR):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self.path = os.path.join(self.root, self.FILENAME)
        self._lock = threading.RLock()
        self._records: Dict[str, dict] = {}
        self._load()

    def _load(self):
        if os.path.isfile(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._records = json.load(f).get("assets", {})
            except Exception as exc:
                logger.error("registry.json unreadable (%s); starting with an empty in-memory map "
                             "(the file on disk is left untouched until the next write).", exc)

    def _flush(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"updated_utc": _utc(), "count": len(self._records), "assets": self._records},
                      f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def _rel(self, abs_path: str) -> str:
        return os.path.relpath(abs_path, self.root).replace(os.sep, "/")

    def register(self, abs_path: str, original_name: str, kind: str, source: str = "api",
                 extra: Optional[dict] = None, asset_id: Optional[str] = None) -> dict:
        with self._lock:
            rel = self._rel(abs_path)
            if asset_id is None:
                m = re.match(r"^([0-9a-f]{8})_", os.path.basename(abs_path))
                asset_id = m.group(1) if m else "s" + format(zlib.crc32(rel.encode("utf-8")), "08x")
            if asset_id in self._records and self._records[asset_id].get("relpath") != rel:
                asset_id = asset_id + uuid.uuid4().hex[:4]
            rec = {
                "asset_id": asset_id, "original_name": original_name,
                "stored_name": os.path.basename(abs_path), "relpath": rel,
                "kind": kind, "source": source, "created_utc": _utc(),
                "size_bytes": os.path.getsize(abs_path) if os.path.isfile(abs_path) else None,
                "status": "stored", "labels": {}, "analysis": {},
            }
            if extra:
                rec.update(extra)
            self._records[asset_id] = rec
            self._flush()
            return dict(rec)

    def update(self, asset_id: str, **fields) -> Optional[dict]:
        with self._lock:
            rec = self._records.get(asset_id)
            if rec is None:
                return None
            rec.update(fields)
            self._flush()
            return dict(rec)

    def set_label(self, asset_id: str, emotion: Optional[str] = None, distress: Optional[float] = None,
                  note: Optional[str] = None) -> Optional[dict]:
        with self._lock:
            rec = self._records.get(asset_id)
            if rec is None:
                return None
            if emotion is not None:
                rec["labels"]["emotion"] = str(emotion).lower()
            if distress is not None:
                rec["labels"]["distress"] = float(distress)
            if note is not None:
                rec["labels"]["note"] = str(note)
            rec["labels"]["source"] = "manual"
            self._flush()
            return dict(rec)

    def get(self, asset_id: str) -> Optional[dict]:
        with self._lock:
            r = self._records.get(asset_id)
            return dict(r) if r else None

    def remove(self, asset_id: str, delete_file: bool = True) -> bool:
        """Consent-driven / user-requested deletion (G6). Never called automatically in MINDCARE_RETENTION=dev."""
        with self._lock:
            rec = self._records.pop(asset_id, None)
            if rec is None:
                return False
            self._flush()
        if delete_file:
            try:
                os.remove(self.abs_path(rec))
            except OSError:
                pass
        return True

    def list(self, kind: Optional[str] = None) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self._records.values() if kind is None or r["kind"] == kind]

    def abs_path(self, rec: dict) -> str:
        return os.path.join(self.root, rec["relpath"])

    def scan(self) -> int:
        """Ingest media files placed in the folder manually (e.g. a downloaded dataset). Files are never
        renamed, moved or deleted. Returns the number of newly registered assets."""
        added = 0
        with self._lock:
            known = {r["relpath"] for r in self._records.values()}
            for dirpath, _dirs, files in os.walk(self.root):
                for fn in sorted(files):
                    if fn.startswith(".") or fn == self.FILENAME:
                        continue
                    ext = os.path.splitext(fn)[1].lower()
                    kind = kind_from_extension(ext) if ext in _ALL_MEDIA_EXT else None
                    if kind is None:
                        continue
                    p = os.path.join(dirpath, fn)
                    if self._rel(p) in known:
                        continue
                    self.register(p, fn, kind, source="manual_scan")
                    added += 1
        if added:
            banner("DATASET SCAN: files ingested into uploads registry", uploads_dir=self.root,
                   newly_registered=added, total_assets=len(self._records))
        return added


_registry: Optional[UploadRegistry] = None
_registry_lock = threading.Lock()


def get_registry() -> UploadRegistry:
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = UploadRegistry(UPLOAD_DIR)
    return _registry


def save_upload(file_storage, kind: str, source: str = "api", subdir: str = "", route: str = "") -> dict:
    """Persist a werkzeug FileStorage: secure_filename() + 8-hex UUID tag, registered in the registry.
    Nothing is ever deleted afterwards."""
    from werkzeug.utils import secure_filename
    original = file_storage.filename or ""
    ext = os.path.splitext(original)[1].lower()
    if ext not in ALLOWED_EXTENSIONS.get(kind, set()):
        raise ValueError(f"Unsupported {kind} format '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS[kind])}")
    safe = secure_filename(original)
    # secure_filename() strips non-ASCII names (e.g. Urdu) down to just 'wav' / '' — rebuild a usable name
    if not os.path.splitext(safe)[1] or safe.lower() == ext.lstrip("."):
        safe = f"{kind}_upload{ext}"
    stored = f"{uuid.uuid4().hex[:8]}_{safe}"
    folder = os.path.join(UPLOAD_DIR, subdir) if subdir else UPLOAD_DIR
    os.makedirs(folder, exist_ok=True)
    abs_path = os.path.join(folder, stored)
    file_storage.save(abs_path)
    rec = get_registry().register(abs_path, original, kind, source=source, extra={"route": route})
    banner("DATASET PAYLOAD HIT UPLOADS DIRECTORY", route=route or "-", kind=kind, asset_id=rec["asset_id"],
           original_name=original, stored_as=rec["relpath"], size_bytes=rec["size_bytes"],
           registry_total=len(get_registry().list()))
    return rec


# ══════════════════════════════════════════════════════════════════════════════
# 3. TEXT MODEL (Keras dual-head) — Unicode safe
# ══════════════════════════════════════════════════════════════════════════════
MODEL_FILE = "expanded_9disorder_model.h5"
TOKENIZER_FILE = "expanded_tokenizer.pkl"
LABELS_FILE = "expanded_labels.pkl"
UNK = "<UNK>"
_SENTINEL = "\ue000"

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_ZERO_WIDTH = {"\u200c", "\u200d", "\u200b", "\ufeff"}


def _is_wordlike_foreign(ch: str) -> bool:
    return ch.isalnum() or unicodedata.category(ch).startswith("M") or ch in _ZERO_WIDTH


def clean_text(text) -> str:
    """Identical to the training notebook for ASCII text. Accented Latin letters are folded to ASCII; every
    word in another script (Urdu, Arabic, Devanagari ...) becomes a single <UNK> token, so foreign text can
    never break tokenisation. ! and ? stay as their own tokens."""
    text = unicodedata.normalize("NFC", str(text)).lower().replace("\u2019", "'")
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("'", "")
    out, in_foreign = [], False
    for ch in text:
        if ord(ch) < 128:
            in_foreign = False
            out.append(ch)
            continue
        if unicodedata.name(ch, "").startswith("LATIN"):
            base = unicodedata.normalize("NFKD", ch)[0]
            in_foreign = False
            out.append(base if ord(base) < 128 else " ")
        elif _is_wordlike_foreign(ch):
            if not in_foreign:
                out.append(f" {_SENTINEL} ")
                in_foreign = True
        else:
            in_foreign = False
            out.append(" ")
    text = "".join(out)
    text = re.sub(rf"[^a-z0-9\s!?{_SENTINEL}]", " ", text)
    text = re.sub(r"([!?])", r" \1 ", text).replace(_SENTINEL, UNK)
    return re.sub(r"\s+", " ", text).strip()


def encode_texts(texts, word_index, max_len):
    import keras
    seqs = [[1 if tok == UNK else word_index.get(tok, 1) for tok in t.split()] for t in texts]
    return keras.utils.pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post", value=0)


def normalize_urdu(text: str) -> str:
    """Canonicalise Urdu/Arabic-script variants so lexicon matching and embeddings are stable."""
    text = unicodedata.normalize("NFKC", str(text))
    table = {"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ۀ": "ہ", "ة": "ہ", "أ": "ا", "إ": "ا", "٠": "۰"}
    text = "".join(table.get(c, c) for c in text)
    text = re.sub(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f\ufeff]", "", text)
    return re.sub(r"\s+", " ", text).strip()


# Minimal, conservative safety net (NOT a classifier). Native-speaker / clinician review recommended.
_SELF_HARM_RE = re.compile(
    r"\b(kill(?:ing)? myself|end(?:ing)? my (?:own )?life|take my (?:own )?life|want(?:ed)? to die|wanna die|"
    r"suicid\w*|better off dead|dont want to live|no reason to live|end it all|"
    r"hurt(?:ing)? myself|harm(?:ing)? myself|self harm|cutting myself)\b")
_URDU_SELF_HARM_RE = re.compile(
    r"(خود\s*کشی|اپنی\s+جان\s+(?:لے|دے)|مرنا\s+چاہت[ای]\s+ہوں|مر\s*جانا\s+چاہت[ای]|"
    r"جینا\s+نہیں\s+چاہت[ای]|زندہ\s+نہیں\s+رہنا\s+چاہت[ای]|زندگی\s+ختم\s+کر|"
    r"اپنے\s+آپ\s+کو\s+(?:ختم|نقصان|زخمی)|خود\s+کو\s+(?:ختم|نقصان))"
    r"|\b(khud[\s-]*kushi|marna\s+chah(?:ta|ti)\s+ho+n?|jeena\s+nahi\s+chah(?:ta|ti)|jaan\s+de\s+d(?:e|u)n?)\b",
    re.IGNORECASE)
SAFETY_NOTICE = (
    "If you are thinking about harming yourself or ending your life, please reach out right now: contact your local "
    "emergency number or a crisis line (Pakistan: 0311-7786264 · elsewhere: findahelpline.com). You are not alone, "
    "and talking to someone you trust can help."
)


def safety_hit(raw_or_clean: str) -> bool:
    """T5: single crisis detector (modules/safety/crisis.py: idiom + negation aware). Old regex is only an import fallback."""
    s = str(raw_or_clean or "")
    try:
        from modules.safety.crisis import detect
        return bool(detect(s)["hit"])
    except Exception:
        return bool(_SELF_HARM_RE.search(s.lower()) or _URDU_SELF_HARM_RE.search(normalize_urdu(s)))


_lock = threading.Lock()
_predict_lock = threading.Lock()
_STATE: Optional[dict] = None
_TOKEN_ATTENTION_CLS = None


def _token_attention_cls():
    """Custom Keras layer, built lazily so importing this module never needs TensorFlow."""
    global _TOKEN_ATTENTION_CLS
    if _TOKEN_ATTENTION_CLS is None:
        import tensorflow as tf
        from keras import layers

        class TokenLevelAttention(layers.Layer):
            def __init__(self, key_dim=32, **kwargs):
                super().__init__(**kwargs)
                self.key_dim = int(key_dim)

            def build(self, input_shape):
                d = int(input_shape[0][-1])
                self.wq = self.add_weight(name="wq", shape=(d, self.key_dim), initializer="glorot_uniform")
                self.wk = self.add_weight(name="wk", shape=(d, self.key_dim), initializer="glorot_uniform")
                self.wv = self.add_weight(name="wv", shape=(d, d), initializer="glorot_uniform")
                super().build(input_shape)

            def call(self, inputs):
                x, ids = inputs
                valid = tf.not_equal(ids, 0)
                valid = tf.logical_or(valid, tf.logical_not(tf.reduce_any(valid, axis=1, keepdims=True)))
                q, k, v = tf.matmul(x, self.wq), tf.matmul(x, self.wk), tf.matmul(x, self.wv)
                scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(tf.cast(self.key_dim, x.dtype))
                scores = tf.where(valid[:, None, :], scores, tf.constant(-1e9, scores.dtype))
                out = tf.matmul(tf.nn.softmax(scores, axis=-1), v)
                return tf.where(valid[:, :, None], out, tf.constant(-1e9, out.dtype))

            def compute_output_shape(self, input_shape):
                return input_shape[0]

            def get_config(self):
                cfg = super().get_config()
                cfg.update({"key_dim": self.key_dim})
                return cfg

        _TOKEN_ATTENTION_CLS = TokenLevelAttention
    return _TOKEN_ATTENTION_CLS


def _candidate_dirs(model_dir: Optional[str]) -> List[str]:
    cands = [
        model_dir,
        os.environ.get("MINDCARE_MODEL_DIR"),
        os.fspath(MODEL_PATHS.root / "text"),
    ]
    if not os.environ.get("MINDCARE_MODEL_ROOT"):
        cands.append(os.fspath(MODEL_PATHS.legacy_models))
    seen, out = set(), []
    for c in cands:
        if c and os.path.abspath(c) not in seen:
            seen.add(os.path.abspath(c))
            out.append(c)
    return out


def _find_dir(model_dir: Optional[str]) -> str:
    for d in _candidate_dirs(model_dir):
        if all(is_nonempty_file(os.path.join(d, f)) for f in (MODEL_FILE, TOKENIZER_FILE, LABELS_FILE)):
            return os.path.abspath(d)
    searched = ", ".join(os.path.abspath(d) for d in _candidate_dirs(model_dir))
    raise FileNotFoundError(
        f"MindCare text artefacts not found. Need {MODEL_FILE}, {TOKENIZER_FILE}, {LABELS_FILE} in one folder. "
        f"Searched: {searched}. Set MINDCARE_MODEL_DIR or place the artifacts in model_files/text.")


def load_artifacts(model_dir: Optional[str] = None, force_reload: bool = False) -> dict:
    global _STATE
    if _STATE is not None and not force_reload:
        return _STATE
    with _lock:
        if _STATE is not None and not force_reload:
            return _STATE
        if model_dir is None:
            from modules.text.urdu_sentiment import _get_xlmr_urdu

            model = _get_xlmr_urdu()
            if model is None:
                raise RuntimeError("The six-class Urdu emotion checkpoint is unavailable.")
            _STATE = {
                "model": model["model"],
                "word_index": {},
                "max_len": 128,
                "emotions": list(model["native_labels"]),
                "disorders": [],
                "trained_disorders": [],
                "untrained_disorders": [],
                "folder": model["source"]["ref"],
                "meta": {"model_type": "six-class multilingual emotion model"},
            }
            return _STATE
        import joblib
        import keras
        import tensorflow as tf
        folder = _find_dir(model_dir)
        tok = joblib.load(os.path.join(folder, TOKENIZER_FILE))
        labels = joblib.load(os.path.join(folder, LABELS_FILE))
        model = keras.models.load_model(os.path.join(folder, MODEL_FILE),
                                        custom_objects={"TokenLevelAttention": _token_attention_cls()}, compile=False)
        saved_tf = str(labels.get("tensorflow_version", ""))
        if saved_tf and saved_tf.split(".")[:2] != tf.__version__.split(".")[:2]:
            logger.warning("Model trained on TF %s but running TF %s.", saved_tf, tf.__version__)
        _STATE = {
            "model": model, "word_index": tok["word_index"],
            "max_len": int(labels.get("max_len", tok.get("max_len", 50))),
            "emotions": list(labels["emotions"]), "disorders": list(labels["disorders"]),
            "trained_disorders": list(labels.get("trained_disorders", labels["disorders"])),
            "untrained_disorders": list(labels.get("untrained_disorders", [])),
            "folder": folder,
            "meta": {k: labels.get(k) for k in ("emotion_test_accuracy", "disorder_test_auc",
                                                "tensorflow_version", "keras_version")},
        }
        logger.info("MindCare text artefacts loaded from %s", folder)
        return _STATE


def _unpack(pred):
    if isinstance(pred, dict):
        return pred["emotion_head"], pred["disorder_head"]
    return pred[0], pred[1]


def warm_up() -> dict:
    state = load_artifacts()
    predict_pipeline("main theek hun")
    return state


def _trace(text_input: str, clean: str, ids_row: np.ndarray, emo: np.ndarray, dis: np.ndarray, st: dict) -> Dict:
    tokens = clean.split()
    n_real = int(min(len(tokens), st["max_len"]))
    words = [t for t in tokens if t not in ("!", "?")]
    unk_ratio = (sum(1 for t in words if t == UNK) / len(words)) if words else 0.0
    emo_idx = int(np.argmax(emo))
    disorder_probs = {d: float(dis[i]) for i, d in enumerate(st["disorders"])}
    trained = {d: p for d, p in disorder_probs.items() if d in st["trained_disorders"]}
    top = max(trained, key=trained.get) if trained else None
    supported = unk_ratio < 0.5
    return {
        "input_text": text_input, "clean_text": clean, "clean_tokens": tokens,
        "token_ids": [int(i) for i in ids_row[:n_real]],
        "padded_length": int(st["max_len"]), "truncated": len(tokens) > st["max_len"],
        "selected_emotion": st["emotions"][emo_idx], "emotion_confidence": float(emo[emo_idx]),
        "emotion_probabilities": {e: float(emo[i]) for i, e in enumerate(st["emotions"])},
        "disorder_probabilities": disorder_probs,
        "trained_disorders": list(st["trained_disorders"]),
        "untrained_disorders": list(st["untrained_disorders"]),
        "top_disorder": {"name": top, "probability": trained[top]} if top else None,
        "safety_notice": SAFETY_NOTICE if (safety_hit(clean) or safety_hit(text_input)) else None,
        "unk_ratio": round(unk_ratio, 3), "language_supported": supported,
        "language": "en" if supported else "und",
        "language_name": "English" if supported else "Unknown",
        "script_note": None if supported else
        "Most words are outside the English vocabulary (e.g. Urdu script) and were mapped to <UNK>; the English text "
        "model's emotion/pattern scores are NOT reliable for this input. Use the multimodal (acoustic + embedding) "
        "output instead. The safety-phrase check still ran on the original script.",
    }


def predict_batch(texts: List[str]) -> List[Dict]:
    """Score a group of text entries with the saved model.
    Each result includes the existing emotion and behavioral-indicator fields.
    """
    return [predict_pipeline(text) for text in texts]


def predict_pipeline(text_input: str) -> Dict:
    """Return a six-emotion summary from the trained multilingual checkpoint."""
    if not isinstance(text_input, str) or not text_input.strip():
        raise ValueError("Text must be a non-empty string.")

    from modules.text.urdu_sentiment import _EXPECTED_TRAINED_LABELS, analyze_urdu_sentiment

    result = analyze_urdu_sentiment(text_input)
    probabilities = result.get("emotion_probabilities")
    if not isinstance(probabilities, dict) or any(label not in probabilities for label in _EXPECTED_TRAINED_LABELS):
        raise RuntimeError("The six-class Urdu emotion model returned an invalid probability distribution.")
    ordered_probabilities = {
        label: float(probabilities[label]) for label in _EXPECTED_TRAINED_LABELS
    }
    return {
        **result,
        "emotion_probabilities": ordered_probabilities,
        "probabilities": ordered_probabilities,
        "text_source": result["urdu_model_used"],
    }


def analyze_text(text: str) -> Dict:
    """Run the multilingual six-class emotion model even when language is ambiguous."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be a non-empty string.")
    from modules.text.urdu_sentiment import (
        _EXPECTED_TRAINED_LABELS,
        analyze_urdu_sentiment,
    )

    result = analyze_urdu_sentiment(text)
    source_probabilities = result.get("emotion_probabilities")
    if not isinstance(source_probabilities, dict) or any(
        label not in source_probabilities for label in _EXPECTED_TRAINED_LABELS
    ):
        raise RuntimeError("The multilingual text emotion model returned an invalid six-class distribution.")
    probabilities = {
        label: float(source_probabilities[label])
        for label in _EXPECTED_TRAINED_LABELS
    }
    if any(not np.isfinite(value) or value < 0.0 for value in probabilities.values()):
        raise RuntimeError("The multilingual text emotion model returned invalid probabilities.")
    if not any(value > 0.0 for value in probabilities.values()):
        raise RuntimeError("The multilingual text emotion model returned no probability mass.")
    if not result.get("multi_label"):
        total = sum(probabilities.values())
        if total <= 0.0:
            raise RuntimeError("The multilingual text emotion model returned no probability mass.")
        probabilities = {label: value / total for label, value in probabilities.items()}
    return {
        **result,
        "probabilities": probabilities,
        "emotion_probabilities": probabilities,
        "text_source": result.get("urdu_model_used", "multilingual_text_emotion"),
    }


def analyze_text_safe(text: str) -> Optional[Dict]:
    """Never raises: returns None when the text model is unavailable or the text is unusable."""
    try:
        return predict_pipeline(text)
    except Exception as exc:
        logger.info("Text model skipped (%s)", exc)
        return None


# ══════════════════════════════════════════════════════════════════════════════
# 4. VISION ENSEMBLE
# ══════════════════════════════════════════════════════════════════════════════
FER_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
FRAME_FEATURE_NAMES = [f"p_{l}" for l in FER_LABELS] + [
    "yaw", "pitch", "roll", "log_sharp", "brightness", "cx", "cy", "w_rel", "h_rel",
    "mouth_open", "mouth_width", "eye_open", "brow_raise", "face_aspect", "lm_valid", "projected"]
_FI = {n: i for i, n in enumerate(FRAME_FEATURE_NAMES)}
NF = len(FRAME_FEATURE_NAMES)
VISION_EXTRA_NAMES = ["head_speed", "pacing_index", "yaw_range", "frac_profile", "frac_blurred", "frac_projected"]
VISION_DIM = NF * 2 + len(VISION_EXTRA_NAMES)

BLUR_THRESHOLD = float(os.environ.get("MINDCARE_BLUR_THRESHOLD", "60"))   # Laplacian var @ <=480px short side
SIDE_POSE_DEG = float(os.environ.get("MINDCARE_SIDE_POSE_DEG", "35"))
PROFILE_YAW_DEG = float(os.environ.get("MINDCARE_PROFILE_YAW_DEG", "72"))
GEOMETRY_MAX_YAW = 50.0
PNP_MAX_REPROJ_REL = 0.15
MIN_FACE_PX = int(os.environ.get("MINDCARE_MIN_FACE_PX", "32"))
MAX_FACES = int(os.environ.get("MINDCARE_MAX_PERSONS", "8"))
ROLLING_WINDOW = int(os.environ.get("MINDCARE_ROLLING_WINDOW", "8"))
MAX_PROJECT_FRAMES = int(os.environ.get("MINDCARE_MAX_PROJECT_FRAMES", "6"))
MAX_TRACK_MISSED = 10
VIDEO_SAMPLE_FPS = float(os.environ.get("MINDCARE_VIDEO_SAMPLE_FPS", "4.0"))
MAX_VIDEO_FRAMES = int(os.environ.get("MINDCARE_MAX_VIDEO_FRAMES", "240"))
EMA_ALPHA = float(os.environ.get("MINDCARE_EMOTION_EMA_ALPHA", "0.45"))
USE_TTA = os.environ.get("MINDCARE_USE_TTA", "1") == "1"
UPSCALE_RETRY = os.environ.get("MINDCARE_UPSCALE_RETRY", "1") == "1"
# Which way OpenCV's haarcascade_profileface looks when it fires on the UNFLIPPED image (assumption, overridable)
PROFILE_CASCADE_LOOKS = os.environ.get("MINDCARE_PROFILE_CASCADE_LOOKS", "right")
EMOTION_MODEL_ID = os.environ.get("MINDCARE_IMAGE_EMOTION_MODEL", "trpakov/vit-face-expression")
FACE_CROP_PAD = float(os.environ.get("MINDCARE_FACE_CROP_PAD", "0.15"))     # same +15% the classifier was fine-tuned with
_FACE_DET_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/"
                 "float16/1/blaze_face_short_range.tflite")
_FACE_LMK_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
                 "float16/1/face_landmarker.task")

ANCHOR_IDX = [1, 152, 33, 263, 61, 291]      # nose, chin, outer eye (image-left/right), mouth corners
# Generic 3-D head model, camera convention x right / y down / z away from camera (frontal pose == identity)
_MODEL_POINTS = np.array([(0, 0, 0), (0, 330, 65), (-225, -170, 135), (225, -170, 135),
                          (-150, 150, 125), (150, 150, 125)], dtype=np.float64)


class VisionError(RuntimeError):
    pass


# ── image quality ─────────────────────────────────────────────────────────────
def sharpness(img_bgr: np.ndarray) -> float:
    """Resolution-normalised Laplacian variance (gray is downscaled to <=480px short side first so one
    threshold works across phone / webcam / CCTV resolutions)."""
    cv2 = _cv2()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    s = 480.0 / min(gray.shape[:2])
    if s < 1.0:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def unsharp_mask(img_bgr: np.ndarray, sigma: float = 1.4, amount: float = 1.6) -> np.ndarray:
    cv2 = _cv2()
    blur = cv2.GaussianBlur(img_bgr, (0, 0), sigma)
    return cv2.addWeighted(img_bgr, 1.0 + amount, blur, -amount, 0)


def decode_image_bytes(raw: bytes) -> np.ndarray:
    cv2 = _cv2()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise VisionError("Could not decode image (corrupt or unsupported).")
    return img


def read_image(path: str) -> np.ndarray:
    cv2 = _cv2()
    if not os.path.isfile(path):
        raise VisionError(f"Image not found: {path}")
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)   # unicode-path safe on Windows
    if img is None:
        raise VisionError(f"Could not decode image: {path}")
    return img


# ── geometry helpers ──────────────────────────────────────────────────────────
def _iou(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(a[0], b[0])), max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _containment(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(a[0], b[0])), max(0.0, min(ay2, by2) - max(a[1], b[1]))
    m = min(a[2] * a[3], b[2] * b[3])
    return (iw * ih) / m if m > 0 else 0.0


def _locate_model_file(filename: str, url: str) -> str:
    central_path = (
        MODEL_PATHS.vision_face_landmarker if filename == "face_landmarker.task"
        else MODEL_PATHS.vision_face_detector
    )
    candidates = [
        os.path.join(MP_MODEL_DIR, filename),
        os.path.join(HF_CACHE_DIR, "face_detector", filename),
        os.fspath(central_path),
    ]
    if not os.environ.get("MINDCARE_MODEL_ROOT") and "MINDCARE_MP_MODEL_CACHE" not in os.environ:
        candidates.append(os.fspath(MODEL_PATHS.legacy_mp_models / filename))
    for c in candidates:
        if os.path.isfile(c) and os.path.getsize(c) > 0:
            return os.path.abspath(c)
    os.makedirs(MP_MODEL_DIR, exist_ok=True)
    dest = os.path.join(MP_MODEL_DIR, filename)
    try:
        logger.info("Downloading MediaPipe model %s (one time) ...", filename)
        with urllib.request.urlopen(url, timeout=30) as r, open(dest + ".part", "wb") as f:
            f.write(r.read())
        os.replace(dest + ".part", dest)
        return os.path.abspath(dest)
    except Exception as exc:
        raise VisionError(f"Could not fetch {filename}: {exc}. For offline machines place the file at "
                          f"{os.path.abspath(dest)} manually.") from exc


# ── detector members ──────────────────────────────────────────────────────────
@dataclass
class FaceDet:
    x: float
    y: float
    w: float
    h: float
    score: float
    sources: List[str] = field(default_factory=list)
    landmarks: Optional[np.ndarray] = None       # (468+, 2) pixel coords from Face Mesh
    profile_side: Optional[str] = None           # "direct" | "flipped" when Haar profile fired


@dataclass
class _Member:
    src: str
    box: Tuple[float, float, float, float]
    score: float
    landmarks: Optional[np.ndarray] = None
    profile_side: Optional[str] = None


class _MeshBackend:
    def __init__(self, max_faces: int):
        import mediapipe as mp
        self._lock = threading.Lock()
        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.kind = "solutions"
            self._impl = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=max_faces,
                                                         refine_landmarks=False, min_detection_confidence=0.4)
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            self.kind = "tasks"
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=_locate_model_file("face_landmarker.task",
                                                                                       _FACE_LMK_URL)),
                running_mode=mp_vision.RunningMode.IMAGE, num_faces=max_faces,
                min_face_detection_confidence=0.4, min_face_presence_confidence=0.4, min_tracking_confidence=0.4)
            self._impl = mp_vision.FaceLandmarker.create_from_options(opts)

    def process(self, rgb: np.ndarray) -> List[np.ndarray]:
        with self._lock:
            if self.kind == "solutions":
                res = self._impl.process(rgb)
                return [np.array([(p.x, p.y) for p in f.landmark], np.float32)
                        for f in (res.multi_face_landmarks or [])]
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._impl.detect(img)
            return [np.array([(p.x, p.y) for p in f], np.float32) for f in res.face_landmarks]


class _MPDetBackend:
    def __init__(self, min_conf: float):
        import mediapipe as mp
        self._lock = threading.Lock()
        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
            self.kind = "solutions"
            self._impl = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=min_conf)
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            self.kind = "tasks"
            opts = mp_vision.FaceDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=_locate_model_file("blaze_face_short_range.tflite",
                                                                                       _FACE_DET_URL)),
                min_detection_confidence=min_conf)
            self._impl = mp_vision.FaceDetector.create_from_options(opts)

    def detect(self, rgb: np.ndarray) -> List[Tuple[float, float, float, float, float]]:
        h, w = rgb.shape[:2]
        out = []
        with self._lock:
            if self.kind == "solutions":
                res = self._impl.process(rgb)
                for d in (res.detections or []):
                    b = d.location_data.relative_bounding_box
                    out.append((b.xmin * w, b.ymin * h, b.width * w, b.height * h, float(d.score[0])))
            else:
                img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                for d in self._impl.detect(img).detections:
                    b = d.bounding_box
                    out.append((b.origin_x, b.origin_y, b.width, b.height,
                                float(d.categories[0].score) if d.categories else 0.5))
        return out


class EnsembleFaceDetector:
    """Spatial ensemble: MediaPipe Face Mesh + MediaPipe Face Detection + OpenCV Haar (frontal x2, profile
    direct+mirrored), fused by score-weighted box clustering with noisy-OR confidence."""
    SRC_WEIGHT = {"mesh": 1.0, "mp_det": 0.95, "haar_frontal": 1.0, "haar_alt2": 1.0, "haar_profile": 1.0}

    def __init__(self):
        self._init_lock = threading.Lock()
        self._ready = False
        self.mesh: Optional[_MeshBackend] = None
        self.mpdet: Optional[_MPDetBackend] = None
        self.cascades: Dict[str, Any] = {}
        self.errors: Dict[str, str] = {}

    def _ensure(self):
        if self._ready:
            return
        with self._init_lock:
            if self._ready:
                return
            cv2 = _cv2()
            try:
                self.mesh = _MeshBackend(MAX_FACES)
            except Exception as exc:
                self.errors["mesh"] = str(exc)
            try:
                self.mpdet = _MPDetBackend(0.45)
            except Exception as exc:
                self.errors["mp_det"] = str(exc)
            cascade_factory = getattr(cv2, "CascadeClassifier", None)
            cascade_data = getattr(getattr(cv2, "data", None), "haarcascades", None)
            if not callable(cascade_factory) or not cascade_data:
                reason = "OpenCV Haar cascades unavailable: CascadeClassifier or cascade data is missing."
                self.errors["haar"] = reason
                logger.warning("%s", reason)
            else:
                cv2_error = getattr(cv2, "error", RuntimeError)
                for name, fn in (("haar_frontal", "haarcascade_frontalface_default.xml"),
                                 ("haar_alt2", "haarcascade_frontalface_alt2.xml"),
                                 ("haar_profile", "haarcascade_profileface.xml")):
                    try:
                        c = cascade_factory(os.path.join(cascade_data, fn))
                        if not c.empty():
                            self.cascades[name] = c
                        else:
                            self.errors[name] = f"{fn} missing"
                    except (AttributeError, OSError, cv2_error) as exc:
                        self.errors[name] = f"{fn}: {exc}"
                        logger.warning("Skipping OpenCV Haar cascade %s: %s", fn, exc)
            self._ready = True
            banner("VISION ENSEMBLE BACKENDS", face_mesh=self.mesh.kind if self.mesh else "unavailable",
                   mp_detector=self.mpdet.kind if self.mpdet else "unavailable",
                   haar=sorted(self.cascades), errors=self.errors or "none")

    def status(self) -> dict:
        self._ensure()
        return {"face_mesh": self.mesh.kind if self.mesh else None, "mp_detector": self.mpdet.kind if self.mpdet else None,
                "haar": sorted(self.cascades), "errors": dict(self.errors)}

    def _members(self, bgr: np.ndarray) -> List[_Member]:
        cv2 = _cv2()
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out: List[_Member] = []
        if self.mesh:
            try:
                for lm in self.mesh.process(rgb):
                    px = lm * np.array([w, h], np.float32)
                    x0, y0 = px.min(0)
                    x1, y1 = px.max(0)
                    pw, ph = (x1 - x0) * 0.06, (y1 - y0) * 0.06
                    out.append(_Member("mesh", (x0 - pw, y0 - ph, x1 - x0 + 2 * pw, y1 - y0 + 2 * ph), 0.90, px))
            except Exception as exc:
                logger.warning("Face Mesh failed on a frame: %s", exc)
        if self.mpdet:
            try:
                for (x, y, bw, bh, s) in self.mpdet.detect(rgb):
                    out.append(_Member("mp_det", (x, y, bw, bh), min(0.95, s)))
            except Exception as exc:
                logger.warning("MediaPipe detector failed on a frame: %s", exc)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        mn = (MIN_FACE_PX, MIN_FACE_PX)
        for name, casc in self.cascades.items():
            if name == "haar_profile":
                for flipped in (False, True):
                    g = cv2.flip(gray, 1) if flipped else gray
                    for (x, y, fw, fh) in casc.detectMultiScale(g, 1.1, 4, minSize=mn):
                        if flipped:
                            x = w - (x + fw)
                        out.append(_Member(name, (float(x), float(y), float(fw), float(fh)), 0.55,
                                           profile_side="flipped" if flipped else "direct"))
            else:
                for (x, y, fw, fh) in casc.detectMultiScale(gray, 1.1, 4, minSize=mn):
                    out.append(_Member(name, (float(x), float(y), float(fw), float(fh)), 0.5))
        return out

    def _fuse(self, members: List[_Member], w: int, h: int) -> List[FaceDet]:
        members = sorted(members, key=lambda m: -m.score)
        clusters: List[dict] = []
        for m in members:
            for c in clusters:
                if _iou(m.box, c["box"]) >= 0.35 or _containment(m.box, c["box"]) >= 0.75:
                    c["m"].append(m)
                    ws = np.array([x.score for x in c["m"]])
                    c["box"] = tuple(float(np.average([x.box[i] for x in c["m"]], weights=ws)) for i in range(4))
                    break
            else:
                clusters.append({"box": m.box, "m": [m]})
        has_mp = bool(self.mesh or self.mpdet)
        accept = 0.6 if has_mp else 0.45
        dets = []
        for c in clusters:
            ms = c["m"]
            score = 1.0 - float(np.prod([1.0 - min(0.99, x.score * self.SRC_WEIGHT.get(x.src, 1.0)) for x in ms]))
            if score < accept:
                continue
            x, y, bw, bh = c["box"]
            x, y = max(0.0, x), max(0.0, y)
            bw, bh = min(bw, w - x), min(bh, h - y)
            if bw < MIN_FACE_PX or bh < MIN_FACE_PX:
                continue
            lm = next((x_.landmarks for x_ in ms if x_.landmarks is not None), None)
            ps = next((x_.profile_side for x_ in ms if x_.profile_side), None)
            dets.append(FaceDet(x, y, bw, bh, score, sorted({x_.src for x_ in ms}), lm, ps))
        dets.sort(key=lambda d: -(d.score * d.w * d.h))
        return dets[:MAX_FACES]

    def detect(self, bgr: np.ndarray) -> List[FaceDet]:
        self._ensure()
        h, w = bgr.shape[:2]
        dets = self._fuse(self._members(bgr), w, h)
        if not dets and UPSCALE_RETRY and max(h, w) < 1400:       # small / distant third-person faces
            cv2 = _cv2()
            s = 1.6
            big = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            for d in self._fuse(self._members(big), big.shape[1], big.shape[0]):
                d.x, d.y, d.w, d.h = d.x / s, d.y / s, d.w / s, d.h / s
                if d.landmarks is not None:
                    d.landmarks = d.landmarks / s
                dets.append(d)
        return dets


# ── pose ──────────────────────────────────────────────────────────────────────
def estimate_head_pose(anchors: np.ndarray, frame_w: int, frame_h: int) -> Optional[Tuple[float, float, float, float]]:
    """solvePnP on 6 anchors -> (yaw, pitch, roll, reprojection_error_rel). Positive yaw = face turned toward
    the image's LEFT side; positive pitch = looking down; angles in degrees."""
    cv2 = _cv2()
    try:
        pts = np.asarray(anchors, np.float64).reshape(6, 2)
        f = float(frame_w)
        cam = np.array([[f, 0, frame_w / 2.0], [0, f, frame_h / 2.0], [0, 0, 1]], np.float64)
        ok, rvec, tvec = cv2.solvePnP(_MODEL_POINTS, pts, cam, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
        sy = math.hypot(R[0, 0], R[1, 0])
        pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        yaw = math.degrees(math.atan2(-R[2, 0], sy))
        roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        if abs(pitch) > 90:
            pitch -= math.copysign(180.0, pitch)
        proj, _ = cv2.projectPoints(_MODEL_POINTS, rvec, tvec, cam, None)
        err = float(np.mean(np.linalg.norm(proj.reshape(6, 2) - pts, axis=1)))
        scale = max(1.0, float(np.linalg.norm(pts.max(0) - pts.min(0))))
        return yaw, pitch, roll, err / scale
    except Exception:
        return None


class AnchorProjector:
    """Rolling-window affine anchor projection. Keeps the last N valid (box, 6 anchors) observations. When
    landmarks drop (profile / occlusion / blur) it (1) averages the consecutive-frame similarity affines in the
    window (recency weighted), (2) extrapolates the last valid anchors with that motion, damped for each
    consecutive missed frame, then (3) similarity-aligns the result to the box currently detected (if any)."""

    def __init__(self, window: int = ROLLING_WINDOW, max_project: int = MAX_PROJECT_FRAMES, damp: float = 0.6):
        self.win: Deque[Tuple[float, tuple, np.ndarray]] = deque(maxlen=window)
        self.max_project, self.damp, self.miss = max_project, damp, 0

    def has_history(self) -> bool:
        return len(self.win) > 0

    def push(self, t: float, box: tuple, anchors: np.ndarray, yaw: float = 0.0):
        self.win.append((t, tuple(box), np.asarray(anchors, np.float32).copy()))
        self.miss = 0

    def _motion(self) -> Optional[np.ndarray]:
        cv2 = _cv2()
        items = list(self.win)
        if len(items) < 2:
            return None
        mats, ws = [], []
        for i in range(1, len(items)):
            M, _ = cv2.estimateAffinePartial2D(items[i - 1][2], items[i][2])
            if M is not None:
                mats.append(M)
                ws.append(0.7 ** (len(items) - 1 - i))
        if not mats:
            return None
        return np.average(np.stack(mats), axis=0, weights=np.array(ws))

    def project(self, box_now: Optional[tuple]) -> Optional[Tuple[np.ndarray, tuple]]:
        if not self.win or self.miss >= self.max_project:
            if self.win:
                self.miss += 1
            return None
        _, last_box, last_anchors = self.win[-1]
        A = self._motion()
        ident = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        A_eff = ident + (A - ident) * (self.damp ** self.miss) if A is not None else ident
        self.miss += 1
        apply = lambda P: P @ A_eff[:, :2].T + A_eff[:, 2]
        pred = apply(last_anchors.astype(np.float64))
        x, y, w, h = last_box
        corners = apply(np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], np.float64))
        bx0, by0 = corners.min(0)
        bx1, by1 = corners.max(0)
        box_pred = (float(bx0), float(by0), float(bx1 - bx0), float(by1 - by0))
        if box_now is not None and box_pred[2] > 1 and box_pred[3] > 1:
            s = 0.5 * (box_now[2] / box_pred[2] + box_now[3] / box_pred[3])
            c_pred = np.array([box_pred[0] + box_pred[2] / 2, box_pred[1] + box_pred[3] / 2])
            c_now = np.array([box_now[0] + box_now[2] / 2, box_now[1] + box_now[3] / 2])
            pred = (pred - c_pred) * s + c_now
            box_pred = tuple(box_now)
        return pred.astype(np.float32), box_pred


# ── records ───────────────────────────────────────────────────────────────────
@dataclass
class FaceRecord:
    t: float
    frame_idx: int
    track_id: int
    box: Tuple[float, float, float, float]
    sources: List[str]
    det_score: float
    pose_source: Optional[str]
    ghost: bool
    profile: bool
    blurred: bool
    enhanced: bool
    vec: np.ndarray
    interpolated: bool = False
    attention_regions: Optional[Dict[str, float]] = None

    def _g(self, name):
        return _finite(self.vec[_FI[name]])

    @property
    def probs(self) -> np.ndarray:
        return self.vec[:7]

    @property
    def emotion(self) -> Optional[str]:
        p = self.probs
        return FER_LABELS[int(np.argmax(p))] if np.all(np.isfinite(p)) and p.sum() > 0 else None

    @property
    def confidence(self) -> float:
        p = self.probs
        return float(np.max(p)) if np.all(np.isfinite(p)) else 0.0

    def to_public(self) -> dict:
        r = lambda v, n=3: None if v is None else round(v, n)
        p = self.probs
        return {
            "track_id": self.track_id, "t": round(self.t, 3), "bbox": [int(v) for v in self.box],
            "detected_by": self.sources, "det_score": round(self.det_score, 3),
            "emotion": self.emotion, "confidence": round(self.confidence, 4),
            "probabilities": ({l: round(float(p[i]), 4) for i, l in enumerate(FER_LABELS)}
                              if np.all(np.isfinite(p)) else {}),
            "pose": {"yaw": r(self._g("yaw"), 1), "pitch": r(self._g("pitch"), 1), "roll": r(self._g("roll"), 1),
                     "source": self.pose_source, "side_pose": bool(abs(self._g("yaw") or 0) >= SIDE_POSE_DEG)},
            "geometry": {k: r(self._g(k)) for k in ("mouth_open", "mouth_width", "eye_open", "brow_raise",
                                                    "face_aspect")},
            "landmarks_valid": bool(self._g("lm_valid")), "projected": bool(self._g("projected")),
            "ghost": self.ghost, "profile_cascade": self.profile,
            "quality": {"blurred": self.blurred, "unsharp_applied": self.enhanced, "interpolated": self.interpolated,
                        "sharpness_log": r(self._g("log_sharp")), "brightness": r(self._g("brightness"))},
            "attention_regions": self.attention_regions,
        }


def _nanstat(X: np.ndarray, fn) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nan_to_num(fn(X, axis=0), nan=0.0, posinf=0.0, neginf=0.0)


def aggregate_vision_vector(records: Sequence[FaceRecord]) -> np.ndarray:
    """Fixed-length (VISION_DIM) resolution-invariant descriptor of a face track over a time window."""
    if not records:
        return np.zeros(VISION_DIM, np.float32)
    X = np.stack([r.vec for r in records]).astype(np.float64)
    t = np.array([r.t for r in records])
    c = X[:, [_FI["cx"], _FI["cy"]]]
    speed = 0.0
    if len(records) >= 2 and t[-1] > t[0]:
        speed = float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)) / (t[-1] - t[0]))
    wmean = float(np.nanmean(X[:, _FI["w_rel"]])) or 1.0
    pacing = float(np.nanstd(X[:, _FI["cx"]]) / wmean) if wmean > 0 else 0.0
    yaw = X[:, _FI["yaw"]]
    fy = yaw[np.isfinite(yaw)]
    extra = [speed, pacing, float(fy.max() - fy.min()) if fy.size else 0.0,
             float(np.mean(np.abs(fy) >= SIDE_POSE_DEG)) if fy.size else 0.0,
             float(np.mean([r.blurred for r in records])), float(np.mean(np.nan_to_num(X[:, _FI["projected"]])))]
    return np.nan_to_num(np.concatenate([_nanstat(X, np.nanmean), _nanstat(X, np.nanstd), extra])).astype(np.float32)


_INTERP_DIMS = list(range(0, 10)) + list(range(16, 21))     # probs, pose, geometry


def interpolate_blurred(records: List[FaceRecord]) -> int:
    """Temporal interpolation: metrics of blurred frames are replaced by linear interpolation between the nearest
    sharp frames of the same track (needs >=1 sharp frame). Returns number of frames repaired."""
    sharp = [r for r in records if not r.blurred and not r.ghost]
    bad = [r for r in records if r.blurred and not r.ghost]
    if not sharp or not bad:
        return 0
    ts = np.array([r.t for r in sharp])
    S = np.stack([r.vec for r in sharp])
    for r in bad:
        for d in _INTERP_DIMS:
            ok = np.isfinite(S[:, d])
            if ok.any():
                r.vec[d] = float(np.interp(r.t, ts[ok], S[ok, d]))
        p = np.clip(r.vec[:7], 0, None)
        if np.all(np.isfinite(p)) and p.sum() > 0:
            r.vec[:7] = p / p.sum()
        r.interpolated = True
    return len(bad)


# ── emotion classifier ────────────────────────────────────────────────────────
class EmotionClassifier:
    def __init__(self):
        self._lock = threading.Lock()
        self.model = self.processor = self.device = None
        self.error: Optional[str] = None
        self._tried = False

    def _load(self):
        if self._tried:
            return
        with self._lock:
            if self._tried:
                return
            self._tried = True
            try:
                import torch
                from transformers import AutoImageProcessor, AutoModelForImageClassification
                local_override = os.environ.get("MINDCARE_FACE_MODEL_PATH")
                local_candidates = [local_override] if local_override else []
                local_candidates.append(os.fspath(MODEL_PATHS.vision_hf_dir))
                if not os.environ.get("MINDCARE_MODEL_ROOT"):
                    local_candidates.extend(
                        (
                            os.fspath(MODEL_PATHS.legacy_models / "face"),
                            os.fspath(MODEL_PATHS.legacy_models / "face_finetuned"),
                        )
                    )
                local = next(
                    (
                        candidate for candidate in local_candidates
                        if candidate
                        and is_nonempty_file(os.path.join(candidate, "config.json"))
                        and (
                            is_nonempty_file(os.path.join(candidate, "model.safetensors"))
                            or is_nonempty_file(os.path.join(candidate, "pytorch_model.bin"))
                        )
                    ),
                    None,
                )
                offline = local is not None
                target = local if local is not None else EMOTION_MODEL_ID
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.processor = AutoImageProcessor.from_pretrained(target, cache_dir=HF_CACHE_DIR,
                                                                    local_files_only=offline)
                self.model = AutoModelForImageClassification.from_pretrained(
                    target, cache_dir=HF_CACHE_DIR, local_files_only=offline).to(self.device).eval()
                if self.device.type == "cuda":        # fp16 residency on the 6 GB GPU (~half the VRAM)
                    self.model = self.model.half()
                self._order = []
                for i in range(len(self.model.config.id2label)):
                    lab = str(self.model.config.id2label[i]).lower()
                    lab = {"fearful": "fear", "happiness": "happy", "sadness": "sad", "anger": "angry",
                           "surprised": "surprise"}.get(lab, lab)
                    self._order.append(FER_LABELS.index(lab) if lab in FER_LABELS else -1)
            except Exception as exc:
                self.error = str(exc)
                logger.warning("Face-emotion model unavailable (%s). Geometry/pose still work.", exc)

    def available(self) -> bool:
        try:                                                  # B1: the label-safe module is the single source of truth
            from modules.image_emotion import model as _m
        except ImportError:
            _m = None
        if _m is not None:
            try:
                _m.get_model_and_processor()
                return True
            except Exception as exc:
                self.error = str(exc)
                return False
        self._load()
        return self.model is not None

    def _forward(self, pils) -> np.ndarray:
        import torch
        inp = self.processor(images=pils, return_tensors="pt").to(self.device)
        if getattr(self.model, "dtype", None) == torch.float16:
            inp["pixel_values"] = inp["pixel_values"].half()
        with torch.inference_mode():
            return torch.softmax(self.model(**inp).logits.float(), dim=-1).cpu().numpy()

    def classify_with_details(
        self,
        crops_bgr: List[np.ndarray],
    ) -> List[Tuple[np.ndarray, Optional[Dict[str, float]]]]:
        nan = np.full(7, np.nan, np.float32)
        if not crops_bgr:
            return []
        try:
            from modules.image_emotion import model as _m          # B1: label remap + train-matched preprocessing live ONLY there
        except ImportError:
            _m = None
        if _m is not None:
            try:
                out = []
                for r in _m.classify_faces_batch(crops_bgr):
                    v = np.array([float(r["probabilities"].get(l, 0.0)) for l in FER_LABELS], np.float32)
                    out.append((
                        v / max(float(v.sum()), 1e-8),
                        r.get("attention_regions"),
                    ))
                return out
            except Exception as exc:
                self.error = str(exc)
                logger.warning("Face-emotion model unavailable (%s).", exc)
                return [(nan.copy(), None) for _ in crops_bgr]
        if not self.available():
            return [(nan.copy(), None) for _ in crops_bgr]
        cv2 = _cv2()
        from PIL import Image
        try:
            pils = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr]
            with self._lock:
                probs = self._forward(pils)
                if USE_TTA:
                    probs = (probs + self._forward([p.transpose(Image.FLIP_LEFT_RIGHT) for p in pils])) / 2.0
            out = []
            for row in probs:
                v = np.zeros(7, np.float32)
                for j, p in enumerate(row):
                    if self._order[j] >= 0:
                        v[self._order[j]] = p
                out.append((v / max(v.sum(), 1e-8), None))
            return out
        except Exception as exc:
            logger.warning("Emotion inference failed: %s", exc)
            return [(nan.copy(), None) for _ in crops_bgr]

    def classify(self, crops_bgr: List[np.ndarray]) -> List[np.ndarray]:
        return [probs for probs, _ in self.classify_with_details(crops_bgr)]


# ── tracker / session ─────────────────────────────────────────────────────────
class _Track:
    def __init__(self, tid: int, box: tuple, t: float):
        self.tid, self.box, self.last_t, self.missed, self.n_obs = tid, box, t, 0, 1
        self.projector = AnchorProjector()
        self.ema: Optional[np.ndarray] = None
        self.smooth: Optional[np.ndarray] = None
        self.last_yaw = 0.0
        self.side_episode = False


def _match_score(a: tuple, b: tuple) -> float:
    ca = (a[0] + a[2] / 2, a[1] + a[3] / 2)
    cb = (b[0] + b[2] / 2, b[1] + b[3] / 2)
    size = max(a[2], a[3], b[2], b[3])
    return _iou(a, b) + 0.5 * max(0.0, 1.0 - math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / size)


class IouTracker:
    def __init__(self):
        self.tracks: Dict[int, _Track] = {}
        self._next = 1

    def update(self, dets: List[FaceDet], t: float) -> List[Tuple[_Track, Optional[FaceDet]]]:
        pairs = []
        for tid, tr in self.tracks.items():
            for di, d in enumerate(dets):
                s = _match_score(tr.box, (d.x, d.y, d.w, d.h))
                if s >= 0.3:
                    pairs.append((s, tid, di))
        pairs.sort(reverse=True)
        used_t, used_d, out = set(), set(), []
        for s, tid, di in pairs:
            if tid in used_t or di in used_d:
                continue
            tr, d = self.tracks[tid], dets[di]
            tr.box, tr.last_t, tr.missed = (d.x, d.y, d.w, d.h), t, 0
            tr.n_obs += 1
            used_t.add(tid)
            used_d.add(di)
            out.append((tr, d))
        for di, d in enumerate(dets):
            if di not in used_d:
                tr = _Track(self._next, (d.x, d.y, d.w, d.h), t)
                self.tracks[self._next] = tr
                self._next += 1
                out.append((tr, d))
        for tid in list(self.tracks):
            if tid in used_t or any(tr.tid == tid for tr, _ in out):
                continue
            tr = self.tracks[tid]
            tr.missed += 1
            if tr.missed > MAX_TRACK_MISSED:
                del self.tracks[tid]
            elif tr.missed <= MAX_PROJECT_FRAMES and tr.projector.has_history():
                out.append((tr, None))          # ghost: geometry continues via affine projection
        return out


class VisionSession:
    def __init__(self, stream: bool = False):
        self.tracker = IouTracker()
        self.stream = stream
        self.frames = 0
        self.last_access = time.time()
        self.recent: Deque[FaceRecord] = deque(maxlen=60)
        self.lock = threading.Lock()


class VisionEngine:
    def __init__(self):
        self.detector = EnsembleFaceDetector()
        self.emotion = EmotionClassifier()

    def status(self) -> dict:
        return {"detectors": self.detector.status(), "emotion_model": {"loaded": self.emotion.available(),
                "model_id": EMOTION_MODEL_ID, "error": self.emotion.error}}

    # ── one frame ──────────────────────────────────────────────────────────────
    def _pose_for(self, tr: _Track, det: Optional[FaceDet], W: int, H: int, t: float):
        lm = det.landmarks if det else None
        box = (det.x, det.y, det.w, det.h) if det else None
        pose, source, projected, lm_valid = None, None, False, False
        if lm is not None and len(lm) >= 468:
            anc = lm[ANCHOR_IDX]
            res = estimate_head_pose(anc, W, H)
            if res is not None and res[3] <= PNP_MAX_REPROJ_REL:
                pose, source, lm_valid = res[:3], "mesh", True
                tr.projector.push(t, box, anc, res[0])
                tr.last_yaw = res[0]
        if pose is None:
            proj = tr.projector.project(box)
            if proj is not None:
                anc_p, box_pred = proj
                res = estimate_head_pose(anc_p, W, H)
                if res is not None:
                    pose, source, projected = res[:3], "projected", True
                if box is None:
                    box = box_pred
            if det is not None and det.profile_side:
                direct_sign = -1.0 if PROFILE_CASCADE_LOOKS == "right" else 1.0
                sign = direct_sign if det.profile_side == "direct" else -direct_sign
                if abs(tr.last_yaw) > 20:
                    sign = math.copysign(1.0, tr.last_yaw)
                base = pose or (0.0, 0.0, 0.0)
                yaw = sign * min(90.0, max(PROFILE_YAW_DEG, abs(base[0])))
                pose = (yaw, base[1], base[2])
                source = "projected+profile" if projected else "profile_cascade"
                tr.last_yaw = yaw
        return pose, source, projected, lm_valid, box

    @staticmethod
    def _geometry(lm: np.ndarray) -> Dict[str, float]:
        d = lambda a, b: float(np.linalg.norm(lm[a] - lm[b]))
        iod = max(d(33, 263), 1.0)
        c = lambda v: float(min(max(v, 0.0), 3.0))
        return {"mouth_open": c(d(13, 14) / iod), "mouth_width": c(d(61, 291) / iod),
                "eye_open": c((d(159, 145) + d(386, 374)) / 2 / iod),
                "brow_raise": c((d(105, 159) + d(334, 386)) / 2 / iod),
                "face_aspect": c(d(10, 152) / max(d(234, 454), 1.0))}

    def process_frame(self, sess: VisionSession, frame: np.ndarray, t: float, idx: int = 0) -> List[FaceRecord]:
        cv2 = _cv2()
        H, W = frame.shape[:2]
        sess.frames += 1
        sharp = sharpness(frame)
        blurred = sharp < BLUR_THRESHOLD
        work = unsharp_mask(frame) if blurred else frame        # sharpen only to help detection
        brightness = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) / 255.0
        dets = self.detector.detect(work)
        recs: List[FaceRecord] = []
        crops, crop_rec = [], []
        for tr, det in sess.tracker.update(dets, t):
            pose, source, projected, lm_valid, box = self._pose_for(tr, det, W, H, t)
            if box is None:
                continue
            v = np.full(NF, np.nan, np.float32)
            if pose is not None:
                v[_FI["yaw"]], v[_FI["pitch"]], v[_FI["roll"]] = pose
                yaw = pose[0]
                if abs(yaw) >= SIDE_POSE_DEG and not tr.side_episode:
                    tr.side_episode = True
                    banner("UNSEEN FACE SIDE-POSE TRACKED", track_id=tr.tid, frame=idx, t_sec=round(t, 2),
                           yaw_deg=round(yaw, 1), pitch_deg=round(pose[1], 1), pose_source=source,
                           landmarks_valid=lm_valid, detected_by=det.sources if det else "affine projection only")
                elif abs(yaw) < SIDE_POSE_DEG - 10:
                    tr.side_episode = False
            v[_FI["log_sharp"]] = math.log1p(sharp)
            v[_FI["brightness"]] = brightness
            bx, by, bw, bh = box
            v[_FI["cx"]], v[_FI["cy"]] = (bx + bw / 2) / W, (by + bh / 2) / H
            v[_FI["w_rel"]], v[_FI["h_rel"]] = bw / W, bh / H
            if lm_valid and det is not None and abs(pose[0]) <= GEOMETRY_MAX_YAW:
                for k, val in self._geometry(det.landmarks).items():
                    v[_FI[k]] = val
            v[_FI["lm_valid"]], v[_FI["projected"]] = float(lm_valid), float(projected)
            rec = FaceRecord(t, idx, tr.tid, (bx, by, bw, bh), det.sources if det else ["affine_projection"],
                             det.score if det else 0.0, source, det is None,
                             bool(det and det.profile_side), blurred, blurred, v)
            recs.append(rec)
            if det is not None:
                x0, y0 = max(0, int(bx - FACE_CROP_PAD * bw)), max(0, int(by - FACE_CROP_PAD * bh))
                x1, y1 = min(W, int(bx + (1 + FACE_CROP_PAD) * bw)), min(H, int(by + (1 + FACE_CROP_PAD) * bh))
                crop = frame[y0:y1, x0:x1]
                if crop.size:
                    crops.append(crop)
                    crop_rec.append((rec, tr))
        try:
            from modules.image_emotion.model import smooth_emotion_sequence
        except ImportError:
            smooth_emotion_sequence = None
        for (rec, tr), (probs, attention_regions) in zip(
            crop_rec,
            self.emotion.classify_with_details(crops),
        ):
            if np.all(np.isfinite(probs)):
                yaw = rec.vec[_FI["yaw"]]
                w_pose = max(0.15, math.cos(math.radians(min(abs(yaw), 85.0))) ** 2) if np.isfinite(yaw) else 1.0
                a = EMA_ALPHA * w_pose * (0.4 if rec.blurred else 1.0)
                if tr.ema is None:
                    tr.ema = probs.copy()
                elif smooth_emotion_sequence is not None:
                    previous = {
                        label: float(tr.ema[index])
                        for index, label in enumerate(FER_LABELS)
                    }
                    current = {
                        label: float(probs[index])
                        for index, label in enumerate(FER_LABELS)
                    }
                    smoothed = smooth_emotion_sequence(
                        [previous, current],
                        alpha=a,
                    )
                    tr.ema = np.array(
                        [smoothed[label] for label in FER_LABELS],
                        dtype=np.float32,
                    )
                else:
                    tr.ema = (1 - a) * tr.ema + a * probs
                rec.vec[:7] = tr.ema
            rec.attention_regions = attention_regions
        if sess.stream:                                              # live webcam: nan-aware EMA smoothing
            smooth_dims = [_FI[k] for k in ("yaw", "pitch", "roll", "mouth_open", "mouth_width", "eye_open",
                                            "brow_raise", "face_aspect")]
            trk = {tr.tid: tr for tr in sess.tracker.tracks.values()}
            for rec in recs:
                tr = trk.get(rec.track_id)
                if tr is None:
                    continue
                a = 0.2 if rec.blurred else 0.6
                if tr.smooth is None:
                    tr.smooth = rec.vec.copy()
                else:
                    for d in smooth_dims:
                        x = rec.vec[d]
                        if np.isfinite(x):
                            tr.smooth[d] = x if not np.isfinite(tr.smooth[d]) else (1 - a) * tr.smooth[d] + a * x
                        rec.vec[d] = tr.smooth[d]
        sess.recent.extend(recs)
        return recs

    # ── image ──────────────────────────────────────────────────────────────────
    def analyze_frame_public(self, frame: np.ndarray, sess: Optional[VisionSession] = None, t: float = 0.0,
                             idx: int = 0, extra: Optional[dict] = None) -> Tuple[dict, List[FaceRecord]]:
        sess = sess or VisionSession(stream=False)
        recs = [r for r in self.process_frame(sess, frame, t, idx) if not r.ghost]
        result = {"timestamp": _utc(), "disclaimer": DIAGNOSTIC_DISCLAIMER, "is_diagnosis": False,
                  "num_faces": len(recs), "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
                  "backends": self.detector.status()}
        if extra:
            result.update(extra)
        if not recs:
            result.update({"face_detected": False, "emotion": None, "confidence": 0.0, "probabilities": {},
                           "attention_regions": None,
                           "faces": [], "reason": "No face detected (frontal, profile and upscaled passes all failed)."})
            return result, []
        recs.sort(key=lambda r: -(r.det_score * r.box[2] * r.box[3]))
        prim = recs[0].to_public()
        have_emotion = bool(prim["probabilities"])
        result.update({
            "face_detected": True, "faces": [r.to_public() for r in recs],
            "emotion": prim["emotion"] if have_emotion else "unavailable",
            "confidence": prim["confidence"], "probabilities": prim["probabilities"],
            "pose": prim["pose"], "geometry": prim["geometry"], "quality": prim["quality"],
            "attention_regions": prim["attention_regions"],
            "reason": None if have_emotion else
            f"Face found and pose/geometry computed, but the expression model is not loaded ({self.emotion.error}).",
        })
        return result, recs

    def analyze_image(self, path: str, frame_transform: Optional[Callable] = None) -> Tuple[dict, List[FaceRecord]]:
        frame = read_image(path)
        if frame_transform:
            frame = frame_transform(frame)
        return self.analyze_frame_public(frame)

    # ── video ──────────────────────────────────────────────────────────────────
    def analyze_video(self, path: str, sample_fps: float = VIDEO_SAMPLE_FPS, max_frames: int = MAX_VIDEO_FRAMES,
                      frame_transform: Optional[Callable] = None, quiet: bool = False) -> dict:
        cv2 = _cv2()
        if not os.path.isfile(path):
            raise VisionError(f"Video not found: {path}")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise VisionError("Could not open video (corrupt or unsupported codec).")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = n_total / fps if n_total > 0 else 0.0
        eff = max(0.2, min(sample_fps, max_frames / duration) if duration > 0 else sample_fps)
        step = max(1, int(round(fps / eff)))
        sess = VisionSession(stream=False)
        records: List[FaceRecord] = []
        i = processed = 0
        t_last = 0.0
        if not quiet:
            banner("VIDEO ANALYSIS START", file=os.path.basename(path), fps=round(fps, 2), frames=n_total,
                   duration_sec=round(duration, 1), sample_fps=round(eff, 2))
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    if frame_transform:
                        frame = frame_transform(frame)
                    t_last = i / fps
                    records.extend(self.process_frame(sess, frame, t_last, i))
                    processed += 1
                    if processed >= max_frames:
                        break
            i += 1
        cap.release()
        duration = duration or t_last
        by_track: Dict[int, List[FaceRecord]] = {}
        for r in records:
            by_track.setdefault(r.track_id, []).append(r)
        repaired = sum(interpolate_blurred(rs) for rs in by_track.values())
        real = {tid: [r for r in rs if not r.ghost] for tid, rs in by_track.items()}
        real = {tid: rs for tid, rs in real.items() if rs}
        primary = max(real, key=lambda k: (len(real[k]), np.mean([r.box[2] * r.box[3] for r in real[k]]))) if real else None
        tracks = {}
        for tid, rs in by_track.items():
            vecs = np.stack([r.vec for r in rs])
            pm = _nanstat(vecs[:, :7], np.nanmean)
            yaw = vecs[:, _FI["yaw"]]
            av = aggregate_vision_vector(rs)
            tracks[str(tid)] = {
                "num_observations": len(rs), "first_seen": round(rs[0].t, 2), "last_seen": round(rs[-1].t, 2),
                "emotion_distribution": {l: round(float(pm[k]), 4) for k, l in enumerate(FER_LABELS)},
                "dominant_emotion": FER_LABELS[int(np.argmax(pm))] if pm.sum() > 0 else None,
                "yaw_mean": _finite(np.nanmean(yaw)) if np.isfinite(yaw).any() else None,
                "side_pose_fraction": round(float(np.mean(np.abs(yaw[np.isfinite(yaw)]) >= SIDE_POSE_DEG)), 3) if np.isfinite(yaw).any() else 0.0,
                "projected_fraction": round(float(av[NF * 2 + 5]), 3), "blur_fraction": round(float(av[NF * 2 + 4]), 3),
                "head_speed_rel_per_sec": round(float(av[NF * 2]), 4), "pacing_index": round(float(av[NF * 2 + 1]), 4),
            }
        timeline = []
        if primary is not None:
            step_tl = max(1, len(by_track[primary]) // 300)
            timeline = [r.to_public() for r in by_track[primary][::step_tl]]
        summary = {
            "status": "success", "duration_sec": round(duration, 2), "fps": round(fps, 2), "frames_total": n_total,
            "frames_processed": processed, "sample_fps": round(eff, 2), "tracked_people": len(real),
            "primary_track": primary, "tracks": tracks, "timeline": timeline,
            "blurred_frames_repaired": repaired, "backends": self.detector.status(),
            "disclaimer": DIAGNOSTIC_DISCLAIMER, "is_diagnosis": False,
        }
        if not quiet:
            banner("VIDEO ANALYSIS DONE", tracked_people=len(real), primary_track=primary,
                   blurred_repaired=repaired, side_pose_tracks=[k for k, v in tracks.items() if v["side_pose_fraction"] > 0])
        _best_face_uri = None
        _vid_indicators = {}
        try:
            _pri_recs = by_track.get(primary, []) if primary is not None else []
            if _pri_recs:
                _probs_mat = np.stack([r.probs for r in _pri_recs if getattr(r, "probs", None) is not None])
                _mean_p = np.nanmean(_probs_mat, axis=0)
                _p_dict = {l: float(_mean_p[k]) for k, l in enumerate(FER_LABELS)}
                _au_keys = ("AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU12", "AU15", "AU25", "AU43")
                _mean_aus = {}
                for _ak in _au_keys:
                    _vals = [float(r.aus[_ak]) for r in _pri_recs if isinstance(getattr(r, "aus", None), dict) and _ak in r.aus]
                    if _vals:
                        _mean_aus[_ak] = float(np.mean(_vals))
                _pitches = [abs(float(r.pitch)) for r in _pri_recs if getattr(r, "pitch", None) is not None]
                _mean_pitch = float(np.mean(_pitches)) if _pitches else 0.0
                _vid_indicators = {
                    "affective_flatness": round(min(1.0, max(0.0, 0.55 * _p_dict.get("neutral", 0.0) + 0.45 * _p_dict.get("sad", 0.0) - 0.5 * _mean_aus.get("AU12", 0.0))), 3),
                    "psychomotor_slumping": round(min(1.0, max(0.0, _mean_pitch / 28.0 + 0.25 * _mean_aus.get("AU43", 0.0))), 3),
                    "masked_affect": round(min(1.0, max(0.0, _mean_aus.get("AU12", 0.0) * (_p_dict.get("sad", 0.0) + _p_dict.get("fear", 0.0)))), 3),
                    "upper_face_tension": round(min(1.0, max(0.0, 0.65 * _mean_aus.get("AU04", 0.0) + 0.35 * _mean_aus.get("AU01", 0.0))), 3),
                }
            from modules.image_emotion.detector import render_annotated_face
            _cap2 = cv2.VideoCapture(path)
            _mid_idx = max(0, int(n_total // 2))
            if _mid_idx > 0:
                _cap2.set(cv2.CAP_PROP_POS_FRAMES, _mid_idx)
            for _step in range(15):
                _ok2, _fr2 = _cap2.read()
                if not _ok2:
                    break
                _dets2 = self.detector.detect(_fr2)
                if _dets2:
                    _d0 = _dets2
                    _box0 = getattr(_d0, "bbox", None) or (_d0.get("bbox") if isinstance(_d0, dict) else None)
                    _lms0 = getattr(_d0, "landmarks", None) or (_d0.get("landmarks") if isinstance(_d0, dict) else None)
                    _top_em = (tracks.get(primary, {}) or {}).get("dominant_emotion", "sad")
                    _top_cf = float((tracks.get(primary, {}) or {}).get("mean_confidence", 0.5))
                    if _box0 is not None and _lms0 is not None:
                        _best_face_uri = render_annotated_face(_fr2, _box0, _lms0, emotion=_top_em, confidence=_top_cf)
                    if _best_face_uri:
                        break
            _cap2.release()
        except Exception as _vf_exc:
            logger.info("Video face overlay/indicator enrichment skipped: %s", _vf_exc)

        return {"summary": summary, "records": by_track, "primary": primary,
                "primary_records": by_track.get(primary, []) if primary is not None else [],
                "vision_vector": aggregate_vision_vector(by_track[primary]) if primary is not None else None,
                "clinical_indicators": _vid_indicators,
                "annotated_face_b64_uri": _best_face_uri,
                "duration": duration}

    # ── live webcam (stateful) ─────────────────────────────────────────────────
    def analyze_stream_frame(self, sess: VisionSession, frame: np.ndarray) -> dict:
        with sess.lock:
            sess.last_access = time.time()
            res, recs = self.analyze_frame_public(frame, sess, t=sess.last_access, idx=sess.frames)
            rolling = [r for r in sess.recent if not r.ghost]
            res["session"] = {"frames_seen": sess.frames, "tracked_faces": len(sess.tracker.tracks),
                              "rolling_vector_ready": len(rolling) >= 3}
            if rolling:
                pm = _nanstat(np.stack([r.probs for r in rolling]), np.nanmean)
                res["session"]["rolling_emotion"] = {l: round(float(pm[k]), 4) for k, l in enumerate(FER_LABELS)}
            return res


_vision: Optional[VisionEngine] = None
_vision_lock = threading.Lock()


def get_vision() -> VisionEngine:
    global _vision
    if _vision is None:
        with _vision_lock:
            if _vision is None:
                _vision = VisionEngine()
    return _vision


class _SessionStore:
    def __init__(self):
        self._s: Dict[str, VisionSession] = {}
        self._lock = threading.Lock()

    def get(self, sid: str) -> VisionSession:
        with self._lock:
            now = time.time()
            for k in [k for k, v in self._s.items() if now - v.last_access > 1800]:
                del self._s[k]                      # in-memory tracker state only; no files are touched
            if len(self._s) > 64 and sid not in self._s:
                del self._s[min(self._s, key=lambda k: self._s[k].last_access)]
            if sid not in self._s:
                self._s[sid] = VisionSession(stream=True)
            return self._s[sid]


SESSIONS = _SessionStore()


# ══════════════════════════════════════════════════════════════════════════════
# 5. AUDIO / URDU ENGINE  (Whisper language="ur", task="transcribe" + Librosa prosody)
# ══════════════════════════════════════════════════════════════════════════════
TARGET_SR = 16000
MAX_AUDIO_SEC = float(os.environ.get("MINDCARE_MAX_AUDIO_SEC", "1800"))
MIN_AUDIO_SEC = float(os.environ.get("MINDCARE_MIN_AUDIO_SEC", "0.5"))
PITCH_PYIN_MAX_SEC = float(os.environ.get("MINDCARE_PYIN_MAX_SEC", "90"))
WHISPER_SIZE = os.environ.get(
    "MINDCARE_WHISPER_SIZE",
    os.environ.get("MINDCARE_WHISPER_MODEL", "small"),
)
URDU_PROMPT = "یہ ایک اردو گفتگو ہے۔"
N_MFCC = 20

ACOUSTIC_FEATURE_NAMES = (
    [f"mfcc{i}_mean" for i in range(N_MFCC)] + [f"mfcc{i}_std" for i in range(N_MFCC)] +
    [f"dmfcc{i}_mean" for i in range(N_MFCC)] +
    ["f0_mean", "f0_std_hz", "f0_std_st", "f0_p5", "f0_p95", "f0_range", "f0_slope_hz_s", "f0_voiced_frac", "f0_jitter"] +
    ["rms_mean", "rms_std", "rms_max", "rms_dyn_db"] +
    ["centroid_mean", "centroid_std", "bandwidth_mean", "rolloff_mean", "flatness_mean", "zcr_mean", "contrast_mean"] +
    ["band_0_500", "band_500_2000", "band_2000_4000", "band_4000_8000"] +
    ["pause_ratio", "pause_mean_sec", "speech_rate_wps", "articulation_rate_wps", "voiced_segments_per_sec"])
ACOUSTIC_DIM = len(ACOUSTIC_FEATURE_NAMES)
_AI = {n: i for i, n in enumerate(ACOUSTIC_FEATURE_NAMES)}


class AudioError(ValueError):
    pass


def load_audio_any(path: str, sr: int = TARGET_SR) -> Tuple[np.ndarray, int, float]:
    """Decode wav/mp3/flac/ogg/m4a (or the audio track of a video, if ffmpeg is present) to mono float32."""
    import librosa
    if not os.path.isfile(path):
        raise AudioError(f"Audio not found: {path}")
    try:
        wave, _ = librosa.load(path, sr=sr, mono=True)
    except Exception as exc:
        raise AudioError(f"Could not decode audio ({exc}).") from exc
    dur = len(wave) / sr
    if wave.size == 0 or dur < MIN_AUDIO_SEC:
        raise AudioError(f"Audio too short ({dur:.2f}s); minimum is {MIN_AUDIO_SEC}s.")
    if dur > MAX_AUDIO_SEC:
        raise AudioError(f"Audio too long ({dur:.0f}s); maximum is {MAX_AUDIO_SEC:.0f}s.")
    return wave.astype(np.float32), sr, dur


def assess_audio_quality(wave: np.ndarray) -> dict:
    if wave.size == 0:
        return {"rms": 0.0, "clipping_ratio": 0.0, "label": "poor (empty)", "ok": False}
    rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
    clip = float(np.mean(np.abs(wave) >= 0.99))
    if clip > 0.01:
        return {"rms": rms, "clipping_ratio": clip, "label": "poor (clipping)", "ok": False}
    if rms < 0.003:
        return {"rms": rms, "clipping_ratio": clip, "label": "poor (very low energy)", "ok": False}
    return {"rms": rms, "clipping_ratio": clip, "label": "fair" if rms < 0.01 else "good", "ok": True}


def extract_acoustic_features(wave: np.ndarray, sr: int = TARGET_SR,
                              word_count: Optional[float] = None) -> Tuple[np.ndarray, Dict[str, float]]:
    """Tone / pitch (F0 contour) / MFCC / spectral-energy / rhythm features -> fixed vector (ACOUSTIC_DIM)."""
    import librosa
    y = np.asarray(wave, np.float32)
    f = {n: 0.0 for n in ACOUSTIC_FEATURE_NAMES}
    if y.size < 2048:
        return np.zeros(ACOUSTIC_DIM, np.float32), f
    n_fft, hop = 1024, 256
    total = len(y) / sr
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S ** 2, sr=sr)), n_mfcc=N_MFCC)
    dm = librosa.feature.delta(mfcc) if mfcc.shape[1] >= 9 else np.zeros_like(mfcc)
    for i in range(N_MFCC):
        f[f"mfcc{i}_mean"], f[f"mfcc{i}_std"], f[f"dmfcc{i}_mean"] = float(mfcc[i].mean()), float(mfcc[i].std()), float(dm[i].mean())
    # pitch contour
    try:
        if total <= PITCH_PYIN_MAX_SEC:
            f0, _, _ = librosa.pyin(y, fmin=65, fmax=500, sr=sr, frame_length=n_fft, hop_length=hop)
        else:
            f0 = librosa.yin(y, fmin=65, fmax=500, sr=sr, frame_length=n_fft, hop_length=hop)
            r = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0][:len(f0)]
            f0 = np.where(r > 0.5 * np.median(r), f0, np.nan)
        idx = np.where(np.isfinite(f0))[0]
        v = f0[idx]
        if v.size >= 3:
            f["f0_mean"], f["f0_std_hz"] = float(v.mean()), float(v.std())
            f["f0_std_st"] = float(np.std(12 * np.log2(v / v.mean())))
            f["f0_p5"], f["f0_p95"] = float(np.percentile(v, 5)), float(np.percentile(v, 95))
            f["f0_range"] = f["f0_p95"] - f["f0_p5"]
            f["f0_voiced_frac"] = float(v.size / len(f0))
            if v.size >= 5:
                f["f0_slope_hz_s"] = float(np.polyfit(idx * hop / sr, v, 1)[0])
            cons = np.diff(idx) == 1
            if cons.any():
                f["f0_jitter"] = float(np.abs(np.diff(v))[cons].mean() / v.mean())
    except Exception as exc:
        logger.info("F0 extraction skipped: %s", exc)
    rms = librosa.feature.rms(S=S, frame_length=n_fft, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-8)
    f["rms_mean"], f["rms_std"], f["rms_max"] = float(rms.mean()), float(rms.std()), float(rms.max())
    f["rms_dyn_db"] = float(np.percentile(db, 95) - np.percentile(db, 5))
    cen = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    f["centroid_mean"], f["centroid_std"] = float(cen.mean()), float(cen.std())
    f["bandwidth_mean"] = float(librosa.feature.spectral_bandwidth(S=S, sr=sr)[0].mean())
    f["rolloff_mean"] = float(librosa.feature.spectral_rolloff(S=S, sr=sr)[0].mean())
    f["flatness_mean"] = float(librosa.feature.spectral_flatness(S=S)[0].mean())
    f["zcr_mean"] = float(librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)[0].mean())
    try:
        f["contrast_mean"] = float(librosa.feature.spectral_contrast(S=S, sr=sr, fmin=100.0, n_bands=4).mean())
    except Exception:
        pass
    P, freqs = S ** 2, librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    tot = float(P.sum()) + 1e-12
    for name, lo, hi in (("band_0_500", 0, 500), ("band_500_2000", 500, 2000),
                         ("band_2000_4000", 2000, 4000), ("band_4000_8000", 4000, 8001)):
        f[name] = float(P[(freqs >= lo) & (freqs < hi)].sum() / tot)
    iv = librosa.effects.split(y, top_db=30, frame_length=n_fft, hop_length=hop)
    speech = float(sum(e - s for s, e in iv)) / sr
    gaps = [(iv[i + 1][0] - iv[i][1]) / sr for i in range(len(iv) - 1)]
    gaps = [g for g in gaps if g > 0.15]
    f["pause_ratio"] = float(max(0.0, 1.0 - speech / total))
    f["pause_mean_sec"] = float(np.mean(gaps)) if gaps else 0.0
    f["voiced_segments_per_sec"] = float(len(iv) / total)
    if word_count:
        f["speech_rate_wps"] = float(word_count / total)
        f["articulation_rate_wps"] = float(word_count / max(speech, 1e-3))
    vec = np.nan_to_num(np.array([f[n] for n in ACOUSTIC_FEATURE_NAMES], np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return vec, {n: float(vec[i]) for i, n in enumerate(ACOUSTIC_FEATURE_NAMES)}


def summarize_prosody(f: Dict[str, float]) -> Dict[str, Any]:
    """Human-readable subset (raw numbers; no clinical labels)."""
    r = lambda k, n=2: round(f.get(k, 0.0), n)
    return {"f0_mean_hz": r("f0_mean", 1), "f0_range_hz": r("f0_range", 1), "pitch_variability_semitones": r("f0_std_st"),
            "f0_slope_hz_per_sec": r("f0_slope_hz_s"), "voiced_fraction": r("f0_voiced_frac"), "jitter": r("f0_jitter", 4),
            "energy_rms_mean": r("rms_mean", 4), "energy_dynamic_range_db": r("rms_dyn_db", 1),
            "spectral_centroid_hz": r("centroid_mean", 0), "pause_ratio": r("pause_ratio"),
            "speech_rate_words_per_sec": r("speech_rate_wps"), "mfcc_mean_first5": [r(f"mfcc{i}_mean") for i in range(5)],
            "spectral_energy_bands": {k: r(k, 4) for k in ("band_0_500", "band_500_2000", "band_2000_4000", "band_4000_8000")}}


# ── Whisper (Urdu) ────────────────────────────────────────────────────────────
WHISPER_OPTIONS = {
    "language": "ur", "task": "transcribe", "beam_size": 5, "best_of": 5, "temperature": (0.0, 0.2, 0.4),
    "condition_on_previous_text": False,          # stops Urdu repetition loops on long audio
    "no_speech_threshold": 0.5, "compression_ratio_threshold": 2.4, "logprob_threshold": -1.0,
    "initial_prompt": URDU_PROMPT, "word_timestamps": True,
    "vad_filter": True, "vad_min_silence_ms": 500, "vad_speech_pad_ms": 200,
}


class UrduSpeechEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self.backend: Optional[str] = None
        self.model = None
        self.error: Optional[str] = None
        self._tried = False
        self.device = "cpu"

    def _local(self, *names) -> Optional[str]:
        candidates = [MODEL_PATHS.audio_whisper_dir]
        candidates.extend(MODEL_PATHS.audio_whisper_dir.parent / n for n in names)
        for candidate in candidates:
            p = os.fspath(candidate)
            if os.path.isdir(p) and any(
                is_nonempty_file(os.path.join(p, filename))
                for filename in ("model.bin", "model.safetensors", "pytorch_model.bin")
            ):
                return p
        return None

    def _load(self):
        if self._tried:
            return
        with self._lock:
            if self._tried:
                return
            self._tried = True
            errs, order = [], [os.environ.get("MINDCARE_ASR_BACKEND")] if os.environ.get("MINDCARE_ASR_BACKEND") else ["faster", "openai", "hf"]
            self.device = "cpu"
            for b in order:
                try:
                    if b == "faster":
                        from faster_whisper import WhisperModel
                        loc = self._local(f"faster-whisper-{WHISPER_SIZE}", f"whisper-{WHISPER_SIZE}-ct2")
                        self.model = WhisperModel(
                            loc or WHISPER_SIZE,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=2,
                            num_workers=1,
                            download_root=HF_CACHE_DIR,
                            local_files_only=bool(loc),
                        )
                    elif b == "openai":
                        import whisper
                        self.model = whisper.load_model(WHISPER_SIZE, device=self.device, download_root=HF_CACHE_DIR)
                    else:
                        from transformers import pipeline
                        loc = self._local(f"whisper-{WHISPER_SIZE}")
                        self.model = pipeline("automatic-speech-recognition", model=loc or f"openai/whisper-{WHISPER_SIZE}",
                                              device=0 if self.device == "cuda" else -1, chunk_length_s=30)
                    self.backend = b
                    banner("URDU ASR ENGINE READY", backend=b, model=WHISPER_SIZE, device=self.device,
                           language="ur", task="transcribe")
                    return
                except Exception as exc:
                    errs.append(f"{b}: {exc}")
            self.error = " | ".join(errs) or "no ASR backend"
            logger.warning("No Whisper backend available: %s", self.error)

    def available(self) -> bool:
        self._load()
        return self.model is not None

    def status(self) -> dict:
        return {"initialized": self._tried, "backend": self.backend, "model": WHISPER_SIZE, "error": self.error,
                "options": {k: (list(v) if isinstance(v, tuple) else v) for k, v in WHISPER_OPTIONS.items()}}

    def transcribe(self, wave: np.ndarray, sr: int = TARGET_SR) -> dict:
        base = {"available": False, "text": "", "segments": [], "language": "ur", "backend": None, "error": None}
        if not self.available():
            base["error"] = self.error
            return base
        o = WHISPER_OPTIONS
        try:
            with self._lock:
                segs = []
                if self.backend == "faster":
                    it, _info = self.model.transcribe(
                        wave, language=o["language"], task=o["task"], beam_size=o["beam_size"], best_of=o["best_of"],
                        temperature=list(o["temperature"]), condition_on_previous_text=False,
                        vad_filter=False, vad_parameters={"min_silence_duration_ms": o["vad_min_silence_ms"],
                                                         "speech_pad_ms": o["vad_speech_pad_ms"]},
                        no_speech_threshold=o["no_speech_threshold"], compression_ratio_threshold=o["compression_ratio_threshold"],
                        log_prob_threshold=o["logprob_threshold"], initial_prompt=o["initial_prompt"], word_timestamps=True)
                    for s in it:
                        segs.append({"start": float(s.start), "end": float(s.end), "text": s.text.strip(),
                                     "avg_logprob": float(s.avg_logprob), "no_speech_prob": float(s.no_speech_prob)})
                elif self.backend == "openai":
                    res = self.model.transcribe(
                        wave, language=o["language"], task=o["task"], beam_size=o["beam_size"], best_of=o["best_of"],
                        temperature=o["temperature"], condition_on_previous_text=False, initial_prompt=o["initial_prompt"],
                        word_timestamps=True, no_speech_threshold=o["no_speech_threshold"],
                        compression_ratio_threshold=o["compression_ratio_threshold"],
                        logprob_threshold=o["logprob_threshold"], fp16=(self.device == "cuda"), verbose=None)
                    for s in res.get("segments", []):
                        segs.append({"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip(),
                                     "avg_logprob": float(s.get("avg_logprob", 0.0)), "no_speech_prob": float(s.get("no_speech_prob", 0.0))})
                else:
                    out = self.model({"raw": wave, "sampling_rate": sr}, return_timestamps=True,
                                     generate_kwargs={"language": o["language"], "task": o["task"], "num_beams": o["beam_size"]})
                    for c in out.get("chunks", []) or [{"timestamp": (0.0, len(wave) / sr), "text": out.get("text", "")}]:
                        a, b = c.get("timestamp") or (0.0, len(wave) / sr)
                        segs.append({"start": float(a or 0.0), "end": float(b if b is not None else len(wave) / sr),
                                     "text": c["text"].strip(), "avg_logprob": 0.0, "no_speech_prob": 0.0})
        except Exception as exc:
            base["error"] = f"transcription failed: {exc}"
            base["backend"] = self.backend
            return base
        cleaned, prev, rep = [], None, 0
        for s in segs:
            s["text"] = normalize_urdu(s["text"])
            if not s["text"] or (s["no_speech_prob"] > 0.6 and s["avg_logprob"] < -1.0):
                continue
            rep = rep + 1 if s["text"] == prev else 0
            prev = s["text"]
            if rep >= 2:                                   # drop hallucinated repetition loops
                continue
            cleaned.append(s)
        return {"available": True, "text": normalize_urdu(" ".join(s["text"] for s in cleaned)), "segments": cleaned,
                "language": "ur", "backend": self.backend, "model": WHISPER_SIZE, "error": None}


_asr = None
_asr_lock = threading.Lock()


def get_asr() -> Any:
    global _asr
    if _asr is None:
        with _asr_lock:
            if _asr is None:
                from modules.audio_emotion.urdu_asr import get_urdu_asr

                _asr = get_urdu_asr()
    return _asr


# ── multilingual text embedder (+ deterministic hashing fallback) ──────────────
TEXT_EMB_DIM = 384
EMBEDDER_ID_ENV = os.environ.get("MINDCARE_MULTILINGUAL_EMBEDDER", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


class TextEmbedder:
    def __init__(self):
        self._lock = threading.Lock()
        self._tried = False
        self._model = None
        self.embedder_id = "hash-char-ngram-384"

    def _load(self):
        if self._tried:
            return
        with self._lock:
            if self._tried:
                return
            self._tried = True
            try:
                from sentence_transformers import SentenceTransformer
                loc = os.fspath(MODEL_PATHS.text_embedder_dir)
                off = is_nonempty_file(os.path.join(loc, "modules.json"))
                self._model = (
                    SentenceTransformer(loc, device="cpu")
                    if off
                    else SentenceTransformer(
                        EMBEDDER_ID_ENV,
                        cache_folder=HF_CACHE_DIR,
                        local_files_only=off,
                        device="cpu",
                    )
                )
                _dim_method = getattr(self._model, "get_embedding_dimension", None) or \
                              self._model.get_sentence_embedding_dimension
                if _dim_method() != TEXT_EMB_DIM:
                    raise ValueError("embedder dim != 384")
                self.embedder_id = EMBEDDER_ID_ENV
            except Exception as exc:
                self._model = None
                logger.warning("Multilingual embedder unavailable (%s); using hashing char-n-gram embedder.", exc)

    @staticmethod
    def _hash(text: str) -> np.ndarray:
        t = " " + normalize_urdu(text).lower() + " "
        v = np.zeros(TEXT_EMB_DIM, np.float32)
        for n in (2, 3, 4):
            for i in range(len(t) - n + 1):
                h = zlib.crc32(t[i:i + n].encode("utf-8", "ignore"))
                v[h % TEXT_EMB_DIM] += 1.0 if (h >> 16) & 1 else -1.0
        v = np.sign(v) * np.log1p(np.abs(v))
        return v / (np.linalg.norm(v) + 1e-8)

    def encode(self, texts: List[str]) -> np.ndarray:
        self._load()
        if not texts:
            return np.zeros((0, TEXT_EMB_DIM), np.float32)
        if self._model is not None:
            try:
                with self._lock:
                    return np.asarray(self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False), np.float32)
            except Exception as exc:
                logger.warning("Embedder failed (%s); using hashing fallback for this call.", exc)
        return np.stack([self._hash(t) for t in texts]).astype(np.float32)

    def current_id(self) -> str:
        self._load()
        return self.embedder_id


_embedder = TextEmbedder()


def get_embedder() -> TextEmbedder:
    return _embedder


# ── optional English-trained speech-emotion model (low reliability for Urdu) ───
class SERBackend:
    MODEL_ID = os.environ.get("MINDCARE_AUDIO_EMOTION_MODEL", "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition")

    def __init__(self):
        self._lock = threading.Lock()
        self._tried = False
        self.model = self.fe = self.device = None
        self.error: Optional[str] = None
        self.names: Optional[List[str]] = None            # output order (lower-case labels)
        self.source = "wav2vec2_english_ser"              # reported as the result's `model`

    def _load_mindcare(self) -> bool:
        """1st choice: the fine-tuned MindCare 6-class SER (model_files/audio/urdu_ser_mindcare), loaded fully offline.
        Shares the single fp16 copy held by modules.audio_emotion.model (no duplicate VRAM use). Returns False when the
        folder is absent or its labels do not map 1:1 onto sad/anxious/angry/happy/neutral/surprise -> English fallback."""
        try:
            from modules.audio_emotion.model import _get_mindcare_state
            st = _get_mindcare_state()
            if st is None:
                return False
            self.model, self.fe, self.device = st["model"], st["fe"], st["device"]
            self.names, self.source = list(st["names"]), "wav2vec2_urdu_mindcare"
            return True
        except Exception as exc:
            logger.warning("MindCare Urdu SER unavailable (%s); falling back to %s.", exc, self.MODEL_ID)
            self.model = self.fe = self.device = self.names = None
            return False

    def _load(self):
        if self._tried:
            return
        with self._lock:
            if self._tried:
                return
            self._tried = True
            if self._load_mindcare():
                return
            try:
                import torch
                from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
                loc = os.fspath(MODEL_PATHS.audio_english_hf_dir)
                off = (
                    is_nonempty_file(os.path.join(loc, "config.json"))
                    and (
                        is_nonempty_file(os.path.join(loc, "model.safetensors"))
                        or is_nonempty_file(os.path.join(loc, "pytorch_model.bin"))
                    )
                )
                tgt = loc if off else self.MODEL_ID
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.fe = Wav2Vec2FeatureExtractor.from_pretrained(tgt, cache_dir=HF_CACHE_DIR, local_files_only=off)
                self.model = Wav2Vec2ForSequenceClassification.from_pretrained(
                    tgt, cache_dir=HF_CACHE_DIR, local_files_only=off).to(self.device).eval()
                if self.device.type == "cuda":        # fp16 residency on the 6 GB GPU (~half the VRAM)
                    self.model = self.model.half()
                self.names = [str(self.model.config.id2label[i]).lower()
                              for i in range(len(self.model.config.id2label))]
            except Exception as exc:
                self.error = str(exc)

    def predict(self, wave: np.ndarray) -> Optional[Dict[str, float]]:
        self._load()
        if self.model is None:
            return None
        try:
            import torch
            w = wave[: TARGET_SR * 30]
            with self._lock, torch.inference_mode():
                x = self.fe(w, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)["input_values"].to(self.device)
                if self.model.dtype == torch.float16:
                    x = x.half()
                p = torch.softmax(self.model(x).logits.float(), dim=-1)[0].cpu().numpy()
            # Always return MindCare's 6 classes (sad, anxious, angry, happy, neutral, surprise): the MindCare model is
            # already in that space; the English 8-class checkpoint is mapped (disgust->angry, fearful->anxious, calm->neutral).
            names = self.names or [str(self.model.config.id2label[i]).lower() for i in range(len(p))]
            raw = {n: float(v) for n, v in zip(names, p)}
            try:
                from modules.audio_emotion.semantic_fusion import to_six
                return to_six(raw) or raw
            except Exception:
                return raw
        except Exception as exc:
            logger.warning("SER inference failed: %s", exc)
            return None


_ser = SERBackend()


# ══════════════════════════════════════════════════════════════════════════════
# 6. FUSION NETWORK + RUNTIME + HIGH-LEVEL ANALYZERS
# ══════════════════════════════════════════════════════════════════════════════
FUSION_EMOTIONS = ["normal", "happy", "sad", "angry", "frustrated", "anxious"]
FUSION_VERSION = 1
MODALITIES = ["vision", "acoustic", "text"]
MODALITY_DIMS = {"vision": VISION_DIM, "acoustic": ACOUSTIC_DIM, "text": TEXT_EMB_DIM}
_FUSION_CLS = None


def get_fusion_net_class():
    """Multi-task, modality-masked fusion network (built lazily so torch is optional at import time).
    Tasks: emotion (6-way), distress score (0..1), and per-modality reconstruction (self-supervised +
    novelty score). Any subset of modalities may be absent at inference."""
    global _FUSION_CLS
    if _FUSION_CLS is None:
        import torch
        import torch.nn as nn

        class MultimodalFusionNet(nn.Module):
            def __init__(self, vision_dim=VISION_DIM, acoustic_dim=ACOUSTIC_DIM, text_dim=TEXT_EMB_DIM,
                         hidden=128, n_emotions=len(FUSION_EMOTIONS), dropout=0.3):
                super().__init__()

                def enc(d):
                    return nn.Sequential(nn.Linear(d, hidden * 2), nn.GELU(), nn.LayerNorm(hidden * 2),
                                         nn.Dropout(dropout), nn.Linear(hidden * 2, hidden), nn.GELU())
                self.enc = nn.ModuleList([enc(vision_dim), enc(acoustic_dim), enc(text_dim)])
                self.gate = nn.Linear(hidden, 1)
                self.trunk = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU())
                self.emotion_head = nn.Linear(hidden, n_emotions)
                self.distress_head = nn.Linear(hidden, 1)
                self.dec = nn.ModuleList([nn.Linear(hidden, d) for d in (vision_dim, acoustic_dim, text_dim)])

            def forward(self, v, a, t, mask):
                hs = torch.stack([e(x) for e, x in zip(self.enc, (v, a, t))], dim=1)
                w = torch.softmax(self.gate(hs).squeeze(-1).masked_fill(mask <= 0, -1e9), dim=1)
                z = self.trunk((w.unsqueeze(-1) * hs).sum(1))
                return {"emotion_logits": self.emotion_head(z), "distress_logit": self.distress_head(z).squeeze(-1),
                        "recon": [d(z) for d in self.dec], "weights": w, "z": z}

        _FUSION_CLS = MultimodalFusionNet
    return _FUSION_CLS


class FusionRuntime:
    def __init__(self, folder: str = FUSION_DIR):
        self.folder = folder
        self._lock = threading.Lock()
        self._tried = False
        self.model = None
        self.score_model = None
        self.meta: dict = {}
        self.reason: Optional[str] = "not loaded"

    def load(self, force: bool = False):
        with self._lock:
            if self._tried and not force:
                return
            self._tried = True
            self.model, self.meta = None, {}
            mp, wp = os.path.join(self.folder, "fusion_meta.json"), os.path.join(self.folder, "fusion_net.pt")
            if not (is_nonempty_file(mp) and is_nonempty_file(wp)):
                onnx_path = os.path.join(self.folder, "multimodal_fusion_gate.onnx")
                if not is_nonempty_file(onnx_path):
                    self.reason = f"no supported fusion checkpoint in {self.folder}"
                    return
                try:
                    import onnxruntime as ort
                    session = ort.InferenceSession(
                        onnx_path,
                        providers=["CPUExecutionProvider"],
                    )
                    expected_inputs = {"text_probs", "audio_probs", "vision_probs", "visual_mask"}
                    actual_inputs = {item.name for item in session.get_inputs()}
                    actual_outputs = {item.name for item in session.get_outputs()}
                    if actual_inputs != expected_inputs or not {
                        "fused_probs", "modality_weights", "cross_modal_congruence", "masked_affect"
                    }.issubset(actual_outputs):
                        raise ValueError(
                            f"unexpected score-fusion ONNX schema: inputs={actual_inputs}, outputs={actual_outputs}"
                        )
                    self.score_model = session
                    self.meta = {"backend": "onnx-score-gate", "label_order": list(FUSION_EMOTIONS)}
                    self.reason = None
                except Exception as exc:
                    self.reason = f"failed to load score-fusion ONNX: {exc}"
                return
            try:
                import torch
                meta = json.load(open(mp, "r", encoding="utf-8"))
                if meta.get("dims") != MODALITY_DIMS or meta.get("version") != FUSION_VERSION:
                    self.reason = "checkpoint feature dimensions/version differ from this inference.py — retrain"
                    return
                net = get_fusion_net_class()(hidden=int(meta.get("hidden", 128)))
                net.load_state_dict(torch.load(wp, map_location="cpu"))
                net.eval()
                self.model, self.meta, self.reason = net, meta, None
                banner("FUSION NETWORK LOADED", supervised=meta.get("supervised_trained"),
                       samples=meta.get("num_samples"), labeled=meta.get("num_labeled_emotion"))
            except Exception as exc:
                self.reason = f"failed to load fusion checkpoint: {exc}"

    def status(self) -> dict:
        self.load()
        return {
                "available": self.model is not None or self.score_model is not None,
                "feature_available": self.model is not None,
                "score_available": self.score_model is not None,
                "backend": "pytorch" if self.model is not None else self.meta.get("backend"),
                "reason": self.reason,
                "supervised": (
                    bool(self.meta["supervised_trained"])
                    if "supervised_trained" in self.meta else None
                ),
                "samples": self.meta.get("num_samples"),
                "labeled": self.meta.get("num_labeled_emotion"), "metrics": self.meta.get("metrics")}

    def predict_probabilities(self, text_probs, acoustic_probs, vision_probs=None) -> dict:
        self.load()
        if self.score_model is None:
            return {"available": False, "reason": "score-level fusion ONNX is not loaded"}

        def normalized_probs(values, name: str, allow_missing: bool = False) -> np.ndarray:
            if values is None:
                if allow_missing:
                    return np.full((1, len(FUSION_EMOTIONS)), 1.0 / len(FUSION_EMOTIONS), dtype=np.float32)
                raise ValueError(f"{name} probabilities are required by the fusion gate.")
            if isinstance(values, dict):
                if set(values) != set(FUSION_EMOTIONS):
                    raise ValueError(f"{name} probabilities must use labels {FUSION_EMOTIONS}.")
                array = np.asarray([values[label] for label in FUSION_EMOTIONS], dtype=np.float64)
            else:
                array = np.asarray(values, dtype=np.float64).reshape(-1)
            if array.shape != (len(FUSION_EMOTIONS),) or not np.all(np.isfinite(array)) or np.any(array < 0):
                raise ValueError(f"{name} probabilities must be a finite nonnegative six-class vector.")
            total = float(array.sum())
            if total <= 0.0:
                raise ValueError(f"{name} probabilities must have positive mass.")
            return (array / total).astype(np.float32).reshape(1, -1)

        feed = {
            "text_probs": normalized_probs(text_probs, "text"),
            "audio_probs": normalized_probs(acoustic_probs, "audio"),
            "vision_probs": normalized_probs(vision_probs, "vision", allow_missing=True),
            "visual_mask": np.asarray([0.0 if vision_probs is None else 1.0], dtype=np.float32),
        }
        with self._lock:
            outputs = self.score_model.run(None, feed)
        values = {output.name: value for output, value in zip(self.score_model.get_outputs(), outputs)}
        fused = np.asarray(values["fused_probs"], dtype=np.float64).reshape(-1)
        if fused.shape != (len(FUSION_EMOTIONS),) or not np.all(np.isfinite(fused)) or np.any(fused < 0):
            raise ValueError("The score-fusion ONNX model returned invalid probabilities.")
        total = float(fused.sum())
        if total <= 0.0:
            raise ValueError("The score-fusion ONNX model returned no probability mass.")
        fused /= total
        top = int(np.argmax(fused))
        weights = np.asarray(values["modality_weights"], dtype=np.float64).reshape(-1)
        return {
            "available": True,
            "backend": "onnx-score-gate",
            "emotion": {
                "label": FUSION_EMOTIONS[top],
                "confidence": round(float(fused[top]), 4),
                "probabilities": {label: float(fused[index]) for index, label in enumerate(FUSION_EMOTIONS)},
            },
            "modality_weights": {
                label: round(float(weights[index]), 4)
                for index, label in enumerate(("text", "acoustic", "vision"))
            },
            "cross_modal_congruence": float(np.asarray(values["cross_modal_congruence"]).reshape(-1)[0]),
            "masked_affect": float(np.asarray(values["masked_affect"]).reshape(-1)[0]),
        }

    def predict(self, vision: Optional[np.ndarray], acoustic: Optional[np.ndarray],
                text_emb: Optional[np.ndarray]) -> dict:
        self.load()
        if self.model is None:
            reason = (
                "score-level ONNX fusion requires six-class probabilities; use predict_probabilities"
                if self.score_model is not None else self.reason
            )
            return {"available": False, "reason": reason}
        import torch
        note = []
        inputs = {"vision": vision, "acoustic": acoustic, "text": text_emb}
        if text_emb is not None and self.meta.get("text_embedder") != get_embedder().current_id():
            inputs["text"] = None
            note.append("text modality ignored: embedder differs from the one used in training")
        norm, xs, mask = self.meta["norm"], [], []
        for m in MODALITIES:
            x = inputs[m]
            if x is None or not np.all(np.isfinite(x)):
                xs.append(np.zeros(MODALITY_DIMS[m], np.float32))
                mask.append(0.0)
            else:
                xs.append(((np.asarray(x, np.float32) - np.array(norm[m]["mean"], np.float32)) /
                           np.array(norm[m]["std"], np.float32)))
                mask.append(1.0)
        if sum(mask) == 0:
            return {"available": True, "reason": "no usable modality", "modalities_used": []}
        with self._lock, torch.inference_mode():
            t = [torch.tensor(x, dtype=torch.float32).unsqueeze(0) for x in xs]
            m = torch.tensor([mask], dtype=torch.float32)
            out = self.model(t[0], t[1], t[2], m)
            errs = [float(((out["recon"][i][0] - t[i][0]) ** 2).mean()) for i in range(3) if mask[i] > 0]
            probs = torch.softmax(out["emotion_logits"][0], dim=-1).numpy()
            distress = float(torch.sigmoid(out["distress_logit"][0]))
            weights = out["weights"][0].numpy()
        rm, rs = float(self.meta.get("recon_mean", 0.0)), max(float(self.meta.get("recon_std", 1.0)), 1e-6)
        res = {"available": True, "supervised": bool(self.meta.get("supervised_trained")),
               "modalities_used": [m_ for m_, k in zip(MODALITIES, mask) if k > 0],
               "modality_weights": {m_: round(float(weights[i]), 3) for i, m_ in enumerate(MODALITIES) if mask[i] > 0},
               "novelty_z": round((float(np.mean(errs)) - rm) / rs, 3), "emotion": None, "distress": None,
               "disclaimer": DIAGNOSTIC_DISCLAIMER}
        if res["supervised"]:
            k = int(np.argmax(probs))
            res["emotion"] = {"label": FUSION_EMOTIONS[k], "confidence": round(float(probs[k]), 4),
                              "probabilities": {e: round(float(probs[i]), 4) for i, e in enumerate(FUSION_EMOTIONS)}}
            if self.meta.get("distress_trained"):
                res["distress"] = round(distress, 4)
        else:
            note.append("emotion/distress heads withheld: the checkpoint has too few labelled samples "
                        "(add labels via /api/uploads/label or labels.csv and re-run train.py)")
        res["notes"] = note
        return res


_fusion = FusionRuntime()


def get_fusion() -> FusionRuntime:
    return _fusion


def make_windows(duration: float, window_sec: float, stride_sec: float, max_windows: int = 120) -> List[Tuple[float, float]]:
    if duration <= 0:
        return []
    if duration <= window_sec * 1.25:
        return [(0.0, float(duration))]
    stride = max(stride_sec, (duration - window_sec) / max(1, max_windows - 1))
    out, t = [], 0.0
    while t + 1.0 <= duration:
        out.append((round(t, 3), round(min(t + window_sec, duration), 3)))
        if t + window_sec >= duration:
            break
        t += stride
    return out


def build_multimodal_windows(records: Optional[Sequence[FaceRecord]], wave: Optional[np.ndarray], sr: int,
                             segments: List[dict], duration: float, window_sec: float = 5.0,
                             stride_sec: float = 2.5, max_windows: int = 120) -> List[dict]:
    """Shared by inference and train.py so training/serving features are identical."""
    wins = []
    for (t0, t1) in make_windows(duration, window_sec, stride_sec, max_windows):
        w = {"t0": t0, "t1": t1, "vision": None, "acoustic": None, "text": "", "text_emb": None}
        if records:
            sel = [r for r in records if t0 <= r.t < t1 or (t1 >= duration and r.t >= t0)]
            if sel:
                w["vision"] = aggregate_vision_vector(sel)
        words, texts = 0.0, []
        for s in segments:
            ov = min(t1, s["end"]) - max(t0, s["start"])
            if ov > 0:
                dur = max(s["end"] - s["start"], 1e-3)
                words += len(s["text"].split()) * min(1.0, ov / dur)
                if ov >= 0.5 * dur:
                    texts.append(s["text"])
        w["text"] = " ".join(texts)
        if wave is not None:
            sl = wave[int(t0 * sr): int(t1 * sr)]
            if len(sl) >= int(0.75 * sr) and assess_audio_quality(sl)["ok"]:
                w["acoustic"] = extract_acoustic_features(sl, sr, word_count=words or None)[0]
        wins.append(w)
    idx = [i for i, w in enumerate(wins) if w["text"].strip()]
    if idx:
        embs = get_embedder().encode([wins[i]["text"] for i in idx])
        for i, e in zip(idx, embs):
            wins[i]["text_emb"] = e
    return wins


def _fusion_timeline(wins: List[dict]) -> List[dict]:
    fusion_engine, out = get_orchestrator().fusion, []
    for w in wins[:200]:
        ac = w["acoustic"]
        row = {"t0": w["t0"], "t1": w["t1"], "text": w["text"][:140]}
        if ac is not None:
            row.update({"f0_mean_hz": round(float(ac[_AI["f0_mean"]]), 1), "rms_mean": round(float(ac[_AI["rms_mean"]]), 4),
                        "speech_rate_wps": round(float(ac[_AI["speech_rate_wps"]]), 2)})
        if fusion_engine.is_ready():
            f = fusion_engine.predict(w["vision"], w["acoustic"], w["text_emb"])
            row["fusion"] = {"emotion": f.get("emotion"), "novelty_z": f.get("novelty_z"), "distress": f.get("distress")}
        out.append(row)
    return out


def analyze_audio_path(path: str, asset_id: Optional[str] = None, asr: bool = True,
                       include_windows: bool = True, language: Optional[str] = None) -> dict:
    """Read one audio clip and summarize its words, voice patterns, and quality.
    The returned signals describe the recording and are not a diagnosis.
    """
    t0 = time.time()
    wave, sr, duration = load_audio_any(path)
    quality = assess_audio_quality(wave)
    tr = get_asr().transcribe(wave, sr) if asr else {"available": False, "text": "", "segments": [], "error": "asr disabled"}
    text = tr["text"]
    words = len(text.split()) if text else None
    vec, feats = extract_acoustic_features(wave, sr, word_count=words)
    banner("URDU TONE / PROSODY FEATURES PROCESSED", asset_id=asset_id or "-", duration_sec=round(duration, 2),
           asr_backend=tr.get("backend"), transcript_chars=len(text), f0_mean_hz=round(feats["f0_mean"], 1),
           pitch_std_semitones=round(feats["f0_std_st"], 2), mfcc_dims=N_MFCC, feature_vector_len=ACOUSTIC_DIM,
           audio_quality=quality["label"])
    text_trace = analyze_text_safe(text) if text else None
    emb = get_embedder().encode([text])[0] if text else None
    is_urdu = isinstance(language, str) and language.strip().lower() in ("ur", "urdu")
    ser_model = "wav2vec2_english_ser"
    if quality["ok"] and is_urdu:
        from modules.audio_emotion.predictor import predict_waveform

        audio_emotion = predict_waveform(wave, sr, language="urdu")
        ser = audio_emotion.get("probabilities") if audio_emotion.get("status") == "success" else None
        ser_model = audio_emotion.get("backend_used") or "urdu_audio_emotion"
        if ser is None:
            logger.warning(
                "Urdu-aware audio emotion analysis returned no probabilities: %s",
                audio_emotion.get("reason") or audio_emotion.get("status"),
            )
    else:
        ser = _ser.predict(wave) if quality["ok"] else None
        if ser:
            ser_model = _ser.source

    # ── MindCare 6-class space + utterance prosody (Urdu-PK baseline) + semantic-first fusion ─────────────────
    try:
        from modules.audio_emotion.semantic_fusion import to_six
        ser = (to_six(ser) or ser) if ser else ser
    except Exception as exc:
        logger.info("6-class normalisation skipped: %s", exc)
    prosody_norm = None
    try:
        from modules.audio_emotion.prosody import extract_utterance_prosody
        prosody_norm = extract_utterance_prosody(wave, sr, word_count=words)
    except Exception as exc:
        logger.info("Utterance prosody skipped: %s", exc)
    semantic = None
    try:
        from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
        semantic = fuse_semantic_acoustic(ser, text, text_trace=text_trace, prosody=prosody_norm)
    except Exception as exc:
        logger.info("Semantic/acoustic fusion skipped: %s", exc)
    fus = get_fusion().predict(None, vec, emb)
    wins = None
    if include_windows:
        wins = build_multimodal_windows(None, wave, sr, tr.get("segments", []), duration, 3.0, 1.5)
        wins = _fusion_timeline(wins)
    emotion, conf, probs, model = "unavailable", 0.0, {}, "none"
    if fus.get("emotion"):
        e = fus["emotion"]
        emotion, conf, probs, model = e["label"], e["confidence"], e["probabilities"], "multimodal_fusion"
    elif semantic:
        # semantic-first: transcript meaning ~75 % when clear / ~25 % when neutral-ambiguous; acoustics the rest;
        # prosody only breaks near-ties (see modules/audio_emotion/semantic_fusion.py)
        emotion, conf, probs, model = (semantic["dominant"], semantic["confidence"],
                                       semantic["probabilities"], "semantic_acoustic_fusion")
    elif ser:
        k = max(ser, key=ser.get)
        emotion, conf, probs, model = k, round(ser[k], 4), {a: round(b, 4) for a, b in ser.items()}, ser_model
    result = {
        "asset_id": asset_id, "language": "ur", "duration": round(duration, 3), "audio_quality": quality["label"],
        "quality": quality,
        "transcript": {"text": text, "segments": tr.get("segments", []), "backend": tr.get("backend"),
                       "available": tr.get("available", False), "error": tr.get("error"), "options": get_asr().status()["options"]},
        "prosody": summarize_prosody(feats), "acoustic_features": {k: round(v, 5) for k, v in feats.items()},
        "text_analysis": ({k: text_trace.get(k) for k in ("selected_emotion", "emotion_confidence", "top_disorder",
                          "unk_ratio", "language_supported", "script_note") if k in text_trace} if text_trace else None),
        "text_embedder": get_embedder().current_id(), "speech_emotion_baseline": ser, "fusion": fus,
        "safety_notice": SAFETY_NOTICE if (text and safety_hit(text)) else None,
        "timeline": wins,
        # legacy keys for existing audio pages
        "emotion": emotion, "confidence": conf, "probabilities": probs, "model": model,
        "timestamp": _utc(), "disclaimer": DIAGNOSTIC_DISCLAIMER, "is_diagnosis": False,
        "ser_note": "Baseline SER model is English-trained; treat as low reliability for Urdu." if ser and not is_urdu and ser_model == "wav2vec2_english_ser" else None,
        "processing_sec": round(time.time() - t0, 2),
    }
    result["prosody_normalized"] = prosody_norm
    result["emotion_fusion"] = semantic
    try:
        from modules.audio_emotion.prosody import extract_temporal_prosody
        result["prosody_temporal"] = extract_temporal_prosody(wave, sr)        # None for clips < 12 s
    except Exception as exc:
        logger.info("Temporal prosody skipped: %s", exc)
    # Pause values: the fixed-dB estimate collapses to ~0 when a steady background bed is present, so the RETURNED dicts and
    # the indicator scoring use the noise-floor-adaptive values (the fixed value is kept as *_fixed_db). The fusion-network
    # input vector was built from `feats` earlier and is deliberately untouched (its training definition must not change).
    _adaptive_pause: dict = {}
    if prosody_norm:
        _adaptive = prosody_norm.get("features") or {}
        if _adaptive.get("pause_ratio") is not None:
            _adaptive_pause["pause_ratio"] = _adaptive["pause_ratio"]
        if _adaptive.get("mean_pause_sec") is not None:                 # extractor name -> API name
            _adaptive_pause["pause_mean_sec"] = _adaptive["mean_pause_sec"]
        for _key in ("acoustic_features", "prosody"):
            _container = result.get(_key)
            if isinstance(_container, dict) and _adaptive_pause:
                _container = dict(_container)                  # never mutate the dict shared with the fusion step
                for _name, _value in _adaptive_pause.items():
                    if _name in _container:
                        _container[f"{_name}_fixed_db"] = _container[_name]
                        _container[_name] = _value
                _container["pause_method"] = "noise_floor_adaptive"
                result[_key] = _container
    result["speech_emotion_model"] = ser_model
    # Clinical indicators (Urdu-PK baseline) + spectrogram overlay on EVERY audio / video-audio analysis.
    try:
        from modules.audio_emotion.predictor import compute_audio_clinical_indicators, render_audio_heatmap
        result["clinical_indicators"] = compute_audio_clinical_indicators({
            "language": "urdu", "probabilities": probs, "prosody_features": {**feats, **_adaptive_pause},
            "prosody_normalized": prosody_norm, "speech_rate_wps": feats.get("speech_rate_wps"),
        })
        result["audio_heatmap_b64_uri"] = render_audio_heatmap(wave, sr)
    except Exception as exc:
        logger.info("Audio clinical indicators / heatmap skipped: %s", exc)
    if asset_id:
        get_registry().update(asset_id, status="analyzed", analysis={"kind": "audio", "duration": round(duration, 2),
                              "transcript_chars": len(text), "emotion": emotion, "at": _utc()})
    return result


def analyze_video_multimodal(video_path: str, audio_path: Optional[str] = None, asset_id: Optional[str] = None,
                             asr: bool = True) -> dict:
    """Review available video and sound together and summarize observable patterns.
    Missing or low-quality inputs remain marked as unavailable instead of guessed.
    """
    t0 = time.time()
    from modules.smart_room import SmartRoomSession, extract_audio_track
    from modules.triage_agent import MultimodalTriageAgent

    def probe_media(video_path: str, audio_path: Optional[str], typed_text: str) -> dict:
        diagnostics = []
        smart_room_result = None
        try:
            smart_room_result = SmartRoomSession(
                video_path=video_path,
                scene_change_hamming_threshold=3,
                keep_alive_interval_sec=2.0,
                min_gap_between_keeps_sec=0.3,
                grid_rows=4,
                grid_cols=4,
                keep_workspace_files=False,
            ).run()
        except Exception as exc:
            logger.warning("SmartRoom key-frame extraction failed: %s", exc)
            diagnostics.append(f"Video quality probe failed: {exc}")
        if audio_path and isinstance(smart_room_result, dict):
            smart_room_result["diagnostics"] = [
                item for item in smart_room_result.get("diagnostics", [])
                if item != "No audio stream found in video"
            ]

        source_path = audio_path
        temporary_audio_path = None
        if not source_path:
            try:
                fd, temporary_audio_path = tempfile.mkstemp(
                    suffix=".wav", prefix="mindcare_video_audio_"
                )
                os.close(fd)
                if extract_audio_track(video_path, temporary_audio_path):
                    source_path = temporary_audio_path
                else:
                    if (smart_room_result or {}).get("audio_stream_found") is False:
                        diagnostics.append("No audio stream found in video")
                    else:
                        diagnostics.append("Audio stream could not be extracted or verified")
            except Exception as exc:
                logger.warning("Embedded audio extraction failed: %s", exc)
                diagnostics.append(f"Audio could not be extracted from video: {exc}")

        wave, sample_rate, audio_quality = None, TARGET_SR, None
        audio_reason = None
        if source_path:
            try:
                wave, sample_rate, _ = load_audio_any(source_path)
                audio_quality = assess_audio_quality(wave)
                if not audio_quality["ok"]:
                    if audio_quality["rms"] < 0.003:
                        diagnostics.append("Audio silent or very low volume")
                    else:
                        diagnostics.append(f"Audio quality is poor ({audio_quality['label']})")
            except Exception as exc:
                audio_reason = f"Audio could not be analyzed: {exc}"
                diagnostics.append(audio_reason)

        return {
            "smart_room": smart_room_result,
            "audio_source_path": source_path,
            "temporary_audio_path": temporary_audio_path,
            "audio_waveform": wave,
            "audio_sample_rate": sample_rate,
            "audio_quality": audio_quality or {},
            "audio_available": wave is not None,
            "audio_reason": audio_reason,
            "text_quality": {
                "characters": len(str(typed_text or "").strip()),
                "has_content": bool(str(typed_text or "").strip()),
            },
            "diagnostics": diagnostics,
        }

    def run_vision_tool(video_path: str, probe: dict) -> dict:
        return get_orchestrator().vision.analyze_video(video_path)

    def run_audio_asr_tool(probe: dict, asr: bool, asset_id: Optional[str]) -> dict:
        return get_orchestrator().audio.predict(
            probe["audio_source_path"],
            asset_id=asset_id,
            asr=asr,
            include_windows=False,
        )

    def run_text_emotion_tool(text: str, language: str) -> dict:
        if language == "urdu_or_roman_urdu":
            from modules.text.urdu_sentiment import analyze_urdu_sentiment

            return analyze_urdu_sentiment(text)
        result = get_orchestrator().text.analyze_safe(text)
        return result or {"status": "unavailable", "reason": "English text analysis model is unavailable"}

    def run_crisis_safety_tool(typed_text: str, transcript: str) -> dict:
        return get_orchestrator().crisis.check(
            typed_text, extra_texts=[transcript] if transcript else []
        )

    agent = MultimodalTriageAgent(
        tools={
            "probe_media": probe_media,
            "run_vision_tool": run_vision_tool,
            "run_audio_asr_tool": run_audio_asr_tool,
            "run_text_emotion_tool": run_text_emotion_tool,
            "run_crisis_safety_tool": run_crisis_safety_tool,
        }
    )
    result = agent.plan_and_execute(
        video_path=video_path,
        audio_path=audio_path,
        asr=asr,
        asset_id=asset_id,
    )
    probe = result["probe"]
    if probe.get("temporary_audio_path"):
        try:
            os.unlink(probe["temporary_audio_path"])
        except FileNotFoundError:
            pass
        except Exception as exc:
            logger.warning("Could not clean extracted audio temp file: %s", exc)

    smart_room_result = probe.get("smart_room")
    va = result.get("vision")
    if not isinstance(va, dict):
        smart_room_duration = (smart_room_result or {}).get("duration_sec", 0.0)
        va = {
            "summary": {
                "status": "unavailable",
                "duration_sec": smart_room_duration,
                "tracked_people": 0,
                "timeline": [],
                "reason": "Vision analysis was unavailable; see agent_trace for details.",
                "disclaimer": DIAGNOSTIC_DISCLAIMER,
                "is_diagnosis": False,
            },
            "primary_records": [],
            "vision_vector": None,
            "duration": smart_room_duration,
        }

    wave = probe.get("audio_waveform")
    sr = probe.get("audio_sample_rate", TARGET_SR)
    audio_analysis = result.get("audio")
    transcript = (audio_analysis or {}).get("transcript") or {
        "text": "",
        "segments": [],
        "error": probe.get("audio_reason"),
    }
    text = transcript.get("text", "") if isinstance(transcript, dict) else ""
    tr_segments = transcript.get("segments", []) if isinstance(transcript, dict) else []
    audio_quality = probe.get("audio_quality") or {}
    a_vec = feats = None
    if wave is not None and audio_quality.get("ok"):
        a_vec, feats = extract_acoustic_features(wave, sr, word_count=len(text.split()) or None)
        banner("URDU TONE / PROSODY FEATURES PROCESSED (video audio track)", asset_id=asset_id or "-",
               f0_mean_hz=round(feats["f0_mean"], 1), transcript_chars=len(text))
    emb = get_embedder().encode([text])[0] if text else None
    fus = get_orchestrator().fusion.predict(va.get("vision_vector"), a_vec, emb)
    duration = va.get("duration") or (smart_room_result or {}).get("duration_sec", 0.0)
    wins = build_multimodal_windows(
        va.get("primary_records"), wave, sr, tr_segments, duration, 5.0, 2.5
    )
    res = dict(va.get("summary") or {})
    crisis_result = result.get("crisis") or {}
    res.update({
        "asset_id": asset_id,
        "audio_note": probe.get("audio_reason"),
        "transcript": transcript,
        "audio_analysis": audio_analysis,
        "audio_heatmap_b64_uri": (audio_analysis or {}).get("audio_heatmap_b64_uri"),
        "audio_clinical_indicators": (audio_analysis or {}).get("clinical_indicators"),
        "text_analysis": result.get("text"),
        "crisis": crisis_result,
        "prosody": summarize_prosody(feats) if feats else None,
        "fusion": fus,
        "fusion_timeline": _fusion_timeline(wins),
        "key_frames": (smart_room_result or {}).get("observations", []),
        "smart_room": smart_room_result,
        "diagnostics": result["diagnostics"],
        "agent_trace": result["agent_trace"],
        "safety_notice": SAFETY_NOTICE if crisis_result.get("hit") else None,
        "processing_sec": round(time.time() - t0, 2),
    })
    primary_records = va.get("primary_records") or []
    observed_records = [
        record for record in primary_records
        if not bool(getattr(record, "ghost", False))
    ]
    verified_scores = []
    for record in observed_records:
        if (
            bool(getattr(record, "blurred", True))
            or bool(getattr(record, "interpolated", False))
        ):
            continue
        try:
            detector_score = float(getattr(record, "det_score"))
        except (AttributeError, TypeError, ValueError):
            continue
        if math.isfinite(detector_score) and detector_score > 0.0:
            verified_scores.append(float(np.clip(detector_score, 0.0, 1.0)))
    res["frames_checked"] = len(verified_scores)
    res["visual_reliability"] = round(
        float(np.mean(verified_scores)) * len(verified_scores) / len(observed_records),
        4,
    ) if observed_records else 0.0
    if asset_id:
        get_registry().update(
            asset_id,
            status="analyzed",
            analysis={"kind": "video", "people": res.get("tracked_people", 0), "at": _utc()},
        )
    return res


def status() -> dict:
    reg = get_registry()
    return {
        "uploads": {"dir": reg.root, "assets": len(reg.list()), "cleanup": "disabled (files are never deleted)"},
        "text_model": {"loaded": _STATE is not None},
        "vision": get_vision().status() if _vision is not None else {"initialized": False},
        "asr": get_asr().status(), "fusion": get_fusion().status(),
        "text_embedder": get_embedder().current_id() if get_embedder()._tried else "not loaded",
    }


try:
    from backend.core.analyzers import (
        AudioEmotionAnalyzer,
        ClinicalRAGRetriever,
        CrisisGuard,
        MultimodalFusionEngine,
        TextSentimentAnalyzer,
        VisionEmotionAnalyzer,
    )
except ModuleNotFoundError:
    from core.analyzers import (
        AudioEmotionAnalyzer,
        ClinicalRAGRetriever,
        CrisisGuard,
        MultimodalFusionEngine,
        TextSentimentAnalyzer,
        VisionEmotionAnalyzer,
    )


class TriageOrchestrator:
    """Coordinates domain analyzers while leaving HTTP contracts in the API layer."""

    def __init__(
        self,
        vision=None,
        audio=None,
        text=None,
        crisis=None,
        fusion=None,
        clinical_rag=None,
    ):
        inference_module = sys.modules[__name__]
        self.vision = vision or VisionEmotionAnalyzer(inference_module=inference_module)
        self.audio = audio or AudioEmotionAnalyzer(inference_module=inference_module)
        self.text = text or TextSentimentAnalyzer(inference_module=inference_module)
        self.crisis = crisis or CrisisGuard(inference_module=inference_module)
        self.fusion = fusion or MultimodalFusionEngine(inference_module=inference_module)
        self._clinical_rag = clinical_rag
        self._clinical_rag_type = ClinicalRAGRetriever
        self._late_fusion = None

    def analyze_image(self, path: str, **kwargs):
        return self.vision.analyze_image(path, **kwargs)

    def analyze_audio(self, path: str, **kwargs) -> dict:
        return self.audio.predict(path, **kwargs)

    def analyze_video(self, video_path: str, **kwargs) -> dict:
        return analyze_video_multimodal(video_path, **kwargs)

    def analyze_text(self, text: str, predict_fn: Optional[Callable] = None) -> dict:
        if predict_fn is not None:
            return predict_fn(text)
        return self.text.predict(text)

    def analyze_text_safe(self, text: str) -> Optional[dict]:
        return self.text.analyze_safe(text)

    def predict_text_batch(
        self, texts: List[str], predict_fn: Optional[Callable] = None
    ) -> List[Dict]:
        if predict_fn is not None:
            return predict_fn(texts)
        return self.text.predict_batch(texts)

    def analyze_stream_frame(self, session, frame) -> dict:
        return self.vision.analyze_stream_frame(session, frame)

    def check_crisis(self, text: str, extra_texts: Optional[List[str]] = None) -> dict:
        return self.crisis.check(text, extra_texts=extra_texts)

    def retrieve_clinical_guidance(self, query: str, top_k: int = 3) -> list:
        if self._clinical_rag is None:
            self._clinical_rag = self._clinical_rag_type()
        return self._clinical_rag.retrieve(query, top_k=top_k)

    def set_late_fusion(self, fusion_engine) -> None:
        self._late_fusion = fusion_engine

    def configure_late_fusion(
        self,
        stacker_path: Optional[str] = None,
        abstain_threshold: Optional[float] = None,
    ):
        try:
            from backend.modules.fusion.runtime import LateFusion
        except ModuleNotFoundError:
            from modules.fusion.runtime import LateFusion

        resolved_path = stacker_path or os.environ.get(
            "MINDCARE_STACKER_PATH", os.fspath(MODEL_PATHS.fusion_stacker)
        )
        threshold = (
            abstain_threshold
            if abstain_threshold is not None
            else float(os.environ.get("MINDCARE_ABSTAIN_THRESHOLD", "0.40"))
        )
        self._late_fusion = LateFusion(resolved_path, threshold)
        return self._late_fusion

    def fuse_behavioral_signals(
        self,
        modalities: dict,
        crisis: Optional[dict] = None,
        visual_obs: Optional[dict] = None,
        reliabilities: Optional[dict] = None,
    ) -> dict:
        if self._late_fusion is None:
            self.configure_late_fusion()
        return self._late_fusion.fuse(
            modalities,
            crisis=crisis,
            visual_obs=visual_obs,
            reliabilities=reliabilities,
        )


_orchestrator: Optional[TriageOrchestrator] = None
_orchestrator_lock = threading.Lock()


def get_orchestrator() -> TriageOrchestrator:
    """Return the process-wide coordinator used by the API and legacy callers."""
    global _orchestrator
    if _orchestrator is None:
        with _orchestrator_lock:
            if _orchestrator is None:
                _orchestrator = TriageOrchestrator()
    return _orchestrator

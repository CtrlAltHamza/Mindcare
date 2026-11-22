"""
modules/image_emotion/au_detector.py — Action Unit detection via py-feat (OpenFace 2.0).

WHAT THIS PROVIDES
------------------
Action Units (AUs) are the FACS-standard encoding of facial muscle activity. They are
more fine-grained and interpretable than 7-class emotions, and are the indicator set
used in clinical facial-behavior research (e.g. AU12 frequency correlates with negative
symptoms in schizophrenia, r=-0.578 in PLOS ONE systematic review).

This module returns RAW AU ACTIVATIONS only. It does NOT output any diagnosis. The
consumer (predictor.py) attaches them to the observation report; interpretation is
left to a professional.

GRACEFUL DEGRADATION
--------------------
py-feat is optional. If it isn't installed, or the model fails to load, every function
returns an {"available": False, ...} stub. AU is an enhancement, not a hard dependency.

INSTALL
-------
    pip install py-feat

The first call downloads ~150MB of OpenFace model weights into ~/.cache/py-feat.
Set MINDCARE_AU_ENABLED=0 to disable entirely (saves startup time).
"""
import logging
import os
import threading
from typing import Dict, List, Optional

import numpy as np

from .config import (
    AU_ACTIVE_THRESHOLD,
    AU_DEVICE,
    AU_ENABLED,
    AU_FEAT_MODEL,
    AU_MIN_FACE_CONF,
)

logger = logging.getLogger("mindcare.image_emotion.au_detector")

# The FACS AUs py-feat exposes as numeric columns. We report the full set; consumers
# can pick a subset (e.g. AU12 for smile, AU4 for brow-lower).
_PYFEAT_AU_NAMES: List[str] = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09",
    "AU10", "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU25", "AU26", "AU28", "AU45",
]

# ── singleton state ─────────────────────────────────────────────────────────
_lock = threading.Lock()
_detector = None
_load_error: Optional[str] = None
_available = False


def is_available() -> bool:
    """Cheap check — does NOT load the model. Use ensure_loaded() before detecting."""
    if not AU_ENABLED:
        return False
    return _available


def ensure_loaded() -> bool:
    """Loads py-feat's Face detector once. Returns True on success."""
    global _detector, _load_error, _available
    if not AU_ENABLED:
        _load_error = "AU_ENABLED=0"
        return False
    if _detector is not None:
        return True
    with _lock:
        if _detector is not None:
            return True
        try:
            from feat import Detectorv1 as Detector  # py-feat 2.x
 
            _detector = Detector(
                face_model=AU_FEAT_MODEL,
                au_model="xgb",       # XGBoost AU model; robust, CPU-friendly
                emotion_model=None,   # we already have our own emotion classifier
                device=AU_DEVICE,
                #face_detection_threshold=AU_MIN_FACE_CONF,
            )
            _available = True
            logger.info("AU detector loaded (py-feat, au_model=xgb, device=%s).", AU_DEVICE)
            return True
        except Exception as exc:
            _load_error = str(exc)
            _available = False
            logger.warning("AU detector unavailable (%s). AU fields will be None.", exc)
            return False


def _empty_result(reason: str = "unavailable") -> dict:
    return {
        "available": False,
        "reason": reason,
        "aus": {name: None for name in _PYFEAT_AU_NAMES},
        "active_aus": [],
        "summary": {"n_active": 0, "mean_intensity": None},
    }

def detect_au(image_bgr: np.ndarray, face_hint: Optional[tuple] = None) -> dict:
    """
    Run AU detection on a full frame (BGR, OpenCV order).

    `face_hint` is optional (x, y, w, h) in frame pixels — if provided, we run
    py-feat on the crop and translate coordinates back. If None, py-feat detects
    faces itself and we use the largest one.

    Returns:
        {
          "available": bool,
          "reason": str (only when unavailable),
          "aus": {AU01: float|None, ...},
          "active_aus": [{"name": "AU12", "intensity": 0.83}, ...],
          "summary": {"n_active": int, "mean_intensity": float|None},
          "bbox": [x1,y1,x2,y2] | None  (detected face box for cross-checking),
        }
    """
    if not AU_ENABLED:
        return _empty_result("AU_ENABLED=0")
    if image_bgr is None or image_bgr.size == 0:
        return _empty_result("empty_image")
    if not ensure_loaded():
        return _empty_result(_load_error or "load_failed")

    import os
    import tempfile
    import cv2
    from PIL import Image

    try:
        # py-feat expects RGB uint8.
        if face_hint is not None:
            x, y, w, h = [int(v) for v in face_hint]
            H, W = image_bgr.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
            if x2 - x1 < 16 or y2 - y1 < 16:
                return _empty_result("face_hint_too_small")
            crop = image_bgr[y1:y2, x1:x2]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            x1 = y1 = 0

        # py-feat 2.x detect() expects a file path string (calls len() and opens from disk).
        fd, tmp_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            Image.fromarray(rgb).save(tmp_path)
            fex = _detector.detect(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        if fex is None or len(fex) == 0:
            return _empty_result("no_face_for_au")

        # Pick the largest face (by bbox area) when multiple are found.
        if face_hint is not None:
            row = fex.iloc[0]
        else:
            if "FaceRectX" in fex.columns:
                areas = fex["FaceRectWidth"] * fex["FaceRectHeight"]
                row = fex.loc[areas.idxmax()]
            else:
                row = fex.iloc[0]

        aus: Dict[str, Optional[float]] = {}
        for name in _PYFEAT_AU_NAMES:
            # py-feat columns are named like "AU01", "AU12", plus "AU12_r" for raw.
            val = row.get(name + "_r", row.get(name, None))
            try:
                aus[name] = float(val) if val is not None and not (isinstance(val, float) and np.isnan(val)) else None
            except (TypeError, ValueError):
                aus[name] = None

        active = [
            {"name": name, "intensity": round(v, 3)}
            for name, v in aus.items()
            if v is not None and v >= AU_ACTIVE_THRESHOLD
        ]
        active.sort(key=lambda a: a["intensity"], reverse=True)
        vals = [v for v in aus.values() if v is not None]
        summary = {
            "n_active": len(active),
            "mean_intensity": round(float(np.mean(vals)), 3) if vals else None,
        }
        return {
            "available": True,
            "aus": aus,
            "active_aus": active,
            "summary": summary,
            "bbox": None,
        }
    except Exception as exc:
        logger.warning("AU detection failed on a frame (%s).", exc)
        return _empty_result(f"exception: {exc}")


def describe_status() -> dict:
    """For /health or debug endpoints."""
    return {
        "enabled": AU_ENABLED,
        "available": _available,
        "load_error": _load_error,
        "au_names": _PYFEAT_AU_NAMES,
        "active_threshold": AU_ACTIVE_THRESHOLD,
    }
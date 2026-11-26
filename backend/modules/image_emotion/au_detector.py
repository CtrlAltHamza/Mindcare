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
py-feat is optional and is loaded in Hugging Face offline mode only. If its weights
are unavailable, cached MediaPipe FaceLandmarker geometry (or OpenCV face geometry)
provides deterministic 0..1 AU proxies without a network download.
Set MINDCARE_AU_ENABLED=0 to disable AU extraction entirely.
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
_mesh_backend = None
_mesh_attempted = False
_mesh_lock = threading.Lock()
_opencv_face_cascade = None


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
    if _load_error is not None:
        return False
    with _lock:
        if _detector is not None:
            return True
        if _load_error is not None:
            return False
        offline_flags = []
        try:
            # py-feat resolves pretrained weights through Hugging Face. Keep its
            # optional path local-only; a cache miss should select the geometry path.
            previous_offline = os.environ.get("HF_HUB_OFFLINE")
            os.environ["HF_HUB_OFFLINE"] = "1"
            offline_flags.append(("env", "HF_HUB_OFFLINE", previous_offline))
            try:
                import huggingface_hub.constants as hf_constants
                offline_flags.append(("attribute", hf_constants, "HF_HUB_OFFLINE",
                                     hf_constants.HF_HUB_OFFLINE))
                hf_constants.HF_HUB_OFFLINE = True
                try:
                    import huggingface_hub.file_download as hf_file_download
                    offline_flags.append(("attribute", hf_file_download, "HF_HUB_OFFLINE",
                                         hf_file_download.HF_HUB_OFFLINE))
                    hf_file_download.HF_HUB_OFFLINE = True
                except (ImportError, AttributeError):
                    pass
            except ImportError:
                pass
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
            logger.info("py-feat unavailable offline (%s); using geometric AU proxies.", exc)
            return False
        finally:
            for entry in reversed(offline_flags):
                if entry[0] == "env":
                    _, name, value = entry
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
                else:
                    _, module, name, value = entry
                    setattr(module, name, value)


def _empty_result(reason: str = "unavailable") -> dict:
    return {
        "available": False,
        "reason": reason,
        "aus": {name: None for name in _PYFEAT_AU_NAMES},
        "active_aus": [],
        "summary": {"n_active": 0, "mean_intensity": None},
    }


def _clip01(value: float) -> float:
    return round(float(np.clip(value, 0.0, 1.0)), 4)


def _compute_geometric_aus(points: dict) -> Dict[str, float]:
    """Convert face-mesh pixel coordinates into scale-normalized AU proxies."""
    def point(index):
        x, y = points[index]
        return float(x), float(y)

    def mean_y(indices):
        return float(np.mean([point(index)[1] for index in indices]))

    interocular = float(np.linalg.norm(np.subtract(point(33), point(263))))
    if interocular <= 1e-6:
        raise ValueError("degenerate inter-ocular distance")

    inner_gap = (mean_y((159, 386)) - mean_y((107, 336))) / interocular
    outer_gap = (mean_y((158, 385)) - mean_y((70, 300))) / interocular
    inter_brow = float(np.linalg.norm(np.subtract(point(107), point(336)))) / interocular
    brow_eye_gap = (inner_gap + outer_gap) / 2.0
    corner_y = mean_y((61, 291))
    lip_center_y = mean_y((13, 14))
    mouth_gap = abs(point(14)[1] - point(13)[1]) / interocular
    corner_lift = (lip_center_y - corner_y) / interocular
    corner_depression = (corner_y - lip_center_y) / interocular

    au01 = _clip01((inner_gap - 0.20) / 0.55)
    au02 = _clip01((outer_gap - 0.20) / 0.55)
    brow_compression = _clip01((0.42 - inter_brow) / 0.22)
    eye_compression = _clip01((0.34 - brow_eye_gap) / 0.20)
    au04 = _clip01((brow_compression + eye_compression) / 2.0)
    smile_lift = _clip01((corner_lift - 0.015) / 0.10)
    return {
        "AU01": au01,
        "AU02": au02,
        "AU04": au04,
        "AU06": smile_lift,
        "AU12": smile_lift,
        "AU15": _clip01((corner_depression - 0.015) / 0.08),
        "AU25": _clip01((mouth_gap - 0.025) / 0.16),
    }


def _get_mesh_backend():
    global _mesh_backend, _mesh_attempted
    if _mesh_attempted:
        return _mesh_backend
    with _mesh_lock:
        if _mesh_attempted:
            return _mesh_backend
        _mesh_attempted = True
        try:
            import mediapipe as mp
            solutions = getattr(mp, "solutions", None)
            face_mesh = getattr(solutions, "face_mesh", None) if solutions else None
            if face_mesh is not None:
                _mesh_backend = ("solutions", face_mesh.FaceMesh(
                    static_image_mode=True, max_num_faces=1, refine_landmarks=False,
                    min_detection_confidence=0.5,
                ), mp)
                return _mesh_backend

            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
            cache_dir = os.environ.get("MINDCARE_MP_MODEL_CACHE", "./mp_models")
            candidates = [
                os.path.join(cache_dir, "face_landmarker.task"),
                os.path.join(repo_root, cache_dir, "face_landmarker.task"),
                os.path.join(repo_root, "mp_models", "face_landmarker.task"),
            ]
            model_path = next((os.path.abspath(path) for path in candidates if os.path.isfile(path)), None)
            if model_path is None:
                return None

            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
            )
            _mesh_backend = ("tasks", mp_vision.FaceLandmarker.create_from_options(options), mp)
        except Exception as exc:
            logger.debug("MediaPipe face mesh unavailable offline (%s).", exc)
        return _mesh_backend


def _mesh_points(image_bgr: np.ndarray) -> Optional[tuple]:
    backend = _get_mesh_backend()
    if backend is None:
        return None
    import cv2

    mode, detector, mp = backend
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if mode == "solutions":
        result = detector.process(rgb)
        faces = result.multi_face_landmarks
        if not faces:
            return None
        landmarks = faces[0].landmark
    else:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(image)
        if not result.face_landmarks:
            return None
        landmarks = result.face_landmarks[0]

    height, width = image_bgr.shape[:2]
    points = {i: (lm.x * width, lm.y * height) for i, lm in enumerate(landmarks)}
    xs = [p[0] for p in points.values()]
    ys = [p[1] for p in points.values()]
    return points, [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def _opencv_geometry(image_bgr: np.ndarray, assume_face: bool) -> Optional[tuple]:
    """Use OpenCV's bundled face cascade and a face-relative geometry template."""
    global _opencv_face_cascade
    import cv2

    if _opencv_face_cascade is None:
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        _opencv_face_cascade = cv2.CascadeClassifier(cascade_path)
    if _opencv_face_cascade.empty():
        return None
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = _opencv_face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    if len(faces):
        x, y, width, height = max(faces, key=lambda rect: rect[2] * rect[3])
    elif assume_face:
        height, width = gray.shape[:2]
        x = y = 0
    else:
        return None

    def xy(rx, ry):
        return x + rx * width, y + ry * height

    points = {
        33: xy(0.35, 0.42), 263: xy(0.65, 0.42),
        107: xy(0.46, 0.32), 336: xy(0.54, 0.32),
        70: xy(0.36, 0.34), 300: xy(0.64, 0.34),
        159: xy(0.46, 0.42), 386: xy(0.54, 0.42),
        158: xy(0.37, 0.42), 385: xy(0.63, 0.42),
        61: xy(0.36, 0.75), 291: xy(0.64, 0.75),
        13: xy(0.50, 0.75), 14: xy(0.50, 0.76),
    }
    return points, [int(x), int(y), int(x + width), int(y + height)]


def get_geometric_au_proxies(image_bgr: np.ndarray, assume_face: bool = False) -> dict:
    """Return deterministic AU proxies from cached MediaPipe or OpenCV geometry."""
    if image_bgr is None or image_bgr.size == 0:
        return {}
    try:
        found = _mesh_points(image_bgr)
    except Exception as exc:
        logger.debug("MediaPipe face mesh failed (%s); trying OpenCV geometry.", exc)
        found = None
    source = "mediapipe_face_mesh"
    if found is None:
        try:
            found = _opencv_geometry(image_bgr, assume_face)
        except Exception as exc:
            logger.debug("OpenCV face geometry failed (%s).", exc)
            return {}
        source = "opencv_face_geometry"
    if found is None:
        return {}
    points, bbox = found
    try:
        aus = _compute_geometric_aus(points)
    except (KeyError, ValueError, TypeError) as exc:
        logger.debug("Could not derive geometric AU proxies (%s).", exc)
        return {}
    active = [
        {"name": name, "intensity": round(value, 3)}
        for name, value in aus.items()
        if value >= AU_ACTIVE_THRESHOLD
    ]
    active.sort(key=lambda item: item["intensity"], reverse=True)
    return {
        "available": True,
        "source": source,
        "aus": {name: aus.get(name) for name in _PYFEAT_AU_NAMES},
        "active_aus": active,
        "summary": {
            "n_active": len(active),
            "mean_intensity": round(float(np.mean(list(aus.values()))), 3),
        },
        "bbox": bbox,
    }


def _offset_bbox(result: dict, x: int, y: int) -> dict:
    bbox = result.get("bbox") if result else None
    if bbox is not None and (x or y):
        result["bbox"] = [bbox[0] + x, bbox[1] + y, bbox[2] + x, bbox[3] + y]
    return result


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

    import os
    import tempfile
    import cv2
    from PIL import Image

    crop = image_bgr
    x1 = y1 = 0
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
            crop = image_bgr
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            x1 = y1 = 0

        # A cache miss is caught by ensure_loaded() with Hub offline mode enabled.
        if not ensure_loaded():
            geometric = get_geometric_au_proxies(crop, assume_face=face_hint is not None)
            return _offset_bbox(geometric, x1, y1) or _empty_result(_load_error or "load_failed")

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
            fallback = get_geometric_au_proxies(crop, assume_face=face_hint is not None)
            if fallback:
                return _offset_bbox(fallback, x1, y1)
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

        if not any(value is not None for value in aus.values()):
            fallback = get_geometric_au_proxies(crop, assume_face=face_hint is not None)
            if fallback:
                return _offset_bbox(fallback, x1, y1)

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
        logger.info("py-feat AU detection failed (%s); trying geometric proxies.", exc)
        fallback = get_geometric_au_proxies(
            image_bgr if face_hint is None else crop,
            assume_face=face_hint is not None,
        )
        return _offset_bbox(fallback, x1, y1) or _empty_result(f"exception: {exc}")


def describe_status() -> dict:
    """For /health or debug endpoints."""
    return {
        "enabled": AU_ENABLED,
        "available": _available,
        "load_error": _load_error,
        "au_names": _PYFEAT_AU_NAMES,
        "active_threshold": AU_ACTIVE_THRESHOLD,
    }
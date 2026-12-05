"""
modules/image_emotion/au_detector.py — Action Unit detection (v2: no fabrication).

CHANGES FROM v1
---------------
* REMOVED `assume_face` fabrication. The previous `_opencv_geometry(assume_face=True)`
  path synthesized AU values from a fixed landmark template even when no face was
  detected. That is unacceptable for clinical use. Now: if py-feat and MediaPipe
  both fail, we return `available: False` and no AU numbers.
* PREFER probability columns (AU01, AU12) over raw regression (AU01_r, AU12_r).
  py-feat's XGBoost probabilities are already normalized to [0, 1]; the raw
  regression output has no fixed scale and cannot be safely normalized by v/5.
* GEOMETRIC PATH renamed to `geometric_proxies` in output, with `calibrated: False`
  flag, so downstream code knows these are heuristic approximations, not FACS values.
* MediaPipe FaceMesh path still used — but now returned under `geometric_proxies`,
  not under `aus`. Only py-feat output goes under `aus`.
* Every result carries `source`, `calibrated`, `method` for provenance.

GRACEFUL DEGRADATION
--------------------
If py-feat loads successfully: real AU probabilities.
Else if MediaPipe FaceMesh is available: geometric proxies (uncalibrated).
Else: `available: False, reason: "no_backend"`. NEVER fabricates.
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
    LOW_RESOLUTION_FACE_SIZE_PX,
)

logger = logging.getLogger("mindcare.image_emotion.au_detector")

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


def is_available() -> bool:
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
                au_model="xgb",
                emotion_model=None,
                device=AU_DEVICE,
            )
            _available = True
            logger.info("AU detector loaded (py-feat, au_model=xgb, device=%s).", AU_DEVICE)
            return True
        except Exception as exc:
            _load_error = str(exc)
            _available = False
            logger.info("py-feat unavailable offline (%s); trying MediaPipe geometric proxies.", exc)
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
    """No face, no backend, or error. NEVER contains fabricated AU numbers."""
    return {
        "available": False,
        "reason": reason,
        "source": "none",
        "calibrated": False,
        "method": "none",
        "aus": {name: None for name in _PYFEAT_AU_NAMES},
        "active_aus": [],
        "summary": {"n_active": 0, "mean_intensity": None},
        "occluded_regions": [],
        "low_confidence_aus": [],
        "landmark_reliability": 0.0,
        "low_resolution": False,
        "face_resolution_px": None,
    }


def _clip01(value: float) -> float:
    return round(float(np.clip(value, 0.0, 1.0)), 4)


def _with_quality_metadata(result: dict, image_shape: tuple) -> dict:
    """Attach resolution-based reliability without inventing AU measurements."""
    height, width = image_shape[:2]
    resolution = min(height, width)
    result["face_resolution_px"] = [int(width), int(height)]
    result["low_resolution"] = resolution < LOW_RESOLUTION_FACE_SIZE_PX
    result["landmark_reliability"] = round(
        min(1.0, resolution / float(LOW_RESOLUTION_FACE_SIZE_PX)), 4
    ) if result.get("available") else 0.0
    if result["low_resolution"]:
        values = result.get("aus") or {}
        proxies = result.get("geometric_proxies") or {}
        low_confidence = set(result.get("low_confidence_aus") or [])
        low_confidence.update(
            name for name, value in {**values, **proxies}.items() if value is not None
        )
        result["low_confidence_aus"] = sorted(low_confidence)
    return result


def _get_mesh_backend():
    """MediaPipe FaceMesh — used ONLY for geometric proxies, never for `aus`."""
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

            try:
                from backend.model_paths import ModelPaths, is_nonempty_file
            except ModuleNotFoundError:
                from model_paths import ModelPaths, is_nonempty_file

            paths = ModelPaths()
            cache_dir = os.environ.get("MINDCARE_MP_MODEL_CACHE")
            candidates = [
                paths.vision_face_landmarker,
            ]
            if cache_dir:
                candidates.insert(0, os.path.join(cache_dir, "face_landmarker.task"))
            elif not os.environ.get("MINDCARE_MODEL_ROOT"):
                candidates.append(paths.legacy_mp_models / "face_landmarker.task")
            model_path = next((os.path.abspath(os.fspath(p)) for p in candidates if is_nonempty_file(p)), None)
            if model_path is None:
                return None

            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
            )
            _mesh_backend = ("tasks", mp_vision.FaceLandmarker.create_from_options(options), mp)
        except Exception as exc:
            logger.debug("MediaPipe face mesh unavailable (%s).", exc)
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


def _compute_geometric_proxies(points: dict) -> Dict[str, float]:
    """
    Convert MediaPipe FaceMesh landmarks into scale-normalized PROXIES.

    IMPORTANT: These are NOT calibrated AU intensities. They are heuristic
    ratios of landmark distances to inter-ocular distance, clipped to [0, 1].
    The thresholds below were chosen by inspection of a handful of faces and
    have NOT been validated against DISFA/BP4D/EmotioNet FACS ground truth.
    They are useful as relative signals (smile-lift greater than rest-lift)
    but should NOT be reported as "AU12 = 0.73" in a clinical context.
    """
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

    return {
        "AU01": _clip01((inner_gap - 0.20) / 0.55),
        "AU02": _clip01((outer_gap - 0.20) / 0.55),
        "AU04": _clip01((_clip01((0.42 - inter_brow) / 0.22)
                        + _clip01((0.34 - brow_eye_gap) / 0.20)) / 2.0),
        "AU06": _clip01((corner_lift - 0.015) / 0.10),
        "AU12": _clip01((corner_lift - 0.015) / 0.10),
        "AU15": _clip01((corner_depression - 0.015) / 0.08),
        "AU25": _clip01((mouth_gap - 0.025) / 0.16),
    }


def _geometric_proxies_result(image_bgr: np.ndarray) -> dict:
    """
    MediaPipe FaceMesh geometric proxies. Returns a result dict with
    `available: True` only if a face mesh was actually found in the image.
    No fabrication: if no face, returns available=False.
    """
    try:
        found = _mesh_points(image_bgr)
    except Exception as exc:
        logger.debug("MediaPipe face mesh failed (%s).", exc)
        return _empty_result(f"mesh_error: {exc}")
    if found is None:
        return _empty_result("no_face_detected")
    points, bbox = found
    try:
        proxies = _compute_geometric_proxies(points)
    except (KeyError, ValueError, TypeError) as exc:
        logger.debug("Could not derive geometric proxies (%s).", exc)
        return _empty_result(f"proxy_math_error: {exc}")

    active = [
        {"name": name, "intensity": round(value, 3)}
        for name, value in proxies.items()
        if value >= AU_ACTIVE_THRESHOLD
    ]
    active.sort(key=lambda item: item["intensity"], reverse=True)
    result = {
        "available": True,
        "reason": "py-feat_unavailable_using_geometric_proxies",
        "source": "mediapipe_face_mesh",
        "calibrated": False,
        "method": "geometric_ratio_heuristic",
        # NOTE: geometric proxies go under a DIFFERENT key so downstream
        # code cannot mistake them for py-feat AU probabilities.
        "geometric_proxies": proxies,
        "aus": {name: None for name in _PYFEAT_AU_NAMES},
        "active_aus": active,
        "summary": {
            "n_active": len(active),
            "mean_intensity": round(float(np.mean(list(proxies.values()))), 3),
        },
        "bbox": bbox,
    }
    return _with_quality_metadata(result, image_bgr.shape)


def _offset_bbox(result: dict, x: int, y: int) -> dict:
    bbox = result.get("bbox") if result else None
    if bbox is not None and (x or y):
        result["bbox"] = [bbox[0] + x, bbox[1] + y, bbox[2] + x, bbox[3] + y]
    return result


def detect_au(image_bgr: np.ndarray, face_hint: Optional[tuple] = None) -> dict:
    """
    Run AU detection on a BGR image.

    Returns a result dict with strict provenance:
      - `aus`: py-feat AU probabilities ONLY (or None if unavailable)
      - `geometric_proxies`: heuristic proxies ONLY (or absent)
      - `source`, `calibrated`, `method`: provenance flags

    If py-feat fails and MediaPipe finds no face, returns `available: False`.
    NEVER fabricates AU values.
    """
    if not AU_ENABLED:
        return _empty_result("AU_ENABLED=0")
    if image_bgr is None or image_bgr.size == 0:
        return _empty_result("empty_image")

    import tempfile
    import cv2
    from PIL import Image

    crop = image_bgr
    x1 = y1 = 0
    try:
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

        if not ensure_loaded():
            # py-feat unavailable — try geometric proxies on the crop.
            geo = _geometric_proxies_result(crop)
            return _with_quality_metadata(_offset_bbox(geo, x1, y1), crop.shape)

        fd, tmp_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            Image.fromarray(rgb).save(tmp_path)
            fex = _detector.detect(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        if fex is None or len(fex) == 0:
            geo = _geometric_proxies_result(crop)
            return _with_quality_metadata(_offset_bbox(geo, x1, y1), crop.shape)

        if face_hint is not None:
            row = fex.iloc[0]
        else:
            if "FaceRectX" in fex.columns:
                areas = fex["FaceRectWidth"] * fex["FaceRectHeight"]
                row = fex.loc[areas.idxmax()]
            else:
                row = fex.iloc[0]

        # PREFER probability columns (already in [0,1]) over raw regression (_r).
        aus: Dict[str, Optional[float]] = {}
        for name in _PYFEAT_AU_NAMES:
            # Try probability first, fall back to raw only if probability missing.
            val = row.get(name, row.get(name + "_r", None))
            try:
                if val is None:
                    aus[name] = None
                else:
                    f = float(val)
                    aus[name] = None if np.isnan(f) else round(float(np.clip(f, 0.0, 1.0)), 4)
            except (TypeError, ValueError):
                aus[name] = None

        if not any(v is not None for v in aus.values()):
            geo = _geometric_proxies_result(crop)
            return _with_quality_metadata(_offset_bbox(geo, x1, y1), crop.shape)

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
        result = {
            "available": True,
            "source": "pyfeat_xgb",
            "calibrated": True,   # py-feat probabilities ARE probabilities
            "method": "pyfeat_xgboost",
            "aus": aus,
            "active_aus": active,
            "summary": summary,
            "bbox": None,
        }
        return _with_quality_metadata(result, crop.shape)
    except Exception as exc:
        logger.info("py-feat AU detection failed (%s); trying geometric proxies.", exc)
        geo = _geometric_proxies_result(image_bgr if face_hint is None else crop)
        return _with_quality_metadata(
            _offset_bbox(geo, x1, y1),
            image_bgr.shape if face_hint is None else crop.shape,
        )


def describe_status() -> dict:
    return {
        "enabled": AU_ENABLED,
        "available": _available,
        "load_error": _load_error,
        "au_names": _PYFEAT_AU_NAMES,
        "active_threshold": AU_ACTIVE_THRESHOLD,
    }
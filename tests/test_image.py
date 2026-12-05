"""
tests/test_image_module_complete.py — Complete functional test of the image_emotion module.

Verifies:
  1. Module imports cleanly (config, model, detector, pose, predictor, quality, tracker, mp_compat)
  2. Config exposes every symbol the other modules expect
  3. Model loads and classifies (or degrades gracefully when weights are missing)
  4. Detector finds faces on synthetic images
  5. Pose module imports mp_compat correctly (the K1 bug)
  6. Predictor returns every documented output field
  7. predict_frame exists and works (the missing function in backend)
  8. Quality gate rejects blanks / accepts normal faces
  9. Tracker assigns stable IDs across frames
 10. End-to-end: image → JSON with all documented keys

Run:
    cd E:\\mindcare
    python -m pytest tests/test_image_module_complete.py -v

If a section is skipped, it's because a runtime dependency (model weights,
MediaPipe TFLite, torch) isn't available. Skips are logged with the reason.
"""
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

# ── Bootstrap: make the backend importable regardless of pytest rootdir ────
BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _make_face_like_image(w: int = 224, h: int = 224) -> np.ndarray:
    """Create a synthetic image that Haar cascades sometimes detect as a face.
    Even if the detector doesn't fire, this exercises the pipeline end-to-end."""
    img = np.full((h, w, 3), 200, dtype=np.uint8)
    # Draw a crude face: oval outline + two eyes + mouth
    import cv2
    cv2.ellipse(img, (w // 2, h // 2), (w // 3, h // 2 - 10), 0, 0, 360, (120, 100, 80), -1)
    cv2.circle(img, (w // 2 - 30, h // 2 - 20), 12, (255, 255, 255), -1)
    cv2.circle(img, (w // 2 + 30, h // 2 - 20), 12, (255, 255, 255), -1)
    cv2.circle(img, (w // 2 - 30, h // 2 - 20), 5, (0, 0, 0), -1)
    cv2.circle(img, (w // 2 + 30, h // 2 - 20), 5, (0, 0, 0), -1)
    cv2.ellipse(img, (w // 2, h // 2 + 40), (40, 15), 0, 0, 180, (80, 60, 60), -1)
    return img


def _make_blank_image(w: int = 320, h: int = 240) -> np.ndarray:
    return np.full((h, w, 3), 128, dtype=np.uint8)


def _to_png_bytes(img: np.ndarray) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".png", img)
    assert ok, "cv2.imencode failed"
    return buf.tobytes()


# ═══════════════════════════════════════════════════════════════════════════
# 1. Import smoke tests
# ═══════════════════════════════════════════════════════════════════════════

class TestImports:
    def test_config_imports(self):
        from modules.image_emotion import config
        assert config is not None

    def test_model_imports(self):
        from modules.image_emotion import model
        assert model is not None

    def test_detector_imports(self):
        from modules.image_emotion import detector
        assert detector is not None

    def test_pose_imports(self):
        from modules.image_emotion import pose
        assert pose is not None

    def test_predictor_imports(self):
        from modules.image_emotion import predictor
        assert predictor is not None

    def test_quality_imports(self):
        from modules.image_emotion import quality
        assert quality is not None

    def test_tracker_imports(self):
        from modules.image_emotion import tracker
        assert tracker is not None

    def test_mp_compat_imports(self):
        from modules.image_emotion import mp_compat
        assert mp_compat is not None


# ═══════════════════════════════════════════════════════════════════════════
# 2. Config contract — the model.py imports these by name; if any are
#    missing, model.py fails to import at all.
# ═══════════════════════════════════════════════════════════════════════════

class TestConfigContract:
    REQUIRED = [
        "EMOTION_LABELS",
        "EMOTION_TEMPERATURE",
        "FACE_LABEL_ORDER_OVERRIDE",
        "FACE_MODEL_CANDIDATE_DIRS",
        "HF_CACHE_DIR",
        "IMAGE_EMOTION_MODEL_ID",
        "MODEL_INPUT_SIZE",
        "USE_TTA_FLIP",
        "LabelMismatchError",
        "build_label_remap",
    ]

    def test_all_required_symbols_present(self):
        from modules.image_emotion import config
        missing = [s for s in self.REQUIRED if not hasattr(config, s)]
        assert not missing, f"config is missing: {missing}"

    def test_emotion_labels_are_the_canonical_7(self):
        from modules.image_emotion.config import EMOTION_LABELS
        assert len(EMOTION_LABELS) == 7, f"expected 7 labels, got {len(EMOTION_LABELS)}: {EMOTION_LABELS}"
        expected = {"anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"}
        assert set(EMOTION_LABELS) == expected, f"got {set(EMOTION_LABELS)}, expected {expected}"

    def test_build_label_remap_handles_canonical_order(self):
        from modules.image_emotion.config import build_label_remap
        # Map where checkpoint order == canonical order
        id2label = {0: "angry", 1: "disgust", 2: "fear", 3: "happy",
                    4: "neutral", 5: "sad", 6: "surprise"}
        remap = build_label_remap(id2label)
        assert len(remap) == 7
        assert all(c >= 0 for c in remap), f"remap has -1 (dropped class) for canonical order: {remap}"

    def test_build_label_remap_handles_shuffled_order(self):
        from modules.image_emotion.config import build_label_remap, EMOTION_LABELS
        # Map where checkpoint order is shuffled: happy(3) is at index 0, etc.
        id2label = {0: "happy", 1: "sad", 2: "anger", 3: "neutral",
                    4: "disgust", 5: "fear", 6: "surprise"}
        remap = build_label_remap(id2label)
        # Verify: model index 0 → canonical index of "happy"
        assert remap[0] == EMOTION_LABELS.index("happy")
        assert remap[1] == EMOTION_LABELS.index("sad")
        assert remap[2] == EMOTION_LABELS.index("anger")

    def test_build_label_remap_rejects_generic_names(self):
        from modules.image_emotion.config import build_label_remap, LabelMismatchError
        id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        with pytest.raises(LabelMismatchError):
            build_label_remap(id2label)

    def test_build_label_remap_rejects_missing_canonical_classes(self):
        from modules.image_emotion.config import build_label_remap, LabelMismatchError
        id2label = {0: "anger", 1: "happy", 2: "neutral", 3: "surprise"}
        with pytest.raises(LabelMismatchError, match="disgust, fear, sad"):
            build_label_remap(id2label)


def test_refine_surprise_vs_sad_uses_sad_action_units():
    from modules.image_emotion.predictor import _refine_surprise_vs_sad

    probs = {
        "anger": 0.05, "disgust": 0.05, "fear": 0.05, "happy": 0.05,
        "neutral": 0.10, "sad": 0.20, "surprise": 0.50,
    }
    refined = _refine_surprise_vs_sad(
        probs,
        {"available": True, "aus": {"AU05": 0.0, "AU26": 0.0, "AU43": 0.3}},
    )

    assert refined["sad"] > probs["sad"]
    assert refined["surprise"] < probs["surprise"]
    assert sum(refined.values()) == pytest.approx(1.0)


def test_refine_surprise_without_surprise_cues_shifts_toward_neutral():
    from modules.image_emotion.predictor import _refine_surprise_vs_sad

    probs = {
        "anger": 0.05, "disgust": 0.05, "fear": 0.05, "happy": 0.05,
        "neutral": 0.10, "sad": 0.20, "surprise": 0.50,
    }
    refined = _refine_surprise_vs_sad(
        probs,
        {"available": True, "aus": {"AU05": 0.0, "AU26": 0.0, "AU04": 0.0}},
    )

    assert refined["neutral"] > probs["neutral"]
    assert refined["surprise"] < probs["surprise"]
    assert sum(refined.values()) == pytest.approx(1.0)


def test_au_ambiguity_resolver_applies_small_consistent_nudge():
    from modules.image_emotion.predictor import _resolve_au_ambiguity

    probs = {
        "anger": 0.08, "disgust": 0.08, "fear": 0.08, "happy": 0.24,
        "neutral": 0.12, "sad": 0.22, "surprise": 0.18,
    }
    refined = _resolve_au_ambiguity(
        probs,
        {"available": True, "aus": {"AU12": 0.9, "AU15": 0.1}},
    )

    assert refined["happy"] > probs["happy"]
    assert sum(refined.values()) == pytest.approx(1.0)
    assert refined["happy"] - refined["sad"] < 0.1


def test_au_reliability_suppresses_lower_face_actions_when_occluded():
    from modules.image_emotion.detector import FaceBox
    from modules.image_emotion.predictor import (
        _apply_au_reliability,
        _has_hand_near_lower_face,
    )

    box = FaceBox(20, 20, 120, 120, 0.9)
    assert _has_hand_near_lower_face({"left_wrist": (80, 100)}, box)
    assert not _has_hand_near_lower_face({"left_wrist": (80, 30)}, box)
    result = _apply_au_reliability(
        {
            "available": True,
            "aus": {"AU04": 0.7, "AU15": 0.8, "AU17": 0.7, "AU23": 0.9, "AU26": 0.8},
            "active_aus": [{"name": "AU04"}, {"name": "AU15"}],
            "summary": {"n_active": 2, "mean_intensity": 0.78},
            "landmark_reliability": 1.0,
        },
        box,
        {"_lower_face_hand_occlusion": True},
    )

    assert result["occluded_regions"] == ["lower_face"]
    assert result["aus"]["AU04"] == 0.7
    assert all(result["aus"][name] is None for name in ("AU15", "AU17", "AU23", "AU26"))
    assert {"AU15", "AU17", "AU23", "AU26"} <= set(result["low_confidence_aus"])
    assert [item["name"] for item in result["active_aus"]] == ["AU04"]

    low_resolution = _apply_au_reliability(
        {"available": True, "aus": {"AU04": 0.7, "AU12": 0.8}, "active_aus": [], "summary": {}},
        FaceBox(20, 20, 80, 80, 0.9),
        {},
    )
    assert low_resolution["low_resolution"] is True
    assert low_resolution["aus"] == {"AU04": None, "AU12": None}
    assert set(low_resolution["low_confidence_aus"]) == {"AU04", "AU12"}


def test_explanation_clamps_regional_scores_and_marks_reliability_caveats():
    from modules.image_emotion.predictor import _explain_prediction

    explanation = _explain_prediction(
        "happy",
        {"happy": 0.34, "sad": 0.31, "neutral": 0.2, "anger": 0.05, "disgust": 0.04, "fear": 0.03, "surprise": 0.03},
        {"aus": {"AU12": 1.0}, "low_resolution": True, "occluded_regions": ["lower_face"]},
        {"mouth_jaw": 1.0},
    )

    assert all(0.0 <= item["score"] <= 1.0 for item in explanation["primary_regions"])
    assert explanation["ambiguous"] is True
    assert explanation["occlusion_warning"]
    assert explanation["reliability_notes"]


def test_observation_report_accepts_missing_indicators_and_none_values():
    from modules.image_emotion.predictor import _build_observation_report

    report = _build_observation_report(
        {"emotion_raw": None, "quality": None},
        None,
        None,
        None,
        0.0,
        {"affective_flatness": None, "psychomotor_slumping": None, "masked_affect": None},
    )

    assert report["clinical_indicators"]["affective_flatness"] is None
    assert "uncertain" in report["printable_report"]


# ═══════════════════════════════════════════════════════════════════════════
# 3. Pose module — the K1 bug: mp_compat must be a bound name
# ═══════════════════════════════════════════════════════════════════════════

class TestPoseModule:
    def test_mp_compat_is_bound_in_pose(self):
        """The K1 bug: `from .mp_compat import *` leaves `mp_compat` unbound.
        The fix `from . import mp_compat` binds the module itself."""
        from modules.image_emotion import pose
        assert hasattr(pose, "mp_compat"), (
            "pose.py does not bind `mp_compat` — the K1 fix is missing. "
            "Add `from . import mp_compat` at the top of pose.py."
        )
        # And the module must actually expose the landmark constants
        assert hasattr(pose.mp_compat, "POSE_LANDMARK_NOSE")
        assert hasattr(pose.mp_compat, "POSE_LANDMARK_LEFT_SHOULDER")

    def test_pose_public_functions_exist(self):
        from modules.image_emotion import pose
        for name in ("extract_pose_landmarks", "compute_static_pose_features",
                     "compute_temporal_features", "resolve_pose_sources",
                     "compute_body_kinematics"):
            assert hasattr(pose, name), f"pose.py missing {name}"


# ═══════════════════════════════════════════════════════════════════════════
# 4. Quality gate — blank crops rejected, normal crops accepted
# ═══════════════════════════════════════════════════════════════════════════

class TestQualityGate:
    def test_blank_crop_rejected(self):
        from modules.image_emotion.quality import assess_crop_quality
        blank = _make_blank_image(160, 160)
        report = assess_crop_quality(blank)
        # A perfectly flat gray image has zero Laplacian variance
        assert not report.is_acceptable or "too_blurry" in report.reasons

    def test_synthetic_face_accepted(self):
        from modules.image_emotion.quality import assess_crop_quality
        face = _make_face_like_image(160, 160)
        report = assess_crop_quality(face)
        assert report.is_acceptable, f"rejected for: {report.reasons}"
        assert report.blur_variance > 5.0
        assert 25 < report.brightness_mean < 230


# ═══════════════════════════════════════════════════════════════════════════
# 5. Detector — finds a face on a synthetic face-like image (or reports
#    why it couldn't, without crashing)
# ═══════════════════════════════════════════════════════════════════════════

class TestDetector:
    def test_detector_loads(self):
        from modules.image_emotion.detector import FaceDetector
        det = FaceDetector()
        assert det is not None

    def test_detector_returns_list_on_blank(self):
        from modules.image_emotion.detector import FaceDetector
        det = FaceDetector()
        result = det.detect(_make_blank_image())
        assert isinstance(result, list)
        # Blank image should have no faces
        assert len(result) == 0

    def test_detector_returns_list_on_face_like(self):
        from modules.image_emotion.detector import FaceDetector
        det = FaceDetector()
        result = det.detect(_make_face_like_image(320, 320))
        # A synthetic face might or might not be detected; either way, no crash
        assert isinstance(result, list)

    def test_backend_name(self):
        from modules.image_emotion.detector import FaceDetector
        det = FaceDetector()
        name = det.backend_name()
        assert isinstance(name, str)
        assert len(name) > 0


# ═══════════════════════════════════════════════════════════════════════════
# 6. Model — loads or degrades gracefully; returns correct label set
# ═══════════════════════════════════════════════════════════════════════════

class TestModel:
    def test_model_status_returns_dict(self):
        from modules.image_emotion.model import model_status
        status = model_status()
        assert isinstance(status, dict)
        assert "loaded" in status
        assert isinstance(status["loaded"], bool)

    def test_model_load_or_skip(self):
        """Try to load the model. If weights aren't on disk and no internet,
        skip with the reason from the module."""
        from modules.image_emotion.model import get_model_and_processor, model_status
        try:
            model, processor, device = get_model_and_processor()
        except Exception as exc:
            st = model_status()
            pytest.skip(f"Model unavailable: {st.get('error') or exc}")
            return
        assert model is not None
        assert processor is not None
        # Labels must be the canonical 7
        labels = [str(v).lower() for v in model.config.id2label.values()]
        assert len(labels) == 7, f"model has {len(labels)} classes: {labels}"

    def test_classify_faces_batch_on_synthetic(self):
        from modules.image_emotion.model import classify_faces_batch, is_loaded, get_model_and_processor
        if not is_loaded():
            try:
                get_model_and_processor()
            except Exception as exc:
                pytest.skip(f"Model unavailable: {exc}")
                return

        crops = [_make_face_like_image(96, 96), _make_face_like_image(96, 96)]
        results = classify_faces_batch(crops)
        assert len(results) == len(crops), f"got {len(results)} results for {len(crops)} crops"
        for r in results:
            assert "emotion" in r
            assert "confidence" in r
            assert "probabilities" in r
            assert "top3" in r
            assert r["emotion"] in [
                "anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"
            ], f"non-canonical emotion: {r['emotion']}"
            # Probabilities must sum to 1.0 (or close, after renormalisation)
            total = sum(r["probabilities"].values())
            assert 0.99 <= total <= 1.01, f"probabilities sum {total}"

    def test_classify_returns_canonical_keys(self):
        """Every probability key must be one of the 7 canonical labels."""
        from modules.image_emotion.model import classify_faces_batch, is_loaded
        if not is_loaded():
            pytest.skip("Model not loaded")
        results = classify_faces_batch([_make_face_like_image(96, 96)])
        r = results[0]
        canonical = {"anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"}
        assert set(r["probabilities"].keys()) <= canonical, (
            f"non-canonical keys: {set(r['probabilities'].keys()) - canonical}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 7. Predictor — the contract check
# ═══════════════════════════════════════════════════════════════════════════

class TestPredictorContract:
    """Checks every documented output field of predict() and predict_bytes()"""

    REQUIRED_TOP_FIELDS = [
        "face_detected",
        "num_faces",
        "emotion",
        "confidence",
        "probabilities",
        "faces",
        "timestamp",
        "disclaimer",
        "is_diagnosis",
    ]

    def test_predict_on_blank(self):
        from modules.image_emotion.predictor import predict, ImageValidationError
        import tempfile
        blank = _make_blank_image()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(_to_png_bytes(blank))
            path = f.name
        try:
            result = predict(path)
            assert isinstance(result, dict)
            assert "face_detected" in result
            assert result["face_detected"] is False
            assert result["num_faces"] == 0
            assert "is_diagnosis" in result
            assert result["is_diagnosis"] is False
        finally:
            os.unlink(path)

    def test_predict_bytes_on_blank(self):
        from modules.image_emotion.predictor import predict_bytes
        result = predict_bytes(_to_png_bytes(_make_blank_image()))
        assert isinstance(result, dict)
        assert "face_detected" in result
        assert result["face_detected"] is False

    def test_predict_bytes_all_top_fields(self):
        from modules.image_emotion.predictor import predict_bytes
        result = predict_bytes(_to_png_bytes(_make_face_like_image(320, 320)))
        for f in self.REQUIRED_TOP_FIELDS:
            assert f in result, f"predict_bytes missing top-level field: {f}"
        assert result["is_diagnosis"] is False
        assert isinstance(result["disclaimer"], str)
        assert "not a mental-health diagnosis" in result["disclaimer"].lower() or \
               "not a diagnosis" in result["disclaimer"].lower()

    def test_predict_bytes_face_fields(self):
        """When a face IS found, the per-face dict must have every field."""
        from modules.image_emotion.predictor import predict_bytes
        result = predict_bytes(_to_png_bytes(_make_face_like_image(320, 320)))
        if not result["face_detected"]:
            pytest.skip("Synthetic face not detected; can't test per-face fields")
        for face in result["faces"]:
            assert "bbox" in face
            assert {"x", "y", "w", "h"} <= set(face["bbox"].keys())
            assert "detection_confidence" in face
            assert "quality" in face
            assert "pose" in face
            assert "emotion_raw" in face

    def test_predict_frame_exists(self):
        """The function that was missing in the backend's predictor.py."""
        from modules.image_emotion import predictor
        assert hasattr(predictor, "predict_frame"), (
            "predictor.py is missing predict_frame(). The backend's version dropped it; "
            "the old version had it. Add it back."
        )

    def test_predict_frame_works(self):
        from modules.image_emotion.predictor import predict_frame
        result = predict_frame(_make_face_like_image(320, 320))
        assert isinstance(result, dict)
        assert "face_detected" in result
        assert "emotion" in result
        assert "is_diagnosis" in result

    def test_predict_frame_blank(self):
        from modules.image_emotion.predictor import predict_frame
        result = predict_frame(_make_blank_image())
        assert result["face_detected"] is False

    def test_predict_frame_rejects_none(self):
        from modules.image_emotion.predictor import predict_frame
        result = predict_frame(None)
        assert result["face_detected"] is False

    def test_predict_frame_extra_fields(self):
        """The old version returned these two extra fields that the backend dropped."""
        from modules.image_emotion.predictor import predict_frame
        result = predict_frame(_make_face_like_image(320, 320))
        # These two are what the old version had that the backend was missing
        assert "emotion_distribution" in result or result["face_detected"] is False
        assert "dominant_emotion" in result or result["face_detected"] is False

    def test_predict_frame_reports_below_confidence_floor(self):
        """When the model's top confidence is below MIN_PREDICTION_CONFIDENCE,
        it should report emotion=None with a reason, not a confident-looking guess."""
        from modules.image_emotion.predictor import predict_frame
        from modules.image_emotion.config import MIN_PREDICTION_CONFIDENCE
        result = predict_frame(_make_face_like_image(320, 320))
        if not result["face_detected"]:
            pytest.skip("No face detected")
        if result["confidence"] is not None and result["confidence"] < MIN_PREDICTION_CONFIDENCE:
            assert result["emotion"] is None
            assert "reason" in result
            assert "below" in result["reason"].lower()


# ═══════════════════════════════════════════════════════════════════════════
# 8. Tracker — stable IDs across frames
# ═══════════════════════════════════════════════════════════════════════════

class TestTracker:
    def test_tracker_assigns_ids(self):
        from modules.image_emotion.tracker import PersonTracker
        from modules.image_emotion.detector import FaceBox
        tracker = PersonTracker(iou_threshold=0.3, max_missed_frames=3, history_window=10)
        box1 = FaceBox(x=100, y=100, w=80, h=80, confidence=0.9)
        result1 = tracker.update([box1], timestamp=0.0)
        assert len(result1) == 1
        tid1 = list(result1.keys())[0]

        box2 = FaceBox(x=105, y=105, w=80, h=80, confidence=0.85)
        result2 = tracker.update([box2], timestamp=0.1)
        assert tid1 in result2, "track_id should be stable across frames with overlapping boxes"

    def test_tracker_drops_stale(self):
        from modules.image_emotion.tracker import PersonTracker
        from modules.image_emotion.detector import FaceBox
        tracker = PersonTracker(iou_threshold=0.3, max_missed_frames=2, history_window=10)
        box = FaceBox(x=100, y=100, w=80, h=80, confidence=0.9)
        tracker.update([box], timestamp=0.0)
        # Feed empty frames repeatedly
        for _ in range(5):
            tracker.update([], timestamp=0.1)
        assert len(tracker.tracks) == 0, "track should be dropped after max_missed_frames"


# ═══════════════════════════════════════════════════════════════════════════
# 9. End-to-end via the Flask API
# ═══════════════════════════════════════════════════════════════════════════

class TestEndToEnd:
    def test_api_image_endpoint(self):
        """POST a synthetic image to /api/v1/analyze and check the JSON shape."""
        try:
            import app as A
        except ImportError as exc:
            pytest.skip(f"Cannot import backend app: {exc}")
            return
        client = A.app.test_client()
        png_bytes = _to_png_bytes(_make_face_like_image(320, 320))
        resp = client.post(
            "/api/v1/analyze",
            data={"image": (io.BytesIO(png_bytes), "test.png")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200, f"got {resp.status_code}: {resp.data[:200]}"
        body = resp.get_json()
        assert "result" in body, f"no 'result' key in: {list(body.keys())}"
        result = body["result"]
        assert "per_modality" in result, f"result keys: {list(result.keys())}"
        vision = result["per_modality"].get("vision", {})
        assert "face_detected" in vision
        assert "disclaimer" in result


# ═══════════════════════════════════════════════════════════════════════════
# 10. Regression guard: every file the frontend / API calls must exist
# ═══════════════════════════════════════════════════════════════════════════

class TestFilesPresent:
    REQUIRED = [
        "config.py",
        "model.py",
        "detector.py",
        "pose.py",
        "predictor.py",
        "quality.py",
        "tracker.py",
        "mp_compat.py",
    ]

    def test_all_required_files_exist(self):
        module_dir = Path(__file__).resolve().parents[1] / "backend" / "modules" / "image_emotion"
        missing = [f for f in self.REQUIRED if not (module_dir / f).exists()]
        assert not missing, f"missing files: {missing}"
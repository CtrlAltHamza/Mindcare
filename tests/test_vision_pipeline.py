from __future__ import annotations

import numpy as np
import pytest

from modules.image_emotion import model, predictor
from modules.image_emotion.config import DIAGNOSTIC_DISCLAIMER, EMOTION_LABELS
from modules.image_emotion.detector import FaceBox


def test_five_image_batch_runs_classification_and_image_pipeline(
    five_synthetic_images, monkeypatch
):
    image_arrays = [predictor._load_image_bgr_from_path(str(path)) for path in five_synthetic_images]
    batch_sizes = []

    def fake_classify_faces_batch(crops):
        batch_sizes.append(len(crops))
        probabilities = {label: 1.0 / len(EMOTION_LABELS) for label in EMOTION_LABELS}
        return [
            {
                "emotion": "neutral",
                "confidence": probabilities["neutral"],
                "probabilities": probabilities,
                "top3": [],
            }
            for _crop in crops
        ]

    class FakeDetector:
        unavailable_reason = None

        def detect(self, _image):
            return [FaceBox(36, 28, 184, 184, 0.95)]

    monkeypatch.setattr(model, "classify_faces_batch", fake_classify_faces_batch)
    monkeypatch.setattr(predictor, "_get_detector", lambda: FakeDetector())
    monkeypatch.setattr(predictor, "_pose_for", lambda *_args: {})
    monkeypatch.setattr(
        predictor,
        "_au_for",
        lambda *_args: {"available": False, "aus": {}, "occluded_regions": []},
    )

    batch_results = model.classify_faces_batch(image_arrays)
    pipeline_results = [predictor.predict_image_emotion(image) for image in image_arrays]

    assert len(batch_results) == len(five_synthetic_images) == 5
    assert batch_sizes[0] == 5
    assert len(pipeline_results) == 5
    for result in pipeline_results:
        assert result["face_detected"] is True
        assert result["is_diagnosis"] is False
        assert result["disclaimer"] == DIAGNOSTIC_DISCLAIMER
        if result["emotion"] is not None:
            assert result["emotion"] in EMOTION_LABELS
        assert "clinical_indicators" in result


def test_synthetic_mp4_video_processes_frames_and_degrades_without_faces(
    synthetic_video_path, monkeypatch
):
    class EmptyDetector:
        def detect(self, _frame):
            return []

    monkeypatch.setattr(predictor, "_get_detector", lambda: EmptyDetector())
    result = predictor.process_video(str(synthetic_video_path), sample_fps=4.0)

    assert result["status"] == "success"
    assert result["frames_processed"] > 0
    assert result["tracks"] == {}
    assert result["rppg"]["available"] is False
    assert "diagnosis" in result["disclaimer"].lower()


def test_missing_video_returns_a_graceful_failure(tmp_path):
    result = predictor.process_video(str(tmp_path / "missing.mp4"))

    assert result["status"] == "failed"
    assert "error" in result

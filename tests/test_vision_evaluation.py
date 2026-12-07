import sys
from pathlib import Path

import numpy as np

from eval.harness import _adapter_vision, evaluate


LABELS = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def test_strict_metrics_keep_ground_truth_support_for_abstained_classes():
    rows = [
        {"true": "anger", "pred": "anger"},
        {"true": "disgust", "pred": ""},
    ]

    result = evaluate(rows, [], LABELS)

    assert result["class_support"]["anger"] == 1
    assert result["class_support"]["disgust"] == 1
    assert result["per_class_strict"]["disgust"]["support"] == 1
    assert result["per_class_strict"]["disgust"]["recall"] == 0.0
    assert result["confusion_labels_strict"][-1] == "abstain"


def test_aligned_crop_adapter_uses_classifier_without_face_detector(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "backend"))
    import cv2
    from modules.image_emotion import model as vision_model
    from modules.image_emotion import predictor

    expected_image = np.zeros((48, 48, 3), dtype=np.uint8)
    monkeypatch.setattr(cv2, "imread", lambda path, mode: expected_image)
    monkeypatch.setattr(
        vision_model,
        "classify_faces_batch",
        lambda images: [{"emotion": "happy", "probabilities": {"happy": 1.0}}],
    )
    monkeypatch.setattr(
        predictor,
        "predict",
        lambda path: (_ for _ in ()).throw(AssertionError("detector path must be bypassed")),
    )

    result = _adapter_vision(
        {"input": str(tmp_path / "aligned.jpg"), "input_is_face_crop": "true"},
        LABELS,
    )

    assert result == {"pred": "happy", "probs": {"happy": 1.0}}

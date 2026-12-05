import importlib
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "backend")

import app as A
from modules import portal_db
from modules.image_emotion import config as image_emotion_config


@pytest.fixture
def baseline_client(tmp_path, monkeypatch):
    monkeypatch.setattr(portal_db, "DB_PATH", tmp_path / "portal.db")
    portal_db.initialize_db()

    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(A.inference, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(A.inference, "_registry", None)
    monkeypatch.setattr(A, "REGISTRY", A.inference.get_registry())
    monkeypatch.setattr(A, "_annotated_face_uri", lambda *args: None)
    monkeypatch.setattr(A, "_detect_au", lambda *args, **kwargs: {"available": False})

    with portal_db.get_connection() as connection:
        user_id = connection.execute(
            "SELECT id FROM portal_users WHERE role = 'user' ORDER BY id LIMIT 1"
        ).fetchone()["id"]
    return A.app.test_client(), user_id


def _vision_result(label, probabilities, *, acceptable=True, box=(0, 0, 120, 120)):
    quality = {
        "is_acceptable": acceptable,
        "blurred": not acceptable,
        "interpolated": False,
    }
    return {
        "face_detected": True,
        "num_faces": 1,
        "emotion": label,
        "confidence": max(probabilities.values()),
        "probabilities": probabilities,
        "quality": quality,
        "faces": [
            {
                "bbox": list(box),
                "detector_confidence": 0.99,
                "quality": quality,
            }
        ],
    }


def _upload(client, path, *, user_id, payload=b"portrait"):
    return client.post(
        path,
        data={
            "user_id": str(user_id),
            "image": (io.BytesIO(payload), "portrait.jpg"),
        },
        content_type="multipart/form-data",
    )


def _vision(analyze_image):
    return type("Vision", (), {"analyze_image": staticmethod(analyze_image)})()


def test_identity_match_defaults_off_and_different_session_images_are_allowed(
    baseline_client, monkeypatch
):
    configured_flag = image_emotion_config.IDENTITY_MATCH_ENABLED
    monkeypatch.delenv("IDENTITY_MATCH_ENABLED", raising=False)
    try:
        importlib.reload(image_emotion_config)
        assert image_emotion_config.IDENTITY_MATCH_ENABLED is False
    finally:
        image_emotion_config.IDENTITY_MATCH_ENABLED = configured_flag

    client, user_id = baseline_client
    labels = {
        b"first-picture": "happy",
        b"second-picture": "sad",
    }

    def analyze_image(path):
        image_bytes = Path(path).read_bytes()
        label = labels[image_bytes]
        probabilities = {
            "angry": 0.02,
            "disgust": 0.02,
            "fear": 0.02,
            "happy": 0.90 if label == "happy" else 0.02,
            "neutral": 0.02,
            "sad": 0.90 if label == "sad" else 0.02,
            "surprise": 0.02,
        }
        return _vision_result(label, probabilities), []

    monkeypatch.setattr(A.inference, "get_vision", lambda: _vision(analyze_image))

    responses = [
        _upload(client, "/api/v1/analyze", user_id=user_id, payload=payload)
        for payload in labels
    ]

    assert [response.status_code for response in responses] == [200, 200]
    results = [response.get_json()["result"] for response in responses]
    assert [result["per_modality"]["vision"]["emotion"] for result in results] == [
        "happy",
        "sad",
    ]
    assert all("identity_matched" not in result for result in results)


def test_neutral_baseline_enrollment_persists_expression_distribution(
    baseline_client, monkeypatch
):
    client, user_id = baseline_client
    probabilities = {
        "angry": 0.02,
        "disgust": 0.02,
        "fear": 0.02,
        "happy": 0.10,
        "neutral": 0.80,
        "sad": 0.02,
        "surprise": 0.02,
    }
    result = _vision_result("neutral", probabilities)
    monkeypatch.setattr(
        A.inference,
        "get_vision",
        lambda: _vision(lambda path: (result, [])),
    )

    response = _upload(client, "/api/v1/baseline/enroll", user_id=user_id)

    assert response.status_code == 201
    baseline = response.get_json()["baseline"]
    assert baseline["label"] == "neutral"
    assert baseline["emotion_probabilities"] == probabilities
    assert baseline["enrolled_at"]
    assert baseline["embedding"] is None
    with portal_db.get_connection() as connection:
        stored = connection.execute(
            "SELECT label, emotion_probabilities_json, enrolled_at, embedding_json "
            "FROM user_emotion_baselines WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    assert stored["label"] == "neutral"
    assert json.loads(stored["emotion_probabilities_json"]) == probabilities
    assert stored["enrolled_at"] == baseline["enrolled_at"]
    assert stored["embedding_json"] is None


@pytest.mark.parametrize(
    ("label", "probabilities", "acceptable", "expected_message"),
    [
        (
            "happy",
            {"neutral": 0.05, "happy": 0.90, "sad": 0.05},
            True,
            "neutral-expression photo",
        ),
        (
            "neutral",
            {"neutral": 0.80, "happy": 0.10, "sad": 0.10},
            False,
            "quality is too low",
        ),
        (
            "neutral",
            {"neutral": 0.15, "happy": 0.425, "sad": 0.425},
            True,
            "confidence is below",
        ),
    ],
)
def test_neutral_baseline_rejects_non_neutral_low_confidence_or_poor_quality(
    baseline_client,
    monkeypatch,
    label,
    probabilities,
    acceptable,
    expected_message,
):
    client, user_id = baseline_client
    result = _vision_result(label, probabilities, acceptable=acceptable)
    monkeypatch.setattr(
        A.inference,
        "get_vision",
        lambda: _vision(lambda path: (result, [])),
    )

    response = _upload(client, "/api/v1/baseline/enroll", user_id=user_id)

    assert response.status_code == 422
    assert expected_message in response.get_json()["error"]
    with portal_db.get_connection() as connection:
        assert connection.execute(
            "SELECT 1 FROM user_emotion_baselines WHERE user_id = ?",
            (user_id,),
        ).fetchone() is None


def test_session_delta_is_in_response_clinical_report_and_saved_report(
    baseline_client, monkeypatch
):
    client, user_id = baseline_client
    baseline_probabilities = {
        "angry": 0.025,
        "disgust": 0.025,
        "fear": 0.025,
        "happy": 0.10,
        "neutral": 0.70,
        "sad": 0.10,
        "surprise": 0.025,
    }
    current_probabilities = {
        "angry": 0.03,
        "disgust": 0.03,
        "fear": 0.03,
        "happy": 0.05,
        "neutral": 0.10,
        "sad": 0.73,
        "surprise": 0.03,
    }
    enrollment_result = _vision_result("neutral", baseline_probabilities)
    monkeypatch.setattr(
        A.inference,
        "get_vision",
        lambda: _vision(lambda path: (enrollment_result, [])),
    )
    enrolled = _upload(client, "/api/v1/baseline/enroll", user_id=user_id)
    assert enrolled.status_code == 201

    current_result = _vision_result("sad", current_probabilities)
    monkeypatch.setattr(
        A.inference,
        "get_vision",
        lambda: _vision(lambda path: (current_result, [])),
    )
    session = _upload(client, "/api/v1/analyze", user_id=user_id)

    assert session.status_code == 200
    session_result = session.get_json()["result"]
    comparison = session_result["baseline_comparison"]
    assert comparison["baseline_label"] == "neutral"
    assert comparison["current_label"] == "sad"
    assert comparison["baseline_probabilities"] == baseline_probabilities
    assert comparison["current_probabilities"] == current_probabilities
    assert comparison["probability_deltas"]["sad"] == pytest.approx(0.63)
    assert comparison["probability_deltas"]["neutral"] == pytest.approx(-0.60)
    assert comparison["not_a_diagnosis"] is True
    assert "initial neutral baseline" in comparison["summary"]
    assert (
        session_result["clinical_report"]["baseline_comparison"]
        == comparison
    )
    assert (
        session_result["per_modality"]["vision"]["baseline_comparison"]
        == comparison
    )

    saved = client.post(
        "/api/portal/reports",
        json={"user_id": user_id, "report_json": session_result},
    )
    assert saved.status_code == 201
    report_id = saved.get_json()["report_id"]
    reports = client.get(
        f"/api/portal/reports?user_id={user_id}&requester_id={user_id}"
    ).get_json()["reports"]
    persisted_report = next(
        report["report_json"] for report in reports if report["report_id"] == report_id
    )
    assert persisted_report["clinical_report"]["baseline_comparison"] == comparison

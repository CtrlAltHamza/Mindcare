import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "backend")

import app as A
import workspace_routes as W
from modules import portal_db


@pytest.fixture
def mood_client(tmp_path, monkeypatch):
    monkeypatch.setattr(portal_db, "DB_PATH", tmp_path / "portal.db")
    portal_db.initialize_db()
    monkeypatch.setattr(A.inference, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(A.inference, "_registry", None)
    monkeypatch.setattr(A, "REGISTRY", A.inference.get_registry())
    monkeypatch.setattr(A, "RETENTION", "off")
    with portal_db.get_connection() as connection:
        student = connection.execute(
            "SELECT id FROM users WHERE role = 'student' ORDER BY id LIMIT 1"
        ).fetchone()
        counsellors = connection.execute(
            "SELECT id, email FROM users WHERE role = 'counsellor' ORDER BY id"
        ).fetchall()
    return A.app.test_client(), student["id"], counsellors


def _visual_result(label, probabilities, *, reliability=0.85, acceptable=True, masked=0.0):
    quality = {
        "is_acceptable": acceptable,
        "blurred": not acceptable,
        "interpolated": False,
        "brightness": 0.5,
    }
    return {
        "face_detected": True,
        "num_faces": 1,
        "emotion": label,
        "dominant_emotion": label,
        "confidence": max(probabilities.values()),
        "probabilities": probabilities,
        "quality": quality,
        "visual_reliability": reliability,
        "clinical_indicators": {"masked_affect": masked},
        "faces": [{
            "bbox": [20, 20, 180, 180],
            "detector_confidence": 0.95,
            "quality": quality,
        }],
    }


def _post_image(client, path, student_id, filename, data=b"photo", headers=None):
    return client.post(
        path,
        data={
            "student_id": str(student_id),
            "image": (io.BytesIO(data), filename),
        },
        headers=headers or {},
        content_type="multipart/form-data",
    )


def test_student_neutral_enrollment_and_mood_checkin_persist_baseline_delta(
    mood_client, monkeypatch
):
    client, student_id, _ = mood_client
    neutral = {
        "neutral": 0.82,
        "happy": 0.06,
        "sad": 0.04,
        "anger": 0.02,
        "fear": 0.03,
        "surprise": 0.03,
    }
    sad = {
        "neutral": 0.10,
        "happy": 0.04,
        "sad": 0.72,
        "anger": 0.04,
        "fear": 0.07,
        "surprise": 0.03,
    }

    def fake_predict(path):
        image = Path(path).read_bytes()
        if image == b"neutral-photo":
            return _visual_result("neutral", neutral)
        return _visual_result("sad", sad, masked=0.75)

    monkeypatch.setattr(
        "modules.image_emotion.predictor.predict",
        fake_predict,
    )

    enrolled = _post_image(
        client,
        "/api/v1/baseline/enroll",
        student_id,
        "neutral.jpg",
        b"neutral-photo",
    )
    assert enrolled.status_code == 201
    assert enrolled.get_json()["baseline"]["label"] == "neutral"

    checkin = _post_image(
        client,
        "/api/v1/portal/mood-checkin",
        student_id,
        "session.jpg",
        b"session-photo",
        headers={"X-MindCare-Consent": "1"},
    )
    assert checkin.status_code == 201
    output = checkin.get_json()
    comparison = output["baseline_comparison"]
    assert comparison["current_label"] == "sad"
    assert comparison["probability_deltas"]["sad"] == pytest.approx(0.68)
    assert comparison["probability_deltas"]["neutral"] == pytest.approx(-0.72)
    assert output["masked_affect_flag"] is True
    assert output["is_diagnosis"] is False

    history = portal_db.get_mood_history(student_id)
    assert len(history) == 1
    assert history[0]["source"] == "login_checkin"
    assert history[0]["baseline_delta"] == comparison
    assert history[0]["masked_affect_flag"] is True
    assert history[0]["visual_reliability"] == pytest.approx(0.85)
    assert A.REGISTRY.list() == []


def test_mood_checkin_requires_consent_and_verified_face_quality(mood_client, monkeypatch):
    client, student_id, _ = mood_client
    probabilities = {"neutral": 0.7, "sad": 0.3}
    monkeypatch.setattr(
        "modules.image_emotion.predictor.predict",
        lambda path: _visual_result("neutral", probabilities, acceptable=False),
    )

    no_consent = _post_image(
        client, "/api/v1/portal/mood-checkin", student_id, "photo.jpg"
    )
    assert no_consent.status_code == 400
    poor_quality = _post_image(
        client,
        "/api/v1/portal/mood-checkin",
        student_id,
        "photo.jpg",
        headers={"X-MindCare-Consent": "1"},
    )
    assert poor_quality.status_code == 422
    assert "quality" in poor_quality.get_json()["error"].lower()
    assert portal_db.get_mood_history(student_id) == []


def test_counsellor_mood_history_requires_hmac_and_active_assignment(mood_client):
    client, student_id, counsellors = mood_client
    counsellor_id = counsellors[0]["id"]
    other_counsellor_id = counsellors[1]["id"]
    portal_db.record_mood_history(
        student_id,
        "session",
        "sad",
        {"neutral": 0.2, "sad": 0.8},
        {"summary": "Neutral probability decreased."},
        0.9,
        False,
    )
    with portal_db.get_connection() as connection:
        connection.execute(
            "INSERT INTO assignments (student_id, counsellor_id, status) VALUES (?, ?, 'active')",
            (student_id, counsellor_id),
        )

    endpoint = f"/api/v1/portal/students/{student_id}/mood-history"
    assert client.get(endpoint).status_code == 401
    allowed_token = W._sign_token({
        "sub": str(counsellor_id),
        "email": counsellors[0]["email"],
        "role": "counsellor",
    })
    allowed = client.get(endpoint, headers={"Authorization": f"Bearer {allowed_token}"})
    assert allowed.status_code == 200
    data = allowed.get_json()
    assert data["mood_history"][0]["source"] == "session"
    assert data["baseline_shift_summary"] == "Neutral probability decreased."
    assert data["not_a_diagnosis"] is True

    denied_token = W._sign_token({
        "sub": str(other_counsellor_id),
        "email": counsellors[1]["email"],
        "role": "counsellor",
    })
    denied = client.get(endpoint, headers={"Authorization": f"Bearer {denied_token}"})
    assert denied.status_code == 403


def test_student_session_image_records_delta_in_report_and_mood_history(
    mood_client, monkeypatch
):
    client, student_id, _ = mood_client
    baseline = {
        "neutral": 0.75,
        "happy": 0.08,
        "sad": 0.08,
        "anger": 0.02,
        "fear": 0.04,
        "surprise": 0.03,
    }
    current = {
        "neutral": 0.12,
        "happy": 0.04,
        "sad": 0.68,
        "anger": 0.04,
        "fear": 0.08,
        "surprise": 0.04,
    }
    portal_db.save_student_neutral_baseline(student_id, baseline)
    result = _visual_result("sad", current)

    class FakeVision:
        def analyze_image(self, path):
            return result, []

    monkeypatch.setattr(A.inference, "get_vision", lambda: FakeVision())
    response = client.post(
        "/api/v1/analyze",
        data={
            "student_id": str(student_id),
            "image": (io.BytesIO(b"session"), "session.jpg"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    report = response.get_json()["result"]
    comparison = report["baseline_comparison"]
    assert comparison["probability_deltas"]["sad"] == pytest.approx(0.60)
    assert report["clinical_report"]["baseline_comparison"] == comparison
    history = portal_db.get_mood_history(student_id)
    assert len(history) == 1
    assert history[0]["source"] == "session"
    assert history[0]["baseline_delta"] == comparison

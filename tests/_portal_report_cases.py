import sys

import pytest

sys.path.insert(0, "backend")

import app as A
import workspace_routes as _wr
from modules import portal_db


@pytest.fixture
def portal_client(tmp_path, monkeypatch):
    monkeypatch.setattr(portal_db, "DB_PATH", tmp_path / "portal.db")
    portal_db.initialize_db()
    return A.app.test_client()


def _student_id(connection):
    return connection.execute(
        "SELECT id FROM users WHERE role = 'student' ORDER BY id LIMIT 1"
    ).fetchone()["id"]


def test_student_full_report_history_includes_structured_report(portal_client):
    """Bug 1: the student history/report endpoint returns the full report payload."""
    client = portal_client
    with portal_db.get_connection() as connection:
        student_id = _student_id(connection)

    full_report = {
        "risk_level": 6,
        "observation_report": "Observed flat affect and slowed speech across the session.",
        "printable_report": "PRINTABLE: elevated behavioral indicators, risk 6/8.",
        "fusion": {
            "fused_state": "anxious",
            "distribution": {"anxious": 0.62, "neutral": 0.21, "sad": 0.17},
        },
        "clinical_report": {
            "clinical_indicators": {"severity_score": 0.7},
            "prosody": {"pitch_mean": 182.5, "energy": 0.44},
            "action_units": {"AU12": 0.8, "AU04": 0.3},
            "text_summary": "Student reports exam stress and poor sleep.",
            "stepped_care": {"tier": "HIGH_CLINICAL_REFERRAL"},
            "clinician_summary_text": "Elevated behavioral indicators.",
        },
    }
    saved = client.post(
        "/api/portal/reports",
        json={"student_id": student_id, "report_json": full_report},
    )
    assert saved.status_code == 201

    reports = client.get(
        f"/api/portal/reports?student_id={student_id}"
    ).get_json()["reports"]
    assert len(reports) == 1
    report_json = reports[0]["report_json"]
    assert report_json["observation_report"] == full_report["observation_report"]
    assert report_json["printable_report"] == full_report["printable_report"]
    assert report_json["fusion"]["distribution"]["anxious"] == 0.62
    assert report_json["clinical_report"]["prosody"]["pitch_mean"] == 182.5
    assert report_json["clinical_report"]["action_units"]["AU12"] == 0.8
    assert report_json["clinical_report"]["text_summary"].startswith("Student reports")
    assert reports[0]["risk_level"] == 6


def test_clinical_report_forwards_full_payload_to_base_counsellor(portal_client):
    """Bug 2: full report is attached to the base counsellor's referral record."""
    client = portal_client
    with portal_db.get_connection() as connection:
        student_id = _student_id(connection)
        base_id = connection.execute(
            "SELECT id FROM users WHERE LOWER(email) = 'counsellor@mindcare.edu.pk' "
            "AND role = 'counsellor'"
        ).fetchone()["id"]
        portal_base = connection.execute(
            "SELECT id FROM portal_users WHERE LOWER(email) = 'counsellor@mindcare.edu.pk'"
        ).fetchone()
    assert portal_base is not None

    full_report = {
        "risk_level": 6,
        "observation_report": "Crisis-adjacent distress observed.",
        "printable_report": "PRINTABLE: risk 6/8, refer to base counsellor.",
        "clinical_report": {"clinician_summary_text": "Needs warm referral."},
    }
    saved = client.post(
        "/api/portal/reports",
        json={"student_id": student_id, "report_json": full_report},
    )
    assert saved.status_code == 201

    bootstrap = client.get(f"/api/portal/bootstrap?user_id={base_id}").get_json()
    forwarded = [
        n for n in bootstrap["notifications"] if n.get("report_json")
    ]
    assert forwarded, "base counsellor must receive a notification carrying the report"
    payload = forwarded[0]["report_json"]
    if isinstance(payload, str):
        import json as _json

        payload = _json.loads(payload)
    assert payload["observation_report"] == full_report["observation_report"]
    assert payload["risk_level"] == 6


def test_counsellor_bootstrap_returns_caseload_shape(portal_client):
    """Bug 3: the counsellor bootstrap returns a `caseload` array (not a blank page)."""
    client = portal_client
    token = _wr._sign_token({"sub": "counsellor-ayesha", "role": "counsellor"})
    response = client.get(
        "/api/v1/portal/bootstrap",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    body = response.get_json()
    assert "caseload" in body
    assert isinstance(body["caseload"], list)
    assert "counsellor" in body


def test_patient_chat_returns_grounded_reply(portal_client):
    """Bug 4: the patient support chat endpoint returns a rendered reply."""
    client = portal_client
    token = _wr._sign_token({"sub": "student-zainab", "role": "patient"})
    response = client.post(
        "/api/chat",
        json={"patientId": "student-zainab", "message": "I feel stressed about exams."},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    body = response.get_json()
    assert isinstance(body.get("messages"), list)
    assert any(m["sender"] == "assistant" and m["message"] for m in body["messages"])


def test_patient_chat_provisions_only_the_signed_in_student_profile(portal_client):
    client = portal_client
    student_id = "new-student-token-subject"
    token = _wr._sign_token({"sub": student_id, "role": "patient", "name": "New Student"})
    response = client.post(
        "/api/chat",
        json={"patientId": student_id, "message": "I would like a grounding exercise."},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    with portal_db.get_connection() as connection:
        profile = connection.execute(
            "SELECT id, role FROM workspace_users WHERE id = ?",
            (student_id,),
        ).fetchone()
    assert profile["id"] == student_id
    assert profile["role"] == "patient"
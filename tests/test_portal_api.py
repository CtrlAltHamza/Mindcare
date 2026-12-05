import sys

import pytest

sys.path.insert(0, "backend")

import app as A
from modules import portal_db


@pytest.fixture
def portal_client(tmp_path, monkeypatch):
    monkeypatch.setattr(portal_db, "DB_PATH", tmp_path / "portal.db")
    portal_db.initialize_db()
    return A.app.test_client()


def test_portal_connection_report_and_meeting_flow(portal_client):
    client = portal_client
    users_response = client.get("/api/portal/users")
    assert users_response.status_code == 200
    assert client.get("/api/v1/portal/users").status_code == 200
    users = users_response.get_json()["users"]
    user = next(item for item in users if item["role"] == "user")
    counselors = client.get(
        f"/api/portal/counselors?user_id={user['id']}"
    ).get_json()["counselors"]
    assert {item["city"] for item in counselors} == {"Islamabad", "Lahore"}
    counselor = counselors[0]

    report_response = client.post(
        "/api/portal/reports",
        json={
            "user_id": user["id"],
            "result": {
                "fusion": {"clinical_triage_level": "ROUTINE_MONITORING"},
                "clinical_report": {
                    "clinician_summary_text": "Reported stress indicators are mild."
                },
            },
        },
    )
    assert report_response.status_code == 201
    report_id = report_response.get_json()["report_id"]
    assert isinstance(report_id, str)
    assert report_response.get_json()["id"] > 0
    assert client.get(
        f"/api/portal/reports?counselor_id={counselor['id']}"
    ).get_json()["reports"] == []

    request_response = client.post(
        "/api/portal/connect",
        json={"user_id": user["id"], "counselor_id": counselor["id"]},
    )
    assert request_response.get_json()["connection"]["status"] == "pending"
    assert client.post(
        "/api/portal/connect",
        json={
            "user_id": user["id"],
            "counselor_id": counselor["id"],
            "action": "approve",
        },
    ).get_json()["connection"]["status"] == "active"
    assert client.get(
        f"/api/v1/portal/connections?counselor_id={counselor['id']}"
    ).get_json()["connections"][0]["user_id"] == user["id"]

    counselor_reports = client.get(
        f"/api/portal/reports?counselor_id={counselor['id']}"
    ).get_json()["reports"]
    assert counselor_reports[0]["report_id"] == report_id
    assert counselor_reports[0]["triage_level"] == "ROUTINE_MONITORING"

    meeting_body = {
        "user_id": user["id"],
        "counselor_id": counselor["id"],
        "scheduled_for": "2026-12-01T10:00:00Z",
        "duration_min": 30,
        "mode": "video",
        "topic": "Stress management",
    }
    meeting_response = client.post("/api/portal/meetings", json=meeting_body)
    assert meeting_response.status_code == 201
    meeting_id = meeting_response.get_json()["meeting_id"]
    updated = client.patch(
        f"/api/portal/meetings/{meeting_id}",
        json={"status": "confirmed", "counselor_notes": "Discussed coping tools."},
    ).get_json()["meeting"]
    assert updated["status"] == "confirmed"
    assert updated["counselor_notes"] == "Discussed coping tools."
    rescheduled = client.patch(
        f"/api/portal/meetings/{meeting_id}",
        json={"scheduled_for": "2026-12-02T10:00:00Z"},
    ).get_json()["meeting"]
    assert rescheduled["scheduled_for"] == "2026-12-02T10:00:00Z"


def test_portal_requires_active_connection_for_meetings_and_counselor_reports(
    portal_client,
):
    client = portal_client
    assert client.get("/api/portal/meetings?user_id=").status_code == 400
    users = client.get("/api/portal/users").get_json()["users"]
    user = next(item for item in users if item["role"] == "user")
    counselor = next(item for item in users if item["role"] == "counselor")
    assert client.get(
        f"/api/portal/reports?user_id={user['id']}&counselor_id={counselor['id']}"
    ).status_code == 403
    response = client.post(
        "/api/portal/meetings",
        json={
            "user_id": user["id"],
            "counselor_id": counselor["id"],
            "scheduled_for": "2026-12-01T10:00:00Z",
            "mode": "video",
        },
    )
    assert response.status_code == 403


def test_new_portal_report_assignment_and_bootstrap_flow(portal_client):
    client = portal_client
    with portal_db.get_connection() as connection:
        users = connection.execute(
            "SELECT id, role FROM users ORDER BY id"
        ).fetchall()
    admins = [row for row in users if row["role"] == "admin"]
    counselors = [row for row in users if row["role"] == "counsellor"]
    students = [row for row in users if row["role"] == "student"]
    assert (len(admins), len(students)) == (1, 2)
    assert len(counselors) >= 2
    with portal_db.get_connection() as connection:
        base = connection.execute(
            "SELECT id FROM users WHERE LOWER(email) = 'counsellor@mindcare.edu.pk' "
            "AND role = 'counsellor'"
        ).fetchone()
    assert base is not None

    assigned = client.post(
        "/api/portal/assign",
        json={
            "admin_id": admins[0]["id"],
            "student_id": students[0]["id"],
            "counsellor_id": counselors[0]["id"],
        },
    )
    assert assigned.status_code == 201

    saved = client.post(
        "/api/portal/reports",
        json={
            "student_id": students[0]["id"],
            "report_json": {
                "result": {
                    "clinical_report": {
                        "clinical_indicators": {"severity_score": 0.7},
                        "stepped_care": {"tier": "HIGH_CLINICAL_REFERRAL"},
                        "clinician_summary_text": "Elevated behavioral indicators.",
                    },
                    "fusion": {},
                },
            },
        },
    )
    assert saved.status_code == 201
    assert saved.get_json()["risk_level"] == 6
    trajectory_response = client.get(
        f"/api/portal/trajectory/{students[0]['id']}"
    )
    trajectory = trajectory_response.get_json()
    assert trajectory_response.status_code == 200
    assert len(trajectory["history"]) == 7
    assert trajectory["trajectory_forecast"]["trend_direction"] == "DETERIORATING"
    reports = client.get(
        f"/api/portal/reports?student_id={students[0]['id']}"
    ).get_json()["reports"]
    assert len(reports) == 1
    assert reports[0]["risk_level"] == 6

    bootstrap = client.get(
        f"/api/portal/bootstrap?user_id={admins[0]['id']}"
    ).get_json()
    assert bootstrap["cohort_risk_counts"]["students_at_or_above_level_5"] == 1
    counsellor_bootstrap = client.get(
        f"/api/portal/bootstrap?user_id={counselors[0]['id']}"
    ).get_json()
    assert any(
        notification["recipient_id"] == counselors[0]["id"]
        and notification["severity"] == "high"
        for notification in counsellor_bootstrap["notifications"]
    )
    student_bootstrap = client.get(
        f"/api/portal/bootstrap?user_id={students[0]['id']}"
    ).get_json()
    assert student_bootstrap["trajectory_forecast"]["trend_direction"] == "DETERIORATING"


def test_report_ids_are_unique_and_student_scoped_retrieval_is_rbac_checked(
    portal_client,
):
    client = portal_client
    users = client.get("/api/portal/users").get_json()["users"]
    student = next(item for item in users if item["role"] == "user")
    counselor = next(item for item in users if item["role"] == "counselor")

    first = client.post(
        "/api/portal/reports",
        json={
            "user_id": student["id"],
            "report_json": {"fusion": {"clinical_triage_level": "LOW_ROUTINE"}},
        },
    )
    second = client.post(
        "/api/portal/reports",
        json={
            "user_id": student["id"],
            "report_json": {"fusion": {"clinical_triage_level": "LOW_ROUTINE"}},
        },
    )
    assert first.status_code == second.status_code == 201
    first_id = first.get_json()["report_id"]
    second_id = second.get_json()["report_id"]
    assert first_id != second_id

    own_reports = client.get(
        f"/api/portal/reports?user_id={student['id']}"
        f"&requester_id={student['id']}"
    )
    assert own_reports.status_code == 200
    assert len(own_reports.get_json()["reports"]) == 2

    selected_report = client.get(
        f"/api/portal/reports?user_id={student['id']}"
        f"&requester_id={student['id']}&report_id={first_id}"
    )
    assert selected_report.status_code == 200
    assert [r["report_id"] for r in selected_report.get_json()["reports"]] == [first_id]

    denied = client.get(
        f"/api/portal/reports?user_id={student['id']}"
        f"&requester_id={counselor['id']}&report_id={first_id}"
    )
    assert denied.status_code == 403


def test_clinical_report_detail_lookup_is_report_id_and_student_scoped(portal_client):
    with portal_db.get_connection() as connection:
        student_id = connection.execute(
            "SELECT id FROM users WHERE role = 'student' ORDER BY id LIMIT 1"
        ).fetchone()["id"]
        counsellor_ids = [
            row["id"]
            for row in connection.execute(
                "SELECT id FROM users WHERE role = 'counsellor' ORDER BY id"
            ).fetchall()
        ]
        connection.execute(
            "INSERT INTO assignments (student_id, counsellor_id, status) VALUES (?, ?, 'active')",
            (student_id, counsellor_ids[0]),
        )

    saved = portal_client.post(
        "/api/portal/reports",
        json={
            "student_id": student_id,
            "report": {"risk_level": 3, "summary_text": "Routine behavioral indicators."},
        },
    )
    assert saved.status_code == 201
    report_id = saved.get_json()["report_id"]
    response = portal_client.get(
        f"/api/portal/reports?student_id={student_id}"
        f"&requester_id={student_id}&report_id={report_id}"
    )

    assert response.status_code == 200
    assert [r["report_id"] for r in response.get_json()["reports"]] == [report_id]

    counsellor_response = portal_client.get(
        f"/api/portal/reports?student_id={student_id}"
        f"&requester_id={counsellor_ids[0]}&report_id={report_id}"
    )
    assert counsellor_response.status_code == 200
    assert [r["report_id"] for r in counsellor_response.get_json()["reports"]] == [report_id]

    unassigned_response = portal_client.get(
        f"/api/portal/reports?student_id={student_id}"
        f"&requester_id={counsellor_ids[1]}&report_id={report_id}"
    )
    assert unassigned_response.status_code == 403


def test_assessment_records_telemetry_for_known_student(portal_client):
    with portal_db.get_connection() as connection:
        student_id = connection.execute(
            "SELECT id FROM users WHERE role = 'student' ORDER BY id LIMIT 1"
        ).fetchone()["id"]
        before = connection.execute(
            "SELECT COUNT(*) FROM patient_telemetry WHERE student_id = ?",
            (student_id,),
        ).fetchone()[0]

    response = portal_client.post(
        "/api/assessment",
        json={
            "type": "PHQ9",
            "responses": [2] * 9,
            "student_id": student_id,
        },
    )
    assert response.status_code == 200
    with portal_db.get_connection() as connection:
        after = connection.execute(
            """
            SELECT COUNT(*) FROM patient_telemetry
            WHERE student_id = ? AND source = 'assessment'
            """,
            (student_id,),
        ).fetchone()[0]
    assert after == 1
    assert before == 6


def test_portal_appointments_interventions_crisis_lock_and_pss(portal_client):
    client = portal_client
    with portal_db.get_connection() as connection:
        student = connection.execute(
            "SELECT id FROM users WHERE role = 'student' ORDER BY id LIMIT 1"
        ).fetchone()["id"]
        counsellor = connection.execute(
            "SELECT id FROM users WHERE role = 'counsellor' ORDER BY id LIMIT 1"
        ).fetchone()["id"]
    assert client.post(
        "/api/portal/assign",
        json={"student_id": student, "counsellor_id": counsellor},
    ).status_code == 201

    booked = client.post(
        "/api/portal/appointments",
        json={
            "student_id": student,
            "counsellor_id": counsellor,
            "scheduled_for": "2026-12-01T10:00:00Z",
            "mode": "video",
            "topic": "Wellbeing check-in",
        },
    )
    assert booked.status_code == 201
    appointment_id = booked.get_json()["appointment_id"]
    updated = client.patch(
        f"/api/portal/appointments/{appointment_id}",
        json={"status": "confirmed", "counselor_notes": "Discussed supports."},
    )
    assert updated.get_json()["appointment"]["status"] == "confirmed"

    created = client.post(
        "/api/portal/interventions",
        json={
            "student_id": student,
            "counsellor_id": counsellor,
            "title": "Weekly check-in",
            "goal_text": "Schedule one supportive conversation.",
            "due_date": "2026-12-08",
        },
    )
    assert created.status_code == 201
    intervention_id = created.get_json()["intervention_id"]
    progress = client.patch(
        f"/api/portal/interventions/{intervention_id}",
        json={"milestone_status": "in_progress"},
    )
    assert progress.get_json()["intervention"]["milestone_status"] == "in_progress"

    assert client.post(
        "/api/portal/peer-posts",
        json={"student_id": student, "content": "I feel stressed about exams."},
    ).status_code == 201
    crisis = client.post(
        "/api/portal/peer-posts",
        json={"student_id": student, "content": "I want to die."},
    )
    assert crisis.status_code == 423
    assert crisis.get_json()["blocked"] is True
    with portal_db.get_connection() as connection:
        locked = connection.execute(
            "SELECT crisis_locked FROM users WHERE id = ?", (student,)
        ).fetchone()["crisis_locked"]
        posts = connection.execute(
            "SELECT COUNT(*) FROM peer_posts WHERE student_id = ?", (student,)
        ).fetchone()[0]
        critical_notifications = connection.execute(
            "SELECT COUNT(*) FROM notifications WHERE severity = 'critical'"
        ).fetchone()[0]
    assert locked == 1
    assert posts == 1
    assert critical_notifications >= 2

    pss = client.post(
        "/api/assessment",
        json={"type": "PSS", "responses": [4, 4, 4, 0, 0, 4, 0, 0, 4, 4]},
    )
    assert pss.status_code == 200
    assert pss.get_json()["max_score"] == 40
    assert pss.get_json()["total_score"] == 40
    assert pss.get_json()["raw_total_score"] == 24
    assert client.post(
        "/api/assessment",
        json={"type": "PSS", "responses": [5] * 10},
    ).status_code == 400


def test_student_portal_v1_methods_load_and_update_student_data(portal_client):
    client = portal_client
    with portal_db.get_connection() as connection:
        student = connection.execute(
            "SELECT id FROM users WHERE role = 'student' ORDER BY id LIMIT 1"
        ).fetchone()["id"]
        counsellor = connection.execute(
            "SELECT id FROM users WHERE role = 'counsellor' ORDER BY id LIMIT 1"
        ).fetchone()["id"]

    assert client.post(
        "/api/v1/portal/assign",
        json={"student_id": student, "counsellor_id": counsellor},
    ).status_code == 201
    assert client.post(
        "/api/v1/portal/reports",
        json={
            "student_id": student,
            "report_json": {
                "risk_level": 4,
                "clinical_report": {
                    "clinician_summary_text": "Reported stress indicators are mild."
                },
            },
        },
    ).status_code == 201
    assert client.post(
        "/api/v1/portal/appointments",
        json={
            "student_id": student,
            "counsellor_id": counsellor,
            "scheduled_for": "2026-12-01T10:00:00Z",
            "mode": "online",
            "topic": "Wellbeing check-in",
        },
    ).status_code == 201
    intervention = client.post(
        "/api/v1/portal/interventions",
        json={
            "student_id": student,
            "counsellor_id": counsellor,
            "title": "Weekly check-in",
            "goal_text": "Schedule one supportive conversation.",
        },
    )
    assert intervention.status_code == 201
    intervention_id = intervention.get_json()["intervention_id"]
    assert client.post(
        "/api/v1/portal/peer-posts",
        json={"student_id": student, "content": "Taking a short study break."},
    ).status_code == 201

    bootstrap = client.get(
        f"/api/v1/portal/bootstrap?user_id={student}"
    )
    reports = client.get(
        f"/api/v1/portal/reports?student_id={student}"
    )
    interventions = client.get(
        f"/api/v1/portal/interventions?student_id={student}"
    )
    appointments = client.get(
        f"/api/v1/portal/appointments?student_id={student}"
    )
    posts = client.get("/api/v1/portal/peer-posts")

    for response in (bootstrap, reports, interventions, appointments, posts):
        assert response.status_code == 200
    assert any(
        assignment["student_id"] == student
        for assignment in bootstrap.get_json()["assignments"]
    )
    assert reports.get_json()["reports"][0]["risk_level"] == 4
    assert interventions.get_json()["interventions"][0]["id"] == intervention_id
    assert appointments.get_json()["appointments"][0]["student_id"] == student
    assert posts.get_json()["posts"][0]["student_id"] == student

    updated = client.patch(
        f"/api/v1/portal/interventions/{intervention_id}",
        json={"milestone_status": "completed"},
    )
    assert updated.status_code == 200
    assert updated.get_json()["intervention"]["milestone_status"] == "completed"

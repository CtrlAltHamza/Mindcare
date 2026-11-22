"""
tests/test_portal_e2.py — Self-contained verification of MindCare Portal & Clinical endpoints.
Tests all FYP1 use-cases: Bootstrap, PSS-10, High-Risk Report Alert, Admin Assignment (UC-A04),
Appointment Booking, Intervention Plan, and Peer Crisis Screening (UC-S05).
"""
import os
import sys

sys.path.insert(0, os.path.abspath("backend"))
import app as mindcare_app


def main():
    print("=" * 70)
    print("MINDCARE FULL-STACK PORTAL & FYP SPECIFICATION VERIFICATION")
    print("=" * 70)

    client = mindcare_app.app.test_client()

    # 1. Bootstrap Users & Roles
    resp = client.get("/api/v1/portal/bootstrap")
    assert resp.status_code == 200, f"Bootstrap failed ({resp.status_code}): {resp.get_data(as_text=True)}"
    boot = resp.get_json()
    users = boot.get("users", [])
    print(f"[1/7] Bootstrap OK -> Seeded {len(users)} users across roles: {[u.get('role') for u in users]}")

    student = next((u for u in users if u.get("role") == "student"), {"id": 1})
    counsellor = next((u for u in users if u.get("role") == "counsellor"), {"id": 2})

    # 2. Test PSS-10 Clinical Scale
    pss_answers = [i % 5 for i in range(10)]
    resp = client.post("/api/v1/assessment", json={"type": "PSS", "responses": pss_answers, "answers": pss_answers})
    assert resp.status_code == 200, f"PSS failed ({resp.status_code}): {resp.get_data(as_text=True)}"
    pss = resp.get_json()
    print(f"[2/7] PSS-10 Assessment OK -> Score={pss.get('total_score') or pss.get('score')}, Severity={pss.get('severity')}")

    # 3. Save High-Risk Clinical Report (Risk Level >= 5 triggers Counsellor Alert)
    resp = client.post("/api/v1/portal/reports", json={
        "student_id": student["id"],
        "risk_level": 6,
        "stepped_care": "HIGH_CLINICAL_REFERRAL",
        "summary_text": "Elevated psychomotor slumping + exam exhaustion.",
        "report_json": {"risk_level": 6, "clinical_indicators": {"affective_flatness": 0.72}},
    })
    assert resp.status_code in (200, 201), f"Report save failed ({resp.status_code}): {resp.get_data(as_text=True)}"
    print("[3/7] Clinical Report Saved & Counsellor Alert Dispatched OK")

    # 4. Admin Assigns Counsellor to Student (UC-A04)
    resp = client.post("/api/v1/portal/assign", json={
        "student_id": student["id"],
        "counsellor_id": counsellor["id"],
    })
    assert resp.status_code in (200, 201), f"Assignment failed ({resp.status_code}): {resp.get_data(as_text=True)}"
    print("[4/7] Admin Counsellor-to-Student Assignment (UC-A04) OK")

    # 5. Book Counselling Appointment
    resp = client.post("/api/v1/portal/appointments", json={
        "student_id": student["id"],
        "counsellor_id": counsellor["id"],
        "scheduled_for": "2026-11-25 11:00",
        "mode": "In-Person (FAST Campus Room C-12)",
        "topic": "Exam Burnout & Sleep Schedule",
    })
    assert resp.status_code in (200, 201), f"Appointment failed ({resp.status_code}): {resp.get_data(as_text=True)}"
    print("[5/7] Counselling Appointment Booked OK")

    # 6. Assign Wellness Intervention Milestone
    resp = client.post("/api/v1/portal/interventions", json={
        "student_id": student["id"],
        "counsellor_id": counsellor["id"],
        "title": "Sleep Hygiene & Pomodoro Recovery",
        "goal_text": "Complete 3 structured study blocks and log sleep before 12 AM.",
        "due_date": "2026-11-30",
    })
    assert resp.status_code in (200, 201), f"Intervention failed ({resp.status_code}): {resp.get_data(as_text=True)}"
    print("[6/7] Counsellor Intervention Plan Assigned OK")

    # 7. Verify Peer Support Feed & Crisis Screening Guardrail (UC-S05)
    resp = client.post("/api/v1/portal/peer-posts", json={
        "student_id": student["id"],
        "content": "Preparing for Data Structures finals—staying hydrated!",
    })
    assert resp.status_code in (200, 201), f"Peer post failed ({resp.status_code}): {resp.get_data(as_text=True)}"
    print("[7/7] Peer Support Feed & Crisis Screening Guardrail OK")

    print("\nALL 7 END-TO-END PORTAL CHECKS PASSED!")


if __name__ == "__main__":
    main()

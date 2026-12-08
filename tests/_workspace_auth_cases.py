"""Auth / token / role-separation tests for backend/workspace_routes.py.

Independent of the ML stack and of the portal database: tokens are exercised directly, scope checks use an
in-memory SQLite, and the before_request guard runs under a minimal Flask app.
"""
import json
import sqlite3
import sys
from pathlib import Path

import pytest
from flask import Flask, jsonify

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import workspace_routes as wr  # noqa: E402


def _b64url_decode_payload(token: str) -> dict:
    import base64

    encoded = token.split(".", 1)[0]
    return json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode("utf-8"))


# ══════════════════════════════════════════════════════════════════════════════
# Token claims
# ══════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("role", ["patient", "counsellor"])
def test_issued_tokens_are_unverified_by_default_with_consistent_identity_claims(role):
    token = wr._sign_token({"sub": "user-7", "role": role, "email": "a@b.test", "name": "A"})
    claims = wr._verify_token(token)
    assert claims is not None
    assert claims["sub"] == claims["user_id"] == "user-7"
    assert claims["role"] == role
    assert claims["verified"] is False
    assert claims["verification_status"] == "unverified"
    assert claims["exp"] > claims["iat"]


def test_user_id_is_derived_from_sub_and_vice_versa():
    assert wr._verify_token(wr._sign_token({"user_id": "42", "role": "patient"}))["sub"] == "42"
    assert wr._verify_token(wr._sign_token({"sub": "42", "role": "patient"}))["user_id"] == "42"


def test_a_caller_cannot_self_assert_verification():
    """verified must be literally True to count; truthy strings / status alone do not."""
    token = wr._sign_token({"sub": "u", "role": "patient", "verified": "yes", "verification_status": "unverified"})
    payload = _b64url_decode_payload(token)
    assert payload["verified"] is False


def test_tampered_signature_and_payload_are_rejected():
    token = wr._sign_token({"sub": "u1", "role": "patient"})
    encoded, signature = token.split(".", 1)
    flipped_sig = ("B" if signature[0] == "A" else "A") + signature[1:]
    assert wr._verify_token(f"{encoded}.{flipped_sig}") is None
    forged_payload = _b64url_decode_payload(token)
    forged_payload["role"] = "counsellor"
    import base64

    forged = base64.urlsafe_b64encode(json.dumps(forged_payload).encode()).decode().rstrip("=")
    assert wr._verify_token(f"{forged}.{signature}") is None               # signature no longer matches


@pytest.mark.parametrize("bad", ["", "garbage", "a.b", "...", "not-base64.not-base64", None])
def test_malformed_tokens_are_rejected_without_raising(bad):
    assert wr._verify_token(bad) is None


def test_expired_tokens_are_rejected(monkeypatch):
    monkeypatch.setattr(wr, "TOKEN_TTL_MS", -10_000)
    assert wr._verify_token(wr._sign_token({"sub": "u", "role": "patient"})) is None


def test_unknown_roles_and_missing_subjects_are_rejected():
    assert wr._verify_token(wr._sign_token({"sub": "u", "role": "admin"})) is None
    assert wr._verify_token(wr._sign_token({"role": "patient"})) is None


def test_unknown_verification_status_is_rejected():
    assert wr._verify_token(wr._sign_token({"sub": "u", "role": "patient", "verification_status": "maybe"})) is None


# ══════════════════════════════════════════════════════════════════════════════
# Verification hook
# ══════════════════════════════════════════════════════════════════════════════
def test_is_verified_user_requires_both_flag_and_status():
    assert wr.is_verified_user({"verified": True, "verification_status": "verified"}) is True
    assert wr.is_verified_user({"verified": True, "verification_status": "unverified"}) is False
    assert wr.is_verified_user({"verified": False, "verification_status": "verified"}) is False
    assert wr.is_verified_user({"verified": "true", "verification_status": "verified"}) is False
    assert wr.is_verified_user({}) is False and wr.is_verified_user(None) is False


@pytest.fixture
def hook_app():
    app = Flask(__name__)

    @app.route("/protected")
    @wr.require_verified_user
    def protected():
        return jsonify({"ok": True})

    return app


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_require_verified_user_rejects_anonymous_and_unverified_but_accepts_verified(hook_app):
    client = hook_app.test_client()
    assert client.get("/protected").status_code == 401
    unverified = wr._sign_token({"sub": "u", "role": "patient"})
    assert client.get("/protected", headers=_bearer(unverified)).status_code == 403
    verified = wr._sign_token({"sub": "u", "role": "patient", "verified": True, "verification_status": "verified"})
    assert client.get("/protected", headers=_bearer(verified)).status_code == 200


# ══════════════════════════════════════════════════════════════════════════════
# before_request guard (unauthenticated bootstrap / profile / workspace endpoints)
# ══════════════════════════════════════════════════════════════════════════════
@pytest.fixture
def guard_app():
    app = Flask(__name__)
    app.register_blueprint(wr.workspace_bp)
    return app


def _route_exists(app, method, path):
    """True if the app routes this exact method+path (a blueprint before_request only runs for matched routes)."""
    from werkzeug.exceptions import HTTPException

    try:
        app.url_map.bind("localhost").match(path, method=method)
        return True
    except HTTPException:
        return False


# Routes verified to exist in workspace_routes.py. The last two are the Express-parity bootstrap/profile routes and are
# exercised only if this blueprint defines them.
UNAUTH_CASES = [
    ("GET", "/api/counsellor/c1/caseload"),
    ("POST", "/api/v1/screenings"),
    ("POST", "/api/appointments"),
    ("POST", "/api/wellness-logs"),
    ("POST", "/api/v1/portal/review-note"),
    ("POST", "/api/v1/auth/student-invite"),
    ("GET", "/api/bootstrap"),
    ("GET", "/api/patient/student-zainab/workspace"),
]


@pytest.mark.parametrize("method,path", UNAUTH_CASES)
def test_unauthenticated_requests_are_rejected(guard_app, method, path):
    if not _route_exists(guard_app, method, path):
        pytest.skip(f"{method} {path} is not defined on this blueprint")
    response = guard_app.test_client().open(path, method=method, json={} if method == "POST" else None)
    assert response.status_code == 401
    assert response.get_json()["error"]


@pytest.mark.parametrize("header", ["Bearer garbage", "Bearer ", "Basic abc", "bearer lowercase"])
def test_invalid_authorization_headers_are_rejected(guard_app, header):
    response = guard_app.test_client().get("/api/counsellor/c1/caseload", headers={"Authorization": header})
    assert response.status_code == 401


def test_a_tampered_token_is_rejected_by_the_guard(guard_app):
    token = wr._sign_token({"sub": "c1", "role": "counsellor"})
    encoded, signature = token.split(".", 1)
    bad = f"{encoded}.{('B' if signature[0] == 'A' else 'A') + signature[1:]}"
    assert guard_app.test_client().get("/api/counsellor/c1/caseload", headers=_bearer(bad)).status_code == 401


def test_cross_role_and_cross_student_requests_are_rejected_before_any_database_access(guard_app):
    """Role / ownership checks run before the handlers open the database, so no DB is needed here."""
    client = guard_app.test_client()
    student = _bearer(wr._sign_token({"sub": "s1", "role": "patient"}))
    counsellor = _bearer(wr._sign_token({"sub": "c1", "role": "counsellor"}))

    # a student on counsellor-only routes
    assert client.get("/api/counsellor/c1/caseload", headers=student).status_code == 403
    assert client.post("/api/v1/portal/review-note", json={"screeningId": "x"}, headers=student).status_code == 403
    medication = {"patientId": "s1", "name": "example", "dosage": "1", "schedule": "daily"}
    assert client.post("/api/medications", json=medication).status_code == 401
    assert client.post("/api/medications", json=medication, headers=student).status_code == 403
    plan = {"patientId": "s1", "title": "example"}
    assert client.post("/api/therapy-plans", json=plan, headers=student).status_code == 403
    assert client.patch("/api/therapy-plans/plan-1/milestone", json={"milestoneId": "m1"}, headers=student).status_code == 403
    # a counsellor on a student-only route
    booking = {"patientId": "s1", "counsellorId": "c1", "slotIso": "2030-01-01T10:00"}
    assert client.post("/api/appointments", json=booking, headers=counsellor).status_code == 403
    # a counsellor reading another counsellor's caseload
    assert client.get("/api/counsellor/c2/caseload", headers=counsellor).status_code == 403
    # a student acting for another student
    assert client.post("/api/appointments", json={**booking, "patientId": "s2"}, headers=student).status_code == 403
    wellness = {"patientId": "s2", "track": "breathing", "title": "x"}
    assert client.post("/api/wellness-logs", json=wellness, headers=student).status_code == 403


def test_student_booking_persists_and_appears_in_student_and_counsellor_views(tmp_path, monkeypatch):
    from modules import portal_db

    monkeypatch.setattr(portal_db, "DB_PATH", tmp_path / "workspace.db")
    with portal_db.get_connection() as conn:
        wr._ensure_workspace_tables(conn)
        conn.execute(
            """
            INSERT INTO workspace_users
                (id, name, email, role, created_at, available_slots_json)
            VALUES ('c1', 'Counsellor One', 'c1@example.test', 'counsellor', '2030-01-01T00:00:00+00:00', '[]')
            """
        )

    app = Flask(__name__)
    app.register_blueprint(wr.workspace_bp)
    client = app.test_client()
    student_token = wr._sign_token({"sub": "s1", "role": "patient", "name": "Student One"})
    counsellor_token = wr._sign_token({"sub": "c1", "role": "counsellor"})
    booked = client.post(
        "/api/appointments",
        headers=_bearer(student_token),
        json={
            "patientId": "s1",
            "counsellorId": "c1",
            "slotIso": "2030-02-03T10:30:00Z",
            "reason": "Wellness check-in",
        },
    )
    assert booked.status_code == 200
    appointment_id = booked.get_json()["id"]
    legacy_route_booking = client.post(
        "/api/v1/portal/appointments",
        headers=_bearer(student_token),
        json={
            "patientId": "s1",
            "counsellorId": "c1",
            "slotIso": "2030-02-03T12:30:00+01:00",
            "reason": "Follow-up",
        },
    )
    assert legacy_route_booking.status_code == 200

    student_view = client.get(
        "/api/v1/portal/bootstrap?user_id=s1",
        headers=_bearer(student_token),
    )
    counsellor_view = client.get(
        "/api/v1/portal/appointments",
        headers=_bearer(counsellor_token),
    )
    assert student_view.status_code == counsellor_view.status_code == 200
    student_appointments = student_view.get_json()["appointments"]
    counsellor_appointments = counsellor_view.get_json()["appointments"]
    assert len(student_appointments) == len(counsellor_appointments) == 2
    assert appointment_id in [item["id"] for item in student_appointments]
    assert {item["id"] for item in student_appointments} == {item["id"] for item in counsellor_appointments}
    assert {item["slotIso"] for item in counsellor_appointments} == {
        "2030-02-03T10:30:00+00:00",
        "2030-02-03T11:30:00+00:00",
    }


def test_portal_bootstrap_and_appointments_require_authentication(guard_app):
    for path in ("/api/v1/portal/bootstrap", "/api/v1/portal/appointments"):
        with guard_app.test_request_context(path):
            _body, status = wr._authenticate_workspace_request()
            assert status == 401
        with guard_app.test_request_context(path, headers={"Authorization": "Bearer junk"}):
            _body, status = wr._authenticate_workspace_request()
            assert status == 401


def test_login_endpoints_are_reachable_without_a_token(guard_app):
    for path in ("/api/v1/auth/status", "/api/v1/auth/student-login", "/api/v1/auth/counsellor-login",
                 "/api/v1/auth/student-enroll"):
        with guard_app.test_request_context(path):
            assert wr._authenticate_workspace_request() is None


def test_verification_enforcement_is_off_by_default_and_opt_in(guard_app, monkeypatch):
    unverified = wr._sign_token({"sub": "u", "role": "patient"})
    monkeypatch.delenv("MINDCARE_REQUIRE_VERIFIED", raising=False)
    assert wr.verification_enforced() is False
    with guard_app.test_request_context("/api/bootstrap", headers=_bearer(unverified)):
        assert wr._authenticate_workspace_request() is None              # current login flows keep working

    monkeypatch.setenv("MINDCARE_REQUIRE_VERIFIED", "1")
    assert wr.verification_enforced() is True
    with guard_app.test_request_context("/api/bootstrap", headers=_bearer(unverified)):
        _body, status = wr._authenticate_workspace_request()
        assert status == 403
    verified = wr._sign_token({"sub": "u", "role": "patient", "verified": True, "verification_status": "verified"})
    with guard_app.test_request_context("/api/bootstrap", headers=_bearer(verified)):
        assert wr._authenticate_workspace_request() is None


# ══════════════════════════════════════════════════════════════════════════════
# Role separation / cross-role scope
# ══════════════════════════════════════════════════════════════════════════════
def test_counsellor_claims_are_not_extracted_from_a_student_token(guard_app):
    student = wr._sign_token({"sub": "s1", "role": "patient"})
    counsellor = wr._sign_token({"sub": "c1", "role": "counsellor"})
    with guard_app.test_request_context("/x", headers=_bearer(student)):
        assert wr._extract_counsellor_claims() is None
        assert wr._extract_user_claims()["role"] == "patient"
    with guard_app.test_request_context("/x", headers=_bearer(counsellor)):
        assert wr._extract_counsellor_claims()["sub"] == "c1"


@pytest.fixture
def scope_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE workspace_users (id TEXT PRIMARY KEY, role TEXT, assigned_counsellor_id TEXT)")
    conn.executemany(
        "INSERT INTO workspace_users VALUES (?, ?, ?)",
        [("s1", "patient", "c1"), ("s2", "patient", "c2"), ("s3", "patient", None), ("c1", "counsellor", None)],
    )
    yield conn
    conn.close()


def test_students_may_only_open_their_own_workspace(scope_conn):
    claims = {"role": "patient", "sub": "s1"}
    assert wr._authorize_patient_scope(scope_conn, claims, "s1") is True
    assert wr._authorize_patient_scope(scope_conn, claims, "s2") is False


def test_counsellors_may_only_open_assigned_students(scope_conn):
    claims = {"role": "counsellor", "sub": "c1"}
    assert wr._authorize_patient_scope(scope_conn, claims, "s1") is True      # assigned
    assert wr._authorize_patient_scope(scope_conn, claims, "s2") is False     # assigned to someone else
    assert wr._authorize_patient_scope(scope_conn, claims, "s3") is False     # unassigned
    assert wr._authorize_patient_scope(scope_conn, claims, "nobody") is False
    assert wr._authorize_patient_scope(scope_conn, claims, "c1") is False     # a counsellor id is not a student


@pytest.mark.parametrize("claims", [{"role": "admin", "sub": "x"}, {"sub": "s1"}, {}])
def test_unknown_roles_get_no_scope(scope_conn, claims):
    assert wr._authorize_patient_scope(scope_conn, claims, "s1") is False

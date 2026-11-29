"""
workspace_routes.py — Flask Blueprint porting workspace, counsellor auth,
assessments, care plans, appointments, and wellness routes from server.ts
onto SQLite (via modules.portal_db).
"""

import hashlib
import hmac
import json
import os
import time
import uuid
from datetime import datetime, timezone
from functools import wraps

from flask import Blueprint, jsonify, request

from modules import portal_db

workspace_bp = Blueprint("workspace", __name__)

AUTH_SECRET = (
    os.environ.get("COUNSELLOR_AUTH_SECRET")
    or hashlib.sha256(os.urandom(32)).hexdigest()
)
TOKEN_TTL_MS = 12 * 3600 * 1000


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _now_ms() -> int:
    return int(time.time() * 1000)


def _json_err(message: str, status: int = 400):
    return jsonify({"error": message, "status": "error"}), status


# ── Auth & Token Helpers (mirrors server.ts scrypt + HMAC bearer tokens) ────


def _hash_password(password: str) -> str:
    salt = os.urandom(16).hex()
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        n=16384,
        r=8,
        p=1,
        dklen=64,
    ).hex()
    return f"{salt}:{derived}"


def _verify_password(password: str, stored: str) -> bool:
    parts = (stored or "").split(":", 1)
    if len(parts) != 2:
        return False
    salt, hex_hash = parts
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        n=16384,
        r=8,
        p=1,
        dklen=64,
    )
    try:
        expected = bytes.fromhex(hex_hash)
    except ValueError:
        return False
    if len(derived) != len(expected):
        return False
    return hmac.compare_digest(derived, expected)


def _sign_token(claims: dict) -> str:
    import base64

    payload = {**claims, "exp": _now_ms() + TOKEN_TTL_MS}
    encoded = (
        base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8"))
        .decode("ascii")
        .rstrip("=")
    )
    sig = (
        base64.urlsafe_b64encode(
            hmac.new(AUTH_SECRET.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).digest()
        )
        .decode("ascii")
        .rstrip("=")
    )
    return f"{encoded}.{sig}"


def _verify_token(token: str) -> dict | None:
    import base64

    try:
        encoded, sig = token.split(".", 1)
        expected_sig = (
            base64.urlsafe_b64encode(
                hmac.new(AUTH_SECRET.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).digest()
            )
            .decode("ascii")
            .rstrip("=")
        )
        if not hmac.compare_digest(sig, expected_sig):
            return None
        padded = encoded + "=" * (-len(encoded) % 4)
        claims = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if claims.get("role") != "counsellor" or not claims.get("sub"):
            return None
        if _now_ms() > int(claims.get("exp", 0)):
            return None
        return claims
    except Exception:
        return None


def _extract_counsellor_claims() -> dict | None:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    return _verify_token(auth_header[7:].strip())


def _require_counsellor_auth(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        claims = _extract_counsellor_claims()
        if not claims:
            return _json_err("Counsellor authentication required.", 401)
        request.counsellor_claims = claims  # type: ignore[attr-defined]
        return fn(*args, **kwargs)

    return wrapper


# ── Schema & Mapping Helpers ────────────────────────────────────────────────


def _ensure_workspace_tables(conn) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS workspace_users (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT,
            staff_id TEXT,
            role TEXT NOT NULL DEFAULT 'patient',
            password_hash TEXT,
            assigned_counsellor_id TEXT,
            language_pref TEXT DEFAULT 'en',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_screenings (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            risk_level INTEGER DEFAULT 1,
            risk_label TEXT DEFAULT 'Low',
            fused_state TEXT,
            crisis_flagged INTEGER DEFAULT 0,
            masked_affect INTEGER DEFAULT 0,
            safety_notice TEXT,
            clinical_review_notes_json TEXT,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_assessments (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            type TEXT NOT NULL,
            responses_json TEXT NOT NULL,
            raw_score INTEGER NOT NULL,
            max_score INTEGER NOT NULL,
            severity_band TEXT NOT NULL,
            reaction_ms REAL,
            accuracy_pct REAL,
            normalized_risk REAL NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_medications (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            name TEXT NOT NULL,
            dosage TEXT NOT NULL,
            schedule TEXT NOT NULL,
            prescriber_notes TEXT DEFAULT '',
            active INTEGER DEFAULT 1,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_medication_logs (
            id TEXT PRIMARY KEY,
            medication_id TEXT NOT NULL,
            patient_id TEXT NOT NULL,
            status TEXT NOT NULL,
            side_effect_note TEXT DEFAULT '',
            logged_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_therapy_plans (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            counsellor_id TEXT,
            title TEXT NOT NULL,
            modality TEXT DEFAULT 'CBT',
            goals TEXT DEFAULT '',
            milestones_json TEXT NOT NULL,
            status TEXT DEFAULT 'active',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_appointments (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            counsellor_id TEXT NOT NULL,
            slot_iso TEXT NOT NULL,
            reason TEXT DEFAULT '',
            status TEXT DEFAULT 'scheduled',
            session_notes TEXT DEFAULT '',
            risk_at_session INTEGER,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_alerts (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            counsellor_id TEXT,
            screening_id TEXT,
            risk_level INTEGER NOT NULL,
            trigger_channel TEXT NOT NULL,
            similarity_score REAL DEFAULT 0.0,
            matched_markers_json TEXT NOT NULL,
            status TEXT DEFAULT 'open',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_chat_messages (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            sender TEXT NOT NULL,
            message TEXT NOT NULL,
            action_type TEXT DEFAULT 'none',
            action_label TEXT,
            suggested_counsellor_id TEXT,
            crisis_flagged INTEGER DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_wellness_logs (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            track TEXT NOT NULL,
            title TEXT NOT NULL,
            notes TEXT DEFAULT '',
            calm_before INTEGER,
            calm_after INTEGER,
            created_at TEXT NOT NULL
        );
        """
    )

    # Seed defaults from portal_users / users if workspace_users is empty
    count = conn.execute("SELECT COUNT(*) AS cnt FROM workspace_users").fetchone()["cnt"]
    if count == 0:
        now = _now_iso()
        has_portal_users = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='portal_users'"
        ).fetchone()
        if has_portal_users:
            rows = conn.execute("SELECT id, name, email, role FROM portal_users").fetchall()
            for r in rows:
                mapped_role = "counsellor" if r["role"] == "counselor" else "patient"
                uid = f"{mapped_role}-{r['id']}"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO workspace_users
                        (id, name, email, staff_id, role, language_pref, created_at)
                    VALUES (?, ?, ?, ?, ?, 'en', ?)
                    """,
                    (uid, r["name"], r["email"], str(r["id"]), mapped_role, now),
                )
        else:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspace_users
                    (id, name, email, staff_id, role, assigned_counsellor_id, language_pref, created_at)
                VALUES
                    ('counsellor-1', 'Dr. Amina Tariq', 'counsellor@mindcare.edu.pk', 'STF-101', 'counsellor', NULL, 'en', ?),
                    ('student-zainab', 'Zainab Raza', 'zainab@mindcare.edu.pk', 'STU-201', 'patient', 'counsellor-1', 'en', ?)
                """,
                (now, now),
            )


def _map_user(row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"],
        "staffId": row["staff_id"],
        "role": row["role"],
        "assignedCounsellorId": row["assigned_counsellor_id"],
        "languagePref": row["language_pref"] or "en",
        "createdAt": row["created_at"],
    }


def _resolve_patient_id(conn, raw_id: str) -> str:
    cleaned = str(raw_id).strip()
    row = conn.execute("SELECT id FROM workspace_users WHERE id = ?", (cleaned,)).fetchone()
    if row:
        return row["id"]
    row = conn.execute(
        "SELECT id FROM workspace_users WHERE id = ? OR staff_id = ?",
        (f"patient-{cleaned}", cleaned),
    ).fetchone()
    if row:
        return row["id"]
    first_patient = conn.execute(
        "SELECT id FROM workspace_users WHERE role = 'patient' ORDER BY created_at ASC LIMIT 1"
    ).fetchone()
    return first_patient["id"] if first_patient else cleaned


# ── Auth Routes ─────────────────────────────────────────────────────────────


@workspace_bp.route("/api/v1/auth/status", methods=["GET"])
def auth_status():
    env_configured = bool((os.environ.get("COUNSELLOR_PASSCODE") or "").strip())
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        cnt = conn.execute(
            "SELECT COUNT(*) AS cnt FROM workspace_users WHERE role = 'counsellor' AND password_hash IS NOT NULL"
        ).fetchone()["cnt"]
    return jsonify({"passcodeConfigured": env_configured or cnt > 0})


@workspace_bp.route("/api/v1/auth/me", methods=["GET"])
@_require_counsellor_auth
def auth_me():
    claims = request.counsellor_claims  # type: ignore[attr-defined]
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        row = conn.execute(
            "SELECT * FROM workspace_users WHERE id = ? AND role = 'counsellor'",
            (claims["sub"],),
        ).fetchone()
        if not row:
            return _json_err("Counsellor profile not found", 404)
        return jsonify({"counsellor": _map_user(row)})


@workspace_bp.route("/api/v1/auth/counsellor-login", methods=["POST"])
def counsellor_login():
    body = request.get_json(silent=True) or {}
    lookup = str(body.get("email") or body.get("identifier") or "").strip().lower()
    raw_pass = str(body.get("password") or "")
    if not lookup or not raw_pass:
        return _json_err("Staff email/ID and password are required.", 400)

    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        row = conn.execute(
            """
            SELECT * FROM workspace_users
            WHERE role = 'counsellor'
              AND (lower(email) = ? OR lower(staff_id) = ? OR lower(id) = ?)
            """,
            (lookup, lookup, lookup),
        ).fetchone()

        if not row and lookup == "counsellor@mindcare.edu.pk":
            row = conn.execute(
                "SELECT * FROM workspace_users WHERE role = 'counsellor' ORDER BY created_at ASC LIMIT 1"
            ).fetchone()

        if not row:
            return _json_err("Invalid counsellor credentials.", 401)

        env_passcode = (os.environ.get("COUNSELLOR_PASSCODE") or "").strip()
        if env_passcode:
            if not hmac.compare_digest(raw_pass, env_passcode):
                return _json_err("Invalid counsellor credentials.", 401)
        elif row["password_hash"]:
            if not _verify_password(raw_pass, row["password_hash"]):
                return _json_err("Invalid counsellor credentials.", 401)
        else:
            if len(raw_pass) < 6:
                return _json_err("Passcode must be at least 6 characters.", 400)
            conn.execute(
                "UPDATE workspace_users SET password_hash = ? WHERE id = ?",
                (_hash_password(raw_pass), row["id"]),
            )

        profile = _map_user(row)
        token = _sign_token(
            {
                "sub": profile["id"],
                "role": "counsellor",
                "email": profile["email"] or "",
                "name": profile["name"],
            }
        )
        return jsonify(
            {
                "token": token,
                "access_token": token,
                "role": "counsellor",
                "counsellor": profile,
            }
        )


# ── Bootstrap & Patient Workspace ───────────────────────────────────────────


@workspace_bp.route("/api/bootstrap", methods=["GET"])
def bootstrap():
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        users = [_map_user(r) for r in conn.execute("SELECT * FROM workspace_users ORDER BY name ASC").fetchall()]
        return jsonify(
            {
                "patients": [u for u in users if u["role"] == "patient"],
                "counsellors": [u for u in users if u["role"] == "counsellor"],
            }
        )


@workspace_bp.route("/api/patient/<patient_id>/workspace", methods=["GET"])
def patient_workspace(patient_id: str):
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        p_row = conn.execute("SELECT * FROM workspace_users WHERE id = ?", (patient_id,)).fetchone()
        if not p_row:
            return _json_err("Patient profile not found", 404)

        patient = _map_user(p_row)
        assigned_counsellor = None
        if patient["assignedCounsellorId"]:
            c_row = conn.execute(
                "SELECT * FROM workspace_users WHERE id = ?",
                (patient["assignedCounsellorId"],),
            ).fetchone()
            if c_row:
                assigned_counsellor = _map_user(c_row)

        screenings = []
        for r in conn.execute(
            "SELECT * FROM workspace_screenings WHERE patient_id = ? ORDER BY created_at DESC LIMIT 20",
            (patient_id,),
        ).fetchall():
            item = json.loads(r["payload_json"])
            item["id"] = r["id"]
            item["createdAt"] = r["created_at"]
            if r["clinical_review_notes_json"]:
                item["clinicalReview"] = json.loads(r["clinical_review_notes_json"])
            screenings.append(item)

        assessments = [
            {
                "id": r["id"],
                "patientId": r["patient_id"],
                "type": r["type"],
                "responses": json.loads(r["responses_json"]),
                "rawScore": r["raw_score"],
                "maxScore": r["max_score"],
                "severityBand": r["severity_band"],
                "reactionMs": r["reaction_ms"],
                "accuracyPct": r["accuracy_pct"],
                "normalizedRisk": r["normalized_risk"],
                "createdAt": r["created_at"],
            }
            for r in conn.execute(
                "SELECT * FROM workspace_assessments WHERE patient_id = ? ORDER BY created_at DESC LIMIT 30",
                (patient_id,),
            ).fetchall()
        ]

        medications = []
        for m in conn.execute(
            "SELECT * FROM workspace_medications WHERE patient_id = ? ORDER BY created_at DESC",
            (patient_id,),
        ).fetchall():
            logs = [
                {
                    "id": lg["id"],
                    "medicationId": lg["medication_id"],
                    "patientId": lg["patient_id"],
                    "status": lg["status"],
                    "sideEffectNote": lg["side_effect_note"],
                    "loggedAt": lg["logged_at"],
                }
                for lg in conn.execute(
                    "SELECT * FROM workspace_medication_logs WHERE medication_id = ? ORDER BY logged_at DESC",
                    (m["id"],),
                ).fetchall()
            ]
            medications.append(
                {
                    "id": m["id"],
                    "patientId": m["patient_id"],
                    "name": m["name"],
                    "dosage": m["dosage"],
                    "schedule": m["schedule"],
                    "prescriberNotes": m["prescriber_notes"],
                    "active": bool(m["active"]),
                    "createdAt": m["created_at"],
                    "logs": logs,
                }
            )

        therapy_plans = [
            {
                "id": p["id"],
                "patientId": p["patient_id"],
                "counsellorId": p["counsellor_id"],
                "title": p["title"],
                "modality": p["modality"],
                "goals": p["goals"],
                "milestones": json.loads(p["milestones_json"] or "[]"),
                "status": p["status"],
                "createdAt": p["created_at"],
                "updatedAt": p["updated_at"],
            }
            for p in conn.execute(
                "SELECT * FROM workspace_therapy_plans WHERE patient_id = ? ORDER BY created_at DESC",
                (patient_id,),
            ).fetchall()
        ]

        appointments = [
            {
                "id": a["id"],
                "patientId": a["patient_id"],
                "counsellorId": a["counsellor_id"],
                "slotIso": a["slot_iso"],
                "reason": a["reason"],
                "status": a["status"],
                "sessionNotes": a["session_notes"],
                "riskAtSession": a["risk_at_session"],
                "createdAt": a["created_at"],
            }
            for a in conn.execute(
                "SELECT * FROM workspace_appointments WHERE patient_id = ? ORDER BY slot_iso ASC",
                (patient_id,),
            ).fetchall()
        ]

        alerts = [
            {
                "id": al["id"],
                "patientId": al["patient_id"],
                "patientName": patient["name"],
                "counsellorId": al["counsellor_id"],
                "screeningId": al["screening_id"],
                "riskLevel": al["risk_level"],
                "triggerChannel": al["trigger_channel"],
                "similarityScore": al["similarity_score"],
                "matchedMarkers": json.loads(al["matched_markers_json"] or "[]"),
                "status": al["status"],
                "createdAt": al["created_at"],
            }
            for al in conn.execute(
                "SELECT * FROM workspace_alerts WHERE patient_id = ? ORDER BY created_at DESC LIMIT 10",
                (patient_id,),
            ).fetchall()
        ]

        chat_messages = [
            {
                "id": c["id"],
                "patientId": c["patient_id"],
                "sender": c["sender"],
                "message": c["message"],
                "actionType": c["action_type"],
                "actionLabel": c["action_label"],
                "suggestedCounsellorId": c["suggested_counsellor_id"],
                "crisisFlagged": bool(c["crisis_flagged"]),
                "createdAt": c["created_at"],
            }
            for c in conn.execute(
                "SELECT * FROM workspace_chat_messages WHERE patient_id = ? ORDER BY created_at ASC",
                (patient_id,),
            ).fetchall()
        ]

        wellness_logs = [
            {
                "id": w["id"],
                "patientId": w["patient_id"],
                "track": w["track"],
                "title": w["title"],
                "notes": w["notes"],
                "calmBefore": w["calm_before"],
                "calmAfter": w["calm_after"],
                "createdAt": w["created_at"],
            }
            for w in conn.execute(
                "SELECT * FROM workspace_wellness_logs WHERE patient_id = ? ORDER BY created_at DESC LIMIT 50",
                (patient_id,),
            ).fetchall()
        ]

        return jsonify(
            {
                "patient": patient,
                "assignedCounsellor": assigned_counsellor,
                "screenings": screenings,
                "assessments": assessments,
                "medications": medications,
                "therapyPlans": therapy_plans,
                "appointments": appointments,
                "alerts": alerts,
                "chatMessages": chat_messages,
                "wellnessLogs": wellness_logs,
            }
        )


# ── Linking & Follow-Up ─────────────────────────────────────────────────────


@workspace_bp.route("/api/patients/<patient_id>/link-counsellor", methods=["POST"])
def link_counsellor(patient_id: str):
    body = request.get_json(silent=True) or {}
    counsellor_id = body.get("counsellorId")
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        c_row = conn.execute(
            "SELECT * FROM workspace_users WHERE id = ? AND role = 'counsellor'",
            (counsellor_id,),
        ).fetchone()
        if not c_row:
            return _json_err("Counsellor not found", 404)
        conn.execute(
            "UPDATE workspace_users SET assigned_counsellor_id = ? WHERE id = ?",
            (counsellor_id, patient_id),
        )
        return jsonify({"ok": True, "assignedCounsellorId": counsellor_id})


@workspace_bp.route("/api/patients/<patient_id>/request-followup", methods=["POST"])
def request_followup(patient_id: str):
    body = request.get_json(silent=True) or {}
    screening_id = body.get("screeningId")
    note = body.get("note")
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        p_row = conn.execute("SELECT * FROM workspace_users WHERE id = ?", (patient_id,)).fetchone()
        if not p_row:
            return _json_err("Patient not found", 404)

        counsellor_id = p_row["assigned_counsellor_id"]
        if not counsellor_id:
            c_row = conn.execute(
                "SELECT id FROM workspace_users WHERE role = 'counsellor' LIMIT 1"
            ).fetchone()
            counsellor_id = c_row["id"] if c_row else None
            if counsellor_id:
                conn.execute(
                    "UPDATE workspace_users SET assigned_counsellor_id = ? WHERE id = ?",
                    (counsellor_id, patient_id),
                )

        alert_id = f"followup-{uuid.uuid4().hex[:8]}"
        now = _now_iso()
        conn.execute(
            """
            INSERT INTO workspace_alerts
                (id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel,
                 similarity_score, matched_markers_json, status, created_at)
            VALUES (?, ?, ?, ?, 7, 'voluntary_counsellor_followup', 1.0, ?, 'open', ?)
            """,
            (
                alert_id,
                patient_id,
                counsellor_id,
                screening_id,
                json.dumps([note or "Student voluntarily requested warm campus counsellor follow-up"]),
                now,
            ),
        )
        return jsonify({"ok": True, "alertId": alert_id, "counsellorId": counsellor_id})


# ── Assessments (PHQ-9, GAD-7, PSS-10, STROOP) ──────────────────────────────


@workspace_bp.route("/api/assessments", methods=["POST"])
def submit_assessment():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    atype = str(body.get("type", "")).upper()
    responses = body.get("responses", [])
    reaction_ms = body.get("reactionMs")
    accuracy_pct = body.get("accuracyPct")

    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        p_row = conn.execute("SELECT * FROM workspace_users WHERE id = ?", (patient_id,)).fetchone()
        if not p_row:
            return _json_err("Patient not found", 404)

        if atype == "PHQ-9":
            if not isinstance(responses, list) or len(responses) != 9:
                return _json_err("PHQ-9 requires exactly 9 responses (0-3).", 400)
            raw_score = sum(int(x) for x in responses)
            max_score = 27
            normalized_risk = round(raw_score / 27, 2)
            severity_band = (
                "Severe" if raw_score >= 20
                else "Moderately Severe" if raw_score >= 15
                else "Moderate" if raw_score >= 10
                else "Mild" if raw_score >= 5
                else "Minimal"
            )
        elif atype == "GAD-7":
            if not isinstance(responses, list) or len(responses) != 7:
                return _json_err("GAD-7 requires exactly 7 responses (0-3).", 400)
            raw_score = sum(int(x) for x in responses)
            max_score = 21
            normalized_risk = round(raw_score / 21, 2)
            severity_band = (
                "Severe" if raw_score >= 15
                else "Moderate" if raw_score >= 10
                else "Mild" if raw_score >= 5
                else "Minimal"
            )
        elif atype == "PSS-10":
            if not isinstance(responses, list) or len(responses) != 10:
                return _json_err("PSS-10 requires exactly 10 responses (0-4).", 400)
            reverse_idx = {3, 4, 6, 7}
            raw_score = sum(
                (4 - int(val)) if idx in reverse_idx else int(val)
                for idx, val in enumerate(responses)
            )
            max_score = 40
            normalized_risk = round(raw_score / 40, 2)
            severity_band = (
                "High Perceived Stress" if raw_score >= 27
                else "Moderate Stress" if raw_score >= 14
                else "Low Stress"
            )
        elif atype == "STROOP":
            acc = max(0.0, min(100.0, float(accuracy_pct if accuracy_pct is not None else 100.0)))
            rt = max(250.0, float(reaction_ms if reaction_ms is not None else 800.0))
            raw_score = sum(int(x) for x in responses) if isinstance(responses, list) else 0
            max_score = len(responses) if isinstance(responses, list) and responses else 10
            normalized_risk = round(
                min(1.0, ((100.0 - acc) / 100.0) * 0.6 + max(0.0, rt - 700.0) / 1800.0),
                2,
            )
            severity_band = (
                "High Cognitive Interference" if normalized_risk >= 0.55
                else "Mild Cognitive Interference" if normalized_risk >= 0.28
                else "Nominal Executive Control"
            )
        else:
            return _json_err("Unsupported assessment type", 400)

        asmt_id = f"asmt-{uuid.uuid4().hex[:8]}"
        created_at = _now_iso()
        conn.execute(
            """
            INSERT INTO workspace_assessments
                (id, patient_id, type, responses_json, raw_score, max_score, severity_band,
                 reaction_ms, accuracy_pct, normalized_risk, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                asmt_id,
                patient_id,
                atype,
                json.dumps(responses),
                raw_score,
                max_score,
                severity_band,
                reaction_ms,
                accuracy_pct,
                normalized_risk,
                created_at,
            ),
        )

        phq_item9_positive = atype == "PHQ-9" and int(responses[8]) >= 1
        if phq_item9_positive or normalized_risk >= 0.7:
            markers = [f"{atype} score {raw_score}/{max_score} ({severity_band})"]
            if phq_item9_positive:
                markers.append("PHQ-9 Item 9 endorsed")
            conn.execute(
                """
                INSERT INTO workspace_alerts
                    (id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel,
                     similarity_score, matched_markers_json, status, created_at)
                VALUES (?, ?, ?, NULL, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    f"alert-{uuid.uuid4().hex[:8]}",
                    patient_id,
                    p_row["assigned_counsellor_id"],
                    7 if phq_item9_positive else 6,
                    f"assessment_{atype}",
                    normalized_risk,
                    json.dumps(markers),
                    created_at,
                ),
            )

        return jsonify(
            {
                "id": asmt_id,
                "patientId": patient_id,
                "type": atype,
                "responses": responses,
                "rawScore": raw_score,
                "maxScore": max_score,
                "severityBand": severity_band,
                "reactionMs": reaction_ms,
                "accuracyPct": accuracy_pct,
                "normalizedRisk": normalized_risk,
                "phqItem9Positive": phq_item9_positive,
                "createdAt": created_at,
            }
        )


# ── Medications, Therapy Plans, Appointments & Wellness Logs ───────────────


@workspace_bp.route("/api/medications", methods=["POST"])
def create_medication():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    name = str(body.get("name") or "").strip()
    dosage = str(body.get("dosage") or "").strip()
    schedule = str(body.get("schedule") or "").strip()
    notes = str(body.get("prescriberNotes") or "").strip()
    if not all([patient_id, name, dosage, schedule]):
        return _json_err("patientId, name, dosage, and schedule are required", 400)

    med_id = f"med-{uuid.uuid4().hex[:8]}"
    created_at = _now_iso()
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        conn.execute(
            """
            INSERT INTO workspace_medications
                (id, patient_id, name, dosage, schedule, prescriber_notes, active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (med_id, patient_id, name, dosage, schedule, notes, created_at),
        )
    return jsonify(
        {
            "id": med_id,
            "patientId": patient_id,
            "name": name,
            "dosage": dosage,
            "schedule": schedule,
            "prescriberNotes": notes,
            "active": True,
            "createdAt": created_at,
            "logs": [],
        }
    )


@workspace_bp.route("/api/medications/<med_id>/log", methods=["POST"])
def log_medication(med_id: str):
    body = request.get_json(silent=True) or {}
    log_id = f"mlog-{uuid.uuid4().hex[:8]}"
    logged_at = _now_iso()
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        conn.execute(
            """
            INSERT INTO workspace_medication_logs
                (id, medication_id, patient_id, status, side_effect_note, logged_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                log_id,
                med_id,
                body.get("patientId"),
                body.get("status", "taken"),
                str(body.get("sideEffectNote") or "").strip(),
                logged_at,
            ),
        )
    return jsonify(
        {
            "id": log_id,
            "medicationId": med_id,
            "patientId": body.get("patientId"),
            "status": body.get("status", "taken"),
            "sideEffectNote": str(body.get("sideEffectNote") or "").strip(),
            "loggedAt": logged_at,
        }
    )


@workspace_bp.route("/api/therapy-plans", methods=["POST"])
def create_therapy_plan():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    title = str(body.get("title") or "").strip()
    if not patient_id or not title:
        return _json_err("patientId and title are required", 400)

    plan_id = f"plan-{uuid.uuid4().hex[:8]}"
    now = _now_iso()
    raw_milestones = body.get("milestones") if isinstance(body.get("milestones"), list) else []
    milestones = [
        {
            "id": m.get("id") if isinstance(m, dict) and m.get("id") else f"m-{idx + 1}",
            "text": m.get("text") if isinstance(m, dict) else str(m),
            "done": bool(m.get("done")) if isinstance(m, dict) else False,
        }
        for idx, m in enumerate(raw_milestones)
    ]

    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        conn.execute(
            """
            INSERT INTO workspace_therapy_plans
                (id, patient_id, counsellor_id, title, modality, goals, milestones_json, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                plan_id,
                patient_id,
                body.get("counsellorId"),
                title,
                str(body.get("modality") or "CBT").strip(),
                str(body.get("goals") or "").strip(),
                json.dumps(milestones),
                now,
                now,
            ),
        )

    return jsonify(
        {
            "id": plan_id,
            "patientId": patient_id,
            "counsellorId": body.get("counsellorId"),
            "title": title,
            "modality": str(body.get("modality") or "CBT").strip(),
            "goals": str(body.get("goals") or "").strip(),
            "milestones": milestones,
            "status": "active",
            "createdAt": now,
            "updatedAt": now,
        }
    )


@workspace_bp.route("/api/therapy-plans/<plan_id>/milestone", methods=["PATCH"])
def toggle_milestone(plan_id: str):
    body = request.get_json(silent=True) or {}
    milestone_id = body.get("milestoneId")
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        row = conn.execute(
            "SELECT * FROM workspace_therapy_plans WHERE id = ?", (plan_id,)
        ).fetchone()
        if not row:
            return _json_err("Therapy plan not found", 404)

        milestones = [
            {**m, "done": (not m.get("done")) if m.get("id") == milestone_id else m.get("done")}
            for m in json.loads(row["milestones_json"] or "[]")
        ]
        all_done = len(milestones) > 0 and all(bool(m.get("done")) for m in milestones)
        status = "completed" if all_done else "active"
        updated_at = _now_iso()
        conn.execute(
            "UPDATE workspace_therapy_plans SET milestones_json = ?, status = ?, updated_at = ? WHERE id = ?",
            (json.dumps(milestones), status, updated_at, plan_id),
        )
        return jsonify({"id": plan_id, "milestones": milestones, "status": status, "updatedAt": updated_at})


@workspace_bp.route("/api/appointments", methods=["POST"])
def create_workspace_appointment():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    counsellor_id = body.get("counsellorId")
    slot_iso = body.get("slotIso")
    reason = str(body.get("reason") or "").strip()
    if not all([patient_id, counsellor_id, slot_iso]):
        return _json_err("patientId, counsellorId, and slotIso are required", 400)

    appt_id = f"appt-{uuid.uuid4().hex[:8]}"
    created_at = _now_iso()
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        latest = conn.execute(
            "SELECT risk_level FROM workspace_screenings WHERE patient_id = ? ORDER BY created_at DESC LIMIT 1",
            (patient_id,),
        ).fetchone()
        conn.execute(
            """
            INSERT INTO workspace_appointments
                (id, patient_id, counsellor_id, slot_iso, reason, status, session_notes, risk_at_session, created_at)
            VALUES (?, ?, ?, ?, ?, 'scheduled', '', ?, ?)
            """,
            (
                appt_id,
                patient_id,
                counsellor_id,
                slot_iso,
                reason,
                latest["risk_level"] if latest else None,
                created_at,
            ),
        )
    return jsonify({"ok": True, "id": appt_id})


@workspace_bp.route("/api/wellness-logs", methods=["POST"])
def create_wellness_log():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    track = body.get("track")
    title = str(body.get("title") or "").strip()
    if not patient_id or not track or not title:
        return _json_err("patientId, track, and title are required", 400)

    wlog_id = f"wlog-{uuid.uuid4().hex[:8]}"
    created_at = _now_iso()
    notes = str(body.get("notes") or "").strip()
    calm_before = body.get("calmBefore")
    calm_after = body.get("calmAfter")

    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        conn.execute(
            """
            INSERT INTO workspace_wellness_logs
                (id, patient_id, track, title, notes, calm_before, calm_after, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (wlog_id, patient_id, track, title, notes, calm_before, calm_after, created_at),
        )

    return jsonify(
        {
            "id": wlog_id,
            "patientId": patient_id,
            "track": track,
            "title": title,
            "notes": notes,
            "calmBefore": calm_before,
            "calmAfter": calm_after,
            "createdAt": created_at,
        }
    )


# ── Counsellor Review Sign-Off & Caseload Helpers ───────────────────────────


@workspace_bp.route("/api/v1/portal/review-note", methods=["POST"])
@_require_counsellor_auth
def portal_review_note():
    claims = request.counsellor_claims  # type: ignore[attr-defined]
    body = request.get_json(silent=True) or {}
    screening_id = body.get("screeningId")
    if not screening_id:
        return _json_err("screeningId is required.", 400)

    review = {
        "screeningId": screening_id,
        "reviewedBy": str(body.get("reviewedBy") or claims.get("name") or "Assigned Counsellor").strip(),
        "reviewDate": body.get("reviewDate") or _now_iso()[:10],
        "clinicalNotes": str(body.get("clinicalNotes") or "").strip(),
        "followupPlan": str(body.get("followupPlan") or "").strip(),
        "signedOffAt": _now_iso(),
    }

    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        row = conn.execute(
            "SELECT id FROM workspace_screenings WHERE id = ?", (screening_id,)
        ).fetchone()
        if not row:
            return _json_err("Screening record not found.", 404)
        conn.execute(
            "UPDATE workspace_screenings SET clinical_review_notes_json = ? WHERE id = ?",
            (json.dumps(review), screening_id),
        )

    return jsonify({"ok": True, "review": review})


@workspace_bp.route("/api/alerts/<alert_id>", methods=["PATCH"])
@_require_counsellor_auth
def update_workspace_alert(alert_id: str):
    body = request.get_json(silent=True) or {}
    status = body.get("status", "acknowledged")
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        conn.execute("UPDATE workspace_alerts SET status = ? WHERE id = ?", (status, alert_id))
    return jsonify({"ok": True, "id": alert_id, "status": status})
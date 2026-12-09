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
    # Dev default matches Mindcare_Frontend/server.ts so Express-issued tokens
    # verify here (and vice versa) without extra configuration.
    or "mindcare-local-dev-auth-secret"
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

    issued_at = int(time.time())
    verified = claims.get("verified") is True
    subject = str(claims.get("sub") or claims.get("user_id") or "")
    payload = {
        **claims,
        "sub": subject,
        "user_id": str(claims.get("user_id") or subject),
        "verified": verified,
        "verification_status": claims.get(
            "verification_status", "verified" if verified else "unverified"
        ),
        "iat": issued_at,
        "exp": issued_at + TOKEN_TTL_MS // 1000,
    }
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
        subject = claims.get("sub") or claims.get("user_id")
        if claims.get("role") not in ("counsellor", "patient") or not subject:
            return None
        if claims.get("user_id") is not None and str(claims["user_id"]) != str(subject):
            return None
        expires_at = int(claims.get("exp", 0))
        now = _now_ms() if expires_at > 100_000_000_000 else int(time.time())
        if now > expires_at:
            return None
        issued_at = claims.get("iat")
        if issued_at is not None:
            issued_at = int(issued_at)
            if issued_at > now + 60:
                return None
        verification_status = claims.get("verification_status")
        if verification_status is not None and verification_status not in (
            "pending",
            "unverified",
            "verified",
        ):
            return None
        claims["sub"] = str(subject)
        return claims
    except Exception:
        return None


def _extract_user_claims() -> dict | None:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    return _verify_token(auth_header[7:].strip())


def _extract_counsellor_claims() -> dict | None:
    claims = _extract_user_claims()
    return claims if claims and claims.get("role") == "counsellor" else None


def is_verified_user(claims: dict | None) -> bool:
    """True only for a token that explicitly carries verified=true AND verification_status='verified'.

    Every token issued today is verified=False / 'unverified' (see _sign_token), so nothing passes
    this check yet. It is the single place to flip when a real verification step exists."""
    return bool(claims) and claims.get("verified") is True and claims.get("verification_status") == "verified"


_is_verified_user = is_verified_user      # backward-compatible private alias


def verification_enforced() -> bool:
    """Opt-in switch (MINDCARE_REQUIRE_VERIFIED=1). OFF by default so existing login flows keep working."""
    return (os.environ.get("MINDCARE_REQUIRE_VERIFIED") or "").strip() == "1"


def require_verified_user(fn):
    """Route decorator: 401 without a valid token, 403 for an unverified account. Ready to apply to any
    route once verification is introduced; it is intentionally not applied anywhere yet."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        claims = _extract_user_claims()
        if not claims:
            return _json_err("Authentication required.", 401)
        if not _is_verified_user(claims):
            return _json_err("Account verification is pending.", 403)
        request.auth_claims = claims  # type: ignore[attr-defined]
        return fn(*args, **kwargs)

    return wrapper


@workspace_bp.before_request
def _authenticate_workspace_request():
    from flask import current_app

    if request.method == "OPTIONS":
        return None
    if request.path in {
        "/api/v1/auth/status",
        "/api/v1/auth/counsellor-login",
        "/api/v1/auth/student-enroll",
        "/api/v1/auth/student-login",
    }:
        return None
    # Allow legacy portal_db requests (without Bearer auth) to fall through to app.py's
    # portal_bootstrap / portal_create_appointment / portal_list_appointments when mounted on main app.
    if (
        request.path in {"/api/v1/portal/bootstrap", "/api/v1/portal/appointments"}
        and "Authorization" not in request.headers
        and "portal_bootstrap" in current_app.view_functions
    ):
        return None
    claims = _extract_user_claims()
    if not claims:
        return _json_err("Sign in is required.", 401)
    if verification_enforced() and not is_verified_user(claims):
        return _json_err("Account verification is pending.", 403)
    request.auth_claims = claims  # type: ignore[attr-defined]
    return None


def _require_counsellor_auth(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        claims = _extract_user_claims()
        if not claims:
            return _json_err("Counsellor authentication required.", 401)
        if claims.get("role") != "counsellor":
            return _json_err("Counsellor access is required for this action.", 403)
        request.counsellor_claims = claims  # type: ignore[attr-defined]
        return fn(*args, **kwargs)

    return wrapper


def _require_patient_auth(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        claims = getattr(request, "auth_claims", None) or _extract_user_claims()
        if not claims:
            return _json_err("Sign in is required.", 401)
        if claims.get("role") != "patient":
            return _json_err("Student authentication is required.", 403)
        request.auth_claims = claims  # type: ignore[attr-defined]
        return fn(*args, **kwargs)

    return wrapper


def _authorize_patient_scope(conn, claims: dict, patient_id: str) -> bool:
    if claims.get("role") == "patient":
        return str(claims.get("sub")) == str(patient_id)
    if claims.get("role") != "counsellor":
        return False
    patient = conn.execute(
        "SELECT assigned_counsellor_id FROM workspace_users WHERE id = ? AND role = 'patient'",
        (patient_id,),
    ).fetchone()
    return bool(patient and str(patient["assigned_counsellor_id"] or "") == str(claims.get("sub")))


def _counsellor_student_link(conn, claims: dict, student_id: int):
    """Resolve the signed counsellor identity and require its active student assignment."""
    raw_sub = str(claims.get("sub") or "")
    counsellor = None
    if raw_sub.isdecimal():
        counsellor = conn.execute(
            "SELECT id FROM users WHERE id = ? AND role = 'counsellor'",
            (int(raw_sub),),
        ).fetchone()
    if counsellor is None and claims.get("email"):
        counsellor = conn.execute(
            "SELECT id FROM users WHERE lower(email) = lower(?) AND role = 'counsellor'",
            (str(claims["email"]),),
        ).fetchone()
    if counsellor is None:
        workspace_user = conn.execute(
            "SELECT email, name FROM workspace_users WHERE id = ? AND role = 'counsellor'",
            (raw_sub,),
        ).fetchone()
        if workspace_user and workspace_user["email"]:
            counsellor = conn.execute(
                "SELECT id FROM users WHERE lower(email) = lower(?) AND role = 'counsellor'",
                (workspace_user["email"],),
            ).fetchone()
        if counsellor is None and workspace_user:
            counsellor = conn.execute(
                "SELECT id FROM users WHERE lower(name) = lower(?) AND role = 'counsellor' ORDER BY id LIMIT 1",
                (workspace_user["name"],),
            ).fetchone()
    if counsellor is None:
        return None
    link = conn.execute(
        """
        SELECT 1 FROM assignments
        WHERE student_id = ? AND counsellor_id = ? AND lower(status) = 'active'
        LIMIT 1
        """,
        (student_id, counsellor["id"]),
    ).fetchone()
    return int(counsellor["id"]) if link else None


# ── Schema & Mapping Helpers ────────────────────────────────────────────────


def _ensure_workspace_tables(conn) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS workspace_users (
            id TEXT PRIMARY KEY,
            numeric_id INTEGER,
            name TEXT NOT NULL,
            email TEXT,
            staff_id TEXT,
            role TEXT NOT NULL DEFAULT 'patient',
            password_hash TEXT,
            assigned_counsellor_id TEXT,
            language_pref TEXT DEFAULT 'en',
            department TEXT DEFAULT '',
            semester TEXT DEFAULT '',
            specialization TEXT DEFAULT '',
            bio TEXT DEFAULT '',
            available_slots_json TEXT DEFAULT '[]',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS student_enrollment_tokens (
            student_id TEXT PRIMARY KEY,
            token_hash TEXT NOT NULL,
            expires_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workspace_screenings (
            id TEXT PRIMARY KEY,
            report_id TEXT,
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

        CREATE TABLE IF NOT EXISTS workspace_mood_entries (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            mood TEXT NOT NULL,
            intensity INTEGER NOT NULL DEFAULT 3,
            context_tags_json TEXT NOT NULL DEFAULT '[]',
            note TEXT DEFAULT '',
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


def _ensure_patient_workspace_profile(conn, claims: dict, created_at: str | None = None):
    if claims.get("role") != "patient":
        return None
    patient_id = str(claims["sub"])
    row = conn.execute(
        "SELECT * FROM workspace_users WHERE id = ?",
        (patient_id,),
    ).fetchone()
    if row:
        return row
    conn.execute(
        """
        INSERT INTO workspace_users (id, name, email, role, created_at)
        VALUES (?, ?, ?, 'patient', ?)
        """,
        (
            patient_id,
            str(claims.get("name") or claims.get("email") or "Student"),
            str(claims.get("email") or ""),
            created_at or _now_iso(),
        ),
    )
    return conn.execute(
        "SELECT * FROM workspace_users WHERE id = ?",
        (patient_id,),
    ).fetchone()


def _map_user(row) -> dict:
    keys = row.keys() if hasattr(row, "keys") else ()
    raw_slots = row["available_slots_json"] if "available_slots_json" in keys else "[]"
    try:
        available_slots = json.loads(raw_slots or "[]")
    except Exception:
        available_slots = []
    return {
        "id": row["id"],
        "numericId": row["numeric_id"] if "numeric_id" in keys else None,
        "name": row["name"],
        "email": row["email"],
        "staffId": row["staff_id"],
        "role": row["role"],
        "assignedCounsellorId": row["assigned_counsellor_id"],
        "languagePref": row["language_pref"] or "en",
        "department": row["department"] if "department" in keys else "",
        "semester": row["semester"] if "semester" in keys else "",
        "specialization": row["specialization"] if "specialization" in keys else "",
        "bio": row["bio"] if "bio" in keys else "",
        "availableSlots": available_slots,
        "createdAt": row["created_at"],
    }


def _resolve_patient_id(conn, raw_id: str) -> str:
    cleaned = str(raw_id).strip()
    if cleaned.isdecimal():
        row = conn.execute(
            "SELECT id FROM workspace_users WHERE numeric_id = ? AND role = 'patient'",
            (int(cleaned),),
        ).fetchone()
        if row:
            return row["id"]
    row = conn.execute("SELECT id FROM workspace_users WHERE id = ?", (cleaned,)).fetchone()
    if row:
        return row["id"]
    row = conn.execute(
        "SELECT id FROM workspace_users WHERE id = ? OR staff_id = ?",
        (f"patient-{cleaned}", cleaned),
    ).fetchone()
    if row:
        return row["id"]
    return cleaned


# ── Auth Routes ─────────────────────────────────────────────────────────────


def _get_student_enrollment_key() -> str:
    val = (os.environ.get("MINDCARE_STUDENT_ENROLLMENT_KEY") or "").strip()
    if val:
        return val
    # Fallback: read Mindcare_Frontend/.env if Flask started without it
    env_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Mindcare_Frontend",
        ".env",
    )
    if os.path.isfile(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped.startswith("MINDCARE_STUDENT_ENROLLMENT_KEY="):
                        raw_val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                        if raw_val:
                            return raw_val
        except OSError:
            pass
    return ""


def _ensure_portal_student_row(conn, user_row) -> int | None:
    """Ensure a matching integer-ID `users` row exists for mood_history / clinical_reports."""
    if not user_row or user_row["role"] != "patient":
        return None
    has_users_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='users'"
    ).fetchone()
    if not has_users_table:
        return None

    keys = user_row.keys() if hasattr(user_row, "keys") else ()
    num_id = user_row["numeric_id"] if "numeric_id" in keys else None
    if num_id is None:
        max_ws = conn.execute("SELECT COALESCE(MAX(numeric_id), 0) FROM workspace_users").fetchone()[0]
        max_u = conn.execute("SELECT COALESCE(MAX(id), 0) FROM users").fetchone()[0]
        num_id = max(int(max_ws or 0), int(max_u or 0), 6) + 1
        conn.execute("UPDATE workspace_users SET numeric_id = ? WHERE id = ?", (num_id, user_row["id"]))

    existing = conn.execute("SELECT id FROM users WHERE id = ?", (num_id,)).fetchone()
    if existing is None:
        email = user_row["email"] or f"{user_row['id']}@mindcare.local"
        conn.execute(
            """
            INSERT OR IGNORE INTO users (id, name, email, role, department, specialization)
            VALUES (?, ?, ?, 'student', ?, NULL)
            """,
            (num_id, user_row["name"], email, user_row["department"] if "department" in keys else ""),
        )
    return int(num_id)


def _preflight_204():
    from flask import make_response

    resp = make_response("", 204)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return resp


@workspace_bp.route("/api/v1/auth/student-enroll", methods=["POST", "OPTIONS"])
def student_enroll():
    if request.method == "OPTIONS":
        return _preflight_204()
    import re

    body = request.get_json(silent=True) or {}
    normalized_email = str(body.get("email") or "").strip().lower()
    password = body.get("password")
    raw_name = body.get("name")

    if not re.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", normalized_email):
        return _json_err("A valid email address is required.", 400)
    if not isinstance(password, str) or len(password) < 8:
        return _json_err("Password must be at least 8 characters.", 400)

    now_iso = _now_iso()
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        existing = conn.execute(
            "SELECT * FROM workspace_users WHERE lower(email) = ?",
            (normalized_email,),
        ).fetchone()

        if existing is not None:
            if existing["role"] != "patient":
                return _json_err("An account with this email already exists.", 409)
            if existing["password_hash"]:
                return _json_err("An account with this email already exists. Please sign in.", 409)
            uid = existing["id"]
            conn.execute(
                "UPDATE workspace_users SET password_hash = ? WHERE id = ? AND password_hash IS NULL",
                (_hash_password(password), uid),
            )
        else:
            default_counsellor = _default_counsellor_row(conn)
            max_ws = conn.execute(
                "SELECT COALESCE(MAX(numeric_id), 0) FROM workspace_users"
            ).fetchone()[0]
            has_users_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='users'"
            ).fetchone()
            max_u = (
                conn.execute("SELECT COALESCE(MAX(id), 0) FROM users").fetchone()[0]
                if has_users_table
                else 0
            )
            next_num = max(int(max_ws or 0), int(max_u or 0), 6) + 1
            name = (
                str(raw_name).strip()
                if isinstance(raw_name, str) and raw_name.strip()
                else re.sub(r"[._-]+", " ", normalized_email.split("@")[0]).strip().title()
                or "Student"
            )
            uid = f"student-{uuid.uuid4().hex[:8]}"
            conn.execute(
                """
                INSERT INTO workspace_users (
                    id, numeric_id, name, email, role, assigned_counsellor_id, password_hash, created_at
                ) VALUES (?, ?, ?, ?, 'patient', ?, ?, ?)
                """,
                (
                    uid,
                    next_num,
                    name,
                    normalized_email,
                    default_counsellor["id"] if default_counsellor else None,
                    _hash_password(password),
                    now_iso,
                ),
            )

        user_row = conn.execute("SELECT * FROM workspace_users WHERE id = ?", (uid,)).fetchone()
        _ensure_portal_student_row(conn, user_row)
        user_row = conn.execute("SELECT * FROM workspace_users WHERE id = ?", (uid,)).fetchone()
        profile = _map_user(user_row)
        token = _sign_token(
            {"sub": uid, "role": "patient", "email": profile["email"] or "", "name": profile["name"]}
        )
        return jsonify({"token": token, "access_token": token, "role": "patient", "patient": profile}), 201


@workspace_bp.route("/api/v1/auth/student-invite", methods=["POST"])
@_require_counsellor_auth
def student_invite():
    configured_key = _get_student_enrollment_key()
    if not configured_key:
        return _json_err(
            "Student enrollment is not configured. Set MINDCARE_STUDENT_ENROLLMENT_KEY in Mindcare_Frontend/.env.",
            503,
        )
    body = request.get_json(silent=True) or {}
    admin_key = body.get("adminKey")
    normalized_admin_key = admin_key.strip() if isinstance(admin_key, str) else ""
    if not normalized_admin_key or not hmac.compare_digest(normalized_admin_key, configured_key):
        return _json_err("A valid enrollment administration key is required.", 401)
    student_id = body.get("studentId")
    if not student_id:
        return _json_err("studentId is required.", 400)

    claims = request.counsellor_claims  # type: ignore[attr-defined]
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        student = conn.execute(
            "SELECT id FROM workspace_users WHERE id = ? AND role = 'patient' AND assigned_counsellor_id = ?",
            (student_id, claims["sub"]),
        ).fetchone()
        if not student:
            return _json_err("Assigned student profile not found.", 404)
        import base64
        invite = base64.urlsafe_b64encode(os.urandom(32)).decode("ascii").rstrip("=")
        from datetime import timedelta
        expires_at = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()
        token_hash = hashlib.sha256(invite.encode("utf-8")).hexdigest()
        conn.execute(
            """
            INSERT INTO student_enrollment_tokens (student_id, token_hash, expires_at)
            VALUES (?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                token_hash = excluded.token_hash,
                expires_at = excluded.expires_at
            """,
            (student_id, token_hash, expires_at),
        )
        return jsonify({"studentId": student_id, "enrollmentKey": invite, "expiresAt": expires_at}), 201


@workspace_bp.route("/api/v1/auth/student-login", methods=["POST", "OPTIONS"])
def student_login():
    if request.method == "OPTIONS":
        return _preflight_204()
    body = request.get_json(silent=True) or {}
    normalized_email = str(body.get("email") or "").strip().lower()
    password = body.get("password")
    if not normalized_email or not isinstance(password, str):
        return _json_err("Email and password are required.", 400)

    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        row = conn.execute(
            "SELECT * FROM workspace_users WHERE lower(email) = ? AND role = 'patient'",
            (normalized_email,),
        ).fetchone()
        if not row or not row["password_hash"] or not _verify_password(password, row["password_hash"]):
            return _json_err("Email or password is incorrect.", 401)
        _ensure_portal_student_row(conn, row)
        profile = _map_user(row)
        token = _sign_token(
            {"sub": profile["id"], "role": "patient", "email": profile["email"] or "", "name": profile["name"]}
        )
        return jsonify({"token": token, "access_token": token, "role": "patient", "patient": profile})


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
    claims = request.auth_claims  # type: ignore[attr-defined]
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        users = [_map_user(r) for r in conn.execute("SELECT * FROM workspace_users ORDER BY name ASC").fetchall()]
        if claims["role"] == "patient":
            patients = [user for user in users if user["id"] == claims["sub"]]
            counsellors = [
                user for user in users
                if user["role"] == "counsellor"
                and user["id"] == (patients[0]["assignedCounsellorId"] if patients else None)
            ]
        else:
            counsellor = next(
                (user for user in users if user["id"] == claims["sub"] and user["role"] == "counsellor"),
                None,
            )
            patients = [
                user for user in users
                if user["role"] == "patient"
                and user["assignedCounsellorId"] == claims["sub"]
            ]
            counsellors = [counsellor] if counsellor else []
        return jsonify(
            {
                "patients": patients,
                "counsellors": counsellors,
            }
        )


@workspace_bp.route("/api/patient/<patient_id>/workspace", methods=["GET"])
def patient_workspace(patient_id: str):
    claims = request.auth_claims  # type: ignore[attr-defined]
    if claims.get("role") == "patient" and claims.get("sub") != patient_id:
        return _json_err("You cannot access another student's workspace.", 403)
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        p_row = (
            _ensure_patient_workspace_profile(conn, claims)
            if claims.get("role") == "patient"
            else conn.execute("SELECT * FROM workspace_users WHERE id = ?", (patient_id,)).fetchone()
        )
        if not p_row:
            return _json_err("Patient profile not found", 404)
        if p_row["role"] != "patient" or not _authorize_patient_scope(conn, claims, patient_id):
            return _json_err("You cannot access this student workspace.", 403)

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
@_require_patient_auth
def link_counsellor(patient_id: str):
    claims = request.auth_claims  # type: ignore[attr-defined]
    if claims["sub"] != patient_id:
        return _json_err("You can only update your own counsellor link.", 403)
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


def _default_counsellor_row(conn):
    """Base campus counsellor (counsellor@mindcare.edu.pk / STF-101) with fallback."""
    row = conn.execute(
        "SELECT id FROM workspace_users WHERE LOWER(email) = 'counsellor@mindcare.edu.pk' "
        "AND role = 'counsellor' LIMIT 1"
    ).fetchone()
    if row is None:
        row = conn.execute(
            "SELECT id FROM workspace_users WHERE role = 'counsellor' ORDER BY created_at ASC LIMIT 1"
        ).fetchone()
    return row


def _latest_report_json(conn, patient_id):
    """Most recent full screening report payload for a workspace patient."""
    row = conn.execute(
        "SELECT payload_json FROM workspace_screenings WHERE patient_id = ? "
        "ORDER BY created_at DESC LIMIT 1",
        (patient_id,),
    ).fetchone()
    if row and row["payload_json"]:
        return row["payload_json"]
    return None


@workspace_bp.route("/api/patients/<patient_id>/request-followup", methods=["POST"])
def request_followup(patient_id: str):
    claims = request.auth_claims  # type: ignore[attr-defined]
    body = request.get_json(silent=True) or {}
    screening_id = body.get("screeningId")
    note = body.get("note")
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        p_row = conn.execute("SELECT * FROM workspace_users WHERE id = ?", (patient_id,)).fetchone()
        if not p_row:
            return _json_err("Patient not found", 404)
        if p_row["role"] != "patient" or not _authorize_patient_scope(conn, claims, patient_id):
            return _json_err("You cannot request follow-up for this student.", 403)

        counsellor_id = p_row["assigned_counsellor_id"]
        if not counsellor_id:
            c_row = _default_counsellor_row(conn)
            counsellor_id = c_row["id"] if c_row else None
            if counsellor_id:
                conn.execute(
                    "UPDATE workspace_users SET assigned_counsellor_id = ? WHERE id = ?",
                    (counsellor_id, patient_id),
                )

        alert_id = f"followup-{uuid.uuid4().hex[:8]}"
        now = _now_iso()
        report_json = _latest_report_json(conn, patient_id)
        conn.execute(
            """
            INSERT INTO workspace_alerts
                (id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel,
                 similarity_score, matched_markers_json, report_json, status, created_at)
            VALUES (?, ?, ?, ?, 7, 'voluntary_counsellor_followup', 1.0, ?, ?, 'open', ?)
            """,
            (
                alert_id,
                patient_id,
                counsellor_id,
                screening_id,
                json.dumps([note or "Student voluntarily requested warm campus counsellor follow-up"]),
                report_json,
                now,
            ),
        )
        return jsonify({"ok": True, "alertId": alert_id, "counsellorId": counsellor_id})


# ── Assessments (PHQ-9, GAD-7, PSS-10, STROOP) ──────────────────────────────


@workspace_bp.route("/api/assessments", methods=["POST"])
@_require_patient_auth
def submit_assessment():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    claims = request.auth_claims  # type: ignore[attr-defined]
    if str(patient_id or "") != claims["sub"]:
        return _json_err("You can only submit assessments for your own account.", 403)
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
@_require_counsellor_auth
def create_medication():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    claims = request.counsellor_claims  # type: ignore[attr-defined]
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
        if not _authorize_patient_scope(conn, claims, str(patient_id)):
            return _json_err("You can only update medication records for students assigned to you.", 403)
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
@_require_patient_auth
def log_medication(med_id: str):
    body = request.get_json(silent=True) or {}
    patient_id = str(body.get("patientId") or "")
    claims = request.auth_claims  # type: ignore[attr-defined]
    if patient_id != claims["sub"]:
        return _json_err("You can only update your own medication records.", 403)
    log_id = f"mlog-{uuid.uuid4().hex[:8]}"
    logged_at = _now_iso()
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        if conn.execute(
            "SELECT 1 FROM workspace_medications WHERE id = ? AND patient_id = ?",
            (med_id, patient_id),
        ).fetchone() is None:
            return _json_err("Medication not found for this student.", 404)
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
@_require_counsellor_auth
def create_therapy_plan():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    claims = request.counsellor_claims  # type: ignore[attr-defined]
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
        if not _authorize_patient_scope(conn, claims, str(patient_id)):
            return _json_err("You cannot create a care plan for this student.", 403)
        counsellor_id = claims["sub"] if claims["role"] == "counsellor" else None
        conn.execute(
            """
            INSERT INTO workspace_therapy_plans
                (id, patient_id, counsellor_id, title, modality, goals, milestones_json, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                plan_id,
                patient_id,
                counsellor_id,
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
            "counsellorId": counsellor_id,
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
@_require_counsellor_auth
def toggle_milestone(plan_id: str):
    body = request.get_json(silent=True) or {}
    milestone_id = body.get("milestoneId")
    claims = request.counsellor_claims  # type: ignore[attr-defined]
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        row = conn.execute(
            "SELECT * FROM workspace_therapy_plans WHERE id = ?", (plan_id,)
        ).fetchone()
        if not row:
            return _json_err("Therapy plan not found", 404)
        if not _authorize_patient_scope(conn, claims, row["patient_id"]):
            return _json_err("This care plan is not assigned to you.", 403)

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
@_require_patient_auth
def create_workspace_appointment():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    claims = request.auth_claims  # type: ignore[attr-defined]
    if str(patient_id or "") != claims["sub"]:
        return _json_err("You can only book appointments for your own account.", 403)
    counsellor_id = str(body.get("counsellorId") or "").strip()
    slot_iso = str(body.get("slotIso") or "").strip()
    reason = str(body.get("reason") or "").strip()
    if not all([patient_id, counsellor_id, slot_iso]):
        return _json_err("patientId, counsellorId, and slotIso are required", 400)
    try:
        slot = datetime.fromisoformat(slot_iso.replace("Z", "+00:00"))
    except ValueError:
        return _json_err("slotIso must be a valid ISO-8601 date and time.", 400)
    if slot.tzinfo is None:
        slot = slot.replace(tzinfo=timezone.utc)
    slot_iso = slot.astimezone(timezone.utc).isoformat()

    appt_id = f"appt-{uuid.uuid4().hex[:8]}"
    created_at = _now_iso()
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        patient = _ensure_patient_workspace_profile(conn, claims, created_at)
        if patient and patient["role"] != "patient":
            return _json_err("The signed-in account is not a student.", 403)
        counsellor = conn.execute(
            "SELECT id FROM workspace_users WHERE id = ? AND role = 'counsellor'",
            (counsellor_id,),
        ).fetchone()
        if not counsellor:
            return _json_err("Counsellor not found.", 404)
        if patient and patient["assigned_counsellor_id"] not in (None, counsellor_id):
            return _json_err("Appointments must be booked with your assigned counsellor.", 403)
        if patient and not patient["assigned_counsellor_id"]:
            conn.execute(
                "UPDATE workspace_users SET assigned_counsellor_id = ? WHERE id = ?",
                (counsellor_id, claims["sub"]),
            )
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
                claims["sub"],
                counsellor_id,
                slot_iso,
                reason,
                latest["risk_level"] if latest else None,
                created_at,
            ),
        )
    return jsonify({
        "ok": True,
        "id": appt_id,
        "patientId": claims["sub"],
        "counsellorId": counsellor_id,
        "slotIso": slot_iso,
        "reason": reason,
        "status": "scheduled",
        "createdAt": created_at,
    })


@workspace_bp.route("/api/wellness-logs", methods=["POST"])
@_require_patient_auth
def create_wellness_log():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    claims = request.auth_claims  # type: ignore[attr-defined]
    if str(patient_id or "") != claims["sub"]:
        return _json_err("You can only save wellness logs to your own account.", 403)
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
            "SELECT id, patient_id FROM workspace_screenings WHERE id = ?", (screening_id,)
        ).fetchone()
        if not row:
            return _json_err("Screening record not found.", 404)
        if not _authorize_patient_scope(conn, claims, row["patient_id"]):
            return _json_err("This screening is not assigned to you.", 403)
        conn.execute(
            "UPDATE workspace_screenings SET clinical_review_notes_json = ? WHERE id = ?",
            (json.dumps(review), screening_id),
        )

    return jsonify({"ok": True, "review": review})


@workspace_bp.route("/api/alerts/<alert_id>", methods=["PATCH"])
@_require_counsellor_auth
def update_workspace_alert(alert_id: str):
    claims = request.counsellor_claims  # type: ignore[attr-defined]
    body = request.get_json(silent=True) or {}
    status = body.get("status", "acknowledged")
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        alert = conn.execute(
            "SELECT counsellor_id FROM workspace_alerts WHERE id = ?", (alert_id,)
        ).fetchone()
        if not alert:
            return _json_err("Alert not found.", 404)
        if alert["counsellor_id"] != claims["sub"]:
            return _json_err("This alert is not assigned to you.", 403)
        conn.execute("UPDATE workspace_alerts SET status = ? WHERE id = ?", (status, alert_id))
    return jsonify({"ok": True, "id": alert_id, "status": status})


@workspace_bp.route(
    "/api/v1/portal/students/<int:student_id>/mood-history",
    methods=["GET"],
)
@_require_counsellor_auth
def student_mood_history(student_id: int):
    claims = request.counsellor_claims  # type: ignore[attr-defined]
    try:
        limit = int(request.args.get("limit", "100"))
    except (TypeError, ValueError):
        return _json_err("limit must be an integer.", 400)
    if not 1 <= limit <= 500:
        return _json_err("limit must be between 1 and 500.", 400)

    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        student = conn.execute(
            "SELECT id FROM users WHERE id = ? AND role = 'student'",
            (student_id,),
        ).fetchone()
        if student is None:
            return _json_err("Student not found.", 404)
        if _counsellor_student_link(conn, claims, student_id) is None:
            return _json_err("An active counsellor-student link is required.", 403)
        records = portal_db.get_mood_history(student_id, limit=limit)

    latest_delta = next(
        (item["baseline_delta"] for item in reversed(records) if item.get("baseline_delta")),
        None,
    )
    return jsonify({
        "student_id": student_id,
        "mood_history": records,
        "baseline_shift_summary": latest_delta.get("summary") if latest_delta else None,
        "divergence_alerts": [
            item for item in records if item.get("masked_affect_flag")
        ],
        "not_a_diagnosis": True,
    })


# ── Screenings Persistence, Appointments, Portal Bootstrap & Caseload ───────


def _map_screening_row(r) -> dict:
    item = json.loads(r["payload_json"])
    item["id"] = r["id"]
    item["patientId"] = r["patient_id"]
    item["reportId"] = r["report_id"] if "report_id" in r.keys() else None
    item["createdAt"] = r["created_at"]
    if r["clinical_review_notes_json"]:
        item["clinicalReview"] = json.loads(r["clinical_review_notes_json"])
    return item


def _map_assessment_row(r) -> dict:
    return {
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


def _get_appointments_for_user(conn, user_id: str, role: str) -> list[dict]:
    col = "a.counsellor_id" if role == "counsellor" else "a.patient_id"
    rows = conn.execute(
        f"""
        SELECT a.*, p.name AS patient_name, c.name AS counsellor_name
        FROM workspace_appointments a
        LEFT JOIN workspace_users p ON a.patient_id = p.id
        LEFT JOIN workspace_users c ON a.counsellor_id = c.id
        WHERE {col} = ?
        ORDER BY a.slot_iso ASC
        """,
        (user_id,),
    ).fetchall()
    return [
        {
            "id": a["id"],
            "patientId": a["patient_id"],
            "patientName": a["patient_name"],
            "counsellorId": a["counsellor_id"],
            "counsellorName": a["counsellor_name"],
            "slotIso": a["slot_iso"],
            "reason": a["reason"],
            "status": a["status"],
            "sessionNotes": a["session_notes"],
            "riskAtSession": a["risk_at_session"],
            "createdAt": a["created_at"],
        }
        for a in rows
    ]


def _get_counsellor_caseload(conn, counsellor_id: str) -> list[dict]:
    patients = conn.execute(
        """
        SELECT * FROM workspace_users
        WHERE role = 'patient' AND assigned_counsellor_id = ?
        ORDER BY name ASC
        """,
        (counsellor_id,),
    ).fetchall()

    caseload = []
    for p_row in patients:
        patient = _map_user(p_row)
        pid = patient["id"]
        screenings = [
            _map_screening_row(r)
            for r in conn.execute(
                "SELECT * FROM workspace_screenings WHERE patient_id = ? ORDER BY created_at DESC LIMIT 10",
                (pid,),
            ).fetchall()
        ]
        assessments = [
            _map_assessment_row(r)
            for r in conn.execute(
                "SELECT * FROM workspace_assessments WHERE patient_id = ? ORDER BY created_at DESC LIMIT 20",
                (pid,),
            ).fetchall()
        ]
        meds = []
        all_logs = []
        for m in conn.execute(
            "SELECT * FROM workspace_medications WHERE patient_id = ? ORDER BY created_at DESC",
            (pid,),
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
                    "SELECT * FROM workspace_medication_logs WHERE medication_id = ? ORDER BY logged_at DESC LIMIT 30",
                    (m["id"],),
                ).fetchall()
            ]
            all_logs.extend(logs)
            meds.append(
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
        adherence_pct = (
            round((sum(1 for l in all_logs if l["status"] == "taken") / len(all_logs)) * 100)
            if all_logs else 100
        )
        open_alerts = [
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
                "SELECT * FROM workspace_alerts WHERE patient_id = ? AND status != 'resolved' ORDER BY created_at DESC",
                (pid,),
            ).fetchall()
        ]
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
                "SELECT * FROM workspace_therapy_plans WHERE patient_id = ? ORDER BY updated_at DESC",
                (pid,),
            ).fetchall()
        ]
        caseload.append(
            {
                "patient": patient,
                "latestScreening": screenings[0] if screenings else None,
                "latestPhq9": next((a for a in assessments if a["type"] == "PHQ-9"), None),
                "latestGad7": next((a for a in assessments if a["type"] == "GAD-7"), None),
                "latestPss10": next((a for a in assessments if a["type"] == "PSS-10"), None),
                "latestStroop": next((a for a in assessments if a["type"] == "STROOP"), None),
                "adherencePct": adherence_pct,
                "openAlerts": open_alerts,
                "therapyPlans": therapy_plans,
                "appointments": _get_appointments_for_user(conn, pid, "patient"),
                "medications": meds,
                "screeningHistory": screenings,
                "assessmentHistory": assessments,
            }
        )
    return caseload


def _compute_stepped_priority(item: dict) -> tuple[str, int]:
    latest = item.get("latestScreening") or {}
    has_crisis = (
        bool(latest.get("crisisFlagged"))
        or bool(latest.get("safety_notice"))
        or int(latest.get("riskLevel") or 1) >= 7
        or any(
            int(a.get("riskLevel") or 0) >= 7
            or "crisis" in str(a.get("triggerChannel") or "")
            or "voluntary_counsellor_followup" in str(a.get("triggerChannel") or "")
            for a in item.get("openAlerts", [])
        )
    )
    if has_crisis:
        return "URGENT", 3
    is_moderate = (
        int(latest.get("riskLevel") or 1) >= 4
        or bool(latest.get("maskedAffect"))
        or len(item.get("openAlerts", [])) > 0
        or int((item.get("latestPhq9") or {}).get("rawScore") or 0) >= 10
        or int((item.get("latestGad7") or {}).get("rawScore") or 0) >= 10
    )
    if is_moderate:
        return "MODERATE_SUPPORT", 2
    return "LOW_ROUTINE", 1


def persist_screening_for_patient(conn, patient_id: str, result: dict) -> dict:
    """Persist screening in workspace_screenings and clinical_reports directly in SQLite."""
    _ensure_workspace_tables(conn)
    p_row = conn.execute("SELECT * FROM workspace_users WHERE id = ?", (patient_id,)).fetchone()
    if not p_row:
        raise ValueError("Patient not found")
    num_id = _ensure_portal_student_row(conn, p_row)

    scr_id = f"scr-{uuid.uuid4()}"
    created_at = _now_iso()
    risk_level = result.get("riskLevel") if isinstance(result.get("riskLevel"), int) else (result.get("risk_level") or 1)
    risk_level = max(1, min(8, int(risk_level)))
    risk_label = result.get("riskLabel") or ("High" if risk_level >= 6 else "Moderate" if risk_level >= 4 else "Low")
    fusion = result.get("fusion") if isinstance(result.get("fusion"), dict) else {}
    fused_state = result.get("fused_state") or result.get("fusedState") or fusion.get("state")
    crisis_flagged = bool(result.get("crisisFlagged") or fusion.get("urgent"))
    masked_affect = bool(result.get("maskedAffect"))
    safety_notice = result.get("safety_notice") or (1 if crisis_flagged else None)

    report_id = str(uuid.uuid4())
    report_payload = {**result, "screening_id": scr_id, "risk_level": risk_level}
    stepped_care = ((result.get("clinical_report") or {}).get("stepped_care")) if isinstance(result.get("clinical_report"), dict) else None
    stepped_care_text = json.dumps(stepped_care, ensure_ascii=False) if stepped_care is not None else None
    summary_text = result.get("feedbackSummary") or (
        ((result.get("clinical_report") or {}).get("clinician_summary_text"))
        if isinstance(result.get("clinical_report"), dict) else None
    )

    if num_id is not None:
        has_cr = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='clinical_reports'"
        ).fetchone()
        if has_cr:
            conn.execute(
                """
                INSERT INTO clinical_reports (report_id, student_id, risk_level, stepped_care, summary_text, report_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (report_id, num_id, risk_level, stepped_care_text, summary_text, json.dumps(report_payload, ensure_ascii=False)),
            )

    conn.execute(
        """
        INSERT INTO workspace_screenings (
            id, report_id, patient_id, risk_level, risk_label, fused_state,
            crisis_flagged, masked_affect, safety_notice, payload_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            scr_id,
            report_id,
            patient_id,
            risk_level,
            risk_label,
            fused_state,
            1 if crisis_flagged else 0,
            1 if masked_affect else 0,
            str(safety_notice) if safety_notice else None,
            json.dumps(result, ensure_ascii=False),
            created_at,
        ),
    )

    if crisis_flagged or risk_level >= 5:
        alert_id = f"alert-{uuid.uuid4().hex[:8]}"
        markers = result.get("crisisMatches") if crisis_flagged else ((result.get("xaiPayload") or {}).get("topDrivers") or [])[:3]
        trigger_channel = (
            "crisis_safety_gate" if crisis_flagged
            else "fusion + masked_affect" if masked_affect
            else "multimodal_fusion"
        )
        alert_counsellor_id = p_row["assigned_counsellor_id"]
        if not alert_counsellor_id:
            base_row = _default_counsellor_row(conn)
            alert_counsellor_id = base_row["id"] if base_row else None
        conn.execute(
            """
            INSERT INTO workspace_alerts (
                id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel,
                similarity_score, matched_markers_json, report_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
            """,
            (
                alert_id,
                patient_id,
                alert_counsellor_id,
                scr_id,
                risk_level,
                trigger_channel,
                float(result.get("crisisScore") or 0.0),
                json.dumps(markers or [], ensure_ascii=False),
                json.dumps(result, ensure_ascii=False),
                created_at,
            ),
        )

    return {"id": scr_id, "createdAt": created_at, "reportId": report_id}


@workspace_bp.route("/api/v1/screenings", methods=["POST"])
def persist_screening():
    body = request.get_json(silent=True) or {}
    patient_id = body.get("patientId")
    raw_result = body.get("result")
    if not patient_id or not isinstance(raw_result, dict):
        return _json_err("patientId and result are required", 400)

    claims = request.auth_claims  # type: ignore[attr-defined]
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        p_row = conn.execute("SELECT * FROM workspace_users WHERE id = ?", (patient_id,)).fetchone()
        if not p_row:
            return _json_err("Patient not found", 404)
        if not _authorize_patient_scope(conn, claims, patient_id):
            return _json_err("You cannot analyze for this student.", 403)

        result = {
            **raw_result,
            "patientId": patient_id,
            "textInput": body.get("textInput") if body.get("textInput") is not None else raw_result.get("textInput"),
            "transcript": body.get("transcript") if body.get("transcript") is not None else raw_result.get("transcript"),
            "selfReport": body.get("selfReport") if body.get("selfReport") is not None else raw_result.get("selfReport"),
        }
        persisted = persist_screening_for_patient(conn, patient_id, result)
        return jsonify({
            **result,
            "id": persisted["id"],
            "createdAt": persisted["createdAt"],
            "reportId": persisted["reportId"],
            "report_id": persisted["reportId"],
        })


@workspace_bp.route("/api/appointments/<appointment_id>", methods=["PATCH"])
@_require_counsellor_auth
def update_workspace_appointment(appointment_id: str):
    claims = request.counsellor_claims  # type: ignore[attr-defined]
    body = request.get_json(silent=True) or {}
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        existing = conn.execute(
            "SELECT * FROM workspace_appointments WHERE id = ?",
            (appointment_id,),
        ).fetchone()
        if not existing:
            return _json_err("Appointment not found", 404)
        if existing["counsellor_id"] != claims["sub"]:
            return _json_err("This appointment is not assigned to you.", 403)
        conn.execute(
            "UPDATE workspace_appointments SET status = ?, session_notes = ? WHERE id = ?",
            (
                body.get("status") or existing["status"],
                body.get("sessionNotes") if body.get("sessionNotes") is not None else existing["session_notes"],
                appointment_id,
            ),
        )
    return jsonify({"ok": True})


@workspace_bp.route("/api/v1/portal/appointments", methods=["GET", "POST"])
def workspace_portal_appointments():
    from flask import current_app

    claims = _extract_user_claims()
    if not claims:
        if "Authorization" not in request.headers:
            if request.method == "POST" and "portal_create_appointment" in current_app.view_functions:
                return current_app.view_functions["portal_create_appointment"]()
            if request.method == "GET" and "portal_list_appointments" in current_app.view_functions:
                return current_app.view_functions["portal_list_appointments"]()
        return _json_err("Sign in is required.", 401)
    if request.method == "POST":
        return create_workspace_appointment()

    student_param = (request.args.get("student_id") or "").strip()
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        if student_param:
            resolved_id = _resolve_patient_id(conn, student_param)
            if claims["role"] == "patient" and claims["sub"] != resolved_id:
                return _json_err("You cannot access another student's appointments.", 403)
            patient = (
                _ensure_patient_workspace_profile(conn, claims)
                if claims["role"] == "patient"
                else conn.execute(
                    "SELECT * FROM workspace_users WHERE id = ?",
                    (resolved_id,),
                ).fetchone()
            )
            if not patient or patient["role"] != "patient":
                return _json_err("Student not found.", 404)
            if claims["role"] == "counsellor":
                if patient["assigned_counsellor_id"] != claims["sub"]:
                    return _json_err("This student is not assigned to you.", 403)
            appointments = _get_appointments_for_user(conn, resolved_id, "patient")
            counsellors = [
                _map_user(r)
                for r in conn.execute(
                    "SELECT * FROM workspace_users WHERE role = 'counsellor' ORDER BY name ASC"
                ).fetchall()
            ]
            return jsonify({"patientId": resolved_id, "appointments": appointments, "counsellors": counsellors})

        if claims["role"] != "counsellor":
            return _json_err("Counsellor access is required for the full appointments queue.", 403)
        appointments = _get_appointments_for_user(conn, claims["sub"], "counsellor")
        return jsonify({"counsellorId": claims["sub"], "appointments": appointments})


@workspace_bp.route("/api/v1/portal/bootstrap", methods=["GET"])
def workspace_portal_bootstrap():
    from flask import current_app

    claims = _extract_user_claims()
    if not claims:
        if "Authorization" not in request.headers and "portal_bootstrap" in current_app.view_functions:
            return current_app.view_functions["portal_bootstrap"]()
        return _json_err("Sign in is required.", 401)

    user_id_param = (request.args.get("user_id") or "").strip()
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        if user_id_param:
            resolved_id = _resolve_patient_id(conn, user_id_param)
            if claims["role"] == "patient" and claims["sub"] != resolved_id:
                return _json_err("You cannot access another student workspace.", 403)
            p_row = (
                _ensure_patient_workspace_profile(conn, claims)
                if claims["role"] == "patient"
                else conn.execute(
                    "SELECT * FROM workspace_users WHERE id = ?",
                    (resolved_id,),
                ).fetchone()
            )
            if not p_row:
                return _json_err("Student not found", 404)
            if claims["role"] == "counsellor" and p_row["assigned_counsellor_id"] != claims["sub"]:
                return _json_err("This student is not assigned to you.", 403)
            patient = _map_user(p_row)
            counsellors = [
                _map_user(r)
                for r in conn.execute(
                    "SELECT * FROM workspace_users WHERE role = 'counsellor' ORDER BY name ASC"
                ).fetchall()
            ]
            assigned_counsellor = next(
                (c for c in counsellors if c["id"] == patient["assignedCounsellorId"]),
                None,
            )
            appointments = _get_appointments_for_user(conn, resolved_id, "patient")
            latest_scr_row = conn.execute(
                "SELECT * FROM workspace_screenings WHERE patient_id = ? ORDER BY created_at DESC LIMIT 1",
                (resolved_id,),
            ).fetchone()
            return jsonify({
                "patient": patient,
                "assignedCounsellor": assigned_counsellor,
                "counsellors": counsellors,
                "appointments": appointments,
                "latestScreening": _map_screening_row(latest_scr_row) if latest_scr_row else None,
            })

        if claims["role"] != "counsellor":
            return _json_err("Counsellor access is required. Provide a counsellor token.", 403)
        c_row = conn.execute(
            "SELECT * FROM workspace_users WHERE id = ? AND role = 'counsellor'",
            (claims["sub"],),
        ).fetchone()
        if not c_row:
            return _json_err("Counsellor not found", 404)

        caseload_raw = _get_counsellor_caseload(conn, claims["sub"])
        enriched = []
        for item in caseload_raw:
            priority, rank = _compute_stepped_priority(item)
            enriched.append((rank, int((item.get("latestScreening") or {}).get("riskLevel") or 1), {**item, "steppedPriority": priority}))
        enriched.sort(key=lambda t: (t[0], t[1]), reverse=True)
        caseload = [t[2] for t in enriched]
        appointments = _get_appointments_for_user(conn, claims["sub"], "counsellor")
        return jsonify({
            "counsellor": _map_user(c_row),
            "caseload": caseload,
            "appointments": appointments,
        })


@workspace_bp.route("/api/counsellor/<counsellor_id>/caseload", methods=["GET"])
@_require_counsellor_auth
def workspace_counsellor_caseload(counsellor_id: str):
    claims = request.counsellor_claims  # type: ignore[attr-defined]
    if claims["sub"] != counsellor_id:
        return _json_err("You can only view your own caseload.", 403)
    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        c_row = conn.execute(
            "SELECT * FROM workspace_users WHERE id = ? AND role = 'counsellor'",
            (counsellor_id,),
        ).fetchone()
        if not c_row:
            return _json_err("Counsellor not found", 404)
        caseload_raw = _get_counsellor_caseload(conn, counsellor_id)
        enriched = []
        for item in caseload_raw:
            _, rank = _compute_stepped_priority(item)
            enriched.append((rank, int((item.get("latestScreening") or {}).get("riskLevel") or 1), item))
        enriched.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return jsonify({
            "counsellor": _map_user(c_row),
            "caseload": [t[2] for t in enriched],
        })


@workspace_bp.route("/api/mood-entries", methods=["GET", "POST"])
def workspace_mood_entries():
    claims = getattr(request, "auth_claims", None) or _extract_user_claims()
    if not claims:
        return _json_err("Sign in is required.", 401)

    if request.method == "GET":
        raw_patient_id = (request.args.get("patientId") or "").strip() or str(claims.get("sub") or "")
        with portal_db.get_connection() as conn:
            _ensure_workspace_tables(conn)
            resolved_id = _resolve_patient_id(conn, raw_patient_id)
            if not _authorize_patient_scope(conn, claims, resolved_id):
                return _json_err("You cannot access this student's mood entries.", 403)
            rows = conn.execute(
                """
                SELECT id, patient_id, mood, intensity, context_tags_json, note, created_at
                FROM workspace_mood_entries
                WHERE patient_id = ?
                ORDER BY created_at ASC
                """,
                (resolved_id,),
            ).fetchall()
        entries = []
        for row in rows:
            try:
                tags = json.loads(row["context_tags_json"] or "[]")
            except (TypeError, ValueError):
                tags = []
            entries.append({
                "id": row["id"],
                "patientId": row["patient_id"],
                "mood": row["mood"],
                "intensity": int(row["intensity"] or 3),
                "contextTags": tags if isinstance(tags, list) else [],
                "note": row["note"] or "",
                "createdAt": row["created_at"],
            })
        return jsonify({"ok": True, "entries": entries})

    body = request.get_json(silent=True) or {}
    raw_patient_id = str(body.get("patientId") or claims.get("sub") or "").strip()
    mood = str(body.get("mood") or "neutral").strip().lower()
    if not raw_patient_id:
        return _json_err("patientId is required.", 400)
    try:
        intensity = max(1, min(5, int(body.get("intensity", 3))))
    except (TypeError, ValueError):
        intensity = 3
    raw_tags = body.get("contextTags")
    tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
    note = str(body.get("note") or "").strip()
    entry_id = f"mood-{uuid.uuid4().hex[:8]}"
    created_at = _now_iso()

    with portal_db.get_connection() as conn:
        _ensure_workspace_tables(conn)
        resolved_id = _resolve_patient_id(conn, raw_patient_id)
        if claims.get("role") != "patient" or str(claims.get("sub")) != resolved_id:
            return _json_err("You can only log mood entries for your own student record.", 403)
        conn.execute(
            """
            INSERT INTO workspace_mood_entries
                (id, patient_id, mood, intensity, context_tags_json, note, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (entry_id, resolved_id, mood, intensity, json.dumps(tags), note, created_at),
        )
    return jsonify({
        "ok": True,
        "entry": {
            "id": entry_id,
            "patientId": resolved_id,
            "mood": mood,
            "intensity": intensity,
            "contextTags": tags,
            "note": note,
            "createdAt": created_at,
        },
    })
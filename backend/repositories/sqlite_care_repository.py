"""SQLite repository with consent-gated, pseudonymous care records."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid

from ..core.exceptions import ConsentRequiredError, CareValidationError


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteCareRepository:
    def __init__(self, database_path):
        self._uri = str(database_path) == ":memory:"
        self._keeper = None
        self.database_path = str(database_path)
        if self._uri:
            self.database_path = (
                f"file:mindcare-{uuid.uuid4().hex}?mode=memory&cache=shared"
            )
            self._keeper = sqlite3.connect(self.database_path, uri=True, timeout=10)
        else:
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(
            self.database_path, timeout=10, uri=self._uri
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self):
        with self._connection() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS patients (
                    patient_id TEXT PRIMARY KEY,
                    screening_consent INTEGER NOT NULL,
                    storage_consent INTEGER NOT NULL,
                    privacy_flags_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS counselors (
                    counselor_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS caseload_assignments (
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    counselor_id TEXT NOT NULL REFERENCES counselors(counselor_id),
                    active INTEGER NOT NULL DEFAULT 1,
                    assigned_at TEXT NOT NULL,
                    PRIMARY KEY (patient_id, counselor_id)
                );
                CREATE TABLE IF NOT EXISTS screening_records (
                    screening_id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    instrument TEXT NOT NULL,
                    total INTEGER NOT NULL,
                    maximum INTEGER NOT NULL,
                    band TEXT NOT NULL,
                    review_flag TEXT,
                    responses_json TEXT NOT NULL,
                    submitted_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS screening_patient_time
                    ON screening_records(patient_id, submitted_at);
                CREATE TABLE IF NOT EXISTS checkin_entries (
                    checkin_id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    entry_type TEXT NOT NULL CHECK(entry_type IN ('checkin', 'journal')),
                    mood_rating INTEGER,
                    note_text TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS checkin_patient_time
                    ON checkin_entries(patient_id, recorded_at);
                CREATE TABLE IF NOT EXISTS counselor_reviews (
                    review_id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    counselor_id TEXT NOT NULL REFERENCES counselors(counselor_id),
                    screening_id TEXT REFERENCES screening_records(screening_id),
                    note_text TEXT NOT NULL,
                    follow_up_status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS triage_queue (
                    screening_id TEXT PRIMARY KEY REFERENCES screening_records(screening_id),
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );
                """
            )

    def close(self):
        if self._keeper is not None:
            self._keeper.close()
            self._keeper = None

    @staticmethod
    def _json(value) -> str:
        return json.dumps(value, ensure_ascii=True, separators=(",", ":"))

    @staticmethod
    def _require_storage_consent(db, patient_id: str) -> None:
        row = db.execute(
            "SELECT storage_consent FROM patients WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()
        if row is None:
            raise CareValidationError("patient profile does not exist")
        if not row["storage_consent"]:
            raise ConsentRequiredError("storage consent is required")

    def create_patient(self, patient_id: str, *, screening_consent: bool,
                       storage_consent: bool, privacy_flags=None) -> dict:
        if not isinstance(patient_id, str) or not patient_id.strip():
            raise CareValidationError("patient_id must be a non-empty pseudonymous ID")
        if not isinstance(screening_consent, bool) or not isinstance(storage_consent, bool):
            raise CareValidationError("consent values must be boolean")
        if privacy_flags is not None and not isinstance(privacy_flags, dict):
            raise CareValidationError("privacy_flags must be an object")
        record = {
            "patient_id": patient_id.strip(),
            "screening_consent": bool(screening_consent),
            "storage_consent": bool(storage_consent),
            "privacy_flags": privacy_flags or {},
            "created_at": _now(),
        }
        with self._connection() as db:
            db.execute(
                """INSERT INTO patients
                (patient_id, screening_consent, storage_consent, privacy_flags_json, created_at)
                VALUES (?, ?, ?, ?, ?)""",
                (record["patient_id"], int(record["screening_consent"]),
                 int(record["storage_consent"]), self._json(record["privacy_flags"]),
                 record["created_at"]),
            )
        return record

    def get_patient(self, patient_id: str):
        with self._connection() as db:
            row = db.execute(
                "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "patient_id": row["patient_id"],
            "screening_consent": bool(row["screening_consent"]),
            "storage_consent": bool(row["storage_consent"]),
            "privacy_flags": json.loads(row["privacy_flags_json"]),
            "created_at": row["created_at"],
        }

    def update_patient_consent(self, patient_id: str, *,
                               screening_consent: bool,
                               storage_consent: bool) -> dict:
        if not isinstance(screening_consent, bool) or not isinstance(storage_consent, bool):
            raise CareValidationError("consent values must be boolean")
        with self._connection() as db:
            cursor = db.execute(
                """UPDATE patients SET screening_consent = ?, storage_consent = ?
                WHERE patient_id = ?""",
                (int(bool(screening_consent)), int(bool(storage_consent)), patient_id),
            )
            if cursor.rowcount != 1:
                raise CareValidationError("patient profile does not exist")
        return self.get_patient(patient_id)

    def create_counselor(self, counselor_id: str, display_name: str,
                         profile=None) -> dict:
        if (not isinstance(counselor_id, str) or not counselor_id.strip()
                or not isinstance(display_name, str) or not display_name.strip()):
            raise CareValidationError("counselor ID and display name are required")
        if profile is not None and not isinstance(profile, dict):
            raise CareValidationError("counselor profile must be an object")
        record = {
            "counselor_id": counselor_id,
            "display_name": display_name.strip(),
            "profile": profile or {},
            "created_at": _now(),
        }
        with self._connection() as db:
            db.execute(
                """INSERT INTO counselors
                (counselor_id, display_name, profile_json, created_at)
                VALUES (?, ?, ?, ?)""",
                (record["counselor_id"], record["display_name"],
                 self._json(record["profile"]), record["created_at"]),
            )
        return record

    def assign_counselor(self, patient_id: str, counselor_id: str) -> None:
        with self._connection() as db:
            db.execute(
                """INSERT INTO caseload_assignments
                (patient_id, counselor_id, assigned_at) VALUES (?, ?, ?)
                ON CONFLICT(patient_id, counselor_id) DO UPDATE SET active = 1""",
                (patient_id, counselor_id, _now()),
            )

    def get_counselor(self, counselor_id: str):
        with self._connection() as db:
            row = db.execute(
                "SELECT * FROM counselors WHERE counselor_id = ?", (counselor_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "counselor_id": row["counselor_id"],
            "display_name": row["display_name"],
            "profile": json.loads(row["profile_json"]),
            "created_at": row["created_at"],
        }

    def list_caseload(self, counselor_id: str) -> list:
        with self._connection() as db:
            rows = db.execute(
                """SELECT p.patient_id, p.screening_consent, p.storage_consent,
                    a.active, a.assigned_at
                FROM caseload_assignments a
                JOIN patients p ON p.patient_id = a.patient_id
                WHERE a.counselor_id = ? AND a.active = 1
                ORDER BY a.assigned_at""",
                (counselor_id,),
            ).fetchall()
        return [
            {
                **dict(row),
                "screening_consent": bool(row["screening_consent"]),
                "storage_consent": bool(row["storage_consent"]),
                "active": bool(row["active"]),
            }
            for row in rows
        ]

    def set_assignment_status(self, patient_id: str, counselor_id: str,
                              active: bool) -> None:
        with self._connection() as db:
            cursor = db.execute(
                """UPDATE caseload_assignments SET active = ?
                WHERE patient_id = ? AND counselor_id = ?""",
                (int(bool(active)), patient_id, counselor_id),
            )
            if cursor.rowcount != 1:
                raise CareValidationError("caseload assignment does not exist")

    def record_screening(self, patient_id: str, score: dict) -> dict:
        screening_id = str(uuid.uuid4())
        submitted_at = _now()
        with self._connection() as db:
            patient = db.execute(
                "SELECT screening_consent FROM patients WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
            if patient is None:
                raise CareValidationError("patient profile does not exist")
            if not patient["screening_consent"]:
                raise ConsentRequiredError("screening consent is required")
            self._require_storage_consent(db, patient_id)
            db.execute(
                """INSERT INTO screening_records
                (screening_id, patient_id, instrument, total, maximum, band,
                 review_flag, responses_json, submitted_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (screening_id, patient_id, score["instrument"], score["total"],
                 score["maximum"], score["band"], score.get("review_flag"),
                 self._json(score["responses"]), submitted_at),
            )
            if score.get("review_flag"):
                db.execute(
                    """INSERT INTO triage_queue
                    (screening_id, patient_id, reason, created_at)
                    VALUES (?, ?, ?, ?)""",
                    (screening_id, patient_id, score["review_flag"], submitted_at),
                )
        return {**score, "screening_id": screening_id, "submitted_at": submitted_at}

    def get_screening_history(self, patient_id: str, limit: int = 100) -> list:
        if limit < 1:
            raise CareValidationError("limit must be positive")
        with self._connection() as db:
            self._require_storage_consent(db, patient_id)
            rows = db.execute(
                """SELECT * FROM screening_records WHERE patient_id = ?
                ORDER BY submitted_at DESC LIMIT ?""", (patient_id, limit)
            ).fetchall()
        result = []
        for row in reversed(rows):
            item = dict(row)
            item["responses"] = json.loads(item.pop("responses_json"))
            result.append(item)
        return result

    def record_checkin(self, patient_id: str, *, entry_type: str,
                       note_text: str = "", mood_rating=None) -> dict:
        if entry_type not in ("checkin", "journal"):
            raise CareValidationError("entry_type must be checkin or journal")
        if mood_rating is not None and (
            isinstance(mood_rating, bool) or not isinstance(mood_rating, int)
            or mood_rating not in range(1, 6)
        ):
            raise CareValidationError("mood_rating must be an integer from 1 to 5")
        record = {
            "checkin_id": str(uuid.uuid4()),
            "patient_id": patient_id,
            "entry_type": entry_type,
            "mood_rating": mood_rating,
            "note_text": note_text,
            "recorded_at": _now(),
        }
        with self._connection() as db:
            self._require_storage_consent(db, patient_id)
            db.execute(
                """INSERT INTO checkin_entries
                (checkin_id, patient_id, entry_type, mood_rating, note_text, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                tuple(record[key] for key in (
                    "checkin_id", "patient_id", "entry_type", "mood_rating",
                    "note_text", "recorded_at"
                )),
            )
        return record

    def get_checkin_history(self, patient_id: str, limit: int = 100) -> list:
        if limit < 1:
            raise CareValidationError("limit must be positive")
        with self._connection() as db:
            self._require_storage_consent(db, patient_id)
            rows = db.execute(
                """SELECT * FROM checkin_entries WHERE patient_id = ?
                ORDER BY recorded_at DESC LIMIT ?""", (patient_id, limit)
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def get_reviews(self, counselor_id: str, patient_id: str) -> list:
        with self._connection() as db:
            self._require_storage_consent(db, patient_id)
            assigned = db.execute(
                """SELECT 1 FROM caseload_assignments
                WHERE patient_id = ? AND counselor_id = ? AND active = 1""",
                (patient_id, counselor_id),
            ).fetchone()
            if assigned is None:
                raise CareValidationError("counselor is not assigned to this patient")
            rows = db.execute(
                """SELECT * FROM counselor_reviews
                WHERE patient_id = ? AND counselor_id = ?
                ORDER BY created_at""",
                (patient_id, counselor_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_follow_up_status(self, counselor_id: str, review_id: str,
                                status: str) -> dict:
        allowed_statuses = {"pending", "scheduled", "completed", "not_required"}
        if status not in allowed_statuses:
            raise CareValidationError("unsupported follow-up status")
        with self._connection() as db:
            review = db.execute(
                """SELECT patient_id FROM counselor_reviews
                WHERE review_id = ? AND counselor_id = ?""",
                (review_id, counselor_id),
            ).fetchone()
            if review is None:
                raise CareValidationError("counselor review does not exist")
            assigned = db.execute(
                """SELECT 1 FROM caseload_assignments
                WHERE patient_id = ? AND counselor_id = ? AND active = 1""",
                (review["patient_id"], counselor_id),
            ).fetchone()
            if assigned is None:
                raise CareValidationError("counselor is not assigned to this patient")
            self._require_storage_consent(db, review["patient_id"])
            cursor = db.execute(
                """UPDATE counselor_reviews SET follow_up_status = ?
                WHERE review_id = ? AND counselor_id = ?""",
                (status, review_id, counselor_id),
            )
            if cursor.rowcount != 1:
                raise CareValidationError("counselor review does not exist")
            row = db.execute(
                "SELECT * FROM counselor_reviews WHERE review_id = ?", (review_id,)
            ).fetchone()
        return dict(row)

    def record_review(self, counselor_id: str, patient_id: str, note_text: str,
                      screening_id=None, follow_up_status="pending") -> dict:
        allowed_statuses = {"pending", "scheduled", "completed", "not_required"}
        if follow_up_status not in allowed_statuses:
            raise CareValidationError("unsupported follow-up status")
        review_id = str(uuid.uuid4())
        created_at = _now()
        with self._connection() as db:
            self._require_storage_consent(db, patient_id)
            assigned = db.execute(
                """SELECT 1 FROM caseload_assignments
                WHERE patient_id = ? AND counselor_id = ? AND active = 1""",
                (patient_id, counselor_id),
            ).fetchone()
            if assigned is None:
                raise CareValidationError("counselor is not assigned to this patient")
            if screening_id is not None:
                screening = db.execute(
                    """SELECT 1 FROM screening_records
                    WHERE screening_id = ? AND patient_id = ?""",
                    (screening_id, patient_id),
                ).fetchone()
                if screening is None:
                    raise CareValidationError(
                        "screening record does not belong to this patient"
                    )
            db.execute(
                """INSERT INTO counselor_reviews
                (review_id, patient_id, counselor_id, screening_id, note_text,
                 follow_up_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (review_id, patient_id, counselor_id, screening_id, note_text,
                 follow_up_status, created_at),
            )
        return {
            "review_id": review_id, "patient_id": patient_id,
            "counselor_id": counselor_id, "screening_id": screening_id,
            "note_text": note_text, "follow_up_status": follow_up_status,
            "created_at": created_at,
        }

    def get_triage_queue(self, counselor_id: str = None) -> list:
        query = """SELECT DISTINCT q.* FROM triage_queue q
            JOIN caseload_assignments a ON a.patient_id = q.patient_id
            WHERE q.status = 'pending' AND a.active = 1"""
        parameters = ()
        if counselor_id is not None:
            query += " AND a.counselor_id = ?"
            parameters = (counselor_id,)
        query += " ORDER BY q.created_at"
        with self._connection() as db:
            return [dict(row) for row in db.execute(query, parameters).fetchall()]

    def update_triage_status(self, counselor_id: str, screening_id: str,
                             status: str) -> None:
        if status not in {"pending", "reviewed", "closed"}:
            raise CareValidationError("unsupported triage status")
        with self._connection() as db:
            assigned = db.execute(
                """SELECT 1 FROM triage_queue q
                JOIN caseload_assignments a ON a.patient_id = q.patient_id
                WHERE q.screening_id = ? AND a.counselor_id = ? AND a.active = 1""",
                (screening_id, counselor_id),
            ).fetchone()
            if assigned is None:
                raise CareValidationError("triage item is not in this counselor's caseload")
            cursor = db.execute(
                "UPDATE triage_queue SET status = ? WHERE screening_id = ?",
                (status, screening_id),
            )
            if cursor.rowcount != 1:
                raise CareValidationError("triage item does not exist")

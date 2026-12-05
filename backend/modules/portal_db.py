"""SQLite storage for the MindCare portal."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from modules.fusion.forecaster import forecast_patient_trajectory


DB_PATH = Path(__file__).resolve().parents[2] / "accounts.db"


@contextmanager
def get_connection():
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_db():
    with get_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS portal_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL CHECK(role IN ('user', 'counselor')),
                specialization TEXT,
                city TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS counselor_connections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES portal_users(id),
                counselor_id INTEGER NOT NULL REFERENCES portal_users(id),
                status TEXT NOT NULL CHECK(status IN ('pending', 'active')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, counselor_id)
            );

            CREATE TABLE IF NOT EXISTS saved_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_id TEXT UNIQUE,
                user_id INTEGER NOT NULL REFERENCES portal_users(id),
                triage_level TEXT,
                summary_text TEXT,
                report_json TEXT NOT NULL,
                shared_with_counselor INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS user_emotion_baselines (
                user_id INTEGER PRIMARY KEY REFERENCES portal_users(id),
                label TEXT NOT NULL,
                emotion_probabilities_json TEXT NOT NULL,
                enrolled_at TEXT NOT NULL,
                embedding_json TEXT
            );

            CREATE TABLE IF NOT EXISTS student_emotion_baselines (
                student_id INTEGER PRIMARY KEY REFERENCES users(id),
                label TEXT NOT NULL,
                emotion_probabilities_json TEXT NOT NULL,
                enrolled_at TEXT NOT NULL,
                embedding_json TEXT
            );

            CREATE TABLE IF NOT EXISTS mood_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL REFERENCES users(id),
                recorded_at TEXT NOT NULL,
                source TEXT NOT NULL CHECK(source IN ('login_checkin', 'session')),
                dominant_emotion TEXT NOT NULL,
                probabilities_json TEXT NOT NULL,
                baseline_delta_json TEXT,
                visual_reliability REAL NOT NULL DEFAULT 0.0,
                masked_affect_flag INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS counseling_meetings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES portal_users(id),
                counselor_id INTEGER NOT NULL REFERENCES portal_users(id),
                scheduled_for TEXT NOT NULL,
                duration_min INTEGER NOT NULL,
                mode TEXT NOT NULL,
                topic TEXT,
                status TEXT NOT NULL CHECK(
                    status IN ('requested', 'confirmed', 'completed', 'cancelled')
                ),
                meeting_room_url TEXT,
                counselor_notes TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL CHECK(
                    role IN ('student', 'counsellor', 'admin')
                ),
                department TEXT,
                specialization TEXT,
                crisis_locked INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL REFERENCES users(id),
                counsellor_id INTEGER NOT NULL REFERENCES users(id),
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS clinical_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_id TEXT UNIQUE,
                student_id INTEGER NOT NULL REFERENCES users(id),
                risk_level INTEGER NOT NULL CHECK(risk_level BETWEEN 1 AND 8),
                stepped_care TEXT,
                summary_text TEXT,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS patient_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL REFERENCES users(id),
                risk_score REAL NOT NULL CHECK(risk_score BETWEEN 1 AND 8),
                source TEXT NOT NULL,
                details_json TEXT NOT NULL DEFAULT '{}',
                recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL REFERENCES users(id),
                counsellor_id INTEGER NOT NULL REFERENCES users(id),
                scheduled_for TEXT NOT NULL,
                mode TEXT NOT NULL,
                topic TEXT,
                status TEXT NOT NULL DEFAULT 'requested',
                counselor_notes TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS interventions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL REFERENCES users(id),
                counsellor_id INTEGER NOT NULL REFERENCES users(id),
                title TEXT NOT NULL,
                goal_text TEXT NOT NULL,
                milestone_status TEXT NOT NULL DEFAULT 'not_started',
                due_date TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS peer_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL REFERENCES users(id),
                content TEXT NOT NULL,
                flagged_crisis INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recipient_id INTEGER NOT NULL REFERENCES users(id),
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_assignments_current
                ON assignments(student_id, status, id);
            CREATE INDEX IF NOT EXISTS idx_reports_student
                ON clinical_reports(student_id, id);
            CREATE INDEX IF NOT EXISTS idx_telemetry_student_time
                ON patient_telemetry(student_id, recorded_at, id);
            CREATE INDEX IF NOT EXISTS idx_mood_history_student_time
                ON mood_history(student_id, recorded_at, id);
            CREATE INDEX IF NOT EXISTS idx_notifications_recipient
                ON notifications(recipient_id, is_read, id);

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
            """
        )

        # Ensure additive columns on workspace_users / workspace_screenings for existing DBs
        for alter_sql in (
            "ALTER TABLE workspace_users ADD COLUMN numeric_id INTEGER",
            "ALTER TABLE workspace_users ADD COLUMN department TEXT DEFAULT ''",
            "ALTER TABLE workspace_users ADD COLUMN semester TEXT DEFAULT ''",
            "ALTER TABLE workspace_users ADD COLUMN specialization TEXT DEFAULT ''",
            "ALTER TABLE workspace_users ADD COLUMN bio TEXT DEFAULT ''",
            "ALTER TABLE workspace_users ADD COLUMN available_slots_json TEXT DEFAULT '[]'",
            "ALTER TABLE workspace_screenings ADD COLUMN report_id TEXT",
            "ALTER TABLE notifications ADD COLUMN report_json TEXT",
            "ALTER TABLE workspace_alerts ADD COLUMN report_json TEXT",
        ):
            try:
                connection.execute(alter_sql)
            except sqlite3.OperationalError:
                pass

        for table_name in ("saved_reports", "clinical_reports"):
            columns = {
                row["name"]
                for row in connection.execute(
                    f"PRAGMA table_info({table_name})"
                ).fetchall()
            }
            if "report_id" not in columns:
                connection.execute(
                    f"ALTER TABLE {table_name} ADD COLUMN report_id TEXT"
                )
            rows = connection.execute(
                f"SELECT id FROM {table_name} WHERE report_id IS NULL"
            ).fetchall()
            for row in rows:
                connection.execute(
                    f"UPDATE {table_name} SET report_id = ? WHERE id = ?",
                    (str(uuid.uuid4()), row["id"]),
                )
            connection.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS "
                f"idx_{table_name}_report_id ON {table_name}(report_id)"
            )

        user_count = connection.execute(
            "SELECT COUNT(*) FROM portal_users"
        ).fetchone()[0]
        if user_count == 0:
            connection.executemany(
                """
                INSERT INTO portal_users (name, email, role, specialization, city)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        "Ayesha Khan",
                        "ayesha.khan@mindcare.demo",
                        "counselor",
                        "Student wellbeing",
                        "Islamabad",
                    ),
                    (
                        "Hamza Ali",
                        "hamza.ali@mindcare.demo",
                        "counselor",
                        "Stress management",
                        "Lahore",
                    ),
                    (
                        "Demo Student",
                        "student@mindcare.demo",
                        "user",
                        None,
                        "Islamabad",
                    ),
                ],
            )
        # Idempotently ensure the base campus counsellor exists in portal_users.
        connection.execute(
            """
            INSERT OR IGNORE INTO portal_users (name, email, role, specialization, city)
            VALUES ('Base Campus Counsellor', 'counsellor@mindcare.edu.pk', 'counselor',
                    'Base Campus Counsellor (STF-101)', 'Islamabad')
            """
        )
        connection.executemany(
            """
            INSERT OR IGNORE INTO users (
                name, email, role, department, specialization
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    "MindCare Support",
                    "mindcare@support",
                    "counsellor",
                    "FAST-NUCES Islamabad",
                    "Crisis & Student Wellbeing",
                ),
                (
                    "MindCare Admin",
                    "admin@fast.edu.pk",
                    "admin",
                    "FAST-NUCES Islamabad",
                    None,
                ),
                (
                    "Ayesha Khan",
                    "ayesha.khan@fast.edu.pk",
                    "counsellor",
                    "FAST-NUCES Islamabad",
                    "Student wellbeing",
                ),
                (
                    "Hamza Ali",
                    "hamza.ali@fast.edu.pk",
                    "counsellor",
                    "FAST-NUCES Islamabad",
                    "Stress management",
                ),
                (
                    "Demo Student 1",
                    "student1@fast.edu.pk",
                    "student",
                    "FAST-NUCES Islamabad",
                    None,
                ),
                (
                    "Demo Student 2",
                    "student2@fast.edu.pk",
                    "student",
                    "FAST-NUCES Islamabad",
                    None,
                ),
                (
                    "Base Campus Counsellor",
                    "counsellor@mindcare.edu.pk",
                    "counsellor",
                    "FAST-NUCES Islamabad",
                    "Base Campus Counsellor (STF-101)",
                ),
            ],
        )
        demo_trajectories = {
            "student1@fast.edu.pk": (2.0, 2.5, 3.0, 3.5, 4.0, 4.5),
            "student2@fast.edu.pk": (5.0, 4.5, 4.0, 3.5, 3.0, 3.0),
        }
        now = datetime.now(timezone.utc)
        for email, risk_points in demo_trajectories.items():
            student = connection.execute(
                "SELECT id FROM users WHERE email = ? AND role = 'student'",
                (email,),
            ).fetchone()
            if student is None:
                continue
            has_telemetry = connection.execute(
                "SELECT 1 FROM patient_telemetry WHERE student_id = ? LIMIT 1",
                (student["id"],),
            ).fetchone()
            if has_telemetry:
                continue
            connection.executemany(
                """
                INSERT INTO patient_telemetry (
                    student_id, risk_score, source, details_json, recorded_at
                ) VALUES (?, ?, 'demo_seed', '{}', ?)
                """,
                [
                    (
                        student["id"],
                        risk,
                        (now - timedelta(days=len(risk_points) - index - 1))
                        .isoformat(),
                    )
                    for index, risk in enumerate(risk_points)
                ],
            )

        # Idempotent unified workspace cohort seed (matches server/db.ts IDs & numeric_id mappings)
        now_iso = now.isoformat()
        slots_ayesha = json.dumps([
            (now + timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0).isoformat(),
            (now + timedelta(days=1)).replace(hour=14, minute=0, second=0, microsecond=0).isoformat(),
            (now + timedelta(days=2)).replace(hour=11, minute=0, second=0, microsecond=0).isoformat(),
        ])
        slots_bilal = json.dumps([
            (now + timedelta(days=1)).replace(hour=11, minute=0, second=0, microsecond=0).isoformat(),
            (now + timedelta(days=2)).replace(hour=10, minute=0, second=0, microsecond=0).isoformat(),
        ])
        connection.executemany(
            """
            INSERT OR IGNORE INTO workspace_users (
                id, numeric_id, name, email, staff_id, role, assigned_counsellor_id,
                language_pref, department, semester, specialization, bio, available_slots_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    "counsellor-ayesha", 1, "Dr. Ayesha Tariq", "ayesha.tariq@mindcare.edu.pk",
                    "STF-101", "counsellor", None, "en", "Student Counselling Cell", "",
                    "CBT, Academic Burnout & Bilingual Screening",
                    "Clinical psychologist supporting undergraduate and graduate students with evidence-informed CBT, sleep regulation, and exam anxiety.",
                    slots_ayesha, now_iso,
                ),
                (
                    "counsellor-bilal", 2, "Mr. Bilal Siddiqui", "bilal.siddiqui@mindcare.edu.pk",
                    "STF-102", "counsellor", None, "ur", "Student Counselling Cell", "",
                    "Crisis Triage, Adjustment & Resilience Therapy",
                    "Counselling psychologist specializing in acute emotional distress, family transition stress, and Urdu/Roman-Urdu supportive therapy.",
                    slots_bilal, now_iso,
                ),
                (
                    "student-zainab", 4, "Zainab Raza", "zainab.raza@nu.edu.pk",
                    None, "patient", "counsellor-ayesha", "roman_ur", "Computer Science", "Semester 6",
                    "", "", "[]", now_iso,
                ),
                (
                    "student-hamza", 5, "Hamza Tariq", "hamza.tariq@nu.edu.pk",
                    None, "patient", "counsellor-ayesha", "ur", "Electrical Engineering", "Semester 4",
                    "", "", "[]", now_iso,
                ),
                (
                    "student-sara", 6, "Sara Mahmood", "sara.mahmood@nu.edu.pk",
                    None, "patient", "counsellor-bilal", "en", "Software Engineering", "Semester 8",
                    "", "", "[]", now_iso,
                ),
            ],
        )


def save_neutral_baseline(user_id, emotion_probabilities, embedding=None):
    """Create or replace a user's neutral-expression baseline."""
    enrolled_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO user_emotion_baselines (
                user_id, label, emotion_probabilities_json, enrolled_at, embedding_json
            ) VALUES (?, 'neutral', ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                label = excluded.label,
                emotion_probabilities_json = excluded.emotion_probabilities_json,
                enrolled_at = excluded.enrolled_at,
                embedding_json = excluded.embedding_json
            """,
            (
                user_id,
                json.dumps(emotion_probabilities, ensure_ascii=False),
                enrolled_at,
                json.dumps(embedding, ensure_ascii=False) if embedding is not None else None,
            ),
        )
    return {
        "label": "neutral",
        "emotion_probabilities": emotion_probabilities,
        "enrolled_at": enrolled_at,
        "embedding": embedding,
    }


def get_neutral_baseline(user_id):
    """Return a user's neutral-expression baseline, if one has been enrolled."""
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT label, emotion_probabilities_json, enrolled_at, embedding_json
            FROM user_emotion_baselines
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "label": row["label"],
        "emotion_probabilities": json.loads(row["emotion_probabilities_json"]),
        "enrolled_at": row["enrolled_at"],
        "embedding": json.loads(row["embedding_json"]) if row["embedding_json"] else None,
    }


def save_student_neutral_baseline(student_id, emotion_probabilities, embedding=None):
    """Create or replace a neutral-expression baseline for a workspace student."""
    enrolled_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        student = connection.execute(
            "SELECT 1 FROM users WHERE id = ? AND role = 'student'",
            (student_id,),
        ).fetchone()
        if student is None:
            raise ValueError("student_id does not identify a student.")
        connection.execute(
            """
            INSERT INTO student_emotion_baselines (
                student_id, label, emotion_probabilities_json, enrolled_at, embedding_json
            ) VALUES (?, 'neutral', ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                label = excluded.label,
                emotion_probabilities_json = excluded.emotion_probabilities_json,
                enrolled_at = excluded.enrolled_at,
                embedding_json = excluded.embedding_json
            """,
            (
                student_id,
                json.dumps(emotion_probabilities, ensure_ascii=False),
                enrolled_at,
                json.dumps(embedding, ensure_ascii=False) if embedding is not None else None,
            ),
        )
    return {
        "label": "neutral",
        "emotion_probabilities": emotion_probabilities,
        "enrolled_at": enrolled_at,
        "embedding": embedding,
    }


def get_student_neutral_baseline(student_id):
    """Return a workspace student's neutral-expression baseline, if enrolled."""
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT label, emotion_probabilities_json, enrolled_at, embedding_json
            FROM student_emotion_baselines
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "label": row["label"],
        "emotion_probabilities": json.loads(row["emotion_probabilities_json"]),
        "enrolled_at": row["enrolled_at"],
        "embedding": json.loads(row["embedding_json"]) if row["embedding_json"] else None,
    }


def record_mood_history(
    student_id,
    source,
    dominant_emotion,
    probabilities,
    baseline_delta=None,
    visual_reliability=0.0,
    masked_affect_flag=False,
    recorded_at=None,
):
    """Append one guarded visual observation to a student's longitudinal mood history."""
    if isinstance(student_id, bool) or not isinstance(student_id, int):
        raise ValueError("student_id must be an integer.")
    if source not in ("login_checkin", "session"):
        raise ValueError("source must be 'login_checkin' or 'session'.")
    if not isinstance(dominant_emotion, str) or not dominant_emotion.strip():
        raise ValueError("dominant_emotion must be a non-empty string.")
    if not isinstance(probabilities, dict) or not probabilities:
        raise ValueError("probabilities must be a non-empty object.")
    try:
        reliability = float(visual_reliability)
    except (TypeError, ValueError):
        raise ValueError("visual_reliability must be between 0 and 1.")
    if not 0.0 <= reliability <= 1.0:
        raise ValueError("visual_reliability must be between 0 and 1.")
    timestamp = recorded_at or datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        student = connection.execute(
            "SELECT 1 FROM users WHERE id = ? AND role = 'student'",
            (student_id,),
        ).fetchone()
        if student is None:
            raise ValueError("student_id does not identify a student.")
        cursor = connection.execute(
            """
            INSERT INTO mood_history (
                student_id, recorded_at, source, dominant_emotion, probabilities_json,
                baseline_delta_json, visual_reliability, masked_affect_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                timestamp,
                source,
                dominant_emotion.strip().lower(),
                json.dumps(probabilities, ensure_ascii=False),
                json.dumps(baseline_delta, ensure_ascii=False) if baseline_delta is not None else None,
                reliability,
                int(bool(masked_affect_flag)),
            ),
        )
        return int(cursor.lastrowid)


def get_mood_history(student_id, limit=100):
    """Return recent mood observations in chronological order for a verified student."""
    bounded_limit = max(1, min(int(limit), 500))
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, student_id, recorded_at, source, dominant_emotion,
                   probabilities_json, baseline_delta_json, visual_reliability,
                   masked_affect_flag
            FROM mood_history
            WHERE student_id = ?
            ORDER BY recorded_at DESC, id DESC
            LIMIT ?
            """,
            (student_id, bounded_limit),
        ).fetchall()
    records = []
    for row in reversed(rows):
        records.append({
            "id": row["id"],
            "student_id": row["student_id"],
            "recorded_at": row["recorded_at"],
            "source": row["source"],
            "dominant_emotion": row["dominant_emotion"],
            "probabilities": json.loads(row["probabilities_json"]),
            "baseline_delta": json.loads(row["baseline_delta_json"]) if row["baseline_delta_json"] else None,
            "visual_reliability": row["visual_reliability"],
            "masked_affect_flag": bool(row["masked_affect_flag"]),
        })
    return records


def record_telemetry(student_id, risk_score, source, details=None, recorded_at=None):
    """Persist one dated behavioral-indicator score for a known student."""
    if isinstance(student_id, bool) or not isinstance(student_id, int):
        raise ValueError("student_id must be an integer.")
    if isinstance(risk_score, bool) or not isinstance(risk_score, (int, float)):
        raise ValueError("risk_score must be numeric.")
    if not 1 <= risk_score <= 8:
        raise ValueError("risk_score must be between 1 and 8.")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string.")
    details_json = json.dumps(details or {}, ensure_ascii=False)
    timestamp = recorded_at or datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        student = connection.execute(
            "SELECT 1 FROM users WHERE id = ? AND role = 'student'",
            (student_id,),
        ).fetchone()
        if student is None:
            raise ValueError("student_id does not identify a student.")
        cursor = connection.execute(
            """
            INSERT INTO patient_telemetry (
                student_id, risk_score, source, details_json, recorded_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (student_id, float(risk_score), source.strip(), details_json, timestamp),
        )
        return cursor.lastrowid


def get_student_trajectory(student_id):
    """Return a student's chronological telemetry history and forecast."""
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT risk_score, source, details_json, recorded_at
            FROM patient_telemetry
            WHERE student_id = ?
            ORDER BY recorded_at, id
            """,
            (student_id,),
        ).fetchall()
    history = [
        {
            "risk_score": row["risk_score"],
            "source": row["source"],
            "details": json.loads(row["details_json"]),
            "recorded_at": row["recorded_at"],
        }
        for row in rows
    ]
    return {
        "history": history,
        "forecast": forecast_patient_trajectory(history),
    }


def get_default_counsellor_id(connection):
    """Return the base campus counsellor's users.id, with a safe fallback.

    The base counsellor is ``counsellor@mindcare.edu.pk`` (staff id ``STF-101``).
    Falls back to the first counsellor when the base row is missing.
    """
    row = connection.execute(
        "SELECT id FROM users WHERE LOWER(email) = 'counsellor@mindcare.edu.pk' "
        "AND role = 'counsellor' LIMIT 1"
    ).fetchone()
    if row is None:
        row = connection.execute(
            "SELECT id FROM users WHERE role = 'counsellor' ORDER BY id LIMIT 1"
        ).fetchone()
    return row["id"] if row is not None else None


initialize_db()

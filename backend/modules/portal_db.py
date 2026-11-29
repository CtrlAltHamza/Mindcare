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
            CREATE INDEX IF NOT EXISTS idx_notifications_recipient
                ON notifications(recipient_id, is_read, id);
            """
        )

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
        connection.executemany(
            """
            INSERT OR IGNORE INTO users (
                name, email, role, department, specialization
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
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


initialize_db()

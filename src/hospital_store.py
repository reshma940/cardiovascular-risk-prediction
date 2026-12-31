"""Local development-only storage for synthetic patient records."""

from contextlib import contextmanager
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Generator
from uuid import uuid4

import config as C


# The app has no sign-in: every record belongs to this built-in owner, which
# satisfies the schema's foreign keys and has no usable password.
LOCAL_USER = "local"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY COLLATE NOCASE,
    role TEXT NOT NULL CHECK (role IN ('doctor', 'administrator')),
    password_salt TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    date_of_birth TEXT NOT NULL,
    sex TEXT NOT NULL CHECK (sex IN ('Female', 'Male', 'Other', 'Unknown')),
    contact TEXT NOT NULL DEFAULT '',
    medical_history TEXT NOT NULL DEFAULT '',
    previous_cvd TEXT NOT NULL CHECK (previous_cvd IN ('Yes', 'No', 'Unknown')),
    diabetes TEXT NOT NULL CHECK (diabetes IN ('Yes', 'No', 'Unknown')),
    hypertension TEXT NOT NULL CHECK (hypertension IN ('Yes', 'No', 'Unknown')),
    smoking_history TEXT NOT NULL CHECK (smoking_history IN ('Never', 'Former', 'Current', 'Unknown')),
    medications TEXT NOT NULL DEFAULT '',
    registered_at TEXT NOT NULL,
    registered_by TEXT NOT NULL REFERENCES users(username)
);
CREATE INDEX IF NOT EXISTS idx_patients_owner_name
    ON patients(registered_by, full_name);
CREATE TABLE IF NOT EXISTS assessments (
    assessment_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
    model_inputs_json TEXT NOT NULL,
    output_json TEXT NOT NULL,
    model_fingerprint TEXT NOT NULL,
    assessed_at TEXT NOT NULL,
    assessed_by TEXT NOT NULL REFERENCES users(username)
);
CREATE INDEX IF NOT EXISTS idx_assessments_patient_time
    ON assessments(patient_id, assessed_at DESC);
"""


@contextmanager
def _connection(database_path: str | Path | None = None) -> Generator[sqlite3.Connection, None, None]:
    path = Path(database_path) if database_path is not None else C.HOSPITAL_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database_path: str | Path | None = None) -> None:
    with _connection(database_path) as connection:
        connection.executescript(_SCHEMA)
        connection.execute(
            """
            INSERT OR IGNORE INTO users
                (username, role, password_salt, password_hash, is_active, created_at)
            VALUES (?, 'doctor', '', '', 0, ?)
            """,
            (LOCAL_USER, datetime.now(timezone.utc).isoformat()),
        )


def calculate_age(date_of_birth: str, today: date | None = None) -> int:
    birth_date = date.fromisoformat(date_of_birth)
    current_date = today or date.today()
    if birth_date > current_date:
        raise ValueError("Date of birth cannot be in the future.")
    return current_date.year - birth_date.year - (
        (current_date.month, current_date.day) < (birth_date.month, birth_date.day)
    )


def register_patient(
    patient: dict,
    registered_by: str,
    database_path: str | Path | None = None,
) -> str:
    full_name = str(patient.get("full_name", "")).strip()
    if not full_name or len(full_name) > 200:
        raise ValueError("Patient name is required and must be 200 characters or fewer.")
    date_of_birth = str(patient.get("date_of_birth", ""))
    age = calculate_age(date_of_birth)
    if age > 120:
        raise ValueError("Date of birth is outside the supported registration range.")
    sex = patient.get("sex")
    if sex not in {"Female", "Male", "Other", "Unknown"}:
        raise ValueError("Choose a valid patient sex value.")
    smoking_history = patient.get("smoking_history")
    if smoking_history not in {"Never", "Former", "Current", "Unknown"}:
        raise ValueError("Choose a valid smoking history.")
    history_flags = {
        name: patient.get(name, "Unknown")
        for name in ("previous_cvd", "diabetes", "hypertension")
    }
    if any(value not in {"Yes", "No", "Unknown"} for value in history_flags.values()):
        raise ValueError("Choose Yes, No or Unknown for each medical history item.")
    patient_id = str(uuid4())
    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO patients (
                patient_id, full_name, date_of_birth, sex, contact, medical_history,
                previous_cvd, diabetes, hypertension, smoking_history, medications,
                registered_at, registered_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                full_name,
                date_of_birth,
                sex,
                str(patient.get("contact", "")).strip(),
                str(patient.get("medical_history", "")).strip(),
                history_flags["previous_cvd"],
                history_flags["diabetes"],
                history_flags["hypertension"],
                smoking_history,
                str(patient.get("medications", "")).strip(),
                datetime.now(timezone.utc).isoformat(),
                registered_by,
            ),
        )
    return patient_id


def list_patients(
    registered_by: str,
    search: str = "",
    database_path: str | Path | None = None,
) -> list[dict]:
    initialize_database(database_path)
    query = """
        SELECT patient_id, full_name, date_of_birth, sex, contact, medical_history,
               previous_cvd, diabetes, hypertension, smoking_history, medications,
               registered_at, registered_by
        FROM patients WHERE registered_by = ?
    """
    parameters: list[str] = [registered_by]
    search = search.strip()
    if search:
        query += " AND (full_name LIKE ? OR patient_id LIKE ?)"
        parameters.extend((f"%{search}%", f"%{search}%"))
    query += " ORDER BY registered_at DESC"
    with _connection(database_path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    patients = [dict(row) for row in rows]
    for patient in patients:
        patient["age"] = calculate_age(patient["date_of_birth"])
    return patients


def get_patient(
    patient_id: str,
    registered_by: str,
    database_path: str | Path | None = None,
) -> dict | None:
    patients = list_patients(registered_by, database_path=database_path)
    return next((patient for patient in patients if patient["patient_id"] == patient_id), None)


def get_latest_assessment(
    patient_id: str,
    assessed_by: str,
    database_path: str | Path | None = None,
) -> dict | None:
    with _connection(database_path) as connection:
        row = connection.execute(
            """
            SELECT a.model_inputs_json, a.output_json, a.model_fingerprint, a.assessed_at
            FROM assessments AS a
            JOIN patients AS p ON p.patient_id = a.patient_id
            WHERE a.patient_id = ? AND p.registered_by = ? AND a.assessed_by = ?
            ORDER BY a.assessed_at DESC LIMIT 1
            """,
            (patient_id, assessed_by, assessed_by),
        ).fetchone()
    if row is None:
        return None
    return {
        "values": json.loads(row["model_inputs_json"]),
        "output": json.loads(row["output_json"]),
        "model_fingerprint": row["model_fingerprint"],
        "assessed_at": row["assessed_at"],
    }


def save_assessment(
    patient_id: str,
    assessed_by: str,
    model_inputs: dict,
    output: dict,
    database_path: str | Path | None = None,
) -> str:
    model_path = C.MODELS / "best.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    model_fingerprint = hashlib.sha256(model_path.read_bytes()).hexdigest()
    assessment_id = str(uuid4())
    with _connection(database_path) as connection:
        owner = connection.execute(
            "SELECT registered_by FROM patients WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()
        if owner is None or owner["registered_by"] != assessed_by:
            raise PermissionError("Patient record is unavailable.")
        connection.execute(
            """
            INSERT INTO assessments (
                assessment_id, patient_id, model_inputs_json, output_json,
                model_fingerprint, assessed_at, assessed_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                assessment_id,
                patient_id,
                json.dumps(model_inputs, allow_nan=False),
                json.dumps(output, allow_nan=False),
                model_fingerprint,
                str(output["assessed_at"]),
                assessed_by,
            ),
        )
    return assessment_id


def dashboard_counts(
    username: str,
    database_path: str | Path | None = None,
) -> dict[str, int]:
    initialize_database(database_path)
    with _connection(database_path) as connection:
        patients = connection.execute(
            "SELECT COUNT(*) FROM patients WHERE registered_by = ?", (username,)
        ).fetchone()[0]
        assessments = connection.execute(
            "SELECT COUNT(*) FROM assessments WHERE assessed_by = ?", (username,)
        ).fetchone()[0]
    return {"patients": int(patients), "assessments": int(assessments)}

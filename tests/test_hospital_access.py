import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.hospital_store import (
    LOCAL_USER,
    dashboard_counts,
    get_latest_assessment,
    initialize_database,
    list_patients,
    register_patient,
    save_assessment,
)


class PatientStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "cardiox_test.sqlite3"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_local_workspace_can_register_patients_without_accounts(self):
        initialize_database(self.database_path)
        initialize_database(self.database_path)
        register_patient(
            {
                "full_name": "Synthetic Test Patient",
                "date_of_birth": "1980-04-20",
                "sex": "Female",
                "smoking_history": "Unknown",
            },
            LOCAL_USER,
            self.database_path,
        )

        self.assertEqual(len(list_patients(LOCAL_USER, database_path=self.database_path)), 1)
        self.assertEqual(
            dashboard_counts(LOCAL_USER, self.database_path),
            {"patients": 1, "assessments": 0},
        )

    def test_patient_registration_rejects_future_birth_dates(self):
        with self.assertRaisesRegex(ValueError, "future"):
            register_patient(
                {
                    "full_name": "Synthetic Test Patient",
                    "date_of_birth": "2999-01-01",
                    "sex": "Female",
                    "smoking_history": "Unknown",
                },
                LOCAL_USER,
                self.database_path,
            )

    def test_assessments_persist_inputs_and_output(self):
        initialize_database(self.database_path)
        patient_id = register_patient(
            {
                "full_name": "Synthetic Test Patient",
                "date_of_birth": "1980-04-20",
                "sex": "Female",
                "smoking_history": "Unknown",
            },
            LOCAL_USER,
            self.database_path,
        )
        inputs = {"age": 46, "sex": 0, "_context": {"HbA1c": None}}
        output = {"probability": 0.4, "assessed_at": "2026-01-01T00:00:00+00:00"}
        model_directory = Path(self.temporary_directory.name) / "models"
        model_directory.mkdir()
        (model_directory / "best.joblib").write_bytes(b"test model artifact")

        with patch("src.hospital_store.C.MODELS", model_directory):
            assessment_id = save_assessment(
                patient_id,
                LOCAL_USER,
                inputs,
                output,
                self.database_path,
            )
        latest = get_latest_assessment(patient_id, LOCAL_USER, self.database_path)

        self.assertTrue(assessment_id)
        self.assertEqual(latest["values"], inputs)
        self.assertEqual(latest["output"], output)
        self.assertEqual(len(latest["model_fingerprint"]), 64)


if __name__ == "__main__":
    unittest.main()

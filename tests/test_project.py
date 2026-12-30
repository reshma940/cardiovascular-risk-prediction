import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np, pandas as pd
import config as C
from src import preprocessing as P
from src.visualizations import (
    animated_blood_flow_figure,
    cardiac_blood_flow_figure,
    feature_relationship_scatter,
    heart_anatomy_figure,
    patient_feature_scatter,
)
from src.anatomy_gallery import (
    ANATOMY_GALLERY_ITEMS,
    ANATOMY_IMAGE_DIR,
    ANATOMY_LICENSE_URL,
    ANATOMY_SOURCE_SECTIONS,
    CORONARY_NARROWING_IMAGE,
)
from src.prediction import (
    educational_precautions,
    predict,
    predict_severity,
    severity_class_guidance,
)
from dataset_intelligence import describe_dataset

class T(unittest.TestCase):
    def test_bands(self):
        self.assertEqual([C.risk_category(p) for p in (.1, .5, .9)], ["Low", "Moderate", "High"])

    def test_configured_band_boundaries(self):
        self.assertEqual(
            [C.risk_category(p) for p in (.329, .33, .659, .66)],
            ["Low", "Moderate", "Moderate", "High"],
        )

    def test_model_output_precautions_match_category_and_reject_unknown(self):
        low = educational_precautions("Low")
        moderate = educational_precautions("Moderate")
        high = educational_precautions("High")

        self.assertIn("does not rule out", low[0])
        self.assertIn("Discuss this model output", moderate[0])
        self.assertIn("clinical review", high[0])
        with self.assertRaisesRegex(ValueError, "Unknown model output category"):
            educational_precautions("Unknown")

    def test_prediction_returns_the_binary_model_class(self):
        class FakeModel:
            def predict_proba(self, _row):
                return np.array([[0.15, 0.85]])

            def predict(self, _row):
                return np.array([1])

        patient_values = {feature: 0 for feature in C.FEATURES}
        with patch(
            "src.prediction.joblib.load",
            return_value={"model": FakeModel(), "name": "Test model"},
        ):
            result = predict(patient_values)

        self.assertEqual(result["predicted_class"], 1)
        self.assertEqual(result["category"], "High")
        self.assertEqual(result["probability"], 0.85)

    def test_prediction_rejects_missing_patient_values(self):
        patient_values = {feature: 0 for feature in C.FEATURES}
        patient_values["age"] = None
        with self.assertRaisesRegex(ValueError, "Missing features: \\['age'\\]"):
            predict(patient_values)

    def test_severity_loader_preserves_original_cleveland_labels(self):
        dataframe = pd.DataFrame({
            feature: range(5)
            for feature in C.FEATURES
        })
        dataframe["num"] = range(5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "heart.csv"
            dataframe.to_csv(path, index=False)
            _, severity_labels = P.load_severity(path)
            _, binary_labels = P.load(path)

        self.assertEqual(severity_labels.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(binary_labels.tolist(), [0, 1, 1, 1, 1])

    def test_severity_prediction_returns_highest_cleveland_class(self):
        class FakeModel:
            def predict_proba(self, _row):
                return np.array([[0.05, 0.1, 0.2, 0.55, 0.1]])

        patient_values = {feature: 0 for feature in C.FEATURES}
        artifact = {
            "model": FakeModel(),
            "name": "Test severity model",
            "classes": [0, 1, 2, 3, 4],
            "class_counts": {"0": 164, "1": 55, "2": 36, "3": 35, "4": 13},
            "holdout_macro_f1": 0.34,
        }
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "severity_best.joblib"
            model_path.touch()
            with patch("src.prediction.C.MODELS", Path(directory)):
                with patch("src.prediction.joblib.load", return_value=artifact):
                    result = predict_severity(patient_values)

        self.assertEqual(result["class"], 3)
        self.assertEqual(result["probability"], 0.55)
        self.assertEqual(result["holdout_macro_f1"], 0.34)

    def test_severity_class_guidance_avoids_clinical_stage_claims(self):
        self.assertIn("does not rule out", severity_class_guidance(0))
        self.assertIn("not a clinically validated disease stage", severity_class_guidance(3))
        with self.assertRaisesRegex(ValueError, "Unknown Cleveland severity class"):
            severity_class_guidance(5)

    def test_imputer_fits_training_only(self):
        r = np.random.default_rng(0)
        X = pd.DataFrame(r.integers(0, 3, (40, 13)).astype(float), columns=C.FEATURES)
        X.iloc[0, 0] = np.nan
        pre = P.preprocessor().fit(X[:30])
        med = pre.named_transformers_["num"]["impute"].statistics_[0]
        self.assertEqual(med, X[:30]["age"].median())
        self.assertFalse(np.isnan(np.asarray(pre.transform(X[30:]), dtype=float)).any())

    def test_dataset_overview_uses_observed_values_and_handles_missing_target(self):
        dataframe = pd.DataFrame({"age": [50, 50, None], "label": [0, 0, 1]})
        details = describe_dataset(dataframe, "num")
        self.assertEqual(details["records"], 3)
        self.assertEqual(details["columns"], 2)
        self.assertEqual(details["feature_count"], 2)
        self.assertEqual(details["missing_values"], 1)
        self.assertEqual(details["duplicate_records"], 1)
        self.assertFalse(details["target_available"])
        self.assertEqual(details["numeric_summary"].loc["age", "count"], 2)

    def test_3d_charts_use_provided_records_and_actual_labels(self):
        dataframe = pd.DataFrame({
            "age": [45, 70],
            "chol": [180, 260],
            "trestbps": [120, 150],
            "thalach": [160, 110],
            "num": [0, 2],
        })
        patient_figure = patient_feature_scatter(dataframe, "num")
        feature_figure = feature_relationship_scatter(
            dataframe,
            ("age", "chol", "trestbps"),
            "num",
        )
        self.assertTrue(all(trace.type == "scatter3d" for trace in patient_figure.data))
        self.assertTrue(all(trace.type == "scatter3d" for trace in feature_figure.data))
        self.assertEqual(sum(len(trace.x) for trace in patient_figure.data), 2)

    def test_3d_patient_chart_reports_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "chol"):
            patient_feature_scatter(pd.DataFrame({"age": [50]}), "num")

    def test_interactive_heart_anatomy_includes_required_labels(self):
        figure = heart_anatomy_figure()
        chart_labels = " ".join(
            str(label).replace("<br>", " ").lower()
            for trace in figure.data
            if trace.type == "scatter3d" and "text" in (trace.mode or "")
            for label in trace.text
        )
        required_labels = (
            "right atrium",
            "left atrium",
            "right ventricle",
            "left ventricle",
        )
        labeled_structures = {
            "Aorta",
            "Pulmonary artery",
            "Coronary arteries",
            "Tricuspid valve",
            "Pulmonary valve",
            "Mitral valve",
            "Aortic valve",
        }
        figure_names = {trace.name for trace in figure.data}

        self.assertTrue(any(trace.type == "mesh3d" for trace in figure.data))
        self.assertTrue(any(trace.type == "surface" for trace in figure.data))
        self.assertTrue(any(trace.type == "scatter3d" for trace in figure.data))
        self.assertTrue(labeled_structures.issubset(figure_names))
        for label in required_labels:
            self.assertIn(label, chart_labels)

    def test_interactive_heart_anatomy_highlights_selected_structure(self):
        figure = heart_anatomy_figure(highlight_structure="Aorta")
        traces_by_name = {trace.name: trace for trace in figure.data}

        self.assertEqual(traces_by_name["Aorta"].opacity, 1.0)
        self.assertEqual(traces_by_name["Pulmonary artery"].opacity, 0.2)
        self.assertEqual(traces_by_name["Right atrium"].opacity, 0.2)

    def test_cardiac_flow_visualizations_show_labeled_and_animated_paths(self):
        anatomy_figure = cardiac_blood_flow_figure("Right atrium")
        node_trace = anatomy_figure.data[-1]
        node_sizes = dict(zip(node_trace.text, node_trace.marker.size))
        animated_figure = animated_blood_flow_figure()

        self.assertIn("Right atrium", node_trace.text)
        self.assertIn("Left ventricle", node_trace.text)
        self.assertEqual(node_sizes["Right atrium"], 16)
        self.assertEqual(node_sizes["Left ventricle"], 9)
        self.assertEqual(len(animated_figure.frames), 6)
        self.assertEqual(len(animated_figure.data), 5)

    def test_anatomy_gallery_has_12_cardiovascular_panel_images(self):
        image_names = [item[1] for item in ANATOMY_GALLERY_ITEMS]
        titles = {item[0] for item in ANATOMY_GALLERY_ITEMS}
        source_sections = {item[3] for item in ANATOMY_GALLERY_ITEMS}
        available_sources = {title for title, _ in ANATOMY_SOURCE_SECTIONS}
        expected_titles = {
            "Cardiovascular System Overview",
            "External Heart Anatomy",
            "Internal Heart Anatomy",
            "Heart Valves",
            "Coronary and Major Heart Vessels",
            "Cardiac Conduction System",
            "ECG Lead Placement",
            "ECG Waveform",
            "Cardiac Cycle",
            "ECG and Cardiac Cycle",
            "Artery and Vein Structure",
            "Capillary Bed",
        }

        self.assertEqual(len(ANATOMY_GALLERY_ITEMS), 12)
        self.assertEqual(len(set(image_names)), 12)
        self.assertTrue(
            all((ANATOMY_IMAGE_DIR / name).is_file() for name in image_names)
        )
        self.assertTrue(CORONARY_NARROWING_IMAGE.is_file())
        self.assertEqual(titles, expected_titles)
        self.assertTrue(source_sections.issubset(available_sources))
        self.assertTrue(
            all(url.startswith("https://openstax.org/") for _, url in ANATOMY_SOURCE_SECTIONS)
        )
        self.assertEqual(
            ANATOMY_LICENSE_URL,
            "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        )

if __name__ == "__main__":
    unittest.main()

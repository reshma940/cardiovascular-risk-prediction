import unittest
import numpy as np, pandas as pd
import config as C
from src import preprocessing as P
from dataset_intelligence import describe_dataset

class T(unittest.TestCase):
    def test_bands(self):
        self.assertEqual([C.risk_category(p) for p in (.1, .5, .9)], ["Low", "Moderate", "High"])

    def test_configured_band_boundaries(self):
        self.assertEqual(
            [C.risk_category(p) for p in (.329, .33, .659, .66)],
            ["Low", "Moderate", "Moderate", "High"],
        )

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

if __name__ == "__main__":
    unittest.main()

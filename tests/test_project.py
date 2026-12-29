import unittest
import numpy as np, pandas as pd
import config as C
from src import preprocessing as P

class T(unittest.TestCase):
    def test_bands(self):
        self.assertEqual([C.risk_category(p) for p in (.1, .5, .9)], ["Low", "Moderate", "High"])

    def test_imputer_fits_training_only(self):
        r = np.random.default_rng(0)
        X = pd.DataFrame(r.integers(0, 3, (40, 13)).astype(float), columns=C.FEATURES)
        X.iloc[0, 0] = np.nan
        pre = P.preprocessor().fit(X[:30])
        med = pre.named_transformers_["num"]["impute"].statistics_[0]
        self.assertEqual(med, X[:30]["age"].median())
        self.assertFalse(np.isnan(np.asarray(pre.transform(X[30:]), dtype=float)).any())

if __name__ == "__main__":
    unittest.main()

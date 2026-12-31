from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"/"heart.csv"
MODELS = ROOT/"models"
RESULTS = ROOT/"reports"/"evaluation_results"
HOSPITAL_DB = Path(os.environ.get(
    "CARDIOX_DB_PATH",
    str(ROOT / "data" / "cardiox_dev.sqlite3"),
))
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
SEED = 42
LOW_RISK_MAX_PROBABILITY = 0.33
MODERATE_RISK_MAX_PROBABILITY = 0.66
DATASET_TARGET_COLUMN = "num"
FEATURES = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]
CATEGORICAL = ["sex","cp","fbs","restecg","exang","slope","thal"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
LABELS = {"age":"Age (years)","sex":"Sex","cp":"Chest pain type","trestbps":"Resting BP (mm Hg)",
 "chol":"Serum cholesterol (mg/dl)","fbs":"Fasting blood sugar > 120 mg/dl","restecg":"Resting ECG",
 "thalach":"Max heart rate","exang":"Exercise-induced angina","oldpeak":"ST depression",
 "slope":"ST slope","ca":"Major vessels (0-3)","thal":"Thallium test"}
def risk_category(p):
    """Academic model-output bands, not clinically validated thresholds."""
    return (
        "Low" if p < LOW_RISK_MAX_PROBABILITY
        else "Moderate" if p < MODERATE_RISK_MAX_PROBABILITY
        else "High"
    )

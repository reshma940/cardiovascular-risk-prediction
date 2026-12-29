import joblib, pandas as pd
import config as C

def predict(values: dict):
    missing = set(C.FEATURES) - set(values)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    row = pd.DataFrame([values])[C.FEATURES]
    b = joblib.load(C.MODELS/"best.joblib")
    p = float(b["model"].predict_proba(row)[0, 1])
    return {"probability": p, "category": C.risk_category(p), "model": b["name"], "row": row}

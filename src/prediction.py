import joblib, pandas as pd
import config as C


_MODEL_OUTPUT_PRECAUTIONS = {
    "Low": (
        "A low model-output category does not rule out cardiovascular disease.",
        "Continue routine check-ups and discuss new or concerning symptoms with a qualified healthcare professional.",
    ),
    "Moderate": (
        "Discuss this model output and your cardiovascular factors with a qualified healthcare professional.",
        "Ask a professional whether any further evaluation is appropriate for you.",
    ),
    "High": (
        "Arrange a clinical review to interpret this model output alongside your history, symptoms, and test results.",
        "Do not start, stop, or change medicines based on this model output.",
    ),
}


def _patient_row(values: dict) -> pd.DataFrame:
    missing = [
        feature
        for feature in C.FEATURES
        if feature not in values or pd.isna(values[feature])
    ]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    return pd.DataFrame([values])[C.FEATURES]


def educational_precautions(category: str) -> tuple[str, ...]:
    try:
        return _MODEL_OUTPUT_PRECAUTIONS[category]
    except KeyError as error:
        raise ValueError(f"Unknown model output category: {category}") from error


def predict(values: dict):
    row = _patient_row(values)
    b = joblib.load(C.MODELS/"best.joblib")
    p = float(b["model"].predict_proba(row)[0, 1])
    predicted_class = int(b["model"].predict(row)[0])
    return {
        "probability": p,
        "category": C.risk_category(p),
        "predicted_class": predicted_class,
        "model": b["name"],
        "row": row,
    }


def severity_model_available() -> bool:
    return (C.MODELS / "severity_best.joblib").is_file()


def predict_severity(values: dict):
    row = _patient_row(values)
    model_path = C.MODELS / "severity_best.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            "Cleveland severity-class model not found. Run "
            "python -m src.train --severity-only first."
        )
    artifact = joblib.load(model_path)
    probabilities = artifact["model"].predict_proba(row)[0]
    classes = artifact["classes"]
    if len(probabilities) != len(classes):
        raise ValueError(
            "Severity model class list does not match its probability output."
        )

    best_index = max(range(len(classes)), key=lambda index: probabilities[index])
    return {
        "class": int(classes[best_index]),
        "probability": float(probabilities[best_index]),
        "model": artifact["name"],
        "class_counts": artifact["class_counts"],
        "holdout_macro_f1": float(artifact["holdout_macro_f1"]),
    }


def severity_class_guidance(class_label: int) -> str:
    if class_label not in range(5):
        raise ValueError(f"Unknown Cleveland severity class: {class_label}")
    if class_label == 0:
        return (
            "Class 0 is the Cleveland dataset's no-disease label. It does not "
            "rule out disease; seek professional evaluation for symptoms or concerns."
        )
    return (
        f"Class {class_label} is a research model estimate from the Cleveland "
        "dataset, not a clinically validated disease stage. Have it reviewed "
        "by a qualified healthcare professional; do not change treatment "
        "based on this model output."
    )

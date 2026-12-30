from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve

from src.preprocessing import load, split


def precision_recall_figure(dataset_path, model_directory, metrics_path):
    """Recreate precision-recall curves on the project's existing holdout split."""
    metrics_file = Path(metrics_path)
    if not metrics_file.is_file():
        raise FileNotFoundError(f"Model metrics file not found: {metrics_file}")

    metrics = pd.read_csv(metrics_file)
    if "Model" not in metrics:
        raise ValueError("The metrics file has no 'Model' column.")

    features, labels = load(dataset_path)
    _, test_features, _, test_labels = split(features, labels)
    if test_labels.nunique() != 2:
        raise ValueError("Precision-recall analysis requires both target classes in the holdout split.")

    figure = go.Figure()
    missing_models = []
    model_directory = Path(model_directory)
    for model_name in metrics["Model"].dropna().astype(str):
        artifact_name = model_name.lower().replace(" ", "_") + ".joblib"
        artifact_path = model_directory / artifact_name
        if not artifact_path.is_file():
            missing_models.append(model_name)
            continue

        model = joblib.load(artifact_path)
        if not hasattr(model, "predict_proba"):
            missing_models.append(model_name)
            continue

        probabilities = model.predict_proba(test_features)[:, 1]
        precision, recall, _ = precision_recall_curve(test_labels, probabilities)
        figure.add_trace(go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=model_name,
        ))

    if not figure.data:
        raise FileNotFoundError("No compatible trained model artifacts were found for PR analysis.")

    figure.update_layout(
        title="Precision–recall curves · existing holdout split",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis={"range": [0, 1], "gridcolor": "#294152"},
        yaxis={"range": [0, 1.02], "gridcolor": "#294152"},
        template="plotly_dark",
        paper_bgcolor="#0b1926",
        plot_bgcolor="#0b1926",
        font={"color": "#e7eef6", "family": "Inter, sans-serif"},
        height=460,
        margin={"l": 30, "r": 20, "t": 60, "b": 35},
    )
    return figure, missing_models, len(test_labels)

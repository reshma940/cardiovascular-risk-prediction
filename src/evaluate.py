import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)
import config as C

def save(name):
    plt.tight_layout(); plt.savefig(C.RESULTS/name, dpi=150); plt.close()

def evaluate(models, X, y, info):
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    rows, reports = [], []
    _, roc = plt.subplots(figsize=(7, 5))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (name, m) in zip(axes.flat, models.items()):
        pred, prob = m.predict(X), m.predict_proba(X)[:, 1]
        rows.append({"Model": name, "CV ROC-AUC": info["cv_auc"][name], "Accuracy": accuracy_score(y, pred),
                     "Precision": precision_score(y, pred, zero_division=0), "Recall": recall_score(y, pred),
                     "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, prob)})
        reports.append(f"== {name} ==\n{classification_report(y, pred, zero_division=0)}")
        ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, colorbar=False); ax.set_title(name)
        RocCurveDisplay.from_predictions(y, prob, name=name, ax=roc)
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    plt.figure(fig.number); save("confusion_matrices.png")
    plt.figure(roc.figure.number); roc.plot([0, 1], [0, 1], "k--"); save("roc_curves.png")
    df = pd.DataFrame(rows).round(3)
    df.to_csv(C.RESULTS/"metrics.csv", index=False)
    df.set_index("Model").plot.bar(figsize=(9, 5), ylim=(0, 1.15), rot=15).legend(ncol=3); save("model_comparison.png")
    plt.figure(figsize=(5, 3.5))
    sns.barplot(x=["No disease", "Disease"], y=[info["negative"], info["positive"]]); save("class_distribution.png")
    (C.RESULTS/"classification_reports.txt").write_text("\n".join(reports))
    (C.RESULTS/"summary.json").write_text(json.dumps(info, indent=2))
    return df

import argparse
import json
import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
import config as C
from src import preprocessing as P
from src.evaluate import evaluate

def estimators(multiclass=False, num_classes=None):
    s = C.SEED
    m = {"Logistic Regression": LogisticRegression(max_iter=2000),
         "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=s),
         "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=s),
         "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=2, random_state=s)}
    try:
        from xgboost import XGBClassifier
        if multiclass:
            if num_classes is None:
                raise ValueError("num_classes is required for multiclass XGBoost.")
            m["XGBoost"] = XGBClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=2,
                random_state=s,
                objective="multi:softprob",
                num_class=num_classes,
                eval_metric="mlogloss",
            )
        else:
            m["XGBoost"] = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=2, random_state=s, eval_metric="logloss")
    except Exception as e:
        print("XGBoost skipped:", e)
    return m


def train_severity(path=None):
    X, y = P.load_severity(path)
    class_labels = list(range(5))
    if sorted(int(label) for label in y.unique()) != class_labels:
        raise ValueError(
            "Severity training requires all original Cleveland target classes 0 through 4."
        )

    Xtr, Xte, ytr, yte = P.split(X, y)
    cv_splits = min(5, int(ytr.value_counts().min()))
    if cv_splits < 2:
        raise ValueError(
            "Each Cleveland target class needs at least two training examples "
            "for stratified severity validation."
        )

    cv = StratifiedKFold(cv_splits, shuffle=True, random_state=C.SEED)
    models, scores = {}, {}
    for name, estimator in estimators(multiclass=True, num_classes=len(class_labels)).items():
        pipeline = Pipeline([("prep", P.preprocessor()), ("model", estimator)])
        scores[name] = float(
            cross_val_score(
                pipeline,
                Xtr,
                ytr,
                cv=cv,
                scoring="f1_macro",
                error_score="raise",
            ).mean()
        )
        models[name] = pipeline.fit(Xtr, ytr)

    best = max(scores, key=scores.get)
    predictions = models[best].predict(Xte)
    report = classification_report(
        yte,
        predictions,
        labels=class_labels,
        target_names=[f"Cleveland class {label}" for label in class_labels],
        output_dict=True,
        zero_division=0,
    )
    info = {
        "target": "Cleveland num labels 0-4; research-only severity classes",
        "rows": int(len(y)),
        "class_counts": {
            str(label): int(y.value_counts().get(label, 0))
            for label in class_labels
        },
        "best_model": best,
        "cv_macro_f1": scores,
        "holdout_accuracy": float(accuracy_score(yte, predictions)),
        "holdout_balanced_accuracy": float(balanced_accuracy_score(yte, predictions)),
        "holdout_macro_f1": float(f1_score(yte, predictions, average="macro")),
        "holdout_confusion_matrix": confusion_matrix(
            yte,
            predictions,
            labels=class_labels,
        ).tolist(),
        "holdout_classification_report": report,
        "clinical_use": False,
    }
    C.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": models[best],
            "name": best,
            "classes": class_labels,
            "target": "Cleveland num labels 0-4",
            "class_counts": info["class_counts"],
            "holdout_macro_f1": info["holdout_macro_f1"],
        },
        C.MODELS / "severity_best.joblib",
    )
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "severity_evaluation.json").write_text(json.dumps(info, indent=2))
    print("Cleveland severity-class model:", best)
    return info


def main(path=None):
    X, y = P.load(path)
    Xtr, Xte, ytr, yte = P.split(X, y)
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    models, scores = {}, {}
    C.MODELS.mkdir(exist_ok=True)
    for name, est in estimators().items():
        pipe = Pipeline([("prep", P.preprocessor()), ("model", est)])
        scores[name] = float(cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc").mean())
        models[name] = pipe.fit(Xtr, ytr)
        joblib.dump(pipe, C.MODELS/f"{name.lower().replace(' ','_')}.joblib")
    best = max(scores, key=scores.get)  # chosen on training folds only, never on the test set
    joblib.dump({"model": models[best], "name": best,
                 "background": Xtr.fillna(Xtr.median()).sample(min(60, len(Xtr)), random_state=C.SEED)},
                C.MODELS/"best.joblib")
    info = {"rows": len(X), "train": len(Xtr), "test": len(Xte), "positive": int(y.sum()),
            "negative": int((y == 0).sum()), "missing": int(X.isna().sum().sum()), "best": best, "cv_auc": scores}
    evaluate(models, Xte, yte, info)
    from src.explainability import global_plot
    global_plot(Xte)
    print("Best model:", best)
    train_severity(path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--severity-only",
        action="store_true",
        help="Train the separate Cleveland 0-4 severity-class model without replacing the binary model.",
    )
    arguments = parser.parse_args()
    if arguments.severity_only:
        train_severity()
    else:
        main()

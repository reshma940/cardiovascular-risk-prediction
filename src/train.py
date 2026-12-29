import json, joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
import config as C
from src import preprocessing as P
from src.evaluate import evaluate

def estimators():
    s = C.SEED
    m = {"Logistic Regression": LogisticRegression(max_iter=2000),
         "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=s),
         "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=s),
         "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=2, random_state=s)}
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=2, random_state=s, eval_metric="logloss")
    except Exception as e:
        print("XGBoost skipped:", e)
    return m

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

if __name__ == "__main__":
    main()

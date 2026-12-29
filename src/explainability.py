import joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
import config as C

def explain(rows):
    """SHAP values for P(disease) on the original 13 features; works for any model."""
    import shap
    b = joblib.load(C.MODELS/"best.joblib")
    f = lambda a: b["model"].predict_proba(pd.DataFrame(a, columns=C.FEATURES))[:, 1]
    ex = shap.Explainer(f, b["background"].astype(float), algorithm="permutation", seed=C.SEED,
                        feature_names=C.FEATURES)
    return ex(rows.astype(float))

def global_plot(X):
    try:
        import shap
        values = explain(X.fillna(X.median()))
        shap.plots.beeswarm(values, max_display=13, show=False)
        plt.tight_layout(); plt.savefig(C.RESULTS/"shap_global.png", dpi=150); plt.close()
    except ImportError:
        print("SHAP not installed: global plot skipped")

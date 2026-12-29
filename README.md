# Explainable Ensemble Learning for Cardiovascular Risk
Academic research prototype. **Not for medical diagnosis.**

## Dashboard features
The Streamlit dashboard includes model-output risk bands (configured in `config.py`),
per-input SHAP explanations with optional browser speech, a dataset intelligence view
computed from `data/heart.csv`, and general cardiovascular awareness and education.
The model-output bands are academic thresholds, not clinical risk thresholds. Speech
uses the browser's built-in speech synthesis and requires an explicit Play action.
Education pages are not personalized medical advice; seek emergency care for possible
emergency symptoms.

## Run (Python 3.11 or 3.12, internet needed on first run)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m unittest discover -s tests
    python -m src.train              # downloads data, trains, saves models and graphs
    python build_reports.py          # puts your real results into the DOCX and PPTX
    streamlit run app.py

## Dataset
UCI Heart Disease, Cleveland (CC BY 4.0), https://doi.org/10.24432/C52P4X
If the download fails, get `processed.cleveland.data` from that page and save it as `data/heart.csv`
with this first line:
`age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,num`

## Screenshots (save in assets/)
Capture: Home; Dataset; Predict form; result with SHAP waterfall; Model performance.
Use Win+Shift+S (Windows) or Cmd+Shift+4 (macOS).

XGBoost on macOS may need `brew install libomp`; training skips it if unavailable.
Load only `.joblib` files you created yourself.

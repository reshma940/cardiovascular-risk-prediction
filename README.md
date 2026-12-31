# Explainable Multi-Model Learning for Cardiovascular Risk
Academic research prototype. **Not for medical diagnosis.**

## Dashboard features
The Streamlit dashboard includes model-output risk bands (configured in `config.py`),
per-input SHAP explanations with optional browser speech, a dataset intelligence view
computed from `data/heart.csv`, general cardiovascular awareness and education,
an educational 12-view cardiovascular anatomy gallery, clickable 3D heart-flow
exploration, animated circulation, and a clearly labeled digital-twin concept
explorer (not a patient-specific AI model), plus holdout precision-recall analysis,
CSV exports, and Phase 1 locally persisted assessment records for registered test
patients.
The model-output bands are academic thresholds, not clinical risk thresholds. Speech
uses the browser's built-in speech synthesis and requires an explicit Play action.
Education pages are not personalized medical advice; seek emergency care for possible
emergency symptoms.
The dashboard voice assistant reads the latest prediction aloud with Play, Stop, and
Replay controls; it is not a conversational chatbot and does not use microphone input.

## CARDIOX Hospital Edition — Phase 1 (development only)
Phase 1 adds patient registration/search and saved manual assessments in a local SQLite database. The
doctor's inputs use the exact 13 features and categorical codes already expected by
the trained model; HbA1c, triglycerides, and other optional context are stored
separately and do not affect its prediction. Existing trained model files are kept.

This is not a production hospital system. The local SQLite database is not encrypted,
the model is not clinically validated or calibrated, and there is no sign-in,
access control, or audit/security program: anyone who can open the app can see every
saved record. Use only
synthetic or de-identified data; do not enter real patient information.

After installing requirements and activating the project virtual environment, run:

    streamlit run app.py

The app opens directly on the dashboard. The development database path can be
overridden with `CARDIOX_DB_PATH`. PostgreSQL, FastAPI, FHIR connections, production
encryption, patient history/review workflows, and regulatory readiness are deferred
to later phases.

The Overview page uses a responsive three-column dashboard layout. It shows
patient-entered model inputs and the latest output after an assessment; before the
first assessment, it shows an unassessed state rather than invented patient values.
The project trains Logistic Regression, Decision Tree, Random Forest, Gradient
Boosting, K-Nearest Neighbors, Support Vector Machine and XGBoost binary classifiers.
It selects the best one by cross-validated ROC-AUC for prediction and adds a separate
research-only Cleveland 0-4 severity classifier. These outputs are not validated
clinical risk thresholds or diagnoses. The 13 model attributes are entered live in
the prediction form and required before assessment; optional contextual fields are
not model inputs. The Cleveland CSV is historical training data, not a live patient
feed.
An **All project modules** launcher below the dashboard lists every project page.
The anatomy selector embeds interactive Sketchfab models for the heart, lungs, and
brain, so an internet connection is required to load and rotate those models. Model
and preview-image creator/license attribution is recorded in `assets/README.txt`.

The cardiovascular anatomy gallery and educational condition comparison use
cropped diagrams from OpenStax *Anatomy & Physiology 2e*, sections 1.2, 19.1,
19.2, 19.3, 20.1, and 20.2.
The source and license links are also shown in the gallery. Images are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Run (Python 3.11 or 3.12, internet needed on first run)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m unittest discover -s tests
    python -m src.train              # trains and compares the binary classifiers
    python build_reports.py          # puts your real results into the DOCX and PPTX
    streamlit run app.py

On Windows, run these commands from the `cardiovascular-risk-prediction` project
folder (the folder containing `app.py`); running Streamlit from its parent folder
will not find the entrypoint.

## Dataset
UCI Heart Disease, Cleveland (CC BY 4.0), https://doi.org/10.24432/C52P4X
The existing `data/heart.csv` is available to reviewers from the Dataset Intelligence
page using its CSV download button. This is historical public research data, not live
hospital data or newly entered patient records.
If the download fails, get `processed.cleveland.data` from that page and save it as `data/heart.csv`
with this first line:
`age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,num`

## Screenshots (save in assets/)
Capture: Home; Dataset; Predict form; result with SHAP waterfall; Model performance.
Use Win+Shift+S (Windows) or Cmd+Shift+4 (macOS).

Load only `.joblib` files you created yourself.

# Explainable Ensemble Learning for Cardiovascular Risk
Academic research prototype. **Not for medical diagnosis.**

## Dashboard features
The Streamlit dashboard includes model-output risk bands (configured in `config.py`),
per-input SHAP explanations with optional browser speech, a dataset intelligence view
computed from `data/heart.csv`, general cardiovascular awareness and education,
an educational 12-view cardiovascular anatomy gallery, clickable 3D heart-flow
exploration, animated circulation, and a clearly labeled digital-twin concept
explorer (not a patient-specific AI model), plus holdout precision-recall analysis,
CSV exports, and browser-session-only prediction history.
The model-output bands are academic thresholds, not clinical risk thresholds. Speech
uses the browser's built-in speech synthesis and requires an explicit Play action.
Education pages are not personalized medical advice; seek emergency care for possible
emergency symptoms.
The dashboard voice assistant reads the latest prediction aloud with Play, Stop, and
Replay controls; it is not a conversational chatbot and does not use microphone input.

The Overview page uses a responsive three-column dashboard layout. It shows
patient-entered model inputs and the latest output after an assessment; before the
first assessment, it shows an unassessed state rather than invented patient values.
The existing binary classifier predicts the Cleveland dataset target (`num = 0`
versus `num > 0`) and shows Low/Moderate/High probability bands. A separate model
uses the original Cleveland labels 0-4 as research severity classes. These classes
are not validated clinical disease stages, clinical risk thresholds, or a diagnosis;
the model is not validated for screening or early detection, and the most uncommon
class has limited training examples. The 13 model attributes are required before
prediction; optional contextual fields are not used by either model.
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
    python -m src.train              # trains binary and separate Cleveland 0-4 models
    python -m src.train --severity-only  # retrains only the 0-4 model; preserves binary model
    python build_reports.py          # puts your real results into the DOCX and PPTX
    streamlit run app.py

On Windows, run these commands from the `cardiovascular-risk-prediction` project
folder (the folder containing `app.py`); running Streamlit from its parent folder
will not find the entrypoint.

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

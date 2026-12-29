
import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import config as C

from src.explainability import explain
from src.prediction import predict


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CardioXAI | Cardiovascular AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

DISCLAIMER = (
    "Academic research prototype only. "
    "This application does not diagnose disease or replace professional medical advice."
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background: #10243a;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

[data-testid="stSidebar"] .stRadio label {
    font-size: 15px;
    font-weight: 500;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #142c45;
    margin-bottom: 5px;
}

.subtitle {
    color: #718096;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #18344e;
    margin-top: 15px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e4ebf3;
    box-shadow: 0 3px 12px rgba(20,44,69,0.04);
    min-height: 125px;
}

.card-label {
    color: #718096;
    font-size: 13px;
    font-weight: 600;
}

.card-value {
    color: #15334e;
    font-size: 26px;
    font-weight: 800;
    margin-top: 10px;
}

.card-description {
    color: #8493a5;
    font-size: 12px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #087e8b;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 24px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #066572;
    color: white;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e4ebf3;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stForm"] {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e4ebf3;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🫀 CardioXAI")
    st.caption("Intelligent Cardiovascular Risk Research")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard",
            "Dataset Information",
            "Risk Prediction",
            "Model Performance",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### Research Information")
    st.caption("Explainable Ensemble Learning")
    st.caption("Machine Learning + SHAP")

    st.divider()

    st.warning(DISCLAIMER)


# --------------------------------------------------
# CHECK MODEL
# --------------------------------------------------

if not (C.MODELS / "best.joblib").exists():
    st.error("Trained model not found.")
    st.info("Please run: python -m src.train")
    st.stop()

info = json.loads(
    (C.RESULTS / "summary.json").read_text()
)


def show_image(name):
    path = C.RESULTS / name

    if path.exists():
        st.image(str(path), use_container_width=True)


def section_heading(title, description=None):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )

    if description:
        st.caption(description)


def metric_card(label, value, description):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="card-label">{label}</div>
            <div class="card-value">{value}</div>
            <div class="card-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Cardiovascular AI Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explainable Ensemble Learning for Early Detection of Cardiovascular Risk'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Welcome to CardioXAI")

    st.write(
        "An academic machine learning research application "
        "designed to analyse cardiovascular-related health attributes, "
        "compare predictive models and explain their predictions using SHAP."
    )

    st.divider()

    section_heading("Project Overview")

    a, b, c = st.columns(3)

    with a:
        metric_card(
            "Dataset Records",
            str(info["rows"]),
            "Available dataset observations"
        )

    with b:
        metric_card(
            "Input Features",
            str(len(C.FEATURES)),
            "Features used by the trained model"
        )

    with c:
        metric_card(
            "Selected Model",
            str(info["best"]),
            "Best model according to training evaluation"
        )

    st.write("")

    section_heading("What can you do?")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### 🩺 Cardiovascular Risk Prediction")
            st.write(
                "Enter available health attributes and "
                "obtain a model-generated research prediction."
            )

        with st.container(border=True):
            st.markdown("### 📊 Model Performance")
            st.write(
                "Explore classification metrics, ROC curves "
                "and confusion matrices."
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 🧠 Explainable AI")
            st.write(
                "Understand how individual input features "
                "influence the model's prediction using SHAP."
            )

        with st.container(border=True):
            st.markdown("### 📁 Dataset Analysis")
            st.write(
                "Explore dataset features and class distribution."
            )

    st.info(DISCLAIMER)


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

elif page == "Dataset Information":

    st.markdown(
        '<div class="main-title">Dataset Information</div>',
        unsafe_allow_html=True
    )

    st.caption("Understanding the dataset used for model training.")

    section_heading("Dataset Details")

    st.write(
        "**Dataset:** UCI Heart Disease – Cleveland subset"
    )

    st.write(
        "**Target:** Presence of heart disease (num > 0)"
    )

    st.write(
        "**Purpose:** Classification of cardiovascular-related "
        "disease status using the available dataset features."
    )

    st.divider()

    section_heading("Clinical Features")

    feature_data = pd.DataFrame({
        "Feature": C.FEATURES,
        "Description": [
            C.LABELS[f] for f in C.FEATURES
        ]
    })

    st.dataframe(
        feature_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    section_heading("Dataset Class Distribution")

    show_image("class_distribution.png")


# --------------------------------------------------
# RISK PREDICTION
# --------------------------------------------------

elif page == "Risk Prediction":

    st.markdown(
        '<div class="main-title">Cardiovascular Assessment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Enter the available clinical attributes for a model-based assessment.'
        '</div>',
        unsafe_allow_html=True
    )

    choices = {
        "sex": {
            "Female": 0,
            "Male": 1
        },

        "cp": {
            "Typical angina": 1,
            "Atypical angina": 2,
            "Non-anginal pain": 3,
            "Asymptomatic": 4
        },

        "fbs": {
            "No": 0,
            "Yes": 1
        },

        "restecg": {
            "Normal": 0,
            "ST-T abnormality": 1,
            "LV hypertrophy": 2
        },

        "exang": {
            "No": 0,
            "Yes": 1
        },

        "slope": {
            "Upsloping": 1,
            "Flat": 2,
            "Downsloping": 3
        },

        "thal": {
            "Normal": 3,
            "Fixed defect": 6,
            "Reversible defect": 7
        }
    }

    ranges = {
        "age": (29, 77, 54),
        "trestbps": (90, 200, 130),
        "chol": (120, 570, 240),
        "thalach": (70, 205, 150),
        "oldpeak": (0.0, 6.2, 1.0),
        "ca": (0, 3, 0)
    }

    section_heading(
        "Health Information",
        "Provide the input values required by your existing trained model."
    )

    with st.form("cardiovascular_form"):

        values = {}

        cols = st.columns(3)

        for i, feature in enumerate(C.FEATURES):

            with cols[i % 3]:

                if feature in choices:

                    selected = st.selectbox(
                        C.LABELS[feature],
                        list(choices[feature].keys()),
                        key=f"input_{feature}"
                    )

                    values[feature] = choices[feature][selected]

                else:

                    low, high, default = ranges[feature]

                    values[feature] = st.number_input(
                        C.LABELS[feature],
                        min_value=low,
                        max_value=high,
                        value=default,
                        key=f"input_{feature}"
                    )

        st.divider()

        submitted = st.form_submit_button(
            "🫀 Analyse Cardiovascular Risk",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:

            with st.spinner("Analysing health attributes..."):

                result = predict(values)

            st.divider()

            section_heading("Prediction Results")

            result_col, probability_col = st.columns(2)

            with result_col:

                st.markdown("### Model output")

                st.subheader(
                    f"{result['category']} category"
                )

            with probability_col:

                st.metric(
                    "Model-estimated probability",
                    f"{result['probability']:.1%}"
                )

            st.progress(
                float(result["probability"])
            )

            st.caption(
                "This is a model output, not a clinically validated "
                "personal heart attack risk estimate."
            )

            st.divider()

            section_heading(
                "Explainable AI – SHAP Analysis",
                "Understanding the contribution of individual input features."
            )

            with st.spinner("Generating SHAP explanation..."):

                shap_values = explain(result["row"])[0]

            import shap

            fig, ax = plt.subplots(figsize=(10, 6))

            plt.sca(ax)

            shap.plots.waterfall(
                shap_values,
                max_display=13,
                show=False
            )

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

            st.divider()

            section_heading("Important Prediction Features")

            top_features = sorted(
                zip(C.FEATURES, shap_values.values),
                key=lambda x: abs(x[1]),
                reverse=True
            )[:5]

            for feature, score in top_features:

                direction = (
                    "increased"
                    if score > 0
                    else "decreased"
                )

                st.write(
                    f"**{C.LABELS[feature]}:** "
                    f"{direction} the model output "
                    f"by {abs(score) * 100:.2f} percentage points "
                    f"(SHAP contribution)."
                )

            st.caption(
                "SHAP describes model behaviour, not medical cause and effect."
            )

            st.info(DISCLAIMER)

        except Exception as error:

            st.error(
                "Unable to complete the prediction."
            )

            st.exception(error)


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.markdown(
        '<div class="main-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Evaluation and comparison of trained machine learning models."
    )

    section_heading("Evaluation Metrics")

    metrics_path = C.RESULTS / "metrics.csv"

    if metrics_path.exists():

        metrics = pd.read_csv(metrics_path)

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning("Model metrics file not found.")

    st.divider()

    section_heading("Model Comparison")
    show_image("model_comparison.png")

    section_heading("ROC Curve Analysis")
    show_image("roc_curves.png")

    section_heading("Confusion Matrices")
    show_image("confusion_matrices.png")

    section_heading("Global SHAP Feature Importance")
    show_image("shap_global.png")

    report_path = C.RESULTS / "classification_reports.txt"

    if report_path.exists():

        with st.expander("View Detailed Classification Reports"):

            st.code(
                report_path.read_text(),
                language="text"
            )


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About CardioXAI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        "### Explainable Ensemble Learning for Early Detection of Cardiovascular Risk"
    )

    st.write(
        "This project explores machine learning and ensemble-learning "
        "techniques for cardiovascular-related classification using "
        "structured health datasets."
    )

    st.divider()

    section_heading("Project Technologies")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Streamlit",
            "Pandas",
            "Scikit-learn",
            "XGBoost",
            "SHAP",
            "Matplotlib"
        ],

        "Purpose": [
            "Programming language",
            "Web application interface",
            "Data processing",
            "Machine learning",
            "Advanced ensemble learning",
            "Explainable AI",
            "Data visualization"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    section_heading("Research Limitations")

    st.markdown("""
    - The current implementation uses the Cleveland heart disease dataset.
    - Dataset size and population may limit generalization.
    - Existing diagnostic labels do not establish future heart attack prediction.
    - Model explanations do not establish medical causation.
    - Predictions are not a replacement for professional medical assessment.
    """)

    st.error(DISCLAIMER)

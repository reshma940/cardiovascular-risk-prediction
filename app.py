
import html
import json
import sqlite3
from datetime import datetime, timezone
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import config as C
from PIL import Image

from src.anatomy_gallery import (
    ANATOMY_GALLERY_ITEMS,
    ANATOMY_IMAGE_DIR,
    ANATOMY_LICENSE_URL,
    ANATOMY_SOURCE_SECTIONS,
    CORONARY_NARROWING_IMAGE,
)
from src.prediction import (
    predict,
    predict_severity,
    severity_class_guidance,
    severity_model_available,
)
from src import hospital_store
from src.dashboard import (
    dashboard_styles,
    render_anatomical_model,
    render_dashboard_header,
    render_dashboard_overview,
)
from src.visualizations import (
    animated_blood_flow_figure,
    cardiac_blood_flow_figure,
)

st.set_page_config(
    page_title="CARDIOX AI | Clinical Intelligence",
    page_icon="🫀",
    layout="wide"
)

# ==============================================
# CARDIOXAI - PREMIUM MEDICAL DASHBOARD THEME
# ==============================================

st.markdown("""
<style>

/* GLOBAL BACKGROUND */
.stApp {
    background:
        radial-gradient(
            circle at 50% 35%,
            rgba(205, 195, 255, 0.65),
            transparent 48%
        ),
        linear-gradient(
            135deg,
            #e9e5ff 0%,
            #f5f2ff 50%,
            #e8eaff 100%
        );

    color: #252344;
    font-family: 'Inter', sans-serif;
}

/* MAIN CONTENT */
.block-container {
    max-width: 1600px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #ffffff,
        #eeebff
    );

    border-right: 1px solid #ded9fa;
}

/* MAIN HEADINGS */
h1, h2, h3, h4 {
    color: #272348 !important;
    font-weight: 750 !important;
    letter-spacing: -0.5px;
}

/* TEXT */
p, li, label {
    color: #55516f;
}

/* HERO SECTION */
.hero {
    background: linear-gradient(
        110deg,
        #ffffff,
        #e9e3ff
    );

    padding: 30px;
    border-radius: 24px;
    border: 1px solid rgba(255,255,255,0.9);

    box-shadow:
        0 10px 35px rgba(100, 82, 180, 0.10);

    margin-bottom: 25px;
}

.hero h1 {
    font-size: 38px !important;
    color: #30265f !important;
    margin-bottom: 5px;
}

.hero p {
    font-size: 15px;
    color: #696287;
}

/* GENERAL CARDS */
.card,
.metric,
.education-card {
    background: rgba(255,255,255,0.78);

    backdrop-filter: blur(15px);
    -webkit-backdrop-filter: blur(15px);

    border: 1px solid rgba(255,255,255,0.95);
    border-radius: 20px;

    padding: 22px;
    margin-bottom: 16px;

    box-shadow:
        0 8px 25px rgba(90, 75, 150, 0.08);

    transition: all 0.25s ease;
}

.card:hover,
.metric:hover {
    transform: translateY(-3px);

    box-shadow:
        0 12px 30px rgba(100, 80, 180, 0.15);
}

/* MODULE CARDS */
.card h2 {
    color: #8b6bea !important;
    font-size: 28px;
}

.card h3 {
    font-size: 19px;
}

.card p {
    color: #77718e;
    line-height: 1.6;
}

/* METRIC CARDS */
.metric {
    min-height: 145px;
    border-left: 4px solid #9476ee;
}

.metric p {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #77718e;
}

.metric h2 {
    font-size: 32px;
    color: #604cc1 !important;
    margin: 8px 0;
}

.metric small {
    color: #88839d;
}

/* EDUCATION CARDS */
.education-card {
    border-left: 4px solid #9276eb;
    line-height: 1.7;
}

.education-card strong {
    color: #5140a5;
    font-size: 17px;
}

.education-card p {
    margin-top: 8px;
    color: #625d7b;
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(
        110deg,
        #7761df,
        #aa82ed
    );

    color: white !important;
    border: none;
    border-radius: 12px;

    min-height: 42px;
    font-weight: 650;

    box-shadow:
        0 5px 15px rgba(117, 94, 210, 0.18);

    transition: 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        110deg,
        #624dcc,
        #9267df
    );

    transform: translateY(-2px);
}

/* FORM BUTTONS */
.stFormSubmitButton > button {
    background: linear-gradient(
        110deg,
        #735bdb,
        #a47bea
    );

    color: white !important;
    border-radius: 13px;
    border: none;
    min-height: 48px;
}

/* INPUTS */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #ffffff !important;
    color: #302b4f !important;

    border: 1px solid #dedaf0 !important;
    border-radius: 11px !important;
}

/* SELECT BOX */
.stSelectbox div[data-baseweb="select"] {
    background: #ffffff;
    border-radius: 11px;
}

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.7);
    border-radius: 14px;
    padding: 5px;
    gap: 5px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    color: #655d85;
}

/* DATAFRAMES */
div[data-testid="stDataFrame"] {
    background: white;
    border-radius: 15px;
    overflow: hidden;
    border: 1px solid #e7e2f5;
}

/* METRICS */
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.8);
    padding: 18px;
    border-radius: 16px;
    border: 1px solid #e6e0f5;
}

/* EXPANDERS */
.streamlit-expanderHeader {
    background: rgba(255,255,255,0.8);
    border-radius: 12px;
}

/* DIVIDERS */
hr {
    border-color: #ded9f1;
}

/* TOP HEADER */
header[data-testid="stHeader"] {
    background: transparent;
}

/* PLOTLY CONTAINER */
div[data-testid="stPlotlyChart"] {
    background: rgba(255,255,255,0.72);
    border: 1px solid rgba(255,255,255,0.9);
    border-radius: 18px;
    padding: 8px;
    box-shadow: 0 5px 20px rgba(90,75,150,0.06);
}

/* FOOTER */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

st.session_state.setdefault("dashboard_dark_mode", False)
st.session_state.setdefault("dashboard_reduce_motion", False)
st.markdown(
    dashboard_styles(
        dark_mode=st.session_state["dashboard_dark_mode"],
        reduced_motion=st.session_state["dashboard_reduce_motion"],
    ),
    unsafe_allow_html=True,
)

hospital_store.initialize_database()
st.warning(
    "Development prototype only. The local database is not encrypted; use "
    "synthetic or de-identified data, never real patient records."
)


# =====================================================
# 2. COMMON FUNCTIONS
# =====================================================

def hero(title, subtitle):
    st.markdown(f"""
    <div class="hero">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def education_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="education-card">
            <strong>{html.escape(title)}</strong>
            <p>{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(title, value, description):
    st.markdown(f"""
    <div class="metric">
        <p>{title}</p>
        <h2>{value}</h2>
        <small>{description}</small>
    </div>
    """, unsafe_allow_html=True)


def get_dataset():
    try:
        return pd.read_csv(C.DATA, na_values="?")
    except Exception:
        return None


def model_available():
    return (C.MODELS / "best.joblib").exists()


def feature_name(feature):
    return C.LABELS.get(
        feature,
        feature.replace("_", " ").title()
    )


def styled_plot(fig, height=450):
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(
            family="Inter",
            color="#393354",
            size=13
        ),
        title_font=dict(
            size=20,
            color="#51418c"
        ),
        margin=dict(
            l=30,
            r=30,
            t=65,
            b=30
        ),
        colorway=[
            "#8068df",
            "#a68bea",
            "#6a9de8",
            "#d48bdc",
            "#65b9bb"
        ]
    )

    fig.update_xaxes(
        gridcolor="#e9e5f4",
        zerolinecolor="#d9d2eb"
    )

    fig.update_yaxes(
        gridcolor="#e9e5f4",
        zerolinecolor="#d9d2eb"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None
    )


def open_page(name):
    st.session_state["page"] = name


HEART_ANATOMY_NOTES = (
    (
        "Right atrium",
        "Receives blood returning from the body."
    ),
    (
        "Left atrium",
        "Receives oxygen-rich blood returning from the lungs."
    ),
    (
        "Right ventricle",
        "Pumps blood toward the lungs through the pulmonary artery."
    ),
    (
        "Left ventricle",
        "Pumps blood to the body through the aorta."
    ),
    (
        "Aorta",
        "Carries blood from the left ventricle to the body."
    ),
    (
        "Pulmonary artery",
        "Carries blood from the right ventricle toward the lungs."
    ),
    (
        "Coronary arteries",
        "Supply blood to the heart muscle."
    ),
    (
        "Heart valves",
        "Tricuspid, pulmonary, mitral, and aortic valves help maintain "
        "one-way blood flow."
    ),
    (
        "Tricuspid valve",
        "Controls flow from the right atrium into the right ventricle."
    ),
    (
        "Pulmonary valve",
        "Controls flow from the right ventricle into the pulmonary artery."
    ),
    (
        "Mitral valve",
        "Controls flow from the left atrium into the left ventricle."
    ),
    (
        "Aortic valve",
        "Controls flow from the left ventricle into the aorta."
    ),
    (
        "Superior vena cava",
        "Returns blood from the upper body to the right atrium."
    ),
    (
        "Inferior vena cava",
        "Returns blood from the lower body to the right atrium."
    ),
)

HEART_SELECTABLE_STRUCTURES = tuple(
    title for title, _ in HEART_ANATOMY_NOTES if title != "Heart valves"
)

HEART_STRUCTURE_IMAGE_FILES = {
    "Right atrium": "internal_heart.jpg",
    "Left atrium": "internal_heart.jpg",
    "Right ventricle": "internal_heart.jpg",
    "Left ventricle": "internal_heart.jpg",
    "Tricuspid valve": "heart_valves.jpg",
    "Pulmonary valve": "heart_valves.jpg",
    "Mitral valve": "heart_valves.jpg",
    "Aortic valve": "heart_valves.jpg",
    "Coronary arteries": "coronary_circulation.jpg",
    "Aorta": "coronary_circulation.jpg",
    "Pulmonary artery": "coronary_circulation.jpg",
    "Superior vena cava": "coronary_circulation.jpg",
    "Inferior vena cava": "coronary_circulation.jpg",
}


def select_heart_structure(name):
    st.session_state["selected_heart_structure"] = name


def render_selectable_heart_anatomy():
    if st.session_state.get("selected_heart_structure") not in HEART_SELECTABLE_STRUCTURES:
        st.session_state["selected_heart_structure"] = "Right atrium"

    st.markdown("### Click a structure to explore it")
    structure_columns = st.columns(4)
    for index, name in enumerate(HEART_SELECTABLE_STRUCTURES):
        with structure_columns[index % 4]:
            st.button(
                name,
                key=f"heart_structure_pick_{index}",
                use_container_width=True,
                on_click=select_heart_structure,
                args=(name,),
            )

    selected = st.session_state["selected_heart_structure"]
    notes = dict(HEART_ANATOMY_NOTES)
    image_column, model_column = st.columns([1, 1.4])
    with image_column:
        st.markdown(f"#### {selected}")
        st.write(notes[selected])
        st.image(
            str(ANATOMY_IMAGE_DIR / HEART_STRUCTURE_IMAGE_FILES[selected]),
            caption="OpenStax educational anatomy reference",
            use_container_width=True,
        )
    with model_column:
        render_anatomical_model(selected_structure=selected, height=680)

    st.caption(
        "This selection is for education only. No validated localization "
        "model is connected, so no disease-location marker is displayed."
    )


def render_interactive_heart_anatomy(highlight_structure=None):
    st.write(
        "Drag the model to rotate, scroll to zoom, and use Reset view to "
        "restore its original camera. Select a floating anatomy label to "
        "read its educational description."
    )
    render_anatomical_model(
        selected_structure=highlight_structure,
        height=680,
    )
    st.caption(
        "This generic 3D anatomy model is not patient-specific and does not "
        "show a diagnosis or disease location."
    )

    st.markdown("#### Anatomy labels and educational notes")
    anatomy_columns = st.columns(4)
    for index, (title, description) in enumerate(HEART_ANATOMY_NOTES):
        with anatomy_columns[index % 4]:
            st.markdown(f"""
            <div class="card">
                <h3>{title}</h3>
                <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)


# =====================================================
# 3. SIDEBAR NAVIGATION
# =====================================================

pages = [
    "Overview",
    "Patient Registry",
    "Advanced Prediction",
    "Explainable AI Center",
    "ECG Image Analysis",
    "Human Anatomy Gallery",
    "Interactive 3D Cardiac Anatomy",
    "AI Cardiac Digital Twin – Interactive Heart Explorer",
    "3D Analytics Lab",
    "Dataset Intelligence",
    "Model Performance",
    "Precautions & Awareness",
    "Cardiovascular Education",
    "Project Architecture"
]

if "page" not in st.session_state:
    st.session_state["page"] = "Overview"

if st.session_state["page"] not in pages:
    st.session_state["page"] = "Overview"

render_dashboard_header(st.session_state["page"], pages, open_page)
page = st.session_state["page"]

data = get_dataset()


# =====================================================
# 4. OVERVIEW
# =====================================================

if page == "Overview":
    counts = hospital_store.dashboard_counts(hospital_store.LOCAL_USER)
    count_columns = st.columns(2)
    count_columns[0].metric("REGISTERED PATIENTS", counts["patients"])
    count_columns[1].metric("SAVED ASSESSMENTS", counts["assessments"])
    render_dashboard_overview(data, model_available(), open_page, pages)


elif page == "Patient Registry":
    hero("PATIENT REGISTRY", "Local development patient registration and management")
    st.warning(
        "Use synthetic or de-identified records only. This local SQLite store is "
        "not encrypted or approved for real patient data."
    )

    st.markdown("### Register a patient")
    with st.form("patient_registration", clear_on_submit=True):
        patient_name = st.text_input("Patient name", max_chars=200)
        dob_text = st.text_input("Date of birth (YYYY-MM-DD)")
        patient_sex = st.selectbox(
            "Sex recorded for patient",
            ["Female", "Male", "Other", "Unknown"],
            index=None,
            placeholder="Select",
        )
        contact = st.text_input("Contact information")
        medical_history = st.text_area("Medical history")
        previous_cvd = st.selectbox(
            "Previous cardiovascular condition", ["Unknown", "No", "Yes"]
        )
        diabetes = st.selectbox("Known diabetes", ["Unknown", "No", "Yes"])
        hypertension = st.selectbox(
            "Hypertension history", ["Unknown", "No", "Yes"]
        )
        smoking_history = st.selectbox(
            "Smoking history",
            ["Unknown", "Never", "Former", "Current"],
        )
        medications = st.text_area("Current medications (documented)")
        register_submitted = st.form_submit_button("Register patient")

    if register_submitted:
        try:
            patient_id = hospital_store.register_patient(
                {
                    "full_name": patient_name,
                    "date_of_birth": dob_text.strip(),
                    "sex": patient_sex,
                    "contact": contact,
                    "medical_history": medical_history,
                    "previous_cvd": previous_cvd,
                    "diabetes": diabetes,
                    "hypertension": hypertension,
                    "smoking_history": smoking_history,
                    "medications": medications,
                },
                hospital_store.LOCAL_USER,
            )
            st.success(f"Patient registered. ID: {patient_id}")
        except (ValueError, sqlite3.Error) as error:
            st.error(f"Patient registration failed: {error}")

    st.divider()
    st.markdown("### Search registered patients")
    patient_search = st.text_input("Search by patient name or ID")
    patient_records = hospital_store.list_patients(
        hospital_store.LOCAL_USER,
        search=patient_search,
    )
    if patient_records:
        st.dataframe(
            pd.DataFrame(patient_records)[
                ["patient_id", "full_name", "age", "sex", "registered_at"]
            ],
            hide_index=True,
            use_container_width=True,
        )
        patient_by_id = {patient["patient_id"]: patient for patient in patient_records}
        selected_patient_record = st.selectbox(
            "Open patient record",
            list(patient_by_id),
            format_func=lambda patient_id: (
                f"{patient_by_id[patient_id]['full_name']} · {patient_id[:8]}"
            ),
            key="registry_patient_detail",
        )
        with st.expander("Patient record details"):
            st.json(patient_by_id[selected_patient_record])
    else:
        st.info("No matching patient records.")

# =====================================================
# 5. ADVANCED PREDICTION
# =====================================================

elif page == "Advanced Prediction":

    hero(
        "ADVANCED PREDICTION",
        "Machine Learning Cardiovascular Assessment"
    )

    st.markdown("### Patient Attribute Input")
    st.caption(
        "Live patient assessment: enter current measurements and submit the form "
        "to generate a prediction from this session."
    )

    education_card(
        "Model input fields",
        "Enter the 13 current patient attributes expected by the trained "
        "Cleveland-based model.",
    )

    patient_records = hospital_store.list_patients(hospital_store.LOCAL_USER)
    if not patient_records:
        st.info("Register a patient before creating an assessment.")
        if st.button("Open Patient Registry"):
            open_page("Patient Registry")
            st.rerun()
        st.stop()

    patients_by_id = {patient["patient_id"]: patient for patient in patient_records}
    patient_id = st.selectbox(
        "Patient",
        list(patients_by_id),
        index=None,
        placeholder="Select a patient",
        format_func=lambda value: (
            f"{patients_by_id[value]['full_name']} · {value[:8]}"
            if value is not None
            else "Select a patient"
        ),
        key="assessment_patient",
    )
    if patient_id is None:
        st.info("Select the patient whose current measurements are being entered.")
        st.stop()
    selected_patient = patients_by_id[patient_id]
    current_patient_age = selected_patient["age"]
    if selected_patient["sex"] not in {"Female", "Male"}:
        st.error(
            "The current model only supports its existing Female/Male feature "
            "encoding. No prediction will be generated for this patient record."
        )
        st.stop()
    if current_patient_age not in range(29, 78):
        st.error(
            "This model was trained on ages 29-77. It cannot provide an "
            "assessment for this patient's age."
        )
        st.stop()

    previous_assessment = hospital_store.get_latest_assessment(
        patient_id,
        hospital_store.LOCAL_USER,
    )
    previous_values = (
        previous_assessment["values"]
        if previous_assessment is not None
        else {}
    )
    previous_context = previous_values.get("_context", {})

    choices = {
        "sex": {
            "Female":0,
            "Male":1
        },
        "cp": {
            "Typical angina":1,
            "Atypical angina":2,
            "Non-anginal pain":3,
            "Asymptomatic":4
        },
        "fbs": {
            "No":0,
            "Yes":1
        },
        "restecg": {
            "Normal":0,
            "ST-T abnormality":1,
            "LV hypertrophy":2
        },
        "exang": {
            "No":0,
            "Yes":1
        },
        "slope": {
            "Upsloping":1,
            "Flat":2,
            "Downsloping":3
        },
        "thal": {
            "Normal":3,
            "Fixed defect":6,
            "Reversible defect":7
        }
    }

    ranges = {
        "age":(29,77),
        "trestbps":(90,200),
        "chol":(120,570),
        "thalach":(70,205),
        "oldpeak":(0.0,6.2),
        "ca":(0,3)
    }

    st.caption(
        f"Patient ID: {patient_id} · Current age from date of birth: "
        f"{current_patient_age}."
    )

    with st.form(f"prediction_form_{patient_id}"):

        values = {}
        cols = st.columns(3)

        for i,feature in enumerate(C.FEATURES):

            with cols[i % 3]:

                if feature == "age":
                    values[feature] = st.number_input(
                        feature_name(feature),
                        min_value=29,
                        max_value=77,
                        value=current_patient_age,
                        disabled=True,
                        key=f"assessment_{patient_id}_{feature}",
                    )

                elif feature == "sex":
                    sex_code = choices["sex"][selected_patient["sex"]]
                    st.selectbox(
                        feature_name(feature),
                        list(choices[feature].keys()),
                        index=sex_code,
                        disabled=True,
                        key=f"assessment_{patient_id}_{feature}",
                    )
                    values[feature] = sex_code

                elif feature in choices:

                    previous_code = previous_values.get(feature)
                    previous_label = next(
                        (
                            label
                            for label, code in choices[feature].items()
                            if code == previous_code
                        ),
                        None,
                    )
                    selected = st.selectbox(
                        feature_name(feature),
                        list(choices[feature].keys()),
                        index=(
                            list(choices[feature].keys()).index(previous_label)
                            if previous_label is not None
                            else None
                        ),
                        placeholder="Select an option",
                        key=f"assessment_{patient_id}_{feature}",
                    )

                    values[feature] = (
                        choices[feature][selected]
                        if selected is not None
                        else None
                    )

                else:

                    minimum,maximum = ranges[feature]

                    values[feature] = st.number_input(
                        feature_name(feature),
                        min_value=minimum,
                        max_value=maximum,
                        value=(
                            float(previous_values[feature])
                            if feature in previous_values
                            and previous_values[feature] is not None
                            else None
                        ),
                        key=f"assessment_{patient_id}_{feature}",
                    )

        st.divider()

        st.markdown("### Optional Contextual Attributes")

        st.markdown(
            """
            <div class="education-card">
                <strong>Optional context — not model inputs</strong>
                <p>The trained model uses only the 13 attributes above. These
                optional values are recorded as context and do not affect
                the model output.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        x,y,z = st.columns(3)

        with x:
            hba1c = st.number_input(
                "HbA1c (%)",3.0,20.0,
                value=previous_context.get("HbA1c"),
                key=f"assessment_{patient_id}_hba1c",
            )

            triglycerides = st.number_input(
                "Triglycerides (mg/dL)",20,1500,
                value=previous_context.get("Triglycerides"),
                key=f"assessment_{patient_id}_triglycerides",
            )

        with y:
            previous_cvd = st.selectbox(
                "Previous Cardiovascular Disease",
                ["Not reported","Reported","Unknown"],
                index=(
                    ["Not reported","Reported","Unknown"].index(
                        previous_context["Previous CVD"]
                    )
                    if previous_context.get("Previous CVD") in ["Not reported","Reported","Unknown"]
                    else None
                ),
                placeholder="Optional",
                key=f"assessment_{patient_id}_previous_cvd",
            )

            smoking = st.selectbox(
                "Smoking Status",
                ["Never","Former","Current","Unknown"],
                index=(
                    ["Never","Former","Current","Unknown"].index(
                        previous_context["Smoking"]
                    )
                    if previous_context.get("Smoking") in ["Never","Former","Current","Unknown"]
                    else None
                ),
                placeholder="Optional",
                key=f"assessment_{patient_id}_smoking",
            )

        with z:
            activity = st.selectbox(
                "Physical Activity",
                ["Low","Moderate","High","Unknown"],
                index=(
                    ["Low","Moderate","High","Unknown"].index(
                        previous_context["Physical Activity"]
                    )
                    if previous_context.get("Physical Activity") in ["Low","Moderate","High","Unknown"]
                    else None
                ),
                placeholder="Optional",
                key=f"assessment_{patient_id}_activity",
            )

            lifestyle = st.text_input(
                "Additional Lifestyle Information",
                value=previous_context.get("Lifestyle", ""),
                key=f"assessment_{patient_id}_lifestyle",
            )

        submitted = st.form_submit_button(
            "GENERATE AI PREDICTION",
            use_container_width=True
        )

    if submitted:

        st.session_state.pop("last_result", None)
        st.session_state.pop("last_values", None)
        st.session_state["cardiox_context"] = {
            "HbA1c":hba1c,
            "Triglycerides":triglycerides,
            "Previous CVD":previous_cvd,
            "Smoking":smoking,
            "Physical Activity":activity,
            "Lifestyle":lifestyle
        }
        assessment_context = dict(st.session_state["cardiox_context"])

        missing_features = [
            feature
            for feature, value in values.items()
            if value is None
        ]

        if missing_features:
            missing_labels = ", ".join(feature_name(feature) for feature in missing_features)
            st.error(
                "Enter all 13 model attributes before generating a prediction. "
                f"Missing: {missing_labels}"
            )

        elif not model_available():

            st.error(
                "Trained model not found. Run "
                "python -m src.train first."
            )

        else:

            try:

                result = predict(values)
                result["severity"] = (
                    predict_severity(values)
                    if severity_model_available()
                    else None
                )
                result["assessed_at"] = datetime.now(timezone.utc).isoformat()
                result["patient_id"] = patient_id
                result["patient_name"] = selected_patient["full_name"]
                assessment_id = hospital_store.save_assessment(
                    patient_id,
                    hospital_store.LOCAL_USER,
                    {**values, "_context": assessment_context},
                    {
                        "probability": result["probability"],
                        "predicted_class": result["predicted_class"],
                        "model": result["model"],
                        "severity": result["severity"],
                        "assessed_at": result["assessed_at"],
                    },
                )
                result["assessment_id"] = assessment_id
                st.session_state["last_result"] = result
                st.session_state["last_values"] = values

                st.divider()

                st.markdown("## Prediction Intelligence Report")

                a,b,c,d = st.columns(4)

                a.metric(
                    "BINARY DATASET LABEL",
                    "Positive" if result["predicted_class"] == 1 else "Negative",
                )

                b.metric(
                    "MODEL",
                    result["model"],
                )

                c.metric(
                    "RESEARCH CLASS 0-4",
                    str(result["severity"]["class"])
                    if result["severity"] is not None
                    else "Not trained",
                )

                d.metric(
                    "UNCALIBRATED MODEL OUTPUT",
                    f'{result["probability"]:.2%}'
                )

                st.caption(
                    "The model was trained to predict the Cleveland dataset label "
                    "(num = 0 versus num > 0). This score is not calibrated, is "
                    "not an individual clinical risk, and is not validated for "
                    "screening or diagnosis. Cleveland classes 0-4 are research "
                    "labels, not clinical stages."
                )
                if result["severity"] is None:
                    st.warning(
                        "The separate Cleveland class model has not been trained. "
                        "Run `python -m src.train --severity-only` to enable it."
                    )
                else:
                    severity = result["severity"]
                    st.markdown("### Cleveland severity-class estimate")
                    st.markdown(
                        f"**Class {severity['class']}** "
                        f"(uncalibrated class probability: {severity['probability']:.1%})"
                    )
                    st.info(severity_class_guidance(severity["class"]))
                    smallest_class = min(severity["class_counts"].values())
                    st.warning(
                        f"Research-only model: held-out macro-F1 "
                        f"{severity['holdout_macro_f1']:.2f}; the least represented "
                        f"class had {smallest_class} source records. Not validated "
                        "for screening or early detection."
                    )
                st.caption(
                    f"Assessment ID: {assessment_id} · Saved at "
                    f"{result['assessed_at']} · Model: {result['model']}"
                )
                st.markdown("### General precautions for this model output")
                education_card(
                    "Clinical use",
                    "This research score is not calibrated, clinically validated, "
                    "or a diagnosis. It must not be used by itself to make care decisions.",
                )

                probability = float(result["probability"])

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probability*100,
                    number={"suffix":"%"},
                    title={"text":"Uncalibrated Research Model Score"},
                    gauge={
                        "axis":{"range":[0,100]},
                        "bar":{"color":"#29c5d8"},
                        "bgcolor":"#10243a",
                        "borderwidth":1,
                        "bordercolor":"#34718a"
                    }
                ))

                styled_plot(fig,300)

                st.markdown("### Input Attribute Summary")

                summary = pd.DataFrame({
                    "Feature":[feature_name(f) for f in values],
                    "Entered Value":list(values.values())
                })

                st.dataframe(
                    summary,
                    hide_index=True,
                    use_container_width=True
                )

                education_card(
                    "Prediction complete",
                    "The model output was generated successfully.",
                )

                education_card(
                    "Important",
                    "This is a model output probability, not a "
                    "personal clinical risk percentage or diagnosis.",
                )

                with st.expander("Additional contextual information"):
                    st.json(st.session_state["cardiox_context"])

            except (ValueError, FileNotFoundError, PermissionError, OSError, sqlite3.Error) as e:
                st.error(f"Prediction error: {e}")


# =====================================================
# 6. EXPLAINABLE AI
# =====================================================

elif page == "Explainable AI Center":

    hero(
        "EXPLAINABLE AI CENTER",
        "Understanding Machine Learning Predictions"
    )

    last = st.session_state.get("last_result")

    if last is None:

        education_card(
            "No prediction available",
            "Generate a prediction first to explore its explanation.",
        )

    else:

        try:

            from src.explainability import explain

            shap_values = explain(last["row"])[0]

            contributions = np.asarray(
                shap_values.values
            ).reshape(-1)

            explanation = pd.DataFrame({
                "Feature":[feature_name(f) for f in C.FEATURES],
                "Contribution":contributions
            })

            explanation["Absolute Impact"] = (
                explanation["Contribution"].abs()
            )

            explanation = explanation.sort_values(
                "Absolute Impact",
                ascending=False
            )

            st.markdown("### Feature Contribution Analysis")

            fig = px.bar(
                explanation.head(10).sort_values("Contribution"),
                x="Contribution",
                y="Feature",
                orientation="h",
                color="Contribution",
                color_continuous_scale="RdBu",
                title="SHAP Feature Impact"
            )

            styled_plot(fig,550)

            st.markdown("### Feature Importance Ranking")

            st.dataframe(
                explanation[
                    ["Feature","Contribution","Absolute Impact"]
                ],
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "SHAP explains the model's output. Contributions "
                "do not establish medical causation."
            )

        except Exception as e:
            st.error(f"SHAP error: {e}")


# =====================================================
# 7. ECG IMAGE ANALYSIS
# =====================================================

elif page == "ECG Image Analysis":

    hero(
        "ECG IMAGE ANALYSIS",
        "Image preview and interactive cardiovascular anatomy"
    )

    st.write(
        "View an ECG image alongside a general-purpose, interactive "
        "anatomy reference. The uploaded image is not interpreted."
    )

    uploaded_file = st.file_uploader(
        "Upload ECG image",
        type=["png", "jpg", "jpeg"],
        max_upload_size=15,
        key="ecg_image_upload",
        help="PNG or JPEG image, up to 15 MB."
    )

    ecg_image = None
    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            ecg_image = Image.open(uploaded_file).convert("RGB")
        except (OSError, Image.DecompressionBombError):
            st.error("This file could not be opened as a safe image.")

    if ecg_image is not None:
        st.markdown("### Uploaded image preview")
        image_column, details_column = st.columns([1.6, 1])

        with image_column:
            preview_mode = st.radio(
                "Preview mode",
                ["Fit to panel", "Zoom"],
                horizontal=True,
                key="ecg_preview_mode"
            )

            if preview_mode == "Zoom":
                zoom = st.slider(
                    "Image zoom",
                    min_value=50,
                    max_value=200,
                    value=100,
                    step=10,
                    format="%d%%",
                    key="ecg_image_zoom"
                )
                preview_width = max(
                    1,
                    min(1800, round(ecg_image.width * zoom / 100))
                )
                st.image(
                    ecg_image,
                    caption="Uploaded ECG image",
                    width=preview_width
                )
            else:
                st.image(
                    ecg_image,
                    caption="Uploaded ECG image",
                    use_container_width=True
                )

        with details_column:
            st.markdown("### Image details")
            st.metric(
                "Resolution",
                f"{ecg_image.width} × {ecg_image.height} px"
            )
            st.metric("File size", f"{uploaded_file.size / 1024:.1f} KB")
            st.caption(f"Format: {uploaded_file.type or 'Image'}")

    else:
        education_card(
            "ECG image preview",
            "Upload a PNG or JPEG ECG image to preview it here.",
        )

    st.markdown("### ECG finding status")
    education_card(
        "ECG analysis status",
        "No validated ECG analysis model is connected. No finding label "
        "or finding-specific explanation is generated from this image.",
    )
    education_card(
        "Localization status",
        "No validated localization model or clinically verified mapping "
        "is connected, so no heart region is highlighted.",
    )
    education_card(
        "Image interpretation",
        "This application cannot determine a disease, rhythm, or exact "
        "anatomical location from an uploaded image alone.",
    )

    st.divider()
    st.markdown("### Interactive 3D heart anatomy")
    education_card(
        "Educational schematic",
        "This is a generic educational schematic. No finding or heart "
        "location is inferred from the uploaded ECG image.",
    )
    render_interactive_heart_anatomy()


# =====================================================
# 8. HUMAN ANATOMY GALLERY
# =====================================================

elif page == "Human Anatomy Gallery":

    hero(
        "CARDIOVASCULAR ANATOMY GALLERY",
        "Twelve labeled views of the heart, electrical system, and vessels"
    )

    st.write(
        "Explore labeled educational diagrams of the heart, cardiac "
        "conduction and ECG, and blood vessels. These references show "
        "typical anatomy and are not for clinical interpretation."
    )

    columns = st.columns(3)
    for index, (title, filename, description, source_figure) in enumerate(
        ANATOMY_GALLERY_ITEMS
    ):
        with columns[index % 3]:
            with st.container(border=True):
                st.image(
                    str(ANATOMY_IMAGE_DIR / filename),
                    caption=source_figure,
                    use_container_width=True,
                )
                st.markdown(f"### {title}")
                st.write(description)

    st.divider()
    st.caption(
        "Educational reference only; these diagrams do not assess health "
        "or diagnose a condition."
    )
    source_links = " · ".join(
        f"[{title}]({url})" for title, url in ANATOMY_SOURCE_SECTIONS
    )
    st.markdown(
        "Sources: OpenStax, *Anatomy & Physiology 2e* — "
        f"{source_links}. Images cropped from the source figures and licensed "
        f"under [CC BY-NC-SA 4.0]({ANATOMY_LICENSE_URL})."
    )


# =====================================================
# 9. INTERACTIVE 3D CARDIAC ANATOMY
# =====================================================

elif page == "Interactive 3D Cardiac Anatomy":

    hero(
        "INTERACTIVE 3D CARDIAC ANATOMY",
        "Rotate, zoom, and explore a labeled educational heart schematic"
    )

    st.markdown(
        """
        <div class="education-card">
            <strong>How to explore</strong>
            <p>Rotate and zoom the 3D heart. Click a structure to emphasize
            it and update its educational information panel.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_selectable_heart_anatomy()


# =====================================================
# 10. AI CARDIAC DIGITAL TWIN
# =====================================================

elif page == "AI Cardiac Digital Twin – Interactive Heart Explorer":

    hero(
        "AI CARDIAC DIGITAL TWIN – INTERACTIVE HEART EXPLORER",
        "Educational prototype · Generic, non-patient-specific schematic"
    )

    st.markdown(
        """
        <div class="education-card">
            <strong>Educational prototype only</strong>
            <p>A validated AI cardiac digital twin is not connected. This
            page does not simulate an individual's heart or produce
            patient-specific predictions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    explorer_tab, flow_tab, flow3d_tab, comparison_tab = st.tabs(
        [
            "Interactive Heart Views",
            "Animated Blood Flow",
            "3D Circulation Map",
            "Typical vs Condition",
        ]
    )

    with explorer_tab:
        source_by_image = {
            item[1]: item[3] for item in ANATOMY_GALLERY_ITEMS
        }
        structure_options = ["All structures"] + list(
            HEART_SELECTABLE_STRUCTURES
        )
        selected_structure = st.selectbox(
            "Explore a heart structure",
            structure_options,
            key="digital_twin_structure",
        )
        selected_description = dict(HEART_ANATOMY_NOTES).get(
            selected_structure,
            "Rotate the generic model and select a structure to explore it.",
        )
        selected_image = HEART_STRUCTURE_IMAGE_FILES.get(
            selected_structure,
            "external_heart.jpg",
        )
        model_column, information_column = st.columns([1.5, 1])
        with model_column:
            render_anatomical_model(
                selected_structure=(
                    None
                    if selected_structure == "All structures"
                    else selected_structure
                ),
                height=680,
            )
        with information_column:
            st.image(
                str(ANATOMY_IMAGE_DIR / selected_image),
                caption=source_by_image[selected_image],
                use_container_width=True,
            )
            st.markdown(f"### {selected_structure}")
            st.write(selected_description)
            st.markdown(
                """
                <div class="education-card">
                    <strong>Generic educational model</strong>
                    <p>It is not connected to patient data or a validated
                    AI twin.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Educational model perspectives")
        perspective_items = (
            ("Coronary vessels", "coronary_circulation.jpg"),
            ("Cardiac electrical conduction", "conduction_system.jpg"),
            ("Cardiac cycle", "cardiac_cycle.jpg"),
        )
        perspective_columns = st.columns(3)
        for index, (title, filename) in enumerate(perspective_items):
            with perspective_columns[index]:
                st.image(
                    str(ANATOMY_IMAGE_DIR / filename),
                    caption=title,
                    use_container_width=True,
                )

    with flow_tab:
        st.write(
            "Press **Play** to follow the normal circulation sequence. "
            "Blue indicates flow toward the lungs; red indicates flow "
            "returning from the lungs to the body."
        )
        st.plotly_chart(
            animated_blood_flow_figure(),
            use_container_width=True,
            theme=None,
            config={"displaylogo": False},
        )
        st.caption(
            "The animation is an educational pathway, not a physiological "
            "simulation or patient-specific digital twin."
        )

    with flow3d_tab:
        st.write(
            "Rotate the pathway to inspect how blood travels between the "
            "heart, lungs, and body."
        )
        st.plotly_chart(
            cardiac_blood_flow_figure(),
            use_container_width=True,
            theme=None,
            config={"displaylogo": False, "scrollZoom": True},
        )

    with comparison_tab:
        typical_column, condition_column = st.columns(2)
        with typical_column:
            st.markdown("### Typical heart-vessel anatomy")
            st.image(
                str(ANATOMY_IMAGE_DIR / "coronary_circulation.jpg"),
                caption="Labeled heart vessels",
                use_container_width=True,
            )
            st.write(
                "A reference view of the heart's major surface vessels."
            )
        with condition_column:
            st.markdown("### Educational example: artery narrowing")
            st.image(
                str(CORONARY_NARROWING_IMAGE),
                caption="Textbook illustration of a narrowed artery and plaque",
                use_container_width=True,
            )
            st.write(
                "This textbook comparison illustrates an example condition. "
                "It does not identify or assess disease in a person."
            )
        education_card(
            "Localization status",
            "No validated localization model is connected. No disease-location "
            "marker is shown.",
        )
        blood_flow_source = dict(ANATOMY_SOURCE_SECTIONS)[
            "§20.2 Blood Flow, Blood Pressure, and Resistance"
        ]
        st.markdown(
            "Comparison source: [OpenStax, *Anatomy & Physiology 2e*, "
            f"§20.2]({blood_flow_source}); licensed under "
            f"[CC BY-NC-SA 4.0]({ANATOMY_LICENSE_URL})."
        )


# =====================================================
# 11. 3D ANALYTICS
# =====================================================

elif page == "3D Analytics Lab":

    hero(
        "3D ANALYTICS LAB",
        "Interactive Cardiovascular Dataset Exploration"
    )

    if data is None:

        st.warning("Dataset unavailable.")

    else:

        numeric = [
            c for c in C.FEATURES
            if c in data.columns
            and pd.api.types.is_numeric_dtype(data[c])
        ]

        if len(numeric)>=3:

            a,b,c = st.columns(3)

            with a:
                x = st.selectbox("X AXIS",numeric,index=0)

            with b:
                y = st.selectbox(
                    "Y AXIS",numeric,index=min(3,len(numeric)-1)
                )

            with c:
                z = st.selectbox(
                    "Z AXIS",numeric,index=min(4,len(numeric)-1)
                )

            color_options = (
                ["num"]+numeric if "num" in data.columns else numeric
            )

            color = st.selectbox(
                "VISUALIZATION COLOUR",
                color_options
            )

            fig = px.scatter_3d(
                data,
                x=x,
                y=y,
                z=z,
                color=color,
                opacity=.8,
                title="3D Cardiovascular Feature Explorer"
            )

            fig.update_traces(
                marker=dict(size=5)
            )

            styled_plot(fig,650)

            st.markdown("### Selected Feature Statistics")

            st.dataframe(
                data[[x,y,z]].describe().T,
                use_container_width=True
            )

        else:

            st.warning("Three numeric attributes are required.")


# =====================================================
# 9. DATASET INTELLIGENCE
# =====================================================

elif page == "Dataset Intelligence":

    hero(
        "DATASET INTELLIGENCE",
        "Data Quality, Statistical Analysis and Feature Relationships"
    )

    if data is None:

        st.warning("Dataset unavailable.")

    else:
        st.markdown(
            "This project uses the historical UCI Heart Disease Cleveland dataset "
            "for research and model training. It is not live hospital data and "
            "does not represent current patients."
        )
        st.markdown(
            "Source: [UCI Machine Learning Repository — Heart Disease]"
            "(https://doi.org/10.24432/C52P4X) · License: CC BY 4.0."
        )
        if C.DATA.is_file():
            st.download_button(
                "Download the project dataset (CSV)",
                data=C.DATA.read_bytes(),
                file_name="heart.csv",
                mime="text/csv",
                help="Downloads the existing public research dataset; no patient records are added.",
            )

        a,b,c,d = st.columns(4)

        a.metric("TOTAL RECORDS",len(data))
        b.metric("FEATURES",data.shape[1])
        c.metric("MISSING VALUES",int(data.isna().sum().sum()))
        d.metric("DUPLICATES",int(data.duplicated().sum()))

        st.markdown("### Dataset Preview")

        st.dataframe(
            data.head(20),
            use_container_width=True
        )

        st.markdown("### Statistical Analysis")

        st.dataframe(
            data.describe().T,
            use_container_width=True
        )

        numeric = data.select_dtypes(include=np.number)

        if len(numeric.columns):

            st.markdown("### Feature Distribution")

            feature = st.selectbox(
                "Select feature",
                numeric.columns
            )

            fig = px.histogram(
                data,
                x=feature,
                marginal="box",
                title=f"Distribution: {feature}"
            )

            styled_plot(fig)

        if len(numeric.columns)>1:

            st.markdown("### Correlation Intelligence")

            fig = px.imshow(
                numeric.corr(),
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                title="Feature Correlation Matrix"
            )

            styled_plot(fig,550)

        if "num" in data.columns:

            st.markdown("### Target Distribution")

            target = data["num"].value_counts().reset_index()
            target.columns = ["Target","Records"]

            fig = px.pie(
                target,
                names="Target",
                values="Records",
                hole=.55,
                title="Cleveland Dataset Target Distribution"
            )

            styled_plot(fig)


# =====================================================
# 10. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    hero(
        "MODEL PERFORMANCE LAB",
        "Single-Model Machine Learning Evaluation"
    )

    metrics_file = C.RESULTS / "metrics.csv"

    if metrics_file.exists():

        metrics = pd.read_csv(metrics_file)

        st.dataframe(
            metrics,
            use_container_width=True
        )

        if "Model" in metrics.columns:

            metric_columns = [
                col for col in [
                    "Accuracy","Precision","Recall","F1","ROC-AUC"
                ]
                if col in metrics.columns
            ]

            if metric_columns:

                fig = px.bar(
                    metrics,
                    x="Model",
                    y=metric_columns,
                    barmode="group",
                    title="Model Performance Comparison"
                )

                styled_plot(fig,500)

        for filename in [
            "roc_curves.png",
            "confusion_matrices.png",
            "model_comparison.png"
        ]:

            path = C.RESULTS / filename

            if path.exists():

                st.subheader(
                    filename.replace("_"," ").title()
                )

                st.image(
                    str(path),
                    use_container_width=True
                )

    else:

        st.warning(
            "Evaluation results not found. "
            "Run python -m src.train first."
        )

    severity_metrics_file = C.RESULTS / "severity_evaluation.json"
    if severity_metrics_file.exists():
        severity_metrics = json.loads(severity_metrics_file.read_text())
        st.markdown("### Research Cleveland 0-4 Classifier")
        score_columns = st.columns(3)
        score_columns[0].metric(
            "HOLDOUT MACRO-F1",
            f'{severity_metrics["holdout_macro_f1"]:.3f}',
        )
        score_columns[1].metric(
            "HOLDOUT BALANCED ACCURACY",
            f'{severity_metrics["holdout_balanced_accuracy"]:.3f}',
        )
        score_columns[2].metric(
            "LEAST-REPRESENTED CLASS",
            str(min(severity_metrics["class_counts"].values())),
        )
        class_labels = [f"Class {label}" for label in range(5)]
        confusion = pd.DataFrame(
            severity_metrics["holdout_confusion_matrix"],
            index=class_labels,
            columns=class_labels,
        )
        st.caption("Holdout confusion matrix: rows are actual dataset classes; columns are model-predicted classes.")
        st.dataframe(confusion, use_container_width=True)
        st.warning(
            "These 0-4 outputs are research dataset classes, not validated "
            "clinical disease stages or a screening/early-detection result."
        )
    else:
        st.info(
            "The separate Cleveland 0-4 classifier has not been evaluated. "
            "Run python -m src.train --severity-only."
        )



# =====================================================
# 11. PRECAUTIONS AND AWARENESS
# =====================================================


elif page == "Precautions & Awareness":

    hero(
        "PRECAUTIONS & AWARENESS",
        "Cardiovascular Health Information and Prevention Education"
    )

    st.markdown("""
    <style>
    .awareness-card {
        background: #142638;
        border: 1px solid #28516b;
        border-left: 5px solid #00c8ff;
        border-radius: 12px;
        padding: 19px 22px;
        margin: 13px 0;
        color: #ffffff !important;
        font-size: 16px;
        line-height: 1.6;
    }

    .awareness-card p {
        color: #ffffff !important;
        margin: 0;
    }

    .awareness-title {
        color: #43d9ff !important;
        font-size: 25px;
        font-weight: 700;
        margin: 20px 0;
    }

    .awareness-note {
        background: #392d19;
        border: 1px solid #d99b36;
        border-radius: 10px;
        padding: 17px;
        color: #ffe4a3 !important;
        font-size: 15px;
        margin-top: 20px;
    }

    .awareness-feedback {
        border-radius: 12px;
        padding: 16px 20px;
        margin: 14px 0;
        color: #edf5ff !important;
        font-size: 16px;
        line-height: 1.5;
    }

    .awareness-feedback p {
        color: #edf5ff !important;
        margin: 0;
    }

    .awareness-feedback.correct {
        background: #0b2a2a;
        border: 1px solid #19b99a;
        border-left: 5px solid #19d3a7;
    }

    .awareness-feedback.incorrect {
        background: #2b1d24;
        border: 1px solid #a34a62;
        border-left: 5px solid #e86c83;
    }

    div.stButton > button {
        background: #007fa8;
        color: white !important;
        border: none;
        border-radius: 9px;
        font-weight: bold;
        padding: 10px 25px;
    }

    div.stButton > button:hover {
        background: #00a9d6;
        color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="awareness-card">
            <p><strong>General health information</strong><br>
            This educational content is not generated from model scores and
            does not replace clinical assessment.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    topic = st.selectbox(
        "Choose an awareness topic",
        [
            "Heart-healthy habits",
            "Blood pressure awareness",
            "Cholesterol awareness",
            "Warning signs and emergency care"
        ]
    )

    awareness = {
        "Heart-healthy habits": [
            "Choose a variety of nutritious foods.",
            "Include appropriate physical activity.",
            "Maintain a regular sleep routine.",
            "Avoid tobacco and smoking."
        ],

        "Blood pressure awareness": [
            "Blood pressure is an important cardiovascular measure.",
            "Regular professional checks help monitor blood pressure.",
            "A single reading does not establish a diagnosis."
        ],

        "Cholesterol awareness": [
            "Cholesterol is a type of fat found in the blood.",
            "Healthcare professionals can interpret lipid profiles.",
            "Lifestyle and medical factors influence cholesterol."
        ],

        "Warning signs and emergency care": [
            "Chest discomfort can be a warning sign.",
            "Breathing difficulty may require urgent assessment.",
            "Sudden weakness or speech difficulty requires emergency attention.",
            "Seek emergency medical help for serious warning signs."
        ]
    }

    st.markdown(
        f'<div class="awareness-title">{topic}</div>',
        unsafe_allow_html=True
    )

    for index, item in enumerate(awareness[topic], 1):
        st.markdown(
            f"""
            <div class="awareness-card">
                <p><strong style="color:#43d9ff;">
                {index:02d} &nbsp; | &nbsp;
                </strong>{item}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("""
    <div class="awareness-note">
        <strong>Professional follow-up</strong><br><br>
        Discuss this model output with a qualified healthcare professional,
        who can consider it alongside your symptoms, health history and
        clinical test results. Do not change medicines based only on this
        model output.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="awareness-title">Knowledge Check</div>',
        unsafe_allow_html=True
    )

    question = st.radio(
        "Which is a useful way to monitor cardiovascular health?",
        [
            "Regular professional health checks",
            "Ignoring symptoms",
            "Self-diagnosing using an online prediction"
        ],
        key="awareness_knowledge_check"
    )

    if st.button("CHECK ANSWER", key="awareness_check_btn"):
        if question == "Regular professional health checks":
            st.markdown(
                '<div class="awareness-feedback correct"><p>'
                "<strong>Correct!</strong> Professional health checks are useful."
                "</p></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="awareness-feedback incorrect"><p>'
                "<strong>Try again.</strong> Choose the option about "
                "professional health checks.</p></div>",
                unsafe_allow_html=True,
            )


# =====================================================
# 12. CARDIOVASCULAR EDUCATION
# =====================================================

elif page == "Cardiovascular Education":

    hero(
        "CARDIOVASCULAR LEARNING CENTRE",
        "Heart Anatomy, Electrical Activity and Cardiovascular Education"
    )

    stages = {

        "01 — Risk Factors and Prevention":(
            "Cardiovascular health discussions may include blood "
            "pressure, cholesterol, blood sugar, tobacco exposure "
            "and family history."
        ),

        "02 — Early or Asymptomatic Changes":(
            "Some cardiovascular conditions can develop without "
            "obvious symptoms. Appropriate assessment is important."
        ),

        "03 — Diagnosed Cardiovascular Condition":(
            "Diagnosis requires clinical evaluation, medical history "
            "and appropriate investigations."
        ),

        "04 — Ongoing Management":(
            "Follow-up and care plans are individualised by the "
            "healthcare team."
        )
    }

    selected = st.selectbox(
        "Explore cardiovascular topics",
        list(stages.keys())
    )

    st.markdown(
        f"""
        <div class="education-card">
            <strong>Educational Explanation</strong>
            <p>{stages[selected]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for title,description in stages.items():

        with st.expander(title):
            st.write(description)

    st.divider()

    st.markdown("### Heart Anatomy Reference")

    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2f/Heart_diagram-en.svg/640px-Heart_diagram-en.svg.png",
        caption="Anatomical heart educational illustration",
        use_container_width=True
    )

    st.markdown(
        """
        <div class="education-disclaimer">
            These topics are simplified educational descriptions, not a
            clinical disease-staging system.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# 13. PROJECT ARCHITECTURE
# =====================================================

elif page == "Project Architecture":

    hero(
        "SYSTEM ARCHITECTURE",
        "CARDIOX AI Machine Learning Research Architecture"
    )

    architecture = {

        "01 — Dataset Layer":(
            "Loads the Cleveland cardiovascular dataset."
        ),

        "02 — Data Preprocessing":(
            "Missing-value handling, feature transformation "
            "and data preparation."
        ),

        "03 — Machine Learning":(
            "Logistic Regression, Decision Tree, Random Forest, "
            "Gradient Boosting, K-Nearest Neighbors, SVM and XGBoost."
        ),

        "04 — Model Evaluation":(
            "Accuracy, precision, recall, F1-score and ROC-AUC."
        ),

        "05 — Explainable AI":(
            "SHAP feature contribution analysis."
        ),

        "06 — Heart Image Workspace":(
            "ECG image uploading, viewing and educational waveform "
            "identification. A separate trained image model is "
            "required for automated classification."
        ),

        "07 — Application Interface":(
            "Interactive predictions, data visualization, "
            "model performance and cardiovascular education."
        )
    }

    for title,description in architecture.items():

        with st.expander(title):

            st.write(description)

    st.markdown("### Research Pipeline")

    pipeline = [
        "Cardiovascular Dataset",
        "Data Preprocessing",
        "Logistic Regression Model",
        "Prediction",
        "SHAP Explainability",
        "Interactive Dashboard"
    ]

    for i,item in enumerate(pipeline):

        st.markdown(f"""
        <div class="card" style="min-height:65px;">
            <h3>{i+1:02d} | {item}</h3>
        </div>
        """,unsafe_allow_html=True)

        if i<len(pipeline)-1:
            st.markdown(
                "<p style='text-align:center;color:#40d8e8;'>↓</p>",
                unsafe_allow_html=True
            )

    st.markdown(
        """
        <div class="education-card">
            <strong>Additional contextual attributes</strong>
            <p>Additional contextual attributes are not used in the
            existing model unless the training pipeline is updated.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.caption(
    "CARDIOX AI | Explainable Cardiovascular Intelligence | "
    "Academic Research Prototype | Not a Medical Device"
)

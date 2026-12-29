import inspect
import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import config as C
from cardiovascular_education import (
    DISEASE_EDUCATION,
    EMERGENCY_SIGNS,
    PRECAUTION_TOPICS,
    ROUTINE_CARE,
)
from dataset_intelligence import describe_dataset, load_dataset
from src.explainability import explain
from src.prediction import predict
from voice_assistant import render_voice_assistant


def _stretch_width_options(widget):
    if "width" in inspect.signature(widget).parameters:
        return {"width": "stretch"}
    return {"use_container_width": True}


def navigate_to(page_name):
    st.session_state["main_navigation"] = page_name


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
    color: #e7eef6;
}

.stApp {
    background:
        radial-gradient(ellipse at 70% 0%, rgba(12, 104, 112, 0.18), transparent 36%),
        #07111c;
}

[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stHeader"] {
    height: 3rem;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 4rem;
    max-width: 1360px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1c2b 0%, #081521 100%);
    border-right: 1px solid #193247;
}

[data-testid="stSidebar"] * {
    color: #e7eef6 !important;
}

[data-testid="stSidebar"] .stRadio label {
    font-size: 14px;
    font-weight: 600;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #94aabd;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 9px;
    padding: 0.35rem 0.55rem;
    transition: background 160ms ease, color 160ms ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #102a3a;
    color: #57ddd5 !important;
}

.main-title {
    font-size: clamp(2rem, 3vw, 2.65rem);
    font-weight: 800;
    color: #eaf5fb;
    letter-spacing: -0.035em;
    margin-bottom: 0.4rem;
}

.subtitle {
    color: #9cb2c4;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #e7f2f8;
    letter-spacing: -0.02em;
    margin-top: 1rem;
    margin-bottom: 0.25rem;
}

.info-card {
    background: linear-gradient(145deg, #0e2232, #0b1926);
    padding: 20px 22px;
    border-radius: 16px;
    border: 1px solid #1b394b;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.15);
    min-height: 116px;
    transition: transform 160ms ease, border-color 160ms ease;
}

.info-card:hover {
    transform: translateY(-2px);
    border-color: #287e83;
}

.card-label {
    color: #9cb2c4;
    font-size: 13px;
    font-weight: 600;
}

.card-value {
    color: #59e0d6;
    font-size: 26px;
    font-weight: 800;
    margin-top: 10px;
}

.card-description {
    color: #9cb2c4;
    font-size: 12px;
}

.hero-panel {
    position: relative;
    overflow: hidden;
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(230px, 0.65fr);
    gap: 1.5rem;
    align-items: center;
    padding: clamp(1.5rem, 4vw, 3.25rem);
    margin: 0.4rem 0 1.6rem;
    min-height: 255px;
    border: 1px solid #1a4854;
    border-radius: 24px;
    background:
        radial-gradient(ellipse at 85% 50%, rgba(19, 151, 145, 0.24), transparent 42%),
        linear-gradient(120deg, #0d1e2c 4%, #102b38 100%);
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.22);
}

.hero-kicker {
    color: #63ded5;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.18em;
    text-transform: uppercase;
}

.hero-heading {
    max-width: 720px;
    color: #f0f7fb;
    font-size: clamp(2.1rem, 4.2vw, 3.6rem);
    font-weight: 800;
    letter-spacing: -0.055em;
    line-height: 1.04;
    margin: 0.8rem 0;
}

.hero-heading span {
    color: #58d9d1;
}

.hero-copy {
    max-width: 620px;
    color: #b1c4d2;
    font-size: 1rem;
    line-height: 1.65;
    margin: 0;
}

.hero-pulse {
    width: 100%;
    max-width: 330px;
    justify-self: end;
    filter: drop-shadow(0 0 12px rgba(67, 225, 214, 0.3));
}

.feature-card {
    height: 100%;
    min-height: 185px;
    padding: 1.15rem 1.2rem 1rem;
    border-radius: 16px;
    border: 1px solid #1b3548;
    background: linear-gradient(145deg, #0e1e2c, #0a1723);
    transition: transform 160ms ease, border-color 160ms ease;
}

.feature-card:hover {
    transform: translateY(-3px);
    border-color: #287e83;
}

.feature-kicker {
    color: #56d9d0;
    font-size: 0.69rem;
    font-weight: 800;
    letter-spacing: 0.13em;
    text-transform: uppercase;
}

.feature-title {
    color: #ecf5f9;
    font-size: 1.08rem;
    font-weight: 700;
    margin: 0.6rem 0 0.35rem;
}

.feature-copy {
    min-height: 3.4rem;
    color: #9eb3c3;
    font-size: 0.88rem;
    line-height: 1.5;
}

.stButton > button,
div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(110deg, #0a8c8b, #0b777e);
    color: #ffffff;
    border: 1px solid #1b9b9a;
    border-radius: 10px;
    font-weight: 700;
    min-height: 2.65rem;
    padding: 0.55rem 1.1rem;
    transition: filter 150ms ease, transform 150ms ease;
}

.stButton > button:hover,
div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    filter: brightness(1.15);
    border-color: #54d9d1;
    color: #ffffff;
    transform: translateY(-1px);
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #102333, #0b1926);
    border: 1px solid #1c3a4d;
    padding: 16px 18px;
    border-radius: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #a4b8c8;
}

div[data-testid="stMetricValue"] {
    color: #68ded5;
}

div[data-testid="stForm"] {
    background: linear-gradient(145deg, #0e1e2c, #0b1926);
    padding: clamp(1rem, 2vw, 1.5rem);
    border-radius: 18px;
    border: 1px solid #1b394b;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #1b3548;
    border-radius: 15px;
    background: rgba(13, 29, 43, 0.55);
}

[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {
    background-color: #102333;
    border-color: #284356;
    color: #e7eef6;
}

[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #17aaa4, #68ded5);
}

[data-testid="stAlert"] {
    border: 1px solid #284456;
    border-radius: 13px;
    background: #0e2030;
}

[data-testid="stDataFrame"], [data-testid="stTable"] {
    background: #0d1d2b;
    border: 1px solid #1b3548;
    border-radius: 12px;
}

.stCaption, [data-testid="stCaptionContainer"] {
    color: #a4b7c8;
}

@media (max-width: 760px) {
    .hero-panel {
        grid-template-columns: 1fr;
    }

    .hero-pulse {
        max-width: 230px;
        justify-self: start;
    }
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
            "Dataset Intelligence",
            "Risk Prediction",
            "Model Performance",
            "Precautions & Awareness",
            "Cardiovascular Education",
            "About Project"
        ],
        label_visibility="visible",
        key="main_navigation",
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

summary_path = C.RESULTS / "summary.json"
if summary_path.exists():
    try:
        info = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        st.error(f"Could not read the model summary file: {error}")
        st.stop()
else:
    info = {}


def show_image(name):
    path = C.RESULTS / name

    if path.exists():
        st.image(str(path), **_stretch_width_options(st.image))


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


def render_dataset_intelligence():
    section_heading(
        "Dataset Intelligence",
        "All counts and charts below are calculated from the configured CSV file."
    )
    try:
        dataframe = load_dataset(C.DATA)
    except (FileNotFoundError, OSError, pd.errors.ParserError, UnicodeError) as error:
        st.error(f"Unable to load the dataset: {error}")
        return

    details = describe_dataset(dataframe, C.DATASET_TARGET_COLUMN)
    first, second, third, fourth = st.columns(4)
    with first:
        metric_card("Records", str(details["records"]), "Rows in the dataset file")
    with second:
        metric_card("Features", str(details["feature_count"]), "Columns excluding the target")
    with third:
        metric_card("Missing values", str(details["missing_values"]), "Observed blank or '?' values")
    with fourth:
        metric_card("Duplicate rows", str(details["duplicate_records"]), "Exact duplicate records")

    st.divider()
    section_heading("Columns and data types")
    schema = pd.DataFrame({
        "Column": dataframe.columns,
        "Description": [
            C.LABELS.get(column, "Target label" if column == C.DATASET_TARGET_COLUMN else "Observed dataset field")
            for column in dataframe.columns
        ],
        "Data type": [str(dataframe[column].dtype) for column in dataframe.columns],
        "Missing values": [int(dataframe[column].isna().sum()) for column in dataframe.columns],
    })
    st.dataframe(
        schema,
        **_stretch_width_options(st.dataframe),
        hide_index=True,
    )

    target = C.DATASET_TARGET_COLUMN
    if not details["target_available"]:
        st.warning(
            f"Target column '{target}' is not present. Available columns: "
            f"{', '.join(map(str, dataframe.columns)) or 'none'}. "
            "Target distribution and model-class charts are unavailable."
        )
    else:
        target_col, class_col = st.columns(2)
        with target_col:
            section_heading("Observed target distribution")
            counts = dataframe[target].value_counts(dropna=False).sort_index()
            st.bar_chart(counts, color="#42d7d0")
        with class_col:
            section_heading("Model class distribution")
            target_values = pd.to_numeric(dataframe[target], errors="coerce")
            if target == "num" and target_values.notna().any():
                classes = target_values.dropna().gt(0).map(
                    {False: "No disease label", True: "Disease label"}
                ).value_counts().reindex(["No disease label", "Disease label"], fill_value=0)
                st.bar_chart(classes, color="#e65b6a")
                st.caption("Matches the existing training target: num > 0 is labeled disease.")
            else:
                st.bar_chart(counts, color="#e65b6a")
                st.caption("Showing the target labels exactly as stored in the dataset.")

    st.divider()
    section_heading("Feature distributions")
    features = [column for column in dataframe.columns if column != target]
    if not features:
        st.info("No feature columns are available to chart.")
    else:
        selected = st.selectbox("Choose a feature", features, key="dataset_feature")
        values = dataframe[selected].dropna()
        if values.empty:
            st.info(f"No non-missing values are available for '{selected}'.")
        else:
            fig, ax = plt.subplots(figsize=(9, 4))
            if pd.api.types.is_numeric_dtype(values):
                ax.hist(values, bins=min(24, max(5, values.nunique())), color="#35c9c1", edgecolor="#07111c")
                ax.set_ylabel("Records")
            else:
                values.astype(str).value_counts().head(20).sort_values().plot.barh(
                    ax=ax, color="#35c9c1"
                )
                ax.set_xlabel("Records")
            ax.set_title(f"Observed distribution: {selected}", color="#eaf5fb")
            ax.set_facecolor("#0d1d2b")
            fig.patch.set_facecolor("#0d1d2b")
            ax.tick_params(colors="#b9c9d6")
            for spine in ax.spines.values():
                spine.set_color("#355064")
            st.pyplot(fig, **_stretch_width_options(st.pyplot))
            plt.close(fig)

    st.divider()
    section_heading("Feature relationships")
    numeric = dataframe.select_dtypes(include="number")
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    if len(numeric.columns) < 2:
        st.info("At least two varying numeric columns are required for relationship charts.")
    else:
        x_col, y_col = st.columns(2)
        with x_col:
            x_feature = st.selectbox("X-axis feature", numeric.columns, key="relationship_x")
        with y_col:
            y_options = [column for column in numeric.columns if column != x_feature]
            y_feature = st.selectbox("Y-axis feature", y_options, key="relationship_y")
        chart_data = numeric[[x_feature, y_feature]].dropna()
        if chart_data.empty:
            st.info("There are no complete rows for the selected feature pair.")
        else:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.scatter(chart_data[x_feature], chart_data[y_feature], alpha=0.65, color="#35c9c1")
            ax.set_xlabel(x_feature, color="#dce8f1")
            ax.set_ylabel(y_feature, color="#dce8f1")
            ax.set_facecolor("#0d1d2b")
            fig.patch.set_facecolor("#0d1d2b")
            ax.tick_params(colors="#b9c9d6")
            st.pyplot(fig, **_stretch_width_options(st.pyplot))
            plt.close(fig)

    st.divider()
    section_heading("Numeric summary statistics")
    numeric_summary = details["numeric_summary"]
    if numeric_summary.empty:
        st.info("No numeric columns are available for summary statistics.")
    else:
        st.dataframe(
            numeric_summary,
            **_stretch_width_options(st.dataframe),
        )

    section_heading("Correlation heatmap")
    correlation = numeric.corr()
    if correlation.empty:
        st.info("No numeric feature pairs are available for correlation analysis.")
    else:
        fig, ax = plt.subplots(figsize=(max(7, len(correlation.columns) * 0.65), 6))
        image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(correlation.index)), correlation.index)
        ax.tick_params(colors="#b9c9d6")
        fig.colorbar(image, ax=ax, label="Correlation")
        fig.patch.set_facecolor("#0d1d2b")
        st.pyplot(fig, **_stretch_width_options(st.pyplot))
        plt.close(fig)


def render_precautions():
    section_heading("Heart-health awareness")
    st.caption(
        "General education only—not personal medical advice, diagnosis, or treatment."
    )
    for title, description in PRECAUTION_TOPICS:
        with st.container(border=True):
            st.markdown(f"### {title}")
            st.write(description)

    routine_col, emergency_col = st.columns(2)
    with routine_col:
        st.info(f"**Routine consultation**\n\n{ROUTINE_CARE}")
    with emergency_col:
        st.error(f"**Possible emergency**\n\n{EMERGENCY_SIGNS}")


def render_cardiovascular_education():
    section_heading(
        "Cardiovascular concepts",
        "These cards describe general educational concepts, not stages produced by this model."
    )
    st.warning(
        "The machine-learning model does not identify cardiovascular disease stages, "
        "predict progression, or determine whether an individual has a condition."
    )
    for index in range(0, len(DISEASE_EDUCATION), 2):
        columns = st.columns(2)
        for column, (title, description) in zip(
            columns, DISEASE_EDUCATION[index:index + 2]
        ):
            with column:
                with st.container(border=True):
                    st.markdown(f"### {title}")
                    st.write(description)
    st.info("Clinical assessment and care decisions belong with qualified health professionals.")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.markdown(
        """
        <section class="hero-panel">
          <div>
            <div class="hero-kicker">CARDIOX AI · RESEARCH DASHBOARD</div>
            <h1 class="hero-heading">See the signal.<br><span>Understand the model.</span></h1>
            <p class="hero-copy">
              Explore cardiovascular dataset patterns, inspect transparent model outputs,
              and learn the clinical concepts behind the research.
            </p>
          </div>
          <div class="hero-pulse" aria-hidden="true">
            <svg viewBox="0 0 360 150" role="presentation">
              <defs>
                <linearGradient id="pulseGlow" x1="0" x2="1">
                  <stop offset="0%" stop-color="#1b898e"/>
                  <stop offset="55%" stop-color="#6ce2d7"/>
                  <stop offset="100%" stop-color="#d65d6b"/>
                </linearGradient>
              </defs>
              <path d="M4 78 H75 L96 78 L111 54 L129 106 L151 25 L174 91
                       L190 68 L207 78 H356"
                    fill="none" stroke="url(#pulseGlow)" stroke-width="4"
                    stroke-linecap="round" stroke-linejoin="round"/>
              <circle cx="151" cy="25" r="6" fill="#6ce2d7"/>
            </svg>
          </div>
        </section>
        """,
        unsafe_allow_html=True
    )

    overview = st.columns(3)
    with overview[0]:
        st.metric("Dataset records", info.get("rows", "Unavailable"))
    with overview[1]:
        st.metric("Model input features", len(C.FEATURES))
    with overview[2]:
        st.metric("Selected model", info.get("best", "Unavailable"))

    st.markdown('<div class="section-title">Explore the research suite</div>', unsafe_allow_html=True)
    st.caption("Choose a workspace below or use the navigation menu.")

    feature_cards = (
        (
            "01 / MODEL OUTPUT",
            "Risk prediction",
            "Run the existing ensemble model, review configurable output bands, inspect SHAP factors, and play a spoken explanation.",
            "Risk Prediction",
        ),
        (
            "02 / DATA EXPLORATION",
            "Dataset intelligence",
            "Inspect actual records, missing values, class balance, feature distributions, relationships, and correlations.",
            "Dataset Intelligence",
        ),
        (
            "03 / HEART HEALTH",
            "Precautions & awareness",
            "Read general prevention information and distinguish routine consultation from possible emergency warning signs.",
            "Precautions & Awareness",
        ),
        (
            "04 / LEARN",
            "Cardiovascular education",
            "Explore accessible explanations of risk factors, atherosclerosis, coronary disease, and possible complications.",
            "Cardiovascular Education",
        ),
        (
            "05 / EVALUATION",
            "Model performance",
            "Review the existing model metrics, ROC curves, confusion matrices, and evaluation reports.",
            "Model Performance",
        ),
    )
    card_columns = st.columns(3)
    for index, (kicker, title, description, destination) in enumerate(feature_cards):
        with card_columns[index % 3]:
            with st.container(border=True):
                st.markdown(
                    f'<div class="feature-kicker">{kicker}</div>'
                    f'<div class="feature-title">{title}</div>'
                    f'<div class="feature-copy">{description}</div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Open {title}",
                    key=f"home_{index}",
                    on_click=navigate_to,
                    args=(destination,),
                    **_stretch_width_options(st.button),
                )

    st.caption(DISCLAIMER)


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

elif page == "Dataset Intelligence":

    st.markdown(
        '<div class="main-title">Dataset Intelligence</div>',
        unsafe_allow_html=True
    )
    render_dataset_intelligence()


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
            **_stretch_width_options(st.form_submit_button),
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
                category = result["category"]
                risk_colors = {
                    "Low": "#35c9a5",
                    "Moderate": "#e6b84a",
                    "High": "#ef6675",
                }
                st.markdown(
                    f'<div style="font-size:28px;font-weight:800;color:{risk_colors[category]}">'
                    f'{category} Risk</div>',
                    unsafe_allow_html=True,
                )

            with probability_col:

                st.metric(
                    "Model-output probability",
                    f"{result['probability']:.1%}"
                )

            st.progress(
                float(result["probability"])
            )

            low_threshold = C.LOW_RISK_MAX_PROBABILITY
            moderate_threshold = C.MODERATE_RISK_MAX_PROBABILITY
            st.caption(
                "Academic model-output bands (config.py): "
                f"Low Risk < {low_threshold:.0%}; "
                f"Moderate Risk ≥ {low_threshold:.0%} and < {moderate_threshold:.0%}; "
                f"High Risk ≥ {moderate_threshold:.0%}. "
                "These are configurable research bands, not clinical thresholds."
            )
            category_reason = {
                "Low": f"The output is below the configured {low_threshold:.0%} low-band boundary.",
                "Moderate": (
                    f"The output is at least {low_threshold:.0%} and below "
                    f"{moderate_threshold:.0%}."
                ),
                "High": f"The output is at or above the configured {moderate_threshold:.0%} high-band boundary.",
            }
            st.write(category_reason[category])
            st.caption(
                "This probability is the model's output for this input—not an actual "
                "clinical cardiovascular-risk percentage or a diagnosis."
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
                **_stretch_width_options(st.pyplot),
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

            spoken_factors = [
                f"{C.LABELS[feature]} {('increased' if score > 0 else 'decreased')} "
                f"the model output by {abs(score) * 100:.2f} percentage points"
                for feature, score in top_features
            ]
            render_voice_assistant(
                category,
                float(result["probability"]),
                spoken_factors,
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


elif page == "Precautions & Awareness":

    st.markdown(
        '<div class="main-title">Precautions & Awareness</div>',
        unsafe_allow_html=True
    )
    render_precautions()


elif page == "Cardiovascular Education":

    st.markdown(
        '<div class="main-title">Cardiovascular Education</div>',
        unsafe_allow_html=True
    )
    render_cardiovascular_education()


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
            **_stretch_width_options(st.dataframe),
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
        **_stretch_width_options(st.dataframe),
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

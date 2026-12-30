import base64
import html
import json
from pathlib import Path
from typing import Callable

import streamlit as st

import config as C
from src.prediction import (
    educational_precautions,
    severity_class_guidance,
    severity_model_available,
)
from voice_assistant import render_voice_assistant


_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "dashboard"
_MODEL_CREDITS = {
    "heart": {
        "name": "Heart",
        "uid": "3f8072336ce94d18b3d0d055a1ece089",
        "preview": "heart_preview.jpg",
    },
    "lungs": {
        "name": "Lungs",
        "uid": "ce09f4099a68467880f46e61eb9a3531",
        "preview": "lungs_preview.jpg",
    },
    "brain": {
        "name": "Brain",
        "uid": "54f1704b47324a3f8063a18176ab7a82",
        "preview": "brain_preview.jpg",
    },
}
_PRIMARY_NAVIGATION = (
    ("Overview", "Overview"),
    ("AI Prediction", "Advanced Prediction"),
    ("Heart Analysis", "Interactive 3D Cardiac Anatomy"),
    ("Dataset Intelligence", "Dataset Intelligence"),
    ("Analytics", "3D Analytics Lab"),
)
_MODULE_DESCRIPTIONS = {
    "Advanced Prediction": "Enter the 13 model attributes and review a cardiovascular model output.",
    "Explainable AI Center": "Inspect feature contributions and SHAP explanations.",
    "ECG Image Analysis": "Explore ECG image analysis and its related educational views.",
    "Human Anatomy Gallery": "Browse the project’s cardiovascular anatomy reference images.",
    "Interactive 3D Cardiac Anatomy": "Rotate and inspect the interactive educational heart model.",
    "AI Cardiac Digital Twin – Interactive Heart Explorer": "Explore the project’s interactive cardiac concept view.",
    "3D Analytics Lab": "Explore interactive three-dimensional dataset visualizations.",
    "Dataset Intelligence": "Review dataset records, feature distributions, and quality.",
    "Model Performance": "Review evaluation metrics for the trained prediction models.",
    "Precautions & Awareness": "Read cardiovascular precautions and awareness information.",
    "Cardiovascular Education": "Explore cardiovascular topics and educational material.",
    "Project Architecture": "Review the project’s data and machine-learning workflow.",
}
_ANATOMY_NOTES = {
    "Superior Vena Cava": "Returns blood from the upper body to the right atrium.",
    "Aorta": "Carries blood from the left ventricle to the body.",
    "Right Atrium": "Receives blood returning to the heart from the body.",
    "Left Atrium": "Receives oxygen-rich blood returning from the lungs.",
    "Right Ventricle": "Pumps blood toward the lungs through the pulmonary artery.",
    "Left Ventricle": "Pumps blood from the heart to the body through the aorta.",
    "Inferior Vena Cava": "Returns blood from the lower body to the right atrium.",
}
_ANATOMY_POSITIONS = {
    "Superior Vena Cava": "label-svc",
    "Aorta": "label-aorta",
    "Right Atrium": "label-ra",
    "Left Atrium": "label-la",
    "Right Ventricle": "label-rv",
    "Left Ventricle": "label-lv",
    "Inferior Vena Cava": "label-ivc",
}
_ICON_PATHS = {
    "pulse": (
        "M3 12h4l2.2-6 4.1 12 2.2-6H21"
    ),
    "heart": (
        "M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1.1-1.1a5.5 "
        "5.5 0 0 0-7.8 7.8l1.1 1.1L12 21l7.8-7.5 1.1-1.1a5.5 "
        "5.5 0 0 0-.1-7.8Z"
    ),
    "drop": (
        "M12 2.5S5.5 10 5.5 14.5a6.5 6.5 0 0 0 13 0C18.5 "
        "10 12 2.5 12 2.5Z M9 15.5a3 3 0 0 0 3 3"
    ),
    "activity": (
        "M3 12h4l2-5 4 10 2.5-6H21"
    ),
    "vessels": (
        "M12 3v18 M7 7c0-2 2-3 5-3s5 1 5 3-2 3-5 3-5 1-5 3 "
        "2 3 5 3 5 1 5 3-2 3-5 3-5-1-5-3"
    ),
}


def _icon(name: str, class_name: str = "dashboard-icon") -> str:
    path = _ICON_PATHS[name]
    return (
        f'<svg class="{class_name}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true"><path d="{path}"/>'
        "</svg>"
    )


def _svg_data_uri(name: str) -> str:
    contents = (_ASSET_DIR / name).read_bytes()
    encoded = base64.b64encode(contents).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def dashboard_styles(dark_mode: bool = False, reduced_motion: bool = False) -> str:
    if dark_mode:
        variables = """
            --cx-app-bg: radial-gradient(circle at 50% 30%, #383065 0%, #211e3d 56%, #19182f 100%);
            --cx-card-bg: rgba(37, 34, 65, 0.88);
            --cx-card-border: rgba(221, 214, 255, 0.18);
            --cx-ink: #f5f2ff;
            --cx-muted: #c4bfd9;
            --cx-soft: #322d54;
            --cx-shadow: 0 10px 28px rgba(8, 6, 25, 0.24);
        """
    else:
        variables = """
            --cx-app-bg: radial-gradient(circle at 50% 35%, rgba(205,195,255,.68), transparent 49%), linear-gradient(135deg,#e9e5ff 0%,#f5f2ff 51%,#e8eaff 100%);
            --cx-card-bg: rgba(255, 255, 255, 0.76);
            --cx-card-border: rgba(255, 255, 255, 0.92);
            --cx-ink: #272348;
            --cx-muted: #696287;
            --cx-soft: #f1edff;
            --cx-shadow: 0 9px 28px rgba(93, 76, 158, 0.09);
        """

    motion_rule = (
        "*, *::before, *::after { animation-duration: .01ms !important; "
        "transition-duration: .01ms !important; scroll-behavior: auto !important; }"
        if reduced_motion
        else ""
    )
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {{
        {variables}
    }}

    .stApp {{
        background: var(--cx-app-bg) !important;
        color: var(--cx-ink);
        font-family: Inter, sans-serif;
    }}

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {{
        background: transparent;
    }}

    section[data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"] {{
        display: none !important;
    }}

    header[data-testid="stHeader"] {{
        background: transparent;
    }}

    [data-testid="stToolbar"],
    .stAppDeployButton {{
        display: none !important;
    }}

    .block-container {{
        max-width: 1600px;
        padding: .75rem 1.25rem 1.5rem;
    }}

    [data-testid="stHorizontalBlock"] {{
        align-items: center;
        gap: .8rem;
    }}

    h1, h2, h3, h4 {{
        color: var(--cx-ink);
        letter-spacing: -.035em;
    }}

    p, label, [data-testid="stCaptionContainer"] {{
        color: var(--cx-muted);
    }}

    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: var(--cx-card-bg);
        border: 1px solid var(--cx-card-border);
        border-radius: 20px;
        box-shadow: var(--cx-shadow);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }}

    .stButton > button,
    [data-testid="stPopover"] > button {{
        border: 1px solid rgba(151, 126, 234, .14);
        border-radius: 12px;
        color: var(--cx-ink);
        background: rgba(255,255,255,.58);
        font-weight: 600;
        min-height: 38px;
        transition: transform .18s ease, box-shadow .18s ease, background .18s ease;
    }}

    .stButton > button:hover,
    [data-testid="stPopover"] > button:hover {{
        border-color: rgba(126, 99, 222, .35);
        box-shadow: 0 5px 16px rgba(108, 86, 190, .12);
        transform: translateY(-1px);
    }}

    .stButton > button[kind="primary"] {{
        background: linear-gradient(110deg, #765fe0, #a27ce9);
        border-color: transparent;
        color: #fff;
        box-shadow: 0 5px 14px rgba(117, 94, 210, .2);
    }}

    [data-testid="stPopover"] > button {{
        width: 100%;
    }}

    .stTextInput input,
    .stNumberInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] {{
        background: var(--cx-card-bg) !important;
        color: var(--cx-ink) !important;
        border-color: var(--cx-card-border) !important;
        border-radius: 11px !important;
    }}

    div[data-testid="stMetric"] {{
        background: var(--cx-card-bg);
        border: 1px solid var(--cx-card-border);
        border-radius: 16px;
    }}

    div[data-testid="stPlotlyChart"] {{
        background: transparent;
        border-radius: 14px;
    }}

    [data-testid="stImage"] img {{
        border-radius: 14px;
    }}

    .dashboard-brand {{
        display: flex;
        align-items: center;
        gap: 10px;
        min-height: 42px;
        color: var(--cx-ink);
        white-space: nowrap;
        font-size: 15px;
        font-weight: 800;
        letter-spacing: -.025em;
    }}

    .dashboard-brand-mark {{
        display: inline-flex;
        width: 38px;
        height: 38px;
        align-items: center;
        justify-content: center;
        border-radius: 50%;
        color: #fff;
        background: linear-gradient(145deg, #795fe1, #b68cf1);
        box-shadow: 0 5px 14px rgba(128, 99, 221, .28);
    }}

    .dashboard-brand-mark svg {{
        width: 22px;
        height: 22px;
    }}

    .dashboard-nav-label button {{
        white-space: nowrap;
        font-size: .76rem;
        padding: 0 .45rem;
    }}

    .dashboard-profile-avatar {{
        width: 40px;
        height: 40px;
        border-radius: 50%;
        object-fit: cover;
        border: 2px solid rgba(255,255,255,.9);
        box-shadow: 0 3px 12px rgba(57, 48, 101, .12);
    }}

    .dashboard-page-heading {{
        color: var(--cx-ink);
        font-size: 1.72rem;
        font-weight: 750;
        letter-spacing: -.045em;
        line-height: 1.15;
        margin: .25rem 0 .4rem;
    }}

    .dashboard-page-heading span {{
        color: #fff;
        padding: .04em .25em .08em;
        border-radius: 9px;
        background: linear-gradient(105deg, #8164e6, #a77de9);
        box-decoration-break: clone;
    }}

    .dashboard-greeting {{
        color: var(--cx-ink);
        font-weight: 600;
        margin: .25rem 0 .4rem;
    }}

    .dashboard-subtitle {{
        color: var(--cx-muted);
        font-size: .82rem;
        line-height: 1.45;
        margin-bottom: .65rem;
    }}

    .dashboard-sample-pill {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 9px;
        margin: 0 0 10px;
        border: 1px solid rgba(133, 104, 221, .17);
        border-radius: 999px;
        color: #6653b5;
        background: rgba(255,255,255,.58);
        font-size: .65rem;
        font-weight: 700;
        letter-spacing: .045em;
        text-transform: uppercase;
    }}

    .dashboard-card-title {{
        color: var(--cx-ink);
        font-size: .9rem;
        font-weight: 700;
        line-height: 1.2;
    }}

    .dashboard-card-kicker {{
        color: var(--cx-muted);
        font-size: .65rem;
        font-weight: 600;
        letter-spacing: .04em;
        text-transform: uppercase;
    }}

    .dashboard-icon {{
        display: inline-block;
        width: 19px;
        height: 19px;
        flex: 0 0 auto;
        color: #554c8b;
        vertical-align: middle;
    }}

    .dashboard-reading {{
        display: flex;
        align-items: baseline;
        gap: 6px;
        margin: 8px 0 7px;
        color: var(--cx-ink);
    }}

    .dashboard-reading strong {{
        font-size: 1.7rem;
        font-weight: 750;
        letter-spacing: -.055em;
        line-height: 1;
    }}

    .dashboard-reading span {{
        color: var(--cx-muted);
        font-size: .78rem;
    }}

    .dashboard-badge {{
        display: inline-block;
        padding: 3px 8px;
        border-radius: 999px;
        color: #7a4aa5;
        background: #f2e7fb;
        font-size: .68rem;
        font-weight: 700;
        vertical-align: middle;
    }}

    .dashboard-progress {{
        position: relative;
        height: 8px;
        margin: 14px 0 5px;
        border-radius: 999px;
        background: #ebe7f8;
    }}

    .dashboard-progress > span {{
        display: block;
        height: 100%;
        border-radius: inherit;
        background: linear-gradient(90deg, #8b70ec, #b38cf0);
    }}

    .dashboard-progress-labels {{
        display: flex;
        justify-content: space-between;
        color: var(--cx-muted);
        font-size: .66rem;
    }}

    .dashboard-footnote {{
        color: var(--cx-muted);
        font-size: .66rem;
        line-height: 1.35;
        margin-top: 5px;
    }}

    .dashboard-panel-heading {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 0 0 .45rem;
        color: var(--cx-ink);
        font-size: .9rem;
        font-weight: 700;
    }}

    .dashboard-orb {{
        display: flex;
        justify-content: center;
        margin: 0 auto .25rem;
    }}

    .dashboard-orb img {{
        width: 112px;
        height: 112px;
        object-fit: contain;
        filter: drop-shadow(0 10px 18px rgba(109, 82, 224, .2));
    }}

    .dashboard-assistant-greeting {{
        color: var(--cx-ink);
        font-size: 1.12rem;
        font-weight: 750;
        letter-spacing: -.04em;
        line-height: 1.2;
        text-align: center;
    }}

    .dashboard-assistant-title {{
        margin: .3rem 0 .2rem;
        color: var(--cx-ink);
        font-size: 1rem;
        font-weight: 750;
        text-align: center;
    }}

    .dashboard-assistant-title span {{
        padding: .08em .35em;
        border-radius: 8px;
        color: white;
        background: linear-gradient(105deg, #8062e3, #aa7de9);
    }}

    .dashboard-assistant-subtitle {{
        margin-bottom: .55rem;
        color: var(--cx-muted);
        font-size: .75rem;
        text-align: center;
    }}

    .dashboard-selector-label {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: .2rem 0 .45rem;
        color: var(--cx-ink);
        font-size: .76rem;
        font-weight: 700;
    }}

    .dashboard-selector-label small {{
        color: var(--cx-muted);
        font-size: .63rem;
        font-weight: 500;
    }}

    .dashboard-module-title {{
        color: var(--cx-ink);
        font-size: .9rem;
        font-weight: 700;
        line-height: 1.3;
    }}

    .dashboard-module-description {{
        min-height: 3.2em;
        margin: .45rem 0 .7rem;
        color: var(--cx-muted);
        font-size: .75rem;
        line-height: 1.45;
    }}

    .dashboard-feature-row {{
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 7px;
        padding: 5px 0;
        border-bottom: 1px solid rgba(117, 99, 180, .1);
        color: var(--cx-muted);
        font-size: .68rem;
    }}

    .dashboard-feature-row strong {{
        color: var(--cx-ink);
        font-size: .7rem;
        text-align: right;
    }}

    .dashboard-asset-credit {{
        color: var(--cx-muted);
        font-size: .62rem;
        line-height: 1.35;
        text-align: center;
    }}

    .dashboard-asset-credit a {{
        color: #6450b5;
        text-decoration: none;
    }}

    .dashboard-header-divider {{
        height: 1px;
        margin: .25rem 0 .85rem;
        background: rgba(117, 99, 180, .12);
    }}

    @media (max-width: 1000px) {{
        .block-container {{
            padding-left: .75rem;
            padding-right: .75rem;
        }}
        .dashboard-nav-label button {{
            font-size: .66rem;
            padding: 0 .2rem;
        }}
    }}

    @media (max-width: 760px) {{
        .dashboard-brand {{
            font-size: .8rem;
        }}
        .dashboard-brand-mark {{
            width: 32px;
            height: 32px;
        }}
        .dashboard-page-heading {{
            font-size: 1.45rem;
        }}
    }}

    {motion_rule}
    </style>
    """


def render_dashboard_header(
    active_page: str,
    pages: list[str],
    navigate: Callable[[str], None],
) -> None:
    brand_column, navigation_column, actions_column, profile_column = st.columns(
        [1.55, 5.35, 1.35, 1.4],
        gap="small",
    )
    with brand_column:
        st.markdown(
            '<div class="dashboard-brand"><span class="dashboard-brand-mark">'
            f'{_icon("pulse")}</span><span>CARDIOX AI</span></div>',
            unsafe_allow_html=True,
        )

    with navigation_column:
        nav_columns = st.columns([.86, 1.12, 1.18, 1.5, .82], gap="small")
        for index, (label, target) in enumerate(_PRIMARY_NAVIGATION):
            with nav_columns[index]:
                st.markdown('<div class="dashboard-nav-label">', unsafe_allow_html=True)
                st.button(
                    label,
                    key=f"dashboard_nav_{index}",
                    type="primary" if active_page == target else "secondary",
                    use_container_width=True,
                    on_click=navigate,
                    args=(target,),
                )
                st.markdown("</div>", unsafe_allow_html=True)

    with actions_column:
        action_columns = st.columns([.8, .8, .8], gap="small")
        with action_columns[0]:
            dark_mode = st.session_state.get("dashboard_dark_mode", False)
            if st.button(
                "☾" if dark_mode else "☼",
                key="dashboard_theme_button",
                help="Toggle light and dark themes",
                use_container_width=True,
            ):
                st.session_state["dashboard_dark_mode"] = not dark_mode
                st.rerun()
        with action_columns[1]:
            if st.button(
                "🔔",
                key="dashboard_notification_button",
                help="Notifications",
                use_container_width=True,
            ):
                st.toast("You are all caught up.")
        with action_columns[2]:
            with st.popover("⚙", help="Settings and project modules", use_container_width=True):
                st.markdown("#### Dashboard settings")
                st.checkbox("Reduce motion", key="dashboard_reduce_motion")
                st.caption("Academic research prototype · not a medical device")
                st.divider()
                st.markdown("#### More project modules")
                primary_targets = {target for _, target in _PRIMARY_NAVIGATION}
                for index, target in enumerate(
                    page for page in pages if page not in primary_targets
                ):
                    st.button(
                        target,
                        key=f"dashboard_more_{index}",
                        use_container_width=True,
                        on_click=navigate,
                        args=(target,),
                    )

    with profile_column:
        avatar_column, name_column = st.columns([.5, 1.25], gap="small")
        with avatar_column:
            avatar = _svg_data_uri("profile_avatar.svg")
            st.markdown(
                f'<img class="dashboard-profile-avatar" src="{avatar}" '
                'alt="Kevin male demo profile avatar">',
                unsafe_allow_html=True,
            )
        with name_column:
            with st.popover("Kevin⌄", help="Demo profile", use_container_width=True):
                st.markdown("#### Kevin")
                st.caption("Demo administrator profile")
                st.caption("No account or personal profile data is connected.")

    st.markdown('<div class="dashboard-header-divider"></div>', unsafe_allow_html=True)


def _render_heart_model(selected_structure: str | None = None, height: int = 550) -> None:
    model_key = st.session_state.get("dashboard_anatomy", "heart")
    if model_key not in _MODEL_CREDITS:
        model_key = "heart"
    model = _MODEL_CREDITS[model_key]
    model_url = (
        f"https://sketchfab.com/models/{model['uid']}/embed"
        "?autostart=1&preload=1&transparent=1&ui_theme=light"
        "&ui_infos=0&ui_controls=0&ui_watermark=0&ui_watermark_link=0"
        "&ui_help=0&ui_settings=0&ui_vr=0&ui_fullscreen=0"
    )
    labels = ""
    connectors = ""
    selected_key = (selected_structure or "").casefold()
    if model_key == "heart":
        labels = "\n".join(
            (
                f'<button type="button" class="anatomy-tag {position}'
                f'{" is-selected" if title.casefold() == selected_key else ""}" '
                f'data-structure="{html.escape(title, quote=True)}">'
                f'<span class="tag-icon">{_icon("heart", "tag-heart-icon")}</span>'
                f'<span>{html.escape(title)}</span></button>'
            )
            for title, position in _ANATOMY_POSITIONS.items()
        )
        connectors = """
            <path d="M230 112 L390 154"/><path d="M770 106 L610 150"/>
            <path d="M230 286 L385 286"/><path d="M770 296 L615 292"/>
            <path d="M250 438 L410 397"/><path d="M750 440 L590 402"/>
            <path d="M500 500 L500 458"/>
            <circle cx="390" cy="154" r="6"/><circle cx="610" cy="150" r="6"/>
            <circle cx="385" cy="286" r="6"/><circle cx="615" cy="292" r="6"/>
            <circle cx="410" cy="397" r="6"/><circle cx="590" cy="402" r="6"/>
            <circle cx="500" cy="458" r="6"/>
        """

    notes_json = json.dumps(_ANATOMY_NOTES).replace("<", "\\u003c")
    embed_html = """
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8">
      <style>
        * { box-sizing: border-box; }
        html, body { width: 100%; height: 100%; margin: 0; overflow: hidden; }
        body {
          color: #302b4f;
          font-family: Inter, Arial, sans-serif;
          background:
            radial-gradient(ellipse at 50% 46%, rgba(177,154,255,.26), transparent 54%),
            radial-gradient(ellipse at 50% 55%, rgba(255,255,255,.3), transparent 70%);
        }
        .model-stage { position: relative; width: 100%; height: 100%; min-height: 500px; }
        .model-frame {
          position: absolute; inset: 0; width: 100%; height: 100%;
          border: 0; background: transparent; border-radius: 20px;
        }
        .connector-lines { position: absolute; inset: 0; width: 100%; height: 100%;
          pointer-events: none; z-index: 2; overflow: visible; }
        .connector-lines path { fill: none; stroke: rgba(255,255,255,.94);
          stroke-width: 2.2; filter: drop-shadow(0 0 3px rgba(132,94,255,.65)); }
        .connector-lines circle { fill: #fff; stroke: #aa7aff; stroke-width: 4;
          filter: drop-shadow(0 0 7px #9567ff); }
        .anatomy-tag {
          position: absolute; z-index: 3; display: flex; align-items: center; gap: 7px;
          width: 136px; min-height: 42px; padding: 7px 10px;
          border: 1px solid rgba(255,255,255,.82); border-radius: 13px;
          color: #302b4f; background: rgba(255,255,255,.72);
          box-shadow: 0 4px 16px rgba(91,74,152,.1);
          backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
          font: 600 11px/1.2 Inter, Arial, sans-serif; text-align: left;
          cursor: pointer; transition: transform .18s ease, border-color .18s ease;
        }
        .anatomy-tag:hover, .anatomy-tag.is-selected {
          transform: translateY(-2px); border-color: #9c7af0;
          box-shadow: 0 5px 18px rgba(129,97,220,.22);
        }
        .tag-heart-icon { width: 17px; height: 17px; flex: 0 0 auto; color: #66549f; }
        .label-svc { left: 1.2%; top: 15%; }
        .label-aorta { right: 1.2%; top: 13%; }
        .label-ra { left: 0; top: 43%; }
        .label-la { right: 0; top: 44%; }
        .label-rv { left: 3%; top: 69%; }
        .label-lv { right: 3%; top: 70%; }
        .label-ivc { left: calc(50% - 68px); top: 84%; }
        .model-toolbar {
          position: absolute; z-index: 4; left: 50%; bottom: 1%;
          display: flex; align-items: center; gap: 10px;
          padding: 5px 9px; border: 1px solid rgba(255,255,255,.72);
          border-radius: 999px; background: rgba(255,255,255,.68);
          color: #6a6387; font: 10px Inter, Arial, sans-serif;
          transform: translateX(-50%); backdrop-filter: blur(12px);
          white-space: nowrap;
        }
        .model-toolbar button {
          padding: 4px 10px; border: 0; border-radius: 999px;
          color: #fff; background: #8d6de7; font: 600 10px Inter, Arial, sans-serif;
          cursor: pointer;
        }
        .model-status {
          position: absolute; z-index: 4; left: 50%; top: 1%;
          max-width: 82%; padding: 5px 11px; border-radius: 999px;
          color: #625a80; background: rgba(255,255,255,.55);
          font: 10px/1.35 Inter, Arial, sans-serif; text-align: center;
          transform: translateX(-50%); backdrop-filter: blur(10px);
        }
        @media (max-width: 620px) {
          .anatomy-tag { width: 112px; min-height: 36px; padding: 5px 7px; font-size: 9px; }
          .label-svc, .label-rv { left: 0; }
          .label-aorta, .label-lv { right: 0; }
          .label-ivc { left: calc(50% - 56px); }
          .tag-heart-icon { width: 14px; height: 14px; }
        }
      </style>
    </head>
    <body>
      <div class="model-stage">
        <iframe
          class="model-frame"
          id="heart-model-frame"
          title="Interactive 3D anatomical __MODEL_NAME__ model"
          src="__MODEL_URL__"
          allow="autoplay; fullscreen; xr-spatial-tracking"
          allowfullscreen>
        </iframe>
        <svg class="connector-lines" viewBox="0 0 1000 560" preserveAspectRatio="none"
             aria-hidden="true">__CONNECTORS__</svg>
        __LABELS__
        <div class="model-status" id="model-status">__MODEL_NAME__ · drag to rotate, scroll to zoom</div>
        <div class="model-toolbar">
          <span>Interactive educational model</span>
          <button type="button" id="reset-model">Reset view</button>
        </div>
      </div>
      <script>
        const anatomyNotes = __ANATOMY_NOTES__;
        const status = document.getElementById("model-status");
        document.querySelectorAll(".anatomy-tag").forEach((tag) => {
          tag.addEventListener("click", () => {
            const name = tag.dataset.structure;
            status.textContent = name + " · " + anatomyNotes[name];
            document.querySelectorAll(".anatomy-tag").forEach((item) => {
              item.classList.toggle("is-selected", item === tag);
            });
          });
        });
        document.getElementById("reset-model").addEventListener("click", () => {
          const frame = document.getElementById("heart-model-frame");
          frame.src = frame.src;
        });
      </script>
    </body>
    </html>
    """
    embed_html = (
        embed_html
        .replace("__MODEL_NAME__", html.escape(model["name"]))
        .replace("__MODEL_URL__", html.escape(model_url, quote=True))
        .replace("__CONNECTORS__", connectors)
        .replace("__LABELS__", labels)
        .replace("__ANATOMY_NOTES__", notes_json)
    )
    st.components.v1.html(embed_html, height=height, scrolling=False)


def render_anatomical_model(
    selected_structure: str | None = None,
    height: int = 620,
) -> None:
    _render_heart_model(selected_structure=selected_structure, height=height)
    st.caption(
        "3D models by neshallads (heart and lungs) and Mox3DModels (brain), "
        "Sketchfab CC BY 4.0. Generic anatomy only; not patient-specific."
    )


def _select_anatomy(model_key: str) -> None:
    st.session_state["dashboard_anatomy"] = model_key


def _cycle_anatomy(direction: int) -> None:
    keys = tuple(_MODEL_CREDITS)
    selected = st.session_state.get("dashboard_anatomy", "heart")
    index = keys.index(selected) if selected in keys else 0
    st.session_state["dashboard_anatomy"] = keys[(index + direction) % len(keys)]


def render_dashboard_overview(
    dataset,
    model_is_available: bool,
    navigate: Callable[[str], None],
    pages: list[str],
) -> None:
    st.session_state.setdefault("dashboard_anatomy", "heart")
    patient_values = st.session_state.get("last_values") or {}
    latest_result = st.session_state.get("last_result")
    left_column, center_column, right_column = st.columns(
        [1.02, 2.12, 1.02],
        gap="medium",
    )

    with left_column:
        st.markdown('<div class="dashboard-greeting">Good morning, Kevin</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dashboard-page-heading"><span>AI Cardiac</span> Intelligence</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="dashboard-subtitle">Advanced cardiovascular analysis at your fingertips.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="dashboard-sample-pill">Patient-specific model assessment</div>',
            unsafe_allow_html=True,
        )
        records_label = f"{len(dataset)} dataset records" if dataset is not None else "Dataset unavailable"
        status_label = "Model ready" if model_is_available else "Model training required"
        st.markdown(
            f'<div class="dashboard-footnote">{html.escape(status_label)} · '
            f'{html.escape(records_label)}</div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Enter or update patient data",
            key="dashboard_start_assessment",
            use_container_width=True,
            on_click=navigate,
            args=("Advanced Prediction",),
        )

        with st.container(border=True):
            title_column, action_column = st.columns([1, .2])
            with title_column:
                st.markdown(
                    f'{_icon("heart")} <span class="dashboard-card-title">AI Cardiac Risk</span>',
                    unsafe_allow_html=True,
                )
            with action_column:
                st.button(
                    "→",
                    key="dashboard_risk_open",
                    help="Open the prediction form",
                    on_click=navigate,
                    args=("Advanced Prediction",),
                )
            if latest_result is None:
                st.markdown(
                    '<div class="dashboard-reading"><strong>Not assessed</strong></div>'
                    '<div class="dashboard-footnote">Enter patient attributes to generate a model output.</div>',
                    unsafe_allow_html=True,
                )
            else:
                risk_value = round(float(latest_result["probability"]) * 100)
                category = str(latest_result["category"])
                predicted_class = latest_result.get("predicted_class")
                if predicted_class in (0, 1):
                    class_label = (
                        "Positive dataset label"
                        if predicted_class == 1
                        else "Negative dataset label"
                    )
                else:
                    class_label = "Re-run assessment to refresh the dataset label"
                st.markdown(
                    '<div class="dashboard-card-kicker">Latest patient model output</div>'
                    f'<div class="dashboard-reading"><strong>{risk_value}%</strong>'
                    f'<span class="dashboard-badge">{html.escape(category)} band</span></div>'
                    f'<div class="dashboard-footnote">{class_label} · not a diagnosis</div>'
                    f'<div class="dashboard-progress"><span style="width:{risk_value}%"></span></div>'
                    '<div class="dashboard-progress-labels"><span>0%</span>'
                    '<span>100% model probability scale</span></div>',
                    unsafe_allow_html=True,
                )
                severity = latest_result.get("severity")
                if severity is not None:
                    severity_class = int(severity["class"])
                    st.markdown(
                        f'<div class="dashboard-footnote">Cleveland research class '
                        f'{severity_class} · {float(severity["probability"]):.1%} uncalibrated class probability</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(severity_class_guidance(severity_class))
                    smallest_class = min(severity["class_counts"].values())
                    st.warning(
                        f"Research-only model: held-out macro-F1 "
                        f"{float(severity['holdout_macro_f1']):.2f}; the least "
                        f"represented class had {smallest_class} source records. "
                        "Not validated for screening or early detection."
                    )
                elif not severity_model_available():
                    st.caption(
                        "Cleveland class model is not trained. Run "
                        "python -m src.train --severity-only."
                    )
                for precaution in educational_precautions(category):
                    st.markdown(
                        f'<div class="dashboard-footnote">• {html.escape(precaution)}</div>',
                        unsafe_allow_html=True,
                    )

        with st.container(border=True):
            st.markdown(
                f'{_icon("drop")} <span class="dashboard-card-title">Resting Blood Pressure</span>',
                unsafe_allow_html=True,
            )
            blood_pressure = patient_values.get("trestbps")
            pressure_text = (
                f"{html.escape(str(blood_pressure))} mmHg"
                if blood_pressure is not None
                else "No patient input"
            )
            st.markdown(
                f'<div class="dashboard-reading"><strong>{pressure_text}</strong></div>'
                '<div class="dashboard-footnote">Patient-entered model input; historical readings are needed for a trend.</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            title_column, action_column = st.columns([1, .2])
            with title_column:
                st.markdown(
                    f'{_icon("vessels")} <span class="dashboard-card-title">Cholesterol Level</span>',
                    unsafe_allow_html=True,
                )
            with action_column:
                st.button(
                    "→",
                    key="dashboard_cholesterol_open",
                    help="Open Dataset Intelligence",
                    on_click=navigate,
                    args=("Dataset Intelligence",),
                )
            cholesterol = patient_values.get("chol")
            cholesterol_text = (
                f"{html.escape(str(cholesterol))} mg/dL"
                if cholesterol is not None
                else "No patient input"
            )
            st.markdown(
                f'<div class="dashboard-reading"><strong>{cholesterol_text}</strong></div>'
                '<div class="dashboard-footnote">Patient-entered input; interpretation requires clinical context.</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown(
                f'<div class="dashboard-panel-heading">{_icon("heart")} '
                '<span>Patient Data Summary</span></div>',
                unsafe_allow_html=True,
            )
            if patient_values:
                summary_columns = st.columns(2, gap="small")
                for index, feature in enumerate(C.FEATURES):
                    value = html.escape(str(patient_values.get(feature, "Not entered")))
                    label = html.escape(C.LABELS.get(feature, feature))
                    with summary_columns[index % 2]:
                        st.markdown(
                            '<div class="dashboard-feature-row">'
                            f'<span>{label}</span><strong>{value}</strong></div>',
                            unsafe_allow_html=True,
                        )
                st.caption("Values reflect the latest submitted model inputs; categorical fields use model codes.")
            else:
                st.caption("Patient attributes will appear here after you complete an assessment.")

    with center_column:
        st.markdown(
            '<div class="dashboard-selector-label"><span>Generic 3D anatomy explorer</span>'
            '<small>Educational model · not patient-specific</small></div>',
            unsafe_allow_html=True,
        )
        render_anatomical_model(height=560)
        st.markdown(
            '<div class="dashboard-selector-label"><span>Explore anatomy</span>'
            '<small>Sample 3D models</small></div>',
            unsafe_allow_html=True,
        )
        selector_columns = st.columns([.32, 1, 1, 1, .32], gap="small")
        with selector_columns[0]:
            st.button(
                "‹",
                key="dashboard_anatomy_previous",
                help="Previous anatomy model",
                on_click=_cycle_anatomy,
                args=(-1,),
            )
        for index, key in enumerate(("lungs", "heart", "brain"), start=1):
            with selector_columns[index]:
                st.image(str(_ASSET_DIR / _MODEL_CREDITS[key]["preview"]))
                st.button(
                    _MODEL_CREDITS[key]["name"],
                    key=f"dashboard_anatomy_{key}",
                    type="primary" if st.session_state["dashboard_anatomy"] == key else "secondary",
                    use_container_width=True,
                    on_click=_select_anatomy,
                    args=(key,),
                )
        with selector_columns[4]:
            st.button(
                "›",
                key="dashboard_anatomy_next",
                help="Next anatomy model",
                on_click=_cycle_anatomy,
                args=(1,),
            )

    with right_column:
        with st.container(border=True):
            title_column, menu_column = st.columns([1, .2])
            with title_column:
                st.markdown(
                    f'{_icon("heart")} <span class="dashboard-card-title">Maximum Heart Rate</span>',
                    unsafe_allow_html=True,
                )
            with menu_column:
                with st.popover("⋯", help="Maximum heart-rate input details"):
                    st.caption("This is the maximum heart-rate field entered for the model, not a live pulse reading.")
                    st.button(
                        "Open AI Prediction",
                        key="dashboard_hr_open",
                        on_click=navigate,
                        args=("Advanced Prediction",),
                    )
            st.markdown(
                f'<div class="dashboard-reading"><strong>{html.escape(str(patient_values.get("thalach", "No patient input")))}</strong>'
                '<span>bpm · model input</span></div>'
                '<div class="dashboard-footnote">Not a live heart-rate or ECG measurement.</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            orb_data = _svg_data_uri("assistant_orb.svg")
            st.markdown(
                f'<div class="dashboard-orb"><img src="{orb_data}" alt="Purple voice assistant visual"></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="dashboard-assistant-greeting">Hi Kevin! I&#39;m</div>'
                '<div class="dashboard-assistant-title"><span>Voice</span> Assistant</div>'
                '<div class="dashboard-assistant-subtitle">Listen to your latest model output</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="dashboard-footnote" style="text-align:center;">'
                'Browser speech · educational model output, not medical advice</div>',
                unsafe_allow_html=True,
            )
            result = st.session_state.get("last_result")
            if result is None:
                st.caption("Generate a prediction to enable its browser voice explanation.")
                st.button(
                    "Open AI Prediction",
                    key="dashboard_voice_prediction",
                    use_container_width=True,
                    on_click=navigate,
                    args=("Advanced Prediction",),
                )
            else:
                render_voice_assistant(
                    result["category"],
                    float(result["probability"]),
                    result.get("factors", []),
                )

    module_pages = [page for page in pages if page != "Overview"]
    st.markdown("## All project modules")
    st.caption(f"All {len(module_pages)} project modules are listed below.")
    module_columns = st.columns(3, gap="medium")
    for index, target in enumerate(module_pages):
        with module_columns[index % len(module_columns)]:
            with st.container(border=True):
                st.markdown(
                    f'<div class="dashboard-module-title">{html.escape(target)}</div>',
                    unsafe_allow_html=True,
                )
                description = _MODULE_DESCRIPTIONS.get(
                    target,
                    "Open this project module.",
                )
                st.markdown(
                    f'<div class="dashboard-module-description">{html.escape(description)}</div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    "Open module",
                    key=f"dashboard_module_{index}",
                    use_container_width=True,
                    on_click=navigate,
                    args=(target,),
                )

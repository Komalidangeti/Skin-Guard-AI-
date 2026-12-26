"""
SkinGuard AI: Deep Learning-Based Skin Lesion Classification for Early Melanoma Risk Screening
Main Streamlit Application Controller & Clinical Workspace

Run with:
    streamlit run app.py
"""

import os
import sys
import streamlit as st
from PIL import Image

# Ensure project root is in sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.ui.styles import get_theme_css
from src.ui.session_manager import init_session_state, clear_current_image

# Page Configuration
st.set_page_config(
    page_title="SkinGuard AI - Intelligent Skin Lesion Screening Platform",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Custom Healthcare SaaS CSS Design System
st.markdown(get_theme_css(), unsafe_allow_html=True)

# Initialize Session State
init_session_state()

# Navigation Definitions
NAV_OPTIONS = [
    "Dashboard",
    "Image Upload",
    "Image Quality Analysis",
    "Image Preprocessing",
    "Lesion Segmentation",
    "Risk Classification",
    "Grad-CAM Explainability",
    "PDF Report",
    "Model Status",
    "Analysis History"
]

NAV_ICONS = {
    "Dashboard": "📊",
    "Image Upload": "📤",
    "Image Quality Analysis": "🔍",
    "Image Preprocessing": "🧪",
    "Lesion Segmentation": "🧠",
    "Risk Classification": "🩺",
    "Grad-CAM Explainability": "🔥",
    "PDF Report": "📄",
    "Model Status": "⚙️",
    "Analysis History": "📁"
}

# --- PERSISTENT SIDEBAR NAVIGATION ---
with st.sidebar:
    logo_path = os.path.join(ROOT_DIR, "assets", "logo.png")
    if os.path.exists(logo_path):
        st.image(logo_path, width=54)

    st.markdown(
        "<div style='margin-top: 4px; margin-bottom: 16px;'>"
        "<h2 style=\"font-family: 'Playfair Display', serif; font-size: 24px; font-weight: 700; color: #FFFFFF !important; margin: 0;\">"
        "SkinGuard AI"
        "</h2>"
        "<p style='color: #E8EEE3 !important; font-size: 12px; margin: 2px 0 0 0; font-weight: 400; letter-spacing: 0.02em;'>"
        "Intelligent Skin Lesion Screening Platform"
        "</p>"
        "</div>",
        unsafe_allow_html=True
    )

    st.markdown("<hr style='border: 0.5px solid rgba(255,255,255,0.2); margin: 0 0 14px 0;'>", unsafe_allow_html=True)

    # Sidebar Navigation Radio
    current_nav_index = NAV_OPTIONS.index(st.session_state["nav_selection"]) if st.session_state["nav_selection"] in NAV_OPTIONS else 0
    selected_page = st.radio(
        "Navigation Menu",
        options=NAV_OPTIONS,
        index=current_nav_index,
        format_func=lambda x: f"{NAV_ICONS.get(x, '•')}  {x}",
        label_visibility="collapsed"
    )

    if selected_page != st.session_state["nav_selection"]:
        st.session_state["nav_selection"] = selected_page
        st.rerun()

    st.markdown("<hr style='border: 0.5px solid rgba(255,255,255,0.2); margin: 18px 0 14px 0;'>", unsafe_allow_html=True)

    # Active Image Quick Widget in Sidebar
    if st.session_state.get("current_image_rgb") is not None:
        fname = st.session_state["current_image_name"]
        w = st.session_state["current_image_shape"][1]
        h = st.session_state["current_image_shape"][0]
        
        st.markdown(
            f"<div style='background: rgba(0,0,0,0.15); border-radius: 12px; padding: 10px; margin-bottom: 12px; border: 1px solid rgba(255,255,255,0.18);'>"
            f"<div style='font-size: 10px; color: #F2E8B5; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;'>Active Patient Scan</div>"
            f"<div style='font-size: 13px; font-weight: 600; color: #FFFFFF; word-break: break-all; margin-top: 2px;'>{fname}</div>"
            f"<div style='font-size: 11px; color: #E8EEE3; margin-top: 2px;'>{w} × {h} px • In Session</div>"
            f"</div>",
            unsafe_allow_html=True
        )

        if st.button("Reset Active Image", width="stretch"):
            clear_current_image()
            st.rerun()

    # System Status Footer
    st.markdown(
        "<div style='margin-top: 20px; padding-top: 10px; font-size: 11px; color: rgba(255, 255, 255, 0.75); line-height: 1.6;'>"
        "<div><b>Engine:</b> U-Net 7.7M (Operational)</div>"
        "<div><b>Benchmark:</b> HAM10000 + ISIC 2018</div>"
        "<div><b>Version:</b> 0.7.5-beta (Milestone ~75%)</div>"
        "<div style='margin-top: 6px; color: #F2E8B5;'>B.Tech CSE Final-Year Project</div>"
        "</div>",
        unsafe_allow_html=True
    )


# --- MAIN WORKSPACE ROUTER ---
from pages import (
    dashboard,
    image_upload,
    quality_analysis,
    preprocessing,
    segmentation,
    classification,
    gradcam,
    report_generation,
    model_status,
    analysis_history
)

current_view = st.session_state["nav_selection"]

if current_view == "Dashboard":
    dashboard.render()
elif current_view == "Image Upload":
    image_upload.render()
elif current_view == "Image Quality Analysis":
    quality_analysis.render()
elif current_view == "Image Preprocessing":
    preprocessing.render()
elif current_view == "Lesion Segmentation":
    segmentation.render()
elif current_view == "Risk Classification":
    classification.render()
elif current_view == "Grad-CAM Explainability":
    gradcam.render()
elif current_view == "PDF Report":
    report_generation.render()
elif current_view == "Model Status":
    model_status.render()
elif current_view == "Analysis History":
    analysis_history.render()
else:
    dashboard.render()

# =============================================================================
# app.py — Main Streamlit Dashboard
# =============================================================================
# Professional dashboard for Alzheimer's Disease Prediction.
# All data processing is LOCAL ONLY — no external services.
#
# Usage: streamlit run streamlit_app/app.py
# =============================================================================

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

# =============================================================================
# Page configuration (must be first Streamlit command)
# =============================================================================
st.set_page_config(
    page_title="AD Prediction Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    """Main Streamlit application."""

    # ----- Sidebar Navigation -----
    st.sidebar.title("🧠 AD Prediction")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigate",
        [
            "📊 Overview",
            "📁 Upload Data",
            "📈 Patient Progression",
            "⚠️ Risk Prediction",
            "📉 Performance",
        ],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.warning(
        "⚠️ **DEMO DATA — NOT A REAL PATIENT OR CLINICAL PREDICTION.**"
    )
    st.sidebar.markdown(
        "*This tool is for academic research purposes only. "
        "It has not been validated for clinical use.*"
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("All data is processed locally. No external uploads.")

    # ----- Route to pages -----
    if page == "📊 Overview":
        from streamlit_app.pages.overview import render
        render()
    elif page == "📁 Upload Data":
        from streamlit_app.pages.upload_data import render
        render()
    elif page == "📈 Patient Progression":
        from streamlit_app.pages.patient_progression import render
        render()
    elif page == "⚠️ Risk Prediction":
        from streamlit_app.pages.risk_prediction import render
        render()
    elif page == "📉 Performance":
        from streamlit_app.pages.performance import render
        render()


if __name__ == "__main__":
    main()

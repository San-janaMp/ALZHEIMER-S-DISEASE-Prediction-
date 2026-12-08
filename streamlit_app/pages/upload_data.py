# =============================================================================
# upload_data.py — Data Upload & Inspection Page
# =============================================================================
# Allows local data loading and inspection. No external uploads.
# =============================================================================

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import CLINICAL_FEATURES, SYNTHETIC_DIR, DIAGNOSIS_COL, PATIENT_ID_COL


def render():
    """Render the Upload Data page."""

    st.title("📁 Data Loading & Inspection")

    st.error(
        "⚠️ **DEMO DATA — NOT A REAL PATIENT OR CLINICAL PREDICTION.**"
    )

    st.markdown("---")

    # Data source selection
    st.subheader("Select Data Source")
    data_source = st.radio(
        "Choose data source:",
        ["Synthetic Demo Data", "Local CSV File"],
        help="Synthetic data is pre-generated for testing. Local CSV loads from your computer.",
    )

    clinical_df = None

    if data_source == "Synthetic Demo Data":
        csv_path = SYNTHETIC_DIR / "clinical.csv"
        if csv_path.exists():
            clinical_df = pd.read_csv(csv_path)
            st.success(f"✅ Loaded synthetic data: {len(clinical_df)} records")
        else:
            st.warning(
                "Synthetic data not found. Run `python scripts/generate_synthetic.py` first."
            )

    elif data_source == "Local CSV File":
        st.info(
            "📌 **Privacy Note:** The file is loaded and processed entirely on "
            "your local machine. Nothing is uploaded externally."
        )
        uploaded_file = st.file_uploader(
            "Upload clinical CSV file", type=["csv"],
            help="Select your locally stored clinical CSV file.",
        )
        if uploaded_file is not None:
            clinical_df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded: {len(clinical_df)} records")

    if clinical_df is not None:
        _display_data_summary(clinical_df)


def _display_data_summary(df: pd.DataFrame):
    """Display comprehensive data summary."""

    st.markdown("---")
    st.subheader("📊 Data Summary")

    # Basic stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(df))
    with col2:
        if PATIENT_ID_COL in df.columns:
            st.metric("Unique Patients", df[PATIENT_ID_COL].nunique())
    with col3:
        if DIAGNOSIS_COL in df.columns:
            st.metric("Diagnosis Classes", df[DIAGNOSIS_COL].nunique())
    with col4:
        missing_pct = (df.isnull().sum().sum() / df.size) * 100
        st.metric("Missing Values", f"{missing_pct:.1f}%")

    # Diagnosis distribution
    if DIAGNOSIS_COL in df.columns:
        st.subheader("Diagnosis Distribution")
        dx_counts = df[DIAGNOSIS_COL].value_counts()

        col1, col2 = st.columns(2)
        with col1:
            st.bar_chart(dx_counts)
        with col2:
            st.dataframe(
                dx_counts.reset_index().rename(
                    columns={"index": "Diagnosis", DIAGNOSIS_COL: "Count"}
                    if hasattr(dx_counts, 'index') else {}
                )
            )

    # Clinical feature statistics
    available_features = [f for f in CLINICAL_FEATURES if f in df.columns]
    if available_features:
        st.subheader("Clinical Feature Statistics")
        stats = df[available_features].describe().T
        stats["missing"] = df[available_features].isnull().sum()
        stats["missing_%"] = (stats["missing"] / len(df) * 100).round(1)
        st.dataframe(stats, use_container_width=True)

    # Sample data
    st.subheader("Sample Data (first 10 rows)")
    st.dataframe(df.head(10), use_container_width=True)

    # Visits per patient
    if PATIENT_ID_COL in df.columns:
        st.subheader("Visits per Patient")
        visits_per_patient = df.groupby(PATIENT_ID_COL).size()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Mean visits/patient", f"{visits_per_patient.mean():.1f}")
            st.metric("Max visits/patient", int(visits_per_patient.max()))
        with col2:
            st.bar_chart(visits_per_patient.value_counts().sort_index())

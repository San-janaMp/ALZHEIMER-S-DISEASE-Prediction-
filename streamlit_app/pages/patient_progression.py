# =============================================================================
# patient_progression.py — Patient Progression Analysis Page
# =============================================================================
# Visualises longitudinal changes across patient visits.
# =============================================================================

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CLINICAL_FEATURES, SYNTHETIC_DIR, DIAGNOSIS_COL,
    PATIENT_ID_COL, VISIT_COL, VISIT_TO_MONTHS,
)


def render():
    """Render the Patient Progression page."""

    st.title("📈 Patient Progression Analysis")

    st.error(
        "⚠️ **DEMO DATA — NOT A REAL PATIENT OR CLINICAL PREDICTION.**"
    )

    st.markdown("---")

    # Load data
    csv_path = SYNTHETIC_DIR / "clinical.csv"
    if not csv_path.exists():
        st.warning("No data found. Run `python scripts/generate_synthetic.py` first.")
        return

    df = pd.read_csv(csv_path)

    # Patient selection
    patients = sorted(df[PATIENT_ID_COL].unique())
    selected_patient = st.selectbox(
        "Select Patient ID", patients,
        help="Choose a patient to view their longitudinal progression.",
    )

    if selected_patient:
        patient_data = df[df[PATIENT_ID_COL] == selected_patient].copy()

        # Map visit codes to months for ordering
        patient_data["_months"] = patient_data[VISIT_COL].map(VISIT_TO_MONTHS).fillna(0)
        patient_data = patient_data.sort_values("_months")

        st.subheader(f"Patient: {selected_patient}")

        # Visit timeline
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Number of Visits", len(patient_data))
            diagnoses = patient_data[DIAGNOSIS_COL].tolist()
            st.markdown(f"**Diagnosis trajectory:** {' → '.join(diagnoses)}")
        with col2:
            if diagnoses[0] != diagnoses[-1]:
                st.warning(f"⚠️ Diagnosis changed: {diagnoses[0]} → {diagnoses[-1]}")
            else:
                st.success(f"✅ Stable diagnosis: {diagnoses[0]}")

        # Clinical feature trajectories
        st.subheader("Clinical Feature Trajectories")

        available_features = [f for f in CLINICAL_FEATURES if f in patient_data.columns]

        # Feature selection
        selected_features = st.multiselect(
            "Select features to plot",
            available_features,
            default=available_features[:4] if len(available_features) >= 4 else available_features,
        )

        if selected_features:
            n_features = len(selected_features)
            cols_per_row = min(n_features, 2)
            rows = (n_features + cols_per_row - 1) // cols_per_row

            fig, axes = plt.subplots(
                rows, cols_per_row,
                figsize=(6 * cols_per_row, 4 * rows),
                squeeze=False,
            )

            visits = patient_data[VISIT_COL].tolist()
            months = patient_data["_months"].tolist()

            for idx, feature in enumerate(selected_features):
                row, col = idx // cols_per_row, idx % cols_per_row
                ax = axes[row][col]

                values = pd.to_numeric(patient_data[feature], errors="coerce")
                ax.plot(months, values, "o-", linewidth=2, markersize=8, color="#1976D2")

                # Color visits by diagnosis
                dx_colors = {"CN": "#4CAF50", "MCI": "#FF9800", "AD": "#F44336"}
                for m, v, dx in zip(months, values, diagnoses):
                    if pd.notna(v):
                        ax.scatter(m, v, color=dx_colors.get(dx, "gray"),
                                   s=100, zorder=5, edgecolors="black")

                ax.set_xlabel("Months from Baseline")
                ax.set_ylabel(feature)
                ax.set_title(feature, fontsize=12, fontweight="bold")
                ax.grid(True, alpha=0.3)

            # Hide empty subplots
            for idx in range(n_features, rows * cols_per_row):
                row, col = idx // cols_per_row, idx % cols_per_row
                axes[row][col].set_visible(False)

            plt.suptitle(
                f"Patient {selected_patient} — Longitudinal Trends",
                fontsize=14, fontweight="bold",
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # Visit details table
        st.subheader("Visit Details")
        display_cols = [VISIT_COL, DIAGNOSIS_COL] + available_features
        display_cols = [c for c in display_cols if c in patient_data.columns]
        st.dataframe(
            patient_data[display_cols].reset_index(drop=True),
            use_container_width=True,
        )

    # Population-level progression
    st.markdown("---")
    st.subheader("🏥 Population-Level Progression")

    # Show MCI converter statistics
    mci_patients = df[df[DIAGNOSIS_COL] == "MCI"][PATIENT_ID_COL].unique()
    converters = []
    stable = []
    for pid in mci_patients:
        pdata = df[df[PATIENT_ID_COL] == pid]
        diagnoses = pdata[DIAGNOSIS_COL].unique()
        if "AD" in diagnoses:
            converters.append(pid)
        else:
            stable.append(pid)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total MCI Patients", len(mci_patients))
    with col2:
        st.metric("Converters (MCI→AD)", len(converters))
    with col3:
        rate = len(converters) / max(len(mci_patients), 1) * 100
        st.metric("Conversion Rate", f"{rate:.1f}%")

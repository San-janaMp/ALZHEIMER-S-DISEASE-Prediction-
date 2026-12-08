# =============================================================================
# risk_prediction.py — Risk Prediction & Explainability Page
# =============================================================================
# Shows diagnosis results, progression risk, Grad-CAM visualisations,
# and SHAP feature importance.
# =============================================================================

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CHECKPOINT_DIR, CLASS_NAMES, CLINICAL_FEATURES, DEVICE,
    MRI_TARGET_SIZE, RESULTS_DIR, SYNTHETIC_DIR,
    PATIENT_ID_COL, VISIT_COL, DIAGNOSIS_COL,
)


def render():
    """Render the Risk Prediction page."""

    st.title("⚠️ Risk Prediction & Explainability")

    st.error(
        "⚠️ **DEMO DATA — NOT A REAL PATIENT OR CLINICAL PREDICTION.**"
    )

    st.markdown("---")

    # Check if model exists
    model_path = CHECKPOINT_DIR / "best_model.pth"
    model_loaded = False

    if model_path.exists():
        st.success("✅ Trained model found. Loading...")

        try:
            from models.full_model import AlzheimerModel
            model = AlzheimerModel()
            checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            model_loaded = True
            st.success(f"Model loaded (epoch {checkpoint.get('epoch', '?')})")
        except Exception as e:
            st.error(f"Failed to load model: {e}")
    else:
        st.warning(
            "⚠️ No trained model found. Run training first:\n"
            "```\npython scripts/run_training.py --synthetic --epochs 5\n```"
        )

    st.markdown("---")

    # --- Tab layout ---
    tab1, tab2, tab3 = st.tabs([
        "🔮 Diagnosis Prediction",
        "🧠 Grad-CAM Visualisation",
        "📊 SHAP Feature Importance",
    ])

    # ----- TAB 1: Diagnosis -----
    with tab1:
        st.subheader("Diagnosis Prediction")

        if not model_loaded:
            st.info("Train the model first to enable predictions.")
            return

        # Load synthetic data for demo
        csv_path = SYNTHETIC_DIR / "clinical.csv"
        if not csv_path.exists():
            st.warning("No demo data. Run generate_synthetic.py first.")
            return

        df = pd.read_csv(csv_path)
        patients = sorted(df[PATIENT_ID_COL].unique())
        selected = st.selectbox("Select Patient", patients, key="pred_patient")

        if selected and st.button("Run Prediction", key="run_pred"):
            with st.spinner("Running prediction..."):
                _run_prediction(model, df, selected)

    # ----- TAB 2: Grad-CAM -----
    with tab2:
        st.subheader("Grad-CAM: Brain Region Importance")
        st.markdown(
            "Grad-CAM highlights which brain regions most influence the "
            "model's diagnosis prediction."
        )

        # Show saved Grad-CAM images if they exist
        gradcam_files = list(RESULTS_DIR.glob("gradcam_*.png"))
        if gradcam_files:
            for f in sorted(gradcam_files):
                st.image(str(f), caption=f.stem, use_container_width=True)
        else:
            st.info(
                "No Grad-CAM visualisations generated yet. "
                "Run the evaluation script to generate them."
            )

    # ----- TAB 3: SHAP -----
    with tab3:
        st.subheader("SHAP: Clinical Feature Importance")
        st.markdown(
            "SHAP values show how each clinical feature contributes to "
            "the model's diagnosis prediction."
        )

        # Show saved SHAP images
        shap_files = list(RESULTS_DIR.glob("shap_*.png"))
        if shap_files:
            for f in sorted(shap_files):
                st.image(str(f), caption=f.stem, use_container_width=True)
        else:
            st.info(
                "No SHAP visualisations generated yet. "
                "Run the evaluation script to generate them."
            )


def _run_prediction(model, df: pd.DataFrame, patient_id: str):
    """Run model prediction for a single patient."""

    patient_data = df[df[PATIENT_ID_COL] == patient_id].copy()
    if len(patient_data) == 0:
        st.error("No data found for this patient.")
        return

    # Prepare input
    from config.config import VISIT_TO_MONTHS, MAX_VISITS

    patient_data["_months"] = patient_data[VISIT_COL].map(VISIT_TO_MONTHS).fillna(0)
    patient_data = patient_data.sort_values("_months").head(MAX_VISITS)

    num_visits = len(patient_data)

    # Clinical features
    available = [f for f in CLINICAL_FEATURES if f in patient_data.columns]
    clinical_values = patient_data[available].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0).values

    # Pad to num_features if needed
    full_clinical = np.zeros((MAX_VISITS, len(CLINICAL_FEATURES)))
    for i, feat in enumerate(CLINICAL_FEATURES):
        if feat in available:
            idx = available.index(feat)
            full_clinical[:num_visits, i] = clinical_values[:, idx]

    clinical_tensor = torch.tensor(full_clinical, dtype=torch.float32).unsqueeze(0)

    # Zero MRI (since we may not have preprocessed MRIs readily available in demo)
    mri_tensor = torch.zeros(1, MAX_VISITS, 1, *MRI_TARGET_SIZE, dtype=torch.float32)
    mask = torch.zeros(1, MAX_VISITS, dtype=torch.bool)
    mask[0, :num_visits] = True

    # Predict
    with torch.no_grad():
        outputs = model(mri_tensor.to(DEVICE), clinical_tensor.to(DEVICE), mask.to(DEVICE))

    dx_logits = outputs["diagnosis_logits"][0].cpu()
    prog_logits = outputs["progression_logits"][0].cpu()

    # Display results
    st.markdown("### Results")

    for v in range(num_visits):
        visit_code = patient_data[VISIT_COL].iloc[v]
        actual_dx = patient_data[DIAGNOSIS_COL].iloc[v]
        probs = torch.softmax(dx_logits[v], dim=-1).numpy()
        pred_class = CLASS_NAMES[probs.argmax()]

        col1, col2, col3 = st.columns([1, 2, 1])
        with col1:
            st.markdown(f"**Visit: {visit_code}**")
            st.caption(f"Actual: {actual_dx}")
        with col2:
            # Probability bars
            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                st.progress(
                    float(probs[cls_idx]),
                    text=f"{cls_name}: {probs[cls_idx]:.1%}",
                )
        with col3:
            if pred_class == actual_dx:
                st.success(f"Predicted: {pred_class} ✓")
            else:
                st.error(f"Predicted: {pred_class} ✗")

    # Progression risk
    st.markdown("### MCI→AD Progression Risk")
    prog_prob = torch.sigmoid(prog_logits).item()
    if patient_data[DIAGNOSIS_COL].iloc[0] == "MCI":
        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                "Conversion Probability",
                f"{prog_prob:.1%}",
                help="Estimated probability of converting from MCI to AD within 36 months.",
            )
        with col2:
            if prog_prob > 0.5:
                st.warning("⚠️ Higher risk of progression")
            else:
                st.success("✅ Lower risk of progression")
    else:
        st.info("Progression risk is only computed for MCI patients.")

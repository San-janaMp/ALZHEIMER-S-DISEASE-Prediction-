# =============================================================================
# performance.py — Model Performance Page
# =============================================================================
# Displays model evaluation metrics, confusion matrices, ROC curves,
# and training history.
# =============================================================================

import json
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import LOG_DIR, RESULTS_DIR, CLASS_NAMES


def render():
    """Render the Performance page."""

    st.title("📉 Model Performance")

    st.error(
        "⚠️ **DEMO DATA — NOT A REAL PATIENT OR CLINICAL PREDICTION.**"
    )

    st.markdown("---")

    # Check for results
    results_file = RESULTS_DIR / "evaluation_results.json"
    history_file = LOG_DIR / "training_history.json"

    if not results_file.exists() and not history_file.exists():
        st.warning(
            "No results found. Train and evaluate the model first:\n"
            "```\npython scripts/run_training.py --synthetic --epochs 5\n```"
        )
        return

    # --- Tabs ---
    tab1, tab2, tab3 = st.tabs([
        "📊 Metrics",
        "📈 Training Curves",
        "🔍 Detailed Analysis",
    ])

    # ----- TAB 1: Metrics -----
    with tab1:
        if results_file.exists():
            with open(results_file) as f:
                results = json.load(f)

            _display_metrics(results)
        else:
            st.info("Run evaluation to see metrics.")

    # ----- TAB 2: Training Curves -----
    with tab2:
        # Show saved training curve image
        curves_path = RESULTS_DIR / "training_curves.png"
        if curves_path.exists():
            st.image(str(curves_path), caption="Training & Validation Curves",
                     use_container_width=True)
        elif history_file.exists():
            with open(history_file) as f:
                history = json.load(f)
            _plot_history(history)
        else:
            st.info("Train the model to see training curves.")

    # ----- TAB 3: Detailed Analysis -----
    with tab3:
        _display_detailed(results_file)


def _display_metrics(results: dict):
    """Display evaluation metrics."""

    st.subheader("Diagnosis Classification (CN / MCI / AD)")

    dx = results.get("diagnosis", {})

    # Main metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", f"{dx.get('accuracy', 0):.4f}")
    with col2:
        st.metric("Precision (macro)", f"{dx.get('precision_macro', 0):.4f}")
    with col3:
        st.metric("Recall (macro)", f"{dx.get('recall_macro', 0):.4f}")
    with col4:
        st.metric("F1 Score (macro)", f"{dx.get('f1_macro', 0):.4f}")

    if dx.get("roc_auc") is not None:
        st.metric("ROC-AUC (macro)", f"{dx['roc_auc']:.4f}")

    # Per-class metrics
    st.subheader("Per-Class Metrics")
    per_class = []
    for cls in CLASS_NAMES:
        row = {"Class": cls}
        if "per_class_precision" in dx:
            row["Precision"] = f"{dx['per_class_precision'].get(cls, 0):.4f}"
        if "per_class_recall" in dx:
            row["Recall"] = f"{dx['per_class_recall'].get(cls, 0):.4f}"
        if "per_class_f1" in dx:
            row["F1"] = f"{dx['per_class_f1'].get(cls, 0):.4f}"
        if "sensitivity" in dx:
            row["Sensitivity"] = f"{dx['sensitivity'].get(cls, 0):.4f}"
        if "specificity" in dx:
            row["Specificity"] = f"{dx['specificity'].get(cls, 0):.4f}"
        per_class.append(row)

    st.dataframe(pd.DataFrame(per_class), use_container_width=True)

    # Confusion matrix image
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    if cm_path.exists():
        st.subheader("Confusion Matrix")
        st.image(str(cm_path), use_container_width=True)

    # ROC curves image
    roc_path = RESULTS_DIR / "roc_curves.png"
    if roc_path.exists():
        st.subheader("ROC Curves")
        st.image(str(roc_path), use_container_width=True)

    # Progression metrics
    st.markdown("---")
    st.subheader("MCI → AD Progression Prediction")

    prog = results.get("progression", {})
    if "error" in prog:
        st.info(prog["error"])
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("MCI Patients", prog.get("num_mci_patients", 0))
            st.metric("Accuracy", f"{prog.get('accuracy', 0):.4f}")
        with col2:
            st.metric("Converters", prog.get("num_converters", 0))
            st.metric("Precision", f"{prog.get('precision', 0):.4f}")
        with col3:
            st.metric("Stable", prog.get("num_stable", 0))
            st.metric("Recall", f"{prog.get('recall', 0):.4f}")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("F1 Score", f"{prog.get('f1', 0):.4f}")
        with col2:
            st.metric("Sensitivity", f"{prog.get('sensitivity', 0):.4f}")
        with col3:
            st.metric("Specificity", f"{prog.get('specificity', 0):.4f}")


def _plot_history(history: dict):
    """Plot training history from JSON."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, len(history.get("train_loss", [])) + 1)

    if not epochs:
        st.info("No training history available.")
        return

    # Total loss
    axes[0, 0].plot(epochs, history["train_loss"], "b-", label="Train")
    axes[0, 0].plot(epochs, history["val_loss"], "r-", label="Validation")
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Diagnosis loss
    axes[0, 1].plot(epochs, history.get("train_dx_loss", []), "b-", label="Train")
    axes[0, 1].plot(epochs, history.get("val_dx_loss", []), "r-", label="Val")
    axes[0, 1].set_title("Diagnosis Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Val metrics
    axes[1, 0].plot(epochs, history.get("val_accuracy", []), "g-", label="Accuracy")
    axes[1, 0].plot(epochs, history.get("val_f1", []), "m-", label="F1")
    axes[1, 0].set_title("Validation Metrics")
    axes[1, 0].legend()
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].grid(True, alpha=0.3)

    # LR
    axes[1, 1].plot(epochs, history.get("learning_rate", []), "k-")
    axes[1, 1].set_title("Learning Rate")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _display_detailed(results_file: Path):
    """Display detailed analysis."""

    st.subheader("Limitations & Considerations")

    st.markdown("""
    **Important limitations to consider:**

    1. **Class Imbalance**: ADNI datasets typically have more MCI patients 
       than CN or AD. Metrics should be interpreted with class distribution in mind.

    2. **Missing Data**: Some clinical features may have missing values. 
       Imputation introduces assumptions that affect predictions.

    3. **Synthetic vs Real Data**: If trained on synthetic data, performance 
       metrics do not reflect real-world clinical accuracy.

    4. **CPU Training**: Models trained on CPU with limited epochs may not 
       converge to optimal performance.

    5. **Temporal Leakage**: Progression labels are computed from future 
       visits (labels only, not features). This is by design but means the 
       model predicts based on information available at the current visit.

    6. **Sample Size**: Small training sets lead to high variance in metrics. 
       Results may not generalise.

    7. **MRI Resolution**: Volumes are downsampled to 96×112×96, which loses 
       fine anatomical detail.
    """)

    # Classification report
    if results_file.exists():
        with open(results_file) as f:
            results = json.load(f)
        
        report = results.get("diagnosis", {}).get("classification_report")
        if report:
            st.subheader("Classification Report")
            st.code(report, language="text")

    st.subheader("Summary Report")
    summary_path = RESULTS_DIR / "evaluation_summary.txt"
    if summary_path.exists():
        with open(summary_path) as f:
            st.code(f.read(), language="text")

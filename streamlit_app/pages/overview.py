# =============================================================================
# overview.py — Dashboard Overview Page
# =============================================================================

import streamlit as st


def render():
    """Render the Overview page."""

    st.title("🧠 Alzheimer's Disease Prediction System")

    st.error(
        "⚠️ **DEMO DATA — NOT A REAL PATIENT OR CLINICAL PREDICTION.** "
        "This system is for academic research purposes only."
    )

    st.markdown("---")

    st.header("About This System")
    st.markdown("""
    This system uses a **Cross-Attention Transformer** architecture to predict 
    Alzheimer's Disease diagnosis and progression risk by combining:
    
    - **3D Brain MRI** — spatial features extracted by a 3D CNN encoder
    - **Clinical Data** — cognitive scores, genetic markers, and brain volumes
    - **Longitudinal Analysis** — temporal patterns across multiple patient visits
    """)

    # Architecture diagram
    st.subheader("🏗️ Architecture")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        **Input Layer**
        - 3D T1-weighted MRI
        - Clinical features (MMSE, CDR-SB, APOE4, volumes)
        """)

    with col2:
        st.markdown("""
        **Processing**
        - 3D CNN Encoder (MRI)
        - MLP Encoder (Clinical)
        - Cross-Attention Fusion
        - Temporal Transformer
        """)

    with col3:
        st.markdown("""
        **Outputs**
        - Diagnosis: CN / MCI / AD
        - MCI→AD Progression Risk
        - Grad-CAM Brain Maps
        - SHAP Feature Importance
        """)

    st.markdown("---")

    # Key features
    st.subheader("🔑 Key Features")

    feat_cols = st.columns(2)
    with feat_cols[0]:
        st.markdown("""
        ✅ **Multimodal Fusion**  
        Cross-attention mechanism combines imaging and clinical data
        
        ✅ **Longitudinal Modelling**  
        Transformer analyses changes across multiple visits
        
        ✅ **Progression Prediction**  
        Estimates MCI-to-AD conversion risk within 36 months
        """)

    with feat_cols[1]:
        st.markdown("""
        ✅ **Explainable AI**  
        Grad-CAM highlights important brain regions  
        SHAP shows clinical feature contributions
        
        ✅ **Privacy-First**  
        All data processed locally — no cloud uploads
        
        ✅ **Subject-Level Splits**  
        No data leakage between train/val/test sets
        """)

    st.markdown("---")

    # Model summary
    st.subheader("📊 Model Summary")
    summary_data = {
        "Component": [
            "MRI Encoder (3D CNN)",
            "Clinical Encoder (MLP)",
            "Cross-Attention Fusion",
            "Temporal Transformer",
            "Diagnosis Head",
            "Progression Head",
            "**Total**",
        ],
        "Parameters": [
            "1,228,832",
            "25,792",
            "214,912",
            "266,496",
            "8,451",
            "16,642",
            "**1,761,125**",
        ],
        "Size (MB)": [
            "4.69",
            "0.10",
            "0.82",
            "1.02",
            "0.03",
            "0.06",
            "**6.72**",
        ],
    }
    st.table(summary_data)

    st.info(
        "💡 The model is designed for CPU-only training with ~1.8M parameters "
        "(6.7 MB). MRI volumes are downsampled to 96×112×96 for memory efficiency."
    )

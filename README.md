# Explainable Cross-Attention Transformer for Longitudinal Alzheimer's Disease Prediction

An explainable multimodal deep learning system that combines **3D brain MRI** and **clinical data** to predict Alzheimer's Disease diagnosis and MCI-to-AD progression risk using longitudinal patient records.

## ⚠️ IMPORTANT DISCLAIMER

> **DEMO / RESEARCH PROJECT — NOT A CLINICAL DIAGNOSTIC TOOL.**
>
> This system is developed for academic research purposes only. It has not been validated for clinical use and must not be used to make real medical decisions.

## Architecture

```
3D MRI Scan ──► 3D CNN Encoder ──┐
                                 ├──► Cross-Attention ──► Temporal Transformer ──► Predictions
Clinical Data ─► Clinical Encoder┘        Fusion              (Longitudinal)       ├─ Diagnosis (CN/MCI/AD)
                                                                                    └─ MCI→AD Risk
```

## Features

- **Multimodal fusion**: Cross-attention mechanism combines MRI imaging features with clinical tabular data
- **Longitudinal modelling**: Transformer-based temporal analysis across multiple patient visits
- **Explainability**: Grad-CAM for brain region visualization + SHAP for clinical feature importance
- **Progression prediction**: MCI-to-AD conversion risk within a defined time horizon
- **Interactive dashboard**: Streamlit-based visualization of predictions and explanations

## Setup

```bash
pip install -r requirements.txt
```

## Project Structure

```
├── config/           # Hyperparameters, paths, constants
├── data/             # Data loading, preprocessing, datasets
├── models/           # Neural network modules
├── training/         # Training loop, losses, metrics
├── explainability/   # Grad-CAM, SHAP
├── evaluation/       # Evaluation pipeline
├── streamlit_app/    # Interactive dashboard
├── scripts/          # Execution scripts
└── tests/            # Pipeline tests
```

## Data Privacy

This project uses ADNI data obtained through IDA LONI. All participant-level data remains exclusively on the local machine. No patient data is uploaded, transmitted, or processed by external services.

## License

Academic use only. ADNI data usage subject to ADNI Data Use Agreement.

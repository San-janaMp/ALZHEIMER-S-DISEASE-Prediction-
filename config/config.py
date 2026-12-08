# =============================================================================
# config.py — Central Configuration
# =============================================================================
# All hyperparameters, paths, and constants for the Alzheimer's Disease
# Prediction project. Optimized for CPU-only training with 16 GB RAM.
# =============================================================================

import os
from pathlib import Path

# =============================================================================
# PROJECT PATHS
# =============================================================================
# Root of the project
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories — USER MUST SET THESE to their local ADNI data location
DATA_DIR = PROJECT_ROOT / "data"
RAW_MRI_DIR = DATA_DIR / "raw" / "mri"          # Raw NIfTI files
RAW_CLINICAL_DIR = DATA_DIR / "raw" / "clinical" # Raw clinical CSVs
PROCESSED_DIR = DATA_DIR / "processed"            # Preprocessed tensors
SYNTHETIC_DIR = DATA_DIR / "synthetic"            # Synthetic test data

# Model outputs
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
LOG_DIR = PROJECT_ROOT / "logs"

# Create directories on import
for d in [PROCESSED_DIR, SYNTHETIC_DIR, CHECKPOINT_DIR, RESULTS_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# CLINICAL FEATURES
# =============================================================================
# Features used for prediction (Patient ID and Visit are for grouping only)
CLINICAL_FEATURES = [
    "AGE",             # Age at visit
    "PTEDUCAT",        # Education years
    "MMSE",            # Mini-Mental State Examination score
    "APOE4",           # APOE ε4 allele count (0, 1, or 2)
    "CDRSB",           # Clinical Dementia Rating Sum of Boxes
    "Hippocampus",     # Hippocampal volume (mm³)
    "Ventricles",      # Ventricular volume (mm³)
    "WholeBrain",      # Whole brain volume (mm³)
]

# Grouping columns (not used as model input)
PATIENT_ID_COL = "PTID"       # Patient identifier column
VISIT_COL = "VISCODE"         # Visit code column (e.g., bl, m06, m12, ...)
DATE_COL = "EXAMDATE"         # Exam date for chronological ordering
DIAGNOSIS_COL = "DX"          # Diagnosis label column

# Diagnosis label mapping
DIAGNOSIS_LABELS = {
    "CN": 0,       # Cognitively Normal
    "MCI": 1,      # Mild Cognitive Impairment
    "AD": 2,       # Alzheimer's Disease
}
NUM_CLASSES = len(DIAGNOSIS_LABELS)
CLASS_NAMES = list(DIAGNOSIS_LABELS.keys())


# =============================================================================
# MRI PREPROCESSING
# =============================================================================
# Target volume size after resizing (H, W, D)
# Optimized for CPU: 96x112x96 balances resolution vs memory
MRI_TARGET_SIZE = (96, 112, 96)

# Voxel spacing for resampling (mm)
MRI_VOXEL_SPACING = (2.0, 2.0, 2.0)

# Intensity normalization
MRI_NORM_METHOD = "zscore"  # "zscore" or "minmax"

# Clipping percentiles for intensity outliers
MRI_CLIP_PERCENTILE_LOW = 0.5
MRI_CLIP_PERCENTILE_HIGH = 99.5


# =============================================================================
# MODEL ARCHITECTURE
# =============================================================================
# --- MRI 3D CNN Encoder ---
MRI_ENCODER_CHANNELS = [1, 32, 64, 128, 256]  # Conv block channel progression
MRI_ENCODER_OUT_DIM = 256                       # Output feature dimension
MRI_DROPOUT = 0.3

# --- Clinical Encoder ---
CLINICAL_INPUT_DIM = len(CLINICAL_FEATURES)     # Number of clinical features
CLINICAL_HIDDEN_DIMS = [64, 128]                # Hidden layer sizes
CLINICAL_OUT_DIM = 128                          # Output feature dimension
CLINICAL_DROPOUT = 0.3

# --- Cross-Attention ---
CROSS_ATTN_DIM = 128          # Dimension for cross-attention (both modalities projected here)
CROSS_ATTN_HEADS = 4          # Number of attention heads
CROSS_ATTN_DROPOUT = 0.1

# --- Temporal Transformer ---
TEMPORAL_DIM = 128             # Model dimension for temporal transformer
TEMPORAL_HEADS = 4             # Number of attention heads
TEMPORAL_LAYERS = 2            # Number of transformer encoder layers
TEMPORAL_FF_DIM = 256          # Feed-forward dimension
TEMPORAL_DROPOUT = 0.1
MAX_VISITS = 10                # Maximum number of visits per patient

# --- Prediction Heads ---
PREDICTION_HIDDEN_DIM = 64
PREDICTION_DROPOUT = 0.3


# =============================================================================
# TRAINING
# =============================================================================
# Batch and learning
BATCH_SIZE = 2                   # Small batch for CPU + 16GB RAM
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10

# Gradient accumulation (simulates larger effective batch)
GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch = BATCH_SIZE * 4 = 8

# Data splits (subject-level)
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# DataLoader (Windows: num_workers=0 to avoid multiprocessing issues)
NUM_WORKERS = 0
PIN_MEMORY = False  # CPU-only, no pinning needed

# Loss weights
DIAGNOSIS_LOSS_WEIGHT = 1.0
PROGRESSION_LOSS_WEIGHT = 0.5


# =============================================================================
# PROGRESSION PREDICTION
# =============================================================================
# Time horizon for MCI → AD progression (in months)
PROGRESSION_HORIZON_MONTHS = 36  # Predict if MCI converts within 3 years

# Visit codes mapped to approximate months from baseline
VISIT_TO_MONTHS = {
    "bl": 0, "m03": 3, "m06": 6, "m12": 12,
    "m18": 18, "m24": 24, "m30": 30, "m36": 36,
    "m42": 42, "m48": 48, "m54": 54, "m60": 60,
    "m66": 66, "m72": 72, "m78": 78, "m84": 84,
    "m90": 90, "m96": 96, "m102": 102, "m108": 108,
    "m114": 114, "m120": 120,
}


# =============================================================================
# EXPLAINABILITY
# =============================================================================
GRADCAM_TARGET_LAYER = -1       # Last conv layer of MRI encoder (index)
SHAP_BACKGROUND_SAMPLES = 50   # Background samples for SHAP KernelExplainer


# =============================================================================
# DEVICE CONFIGURATION
# =============================================================================
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Memory optimization flags
USE_GRADIENT_CHECKPOINTING = True  # Save memory in MRI encoder
USE_AMP = False                     # AMP not beneficial on CPU-only


# =============================================================================
# DISPLAY CONFIG (for printing)
# =============================================================================
def print_config():
    """Print current configuration summary."""
    print("=" * 60)
    print("ALZHEIMER'S DISEASE PREDICTION — CONFIGURATION")
    print("=" * 60)
    print(f"  Device:            {DEVICE}")
    print(f"  MRI target size:   {MRI_TARGET_SIZE}")
    print(f"  Clinical features: {CLINICAL_INPUT_DIM}")
    print(f"  Batch size:        {BATCH_SIZE}")
    print(f"  Grad accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"  Effective batch:   {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"  Learning rate:     {LEARNING_RATE}")
    print(f"  Epochs:            {NUM_EPOCHS}")
    print(f"  Max visits:        {MAX_VISITS}")
    print(f"  Transformer:       {TEMPORAL_LAYERS}L / {TEMPORAL_HEADS}H / d={TEMPORAL_DIM}")
    print(f"  Cross-attention:   {CROSS_ATTN_HEADS}H / d={CROSS_ATTN_DIM}")
    print(f"  Checkpoint dir:    {CHECKPOINT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()

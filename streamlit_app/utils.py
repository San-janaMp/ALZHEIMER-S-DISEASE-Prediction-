# =============================================================================
# utils.py — Streamlit Dashboard Utilities
# =============================================================================

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import CHECKPOINT_DIR, DEVICE


def load_model():
    """Load the trained model from checkpoint.

    Returns
    -------
    tuple[nn.Module | None, dict | None]
        (model, checkpoint) or (None, None) if not found.
    """
    model_path = CHECKPOINT_DIR / "best_model.pth"
    if not model_path.exists():
        return None, None

    try:
        from models.full_model import AlzheimerModel
        model = AlzheimerModel()
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model, checkpoint
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None


def format_probability(prob: float) -> str:
    """Format a probability as a percentage string."""
    return f"{prob * 100:.1f}%"


def get_risk_color(prob: float) -> str:
    """Return a colour based on risk level."""
    if prob < 0.3:
        return "green"
    elif prob < 0.7:
        return "orange"
    else:
        return "red"


def get_risk_label(prob: float) -> str:
    """Return a risk label based on probability."""
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.7:
        return "Moderate Risk"
    else:
        return "High Risk"

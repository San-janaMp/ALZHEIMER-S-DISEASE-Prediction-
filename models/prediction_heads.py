# =============================================================================
# prediction_heads.py — Diagnosis and Progression Prediction Heads
# =============================================================================
# Two prediction heads sitting on top of the temporal transformer output:
#   1. DiagnosisHead — 3-class classification (CN / MCI / AD) per visit
#   2. ProgressionHead — Binary MCI→AD progression risk
# =============================================================================

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from config.config import (
    NUM_CLASSES,
    PREDICTION_DROPOUT,
    PREDICTION_HIDDEN_DIM,
    TEMPORAL_DIM,
)

logger = logging.getLogger(__name__)


class DiagnosisHead(nn.Module):
    """Per-visit diagnosis classification head.

    Takes the contextualised per-visit features from the temporal transformer
    and classifies each visit as CN (0), MCI (1), or AD (2).

    Parameters
    ----------
    input_dim : int
        Dimension of input features (from temporal transformer).
    hidden_dim : int
        Hidden layer dimension.
    num_classes : int
        Number of diagnosis classes (default: 3).
    dropout : float
        Dropout rate.

    Input Shape
    -----------
    ``(B, T, input_dim)`` — per-visit features.

    Output Shape
    ------------
    ``(B, T, num_classes)`` — per-visit logits (un-normalised).
    """

    def __init__(
        self,
        input_dim: int = TEMPORAL_DIM,
        hidden_dim: int = PREDICTION_HIDDEN_DIM,
        num_classes: int = NUM_CLASSES,
        dropout: float = PREDICTION_DROPOUT,
    ) -> None:
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        logger.info(
            "DiagnosisHead: %d → %d → %d classes",
            input_dim,
            hidden_dim,
            num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict diagnosis for each visit.

        Parameters
        ----------
        x : torch.Tensor
            Per-visit features of shape ``(B, T, input_dim)``.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(B, T, num_classes)``.
        """
        return self.head(x)


class ProgressionHead(nn.Module):
    """MCI-to-AD progression risk prediction head.

    Takes the contextualised visit features, aggregates them (using the
    last valid visit or attention-weighted pooling), and predicts a binary
    probability of MCI → AD conversion within the defined time horizon.

    Parameters
    ----------
    input_dim : int
        Dimension of input features.
    hidden_dim : int
        Hidden layer dimension.
    dropout : float
        Dropout rate.

    Input Shape
    -----------
    * ``x``:    ``(B, T, input_dim)`` — per-visit features.
    * ``mask``: ``(B, T)`` — boolean mask (True = valid).
    * ``num_visits``: list[int] — actual number of visits per patient.

    Output Shape
    ------------
    ``(B, 1)`` — progression risk probability (sigmoid-activated).
    """

    def __init__(
        self,
        input_dim: int = TEMPORAL_DIM,
        hidden_dim: int = PREDICTION_HIDDEN_DIM,
        dropout: float = PREDICTION_DROPOUT,
    ) -> None:
        super().__init__()

        # Attention-based pooling over visits
        self.attention_pool = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

        logger.info("ProgressionHead: attention pooling + binary classifier")

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict MCI → AD progression risk.

        Parameters
        ----------
        x : torch.Tensor
            Per-visit features of shape ``(B, T, input_dim)``.
        mask : torch.Tensor, optional
            Boolean mask of shape ``(B, T)``. True = valid visit.

        Returns
        -------
        torch.Tensor
            Progression risk logits of shape ``(B, 1)``.
        """
        # Attention-weighted pooling across visits
        attn_scores = self.attention_pool(x).squeeze(-1)  # (B, T)

        if mask is not None:
            attn_scores = attn_scores.masked_fill(~mask, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)  # (B, T)

        # Handle case where all visits are masked (avoid NaN)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        # Weighted sum across visits
        pooled = torch.bmm(
            attn_weights.unsqueeze(1), x
        ).squeeze(1)  # (B, input_dim)

        # Binary classification
        logits = self.classifier(pooled)  # (B, 1)

        return logits

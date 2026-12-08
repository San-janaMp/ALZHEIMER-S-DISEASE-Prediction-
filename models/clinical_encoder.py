# =============================================================================
# clinical_encoder.py — MLP Encoder for Clinical Tabular Features
# =============================================================================
# Encodes the clinical feature vector (age, MMSE, volumes, etc.) into a
# dense representation for cross-attention fusion with MRI features.
# =============================================================================

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from config.config import (
    CLINICAL_DROPOUT,
    CLINICAL_HIDDEN_DIMS,
    CLINICAL_INPUT_DIM,
    CLINICAL_OUT_DIM,
)

logger = logging.getLogger(__name__)


class ClinicalEncoder(nn.Module):
    """MLP encoder for clinical tabular features.

    Architecture
    ------------
    Two fully-connected hidden layers with BatchNorm, ReLU, and Dropout,
    followed by a final projection:

    ``(num_features) → 64 → 128 → out_dim``

    Parameters
    ----------
    input_dim : int
        Number of input clinical features (default: 8).
    hidden_dims : list[int]
        Hidden layer sizes (default: ``[64, 128]``).
    out_dim : int
        Output feature dimension (default: 128).
    dropout : float
        Dropout rate (default: 0.3).

    Input Shape
    -----------
    ``(B, num_features)`` — batch of clinical feature vectors.

    Output Shape
    ------------
    ``(B, out_dim)`` — batch of encoded clinical representations.
    """

    def __init__(
        self,
        input_dim: int = CLINICAL_INPUT_DIM,
        hidden_dims: list[int] = CLINICAL_HIDDEN_DIMS,
        out_dim: int = CLINICAL_OUT_DIM,
        dropout: float = CLINICAL_DROPOUT,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            ])
            prev_dim = hidden_dim

        # Final projection (no activation — raw features for cross-attention)
        layers.append(nn.Linear(prev_dim, out_dim))

        self.encoder = nn.Sequential(*layers)

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "ClinicalEncoder: %d parameters (%.2f KB)",
            total_params,
            total_params * 4 / 1024,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode clinical features.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(B, num_features)``.

        Returns
        -------
        torch.Tensor
            Encoded features of shape ``(B, out_dim)``.
        """
        return self.encoder(x)


class ClinicalEncoderSequential(nn.Module):
    """Wrapper to handle sequential (longitudinal) clinical data.

    Applies :class:`ClinicalEncoder` independently to each visit in a
    sequence, handling the reshaping automatically.

    Parameters
    ----------
    input_dim : int
        Number of clinical features per visit.
    hidden_dims : list[int]
        Hidden layer sizes.
    out_dim : int
        Output dimension per visit.
    dropout : float
        Dropout rate.

    Input Shape
    -----------
    ``(B, T, num_features)`` — batch of sequences with T visits.

    Output Shape
    ------------
    ``(B, T, out_dim)`` — encoded features for each visit.
    """

    def __init__(
        self,
        input_dim: int = CLINICAL_INPUT_DIM,
        hidden_dims: list[int] = CLINICAL_HIDDEN_DIMS,
        out_dim: int = CLINICAL_OUT_DIM,
        dropout: float = CLINICAL_DROPOUT,
    ) -> None:
        super().__init__()
        self.encoder = ClinicalEncoder(input_dim, hidden_dims, out_dim, dropout)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode clinical features for each visit in a sequence.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(B, T, num_features)``.

        Returns
        -------
        torch.Tensor
            Encoded features of shape ``(B, T, out_dim)``.
        """
        B, T, F = x.shape

        # Reshape to (B*T, F), apply encoder, reshape back
        x_flat = x.reshape(B * T, F)
        encoded = self.encoder(x_flat)   # (B*T, out_dim)
        return encoded.reshape(B, T, self.out_dim)

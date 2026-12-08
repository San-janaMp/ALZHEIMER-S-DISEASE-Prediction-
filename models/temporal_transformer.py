# =============================================================================
# temporal_transformer.py — Transformer Encoder for Longitudinal Modelling
# =============================================================================
# Models temporal dependencies across multiple patient visits using a
# standard Transformer encoder with positional encoding.
# =============================================================================

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn

from config.config import (
    MAX_VISITS,
    TEMPORAL_DIM,
    TEMPORAL_DROPOUT,
    TEMPORAL_FF_DIM,
    TEMPORAL_HEADS,
    TEMPORAL_LAYERS,
)

logger = logging.getLogger(__name__)


class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding for visit sequences.

    Uses a learnable embedding table indexed by visit position (0, 1, ..., max_len-1).
    This is preferred over sinusoidal encoding for short sequences like
    longitudinal medical visits where the number of positions is small.

    Parameters
    ----------
    d_model : int
        Model dimension.
    max_len : int
        Maximum sequence length (maximum number of visits).
    dropout : float
        Dropout rate applied after adding positional encoding.
    """

    def __init__(
        self,
        d_model: int = TEMPORAL_DIM,
        max_len: int = MAX_VISITS,
        dropout: float = TEMPORAL_DROPOUT,
    ) -> None:
        super().__init__()
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(B, T, d_model)``.

        Returns
        -------
        torch.Tensor
            Positionally-encoded output of shape ``(B, T, d_model)``.
        """
        B, T, D = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        pos_enc = self.position_embedding(positions)  # (B, T, D)
        return self.dropout(x + pos_enc)


class TemporalTransformer(nn.Module):
    """Transformer encoder for modelling longitudinal visit sequences.

    Takes a sequence of per-visit fused (MRI + clinical) feature vectors
    and models temporal dependencies across visits.

    Architecture
    ------------
    1. Input projection (if input dim ≠ d_model)
    2. Learnable positional encoding
    3. ``num_layers`` Transformer encoder layers
    4. Output: contextualised features for each visit

    Parameters
    ----------
    input_dim : int
        Dimension of input features per visit.
    d_model : int
        Transformer model dimension.
    num_heads : int
        Number of multi-head attention heads.
    num_layers : int
        Number of Transformer encoder layers.
    ff_dim : int
        Feed-forward hidden dimension.
    dropout : float
        Dropout rate.
    max_visits : int
        Maximum number of visits (for positional encoding).

    Input Shape
    -----------
    * ``x``:    ``(B, T, input_dim)``
    * ``mask``: ``(B, T)`` boolean mask (True = valid visit)

    Output Shape
    ------------
    ``(B, T, d_model)`` — contextualised features for each visit.
    """

    def __init__(
        self,
        input_dim: int = TEMPORAL_DIM,
        d_model: int = TEMPORAL_DIM,
        num_heads: int = TEMPORAL_HEADS,
        num_layers: int = TEMPORAL_LAYERS,
        ff_dim: int = TEMPORAL_FF_DIM,
        dropout: float = TEMPORAL_DROPOUT,
        max_visits: int = MAX_VISITS,
    ) -> None:
        super().__init__()

        # Input projection (if dimensions differ)
        self.input_proj = (
            nn.Linear(input_dim, d_model)
            if input_dim != d_model
            else nn.Identity()
        )

        # Positional encoding
        self.pos_encoding = LearnablePositionalEncoding(
            d_model=d_model, max_len=max_visits, dropout=dropout
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,          # Use (B, T, D) format
            norm_first=True,           # Pre-norm for training stability
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.d_model = d_model
        self.output_norm = nn.LayerNorm(d_model)

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "TemporalTransformer: %d parameters (%.2f KB), "
            "%d layers, %d heads, d_model=%d",
            total_params,
            total_params * 4 / 1024,
            num_layers,
            num_heads,
            d_model,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Model temporal dependencies across visits.

        Parameters
        ----------
        x : torch.Tensor
            Fused features of shape ``(B, T, input_dim)``.
        mask : torch.Tensor, optional
            Boolean mask of shape ``(B, T)``. True = valid visit.

        Returns
        -------
        torch.Tensor
            Contextualised features of shape ``(B, T, d_model)``.
        """
        # Project input if necessary
        x = self.input_proj(x)  # (B, T, d_model)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Create key_padding_mask for Transformer
        # PyTorch Transformer expects True = IGNORE, so we invert our mask
        src_key_padding_mask = None
        if mask is not None:
            src_key_padding_mask = ~mask  # (B, T), True = padded/invalid

        # Transformer encoding
        x = self.transformer_encoder(
            x, src_key_padding_mask=src_key_padding_mask
        )  # (B, T, d_model)

        x = self.output_norm(x)

        return x

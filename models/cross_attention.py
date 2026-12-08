# =============================================================================
# cross_attention.py — Cross-Attention Fusion Module
# =============================================================================
# Implements multi-head cross-attention to fuse MRI imaging features with
# clinical tabular features. The clinical representation attends to MRI
# features and vice versa, producing a unified multimodal representation.
# =============================================================================

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import (
    CROSS_ATTN_DIM,
    CROSS_ATTN_DROPOUT,
    CROSS_ATTN_HEADS,
    MRI_ENCODER_OUT_DIM,
    CLINICAL_OUT_DIM,
)

logger = logging.getLogger(__name__)


class CrossAttentionBlock(nn.Module):
    """Single cross-attention block.

    Performs multi-head attention where queries come from one modality
    and keys/values come from the other modality.

    Parameters
    ----------
    query_dim : int
        Dimension of the query input.
    kv_dim : int
        Dimension of the key/value input.
    attn_dim : int
        Internal attention dimension (queries, keys, values projected here).
    num_heads : int
        Number of attention heads.
    dropout : float
        Dropout rate on attention weights.
    """

    def __init__(
        self,
        query_dim: int,
        kv_dim: int,
        attn_dim: int = CROSS_ATTN_DIM,
        num_heads: int = CROSS_ATTN_HEADS,
        dropout: float = CROSS_ATTN_DROPOUT,
    ) -> None:
        super().__init__()
        assert attn_dim % num_heads == 0, (
            f"attn_dim ({attn_dim}) must be divisible by num_heads ({num_heads})"
        )

        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        # Projections
        self.W_q = nn.Linear(query_dim, attn_dim)
        self.W_k = nn.Linear(kv_dim, attn_dim)
        self.W_v = nn.Linear(kv_dim, attn_dim)
        self.W_out = nn.Linear(attn_dim, attn_dim)

        self.attn_dropout = nn.Dropout(p=dropout)
        self.layer_norm = nn.LayerNorm(attn_dim)

        # Store attention weights for explainability
        self._attention_weights: torch.Tensor | None = None

    @property
    def attention_weights(self) -> torch.Tensor | None:
        """Last computed attention weight matrix for visualization."""
        return self._attention_weights

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attention forward pass.

        Parameters
        ----------
        query : torch.Tensor
            Query tensor of shape ``(B, T_q, query_dim)``.
        key_value : torch.Tensor
            Key/Value tensor of shape ``(B, T_kv, kv_dim)``.
        mask : torch.Tensor, optional
            Boolean mask of shape ``(B, T_kv)`` where True = valid positions.

        Returns
        -------
        torch.Tensor
            Output of shape ``(B, T_q, attn_dim)``.
        """
        B, T_q, _ = query.shape
        T_kv = key_value.size(1)

        # Project to Q, K, V
        Q = self.W_q(query)       # (B, T_q, attn_dim)
        K = self.W_k(key_value)   # (B, T_kv, attn_dim)
        V = self.W_v(key_value)   # (B, T_kv, attn_dim)

        # Reshape for multi-head: (B, num_heads, T, head_dim)
        Q = Q.view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T_kv, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T_kv, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, H, T_q, T_kv)

        # Apply mask if provided
        if mask is not None:
            # mask: (B, T_kv) → (B, 1, 1, T_kv)
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(~mask_expanded, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)  # (B, H, T_q, T_kv)
        self._attention_weights = attn_weights.detach()
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of values
        attn_output = torch.matmul(attn_weights, V)  # (B, H, T_q, head_dim)

        # Concatenate heads
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(B, T_q, self.num_heads * self.head_dim)
        )

        # Output projection + residual + LayerNorm
        output = self.W_out(attn_output)  # (B, T_q, attn_dim)

        return output


class CrossAttentionFusion(nn.Module):
    """Bidirectional cross-attention fusion for MRI and clinical modalities.

    Performs two cross-attention operations:

    1. **MRI → Clinical**: MRI features attend to clinical features (learns
       which clinical values are relevant to the imaging patterns).
    2. **Clinical → MRI**: Clinical features attend to MRI features (learns
       which brain regions are relevant to the clinical measurements).

    The outputs are combined (concatenated and projected) into a unified
    multimodal representation per visit.

    Parameters
    ----------
    mri_dim : int
        MRI feature dimension (from MRIEncoder).
    clinical_dim : int
        Clinical feature dimension (from ClinicalEncoder).
    attn_dim : int
        Internal cross-attention dimension.
    num_heads : int
        Number of attention heads.
    dropout : float
        Dropout rate.

    Input Shape
    -----------
    * ``mri_features``:      ``(B, T, mri_dim)``
    * ``clinical_features``: ``(B, T, clinical_dim)``
    * ``mask``:              ``(B, T)`` (optional)

    Output Shape
    ------------
    ``(B, T, attn_dim)`` — fused multimodal features per visit.
    """

    def __init__(
        self,
        mri_dim: int = MRI_ENCODER_OUT_DIM,
        clinical_dim: int = CLINICAL_OUT_DIM,
        attn_dim: int = CROSS_ATTN_DIM,
        num_heads: int = CROSS_ATTN_HEADS,
        dropout: float = CROSS_ATTN_DROPOUT,
    ) -> None:
        super().__init__()

        # MRI queries attending to clinical keys/values
        self.mri_to_clinical = CrossAttentionBlock(
            query_dim=mri_dim,
            kv_dim=clinical_dim,
            attn_dim=attn_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Clinical queries attending to MRI keys/values
        self.clinical_to_mri = CrossAttentionBlock(
            query_dim=clinical_dim,
            kv_dim=mri_dim,
            attn_dim=attn_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Combine the two cross-attended outputs
        self.fusion_proj = nn.Sequential(
            nn.Linear(attn_dim * 2, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "CrossAttentionFusion: %d parameters (%.2f KB)",
            total_params,
            total_params * 4 / 1024,
        )

    def forward(
        self,
        mri_features: torch.Tensor,
        clinical_features: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse MRI and clinical features via bidirectional cross-attention.

        Parameters
        ----------
        mri_features : torch.Tensor
            MRI features of shape ``(B, T, mri_dim)``.
        clinical_features : torch.Tensor
            Clinical features of shape ``(B, T, clinical_dim)``.
        mask : torch.Tensor, optional
            Boolean mask of shape ``(B, T)``. True = valid visit.

        Returns
        -------
        torch.Tensor
            Fused multimodal features of shape ``(B, T, attn_dim)``.
        """
        # MRI attends to clinical
        mri_attended = self.mri_to_clinical(
            query=mri_features, key_value=clinical_features, mask=mask
        )  # (B, T, attn_dim)

        # Clinical attends to MRI
        clinical_attended = self.clinical_to_mri(
            query=clinical_features, key_value=mri_features, mask=mask
        )  # (B, T, attn_dim)

        # Concatenate and project
        fused = torch.cat([mri_attended, clinical_attended], dim=-1)  # (B, T, 2*attn_dim)
        fused = self.fusion_proj(fused)  # (B, T, attn_dim)

        return fused

# =============================================================================
# full_model.py — Complete Cross-Attention Transformer Model
# =============================================================================
# Assembles all components into a single end-to-end model:
#   1. MRIEncoder — 3D CNN for spatial MRI features
#   2. ClinicalEncoderSequential — MLP for clinical features per visit
#   3. CrossAttentionFusion — Bidirectional cross-attention
#   4. TemporalTransformer — Longitudinal temporal modelling
#   5. DiagnosisHead — Per-visit CN/MCI/AD classification
#   6. ProgressionHead — MCI→AD progression risk
# =============================================================================

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from config.config import (
    CLINICAL_DROPOUT,
    CLINICAL_HIDDEN_DIMS,
    CLINICAL_INPUT_DIM,
    CLINICAL_OUT_DIM,
    CROSS_ATTN_DIM,
    CROSS_ATTN_DROPOUT,
    CROSS_ATTN_HEADS,
    DEVICE,
    MAX_VISITS,
    MRI_DROPOUT,
    MRI_ENCODER_CHANNELS,
    MRI_ENCODER_OUT_DIM,
    MRI_TARGET_SIZE,
    NUM_CLASSES,
    PREDICTION_DROPOUT,
    PREDICTION_HIDDEN_DIM,
    TEMPORAL_DIM,
    TEMPORAL_DROPOUT,
    TEMPORAL_FF_DIM,
    TEMPORAL_HEADS,
    TEMPORAL_LAYERS,
    USE_GRADIENT_CHECKPOINTING,
)
from models.mri_encoder import MRIEncoder
from models.clinical_encoder import ClinicalEncoderSequential
from models.cross_attention import CrossAttentionFusion
from models.temporal_transformer import TemporalTransformer
from models.prediction_heads import DiagnosisHead, ProgressionHead

logger = logging.getLogger(__name__)


class AlzheimerModel(nn.Module):
    """Complete Cross-Attention Transformer for Alzheimer's Disease Prediction.

    Architecture Diagram
    --------------------
    ::

        MRI (B,T,1,H,W,D) ──► MRIEncoder ──► (B,T,mri_dim) ──┐
                                                                ├──► CrossAttentionFusion ──► (B,T,attn_dim)
        Clinical (B,T,F)  ──► ClinicalEncoder ──► (B,T,clin_dim)┘
                                                                         │
                                                               TemporalTransformer
                                                                         │
                                                                    (B,T,d_model)
                                                                    ┌────┴────┐
                                                             DiagnosisHead  ProgressionHead
                                                             (B,T,3)        (B,1)

    Parameters
    ----------
    All parameters default to values from ``config.config``.

    Outputs
    -------
    dict with keys:

    * ``diagnosis_logits``  : ``(B, T, num_classes)``
    * ``progression_logits``: ``(B, 1)``
    * ``temporal_features`` : ``(B, T, d_model)`` (for analysis)
    * ``mri_features``      : ``(B, T, mri_dim)`` (for Grad-CAM)
    * ``clinical_features`` : ``(B, T, clin_dim)`` (for SHAP)
    """

    def __init__(self) -> None:
        super().__init__()

        # --- Component 1: MRI Encoder ---
        self.mri_encoder = MRIEncoder(
            channels=MRI_ENCODER_CHANNELS,
            out_dim=MRI_ENCODER_OUT_DIM,
            dropout=MRI_DROPOUT,
            use_checkpointing=USE_GRADIENT_CHECKPOINTING,
        )

        # --- Component 2: Clinical Encoder ---
        self.clinical_encoder = ClinicalEncoderSequential(
            input_dim=CLINICAL_INPUT_DIM,
            hidden_dims=CLINICAL_HIDDEN_DIMS,
            out_dim=CLINICAL_OUT_DIM,
            dropout=CLINICAL_DROPOUT,
        )

        # --- Component 3: Cross-Attention Fusion ---
        self.cross_attention = CrossAttentionFusion(
            mri_dim=MRI_ENCODER_OUT_DIM,
            clinical_dim=CLINICAL_OUT_DIM,
            attn_dim=CROSS_ATTN_DIM,
            num_heads=CROSS_ATTN_HEADS,
            dropout=CROSS_ATTN_DROPOUT,
        )

        # --- Component 4: Temporal Transformer ---
        self.temporal_transformer = TemporalTransformer(
            input_dim=CROSS_ATTN_DIM,
            d_model=TEMPORAL_DIM,
            num_heads=TEMPORAL_HEADS,
            num_layers=TEMPORAL_LAYERS,
            ff_dim=TEMPORAL_FF_DIM,
            dropout=TEMPORAL_DROPOUT,
            max_visits=MAX_VISITS,
        )

        # --- Component 5: Prediction Heads ---
        self.diagnosis_head = DiagnosisHead(
            input_dim=TEMPORAL_DIM,
            hidden_dim=PREDICTION_HIDDEN_DIM,
            num_classes=NUM_CLASSES,
            dropout=PREDICTION_DROPOUT,
        )

        self.progression_head = ProgressionHead(
            input_dim=TEMPORAL_DIM,
            hidden_dim=PREDICTION_HIDDEN_DIM,
            dropout=PREDICTION_DROPOUT,
        )

        # Log total parameter count
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            "AlzheimerModel: %d total parameters (%.2f MB), %d trainable",
            total_params,
            total_params * 4 / 1024 / 1024,
            trainable_params,
        )

    def _encode_mri_sequence(
        self, mri: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode a sequence of MRI volumes through the 3D CNN.

        Processes each visit independently to manage memory — the 3D CNN
        sees one volume at a time, not the full batch × visits tensor.

        Parameters
        ----------
        mri : torch.Tensor
            MRI volumes of shape ``(B, T, 1, H, W, D)``.
        mask : torch.Tensor
            Boolean mask of shape ``(B, T)``.

        Returns
        -------
        torch.Tensor
            MRI features of shape ``(B, T, mri_dim)``.
        """
        B, T = mri.shape[0], mri.shape[1]
        mri_features = torch.zeros(
            B, T, MRI_ENCODER_OUT_DIM, device=mri.device, dtype=mri.dtype
        )

        # Process each visit independently (memory efficient for 3D volumes)
        for t in range(T):
            # Only encode valid visits (skip padded)
            valid_mask = mask[:, t]  # (B,)
            if valid_mask.any():
                # Extract valid volumes for this timestep
                volumes = mri[valid_mask, t]  # (num_valid, 1, H, W, D)
                features = self.mri_encoder(volumes)  # (num_valid, mri_dim)
                mri_features[valid_mask, t] = features

        return mri_features

    def forward(
        self,
        mri: torch.Tensor,
        clinical: torch.Tensor,
        mask: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Full forward pass.

        Parameters
        ----------
        mri : torch.Tensor
            MRI volumes of shape ``(B, T, 1, H, W, D)``.
        clinical : torch.Tensor
            Clinical features of shape ``(B, T, num_features)``.
        mask : torch.Tensor
            Boolean mask of shape ``(B, T)``. True = valid visit.

        Returns
        -------
        dict[str, torch.Tensor]
            * ``diagnosis_logits``  : ``(B, T, num_classes)``
            * ``progression_logits``: ``(B, 1)``
            * ``temporal_features`` : ``(B, T, d_model)``
            * ``mri_features``      : ``(B, T, mri_dim)``
            * ``clinical_features`` : ``(B, T, clin_dim)``
        """
        # 1. Encode MRI volumes (visit by visit for memory efficiency)
        mri_features = self._encode_mri_sequence(mri, mask)  # (B, T, mri_dim)

        # 2. Encode clinical features
        clinical_features = self.clinical_encoder(clinical)  # (B, T, clin_dim)

        # 3. Cross-attention fusion
        fused = self.cross_attention(
            mri_features, clinical_features, mask=mask
        )  # (B, T, attn_dim)

        # 4. Temporal transformer
        temporal_out = self.temporal_transformer(
            fused, mask=mask
        )  # (B, T, d_model)

        # 5. Prediction heads
        diagnosis_logits = self.diagnosis_head(temporal_out)  # (B, T, num_classes)
        progression_logits = self.progression_head(
            temporal_out, mask=mask
        )  # (B, 1)

        return {
            "diagnosis_logits": diagnosis_logits,
            "progression_logits": progression_logits,
            "temporal_features": temporal_out,
            "mri_features": mri_features,
            "clinical_features": clinical_features,
        }

    def count_parameters(self) -> dict[str, int]:
        """Return parameter counts per component.

        Returns
        -------
        dict[str, int]
            Parameter counts for each sub-module and the total.
        """
        counts = {
            "mri_encoder": sum(p.numel() for p in self.mri_encoder.parameters()),
            "clinical_encoder": sum(
                p.numel() for p in self.clinical_encoder.parameters()
            ),
            "cross_attention": sum(
                p.numel() for p in self.cross_attention.parameters()
            ),
            "temporal_transformer": sum(
                p.numel() for p in self.temporal_transformer.parameters()
            ),
            "diagnosis_head": sum(
                p.numel() for p in self.diagnosis_head.parameters()
            ),
            "progression_head": sum(
                p.numel() for p in self.progression_head.parameters()
            ),
        }
        counts["total"] = sum(counts.values())
        return counts

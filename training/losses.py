# =============================================================================
# losses.py — Combined Loss Functions
# =============================================================================
# Multi-task loss combining diagnosis classification and MCI→AD progression.
# Handles class imbalance, masked visits, and non-MCI patient filtering.
# =============================================================================

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import (
    DIAGNOSIS_LOSS_WEIGHT,
    NUM_CLASSES,
    PROGRESSION_LOSS_WEIGHT,
)

logger = logging.getLogger(__name__)


class DiagnosisLoss(nn.Module):
    """Masked cross-entropy loss for per-visit diagnosis classification.

    Only computes loss on valid (unmasked) visits. Supports optional
    class weights to handle class imbalance (CN/MCI/AD).

    Parameters
    ----------
    class_weights : torch.Tensor, optional
        Weight for each class of shape ``(num_classes,)``.
        If None, all classes are equally weighted.
    """

    def __init__(self, class_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked diagnosis loss.

        Parameters
        ----------
        logits : torch.Tensor
            Predicted logits of shape ``(B, T, num_classes)``.
        targets : torch.Tensor
            Ground truth labels of shape ``(B, T)`` (long).
        mask : torch.Tensor
            Boolean mask of shape ``(B, T)``. True = valid visit.

        Returns
        -------
        torch.Tensor
            Scalar loss averaged over valid visits.
        """
        # Flatten: (B*T, C) and (B*T,)
        B, T, C = logits.shape
        logits_flat = logits.reshape(B * T, C)
        targets_flat = targets.reshape(B * T)
        mask_flat = mask.reshape(B * T)

        # Select only valid visits
        valid_logits = logits_flat[mask_flat]
        valid_targets = targets_flat[mask_flat]

        if valid_logits.numel() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        loss = F.cross_entropy(
            valid_logits, valid_targets, weight=self.class_weights
        )
        return loss


class ProgressionLoss(nn.Module):
    """Binary cross-entropy loss for MCI → AD progression prediction.

    Only computes loss on MCI patients (progression label ≥ 0).
    Non-MCI patients have progression label = -1 and are excluded.

    Parameters
    ----------
    pos_weight : float, optional
        Weight for the positive class (converters) to handle imbalance.
    """

    def __init__(self, pos_weight: float | None = None) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer(
                "pos_weight", torch.tensor([pos_weight], dtype=torch.float32)
            )
        else:
            self.pos_weight = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute progression loss for MCI patients only.

        Parameters
        ----------
        logits : torch.Tensor
            Progression logits of shape ``(B, 1)``.
        targets : torch.Tensor
            Progression labels of shape ``(B,)`` (0, 1, or -1 for non-MCI).

        Returns
        -------
        torch.Tensor
            Scalar loss averaged over MCI patients.
        """
        # Filter to MCI patients only (label >= 0)
        mci_mask = targets >= 0
        if mci_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        valid_logits = logits[mci_mask].squeeze(-1)   # (N_mci,)
        valid_targets = targets[mci_mask].float()       # (N_mci,)

        loss = F.binary_cross_entropy_with_logits(
            valid_logits, valid_targets,
            pos_weight=self.pos_weight,
        )
        return loss


class CombinedLoss(nn.Module):
    """Multi-task loss combining diagnosis and progression objectives.

    Parameters
    ----------
    diagnosis_weight : float
        Weight for the diagnosis loss term.
    progression_weight : float
        Weight for the progression loss term.
    class_weights : torch.Tensor, optional
        Class weights for diagnosis loss.
    progression_pos_weight : float, optional
        Positive class weight for progression loss.
    """

    def __init__(
        self,
        diagnosis_weight: float = DIAGNOSIS_LOSS_WEIGHT,
        progression_weight: float = PROGRESSION_LOSS_WEIGHT,
        class_weights: torch.Tensor | None = None,
        progression_pos_weight: float | None = None,
    ) -> None:
        super().__init__()
        self.diagnosis_weight = diagnosis_weight
        self.progression_weight = progression_weight
        self.diagnosis_loss = DiagnosisLoss(class_weights=class_weights)
        self.progression_loss = ProgressionLoss(pos_weight=progression_pos_weight)

        logger.info(
            "CombinedLoss: diagnosis_w=%.2f, progression_w=%.2f",
            diagnosis_weight,
            progression_weight,
        )

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute combined loss.

        Parameters
        ----------
        outputs : dict
            Model outputs with keys ``diagnosis_logits``, ``progression_logits``.
        targets : dict
            Target labels with keys ``diagnosis``, ``progression``, ``mask``.

        Returns
        -------
        dict[str, torch.Tensor]
            * ``total``: weighted combined loss
            * ``diagnosis``: diagnosis loss component
            * ``progression``: progression loss component
        """
        dx_loss = self.diagnosis_loss(
            logits=outputs["diagnosis_logits"],
            targets=targets["diagnosis"],
            mask=targets["mask"],
        )

        prog_loss = self.progression_loss(
            logits=outputs["progression_logits"],
            targets=targets["progression"],
        )

        total = (
            self.diagnosis_weight * dx_loss
            + self.progression_weight * prog_loss
        )

        return {
            "total": total,
            "diagnosis": dx_loss,
            "progression": prog_loss,
        }

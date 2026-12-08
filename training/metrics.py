# =============================================================================
# metrics.py — Evaluation Metrics
# =============================================================================
# Computes classification metrics: accuracy, precision, recall, F1, ROC-AUC,
# sensitivity, specificity, and confusion matrix for both diagnosis and
# progression tasks.
# =============================================================================

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config.config import CLASS_NAMES, NUM_CLASSES

logger = logging.getLogger(__name__)


def compute_diagnosis_metrics(
    all_logits: torch.Tensor,
    all_targets: torch.Tensor,
    all_masks: torch.Tensor,
) -> dict[str, Any]:
    """Compute diagnosis classification metrics.

    Parameters
    ----------
    all_logits : torch.Tensor
        Concatenated logits of shape ``(N, T, num_classes)``.
    all_targets : torch.Tensor
        Concatenated targets of shape ``(N, T)`` (long).
    all_masks : torch.Tensor
        Concatenated masks of shape ``(N, T)`` (bool).

    Returns
    -------
    dict
        Dictionary with accuracy, precision, recall, f1 (macro & per-class),
        confusion_matrix, roc_auc, sensitivity, specificity, and
        classification_report.
    """
    # Flatten and filter valid visits
    logits_flat = all_logits.reshape(-1, all_logits.shape[-1])
    targets_flat = all_targets.reshape(-1)
    mask_flat = all_masks.reshape(-1)

    valid_logits = logits_flat[mask_flat].cpu()
    valid_targets = targets_flat[mask_flat].cpu().numpy()

    if len(valid_targets) == 0:
        logger.warning("No valid visits for diagnosis metrics.")
        return {
            "accuracy": 0.0, "precision_macro": 0.0, "recall_macro": 0.0,
            "f1_macro": 0.0, "roc_auc": None, "sensitivity": {},
            "specificity": {}, "per_class_precision": {},
            "per_class_recall": {}, "per_class_f1": {},
            "confusion_matrix": np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int),
            "classification_report": "No valid visits.",
            "predictions": np.array([]), "probabilities": np.array([]),
            "targets": np.array([]), "error": "No valid visits",
        }

    # Predictions
    probs = torch.softmax(valid_logits, dim=-1).numpy()
    preds = np.argmax(probs, axis=-1)

    # Basic metrics
    accuracy = accuracy_score(valid_targets, preds)
    precision = precision_score(
        valid_targets, preds, average="macro", zero_division=0
    )
    recall = recall_score(
        valid_targets, preds, average="macro", zero_division=0
    )
    f1_macro = f1_score(
        valid_targets, preds, average="macro", zero_division=0
    )

    # Per-class metrics
    present_labels = sorted(set(valid_targets.tolist()))
    present_names = [CLASS_NAMES[i] for i in present_labels if i < len(CLASS_NAMES)]

    per_class_precision = precision_score(
        valid_targets, preds, average=None, labels=present_labels, zero_division=0
    )
    per_class_recall = recall_score(
        valid_targets, preds, average=None, labels=present_labels, zero_division=0
    )
    per_class_f1 = f1_score(
        valid_targets, preds, average=None, labels=present_labels, zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(valid_targets, preds, labels=list(range(NUM_CLASSES)))

    # Sensitivity & Specificity (per-class)
    sensitivity = {}
    specificity = {}
    for i, name in enumerate(CLASS_NAMES):
        if i < cm.shape[0]:
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = cm.sum() - tp - fn - fp
            sensitivity[name] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity[name] = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # ROC-AUC (one-vs-rest, if more than 1 class present)
    roc_auc = None
    try:
        if len(present_labels) > 1 and probs.shape[1] == NUM_CLASSES:
            roc_auc = roc_auc_score(
                valid_targets, probs, multi_class="ovr", average="macro",
                labels=list(range(NUM_CLASSES)),
            )
    except ValueError as e:
        logger.warning("ROC-AUC computation failed: %s", e)

    # Classification report (text)
    report = classification_report(
        valid_targets, preds, target_names=CLASS_NAMES,
        labels=list(range(NUM_CLASSES)), zero_division=0,
    )

    return {
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1_macro),
        "per_class_precision": {
            present_names[i]: float(v)
            for i, v in enumerate(per_class_precision)
        },
        "per_class_recall": {
            present_names[i]: float(v)
            for i, v in enumerate(per_class_recall)
        },
        "per_class_f1": {
            present_names[i]: float(v)
            for i, v in enumerate(per_class_f1)
        },
        "confusion_matrix": cm,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "roc_auc": roc_auc,
        "classification_report": report,
        "predictions": preds,
        "probabilities": probs,
        "targets": valid_targets,
    }


def compute_progression_metrics(
    all_logits: torch.Tensor,
    all_targets: torch.Tensor,
) -> dict[str, Any]:
    """Compute MCI → AD progression prediction metrics.

    Parameters
    ----------
    all_logits : torch.Tensor
        Progression logits of shape ``(N, 1)``.
    all_targets : torch.Tensor
        Progression labels of shape ``(N,)`` (0, 1, or -1).

    Returns
    -------
    dict
        Accuracy, precision, recall, f1, roc_auc, sensitivity, specificity,
        confusion_matrix for the binary progression task.
    """
    # Filter to MCI patients only
    mci_mask = all_targets >= 0
    if mci_mask.sum() == 0:
        logger.warning("No MCI patients for progression metrics.")
        return {"accuracy": 0.0, "error": "No MCI patients"}

    logits = all_logits[mci_mask].squeeze(-1).cpu()
    targets = all_targets[mci_mask].cpu().numpy()

    # Predictions
    probs = torch.sigmoid(logits).numpy()
    preds = (probs >= 0.5).astype(int)

    accuracy = accuracy_score(targets, preds)
    precision = precision_score(targets, preds, zero_division=0)
    recall = recall_score(targets, preds, zero_division=0)
    f1 = f1_score(targets, preds, zero_division=0)

    # Confusion matrix
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity_val = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # ROC-AUC
    roc_auc = None
    try:
        if len(set(targets)) > 1:
            roc_auc = roc_auc_score(targets, probs)
    except ValueError as e:
        logger.warning("Progression ROC-AUC failed: %s", e)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity_val),
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "predictions": preds,
        "probabilities": probs,
        "targets": targets,
        "num_mci_patients": int(mci_mask.sum()),
        "num_converters": int((targets == 1).sum()),
        "num_stable": int((targets == 0).sum()),
    }

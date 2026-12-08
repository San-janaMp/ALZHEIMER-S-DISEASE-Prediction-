# =============================================================================
# evaluator.py — Full Evaluation Pipeline
# =============================================================================
# Evaluates the trained model on the test set, generates confusion matrices,
# ROC curves, loss curves, and comprehensive metric reports.
# =============================================================================

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.config import CLASS_NAMES, DEVICE, NUM_CLASSES, RESULTS_DIR
from training.metrics import compute_diagnosis_metrics, compute_progression_metrics

logger = logging.getLogger(__name__)


class Evaluator:
    """Comprehensive model evaluation pipeline.

    Parameters
    ----------
    model : nn.Module
        Trained model.
    test_loader : DataLoader
        Test set DataLoader.
    results_dir : str | Path
        Directory to save evaluation results and plots.
    """

    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        results_dir: str | Path = RESULTS_DIR,
    ) -> None:
        self.model = model.to(DEVICE)
        self.test_loader = test_loader
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def evaluate(self) -> dict[str, Any]:
        """Run full evaluation on the test set.

        Returns
        -------
        dict
            Diagnosis and progression metrics, plus raw predictions.
        """
        self.model.eval()
        logger.info("Evaluating on test set (%d batches)...", len(self.test_loader))

        all_dx_logits = []
        all_dx_targets = []
        all_masks = []
        all_prog_logits = []
        all_prog_targets = []
        all_patient_ids = []

        for batch in self.test_loader:
            mri = batch["mri"].to(DEVICE)
            clinical = batch["clinical"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)

            outputs = self.model(mri, clinical, mask)

            all_dx_logits.append(outputs["diagnosis_logits"].cpu())
            all_dx_targets.append(batch["diagnosis"])
            all_masks.append(batch["mask"])
            all_prog_logits.append(outputs["progression_logits"].cpu())
            all_prog_targets.append(batch["progression"])
            all_patient_ids.extend(batch["patient_id"])

            del mri, clinical, mask, outputs
            gc.collect()

        # Compute metrics
        dx_metrics = compute_diagnosis_metrics(
            torch.cat(all_dx_logits),
            torch.cat(all_dx_targets),
            torch.cat(all_masks),
        )
        prog_metrics = compute_progression_metrics(
            torch.cat(all_prog_logits),
            torch.cat(all_prog_targets),
        )

        results = {
            "diagnosis": dx_metrics,
            "progression": prog_metrics,
            "patient_ids": all_patient_ids,
        }

        # Save results
        self._save_results(results)

        return results

    def _save_results(self, results: dict[str, Any]) -> None:
        """Save evaluation results to JSON (excluding non-serializable objects)."""
        serializable = {}
        for task_name in ["diagnosis", "progression"]:
            task = results.get(task_name, {})
            serializable[task_name] = {}
            for k, v in task.items():
                if isinstance(v, np.ndarray):
                    serializable[task_name][k] = v.tolist()
                elif isinstance(v, (float, int, str, list, dict, type(None))):
                    serializable[task_name][k] = v

        with open(self.results_dir / "evaluation_results.json", "w") as f:
            json.dump(serializable, f, indent=2, default=str)
        logger.info("Results saved to %s", self.results_dir / "evaluation_results.json")

    def plot_confusion_matrix(
        self, results: dict[str, Any]
    ) -> Path:
        """Plot and save the diagnosis confusion matrix.

        Parameters
        ----------
        results : dict
            Evaluation results from :meth:`evaluate`.

        Returns
        -------
        Path
            Path to the saved figure.
        """
        cm = results["diagnosis"]["confusion_matrix"]

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            ax=ax, cbar_kws={"label": "Count"},
        )
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual", fontsize=12)
        ax.set_title("Diagnosis Confusion Matrix", fontsize=14)
        plt.tight_layout()

        path = self.results_dir / "confusion_matrix.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved to %s", path)
        return path

    def plot_roc_curves(self, results: dict[str, Any]) -> Path:
        """Plot per-class ROC curves for diagnosis.

        Parameters
        ----------
        results : dict
            Evaluation results from :meth:`evaluate`.

        Returns
        -------
        Path
            Path to the saved figure.
        """
        from sklearn.metrics import roc_curve, auc
        from sklearn.preprocessing import label_binarize

        probs = results["diagnosis"]["probabilities"]
        targets = results["diagnosis"]["targets"]

        # Binarize targets for one-vs-rest
        targets_bin = label_binarize(targets, classes=list(range(NUM_CLASSES)))

        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ["#2196F3", "#FF9800", "#F44336"]

        for i, (name, color) in enumerate(zip(CLASS_NAMES, colors)):
            if targets_bin.shape[1] > i:
                fpr, tpr, _ = roc_curve(targets_bin[:, i], probs[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=color, lw=2,
                        label=f"{name} (AUC = {roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves (One-vs-Rest)", fontsize=14)
        ax.legend(loc="lower right", fontsize=11)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        plt.tight_layout()

        path = self.results_dir / "roc_curves.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("ROC curves saved to %s", path)
        return path

    def plot_training_curves(self, history: dict[str, list[float]]) -> Path:
        """Plot training and validation loss curves.

        Parameters
        ----------
        history : dict
            Training history from :class:`Trainer`.

        Returns
        -------
        Path
            Path to the saved figure.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        epochs = range(1, len(history["train_loss"]) + 1)

        # Total loss
        axes[0, 0].plot(epochs, history["train_loss"], "b-", label="Train")
        axes[0, 0].plot(epochs, history["val_loss"], "r-", label="Validation")
        axes[0, 0].set_title("Total Loss", fontsize=12)
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Diagnosis loss
        axes[0, 1].plot(epochs, history["train_dx_loss"], "b-", label="Train")
        axes[0, 1].plot(epochs, history["val_dx_loss"], "r-", label="Validation")
        axes[0, 1].set_title("Diagnosis Loss", fontsize=12)
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Loss")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Validation accuracy & F1
        axes[1, 0].plot(epochs, history["val_accuracy"], "g-", label="Accuracy")
        axes[1, 0].plot(epochs, history["val_f1"], "m-", label="F1 (macro)")
        axes[1, 0].set_title("Validation Metrics", fontsize=12)
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Score")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_ylim([0, 1])

        # Learning rate
        axes[1, 1].plot(epochs, history["learning_rate"], "k-")
        axes[1, 1].set_title("Learning Rate Schedule", fontsize=12)
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("LR")
        axes[1, 1].set_yscale("log")
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle("Training Curves", fontsize=14, fontweight="bold")
        plt.tight_layout()

        path = self.results_dir / "training_curves.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("Training curves saved to %s", path)
        return path

    def print_summary(self, results: dict[str, Any]) -> str:
        """Print a formatted evaluation summary.

        Parameters
        ----------
        results : dict
            Evaluation results.

        Returns
        -------
        str
            Formatted summary string.
        """
        dx = results["diagnosis"]
        prog = results["progression"]

        lines = [
            "=" * 60,
            "MODEL EVALUATION SUMMARY",
            "=" * 60,
            "",
            "--- Diagnosis Classification (CN / MCI / AD) ---",
            f"  Accuracy:         {dx.get('accuracy', 0):.4f}",
            f"  Precision (macro): {dx.get('precision_macro', 0):.4f}",
            f"  Recall (macro):    {dx.get('recall_macro', 0):.4f}",
            f"  F1 Score (macro):  {dx.get('f1_macro', 0):.4f}",
            f"  ROC-AUC:          {dx.get('roc_auc', 'N/A')}",
            "",
        ]

        if "sensitivity" in dx:
            lines.append("  Per-class Sensitivity / Specificity:")
            for cls in CLASS_NAMES:
                sens = dx["sensitivity"].get(cls, 0)
                spec = dx["specificity"].get(cls, 0)
                lines.append(f"    {cls:5s}: Sens={sens:.4f}, Spec={spec:.4f}")

        lines.extend([
            "",
            "--- MCI → AD Progression Prediction ---",
            f"  MCI patients:     {prog.get('num_mci_patients', 0)}",
            f"  Converters:       {prog.get('num_converters', 0)}",
            f"  Stable:           {prog.get('num_stable', 0)}",
            f"  Accuracy:         {prog.get('accuracy', 0):.4f}",
            f"  Precision:        {prog.get('precision', 0):.4f}",
            f"  Recall:           {prog.get('recall', 0):.4f}",
            f"  F1 Score:         {prog.get('f1', 0):.4f}",
            f"  Sensitivity:      {prog.get('sensitivity', 0):.4f}",
            f"  Specificity:      {prog.get('specificity', 0):.4f}",
            f"  ROC-AUC:          {prog.get('roc_auc', 'N/A')}",
            "",
            "=" * 60,
            "⚠️  DEMO — NOT A REAL CLINICAL PREDICTION.",
            "=" * 60,
        ])

        summary = "\n".join(lines)
        print(summary)

        # Save to file
        with open(self.results_dir / "evaluation_summary.txt", "w") as f:
            f.write(summary)

        return summary

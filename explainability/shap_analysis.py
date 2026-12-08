# =============================================================================
# shap_analysis.py — SHAP Feature Importance for Clinical Data
# =============================================================================
# Uses SHAP (KernelExplainer) to understand which clinical features most
# influence the model's diagnosis predictions.
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from config.config import (
    CLASS_NAMES,
    CLINICAL_FEATURES,
    DEVICE,
    RESULTS_DIR,
    SHAP_BACKGROUND_SAMPLES,
)

logger = logging.getLogger(__name__)


class ClinicalSHAPAnalyzer:
    """SHAP analysis for clinical feature importance.

    Uses KernelExplainer to compute SHAP values for the clinical features,
    showing which features most influence diagnosis predictions.

    Parameters
    ----------
    model : nn.Module
        Trained AlzheimerModel.
    background_data : np.ndarray
        Background dataset for SHAP KernelExplainer, shape
        ``(num_samples, num_features)``.
    feature_names : list[str]
        Names of clinical features.
    """

    def __init__(
        self,
        model: nn.Module,
        background_data: np.ndarray,
        feature_names: list[str] = CLINICAL_FEATURES,
    ) -> None:
        self.model = model
        self.feature_names = feature_names
        self.background_data = background_data

        # Limit background samples for efficiency
        if len(background_data) > SHAP_BACKGROUND_SAMPLES:
            indices = np.random.choice(
                len(background_data), SHAP_BACKGROUND_SAMPLES, replace=False
            )
            self.background_data = background_data[indices]

        logger.info(
            "ClinicalSHAPAnalyzer: %d features, %d background samples",
            len(feature_names), len(self.background_data),
        )

    def _prediction_function(self, clinical_data: np.ndarray) -> np.ndarray:
        """Wrapper that takes clinical data and returns diagnosis probabilities.

        This function creates a minimal input for the model using only clinical
        data (MRI is set to zeros) to isolate clinical feature contributions.

        Parameters
        ----------
        clinical_data : np.ndarray
            Clinical features of shape ``(N, num_features)``.

        Returns
        -------
        np.ndarray
            Diagnosis probabilities of shape ``(N, num_classes)``.
        """
        self.model.eval()
        N = clinical_data.shape[0]
        results = []

        with torch.no_grad():
            for i in range(N):
                # Create minimal input: 1 patient, 1 visit, zero MRI
                clinical_tensor = torch.tensor(
                    clinical_data[i:i+1], dtype=torch.float32
                ).unsqueeze(1).to(DEVICE)  # (1, 1, F)

                # Zero MRI (we're isolating clinical contributions)
                from config.config import MRI_TARGET_SIZE
                mri_tensor = torch.zeros(
                    1, 1, 1, *MRI_TARGET_SIZE, dtype=torch.float32, device=DEVICE
                )

                mask = torch.ones(1, 1, dtype=torch.bool, device=DEVICE)

                outputs = self.model(mri_tensor, clinical_tensor, mask)

                # Get diagnosis probabilities for the single visit
                logits = outputs["diagnosis_logits"][0, 0]  # (num_classes,)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                results.append(probs)

        return np.array(results)

    def compute_shap_values(
        self, test_data: np.ndarray, max_samples: int = 20
    ) -> Any:
        """Compute SHAP values for test samples.

        Parameters
        ----------
        test_data : np.ndarray
            Test clinical features, shape ``(N, num_features)``.
        max_samples : int
            Maximum number of test samples to explain (for speed).

        Returns
        -------
        shap.Explanation or np.ndarray
            SHAP values for each test sample and class.
        """
        try:
            import shap
        except ImportError:
            logger.error(
                "SHAP not installed. Install with: pip install shap"
            )
            return None

        # Limit test samples for speed
        if len(test_data) > max_samples:
            test_data = test_data[:max_samples]

        logger.info("Computing SHAP values for %d samples...", len(test_data))

        explainer = shap.KernelExplainer(
            self._prediction_function, self.background_data
        )

        shap_values = explainer.shap_values(test_data, nsamples=100, silent=True)

        logger.info("SHAP computation complete.")
        return shap_values

    def plot_summary(
        self,
        shap_values: Any,
        test_data: np.ndarray,
        save_dir: str | Path = RESULTS_DIR,
    ) -> list[Path]:
        """Create SHAP summary plots for each diagnosis class.

        Parameters
        ----------
        shap_values : list or np.ndarray
            SHAP values from :meth:`compute_shap_values`.
        test_data : np.ndarray
            Test data used to compute SHAP values.
        save_dir : str | Path
            Directory to save plots.

        Returns
        -------
        list[Path]
            Paths to saved figures.
        """
        try:
            import shap
        except ImportError:
            logger.error("SHAP not installed.")
            return []

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        # Summary plot for each class
        for i, class_name in enumerate(CLASS_NAMES):
            if isinstance(shap_values, list) and i < len(shap_values):
                sv = shap_values[i]
            elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                sv = shap_values[:, :, i]
            else:
                continue

            fig, ax = plt.subplots(figsize=(10, 6))
            # Manual bar plot of mean absolute SHAP values
            mean_abs_shap = np.abs(sv).mean(axis=0)
            sorted_idx = np.argsort(mean_abs_shap)

            ax.barh(
                range(len(sorted_idx)),
                mean_abs_shap[sorted_idx],
                color="#2196F3",
                alpha=0.8,
            )
            ax.set_yticks(range(len(sorted_idx)))
            ax.set_yticklabels(
                [self.feature_names[i] for i in sorted_idx], fontsize=10
            )
            ax.set_xlabel("Mean |SHAP value|", fontsize=12)
            ax.set_title(
                f"Feature Importance for {class_name} Prediction\n"
                f"⚠️ DEMO — NOT A REAL CLINICAL PREDICTION",
                fontsize=13,
            )
            plt.tight_layout()

            path = save_dir / f"shap_importance_{class_name}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            paths.append(path)
            logger.info("SHAP summary for %s saved to %s", class_name, path)

        return paths

    def plot_force(
        self,
        shap_values: Any,
        test_data: np.ndarray,
        sample_idx: int = 0,
        save_dir: str | Path = RESULTS_DIR,
    ) -> Path:
        """Create a SHAP bar chart for a single prediction.

        Parameters
        ----------
        shap_values : list or np.ndarray
            SHAP values.
        test_data : np.ndarray
            Test data.
        sample_idx : int
            Index of the sample to explain.
        save_dir : str | Path
            Directory to save.

        Returns
        -------
        Path
            Path to saved figure.
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(6 * len(CLASS_NAMES), 5))
        if len(CLASS_NAMES) == 1:
            axes = [axes]

        for i, (class_name, ax) in enumerate(zip(CLASS_NAMES, axes)):
            if isinstance(shap_values, list) and i < len(shap_values):
                sv = shap_values[i][sample_idx]
            elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                sv = shap_values[sample_idx, :, i]
            else:
                continue

            colors = ["#F44336" if v > 0 else "#2196F3" for v in sv]
            sorted_idx = np.argsort(np.abs(sv))

            ax.barh(
                range(len(sorted_idx)),
                sv[sorted_idx],
                color=[colors[j] for j in sorted_idx],
                alpha=0.8,
            )
            ax.set_yticks(range(len(sorted_idx)))
            ax.set_yticklabels(
                [self.feature_names[j] for j in sorted_idx], fontsize=9
            )
            ax.set_xlabel("SHAP value", fontsize=10)
            ax.set_title(f"{class_name}", fontsize=11)
            ax.axvline(x=0, color="black", linewidth=0.5)

        plt.suptitle(
            f"SHAP Feature Contributions — Sample {sample_idx}\n"
            f"⚠️ DEMO — NOT A REAL CLINICAL PREDICTION",
            fontsize=12, fontweight="bold",
        )
        plt.tight_layout()

        path = save_dir / f"shap_force_sample{sample_idx}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("SHAP force plot saved to %s", path)
        return path

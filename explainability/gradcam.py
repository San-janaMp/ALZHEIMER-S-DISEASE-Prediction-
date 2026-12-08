# =============================================================================
# gradcam.py — 3D Grad-CAM for MRI Encoder
# =============================================================================
# Implements Gradient-weighted Class Activation Mapping for 3D brain MRI.
# Visualises which brain regions most influence the model's diagnosis.
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import CLASS_NAMES, DEVICE, MRI_TARGET_SIZE, RESULTS_DIR

logger = logging.getLogger(__name__)


class GradCAM3D:
    """Gradient-weighted Class Activation Mapping for 3D CNN.

    Computes a heatmap highlighting the brain regions that most strongly
    influence the model's prediction for a given diagnosis class.

    Parameters
    ----------
    model : nn.Module
        The full AlzheimerModel.
    target_layer : nn.Module
        The target convolutional layer to compute Grad-CAM on
        (typically the last conv block of the MRI encoder).
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        # Register hooks
        self._forward_hook = target_layer.register_forward_hook(self._save_activation)
        self._backward_hook = target_layer.register_full_backward_hook(
            self._save_gradient
        )

        logger.info("GradCAM3D initialised on layer: %s", type(target_layer).__name__)

    def _save_activation(
        self, module: nn.Module, input: tuple, output: torch.Tensor
    ) -> None:
        """Forward hook to save activations."""
        self._activations = output.detach()

    def _save_gradient(
        self, module: nn.Module, grad_input: tuple, grad_output: tuple
    ) -> None:
        """Backward hook to save gradients."""
        self._gradients = grad_output[0].detach()

    def compute(
        self,
        mri_volume: torch.Tensor,
        clinical: torch.Tensor,
        mask: torch.Tensor,
        target_class: int,
        visit_idx: int = 0,
    ) -> np.ndarray:
        """Compute Grad-CAM heatmap for a single MRI volume.

        Parameters
        ----------
        mri_volume : torch.Tensor
            MRI input of shape ``(1, T, 1, H, W, D)`` (single patient).
        clinical : torch.Tensor
            Clinical features of shape ``(1, T, num_features)``.
        mask : torch.Tensor
            Visit mask of shape ``(1, T)``.
        target_class : int
            Target diagnosis class index (0=CN, 1=MCI, 2=AD).
        visit_idx : int
            Which visit to compute Grad-CAM for.

        Returns
        -------
        np.ndarray
            Grad-CAM heatmap of shape ``(H, W, D)`` normalised to [0, 1].
        """
        self.model.eval()

        # We need gradients for Grad-CAM
        mri_volume = mri_volume.to(DEVICE).requires_grad_(False)
        clinical = clinical.to(DEVICE)
        mask = mask.to(DEVICE)

        # Enable gradient computation on input
        mri_input = mri_volume.clone().detach().requires_grad_(True)

        # Forward pass
        self.model.zero_grad()
        outputs = self.model(mri_input, clinical, mask)

        # Get the target class score for the specified visit
        target_score = outputs["diagnosis_logits"][0, visit_idx, target_class]

        # Backward pass
        target_score.backward(retain_graph=False)

        if self._activations is None or self._gradients is None:
            logger.warning("Grad-CAM: No activations or gradients captured.")
            return np.zeros(MRI_TARGET_SIZE)

        # Compute weights: global average pool the gradients
        # activations: (1, C, H', W', D'), gradients: same shape
        weights = self._gradients.mean(dim=[2, 3, 4], keepdim=True)  # (1, C, 1, 1, 1)

        # Weighted combination of activation maps
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, H', W', D')

        # ReLU (only positive contributions)
        cam = F.relu(cam)

        # Upsample to original MRI size
        cam = F.interpolate(
            cam,
            size=MRI_TARGET_SIZE,
            mode="trilinear",
            align_corners=False,
        )

        # Normalise to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def visualise_slices(
        self,
        mri_volume: np.ndarray,
        heatmap: np.ndarray,
        target_class: int,
        save_dir: str | Path = RESULTS_DIR,
        patient_id: str = "unknown",
        num_slices: int = 5,
    ) -> Path:
        """Visualise Grad-CAM heatmap overlaid on MRI slices.

        Shows axial, coronal, and sagittal views with the heatmap overlaid.

        Parameters
        ----------
        mri_volume : np.ndarray
            Original MRI volume of shape ``(H, W, D)`` or ``(1, H, W, D)``.
        heatmap : np.ndarray
            Grad-CAM heatmap of shape ``(H, W, D)``.
        target_class : int
            Target class index (for the title).
        save_dir : str | Path
            Directory to save the figure.
        patient_id : str
            Patient ID for the filename.
        num_slices : int
            Number of evenly-spaced slices to show per view.

        Returns
        -------
        Path
            Path to the saved figure.
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        if mri_volume.ndim == 4:
            mri_volume = mri_volume[0]

        class_name = CLASS_NAMES[target_class] if target_class < len(CLASS_NAMES) else str(target_class)

        fig, axes = plt.subplots(3, num_slices, figsize=(4 * num_slices, 12))
        views = ["Axial", "Coronal", "Sagittal"]

        for view_idx, (view_name, axis) in enumerate(
            zip(views, [2, 1, 0])
        ):
            n_total = mri_volume.shape[axis]
            slice_indices = np.linspace(
                n_total * 0.2, n_total * 0.8, num_slices, dtype=int
            )

            for col, s_idx in enumerate(slice_indices):
                ax = axes[view_idx, col]

                # Extract slice
                slc = [slice(None)] * 3
                slc[axis] = s_idx
                mri_slice = mri_volume[tuple(slc)]
                heat_slice = heatmap[tuple(slc)]

                ax.imshow(mri_slice.T, cmap="gray", origin="lower", aspect="auto")
                ax.imshow(
                    heat_slice.T, cmap="jet", alpha=0.4, origin="lower", aspect="auto"
                )
                ax.set_title(f"{view_name} #{s_idx}", fontsize=9)
                ax.axis("off")

        plt.suptitle(
            f"Grad-CAM: {class_name} prediction — Patient {patient_id}\n"
            f"⚠️ DEMO — NOT A REAL CLINICAL PREDICTION",
            fontsize=13, fontweight="bold",
        )
        plt.tight_layout()

        path = save_dir / f"gradcam_{patient_id}_{class_name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Grad-CAM visualisation saved to %s", path)
        return path

    def remove_hooks(self) -> None:
        """Remove registered hooks."""
        self._forward_hook.remove()
        self._backward_hook.remove()
        logger.info("Grad-CAM hooks removed.")

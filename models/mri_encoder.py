# =============================================================================
# mri_encoder.py — Lightweight 3D CNN Encoder for Brain MRI Volumes
# =============================================================================
# Extracts spatial features from 3D T1-weighted MRI volumes.
# Designed for CPU-only training with 16 GB RAM: uses small channel counts,
# aggressive pooling, and optional gradient checkpointing.
# =============================================================================

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from config.config import (
    DEVICE,
    MRI_DROPOUT,
    MRI_ENCODER_CHANNELS,
    MRI_ENCODER_OUT_DIM,
    USE_GRADIENT_CHECKPOINTING,
)

logger = logging.getLogger(__name__)


class ConvBlock3D(nn.Module):
    """Single 3D convolutional block: Conv3D → BatchNorm → ReLU → MaxPool.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    pool : bool
        Whether to apply 2×2×2 max pooling after convolution.
    """

    def __init__(self, in_channels: int, out_channels: int, pool: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(B, C_in, H, W, D)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(B, C_out, H', W', D')``.
        """
        return self.pool(self.relu(self.bn(self.conv(x))))


class MRIEncoder(nn.Module):
    """Lightweight 3D CNN encoder for brain MRI volumes.

    Architecture
    ------------
    4 convolutional blocks with progressive channel expansion and 2× pooling:

    ``(1, 96, 112, 96) → 32 → 64 → 128 → 256``

    After the conv blocks, global average pooling reduces the spatial dimensions
    to a single feature vector, followed by a linear projection.

    Parameters
    ----------
    channels : list[int]
        Channel progression including input (default: ``[1, 32, 64, 128, 256]``).
    out_dim : int
        Output feature dimension (default: 256).
    dropout : float
        Dropout rate before the final projection (default: 0.3).
    use_checkpointing : bool
        Enable gradient checkpointing to reduce memory at the cost of speed.

    Input Shape
    -----------
    ``(B, 1, H, W, D)`` — batch of single-channel 3D volumes.

    Output Shape
    ------------
    ``(B, out_dim)`` — batch of feature vectors.
    """

    def __init__(
        self,
        channels: list[int] = MRI_ENCODER_CHANNELS,
        out_dim: int = MRI_ENCODER_OUT_DIM,
        dropout: float = MRI_DROPOUT,
        use_checkpointing: bool = USE_GRADIENT_CHECKPOINTING,
    ) -> None:
        super().__init__()
        self.use_checkpointing = use_checkpointing

        # Build convolutional blocks
        self.conv_blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.conv_blocks.append(
                ConvBlock3D(channels[i], channels[i + 1], pool=True)
            )

        # Global average pooling → feature vector
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.projection = nn.Linear(channels[-1], out_dim)

        # Store for Grad-CAM: the last conv block's output is the target
        self._last_conv_output: Optional[torch.Tensor] = None
        self._last_conv_grad: Optional[torch.Tensor] = None

        # Count parameters
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "MRIEncoder: %d parameters (%.2f MB)",
            total_params,
            total_params * 4 / 1024 / 1024,
        )

    def _save_activation(self, module: nn.Module, input: tuple, output: torch.Tensor) -> None:
        """Hook to save the last conv block's output for Grad-CAM."""
        self._last_conv_output = output

    def _save_gradient(self, grad: torch.Tensor) -> None:
        """Hook to save gradients for Grad-CAM."""
        self._last_conv_grad = grad

    def register_gradcam_hooks(self) -> None:
        """Register forward/backward hooks on the last conv block for Grad-CAM."""
        last_block = self.conv_blocks[-1]
        last_block.register_forward_hook(self._save_activation)
        logger.info("Grad-CAM hooks registered on last conv block.")

    def get_gradcam_data(self) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return saved activations and gradients for Grad-CAM.

        Returns
        -------
        tuple[Tensor | None, Tensor | None]
            ``(activations, gradients)`` from the last conv block.
        """
        return self._last_conv_output, self._last_conv_grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from a 3D MRI volume.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(B, 1, H, W, D)``.

        Returns
        -------
        torch.Tensor
            Feature vector of shape ``(B, out_dim)``.
        """
        for i, block in enumerate(self.conv_blocks):
            if self.use_checkpointing and self.training:
                x = grad_checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        # Save for Grad-CAM (register gradient hook on last conv output)
        if x.requires_grad:
            x.register_hook(self._save_gradient)
        self._last_conv_output = x

        # Global pooling → flatten → project
        x = self.global_pool(x)       # (B, C, 1, 1, 1)
        x = x.view(x.size(0), -1)     # (B, C)
        x = self.dropout(x)
        x = self.projection(x)        # (B, out_dim)

        return x

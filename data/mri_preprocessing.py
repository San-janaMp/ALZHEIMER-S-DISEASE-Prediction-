# =============================================================================
# data/mri_preprocessing.py — 3D MRI NIfTI Preprocessing Pipeline
# =============================================================================
# Provides end-to-end preprocessing for structural MRI volumes stored as
# NIfTI (.nii / .nii.gz) files.  Pipeline steps:
#
#   1. Load NIfTI & reorient to RAS+ canonical orientation
#   2. Clip intensity outliers at configurable percentiles
#   3. Z-score (or min-max) normalization on non-zero voxels
#   4. Resize to target shape via trilinear interpolation (scipy.ndimage.zoom)
#   5. Convert to a PyTorch float32 tensor with shape (1, H, W, D)
#
# Dependencies: nibabel, numpy, scipy, torch
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
import torch

from config.config import (
    DEVICE,
    MRI_CLIP_PERCENTILE_HIGH,
    MRI_CLIP_PERCENTILE_LOW,
    MRI_NORM_METHOD,
    MRI_TARGET_SIZE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type alias for path-like arguments
# ---------------------------------------------------------------------------
PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# 1. Load NIfTI
# ---------------------------------------------------------------------------
def load_nifti(filepath: PathLike) -> np.ndarray:
    """Load a NIfTI file and reorient the volume to RAS+ canonical space.

    Parameters
    ----------
    filepath : str | Path
        Path to a ``.nii`` or ``.nii.gz`` file.

    Returns
    -------
    np.ndarray
        3-D float32 numpy array in RAS+ orientation.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist on disk.
    ValueError
        If the file cannot be parsed as a valid NIfTI image or the
        resulting volume is empty (all zeros / zero size).
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"NIfTI file not found: {filepath}")

    try:
        img: nib.Nifti1Image = nib.load(str(filepath))  # type: ignore[assignment]
    except Exception as exc:
        raise ValueError(
            f"Failed to load NIfTI file (possibly corrupt): {filepath}"
        ) from exc

    # Reorient to RAS+ canonical orientation
    img = nib.as_closest_canonical(img)

    volume: np.ndarray = img.get_fdata(dtype=np.float32)

    if volume.size == 0:
        raise ValueError(f"Loaded NIfTI volume is empty (0 voxels): {filepath}")

    # Handle 4-D single-frame volumes (e.g. shape (X, Y, Z, 1))
    if volume.ndim == 4 and volume.shape[3] == 1:
        volume = volume[..., 0]

    if volume.ndim != 3:
        raise ValueError(
            f"Expected a 3-D volume, got shape {volume.shape}: {filepath}"
        )

    logger.debug(
        "Loaded %s — shape %s, range [%.2f, %.2f]",
        filepath.name,
        volume.shape,
        volume.min(),
        volume.max(),
    )
    return volume


# ---------------------------------------------------------------------------
# 2. Clip intensity outliers
# ---------------------------------------------------------------------------
def clip_intensity(
    volume: np.ndarray,
    low_pct: float = MRI_CLIP_PERCENTILE_LOW,
    high_pct: float = MRI_CLIP_PERCENTILE_HIGH,
) -> np.ndarray:
    """Clip voxel intensities at the given percentiles.

    Percentiles are computed only on **non-zero** voxels so that the
    large background region does not skew the thresholds.

    Parameters
    ----------
    volume : np.ndarray
        3-D float array representing the MRI volume.
    low_pct : float, optional
        Lower clipping percentile (default from config: 0.5).
    high_pct : float, optional
        Upper clipping percentile (default from config: 99.5).

    Returns
    -------
    np.ndarray
        Clipped volume (same shape, float32).
    """
    non_zero_voxels = volume[volume > 0]

    if non_zero_voxels.size == 0:
        logger.warning("Volume has no non-zero voxels; skipping clipping.")
        return volume.astype(np.float32)

    lo = float(np.percentile(non_zero_voxels, low_pct))
    hi = float(np.percentile(non_zero_voxels, high_pct))

    clipped = np.clip(volume, lo, hi).astype(np.float32)

    logger.debug("Clipped intensities to [%.4f, %.4f] (p%.1f–p%.1f)", lo, hi, low_pct, high_pct)
    return clipped


# ---------------------------------------------------------------------------
# 3. Normalize intensity
# ---------------------------------------------------------------------------
def normalize_volume(
    volume: np.ndarray,
    method: str = MRI_NORM_METHOD,
) -> np.ndarray:
    """Normalize voxel intensities using z-score or min-max scaling.

    For **z-score** normalization the mean and standard deviation are
    computed on non-zero voxels only; the background (zero voxels) is
    left at zero.

    For **min-max** normalization the volume is scaled to [0, 1] using
    the global min and max of non-zero voxels.

    Parameters
    ----------
    volume : np.ndarray
        3-D float array (typically already clipped).
    method : str, optional
        ``"zscore"`` (default) or ``"minmax"``.

    Returns
    -------
    np.ndarray
        Normalized volume (float32).

    Raises
    ------
    ValueError
        If *method* is not ``"zscore"`` or ``"minmax"``.
    """
    method = method.lower().strip()
    volume = volume.astype(np.float32)

    # Build a boolean mask for the brain region (non-zero voxels)
    mask = volume > 0

    if not np.any(mask):
        logger.warning("Volume has no non-zero voxels; returning zeros.")
        return volume

    if method == "zscore":
        mean = float(volume[mask].mean())
        std = float(volume[mask].std())
        if std < 1e-8:
            logger.warning("Near-zero std (%.2e); skipping z-score.", std)
            return volume
        volume[mask] = (volume[mask] - mean) / std
        logger.debug("Z-score norm: mean=%.4f, std=%.4f", mean, std)

    elif method == "minmax":
        v_min = float(volume[mask].min())
        v_max = float(volume[mask].max())
        denom = v_max - v_min
        if denom < 1e-8:
            logger.warning("Near-zero range (%.2e); skipping min-max.", denom)
            return volume
        volume[mask] = (volume[mask] - v_min) / denom
        logger.debug("Min-max norm: min=%.4f, max=%.4f", v_min, v_max)

    else:
        raise ValueError(
            f"Unknown normalization method '{method}'. Use 'zscore' or 'minmax'."
        )

    return volume


# ---------------------------------------------------------------------------
# 4. Resize volume
# ---------------------------------------------------------------------------
def resize_volume(
    volume: np.ndarray,
    target_shape: tuple[int, int, int] = MRI_TARGET_SIZE,
) -> np.ndarray:
    """Resize a 3-D volume to *target_shape* via trilinear interpolation.

    Uses :func:`scipy.ndimage.zoom` with ``order=1`` (bilinear) which is
    a good trade-off between quality and speed for large 3-D arrays.

    Parameters
    ----------
    volume : np.ndarray
        Input 3-D volume.
    target_shape : tuple[int, int, int], optional
        Desired output shape ``(H, W, D)`` (default from config).

    Returns
    -------
    np.ndarray
        Resized volume (float32) with shape *target_shape*.
    """
    current_shape = volume.shape
    zoom_factors = tuple(t / c for t, c in zip(target_shape, current_shape))

    resized = ndi.zoom(volume, zoom_factors, order=1).astype(np.float32)

    logger.debug(
        "Resized %s → %s (zoom factors %s)",
        current_shape,
        resized.shape,
        tuple(round(z, 4) for z in zoom_factors),
    )
    return resized


# ---------------------------------------------------------------------------
# 5. Full preprocessing pipeline
# ---------------------------------------------------------------------------
def preprocess_mri(filepath: PathLike) -> torch.Tensor:
    """Run the complete MRI preprocessing pipeline on a single NIfTI file.

    Pipeline
    --------
    1. Load NIfTI & reorient to RAS+
    2. Clip intensity outliers (percentile-based)
    3. Z-score normalize on non-zero voxels
    4. Resize to ``MRI_TARGET_SIZE``
    5. Convert to ``torch.float32`` tensor with shape ``(1, H, W, D)``

    Parameters
    ----------
    filepath : str | Path
        Path to a ``.nii`` or ``.nii.gz`` file.

    Returns
    -------
    torch.Tensor
        Preprocessed tensor of shape ``(1, H, W, D)`` on the
        configured ``DEVICE`` (CPU by default).
    """
    logger.info("Preprocessing MRI: %s", filepath)

    # Step 1 — load & reorient
    volume = load_nifti(filepath)

    # Step 2 — clip outlier intensities
    volume = clip_intensity(volume)

    # Step 3 — normalize
    volume = normalize_volume(volume)

    # Step 4 — resize to target shape
    volume = resize_volume(volume)

    # Step 5 — convert to channel-first tensor  (1, H, W, D)
    tensor = torch.from_numpy(volume).unsqueeze(0).to(dtype=torch.float32, device=DEVICE)

    logger.info(
        "Preprocessing complete — tensor shape %s, device %s",
        tuple(tensor.shape),
        tensor.device,
    )
    return tensor


# ---------------------------------------------------------------------------
# 6. Preprocess & save
# ---------------------------------------------------------------------------
def preprocess_and_save(
    input_path: PathLike,
    output_path: PathLike,
) -> None:
    """Preprocess an MRI volume and persist the resulting tensor to disk.

    The tensor is saved with :func:`torch.save` so it can later be loaded
    with :func:`torch.load` during training / inference.

    Parameters
    ----------
    input_path : str | Path
        Path to the source NIfTI file.
    output_path : str | Path
        Destination ``.pt`` file path.  Parent directories are created
        automatically if they do not exist.

    Raises
    ------
    FileNotFoundError
        If *input_path* does not exist.
    ValueError
        If the NIfTI file is corrupt or the volume is empty.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tensor = preprocess_mri(input_path)

    torch.save(tensor, str(output_path))
    logger.info("Saved preprocessed tensor → %s", output_path)

# =============================================================================
# data_loader.py — Subject-Level Splitting & DataLoader Creation
# =============================================================================
# Provides utilities to split clinical data by patient (not by visit) to
# prevent data leakage, and to create PyTorch DataLoaders with the custom
# collate function from dataset.py.
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from config.config import (
    BATCH_SIZE,
    DIAGNOSIS_COL,
    MAX_VISITS,
    NUM_WORKERS,
    PATIENT_ID_COL,
    PIN_MEMORY,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from data.dataset import AlzheimerDataset, alzheimer_collate_fn

logger = logging.getLogger(__name__)


# =========================================================================
# Subject-level split
# =========================================================================


def subject_level_split(
    clinical_df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a clinical DataFrame by **patient ID** (not by visit).

    This prevents data leakage: all visits from the same patient appear in
    exactly one split.  The split is stratified by each patient's *baseline*
    (first chronological) diagnosis to maintain class balance across splits.

    Parameters
    ----------
    clinical_df : pd.DataFrame
        Full clinical DataFrame with at least ``PATIENT_ID_COL`` and
        ``DIAGNOSIS_COL`` columns.
    train_ratio : float
        Proportion of patients allocated to the training set.
    val_ratio : float
        Proportion of patients allocated to the validation set.
    test_ratio : float
        Proportion of patients allocated to the test set.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        ``(train_df, val_df, test_df)`` — each containing **all visits**
        for the patients assigned to that split.

    Raises
    ------
    ValueError
        If the ratios do not sum to approximately 1.0 or required columns
        are missing.
    """
    # ---- Validate inputs ----
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {ratio_sum:.4f} "
            f"({train_ratio} + {val_ratio} + {test_ratio})"
        )

    for col in (PATIENT_ID_COL, DIAGNOSIS_COL):
        if col not in clinical_df.columns:
            raise ValueError(f"Column '{col}' not found in clinical DataFrame.")

    # ---- Determine each patient's baseline diagnosis for stratification ----
    # Use the first occurrence per patient (assumes data is roughly sorted,
    # or at least that the first row per patient is representative)
    patient_dx = (
        clinical_df.groupby(PATIENT_ID_COL)[DIAGNOSIS_COL]
        .first()
        .reset_index()
        .rename(columns={DIAGNOSIS_COL: "_baseline_dx"})
    )

    # Convert to plain numpy arrays (avoids PyArrow indexing issues)
    patient_ids = patient_dx[PATIENT_ID_COL].to_numpy()
    baseline_dx = patient_dx["_baseline_dx"].to_numpy()

    # ---- Handle edge cases where stratification may fail ----
    # If a diagnosis class has only 1 patient, stratification would fail.
    # Fall back to non-stratified split if necessary.
    dx_counts = pd.Series(baseline_dx).value_counts()
    min_class_count = dx_counts.min()
    can_stratify = min_class_count >= 3  # Need ≥ 1 per split minimum

    stratify_labels = baseline_dx if can_stratify else None
    if not can_stratify:
        logger.warning(
            "Some diagnosis classes have < 3 patients; falling back to "
            "non-stratified split.  Class counts: %s",
            dx_counts.to_dict(),
        )

    # ---- First split: train vs (val + test) ----
    val_test_ratio = val_ratio + test_ratio
    train_ids, val_test_ids = train_test_split(
        patient_ids,
        test_size=val_test_ratio,
        random_state=seed,
        stratify=stratify_labels,
    )

    # Recompute stratification labels for the val+test subset
    if can_stratify:
        val_test_dx = baseline_dx[
            [i for i, pid in enumerate(patient_ids) if pid in set(val_test_ids)]
        ]
    else:
        val_test_dx = None

    # ---- Second split: val vs test ----
    relative_test_ratio = test_ratio / val_test_ratio
    val_ids, test_ids = train_test_split(
        val_test_ids,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=val_test_dx,
    )

    # ---- Build DataFrames ----
    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    train_df = clinical_df[clinical_df[PATIENT_ID_COL].isin(train_set)].copy()
    val_df = clinical_df[clinical_df[PATIENT_ID_COL].isin(val_set)].copy()
    test_df = clinical_df[clinical_df[PATIENT_ID_COL].isin(test_set)].copy()

    # ---- Log split statistics ----
    logger.info(
        "Subject-level split: %d train (%d visits), %d val (%d visits), "
        "%d test (%d visits)",
        len(train_set),
        len(train_df),
        len(val_set),
        len(val_df),
        len(test_set),
        len(test_df),
    )

    return train_df, val_df, test_df


# =========================================================================
# DataLoader creation
# =========================================================================


def create_data_loaders(
    clinical_df: pd.DataFrame,
    mri_dir: str | Path,
    batch_size: int = BATCH_SIZE,
    max_visits: int = MAX_VISITS,
    num_workers: int = NUM_WORKERS,
    pin_memory: bool = PIN_MEMORY,
    seed: int = RANDOM_SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Full pipeline: split → build datasets → create DataLoaders.

    Parameters
    ----------
    clinical_df : pd.DataFrame
        Complete clinical DataFrame.
    mri_dir : str | Path
        Directory containing preprocessed ``{PTID}_{VISCODE}.pt`` MRI tensors.
    batch_size : int
        Batch size for all loaders (default from config).
    max_visits : int
        Maximum visits per patient (default from config).
    num_workers : int
        Number of DataLoader workers (default from config — 0 on Windows).
    pin_memory : bool
        Whether to pin memory (default from config — False for CPU).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[DataLoader, DataLoader, DataLoader]
        ``(train_loader, val_loader, test_loader)``
    """
    mri_dir = Path(mri_dir)

    # ---- 1. Subject-level split ----
    train_df, val_df, test_df = subject_level_split(
        clinical_df, seed=seed
    )

    # ---- 2. Create datasets ----
    train_dataset = AlzheimerDataset(
        clinical_df=train_df,
        mri_dir=mri_dir,
        max_visits=max_visits,
    )
    val_dataset = AlzheimerDataset(
        clinical_df=val_df,
        mri_dir=mri_dir,
        max_visits=max_visits,
    )
    test_dataset = AlzheimerDataset(
        clinical_df=test_df,
        mri_dir=mri_dir,
        max_visits=max_visits,
    )

    logger.info(
        "Datasets created: train=%d, val=%d, test=%d",
        len(train_dataset),
        len(val_dataset),
        len(test_dataset),
    )

    # ---- 3. Create DataLoaders ----
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=alzheimer_collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=alzheimer_collate_fn,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=alzheimer_collate_fn,
        drop_last=False,
    )

    logger.info(
        "DataLoaders created: train=%d batches, val=%d batches, test=%d batches",
        len(train_loader),
        len(val_loader),
        len(test_loader),
    )

    return train_loader, val_loader, test_loader

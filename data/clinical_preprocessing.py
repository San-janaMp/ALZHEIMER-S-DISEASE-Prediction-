# =============================================================================
# clinical_preprocessing.py — Clinical Tabular Data Preprocessing
# =============================================================================
# This module handles loading, cleaning, imputation, normalisation, and
# progression-label creation for ADNI clinical CSV data.
#
# Key design decisions
# --------------------
# * Diagnosis labels are mapped to the canonical set {CN, MCI, AD}.
# * Missing numeric values are imputed with group-wise (CN/MCI/AD) medians.
# * Normalisation uses sklearn StandardScaler — fit on train, transform on
#   val/test to prevent data leakage.
# * MCI→AD progression labels are derived strictly from *future* visits to
#   avoid temporal data leakage.
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config.config import (
    CLINICAL_FEATURES,
    DATE_COL,
    DIAGNOSIS_COL,
    DIAGNOSIS_LABELS,
    PATIENT_ID_COL,
    PROGRESSION_HORIZON_MONTHS,
    VISIT_COL,
    VISIT_TO_MONTHS,
)

logger = logging.getLogger(__name__)

# Columns expected from the raw CSV (superset: grouping + features + target)
_REQUIRED_COLUMNS: list[str] = [
    PATIENT_ID_COL,
    VISIT_COL,
    DATE_COL,
    DIAGNOSIS_COL,
] + CLINICAL_FEATURES

# ----- Diagnosis‑mapping table ----- #
_DX_MAP: dict[str, str] = {
    # Cognitively Normal
    "CN":                    "CN",
    "Cognitively normal":    "CN",
    "Cognitively Normal":    "CN",
    "NL":                    "CN",
    "Normal":                "CN",
    # Mild Cognitive Impairment
    "MCI":                   "MCI",
    "LMCI":                  "MCI",
    "EMCI":                  "MCI",
    "SMC":                   "MCI",
    "Early MCI":             "MCI",
    "Late MCI":              "MCI",
    "early MCI":             "MCI",
    "late MCI":              "MCI",
    # Alzheimer's Disease / Dementia
    "AD":                    "AD",
    "Dementia":              "AD",
    "Alzheimer's Disease":   "AD",
    "Alzheimer":             "AD",
}


# =====================================================================
# 1. Load Clinical Data
# =====================================================================
def load_clinical_data(filepath: str | Path) -> pd.DataFrame:
    """Load a clinical CSV and perform initial column selection / cleaning.

    Parameters
    ----------
    filepath : str | Path
        Path to the raw ADNI clinical CSV file.

    Returns
    -------
    pd.DataFrame
        DataFrame with only the required columns, duplicate rows removed,
        and ``EXAMDATE`` parsed to ``datetime64``.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    ValueError
        If required columns are missing from the CSV.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Clinical CSV not found: {filepath}")

    logger.info("Loading clinical data from %s", filepath)
    df: pd.DataFrame = pd.read_csv(filepath, low_memory=False)

    # --- Check for required columns ---
    missing_cols = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Clinical CSV is missing required columns: {missing_cols}"
        )

    # Keep only columns we need
    df = df[_REQUIRED_COLUMNS].copy()

    # Drop exact duplicate rows
    df.drop_duplicates(inplace=True)

    # Parse exam date
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    # Strip whitespace from string columns
    for col in [PATIENT_ID_COL, VISIT_COL, DIAGNOSIS_COL]:
        df[col] = df[col].astype(str).str.strip()

    logger.info("Loaded clinical data: %d rows × %d cols", *df.shape)
    return df


# =====================================================================
# 2. Clean / Standardise Diagnosis Labels
# =====================================================================
def clean_diagnosis(df: pd.DataFrame) -> pd.DataFrame:
    """Map diverse ADNI diagnosis labels to the canonical set {CN, MCI, AD}.

    Rows whose diagnosis cannot be mapped (including NaN) are **dropped**.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a ``DX`` column containing raw diagnosis strings.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with cleaned ``DX`` and unmappable rows removed.
    """
    df = df.copy()

    # Map raw labels → canonical labels
    df[DIAGNOSIS_COL] = df[DIAGNOSIS_COL].map(_DX_MAP)

    n_unmapped = df[DIAGNOSIS_COL].isna().sum()
    if n_unmapped > 0:
        logger.warning(
            "Dropping %d rows with unmappable / missing diagnosis labels.",
            n_unmapped,
        )
        df.dropna(subset=[DIAGNOSIS_COL], inplace=True)

    df.reset_index(drop=True, inplace=True)
    logger.info(
        "Diagnosis distribution after cleaning:\n%s",
        df[DIAGNOSIS_COL].value_counts().to_string(),
    )
    return df


# =====================================================================
# 3. Impute Missing Values (Group-wise Median)
# =====================================================================
def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing numeric feature values with group-wise medians.

    Groups are defined by the diagnosis label (CN / MCI / AD).  If a
    group has no non-NaN values for a feature, the overall median is used
    as a fallback.  Rows whose diagnosis is itself missing are dropped
    **before** imputation.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ``DX`` already cleaned and ``CLINICAL_FEATURES``
        columns present.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with NaNs in numeric features filled.
    """
    df = df.copy()

    # Ensure diagnosis is present for grouping
    df.dropna(subset=[DIAGNOSIS_COL], inplace=True)

    # Cast clinical features to float (handles mixed types from CSV)
    for col in CLINICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Compute group-wise medians
    group_medians: pd.DataFrame = df.groupby(DIAGNOSIS_COL)[CLINICAL_FEATURES].median()

    # Overall median as fallback
    overall_medians: pd.Series = df[CLINICAL_FEATURES].median()

    n_missing_before = df[CLINICAL_FEATURES].isna().sum().sum()

    # Apply group-wise imputation
    for dx_label in DIAGNOSIS_LABELS:
        mask = df[DIAGNOSIS_COL] == dx_label
        if mask.sum() == 0:
            continue

        for feat in CLINICAL_FEATURES:
            fill_value = (
                group_medians.loc[dx_label, feat]
                if dx_label in group_medians.index and pd.notna(group_medians.loc[dx_label, feat])
                else overall_medians[feat]
            )
            df.loc[mask, feat] = df.loc[mask, feat].fillna(fill_value)

    n_missing_after = df[CLINICAL_FEATURES].isna().sum().sum()
    logger.info(
        "Imputation: %d → %d missing values in clinical features.",
        n_missing_before,
        n_missing_after,
    )

    df.reset_index(drop=True, inplace=True)
    return df


# =====================================================================
# 4. Create MCI → AD Progression Labels (No Leakage)
# =====================================================================
def create_progression_labels(
    df: pd.DataFrame,
    horizon_months: int = PROGRESSION_HORIZON_MONTHS,
) -> pd.DataFrame:
    """Create binary progression labels for MCI visits.

    For every MCI visit, we look at the **same patient's future visits**
    and check whether an AD diagnosis appears within *horizon_months*.

    * ``progression_label = 1`` → patient converts MCI → AD within the
      horizon.
    * ``progression_label = 0`` → patient remains stable MCI (or CN) in
      all observed future visits within the horizon.
    * ``progression_label = NaN`` → visit is not MCI (CN or AD rows are
      not assigned a progression label).

    **No data leakage**: only future diagnosis values are inspected; no
    future feature values are propagated back as inputs.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned clinical DataFrame with columns ``PTID``, ``VISCODE``,
        ``EXAMDATE``, and ``DX``.
    horizon_months : int, optional
        Look-ahead window in months (default from config: 36).

    Returns
    -------
    pd.DataFrame
        Copy of *df* with an added ``progression_label`` column.
    """
    df = df.copy()

    # Map visit codes to months from baseline
    df["_visit_months"] = df[VISIT_COL].str.lower().map(VISIT_TO_MONTHS)

    # For rows whose visit code is not in the mapping, try parsing from
    # EXAMDATE relative to the patient's baseline.
    if df["_visit_months"].isna().any():
        logger.warning(
            "%d rows have visit codes not in VISIT_TO_MONTHS; "
            "attempting to infer months from EXAMDATE.",
            df["_visit_months"].isna().sum(),
        )
        for ptid, grp in df[df["_visit_months"].isna()].groupby(PATIENT_ID_COL):
            baseline_date = df.loc[
                (df[PATIENT_ID_COL] == ptid) & (df["_visit_months"] == 0),
                DATE_COL,
            ]
            if baseline_date.empty:
                continue
            bl_date = baseline_date.iloc[0]
            for idx in grp.index:
                exam_date = df.at[idx, DATE_COL]
                if pd.notna(exam_date) and pd.notna(bl_date):
                    diff_months = (exam_date - bl_date).days / 30.44
                    df.at[idx, "_visit_months"] = round(diff_months)

    # Initialise progression label as NaN (non-MCI rows stay NaN)
    df["progression_label"] = np.nan

    # Process each patient's MCI visits
    mci_mask = df[DIAGNOSIS_COL] == "MCI"
    mci_patients = df.loc[mci_mask, PATIENT_ID_COL].unique()

    n_prog, n_stable = 0, 0
    for ptid in mci_patients:
        patient_df = df[df[PATIENT_ID_COL] == ptid].sort_values("_visit_months")

        # All rows for this patient — needed to look ahead
        patient_indices = patient_df.index
        patient_months = patient_df["_visit_months"].values
        patient_dx = patient_df[DIAGNOSIS_COL].values

        for i, idx in enumerate(patient_indices):
            # Only label MCI visits
            if patient_dx[i] != "MCI":
                continue

            current_month = patient_months[i]
            if pd.isna(current_month):
                continue  # Cannot compute horizon without month info

            # --- Look at FUTURE visits only (j > i) ---
            progressed = False
            for j in range(i + 1, len(patient_indices)):
                future_month = patient_months[j]
                if pd.isna(future_month):
                    continue
                month_delta = future_month - current_month
                if month_delta < 0:
                    continue  # Safety: skip if data not sorted correctly
                if month_delta > horizon_months:
                    break  # Beyond horizon — stop looking

                if patient_dx[j] == "AD":
                    progressed = True
                    break

            df.at[idx, "progression_label"] = 1.0 if progressed else 0.0
            if progressed:
                n_prog += 1
            else:
                n_stable += 1

    # Clean up helper column
    df.drop(columns=["_visit_months"], inplace=True)

    logger.info(
        "Progression labels: %d progressive, %d stable MCI, "
        "%d non-MCI (unlabelled).",
        n_prog,
        n_stable,
        df["progression_label"].isna().sum(),
    )
    return df


# =====================================================================
# 5. Normalise Numeric Features
# =====================================================================
def normalize_features(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit: bool = True,
) -> tuple[pd.DataFrame, StandardScaler]:
    """Standardise clinical features to zero-mean, unit-variance.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing ``CLINICAL_FEATURES`` columns.
    scaler : StandardScaler, optional
        Pre-fitted scaler.  If *None* and ``fit=True``, a new scaler is
        created and fitted.
    fit : bool
        Whether to fit the scaler on *df*.  Set ``True`` for training
        data and ``False`` for validation / test data (uses the already-
        fitted *scaler*).

    Returns
    -------
    tuple[pd.DataFrame, StandardScaler]
        A copy of *df* with normalised feature columns, and the
        (possibly newly fitted) ``StandardScaler``.

    Raises
    ------
    ValueError
        If ``fit=False`` but *scaler* is ``None``.
    """
    df = df.copy()

    if scaler is None:
        if not fit:
            raise ValueError(
                "A fitted StandardScaler must be provided when fit=False."
            )
        scaler = StandardScaler()

    feature_data = df[CLINICAL_FEATURES].values.astype(np.float32)

    if fit:
        scaled_data = scaler.fit_transform(feature_data)
        logger.info("StandardScaler fitted on %d samples.", len(df))
    else:
        scaled_data = scaler.transform(feature_data)
        logger.info("StandardScaler applied (transform-only) on %d samples.", len(df))

    df[CLINICAL_FEATURES] = scaled_data
    return df, scaler


# =====================================================================
# 6. Full Preprocessing Pipeline
# =====================================================================
def preprocess_clinical(filepath: str | Path) -> pd.DataFrame:
    """Run the full clinical preprocessing pipeline.

    Pipeline stages
    ---------------
    1. **Load** — read CSV, select columns, parse dates.
    2. **Clean** — standardise diagnosis labels to {CN, MCI, AD}.
    3. **Impute** — fill missing numeric features with group medians.
    4. **Progression labels** — create MCI → AD binary labels (future
       visits only, no leakage).
    5. **Sort** — order by patient, then chronologically by exam date.

    .. note::

       Normalisation (``normalize_features``) is intentionally **not**
       included here because it must be applied separately on
       train / val / test splits to avoid data leakage.

    Parameters
    ----------
    filepath : str | Path
        Path to the raw ADNI clinical CSV file.

    Returns
    -------
    pd.DataFrame
        Fully cleaned, imputed, labelled, and sorted DataFrame ready for
        normalisation and downstream modelling.
    """
    logger.info("=" * 60)
    logger.info("Clinical Preprocessing Pipeline — START")
    logger.info("=" * 60)

    # 1. Load
    df = load_clinical_data(filepath)

    # 2. Clean diagnosis labels
    df = clean_diagnosis(df)

    # 3. Impute missing values
    df = impute_missing(df)

    # 4. Create MCI → AD progression labels
    df = create_progression_labels(df)

    # 5. Sort by patient → chronological visit
    df = df.sort_values(
        by=[PATIENT_ID_COL, DATE_COL],
        ascending=[True, True],
    ).reset_index(drop=True)

    logger.info(
        "Clinical Preprocessing Pipeline — DONE  (%d rows × %d cols)",
        *df.shape,
    )
    logger.info("=" * 60)
    return df


# =====================================================================
# CLI entry point (for quick testing)
# =====================================================================
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")

    if len(sys.argv) < 2:
        print("Usage: python clinical_preprocessing.py <path/to/clinical.csv>")
        sys.exit(1)

    result = preprocess_clinical(sys.argv[1])
    print(result.head(20).to_string())
    print(f"\nShape: {result.shape}")
    print(f"Progression label counts:\n{result['progression_label'].value_counts(dropna=False)}")

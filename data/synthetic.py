# =============================================================================
# synthetic.py — Synthetic Data Generator for Pipeline Testing
# =============================================================================
# Generates realistic synthetic MRI volumes and clinical tabular data to
# exercise the full Alzheimer's Disease prediction pipeline WITHOUT requiring
# any real ADNI patient data.
#
# Usage:
#     from data.synthetic import generate_synthetic_dataset
#     paths = generate_synthetic_dataset(output_dir="data/synthetic")
# =============================================================================

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import nibabel as nib
import numpy as np
import pandas as pd

from config.config import (
    CLINICAL_FEATURES,
    DIAGNOSIS_LABELS,
    MRI_TARGET_SIZE,
    RANDOM_SEED,
    SYNTHETIC_DIR,
    VISIT_TO_MONTHS,
)

# -------------------------------------------------------------------------
# Diagnosis-specific parameter profiles
# -------------------------------------------------------------------------
# Each profile defines the statistical properties of synthetic data for a
# given diagnostic group.  Keys:
#   brain_intensity  – peak brightness of the central "brain" ellipsoid
#   hippo_scale      – relative size of the hippocampal bright spot (0-1)
#   ventricle_scale  – relative expansion of simulated ventricles
#   atrophy          – global atrophy multiplier (1 = none, <1 = shrinkage)
#   noise_std        – additive Gaussian noise level
#   mmse_range       – (low, high) for MMSE score
#   cdrsb_range      – (low, high) for CDR Sum-of-Boxes
#   hippo_vol_range  – (low, high) hippocampal volume in mm³
#   vent_vol_range   – (low, high) ventricular volume in mm³
#   brain_vol_range  – (low, high) whole-brain volume in mm³
# -------------------------------------------------------------------------
_DIAGNOSIS_PROFILES: Dict[str, dict] = {
    "CN": {
        "brain_intensity": 0.90,
        "hippo_scale": 1.0,
        "ventricle_scale": 0.3,
        "atrophy": 1.0,
        "noise_std": 0.05,
        "mmse_range": (27, 30),
        "cdrsb_range": (0.0, 0.5),
        "hippo_vol_range": (7000, 9000),
        "vent_vol_range": (20000, 40000),
        "brain_vol_range": (1050000, 1200000),
    },
    "MCI": {
        "brain_intensity": 0.75,
        "hippo_scale": 0.7,
        "ventricle_scale": 0.5,
        "atrophy": 0.90,
        "noise_std": 0.07,
        "mmse_range": (23, 27),
        "cdrsb_range": (0.5, 4.5),
        "hippo_vol_range": (5500, 7500),
        "vent_vol_range": (35000, 60000),
        "brain_vol_range": (950000, 1100000),
    },
    "AD": {
        "brain_intensity": 0.60,
        "hippo_scale": 0.45,
        "ventricle_scale": 0.8,
        "atrophy": 0.78,
        "noise_std": 0.10,
        "mmse_range": (15, 24),
        "cdrsb_range": (4.5, 18.0),
        "hippo_vol_range": (5000, 6500),
        "vent_vol_range": (50000, 80000),
        "brain_vol_range": (900000, 1000000),
    },
}

# Visit codes used for synthetic longitudinal data
_VISIT_CODES: List[str] = ["bl", "m06", "m12", "m24", "m36"]


# =============================================================================
# MRI Generation Helpers
# =============================================================================

def _make_ellipsoid_mask(
    shape: Tuple[int, int, int],
    centre: Tuple[float, float, float],
    radii: Tuple[float, float, float],
) -> np.ndarray:
    """Create a 3-D boolean ellipsoid mask.

    Parameters
    ----------
    shape : tuple of int
        Volume dimensions ``(H, W, D)``.
    centre : tuple of float
        Centre coordinates ``(ch, cw, cd)`` in voxel space.
    radii : tuple of float
        Semi-axis lengths ``(rh, rw, rd)`` in voxels.

    Returns
    -------
    np.ndarray
        Boolean array of *shape* where ``True`` marks voxels inside the
        ellipsoid.
    """
    grid = np.ogrid[
        0 : shape[0],
        0 : shape[1],
        0 : shape[2],
    ]
    dist = sum(
        ((g - c) / r) ** 2 for g, c, r in zip(grid, centre, radii)
    )
    return dist <= 1.0


def _smooth_gaussian_blob(
    shape: Tuple[int, int, int],
    centre: Tuple[float, float, float],
    sigma: Tuple[float, float, float],
    amplitude: float = 1.0,
) -> np.ndarray:
    """Return a 3-D Gaussian blob centred at *centre*.

    Parameters
    ----------
    shape : tuple of int
        Volume dimensions ``(H, W, D)``.
    centre : tuple of float
        Centre coordinates.
    sigma : tuple of float
        Standard deviations along each axis.
    amplitude : float
        Peak intensity of the blob.

    Returns
    -------
    np.ndarray
        Float32 volume with the Gaussian blob.
    """
    grid = np.ogrid[
        0 : shape[0],
        0 : shape[1],
        0 : shape[2],
    ]
    exponent = sum(
        ((g - c) ** 2) / (2.0 * s ** 2) for g, c, s in zip(grid, centre, sigma)
    )
    return (amplitude * np.exp(-exponent)).astype(np.float32)


def generate_synthetic_mri(
    diagnosis: str,
    patient_id: str,
    visit: str,
    output_dir: Path,
    rng: Optional[np.random.Generator] = None,
) -> Path:
    """Generate and save one synthetic MRI NIfTI file.

    The volume has shape :py:data:`config.config.MRI_TARGET_SIZE` and
    simulates a brain scan with diagnosis-dependent structural features:

    * **CN** — large hippocampal region, small ventricles, low noise.
    * **MCI** — moderate atrophy, medium ventricles.
    * **AD** — pronounced atrophy, enlarged ventricles, higher noise.

    Parameters
    ----------
    diagnosis : str
        One of ``"CN"``, ``"MCI"``, or ``"AD"``.
    patient_id : str
        Patient identifier (used in the filename).
    visit : str
        Visit code, e.g. ``"bl"``, ``"m06"`` (used in the filename).
    output_dir : Path
        Directory where the ``.nii.gz`` file will be saved.
    rng : np.random.Generator, optional
        NumPy random generator for reproducibility.  If ``None``, a
        default generator is created.

    Returns
    -------
    Path
        Absolute path to the saved NIfTI file.

    Raises
    ------
    ValueError
        If *diagnosis* is not in ``{"CN", "MCI", "AD"}``.
    """
    if diagnosis not in _DIAGNOSIS_PROFILES:
        raise ValueError(
            f"Unknown diagnosis '{diagnosis}'. "
            f"Expected one of {list(_DIAGNOSIS_PROFILES.keys())}."
        )

    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    profile = _DIAGNOSIS_PROFILES[diagnosis]
    H, W, D = MRI_TARGET_SIZE  # (96, 112, 96)
    volume = np.zeros((H, W, D), dtype=np.float32)

    # --- 1. Brain ellipsoid (overall parenchyma) ---
    brain_centre = (H / 2, W / 2, D / 2)
    atrophy = profile["atrophy"]
    brain_radii = (H * 0.42 * atrophy, W * 0.40 * atrophy, D * 0.42 * atrophy)
    brain_mask = _make_ellipsoid_mask((H, W, D), brain_centre, brain_radii)
    brain_blob = _smooth_gaussian_blob(
        (H, W, D),
        brain_centre,
        sigma=(H * 0.30, W * 0.28, D * 0.30),
        amplitude=profile["brain_intensity"],
    )
    volume += brain_blob * brain_mask

    # --- 2. Hippocampal regions (bilateral bright spots) ---
    hippo_scale = profile["hippo_scale"]
    for side_offset in (-0.18, 0.18):
        hippo_centre = (
            H * 0.52,
            W * 0.55,
            D * (0.5 + side_offset),
        )
        hippo_sigma = (
            5.0 * hippo_scale,
            4.0 * hippo_scale,
            6.0 * hippo_scale,
        )
        hippo_blob = _smooth_gaussian_blob(
            (H, W, D),
            hippo_centre,
            sigma=hippo_sigma,
            amplitude=0.35 * hippo_scale,
        )
        volume += hippo_blob * brain_mask

    # --- 3. Ventricles (dark regions near centre) ---
    vent_scale = profile["ventricle_scale"]
    for side_offset in (-0.07, 0.07):
        vent_centre = (H * 0.45, W * 0.45, D * (0.5 + side_offset))
        vent_radii = (
            H * 0.08 * vent_scale,
            W * 0.12 * vent_scale,
            D * 0.06 * vent_scale,
        )
        vent_mask = _make_ellipsoid_mask((H, W, D), vent_centre, vent_radii)
        volume[vent_mask] *= 0.15  # darken ventricular space

    # --- 4. Additive Gaussian noise ---
    noise = rng.normal(0.0, profile["noise_std"], size=(H, W, D)).astype(np.float32)
    volume += noise

    # --- 5. Clip to [0, 1] ---
    np.clip(volume, 0.0, 1.0, out=volume)

    # --- 6. Save as NIfTI ---
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use a 2 mm isotropic affine (matches MRI_VOXEL_SPACING from config)
    affine = np.diag([2.0, 2.0, 2.0, 1.0]).astype(np.float64)
    nifti_img = nib.Nifti1Image(volume, affine=affine)

    filename = f"{patient_id}_{visit}_{diagnosis}.nii.gz"
    filepath = output_dir / filename
    nib.save(nifti_img, str(filepath))

    return filepath.resolve()


# =============================================================================
# Clinical Data Generation
# =============================================================================

def generate_synthetic_clinical(
    num_per_class: int = 10,
    visits_range: Tuple[int, int] = (2, 5),
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a synthetic clinical DataFrame mimicking ADNI tabular data.

    Creates longitudinal records for ``num_per_class`` patients in each
    diagnostic group (CN, MCI, AD).  A subset of MCI patients convert to
    AD at later visits to provide progression labels.  Approximately 5 %
    of non-essential values are set to ``NaN`` to test imputation logic.

    Parameters
    ----------
    num_per_class : int
        Number of patients per diagnostic group (CN / MCI / AD).
    visits_range : tuple of int
        ``(min_visits, max_visits)`` per patient, sampled uniformly.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``PTID``, ``VISCODE``, ``EXAMDATE``,
        ``DX``, and all :py:data:`config.config.CLINICAL_FEATURES`.
    """
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    rows: List[dict] = []
    patient_counter = 0

    for dx_label in ("CN", "MCI", "AD"):
        profile = _DIAGNOSIS_PROFILES[dx_label]

        for _ in range(num_per_class):
            patient_counter += 1
            ptid = f"SYNTH_{patient_counter:04d}"

            # Random number of visits
            n_visits = py_rng.randint(visits_range[0], visits_range[1])
            selected_visits = _VISIT_CODES[:n_visits]

            # Stable patient-level features
            age_baseline: float = rng.uniform(55.0, 90.0)
            education: int = int(rng.integers(6, 21))  # 6-20
            apoe4: int = int(py_rng.choices([0, 1, 2], weights=[0.55, 0.35, 0.10])[0])

            # Decide if this MCI patient converts to AD
            is_converter = False
            convert_visit_idx = n_visits  # never converts by default
            if dx_label == "MCI":
                # ~30 % of MCI patients convert
                if rng.random() < 0.30:
                    is_converter = True
                    # Convert at a later visit (not baseline)
                    convert_visit_idx = py_rng.randint(
                        max(1, n_visits // 2), n_visits - 1
                    )

            for v_idx, viscode in enumerate(selected_visits):
                months = VISIT_TO_MONTHS.get(viscode, v_idx * 6)
                current_dx = dx_label

                # Handle MCI→AD conversion
                if is_converter and v_idx >= convert_visit_idx:
                    current_dx = "AD"

                cur_profile = _DIAGNOSIS_PROFILES[current_dx]

                # --- Generate clinical values ---
                age = round(age_baseline + months / 12.0, 1)
                mmse = int(rng.integers(
                    cur_profile["mmse_range"][0],
                    cur_profile["mmse_range"][1] + 1,
                ))
                cdrsb = round(
                    rng.uniform(
                        cur_profile["cdrsb_range"][0],
                        cur_profile["cdrsb_range"][1],
                    ),
                    1,
                )
                hippo = round(
                    rng.uniform(
                        cur_profile["hippo_vol_range"][0],
                        cur_profile["hippo_vol_range"][1],
                    ),
                    1,
                )
                ventricles = round(
                    rng.uniform(
                        cur_profile["vent_vol_range"][0],
                        cur_profile["vent_vol_range"][1],
                    ),
                    1,
                )
                whole_brain = round(
                    rng.uniform(
                        cur_profile["brain_vol_range"][0],
                        cur_profile["brain_vol_range"][1],
                    ),
                    1,
                )

                # Simulate slight longitudinal change (progressive decline)
                decay = 1.0 - 0.005 * v_idx if current_dx != "CN" else 1.0
                hippo *= decay
                whole_brain *= decay
                ventricles /= decay  # ventricles enlarge

                # Exam date (synthetic: baseline at 2020-01-15)
                exam_date = pd.Timestamp("2020-01-15") + pd.DateOffset(months=months)

                row = {
                    "PTID": ptid,
                    "VISCODE": viscode,
                    "EXAMDATE": exam_date.strftime("%Y-%m-%d"),
                    "DX": current_dx,
                    "AGE": age,
                    "PTEDUCAT": education,
                    "MMSE": mmse,
                    "APOE4": apoe4,
                    "CDRSB": cdrsb,
                    "Hippocampus": round(hippo, 1),
                    "Ventricles": round(ventricles, 1),
                    "WholeBrain": round(whole_brain, 1),
                }
                rows.append(row)

    df = pd.DataFrame(rows)

    # --- Inject ~5 % missing values in clinical features ---
    missable_cols = [c for c in CLINICAL_FEATURES if c not in ("APOE4",)]
    n_cells = len(df) * len(missable_cols)
    n_missing = max(1, int(0.05 * n_cells))
    missing_indices = py_rng.sample(range(n_cells), k=min(n_missing, n_cells))

    for flat_idx in missing_indices:
        row_idx = flat_idx // len(missable_cols)
        col_idx = flat_idx % len(missable_cols)
        col_name = missable_cols[col_idx]
        if row_idx < len(df):
            df.at[row_idx, col_name] = np.nan

    return df


# =============================================================================
# Main Generation Function
# =============================================================================

def generate_synthetic_dataset(
    output_dir: Union[str, Path] = SYNTHETIC_DIR,
    num_patients_per_class: int = 10,
    visits_per_patient: Tuple[int, int] = (2, 5),
    seed: int = RANDOM_SEED,
) -> dict:
    """Generate a complete synthetic dataset for end-to-end pipeline testing.

    This creates:

    1. **Synthetic MRI volumes** — one NIfTI (``.nii.gz``) file per
       patient-visit, stored in ``<output_dir>/mri/``.
    2. **Synthetic clinical CSV** — a single CSV at
       ``<output_dir>/clinical.csv`` with longitudinal tabular data.
    3. **Summary text** — a plain-text summary at
       ``<output_dir>/summary.txt``.

    Parameters
    ----------
    output_dir : str or Path
        Root directory for the synthetic dataset.
    num_patients_per_class : int
        Number of patients to generate in each diagnostic group
        (CN, MCI, AD).
    visits_per_patient : tuple of int
        ``(min_visits, max_visits)`` per patient.
    seed : int
        Master random seed for full reproducibility.

    Returns
    -------
    dict
        Dictionary with keys:

        * ``"mri_dir"`` — :class:`Path` to directory of NIfTI files.
        * ``"clinical_csv"`` — :class:`Path` to the clinical CSV.
        * ``"summary"`` — :class:`Path` to the text summary file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mri_dir = output_dir / "mri"
    mri_dir.mkdir(parents=True, exist_ok=True)

    # Seed everything
    np.random.seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Generate clinical data first (we need patient-visit combos)
    # ------------------------------------------------------------------
    print("[synthetic] Generating clinical data ...")
    clinical_df = generate_synthetic_clinical(
        num_per_class=num_patients_per_class,
        visits_range=visits_per_patient,
        seed=seed,
    )

    clinical_csv_path = output_dir / "clinical.csv"
    clinical_df.to_csv(str(clinical_csv_path), index=False)
    print(f"  → Saved clinical CSV: {clinical_csv_path}  ({len(clinical_df)} rows)")

    # ------------------------------------------------------------------
    # 2. Generate MRI volumes for every patient-visit row
    # ------------------------------------------------------------------
    print("[synthetic] Generating MRI volumes ...")
    mri_paths: List[Path] = []
    total_rows = len(clinical_df)
    for idx, row in clinical_df.iterrows():
        ptid: str = row["PTID"]
        viscode: str = row["VISCODE"]
        dx: str = row["DX"]
        # Use NaN-safe dx — if DX itself is NaN (shouldn't be), default CN
        if pd.isna(dx):
            dx = "CN"

        mri_path = generate_synthetic_mri(
            diagnosis=dx,
            patient_id=ptid,
            visit=viscode,
            output_dir=mri_dir,
            rng=rng,
        )
        mri_paths.append(mri_path)

        # Progress reporting every 10 volumes
        if (idx + 1) % 10 == 0 or (idx + 1) == total_rows:
            print(f"  → MRI {idx + 1}/{total_rows} generated")

    # ------------------------------------------------------------------
    # 3. Write summary
    # ------------------------------------------------------------------
    total_patients = clinical_df["PTID"].nunique()
    dx_counts = clinical_df.groupby("DX")["PTID"].nunique()
    mci_converters = 0
    for ptid, grp in clinical_df.groupby("PTID"):
        diagnoses = grp.sort_values("VISCODE")["DX"].tolist()
        if "MCI" in diagnoses and "AD" in diagnoses:
            mci_converters += 1

    missing_pct = clinical_df[CLINICAL_FEATURES].isna().sum().sum() / (
        len(clinical_df) * len(CLINICAL_FEATURES)
    ) * 100

    summary_lines = [
        "=" * 60,
        "SYNTHETIC DATASET SUMMARY",
        "=" * 60,
        f"Output directory : {output_dir.resolve()}",
        f"Random seed      : {seed}",
        f"Total patients   : {total_patients}",
        f"Total visits     : {len(clinical_df)}",
        f"MRI volumes      : {len(mri_paths)}",
        "",
        "Diagnosis distribution (unique patients):",
    ]
    for dx_name in ("CN", "MCI", "AD"):
        count = dx_counts.get(dx_name, 0)
        summary_lines.append(f"  {dx_name:>3s}: {count}")
    summary_lines += [
        "",
        f"MCI → AD converters: {mci_converters}",
        f"Missing values     : {missing_pct:.1f}%",
        "",
        "Files:",
        f"  Clinical CSV : {clinical_csv_path.resolve()}",
        f"  MRI directory: {mri_dir.resolve()}",
        "=" * 60,
    ]
    summary_text = "\n".join(summary_lines)

    summary_path = output_dir / "summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)

    return {
        "mri_dir": mri_dir.resolve(),
        "clinical_csv": clinical_csv_path.resolve(),
        "summary": summary_path.resolve(),
    }


# =============================================================================
# CLI entry point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate synthetic Alzheimer's data for pipeline testing."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(SYNTHETIC_DIR),
        help=f"Output directory (default: {SYNTHETIC_DIR})",
    )
    parser.add_argument(
        "--num-per-class",
        type=int,
        default=10,
        help="Patients per diagnosis class (default: 10)",
    )
    parser.add_argument(
        "--min-visits",
        type=int,
        default=2,
        help="Minimum visits per patient (default: 2)",
    )
    parser.add_argument(
        "--max-visits",
        type=int,
        default=5,
        help="Maximum visits per patient (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED})",
    )
    args = parser.parse_args()

    generate_synthetic_dataset(
        output_dir=args.output_dir,
        num_patients_per_class=args.num_per_class,
        visits_per_patient=(args.min_visits, args.max_visits),
        seed=args.seed,
    )

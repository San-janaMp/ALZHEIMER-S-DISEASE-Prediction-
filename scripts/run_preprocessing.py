# =============================================================================
# run_preprocessing.py — Preprocess Real ADNI Data Locally
# =============================================================================
# THIS SCRIPT IS DESIGNED TO RUN LOCALLY ON YOUR COMPUTER.
# It processes real ADNI data that you obtained through IDA LONI.
#
# PRIVACY: All processing happens locally. No data is sent externally.
#
# BEFORE RUNNING:
# 1. Place your ADNI NIfTI MRI files in:  data/raw/mri/
# 2. Place your ADNI clinical CSV in:     data/raw/clinical/
# 3. Update the paths below if your files are in different locations.
#
# Usage: python scripts/run_preprocessing.py
# =============================================================================

import logging
import sys
from pathlib import Path

import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    PROCESSED_DIR,
    RAW_CLINICAL_DIR,
    RAW_MRI_DIR,
    print_config,
)
from data.clinical_preprocessing import preprocess_clinical, normalize_features
from data.mri_preprocessing import preprocess_mri

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Preprocess real ADNI data for training."""

    print_config()
    print()
    print("=" * 60)
    print("ADNI DATA PREPROCESSING — LOCAL EXECUTION ONLY")
    print("=" * 60)
    print()

    # =========================================================================
    # CONFIGURATION — UPDATE THESE PATHS TO MATCH YOUR ADNI DATA
    # =========================================================================

    # Path to your ADNI clinical CSV file
    # Common ADNI files: ADNIMERGE.csv, ADNIMERGE_01Dec2024.csv, etc.
    CLINICAL_CSV = RAW_CLINICAL_DIR / "ADNIMERGE.csv"

    # Path to your ADNI NIfTI MRI directory
    # MRI files should be organized as: {PTID}/{visit}/{scan}.nii.gz
    # or flat: {PTID}_{visit}.nii.gz
    MRI_INPUT_DIR = RAW_MRI_DIR

    # Output directories
    MRI_OUTPUT_DIR = PROCESSED_DIR / "mri"
    CLINICAL_OUTPUT = PROCESSED_DIR / "clinical_processed.csv"

    # =========================================================================

    MRI_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ----- Step 1: Process Clinical Data -----
    logger.info("=" * 60)
    logger.info("STEP 1: Processing clinical data")
    logger.info("=" * 60)

    if not CLINICAL_CSV.exists():
        logger.error(
            "Clinical CSV not found at: %s\n"
            "Please place your ADNIMERGE.csv file in: %s\n"
            "Or update the CLINICAL_CSV path in this script.",
            CLINICAL_CSV,
            RAW_CLINICAL_DIR,
        )
        sys.exit(1)

    clinical_df = preprocess_clinical(str(CLINICAL_CSV))

    # Save processed clinical data
    clinical_df.to_csv(CLINICAL_OUTPUT, index=False)
    logger.info("Processed clinical data saved to: %s", CLINICAL_OUTPUT)
    logger.info("  Rows: %d, Patients: %d", len(clinical_df), clinical_df["PTID"].nunique())

    # ----- Step 2: Process MRI Volumes -----
    logger.info("=" * 60)
    logger.info("STEP 2: Processing MRI volumes")
    logger.info("=" * 60)

    if not MRI_INPUT_DIR.exists():
        logger.error(
            "MRI directory not found at: %s\n"
            "Please place your NIfTI files in: %s",
            MRI_INPUT_DIR,
            RAW_MRI_DIR,
        )
        sys.exit(1)

    # Find all NIfTI files (recursive search)
    nifti_files = (
        list(MRI_INPUT_DIR.rglob("*.nii.gz"))
        + list(MRI_INPUT_DIR.rglob("*.nii"))
    )
    logger.info("Found %d NIfTI files to process.", len(nifti_files))

    if len(nifti_files) == 0:
        logger.warning("No NIfTI files found. Skipping MRI preprocessing.")
    else:
        processed = 0
        failed = 0

        for i, nifti_path in enumerate(nifti_files):
            # Determine output filename: PTID_VISCODE.pt
            # You may need to adjust this logic based on your file naming convention.
            #
            # Common ADNI naming patterns:
            #   Pattern 1: ADNI_002_S_0413_MR_...nii.gz → extract PTID from path
            #   Pattern 2: Flat: 002_S_0413_bl.nii.gz
            #   Pattern 3: Nested: 002_S_0413/bl/scan.nii.gz
            #
            # Adjust the logic below to match YOUR file organization:

            stem = nifti_path.stem.replace(".nii", "")  # Remove .nii from .nii.gz

            # Try to extract PTID and VISCODE from the filename or path
            # Default: use the filename stem as-is
            output_name = f"{stem}.pt"

            output_path = MRI_OUTPUT_DIR / output_name

            # Skip if already processed
            if output_path.exists():
                processed += 1
                continue

            try:
                tensor = preprocess_mri(str(nifti_path))
                torch.save(tensor.cpu(), output_path)
                processed += 1

                if (processed) % 10 == 0:
                    logger.info(
                        "  Progress: %d/%d processed, %d failed",
                        processed, len(nifti_files), failed,
                    )
            except Exception as e:
                failed += 1
                logger.error("  Failed: %s — %s", nifti_path.name, e)

        logger.info("MRI preprocessing complete: %d processed, %d failed", processed, failed)

    # ----- Summary -----
    logger.info("=" * 60)
    logger.info("PREPROCESSING COMPLETE")
    logger.info("=" * 60)
    logger.info("  Clinical CSV:  %s", CLINICAL_OUTPUT)
    logger.info("  MRI tensors:   %s", MRI_OUTPUT_DIR)
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Verify the processed data looks correct")
    logger.info("  2. Run training: python scripts/run_training.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

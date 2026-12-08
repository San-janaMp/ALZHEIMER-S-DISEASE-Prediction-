# =============================================================================
# generate_synthetic.py — Generate Synthetic Dataset for Testing
# =============================================================================
# Run this script to create synthetic MRI and clinical data for pipeline
# testing without needing real ADNI data.
#
# Usage: python scripts/generate_synthetic.py
# =============================================================================

import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import SYNTHETIC_DIR, print_config
from data.synthetic import generate_synthetic_dataset
from data.mri_preprocessing import preprocess_mri

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Generate synthetic data and preprocess MRI volumes."""
    print_config()
    print()

    # Step 1: Generate synthetic dataset
    logger.info("=" * 60)
    logger.info("STEP 1: Generating synthetic dataset...")
    logger.info("=" * 60)

    result = generate_synthetic_dataset(
        output_dir=SYNTHETIC_DIR,
        num_patients_per_class=10,
        visits_per_patient=(2, 5),
        seed=42,
    )

    logger.info("Synthetic MRI dir:     %s", result["mri_dir"])
    logger.info("Synthetic clinical CSV: %s", result["clinical_csv"])

    # Step 2: Preprocess synthetic MRIs into .pt tensors
    logger.info("=" * 60)
    logger.info("STEP 2: Preprocessing synthetic MRI volumes...")
    logger.info("=" * 60)

    mri_dir = Path(result["mri_dir"])
    processed_dir = SYNTHETIC_DIR / "mri_processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    nifti_files = list(mri_dir.glob("*.nii.gz")) + list(mri_dir.glob("*.nii"))
    logger.info("Found %d NIfTI files to preprocess.", len(nifti_files))

    for i, nifti_path in enumerate(nifti_files):
        # Convert NIfTI name to the convention expected by AlzheimerDataset:
        # Input:  SYNTH_0001_bl_CN.nii.gz  (PTID_VISCODE_DX.nii.gz)
        # Output: SYNTH_0001_bl.pt         (PTID_VISCODE.pt)
        stem = nifti_path.name.replace(".nii.gz", "").replace(".nii", "")
        parts = stem.rsplit("_", 1)  # Split off the last segment (diagnosis)
        # Only strip the suffix if it looks like a diagnosis label
        if len(parts) == 2 and parts[1] in ("CN", "MCI", "AD"):
            output_name = parts[0] + ".pt"
        else:
            output_name = stem + ".pt"
        output_path = processed_dir / output_name

        try:
            tensor = preprocess_mri(str(nifti_path))
            torch.save(tensor.cpu(), output_path)
            if (i + 1) % 10 == 0 or (i + 1) == len(nifti_files):
                logger.info("  Preprocessed %d/%d MRIs", i + 1, len(nifti_files))
        except Exception as e:
            logger.error("  Failed to preprocess %s: %s", nifti_path.name, e)

    logger.info("=" * 60)
    logger.info("DONE: Synthetic data ready at %s", SYNTHETIC_DIR)
    logger.info("  MRI tensors: %s", processed_dir)
    logger.info("  Clinical CSV: %s", result["clinical_csv"])
    logger.info("=" * 60)


if __name__ == "__main__":
    import torch
    main()

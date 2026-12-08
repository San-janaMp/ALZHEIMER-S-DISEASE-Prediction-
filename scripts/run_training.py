# =============================================================================
# run_training.py — Train the Alzheimer's Disease Prediction Model
# =============================================================================
# Loads preprocessed data, creates DataLoaders, initialises the model,
# and runs the full training loop.
#
# Usage: python scripts/run_training.py [--synthetic]
# =============================================================================

import argparse
import gc
import logging
import sys
from pathlib import Path

import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CHECKPOINT_DIR,
    DEVICE,
    PROCESSED_DIR,
    SYNTHETIC_DIR,
    print_config,
)
from data.clinical_preprocessing import preprocess_clinical, normalize_features
from data.data_loader import create_data_loaders
from models.full_model import AlzheimerModel
from training.losses import CombinedLoss
from training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train AD prediction model")
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use synthetic data for testing (default: use real ADNI data)",
    )
    parser.add_argument(
        "--clinical-csv", type=str, default=None,
        help="Path to clinical CSV (overrides default)",
    )
    parser.add_argument(
        "--mri-dir", type=str, default=None,
        help="Path to preprocessed MRI .pt directory (overrides default)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs",
    )
    args = parser.parse_args()

    print_config()
    print(f"\nDevice: {DEVICE}")

    # Determine data paths
    if args.synthetic:
        clinical_csv = SYNTHETIC_DIR / "clinical.csv"
        mri_dir = SYNTHETIC_DIR / "mri_processed"
        logger.info("Using SYNTHETIC data for training.")
    else:
        clinical_csv = args.clinical_csv or (PROCESSED_DIR / "clinical_processed.csv")
        mri_dir = args.mri_dir or (PROCESSED_DIR / "mri")
        logger.info("Using REAL ADNI data (processed locally).")

    clinical_csv = Path(clinical_csv)
    mri_dir = Path(mri_dir)

    if not clinical_csv.exists():
        logger.error("Clinical CSV not found: %s", clinical_csv)
        logger.error("Run 'python scripts/generate_synthetic.py' first (for synthetic).")
        sys.exit(1)

    if not mri_dir.exists():
        logger.error("MRI directory not found: %s", mri_dir)
        sys.exit(1)

    # Step 1: Load and preprocess clinical data
    logger.info("Loading clinical data from %s", clinical_csv)
    clinical_df = preprocess_clinical(str(clinical_csv))
    logger.info("Clinical data: %d rows, %d patients",
                len(clinical_df), clinical_df["PTID"].nunique())

    # Step 2: Create DataLoaders (with subject-level splits)
    logger.info("Creating DataLoaders with subject-level splits...")
    train_loader, val_loader, test_loader = create_data_loaders(
        clinical_df=clinical_df,
        mri_dir=mri_dir,
    )
    logger.info("  Train: %d batches", len(train_loader))
    logger.info("  Val:   %d batches", len(val_loader))
    logger.info("  Test:  %d batches", len(test_loader))

    # Step 3: Initialise model
    logger.info("Initialising AlzheimerModel...")
    model = AlzheimerModel()
    params = model.count_parameters()
    logger.info("  Total parameters: %s (%.2f MB)",
                f"{params['total']:,}", params['total'] * 4 / 1024 / 1024)

    # Step 4: Set up loss function
    # Compute class weights from training data for imbalanced classes
    criterion = CombinedLoss()

    # Step 5: Train
    logger.info("Starting training...")
    num_epochs = args.epochs if args.epochs else None
    trainer_kwargs = {}
    if num_epochs is not None:
        trainer_kwargs["num_epochs"] = num_epochs

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        **trainer_kwargs,
    )

    history = trainer.train()

    # Step 6: Load best model and evaluate on test set
    logger.info("Loading best model for final evaluation...")
    trainer.load_best_model()

    from evaluation.evaluator import Evaluator
    evaluator = Evaluator(model=model, test_loader=test_loader)
    results = evaluator.evaluate()
    evaluator.print_summary(results)
    evaluator.plot_confusion_matrix(results)
    evaluator.plot_roc_curves(results)
    evaluator.plot_training_curves(history)

    logger.info("Training and evaluation complete!")
    logger.info("Best model saved at: %s", CHECKPOINT_DIR / "best_model.pth")
    logger.info("Results saved at: results/")

    gc.collect()


if __name__ == "__main__":
    main()

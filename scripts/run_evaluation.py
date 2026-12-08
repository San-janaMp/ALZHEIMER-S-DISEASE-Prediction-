# =============================================================================
# run_evaluation.py — Evaluate Model and Generate Explainability Outputs
# =============================================================================
# Loads the best trained model, evaluates on the test set, generates
# Grad-CAM and SHAP visualisations.
#
# Usage: python scripts/run_evaluation.py [--synthetic]
# =============================================================================

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CHECKPOINT_DIR,
    CLINICAL_FEATURES,
    DEVICE,
    PROCESSED_DIR,
    RESULTS_DIR,
    SYNTHETIC_DIR,
    print_config,
)
from data.clinical_preprocessing import preprocess_clinical
from data.data_loader import create_data_loaders
from evaluation.evaluator import Evaluator
from models.full_model import AlzheimerModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate AD prediction model")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM")
    parser.add_argument("--shap", action="store_true", help="Generate SHAP analysis")
    parser.add_argument("--all-xai", action="store_true", help="Generate all XAI outputs")
    args = parser.parse_args()

    print_config()

    # Determine data paths
    if args.synthetic:
        clinical_csv = SYNTHETIC_DIR / "clinical.csv"
        mri_dir = SYNTHETIC_DIR / "mri_processed"
    else:
        clinical_csv = PROCESSED_DIR / "clinical_processed.csv"
        mri_dir = PROCESSED_DIR / "mri"

    # Load model
    model_path = CHECKPOINT_DIR / "best_model.pth"
    if not model_path.exists():
        logger.error("No trained model found at %s. Run training first.", model_path)
        sys.exit(1)

    model = AlzheimerModel()
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    logger.info("Loaded model from epoch %d", checkpoint.get("epoch", -1))

    # Load data
    clinical_df = preprocess_clinical(str(clinical_csv))
    _, _, test_loader = create_data_loaders(clinical_df, mri_dir)

    # Evaluate
    evaluator = Evaluator(model=model, test_loader=test_loader)
    results = evaluator.evaluate()
    evaluator.print_summary(results)
    evaluator.plot_confusion_matrix(results)
    evaluator.plot_roc_curves(results)

    # Load training history for curves
    import json
    history_file = Path("logs/training_history.json")
    if history_file.exists():
        with open(history_file) as f:
            history = json.load(f)
        evaluator.plot_training_curves(history)

    # ----- Grad-CAM -----
    if args.gradcam or args.all_xai:
        logger.info("Generating Grad-CAM visualisations...")
        try:
            from explainability.gradcam import GradCAM3D

            # Target the last conv block of the MRI encoder
            target_layer = model.mri_encoder.conv_blocks[-1]
            gradcam = GradCAM3D(model, target_layer)

            # Get a test batch
            batch = next(iter(test_loader))
            mri = batch["mri"][:1].to(DEVICE)
            clinical = batch["clinical"][:1].to(DEVICE)
            mask = batch["mask"][:1].to(DEVICE)
            patient_id = batch["patient_id"][0]

            # Generate for each class
            for class_idx in range(3):
                heatmap = gradcam.compute(mri, clinical, mask, target_class=class_idx)
                # Get MRI volume for overlay
                mri_vol = mri[0, 0, 0].cpu().numpy()
                gradcam.visualise_slices(
                    mri_vol, heatmap, class_idx,
                    save_dir=RESULTS_DIR, patient_id=patient_id,
                )

            gradcam.remove_hooks()
            logger.info("Grad-CAM complete.")
        except Exception as e:
            logger.error("Grad-CAM failed: %s", e)

    # ----- SHAP -----
    if args.shap or args.all_xai:
        logger.info("Generating SHAP analysis...")
        try:
            from explainability.shap_analysis import ClinicalSHAPAnalyzer

            # Collect clinical features from test set
            test_clinical = []
            for batch in test_loader:
                clin = batch["clinical"]
                mask = batch["mask"]
                for b in range(clin.shape[0]):
                    for t in range(clin.shape[1]):
                        if mask[b, t]:
                            test_clinical.append(clin[b, t].numpy())

            if len(test_clinical) > 0:
                test_data = np.array(test_clinical)
                analyzer = ClinicalSHAPAnalyzer(
                    model=model,
                    background_data=test_data,
                    feature_names=CLINICAL_FEATURES,
                )
                shap_values = analyzer.compute_shap_values(test_data, max_samples=10)
                if shap_values is not None:
                    analyzer.plot_summary(shap_values, test_data, save_dir=RESULTS_DIR)
                    analyzer.plot_force(shap_values, test_data, sample_idx=0, save_dir=RESULTS_DIR)
                logger.info("SHAP analysis complete.")
            else:
                logger.warning("No valid clinical data for SHAP analysis.")
        except Exception as e:
            logger.error("SHAP analysis failed: %s", e)

    logger.info("Evaluation complete. Results in: %s", RESULTS_DIR)


if __name__ == "__main__":
    main()

# =============================================================================
# trainer.py — Training Loop with Validation and Early Stopping
# =============================================================================
# Handles the complete training pipeline including gradient accumulation,
# learning rate scheduling, checkpointing, and loss curve tracking.
# Optimised for CPU-only training with limited RAM.
# =============================================================================

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.config import (
    CHECKPOINT_DIR,
    DEVICE,
    EARLY_STOPPING_PATIENCE,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LOG_DIR,
    NUM_EPOCHS,
    WEIGHT_DECAY,
)
from training.losses import CombinedLoss
from training.metrics import compute_diagnosis_metrics, compute_progression_metrics

logger = logging.getLogger(__name__)


class Trainer:
    """Training manager for the Alzheimer's Disease prediction model.

    Handles training, validation, checkpointing, early stopping, and
    metric tracking. Optimised for CPU-only training.

    Parameters
    ----------
    model : nn.Module
        The AlzheimerModel to train.
    train_loader : DataLoader
        Training DataLoader.
    val_loader : DataLoader
        Validation DataLoader.
    criterion : CombinedLoss
        Combined loss function.
    learning_rate : float
        Initial learning rate.
    weight_decay : float
        L2 regularisation strength.
    num_epochs : int
        Maximum number of training epochs.
    grad_accumulation_steps : int
        Number of batches to accumulate gradients over.
    patience : int
        Early stopping patience (epochs without val loss improvement).
    checkpoint_dir : str | Path
        Directory to save model checkpoints.
    log_dir : str | Path
        Directory to save training logs.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: CombinedLoss | None = None,
        learning_rate: float = LEARNING_RATE,
        weight_decay: float = WEIGHT_DECAY,
        num_epochs: int = NUM_EPOCHS,
        grad_accumulation_steps: int = GRADIENT_ACCUMULATION_STEPS,
        patience: int = EARLY_STOPPING_PATIENCE,
        checkpoint_dir: str | Path = CHECKPOINT_DIR,
        log_dir: str | Path = LOG_DIR,
    ) -> None:
        self.model = model.to(DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion or CombinedLoss()
        self.num_epochs = num_epochs
        self.grad_accumulation_steps = grad_accumulation_steps
        self.patience = patience
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Optimiser and scheduler
        self.optimizer = AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=num_epochs, eta_min=1e-6
        )

        # Tracking
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "train_dx_loss": [],
            "train_prog_loss": [],
            "val_loss": [],
            "val_dx_loss": [],
            "val_prog_loss": [],
            "val_accuracy": [],
            "val_f1": [],
            "learning_rate": [],
        }
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.epochs_without_improvement = 0

        logger.info(
            "Trainer initialised: %d epochs, lr=%.1e, grad_accum=%d, patience=%d",
            num_epochs, learning_rate, grad_accumulation_steps, patience,
        )

    def _train_epoch(self) -> dict[str, float]:
        """Run one training epoch.

        Returns
        -------
        dict[str, float]
            Average losses for the epoch.
        """
        self.model.train()
        total_loss = 0.0
        total_dx_loss = 0.0
        total_prog_loss = 0.0
        num_batches = 0

        self.optimizer.zero_grad()

        progress = tqdm(
            self.train_loader,
            desc="Training",
            leave=False,
            ncols=100,
        )

        for batch_idx, batch in enumerate(progress):
            # Move to device
            mri = batch["mri"].to(DEVICE)
            clinical = batch["clinical"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            diagnosis = batch["diagnosis"].to(DEVICE)
            progression = batch["progression"].to(DEVICE)

            # Forward pass
            outputs = self.model(mri, clinical, mask)

            # Compute loss
            targets = {
                "diagnosis": diagnosis,
                "progression": progression,
                "mask": mask,
            }
            losses = self.criterion(outputs, targets)

            # Scale loss by accumulation steps
            scaled_loss = losses["total"] / self.grad_accumulation_steps
            scaled_loss.backward()

            # Gradient step after accumulation
            if (batch_idx + 1) % self.grad_accumulation_steps == 0 or \
               (batch_idx + 1) == len(self.train_loader):
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()

            total_loss += losses["total"].item()
            total_dx_loss += losses["diagnosis"].item()
            total_prog_loss += losses["progression"].item()
            num_batches += 1

            progress.set_postfix(
                loss=f"{losses['total'].item():.4f}",
                dx=f"{losses['diagnosis'].item():.4f}",
            )

            # Free memory
            del mri, clinical, mask, outputs, losses, scaled_loss
            gc.collect()

        avg_loss = total_loss / max(num_batches, 1)
        avg_dx = total_dx_loss / max(num_batches, 1)
        avg_prog = total_prog_loss / max(num_batches, 1)

        return {"total": avg_loss, "diagnosis": avg_dx, "progression": avg_prog}

    @torch.no_grad()
    def _validate_epoch(self) -> dict[str, Any]:
        """Run one validation epoch.

        Returns
        -------
        dict
            Average losses and computed metrics.
        """
        self.model.eval()
        total_loss = 0.0
        total_dx_loss = 0.0
        total_prog_loss = 0.0
        num_batches = 0

        all_dx_logits = []
        all_dx_targets = []
        all_masks = []
        all_prog_logits = []
        all_prog_targets = []

        for batch in tqdm(self.val_loader, desc="Validating", leave=False, ncols=100):
            mri = batch["mri"].to(DEVICE)
            clinical = batch["clinical"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            diagnosis = batch["diagnosis"].to(DEVICE)
            progression = batch["progression"].to(DEVICE)

            outputs = self.model(mri, clinical, mask)

            targets = {
                "diagnosis": diagnosis,
                "progression": progression,
                "mask": mask,
            }
            losses = self.criterion(outputs, targets)

            total_loss += losses["total"].item()
            total_dx_loss += losses["diagnosis"].item()
            total_prog_loss += losses["progression"].item()
            num_batches += 1

            # Collect for metrics
            all_dx_logits.append(outputs["diagnosis_logits"].cpu())
            all_dx_targets.append(diagnosis.cpu())
            all_masks.append(mask.cpu())
            all_prog_logits.append(outputs["progression_logits"].cpu())
            all_prog_targets.append(progression.cpu())

            del mri, clinical, mask, outputs
            gc.collect()

        avg_loss = total_loss / max(num_batches, 1)
        avg_dx = total_dx_loss / max(num_batches, 1)
        avg_prog = total_prog_loss / max(num_batches, 1)

        # Compute metrics
        dx_metrics = compute_diagnosis_metrics(
            torch.cat(all_dx_logits),
            torch.cat(all_dx_targets),
            torch.cat(all_masks),
        )
        prog_metrics = compute_progression_metrics(
            torch.cat(all_prog_logits),
            torch.cat(all_prog_targets),
        )

        return {
            "total": avg_loss,
            "diagnosis": avg_dx,
            "progression": avg_prog,
            "dx_metrics": dx_metrics,
            "prog_metrics": prog_metrics,
        }

    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save model checkpoint.

        Parameters
        ----------
        epoch : int
            Current epoch number.
        is_best : bool
            Whether this is the best model so far.
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "history": self.history,
        }

        # Save latest
        torch.save(checkpoint, self.checkpoint_dir / "latest_checkpoint.pth")

        # Save best
        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / "best_model.pth")
            logger.info("Saved best model at epoch %d", epoch)

    def _save_history(self) -> None:
        """Save training history to JSON."""
        # Convert numpy arrays to lists for JSON serialization
        serializable = {}
        for k, v in self.history.items():
            serializable[k] = [float(x) if isinstance(x, (int, float)) else x for x in v]

        with open(self.log_dir / "training_history.json", "w") as f:
            json.dump(serializable, f, indent=2)

    def train(self) -> dict[str, list[float]]:
        """Run the full training loop.

        Returns
        -------
        dict[str, list[float]]
            Training history with loss and metric curves.
        """
        logger.info("Starting training for %d epochs on %s", self.num_epochs, DEVICE)
        start_time = time.time()

        for epoch in range(1, self.num_epochs + 1):
            epoch_start = time.time()

            # Train
            train_losses = self._train_epoch()

            # Validate
            val_results = self._validate_epoch()

            # Update scheduler
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]

            # Record history
            self.history["train_loss"].append(train_losses["total"])
            self.history["train_dx_loss"].append(train_losses["diagnosis"])
            self.history["train_prog_loss"].append(train_losses["progression"])
            self.history["val_loss"].append(val_results["total"])
            self.history["val_dx_loss"].append(val_results["diagnosis"])
            self.history["val_prog_loss"].append(val_results["progression"])
            self.history["val_accuracy"].append(
                val_results["dx_metrics"].get("accuracy", 0.0)
            )
            self.history["val_f1"].append(
                val_results["dx_metrics"].get("f1_macro", 0.0)
            )
            self.history["learning_rate"].append(current_lr)

            # Check for improvement
            is_best = val_results["total"] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_results["total"]
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1

            # Save checkpoint
            self._save_checkpoint(epoch, is_best=is_best)
            self._save_history()

            # Logging
            epoch_time = time.time() - epoch_start
            logger.info(
                "Epoch %d/%d [%.0fs] | "
                "Train Loss: %.4f (dx=%.4f, prog=%.4f) | "
                "Val Loss: %.4f (dx=%.4f, prog=%.4f) | "
                "Val Acc: %.4f | Val F1: %.4f | LR: %.2e%s",
                epoch, self.num_epochs, epoch_time,
                train_losses["total"], train_losses["diagnosis"],
                train_losses["progression"],
                val_results["total"], val_results["diagnosis"],
                val_results["progression"],
                val_results["dx_metrics"].get("accuracy", 0.0),
                val_results["dx_metrics"].get("f1_macro", 0.0),
                current_lr,
                " ★ BEST" if is_best else "",
            )

            # Early stopping
            if self.epochs_without_improvement >= self.patience:
                logger.info(
                    "Early stopping at epoch %d. Best epoch: %d (val_loss=%.4f)",
                    epoch, self.best_epoch, self.best_val_loss,
                )
                break

            gc.collect()

        total_time = time.time() - start_time
        logger.info(
            "Training complete in %.1f minutes. Best epoch: %d, Best val loss: %.4f",
            total_time / 60, self.best_epoch, self.best_val_loss,
        )

        return self.history

    def load_best_model(self) -> None:
        """Load the best model checkpoint."""
        best_path = self.checkpoint_dir / "best_model.pth"
        if best_path.exists():
            checkpoint = torch.load(best_path, map_location=DEVICE, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(
                "Loaded best model from epoch %d (val_loss=%.4f)",
                checkpoint["epoch"], checkpoint["best_val_loss"],
            )
        else:
            logger.warning("No best model checkpoint found at %s", best_path)

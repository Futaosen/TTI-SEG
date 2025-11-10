"""
Training callbacks for TTI-Seg.

Includes:
- Curriculum learning strategy
- Sample visualization logging
- Model checkpointing utilities
"""

from typing import Dict, Optional, List, Any
import logging

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


class CurriculumCallback(Callback):
    """
    Callback for curriculum learning strategy.

    Implements progressive task introduction:
    1. Stage 1: Segmentation only (PASTIS pre-training)
    2. Stage 2: Add synthetic hazards (Track-L fine-tuning)
    3. Stage 3: Full multi-task with weak labels

    The callback adjusts task weights based on the current epoch.

    Example:
        >>> callback = CurriculumCallback(
        ...     stage1_epochs=30,  # Seg only for 30 epochs
        ...     stage2_epochs=30,  # Add hazard for next 30 epochs
        ... )
        >>> trainer = pl.Trainer(callbacks=[callback])
    """

    def __init__(
        self,
        stage1_epochs: int = 30,
        stage2_epochs: int = 30,
        stage1_weights: Optional[Dict[str, float]] = None,
        stage2_weights: Optional[Dict[str, float]] = None,
        stage3_weights: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize curriculum callback.

        Args:
            stage1_epochs: Number of epochs for stage 1 (segmentation only)
            stage2_epochs: Number of epochs for stage 2 (add hazard prediction)
            stage1_weights: Task weights for stage 1 (default: seg=1.0, others=0.0)
            stage2_weights: Task weights for stage 2 (default: seg=1.0, hazard=0.5)
            stage3_weights: Task weights for stage 3 (default: full multi-task)
        """
        super().__init__()

        self.stage1_epochs = stage1_epochs
        self.stage2_epochs = stage2_epochs

        # Default task weights for each stage
        self.stage1_weights = stage1_weights or {
            "seg": 1.0,
            "hazard": 0.0,
            "aux": 0.0,
            "propagation": 0.0,
        }

        self.stage2_weights = stage2_weights or {
            "seg": 1.0,
            "hazard": 0.5,
            "aux": 0.4,
            "propagation": 0.0,
        }

        self.stage3_weights = stage3_weights or {
            "seg": 1.0,
            "hazard": 0.5,
            "aux": 0.4,
            "propagation": 0.3,
        }

        logger.info(
            f"Initialized CurriculumCallback: "
            f"stage1={stage1_epochs}ep, stage2={stage2_epochs}ep"
        )

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Update task weights at the start of each epoch."""
        current_epoch = trainer.current_epoch

        # Determine current stage
        if current_epoch < self.stage1_epochs:
            stage = 1
            weights = self.stage1_weights
        elif current_epoch < self.stage1_epochs + self.stage2_epochs:
            stage = 2
            weights = self.stage2_weights
        else:
            stage = 3
            weights = self.stage3_weights

        # Update module's task weights
        pl_module.task_weights = weights

        # Log curriculum stage
        if hasattr(trainer, "logger") and trainer.logger is not None:
            trainer.logger.log_metrics(
                {"curriculum_stage": stage},
                step=trainer.global_step,
            )

        # Log message when transitioning stages
        if current_epoch == 0:
            logger.info(f"Curriculum Stage 1: Segmentation pre-training")
        elif current_epoch == self.stage1_epochs:
            logger.info(f"Curriculum Stage 2: Adding hazard prediction")
        elif current_epoch == self.stage1_epochs + self.stage2_epochs:
            logger.info(f"Curriculum Stage 3: Full multi-task learning")


class VisualizationCallback(Callback):
    """
    Callback for logging sample predictions during training.

    Logs segmentation masks, hazard predictions, and other visualizations
    to the experiment logger (e.g., Weights & Biases, TensorBoard).

    Example:
        >>> callback = VisualizationCallback(
        ...     log_every_n_epochs=5,
        ...     num_samples=4,
        ... )
        >>> trainer = pl.Trainer(callbacks=[callback])
    """

    def __init__(
        self,
        log_every_n_epochs: int = 5,
        num_samples: int = 4,
        log_train: bool = False,
        log_val: bool = True,
    ):
        """
        Initialize visualization callback.

        Args:
            log_every_n_epochs: Log visualizations every N epochs
            num_samples: Number of samples to visualize per batch
            log_train: Log training samples
            log_val: Log validation samples
        """
        super().__init__()

        self.log_every_n_epochs = log_every_n_epochs
        self.num_samples = num_samples
        self.log_train = log_train
        self.log_val = log_val

        # Store samples for visualization
        self.train_batch = None
        self.val_batch = None

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
    ):
        """Store first training batch for visualization."""
        if self.log_train and self.train_batch is None:
            self.train_batch = batch

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        """Store first validation batch for visualization."""
        if self.log_val and self.val_batch is None:
            self.val_batch = batch

    def on_validation_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ):
        """Log visualizations at the end of validation epoch."""
        current_epoch = trainer.current_epoch

        # Only log every N epochs
        if current_epoch % self.log_every_n_epochs != 0:
            return

        # Log validation samples
        if self.log_val and self.val_batch is not None:
            self._log_samples(
                trainer,
                pl_module,
                self.val_batch,
                prefix="val",
            )

        # Log training samples
        if self.log_train and self.train_batch is not None:
            self._log_samples(
                trainer,
                pl_module,
                self.train_batch,
                prefix="train",
            )

        # Reset stored batches
        self.train_batch = None
        self.val_batch = None

    def _log_samples(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Dict[str, torch.Tensor],
        prefix: str = "val",
    ):
        """
        Create and log sample visualizations.

        Args:
            trainer: PyTorch Lightning trainer
            pl_module: Lightning module
            batch: Batch dictionary
            prefix: Logging prefix ("train" or "val")
        """
        # Set model to eval mode
        pl_module.eval()

        with torch.no_grad():
            # Forward pass
            outputs = pl_module(batch["image"], temporal_mask=batch.get("temporal_mask"))

            # Get predictions
            seg_preds = torch.argmax(outputs["segmentation"], dim=1)

            # Move to CPU for visualization
            images = batch["image"][:self.num_samples].cpu()
            masks_true = batch["mask"][:self.num_samples].cpu()
            masks_pred = seg_preds[:self.num_samples].cpu()

            # Create figure
            fig = self._create_segmentation_figure(
                images,
                masks_true,
                masks_pred,
            )

            # Log to experiment logger
            if trainer.logger is not None:
                trainer.logger.log_image(
                    key=f"{prefix}/predictions",
                    images=[fig],
                    step=trainer.global_step,
                )

            plt.close(fig)

        # Return to train mode
        pl_module.train()

    def _create_segmentation_figure(
        self,
        images: torch.Tensor,
        masks_true: torch.Tensor,
        masks_pred: torch.Tensor,
    ) -> plt.Figure:
        """
        Create visualization figure for segmentation results.

        Args:
            images: Input images [N, T, C, H, W]
            masks_true: Ground truth masks [N, H, W]
            masks_pred: Predicted masks [N, H, W]

        Returns:
            Matplotlib figure
        """
        num_samples = images.shape[0]

        # Create figure with 3 columns: last image, ground truth, prediction
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))

        if num_samples == 1:
            axes = axes.reshape(1, -1)

        for i in range(num_samples):
            # Last image in time series (RGB or first 3 bands)
            last_image = images[i, -1, :3].permute(1, 2, 0).numpy()
            last_image = self._normalize_image(last_image)

            # Plot last image
            axes[i, 0].imshow(last_image)
            axes[i, 0].set_title(f"Sample {i+1}: Input (t={images.shape[1]-1})")
            axes[i, 0].axis("off")

            # Plot ground truth mask
            axes[i, 1].imshow(masks_true[i].numpy(), cmap="tab10", vmin=0, vmax=9)
            axes[i, 1].set_title("Ground Truth")
            axes[i, 1].axis("off")

            # Plot predicted mask
            axes[i, 2].imshow(masks_pred[i].numpy(), cmap="tab10", vmin=0, vmax=9)
            axes[i, 2].set_title("Prediction")
            axes[i, 2].axis("off")

        plt.tight_layout()
        return fig

    @staticmethod
    def _normalize_image(image: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] for visualization."""
        image = image.copy()
        # Clip extreme values
        p2, p98 = np.percentile(image, (2, 98))
        image = np.clip(image, p2, p98)
        # Normalize to [0, 1]
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        return image


class UnfreezeEncoderCallback(Callback):
    """
    Callback to unfreeze encoder after N epochs.

    Useful for fine-tuning pretrained encoders after initial training.

    Example:
        >>> callback = UnfreezeEncoderCallback(unfreeze_at_epoch=10)
        >>> trainer = pl.Trainer(callbacks=[callback])
    """

    def __init__(self, unfreeze_at_epoch: int):
        """
        Initialize callback.

        Args:
            unfreeze_at_epoch: Epoch at which to unfreeze encoder
        """
        super().__init__()
        self.unfreeze_at_epoch = unfreeze_at_epoch
        self.unfrozen = False

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Unfreeze encoder at specified epoch."""
        if trainer.current_epoch == self.unfreeze_at_epoch and not self.unfrozen:
            logger.info(f"Unfreezing encoder at epoch {self.unfreeze_at_epoch}")
            pl_module.unfreeze_encoder()
            self.unfrozen = True


class GradualUnfreezeCallback(Callback):
    """
    Callback for gradual unfreezing of encoder layers.

    Unfreezes encoder layers progressively, starting from the last layer.

    Example:
        >>> callback = GradualUnfreezeCallback(
        ...     start_epoch=10,
        ...     unfreeze_every_n_epochs=5,
        ... )
        >>> trainer = pl.Trainer(callbacks=[callback])
    """

    def __init__(
        self,
        start_epoch: int = 10,
        unfreeze_every_n_epochs: int = 5,
    ):
        """
        Initialize callback.

        Args:
            start_epoch: Epoch to start unfreezing
            unfreeze_every_n_epochs: Unfreeze one layer every N epochs
        """
        super().__init__()
        self.start_epoch = start_epoch
        self.unfreeze_every_n_epochs = unfreeze_every_n_epochs
        self.unfrozen_layers = 0

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Gradually unfreeze encoder layers."""
        current_epoch = trainer.current_epoch

        if current_epoch < self.start_epoch:
            return

        # Check if it's time to unfreeze another layer
        epochs_since_start = current_epoch - self.start_epoch
        if epochs_since_start % self.unfreeze_every_n_epochs != 0:
            return

        # Determine which layer to unfreeze
        layer_to_unfreeze = self.unfrozen_layers

        # Get encoder blocks (assuming it has a 'blocks' attribute like ViT)
        if not hasattr(pl_module.encoder, "blocks"):
            logger.warning("Encoder does not have 'blocks' attribute. Skipping gradual unfreeze.")
            return

        blocks = pl_module.encoder.blocks
        num_blocks = len(blocks)

        if layer_to_unfreeze >= num_blocks:
            logger.info("All encoder layers already unfrozen")
            return

        # Unfreeze layer (from last to first)
        block_idx = num_blocks - 1 - layer_to_unfreeze
        for param in blocks[block_idx].parameters():
            param.requires_grad = True

        self.unfrozen_layers += 1
        logger.info(f"Unfroze encoder block {block_idx} ({self.unfrozen_layers}/{num_blocks})")

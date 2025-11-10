"""
TTI-Seg Lightning Module for multi-task training.

Integrates all Phase 3 components:
- Temporal encoder (Phase 3A)
- Segmentation decoder (Phase 3B)
- Spatial propagation (Phase 3C)
- Hazard prediction head (Phase 3D)
- Multi-task loss (Phase 3)

Supports:
- Multi-task learning (segmentation + hazard prediction)
- Curriculum learning (progressive task introduction)
- Deep supervision (auxiliary losses)
- Mixed precision training
- Gradient clipping
"""

from typing import Dict, Any, Optional, List, Literal
import logging

import torch
import torch.nn as nn
import pytorch_lightning as pl
import torchmetrics
from omegaconf import DictConfig
import hydra

from tti_seg.models.encoders.temporal_encoder import TemporalEncoder
from tti_seg.models.decoders.fpn_decoder import FPNDecoder, SimpleDecoder
from tti_seg.models.heads.segmentation_head import SegmentationHead
from tti_seg.models.heads.hazard_head import BinaryHazardHead, RegressionHazardHead
from tti_seg.models.modules.spatial_propagation import SimpleSpatialPropagation
from tti_seg.models.losses.multi_task_loss import MultiTaskLoss

logger = logging.getLogger(__name__)


class TTISegModule(pl.LightningModule):
    """
    PyTorch Lightning module for TTI-Seg multi-task learning.

    Architecture:
        Input: Time series [B, T, C, H, W]
          ↓
        Temporal Encoder → Multi-scale features at H/16
          ↓
        FPN Decoder → Features at original resolution H
          ↓
        ┌─────────────────────┬──────────────────────┐
        │                     │                      │
    Segmentation Head   Spatial Propagation   Hazard Head
        │                     │                      │
    Pixel labels         Refined masks         Region labels

    Training Features:
    - Multi-task learning with configurable loss weights
    - Curriculum learning support via task weights
    - Deep supervision with auxiliary losses
    - Differential learning rates for encoder/decoder
    - Comprehensive metric tracking
    - Gradient clipping and monitoring

    Example:
        >>> module = TTISegModule(
        ...     encoder_config={"backbone": "prithvi"},
        ...     decoder_config={"decoder_type": "fpn"},
        ...     seg_head_config={"num_classes": 2},
        ...     learning_rate=1e-4,
        ... )
        >>> trainer = pl.Trainer(max_epochs=100)
        >>> trainer.fit(module, train_dataloader, val_dataloader)
    """

    def __init__(
        self,
        # Model components
        encoder_config: Dict[str, Any],
        decoder_config: Dict[str, Any],
        seg_head_config: Dict[str, Any],
        hazard_head_config: Optional[Dict[str, Any]] = None,
        spatial_propagation_config: Optional[Dict[str, Any]] = None,

        # Loss configuration
        loss_config: Optional[Dict[str, Any]] = None,

        # Training configuration
        learning_rate: float = 1e-4,
        encoder_lr_multiplier: float = 0.1,
        weight_decay: float = 0.01,
        optimizer: str = "adamw",
        scheduler: str = "cosine",
        warmup_epochs: int = 5,
        max_epochs: int = 100,
        gradient_clip_val: float = 1.0,

        # Task weighting (for curriculum learning)
        task_weights: Optional[Dict[str, float]] = None,
        freeze_encoder: bool = False,
        freeze_decoder: bool = False,

        # Metrics
        num_classes: int = 2,
        ignore_index: int = -1,

        # Logging
        log_images: bool = True,
        log_images_every_n_epochs: int = 5,
    ):
        """
        Initialize TTI-Seg Lightning module.

        Args:
            encoder_config: Temporal encoder configuration
            decoder_config: FPN decoder configuration
            seg_head_config: Segmentation head configuration
            hazard_head_config: Optional hazard prediction head config
            spatial_propagation_config: Optional spatial propagation config
            loss_config: Multi-task loss configuration
            learning_rate: Initial learning rate for decoder/heads
            encoder_lr_multiplier: LR multiplier for pretrained encoder (typically 0.1)
            weight_decay: AdamW weight decay
            optimizer: Optimizer type ("adamw", "adam", "sgd")
            scheduler: LR scheduler ("cosine", "step", "plateau")
            warmup_epochs: Linear warmup epochs
            max_epochs: Total training epochs (for cosine schedule)
            gradient_clip_val: Gradient clipping threshold
            task_weights: Task-specific loss weights for curriculum
            freeze_encoder: Freeze encoder weights at initialization
            freeze_decoder: Freeze decoder weights at initialization
            num_classes: Number of segmentation classes
            ignore_index: Ignore index for metrics
            log_images: Whether to log sample predictions
            log_images_every_n_epochs: Log images every N epochs
        """
        super().__init__()

        # Save hyperparameters
        self.save_hyperparameters()

        # Store configs
        self.encoder_config = encoder_config
        self.decoder_config = decoder_config
        self.seg_head_config = seg_head_config
        self.hazard_head_config = hazard_head_config
        self.spatial_propagation_config = spatial_propagation_config
        self.loss_config = loss_config or {}

        # Training config
        self.learning_rate = learning_rate
        self.encoder_lr_multiplier = encoder_lr_multiplier
        self.weight_decay = weight_decay
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.gradient_clip_val = gradient_clip_val

        # Task weighting
        self.task_weights = task_weights
        self._freeze_encoder = freeze_encoder
        self._freeze_decoder = freeze_decoder

        # Metrics config
        self.num_classes = num_classes
        self.ignore_index = ignore_index

        # Logging config
        self.log_images = log_images
        self.log_images_every_n_epochs = log_images_every_n_epochs

        # Build model
        self._build_model()
        self._build_loss()
        self._build_metrics()

        # Apply freezing if requested
        if self._freeze_encoder:
            self.freeze_encoder()
        if self._freeze_decoder:
            self.freeze_decoder()

        logger.info(
            f"Initialized TTISegModule: "
            f"encoder={encoder_config.get('backbone', 'unknown')}, "
            f"decoder={decoder_config.get('decoder_type', 'fpn')}, "
            f"num_classes={num_classes}"
        )

    def _build_model(self):
        """Build model components."""
        # 1. Temporal Encoder (Phase 3A)
        self.encoder = self._build_encoder(self.encoder_config)

        # 2. Segmentation Decoder (Phase 3B)
        self.decoder = self._build_decoder(self.decoder_config)

        # 3. Segmentation Head
        self.seg_head = self._build_seg_head(self.seg_head_config)

        # 4. Optional: Hazard Prediction Head (Phase 3D)
        if self.hazard_head_config is not None:
            self.hazard_head = self._build_hazard_head(self.hazard_head_config)
        else:
            self.hazard_head = None

        # 5. Optional: Spatial Propagation (Phase 3C)
        self.spatial_propagation = None
        if self.spatial_propagation_config is not None:
            # Respect an 'enabled' flag if present
            try:
                enabled = bool(self.spatial_propagation_config.get("enabled", True))
            except Exception:
                enabled = True
            if enabled:
                self.spatial_propagation = self._build_spatial_propagation(
                    self.spatial_propagation_config
                )

    def _build_encoder(self, config: Dict[str, Any]) -> nn.Module:
        """Build temporal encoder."""
        # Use Hydra to instantiate from config if it's a DictConfig
        if isinstance(config, DictConfig):
            return hydra.utils.instantiate(config)
        else:
            # Fallback: manual construction
            return TemporalEncoder(**config)

    def _build_decoder(self, config: Dict[str, Any]) -> nn.Module:
        """Build segmentation decoder."""
        if isinstance(config, DictConfig):
            return hydra.utils.instantiate(config)
        else:
            decoder_type = config.get("decoder_type", "fpn")
            if decoder_type == "fpn":
                return FPNDecoder(**{k: v for k, v in config.items() if k != "decoder_type"})
            elif decoder_type == "simple":
                return SimpleDecoder(**{k: v for k, v in config.items() if k != "decoder_type"})
            else:
                raise ValueError(f"Unknown decoder_type: {decoder_type}")

    def _build_seg_head(self, config: Dict[str, Any]) -> nn.Module:
        """Build segmentation head."""
        if isinstance(config, DictConfig):
            return hydra.utils.instantiate(config)
        else:
            return SegmentationHead(**config)

    def _build_hazard_head(self, config: Dict[str, Any]) -> nn.Module:
        """Build hazard prediction head."""
        if isinstance(config, DictConfig):
            return hydra.utils.instantiate(config)
        else:
            output_type = config.get("output_type", "binary")
            if output_type == "binary":
                return BinaryHazardHead(**{k: v for k, v in config.items() if k != "output_type"})
            elif output_type == "regression":
                return RegressionHazardHead(**{k: v for k, v in config.items() if k != "output_type"})
            else:
                raise ValueError(f"Unknown hazard output_type: {output_type}")

    def _build_spatial_propagation(self, config: Dict[str, Any]) -> nn.Module:
        """Build spatial propagation module."""
        if isinstance(config, DictConfig):
            return hydra.utils.instantiate(config)
        else:
            return SimpleSpatialPropagation(**config)

    def _build_loss(self):
        """Build multi-task loss function."""
        # Ensure ignore_index is passed through for consistency with datasets
        loss_cfg = dict(self.loss_config)
        loss_cfg.setdefault("ignore_index", self.ignore_index)
        self.criterion = MultiTaskLoss(**loss_cfg)

    def _build_metrics(self):
        """Build evaluation metrics."""
        # Segmentation metrics
        self.train_iou = torchmetrics.JaccardIndex(
            task="multiclass",
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )
        self.val_iou = self.train_iou.clone()
        self.test_iou = self.train_iou.clone()

        # Additional segmentation metrics
        self.val_pixel_acc = torchmetrics.Accuracy(
            task="multiclass",
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )
        self.test_pixel_acc = self.val_pixel_acc.clone()

        # Per-class IoU for validation
        self.val_class_iou = torchmetrics.JaccardIndex(
            task="multiclass",
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            average=None,  # Return per-class scores
        )

        # Hazard detection metrics (if applicable)
        if self.hazard_head is not None:
            output_type = self.hazard_head_config.get("output_type", "binary")

            if output_type == "binary":
                # Binary classification metrics
                self.val_hazard_f1 = torchmetrics.F1Score(task="binary")
                self.val_hazard_auc = torchmetrics.AUROC(task="binary")
                self.val_hazard_precision = torchmetrics.Precision(task="binary")
                self.val_hazard_recall = torchmetrics.Recall(task="binary")

                self.test_hazard_f1 = self.val_hazard_f1.clone()
                self.test_hazard_auc = self.val_hazard_auc.clone()
                self.test_hazard_precision = self.val_hazard_precision.clone()
                self.test_hazard_recall = self.val_hazard_recall.clone()

            elif output_type == "regression":
                # Regression metrics
                self.val_hazard_mae = torchmetrics.MeanAbsoluteError()
                self.val_hazard_rmse = torchmetrics.MeanSquaredError(squared=False)
                self.val_hazard_r2 = torchmetrics.R2Score()

                self.test_hazard_mae = self.val_hazard_mae.clone()
                self.test_hazard_rmse = self.val_hazard_rmse.clone()
                self.test_hazard_r2 = self.val_hazard_r2.clone()

    def forward(
        self,
        time_series: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through entire model.

        Args:
            time_series: Input time series [B, T, C, H, W]
            temporal_mask: Optional temporal mask [B, T] (True = masked timestep)

        Returns:
            Dictionary with model outputs:
            {
                "segmentation": [B, num_classes, H, W],
                "hazard": [B, num_outputs] (optional),
                "auxiliary": [B, num_classes, H, W] (optional, for deep supervision),
                "propagated": [B, num_classes, H, W] (optional),
                "features": Dict (for visualization),
            }
        """
        outputs = {}

        # 1. Temporal encoding
        features = self.encoder(time_series, temporal_mask=temporal_mask)

        # 2. Decoding to original resolution
        decoded_features = self.decoder(features)  # [B, C, H, W]
        outputs["decoded_features"] = decoded_features

        # 3. Segmentation prediction
        seg_output = self.seg_head(decoded_features)
        if isinstance(seg_output, tuple):
            seg_logits, aux_logits = seg_output
            outputs["segmentation"] = seg_logits
            outputs["auxiliary"] = aux_logits
        else:
            outputs["segmentation"] = seg_output

        # 4. Optional: Spatial propagation refinement
        if self.spatial_propagation is not None:
            # Apply propagation to initial segmentation
            # Use softmax probabilities for hazard class
            initial_probs = torch.softmax(outputs["segmentation"], dim=1)

            # For binary case, use hazard class probability
            if self.num_classes == 2:
                initial_mask = initial_probs[:, 1:2]  # [B, 1, H, W]
            else:
                # For multi-class, use max probability as confidence
                initial_mask = initial_probs.max(dim=1, keepdim=True)[0]

            # Refine mask
            refined_mask = self.spatial_propagation(initial_mask, decoded_features)

            # Convert refined probabilities to logits (for loss computation)
            if self.num_classes == 2:
                # Use log-probabilities per class so softmax recovers probs
                eps = 1e-6
                p_h = refined_mask.clamp(min=eps, max=1 - eps)
                p_n = (1.0 - p_h).clamp(min=eps, max=1 - eps)
                propagated_logits = torch.cat([
                    torch.log(p_n),  # Normal class log-prob
                    torch.log(p_h),  # Hazard class log-prob
                ], dim=1)
            else:
                # Multi-class: scale logits by refined confidence
                propagated_logits = outputs["segmentation"] * refined_mask

            outputs["propagated"] = propagated_logits

        # 5. Optional: Hazard prediction
        if self.hazard_head is not None:
            # Use decoded spatial features for global pooling in hazard head
            seg_logits_for_hazard = outputs.get("propagated", outputs["segmentation"])
            hazard_output = self.hazard_head(
                features=decoded_features,
                segmentation_mask=seg_logits_for_hazard,
            )
            outputs["hazard"] = hazard_output

        return outputs

    def training_step(
        self,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        """
        Training step.

        Args:
            batch: Batch dictionary with keys:
                - "image": Time series [B, T, C, H, W]
                - "dates": Acquisition dates [B, T] (optional)
                - "mask": Segmentation labels [B, H, W]
                - "hazard": Optional hazard labels [B] or [B, 1]
                - "region_mask": Optional region mask [B, H, W]
            batch_idx: Batch index

        Returns:
            Total loss (scalar)
        """
        # Forward pass
        outputs = self(batch["image"], temporal_mask=batch.get("temporal_mask"))

        # Prepare targets
        targets = {
            "segmentation": batch["mask"],
        }
        if "hazard" in batch and self.hazard_head is not None:
            targets["hazard"] = batch["hazard"]

        # Compute multi-task loss
        loss_dict = self.criterion(
            outputs=outputs,
            targets=targets,
            mask=batch.get("region_mask"),
        )

        # Apply task weights (for curriculum learning)
        if self.task_weights is not None:
            weighted_loss = 0.0
            for task, weight in self.task_weights.items():
                loss_key = f"{task}_loss"
                if loss_key in loss_dict:
                    weighted_loss += weight * loss_dict[loss_key]
            loss = weighted_loss
        else:
            loss = loss_dict["loss"]

        # Log losses
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        for key, value in loss_dict.items():
            if key != "loss":
                self.log(f"train/{key}", value, on_step=False, on_epoch=True, sync_dist=True)

        # Log learning rate
        opt = self.optimizers()
        if isinstance(opt, list):
            opt = opt[0]
        self.log("train/lr", opt.param_groups[0]["lr"], on_step=True, prog_bar=True)

        # Update metrics
        with torch.no_grad():
            seg_preds = torch.argmax(outputs["segmentation"], dim=1)
            self.train_iou(seg_preds, batch["mask"])
            self.log("train/iou", self.train_iou, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        return loss

    def validation_step(
        self,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Validation step.

        Args:
            batch: Batch dictionary
            batch_idx: Batch index

        Returns:
            Dictionary with predictions and targets
        """
        # Forward pass
        outputs = self(batch["image"], temporal_mask=batch.get("temporal_mask"))

        # Prepare targets
        targets = {
            "segmentation": batch["mask"],
        }
        if "hazard" in batch and self.hazard_head is not None:
            targets["hazard"] = batch["hazard"]

        # Compute loss
        loss_dict = self.criterion(
            outputs=outputs,
            targets=targets,
            mask=batch.get("region_mask"),
        )

        # Log losses
        self.log("val/loss", loss_dict["loss"], on_epoch=True, prog_bar=True, sync_dist=True)
        for key, value in loss_dict.items():
            if key != "loss":
                self.log(f"val/{key}", value, on_epoch=True, sync_dist=True)

        # Update segmentation metrics
        seg_preds = torch.argmax(outputs["segmentation"], dim=1)
        self.val_iou(seg_preds, batch["mask"])
        self.val_pixel_acc(seg_preds, batch["mask"])
        self.val_class_iou(seg_preds, batch["mask"])

        self.log("val/iou", self.val_iou, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val/pixel_acc", self.val_pixel_acc, on_epoch=True, sync_dist=True)

        # Log per-class IoU
        class_ious = self.val_class_iou.compute()
        for i, iou in enumerate(class_ious):
            self.log(f"val/iou_class_{i}", iou, on_epoch=True, sync_dist=True)

        # Update hazard metrics (if applicable)
        if self.hazard_head is not None and "hazard" in batch:
            output_type = self.hazard_head_config.get("output_type", "binary")

            if output_type == "binary":
                hazard_probs = torch.softmax(outputs["hazard"], dim=1)[:, 1]
                hazard_preds = (hazard_probs > 0.5).long()

                self.val_hazard_f1(hazard_preds, batch["hazard"])
                self.val_hazard_auc(hazard_probs, batch["hazard"])
                self.val_hazard_precision(hazard_preds, batch["hazard"])
                self.val_hazard_recall(hazard_preds, batch["hazard"])

                self.log("val/hazard_f1", self.val_hazard_f1, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log("val/hazard_auc", self.val_hazard_auc, on_epoch=True, sync_dist=True)
                self.log("val/hazard_precision", self.val_hazard_precision, on_epoch=True, sync_dist=True)
                self.log("val/hazard_recall", self.val_hazard_recall, on_epoch=True, sync_dist=True)

            elif output_type == "regression":
                self.val_hazard_mae(outputs["hazard"], batch["hazard"])
                self.val_hazard_rmse(outputs["hazard"], batch["hazard"])
                self.val_hazard_r2(outputs["hazard"], batch["hazard"])

                self.log("val/hazard_mae", self.val_hazard_mae, on_epoch=True, sync_dist=True)
                self.log("val/hazard_rmse", self.val_hazard_rmse, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log("val/hazard_r2", self.val_hazard_r2, on_epoch=True, sync_dist=True)

        return {
            "outputs": outputs,
            "targets": targets,
        }

    def test_step(
        self,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Test step (similar to validation with test metrics).

        Args:
            batch: Batch dictionary
            batch_idx: Batch index

        Returns:
            Dictionary with outputs
        """
        # Forward pass
        outputs = self(batch["image"], temporal_mask=batch.get("temporal_mask"))

        # Update segmentation metrics
        seg_preds = torch.argmax(outputs["segmentation"], dim=1)
        self.test_iou(seg_preds, batch["mask"])
        self.test_pixel_acc(seg_preds, batch["mask"])

        self.log("test/iou", self.test_iou, on_epoch=True, sync_dist=True)
        self.log("test/pixel_acc", self.test_pixel_acc, on_epoch=True, sync_dist=True)

        # Update hazard metrics (if applicable)
        if self.hazard_head is not None and "hazard" in batch:
            output_type = self.hazard_head_config.get("output_type", "binary")

            if output_type == "binary":
                hazard_probs = torch.softmax(outputs["hazard"], dim=1)[:, 1]
                hazard_preds = (hazard_probs > 0.5).long()

                self.test_hazard_f1(hazard_preds, batch["hazard"])
                self.test_hazard_auc(hazard_probs, batch["hazard"])
                self.test_hazard_precision(hazard_preds, batch["hazard"])
                self.test_hazard_recall(hazard_preds, batch["hazard"])

                self.log("test/hazard_f1", self.test_hazard_f1, on_epoch=True, sync_dist=True)
                self.log("test/hazard_auc", self.test_hazard_auc, on_epoch=True, sync_dist=True)
                self.log("test/hazard_precision", self.test_hazard_precision, on_epoch=True, sync_dist=True)
                self.log("test/hazard_recall", self.test_hazard_recall, on_epoch=True, sync_dist=True)

            elif output_type == "regression":
                self.test_hazard_mae(outputs["hazard"], batch["hazard"])
                self.test_hazard_rmse(outputs["hazard"], batch["hazard"])
                self.test_hazard_r2(outputs["hazard"], batch["hazard"])

                self.log("test/hazard_mae", self.test_hazard_mae, on_epoch=True, sync_dist=True)
                self.log("test/hazard_rmse", self.test_hazard_rmse, on_epoch=True, sync_dist=True)
                self.log("test/hazard_r2", self.test_hazard_r2, on_epoch=True, sync_dist=True)

        return {"outputs": outputs}

    def configure_optimizers(self):
        """
        Configure optimizer and learning rate scheduler.

        Returns:
            Dictionary with optimizer and scheduler configuration
        """
        # Separate parameters for encoder (pretrained) and decoder/heads (random init)
        encoder_params = []
        decoder_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if "encoder" in name:
                encoder_params.append(param)
            else:
                decoder_params.append(param)

        # Use differential learning rates
        param_groups = [
            {
                "params": encoder_params,
                "lr": self.learning_rate * self.encoder_lr_multiplier,
                "name": "encoder",
            },
            {
                "params": decoder_params,
                "lr": self.learning_rate,
                "name": "decoder_heads",
            },
        ]

        # Optimizer
        if self.optimizer == "adamw":
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        elif self.optimizer == "adam":
            optimizer = torch.optim.Adam(
                param_groups,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        elif self.optimizer == "sgd":
            optimizer = torch.optim.SGD(
                param_groups,
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=self.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")

        # Learning rate scheduler
        if self.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.max_epochs - self.warmup_epochs,
                eta_min=self.learning_rate * 0.01,
            )
        elif self.scheduler == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=30,
                gamma=0.1,
            )
        elif self.scheduler == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=0.5,
                patience=10,
                verbose=True,
            )
        else:
            raise ValueError(f"Unknown scheduler: {self.scheduler}")

        # Warmup scheduler (linear warmup for first few epochs)
        if self.warmup_epochs > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=self.warmup_epochs,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, scheduler],
                milestones=[self.warmup_epochs],
            )

        scheduler_config = {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
        }

        if self.scheduler == "plateau":
            scheduler_config["monitor"] = "val/iou"

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler_config,
        }

    def on_before_optimizer_step(self, optimizer):
        """Log gradient norms before optimizer step."""
        # Compute gradient norms for monitoring
        encoder_norm = 0.0
        decoder_norm = 0.0

        for name, param in self.named_parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2).item()

                if "encoder" in name:
                    encoder_norm += param_norm ** 2
                else:
                    decoder_norm += param_norm ** 2

        encoder_norm = encoder_norm ** 0.5
        decoder_norm = decoder_norm ** 0.5
        total_norm = (encoder_norm ** 2 + decoder_norm ** 2) ** 0.5

        self.log("train/grad_norm_total", total_norm, on_step=True, on_epoch=False)
        self.log("train/grad_norm_encoder", encoder_norm, on_step=True, on_epoch=False)
        self.log("train/grad_norm_decoder", decoder_norm, on_step=True, on_epoch=False)

    def freeze_encoder(self):
        """Freeze encoder weights (for transfer learning)."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        logger.info("Encoder weights frozen")

    def unfreeze_encoder(self):
        """Unfreeze encoder weights."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        logger.info("Encoder weights unfrozen")

    def freeze_decoder(self):
        """Freeze decoder weights."""
        for param in self.decoder.parameters():
            param.requires_grad = False
        logger.info("Decoder weights frozen")

    def unfreeze_decoder(self):
        """Unfreeze decoder weights."""
        for param in self.decoder.parameters():
            param.requires_grad = True
        logger.info("Decoder weights unfrozen")

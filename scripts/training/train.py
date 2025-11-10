#!/usr/bin/env python3
"""
TTI-Seg Training Script

Main training script for TTI-Seg multi-task learning.

Features:
- Hydra configuration management
- Multi-GPU distributed training
- Mixed precision training (AMP)
- Checkpoint management
- Weights & Biases logging
- Resume from checkpoint
- Curriculum learning support

Usage:
    # Basic training
    python scripts/train.py

    # Override config parameters
    python scripts/train.py trainer.max_epochs=200 model.learning_rate=1e-3

    # Use specific experiment config
    python scripts/train.py experiment=curriculum

    # Resume from checkpoint
    python scripts/train.py ckpt_path=/path/to/checkpoint.ckpt

Example config structure:
    configs/
    ├── config.yaml                 # Main config
    ├── model/
    │   ├── encoder/
    │   ├── decoder/
    │   └── loss/
    ├── data/
    │   ├── pastis.yaml
    │   └── track_l.yaml
    └── experiment/
        ├── baseline.yaml
        └── curriculum.yaml
"""

import os
import sys
from pathlib import Path
from typing import Optional, List

import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    RichProgressBar,
    ModelSummary,
)
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
from omegaconf import errors as oc_errors
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tti_seg.training import (
    TTISegModule,
    CurriculumCallback,
    VisualizationCallback,
    UnfreezeEncoderCallback,
)
from tti_seg.data.data_module import TTISegDataModule


# Register custom OmegaConf resolvers used in configs
# Some configs reference `${eval: "..."}` for computed values
# (e.g., training.effective_batch_size). Register a safe eval resolver
# before any resolution occurs (e.g., when converting to containers).
def _safe_eval(expr: str):
    try:
        safe_builtins = {
            "min": min,
            "max": max,
            "round": round,
            "int": int,
            "float": float,
        }
        return eval(expr, {"__builtins__": safe_builtins}, {})
    except Exception:
        # If evaluation fails, return the raw expression string so downstream
        # logging can still proceed without hard failure.
        return expr

if not OmegaConf.has_resolver("eval"):
    OmegaConf.register_new_resolver("eval", _safe_eval)


def setup_callbacks(cfg: DictConfig) -> List[pl.Callback]:
    """
    Setup training callbacks.

    Args:
        cfg: Hydra configuration

    Returns:
        List of callbacks
    """
    callbacks = []

    # Model checkpoint - save best models
    checkpoint_dir = Path(cfg.paths.checkpoints_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Checkpoint based on validation IoU
    checkpoint_iou = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best_iou_epoch{epoch:03d}",
        monitor="val/iou",
        mode="max",
        save_top_k=3,
        save_last=True,
        verbose=True,
    )
    callbacks.append(checkpoint_iou)

    # Checkpoint based on validation loss
    checkpoint_loss = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best_loss_epoch{epoch:03d}",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
    )
    callbacks.append(checkpoint_loss)

    # Early stopping (optional)
    if cfg.get("early_stopping", {}).get("enabled", False):
        early_stop = EarlyStopping(
            monitor=cfg.early_stopping.get("monitor", "val/iou"),
            patience=cfg.early_stopping.get("patience", 20),
            mode=cfg.early_stopping.get("mode", "max"),
            verbose=True,
        )
        callbacks.append(early_stop)

    # Learning rate monitor
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    callbacks.append(lr_monitor)

    # Rich progress bar
    progress_bar = RichProgressBar()
    callbacks.append(progress_bar)

    # Model summary
    model_summary = ModelSummary(max_depth=2)
    callbacks.append(model_summary)

    # Curriculum learning callback
    if cfg.get("curriculum", {}).get("enabled", False):
        curriculum_callback = CurriculumCallback(
            stage1_epochs=cfg.curriculum.get("stage1_epochs", 30),
            stage2_epochs=cfg.curriculum.get("stage2_epochs", 30),
            stage1_weights=OmegaConf.to_container(cfg.curriculum.get("stage1_weights")),
            stage2_weights=OmegaConf.to_container(cfg.curriculum.get("stage2_weights")),
            stage3_weights=OmegaConf.to_container(cfg.curriculum.get("stage3_weights")),
        )
        callbacks.append(curriculum_callback)

    # Visualization callback
    if cfg.get("visualization", {}).get("enabled", True):
        viz_callback = VisualizationCallback(
            log_every_n_epochs=cfg.visualization.get("log_every_n_epochs", 5),
            num_samples=cfg.visualization.get("num_samples", 4),
            log_train=cfg.visualization.get("log_train", False),
            log_val=cfg.visualization.get("log_val", True),
        )
        callbacks.append(viz_callback)

    # Unfreeze encoder callback
    if cfg.get("unfreeze_encoder_at_epoch", None) is not None:
        unfreeze_callback = UnfreezeEncoderCallback(
            unfreeze_at_epoch=cfg.unfreeze_encoder_at_epoch,
        )
        callbacks.append(unfreeze_callback)

    return callbacks


def setup_logger(cfg: DictConfig) -> Optional[pl.loggers.Logger]:
    """
    Setup experiment logger.

    Supports both simple string selection and structured toggles in cfg.logger.
    """
    logger_cfg = cfg.get("logger", None)

    # Defaults
    use_wandb = False
    use_tb = False

    if isinstance(logger_cfg, (DictConfig, dict)):
        use_wandb = bool(logger_cfg.get("use_wandb", False))
        use_tb = bool(logger_cfg.get("use_tensorboard", False))
    elif isinstance(logger_cfg, str):
        if logger_cfg.lower() == "wandb":
            use_wandb = True
        elif logger_cfg.lower() == "tensorboard":
            use_tb = True
        elif logger_cfg.lower() == "none":
            use_wandb = use_tb = False

    # Prefer WandB if both requested
    if use_wandb:
        wb = logger_cfg.get("wandb", {}) if isinstance(logger_cfg, (DictConfig, dict)) else {}
        # Safely convert config; fall back to resolve=False if custom resolvers are missing
        wb_config = None
        try:
            wb_config = OmegaConf.to_container(cfg, resolve=True)
        except (oc_errors.UnsupportedInterpolationType, oc_errors.InterpolationResolutionError):
            wb_config = OmegaConf.to_container(cfg, resolve=False)
        return WandbLogger(
            project=wb.get("project", cfg.get("project_name", "tti-seg")),
            name=wb.get("name", cfg.get("run_name", None)),
            save_dir=cfg.paths.experiments_dir,
            log_model=wb.get("log_model", cfg.get("log_model", False)),
            tags=wb.get("tags", cfg.get("tags", [])),
            notes=wb.get("notes", cfg.get("notes", None)),
            config=wb_config,
        )

    if use_tb:
        tb = logger_cfg.get("tensorboard", {}) if isinstance(logger_cfg, (DictConfig, dict)) else {}
        return TensorBoardLogger(
            save_dir=tb.get("save_dir", cfg.paths.experiments_dir),
            name=tb.get("name", cfg.get("run_name", "tti_seg")),
            version=None,
        )

    return None


def setup_trainer(cfg: DictConfig, callbacks: List[pl.Callback], logger: Optional[pl.loggers.Logger]) -> pl.Trainer:
    """
    Setup PyTorch Lightning Trainer.

    Args:
        cfg: Hydra configuration
        callbacks: List of callbacks
        logger: Experiment logger

    Returns:
        Configured Trainer
    """
    # Trainer configuration
    trainer_config = {
        "max_epochs": cfg.trainer.get("max_epochs", 100),
        "accelerator": cfg.trainer.get("accelerator", "auto"),
        "devices": cfg.trainer.get("devices", "auto"),
        "strategy": cfg.trainer.get("strategy", "auto"),
        "precision": cfg.trainer.get("precision", "16-mixed"),
        "gradient_clip_val": cfg.trainer.get("gradient_clip_val", 1.0),
        "accumulate_grad_batches": cfg.trainer.get("accumulate_grad_batches", 1),
        "val_check_interval": cfg.trainer.get("val_check_interval", 1.0),
        "check_val_every_n_epoch": cfg.trainer.get("check_val_every_n_epoch", 1),
        "log_every_n_steps": cfg.trainer.get("log_every_n_steps", 50),
        "callbacks": callbacks,
        "logger": logger,
        "deterministic": cfg.trainer.get("deterministic", False),
        "benchmark": cfg.trainer.get("benchmark", True),
    }

    # Limit batches for debugging
    if cfg.get("debug", False):
        trainer_config.update({
            "limit_train_batches": 10,
            "limit_val_batches": 5,
            "limit_test_batches": 5,
            "max_epochs": 2,
        })

    trainer = pl.Trainer(**trainer_config)

    return trainer


def setup_datamodule(cfg: DictConfig) -> pl.LightningDataModule:
    """
    Setup data module.

    Args:
        cfg: Hydra configuration

    Returns:
        Lightning DataModule
    """
    # Determine which dataset to use (support both new 'dataset' and legacy 'dataset_name')
    dataset_name = cfg.data.get("dataset", cfg.data.get("dataset_name", None))
    data_dir_cfg = cfg.data.get("data_dir", "data/raw/pastis")
    # Heuristic fallback: if not specified, infer from data_dir
    if dataset_name is None:
        ds_hint = str(data_dir_cfg).lower()
        if ds_hint.endswith(".zarr") or "track_l" in ds_hint or "track-l" in ds_hint:
            dataset_name = "track_l"
        else:
            dataset_name = "pastis"

    # Create unified data module
    # Flexible accessors for dataloader settings (handle both flattened and nested under data.dataloader)
    dl = cfg.data.get("dataloader", {})
    batch_size = cfg.data.get("batch_size", dl.get("batch_size", 8))
    num_workers = cfg.data.get("num_workers", dl.get("num_workers", 4))
    pin_memory = cfg.data.get("pin_memory", dl.get("pin_memory", True))
    persistent_workers = cfg.data.get("persistent_workers", dl.get("persistent_workers", True))

    datamodule = TTISegDataModule(
        dataset_name=dataset_name,
        data_dir=data_dir_cfg,
        batch_size=batch_size,
        num_workers=num_workers,
        num_frames=cfg.data.get("num_frames", 30),
        compute_indices=cfg.data.get("compute_indices", None),
        normalize=cfg.data.get("normalize", "minmax"),
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    return datamodule


def setup_model(cfg: DictConfig) -> TTISegModule:
    """
    Setup Lightning module.

    Args:
        cfg: Hydra configuration

    Returns:
        Initialized Lightning module
    """
    # Build model config
    # Pass DictConfig objects directly so TTISegModule can hydra.instantiate
    model_config = {
        # Pass encoder as a plain dict to use our local TemporalEncoder(**config)
        "encoder_config": OmegaConf.to_container(cfg.model.encoder, resolve=True),
        "decoder_config": cfg.model.decoder,
        "seg_head_config": cfg.model.seg_head,
        "learning_rate": cfg.model.get("learning_rate", 1e-4),
        "encoder_lr_multiplier": cfg.model.get("encoder_lr_multiplier", 0.1),
        "weight_decay": cfg.model.get("weight_decay", 0.01),
        "optimizer": cfg.model.get("optimizer", "adamw"),
        "scheduler": cfg.model.get("scheduler", "cosine"),
        "warmup_epochs": cfg.model.get("warmup_epochs", 5),
        "max_epochs": cfg.trainer.get("max_epochs", 100),
        "gradient_clip_val": cfg.trainer.get("gradient_clip_val", 1.0),
        "num_classes": cfg.model.get("num_classes", 2),
        "ignore_index": cfg.model.get("ignore_index", -1),
    }

    # Add optional components
    if "hazard_head" in cfg.model:
        model_config["hazard_head_config"] = cfg.model.hazard_head

    if "spatial_propagation" in cfg.model:
        model_config["spatial_propagation_config"] = cfg.model.spatial_propagation

    if "loss" in cfg.model:
        model_config["loss_config"] = OmegaConf.to_container(cfg.model.loss, resolve=True)

    # Freezing options
    model_config["freeze_encoder"] = cfg.model.get("freeze_encoder", False)
    model_config["freeze_decoder"] = cfg.model.get("freeze_decoder", False)

    # Create module
    module = TTISegModule(**model_config)

    return module


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig):
    """
    Main training function.

    Args:
        cfg: Hydra configuration
    """
    # Print config
    print("=" * 80)
    print("Training Configuration")
    print("=" * 80)
    print(OmegaConf.to_yaml(cfg))
    print("=" * 80)

    # Set random seed for reproducibility
    if cfg.get("seed", None) is not None:
        pl.seed_everything(cfg.seed, workers=True)
        print(f"Random seed set to: {cfg.seed}")

    # Setup components
    print("\n[1/5] Setting up callbacks...")
    callbacks = setup_callbacks(cfg)

    print("[2/5] Setting up logger...")
    logger = setup_logger(cfg)

    print("[3/5] Setting up data module...")
    datamodule = setup_datamodule(cfg)

    print("[4/5] Setting up model...")
    model = setup_model(cfg)

    print("[5/5] Setting up trainer...")
    trainer = setup_trainer(cfg, callbacks, logger)

    # Log number of parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    print(f"  Frozen: {total_params - trainable_params:,}")

    # Training
    print("\n" + "=" * 80)
    print("Starting Training")
    print("=" * 80)

    # Check for checkpoint to resume from
    ckpt_path = cfg.get("ckpt_path", None)
    if ckpt_path is not None:
        print(f"Resuming from checkpoint: {ckpt_path}")

    # Fit model
    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=ckpt_path,
    )

    # Test best model
    if cfg.get("test_after_training", True):
        print("\n" + "=" * 80)
        print("Testing Best Model")
        print("=" * 80)
        trainer.test(
            model=model,
            datamodule=datamodule,
            ckpt_path="best",
        )

    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)

    # Print paths to best checkpoints
    if hasattr(callbacks[0], "best_model_path"):
        print(f"Best model saved at: {callbacks[0].best_model_path}")


if __name__ == "__main__":
    main()

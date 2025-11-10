#!/usr/bin/env python3
"""
TTI-Seg Evaluation Script

Comprehensive evaluation of trained TTI-Seg models.

Features:
- Load model from checkpoint
- Evaluate on test set
- Compute detailed metrics:
  * Segmentation: mIoU, pixel accuracy, class-wise IoU, confusion matrix
  * Hazard detection: precision, recall, F1, AUC
  * Time-to-event: MAE, classification accuracy
- Generate visualizations
- Export results to CSV/JSON

Usage:
    # Evaluate from checkpoint
    python scripts/evaluate.py ckpt_path=/path/to/checkpoint.ckpt

    # Evaluate on specific dataset
    python scripts/evaluate.py ckpt_path=/path/to/ckpt.ckpt data.dataset=track_l

    # Save predictions
    python scripts/evaluate.py ckpt_path=/path/to/ckpt.ckpt save_predictions=True

Example:
    python scripts/evaluate.py \\
        ckpt_path=outputs/checkpoints/best_iou.ckpt \\
        data.dataset=pastis \\
        save_predictions=True \\
        save_dir=results/eval_pastis
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tti_seg.training import TTISegModule
from tti_seg.data.data_module import TTISegDataModule


class Evaluator:
    """
    Model evaluator for TTI-Seg.

    Handles comprehensive evaluation including:
    - Metric computation
    - Visualization generation
    - Result export
    """

    def __init__(
        self,
        model: TTISegModule,
        datamodule: pl.LightningDataModule,
        save_dir: Path,
        device: str = "cuda",
    ):
        """
        Initialize evaluator.

        Args:
            model: Trained Lightning module
            datamodule: Data module for test data
            save_dir: Directory to save results
            device: Device for inference
        """
        self.model = model.to(device)
        self.model.eval()
        self.datamodule = datamodule
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

        # Results storage
        self.results = {
            "segmentation": {},
            "hazard": {},
            "samples": [],
        }

    @torch.no_grad()
    def evaluate(
        self,
        save_predictions: bool = False,
        save_visualizations: bool = True,
        max_visualizations: int = 20,
    ) -> Dict:
        """
        Run complete evaluation.

        Args:
            save_predictions: Save predictions to disk
            save_visualizations: Generate and save visualizations
            max_visualizations: Maximum number of visualizations to generate

        Returns:
            Dictionary with all results
        """
        print("Starting evaluation...")

        # Setup data
        self.datamodule.setup("test")
        test_loader = self.datamodule.test_dataloader()

        # Collect predictions and targets
        all_seg_preds = []
        all_seg_targets = []
        all_hazard_preds = []
        all_hazard_targets = []
        all_hazard_probs = []

        print(f"Evaluating on {len(test_loader)} batches...")

        for batch_idx, batch in enumerate(tqdm(test_loader)):
            # Move to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            # Forward pass
            outputs = self.model(batch["image"], temporal_mask=batch.get("temporal_mask"))

            # Segmentation predictions
            seg_preds = torch.argmax(outputs["segmentation"], dim=1)
            seg_targets = batch["mask"]

            all_seg_preds.append(seg_preds.cpu())
            all_seg_targets.append(seg_targets.cpu())

            # Hazard predictions (if available)
            if "hazard" in outputs and "hazard" in batch:
                hazard_output = outputs["hazard"]

                if self.model.hazard_head_config.get("output_type") == "binary":
                    hazard_probs = torch.softmax(hazard_output, dim=1)[:, 1]
                    hazard_preds = (hazard_probs > 0.5).long()

                    all_hazard_preds.append(hazard_preds.cpu())
                    all_hazard_probs.append(hazard_probs.cpu())
                    all_hazard_targets.append(batch["hazard"].cpu())

            # Save sample visualizations
            if save_visualizations and batch_idx < max_visualizations:
                self._save_visualization(batch, outputs, batch_idx)

        # Concatenate results
        all_seg_preds = torch.cat(all_seg_preds, dim=0).numpy()
        all_seg_targets = torch.cat(all_seg_targets, dim=0).numpy()

        # Compute segmentation metrics
        print("\nComputing segmentation metrics...")
        seg_metrics = self._compute_segmentation_metrics(all_seg_preds, all_seg_targets)
        self.results["segmentation"] = seg_metrics

        # Compute hazard metrics (if available)
        if all_hazard_preds:
            print("Computing hazard detection metrics...")
            all_hazard_preds = torch.cat(all_hazard_preds, dim=0).numpy()
            all_hazard_targets = torch.cat(all_hazard_targets, dim=0).numpy()
            all_hazard_probs = torch.cat(all_hazard_probs, dim=0).numpy()

            hazard_metrics = self._compute_hazard_metrics(
                all_hazard_preds,
                all_hazard_targets,
                all_hazard_probs,
            )
            self.results["hazard"] = hazard_metrics

        # Save results
        self._save_results()

        # Generate summary plots
        if save_visualizations:
            self._generate_summary_plots(all_seg_preds, all_seg_targets)

        print(f"\nEvaluation complete! Results saved to {self.save_dir}")

        return self.results

    def _compute_segmentation_metrics(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
    ) -> Dict:
        """
        Compute segmentation metrics.

        Args:
            preds: Predictions [N, H, W]
            targets: Targets [N, H, W]

        Returns:
            Dictionary with metrics
        """
        metrics = {}

        # Flatten arrays
        preds_flat = preds.flatten()
        targets_flat = targets.flatten()

        # Remove ignore index
        ignore_index = self.model.ignore_index
        valid_mask = targets_flat != ignore_index
        preds_flat = preds_flat[valid_mask]
        targets_flat = targets_flat[valid_mask]

        # Pixel accuracy
        pixel_acc = (preds_flat == targets_flat).mean()
        metrics["pixel_accuracy"] = float(pixel_acc)

        # Class-wise IoU
        num_classes = self.model.num_classes
        class_ious = []

        for cls in range(num_classes):
            pred_mask = (preds_flat == cls)
            target_mask = (targets_flat == cls)

            intersection = (pred_mask & target_mask).sum()
            union = (pred_mask | target_mask).sum()

            if union > 0:
                iou = intersection / union
            else:
                iou = float('nan')

            class_ious.append(float(iou))
            metrics[f"iou_class_{cls}"] = float(iou)

        # Mean IoU (excluding NaN)
        valid_ious = [iou for iou in class_ious if not np.isnan(iou)]
        mean_iou = np.mean(valid_ious) if valid_ious else 0.0
        metrics["mean_iou"] = float(mean_iou)

        # Confusion matrix
        cm = confusion_matrix(targets_flat, preds_flat, labels=list(range(num_classes)))
        metrics["confusion_matrix"] = cm.tolist()

        # Per-class precision and recall
        report = classification_report(
            targets_flat,
            preds_flat,
            labels=list(range(num_classes)),
            output_dict=True,
            zero_division=0,
        )
        metrics["classification_report"] = report

        return metrics

    def _compute_hazard_metrics(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        probs: np.ndarray,
    ) -> Dict:
        """
        Compute hazard detection metrics.

        Args:
            preds: Binary predictions [N]
            targets: Binary targets [N]
            probs: Prediction probabilities [N]

        Returns:
            Dictionary with metrics
        """
        metrics = {}

        # Basic metrics
        accuracy = (preds == targets).mean()
        metrics["accuracy"] = float(accuracy)

        # Classification report
        report = classification_report(
            targets,
            preds,
            labels=[0, 1],
            target_names=["No Hazard", "Hazard"],
            output_dict=True,
            zero_division=0,
        )
        metrics["classification_report"] = report

        # Aggregate metrics
        metrics["precision"] = float(report["Hazard"]["precision"])
        metrics["recall"] = float(report["Hazard"]["recall"])
        metrics["f1"] = float(report["Hazard"]["f1-score"])

        # AUC
        try:
            auc = roc_auc_score(targets, probs)
            metrics["auc"] = float(auc)
        except ValueError:
            metrics["auc"] = None

        # ROC curve
        fpr, tpr, thresholds = roc_curve(targets, probs)
        metrics["roc_curve"] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": thresholds.tolist(),
        }

        # Precision-Recall curve
        precision, recall, pr_thresholds = precision_recall_curve(targets, probs)
        metrics["pr_curve"] = {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": pr_thresholds.tolist(),
        }

        return metrics

    def _save_visualization(
        self,
        batch: Dict[str, torch.Tensor],
        outputs: Dict[str, torch.Tensor],
        batch_idx: int,
    ):
        """
        Save sample visualizations.

        Args:
            batch: Input batch
            outputs: Model outputs
            batch_idx: Batch index
        """
        # Take first sample from batch
        image = batch["image"][0].cpu()  # [T, C, H, W]
        mask_true = batch["mask"][0].cpu().numpy()  # [H, W]
        mask_pred = torch.argmax(outputs["segmentation"][0], dim=0).cpu().numpy()  # [H, W]

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Last image in time series
        last_image = image[-1, :3].permute(1, 2, 0).numpy()
        last_image = self._normalize_image(last_image)

        axes[0].imshow(last_image)
        axes[0].set_title(f"Input (t={image.shape[0]-1})")
        axes[0].axis("off")

        # Ground truth
        axes[1].imshow(mask_true, cmap="tab10", vmin=0, vmax=9)
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        # Prediction
        axes[2].imshow(mask_pred, cmap="tab10", vmin=0, vmax=9)
        axes[2].set_title("Prediction")
        axes[2].axis("off")

        plt.tight_layout()

        # Save
        viz_dir = self.save_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        plt.savefig(viz_dir / f"sample_{batch_idx:04d}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _generate_summary_plots(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
    ):
        """
        Generate summary plots.

        Args:
            preds: All predictions
            targets: All targets
        """
        plots_dir = self.save_dir / "plots"
        plots_dir.mkdir(exist_ok=True)

        # 1. Confusion matrix
        cm = self.results["segmentation"]["confusion_matrix"]
        cm = np.array(cm)

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            cbar_kws={"label": "Count"},
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(plots_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # 2. ROC curve (if hazard metrics available)
        if "hazard" in self.results and "roc_curve" in self.results["hazard"]:
            roc = self.results["hazard"]["roc_curve"]
            auc = self.results["hazard"]["auc"]

            fig, ax = plt.subplots(figsize=(8, 6))
            ax.plot(roc["fpr"], roc["tpr"], linewidth=2, label=f"AUC = {auc:.3f}")
            ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label="Random")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve - Hazard Detection")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plots_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        # 3. Precision-Recall curve
        if "hazard" in self.results and "pr_curve" in self.results["hazard"]:
            pr = self.results["hazard"]["pr_curve"]

            fig, ax = plt.subplots(figsize=(8, 6))
            ax.plot(pr["recall"], pr["precision"], linewidth=2)
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title("Precision-Recall Curve - Hazard Detection")
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plots_dir / "pr_curve.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    def _save_results(self):
        """Save results to JSON."""
        results_file = self.save_dir / "results.json"

        # Convert numpy arrays to lists for JSON serialization
        results_serializable = {}
        for key, value in self.results.items():
            if isinstance(value, dict):
                results_serializable[key] = self._make_serializable(value)
            else:
                results_serializable[key] = value

        with open(results_file, "w") as f:
            json.dump(results_serializable, f, indent=2)

        print(f"Results saved to {results_file}")

        # Print summary
        print("\n" + "=" * 80)
        print("Evaluation Results Summary")
        print("=" * 80)

        if "segmentation" in self.results:
            print("\nSegmentation Metrics:")
            print(f"  Mean IoU: {self.results['segmentation']['mean_iou']:.4f}")
            print(f"  Pixel Accuracy: {self.results['segmentation']['pixel_accuracy']:.4f}")

            for i in range(self.model.num_classes):
                iou = self.results['segmentation'].get(f'iou_class_{i}', 0.0)
                if not np.isnan(iou):
                    print(f"  Class {i} IoU: {iou:.4f}")

        if "hazard" in self.results:
            print("\nHazard Detection Metrics:")
            print(f"  F1 Score: {self.results['hazard']['f1']:.4f}")
            print(f"  Precision: {self.results['hazard']['precision']:.4f}")
            print(f"  Recall: {self.results['hazard']['recall']:.4f}")
            if self.results['hazard']['auc'] is not None:
                print(f"  AUC: {self.results['hazard']['auc']:.4f}")

        print("=" * 80)

    @staticmethod
    def _make_serializable(obj):
        """Convert object to JSON-serializable format."""
        if isinstance(obj, dict):
            return {k: Evaluator._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [Evaluator._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        else:
            return obj

    @staticmethod
    def _normalize_image(image: np.ndarray) -> np.ndarray:
        """Normalize image for visualization."""
        image = image.copy()
        # Clip extreme values
        p2, p98 = np.percentile(image, (2, 98))
        image = np.clip(image, p2, p98)
        # Normalize to [0, 1]
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        return image


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    """
    Main evaluation function.

    Args:
        cfg: Hydra configuration
    """
    # Check for checkpoint path
    if cfg.get("ckpt_path", None) is None:
        raise ValueError("Must specify ckpt_path for evaluation")

    ckpt_path = cfg.ckpt_path
    print(f"Loading model from: {ckpt_path}")

    # Load model
    model = TTISegModule.load_from_checkpoint(ckpt_path)
    model.eval()

    # Setup data module
    print("Setting up data module...")
    datamodule = TTISegDataModule(
        dataset_name=cfg.data.get("dataset", "pastis"),
        data_dir=cfg.data.get("data_dir", "data/raw/pastis"),
        batch_size=cfg.data.get("batch_size", 8),
        num_workers=cfg.data.get("num_workers", 4),
        num_frames=cfg.data.get("num_frames", None),
        sampling_strategy=cfg.data.get("sampling_strategy", "uniform"),
        compute_indices=cfg.data.get("compute_indices", None),
        normalize=cfg.data.get("normalize", "minmax"),
        pin_memory=True,
        persistent_workers=False,
    )

    # Setup evaluator
    save_dir = Path(cfg.get("save_dir", "outputs/evaluation"))
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")

    evaluator = Evaluator(
        model=model,
        datamodule=datamodule,
        save_dir=save_dir,
        device=device,
    )

    # Run evaluation
    results = evaluator.evaluate(
        save_predictions=cfg.get("save_predictions", False),
        save_visualizations=cfg.get("save_visualizations", True),
        max_visualizations=cfg.get("max_visualizations", 20),
    )


if __name__ == "__main__":
    main()

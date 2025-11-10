"""
Uncertainty Quantification for Segmentation

Implements methods for estimating prediction uncertainty:
1. Monte Carlo Dropout (epistemic uncertainty)
2. Deep Ensembles (model uncertainty)
3. Calibration metrics (reliability)

References:
- Gal & Ghahramani, "Dropout as a Bayesian Approximation" (2016)
- Lakshminarayanan et al., "Simple and Scalable Predictive Uncertainty" (2017)
- Kendall & Gal, "What Uncertainties Do We Need?" (2017)
"""

from typing import Dict, List, Tuple, Optional, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MonteCarloDropout(nn.Module):
    """
    Monte Carlo Dropout for uncertainty estimation.

    Uses dropout at test time with multiple forward passes
    to estimate epistemic (model) uncertainty.

    Example:
        >>> model = YourSegmentationModel()
        >>> mc_dropout = MonteCarloDropout(model, num_samples=20)
        >>> x = torch.rand(1, 3, 224, 224)
        >>> mean_pred, uncertainty = mc_dropout(x)
    """

    def __init__(
        self,
        model: nn.Module,
        num_samples: int = 20,
        dropout_rate: float = 0.2,
    ):
        """
        Initialize Monte Carlo Dropout.

        Args:
            model: Base model (must have dropout layers)
            num_samples: Number of MC samples
            dropout_rate: Dropout probability
        """
        super().__init__()

        self.model = model
        self.num_samples = num_samples
        self.dropout_rate = dropout_rate

        # Enable dropout during inference
        self._enable_dropout(model)

    def _enable_dropout(self, model: nn.Module):
        """Enable dropout at test time."""
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.train()  # Force training mode for dropout

    def forward(
        self,
        x: torch.Tensor,
        return_samples: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with MC dropout.

        Args:
            x: Input tensor [B, C, H, W]
            return_samples: Return all MC samples

        Returns:
            Tuple of (mean_prediction, uncertainty, samples)
            - mean_prediction: [B, num_classes, H, W]
            - uncertainty: [B, H, W] (predictive entropy)
            - samples: [num_samples, B, num_classes, H, W] (if return_samples=True)
        """
        # Collect predictions from multiple forward passes
        predictions = []

        for _ in range(self.num_samples):
            with torch.no_grad():
                pred = self.model(x)
                if isinstance(pred, dict):
                    pred = pred["segmentation"]  # Handle multi-task models
                predictions.append(pred)

        # Stack predictions
        predictions = torch.stack(predictions, dim=0)  # [num_samples, B, C, H, W]

        # Compute mean prediction
        mean_pred = predictions.mean(dim=0)  # [B, C, H, W]

        # Compute uncertainty as predictive entropy
        probs = F.softmax(predictions, dim=2)  # [num_samples, B, C, H, W]
        mean_probs = probs.mean(dim=0)  # [B, C, H, W]

        # Predictive entropy: -sum(p * log(p))
        uncertainty = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=1)  # [B, H, W]

        if return_samples:
            return mean_pred, uncertainty, predictions
        else:
            return mean_pred, uncertainty, None


class DeepEnsemble(nn.Module):
    """
    Deep Ensemble for uncertainty estimation.

    Trains multiple models with different initializations and
    computes ensemble predictions with uncertainty.

    Example:
        >>> models = [YourModel() for _ in range(5)]
        >>> ensemble = DeepEnsemble(models)
        >>> x = torch.rand(1, 3, 224, 224)
        >>> mean_pred, uncertainty = ensemble(x)
    """

    def __init__(
        self,
        models: List[nn.Module],
    ):
        """
        Initialize Deep Ensemble.

        Args:
            models: List of trained models
        """
        super().__init__()

        self.models = nn.ModuleList(models)
        self.num_models = len(models)

        # Set all models to eval mode
        for model in self.models:
            model.eval()

    def forward(
        self,
        x: torch.Tensor,
        return_individual: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through ensemble.

        Args:
            x: Input tensor [B, C, H, W]
            return_individual: Return individual model predictions

        Returns:
            Tuple of (mean_prediction, uncertainty, individual_preds)
        """
        predictions = []

        # Get predictions from each model
        for model in self.models:
            with torch.no_grad():
                pred = model(x)
                if isinstance(pred, dict):
                    pred = pred["segmentation"]
                predictions.append(pred)

        # Stack predictions
        predictions = torch.stack(predictions, dim=0)  # [num_models, B, C, H, W]

        # Mean prediction
        mean_pred = predictions.mean(dim=0)

        # Uncertainty as variance or entropy
        probs = F.softmax(predictions, dim=2)
        mean_probs = probs.mean(dim=0)

        # Total uncertainty (predictive entropy)
        total_uncertainty = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=1)

        # Aleatoric uncertainty (expected entropy)
        individual_entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=2)  # [num_models, B, H, W]
        aleatoric_uncertainty = individual_entropy.mean(dim=0)  # [B, H, W]

        # Epistemic uncertainty (variance of predictions)
        epistemic_uncertainty = total_uncertainty - aleatoric_uncertainty

        # Return total uncertainty by default
        uncertainty = total_uncertainty

        if return_individual:
            return mean_pred, uncertainty, predictions
        else:
            return mean_pred, uncertainty, None


class UncertaintyCalibration:
    """
    Calibration metrics for uncertainty quantification.

    Measures:
    - Expected Calibration Error (ECE)
    - Maximum Calibration Error (MCE)
    - Reliability diagrams
    """

    @staticmethod
    def expected_calibration_error(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        num_bins: int = 15,
    ) -> float:
        """
        Compute Expected Calibration Error.

        Args:
            predictions: Predicted probabilities [B, C, H, W]
            targets: Ground truth labels [B, H, W]
            num_bins: Number of confidence bins

        Returns:
            ECE score
        """
        probs = F.softmax(predictions, dim=1)
        confidences, predicted_labels = probs.max(dim=1)  # [B, H, W]

        # Flatten
        confidences = confidences.flatten()
        predicted_labels = predicted_labels.flatten()
        targets = targets.flatten()

        # Filter out ignore index
        mask = targets != -1
        confidences = confidences[mask]
        predicted_labels = predicted_labels[mask]
        targets = targets[mask]

        # Bin confidences
        bin_boundaries = torch.linspace(0, 1, num_bins + 1)
        ece = 0.0

        for i in range(num_bins):
            # Find samples in this bin
            in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])

            if in_bin.sum() > 0:
                # Accuracy in this bin
                accuracy = (predicted_labels[in_bin] == targets[in_bin]).float().mean()

                # Average confidence in this bin
                avg_confidence = confidences[in_bin].mean()

                # Weight by bin size
                bin_weight = in_bin.float().mean()

                # Add to ECE
                ece += bin_weight * abs(accuracy - avg_confidence)

        return ece.item()

    @staticmethod
    def reliability_diagram(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        num_bins: int = 15,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute data for reliability diagram.

        Args:
            predictions: Predicted probabilities [B, C, H, W]
            targets: Ground truth labels [B, H, W]
            num_bins: Number of bins

        Returns:
            Tuple of (bin_centers, accuracies, confidences)
        """
        probs = F.softmax(predictions, dim=1)
        confidences, predicted_labels = probs.max(dim=1)

        # Flatten
        confidences = confidences.flatten()
        predicted_labels = predicted_labels.flatten()
        targets = targets.flatten()

        # Filter ignore index
        mask = targets != -1
        confidences = confidences[mask].cpu().numpy()
        predicted_labels = predicted_labels[mask].cpu().numpy()
        targets = targets[mask].cpu().numpy()

        # Bin data
        bin_boundaries = np.linspace(0, 1, num_bins + 1)
        bin_centers = []
        bin_accuracies = []
        bin_confidences = []

        for i in range(num_bins):
            in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])

            if in_bin.sum() > 0:
                bin_centers.append((bin_boundaries[i] + bin_boundaries[i + 1]) / 2)
                bin_accuracies.append((predicted_labels[in_bin] == targets[in_bin]).mean())
                bin_confidences.append(confidences[in_bin].mean())

        return np.array(bin_centers), np.array(bin_accuracies), np.array(bin_confidences)


class UncertaintyAwareLoss(nn.Module):
    """
    Loss function that incorporates uncertainty.

    Combines task loss with uncertainty regularization.
    """

    def __init__(
        self,
        task_loss_fn: Callable,
        uncertainty_weight: float = 0.1,
    ):
        """
        Initialize uncertainty-aware loss.

        Args:
            task_loss_fn: Base task loss function
            uncertainty_weight: Weight for uncertainty regularization
        """
        super().__init__()

        self.task_loss_fn = task_loss_fn
        self.uncertainty_weight = uncertainty_weight

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        uncertainty: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute uncertainty-aware loss.

        Args:
            predictions: Model predictions [B, C, H, W]
            targets: Ground truth [B, H, W]
            uncertainty: Predicted uncertainty [B, H, W] (optional)

        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Task loss
        task_loss = self.task_loss_fn(predictions, targets)

        # Uncertainty regularization (encourage confident predictions on easy samples)
        if uncertainty is not None:
            # Penalize high uncertainty on correctly classified pixels
            probs = F.softmax(predictions, dim=1)
            pred_labels = probs.argmax(dim=1)
            correct_mask = (pred_labels == targets) & (targets != -1)

            # High uncertainty on correct predictions is bad
            uncertainty_reg = uncertainty[correct_mask].mean() if correct_mask.any() else 0.0

            total_loss = task_loss + self.uncertainty_weight * uncertainty_reg

            return total_loss, {
                "task_loss": task_loss.detach(),
                "uncertainty_reg": uncertainty_reg.detach() if isinstance(uncertainty_reg, torch.Tensor) else torch.tensor(0.0),
                "total_loss": total_loss.detach(),
            }
        else:
            return task_loss, {"task_loss": task_loss.detach()}


class TemperatureScaling(nn.Module):
    """
    Temperature scaling for calibrating confidence scores.

    Learns a single temperature parameter to rescale logits.

    Reference: Guo et al., "On Calibration of Modern Neural Networks" (2017)
    """

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Apply temperature scaling.

        Args:
            logits: Model logits [B, C, H, W]

        Returns:
            Scaled logits [B, C, H, W]
        """
        return logits / self.temperature

    def calibrate(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 50,
    ):
        """
        Learn temperature parameter on validation set.

        Args:
            logits: Validation logits [B, C, H, W]
            targets: Validation targets [B, H, W]
            lr: Learning rate
            max_iter: Maximum iterations
        """
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            scaled_logits = self.forward(logits)
            loss = F.cross_entropy(
                scaled_logits,
                targets,
                ignore_index=-1,
            )
            loss.backward()
            return loss

        optimizer.step(closure)
        print(f"Learned temperature: {self.temperature.item():.4f}")


class TestTimeAugmentation:
    """
    Test-Time Augmentation for uncertainty estimation.

    Apply multiple augmentations at test time and aggregate predictions.
    """

    def __init__(
        self,
        model: nn.Module,
        augmentations: List[Callable],
        num_augmentations: int = 5,
    ):
        """
        Initialize TTA.

        Args:
            model: Base model
            augmentations: List of augmentation functions
            num_augmentations: Number of augmentations to apply
        """
        self.model = model
        self.augmentations = augmentations
        self.num_augmentations = num_augmentations

    def __call__(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply TTA and return mean prediction with uncertainty.

        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            Tuple of (mean_prediction, uncertainty)
        """
        predictions = []

        # Original prediction
        with torch.no_grad():
            pred = self.model(x)
            if isinstance(pred, dict):
                pred = pred["segmentation"]
            predictions.append(pred)

        # Augmented predictions
        for aug_fn in self.augmentations[:self.num_augmentations - 1]:
            x_aug = aug_fn(x)

            with torch.no_grad():
                pred_aug = self.model(x_aug)
                if isinstance(pred_aug, dict):
                    pred_aug = pred_aug["segmentation"]

                # Reverse augmentation on prediction
                pred_aug = aug_fn.reverse(pred_aug)

                predictions.append(pred_aug)

        # Aggregate
        predictions = torch.stack(predictions, dim=0)
        mean_pred = predictions.mean(dim=0)

        # Uncertainty as variance
        probs = F.softmax(predictions, dim=2)
        mean_probs = probs.mean(dim=0)
        uncertainty = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=1)

        return mean_pred, uncertainty

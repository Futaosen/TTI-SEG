"""
Hazard prediction head for region-level outputs.

Produces non-spatial hazard predictions like:
- Overall hazard probability
- Hazard severity category
- Yield loss estimation
"""

from typing import Optional, Literal
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class HazardPredictionHead(nn.Module):
    """
    Base hazard prediction head for region-level predictions.

    Unlike segmentation (spatial output [B, C, H, W]), this produces
    global outputs [B, O] for entire regions.

    Use cases:
    - Track-M USDM drought categories (D0-D4)
    - Track-M yield loss regression
    - Time-to-event prediction

    Example:
        >>> head = HazardPredictionHead(
        ...     in_features=768,
        ...     output_type="binary",
        ...     num_outputs=2,
        ... )
        >>> features = torch.rand(4, 768, 14, 14)
        >>> predictions = head(features)
        >>> predictions.shape  # torch.Size([4, 2])
    """

    def __init__(
        self,
        in_features: int,
        output_type: Literal["binary", "multiclass", "regression"],
        num_outputs: int = 1,
        hidden_dims: Optional[list] = None,
        dropout_rate: float = 0.3,
        pooling_type: str = "avg",
        use_segmentation_input: bool = False,
    ):
        """
        Initialize hazard prediction head.

        Args:
            in_features: Feature dimension from encoder
            output_type: Type of prediction ("binary", "multiclass", "regression")
            num_outputs: Number of output values/classes
            hidden_dims: Hidden layer dimensions (e.g., [256, 128])
            dropout_rate: Dropout rate
            pooling_type: How to pool spatial features ("avg", "max", "both")
            use_segmentation_input: Use segmentation mask statistics as features
        """
        super().__init__()

        self.output_type = output_type
        self.pooling_type = pooling_type
        self.use_segmentation_input = use_segmentation_input

        # Compute input dimension after pooling
        if pooling_type == "both":
            pool_features = in_features * 2  # Concatenate avg and max
        else:
            pool_features = in_features

        # Add segmentation statistics features
        if use_segmentation_input:
            pool_features += 4  # hazard_fraction, max_prob, std, num_components

        # Default hidden layers
        if hidden_dims is None:
            hidden_dims = [256, 128]

        # Build MLP
        layers = []
        prev_dim = pool_features

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ])
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, num_outputs))

        self.mlp = nn.Sequential(*layers)

        logger.info(
            f"Initialized HazardPredictionHead: "
            f"type={output_type}, num_outputs={num_outputs}, "
            f"pooling={pooling_type}"
        )

    def forward(
        self,
        features: torch.Tensor,
        segmentation_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            features: Spatio-temporal features [B, D, H, W] or [B, D]
            segmentation_mask: Optional segmentation logits [B, num_classes, H, W]

        Returns:
            Predictions [B, num_outputs]
        """
        # Global pooling if spatial dimensions present
        if features.ndim == 4:
            pooled_features = self._global_pooling(features)
        else:
            pooled_features = features

        # Add segmentation statistics if available
        if self.use_segmentation_input and segmentation_mask is not None:
            seg_stats = self._compute_segmentation_stats(segmentation_mask)
            pooled_features = torch.cat([pooled_features, seg_stats], dim=1)

        # Predict
        output = self.mlp(pooled_features)

        return output

    def _global_pooling(self, features: torch.Tensor) -> torch.Tensor:
        """
        Pool spatial dimensions.

        Args:
            features: [B, D, H, W]

        Returns:
            [B, D] or [B, 2*D] if pooling_type="both"
        """
        if self.pooling_type == "avg":
            return features.mean(dim=[2, 3])
        elif self.pooling_type == "max":
            return features.flatten(2).max(dim=2)[0]
        elif self.pooling_type == "both":
            avg_pool = features.mean(dim=[2, 3])
            max_pool = features.flatten(2).max(dim=2)[0]
            return torch.cat([avg_pool, max_pool], dim=1)
        else:
            raise ValueError(f"Unknown pooling_type: {self.pooling_type}")

    def _compute_segmentation_stats(
        self, logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract statistics from segmentation logits.

        Args:
            logits: Segmentation logits [B, num_classes, H, W]

        Returns:
            Statistics vector [B, num_stats]
        """
        # Convert to probabilities
        probs = torch.softmax(logits, dim=1)

        # For binary, take hazard class (class 1)
        # For multi-class, could aggregate differently
        if probs.shape[1] == 2:
            hazard_probs = probs[:, 1]  # [B, H, W]
        else:
            # For multi-class, use max probability
            hazard_probs = probs.max(dim=1)[0]  # [B, H, W]

        # Compute statistics
        hazard_fraction = hazard_probs.mean(dim=[1, 2])  # [B]
        max_prob = hazard_probs.flatten(1).max(dim=1)[0]  # [B]
        std_prob = hazard_probs.flatten(1).std(dim=1)  # [B]

        # Approximate number of connected components
        # (simplified: count regions above threshold)
        threshold = 0.5
        binary_mask = (hazard_probs > threshold).float()
        num_regions = binary_mask.sum(dim=[1, 2]) / (binary_mask.sum(dim=[1, 2]).clamp(min=1))  # [B]

        # Stack statistics
        stats = torch.stack([
            hazard_fraction,
            max_prob,
            std_prob,
            num_regions,
        ], dim=1)  # [B, 4]

        return stats


class BinaryHazardHead(HazardPredictionHead):
    """
    Binary hazard classification head.

    Predicts whether hazard will occur or not.

    Example:
        >>> head = BinaryHazardHead(in_features=768)
        >>> features = torch.rand(4, 768, 14, 14)
        >>> logits = head(features)
        >>> logits.shape  # torch.Size([4, 2])
        >>> probs = torch.softmax(logits, dim=1)
        >>> hazard_prob = probs[:, 1]  # Probability of hazard
    """

    def __init__(self, in_features: int, **kwargs):
        """
        Initialize binary hazard head.

        Args:
            in_features: Feature dimension
            **kwargs: Additional arguments for HazardPredictionHead
        """
        super().__init__(
            in_features=in_features,
            output_type="binary",
            num_outputs=2,  # [no_hazard, hazard]
            **kwargs
        )


class RegressionHazardHead(HazardPredictionHead):
    """
    Regression hazard head.

    Predicts continuous values like yield loss percentage.

    Example:
        >>> head = RegressionHazardHead(in_features=768)
        >>> features = torch.rand(4, 768, 14, 14)
        >>> predictions = head(features)
        >>> predictions.shape  # torch.Size([4, 1])
        >>> yield_loss = predictions.squeeze(1)  # Predicted yield loss %
    """

    def __init__(self, in_features: int, **kwargs):
        """
        Initialize regression hazard head.

        Args:
            in_features: Feature dimension
            **kwargs: Additional arguments for HazardPredictionHead
        """
        super().__init__(
            in_features=in_features,
            output_type="regression",
            num_outputs=1,
            **kwargs
        )

    def forward(
        self,
        features: torch.Tensor,
        segmentation_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass (no activation for regression).

        Returns:
            Predictions [B, 1]
        """
        return super().forward(features, segmentation_mask)

"""
Segmentation head for pixel-level predictions.

Produces segmentation logits from decoded features.
"""

from typing import Optional
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class SegmentationHead(nn.Module):
    """
    Segmentation head for pixel-level classification.

    Takes decoded features and produces per-pixel class logits.

    Supports:
    - Binary segmentation (hazard/normal)
    - Multi-class segmentation (crop types)
    - Optional auxiliary deep supervision

    Example:
        >>> head = SegmentationHead(
        ...     in_channels=64,
        ...     num_classes=2,  # Binary: hazard or not
        ... )
        >>> features = torch.rand(2, 64, 224, 224)
        >>> logits = head(features)
        >>> logits.shape  # torch.Size([2, 2, 224, 224])
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_channels: Optional[int] = None,
        dropout_rate: float = 0.1,
        use_auxiliary: bool = False,
    ):
        """
        Initialize segmentation head.

        Args:
            in_channels: Input channels from decoder
            num_classes: Number of output classes
            hidden_channels: Hidden layer channels (None = same as in_channels)
            dropout_rate: Dropout rate before final conv
            use_auxiliary: Use auxiliary classifier (deep supervision)
        """
        super().__init__()

        self.num_classes = num_classes
        self.use_auxiliary = use_auxiliary

        if hidden_channels is None:
            hidden_channels = in_channels

        # Main segmentation branch
        self.segmentation = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(hidden_channels, num_classes, kernel_size=1),
        )

        # Optional auxiliary classifier (for deep supervision)
        if use_auxiliary:
            self.auxiliary = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels // 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(hidden_channels // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels // 2, num_classes, kernel_size=1),
            )

        logger.info(
            f"Initialized SegmentationHead: "
            f"in_channels={in_channels}, num_classes={num_classes}, "
            f"auxiliary={use_auxiliary}"
        )

    def forward(
        self,
        features: torch.Tensor,
        return_auxiliary: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            features: Decoded features [B, in_channels, H, W]
            return_auxiliary: Return auxiliary predictions if available

        Returns:
            Segmentation logits [B, num_classes, H, W]
            If return_auxiliary: (main_logits, aux_logits)
        """
        # Main prediction
        logits = self.segmentation(features)

        # Auxiliary prediction (if enabled and requested)
        if self.use_auxiliary and return_auxiliary and self.training:
            aux_logits = self.auxiliary(features)
            return logits, aux_logits

        return logits

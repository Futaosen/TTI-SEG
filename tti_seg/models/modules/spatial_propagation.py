"""
Spatial propagation module for enforcing spatial coherence.

Agricultural hazards affect contiguous regions (fields), not random pixels.
This module refines segmentation masks by spreading information to
neighboring pixels based on feature similarity.

From implementation plan:
"This module will model spatial coherence by spreading the influence
of an event to nearby pixels in a learned manner, enforcing that predicted
hazard regions are spatially coherent and aligned with actual boundaries."
"""

from typing import Optional, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class SimpleSpatialPropagation(nn.Module):
    """
    Spatial propagation using iterative dilated convolutions.

    Refines segmentation masks by propagating information across space
    in a learned manner. Similar to CRF-RNN but simpler and faster.

    Key idea:
    - Initial segmentation may have noisy, scattered predictions
    - Spatial propagation spreads hazard labels to similar neighbors
    - Result: smooth, field-aligned hazard regions

    Architecture:
        Input: Initial mask [B, 1, H, W] + Features [B, C, H, W]
           ↓
        Iteration 1: Dilated Conv (rate=1) → Refine local neighbors
           ↓
        Iteration 2: Dilated Conv (rate=2) → Spread to medium range
           ↓
        Iteration 3: Dilated Conv (rate=4) → Spread to long range
           ↓
        Output: Refined mask [B, 1, H, W]

    Example:
        >>> propagation = SimpleSpatialPropagation(
        ...     in_channels=64,
        ...     hidden_channels=32,
        ...     num_iterations=3,
        ... )
        >>> initial_mask = torch.rand(2, 1, 224, 224)
        >>> features = torch.rand(2, 64, 224, 224)
        >>> refined_mask = propagation(initial_mask, features)
        >>> refined_mask.shape  # torch.Size([2, 1, 224, 224])
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_iterations: int = 3,
        dilation_rates: Optional[List[int]] = None,
        use_attention: bool = True,
    ):
        """
        Initialize spatial propagation module.

        Args:
            in_channels: Channels from image features
            hidden_channels: Internal representation channels
            num_iterations: Number of propagation iterations
            dilation_rates: Dilation for each iteration (default: [1, 2, 4])
            use_attention: Use attention for feature-guided propagation
        """
        super().__init__()

        self.in_channels = in_channels
        self.num_iterations = num_iterations
        self.use_attention = use_attention

        # Default dilation rates: increasing dilation
        if dilation_rates is None:
            dilation_rates = [2 ** i for i in range(num_iterations)]  # [1, 2, 4, ...]
            dilation_rates = dilation_rates[:num_iterations]

        self.dilation_rates = dilation_rates

        # Feature embedding (reduce channels for efficiency)
        self.feature_embed = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )

        # Propagation layers (one per iteration)
        self.propagation_layers = nn.ModuleList([
            self._make_propagation_layer(hidden_channels, dilation=dilation_rates[i])
            for i in range(num_iterations)
        ])

        # Attention for feature-guided propagation
        if use_attention:
            self.attention_layers = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
                    nn.BatchNorm2d(hidden_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(hidden_channels, 1, kernel_size=1),
                    nn.Sigmoid(),
                )
                for _ in range(num_iterations)
            ])

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        logger.info(
            f"Initialized SimpleSpatialPropagation: "
            f"in_channels={in_channels}, hidden_channels={hidden_channels}, "
            f"iterations={num_iterations}, dilations={dilation_rates}"
        )

    def _make_propagation_layer(self, channels: int, dilation: int) -> nn.Module:
        """
        Create one propagation layer with dilated convolution.

        Args:
            channels: Number of channels
            dilation: Dilation rate

        Returns:
            Propagation layer
        """
        return nn.Sequential(
            nn.Conv2d(
                channels + 1,  # features + current mask
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        initial_mask: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Refine segmentation mask through spatial propagation.

        Args:
            initial_mask: Initial segmentation probabilities [B, 1, H, W]
                (typically output of sigmoid or softmax)
            features: Image features for guidance [B, C, H, W]

        Returns:
            Refined mask [B, 1, H, W]
        """
        B, C, H, W = features.shape

        # Embed features
        embedded_features = self.feature_embed(features)  # [B, hidden_channels, H, W]

        # Initialize refined mask
        current_mask = initial_mask

        # Iterative refinement
        for i in range(self.num_iterations):
            # Concatenate current mask with features
            combined = torch.cat([current_mask, embedded_features], dim=1)

            # Propagate with dilated convolution
            propagated = self.propagation_layers[i](combined)

            # Optional attention weighting (feature-guided)
            if self.use_attention:
                attention_weights = self.attention_layers[i](propagated)
                # Apply attention
                propagated = propagated * attention_weights

            # Project to mask space
            delta_mask = self.output_proj(propagated)

            # Update mask with residual connection
            current_mask = current_mask + 0.1 * (delta_mask - current_mask)

            # Keep in valid probability range
            current_mask = torch.clamp(current_mask, 0.0, 1.0)

        return current_mask


class AffinityPropagation(nn.Module):
    """
    Advanced spatial propagation using learned affinities.

    More sophisticated than SimpleSpatialPropagation but also more complex.
    Based on Spatial Propagation Network (SPN).

    Currently not implemented - placeholder for future enhancement.
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "AffinityPropagation not yet implemented. "
            "Use SimpleSpatialPropagation instead."
        )

    def forward(self, initial_mask, features):
        raise NotImplementedError

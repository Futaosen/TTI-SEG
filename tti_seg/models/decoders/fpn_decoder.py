"""
FPN-style decoder for semantic segmentation.

Adapted for Vision Transformer features where all multi-scale features
have the same spatial resolution but different semantic levels.
"""

from typing import Dict, List, Optional
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class FPNDecoder(nn.Module):
    """
    Feature Pyramid Network (FPN) decoder adapted for ViT features.

    Unlike traditional FPN which expects features at different spatial resolutions
    (e.g., H/4, H/8, H/16, H/32), ViT features are all at the same resolution
    (H/16 for patch_size=16) but represent different semantic levels.

    This decoder:
    1. Fuses multi-scale semantic features via lateral connections
    2. Progressively upsamples to original resolution
    3. Produces features for segmentation heads

    Architecture:
        feat_4 (block 12) [B, 768, 14, 14] ←┐ Most semantic
        feat_3 (block 9)  [B, 768, 14, 14] ←┤
        feat_2 (block 6)  [B, 768, 14, 14] ←┤ Lateral connections
        feat_1 (block 3)  [B, 768, 14, 14] ←┘ Most detailed
                ↓
        FPN Fusion: [B, 256, 14, 14]
                ↓
        Progressive Upsampling (4 stages):
        H/16 → H/8 → H/4 → H/2 → H (original resolution)
                ↓
        Output: [B, channels_out, H, W]

    Example:
        >>> decoder = FPNDecoder(
        ...     in_channels=[768, 768, 768, 768],
        ...     out_channels=64,
        ...     fpn_channels=256,
        ... )
        >>> features = {
        ...     'feat_1': torch.rand(2, 768, 14, 14),
        ...     'feat_2': torch.rand(2, 768, 14, 14),
        ...     'feat_3': torch.rand(2, 768, 14, 14),
        ...     'feat_4': torch.rand(2, 768, 14, 14),
        ... }
        >>> output = decoder(features)
        >>> output.shape  # torch.Size([2, 64, 224, 224])
    """

    def __init__(
        self,
        in_channels: List[int],
        out_channels: int = 64,
        fpn_channels: int = 256,
        num_upsampling_stages: int = 4,
        upsampling_method: str = "bilinear",
        use_batch_norm: bool = True,
        dropout_rate: float = 0.1,
    ):
        """
        Initialize FPN decoder.

        Args:
            in_channels: List of input channels for each scale [C1, C2, C3, C4]
                For ViT, typically all 768: [768, 768, 768, 768]
            out_channels: Output channels after upsampling (default: 64)
            fpn_channels: Intermediate channels for FPN fusion (default: 256)
            num_upsampling_stages: Number of 2× upsampling stages (default: 4 for 16× total)
            upsampling_method: "bilinear", "nearest", or "transpose"
            use_batch_norm: Use batch normalization in upsampling blocks
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.fpn_channels = fpn_channels
        self.num_upsampling_stages = num_upsampling_stages
        self.upsampling_method = upsampling_method

        # FPN lateral connections (reduce channels from 768 → fpn_channels)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, fpn_channels, kernel_size=1)
            for in_ch in in_channels
        ])

        # FPN fusion convs (smooth after addition)
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(fpn_channels) if use_batch_norm else nn.Identity(),
                nn.ReLU(inplace=True),
            )
            for _ in range(len(in_channels))
        ])

        # Progressive upsampling stages
        # Channel progression: fpn_channels → ... → out_channels
        upsampling_channels = self._compute_upsampling_channels(
            fpn_channels, out_channels, num_upsampling_stages
        )

        self.upsampling_blocks = nn.ModuleList()
        for i in range(num_upsampling_stages):
            in_ch = upsampling_channels[i]
            out_ch = upsampling_channels[i + 1]

            self.upsampling_blocks.append(
                UpsamplingBlock(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    upsample_factor=2,
                    method=upsampling_method,
                    use_batch_norm=use_batch_norm,
                    dropout_rate=dropout_rate if i == num_upsampling_stages - 1 else 0.0,
                )
            )

        logger.info(
            f"Initialized FPNDecoder: "
            f"in_channels={in_channels}, "
            f"fpn_channels={fpn_channels}, "
            f"out_channels={out_channels}, "
            f"upsampling_stages={num_upsampling_stages}"
        )

    def _compute_upsampling_channels(
        self, fpn_channels: int, out_channels: int, num_stages: int
    ) -> List[int]:
        """
        Compute channel progression for upsampling stages.

        Progressive reduction: fpn_channels → ... → out_channels

        Example: fpn_channels=256, out_channels=64, num_stages=4
            → [256, 256, 128, 64, 64]
        """
        if num_stages == 0:
            return [fpn_channels, out_channels]

        channels = [fpn_channels]

        # Geometric progression (roughly)
        for i in range(num_stages):
            # Reduce channels gradually
            ratio = (i + 1) / num_stages
            current_channels = int(fpn_channels * (1 - ratio * 0.75) + out_channels * ratio)
            # Round to nearest power-of-2-ish value
            current_channels = max(out_channels, (current_channels // 32) * 32)
            channels.append(current_channels)

        channels[-1] = out_channels  # Ensure final channels match

        return channels

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through FPN decoder.

        Args:
            features: Dict of multi-scale features from encoder
                {
                    'feat_1': [B, C, H', W'],  # Early features
                    'feat_2': [B, C, H', W'],  # Mid features
                    'feat_3': [B, C, H', W'],  # Mid features
                    'feat_4': [B, C, H', W'],  # Late features
                }

        Returns:
            Decoded features [B, out_channels, H, W]
        """
        # Extract features in order (1, 2, 3, 4)
        feature_list = [features[f'feat_{i+1}'] for i in range(len(self.in_channels))]

        # FPN Top-Down Pathway with Lateral Connections
        fpn_features = self._fpn_fusion(feature_list)

        # Progressive upsampling
        x = fpn_features
        for upsampling_block in self.upsampling_blocks:
            x = upsampling_block(x)

        return x

    def _fpn_fusion(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        FPN-style feature fusion with top-down pathway.

        Args:
            features: List of features [feat_1, feat_2, feat_3, feat_4]
                All at same spatial resolution but different semantic levels

        Returns:
            Fused features [B, fpn_channels, H, W]
        """
        # Apply lateral convolutions (reduce channels)
        laterals = [
            lateral_conv(feat)
            for lateral_conv, feat in zip(self.lateral_convs, features)
        ]

        # Top-down fusion
        # Start from most semantic (feat_4) and add information from lower levels
        fused = laterals[-1]  # Start from top (feat_4)

        for i in range(len(laterals) - 2, -1, -1):
            # Since spatial resolution is same, just add
            fused = fused + laterals[i]

            # Smooth with conv
            fused = self.fpn_convs[i](fused)

        return fused


class UpsamplingBlock(nn.Module):
    """
    Single upsampling block with refinement convolutions.

    Architecture:
        Input: [B, in_channels, H, W]
           ↓
        Upsample (2×): [B, in_channels, 2H, 2W]
           ↓
        Conv3×3 + BN + ReLU: [B, out_channels, 2H, 2W]
           ↓
        Optional Dropout
           ↓
        Output: [B, out_channels, 2H, 2W]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        upsample_factor: int = 2,
        method: str = "bilinear",
        use_batch_norm: bool = True,
        dropout_rate: float = 0.0,
    ):
        """
        Initialize upsampling block.

        Args:
            in_channels: Input channels
            out_channels: Output channels
            upsample_factor: Upsampling factor (typically 2)
            method: Upsampling method ("bilinear", "nearest", "transpose")
            use_batch_norm: Use batch normalization
            dropout_rate: Dropout rate (0 = no dropout)
        """
        super().__init__()

        self.upsample_factor = upsample_factor
        self.method = method

        # Upsampling layer
        if method == "transpose":
            self.upsample = nn.ConvTranspose2d(
                in_channels,
                in_channels,
                kernel_size=upsample_factor,
                stride=upsample_factor,
            )
        else:
            # Bilinear or nearest neighbor
            self.upsample = nn.Upsample(
                scale_factor=upsample_factor,
                mode=method,
                align_corners=False if method == "bilinear" else None,
            )

        # Refinement convolution
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=not use_batch_norm,
        )

        # Batch normalization
        self.bn = nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()

        # Activation
        self.relu = nn.ReLU(inplace=True)

        # Dropout
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features [B, in_channels, H, W]

        Returns:
            Upsampled features [B, out_channels, 2H, 2W]
        """
        # Upsample
        x = self.upsample(x)

        # Refine
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)

        return x


class SimpleDecoder(nn.Module):
    """
    Simple lightweight decoder (baseline).

    Just progressive upsampling without FPN fusion.
    Useful for ablation studies and fast prototyping.
    """

    def __init__(
        self,
        in_channels: int = 768,
        out_channels: int = 64,
        num_upsampling_stages: int = 4,
        upsampling_method: str = "bilinear",
        use_batch_norm: bool = True,
    ):
        """
        Initialize simple decoder.

        Args:
            in_channels: Input channels from encoder
            out_channels: Output channels
            num_upsampling_stages: Number of 2× upsampling stages
            upsampling_method: Upsampling method
            use_batch_norm: Use batch normalization
        """
        super().__init__()

        # Initial channel reduction
        self.input_conv = nn.Conv2d(in_channels, 256, kernel_size=1)

        # Progressive upsampling
        channels = [256, 256, 128, 64, out_channels][:num_upsampling_stages + 1]

        self.upsampling_blocks = nn.ModuleList([
            UpsamplingBlock(
                in_channels=channels[i],
                out_channels=channels[i + 1],
                upsample_factor=2,
                method=upsampling_method,
                use_batch_norm=use_batch_norm,
            )
            for i in range(num_upsampling_stages)
        ])

        logger.info(
            f"Initialized SimpleDecoder: "
            f"in_channels={in_channels}, out_channels={out_channels}"
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            features: Final encoder features [B, in_channels, H', W']
                Can also be dict - will use feat_4

        Returns:
            Decoded features [B, out_channels, H, W]
        """
        # Handle dict input (from temporal encoder)
        if isinstance(features, dict):
            features = features['feat_4']

        # Reduce channels
        x = self.input_conv(features)

        # Upsample
        for block in self.upsampling_blocks:
            x = block(x)

        return x

"""
Complete temporal encoder for multi-temporal satellite imagery.

Combines:
1. Pretrained backbone (Prithvi-EO/SatMAE/DINOv2) for spatial feature extraction
2. Temporal fusion module for aggregating features across time

Architecture:
    Input: [B, T, C, H, W]  - Batch, Time, Channels, Height, Width
           ↓
    Backbone (per-frame): [B, T, C, H, W] → [B, T, D, H', W']
           ↓
    Temporal Fusion: [B, T, D, H', W'] → [B, D, H', W']
           ↓
    Output: [B, D, H', W'] or Dict of multi-scale features

Example:
    >>> encoder = TemporalEncoder(
    ...     backbone="prithvi-eo",
    ...     in_channels=10,
    ...     fusion_type="transformer",
    ... )
    >>> x = torch.rand(2, 30, 10, 224, 224)  # [B, T, C, H, W]
    >>> features = encoder(x)  # Dict of multi-scale features
"""

from typing import Dict, Optional, Union, List
import logging

import torch
import torch.nn as nn

from tti_seg.models.backbones import PretrainedBackbone
from tti_seg.models.encoders.temporal_fusion import (
    TemporalTransformer,
    TemporalLSTM,
    TemporalAttention,
    TemporalPooling,
)

logger = logging.getLogger(__name__)


class TemporalEncoder(nn.Module):
    """
    Temporal encoder for multi-temporal satellite imagery.

    Processes multi-temporal input through:
    1. Per-frame spatial encoding (pretrained backbone)
    2. Temporal fusion across frames
    3. Optional multi-scale feature extraction

    Example:
        >>> # Basic usage
        >>> encoder = TemporalEncoder(
        ...     backbone="prithvi-eo",
        ...     in_channels=10,
        ...     fusion_type="transformer",
        ...     pretrained=True,
        ... )
        >>> x = torch.rand(2, 30, 10, 224, 224)
        >>> features = encoder(x)
        >>>
        >>> # With custom fusion config
        >>> encoder = TemporalEncoder(
        ...     backbone="prithvi-eo",
        ...     in_channels=10,
        ...     fusion_type="transformer",
        ...     fusion_config={
        ...         "num_heads": 12,
        ...         "num_layers": 6,
        ...         "dropout": 0.1,
        ...     },
        ... )
    """

    def __init__(
        self,
        backbone: str = "prithvi-eo",
        in_channels: int = 10,
        fusion_type: str = "transformer",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        num_trainable_blocks: int = 0,
        extract_intermediate_features: bool = True,
        feature_extraction_blocks: Optional[List[int]] = None,
        fusion_config: Optional[Dict] = None,
        img_size: int = 224,
        use_gradient_checkpointing: bool = False,
    ):
        """
        Initialize Temporal Encoder.

        Args:
            backbone: Backbone model name ("prithvi-eo", "satmae", "dinov2")
            in_channels: Number of input channels per frame
            fusion_type: Temporal fusion type ("transformer", "lstm", "attention", "pooling")
            pretrained: Load pretrained backbone weights
            freeze_backbone: Freeze all backbone parameters
            num_trainable_blocks: Number of trainable backbone blocks (if not frozen)
            extract_intermediate_features: Extract multi-scale features
            feature_extraction_blocks: Which blocks to extract from
            fusion_config: Configuration dict for fusion module
            img_size: Input image size
            use_gradient_checkpointing: Enable gradient checkpointing for memory efficiency
        """
        super().__init__()

        self.backbone_name = backbone
        self.in_channels = in_channels
        self.fusion_type = fusion_type
        self.extract_intermediate_features = extract_intermediate_features
        self.img_size = img_size

        # Build backbone
        logger.info(f"Building temporal encoder with {backbone} backbone...")

        self.backbone = PretrainedBackbone(
            model_name=backbone,
            pretrained=pretrained,
            in_channels=in_channels,
            freeze_backbone=freeze_backbone,
            num_trainable_blocks=num_trainable_blocks,
            extract_intermediate_features=extract_intermediate_features,
            feature_extraction_blocks=feature_extraction_blocks,
            img_size=img_size,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )

        # Get feature dimensions from backbone
        self.embed_dim = self.backbone.embed_dim
        self.feature_dims = self.backbone.get_feature_dims()

        # Build temporal fusion modules
        # If multi-scale, create fusion module for each scale
        if extract_intermediate_features:
            self.temporal_fusion = nn.ModuleDict()

            for scale_name in self.feature_dims.keys():
                fusion_module = self._build_fusion_module(
                    embed_dim=self.feature_dims[scale_name],
                    fusion_config=fusion_config,
                )
                self.temporal_fusion[scale_name] = fusion_module

        else:
            # Single fusion module for final features
            self.temporal_fusion = self._build_fusion_module(
                embed_dim=self.embed_dim,
                fusion_config=fusion_config,
            )

        logger.info(
            f"Temporal encoder initialized: "
            f"backbone={backbone}, fusion={fusion_type}, "
            f"multi_scale={extract_intermediate_features}, "
            f"embed_dim={self.embed_dim}"
        )

    def _build_fusion_module(
        self,
        embed_dim: int,
        fusion_config: Optional[Dict] = None,
    ) -> nn.Module:
        """Build temporal fusion module."""
        fusion_config = fusion_config or {}

        if self.fusion_type == "transformer":
            return TemporalTransformer(
                embed_dim=embed_dim,
                num_heads=fusion_config.get("num_heads", 8),
                num_layers=fusion_config.get("num_layers", 4),
                mlp_ratio=fusion_config.get("mlp_ratio", 4.0),
                dropout=fusion_config.get("dropout", 0.1),
                use_positional_encoding=fusion_config.get("use_positional_encoding", True),
                max_seq_len=fusion_config.get("max_seq_len", 50),
            )

        elif self.fusion_type == "lstm":
            return TemporalLSTM(
                embed_dim=embed_dim,
                hidden_dim=fusion_config.get("hidden_dim", None),
                num_layers=fusion_config.get("num_layers", 2),
                bidirectional=fusion_config.get("bidirectional", True),
                dropout=fusion_config.get("dropout", 0.1),
            )

        elif self.fusion_type == "attention":
            return TemporalAttention(
                embed_dim=embed_dim,
                num_heads=fusion_config.get("num_heads", 8),
                dropout=fusion_config.get("dropout", 0.1),
                use_positional_encoding=fusion_config.get("use_positional_encoding", True),
                max_seq_len=fusion_config.get("max_seq_len", 50),
            )

        elif self.fusion_type == "pooling":
            return TemporalPooling(
                mode=fusion_config.get("mode", "mean"),
                use_learned_weights=fusion_config.get("use_learned_weights", False),
                num_timesteps=fusion_config.get("num_timesteps", None),
            )

        else:
            raise ValueError(
                f"Unknown fusion type: {self.fusion_type}. "
                f"Choose from ['transformer', 'lstm', 'attention', 'pooling']"
            )

    def forward(
        self,
        x: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through temporal encoder.

        Args:
            x: Input tensor [B, T, C, H, W]
                - B: Batch size
                - T: Number of timesteps
                - C: Number of channels
                - H, W: Spatial dimensions
            temporal_mask: Optional mask for invalid timesteps [B, T]
                (True = masked out, e.g., cloudy frames)

        Returns:
            If extract_intermediate_features=True:
                Dict of multi-scale features:
                    - feat_1: [B, D, H/4, W/4]
                    - feat_2: [B, D, H/8, W/8]
                    - feat_3: [B, D, H/16, W/16]
                    - feat_4: [B, D, H/32, W/32]
            Else:
                Final features [B, D, H', W']
        """
        B, T, C, H, W = x.shape

        # Extract spatial features for each frame
        if self.extract_intermediate_features:
            # Multi-scale extraction
            all_features = self._extract_multiscale_features(x)

            # Apply temporal fusion to each scale
            fused_features = {}
            for scale_name, features in all_features.items():
                # features: [B, T, D, H', W']
                fused = self.temporal_fusion[scale_name](features, mask=temporal_mask)
                fused_features[scale_name] = fused

            return fused_features

        else:
            # Single-scale extraction
            features = self._extract_features(x)  # [B, T, D, H', W']

            # Apply temporal fusion
            fused = self.temporal_fusion(features, mask=temporal_mask)  # [B, D, H', W']

            return fused

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features for all frames.

        Args:
            x: Input [B, T, C, H, W]

        Returns:
            Features [B, T, D, H', W']
        """
        B, T, C, H, W = x.shape

        # Reshape for batch processing: [B, T, C, H, W] -> [B*T, C, H, W]
        x = x.reshape(B * T, C, H, W)

        # Extract features through backbone
        features = self.backbone(x, return_features_only=True)  # [B*T, D, H', W']

        # Reshape back: [B*T, D, H', W'] -> [B, T, D, H', W']
        _, D, H_out, W_out = features.shape
        features = features.reshape(B, T, D, H_out, W_out)

        return features

    def _extract_multiscale_features(
        self, x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale features for all frames.

        Args:
            x: Input [B, T, C, H, W]

        Returns:
            Dict of features at multiple scales, each [B, T, D, H', W']
        """
        B, T, C, H, W = x.shape

        # Reshape for batch processing
        x = x.reshape(B * T, C, H, W)

        # Extract multi-scale features through backbone
        features_dict = self.backbone(x)  # Dict of [B*T, D, H', W']

        # Reshape each scale back to include temporal dimension
        multiscale_features = {}
        for scale_name, features in features_dict.items():
            _, D, H_out, W_out = features.shape
            features = features.reshape(B, T, D, H_out, W_out)
            multiscale_features[scale_name] = features

        return multiscale_features

    def get_feature_dims(self) -> Union[int, Dict[str, int]]:
        """
        Get output feature dimensions.

        Returns:
            If multi-scale: Dict of feature dimensions for each scale
            Else: Single feature dimension
        """
        if self.extract_intermediate_features:
            return self.feature_dims
        else:
            return self.embed_dim

    def get_num_params(self, trainable_only: bool = False) -> int:
        """Get number of parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.parameters())

    def get_model_summary(self) -> Dict:
        """
        Get model summary with architecture details.

        Returns:
            Dict with model information
        """
        total_params = self.get_num_params(trainable_only=False)
        trainable_params = self.get_num_params(trainable_only=True)

        summary = {
            "backbone": self.backbone_name,
            "fusion_type": self.fusion_type,
            "in_channels": self.in_channels,
            "embed_dim": self.embed_dim,
            "multi_scale": self.extract_intermediate_features,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": total_params - trainable_params,
            "param_ratio": f"{trainable_params / total_params:.1%}",
        }

        if self.extract_intermediate_features:
            summary["feature_dims"] = self.feature_dims

        return summary

    def freeze_backbone(self):
        """Freeze backbone parameters (keep fusion trainable)."""
        self.backbone._freeze_backbone()
        logger.info("Froze backbone, keeping temporal fusion trainable")

    def unfreeze_backbone(self, num_blocks: int = -1):
        """
        Unfreeze backbone parameters.

        Args:
            num_blocks: Number of blocks to unfreeze (-1 = all)
        """
        self.backbone.unfreeze_backbone(num_blocks=num_blocks)


def create_temporal_encoder(config: Dict) -> TemporalEncoder:
    """
    Create temporal encoder from configuration dict.

    This is a factory function for easy instantiation from config files.

    Args:
        config: Configuration dictionary with encoder parameters

    Returns:
        TemporalEncoder instance

    Example:
        >>> config = {
        ...     "backbone": "prithvi-eo",
        ...     "in_channels": 10,
        ...     "fusion_type": "transformer",
        ...     "pretrained": True,
        ...     "fusion_config": {
        ...         "num_heads": 12,
        ...         "num_layers": 6,
        ...     },
        ... }
        >>> encoder = create_temporal_encoder(config)
    """
    return TemporalEncoder(**config)

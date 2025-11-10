"""
DINOv2 Backbone Adapter

Adapts Meta's DINOv2 for satellite imagery.

Original model:
- Trained on natural images (ImageNet-22k)
- RGB only (3 channels)
- Self-supervised learning (DINO method)
- ViT-Large architecture with register tokens

Paper: "DINOv2: Learning Robust Visual Features without Supervision"
URL: https://arxiv.org/abs/2304.07193
HuggingFace: https://huggingface.co/facebook/dinov2-large

Note: DINOv2 was trained on natural images, not satellite imagery.
We adapt it for multi-spectral data by:
1. Averaging RGB weights across spectral channels
2. Fine-tuning on satellite data
"""

from typing import Dict, Optional, List
import logging

import torch
import torch.nn as nn
import timm
from einops import rearrange

from tti_seg.models.backbones.pretrained_utils import (
    load_pretrained_backbone,
    get_pretrained_config,
)

logger = logging.getLogger(__name__)


class DINOv2Backbone(nn.Module):
    """
    DINOv2 Vision Transformer backbone.

    Adapts DINOv2 ViT-Large for multi-spectral satellite imagery.

    Architecture:
    - Vision Transformer Large (ViT-L/14)
    - 24 layers, 1024 dim, 16 heads
    - Patch size: 14×14
    - Register tokens for improved feature quality

    Input adaptation:
    - DINOv2: 3 bands (RGB)
    - PASTIS: 10 bands (Sentinel-2)
    - We adapt by averaging RGB weights and replicating

    Trade-off:
    - Pros: Strong visual features from massive natural image pretraining
    - Cons: Domain shift from natural → satellite imagery
    - Requires more fine-tuning than Prithvi/SatMAE

    Example:
        >>> backbone = DINOv2Backbone(
        ...     in_channels=10,
        ...     pretrained=True,
        ... )
        >>> x = torch.rand(2, 10, 224, 224)
        >>> features = backbone(x)
        >>> features["layer_6"].shape  # torch.Size([2, 1024, 16, 16])
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 224,
        patch_size: int = 14,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        pretrained: bool = True,
        pretrained_path: Optional[str] = None,
        output_layers: Optional[List[int]] = None,
        freeze: bool = False,
        use_registers: bool = True,
    ):
        """
        Initialize DINOv2 backbone.

        Args:
            in_channels: Number of input channels
            image_size: Input image size
            patch_size: Patch size for ViT
            embed_dim: Embedding dimension
            depth: Number of transformer blocks
            num_heads: Number of attention heads
            mlp_ratio: MLP expansion ratio
            pretrained: Load pretrained weights
            pretrained_path: Path to pretrained weights (if None, download)
            output_layers: Layers to output features from (default: [6, 12, 18, 24])
            freeze: Freeze backbone weights
            use_registers: Use register tokens (DINOv2 feature)
        """
        super().__init__()

        self.in_channels = in_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.pretrained = pretrained
        self.use_registers = use_registers

        # Default output layers
        if output_layers is None:
            output_layers = [6, 12, 18, depth]
        self.output_layers = output_layers

        # Calculate spatial dimensions
        self.num_patches_per_side = image_size // patch_size
        self.num_patches = self.num_patches_per_side ** 2

        # Build ViT model
        self.model = self._build_vit(
            in_channels=in_channels,
            image_size=image_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )

        # Load pretrained weights
        if pretrained:
            self._load_pretrained(pretrained_path)

        # Freeze if requested
        if freeze:
            self._freeze()

        logger.info(
            f"Initialized DINOv2Backbone: "
            f"in_channels={in_channels}, embed_dim={embed_dim}, "
            f"depth={depth}, pretrained={pretrained}"
        )

    def _build_vit(
        self,
        in_channels: int,
        image_size: int,
        patch_size: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
    ) -> nn.Module:
        """Build Vision Transformer Large using timm."""
        # Use ViT-Large with patch size 14
        model = timm.create_model(
            "vit_large_patch14_dinov2.lvd142m",  # DINOv2 variant
            pretrained=False,  # We'll load manually
            num_classes=0,
            global_pool="",
            img_size=image_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            in_chans=in_channels,
        )

        return model

    def _load_pretrained(self, pretrained_path: Optional[str] = None):
        """Load pretrained DINOv2 weights."""
        logger.info("Loading DINOv2 pretrained weights...")

        try:
            _, loading_info = load_pretrained_backbone(
                backbone_name="dinov2",
                model=self.model,
                target_in_channels=self.in_channels,
                weights_path=pretrained_path,
                strict=False,
            )

            logger.info(
                f"Loaded pretrained weights: "
                f"{loading_info['num_loaded']} parameters"
            )

        except Exception as e:
            logger.warning(
                f"Failed to load pretrained weights: {e}\n"
                f"Training from scratch..."
            )

    def _freeze(self):
        """Freeze all backbone parameters."""
        for param in self.parameters():
            param.requires_grad = False
        logger.info("DINOv2 backbone frozen")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through DINOv2 backbone.

        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            Dictionary with multi-scale features:
            {
                "layer_6": [B, 1024, H/14, W/14],
                "layer_12": [B, 1024, H/14, W/14],
                "layer_18": [B, 1024, H/14, W/14],
                "layer_24": [B, 1024, H/14, W/14],
            }
        """
        B, C, H, W = x.shape

        # Patch embedding
        x = self.model.patch_embed(x)  # [B, num_patches, embed_dim]

        # Add positional embedding
        if hasattr(self.model, "pos_embed"):
            x = x + self.model.pos_embed

        # Add CLS token if present
        if hasattr(self.model, "cls_token"):
            cls_token = self.model.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_token, x], dim=1)

        # Add register tokens (DINOv2 feature)
        if self.use_registers and hasattr(self.model, "register_tokens"):
            register_tokens = self.model.register_tokens.expand(B, -1, -1)
            x = torch.cat([x, register_tokens], dim=1)
            num_extra_tokens = 1 + self.model.register_tokens.shape[1]  # CLS + registers
        elif hasattr(self.model, "cls_token"):
            num_extra_tokens = 1
        else:
            num_extra_tokens = 0

        # Apply dropout
        x = self.model.pos_drop(x)

        # Pass through transformer blocks and collect features
        features = {}

        for i, block in enumerate(self.model.blocks):
            x = block(x)

            # Collect output from specified layers
            layer_idx = i + 1
            if layer_idx in self.output_layers:
                # Remove CLS and register tokens
                if num_extra_tokens > 0:
                    x_no_extra = x[:, num_extra_tokens:]
                else:
                    x_no_extra = x

                # Reshape to spatial format
                x_spatial = rearrange(
                    x_no_extra,
                    "b (h w) c -> b c h w",
                    h=self.num_patches_per_side,
                    w=self.num_patches_per_side,
                )

                features[f"layer_{layer_idx}"] = x_spatial

        # Apply final norm
        x = self.model.norm(x)

        # Add final features if not already added
        if self.depth in self.output_layers and f"layer_{self.depth}" not in features:
            if num_extra_tokens > 0:
                x_no_extra = x[:, num_extra_tokens:]
            else:
                x_no_extra = x

            x_spatial = rearrange(
                x_no_extra,
                "b (h w) c -> b c h w",
                h=self.num_patches_per_side,
                w=self.num_patches_per_side,
            )
            features[f"layer_{self.depth}"] = x_spatial

        return features

    def get_feature_dims(self) -> Dict[str, int]:
        """Get feature dimensions for each output layer."""
        return {f"layer_{i}": self.embed_dim for i in self.output_layers}

    def get_feature_resolutions(self) -> Dict[str, int]:
        """Get spatial resolution (downsampling factor) for each layer."""
        downsample_factor = self.patch_size
        return {f"layer_{i}": downsample_factor for i in self.output_layers}


def create_dinov2_backbone(
    in_channels: int = 10,
    pretrained: bool = True,
    freeze: bool = False,
    **kwargs
) -> DINOv2Backbone:
    """
    Create DINOv2 backbone with default config.

    Args:
        in_channels: Number of input channels
        pretrained: Load pretrained weights
        freeze: Freeze backbone
        **kwargs: Additional arguments

    Returns:
        DINOv2Backbone instance
    """
    config = get_pretrained_config("dinov2")

    return DINOv2Backbone(
        in_channels=in_channels,
        image_size=config["image_size"],
        patch_size=config["patch_size"],
        embed_dim=config["embed_dim"],
        depth=config["depth"],
        num_heads=config["num_heads"],
        pretrained=pretrained,
        freeze=freeze,
        **kwargs
    )
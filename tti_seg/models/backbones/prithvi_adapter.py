"""
Prithvi-EO Backbone Adapter

Adapts NASA/IBM's Prithvi-100M foundation model for TTI-Seg.

Original model:
- Trained on HLS (Harmonized Landsat-Sentinel) data
- 6 bands: Blue, Green, Red, NIR, SWIR1, SWIR2
- Temporal Masked Autoencoder (MAE) pretraining
- 100M parameters

Paper: "Foundation Models for Generalist Geospatial AI"
URL: https://arxiv.org/abs/2310.18660
HuggingFace: https://huggingface.co/ibm-nasa-geospatial/Prithvi-100M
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


class PrithviBackbone(nn.Module):
    """
    Prithvi-EO Vision Transformer backbone.

    Adapts Prithvi-100M for multi-temporal crop monitoring.

    Architecture:
    - Vision Transformer (ViT-B/16)
    - 12 layers, 768 dim, 12 heads
    - Patch size: 16×16
    - Pretrained on HLS temporal data

    Input adaptation:
    - Prithvi: 6 bands (Blue, Green, Red, NIR, SWIR1, SWIR2)
    - PASTIS: 10 bands (Sentinel-2)
    - We adapt the input projection layer

    Example:
        >>> backbone = PrithviBackbone(
        ...     in_channels=10,
        ...     pretrained=True,
        ... )
        >>> x = torch.rand(2, 10, 224, 224)
        >>> features = backbone(x)
        >>> features["layer_3"].shape  # torch.Size([2, 768, 14, 14])
    """

    def __init__(
        self,
        in_channels: int = 6,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        pretrained: bool = True,
        pretrained_path: Optional[str] = None,
        output_layers: Optional[List[int]] = None,
        freeze: bool = False,
    ):
        """
        Initialize Prithvi backbone.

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
            output_layers: Layers to output features from (default: [3, 6, 9, 12])
            freeze: Freeze backbone weights
        """
        super().__init__()

        self.in_channels = in_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.pretrained = pretrained

        # Default output layers (extract multi-scale features)
        if output_layers is None:
            output_layers = [3, 6, 9, depth]  # Quarter, half, 3/4, full depth
        self.output_layers = output_layers

        # Calculate spatial dimensions
        self.num_patches_per_side = image_size // patch_size
        self.num_patches = self.num_patches_per_side ** 2

        # Build ViT model using timm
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
            f"Initialized PrithviBackbone: "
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
        """
        Build Vision Transformer using timm.

        Args:
            in_channels: Number of input channels
            image_size: Image size
            patch_size: Patch size
            embed_dim: Embedding dimension
            depth: Number of blocks
            num_heads: Number of heads
            mlp_ratio: MLP ratio

        Returns:
            ViT model
        """
        # Use timm's ViT implementation
        model = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,  # We'll load Prithvi weights manually
            num_classes=0,  # No classification head
            global_pool="",  # No pooling (keep spatial dimensions)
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
        """
        Load pretrained Prithvi weights.

        Args:
            pretrained_path: Path to weights (if None, download)
        """
        logger.info("Loading Prithvi-EO pretrained weights...")

        try:
            _, loading_info = load_pretrained_backbone(
                backbone_name="prithvi",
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
        logger.info("Prithvi backbone frozen")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through Prithvi backbone.

        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            Dictionary with multi-scale features:
            {
                "layer_3": [B, embed_dim, H/16, W/16],
                "layer_6": [B, embed_dim, H/16, W/16],
                "layer_9": [B, embed_dim, H/16, W/16],
                "layer_12": [B, embed_dim, H/16, W/16],
            }

        Note: All ViT features have same spatial resolution but different
        semantic levels. The FPN decoder handles this.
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

        # Apply dropout
        x = self.model.pos_drop(x)

        # Pass through transformer blocks and collect features
        features = {}

        for i, block in enumerate(self.model.blocks):
            x = block(x)

            # Collect output from specified layers
            layer_idx = i + 1
            if layer_idx in self.output_layers:
                # Remove CLS token if present
                if hasattr(self.model, "cls_token"):
                    x_no_cls = x[:, 1:]
                else:
                    x_no_cls = x

                # Reshape to spatial format [B, embed_dim, H', W']
                x_spatial = rearrange(
                    x_no_cls,
                    "b (h w) c -> b c h w",
                    h=self.num_patches_per_side,
                    w=self.num_patches_per_side,
                )

                features[f"layer_{layer_idx}"] = x_spatial

        # Apply final norm
        x = self.model.norm(x)

        # Add final features if not already added
        if self.depth in self.output_layers and f"layer_{self.depth}" not in features:
            if hasattr(self.model, "cls_token"):
                x_no_cls = x[:, 1:]
            else:
                x_no_cls = x

            x_spatial = rearrange(
                x_no_cls,
                "b (h w) c -> b c h w",
                h=self.num_patches_per_side,
                w=self.num_patches_per_side,
            )
            features[f"layer_{self.depth}"] = x_spatial

        return features

    def get_feature_dims(self) -> Dict[str, int]:
        """
        Get feature dimensions for each output layer.

        Returns:
            Dictionary mapping layer names to feature dimensions
        """
        return {f"layer_{i}": self.embed_dim for i in self.output_layers}

    def get_feature_resolutions(self) -> Dict[str, int]:
        """
        Get spatial resolution (downsampling factor) for each layer.

        Returns:
            Dictionary mapping layer names to downsampling factors
        """
        # All ViT features have same resolution (H/patch_size)
        downsample_factor = self.patch_size
        return {f"layer_{i}": downsample_factor for i in self.output_layers}


# Convenience function for creating Prithvi backbone
def create_prithvi_backbone(
    in_channels: int = 10,
    pretrained: bool = True,
    freeze: bool = False,
    **kwargs
) -> PrithviBackbone:
    """
    Create Prithvi-EO backbone with default config.

    Args:
        in_channels: Number of input channels
        pretrained: Load pretrained weights
        freeze: Freeze backbone
        **kwargs: Additional arguments for PrithviBackbone

    Returns:
        PrithviBackbone instance
    """
    config = get_pretrained_config("prithvi")

    return PrithviBackbone(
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

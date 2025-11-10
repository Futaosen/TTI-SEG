"""
Pretrained backbone wrapper for satellite imagery.

Supports:
- Prithvi-EO (IBM-NASA geospatial ViT)
- SatMAE (Stanford satellite MAE)
- DINOv2 (Meta universal ViT)
"""

from typing import Dict, List, Optional, Union, Tuple
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class PretrainedBackbone(nn.Module):
    """
    Wrapper for pretrained vision backbones with satellite imagery adaptations.

    This module handles:
    - Loading pretrained weights from HuggingFace
    - Adapting input channels (1-14 bands)
    - Extracting multi-scale features from ViT blocks
    - Layer freezing for transfer learning
    - Position embedding interpolation for different image sizes

    Supported backbones:
    - prithvi-eo: IBM-NASA Prithvi-100M (geospatial ViT)
    - satmae: SustainLab SatMAE (satellite MAE)
    - dinov2: Meta DINOv2 (universal ViT)

    Example:
        >>> backbone = PretrainedBackbone(
        ...     model_name="prithvi-eo",
        ...     in_channels=10,
        ...     freeze_backbone=False,
        ...     num_trainable_blocks=4,
        ... )
        >>> x = torch.rand(2, 10, 224, 224)
        >>> features = backbone(x)
        >>> # features: Dict with keys ['feat_1', 'feat_2', 'feat_3', 'feat_4']
    """

    # Model specifications
    MODEL_SPECS = {
        "prithvi-eo": {
            "hf_model_id": "ibm-nasa-geospatial/Prithvi-100M",
            "backbone_channels": 6,  # Expected input channels
            "embed_dim": 768,
            "num_heads": 12,
            "depth": 12,
            "patch_size": 16,
            "img_size": 224,
        },
        "satmae": {
            "hf_model_id": "sustainlab/SatMAE-ViT-L",
            "backbone_channels": 3,  # RGB
            "embed_dim": 1024,
            "num_heads": 16,
            "depth": 24,
            "patch_size": 16,
            "img_size": 224,
        },
        "dinov2": {
            "hf_model_id": "facebook/dinov2-large",
            "backbone_channels": 3,  # RGB
            "embed_dim": 1024,
            "num_heads": 16,
            "depth": 24,
            "patch_size": 14,
            "img_size": 518,
        },
    }

    def __init__(
        self,
        model_name: str = "prithvi-eo",
        pretrained: bool = True,
        in_channels: int = 10,
        freeze_backbone: bool = False,
        num_trainable_blocks: int = 0,
        extract_intermediate_features: bool = True,
        feature_extraction_blocks: Optional[List[int]] = None,
        img_size: int = 224,
        use_gradient_checkpointing: bool = False,
        **kwargs,
    ):
        """
        Initialize pretrained backbone.

        Args:
            model_name: One of ['prithvi-eo', 'satmae', 'dinov2']
            pretrained: Load pretrained weights
            in_channels: Number of input channels (1-14 for satellite)
            freeze_backbone: Freeze all backbone parameters
            num_trainable_blocks: If freeze_backbone=False, train last N blocks
            extract_intermediate_features: Extract multi-scale features
            feature_extraction_blocks: Which blocks to extract from
                Default: [3, 6, 9, 12] for 12-layer models
            img_size: Input image size
            use_gradient_checkpointing: Enable gradient checkpointing to save memory
        """
        super().__init__()

        if model_name not in self.MODEL_SPECS:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Choose from {list(self.MODEL_SPECS.keys())}"
            )

        self.model_name = model_name
        self.pretrained = pretrained
        self.in_channels = in_channels
        self.freeze_backbone = freeze_backbone
        self.num_trainable_blocks = num_trainable_blocks
        self.extract_intermediate_features = extract_intermediate_features
        self.img_size = img_size
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # Get model specifications
        self.spec = self.MODEL_SPECS[model_name]
        self.embed_dim = self.spec["embed_dim"]
        self.num_heads = self.spec["num_heads"]
        self.depth = self.spec["depth"]
        self.patch_size = self.spec["patch_size"]

        # Feature extraction blocks
        if feature_extraction_blocks is None:
            # Default: extract from 25%, 50%, 75%, 100% depth
            self.feature_extraction_blocks = [
                self.depth // 4,
                self.depth // 2,
                3 * self.depth // 4,
                self.depth,
            ]
        else:
            self.feature_extraction_blocks = feature_extraction_blocks

        # Build model
        self._build_backbone()
        self._build_channel_adapter()

        # Apply freezing
        if freeze_backbone:
            self._freeze_backbone()
        elif num_trainable_blocks > 0:
            self._freeze_backbone_partial(num_trainable_blocks)

        logger.info(
            f"Initialized {model_name} backbone: "
            f"in_channels={in_channels}, "
            f"embed_dim={self.embed_dim}, "
            f"depth={self.depth}, "
            f"frozen={'all' if freeze_backbone else f'first {self.depth - num_trainable_blocks}' if num_trainable_blocks > 0 else 'none'}"
        )

    def _build_backbone(self):
        """Build the vision transformer backbone."""
        if self.pretrained:
            try:
                from transformers import AutoModel, AutoConfig

                logger.info(f"Loading pretrained {self.model_name} from HuggingFace...")

                # Try loading from HuggingFace
                try:
                    config = AutoConfig.from_pretrained(self.spec["hf_model_id"])
                    self.vit = AutoModel.from_pretrained(
                        self.spec["hf_model_id"],
                        config=config,
                    )
                    logger.info(f"Successfully loaded {self.model_name} from HuggingFace")

                except Exception as e:
                    logger.warning(
                        f"Failed to load from HuggingFace: {e}. "
                        f"Building model from scratch..."
                    )
                    self._build_vit_from_scratch()

            except ImportError:
                logger.warning(
                    "transformers not installed. Building ViT from scratch. "
                    "Install with: pip install transformers"
                )
                self._build_vit_from_scratch()
        else:
            self._build_vit_from_scratch()

        # Enable gradient checkpointing if requested
        if self.use_gradient_checkpointing:
            if hasattr(self.vit, "gradient_checkpointing_enable"):
                self.vit.gradient_checkpointing_enable()
                logger.info("Enabled gradient checkpointing")

    def _build_vit_from_scratch(self):
        """Build ViT from scratch using custom implementation."""
        logger.info(f"Building {self.model_name} from scratch (no pretrained weights)")

        self.vit = VisionTransformer(
            img_size=self.spec["img_size"],
            patch_size=self.patch_size,
            in_chans=self.spec["backbone_channels"],
            embed_dim=self.embed_dim,
            depth=self.depth,
            num_heads=self.num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=nn.LayerNorm,
        )

    def _build_channel_adapter(self):
        """Build input channel adaptation layer."""
        backbone_channels = self.spec["backbone_channels"]

        if self.in_channels == backbone_channels:
            # No adaptation needed
            self.channel_adapter = nn.Identity()
            logger.info("No channel adaptation needed")

        else:
            # Learnable projection
            self.channel_adapter = nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=backbone_channels,
                kernel_size=1,
                bias=False,
            )
            # Initialize with small weights
            nn.init.xavier_uniform_(self.channel_adapter.weight, gain=0.02)

            logger.info(
                f"Created channel adapter: {self.in_channels} → {backbone_channels}"
            )

    def forward(
        self,
        x: torch.Tensor,
        return_features_only: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through backbone.

        Args:
            x: Input tensor [B, C, H, W]
            return_features_only: If True, return only final features

        Returns:
            If extract_intermediate_features and not return_features_only:
                Dict of features at multiple scales:
                    - feat_1: [B, D, H/4, W/4]
                    - feat_2: [B, D, H/8, W/8]
                    - feat_3: [B, D, H/16, W/16]
                    - feat_4: [B, D, H/32, W/32]
            Else:
                Final features [B, D, H', W']
        """
        B, C, H, W = x.shape

        # Adapt input channels
        x = self.channel_adapter(x)  # [B, backbone_channels, H, W]

        # Extract features from ViT
        if self.extract_intermediate_features and not return_features_only:
            features = self._extract_multiscale_features(x)
            return features
        else:
            features = self._extract_features(x)
            return features

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract final features from ViT.

        Args:
            x: Input [B, C, H, W]

        Returns:
            Features [B, D, H', W'] where H' = H / patch_size, W' = W / patch_size
        """
        B, C, H, W = x.shape

        # Forward through ViT
        features_seq = None
        if hasattr(self.vit, "forward_features"):
            outputs = self.vit.forward_features(x)
            # HuggingFace returns ModelOutput with last_hidden_state; custom ViT returns Tensor
            if isinstance(outputs, torch.Tensor):
                features_seq = outputs  # [B, N_patches + 1, D]
            else:
                features_seq = getattr(outputs, "last_hidden_state", None)
                if features_seq is None:
                    # Fallback to generic attribute or first element
                    features_seq = getattr(outputs, "hidden_states", None)
                    if isinstance(features_seq, (list, tuple)) and len(features_seq) > 0:
                        features_seq = features_seq[-1]
        else:
            # Custom ViT without forward_features (unlikely)
            features_seq = self.vit(x)

        if features_seq is None:
            raise RuntimeError("Could not obtain sequence features from backbone")

        # Remove CLS token
        features = features_seq[:, 1:, :]  # [B, N_patches, D]

        # Reshape to spatial format
        features = self._reshape_to_spatial(features, H, W)  # [B, D, H', W']

        return features

    def _extract_multiscale_features(
        self, x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale features from intermediate ViT blocks.

        Args:
            x: Input [B, C, H, W]

        Returns:
            Dict of features at multiple scales
        """
        B, C, H, W = x.shape

        # Patch embedding
        if hasattr(self.vit, "patch_embed"):
            x = self.vit.patch_embed(x)
            # Handle conv patch_embed output [B, D, H', W'] from custom ViT
            if x.ndim == 4:
                x = x.flatten(2).transpose(1, 2)  # [B, N_patches, D]
        else:
            x = self._custom_patch_embed(x)

        # Add position embeddings
        if hasattr(self.vit, "pos_embed"):
            x = x + self._interpolate_pos_embed(
                self.vit.pos_embed, H, W
            )

        # Add CLS token
        if hasattr(self.vit, "cls_token"):
            cls_token = self.vit.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_token, x], dim=1)

        # Forward through blocks and extract intermediate features
        features = {}
        blocks = self.vit.blocks if hasattr(self.vit, "blocks") else self.vit.encoder.layer

        for i, block in enumerate(blocks):
            x = block(x)

            # Extract features at specified blocks
            block_idx = i + 1
            if block_idx in self.feature_extraction_blocks:
                # Remove CLS token and reshape
                feat = x[:, 1:, :]  # [B, N_patches, D]
                feat = self._reshape_to_spatial(feat, H, W)

                # Determine feature scale name
                scale_idx = self.feature_extraction_blocks.index(block_idx) + 1
                features[f"feat_{scale_idx}"] = feat

        return features

    def _reshape_to_spatial(
        self, features: torch.Tensor, orig_h: int, orig_w: int
    ) -> torch.Tensor:
        """
        Reshape features from [B, N_patches, D] to [B, D, H', W'].

        Args:
            features: Patch features [B, N_patches, D]
            orig_h: Original image height
            orig_w: Original image width

        Returns:
            Spatial features [B, D, H', W']
        """
        B, N, D = features.shape

        # Compute feature map dimensions
        h = orig_h // self.patch_size
        w = orig_w // self.patch_size

        # Reshape
        features = features.transpose(1, 2).reshape(B, D, h, w)

        return features

    def _interpolate_pos_embed(
        self, pos_embed: torch.Tensor, h: int, w: int
    ) -> torch.Tensor:
        """
        Interpolate position embeddings for different image sizes.

        Args:
            pos_embed: Position embeddings [1, N_patches + 1, D]
            h: Target image height
            w: Target image width

        Returns:
            Interpolated position embeddings
        """
        # Remove CLS token
        pos_embed_no_cls = pos_embed[:, 1:, :]  # [1, N_patches, D]

        # Get original grid size
        orig_size = int(math.sqrt(pos_embed_no_cls.shape[1]))

        # Get target grid size
        target_h = h // self.patch_size
        target_w = w // self.patch_size

        if orig_size == target_h and orig_size == target_w:
            return pos_embed[:, 1:, :]

        # Reshape to spatial
        pos_embed_spatial = pos_embed_no_cls.transpose(1, 2).reshape(
            1, -1, orig_size, orig_size
        )

        # Interpolate
        pos_embed_interp = F.interpolate(
            pos_embed_spatial,
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
        )

        # Reshape back to sequence
        pos_embed_interp = pos_embed_interp.flatten(2).transpose(1, 2)

        return pos_embed_interp

    def _freeze_backbone(self):
        """Freeze all backbone parameters."""
        for param in self.vit.parameters():
            param.requires_grad = False

        # Keep channel adapter trainable
        for param in self.channel_adapter.parameters():
            param.requires_grad = True

        logger.info("Froze all backbone parameters")

    def _freeze_backbone_partial(self, num_trainable_blocks: int):
        """
        Freeze backbone except for last N blocks.

        Args:
            num_trainable_blocks: Number of blocks to keep trainable
        """
        # Freeze all first
        self._freeze_backbone()

        # Unfreeze last N blocks
        blocks = self.vit.blocks if hasattr(self.vit, "blocks") else self.vit.encoder.layer
        num_blocks = len(blocks)

        for i, block in enumerate(blocks):
            if i >= num_blocks - num_trainable_blocks:
                for param in block.parameters():
                    param.requires_grad = True

        # Unfreeze norm layer
        if hasattr(self.vit, "norm"):
            for param in self.vit.norm.parameters():
                param.requires_grad = True

        logger.info(
            f"Froze first {num_blocks - num_trainable_blocks} blocks, "
            f"training last {num_trainable_blocks} blocks"
        )

    def unfreeze_backbone(self, num_blocks: int = -1):
        """
        Unfreeze backbone parameters.

        Args:
            num_blocks: Number of blocks to unfreeze (-1 = all)
        """
        if num_blocks == -1:
            for param in self.vit.parameters():
                param.requires_grad = True
            logger.info("Unfroze all backbone parameters")
        else:
            self._freeze_backbone_partial(num_blocks)

    def get_feature_dims(self) -> Dict[str, int]:
        """Get feature dimensions for each scale."""
        return {f"feat_{i+1}": self.embed_dim for i in range(len(self.feature_extraction_blocks))}

    def get_num_params(self, trainable_only: bool = False) -> int:
        """Get number of parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.parameters())


class VisionTransformer(nn.Module):
    """
    Vision Transformer implementation for when HuggingFace models aren't available.

    This is a minimal ViT implementation based on the original paper:
    "An Image is Worth 16x16 Words" (Dosovitskiy et al., 2020)
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
    ):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim

        # Patch embedding
        self.patch_embed = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Position embeddings
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, embed_dim)
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
            )
            for _ in range(depth)
        ])

        # Final norm
        self.norm = norm_layer(embed_dim)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features."""
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)  # [B, D, H', W']
        x = x.flatten(2).transpose(1, 2)  # [B, N_patches, D]

        # Add CLS token
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)

        # Add position embeddings
        x = x + self.pos_embed

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final norm
        x = self.norm(x)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.forward_features(x)


class TransformerBlock(nn.Module):
    """Transformer block with multi-head self-attention and MLP."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
    ):
        super().__init__()

        self.norm1 = norm_layer(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=attn_drop, batch_first=True, bias=qkv_bias
        )

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connections."""
        # Self-attention with residual
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]

        # MLP with residual
        x = x + self.mlp(self.norm2(x))

        return x

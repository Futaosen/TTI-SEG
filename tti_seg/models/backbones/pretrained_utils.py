"""
Utilities for downloading and loading pretrained models.

Supports:
- Prithvi-EO (NASA/IBM)
- SatMAE
- DINOv2 (adapted for satellite imagery)
"""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)


# Pretrained model configurations
PRETRAINED_MODELS = {
    "prithvi": {
        "repo_id": "ibm-nasa-geospatial/Prithvi-100M",
        "filename": "Prithvi_100M.pt",
        "url": "https://huggingface.co/ibm-nasa-geospatial/Prithvi-100M/resolve/main/Prithvi_100M.pt",
        "embed_dim": 768,
        "num_heads": 12,
        "depth": 12,
        "patch_size": 16,
        "in_channels": 6,  # Original: 6 bands
        "image_size": 224,
    },
    "satmae": {
        "repo_id": "satellite-image-deep-learning/satmae-vitlarge",
        "filename": "satmae_pretrain_vit_large.pth",
        "url": "https://github.com/sustainlab-group/SatMAE/releases/download/v1.0/satmae_pretrain_vit_large.pth",
        "embed_dim": 1024,
        "num_heads": 16,
        "depth": 24,
        "patch_size": 16,
        "in_channels": 10,  # Sentinel-2: 10 bands
        "image_size": 224,
    },
    "dinov2": {
        "repo_id": "facebook/dinov2-large",
        "filename": "model.safetensors",
        "url": "https://huggingface.co/facebook/dinov2-large/resolve/main/model.safetensors",
        "embed_dim": 1024,
        "num_heads": 16,
        "depth": 24,
        "patch_size": 14,
        "in_channels": 3,  # RGB only
        "image_size": 224,
    },
}


def get_pretrained_config(backbone_name: str) -> Dict:
    """
    Get configuration for pretrained model.

    Args:
        backbone_name: Name of backbone ("prithvi", "satmae", "dinov2")

    Returns:
        Configuration dictionary

    Raises:
        ValueError: If backbone not found
    """
    if backbone_name not in PRETRAINED_MODELS:
        raise ValueError(
            f"Unknown backbone: {backbone_name}. "
            f"Available: {list(PRETRAINED_MODELS.keys())}"
        )

    return PRETRAINED_MODELS[backbone_name].copy()


def download_pretrained_weights(
    backbone_name: str,
    cache_dir: Optional[str] = None,
    force_download: bool = False,
) -> Path:
    """
    Download pretrained weights from HuggingFace or GitHub.

    Args:
        backbone_name: Name of backbone ("prithvi", "satmae", "dinov2")
        cache_dir: Directory to cache downloads (default: ~/.cache/tti_seg)
        force_download: Force re-download even if cached

    Returns:
        Path to downloaded weights

    Raises:
        ValueError: If backbone not found
        RuntimeError: If download fails
    """
    config = get_pretrained_config(backbone_name)

    # Setup cache directory
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "tti_seg" / "pretrained"
    else:
        cache_dir = Path(cache_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    cached_path = cache_dir / f"{backbone_name}_{config['filename']}"
    if cached_path.exists() and not force_download:
        logger.info(f"Using cached weights: {cached_path}")
        return cached_path

    logger.info(f"Downloading {backbone_name} pretrained weights...")

    try:
        # Try HuggingFace Hub first
        if "repo_id" in config:
            downloaded_path = hf_hub_download(
                repo_id=config["repo_id"],
                filename=config["filename"],
                cache_dir=str(cache_dir),
                force_download=force_download,
            )

            # Copy to our standardized location
            import shutil
            shutil.copy(downloaded_path, cached_path)
            logger.info(f"Downloaded to: {cached_path}")

        else:
            # Fallback to direct download
            import urllib.request
            urllib.request.urlretrieve(config["url"], cached_path)
            logger.info(f"Downloaded to: {cached_path}")

        return cached_path

    except Exception as e:
        raise RuntimeError(
            f"Failed to download {backbone_name} weights: {e}\n"
            f"You can manually download from: {config.get('url', 'HuggingFace Hub')}"
        )


def load_pretrained_state_dict(
    backbone_name: str,
    weights_path: Optional[Path] = None,
) -> Dict[str, torch.Tensor]:
    """
    Load pretrained state dict from checkpoint.

    Args:
        backbone_name: Name of backbone
        weights_path: Path to weights (if None, will download)

    Returns:
        State dict with weights
    """
    if weights_path is None:
        weights_path = download_pretrained_weights(backbone_name)

    logger.info(f"Loading pretrained weights from: {weights_path}")

    # Load checkpoint
    if str(weights_path).endswith(".safetensors"):
        # For DINOv2
        from safetensors.torch import load_file
        state_dict = load_file(str(weights_path))
    else:
        # For Prithvi and SatMAE
        checkpoint = torch.load(weights_path, map_location="cpu")

        # Extract state dict (different formats)
        if isinstance(checkpoint, dict):
            if "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            elif "model" in checkpoint:
                state_dict = checkpoint["model"]
            elif "model_state" in checkpoint:
                state_dict = checkpoint["model_state"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

    logger.info(f"Loaded {len(state_dict)} parameters")

    return state_dict


def adapt_state_dict_for_model(
    state_dict: Dict[str, torch.Tensor],
    backbone_name: str,
    target_in_channels: int,
    remove_head: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Adapt pretrained state dict for our model.

    Handles:
    - Removing classification heads
    - Adapting input projection for different channel counts
    - Renaming keys to match our architecture

    Args:
        state_dict: Pretrained state dict
        backbone_name: Name of backbone
        target_in_channels: Target number of input channels
        remove_head: Remove classification head (default: True)

    Returns:
        Adapted state dict
    """
    adapted_state_dict = {}

    # Get original config
    config = get_pretrained_config(backbone_name)
    original_in_channels = config["in_channels"]

    for key, value in state_dict.items():
        # Remove classification head
        if remove_head and ("head" in key or "fc" in key or "classifier" in key):
            logger.debug(f"Removing head layer: {key}")
            continue

        # Remove decoder parts (for MAE models)
        if "decoder" in key:
            logger.debug(f"Removing decoder layer: {key}")
            continue

        # Handle input projection adaptation
        if "patch_embed" in key and "proj.weight" in key:
            # Input projection needs channel adaptation
            if value.shape[1] != target_in_channels:
                logger.info(
                    f"Adapting input projection: {original_in_channels} → {target_in_channels} channels"
                )

                # Strategy: Average across existing channels and repeat
                if target_in_channels < original_in_channels:
                    # Average groups of channels
                    group_size = original_in_channels // target_in_channels
                    adapted_weight = value.reshape(
                        value.shape[0],
                        target_in_channels,
                        group_size,
                        *value.shape[2:]
                    ).mean(dim=2)
                else:
                    # Repeat channels
                    repeat_factor = target_in_channels // original_in_channels
                    remainder = target_in_channels % original_in_channels
                    adapted_weight = value.repeat(1, repeat_factor, 1, 1)
                    if remainder > 0:
                        adapted_weight = torch.cat(
                            [adapted_weight, value[:, :remainder]], dim=1
                        )

                adapted_state_dict[key] = adapted_weight
                continue

        # Keep all other weights
        adapted_state_dict[key] = value

    logger.info(f"Adapted state dict: {len(adapted_state_dict)} parameters")

    return adapted_state_dict


def load_pretrained_backbone(
    backbone_name: str,
    model: nn.Module,
    target_in_channels: int = 6,
    weights_path: Optional[Path] = None,
    strict: bool = False,
) -> Tuple[nn.Module, Dict]:
    """
    Load pretrained weights into backbone model.

    Args:
        backbone_name: Name of backbone
        model: Model to load weights into
        target_in_channels: Number of input channels
        weights_path: Optional path to weights (if None, will download)
        strict: Strict loading (default: False for flexibility)

    Returns:
        Tuple of (model with loaded weights, loading info dict)
    """
    # Load pretrained state dict
    state_dict = load_pretrained_state_dict(backbone_name, weights_path)

    # Adapt for our model
    adapted_state_dict = adapt_state_dict_for_model(
        state_dict,
        backbone_name,
        target_in_channels,
        remove_head=True,
    )

    # Load into model
    missing_keys, unexpected_keys = model.load_state_dict(
        adapted_state_dict,
        strict=strict,
    )

    # Log loading info
    loading_info = {
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "num_loaded": len(adapted_state_dict),
    }

    if missing_keys:
        logger.warning(f"Missing keys: {missing_keys[:10]}...")  # Show first 10
    if unexpected_keys:
        logger.warning(f"Unexpected keys: {unexpected_keys[:10]}...")

    logger.info(
        f"Loaded {len(adapted_state_dict)} parameters into {backbone_name} backbone"
    )

    return model, loading_info


def freeze_backbone(model: nn.Module, freeze: bool = True):
    """
    Freeze/unfreeze all parameters in backbone.

    Args:
        model: Model to freeze
        freeze: True to freeze, False to unfreeze
    """
    for param in model.parameters():
        param.requires_grad = not freeze

    status = "frozen" if freeze else "unfrozen"
    logger.info(f"Backbone {status}")


def freeze_backbone_except_last_n_blocks(
    model: nn.Module,
    n_blocks: int,
    block_attr_name: str = "blocks",
):
    """
    Freeze backbone except for last N transformer blocks.

    Useful for gradual fine-tuning.

    Args:
        model: Model with transformer blocks
        n_blocks: Number of last blocks to keep trainable
        block_attr_name: Attribute name for blocks (default: "blocks")
    """
    # First freeze everything
    freeze_backbone(model, freeze=True)

    # Then unfreeze last N blocks
    if hasattr(model, block_attr_name):
        blocks = getattr(model, block_attr_name)
        num_blocks = len(blocks)

        for i in range(num_blocks - n_blocks, num_blocks):
            for param in blocks[i].parameters():
                param.requires_grad = True

        logger.info(f"Unfroze last {n_blocks} blocks (out of {num_blocks})")
    else:
        logger.warning(f"Model does not have '{block_attr_name}' attribute")

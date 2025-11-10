"""
Normalization utilities for satellite imagery.

This module provides functions to normalize satellite imagery using various methods.
"""

from typing import Optional, Tuple

import torch


def min_max_normalize(
    image: torch.Tensor,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    clip_range: Tuple[float, float] = (0.0, 1.0),
    per_channel: bool = True,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """
    Normalize image to [0, 1] range using min-max normalization.

    Args:
        image: Input image [*, C, H, W] or [C, H, W]
        min_val: Minimum value for normalization (if None, computed from data)
        max_val: Maximum value for normalization (if None, computed from data)
        clip_range: Range to clip normalized values
        per_channel: Whether to normalize each channel independently
        epsilon: Small value to avoid division by zero

    Returns:
        Normalized image with values in clip_range

    Example:
        >>> image = torch.rand(10, 128, 128) * 10000  # Sentinel-2 reflectance
        >>> normalized = min_max_normalize(image)
        >>> normalized.min(), normalized.max()  # (tensor(0.), tensor(1.))
    """
    if per_channel:
        # Normalize each channel independently over spatial dims (H, W)
        if image.ndim >= 3:
            if min_val is None or max_val is None:
                # Reduce over last two spatial dims
                min_val_tensor = image.amin(dim=(-2, -1), keepdim=True) if min_val is None else torch.tensor(min_val, dtype=image.dtype, device=image.device)
                max_val_tensor = image.amax(dim=(-2, -1), keepdim=True) if max_val is None else torch.tensor(max_val, dtype=image.dtype, device=image.device)
            else:
                min_val_tensor = torch.tensor(min_val, dtype=image.dtype, device=image.device)
                max_val_tensor = torch.tensor(max_val, dtype=image.dtype, device=image.device)

            normalized = (image - min_val_tensor) / (max_val_tensor - min_val_tensor + epsilon)
        else:
            if min_val is None:
                min_val = image.min()
            if max_val is None:
                max_val = image.max()
            normalized = (image - min_val) / (max_val - min_val + epsilon)
    else:
        # Normalize globally
        if min_val is None:
            min_val = image.min()
        if max_val is None:
            max_val = image.max()
        normalized = (image - min_val) / (max_val - min_val + epsilon)

    # Clip to range
    normalized = torch.clamp(normalized, clip_range[0], clip_range[1])

    return normalized


def z_score_normalize(
    image: torch.Tensor,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    per_channel: bool = True,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """
    Normalize image using z-score (standardization).

    normalized = (image - mean) / std

    Args:
        image: Input image [*, C, H, W] or [C, H, W]
        mean: Mean for normalization (if None, computed from data)
        std: Standard deviation for normalization (if None, computed from data)
        per_channel: Whether to normalize each channel independently
        epsilon: Small value to avoid division by zero

    Returns:
        Z-score normalized image

    Example:
        >>> image = torch.rand(10, 128, 128)
        >>> normalized = z_score_normalize(image)
        >>> # normalized has mean~0 and std~1
    """
    if per_channel:
        if image.ndim >= 3:
            # Compute per-channel statistics over spatial dims
            if mean is None:
                mean = image.mean(dim=(-2, -1), keepdim=True)
            if std is None:
                std = image.std(dim=(-2, -1), keepdim=True)
            normalized = (image - mean) / (std + epsilon)
        else:
            if mean is None:
                mean = image.mean()
            if std is None:
                std = image.std()
            normalized = (image - mean) / (std + epsilon)
    else:
        if mean is None:
            mean = image.mean()
        if std is None:
            std = image.std()
        normalized = (image - mean) / (std + epsilon)

    return normalized


def percentile_normalize(
    image: torch.Tensor,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
    clip_range: Tuple[float, float] = (0.0, 1.0),
    per_channel: bool = True,
) -> torch.Tensor:
    """
    Normalize image using percentile clipping.

    This is robust to outliers compared to min-max normalization.

    Args:
        image: Input image [*, C, H, W] or [C, H, W]
        lower_percentile: Lower percentile for clipping (0-100)
        upper_percentile: Upper percentile for clipping (0-100)
        clip_range: Range to map the percentiles to
        per_channel: Whether to normalize each channel independently

    Returns:
        Normalized image

    Example:
        >>> image = torch.randn(10, 128, 128) * 100 + 500
        >>> # Normalize using 2nd and 98th percentiles (robust to outliers)
        >>> normalized = percentile_normalize(image, lower_percentile=2, upper_percentile=98)
    """
    if per_channel and image.ndim >= 3:
        normalized = image.clone()

        # Process each channel
        num_channels = image.shape[-3]
        for c in range(num_channels):
            if image.ndim == 4:  # [T, C, H, W]
                channel_data = image[:, c, :, :].flatten()
            else:  # [C, H, W]
                channel_data = image[c, :, :].flatten()

            # Compute percentiles
            lower = torch.quantile(channel_data, lower_percentile / 100.0)
            upper = torch.quantile(channel_data, upper_percentile / 100.0)

            # Normalize this channel
            if image.ndim == 4:
                channel = image[:, c, :, :]
                normalized[:, c, :, :] = (channel - lower) / (upper - lower + 1e-8)
            else:
                channel = image[c, :, :]
                normalized[c, :, :] = (channel - lower) / (upper - lower + 1e-8)

        # Clip to range
        normalized = torch.clamp(normalized, clip_range[0], clip_range[1])
    else:
        # Global normalization
        flat_image = image.flatten()
        lower = torch.quantile(flat_image, lower_percentile / 100.0)
        upper = torch.quantile(flat_image, upper_percentile / 100.0)
        normalized = (image - lower) / (upper - lower + 1e-8)
        normalized = torch.clamp(normalized, clip_range[0], clip_range[1])

    return normalized

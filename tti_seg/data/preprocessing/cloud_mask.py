"""
Cloud masking utilities for satellite imagery.

This module provides functions to detect and mask clouds in optical satellite
imagery using quality bands (QA60 for Sentinel-2) or cloud probability.
"""

from typing import Optional, Tuple

import torch
import numpy as np


def apply_qa60_cloud_mask(
    image: torch.Tensor,
    qa60: torch.Tensor,
    mask_clouds: bool = True,
    mask_cirrus: bool = True,
    fill_value: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Sentinel-2 QA60 cloud mask to imagery.

    The QA60 band contains cloud and cirrus information:
    - Bit 10: Opaque clouds
    - Bit 11: Cirrus clouds

    Args:
        image: Multi-spectral image [T, C, H, W] or [C, H, W]
        qa60: QA60 quality band [T, H, W] or [H, W]
        mask_clouds: Whether to mask opaque clouds (bit 10)
        mask_cirrus: Whether to mask cirrus clouds (bit 11)
        fill_value: Value to use for masked pixels (default: 0.0)

    Returns:
        Tuple of (masked_image, cloud_mask):
            - masked_image: Image with clouds masked [same shape as input]
            - cloud_mask: Binary mask (1=clear, 0=cloud) [T, H, W] or [H, W]

    Example:
        >>> image = torch.rand(30, 10, 128, 128)  # [T, C, H, W]
        >>> qa60 = torch.randint(0, 4096, (30, 128, 128))  # [T, H, W]
        >>> masked_image, cloud_mask = apply_qa60_cloud_mask(image, qa60)
        >>> masked_image.shape  # torch.Size([30, 10, 128, 128])
        >>> cloud_mask.shape    # torch.Size([30, 128, 128])
    """
    # Ensure qa60 is integer type
    if qa60.dtype not in [torch.int16, torch.int32, torch.int64]:
        qa60 = qa60.to(torch.int64)

    # Create cloud mask (1 = clear, 0 = cloud)
    cloud_mask = torch.ones_like(qa60, dtype=torch.bool)

    if mask_clouds:
        # Bit 10: Opaque clouds
        opaque_clouds = (qa60 & (1 << 10)) != 0
        cloud_mask = cloud_mask & ~opaque_clouds

    if mask_cirrus:
        # Bit 11: Cirrus clouds
        cirrus_clouds = (qa60 & (1 << 11)) != 0
        cloud_mask = cloud_mask & ~cirrus_clouds

    # Apply mask to image
    masked_image = image.clone()

    if image.ndim == 4:  # [T, C, H, W]
        # Expand mask to match image channels
        mask_expanded = cloud_mask.unsqueeze(1)  # [T, 1, H, W]
        fill = torch.tensor(fill_value, dtype=image.dtype, device=image.device)
        masked_image = torch.where(mask_expanded, image, fill)
    elif image.ndim == 3:  # [C, H, W]
        # Expand mask to match channels
        mask_expanded = cloud_mask.unsqueeze(0)  # [1, H, W]
        fill = torch.tensor(fill_value, dtype=image.dtype, device=image.device)
        masked_image = torch.where(mask_expanded, image, fill)
    else:
        raise ValueError(f"Expected image with 3 or 4 dimensions, got {image.ndim}")

    # Convert cloud_mask to float (1=clear, 0=cloud)
    cloud_mask_float = cloud_mask.float()

    return masked_image, cloud_mask_float


def apply_probability_cloud_mask(
    image: torch.Tensor,
    cloud_prob: torch.Tensor,
    threshold: float = 0.4,
    fill_value: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply cloud probability mask to imagery.

    Args:
        image: Multi-spectral image [T, C, H, W] or [C, H, W]
        cloud_prob: Cloud probability [T, H, W] or [H, W], values in [0, 1]
        threshold: Probability threshold above which pixels are masked
        fill_value: Value to use for masked pixels

    Returns:
        Tuple of (masked_image, cloud_mask):
            - masked_image: Image with clouds masked
            - cloud_mask: Binary mask (1=clear, 0=cloud)

    Example:
        >>> image = torch.rand(30, 10, 128, 128)
        >>> cloud_prob = torch.rand(30, 128, 128)  # Random probabilities
        >>> masked_image, cloud_mask = apply_probability_cloud_mask(
        ...     image, cloud_prob, threshold=0.5
        ... )
    """
    # Create binary cloud mask (1 = clear, 0 = cloud)
    cloud_mask = (cloud_prob < threshold).float()

    # Apply mask to image
    masked_image = image.clone()

    if image.ndim == 4:  # [T, C, H, W]
        mask_expanded = cloud_mask.unsqueeze(1)  # [T, 1, H, W]
        masked_image = torch.where(
            mask_expanded.bool(),
            image,
            torch.tensor(fill_value, dtype=image.dtype, device=image.device)
        )
    elif image.ndim == 3:  # [C, H, W]
        mask_expanded = cloud_mask.unsqueeze(0)  # [1, H, W]
        masked_image = torch.where(
            mask_expanded.bool(),
            image,
            torch.tensor(fill_value, dtype=image.dtype, device=image.device)
        )
    else:
        raise ValueError(f"Expected image with 3 or 4 dimensions, got {image.ndim}")

    return masked_image, cloud_mask


def compute_cloud_fraction(cloud_mask: torch.Tensor) -> torch.Tensor:
    """
    Compute fraction of cloudy pixels.

    Args:
        cloud_mask: Binary cloud mask [T, H, W] or [H, W] (1=clear, 0=cloud)

    Returns:
        Cloud fraction for each timestep [T] or scalar
            (fraction of pixels that are cloudy)

    Example:
        >>> cloud_mask = torch.rand(30, 128, 128) > 0.5  # Random mask
        >>> cloud_fraction = compute_cloud_fraction(cloud_mask.float())
        >>> cloud_fraction.shape  # torch.Size([30])
        >>> # cloud_fraction[i] is the fraction of cloudy pixels at timestep i
    """
    if cloud_mask.ndim == 3:  # [T, H, W]
        # Compute fraction of zeros (cloudy pixels) per timestep
        total_pixels = cloud_mask.shape[1] * cloud_mask.shape[2]
        clear_pixels = cloud_mask.sum(dim=(1, 2))
        cloud_fraction = 1.0 - (clear_pixels / total_pixels)
    elif cloud_mask.ndim == 2:  # [H, W]
        total_pixels = cloud_mask.shape[0] * cloud_mask.shape[1]
        clear_pixels = cloud_mask.sum()
        cloud_fraction = 1.0 - (clear_pixels / total_pixels)
    else:
        raise ValueError(f"Expected cloud_mask with 2 or 3 dimensions, got {cloud_mask.ndim}")

    return cloud_fraction


def filter_cloudy_timesteps(
    image: torch.Tensor,
    cloud_mask: torch.Tensor,
    max_cloud_fraction: float = 0.3,
    min_timesteps: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Filter out timesteps with high cloud fraction.

    Args:
        image: Multi-temporal image [T, C, H, W]
        cloud_mask: Binary cloud mask [T, H, W] (1=clear, 0=cloud)
        max_cloud_fraction: Maximum allowed cloud fraction (default: 0.3 = 30%)
        min_timesteps: Minimum number of timesteps to keep

    Returns:
        Tuple of (filtered_image, filtered_cloud_mask, kept_indices):
            - filtered_image: Image with cloudy timesteps removed [T', C, H, W]
            - filtered_cloud_mask: Corresponding cloud masks [T', H, W]
            - kept_indices: Indices of kept timesteps [T']

    Example:
        >>> image = torch.rand(30, 10, 128, 128)
        >>> cloud_mask = (torch.rand(30, 128, 128) > 0.2).float()
        >>> filtered_img, filtered_mask, indices = filter_cloudy_timesteps(
        ...     image, cloud_mask, max_cloud_fraction=0.3
        ... )
        >>> # Only timesteps with <30% clouds are kept
    """
    assert image.ndim == 4, "Image must be 4D [T, C, H, W]"
    assert cloud_mask.ndim == 3, "Cloud mask must be 3D [T, H, W]"
    assert image.shape[0] == cloud_mask.shape[0], "Temporal dimensions must match"

    # Compute cloud fraction for each timestep
    cloud_fractions = compute_cloud_fraction(cloud_mask)

    # Find timesteps below threshold
    valid_mask = cloud_fractions <= max_cloud_fraction
    valid_indices = torch.where(valid_mask)[0]

    # Ensure we keep minimum number of timesteps
    if len(valid_indices) < min_timesteps:
        # Keep the min_timesteps cleanest frames
        _, sorted_indices = torch.sort(cloud_fractions)
        valid_indices = sorted_indices[:min_timesteps]

    # Filter image and mask
    filtered_image = image[valid_indices]
    filtered_cloud_mask = cloud_mask[valid_indices]

    return filtered_image, filtered_cloud_mask, valid_indices


def interpolate_cloudy_pixels(
    image: torch.Tensor,
    cloud_mask: torch.Tensor,
    method: str = "temporal_linear",
) -> torch.Tensor:
    """
    Interpolate values for cloudy pixels using temporal information.

    Args:
        image: Multi-temporal image [T, C, H, W]
        cloud_mask: Binary cloud mask [T, H, W] (1=clear, 0=cloud)
        method: Interpolation method:
            - "temporal_linear": Linear interpolation across time
            - "temporal_nearest": Use nearest clear observation
            - "zero": Fill with zeros (same as original masking)

    Returns:
        Image with cloudy pixels interpolated [T, C, H, W]

    Example:
        >>> image = torch.rand(30, 10, 128, 128)
        >>> cloud_mask = (torch.rand(30, 128, 128) > 0.2).float()
        >>> interpolated = interpolate_cloudy_pixels(image, cloud_mask, method="temporal_linear")

    Note:
        This is a simple implementation. For production, consider using
        more sophisticated methods like temporal gap-filling algorithms.
    """
    if method == "zero":
        # Just return the masked image (cloudy pixels are already zero)
        return image * cloud_mask.unsqueeze(1)

    elif method == "temporal_nearest":
        # For each cloudy pixel, use the nearest clear observation
        # This is a simplified implementation
        interpolated = image.clone()

        # For each spatial location, forward-fill then backward-fill
        for h in range(image.shape[2]):
            for w in range(image.shape[3]):
                pixel_mask = cloud_mask[:, h, w]  # [T]

                if pixel_mask.sum() < image.shape[0]:  # Has some clouds
                    for c in range(image.shape[1]):
                        pixel_values = image[:, c, h, w]  # [T]

                        # Forward fill
                        filled = pixel_values.clone()
                        last_valid = None
                        for t in range(len(pixel_values)):
                            if pixel_mask[t] == 1:
                                last_valid = filled[t]
                            elif last_valid is not None:
                                filled[t] = last_valid

                        # Backward fill for remaining
                        last_valid = None
                        for t in range(len(pixel_values) - 1, -1, -1):
                            if pixel_mask[t] == 1:
                                last_valid = filled[t]
                            elif last_valid is not None:
                                filled[t] = last_valid

                        interpolated[:, c, h, w] = filled

        return interpolated

    elif method == "temporal_linear":
        # Linear interpolation between clear observations
        # Note: This is a simplified version; consider using torch.nn.functional.interpolate
        # for more sophisticated interpolation in production
        raise NotImplementedError(
            "Temporal linear interpolation not yet implemented. "
            "Use 'temporal_nearest' or 'zero' for now."
        )

    else:
        raise ValueError(f"Unknown interpolation method: {method}")

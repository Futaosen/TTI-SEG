"""
Vegetation indices computation for satellite imagery.

This module provides functions to compute various vegetation indices from
multi-spectral satellite imagery (e.g., Sentinel-2).
"""

from typing import Dict, List, Optional, Tuple

import torch
import numpy as np


# Sentinel-2 band indices (zero-indexed)
S2_BANDS = {
    "B1": 0,   # Coastal aerosol (443 nm)
    "B2": 1,   # Blue (490 nm)
    "B3": 2,   # Green (560 nm)
    "B4": 3,   # Red (665 nm)
    "B5": 4,   # Red Edge 1 (705 nm)
    "B6": 5,   # Red Edge 2 (740 nm)
    "B7": 6,   # Red Edge 3 (783 nm)
    "B8": 7,   # NIR (842 nm)
    "B8A": 8,  # Narrow NIR (865 nm)
    "B9": 9,   # Water vapor (945 nm)
    "B10": 10, # SWIR - Cirrus (1375 nm)
    "B11": 11, # SWIR 1 (1610 nm)
    "B12": 12, # SWIR 2 (2190 nm)
}


def compute_ndvi(
    red: torch.Tensor,
    nir: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """
    Compute Normalized Difference Vegetation Index (NDVI).

    NDVI = (NIR - Red) / (NIR + Red)

    NDVI ranges from -1 to 1, where:
    - Values close to 1 indicate dense vegetation
    - Values close to 0 indicate bare soil or rock
    - Negative values often indicate water

    Args:
        red: Red band reflectance [*, H, W]
        nir: Near-infrared band reflectance [*, H, W]
        epsilon: Small value to avoid division by zero

    Returns:
        NDVI values [*, H, W]

    Example:
        >>> # For Sentinel-2 with shape [T, C, H, W]
        >>> red = image[:, S2_BANDS["B4"], :, :]  # Red band
        >>> nir = image[:, S2_BANDS["B8"], :, :]  # NIR band
        >>> ndvi = compute_ndvi(red, nir)
        >>> ndvi.shape  # [T, H, W]
    """
    numerator = nir - red
    denominator = nir + red + epsilon
    ndvi = numerator / denominator

    # Clamp to valid range
    ndvi = torch.clamp(ndvi, -1.0, 1.0)

    return ndvi


def compute_evi(
    red: torch.Tensor,
    nir: torch.Tensor,
    blue: torch.Tensor,
    g: float = 2.5,
    c1: float = 6.0,
    c2: float = 7.5,
    l_param: float = 1.0,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """
    Compute Enhanced Vegetation Index (EVI).

    EVI = G * ((NIR - Red) / (NIR + C1*Red - C2*Blue + L))

    EVI is more sensitive to canopy structural variations and is less
    saturated in high biomass regions compared to NDVI.

    Args:
        red: Red band reflectance [*, H, W]
        nir: Near-infrared band reflectance [*, H, W]
        blue: Blue band reflectance [*, H, W]
        g: Gain factor (default: 2.5)
        c1: Coefficient for aerosol resistance (default: 6.0)
        c2: Coefficient for aerosol resistance (default: 7.5)
        l_param: Canopy background adjustment (default: 1.0)
        epsilon: Small value to avoid division by zero

    Returns:
        EVI values [*, H, W]

    Example:
        >>> # For Sentinel-2
        >>> blue = image[:, S2_BANDS["B2"], :, :]
        >>> red = image[:, S2_BANDS["B4"], :, :]
        >>> nir = image[:, S2_BANDS["B8"], :, :]
        >>> evi = compute_evi(red, nir, blue)
    """
    numerator = nir - red
    denominator = nir + c1 * red - c2 * blue + l_param + epsilon
    evi = g * (numerator / denominator)

    # Clamp to reasonable range
    evi = torch.clamp(evi, -1.0, 1.0)

    return evi


def compute_ndwi(
    green: torch.Tensor,
    nir: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """
    Compute Normalized Difference Water Index (NDWI).

    NDWI = (Green - NIR) / (Green + NIR)

    NDWI is used to delineate water bodies. Positive values typically
    indicate water content.

    Args:
        green: Green band reflectance [*, H, W]
        nir: Near-infrared band reflectance [*, H, W]
        epsilon: Small value to avoid division by zero

    Returns:
        NDWI values [*, H, W]

    Example:
        >>> green = image[:, S2_BANDS["B3"], :, :]
        >>> nir = image[:, S2_BANDS["B8"], :, :]
        >>> ndwi = compute_ndwi(green, nir)
    """
    numerator = green - nir
    denominator = green + nir + epsilon
    ndwi = numerator / denominator

    ndwi = torch.clamp(ndwi, -1.0, 1.0)

    return ndwi


def compute_savi(
    red: torch.Tensor,
    nir: torch.Tensor,
    l_param: float = 0.5,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """
    Compute Soil Adjusted Vegetation Index (SAVI).

    SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L)

    SAVI minimizes soil brightness influences. L parameter varies based
    on vegetation density (0 for high, 1 for low, 0.5 for moderate).

    Args:
        red: Red band reflectance [*, H, W]
        nir: Near-infrared band reflectance [*, H, W]
        l_param: Soil brightness correction factor (default: 0.5)
        epsilon: Small value to avoid division by zero

    Returns:
        SAVI values [*, H, W]

    Example:
        >>> red = image[:, S2_BANDS["B4"], :, :]
        >>> nir = image[:, S2_BANDS["B8"], :, :]
        >>> savi = compute_savi(red, nir, l_param=0.5)
    """
    numerator = nir - red
    denominator = nir + red + l_param + epsilon
    savi = (numerator / denominator) * (1 + l_param)

    savi = torch.clamp(savi, -1.0, 1.0)

    return savi


def compute_indices_from_sentinel2(
    image: torch.Tensor,
    indices: List[str] = ["ndvi"],
    band_mapping: Optional[Dict[str, int]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute multiple vegetation indices from Sentinel-2 imagery.

    Args:
        image: Multi-spectral image [T, C, H, W] or [C, H, W]
            where C includes Sentinel-2 bands
        indices: List of indices to compute. Options:
            - "ndvi": Normalized Difference Vegetation Index
            - "evi": Enhanced Vegetation Index
            - "ndwi": Normalized Difference Water Index
            - "savi": Soil Adjusted Vegetation Index
        band_mapping: Custom mapping from band names to channel indices.
            If None, uses default Sentinel-2 L2A band order.

    Returns:
        Dictionary mapping index names to computed values [T, H, W] or [H, W]

    Example:
        >>> # Compute NDVI and EVI
        >>> image = torch.rand(30, 10, 128, 128)  # 30 timesteps, 10 bands
        >>> results = compute_indices_from_sentinel2(image, indices=["ndvi", "evi"])
        >>> results["ndvi"].shape  # torch.Size([30, 128, 128])
        >>> results["evi"].shape   # torch.Size([30, 128, 128])

        >>> # Add as additional channels
        >>> ndvi = results["ndvi"].unsqueeze(1)  # [30, 1, 128, 128]
        >>> image_with_ndvi = torch.cat([image, ndvi], dim=1)  # [30, 11, 128, 128]
    """
    if band_mapping is None:
        band_mapping = S2_BANDS

    # Check if we have temporal dimension
    has_temporal = image.ndim == 4

    results = {}

    for index_name in indices:
        index_name_lower = index_name.lower()

        if index_name_lower == "ndvi":
            red = image[:, band_mapping["B4"], :, :] if has_temporal else image[band_mapping["B4"], :, :]
            nir = image[:, band_mapping["B8"], :, :] if has_temporal else image[band_mapping["B8"], :, :]
            results[index_name] = compute_ndvi(red, nir)

        elif index_name_lower == "evi":
            blue = image[:, band_mapping["B2"], :, :] if has_temporal else image[band_mapping["B2"], :, :]
            red = image[:, band_mapping["B4"], :, :] if has_temporal else image[band_mapping["B4"], :, :]
            nir = image[:, band_mapping["B8"], :, :] if has_temporal else image[band_mapping["B8"], :, :]
            results[index_name] = compute_evi(red, nir, blue)

        elif index_name_lower == "ndwi":
            green = image[:, band_mapping["B3"], :, :] if has_temporal else image[band_mapping["B3"], :, :]
            nir = image[:, band_mapping["B8"], :, :] if has_temporal else image[band_mapping["B8"], :, :]
            results[index_name] = compute_ndwi(green, nir)

        elif index_name_lower == "savi":
            red = image[:, band_mapping["B4"], :, :] if has_temporal else image[band_mapping["B4"], :, :]
            nir = image[:, band_mapping["B8"], :, :] if has_temporal else image[band_mapping["B8"], :, :]
            results[index_name] = compute_savi(red, nir)

        else:
            raise ValueError(f"Unknown index: {index_name}. Supported: ndvi, evi, ndwi, savi")

    return results


def add_indices_as_channels(
    image: torch.Tensor,
    indices: List[str] = ["ndvi"],
    band_mapping: Optional[Dict[str, int]] = None,
) -> torch.Tensor:
    """
    Compute vegetation indices and add them as additional channels.

    Args:
        image: Multi-spectral image [T, C, H, W] or [C, H, W]
        indices: List of indices to compute and add
        band_mapping: Custom band mapping (default: Sentinel-2)

    Returns:
        Image with indices as additional channels [T, C+len(indices), H, W]

    Example:
        >>> image = torch.rand(30, 10, 128, 128)  # 30 timesteps, 10 bands
        >>> image_with_indices = add_indices_as_channels(image, indices=["ndvi", "evi"])
        >>> image_with_indices.shape  # torch.Size([30, 12, 128, 128])
    """
    computed_indices = compute_indices_from_sentinel2(image, indices, band_mapping)

    # Stack indices as channels
    has_temporal = image.ndim == 4

    index_channels = []
    for index_name in indices:
        index_values = computed_indices[index_name]
        if has_temporal:
            # Add channel dimension: [T, H, W] -> [T, 1, H, W]
            index_values = index_values.unsqueeze(1)
        else:
            # Add channel dimension: [H, W] -> [1, H, W]
            index_values = index_values.unsqueeze(0)
        index_channels.append(index_values)

    # Concatenate with original image
    if index_channels:
        image_with_indices = torch.cat([image] + index_channels, dim=1 if has_temporal else 0)
    else:
        image_with_indices = image

    return image_with_indices

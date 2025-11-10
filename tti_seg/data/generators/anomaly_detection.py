"""
NDVI anomaly detection for synthetic Track-L dataset generation.

This module detects anomalies in NDVI time series that can serve as synthetic
hazard labels (e.g., drought, crop failure).
"""

from typing import Dict, Optional, Tuple

import torch
import numpy as np


def compute_ndvi_baseline(
    ndvi: torch.Tensor,
    method: str = "mean",
    baseline_period: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute baseline (normal) NDVI statistics for anomaly detection.

    Args:
        ndvi: NDVI time series [T, H, W] or [H, W] for single timestep
        method: Baseline computation method:
            - "mean": Use mean and std across time
            - "median": Use median and MAD across time
            - "rolling": Use rolling statistics (not yet implemented)
        baseline_period: Optional (start, end) timestep indices for baseline
            If None, uses entire time series

    Returns:
        Tuple of (baseline_value, baseline_std):
            - baseline_value: [H, W] - Mean or median NDVI
            - baseline_std: [H, W] - Standard deviation or MAD

    Example:
        >>> ndvi = torch.rand(40, 256, 256)  # 40 timesteps
        >>> baseline, std = compute_ndvi_baseline(ndvi, method="mean")
        >>> baseline.shape  # torch.Size([256, 256])
    """
    if ndvi.ndim == 2:
        # Single timestep - return as-is with zero std
        return ndvi, torch.zeros_like(ndvi)

    # Select baseline period
    if baseline_period is not None:
        start, end = baseline_period
        ndvi_baseline = ndvi[start:end]
    else:
        ndvi_baseline = ndvi

    if method == "mean":
        # Compute mean and std across time
        baseline_value = ndvi_baseline.mean(dim=0)  # [H, W]
        baseline_std = ndvi_baseline.std(dim=0)  # [H, W]

    elif method == "median":
        # Compute median and MAD (Median Absolute Deviation)
        baseline_value = ndvi_baseline.median(dim=0)[0]  # [H, W]

        # MAD = median(|X - median(X)|)
        mad = torch.median(torch.abs(ndvi_baseline - baseline_value.unsqueeze(0)), dim=0)[0]
        # Convert MAD to std estimate: std ≈ 1.4826 * MAD (for normal distribution)
        baseline_std = 1.4826 * mad

    elif method == "rolling":
        raise NotImplementedError("Rolling baseline not yet implemented")

    else:
        raise ValueError(f"Unknown baseline method: {method}")

    return baseline_value, baseline_std


def compute_ndvi_zscores(
    ndvi: torch.Tensor,
    baseline_value: torch.Tensor,
    baseline_std: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """
    Compute NDVI z-scores for anomaly detection.

    Z-score = (NDVI - baseline) / std

    Args:
        ndvi: NDVI time series [T, H, W]
        baseline_value: Baseline NDVI [H, W]
        baseline_std: Baseline standard deviation [H, W]
        epsilon: Small value to avoid division by zero

    Returns:
        Z-scores [T, H, W]

    Example:
        >>> ndvi = torch.rand(40, 256, 256)
        >>> baseline, std = compute_ndvi_baseline(ndvi)
        >>> zscores = compute_ndvi_zscores(ndvi, baseline, std)
        >>> # Z-scores indicate how many std deviations from baseline
    """
    # Expand baseline to match ndvi shape
    baseline_value = baseline_value.unsqueeze(0)  # [1, H, W]
    baseline_std = baseline_std.unsqueeze(0)  # [1, H, W]

    # Compute z-scores
    zscores = (ndvi - baseline_value) / (baseline_std + epsilon)

    return zscores


def detect_ndvi_anomalies(
    ndvi: torch.Tensor,
    baseline_value: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    z_threshold: float = -2.0,
    min_consecutive: int = 2,
    baseline_method: str = "mean",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Detect NDVI anomalies (vegetation stress events).

    An anomaly is detected when NDVI drops significantly below the baseline
    (z-score < threshold) for consecutive timesteps.

    Args:
        ndvi: NDVI time series [T, H, W]
        baseline_value: Pre-computed baseline [H, W] (if None, computed from data)
        baseline_std: Pre-computed std [H, W] (if None, computed from data)
        z_threshold: Z-score threshold for anomaly detection (default: -2.0)
        min_consecutive: Minimum consecutive timesteps below threshold
        baseline_method: Method to compute baseline if not provided

    Returns:
        Tuple of (anomaly_mask, event_timesteps):
            - anomaly_mask: [H, W] - Binary mask (1 = anomaly detected, 0 = normal)
            - event_timesteps: [H, W] - Timestep when anomaly first occurred
                (-1 for pixels with no anomaly)

    Example:
        >>> ndvi = torch.rand(40, 256, 256)
        >>> # Simulate some anomalies (low NDVI)
        >>> ndvi[20:25, 100:150, 100:150] *= 0.3  # Drop NDVI in region
        >>> anomaly_mask, event_time = detect_ndvi_anomalies(
        ...     ndvi, z_threshold=-2.0, min_consecutive=2
        ... )
        >>> anomaly_mask[100:150, 100:150].sum()  # Should detect the anomaly
    """
    T, H, W = ndvi.shape

    # Compute baseline if not provided
    if baseline_value is None or baseline_std is None:
        baseline_value, baseline_std = compute_ndvi_baseline(
            ndvi, method=baseline_method
        )

    # Compute z-scores
    zscores = compute_ndvi_zscores(ndvi, baseline_value, baseline_std)

    # Detect timesteps below threshold
    below_threshold = (zscores < z_threshold)  # [T, H, W]

    # Find consecutive runs
    anomaly_mask = torch.zeros(H, W, dtype=torch.bool)
    event_timesteps = torch.full((H, W), -1, dtype=torch.long)

    # For each pixel, find if it has min_consecutive anomalous timesteps
    for h in range(H):
        for w in range(W):
            pixel_below = below_threshold[:, h, w]  # [T]

            # Find runs of consecutive True values
            consecutive_count = 0
            first_anomaly_time = -1

            for t in range(T):
                if pixel_below[t]:
                    consecutive_count += 1
                    if first_anomaly_time == -1:
                        first_anomaly_time = t
                    if consecutive_count >= min_consecutive:
                        anomaly_mask[h, w] = True
                        event_timesteps[h, w] = first_anomaly_time
                        break  # Stop once we've detected an anomaly
                else:
                    consecutive_count = 0
                    first_anomaly_time = -1

    return anomaly_mask, event_timesteps


def detect_ndvi_anomalies_vectorized(
    ndvi: torch.Tensor,
    baseline_value: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    z_threshold: float = -2.0,
    min_consecutive: int = 2,
    baseline_method: str = "mean",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized version of NDVI anomaly detection (faster).

    Uses convolution to detect consecutive anomalous timesteps.

    Args:
        ndvi: NDVI time series [T, H, W]
        baseline_value: Pre-computed baseline [H, W]
        baseline_std: Pre-computed std [H, W]
        z_threshold: Z-score threshold
        min_consecutive: Minimum consecutive timesteps
        baseline_method: Baseline computation method

    Returns:
        Tuple of (anomaly_mask, event_timesteps)
    """
    T, H, W = ndvi.shape

    # Compute baseline if not provided
    if baseline_value is None or baseline_std is None:
        baseline_value, baseline_std = compute_ndvi_baseline(
            ndvi, method=baseline_method
        )

    # Compute z-scores
    zscores = compute_ndvi_zscores(ndvi, baseline_value, baseline_std)

    # Detect timesteps below threshold
    below_threshold = (zscores < z_threshold).float()  # [T, H, W]

    # Use 1D convolution along time to find consecutive runs
    # Reshape for conv1d: [H*W, 1, T]
    below_reshaped = below_threshold.permute(1, 2, 0).reshape(H * W, 1, T)

    # Create kernel for detecting consecutive runs
    kernel = torch.ones(1, 1, min_consecutive, device=below_reshaped.device)

    # Apply convolution
    import torch.nn.functional as F
    conv_result = F.conv1d(below_reshaped, kernel, padding=0)  # [H*W, 1, T-min_consecutive+1]

    # Check if any window has all consecutive values
    has_anomaly = (conv_result >= min_consecutive).any(dim=2).reshape(H, W)  # [H, W]

    # Find first timestep of anomaly for each pixel
    event_timesteps = torch.full((H, W), -1, dtype=torch.long)

    # For pixels with anomalies, find first occurrence
    if has_anomaly.any():
        anomaly_pixels = torch.where(has_anomaly)

        for i in range(len(anomaly_pixels[0])):
            h, w = anomaly_pixels[0][i].item(), anomaly_pixels[1][i].item()

            # Find first timestep where min_consecutive threshold is met
            pixel_below = below_threshold[:, h, w]

            consecutive_count = 0
            for t in range(T):
                if pixel_below[t]:
                    if consecutive_count == 0:
                        first_t = t
                    consecutive_count += 1
                    if consecutive_count >= min_consecutive:
                        event_timesteps[h, w] = first_t
                        break
                else:
                    consecutive_count = 0

    return has_anomaly, event_timesteps


def filter_anomalies_by_severity(
    anomaly_mask: torch.Tensor,
    ndvi: torch.Tensor,
    event_timesteps: torch.Tensor,
    min_drop_magnitude: float = 0.2,
) -> torch.Tensor:
    """
    Filter anomalies by severity (NDVI drop magnitude).

    Only keep anomalies where NDVI dropped by at least min_drop_magnitude
    from the pre-event baseline.

    Args:
        anomaly_mask: Binary anomaly mask [H, W]
        ndvi: NDVI time series [T, H, W]
        event_timesteps: Timestep of anomaly occurrence [H, W]
        min_drop_magnitude: Minimum NDVI drop required (default: 0.2)

    Returns:
        Filtered anomaly mask [H, W]

    Example:
        >>> # Only keep severe anomalies (>20% NDVI drop)
        >>> filtered_mask = filter_anomalies_by_severity(
        ...     anomaly_mask, ndvi, event_timesteps, min_drop_magnitude=0.2
        ... )
    """
    T, H, W = ndvi.shape
    filtered_mask = torch.zeros_like(anomaly_mask)

    anomaly_pixels = torch.where(anomaly_mask)

    for i in range(len(anomaly_pixels[0])):
        h, w = anomaly_pixels[0][i].item(), anomaly_pixels[1][i].item()
        event_t = event_timesteps[h, w].item()

        if event_t < 0:
            continue

        # Compute pre-event baseline (mean of 5 timesteps before event)
        pre_event_start = max(0, event_t - 5)
        pre_event_baseline = ndvi[pre_event_start:event_t, h, w].mean()

        # Compute NDVI at event
        event_ndvi = ndvi[event_t, h, w]

        # Check if drop magnitude is sufficient
        drop = pre_event_baseline - event_ndvi

        if drop >= min_drop_magnitude:
            filtered_mask[h, w] = True

    return filtered_mask


def compute_anomaly_statistics(
    anomaly_mask: torch.Tensor,
    event_timesteps: torch.Tensor,
    ndvi: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute statistics about detected anomalies.

    Args:
        anomaly_mask: Binary anomaly mask [H, W]
        event_timesteps: Timestep of anomaly occurrence [H, W]
        ndvi: NDVI time series [T, H, W]

    Returns:
        Dictionary with statistics:
            - num_anomalous_pixels: Number of pixels with anomalies
            - fraction_anomalous: Fraction of pixels with anomalies
            - mean_event_time: Average timestep of anomaly occurrence
            - std_event_time: Std of anomaly occurrence times

    Example:
        >>> stats = compute_anomaly_statistics(anomaly_mask, event_timesteps, ndvi)
        >>> print(f"Anomalous pixels: {stats['num_anomalous_pixels']}")
        >>> print(f"Mean event time: {stats['mean_event_time']:.1f}")
    """
    num_anomalous = anomaly_mask.sum().item()
    total_pixels = anomaly_mask.numel()

    stats = {
        "num_anomalous_pixels": num_anomalous,
        "fraction_anomalous": num_anomalous / total_pixels if total_pixels > 0 else 0.0,
    }

    # Compute event time statistics for anomalous pixels
    if num_anomalous > 0:
        anomalous_event_times = event_timesteps[anomaly_mask]
        stats["mean_event_time"] = anomalous_event_times.float().mean().item()
        stats["std_event_time"] = anomalous_event_times.float().std().item()
        stats["min_event_time"] = anomalous_event_times.min().item()
        stats["max_event_time"] = anomalous_event_times.max().item()
    else:
        stats["mean_event_time"] = -1.0
        stats["std_event_time"] = 0.0
        stats["min_event_time"] = -1
        stats["max_event_time"] = -1

    return stats

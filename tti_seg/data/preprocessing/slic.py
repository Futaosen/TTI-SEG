"""
SLIC (Simple Linear Iterative Clustering) superpixel segmentation.

This module provides utilities for generating superpixels from satellite imagery
to enforce spatial coherence in synthetic hazard labels.
"""

from typing import Optional, Tuple

import torch
import numpy as np


def slic_superpixels(
    image: torch.Tensor,
    n_segments: int = 100,
    compactness: float = 10.0,
    max_iter: int = 10,
    sigma: float = 0.0,
) -> torch.Tensor:
    """
    Compute SLIC superpixels for an image.

    This is a PyTorch wrapper around skimage's SLIC implementation.

    Args:
        image: Input image [C, H, W] or [H, W]
            For multi-channel, channels are used as features for clustering
        n_segments: Approximate number of superpixels to generate
        compactness: Balance between color/intensity similarity and spatial proximity
            Higher values give more weight to spatial proximity (more compact superpixels)
        max_iter: Maximum number of iterations for k-means
        sigma: Gaussian smoothing sigma before segmentation (0 = no smoothing)

    Returns:
        Superpixel labels [H, W] where each value is a superpixel ID

    Example:
        >>> # RGB image
        >>> image = torch.rand(3, 256, 256)
        >>> labels = slic_superpixels(image, n_segments=200, compactness=10.0)
        >>> labels.shape  # torch.Size([256, 256])
        >>> labels.max()  # ~200 (number of superpixels)

        >>> # Single-channel (e.g., NDVI)
        >>> ndvi = torch.rand(256, 256)
        >>> labels = slic_superpixels(ndvi, n_segments=100)
    """
    try:
        from skimage.segmentation import slic
    except ImportError:
        raise ImportError(
            "scikit-image is required for SLIC superpixels. "
            "Install with: pip install scikit-image"
        )

    # Convert to numpy
    if isinstance(image, torch.Tensor):
        image_np = image.cpu().numpy()
        was_tensor = True
    else:
        image_np = image
        was_tensor = False

    # Ensure image is [H, W, C] format for scikit-image
    if image_np.ndim == 3:
        # Convert from [C, H, W] to [H, W, C]
        image_np = np.transpose(image_np, (1, 2, 0))
    elif image_np.ndim == 2:
        # Single channel - expand to [H, W, 1]
        image_np = image_np[:, :, np.newaxis]
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {image_np.shape}")

    # Apply SLIC
    # Ensure channels are interpreted correctly across scikit-image versions
    try:
        labels_np = slic(
            image_np,
            n_segments=n_segments,
            compactness=compactness,
            max_num_iter=max_iter,
            sigma=sigma,
            start_label=0,
            channel_axis=-1,
            slic_zero=True,
        )
    except TypeError:
        # Fallback for older versions without channel_axis/slic_zero
        labels_np = slic(
            image_np,
            n_segments=n_segments,
            compactness=compactness,
            max_num_iter=max_iter,
            sigma=sigma,
            start_label=0,
        )

    # Convert back to tensor if input was tensor
    if was_tensor:
        labels = torch.from_numpy(labels_np).long()
    else:
        labels = labels_np

    return labels


def aggregate_labels_by_superpixels(
    pixel_labels: torch.Tensor,
    superpixel_labels: torch.Tensor,
    threshold: float = 0.5,
    mode: str = "majority",
) -> torch.Tensor:
    """
    Aggregate pixel-level labels to superpixel-level labels.

    This enforces spatial coherence: if a certain fraction of pixels in a
    superpixel have a label, the entire superpixel gets that label.

    Args:
        pixel_labels: Pixel-level binary labels [H, W] (0 or 1)
        superpixel_labels: Superpixel segmentation [H, W] (superpixel IDs)
        threshold: Fraction of pixels in superpixel that must have label=1
            for the entire superpixel to be labeled as 1
        mode: Aggregation mode:
            - "majority": Use majority vote (threshold is fraction threshold)
            - "any": Label superpixel as 1 if any pixel is 1
            - "all": Label superpixel as 1 only if all pixels are 1

    Returns:
        Aggregated labels [H, W] with same shape as input,
        but with spatially coherent regions

    Example:
        >>> # Pixel-level anomaly detection (noisy)
        >>> pixel_labels = torch.rand(256, 256) > 0.8  # Sparse anomalies
        >>>
        >>> # Generate superpixels
        >>> image = torch.rand(3, 256, 256)
        >>> superpixels = slic_superpixels(image, n_segments=100)
        >>>
        >>> # Aggregate to superpixel level (enforces spatial coherence)
        >>> aggregated = aggregate_labels_by_superpixels(
        ...     pixel_labels.float(), superpixels, threshold=0.3
        ... )
        >>> # Now anomalies form contiguous regions
    """
    # Get unique superpixel IDs
    unique_superpixels = torch.unique(superpixel_labels)

    # Initialize output
    aggregated_labels = torch.zeros_like(pixel_labels)

    # Process each superpixel
    for sp_id in unique_superpixels:
        # Get mask for this superpixel
        sp_mask = (superpixel_labels == sp_id)

        # Get labels within this superpixel
        sp_labels = pixel_labels[sp_mask]

        if mode == "majority":
            # Compute fraction of positive labels
            fraction_positive = sp_labels.float().mean()

            # Label entire superpixel if fraction exceeds threshold
            if fraction_positive >= threshold:
                aggregated_labels[sp_mask] = 1.0

        elif mode == "any":
            # Label superpixel as 1 if any pixel is 1
            if sp_labels.any():
                aggregated_labels[sp_mask] = 1.0

        elif mode == "all":
            # Label superpixel as 1 only if all pixels are 1
            if sp_labels.all():
                aggregated_labels[sp_mask] = 1.0

        else:
            raise ValueError(f"Unknown mode: {mode}")

    return aggregated_labels


def filter_small_superpixels(
    superpixel_labels: torch.Tensor,
    min_size: int = 10,
) -> torch.Tensor:
    """
    Remove small superpixels by merging them with neighbors.

    Args:
        superpixel_labels: Superpixel segmentation [H, W]
        min_size: Minimum number of pixels per superpixel

    Returns:
        Filtered superpixel labels [H, W]

    Example:
        >>> labels = slic_superpixels(image, n_segments=200)
        >>> filtered = filter_small_superpixels(labels, min_size=20)
    """
    unique_labels = torch.unique(superpixel_labels)
    filtered_labels = superpixel_labels.clone()

    for label in unique_labels:
        mask = (superpixel_labels == label)
        size = mask.sum()

        if size < min_size:
            # Find neighboring superpixel to merge with
            # Simple approach: expand mask by 1 pixel and find most common neighbor
            import torch.nn.functional as F

            # Dilate mask
            mask_float = mask.float().unsqueeze(0).unsqueeze(0)
            kernel = torch.ones(1, 1, 3, 3, device=mask.device)
            dilated = F.conv2d(mask_float, kernel, padding=1) > 0
            dilated = dilated.squeeze(0).squeeze(0)

            # Find neighbors (pixels in dilated but not in original mask)
            neighbor_mask = dilated & ~mask

            if neighbor_mask.any():
                # Get most common neighboring superpixel
                neighbor_labels = filtered_labels[neighbor_mask]
                most_common = neighbor_labels.mode()[0]

                # Merge this superpixel with the neighbor
                filtered_labels[mask] = most_common

    # Relabel to be consecutive
    unique_after = torch.unique(filtered_labels)
    relabeled = torch.zeros_like(filtered_labels)
    for new_id, old_id in enumerate(unique_after):
        relabeled[filtered_labels == old_id] = new_id

    return relabeled


def visualize_superpixels(
    image: torch.Tensor,
    superpixel_labels: torch.Tensor,
    boundary_color: Tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> torch.Tensor:
    """
    Visualize superpixel boundaries on an image.

    Args:
        image: RGB image [3, H, W] (normalized to [0, 1])
        superpixel_labels: Superpixel segmentation [H, W]
        boundary_color: RGB color for boundaries (default: red)

    Returns:
        Image with superpixel boundaries [3, H, W]

    Example:
        >>> image = torch.rand(3, 256, 256)
        >>> labels = slic_superpixels(image, n_segments=100)
        >>> vis = visualize_superpixels(image, labels)
        >>>
        >>> # Display with matplotlib
        >>> import matplotlib.pyplot as plt
        >>> plt.imshow(vis.permute(1, 2, 0))
    """
    try:
        from skimage.segmentation import mark_boundaries
    except ImportError:
        raise ImportError("scikit-image required for visualization")

    # Convert to numpy and [H, W, C] format
    image_np = image.cpu().numpy().transpose(1, 2, 0)
    labels_np = superpixel_labels.cpu().numpy()

    # Mark boundaries
    marked = mark_boundaries(
        image_np,
        labels_np,
        color=boundary_color,
        mode='thick',
    )

    # Convert back to tensor [3, H, W]
    marked_tensor = torch.from_numpy(marked).permute(2, 0, 1).float()

    return marked_tensor


def compute_superpixel_features(
    image: torch.Tensor,
    superpixel_labels: torch.Tensor,
) -> torch.Tensor:
    """
    Compute mean feature vector for each superpixel.

    Args:
        image: Multi-channel image [C, H, W]
        superpixel_labels: Superpixel segmentation [H, W]

    Returns:
        Features [N, C] where N is number of superpixels

    Example:
        >>> image = torch.rand(10, 256, 256)  # 10 channels
        >>> labels = slic_superpixels(image, n_segments=100)
        >>> features = compute_superpixel_features(image, labels)
        >>> features.shape  # torch.Size([100, 10])
    """
    C = image.shape[0]
    unique_labels = torch.unique(superpixel_labels)
    num_superpixels = len(unique_labels)

    features = torch.zeros(num_superpixels, C, device=image.device)

    for i, label in enumerate(unique_labels):
        mask = (superpixel_labels == label)
        # Compute mean across spatial dimensions for this superpixel
        sp_pixels = image[:, mask]  # [C, num_pixels_in_superpixel]
        features[i] = sp_pixels.mean(dim=1)

    return features

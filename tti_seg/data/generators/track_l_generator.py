"""
Track-L synthetic hazard dataset generator.

This module generates synthetic agricultural hazard labels from Sentinel-2 imagery
using NDVI anomaly detection and SLIC superpixel segmentation.

Pipeline:
1. Load Sentinel-2 imagery (multi-temporal)
2. Compute NDVI time series
3. Apply cloud masking
4. Detect NDVI anomalies (z-score based)
5. Apply SLIC superpixel segmentation
6. Aggregate anomalies to superpixel level
7. Generate binary hazard masks
8. Save to Zarr format
"""

from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import logging

import torch
import numpy as np
import zarr

from tti_seg.data.preprocessing.indices import compute_ndvi
from tti_seg.data.preprocessing.cloud_mask import (
    apply_qa60_cloud_mask,
    compute_cloud_fraction,
    filter_cloudy_timesteps,
)
from tti_seg.data.preprocessing.slic import (
    slic_superpixels,
    aggregate_labels_by_superpixels,
    filter_small_superpixels,
)
from tti_seg.data.generators.anomaly_detection import (
    compute_ndvi_baseline,
    detect_ndvi_anomalies_vectorized,
    filter_anomalies_by_severity,
    compute_anomaly_statistics,
)

logger = logging.getLogger(__name__)


class TrackLGenerator:
    """
    Generate synthetic hazard labels from Sentinel-2 imagery.

    This generator detects NDVI anomalies and uses SLIC superpixels to
    enforce spatial coherence, creating field-level hazard labels.

    Example:
        >>> generator = TrackLGenerator(
        ...     z_threshold=-2.0,
        ...     min_consecutive=2,
        ...     n_superpixels=200,
        ...     superpixel_compactness=10.0,
        ... )
        >>>
        >>> # Generate hazard labels for a region
        >>> result = generator.generate(
        ...     image=sentinel2_image,  # [T, C, H, W]
        ...     qa60=qa60_band,         # [T, H, W]
        ... )
        >>>
        >>> hazard_mask = result["hazard_mask"]  # [H, W]
        >>> event_times = result["event_timesteps"]  # [H, W]
    """

    def __init__(
        self,
        # Anomaly detection parameters
        z_threshold: float = -2.0,
        min_consecutive: int = 2,
        min_drop_magnitude: float = 0.2,
        baseline_method: str = "mean",
        baseline_period: Optional[Tuple[int, int]] = None,
        # Cloud masking parameters
        max_cloud_fraction: float = 0.3,
        mask_clouds: bool = True,
        mask_cirrus: bool = True,
        # SLIC superpixel parameters
        n_superpixels: int = 200,
        superpixel_compactness: float = 10.0,
        min_superpixel_size: int = 10,
        # Aggregation parameters
        aggregation_threshold: float = 0.3,
        aggregation_mode: str = "majority",
        # Sentinel-2 band indices
        red_band_idx: int = 3,
        nir_band_idx: int = 7,
    ):
        """
        Initialize Track-L generator.

        Args:
            z_threshold: Z-score threshold for anomaly detection (default: -2.0)
            min_consecutive: Minimum consecutive anomalous timesteps (default: 2)
            min_drop_magnitude: Minimum NDVI drop to be considered anomaly (default: 0.2)
            baseline_method: Baseline computation method ("mean" or "median")
            baseline_period: Optional (start, end) timestep indices for baseline
            max_cloud_fraction: Maximum cloud fraction per timestep (default: 0.3)
            mask_clouds: Whether to mask clouds from QA60 band
            mask_cirrus: Whether to mask cirrus from QA60 band
            n_superpixels: Number of superpixels to generate (default: 200)
            superpixel_compactness: SLIC compactness parameter (default: 10.0)
            min_superpixel_size: Minimum pixels per superpixel (default: 10)
            aggregation_threshold: Fraction threshold for superpixel labeling (default: 0.3)
            aggregation_mode: Aggregation mode ("majority", "any", "all")
            red_band_idx: Index of red band in Sentinel-2 (default: 3 for B4)
            nir_band_idx: Index of NIR band in Sentinel-2 (default: 7 for B8)
        """
        # Anomaly detection
        self.z_threshold = z_threshold
        self.min_consecutive = min_consecutive
        self.min_drop_magnitude = min_drop_magnitude
        self.baseline_method = baseline_method
        self.baseline_period = baseline_period

        # Cloud masking
        self.max_cloud_fraction = max_cloud_fraction
        self.mask_clouds = mask_clouds
        self.mask_cirrus = mask_cirrus

        # SLIC superpixels
        self.n_superpixels = n_superpixels
        self.superpixel_compactness = superpixel_compactness
        self.min_superpixel_size = min_superpixel_size

        # Aggregation
        self.aggregation_threshold = aggregation_threshold
        self.aggregation_mode = aggregation_mode

        # Band indices
        self.red_band_idx = red_band_idx
        self.nir_band_idx = nir_band_idx

    def generate(
        self,
        image: torch.Tensor,
        qa60: Optional[torch.Tensor] = None,
        return_intermediate: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate synthetic hazard labels from Sentinel-2 imagery.

        Args:
            image: Sentinel-2 image [T, C, H, W]
            qa60: Optional QA60 cloud mask band [T, H, W]
            return_intermediate: If True, return intermediate results (NDVI, superpixels, etc.)

        Returns:
            Dictionary containing:
                - hazard_mask: Binary hazard mask [H, W] (1 = hazard, 0 = normal)
                - event_timesteps: Timestep when hazard first occurred [H, W] (-1 = no hazard)
                - statistics: Dict with anomaly statistics
                - (optional) intermediate results if return_intermediate=True

        Example:
            >>> result = generator.generate(image, qa60)
            >>> hazard_mask = result["hazard_mask"]
            >>> print(f"Fraction of pixels affected: {hazard_mask.float().mean():.2%}")
        """
        T, C, H, W = image.shape
        logger.info(f"Generating Track-L labels for image: {image.shape}")

        results = {}

        # Step 1: Apply cloud masking
        if qa60 is not None:
            logger.info("Applying cloud masking...")
            image_masked, cloud_mask = self._apply_cloud_masking(image, qa60)
        else:
            logger.warning("No QA60 band provided, skipping cloud masking")
            image_masked = image
            cloud_mask = torch.zeros(T, H, W, dtype=torch.bool)

        # Step 2: Compute NDVI time series
        logger.info("Computing NDVI time series...")
        ndvi = self._compute_ndvi(image_masked)
        if return_intermediate:
            results["ndvi"] = ndvi
            results["cloud_mask"] = cloud_mask

        # Step 3: Detect NDVI anomalies
        logger.info("Detecting NDVI anomalies...")
        anomaly_mask, event_timesteps = self._detect_anomalies(ndvi)
        if return_intermediate:
            results["pixel_anomalies"] = anomaly_mask.clone()

        # Step 4: Filter by severity
        logger.info("Filtering anomalies by severity...")
        anomaly_mask = filter_anomalies_by_severity(
            anomaly_mask,
            ndvi,
            event_timesteps,
            min_drop_magnitude=self.min_drop_magnitude,
        )

        # Step 5: Generate superpixels
        logger.info("Generating SLIC superpixels...")
        superpixels = self._generate_superpixels(image_masked)
        if return_intermediate:
            results["superpixels"] = superpixels

        # Step 6: Aggregate to superpixel level
        logger.info("Aggregating anomalies to superpixel level...")
        hazard_mask = aggregate_labels_by_superpixels(
            anomaly_mask.float(),
            superpixels,
            threshold=self.aggregation_threshold,
            mode=self.aggregation_mode,
        )

        # Step 7: Compute statistics
        statistics = compute_anomaly_statistics(
            hazard_mask.bool(),
            event_timesteps,
            ndvi,
        )
        logger.info(
            f"Generated hazard labels: {statistics['num_anomalous_pixels']} pixels "
            f"({statistics['fraction_anomalous']:.2%})"
        )

        # Prepare output
        results.update({
            "hazard_mask": hazard_mask.bool(),
            "event_timesteps": event_timesteps,
            "statistics": statistics,
        })

        return results

    def _apply_cloud_masking(
        self,
        image: torch.Tensor,
        qa60: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply cloud masking and filter cloudy timesteps."""
        T, C, H, W = image.shape

        # Apply QA60 cloud mask
        image_masked, cloud_mask = apply_qa60_cloud_mask(
            image,
            qa60,
            mask_clouds=self.mask_clouds,
            mask_cirrus=self.mask_cirrus,
        )

        # Filter timesteps with excessive clouds
        cloud_fractions = compute_cloud_fraction(cloud_mask)
        cloudy_timesteps = cloud_fractions > self.max_cloud_fraction

        if cloudy_timesteps.any():
            n_cloudy = cloudy_timesteps.sum().item()
            logger.info(f"Filtering {n_cloudy}/{T} cloudy timesteps")

            # Keep only clear timesteps
            clear_mask = ~cloudy_timesteps
            image_masked = image_masked[clear_mask]
            cloud_mask = cloud_mask[clear_mask]

        return image_masked, cloud_mask

    def _compute_ndvi(self, image: torch.Tensor) -> torch.Tensor:
        """Compute NDVI from Sentinel-2 bands."""
        red = image[:, self.red_band_idx]  # [T, H, W]
        nir = image[:, self.nir_band_idx]  # [T, H, W]

        ndvi = compute_ndvi(red, nir)
        return ndvi

    def _detect_anomalies(
        self,
        ndvi: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Detect NDVI anomalies using z-score method."""
        # Compute baseline
        baseline_value, baseline_std = compute_ndvi_baseline(
            ndvi,
            method=self.baseline_method,
            baseline_period=self.baseline_period,
        )

        # Detect anomalies (vectorized for speed)
        anomaly_mask, event_timesteps = detect_ndvi_anomalies_vectorized(
            ndvi,
            baseline_value=baseline_value,
            baseline_std=baseline_std,
            z_threshold=self.z_threshold,
            min_consecutive=self.min_consecutive,
        )

        return anomaly_mask, event_timesteps

    def _generate_superpixels(self, image: torch.Tensor) -> torch.Tensor:
        """Generate SLIC superpixels from multi-temporal image."""
        T, C, H, W = image.shape

        # Use temporal mean as reference image for superpixel generation
        # This ensures superpixels are based on overall field characteristics
        mean_image = image.mean(dim=0)  # [C, H, W]

        # Generate superpixels
        superpixels = slic_superpixels(
            mean_image,
            n_segments=self.n_superpixels,
            compactness=self.superpixel_compactness,
        )

        # Filter small superpixels
        if self.min_superpixel_size > 0:
            superpixels = filter_small_superpixels(
                superpixels,
                min_size=self.min_superpixel_size,
            )

        return superpixels

    def generate_batch(
        self,
        images: List[torch.Tensor],
        qa60_list: Optional[List[torch.Tensor]] = None,
        return_intermediate: bool = False,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Generate hazard labels for a batch of images.

        Args:
            images: List of Sentinel-2 images, each [T, C, H, W]
            qa60_list: Optional list of QA60 bands, each [T, H, W]
            return_intermediate: If True, return intermediate results

        Returns:
            List of result dictionaries, one per image

        Example:
            >>> results = generator.generate_batch(images, qa60_list)
            >>> for i, result in enumerate(results):
            ...     print(f"Image {i}: {result['statistics']['fraction_anomalous']:.2%}")
        """
        if qa60_list is None:
            qa60_list = [None] * len(images)

        results = []
        for i, (image, qa60) in enumerate(zip(images, qa60_list)):
            logger.info(f"Processing image {i+1}/{len(images)}")
            result = self.generate(
                image,
                qa60=qa60,
                return_intermediate=return_intermediate,
            )
            results.append(result)

        return results

    def save_to_zarr(
        self,
        output_path: Union[str, Path],
        images: List[torch.Tensor],
        results: List[Dict[str, torch.Tensor]],
        metadata: Optional[Dict] = None,
        chunk_size: Tuple[int, int, int, int] = (1, 10, 128, 128),
    ):
        """
        Save generated dataset to Zarr format.

        Args:
            output_path: Path to output Zarr directory
            images: List of Sentinel-2 images
            results: List of generation results from generate() or generate_batch()
            metadata: Optional metadata dictionary
            chunk_size: Chunk size for Zarr arrays (T, C, H, W)

        Example:
            >>> images = [...]  # Load images
            >>> results = generator.generate_batch(images)
            >>> generator.save_to_zarr(
            ...     "data/processed/track_l.zarr",
            ...     images,
            ...     results,
            ...     metadata={"region": "Iowa", "year": 2020}
            ... )
        """
        output_path = Path(output_path)
        logger.info(f"Saving dataset to {output_path}")

        # Create Zarr group
        root = zarr.open_group(str(output_path), mode="w")

        # Stack images and labels
        images_array = torch.stack(images, dim=0).numpy()  # [N, T, C, H, W]
        hazard_masks = torch.stack(
            [r["hazard_mask"] for r in results], dim=0
        ).numpy()  # [N, H, W]
        event_times = torch.stack(
            [r["event_timesteps"] for r in results], dim=0
        ).numpy()  # [N, H, W]

        # Create datasets
        root.create_dataset(
            "images",
            data=images_array,
            shape=images_array.shape,
            chunks=(1, *chunk_size),
            dtype=np.float32,
        )

        root.create_dataset(
            "hazard_masks",
            data=hazard_masks,
            shape=hazard_masks.shape,
            chunks=(1, chunk_size[-2], chunk_size[-1]),
            dtype=bool,
        )

        root.create_dataset(
            "event_timesteps",
            data=event_times,
            shape=event_times.shape,
            chunks=(1, chunk_size[-2], chunk_size[-1]),
            dtype=np.int16,
        )

        # Save metadata
        if metadata is None:
            metadata = {}

        metadata.update({
            "generator_config": {
                "z_threshold": self.z_threshold,
                "min_consecutive": self.min_consecutive,
                "min_drop_magnitude": self.min_drop_magnitude,
                "n_superpixels": self.n_superpixels,
                "superpixel_compactness": self.superpixel_compactness,
                "aggregation_threshold": self.aggregation_threshold,
            },
            "num_samples": len(images),
            "image_shape": list(images[0].shape),
        })

        root.attrs.update(metadata)

        logger.info(
            f"Saved {len(images)} samples to {output_path} "
            f"(images: {images_array.nbytes / 1e9:.2f} GB)"
        )


def generate_track_l_from_torchgeo(
    dataset_name: str,
    root: str,
    output_path: Union[str, Path],
    num_samples: int = 100,
    generator_config: Optional[Dict] = None,
    seed: int = 42,
):
    """
    Generate Track-L dataset from TorchGeo dataset.

    This is a convenience function for generating Track-L labels from
    existing satellite imagery datasets (e.g., PASTIS, Sentinel-2 tiles).

    Args:
        dataset_name: Name of TorchGeo dataset ("pastis", "sentinel2", etc.)
        root: Root directory for source dataset
        output_path: Path to save generated Track-L dataset
        num_samples: Number of samples to generate
        generator_config: Configuration for TrackLGenerator
        seed: Random seed for reproducibility

    Example:
        >>> # Generate Track-L from PASTIS dataset
        >>> generate_track_l_from_torchgeo(
        ...     dataset_name="pastis",
        ...     root="data/raw/pastis",
        ...     output_path="data/processed/track_l_pastis.zarr",
        ...     num_samples=500,
        ...     generator_config={"z_threshold": -2.5, "n_superpixels": 150}
        ... )
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load source dataset
    if dataset_name == "pastis":
        from torchgeo.datasets import PASTIS
        dataset = PASTIS(root=root, download=False)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # Initialize generator
    if generator_config is None:
        generator_config = {}
    generator = TrackLGenerator(**generator_config)

    # Generate labels
    images = []
    qa60_list = []

    logger.info(f"Loading {num_samples} samples from {dataset_name}...")
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        image = sample["image"]  # [T, C, H, W]
        images.append(image)

        # PASTIS doesn't have QA60, so we skip cloud masking
        qa60_list.append(None)

    logger.info(f"Generating hazard labels...")
    results = generator.generate_batch(images, qa60_list)

    # Save to Zarr
    generator.save_to_zarr(
        output_path,
        images,
        results,
        metadata={
            "source_dataset": dataset_name,
            "source_root": root,
            "num_samples": num_samples,
            "seed": seed,
        },
    )

    logger.info(f"Track-L generation complete! Saved to {output_path}")

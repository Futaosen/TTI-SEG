#!/usr/bin/env python
"""
Generate Track-L synthetic hazard dataset from satellite imagery.

This script generates synthetic agricultural hazard labels using NDVI anomaly
detection and SLIC superpixel segmentation.

Example usage:
    # Generate from PASTIS dataset
    python scripts/preprocessing/prepare_track_l.py \
        --source-dataset pastis \
        --source-root data/raw/pastis \
        --output-path data/processed/track_l.zarr \
        --num-samples 500 \
        --z-threshold -2.0 \
        --n-superpixels 200

    # Generate with custom parameters
    python scripts/preprocessing/prepare_track_l.py \
        --source-dataset pastis \
        --source-root data/raw/pastis \
        --output-path data/processed/track_l_aggressive.zarr \
        --num-samples 1000 \
        --z-threshold -2.5 \
        --min-consecutive 3 \
        --min-drop-magnitude 0.25 \
        --n-superpixels 150 \
        --aggregation-threshold 0.4
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from tqdm import tqdm

from tti_seg.data.generators.track_l_generator import (
    TrackLGenerator,
    generate_track_l_from_torchgeo,
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate Track-L synthetic hazard dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input/output
    parser.add_argument(
        "--source-dataset",
        type=str,
        required=True,
        choices=["pastis", "sentinel2"],
        help="Source dataset name",
    )
    parser.add_argument(
        "--source-root",
        type=str,
        required=True,
        help="Root directory of source dataset",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Output path for generated Zarr dataset",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of samples to generate",
    )

    # Anomaly detection parameters
    parser.add_argument(
        "--z-threshold",
        type=float,
        default=-2.0,
        help="Z-score threshold for anomaly detection (more negative = stricter)",
    )
    parser.add_argument(
        "--min-consecutive",
        type=int,
        default=2,
        help="Minimum consecutive anomalous timesteps",
    )
    parser.add_argument(
        "--min-drop-magnitude",
        type=float,
        default=0.2,
        help="Minimum NDVI drop magnitude to be considered anomaly",
    )
    parser.add_argument(
        "--baseline-method",
        type=str,
        default="mean",
        choices=["mean", "median"],
        help="Baseline computation method",
    )

    # Cloud masking parameters
    parser.add_argument(
        "--max-cloud-fraction",
        type=float,
        default=0.3,
        help="Maximum cloud fraction per timestep",
    )
    parser.add_argument(
        "--no-mask-clouds",
        action="store_true",
        help="Disable cloud masking",
    )
    parser.add_argument(
        "--no-mask-cirrus",
        action="store_true",
        help="Disable cirrus masking",
    )

    # SLIC superpixel parameters
    parser.add_argument(
        "--n-superpixels",
        type=int,
        default=200,
        help="Number of superpixels to generate",
    )
    parser.add_argument(
        "--superpixel-compactness",
        type=float,
        default=10.0,
        help="SLIC compactness parameter (higher = more compact)",
    )
    parser.add_argument(
        "--min-superpixel-size",
        type=int,
        default=10,
        help="Minimum pixels per superpixel",
    )

    # Aggregation parameters
    parser.add_argument(
        "--aggregation-threshold",
        type=float,
        default=0.3,
        help="Fraction threshold for superpixel labeling",
    )
    parser.add_argument(
        "--aggregation-mode",
        type=str,
        default="majority",
        choices=["majority", "any", "all"],
        help="Aggregation mode for superpixel labeling",
    )

    # Sentinel-2 band indices (if needed)
    parser.add_argument(
        "--red-band-idx",
        type=int,
        default=3,
        help="Index of red band in Sentinel-2 (default: 3 for B4)",
    )
    parser.add_argument(
        "--nir-band-idx",
        type=int,
        default=7,
        help="Index of NIR band in Sentinel-2 (default: 7 for B8)",
    )

    # Other
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Batch size for processing (higher = faster but more memory)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate generated dataset after creation",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output path without prompting",
    )

    return parser.parse_args()


def validate_dataset(output_path: Path):
    """
    Validate generated dataset.

    Args:
        output_path: Path to Zarr dataset

    Raises:
        ValueError: If dataset is invalid
    """
    logger.info("Validating dataset...")

    import zarr

    root = zarr.open_group(str(output_path), mode="r")

    # Check required arrays
    required_arrays = ["images", "hazard_masks", "event_timesteps"]
    for array_name in required_arrays:
        if array_name not in root:
            raise ValueError(f"Missing required array: {array_name}")

    # Check shapes match
    images = root["images"]
    hazard_masks = root["hazard_masks"]
    event_timesteps = root["event_timesteps"]

    n_samples = images.shape[0]
    if hazard_masks.shape[0] != n_samples:
        raise ValueError("Number of samples mismatch between images and hazard_masks")
    if event_timesteps.shape[0] != n_samples:
        raise ValueError("Number of samples mismatch between images and event_timesteps")

    # Check spatial dimensions
    if images.shape[-2:] != hazard_masks.shape[-2:]:
        raise ValueError("Spatial dimensions mismatch")

    # Check metadata
    if "generator_config" not in root.attrs:
        logger.warning("Missing generator_config in metadata")

    # Compute statistics
    logger.info(f"Dataset validation passed!")
    logger.info(f"  - Number of samples: {n_samples}")
    logger.info(f"  - Image shape: {images.shape}")
    logger.info(f"  - Hazard mask shape: {hazard_masks.shape}")

    # Sample some hazard statistics
    sample_indices = np.random.choice(n_samples, min(10, n_samples), replace=False)
    hazard_fractions = []
    for idx in sample_indices:
        mask = hazard_masks[idx]
        fraction = mask.sum() / mask.size
        hazard_fractions.append(fraction)

    logger.info(f"  - Mean hazard fraction (sampled): {np.mean(hazard_fractions):.2%}")
    logger.info(f"  - Std hazard fraction (sampled): {np.std(hazard_fractions):.2%}")


def main():
    """Main entry point."""
    args = parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Validate paths
    source_root = Path(args.source_root)
    if not source_root.exists():
        logger.error(f"Source dataset not found: {source_root}")
        sys.exit(1)

    output_path = Path(args.output_path)
    if output_path.exists():
        if args.force:
            logger.warning(f"Output path exists, removing: {output_path}")
            import shutil
            shutil.rmtree(output_path)
        else:
            logger.warning(f"Output path already exists: {output_path}")
            response = input("Overwrite? [y/N]: ")
            if response.lower() != "y":
                logger.info("Aborted.")
                sys.exit(0)
            # User confirmed; remove existing path
            import shutil
            shutil.rmtree(output_path)

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build generator configuration
    generator_config = {
        "z_threshold": args.z_threshold,
        "min_consecutive": args.min_consecutive,
        "min_drop_magnitude": args.min_drop_magnitude,
        "baseline_method": args.baseline_method,
        "max_cloud_fraction": args.max_cloud_fraction,
        "mask_clouds": not args.no_mask_clouds,
        "mask_cirrus": not args.no_mask_cirrus,
        "n_superpixels": args.n_superpixels,
        "superpixel_compactness": args.superpixel_compactness,
        "min_superpixel_size": args.min_superpixel_size,
        "aggregation_threshold": args.aggregation_threshold,
        "aggregation_mode": args.aggregation_mode,
        "red_band_idx": args.red_band_idx,
        "nir_band_idx": args.nir_band_idx,
    }

    # Log configuration
    logger.info("=" * 60)
    logger.info("Track-L Dataset Generation")
    logger.info("=" * 60)
    logger.info(f"Source dataset: {args.source_dataset}")
    logger.info(f"Source root: {args.source_root}")
    logger.info(f"Output path: {args.output_path}")
    logger.info(f"Number of samples: {args.num_samples}")
    logger.info(f"Seed: {args.seed}")
    logger.info("")
    logger.info("Generator Configuration:")
    for key, value in generator_config.items():
        logger.info(f"  {key}: {value}")
    logger.info("=" * 60)

    # Generate dataset using convenience function
    try:
        generate_track_l_from_torchgeo(
            dataset_name=args.source_dataset,
            root=str(source_root),
            output_path=output_path,
            num_samples=args.num_samples,
            generator_config=generator_config,
            seed=args.seed,
        )
    except Exception as e:
        logger.error(f"Dataset generation failed: {e}")
        sys.exit(1)

    # Validate if requested
    if args.validate:
        try:
            validate_dataset(output_path)
        except Exception as e:
            logger.error(f"Dataset validation failed: {e}")
            sys.exit(1)

    logger.info("=" * 60)
    logger.info("Track-L dataset generation complete!")
    logger.info(f"Dataset saved to: {output_path}")
    logger.info("=" * 60)
    logger.info("")
    logger.info("Next steps:")
    logger.info(f"  1. Load dataset: dataset = TrackLDataset('{output_path}')")
    logger.info("  2. Inspect samples: dataset.plot_sample(0)")
    logger.info("  3. Check statistics: dataset.compute_dataset_statistics()")
    logger.info("")


if __name__ == "__main__":
    main()

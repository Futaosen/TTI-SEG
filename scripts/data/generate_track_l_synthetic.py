#!/usr/bin/env python3
"""
Generate Track-L synthetic dataset using the project's TrackLGenerator.

Creates random Sentinel-2-like multi-temporal samples (T×C×H×W with 10 bands),
then applies the Track-L anomaly pipeline to produce hazard_masks and event_timesteps,
and saves to Zarr in a format compatible with TrackLDataset.
"""

import sys
from pathlib import Path
import numpy as np
import torch


def generate_track_l(
    output_dir: str = "./data/track_l/full",
    num_samples: int = 200,
    num_timesteps: int = 30,
    image_size: int = 128,
    seed: int = 42,
) -> bool:
    from tti_seg.data.generators.track_l_generator import TrackLGenerator

    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zarr_path = out_dir / "track_l.zarr"

    print("=" * 70)
    print("Track-L Synthetic Dataset Generation")
    print("=" * 70)
    print(f"Samples: {num_samples}")
    print(f"Timesteps: {num_timesteps}")
    print(f"Image size: {image_size}×{image_size}")
    print(f"Output: {zarr_path}")

    # Create synthetic multi-spectral images (10 spectral channels)
    # Include patterns in Red (B4 index=3) and NIR (B8 index=7) to enable anomalies
    images = []
    for _ in range(num_samples):
        img = torch.rand(num_timesteps, 10, image_size, image_size)
        # Simulate realistic ranges for red & nir
        img[:, 3] = torch.rand(num_timesteps, image_size, image_size) * 0.3  # B4
        img[:, 7] = torch.rand(num_timesteps, image_size, image_size) * 0.5 + 0.5  # B8
        images.append(img)

    # Generate labels using pipeline
    gen = TrackLGenerator(n_superpixels=200)
    print("Generating hazard masks via anomaly detection + SLIC…")
    results = gen.generate_batch(images)

    # Save to zarr
    print("Saving to Zarr…")
    gen.save_to_zarr(
        zarr_path,
        images,
        results,
        metadata={"source": "synthetic", "num_samples": num_samples, "seed": seed},
        chunk_size=(1, min(10, num_timesteps), image_size, image_size),
    )

    print("\n✅ Generation complete")
    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate Track-L synthetic dataset")
    parser.add_argument("--output-dir", default="./data/track_l/full")
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--num-timesteps", type=int, default=30)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ok = generate_track_l(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        num_timesteps=args.num_timesteps,
        image_size=args.image_size,
        seed=args.seed,
    )
    sys.exit(0 if ok else 1)


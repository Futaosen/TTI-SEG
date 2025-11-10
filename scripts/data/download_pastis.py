#!/usr/bin/env python3
"""
Download PASTIS dataset using TorchGeo.

This script downloads the PASTIS dataset to the specified root directory.
It verifies by instantiating the dataset and reading a first sample.
"""

import sys
from pathlib import Path


def download_pastis(root_dir: str = "./data/pastis") -> bool:
    print("=" * 70)
    print("PASTIS Dataset Download")
    print("=" * 70)

    root_path = Path(root_dir)
    root_path.mkdir(parents=True, exist_ok=True)

    print("\n📦 Dataset Information:")
    print("   Name: PASTIS (Panoptic Agricultural Satellite TIme Series)")
    print("   Size: ~29 GB (compressed)")
    print("   Samples: 2,433 time series patches")
    print("   Resolution: 128×128 pixels")
    print("   Temporal: ~40–60 timesteps per patch")
    print("   Bands: 10 Sentinel-2 bands")
    print("   Classes: 18 crop types + background")
    print("   Source: Zenodo (https://zenodo.org/record/5012942)")

    print(f"\n📁 Download location: {root_path.absolute()}")
    print("⏱️  Estimated time: 30–60 minutes\n")

    try:
        from torchgeo.datasets import PASTIS

        print("Starting download… (TorchGeo will resume partial downloads)")
        ds = PASTIS(root=str(root_path), download=True)
        print(f"✅ Download complete. Samples indexed: {len(ds)}")

        if len(ds) > 0:
            try:
                sample = ds[0]
                img = sample.get("image")
                msk = sample.get("mask")
                print("   Sample verification:")
                if img is not None:
                    print(f"   - Image shape: {tuple(img.shape)}")
                if msk is not None:
                    print(f"   - Mask shape: {tuple(msk.shape)}")
            except Exception as e:  # pragma: no cover
                print(f"   ⚠️  Could not load sample: {e}")

        print("\n" + "=" * 70)
        print("✅ SUCCESS: PASTIS download complete!")
        print("=" * 70)
        return True

    except Exception as e:
        print("\n" + "=" * 70)
        print("❌ ERROR: Download failed")
        print("=" * 70)
        print(f"\nError message: {e}")
        print("\n💡 Troubleshooting:")
        print("   1) Check internet connection")
        print("   2) Ensure ~30 GB free disk space")
        print("   3) Re-run the script to resume")
        print("   4) Manual option: download from Zenodo and extract to the root dir")
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download PASTIS via TorchGeo")
    parser.add_argument("--root", default="./data/pastis", help="Download directory")
    args = parser.parse_args()

    ok = download_pastis(args.root)
    sys.exit(0 if ok else 1)


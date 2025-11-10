#!/usr/bin/env python3
"""
Download CropHarvest dataset using the cropharvest package.
"""

import sys
from pathlib import Path


def download_cropharvest(root_dir: str = "./data/cropharvest") -> bool:
    print("=" * 70)
    print("CropHarvest Download")
    print("=" * 70)

    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    try:
        from cropharvest.datasets import CropHarvest

        # Ensure download when dataset is not present
        ds = CropHarvest(root=str(root), download=True)
        print(f"✅ Downloaded/prepared dataset. Samples: {len(ds)}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Ensure `cropharvest` is installed: pip install cropharvest")
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download CropHarvest dataset")
    parser.add_argument("--root", default="./data/cropharvest")
    args = parser.parse_args()

    ok = download_cropharvest(args.root)
    sys.exit(0 if ok else 1)

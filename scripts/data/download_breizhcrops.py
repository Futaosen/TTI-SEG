#!/usr/bin/env python3
"""
Download BreizhCrops dataset for a selected region using the breizhcrops package.
"""

import sys
from pathlib import Path


def download_breizhcrops(root_dir: str = "./data/breizhcrops", region: str = "frh04") -> bool:
    print("=" * 70)
    print("BreizhCrops Download")
    print("=" * 70)
    print(f"Region: {region}")

    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    try:
        import breizhcrops as bzh

        ds = bzh.BreizhCrops(region=region, root=str(root), level="L1C", year=2017)
        print(f"✅ Downloaded/prepared. Samples: {len(ds)}")
        if len(ds) > 0:
            x, y, fid = ds[0]
            print(f"   Sample: x={tuple(x.shape)}, y={int(y)}, field_id={fid}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Ensure `breizhcrops` is installed: pip install git+https://github.com/dl4sits/BreizhCrops.git")
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download BreizhCrops dataset")
    parser.add_argument("--root", default="./data/breizhcrops")
    parser.add_argument("--region", default="frh04")
    args = parser.parse_args()

    ok = download_breizhcrops(args.root, args.region)
    sys.exit(0 if ok else 1)


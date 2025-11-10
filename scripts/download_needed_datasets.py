#!/usr/bin/env python3
"""
Download or prepare the datasets needed for TTI-Seg experiments.

Supports:
- PASTIS (TorchGeo) → data/raw/pastis
- BreizhCrops (optional) → data/breizhcrops
- CropHarvest (optional) → data/cropharvest
- Track-L (synthetic) → data/track_l/full or custom path
- Track-L (from PASTIS) → data/processed/track_l/track_l.zarr

Examples:
  # Download PASTIS and generate synthetic Track-L
  python scripts/download_needed_datasets.py --pastis --track-l-synth \
    --track-l-output data/track_l/full/track_l.zarr

  # Download everything
  python scripts/download_needed_datasets.py --all

  # Generate Track-L from PASTIS once PASTIS is downloaded
  python scripts/download_needed_datasets.py --track-l-from-pastis \
    --pastis-root data/raw/pastis \
    --track-l-output data/processed/track_l/track_l.zarr \
    --track-l-samples 1000
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> int:
    print("$", " ".join(cmd))
    return subprocess.call(cmd)


def download_pastis(root: str) -> None:
    Path(root).mkdir(parents=True, exist_ok=True)
    rc = run([sys.executable, "scripts/download_pastis.py", "--root", root])
    if rc != 0:
        raise SystemExit(f"PASTIS download failed with code {rc}")


def download_breizhcrops(root: str, region: str) -> None:
    Path(root).mkdir(parents=True, exist_ok=True)
    # Try direct download; if package missing, attempt to install and retry
    rc = run([sys.executable, "scripts/download_breizhcrops.py", "--root", root, "--region", region])
    if rc != 0:
        print("BreizhCrops download failed. Attempting to install 'breizhcrops' and retry…")
        # Best-effort install from GitHub
        _ = run([sys.executable, "-m", "pip", "install", "git+https://github.com/dl4sits/BreizhCrops.git"])
        rc2 = run([sys.executable, "scripts/download_breizhcrops.py", "--root", root, "--region", region])
        if rc2 != 0:
            print("⚠️  BreizhCrops still failed to download; continuing.")


def download_cropharvest(root: str) -> None:
    Path(root).mkdir(parents=True, exist_ok=True)
    rc = run([sys.executable, "scripts/download_cropharvest.py", "--root", root])
    if rc != 0:
        print("⚠️  CropHarvest failed to download; continuing.")


def generate_track_l_synth(output_dir: str, num_samples: int, num_timesteps: int, image_size: int, seed: int) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = run([
        sys.executable,
        "scripts/generate_track_l_synthetic.py",
        "--output-dir",
        str(out_dir),
        "--num-samples",
        str(num_samples),
        "--num-timesteps",
        str(num_timesteps),
        "--image-size",
        str(image_size),
        "--seed",
        str(seed),
    ])
    if rc != 0:
        raise SystemExit(f"Track-L synthetic generation failed with code {rc}")


def generate_track_l_from_pastis(pastis_root: str, output_path: str, num_samples: int, seed: int, force: bool = False) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "scripts/preprocessing/prepare_track_l.py",
        "--source-dataset",
        "pastis",
        "--source-root",
        pastis_root,
        "--output-path",
        output_path,
        "--num-samples",
        str(num_samples),
        "--seed",
        str(seed),
        "--validate",
    ]
    if force:
        cmd.append("--force")
    rc = run(cmd)
    if rc != 0:
        raise SystemExit(f"Track-L-from-PASTIS generation failed with code {rc}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download/prepare datasets for TTI-Seg")
    p.add_argument("--all", action="store_true", help="Download all supported datasets (PASTIS, BreizhCrops, CropHarvest) and generate Track-L synthetic")
    p.add_argument("--pastis", action="store_true", help="Download PASTIS")
    p.add_argument("--breizhcrops", action="store_true", help="Download BreizhCrops")
    p.add_argument("--cropharvest", action="store_true", help="Download CropHarvest")
    p.add_argument("--track-l-synth", action="store_true", help="Generate Track-L synthetic dataset")
    p.add_argument("--track-l-from-pastis", action="store_true", help="Generate Track-L from PASTIS")

    # Paths
    p.add_argument("--pastis-root", default="./data/raw/pastis")
    p.add_argument("--breizhcrops-root", default="./data/breizhcrops")
    p.add_argument("--breizhcrops-region", default="frh04")
    p.add_argument("--cropharvest-root", default="./data/cropharvest")
    p.add_argument("--track-l-output", default="./data/processed/track_l/track_l.zarr")
    p.add_argument("--force-overwrite", action="store_true", help="Overwrite existing outputs without prompting")

    # Synthetic Track-L params
    p.add_argument("--track-l-samples", type=int, default=200)
    p.add_argument("--track-l-timesteps", type=int, default=30)
    p.add_argument("--track-l-image-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    do_all = args.all

    # Decide tasks
    do_pastis = args.pastis or do_all
    do_bzh = args.breizhcrops or do_all
    do_ch = args.cropharvest or do_all
    do_tl_synth = args.track_l_synth or do_all
    do_tl_from_pastis = args.track_l_from_pastis

    if not any([do_pastis, do_bzh, do_ch, do_tl_synth, do_tl_from_pastis]):
        print("No tasks selected. Use --all or individual flags like --pastis.")
        sys.exit(0)

    # Each step is best-effort; continue even if some fail
    if do_pastis:
        try:
            print("\n=== Downloading PASTIS ===")
            download_pastis(args.pastis_root)
        except SystemExit as e:
            print(f"⚠️  Skipping PASTIS due to error: {e}")

    if do_bzh:
        try:
            print("\n=== Downloading BreizhCrops ===")
            download_breizhcrops(args.breizhcrops_root, args.breizhcrops_region)
        except SystemExit as e:
            print(f"⚠️  Skipping BreizhCrops due to error: {e}")

    if do_ch:
        try:
            print("\n=== Downloading CropHarvest ===")
            download_cropharvest(args.cropharvest_root)
        except SystemExit as e:
            print(f"⚠️  Skipping CropHarvest due to error: {e}")

    if do_tl_synth:
        try:
            print("\n=== Generating Track-L (synthetic) ===")
            # For synthetic, track-l-output expects a directory; script writes track_l.zarr inside
            out_dir = Path(args.track_l_output)
            if out_dir.suffix == ".zarr":
                # Use parent as directory
                out_dir = out_dir.parent
            generate_track_l_synth(
                output_dir=str(out_dir),
                num_samples=args.track_l_samples,
                num_timesteps=args.track_l_timesteps,
                image_size=args.track_l_image_size,
                seed=args.seed,
            )
        except SystemExit as e:
            print(f"⚠️  Skipping Track-L synthetic due to error: {e}")

    if do_tl_from_pastis:
        try:
            print("\n=== Generating Track-L (from PASTIS) ===")
            generate_track_l_from_pastis(
                pastis_root=args.pastis_root,
                output_path=args.track_l_output,
                num_samples=args.track_l_samples,
                seed=args.seed,
                force=args.force_overwrite,
            )
        except SystemExit as e:
            print(f"⚠️  Skipping Track-L-from-PASTIS due to error: {e}")

    print("\n✅ All selected tasks completed.")


if __name__ == "__main__":
    main()

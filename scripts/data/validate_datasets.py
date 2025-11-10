#!/usr/bin/env python3
"""Validate downloaded/generated datasets for TTI-Seg.

This script performs lightweight checks so it can be run during/after downloads.
It does not fail the entire run if a dataset is still downloading; instead, it
reports readiness and any encountered error messages.
"""

from __future__ import annotations

import sys
from pathlib import Path


def check_path_exists(path: str | Path) -> bool:
    p = Path(path)
    return p.exists() and any(p.iterdir())


def validate_pastis() -> tuple[bool, str]:
    try:
        from torchgeo.datasets import PASTIS
        root = './data/pastis'
        if not Path(root).exists():
            return False, f"Path not found: {root}"
        try:
            ds = PASTIS(root=root, split='train', download=False)  # newer torchgeo
        except TypeError:
            ds = PASTIS(root=root, download=False)  # older torchgeo
        return (len(ds) > 0), f"samples={len(ds)}"
    except Exception as e:
        return False, f"{e}"


def validate_track_l(path: str = './data/track_l/test/track_l.zarr') -> tuple[bool, str]:
    try:
        import zarr
        z = zarr.open(path, mode='r')
        images_shape = z['images'].shape
        # hazard_masks or masks depending on generator version
        mask_key = 'hazard_masks' if 'hazard_masks' in z else ('masks' if 'masks' in z else None)
        masks_shape = z[mask_key].shape if mask_key else 'missing'
        return True, f"images={images_shape}, masks={masks_shape}"
    except Exception as e:
        return False, f"{e}"


def validate_breizhcrops() -> tuple[bool, str]:
    try:
        import breizhcrops as bzh
        root = './data/breizhcrops'
        if not Path(root).exists():
            return False, f"Path not found: {root}"
        ds = bzh.BreizhCrops(region='frh04', root=root, level='L1C', year=2017)
        return (len(ds) > 0), f"samples={len(ds)}"
    except Exception as e:
        return False, f"{e}"


def validate_cropharvest() -> tuple[bool, str]:
    try:
        from cropharvest.datasets import CropHarvest
        root = './data/cropharvest'
        if not Path(root).exists():
            return False, f"Path not found: {root}"
        ds = CropHarvest(root=root, download=False)
        return (len(ds) > 0), f"samples={len(ds)}"
    except Exception as e:
        return False, f"{e}"


def report(name: str, status: bool, info: str) -> None:
    symbol = "✅" if status else "❌"
    print(f"{symbol} {name}: {'Ready' if status else 'Not ready'} | {info}")


def main() -> int:
    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)

    results = {}

    ok, info = validate_pastis()
    results['PASTIS'] = ok
    report('PASTIS', ok, info)

    ok, info = validate_track_l()
    results['Track-L'] = ok
    report('Track-L', ok, info)

    ok, info = validate_breizhcrops()
    results['BreizhCrops'] = ok
    report('BreizhCrops', ok, info)

    ok, info = validate_cropharvest()
    results['CropHarvest'] = ok
    report('CropHarvest', ok, info)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for k, v in results.items():
        print(f"- {k}: {'Ready' if v else 'Not ready'}")

    return 0 if all(results.values()) else 1


if __name__ == '__main__':
    sys.exit(main())

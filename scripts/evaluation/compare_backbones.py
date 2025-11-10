#!/usr/bin/env python3
"""
Backbone Comparison Script

Quick experiments to compare pretrained backbones on PASTIS dataset.

Usage:
    # Run all backbones (5 epochs each)
    python scripts/compare_backbones.py --all

    # Run specific backbone
    python scripts/compare_backbones.py --backbone prithvi

    # Run with custom epochs
    python scripts/compare_backbones.py --all --epochs 10

    # Dry run (just validate configs)
    python scripts/compare_backbones.py --all --dry-run

Results:
    - Saved to outputs/backbone_comparison/
    - Metrics logged to wandb (if configured)
    - Summary table printed at the end
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional
import subprocess
import json
from datetime import datetime

import pandas as pd


BACKBONES = ["prithvi", "satmae", "dinov2"]

BACKBONE_INFO = {
    "prithvi": {
        "name": "Prithvi-EO",
        "config": "configs/experiment/compare_prithvi.yaml",
        "description": "NASA/IBM Prithvi-100M (ViT-B/16, 768 dim, satellite-pretrained)",
        "params": "100M",
        "bands": "6→10",
    },
    "satmae": {
        "name": "SatMAE",
        "config": "configs/experiment/compare_satmae.yaml",
        "description": "SatMAE (ViT-L/16, 1024 dim, Sentinel-2 pretrained)",
        "params": "300M+",
        "bands": "10→10",
    },
    "dinov2": {
        "name": "DINOv2",
        "config": "configs/experiment/compare_dinov2.yaml",
        "description": "Meta DINOv2 (ViT-L/14, 1024 dim, natural images)",
        "params": "300M+",
        "bands": "3→10",
    },
}


def run_experiment(
    backbone: str,
    epochs: int = 5,
    dry_run: bool = False,
    gpu: Optional[int] = None,
    extra_args: Optional[List[str]] = None,
) -> Dict:
    """
    Run training experiment for a specific backbone.

    Args:
        backbone: Backbone name (prithvi, satmae, dinov2)
        epochs: Number of training epochs
        dry_run: If True, only validate config without training
        gpu: GPU device ID (if None, use auto)
        extra_args: Additional arguments to pass to training script

    Returns:
        Dictionary with experiment results
    """
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone: {backbone}. Choose from {BACKBONES}")

    config_path = BACKBONE_INFO[backbone]["config"]

    # Check if config exists
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    print(f"\n{'='*80}")
    print(f"Running: {BACKBONE_INFO[backbone]['name']}")
    print(f"Config: {config_path}")
    print(f"Epochs: {epochs}")
    print(f"{'='*80}\n")

    # Build command
    cmd = [
        "python", "scripts/train.py",
        "--config-name", config_path.replace("configs/", "").replace(".yaml", ""),
        f"trainer.max_epochs={epochs}",
    ]

    # Add GPU selection
    if gpu is not None:
        cmd.append(f"trainer.devices=[{gpu}]")

    # Add extra arguments
    if extra_args:
        cmd.extend(extra_args)

    # Add dry-run flag
    if dry_run:
        cmd.append("--dry-run")
        print(f"[DRY RUN] Would execute: {' '.join(cmd)}")
        return {
            "backbone": backbone,
            "status": "dry_run",
            "command": " ".join(cmd),
        }

    # Run training
    start_time = datetime.now()

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        print(f"\n✓ {BACKBONE_INFO[backbone]['name']} completed in {duration:.1f}s")

        return {
            "backbone": backbone,
            "status": "success",
            "duration_seconds": duration,
            "command": " ".join(cmd),
        }

    except subprocess.CalledProcessError as e:
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        print(f"\n✗ {BACKBONE_INFO[backbone]['name']} failed!")
        print(f"Error: {e.stderr}")

        return {
            "backbone": backbone,
            "status": "failed",
            "duration_seconds": duration,
            "error": str(e),
            "command": " ".join(cmd),
        }


def print_summary(results: List[Dict]):
    """Print summary table of all experiments."""
    print("\n" + "="*80)
    print("BACKBONE COMPARISON SUMMARY")
    print("="*80 + "\n")

    # Create summary table
    summary_data = []
    for result in results:
        backbone = result["backbone"]
        info = BACKBONE_INFO[backbone]

        summary_data.append({
            "Backbone": info["name"],
            "Architecture": f"{info['params']}, {info['bands']} bands",
            "Status": result["status"],
            "Duration (min)": f"{result.get('duration_seconds', 0) / 60:.1f}",
        })

    df = pd.DataFrame(summary_data)
    print(df.to_string(index=False))
    print()

    # Print key characteristics
    print("\nKEY CHARACTERISTICS:")
    print("-" * 80)
    for backbone in BACKBONES:
        info = BACKBONE_INFO[backbone]
        print(f"\n{info['name']}:")
        print(f"  {info['description']}")
    print()

    # Print next steps
    print("\nNEXT STEPS:")
    print("-" * 80)
    print("1. Check results in outputs/backbone_comparison/")
    print("2. View training curves on wandb (if configured)")
    print("3. Compare metrics: mIoU, F1, precision, recall")
    print("4. Analyze confusion matrices and failure cases")
    print("5. Select best backbone for full training")
    print()

    # Save results to JSON
    output_dir = Path("outputs/backbone_comparison")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / f"comparison_results_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(results_file, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "results": results,
            "summary": summary_data,
        }, f, indent=2)

    print(f"Results saved to: {results_file}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Compare pretrained backbones on PASTIS dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--backbone",
        choices=BACKBONES,
        help="Specific backbone to run (if not --all)",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all backbones sequentially",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5 for quick comparison)",
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="GPU device ID to use (default: auto)",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs without running training",
    )

    parser.add_argument(
        "--extra-args",
        nargs="*",
        help="Additional arguments to pass to training script",
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.all and not args.backbone:
        parser.error("Must specify either --backbone or --all")

    if args.all and args.backbone:
        parser.error("Cannot specify both --backbone and --all")

    # Determine which backbones to run
    if args.all:
        backbones_to_run = BACKBONES
    else:
        backbones_to_run = [args.backbone]

    print("\n" + "="*80)
    print("BACKBONE COMPARISON EXPERIMENT")
    print("="*80)
    print(f"\nBackbones: {', '.join(backbones_to_run)}")
    print(f"Epochs per backbone: {args.epochs}")
    print(f"Dry run: {args.dry_run}")
    print(f"GPU: {args.gpu if args.gpu is not None else 'auto'}")

    # Run experiments
    results = []
    for backbone in backbones_to_run:
        result = run_experiment(
            backbone=backbone,
            epochs=args.epochs,
            dry_run=args.dry_run,
            gpu=args.gpu,
            extra_args=args.extra_args,
        )
        results.append(result)

    # Print summary
    print_summary(results)

    # Exit with error if any experiment failed
    if any(r["status"] == "failed" for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Dataset Scaling Study

Analyze performance vs dataset size:
1. Train with different percentages of data (10%, 25%, 50%, 75%, 100%)
2. Evaluate generalization across regions
3. Create learning curves

Usage:
    # Run scaling study
    python scripts/dataset_scaling.py --percentages 10 25 50 75 100

    # Cross-region evaluation
    python scripts/dataset_scaling.py --cross-region --source pastis --target breizhcrops
"""

import argparse
import subprocess
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run_experiment_with_subset(
    percentage: int,
    epochs: int = 30,
    seed: int = 42,
) -> Dict:
    """Train model with subset of data."""
    print(f"\n{'='*80}")
    print(f"Training with {percentage}% of data")
    print(f"{'='*80}\n")

    cmd = [
        "python", "scripts/train.py",
        "--config-name", "experiment/baseline",
        f"trainer.max_epochs={epochs}",
        f"data.subset_percentage={percentage}",
        f"run_name=scaling_{percentage}pct",
        f"seed={seed}",
        f"paths.output_dir=outputs/scaling/{percentage}pct",
    ]

    start_time = datetime.now()

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        duration = (datetime.now() - start_time).total_seconds()

        print(f"✓ {percentage}% completed in {duration/60:.1f} min")

        return {
            "percentage": percentage,
            "status": "success",
            "duration": duration,
        }

    except subprocess.CalledProcessError as e:
        print(f"✗ {percentage}% failed: {e.stderr}")

        return {
            "percentage": percentage,
            "status": "failed",
            "error": str(e),
        }


def plot_learning_curve(results: List[Dict], output_dir: Path):
    """Plot performance vs dataset size."""
    # Extract data
    percentages = [r["percentage"] for r in results if r["status"] == "success"]
    # Note: Actual metrics would be loaded from saved results
    # This is a template

    plt.figure(figsize=(10, 6))

    # Plot mIoU vs dataset size
    plt.xlabel("Dataset Size (%)")
    plt.ylabel("mIoU")
    plt.title("Performance vs Dataset Size")
    plt.grid(True, alpha=0.3)

    # Save
    plt.savefig(output_dir / "learning_curve.png", dpi=150, bbox_inches="tight")
    print(f"Saved learning curve to {output_dir / 'learning_curve.png'}")


def cross_region_evaluation(
    source_dataset: str,
    target_dataset: str,
    epochs: int = 30,
) -> Dict:
    """Train on source, evaluate on target."""
    print(f"\n{'='*80}")
    print(f"Cross-Region Evaluation")
    print(f"Source: {source_dataset}, Target: {target_dataset}")
    print(f"{'='*80}\n")

    # Train on source
    cmd = [
        "python", "scripts/train.py",
        "--config-name", f"data/{source_dataset}",
        f"trainer.max_epochs={epochs}",
        f"run_name=cross_region_{source_dataset}_to_{target_dataset}",
        f"test_dataset={target_dataset}",
    ]

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return {"status": "success"}

    except subprocess.CalledProcessError as e:
        return {"status": "failed", "error": str(e)}


def main():
    parser = argparse.ArgumentParser(description="Dataset scaling experiments")

    parser.add_argument(
        "--percentages",
        nargs="+",
        type=int,
        default=[10, 25, 50, 75, 100],
        help="Dataset percentages to test",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Training epochs",
    )

    parser.add_argument(
        "--cross-region",
        action="store_true",
        help="Run cross-region evaluation",
    )

    parser.add_argument(
        "--source",
        default="pastis",
        help="Source dataset for cross-region",
    )

    parser.add_argument(
        "--target",
        default="breizhcrops",
        help="Target dataset for cross-region",
    )

    args = parser.parse_args()

    output_dir = Path("outputs/scaling")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.cross_region:
        # Cross-region evaluation
        result = cross_region_evaluation(args.source, args.target, args.epochs)
        print(f"\nCross-region result: {result}")

    else:
        # Dataset scaling
        print(f"\nRunning scaling study with: {args.percentages}% data")

        results = []
        for pct in args.percentages:
            result = run_experiment_with_subset(pct, args.epochs)
            results.append(result)

        # Plot results
        plot_learning_curve(results, output_dir)

        # Save summary
        summary_file = output_dir / f"scaling_summary_{datetime.now():%Y%m%d_%H%M%S}.json"
        with open(summary_file, "w") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "results": results,
            }, f, indent=2)

        print(f"\nSummary saved to: {summary_file}")


if __name__ == "__main__":
    main()

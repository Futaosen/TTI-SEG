#!/usr/bin/env python3
"""
Ablation Study Runner

Systematic ablation studies for TTI-SEG components:
1. Temporal fusion methods (Transformer vs LSTM vs Pooling)
2. Spatial propagation impact
3. Pretrained backbone contribution
4. Multi-task vs single-task learning
5. Synthetic data effectiveness

Usage:
    # Run all ablations
    python scripts/run_ablations.py --all

    # Run specific ablation
    python scripts/run_ablations.py --ablation temporal_fusion

    # Quick test (1 epoch)
    python scripts/run_ablations.py --all --epochs 1
"""

import argparse
import subprocess
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import pandas as pd


ABLATIONS = {
    "temporal_fusion": {
        "name": "Temporal Fusion Methods",
        "description": "Compare Transformer, LSTM, and Pooling fusion",
        "experiments": [
            {
                "name": "transformer",
                "config": "configs/model/encoder/prithvi_eo_transformer.yaml",
                "overrides": [],
            },
            {
                "name": "lstm",
                "config": "configs/model/encoder/prithvi_eo_lstm.yaml",
                "overrides": [],
            },
            {
                "name": "pooling",
                "config": "configs/model/encoder/prithvi_eo_pooling.yaml",
                "overrides": [],
            },
        ],
    },
    "backbone": {
        "name": "Pretrained Backbone",
        "description": "Pretrained vs Random initialization",
        "experiments": [
            {
                "name": "prithvi_pretrained",
                "config": "configs/experiment/compare_prithvi.yaml",
                "overrides": ["model.encoder.pretrained=true"],
            },
            {
                "name": "prithvi_random",
                "config": "configs/experiment/compare_prithvi.yaml",
                "overrides": ["model.encoder.pretrained=false"],
            },
        ],
    },
    "multitask": {
        "name": "Multi-Task Learning",
        "description": "Multi-task vs Single-task (segmentation only)",
        "experiments": [
            {
                "name": "multitask",
                "config": "configs/experiment/baseline.yaml",
                "overrides": ["model.loss.hazard_weight=0.3"],
            },
            {
                "name": "singletask",
                "config": "configs/experiment/baseline.yaml",
                "overrides": ["model.loss.hazard_weight=0.0"],
            },
        ],
    },
    "spatial_propagation": {
        "name": "Spatial Propagation",
        "description": "With vs without spatial propagation module",
        "experiments": [
            {
                "name": "with_propagation",
                "config": "configs/experiment/baseline.yaml",
                "overrides": ["model.use_spatial_propagation=true"],
            },
            {
                "name": "without_propagation",
                "config": "configs/experiment/baseline.yaml",
                "overrides": ["model.use_spatial_propagation=false"],
            },
        ],
    },
    "data_augmentation": {
        "name": "Data Augmentation",
        "description": "Impact of augmentation strategies",
        "experiments": [
            {
                "name": "full_augmentation",
                "config": "configs/experiment/baseline.yaml",
                "overrides": ["data.use_augmentation=true"],
            },
            {
                "name": "no_augmentation",
                "config": "configs/experiment/baseline.yaml",
                "overrides": ["data.use_augmentation=false"],
            },
        ],
    },
}


def run_experiment(
    name: str,
    config: str,
    overrides: List[str],
    epochs: int = 10,
    output_dir: str = "outputs/ablations",
) -> Dict:
    """Run single experiment."""
    print(f"\n{'='*80}")
    print(f"Running: {name}")
    print(f"Config: {config}")
    print(f"Overrides: {overrides}")
    print(f"{'='*80}\n")

    # Build command
    cmd = [
        "python", "scripts/train.py",
        "--config-name", config.replace("configs/", "").replace(".yaml", ""),
        f"trainer.max_epochs={epochs}",
        f"run_name=ablation_{name}",
        f"paths.output_dir={output_dir}/{name}",
    ]
    cmd.extend(overrides)

    start_time = datetime.now()

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        duration = (datetime.now() - start_time).total_seconds()

        print(f"✓ {name} completed in {duration:.1f}s")

        return {
            "name": name,
            "status": "success",
            "duration": duration,
        }

    except subprocess.CalledProcessError as e:
        duration = (datetime.now() - start_time).total_seconds()

        print(f"✗ {name} failed: {e.stderr}")

        return {
            "name": name,
            "status": "failed",
            "duration": duration,
            "error": str(e),
        }


def run_ablation_study(
    ablation_key: str,
    epochs: int = 10,
) -> List[Dict]:
    """Run all experiments for an ablation study."""
    if ablation_key not in ABLATIONS:
        raise ValueError(f"Unknown ablation: {ablation_key}")

    ablation = ABLATIONS[ablation_key]

    print(f"\n{'='*80}")
    print(f"ABLATION STUDY: {ablation['name']}")
    print(f"{ablation['description']}")
    print(f"{'='*80}\n")

    results = []
    for exp in ablation["experiments"]:
        result = run_experiment(
            name=f"{ablation_key}_{exp['name']}",
            config=exp["config"],
            overrides=exp["overrides"],
            epochs=epochs,
        )
        results.append(result)

    return results


def print_summary(all_results: Dict[str, List[Dict]]):
    """Print summary of all ablation studies."""
    print("\n" + "="*80)
    print("ABLATION STUDIES SUMMARY")
    print("="*80 + "\n")

    for ablation_key, results in all_results.items():
        ablation = ABLATIONS[ablation_key]

        print(f"\n{ablation['name']}")
        print("-" * 80)

        data = []
        for result in results:
            data.append({
                "Experiment": result["name"],
                "Status": result["status"],
                "Duration (min)": f"{result['duration'] / 60:.1f}",
            })

        df = pd.DataFrame(data)
        print(df.to_string(index=False))
        print()

    # Save results
    output_dir = Path("outputs/ablations")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / f"ablation_summary_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(results_file, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "results": all_results,
        }, f, indent=2)

    print(f"\nResults saved to: {results_file}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run ablation studies for TTI-SEG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--ablation",
        choices=list(ABLATIONS.keys()),
        help="Specific ablation to run",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all ablation studies",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of epochs per experiment (default: 10)",
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List available ablations",
    )

    args = parser.parse_args()

    # List ablations
    if args.list:
        print("\nAvailable Ablation Studies:")
        print("="*80)
        for key, ablation in ABLATIONS.items():
            print(f"\n{key}:")
            print(f"  Name: {ablation['name']}")
            print(f"  Description: {ablation['description']}")
            print(f"  Experiments: {len(ablation['experiments'])}")
        print()
        return

    # Validate arguments
    if not args.all and not args.ablation:
        parser.error("Must specify --ablation or --all")

    # Run ablations
    if args.all:
        ablations_to_run = list(ABLATIONS.keys())
    else:
        ablations_to_run = [args.ablation]

    print(f"\nRunning ablations: {', '.join(ablations_to_run)}")
    print(f"Epochs per experiment: {args.epochs}\n")

    all_results = {}
    for ablation_key in ablations_to_run:
        results = run_ablation_study(ablation_key, epochs=args.epochs)
        all_results[ablation_key] = results

    # Print summary
    print_summary(all_results)


if __name__ == "__main__":
    main()

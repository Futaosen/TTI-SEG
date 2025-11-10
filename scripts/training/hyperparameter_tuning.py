#!/usr/bin/env python3
"""
Hyperparameter Optimization with Ray Tune

Optimize:
1. Learning rate
2. Loss weights
3. Architecture choices (hidden dims, layers)
4. Optimizer settings
5. Augmentation parameters

Usage:
    # Basic tuning
    python scripts/hyperparameter_tuning.py --num-trials 20

    # Specific parameter search
    python scripts/hyperparameter_tuning.py --search learning_rate --num-trials 10

    # With Optuna
    python scripts/hyperparameter_tuning.py --backend optuna --num-trials 50
"""

import argparse
from pathlib import Path
from typing import Dict
import json

try:
    from ray import tune
    from ray.tune import CLIReporter
    from ray.tune.schedulers import ASHAScheduler
    from ray.tune.search.optuna import OptunaSearch
    RAY_AVAILABLE = True
except ImportError:
    print("Ray Tune not installed. Install with: pip install ray[tune] optuna")
    RAY_AVAILABLE = False

import torch


def train_model(config: Dict) -> Dict:
    """
    Train model with given hyperparameters.

    This would call your actual training loop.
    """
    # Import your training function
    # from tti_seg.train import train

    # Train and return metrics
    # results = train(config)

    # For now, return dummy metrics
    return {
        "miou": 0.65,  # Placeholder
        "f1": 0.70,
    }


def define_search_space(search_type: str = "full") -> Dict:
    """Define hyperparameter search space."""

    if search_type == "learning_rate":
        return {
            "learning_rate": tune.loguniform(1e-5, 1e-3),
            "encoder_lr_multiplier": tune.uniform(0.01, 0.5),
        }

    elif search_type == "loss_weights":
        return {
            "segmentation_weight": tune.uniform(0.5, 1.0),
            "hazard_weight": tune.uniform(0.1, 0.5),
        }

    elif search_type == "architecture":
        return {
            "encoder_hidden_dim": tune.choice([128, 256, 512]),
            "decoder_hidden_dim": tune.choice([128, 256, 512]),
            "num_encoder_layers": tune.choice([2, 3, 4]),
        }

    else:  # full search
        return {
            "learning_rate": tune.loguniform(1e-5, 1e-3),
            "encoder_lr_multiplier": tune.uniform(0.01, 0.5),
            "weight_decay": tune.loguniform(1e-5, 1e-2),
            "batch_size": tune.choice([4, 8, 16]),
            "segmentation_weight": tune.uniform(0.5, 1.0),
            "hazard_weight": tune.uniform(0.1, 0.5),
            "dropout": tune.uniform(0.0, 0.3),
        }


def run_hyperparameter_search(
    search_space: Dict,
    num_trials: int = 20,
    num_gpus: int = 1,
    backend: str = "ray",
) -> Dict:
    """Run hyperparameter search."""

    if not RAY_AVAILABLE:
        print("Ray Tune not available. Skipping hyperparameter search.")
        return {}

    # ASHA scheduler for early stopping
    scheduler = ASHAScheduler(
        max_t=30,  # max epochs
        grace_period=5,  # min epochs before stopping
        reduction_factor=2,
    )

    # Optional: Use Optuna for smarter search
    if backend == "optuna":
        search_alg = OptunaSearch()
    else:
        search_alg = None

    # Reporter
    reporter = CLIReporter(
        metric_columns=["miou", "f1", "training_iteration"],
    )

    # Run tuning
    analysis = tune.run(
        train_model,
        config=search_space,
        num_samples=num_trials,
        scheduler=scheduler,
        search_alg=search_alg,
        progress_reporter=reporter,
        resources_per_trial={"gpu": num_gpus / 4},  # 4 trials per GPU
        local_dir="outputs/ray_results",
    )

    # Get best config
    best_config = analysis.get_best_config(metric="miou", mode="max")

    print("\n" + "="*80)
    print("BEST HYPERPARAMETERS")
    print("="*80)
    for key, value in best_config.items():
        print(f"{key}: {value}")
    print()

    return best_config


def save_best_config(config: Dict, output_path: Path):
    """Save best configuration to YAML."""
    import yaml

    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"Saved best config to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter optimization")

    parser.add_argument(
        "--search",
        choices=["full", "learning_rate", "loss_weights", "architecture"],
        default="full",
        help="Type of search",
    )

    parser.add_argument(
        "--num-trials",
        type=int,
        default=20,
        help="Number of trials",
    )

    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs",
    )

    parser.add_argument(
        "--backend",
        choices=["ray", "optuna"],
        default="ray",
        help="Search backend",
    )

    args = parser.parse_args()

    if not RAY_AVAILABLE:
        print("ERROR: Ray Tune not installed!")
        print("Install with: pip install 'ray[tune]' optuna")
        return

    print(f"\nStarting hyperparameter search:")
    print(f"  Search type: {args.search}")
    print(f"  Num trials: {args.num_trials}")
    print(f"  Backend: {args.backend}\n")

    # Define search space
    search_space = define_search_space(args.search)

    # Run search
    best_config = run_hyperparameter_search(
        search_space,
        num_trials=args.num_trials,
        num_gpus=args.num_gpus,
        backend=args.backend,
    )

    # Save best config
    output_dir = Path("outputs/tuning")
    output_dir.mkdir(parents=True, exist_ok=True)

    save_best_config(
        best_config,
        output_dir / f"best_config_{args.search}.yaml",
    )


if __name__ == "__main__":
    main()

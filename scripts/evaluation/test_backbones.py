#!/usr/bin/env python3
"""
Test script for backbone adapters.

Tests pretrained backbone loading and forward passes.

Usage:
    # Test all backbones
    python scripts/test_backbones.py

    # Test specific backbone
    python scripts/test_backbones.py --backbone prithvi

    # Skip pretrained loading (faster)
    python scripts/test_backbones.py --no-pretrained
"""

import argparse
import sys
from pathlib import Path

import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tti_seg.models.backbones import (
    create_prithvi_backbone,
    create_satmae_backbone,
    create_dinov2_backbone,
)


def test_backbone(backbone_name: str, pretrained: bool = True):
    """
    Test a specific backbone.

    Args:
        backbone_name: Name of backbone to test
        pretrained: Load pretrained weights
    """
    print(f"\n{'='*80}")
    print(f"Testing {backbone_name.upper()} Backbone")
    print(f"{'='*80}\n")

    # Create backbone
    print(f"[1/4] Creating {backbone_name} backbone...")
    if backbone_name == "prithvi":
        backbone = create_prithvi_backbone(
            in_channels=10,
            pretrained=pretrained,
            freeze=False,
        )
    elif backbone_name == "satmae":
        backbone = create_satmae_backbone(
            in_channels=10,
            pretrained=pretrained,
            freeze=False,
        )
    elif backbone_name == "dinov2":
        backbone = create_dinov2_backbone(
            in_channels=10,
            pretrained=pretrained,
            freeze=False,
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    print(f"✓ Created {backbone_name} backbone")

    # Count parameters
    total_params = sum(p.numel() for p in backbone.parameters())
    trainable_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)

    print(f"\n[2/4] Model Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    print(f"  Frozen: {total_params - trainable_params:,}")

    # Test forward pass
    print(f"\n[3/4] Testing forward pass...")
    backbone.eval()

    with torch.no_grad():
        # Create dummy input
        x = torch.randn(2, 10, 224, 224)  # [B, C, H, W]
        print(f"  Input shape: {x.shape}")

        # Forward pass
        features = backbone(x)

        # Print output shapes
        print(f"\n  Output features:")
        for layer_name, feat in features.items():
            print(f"    {layer_name}: {feat.shape}")

    # Get feature dims
    print(f"\n[4/4] Feature dimensions:")
    feature_dims = backbone.get_feature_dims()
    feature_resolutions = backbone.get_feature_resolutions()

    for layer_name in feature_dims.keys():
        dim = feature_dims[layer_name]
        res = feature_resolutions[layer_name]
        print(f"  {layer_name}: dim={dim}, downsample={res}x")

    print(f"\n✓ {backbone_name.upper()} backbone test passed!\n")


def main():
    """Main test function."""
    parser = argparse.ArgumentParser(description="Test backbone adapters")
    parser.add_argument(
        "--backbone",
        type=str,
        default="all",
        choices=["all", "prithvi", "satmae", "dinov2"],
        help="Backbone to test (default: all)",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Skip loading pretrained weights (faster)",
    )

    args = parser.parse_args()

    pretrained = not args.no_pretrained

    print("\n" + "="*80)
    print("TTI-Seg Backbone Adapter Tests")
    print("="*80)

    if pretrained:
        print("\n⚠️  WARNING: This will download pretrained weights (~100MB-1GB each)")
        print("   Use --no-pretrained to skip download for faster testing\n")
    else:
        print("\n📝 Running without pretrained weights (architecture only)\n")

    # Test backbones
    if args.backbone == "all":
        backbones = ["prithvi", "satmae", "dinov2"]
    else:
        backbones = [args.backbone]

    for backbone_name in backbones:
        try:
            test_backbone(backbone_name, pretrained=pretrained)
        except Exception as e:
            print(f"\n❌ {backbone_name.upper()} test failed: {e}\n")
            import traceback
            traceback.print_exc()

    print("\n" + "="*80)
    print("All Tests Complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

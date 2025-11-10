"""
Example script demonstrating the PASTIS data pipeline.

This script shows how to:
1. Load the PASTIS dataset
2. Apply transformations and augmentations
3. Use the Lightning DataModule
4. Iterate through batches
"""

import torch
from tti_seg.data.datasets.pastis import PASTISDataset
from tti_seg.data.data_module import TTISegDataModule


def example_1_basic_dataset():
    """Example 1: Basic PASTIS dataset usage."""
    print("=" * 80)
    print("Example 1: Basic PASTIS Dataset")
    print("=" * 80)

    # Create dataset
    dataset = PASTISDataset(
        root="data/raw/pastis",
        split="train",
        download=True,  # Download if not present
        compute_indices=["ndvi"],  # Compute NDVI as additional channel
        normalize="minmax",  # Min-max normalization
        num_frames=30,  # Sample 30 timesteps
        sampling_strategy="uniform",  # Uniformly sample frames
    )

    print(f"Dataset size: {len(dataset)} samples")
    print(f"Number of classes: {dataset.num_classes}")
    print(f"Class names: {dataset.class_names[:5]}...")  # Show first 5

    # Get a sample
    sample = dataset[0]
    print(f"\nSample structure:")
    print(f"  image shape: {sample['image'].shape}  # (T, C, H, W)")
    print(f"  mask shape: {sample['mask'].shape}  # (H, W)")
    print(f"  metadata keys: {list(sample['metadata'].keys())}")

    # Show sample summary
    print(f"\n{dataset.get_sample_summary(0)}")

    print("\n✓ Example 1 complete!\n")


def example_2_with_augmentation():
    """Example 2: Dataset with augmentation."""
    print("=" * 80)
    print("Example 2: PASTIS with Augmentation")
    print("=" * 80)

    from tti_seg.data.transforms.spatial import (
        Compose,
        RandomHorizontalFlip,
        RandomRotation90,
    )
    from tti_seg.data.transforms.temporal import RandomTemporalDropout

    # Create augmentation pipeline
    transform = Compose([
        RandomHorizontalFlip(p=0.5),
        RandomRotation90(p=0.5),
        RandomTemporalDropout(dropout_prob=0.1, p=0.3),
    ])

    # Create dataset with transforms
    dataset = PASTISDataset(
        root="data/raw/pastis",
        split="train",
        download=False,
        transform=transform,
        compute_indices=["ndvi", "evi"],
        normalize="minmax",
        num_frames=20,
    )

    print(f"Dataset with augmentation: {len(dataset)} samples")

    # Get augmented samples
    sample1 = dataset[0]
    sample2 = dataset[0]  # Same index, different augmentation

    print(f"\nSample 1 image shape: {sample1['image'].shape}")
    print(f"Sample 2 image shape: {sample2['image'].shape}")
    print(f"Images are different (augmented): {not torch.equal(sample1['image'], sample2['image'])}")

    print("\n✓ Example 2 complete!\n")


def example_3_datamodule():
    """Example 3: Using Lightning DataModule."""
    print("=" * 80)
    print("Example 3: Lightning DataModule")
    print("=" * 80)

    # Create DataModule
    datamodule = TTISegDataModule(
        dataset_name="pastis",
        data_dir="data/raw/pastis",
        batch_size=4,
        num_workers=0,  # Use 0 for testing (single process)
        train_split=0.7,
        val_split=0.15,
        test_split=0.15,
        compute_indices=["ndvi"],
        normalize="minmax",
        num_frames=30,
        augmentation_config={
            "spatial": {
                "random_flip": {"enabled": True, "p": 0.5},
                "random_rotate": {"enabled": True, "p": 0.5},
            },
            "temporal": {
                "random_dropout": {"enabled": True, "dropout_prob": 0.1, "p": 0.2},
            },
        },
    )

    # Setup for training
    datamodule.prepare_data()
    datamodule.setup(stage="fit")

    print(f"Train dataset size: {len(datamodule.train_dataset)}")
    print(f"Val dataset size: {len(datamodule.val_dataset)}")

    # Get DataLoaders
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # Iterate through a few batches
    print("\nIterating through training batches...")
    for i, batch in enumerate(train_loader):
        if i >= 2:  # Only show 2 batches
            break

        print(f"\nBatch {i}:")
        print(f"  image shape: {batch['image'].shape}  # (B, T, C, H, W)")
        print(f"  mask shape: {batch['mask'].shape}  # (B, H, W)")
        print(f"  batch size: {batch['image'].shape[0]}")

    print("\n✓ Example 3 complete!\n")


def example_4_preprocessing_utilities():
    """Example 4: Preprocessing utilities (NDVI, normalization)."""
    print("=" * 80)
    print("Example 4: Preprocessing Utilities")
    print("=" * 80)

    from tti_seg.data.preprocessing.indices import (
        compute_ndvi,
        compute_evi,
        compute_indices_from_sentinel2,
    )
    from tti_seg.data.preprocessing.normalization import min_max_normalize

    # Create dummy Sentinel-2 image
    dummy_image = torch.rand(30, 10, 128, 128)  # 30 timesteps, 10 bands
    print(f"Input image shape: {dummy_image.shape}")

    # Compute NDVI manually
    red = dummy_image[:, 2, :, :]  # B4
    nir = dummy_image[:, 6, :, :]  # B8
    ndvi = compute_ndvi(red, nir)
    print(f"NDVI shape: {ndvi.shape}")
    print(f"NDVI range: [{ndvi.min():.3f}, {ndvi.max():.3f}]")

    # Compute multiple indices
    indices_dict = compute_indices_from_sentinel2(
        dummy_image,
        indices=["ndvi", "evi", "ndwi"],
    )
    print(f"\nComputed indices: {list(indices_dict.keys())}")
    for name, values in indices_dict.items():
        print(f"  {name}: shape={values.shape}, range=[{values.min():.3f}, {values.max():.3f}]")

    # Normalize
    normalized = min_max_normalize(dummy_image, per_channel=True)
    print(f"\nNormalized image range: [{normalized.min():.3f}, {normalized.max():.3f}]")

    print("\n✓ Example 4 complete!\n")


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("TTI-Seg Data Pipeline Examples")
    print("=" * 80 + "\n")

    print("Note: These examples require the PASTIS dataset to be downloaded.")
    print("The first example will download it automatically if not present.\n")

    try:
        example_1_basic_dataset()
        example_2_with_augmentation()
        example_3_datamodule()
        example_4_preprocessing_utilities()

        print("=" * 80)
        print("All examples completed successfully!")
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure the PASTIS dataset is accessible or set download=True")
        import traceback
        traceback.print_exc()

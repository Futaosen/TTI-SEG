"""
PyTorch Lightning DataModule for TTI-Seg.

This module provides a standardized interface for loading and preprocessing
datasets for training, validation, and testing.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset, random_split

from tti_seg.data.datasets.pastis import PASTISDataset
from tti_seg.data.datasets.track_l import TrackLDataset
from tti_seg.data.transforms.spatial import (
    Compose,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    RandomRotation90,
    RandomBrightness,
    RandomContrast,
    RandomNoise,
)
from tti_seg.data.transforms.temporal import (
    RandomTemporalShift,
    RandomTemporalDropout,
    UniformTemporalSample,
)


class TTISegDataModule(pl.LightningDataModule):
    """
    Lightning DataModule for TTI-Seg datasets.

    This module handles:
    - Dataset loading and preprocessing
    - Train/val/test splits
    - Data augmentation
    - DataLoader creation
    - Multi-GPU data distribution

    Args:
        dataset_name: Name of the dataset ("pastis", "track_l", etc.)
        data_dir: Root directory containing the data
        batch_size: Batch size for DataLoaders
        num_workers: Number of workers for DataLoaders
        train_split: Proportion of data for training (if no predefined split)
        val_split: Proportion of data for validation
        test_split: Proportion of data for testing
        compute_indices: List of vegetation indices to compute
        normalize: Normalization method ("minmax", "zscore", or None)
        num_frames: Number of temporal frames to sample
        sampling_strategy: How to sample frames ("uniform", "random", "full")
        augmentation_config: Dictionary specifying augmentation parameters
        pin_memory: Whether to pin memory in DataLoaders
        persistent_workers: Whether to keep workers alive between epochs
        seed: Random seed for reproducibility
        **kwargs: Additional arguments passed to the dataset

    Example:
        >>> # Basic usage
        >>> datamodule = TTISegDataModule(
        ...     dataset_name="pastis",
        ...     data_dir="data/raw/pastis",
        ...     batch_size=16,
        ...     num_workers=4,
        ...     compute_indices=["ndvi"],
        ...     normalize="minmax",
        ... )
        >>> datamodule.setup(stage="fit")
        >>> train_loader = datamodule.train_dataloader()

        >>> # With augmentation
        >>> datamodule = TTISegDataModule(
        ...     dataset_name="pastis",
        ...     data_dir="data/raw/pastis",
        ...     batch_size=16,
        ...     augmentation_config={
        ...         "spatial": {
        ...             "random_flip": {"p": 0.5},
        ...             "random_rotate": {"p": 0.5},
        ...         },
        ...         "temporal": {
        ...             "random_shift": {"max_shift": 5, "p": 0.3},
        ...         },
        ...     },
        ... )
    """

    def __init__(
        self,
        dataset_name: str = "pastis",
        data_dir: str = "data/raw/pastis",
        batch_size: int = 16,
        num_workers: int = 4,
        train_split: float = 0.7,
        val_split: float = 0.15,
        test_split: float = 0.15,
        compute_indices: Optional[List[str]] = None,
        normalize: Optional[str] = "minmax",
        num_frames: Optional[int] = None,
        sampling_strategy: str = "uniform",
        augmentation_config: Optional[Dict[str, Any]] = None,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Initialize DataModule."""
        super().__init__()

        # Save hyperparameters
        self.save_hyperparameters()

        # Store parameters
        self.dataset_name = dataset_name
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.compute_indices = compute_indices or []
        self.normalize = normalize
        self.num_frames = num_frames
        self.sampling_strategy = sampling_strategy
        self.augmentation_config = augmentation_config or {}
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.seed = seed
        self.kwargs = kwargs

        # Datasets (will be initialized in setup())
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None

        # Transforms (will be built in setup())
        self.train_transform: Optional[Compose] = None
        self.val_transform: Optional[Compose] = None
        self.test_transform: Optional[Compose] = None

    # Optional Lightning hook to avoid attribute errors in some PL versions
    def on_exception(self, exception: BaseException) -> None:  # pragma: no cover
        return

    def prepare_data(self) -> None:
        """
        Download and prepare data (called only on 1 GPU/process).

        This is called before distributed training starts.
        """
        if self.dataset_name == "pastis":
            # Download PASTIS if not present
            PASTISDataset(
                root=str(self.data_dir),
                split="train",
                download=True,  # Download if not present
            )
        elif self.dataset_name == "track_l":
            # Track-L datasets should already be generated
            # Just verify the path exists
            if not self.data_dir.exists():
                raise FileNotFoundError(
                    f"Track-L dataset not found at {self.data_dir}. "
                    f"Generate it first using: "
                    f"python scripts/preprocessing/prepare_track_l.py"
                )

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Set up datasets and transforms for training/validation/testing.

        Args:
            stage: Current stage ("fit", "validate", "test", or "predict")
        """
        # Build transforms
        self.train_transform = self._build_train_transform()
        self.val_transform = self._build_val_transform()
        self.test_transform = self._build_test_transform()

        if stage == "fit" or stage is None:
            # Create train and validation datasets
            if self.dataset_name == "pastis":
                # PASTIS doesn't have predefined train/val splits
                # We'll split the full dataset manually

                # Load full dataset
                full_dataset = PASTISDataset(
                    root=str(self.data_dir),
                    split="train",
                    download=False,
                    transform=None,  # We'll apply transforms in the datasets
                    compute_indices=self.compute_indices,
                    normalize=self.normalize,
                    num_frames=self.num_frames,
                    sampling_strategy=self.sampling_strategy,
                    **self.kwargs,
                )

                # Split into train/val
                total_size = len(full_dataset)
                train_size = int(self.train_split * total_size)
                val_size = int(self.val_split * total_size)
                test_size = total_size - train_size - val_size

                train_dataset, val_dataset, _ = random_split(
                    full_dataset,
                    [train_size, val_size, test_size],
                    generator=torch.Generator().manual_seed(self.seed),
                )

                # Wrap with transforms
                self.train_dataset = TransformWrapper(train_dataset, self.train_transform)
                self.val_dataset = TransformWrapper(val_dataset, self.val_transform)

            elif self.dataset_name == "track_l":
                # Track-L has built-in split support
                train_dataset = TrackLDataset(
                    root=str(self.data_dir),
                    split="train",
                    split_ratios=(self.train_split, self.val_split, self.test_split),
                    compute_indices=self.compute_indices,
                    normalize=self.normalize,
                    num_frames=self.num_frames,
                    sampling_strategy=self.sampling_strategy,
                    seed=self.seed,
                    **self.kwargs,
                )

                val_dataset = TrackLDataset(
                    root=str(self.data_dir),
                    split="val",
                    split_ratios=(self.train_split, self.val_split, self.test_split),
                    compute_indices=self.compute_indices,
                    normalize=self.normalize,
                    num_frames=self.num_frames,
                    sampling_strategy=self.sampling_strategy,
                    seed=self.seed,
                    **self.kwargs,
                )

                # Wrap with transforms
                self.train_dataset = TransformWrapper(train_dataset, self.train_transform)
                self.val_dataset = TransformWrapper(val_dataset, self.val_transform)

            else:
                raise ValueError(f"Unknown dataset: {self.dataset_name}")

        if stage == "test" or stage is None:
            # Create test dataset
            if self.dataset_name == "pastis":
                # For testing, we'll use the remaining split from full dataset
                full_dataset = PASTISDataset(
                    root=str(self.data_dir),
                    split="train",
                    download=False,
                    transform=None,
                    compute_indices=self.compute_indices,
                    normalize=self.normalize,
                    num_frames=self.num_frames,
                    sampling_strategy="full",  # Use all frames for testing
                    **self.kwargs,
                )

                total_size = len(full_dataset)
                train_size = int(self.train_split * total_size)
                val_size = int(self.val_split * total_size)
                test_size = total_size - train_size - val_size

                _, _, test_dataset = random_split(
                    full_dataset,
                    [train_size, val_size, test_size],
                    generator=torch.Generator().manual_seed(self.seed),
                )

                self.test_dataset = TransformWrapper(test_dataset, self.test_transform)

            elif self.dataset_name == "track_l":
                # Track-L has built-in split support
                test_dataset = TrackLDataset(
                    root=str(self.data_dir),
                    split="test",
                    split_ratios=(self.train_split, self.val_split, self.test_split),
                    compute_indices=self.compute_indices,
                    normalize=self.normalize,
                    num_frames=self.num_frames,
                    sampling_strategy="full",  # Use all frames for testing
                    seed=self.seed,
                    **self.kwargs,
                )

                self.test_dataset = TransformWrapper(test_dataset, self.test_transform)

    def _build_train_transform(self) -> Compose:
        """Build augmentation pipeline for training."""
        transforms = []

        # Spatial augmentations
        spatial_config = self.augmentation_config.get("spatial", {})

        if spatial_config.get("random_flip", {}).get("enabled", True):
            p = spatial_config.get("random_flip", {}).get("p", 0.5)
            transforms.append(RandomHorizontalFlip(p=p))
            transforms.append(RandomVerticalFlip(p=p))

        if spatial_config.get("random_rotate", {}).get("enabled", True):
            p = spatial_config.get("random_rotate", {}).get("p", 0.5)
            transforms.append(RandomRotation90(p=p))

        if spatial_config.get("random_brightness", {}).get("enabled", False):
            limit = spatial_config.get("random_brightness", {}).get("limit", 0.2)
            p = spatial_config.get("random_brightness", {}).get("p", 0.3)
            transforms.append(RandomBrightness(limit=limit, p=p))

        if spatial_config.get("random_contrast", {}).get("enabled", False):
            limit = spatial_config.get("random_contrast", {}).get("limit", 0.2)
            p = spatial_config.get("random_contrast", {}).get("p", 0.3)
            transforms.append(RandomContrast(limit=limit, p=p))

        if spatial_config.get("random_noise", {}).get("enabled", False):
            var_limit = spatial_config.get("random_noise", {}).get("var_limit", (0.001, 0.01))
            p = spatial_config.get("random_noise", {}).get("p", 0.2)
            transforms.append(RandomNoise(var_limit=var_limit, p=p))

        # Temporal augmentations
        temporal_config = self.augmentation_config.get("temporal", {})

        if temporal_config.get("random_shift", {}).get("enabled", False):
            max_shift = temporal_config.get("random_shift", {}).get("max_shift", 5)
            p = temporal_config.get("random_shift", {}).get("p", 0.3)
            transforms.append(RandomTemporalShift(max_shift=max_shift, p=p))

        if temporal_config.get("random_dropout", {}).get("enabled", False):
            dropout_prob = temporal_config.get("random_dropout", {}).get("dropout_prob", 0.1)
            p = temporal_config.get("random_dropout", {}).get("p", 0.2)
            transforms.append(RandomTemporalDropout(dropout_prob=dropout_prob, p=p))

        return Compose(transforms) if transforms else None

    def _build_val_transform(self) -> Optional[Compose]:
        """Build transform pipeline for validation (typically no augmentation)."""
        # No augmentation for validation
        return None

    def _build_test_transform(self) -> Optional[Compose]:
        """Build transform pipeline for testing (typically no augmentation)."""
        # No augmentation for testing
        return None

    def train_dataloader(self) -> DataLoader:
        """Create training DataLoader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            drop_last=True,  # Drop last incomplete batch
        )

    def val_dataloader(self) -> DataLoader:
        """Create validation DataLoader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        """Create test DataLoader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=False,  # Don't persist workers for testing
            drop_last=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Clean up after training/testing."""
        # Clean up datasets
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None


class TransformWrapper:
    """
    Wrapper to apply transforms to a subset/split of a dataset.

    This is needed because random_split returns Subset objects,
    which don't have a transform attribute.
    """

    def __init__(self, dataset: Dataset, transform: Optional[Compose] = None) -> None:
        """
        Initialize wrapper.

        Args:
            dataset: Base dataset or subset
            transform: Transform to apply
        """
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Get item with transform applied."""
        sample = self.dataset[index]

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


# Import torch for random_split (needed in setup method)
import torch

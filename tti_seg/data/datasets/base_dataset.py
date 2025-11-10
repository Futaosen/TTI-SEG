"""
Base dataset class for TTI-Seg.

This module provides an abstract base class that defines the interface for all
TTI-Seg datasets. All datasets should inherit from this class and implement
the required methods.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset


class BaseDataset(Dataset, ABC):
    """
    Abstract base class for all TTI-Seg datasets.

    This class defines the standard interface that all datasets must implement.
    It ensures consistency in data format across different data sources.

    All datasets should return a dictionary with the following standardized format:
    {
        "image": Tensor[T, C, H, W],      # Multi-temporal image sequence
        "mask": Tensor[H, W],              # Segmentation mask (optional)
        "hazard_label": Tensor or scalar,  # Hazard prediction target (optional)
        "region_mask": Tensor[H, W],       # Region of interest mask (optional)
        "metadata": Dict,                  # Additional metadata
    }

    Attributes:
        split: Dataset split ("train", "val", or "test")
        transform: Optional transform to apply to samples
        num_classes: Number of segmentation classes
        class_names: List of class names
        ignore_index: Index to ignore in segmentation loss
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize base dataset.

        Args:
            split: Dataset split ("train", "val", or "test")
            transform: Optional transform to apply to samples
            **kwargs: Additional keyword arguments
        """
        super().__init__()

        if split not in ["train", "val", "test"]:
            raise ValueError(f"Split must be 'train', 'val', or 'test', got '{split}'")

        self.split = split
        self.transform = transform

        # These should be set by subclasses
        self.num_classes: int = 0
        self.class_names: List[str] = []
        self.ignore_index: int = -100

    @abstractmethod
    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.

        Returns:
            Number of samples
        """
        pass

    @abstractmethod
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a sample from the dataset.

        Args:
            index: Sample index

        Returns:
            Dictionary containing:
                - image: Tensor[T, C, H, W] - Multi-temporal image sequence
                - mask: Tensor[H, W] - Segmentation mask (if available)
                - hazard_label: Tensor or scalar - Hazard label (if available)
                - region_mask: Tensor[H, W] - Region mask (if available)
                - metadata: Dict - Additional information (timestamps, coordinates, etc.)
        """
        pass

    def get_sample_info(self, index: int) -> Dict[str, Any]:
        """
        Get metadata about a sample without loading the full data.

        Args:
            index: Sample index

        Returns:
            Dictionary with sample metadata
        """
        sample = self[index]
        return sample.get("metadata", {})

    def get_class_distribution(self) -> Dict[int, int]:
        """
        Compute class distribution in the dataset.

        Returns:
            Dictionary mapping class indices to counts
        """
        distribution: Dict[int, int] = {}

        for i in range(len(self)):
            sample = self[i]
            if "mask" in sample:
                mask = sample["mask"]
                unique, counts = torch.unique(mask, return_counts=True)
                for cls, count in zip(unique.tolist(), counts.tolist()):
                    if cls != self.ignore_index:
                        distribution[cls] = distribution.get(cls, 0) + count

        return distribution

    def get_class_weights(
        self,
        method: str = "inverse_frequency",
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Compute class weights for handling imbalanced datasets.

        Args:
            method: Weighting method ("inverse_frequency" or "effective_number")
            normalize: Whether to normalize weights to sum to num_classes

        Returns:
            Tensor of class weights
        """
        distribution = self.get_class_distribution()

        if not distribution:
            return torch.ones(self.num_classes)

        # Get total pixel count
        total = sum(distribution.values())

        # Compute weights
        weights = torch.zeros(self.num_classes)

        for cls in range(self.num_classes):
            count = distribution.get(cls, 0)
            if count > 0:
                if method == "inverse_frequency":
                    weights[cls] = total / (count * self.num_classes)
                elif method == "effective_number":
                    # Effective number of samples (Cui et al., CVPR 2019)
                    beta = 0.999
                    weights[cls] = (1 - beta) / (1 - beta ** count)
                else:
                    raise ValueError(f"Unknown weighting method: {method}")
            else:
                weights[cls] = 0.0

        if normalize and weights.sum() > 0:
            weights = weights * self.num_classes / weights.sum()

        return weights

    def validate_sample(self, sample: Dict[str, Any]) -> bool:
        """
        Validate that a sample has the expected format.

        Args:
            sample: Sample dictionary to validate

        Returns:
            True if valid, False otherwise
        """
        # Check required keys
        if "image" not in sample:
            return False

        # Check image shape
        image = sample["image"]
        if not isinstance(image, torch.Tensor):
            return False
        if image.ndim != 4:  # [T, C, H, W]
            return False

        # Check mask if present
        if "mask" in sample:
            mask = sample["mask"]
            if not isinstance(mask, torch.Tensor):
                return False
            if mask.ndim != 2:  # [H, W]
                return False
            # Check spatial dimensions match
            if mask.shape != image.shape[-2:]:
                return False

        # Check region mask if present
        if "region_mask" in sample:
            region_mask = sample["region_mask"]
            if not isinstance(region_mask, torch.Tensor):
                return False
            if region_mask.ndim != 2:
                return False
            if region_mask.shape != image.shape[-2:]:
                return False

        return True

    def __repr__(self) -> str:
        """String representation of the dataset."""
        return (
            f"{self.__class__.__name__}("
            f"split={self.split}, "
            f"num_samples={len(self)}, "
            f"num_classes={self.num_classes})"
        )


class SegmentationDataset(BaseDataset):
    """
    Base class for segmentation-only datasets.

    This is a convenience class for datasets that only provide segmentation
    labels (no hazard labels).
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize segmentation dataset.

        Args:
            split: Dataset split
            transform: Optional transform
            **kwargs: Additional arguments
        """
        super().__init__(split=split, transform=transform, **kwargs)


class HazardDataset(BaseDataset):
    """
    Base class for hazard prediction datasets.

    This is a convenience class for datasets that provide hazard labels
    (may or may not have segmentation labels).
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize hazard dataset.

        Args:
            split: Dataset split
            transform: Optional transform
            **kwargs: Additional arguments
        """
        super().__init__(split=split, transform=transform, **kwargs)

        # Hazard-specific attributes
        self.num_hazard_classes: int = 0
        self.hazard_class_names: List[str] = []

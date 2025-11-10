"""
PASTIS dataset wrapper for TTI-Seg.

PASTIS (Panoptic Agricultural Satellite Time Series) is a benchmark dataset
for crop type segmentation from Sentinel-2 satellite imagery.

Reference:
    Garnot et al., "Panoptic Segmentation of Satellite Image Time Series
    with Convolutional Temporal Attention Networks", ICCV 2021
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import numpy as np
from torchgeo.datasets import PASTIS as TorchGeoPASTIS

from tti_seg.data.datasets.base_dataset import SegmentationDataset
from tti_seg.data.preprocessing.indices import add_indices_as_channels
from tti_seg.data.preprocessing.normalization import min_max_normalize, z_score_normalize


class PASTISDataset(SegmentationDataset):
    """
    Wrapper around TorchGeo's PASTIS dataset with TTI-Seg preprocessing.

    PASTIS contains 2,433 image patches (128×128 pixels) of agricultural regions
    in France, with 10 Sentinel-2 spectral bands and panoptic segmentation labels
    for 18 crop types + background.

    Features:
        - Multi-temporal Sentinel-2 imagery (full growing season, ~40 timesteps)
        - 10 spectral bands: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
        - Pixel-level semantic segmentation (18 crop classes + background)
        - Optional NDVI/EVI computation as additional channels
        - Temporal sampling strategies (uniform, random, full)
        - Data normalization and augmentation support

    Args:
        root: Root directory containing PASTIS data
        split: Dataset split ("train", "val", or "test")
        download: Whether to download the dataset if not present
        transform: Optional transform to apply to samples
        compute_indices: List of vegetation indices to compute (e.g., ["ndvi", "evi"])
        normalize: Normalization method ("minmax", "zscore", or None)
        num_frames: Number of temporal frames to sample (None = use all)
        sampling_strategy: How to sample frames ("uniform", "random", "full")
        min_frames: Minimum number of frames required
        **kwargs: Additional arguments passed to base class

    Example:
        >>> # Basic usage
        >>> dataset = PASTISDataset(
        ...     root="data/raw/pastis",
        ...     split="train",
        ...     download=True,
        ...     compute_indices=["ndvi"],
        ...     normalize="minmax",
        ... )
        >>> sample = dataset[0]
        >>> sample["image"].shape  # torch.Size([T, 11, 128, 128])  # 10 bands + NDVI
        >>> sample["mask"].shape   # torch.Size([128, 128])

        >>> # With temporal sampling
        >>> dataset = PASTISDataset(
        ...     root="data/raw/pastis",
        ...     split="train",
        ...     num_frames=30,
        ...     sampling_strategy="uniform",
        ... )
        >>> sample = dataset[0]
        >>> sample["image"].shape  # torch.Size([30, 10, 128, 128])
    """

    # PASTIS class names (19 classes: 18 crops + background)
    CLASS_NAMES = [
        "Background",
        "Wheat",
        "Barley",
        "Corn",
        "Sunflower",
        "Rapeseed",
        "Soy",
        "Sugar beet",
        "Alfalfa",
        "Meadow",
        "Sorghum",
        "Peas",
        "Potatoes",
        "Orchards",
        "Vineyards",
        "Forests",
        "Urban",
        "Water",
        "Other",
    ]

    # Sentinel-2 band names in PASTIS
    BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

    def __init__(
        self,
        root: str = "data/raw/pastis",
        split: str = "train",
        download: bool = False,
        transform: Optional[Callable] = None,
        compute_indices: Optional[List[str]] = None,
        normalize: Optional[str] = "minmax",
        num_frames: Optional[int] = None,
        sampling_strategy: str = "uniform",
        min_frames: int = 5,
        **kwargs: Any,
    ) -> None:
        """Initialize PASTIS dataset wrapper."""
        super().__init__(split=split, transform=transform, **kwargs)

        # Store parameters
        self.root = Path(root)
        self.download = download
        self.compute_indices = compute_indices or []
        self.normalize = normalize
        self.num_frames = num_frames
        self.sampling_strategy = sampling_strategy
        self.min_frames = min_frames

        # Set dataset properties
        self.num_classes = 19  # 18 crops + background
        self.class_names = self.CLASS_NAMES
        self.ignore_index = 0  # Background class

        # Initialize TorchGeo PASTIS dataset
        self._init_torchgeo_dataset()

        # Compute dataset statistics for normalization (if needed)
        self.normalization_stats: Optional[Dict[str, torch.Tensor]] = None
        if self.normalize == "zscore":
            self._compute_normalization_stats()

    def _init_torchgeo_dataset(self) -> None:
        """Initialize the underlying TorchGeo PASTIS dataset."""
        try:
            self.torchgeo_dataset = TorchGeoPASTIS(
                root=str(self.root),
                download=self.download,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize TorchGeo PASTIS dataset. "
                f"Make sure the dataset is downloaded or set download=True. Error: {e}"
            )

    def _compute_normalization_stats(self) -> None:
        """Compute mean and std for z-score normalization."""
        # For efficiency, we'll compute stats from a subset of the data
        # In production, you might want to pre-compute and cache these
        print("Computing normalization statistics (this may take a while)...")

        # Sample a subset for stats computation
        num_samples = min(100, len(self.torchgeo_dataset))
        indices = np.random.choice(len(self.torchgeo_dataset), num_samples, replace=False)

        all_values: List[torch.Tensor] = []

        for idx in indices:
            sample = self.torchgeo_dataset[int(idx)]
            image = sample["image"]  # [T, C, H, W]
            all_values.append(image.reshape(image.shape[1], -1))  # [C, T*H*W]

        # Concatenate and compute stats
        all_values_concat = torch.cat(all_values, dim=1)  # [C, N]
        mean = all_values_concat.mean(dim=1)  # [C]
        std = all_values_concat.std(dim=1)  # [C]

        self.normalization_stats = {"mean": mean, "std": std}

        print(f"Normalization stats computed: mean shape={mean.shape}, std shape={std.shape}")

    def _sample_frames(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample temporal frames from the full sequence.

        Args:
            image: Full temporal sequence [T, C, H, W]
            mask: Segmentation mask [H, W] (static across time)

        Returns:
            Tuple of (sampled_image, mask):
                - sampled_image: [T', C, H, W] where T' = num_frames
                - mask: [H, W] (unchanged)
        """
        T = image.shape[0]

        # If num_frames is None or >= T, return full sequence
        if self.num_frames is None or self.num_frames >= T:
            return image, mask

        # Ensure we have enough frames
        if T < self.min_frames:
            raise ValueError(
                f"Sample has only {T} frames, but min_frames={self.min_frames}"
            )

        num_frames_to_sample = min(self.num_frames, T)

        if self.sampling_strategy == "uniform":
            # Uniformly sample frames across the sequence
            indices = torch.linspace(0, T - 1, num_frames_to_sample, dtype=torch.long)
            sampled_image = image[indices]

        elif self.sampling_strategy == "random":
            # Randomly sample frames
            indices = torch.randperm(T)[:num_frames_to_sample]
            indices = torch.sort(indices)[0]  # Sort to maintain temporal order
            sampled_image = image[indices]

        elif self.sampling_strategy == "full":
            # Use all frames (same as not sampling)
            sampled_image = image

        else:
            raise ValueError(
                f"Unknown sampling strategy: {self.sampling_strategy}. "
                f"Options: 'uniform', 'random', 'full'"
            )

        return sampled_image, mask

    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        """
        Normalize image based on the specified method.

        Args:
            image: Input image [T, C, H, W]

        Returns:
            Normalized image [T, C, H, W]
        """
        if self.normalize == "minmax":
            return min_max_normalize(image, per_channel=True)

        elif self.normalize == "zscore":
            if self.normalization_stats is None:
                raise ValueError("Normalization stats not computed for zscore normalization")

            mean = self.normalization_stats["mean"]  # [C]
            std = self.normalization_stats["std"]  # [C]

            # Reshape for broadcasting: [1, C, 1, 1]
            mean = mean.view(1, -1, 1, 1)
            std = std.view(1, -1, 1, 1)

            return z_score_normalize(image, mean=mean, std=std, per_channel=False)

        elif self.normalize is None:
            return image

        else:
            raise ValueError(f"Unknown normalization method: {self.normalize}")

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.torchgeo_dataset)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a sample from the dataset.

        Args:
            index: Sample index

        Returns:
            Dictionary containing:
                - image: Tensor[T, C, H, W] - Multi-temporal image (with optional indices)
                - mask: Tensor[H, W] - Segmentation mask
                - metadata: Dict - Sample metadata (index, timestamps, etc.)
        """
        # Get sample from TorchGeo
        torchgeo_sample = self.torchgeo_dataset[index]

        # Extract image and mask
        image = torchgeo_sample["image"]  # [T, C, H, W]
        mask = torchgeo_sample["mask"]  # [H, W]

        # Convert to torch tensors if needed
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()

        # Temporal sampling
        image, mask = self._sample_frames(image, mask)

        # Compute vegetation indices if requested
        if self.compute_indices:
            # PASTIS bands: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
            # Indices: 0,  1,  2,  3,  4,  5,  6,  7,   8,   9
            band_mapping = {
                "B2": 0,   # Blue
                "B3": 1,   # Green
                "B4": 2,   # Red
                "B5": 3,   # Red Edge 1
                "B6": 4,   # Red Edge 2
                "B7": 5,   # Red Edge 3
                "B8": 6,   # NIR
                "B8A": 7,  # Narrow NIR
                "B11": 8,  # SWIR 1
                "B12": 9,  # SWIR 2
            }

            image = add_indices_as_channels(
                image,
                indices=self.compute_indices,
                band_mapping=band_mapping
            )

        # Normalize image
        image = self._normalize_image(image)

        # Create sample dictionary
        sample = {
            "image": image,
            "mask": mask,
            "metadata": {
                "index": index,
                "dataset": "PASTIS",
                "num_timesteps": image.shape[0],
                "num_channels": image.shape[1],
                "spatial_size": (image.shape[2], image.shape[3]),
                "num_classes": self.num_classes,
                "class_names": self.class_names,
            },
        }

        # Apply transforms if any
        if self.transform is not None:
            sample = self.transform(sample)

        # Validate sample format
        assert self.validate_sample(sample), "Invalid sample format"

        return sample

    def plot_sample(
        self,
        index: int,
        timestep: int = 0,
        rgb_bands: Tuple[int, int, int] = (2, 1, 0),  # Red, Green, Blue
        show_mask: bool = True,
    ) -> None:
        """
        Visualize a sample from the dataset.

        Args:
            index: Sample index
            timestep: Which timestep to visualize
            rgb_bands: Indices of bands to use for RGB visualization
            show_mask: Whether to show the segmentation mask

        Example:
            >>> dataset = PASTISDataset(root="data/raw/pastis", split="train")
            >>> dataset.plot_sample(0, timestep=15, show_mask=True)
        """
        import matplotlib.pyplot as plt

        sample = self[index]
        image = sample["image"]  # [T, C, H, W]
        mask = sample["mask"]  # [H, W]

        fig, axes = plt.subplots(1, 2 if show_mask else 1, figsize=(12, 6))

        if not show_mask:
            axes = [axes]

        # Plot RGB image
        rgb_image = image[timestep, rgb_bands, :, :].permute(1, 2, 0)  # [H, W, 3]

        # Normalize for visualization
        rgb_image = (rgb_image - rgb_image.min()) / (rgb_image.max() - rgb_image.min())
        rgb_image = torch.clamp(rgb_image, 0, 1)

        axes[0].imshow(rgb_image.numpy())
        axes[0].set_title(f"RGB Image (timestep {timestep}/{image.shape[0]})")
        axes[0].axis("off")

        # Plot mask if requested
        if show_mask:
            axes[1].imshow(mask.numpy(), cmap="tab20")
            axes[1].set_title("Segmentation Mask")
            axes[1].axis("off")

            # Add colorbar with class names
            cbar = plt.colorbar(axes[1].images[0], ax=axes[1], fraction=0.046, pad=0.04)
            cbar.set_label("Crop Type")

        plt.suptitle(f"PASTIS Sample {index}")
        plt.tight_layout()
        plt.show()

    def get_sample_summary(self, index: int) -> str:
        """
        Get a text summary of a sample.

        Args:
            index: Sample index

        Returns:
            Formatted string with sample information
        """
        sample = self[index]
        image = sample["image"]
        mask = sample["mask"]
        metadata = sample["metadata"]

        # Compute class distribution
        unique, counts = torch.unique(mask, return_counts=True)
        class_dist = {
            self.class_names[cls.item()]: count.item()
            for cls, count in zip(unique, counts)
            if cls.item() < len(self.class_names)
        }

        summary = f"""
PASTIS Sample {index}
====================
Image shape: {image.shape} (T, C, H, W)
Mask shape: {mask.shape}
Number of timesteps: {metadata['num_timesteps']}
Number of channels: {metadata['num_channels']}
Spatial size: {metadata['spatial_size']}

Class distribution:
{'-' * 40}
"""
        for class_name, count in sorted(class_dist.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / mask.numel()) * 100
            summary += f"{class_name:15s}: {count:6d} pixels ({percentage:5.2f}%)\n"

        return summary

"""
Spatial augmentation transforms for multi-temporal satellite imagery.

These transforms operate on the spatial dimensions (H, W) and are applied
consistently across all timesteps to maintain temporal coherence.
"""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import random


class RandomHorizontalFlip:
    """
    Randomly flip image and mask horizontally.

    Args:
        p: Probability of applying the flip

    Example:
        >>> transform = RandomHorizontalFlip(p=0.5)
        >>> sample = transform(sample)
    """

    def __init__(self, p: float = 0.5) -> None:
        """Initialize transform."""
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]
            mask = sample.get("mask", None)

            # Flip image horizontally (last dimension)
            image = torch.flip(image, dims=[-1])

            # Flip mask if present
            if mask is not None:
                mask = torch.flip(mask, dims=[-1])
                sample["mask"] = mask

            sample["image"] = image

        return sample


class RandomVerticalFlip:
    """
    Randomly flip image and mask vertically.

    Args:
        p: Probability of applying the flip
    """

    def __init__(self, p: float = 0.5) -> None:
        """Initialize transform."""
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]
            mask = sample.get("mask", None)

            # Flip image vertically (second to last dimension)
            image = torch.flip(image, dims=[-2])

            # Flip mask if present
            if mask is not None:
                mask = torch.flip(mask, dims=[-2])
                sample["mask"] = mask

            sample["image"] = image

        return sample


class RandomRotation90:
    """
    Randomly rotate image and mask by 90-degree increments.

    Args:
        p: Probability of applying rotation
    """

    def __init__(self, p: float = 0.5) -> None:
        """Initialize transform."""
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]
            mask = sample.get("mask", None)

            # Choose random rotation: 90, 180, or 270 degrees
            k = random.choice([1, 2, 3])  # Number of 90-degree rotations

            # Rotate image (dims=-2,-1 corresponds to H,W)
            image = torch.rot90(image, k=k, dims=[-2, -1])

            # Rotate mask if present
            if mask is not None:
                mask = torch.rot90(mask, k=k, dims=[-2, -1])
                sample["mask"] = mask

            sample["image"] = image

        return sample


class RandomCrop:
    """
    Randomly crop image and mask to a specified size.

    Args:
        size: Output size (height, width)
        padding: Optional padding to add before cropping
        p: Probability of applying the crop

    Example:
        >>> # Crop to 64×64 patches
        >>> transform = RandomCrop(size=(64, 64), p=1.0)
        >>> sample = transform(sample)
    """

    def __init__(
        self,
        size: Tuple[int, int],
        padding: Optional[int] = None,
        p: float = 1.0,
    ) -> None:
        """Initialize transform."""
        self.size = size
        self.padding = padding
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() > self.p:
            return sample

        image = sample["image"]  # [T, C, H, W]
        mask = sample.get("mask", None)

        T, C, H, W = image.shape
        crop_h, crop_w = self.size

        # Add padding if specified
        if self.padding is not None:
            image = F.pad(image, (self.padding,) * 4, mode="reflect")
            if mask is not None:
                mask = F.pad(mask, (self.padding,) * 4, mode="reflect")
            H, W = H + 2 * self.padding, W + 2 * self.padding

        # Random crop coordinates
        if H > crop_h:
            top = random.randint(0, H - crop_h)
        else:
            top = 0

        if W > crop_w:
            left = random.randint(0, W - crop_w)
        else:
            left = 0

        # Crop image
        image = image[:, :, top:top + crop_h, left:left + crop_w]

        # Crop mask if present
        if mask is not None:
            mask = mask[top:top + crop_h, left:left + crop_w]
            sample["mask"] = mask

        sample["image"] = image

        return sample


class Resize:
    """
    Resize image and mask to a specified size.

    Args:
        size: Output size (height, width)
        interpolation: Interpolation mode for image ("bilinear" or "nearest")

    Example:
        >>> transform = Resize(size=(256, 256))
        >>> sample = transform(sample)
    """

    def __init__(
        self,
        size: Tuple[int, int],
        interpolation: str = "bilinear",
    ) -> None:
        """Initialize transform."""
        self.size = size
        self.interpolation = interpolation

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        image = sample["image"]  # [T, C, H, W]
        mask = sample.get("mask", None)

        T, C, H, W = image.shape

        # Resize image
        # Need to reshape to [T*C, H, W] for resize, then reshape back
        image_reshaped = image.view(T * C, H, W).unsqueeze(1)  # [T*C, 1, H, W]
        image_resized = F.interpolate(
            image_reshaped,
            size=self.size,
            mode=self.interpolation,
            align_corners=False if self.interpolation == "bilinear" else None
        )
        image = image_resized.squeeze(1).view(T, C, *self.size)

        # Resize mask if present (use nearest neighbor for masks)
        if mask is not None:
            mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
            mask = F.interpolate(
                mask.float(),
                size=self.size,
                mode="nearest"
            )
            mask = mask.squeeze(0).squeeze(0).long()  # [H', W']
            sample["mask"] = mask

        sample["image"] = image

        return sample


class RandomBrightness:
    """
    Randomly adjust brightness of the image.

    Args:
        limit: Maximum brightness adjustment factor (e.g., 0.2 = ±20%)
        p: Probability of applying the transform

    Example:
        >>> transform = RandomBrightness(limit=0.2, p=0.5)
        >>> sample = transform(sample)
    """

    def __init__(self, limit: float = 0.2, p: float = 0.5) -> None:
        """Initialize transform."""
        self.limit = limit
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]

            # Random brightness factor
            factor = 1.0 + random.uniform(-self.limit, self.limit)

            # Apply brightness adjustment
            image = image * factor
            image = torch.clamp(image, 0, 1)  # Assuming normalized images

            sample["image"] = image

        return sample


class RandomContrast:
    """
    Randomly adjust contrast of the image.

    Args:
        limit: Maximum contrast adjustment factor
        p: Probability of applying the transform
    """

    def __init__(self, limit: float = 0.2, p: float = 0.5) -> None:
        """Initialize transform."""
        self.limit = limit
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]

            # Random contrast factor
            factor = 1.0 + random.uniform(-self.limit, self.limit)

            # Compute mean and adjust contrast
            mean = image.mean(dim=(-2, -1), keepdim=True)  # [T, C, 1, 1]
            image = (image - mean) * factor + mean
            image = torch.clamp(image, 0, 1)

            sample["image"] = image

        return sample


class RandomNoise:
    """
    Add random Gaussian noise to the image.

    Args:
        var_limit: Range of noise variance (min, max)
        p: Probability of applying the transform

    Example:
        >>> transform = RandomNoise(var_limit=(0.001, 0.01), p=0.3)
        >>> sample = transform(sample)
    """

    def __init__(
        self,
        var_limit: Tuple[float, float] = (0.001, 0.01),
        p: float = 0.3,
    ) -> None:
        """Initialize transform."""
        self.var_limit = var_limit
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]

            # Random noise variance
            var = random.uniform(*self.var_limit)

            # Add Gaussian noise
            noise = torch.randn_like(image) * (var ** 0.5)
            image = image + noise
            image = torch.clamp(image, 0, 1)

            sample["image"] = image

        return sample


class Compose:
    """
    Compose multiple transforms together.

    Args:
        transforms: List of transforms to apply sequentially

    Example:
        >>> transforms = Compose([
        ...     RandomHorizontalFlip(p=0.5),
        ...     RandomVerticalFlip(p=0.5),
        ...     RandomRotation90(p=0.5),
        ...     RandomBrightness(limit=0.2, p=0.3),
        ... ])
        >>> sample = transforms(sample)
    """

    def __init__(self, transforms: list) -> None:
        """Initialize composed transforms."""
        self.transforms = transforms

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply all transforms sequentially."""
        for transform in self.transforms:
            sample = transform(sample)
        return sample

    def __repr__(self) -> str:
        """String representation."""
        format_string = self.__class__.__name__ + "("
        for t in self.transforms:
            format_string += "\n"
            format_string += f"    {t}"
        format_string += "\n)"
        return format_string

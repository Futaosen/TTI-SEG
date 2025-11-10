"""
Temporal augmentation transforms for multi-temporal satellite imagery.

These transforms operate on the temporal dimension (T) to augment time series data.
"""

from typing import Any, Dict, Optional

import torch
import random


class RandomTemporalShift:
    """
    Randomly shift the temporal sequence forward or backward.

    This simulates different observation periods (e.g., early vs late season).

    Args:
        max_shift: Maximum number of timesteps to shift
        p: Probability of applying the transform

    Example:
        >>> transform = RandomTemporalShift(max_shift=5, p=0.5)
        >>> sample = transform(sample)  # Shifts time series by ±5 timesteps
    """

    def __init__(self, max_shift: int = 5, p: float = 0.5) -> None:
        """Initialize transform."""
        self.max_shift = max_shift
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]
            T = image.shape[0]

            # Random shift amount
            shift = random.randint(-self.max_shift, self.max_shift)

            if shift > 0:
                # Shift forward: remove first `shift` frames, repeat last frame
                image = torch.cat([
                    image[shift:],
                    image[-1:].repeat(shift, 1, 1, 1)
                ], dim=0)
            elif shift < 0:
                # Shift backward: remove last `|shift|` frames, repeat first frame
                image = torch.cat([
                    image[0:1].repeat(-shift, 1, 1, 1),
                    image[:shift]
                ], dim=0)

            sample["image"] = image

        return sample


class RandomTemporalSubsample:
    """
    Randomly subsample timesteps from the sequence.

    Args:
        num_frames: Number of frames to keep (if None, use random number)
        min_frames: Minimum number of frames to keep
        max_frames: Maximum number of frames to keep (if num_frames is None)
        p: Probability of applying the transform

    Example:
        >>> # Subsample to 20 random timesteps
        >>> transform = RandomTemporalSubsample(num_frames=20, p=1.0)
        >>> sample = transform(sample)
    """

    def __init__(
        self,
        num_frames: Optional[int] = None,
        min_frames: int = 5,
        max_frames: Optional[int] = None,
        p: float = 0.5,
    ) -> None:
        """Initialize transform."""
        self.num_frames = num_frames
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]
            T = image.shape[0]

            # Determine number of frames to sample
            if self.num_frames is not None:
                num_frames_to_sample = min(self.num_frames, T)
            else:
                max_frames = self.max_frames or T
                num_frames_to_sample = random.randint(
                    self.min_frames,
                    min(max_frames, T)
                )

            # Randomly select indices (sorted to maintain temporal order)
            indices = torch.randperm(T)[:num_frames_to_sample]
            indices = torch.sort(indices)[0]

            # Subsample
            image = image[indices]
            sample["image"] = image

        return sample


class RandomTemporalDropout:
    """
    Randomly drop out (zero out) individual timesteps.

    This simulates missing observations due to clouds or sensor issues.

    Args:
        dropout_prob: Probability of dropping each timestep
        fill_value: Value to use for dropped timesteps (default: 0)
        p: Probability of applying the transform

    Example:
        >>> # Drop 10% of timesteps on average
        >>> transform = RandomTemporalDropout(dropout_prob=0.1, p=0.5)
        >>> sample = transform(sample)
    """

    def __init__(
        self,
        dropout_prob: float = 0.1,
        fill_value: float = 0.0,
        p: float = 0.5,
    ) -> None:
        """Initialize transform."""
        self.dropout_prob = dropout_prob
        self.fill_value = fill_value
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]
            T = image.shape[0]

            # Create dropout mask for each timestep
            dropout_mask = torch.rand(T) > self.dropout_prob  # [T]

            # Apply mask
            dropout_mask = dropout_mask.view(T, 1, 1, 1)  # [T, 1, 1, 1]
            image = torch.where(
                dropout_mask,
                image,
                torch.tensor(self.fill_value, dtype=image.dtype, device=image.device)
            )

            sample["image"] = image

        return sample


class RandomTemporalReverse:
    """
    Randomly reverse the temporal sequence.

    This can help with temporal invariance, though may not be suitable
    for all tasks (e.g., predicting future events).

    Args:
        p: Probability of applying the transform

    Example:
        >>> transform = RandomTemporalReverse(p=0.2)
        >>> sample = transform(sample)
    """

    def __init__(self, p: float = 0.2) -> None:
        """Initialize transform."""
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]

            # Reverse temporal dimension
            image = torch.flip(image, dims=[0])

            sample["image"] = image

        return sample


class TemporalSmoothing:
    """
    Apply temporal smoothing (moving average) to the sequence.

    This can help reduce noise in the time series.

    Args:
        kernel_size: Size of the smoothing kernel (must be odd)
        p: Probability of applying the transform

    Example:
        >>> # Apply 3-frame moving average
        >>> transform = TemporalSmoothing(kernel_size=3, p=0.3)
        >>> sample = transform(sample)
    """

    def __init__(self, kernel_size: int = 3, p: float = 0.3) -> None:
        """Initialize transform."""
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.kernel_size = kernel_size
        self.p = p

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        if random.random() < self.p:
            image = sample["image"]  # [T, C, H, W]
            T, C, H, W = image.shape

            # Create 1D averaging kernel
            padding = self.kernel_size // 2
            kernel = torch.ones(1, 1, self.kernel_size) / self.kernel_size

            # Apply smoothing to each channel and spatial location
            # Reshape to [T, C*H*W] for efficient convolution
            image_reshaped = image.permute(1, 2, 3, 0).reshape(C * H * W, 1, T)

            # Apply 1D convolution along temporal dimension
            import torch.nn.functional as F
            smoothed = F.conv1d(
                image_reshaped,
                kernel.repeat(C * H * W, 1, 1),
                padding=padding,
                groups=C * H * W
            )

            # Reshape back to [T, C, H, W]
            image = smoothed.reshape(C, H, W, T).permute(3, 0, 1, 2)

            sample["image"] = image

        return sample


class UniformTemporalSample:
    """
    Sample timesteps uniformly from the sequence.

    Args:
        num_frames: Number of frames to sample

    Example:
        >>> # Always sample 30 uniformly spaced frames
        >>> transform = UniformTemporalSample(num_frames=30)
        >>> sample = transform(sample)
    """

    def __init__(self, num_frames: int) -> None:
        """Initialize transform."""
        self.num_frames = num_frames

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply transform to sample."""
        image = sample["image"]  # [T, C, H, W]
        T = image.shape[0]

        if T == self.num_frames:
            return sample

        # Uniformly sample indices
        indices = torch.linspace(0, T - 1, self.num_frames, dtype=torch.long)

        # Sample
        image = image[indices]
        sample["image"] = image

        return sample

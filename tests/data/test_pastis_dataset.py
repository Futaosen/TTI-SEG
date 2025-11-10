"""
Unit tests for PASTIS dataset wrapper.

Run with: pytest tests/data/test_pastis_dataset.py -v
"""

import pytest
import torch
from pathlib import Path

from tti_seg.data.datasets.pastis import PASTISDataset
from tti_seg.data.preprocessing.indices import compute_ndvi, add_indices_as_channels
from tti_seg.data.preprocessing.normalization import min_max_normalize, z_score_normalize


class TestPASTISDataset:
    """Test PASTIS dataset wrapper."""

    @pytest.fixture
    def mock_pastis_sample(self):
        """Create a mock PASTIS sample for testing."""
        return {
            "image": torch.rand(40, 10, 128, 128),  # 40 timesteps, 10 bands
            "mask": torch.randint(0, 19, (128, 128)),  # 19 classes
        }

    def test_dataset_initialization(self):
        """Test that dataset can be initialized."""
        # This is a basic smoke test
        # In practice, you'd want to mock the TorchGeo dataset
        # to avoid requiring actual data downloads during testing

        dataset = PASTISDataset(
            root="data/raw/pastis",
            split="train",
            download=False,  # Don't download during tests
            compute_indices=[],
            normalize=None,
            num_frames=None,
        )

        assert dataset.num_classes == 19
        assert len(dataset.class_names) == 19
        assert dataset.ignore_index == 0

    def test_sample_format(self, mock_pastis_sample):
        """Test that samples have the correct format."""
        image = mock_pastis_sample["image"]
        mask = mock_pastis_sample["mask"]

        # Check shapes
        assert image.ndim == 4, "Image should be 4D (T, C, H, W)"
        assert mask.ndim == 2, "Mask should be 2D (H, W)"

        # Check spatial dimensions match
        assert image.shape[-2:] == mask.shape

    def test_temporal_sampling_uniform(self, mock_pastis_sample):
        """Test uniform temporal sampling."""
        dataset = PASTISDataset(
            root="data/raw/pastis",
            split="train",
            download=False,
            num_frames=20,
            sampling_strategy="uniform",
        )

        image = mock_pastis_sample["image"]
        mask = mock_pastis_sample["mask"]

        sampled_image, sampled_mask = dataset._sample_frames(image, mask)

        assert sampled_image.shape[0] == 20, "Should sample 20 frames"
        assert sampled_image.shape[1:] == image.shape[1:], "Other dims should match"

    def test_normalization(self, mock_pastis_sample):
        """Test image normalization."""
        image = mock_pastis_sample["image"]

        # Min-max normalization
        normalized = min_max_normalize(image, per_channel=True)
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0

        # Z-score normalization
        normalized = z_score_normalize(image, per_channel=True)
        # Check that mean is close to 0 and std is close to 1 (approximately)
        flat_image = normalized.view(normalized.shape[1], -1)
        mean = flat_image.mean(dim=1)
        std = flat_image.std(dim=1)
        assert torch.allclose(mean, torch.zeros_like(mean), atol=0.1)
        assert torch.allclose(std, torch.ones_like(std), atol=0.1)


class TestVegetationIndices:
    """Test vegetation indices computation."""

    def test_ndvi_computation(self):
        """Test NDVI computation."""
        red = torch.rand(30, 128, 128)
        nir = torch.rand(30, 128, 128)

        ndvi = compute_ndvi(red, nir)

        assert ndvi.shape == red.shape
        assert ndvi.min() >= -1.0
        assert ndvi.max() <= 1.0

    def test_ndvi_extremes(self):
        """Test NDVI with extreme values."""
        # All red, no NIR -> NDVI = -1
        red = torch.ones(10, 10)
        nir = torch.zeros(10, 10)
        ndvi = compute_ndvi(red, nir)
        assert torch.allclose(ndvi, torch.tensor(-1.0), atol=0.01)

        # No red, all NIR -> NDVI = 1
        red = torch.zeros(10, 10)
        nir = torch.ones(10, 10)
        ndvi = compute_ndvi(red, nir)
        assert torch.allclose(ndvi, torch.tensor(1.0), atol=0.01)

    def test_add_indices_as_channels(self):
        """Test adding indices as channels."""
        image = torch.rand(30, 10, 128, 128)  # Sentinel-2 format

        # Add NDVI
        image_with_ndvi = add_indices_as_channels(image, indices=["ndvi"])

        assert image_with_ndvi.shape[0] == 30  # Same timesteps
        assert image_with_ndvi.shape[1] == 11  # 10 + 1 (NDVI)
        assert image_with_ndvi.shape[2:] == (128, 128)  # Same spatial dims

        # Add multiple indices
        image_with_indices = add_indices_as_channels(
            image,
            indices=["ndvi", "evi"]
        )
        assert image_with_indices.shape[1] == 12  # 10 + 2 indices


class TestDataTransforms:
    """Test data transforms."""

    def test_horizontal_flip(self):
        """Test horizontal flip transform."""
        from tti_seg.data.transforms.spatial import RandomHorizontalFlip

        transform = RandomHorizontalFlip(p=1.0)  # Always flip

        sample = {
            "image": torch.rand(30, 10, 128, 128),
            "mask": torch.randint(0, 19, (128, 128)),
        }

        original_image = sample["image"].clone()
        transformed = transform(sample)

        # Check that flip was applied
        assert torch.equal(
            transformed["image"],
            torch.flip(original_image, dims=[-1])
        )

    def test_temporal_dropout(self):
        """Test temporal dropout transform."""
        from tti_seg.data.transforms.temporal import RandomTemporalDropout

        transform = RandomTemporalDropout(dropout_prob=0.5, p=1.0)

        sample = {
            "image": torch.ones(30, 10, 128, 128),  # All ones
        }

        transformed = transform(sample)

        # Some timesteps should be zero (dropped)
        assert (transformed["image"] == 0).any()
        # But not all
        assert (transformed["image"] == 1).any()

    def test_compose_transforms(self):
        """Test composing multiple transforms."""
        from tti_seg.data.transforms.spatial import Compose, RandomHorizontalFlip, RandomRotation90

        transforms = Compose([
            RandomHorizontalFlip(p=1.0),
            RandomRotation90(p=1.0),
        ])

        sample = {
            "image": torch.rand(30, 10, 128, 128),
            "mask": torch.randint(0, 19, (128, 128)),
        }

        original_image = sample["image"].clone()
        transformed = transforms(sample)

        # Image should be different (transformed)
        assert not torch.equal(transformed["image"], original_image)


@pytest.mark.skipif(
    not Path("data/raw/pastis").exists(),
    reason="PASTIS dataset not available"
)
class TestPASTISIntegration:
    """Integration tests requiring actual PASTIS data."""

    def test_load_real_sample(self):
        """Test loading a real sample from PASTIS."""
        dataset = PASTISDataset(
            root="data/raw/pastis",
            split="train",
            download=False,
            compute_indices=["ndvi"],
            normalize="minmax",
            num_frames=30,
        )

        sample = dataset[0]

        # Check sample structure
        assert "image" in sample
        assert "mask" in sample
        assert "metadata" in sample

        # Check shapes
        image = sample["image"]
        mask = sample["mask"]

        assert image.ndim == 4  # [T, C, H, W]
        assert mask.ndim == 2  # [H, W]
        assert image.shape[-2:] == mask.shape

        # Check normalization
        assert image.min() >= 0.0
        assert image.max() <= 1.0

    def test_datamodule_integration(self):
        """Test Lightning DataModule integration."""
        from tti_seg.data.data_module import TTISegDataModule

        datamodule = TTISegDataModule(
            dataset_name="pastis",
            data_dir="data/raw/pastis",
            batch_size=4,
            num_workers=0,
            compute_indices=["ndvi"],
            normalize="minmax",
        )

        # Setup
        datamodule.prepare_data()
        datamodule.setup(stage="fit")

        # Check datasets were created
        assert datamodule.train_dataset is not None
        assert datamodule.val_dataset is not None

        # Get a batch
        train_loader = datamodule.train_dataloader()
        batch = next(iter(train_loader))

        assert "image" in batch
        assert "mask" in batch
        assert batch["image"].shape[0] == 4  # Batch size


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

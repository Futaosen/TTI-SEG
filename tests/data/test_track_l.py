"""
Unit tests for Track-L synthetic hazard dataset generation and loading.

Run with: pytest tests/data/test_track_l.py -v
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import tempfile
import shutil

from tti_seg.data.generators.anomaly_detection import (
    compute_ndvi_baseline,
    compute_ndvi_zscores,
    detect_ndvi_anomalies,
    detect_ndvi_anomalies_vectorized,
    filter_anomalies_by_severity,
    compute_anomaly_statistics,
)
from tti_seg.data.preprocessing.slic import (
    slic_superpixels,
    aggregate_labels_by_superpixels,
    filter_small_superpixels,
)
from tti_seg.data.generators.track_l_generator import TrackLGenerator
from tti_seg.data.datasets.track_l import TrackLDataset


class TestAnomalyDetection:
    """Test NDVI anomaly detection utilities."""

    @pytest.fixture
    def mock_ndvi(self):
        """Create mock NDVI time series."""
        # Create baseline NDVI around 0.7
        ndvi = torch.ones(40, 128, 128) * 0.7
        # Add some noise
        ndvi += torch.randn(40, 128, 128) * 0.05

        # Create anomaly in region [50:80, 50:80] at timesteps 20-25
        ndvi[20:25, 50:80, 50:80] = 0.3  # Significant drop

        return ndvi

    def test_compute_baseline_mean(self, mock_ndvi):
        """Test baseline computation with mean method."""
        baseline, std = compute_ndvi_baseline(mock_ndvi, method="mean")

        assert baseline.shape == (128, 128)
        assert std.shape == (128, 128)
        assert baseline.min() >= -1.0
        assert baseline.max() <= 1.0

    def test_compute_baseline_median(self, mock_ndvi):
        """Test baseline computation with median method."""
        baseline, std = compute_ndvi_baseline(mock_ndvi, method="median")

        assert baseline.shape == (128, 128)
        assert std.shape == (128, 128)

    def test_compute_zscores(self, mock_ndvi):
        """Test z-score computation."""
        baseline, std = compute_ndvi_baseline(mock_ndvi)
        zscores = compute_ndvi_zscores(mock_ndvi, baseline, std)

        assert zscores.shape == mock_ndvi.shape
        # Z-scores should be mostly between -3 and 3 for normal data
        assert zscores.abs().median() < 3.0

    def test_detect_anomalies(self, mock_ndvi):
        """Test anomaly detection."""
        anomaly_mask, event_times = detect_ndvi_anomalies(
            mock_ndvi,
            z_threshold=-2.0,
            min_consecutive=2,
        )

        assert anomaly_mask.shape == (128, 128)
        assert event_times.shape == (128, 128)
        assert anomaly_mask.dtype == torch.bool
        assert event_times.dtype == torch.long

        # Should detect anomaly in the region we created
        assert anomaly_mask[50:80, 50:80].any()

    def test_detect_anomalies_vectorized(self, mock_ndvi):
        """Test vectorized anomaly detection."""
        anomaly_mask, event_times = detect_ndvi_anomalies_vectorized(
            mock_ndvi,
            z_threshold=-2.0,
            min_consecutive=2,
        )

        assert anomaly_mask.shape == (128, 128)
        assert event_times.shape == (128, 128)
        assert anomaly_mask[50:80, 50:80].any()

    def test_filter_by_severity(self, mock_ndvi):
        """Test filtering anomalies by severity."""
        # First detect anomalies
        anomaly_mask, event_times = detect_ndvi_anomalies(
            mock_ndvi,
            z_threshold=-2.0,
            min_consecutive=2,
        )

        # Filter by severity
        filtered_mask = filter_anomalies_by_severity(
            anomaly_mask,
            mock_ndvi,
            event_times,
            min_drop_magnitude=0.2,
        )

        assert filtered_mask.shape == anomaly_mask.shape
        # Filtered mask should have fewer or equal anomalies
        assert filtered_mask.sum() <= anomaly_mask.sum()

    def test_compute_statistics(self, mock_ndvi):
        """Test anomaly statistics computation."""
        anomaly_mask, event_times = detect_ndvi_anomalies(mock_ndvi)

        stats = compute_anomaly_statistics(anomaly_mask, event_times, mock_ndvi)

        assert "num_anomalous_pixels" in stats
        assert "fraction_anomalous" in stats
        assert "mean_event_time" in stats
        assert stats["num_anomalous_pixels"] >= 0
        assert 0 <= stats["fraction_anomalous"] <= 1


class TestSLICSuperpixels:
    """Test SLIC superpixel segmentation."""

    @pytest.fixture
    def mock_image(self):
        """Create mock RGB image."""
        return torch.rand(3, 128, 128)

    def test_slic_superpixels(self, mock_image):
        """Test SLIC superpixel generation."""
        superpixels = slic_superpixels(
            mock_image,
            n_segments=100,
            compactness=10.0,
        )

        assert superpixels.shape == (128, 128)
        assert superpixels.dtype == torch.long
        # Should have roughly 100 superpixels
        num_superpixels = len(torch.unique(superpixels))
        assert 50 <= num_superpixels <= 150  # Allow some variation

    def test_aggregate_labels_majority(self):
        """Test label aggregation with majority voting."""
        # Create simple superpixel map
        superpixels = torch.zeros(100, 100, dtype=torch.long)
        superpixels[50:, :] = 1  # Two superpixels

        # Create pixel labels (top-left quadrant is anomaly)
        pixel_labels = torch.zeros(100, 100)
        pixel_labels[:50, :50] = 1.0

        # Aggregate
        aggregated = aggregate_labels_by_superpixels(
            pixel_labels,
            superpixels,
            threshold=0.3,
            mode="majority",
        )

        assert aggregated.shape == pixel_labels.shape
        # Top half should be labeled (>30% of pixels in superpixel 0 are labeled)
        assert aggregated[:50, :].sum() > 0

    def test_aggregate_labels_any(self):
        """Test label aggregation with 'any' mode."""
        superpixels = torch.zeros(100, 100, dtype=torch.long)
        superpixels[50:, :] = 1

        pixel_labels = torch.zeros(100, 100)
        pixel_labels[25, 25] = 1.0  # Single pixel

        aggregated = aggregate_labels_by_superpixels(
            pixel_labels,
            superpixels,
            mode="any",
        )

        # Entire superpixel 0 should be labeled
        assert aggregated[:50, :].all()

    def test_filter_small_superpixels(self):
        """Test filtering small superpixels."""
        # Create superpixel map with small regions
        superpixels = torch.zeros(100, 100, dtype=torch.long)
        superpixels[:50, :] = 1
        superpixels[:5, :5] = 2  # Small superpixel

        filtered = filter_small_superpixels(superpixels, min_size=30)

        # Small superpixel should be merged
        num_superpixels = len(torch.unique(filtered))
        assert num_superpixels <= 2


class TestTrackLGenerator:
    """Test Track-L generator."""

    @pytest.fixture
    def mock_sentinel2(self):
        """Create mock Sentinel-2 image."""
        T, C, H, W = 40, 10, 128, 128
        image = torch.rand(T, C, H, W)

        # Add realistic NDVI pattern
        # Red band (B4, index 3)
        image[:, 3] = torch.rand(T, H, W) * 0.3  # Low red reflectance
        # NIR band (B8, index 7)
        image[:, 7] = torch.rand(T, H, W) * 0.5 + 0.5  # High NIR reflectance

        # Create anomaly in region
        image[20:25, 3, 50:80, 50:80] = 0.5  # Increase red
        image[20:25, 7, 50:80, 50:80] = 0.2  # Decrease NIR

        return image

    def test_generator_initialization(self):
        """Test generator initialization."""
        generator = TrackLGenerator(
            z_threshold=-2.0,
            n_superpixels=100,
        )

        assert generator.z_threshold == -2.0
        assert generator.n_superpixels == 100

    def test_generate_labels(self, mock_sentinel2):
        """Test hazard label generation."""
        generator = TrackLGenerator(
            z_threshold=-1.5,
            min_consecutive=2,
            n_superpixels=50,
        )

        result = generator.generate(mock_sentinel2)

        # Check output structure
        assert "hazard_mask" in result
        assert "event_timesteps" in result
        assert "statistics" in result

        # Check shapes
        assert result["hazard_mask"].shape == (128, 128)
        assert result["event_timesteps"].shape == (128, 128)

        # Check statistics
        stats = result["statistics"]
        assert "num_anomalous_pixels" in stats
        assert "fraction_anomalous" in stats

    def test_generate_with_intermediate(self, mock_sentinel2):
        """Test generation with intermediate results."""
        generator = TrackLGenerator(n_superpixels=50)

        result = generator.generate(
            mock_sentinel2,
            return_intermediate=True,
        )

        # Should have intermediate results
        assert "ndvi" in result
        assert "pixel_anomalies" in result
        assert "superpixels" in result

    def test_generate_batch(self, mock_sentinel2):
        """Test batch generation."""
        generator = TrackLGenerator(n_superpixels=50)

        images = [mock_sentinel2, mock_sentinel2.clone()]
        results = generator.generate_batch(images)

        assert len(results) == 2
        for result in results:
            assert "hazard_mask" in result
            assert "event_timesteps" in result


@pytest.mark.skipif(
    not Path("data/processed").exists(),
    reason="Processed data directory not available"
)
class TestTrackLDataset:
    """Test Track-L dataset (requires generated data)."""

    @pytest.fixture(scope="class")
    def temp_dataset_path(self):
        """Create temporary dataset for testing."""
        temp_dir = tempfile.mkdtemp()
        dataset_path = Path(temp_dir) / "test_track_l.zarr"

        # Generate small test dataset
        generator = TrackLGenerator(n_superpixels=50)

        # Create 10 samples
        images = []
        for _ in range(10):
            image = torch.rand(20, 10, 64, 64)  # Small for speed
            # Add realistic NDVI
            image[:, 3] = torch.rand(20, 64, 64) * 0.3
            image[:, 7] = torch.rand(20, 64, 64) * 0.5 + 0.5
            images.append(image)

        results = generator.generate_batch(images)
        generator.save_to_zarr(dataset_path, images, results)

        yield dataset_path

        # Cleanup
        shutil.rmtree(temp_dir)

    def test_dataset_loading(self, temp_dataset_path):
        """Test loading Track-L dataset."""
        dataset = TrackLDataset(
            root=str(temp_dataset_path),
            normalize="minmax",
        )

        assert len(dataset) == 10
        assert dataset.num_classes == 2
        assert dataset.class_names == ["Normal", "Hazard"]

    def test_dataset_sample(self, temp_dataset_path):
        """Test getting a sample."""
        dataset = TrackLDataset(root=str(temp_dataset_path))

        sample = dataset[0]

        # Check sample structure
        assert "image" in sample
        assert "mask" in sample
        assert "hazard_label" in sample
        assert "region_mask" in sample
        assert "metadata" in sample

        # Check shapes
        image = sample["image"]
        hazard_label = sample["hazard_label"]
        assert image.ndim == 4  # [T, C, H, W]
        assert hazard_label.ndim == 2  # [H, W]

    def test_dataset_with_indices(self, temp_dataset_path):
        """Test dataset with vegetation indices."""
        dataset = TrackLDataset(
            root=str(temp_dataset_path),
            compute_indices=["ndvi"],
        )

        sample = dataset[0]
        image = sample["image"]

        # Should have additional channel for NDVI
        assert image.shape[1] == 11  # 10 bands + 1 index

    def test_dataset_splits(self, temp_dataset_path):
        """Test train/val/test splits."""
        train_dataset = TrackLDataset(
            root=str(temp_dataset_path),
            split="train",
            split_ratios=(0.6, 0.2, 0.2),
        )

        val_dataset = TrackLDataset(
            root=str(temp_dataset_path),
            split="val",
            split_ratios=(0.6, 0.2, 0.2),
        )

        test_dataset = TrackLDataset(
            root=str(temp_dataset_path),
            split="test",
            split_ratios=(0.6, 0.2, 0.2),
        )

        # Check that splits are different sizes
        assert len(train_dataset) == 6  # 60%
        assert len(val_dataset) == 2   # 20%
        assert len(test_dataset) == 2  # 20%

    def test_dataset_statistics(self, temp_dataset_path):
        """Test dataset statistics computation."""
        dataset = TrackLDataset(root=str(temp_dataset_path))

        stats = dataset.compute_dataset_statistics()

        assert "mean_hazard_fraction" in stats
        assert "num_samples_with_hazards" in stats
        assert 0 <= stats["mean_hazard_fraction"] <= 1


class TestDataModuleIntegration:
    """Test Track-L integration with DataModule."""

    @pytest.fixture(scope="class")
    def temp_dataset_path(self):
        """Create temporary dataset for testing."""
        temp_dir = tempfile.mkdtemp()
        dataset_path = Path(temp_dir) / "test_track_l.zarr"

        # Generate small test dataset
        generator = TrackLGenerator(n_superpixels=50)

        images = []
        for _ in range(20):  # Need more for train/val/test split
            image = torch.rand(20, 10, 64, 64)
            image[:, 3] = torch.rand(20, 64, 64) * 0.3
            image[:, 7] = torch.rand(20, 64, 64) * 0.5 + 0.5
            images.append(image)

        results = generator.generate_batch(images)
        generator.save_to_zarr(dataset_path, images, results)

        yield dataset_path

        # Cleanup
        shutil.rmtree(temp_dir)

    def test_datamodule_with_track_l(self, temp_dataset_path):
        """Test DataModule with Track-L dataset."""
        from tti_seg.data.data_module import TTISegDataModule

        datamodule = TTISegDataModule(
            dataset_name="track_l",
            data_dir=str(temp_dataset_path),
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
        assert "hazard_label" in batch
        assert batch["image"].shape[0] == 4  # Batch size

    def test_datamodule_test_split(self, temp_dataset_path):
        """Test DataModule test split."""
        from tti_seg.data.data_module import TTISegDataModule

        datamodule = TTISegDataModule(
            dataset_name="track_l",
            data_dir=str(temp_dataset_path),
            batch_size=4,
            num_workers=0,
        )

        datamodule.prepare_data()
        datamodule.setup(stage="test")

        assert datamodule.test_dataset is not None

        test_loader = datamodule.test_dataloader()
        batch = next(iter(test_loader))

        assert "image" in batch
        assert "hazard_label" in batch


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

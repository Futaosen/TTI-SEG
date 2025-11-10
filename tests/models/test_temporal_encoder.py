"""
Unit tests for temporal encoder and related modules.

Run with: pytest tests/models/test_temporal_encoder.py -v
"""

import pytest
import torch
import torch.nn as nn

from tti_seg.models.backbones import PretrainedBackbone
from tti_seg.models.encoders import (
    TemporalTransformer,
    TemporalLSTM,
    TemporalAttention,
    TemporalPooling,
    TemporalEncoder,
)


class TestPretrainedBackbone:
    """Test pretrained backbone wrapper."""

    @pytest.fixture
    def input_image(self):
        """Create mock input image."""
        return torch.rand(2, 10, 224, 224)  # [B, C, H, W]

    def test_backbone_initialization(self):
        """Test backbone can be initialized without pretrained weights."""
        backbone = PretrainedBackbone(
            model_name="prithvi-eo",
            pretrained=False,  # Don't download for tests
            in_channels=10,
        )

        assert backbone.model_name == "prithvi-eo"
        assert backbone.in_channels == 10
        assert backbone.embed_dim == 768

    def test_backbone_forward_single_scale(self, input_image):
        """Test forward pass with single-scale output."""
        backbone = PretrainedBackbone(
            model_name="prithvi-eo",
            pretrained=False,
            in_channels=10,
            extract_intermediate_features=False,
        )

        output = backbone(input_image)

        # Check output shape
        assert isinstance(output, torch.Tensor)
        assert output.ndim == 4  # [B, D, H', W']
        assert output.shape[0] == 2  # Batch size
        assert output.shape[1] == 768  # Embed dim

    def test_backbone_forward_multiscale(self, input_image):
        """Test forward pass with multi-scale output."""
        backbone = PretrainedBackbone(
            model_name="prithvi-eo",
            pretrained=False,
            in_channels=10,
            extract_intermediate_features=True,
        )

        output = backbone(input_image)

        # Check output is dict
        assert isinstance(output, dict)
        assert len(output) == 4  # 4 scales

        # Check each scale
        for scale_name in ["feat_1", "feat_2", "feat_3", "feat_4"]:
            assert scale_name in output
            feat = output[scale_name]
            assert feat.ndim == 4
            assert feat.shape[0] == 2  # Batch size
            assert feat.shape[1] == 768  # Embed dim

    def test_channel_adaptation(self):
        """Test channel adaptation for different input channels."""
        # Test with 1 channel (NDVI only)
        backbone_1ch = PretrainedBackbone(
            model_name="prithvi-eo",
            pretrained=False,
            in_channels=1,
            extract_intermediate_features=False,
        )

        x_1ch = torch.rand(2, 1, 224, 224)
        output = backbone_1ch(x_1ch)
        assert output.shape[1] == 768

        # Test with 14 channels (Sentinel-2 + indices)
        backbone_14ch = PretrainedBackbone(
            model_name="prithvi-eo",
            pretrained=False,
            in_channels=14,
            extract_intermediate_features=False,
        )

        x_14ch = torch.rand(2, 14, 224, 224)
        output = backbone_14ch(x_14ch)
        assert output.shape[1] == 768

    def test_backbone_freezing(self):
        """Test backbone parameter freezing."""
        backbone = PretrainedBackbone(
            model_name="prithvi-eo",
            pretrained=False,
            in_channels=10,
            freeze_backbone=True,
        )

        # Check that backbone parameters are frozen
        for name, param in backbone.vit.named_parameters():
            assert not param.requires_grad, f"Parameter {name} should be frozen"

        # Channel adapter should still be trainable
        for param in backbone.channel_adapter.parameters():
            if not isinstance(backbone.channel_adapter, nn.Identity):
                assert param.requires_grad, "Channel adapter should be trainable"

    def test_partial_freezing(self):
        """Test partial backbone freezing."""
        backbone = PretrainedBackbone(
            model_name="prithvi-eo",
            pretrained=False,
            in_channels=10,
            freeze_backbone=False,
            num_trainable_blocks=4,
        )

        # Count trainable blocks
        trainable_blocks = 0
        for block in backbone.vit.blocks:
            if any(p.requires_grad for p in block.parameters()):
                trainable_blocks += 1

        assert trainable_blocks == 4, "Should have 4 trainable blocks"


class TestTemporalFusion:
    """Test temporal fusion modules."""

    @pytest.fixture
    def temporal_features(self):
        """Create mock temporal features."""
        return torch.rand(2, 30, 768, 14, 14)  # [B, T, D, H, W]

    def test_temporal_transformer(self, temporal_features):
        """Test temporal transformer fusion."""
        fusion = TemporalTransformer(
            embed_dim=768,
            num_heads=8,
            num_layers=4,
        )

        output = fusion(temporal_features)

        # Check output shape
        assert output.shape == (2, 768, 14, 14)  # [B, D, H, W]

    def test_temporal_lstm(self, temporal_features):
        """Test temporal LSTM fusion."""
        fusion = TemporalLSTM(
            embed_dim=768,
            hidden_dim=768,
            num_layers=2,
            bidirectional=True,
        )

        output = fusion(temporal_features)

        assert output.shape == (2, 768, 14, 14)

    def test_temporal_attention(self, temporal_features):
        """Test temporal attention fusion."""
        fusion = TemporalAttention(
            embed_dim=768,
            num_heads=8,
        )

        output = fusion(temporal_features)

        assert output.shape == (2, 768, 14, 14)

    def test_temporal_pooling_mean(self, temporal_features):
        """Test temporal pooling with mean."""
        fusion = TemporalPooling(mode="mean")

        output = fusion(temporal_features)

        assert output.shape == (2, 768, 14, 14)

        # Check that mean pooling produces same result as torch.mean
        expected = temporal_features.mean(dim=1)
        assert torch.allclose(output, expected, atol=1e-5)

    def test_temporal_pooling_max(self, temporal_features):
        """Test temporal pooling with max."""
        fusion = TemporalPooling(mode="max")

        output = fusion(temporal_features)

        assert output.shape == (2, 768, 14, 14)

    def test_temporal_fusion_with_mask(self, temporal_features):
        """Test temporal fusion with temporal mask."""
        # Create mask (True = masked out)
        mask = torch.zeros(2, 30, dtype=torch.bool)
        mask[:, 20:] = True  # Mask out last 10 timesteps

        fusion = TemporalTransformer(embed_dim=768, num_heads=8, num_layers=2)

        output = fusion(temporal_features, mask=mask)

        assert output.shape == (2, 768, 14, 14)


class TestTemporalEncoder:
    """Test complete temporal encoder."""

    @pytest.fixture
    def multitemporal_input(self):
        """Create mock multi-temporal input."""
        return torch.rand(2, 30, 10, 224, 224)  # [B, T, C, H, W]

    def test_encoder_initialization(self):
        """Test encoder initialization."""
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="transformer",
            pretrained=False,
        )

        assert encoder.backbone_name == "prithvi-eo"
        assert encoder.fusion_type == "transformer"
        assert encoder.embed_dim == 768

    def test_encoder_forward_multiscale(self, multitemporal_input):
        """Test encoder forward with multi-scale features."""
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="transformer",
            pretrained=False,
            extract_intermediate_features=True,
        )

        output = encoder(multitemporal_input)

        # Check output is dict with multiple scales
        assert isinstance(output, dict)
        assert len(output) == 4

        for scale_name in ["feat_1", "feat_2", "feat_3", "feat_4"]:
            assert scale_name in output
            feat = output[scale_name]
            assert feat.ndim == 4
            assert feat.shape[0] == 2  # Batch size
            assert feat.shape[1] == 768  # Embed dim

    def test_encoder_forward_single_scale(self, multitemporal_input):
        """Test encoder forward with single-scale features."""
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="pooling",
            pretrained=False,
            extract_intermediate_features=False,
            fusion_config={"mode": "mean"},
        )

        output = encoder(multitemporal_input)

        # Check output is single tensor
        assert isinstance(output, torch.Tensor)
        assert output.ndim == 4
        assert output.shape[0] == 2  # Batch size
        assert output.shape[1] == 768  # Embed dim

    def test_encoder_with_different_fusions(self, multitemporal_input):
        """Test encoder with different fusion types."""
        fusion_types = ["transformer", "lstm", "attention", "pooling"]

        for fusion_type in fusion_types:
            encoder = TemporalEncoder(
                backbone="prithvi-eo",
                in_channels=10,
                fusion_type=fusion_type,
                pretrained=False,
                extract_intermediate_features=False,
            )

            output = encoder(multitemporal_input)

            assert isinstance(output, torch.Tensor)
            assert output.shape[0] == 2
            assert output.shape[1] == 768

    def test_encoder_with_temporal_mask(self, multitemporal_input):
        """Test encoder with temporal mask."""
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="transformer",
            pretrained=False,
            extract_intermediate_features=False,
        )

        # Create mask
        mask = torch.zeros(2, 30, dtype=torch.bool)
        mask[:, 20:] = True  # Mask out last 10 frames

        output = encoder(multitemporal_input, temporal_mask=mask)

        assert output.shape[0] == 2
        assert output.shape[1] == 768

    def test_encoder_variable_timesteps(self):
        """Test encoder with different numbers of timesteps."""
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="transformer",
            pretrained=False,
            extract_intermediate_features=False,
        )

        # Test with 10 timesteps
        x_10 = torch.rand(2, 10, 10, 224, 224)
        output_10 = encoder(x_10)
        assert output_10.shape[0] == 2

        # Test with 50 timesteps
        x_50 = torch.rand(2, 50, 10, 224, 224)
        output_50 = encoder(x_50)
        assert output_50.shape[0] == 2

    def test_encoder_get_summary(self):
        """Test model summary."""
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="transformer",
            pretrained=False,
        )

        summary = encoder.get_model_summary()

        assert "backbone" in summary
        assert "fusion_type" in summary
        assert "total_params" in summary
        assert "trainable_params" in summary
        assert summary["backbone"] == "prithvi-eo"
        assert summary["fusion_type"] == "transformer"

    def test_encoder_freeze_unfreeze(self):
        """Test freezing and unfreezing backbone."""
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="transformer",
            pretrained=False,
            freeze_backbone=False,
        )

        # Initially unfrozen
        initial_trainable = encoder.get_num_params(trainable_only=True)
        assert initial_trainable > 0

        # Freeze backbone
        encoder.freeze_backbone()
        frozen_trainable = encoder.get_num_params(trainable_only=True)
        assert frozen_trainable < initial_trainable

        # Unfreeze backbone
        encoder.unfreeze_backbone()
        unfrozen_trainable = encoder.get_num_params(trainable_only=True)
        assert unfrozen_trainable == initial_trainable


class TestIntegration:
    """Integration tests with realistic scenarios."""

    def test_end_to_end_pastis(self):
        """Test with PASTIS-like input."""
        # PASTIS: 40 timesteps, 10 bands, 128x128
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="transformer",
            pretrained=False,
            extract_intermediate_features=True,
            img_size=128,
        )

        x = torch.rand(4, 40, 10, 128, 128)
        output = encoder(x)

        assert isinstance(output, dict)
        assert len(output) == 4

    def test_end_to_end_track_l(self):
        """Test with Track-L-like input (with NDVI)."""
        # Track-L: 30 timesteps, 1 channel (NDVI), 224x224
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=1,
            fusion_type="attention",
            pretrained=False,
            extract_intermediate_features=True,
            img_size=224,
        )

        x = torch.rand(8, 30, 1, 224, 224)
        output = encoder(x)

        assert isinstance(output, dict)

    def test_gradient_flow(self):
        """Test that gradients flow correctly."""
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="transformer",
            pretrained=False,
            freeze_backbone=False,
            extract_intermediate_features=False,
        )

        x = torch.rand(2, 10, 10, 224, 224, requires_grad=True)
        output = encoder(x)

        # Compute dummy loss
        loss = output.mean()
        loss.backward()

        # Check that gradients exist
        assert x.grad is not None
        assert any(p.grad is not None for p in encoder.parameters() if p.requires_grad)

    def test_memory_efficiency_with_checkpointing(self):
        """Test gradient checkpointing for memory efficiency."""
        encoder = TemporalEncoder(
            backbone="prithvi-eo",
            in_channels=10,
            fusion_type="transformer",
            pretrained=False,
            use_gradient_checkpointing=True,
        )

        x = torch.rand(2, 20, 10, 224, 224)
        output = encoder(x)

        assert isinstance(output, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

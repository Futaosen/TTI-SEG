"""
Integration tests for TTI-Seg full pipeline on synthetic data.

Covers: encoder → decoder → segmentation head, training/validation steps.
"""

import torch
import pytest

from tti_seg.training.tti_seg_module import TTISegModule


def make_module(fusion_type: str = "transformer", use_propagation: bool = False, use_hazard: bool = False) -> TTISegModule:
    encoder_config = dict(
        backbone="prithvi-eo",
        in_channels=10,
        fusion_type=fusion_type,
        pretrained=False,
        extract_intermediate_features=True,
        img_size=128,
    )

    decoder_config = dict(
        decoder_type="fpn",
        in_channels=[768, 768, 768, 768],
        out_channels=64,
        fpn_channels=256,
        num_upsampling_stages=4,
        upsampling_method="bilinear",
    )

    seg_head_config = dict(
        in_channels=64,
        num_classes=2,
    )

    kwargs = dict(
        learning_rate=1e-4,
        num_classes=2,
        ignore_index=-1,
    )

    if use_propagation:
        kwargs["spatial_propagation_config"] = dict(in_channels=64, hidden_channels=32, num_iterations=2)

    if use_hazard:
        kwargs["hazard_head_config"] = dict(in_features=64, output_type="binary")

    return TTISegModule(
        encoder_config=encoder_config,
        decoder_config=decoder_config,
        seg_head_config=seg_head_config,
        **kwargs,
    )


def make_batch(batch_size: int = 2, T: int = 10, C: int = 10, H: int = 128, W: int = 128):
    return {
        "image": torch.randn(batch_size, T, C, H, W),
        "mask": torch.randint(0, 2, (batch_size, H, W)),
        "temporal_mask": torch.zeros(batch_size, T, dtype=torch.bool),
    }


@pytest.mark.parametrize("fusion_type", ["transformer", "lstm", "attention", "pooling"])
def test_forward_pass(fusion_type: str):
    module = make_module(fusion_type=fusion_type)
    module.eval()
    batch = make_batch()
    with torch.no_grad():
        outputs = module(batch["image"], temporal_mask=batch["temporal_mask"])  # type: ignore[arg-type]
    assert "segmentation" in outputs
    assert outputs["segmentation"].shape[:2] == (batch["image"].shape[0], 2)


def test_training_step_and_backward():
    module = make_module(fusion_type="transformer")
    module.train()
    batch = make_batch()
    # Manual forward + loss to avoid Trainer dependency
    outputs = module(batch["image"], temporal_mask=batch["temporal_mask"])  # type: ignore[arg-type]
    targets = {"segmentation": batch["mask"]}
    loss_dict = module.criterion(outputs=outputs, targets=targets, mask=batch.get("region_mask"))
    loss = loss_dict["loss"]
    assert torch.is_tensor(loss) and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in module.parameters() if p.requires_grad)


def test_with_spatial_propagation_and_hazard():
    module = make_module(fusion_type="transformer", use_propagation=True, use_hazard=True)
    module.eval()
    batch = make_batch()
    with torch.no_grad():
        outputs = module(batch["image"], temporal_mask=batch["temporal_mask"])  # type: ignore[arg-type]
    assert "segmentation" in outputs
    assert "hazard" in outputs

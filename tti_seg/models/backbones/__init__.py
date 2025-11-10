"""Backbone models for TTI-Seg."""

from tti_seg.models.backbones.pretrained_backbone import PretrainedBackbone
from tti_seg.models.backbones.prithvi_adapter import (
    PrithviBackbone,
    create_prithvi_backbone,
)
from tti_seg.models.backbones.satmae_adapter import (
    SatMAEBackbone,
    create_satmae_backbone,
)
from tti_seg.models.backbones.dinov2_adapter import (
    DINOv2Backbone,
    create_dinov2_backbone,
)
from tti_seg.models.backbones.pretrained_utils import (
    download_pretrained_weights,
    load_pretrained_backbone,
    freeze_backbone,
    freeze_backbone_except_last_n_blocks,
)

__all__ = [
    "PretrainedBackbone",
    "PrithviBackbone",
    "create_prithvi_backbone",
    "SatMAEBackbone",
    "create_satmae_backbone",
    "DINOv2Backbone",
    "create_dinov2_backbone",
    "download_pretrained_weights",
    "load_pretrained_backbone",
    "freeze_backbone",
    "freeze_backbone_except_last_n_blocks",
]

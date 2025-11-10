"""Loss functions for TTI-Seg."""

from tti_seg.models.losses.segmentation_loss import (
    SegmentationLoss,
    DiceLoss,
    FocalLoss,
)
from tti_seg.models.losses.multi_task_loss import MultiTaskLoss

__all__ = [
    "SegmentationLoss",
    "DiceLoss",
    "FocalLoss",
    "MultiTaskLoss",
]

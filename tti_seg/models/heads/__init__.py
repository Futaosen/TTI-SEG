"""Prediction heads for TTI-Seg."""

from tti_seg.models.heads.segmentation_head import SegmentationHead
from tti_seg.models.heads.hazard_head import (
    HazardPredictionHead,
    BinaryHazardHead,
    RegressionHazardHead,
)

__all__ = [
    "SegmentationHead",
    "HazardPredictionHead",
    "BinaryHazardHead",
    "RegressionHazardHead",
]

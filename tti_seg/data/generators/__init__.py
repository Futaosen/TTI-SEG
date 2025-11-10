"""Synthetic data generators for TTI-Seg."""

from tti_seg.data.generators.track_l_generator import (
    TrackLGenerator,
    generate_track_l_from_torchgeo,
)
from tti_seg.data.generators.anomaly_detection import (
    compute_ndvi_baseline,
    compute_ndvi_zscores,
    detect_ndvi_anomalies,
    detect_ndvi_anomalies_vectorized,
    filter_anomalies_by_severity,
    compute_anomaly_statistics,
)

__all__ = [
    "TrackLGenerator",
    "generate_track_l_from_torchgeo",
    "compute_ndvi_baseline",
    "compute_ndvi_zscores",
    "detect_ndvi_anomalies",
    "detect_ndvi_anomalies_vectorized",
    "filter_anomalies_by_severity",
    "compute_anomaly_statistics",
]

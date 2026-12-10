"""Shift-invariant slurry and curing sensor normalization subsystem."""

from .contracts import (
    GaugeSentinelRule,
    NormFeatureVector,
    NormalizedRackBatch,
    SlurryNormAudit,
    SlurryScaleProfile,
)
from .service import SlurryNormalizer

__all__ = [
    "GaugeSentinelRule",
    "NormFeatureVector",
    "NormalizedRackBatch",
    "SlurryNormAudit",
    "SlurryNormalizer",
    "SlurryScaleProfile",
]

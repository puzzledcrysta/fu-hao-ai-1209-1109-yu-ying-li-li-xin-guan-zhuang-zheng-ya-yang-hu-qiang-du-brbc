"""Deterministic multi-rack shard reducer guaranteeing five-mode numerical parity."""

from .contracts import (
    FIXED_GRAD_RADIX,
    FIXED_WEIGHT_RADIX,
    CanonicalKeyDigest,
    MergedKettleStats,
    ReductionParityReport,
    ShardAccumulator,
)
from .service import DeterministicKettleReducer

__all__ = [
    "CanonicalKeyDigest",
    "DeterministicKettleReducer",
    "FIXED_GRAD_RADIX",
    "FIXED_WEIGHT_RADIX",
    "MergedKettleStats",
    "ReductionParityReport",
    "ShardAccumulator",
]

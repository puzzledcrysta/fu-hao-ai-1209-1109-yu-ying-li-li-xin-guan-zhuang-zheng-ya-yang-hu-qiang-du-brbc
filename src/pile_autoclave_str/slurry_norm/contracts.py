"""Contracts for shift-invariant slurry scaling and sensor sentinel isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GaugeSentinelRule:
    """Rules identifying faulty pressure/temperature/rpm sensor sentinel readings."""

    sentinel_values: tuple[float, ...] = (-999.0, -99.0, 9999.0, 99999.0)
    sentinel_tol: float = 1e-6
    water_binder_bounds: tuple[float, float] = (0.15, 0.70)
    silica_flour_bounds: tuple[float, float] = (0.0, 60.0)
    steam_pressure_bounds: tuple[float, float] = (0.0, 3.0)
    soak_temp_bounds: tuple[float, float] = (15.0, 260.0)
    soak_hours_bounds: tuple[float, float] = (0.25, 36.0)
    min_rpm: float = 0.0


@dataclass(frozen=True)
class SlurryScaleProfile:
    """Shift-invariant feature centers, scales, and zero-variance guard flags."""

    curve_version: int
    feature_names: tuple[str, ...]
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    variances: tuple[float, ...]
    zero_variance_dims: tuple[bool, ...]
    valid_sample_count: int
    variance_floor: float = 1e-9

    def to_dict(self) -> dict[str, Any]:
        return {
            "curve_version": self.curve_version,
            "feature_names": list(self.feature_names),
            "centers": list(self.centers),
            "scales": list(self.scales),
            "variances": list(self.variances),
            "zero_variance_dims": list(self.zero_variance_dims),
            "valid_sample_count": self.valid_sample_count,
            "variance_floor": self.variance_floor,
        }


@dataclass(frozen=True)
class NormFeatureVector:
    """Normalized curing feature vector for a single autoclave rack slot."""

    autoclave_id: str
    rack_slot: str
    cure_ts: int
    features: tuple[float, ...]
    target_mpa: float
    pile_mass_kg: float
    steam_pressure_mpa: float
    soak_temp_c: float
    is_active: bool
    mask_weight: float
    sentinel_fields: tuple[str, ...]

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.autoclave_id, self.rack_slot, self.cure_ts)

    @property
    def has_sentinel(self) -> bool:
        return len(self.sentinel_fields) > 0


@dataclass(frozen=True)
class SlurryNormAudit:
    """Audit telemetry emitted while normalizing one micro-batch."""

    curve_version: int
    active_count: int
    empty_count: int
    sentinel_record_count: int
    sentinel_field_hits: int
    zero_variance_guarded_dims: int


@dataclass(frozen=True)
class NormalizedRackBatch:
    """Micro-batch of normalized pile vectors bound to a pinned curve version."""

    batch_index: int
    shard_id: str
    curve_version: int
    revision_token: str
    vectors: tuple[NormFeatureVector, ...]
    audit: SlurryNormAudit

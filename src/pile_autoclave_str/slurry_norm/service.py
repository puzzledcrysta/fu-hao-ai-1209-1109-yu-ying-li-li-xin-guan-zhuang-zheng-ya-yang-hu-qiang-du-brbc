"""Shift-invariant slurry normalization, gauge sentinel isolation, and zero-variance guard."""

from __future__ import annotations

import math
from typing import Sequence

from ..rack_intake.contracts import FEATURE_NAMES, PileRackSample, RackMicroBatch
from ..yard_ckpt.contracts import AutoclaveCurveVersion
from ..yard_ckpt.service import YardCheckpointStore
from .contracts import (
    GaugeSentinelRule,
    NormFeatureVector,
    NormalizedRackBatch,
    SlurryNormAudit,
    SlurryScaleProfile,
)


class SlurryNormalizer:
    """Normalizes autoclave curing features using pinned curves with shift-invariant math."""

    def __init__(
        self,
        checkpoint_store: YardCheckpointStore | None = None,
        sentinel_rule: GaugeSentinelRule | None = None,
        variance_floor: float = 1e-9,
        clip_z: float = 8.0,
    ) -> None:
        self._store = checkpoint_store
        self._rule = sentinel_rule or GaugeSentinelRule()
        self._variance_floor = float(variance_floor)
        self._clip_z = float(clip_z)

    def resolve_pinned_curve(self, curve: AutoclaveCurveVersion | None = None) -> AutoclaveCurveVersion:
        """Return explicit pinned curve or fetch the active curve from yard_ckpt."""
        if curve is not None:
            return curve
        if self._store is None:
            raise ValueError("Either an explicit curve or a YardCheckpointStore is required")
        return self._store.get_active_curve()

    def is_sentinel_value(self, feature_name: str, value: float) -> bool:
        """Detect faulty gauge sentinel readings while allowing large positive encoder offsets."""
        if not math.isfinite(value):
            return True
        if any(abs(value - s) <= self._rule.sentinel_tol for s in self._rule.sentinel_values):
            return True
        bounds_map = {
            "water_binder_ratio": self._rule.water_binder_bounds,
            "silica_flour_pct": self._rule.silica_flour_bounds,
            "steam_pressure_mpa": self._rule.steam_pressure_bounds,
            "soak_temp_c": self._rule.soak_temp_bounds,
            "soak_hours": self._rule.soak_hours_bounds,
        }
        if feature_name in bounds_map:
            low, high = bounds_map[feature_name]
            return value < low or value > high
        if feature_name == "centrifuge_rpm":
            return value < self._rule.min_rpm
        return False

    def shift_invariant_mean_var(self, values: Sequence[float]) -> tuple[float, float]:
        """Compute shift-invariant mean and population variance anchored at the first item."""
        count = len(values)
        if count == 0:
            return 0.0, 0.0
        anchor = float(values[0])
        shifted = [float(v) - anchor for v in values]
        mean_delta = math.fsum(shifted) / count
        variance = max(0.0, math.fsum((d - mean_delta) ** 2 for d in shifted) / count)
        return anchor + mean_delta, variance

    def fit_scale_profile(self, samples: Sequence[PileRackSample], curve_version: int = 0) -> SlurryScaleProfile:
        """Fit order-invariant, empty-excluded, sentinel-isolated shift-invariant scale stats."""
        active = sorted((rec for rec in samples if not rec.effective_empty), key=lambda r: r.canonical_key)
        centers, scales, variances, zero_flags = [], [], [], []
        std_floor = math.sqrt(self._variance_floor)

        for dim_idx, feat_name in enumerate(FEATURE_NAMES):
            clean = [
                rec.raw_feature_tuple()[dim_idx]
                for rec in active
                if not self.is_sentinel_value(feat_name, rec.raw_feature_tuple()[dim_idx])
            ]
            if not clean:
                centers.append(0.0)
                scales.append(1.0)
                variances.append(0.0)
                zero_flags.append(True)
                continue
            mean_val, var_val = self.shift_invariant_mean_var(clean)
            std_val = math.sqrt(var_val)
            is_const = var_val <= self._variance_floor or std_val <= std_floor
            centers.append(mean_val)
            scales.append(1.0 if is_const else std_val)
            variances.append(var_val)
            zero_flags.append(is_const)

        return SlurryScaleProfile(
            curve_version, FEATURE_NAMES, tuple(centers), tuple(scales),
            tuple(variances), tuple(zero_flags), len(active), self._variance_floor,
        )

    def normalize_sample(
        self,
        sample: PileRackSample,
        centers: Sequence[float],
        scales: Sequence[float],
        zero_variance_dims: Sequence[bool] | None = None,
    ) -> NormFeatureVector:
        """Project a single rack record using fixed centers/scales with zero-variance guard."""
        dim_count = len(FEATURE_NAMES)
        if len(centers) != dim_count or len(scales) != dim_count:
            raise ValueError(f"Expected {dim_count} feature centers and scales")
        if sample.effective_empty:
            return NormFeatureVector(
                sample.autoclave_id, sample.rack_slot, sample.cure_ts,
                (0.0,) * dim_count, 0.0, 0.0, 0.0, 0.0, False, 0.0, (),
            )

        raw_vals = sample.raw_feature_tuple()
        norm_coords: list[float] = []
        sentinel_hits: list[str] = []
        std_floor = math.sqrt(self._variance_floor)

        for idx, feat_name in enumerate(FEATURE_NAMES):
            raw_v = raw_vals[idx]
            is_zero = bool(zero_variance_dims[idx]) if zero_variance_dims else False
            scale_v = float(scales[idx])
            if self.is_sentinel_value(feat_name, raw_v):
                sentinel_hits.append(feat_name)
                norm_coords.append(0.0)
                continue
            if is_zero or not math.isfinite(scale_v) or abs(scale_v) <= std_floor:
                norm_coords.append(0.0)
                continue
            z_val = (raw_v - float(centers[idx])) / scale_v
            z_val = max(-self._clip_z, min(self._clip_z, z_val))
            norm_coords.append(z_val)

        return NormFeatureVector(
            sample.autoclave_id, sample.rack_slot, sample.cure_ts,
            tuple(norm_coords), float(sample.early_strength_mpa), float(sample.pile_mass_kg),
            float(sample.steam_pressure_mpa), float(sample.soak_temp_c),
            True, 1.0, tuple(sentinel_hits),
        )

    def normalize_batch(
        self,
        batch: RackMicroBatch,
        curve: AutoclaveCurveVersion | None = None,
        scale_profile: SlurryScaleProfile | None = None,
    ) -> NormalizedRackBatch:
        """Normalize an entire micro-batch using a pinned curve or fitted scale profile."""
        pinned = self.resolve_pinned_curve(curve) if scale_profile is None else curve
        std_floor = math.sqrt(self._variance_floor)
        if scale_profile is not None:
            centers, scales = scale_profile.centers, scale_profile.scales
            zero_flags = scale_profile.zero_variance_dims
            ver = scale_profile.curve_version
            rev_token = pinned.revision_token if pinned is not None else "profile-local"
        else:
            assert pinned is not None
            centers, scales = pinned.feature_centers, pinned.feature_scales
            zero_flags = tuple(abs(s) <= std_floor for s in scales)
            ver, rev_token = pinned.version, pinned.revision_token

        vectors: list[NormFeatureVector] = []
        active_count = empty_count = sentinel_records = sentinel_field_hits = 0
        for sample in batch.samples:
            vec = self.normalize_sample(sample, centers, scales, zero_flags)
            vectors.append(vec)
            if vec.is_active:
                active_count += 1
                if vec.has_sentinel:
                    sentinel_records += 1
                    sentinel_field_hits += len(vec.sentinel_fields)
            else:
                empty_count += 1

        audit = SlurryNormAudit(
            ver, active_count, empty_count, sentinel_records,
            sentinel_field_hits, sum(1 for flag in zero_flags if flag),
        )
        return NormalizedRackBatch(batch.batch_index, batch.shard_id, ver, rev_token, tuple(vectors), audit)

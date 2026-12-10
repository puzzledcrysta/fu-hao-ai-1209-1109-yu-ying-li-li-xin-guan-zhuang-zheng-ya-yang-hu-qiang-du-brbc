"""Steam condensation-pocket detection, robust MAD down-weighting, and safety gating."""

from __future__ import annotations

import math
from typing import Sequence

from ..cure_weights.contracts import WeightUpdateProposal
from ..slurry_norm.contracts import NormFeatureVector
from ..yard_ckpt.contracts import AutoclaveCurveVersion
from .contracts import (
    DownweightResult,
    KettleGateVerdict,
    RackAnomalyFlag,
    SafetyGatePolicy,
)


def _exact_median(sorted_values: Sequence[float]) -> float:
    n = len(sorted_values)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_values[mid])
    return 0.5 * (float(sorted_values[mid - 1]) + float(sorted_values[mid]))


class SteamQualityJudge:
    """Detects autoclave condensation pockets and under-cured outliers deterministically."""

    def __init__(self, policy: SafetyGatePolicy | None = None) -> None:
        self._policy = policy or SafetyGatePolicy()

    @property
    def policy(self) -> SafetyGatePolicy:
        return self._policy

    def saturated_steam_temp_c(self, gauge_pressure_mpa: float) -> float:
        """Approximate saturated water-steam temperature (C) from autoclave gauge pressure (MPa)."""
        abs_pressure = max(0.101325, float(gauge_pressure_mpa) + 0.101325)
        return 179.88 + 41.2 * math.log(abs_pressure)

    def compute_saturation_deficit(self, vector: NormFeatureVector) -> float:
        """Return positive degrees C below steam saturation temperature (0.0 if healthy)."""
        if not vector.is_active:
            return 0.0
        if "steam_pressure_mpa" in vector.sentinel_fields or "soak_temp_c" in vector.sentinel_fields:
            return 0.0
        expected_sat = self.saturated_steam_temp_c(vector.steam_pressure_mpa)
        deficit = expected_sat - vector.soak_temp_c
        return deficit if deficit > 0.0 else 0.0

    def _predict_single(self, vector: NormFeatureVector, curve: AutoclaveCurveVersion) -> float:
        return float(curve.bias_mpa) + math.fsum(
            w * x for w, x in zip(curve.weights, vector.features)
        )

    def screen_racks(
        self,
        vectors: Sequence[NormFeatureVector],
        curve: AutoclaveCurveVersion,
    ) -> DownweightResult:
        """Screen active pile racks in canonical order for condensation, sentinels, and outliers."""
        active = [vec for vec in vectors if vec.is_active and vec.mask_weight > 0.0]
        if not active:
            return DownweightResult(
                sample_weights={},
                flags=(),
                active_inspected=0,
                downweighted_count=0,
                quarantined_count=0,
                median_residual_mpa=0.0,
                mad_residual_mpa=0.0,
            )

        active.sort(key=lambda vec: vec.canonical_key)
        residuals_by_key: dict[tuple[str, str, int], float] = {}
        raw_residuals: list[float] = []
        for vec in active:
            pred = self._predict_single(vec, curve)
            res = vec.target_mpa - pred
            residuals_by_key[vec.canonical_key] = res
            raw_residuals.append(res)

        sorted_res = sorted(raw_residuals)
        median_res = _exact_median(sorted_res)
        abs_devs = sorted(abs(r - median_res) for r in sorted_res)
        mad_scaled = max(self._policy.min_mad_floor_mpa, 1.4826 * _exact_median(abs_devs))

        sample_weights: dict[tuple[str, str, int], float] = {}
        flags: list[RackAnomalyFlag] = []
        downweighted_count = 0
        quarantined_count = 0

        for vec in active:
            key = vec.canonical_key
            res = residuals_by_key[key]
            deficit_c = self.compute_saturation_deficit(vec)
            robust_z = abs(res - median_res) / mad_scaled

            weight = 1.0
            reason_parts: list[str] = []
            severity = 0.0
            quarantined = False

            if vec.has_sentinel:
                if len(vec.sentinel_fields) >= 2:
                    weight = 0.0
                    quarantined = True
                    reason_parts.append("MULTI_GAUGE_SENTINEL")
                    severity = max(severity, 1.0)
                else:
                    weight = min(weight, self._policy.sentinel_downweight)
                    reason_parts.append("GAUGE_SENTINEL")
                    severity = max(severity, 0.55)

            if deficit_c >= self._policy.condensation_quarantine_drop_c:
                weight = 0.0
                quarantined = True
                reason_parts.append("CONDENSATION_POCKET_SEVERE")
                severity = max(severity, min(1.0, deficit_c / 30.0))
            elif deficit_c >= self._policy.condensation_warn_drop_c:
                cond_factor = max(
                    0.2,
                    1.0 - (deficit_c - self._policy.condensation_warn_drop_c) / 15.0,
                )
                weight = min(weight, cond_factor)
                reason_parts.append("CONDENSATION_POCKET_MILD")
                severity = max(severity, min(0.85, deficit_c / 30.0))

            if res <= -self._policy.undercure_residual_mpa:
                weight = 0.0
                quarantined = True
                reason_parts.append("UNDERCURED_CORE_DROP")
                severity = max(severity, min(1.0, abs(res) / 25.0))
            elif robust_z >= self._policy.mad_quarantine_z:
                weight = 0.0
                quarantined = True
                reason_parts.append("RESIDUAL_MAD_QUARANTINE")
                severity = max(severity, min(1.0, robust_z / 7.0))
            elif robust_z >= self._policy.mad_downweight_z:
                huber_w = self._policy.mad_downweight_z / robust_z
                weight = min(weight, max(0.15, huber_w))
                reason_parts.append("RESIDUAL_MAD_DOWNWEIGHT")
                severity = max(severity, min(0.8, robust_z / 7.0))

            sample_weights[key] = round(weight, 6)
            if quarantined:
                quarantined_count += 1
            elif weight < 1.0:
                downweighted_count += 1

            if reason_parts:
                flags.append(
                    RackAnomalyFlag(
                        autoclave_id=vec.autoclave_id,
                        rack_slot=vec.rack_slot,
                        cure_ts=vec.cure_ts,
                        reason_code="+".join(reason_parts),
                        severity=round(severity, 4),
                        residual_mpa=round(res, 6),
                        saturation_deficit_c=round(deficit_c, 4),
                        applied_weight=round(weight, 6),
                        quarantined=quarantined,
                    )
                )

        return DownweightResult(
            sample_weights=sample_weights,
            flags=tuple(flags),
            active_inspected=len(active),
            downweighted_count=downweighted_count,
            quarantined_count=quarantined_count,
            median_residual_mpa=median_res,
            mad_residual_mpa=mad_scaled,
        )

    def evaluate_kettle_gate(
        self,
        screening: DownweightResult,
        proposal: WeightUpdateProposal,
        mean_pred_mpa: float,
    ) -> KettleGateVerdict:
        """Apply structural demolding safety checks before allowing model curve commit."""
        reasons: list[str] = []
        inspected = screening.active_inspected
        q_ratio = (screening.quarantined_count / inspected) if inspected > 0 else 1.0

        if proposal.valid_pile_count < self._policy.min_valid_piles:
            reasons.append(
                f"insufficient_valid_piles:{proposal.valid_pile_count}<{self._policy.min_valid_piles}"
            )
        if q_ratio > self._policy.max_quarantine_ratio:
            reasons.append(
                f"quarantine_ratio_exceeded:{q_ratio:.3f}>{self._policy.max_quarantine_ratio:.3f}"
            )
        if proposal.valid_pile_count > 0 and mean_pred_mpa < self._policy.min_demold_strength_mpa:
            reasons.append(
                f"demold_strength_below_floor:{mean_pred_mpa:.2f}<{self._policy.min_demold_strength_mpa:.2f}"
            )
        if proposal.weight_delta_l2 > self._policy.max_weight_jump:
            reasons.append(
                f"weight_jump_exceeded:{proposal.weight_delta_l2:.3f}>{self._policy.max_weight_jump:.3f}"
            )
        if proposal.rmse_mpa > self._policy.max_allowed_rmse_mpa:
            reasons.append(
                f"rmse_exceeded:{proposal.rmse_mpa:.3f}>{self._policy.max_allowed_rmse_mpa:.3f}"
            )

        approved = len(reasons) == 0
        return KettleGateVerdict(
            action="APPROVE" if approved else "HOLD",
            approved=approved,
            reasons=tuple(reasons),
            quarantine_ratio=round(q_ratio, 6),
            mean_pred_mpa=round(mean_pred_mpa, 6),
            weight_delta_l2=round(proposal.weight_delta_l2, 6),
            rmse_mpa=round(proposal.rmse_mpa, 6),
        )

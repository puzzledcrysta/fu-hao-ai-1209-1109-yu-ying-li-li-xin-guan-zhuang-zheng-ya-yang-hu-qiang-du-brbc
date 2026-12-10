"""Contracts for autoclave steam anomaly detection and structural demolding gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SafetyGatePolicy:
    """Thresholds for condensation detection, MAD down-weighting, and kettle gating."""

    condensation_warn_drop_c: float = 12.0
    condensation_quarantine_drop_c: float = 22.0
    undercure_residual_mpa: float = 16.0
    mad_downweight_z: float = 3.2
    mad_quarantine_z: float = 5.5
    min_mad_floor_mpa: float = 1.5
    sentinel_downweight: float = 0.35
    max_quarantine_ratio: float = 0.35
    min_valid_piles: int = 3
    min_demold_strength_mpa: float = 42.0
    max_weight_jump: float = 8.0
    max_allowed_rmse_mpa: float = 24.0


@dataclass(frozen=True)
class RackAnomalyFlag:
    """Diagnostic record for a down-weighted or quarantined autoclave rack slot."""

    autoclave_id: str
    rack_slot: str
    cure_ts: int
    reason_code: str
    severity: float
    residual_mpa: float
    saturation_deficit_c: float
    applied_weight: float
    quarantined: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "autoclave_id": self.autoclave_id,
            "rack_slot": self.rack_slot,
            "cure_ts": self.cure_ts,
            "reason_code": self.reason_code,
            "severity": self.severity,
            "residual_mpa": self.residual_mpa,
            "saturation_deficit_c": self.saturation_deficit_c,
            "applied_weight": self.applied_weight,
            "quarantined": self.quarantined,
        }


@dataclass(frozen=True)
class DownweightResult:
    """Deterministic per-rack weight assignment and anomaly flags for a kettle."""

    sample_weights: dict[tuple[str, str, int], float]
    flags: tuple[RackAnomalyFlag, ...]
    active_inspected: int
    downweighted_count: int
    quarantined_count: int
    median_residual_mpa: float
    mad_residual_mpa: float


@dataclass(frozen=True)
class KettleGateVerdict:
    """Final structural safety decision before committing a curve update."""

    action: str
    approved: bool
    reasons: tuple[str, ...]
    quarantine_ratio: float
    mean_pred_mpa: float
    weight_delta_l2: float
    rmse_mpa: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "approved": self.approved,
            "reasons": list(self.reasons),
            "quarantine_ratio": self.quarantine_ratio,
            "mean_pred_mpa": self.mean_pred_mpa,
            "weight_delta_l2": self.weight_delta_l2,
            "rmse_mpa": self.rmse_mpa,
        }

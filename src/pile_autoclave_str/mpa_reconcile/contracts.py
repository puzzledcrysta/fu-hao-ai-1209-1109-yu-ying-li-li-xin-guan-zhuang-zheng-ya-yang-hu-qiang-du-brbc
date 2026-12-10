"""Contracts for MPa reconciliation summaries, cross-rack drift telemetry, and audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..yard_ckpt.contracts import ResubmitAdjudication


@dataclass(frozen=True)
class RackDriftMetric:
    """Cross-rack compressive strength residual telemetry for one autoclave unit."""

    autoclave_id: str
    valid_piles: int
    flagged_piles: int
    mean_pred_mpa: float
    mean_obs_mpa: float
    mean_drift_mpa: float
    max_abs_residual_mpa: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParityAuditRecord:
    """Pre-commit verification comparing micro-batch and sharded autoclave reductions."""

    parity_exact: bool
    max_grad_diff: float
    bias_grad_diff: float
    rmse_diff: float
    digest_match: bool
    canonical_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KettleReconcileReport:
    """End-to-end outcome for a submitted autoclave kettle micro-batch payload."""

    commit_key: str
    kettle_id: str
    status: str
    was_replay: bool
    curve_version: int
    revision_token: str
    valid_pile_count: int
    empty_rack_count: int
    excluded_future_count: int
    quarantined_count: int
    downweighted_count: int
    pre_commit_rmse_mpa: float
    post_commit_rmse_mpa: float
    mean_pred_mpa: float
    mean_obs_mpa: float
    cross_rack_drift_spread_mpa: float
    gate_action: str
    gate_reasons: tuple[str, ...]
    parity: ParityAuditRecord
    rack_drifts: tuple[RackDriftMetric, ...]
    flags: tuple[dict[str, Any], ...]
    adjudication: ResubmitAdjudication | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["gate_reasons"] = list(self.gate_reasons)
        data["rack_drifts"] = [d.to_dict() for d in self.rack_drifts]
        data["flags"] = list(self.flags)
        return data


@dataclass(frozen=True)
class ReconcileOverview:
    """Aggregated reconciliation dashboard payload across recent kettle commits."""

    active_version: int
    active_revision_token: str
    total_curves: int
    quarantined_curves: int
    recent_snapshot_count: int
    avg_rmse_mpa: float
    max_parity_diff: float
    recent_snapshots: tuple[dict[str, Any], ...]
    recent_flags: tuple[dict[str, Any], ...]
    recent_adjudications: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["recent_snapshots"] = list(self.recent_snapshots)
        data["recent_flags"] = list(self.recent_flags)
        data["recent_adjudications"] = list(self.recent_adjudications)
        return data

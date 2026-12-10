"""End-to-end kettle reconciliation, parity verification, drift telemetry, and commits."""

from __future__ import annotations

import math
import time
from typing import Iterable, Mapping, Sequence

from ..cure_weights.contracts import DecayScheduleConfig
from ..cure_weights.service import CureWeightOptimizer
from ..kettle_merge.service import DeterministicKettleReducer
from ..rack_intake.contracts import IntakeFilterPolicy, PileRackSample
from ..rack_intake.service import RackIntakePipeline
from ..slurry_norm.contracts import NormFeatureVector
from ..slurry_norm.service import SlurryNormalizer
from ..steam_judge.contracts import RackAnomalyFlag, SafetyGatePolicy
from ..steam_judge.service import SteamQualityJudge
from ..yard_ckpt.contracts import FlaggedRackRecord, StrengthSnapshot
from ..yard_ckpt.service import YardCheckpointStore
from .contracts import (
    KettleReconcileReport,
    ParityAuditRecord,
    RackDriftMetric,
    ReconcileOverview,
)


class MpaReconciliationService:
    """Coordinates intake, normalization, parity-verified reduction, gating, and commits."""

    def __init__(
        self,
        checkpoint_store: YardCheckpointStore,
        intake_pipeline: RackIntakePipeline | None = None,
        normalizer: SlurryNormalizer | None = None,
        reducer: DeterministicKettleReducer | None = None,
        optimizer: CureWeightOptimizer | None = None,
        judge: SteamQualityJudge | None = None,
    ) -> None:
        self._store = checkpoint_store
        self._intake = intake_pipeline or RackIntakePipeline()
        self._normalizer = normalizer or SlurryNormalizer(checkpoint_store=checkpoint_store)
        self._reducer = reducer or DeterministicKettleReducer()
        self._optimizer = optimizer or CureWeightOptimizer(DecayScheduleConfig())
        self._judge = judge or SteamQualityJudge(SafetyGatePolicy())

    @property
    def store(self) -> YardCheckpointStore:
        return self._store

    def compute_rack_drifts(
        self,
        vectors: Sequence[NormFeatureVector],
        weights: Sequence[float],
        bias_mpa: float,
        flags: Sequence[RackAnomalyFlag],
    ) -> tuple[tuple[RackDriftMetric, ...], float]:
        """Compute per-autoclave compressive strength drift and cross-kettle drift spread."""
        flagged_keys = {(f.autoclave_id, f.rack_slot, f.cure_ts) for f in flags}
        grouped: dict[str, list[NormFeatureVector]] = {}
        for vec in vectors:
            if vec.is_active and vec.mask_weight > 0.0:
                grouped.setdefault(vec.autoclave_id, []).append(vec)

        metrics: list[RackDriftMetric] = []
        for ac_id in sorted(grouped):
            items = sorted(grouped[ac_id], key=lambda v: v.canonical_key)
            preds = [self._reducer.predict_vector(v, weights, bias_mpa) for v in items]
            obs = [v.target_mpa for v in items]
            drifts = [o - p for o, p in zip(obs, preds)]
            flagged_cnt = sum(1 for v in items if v.canonical_key in flagged_keys)
            n = len(items)
            metrics.append(
                RackDriftMetric(
                    autoclave_id=ac_id,
                    valid_piles=n,
                    flagged_piles=flagged_cnt,
                    mean_pred_mpa=round(math.fsum(preds) / n, 6),
                    mean_obs_mpa=round(math.fsum(obs) / n, 6),
                    mean_drift_mpa=round(math.fsum(drifts) / n, 6),
                    max_abs_residual_mpa=round(max(abs(d) for d in drifts), 6),
                )
            )
        spread = (
            round(max(m.mean_drift_mpa for m in metrics) - min(m.mean_drift_mpa for m in metrics), 6)
            if len(metrics) >= 2
            else 0.0
        )
        return tuple(metrics), spread

    def process_kettle_submission(
        self, *, commit_key: str, kettle_id: str,
        records: Iterable[Mapping[str, object] | PileRackSample],
        cutoff_ts: int | None = None, micro_batch_size: int = 8,
        pad_tail_with_empty: bool = False,
        expected_version: int | None = None, expected_revision_token: str | None = None,
    ) -> KettleReconcileReport:
        """Execute full pre/post-commit reconciliation and persist or hold kettle update."""
        policy = IntakeFilterPolicy(
            cutoff_ts=cutoff_ts, micro_batch_size=micro_batch_size, pad_tail_with_empty=pad_tail_with_empty,
        )
        batches, receipt = self._intake.ingest_and_slice(records, policy=policy)
        pinned = self._store.get_active_curve()

        norm_batches = [self._normalizer.normalize_batch(b, curve=pinned) for b in batches]
        all_vectors = [vec for nb in norm_batches for vec in nb.vectors]
        screening = self._judge.screen_racks(all_vectors, pinned)

        merged_micro = self._reducer.reduce_batches(
            norm_batches, pinned.weights, pinned.bias_mpa, sample_weights=screening.sample_weights
        )
        merged_sharded = self._reducer.reduce_sharded_by_autoclave(
            norm_batches, pinned.weights, pinned.bias_mpa, sample_weights=screening.sample_weights
        )
        parity_rep = self._reducer.compare_parity(merged_micro, merged_sharded)
        parity_audit = ParityAuditRecord(
            parity_rep.is_exact, parity_rep.max_grad_diff, parity_rep.bias_grad_diff,
            parity_rep.rmse_diff, parity_rep.digest_match, parity_rep.left_digest,
        )

        proposal = self._optimizer.propose_update(pinned, merged_micro)
        verdict = self._judge.evaluate_kettle_gate(screening, proposal, mean_pred_mpa=merged_micro.mean_pred_mpa)
        gate_reasons = list(verdict.reasons)
        approved = verdict.approved
        if not parity_audit.parity_exact:
            approved = False
            gate_reasons.append(f"parity_mismatch:{parity_audit.max_grad_diff:.3e}")

        post_w = proposal.new_weights if approved else pinned.weights
        post_b = proposal.new_bias_mpa if approved else pinned.bias_mpa
        active_kept = [v for v in all_vectors if v.is_active and screening.sample_weights.get(v.canonical_key, 1.0) > 0.0]
        post_eval = self._optimizer.evaluate_vectors(active_kept, post_w, post_b)
        rack_drifts, drift_spread = self.compute_rack_drifts(all_vectors, post_w, post_b, screening.flags)

        now_ts = int(time.time())
        db_flags = [
            FlaggedRackRecord(
                commit_key, f.autoclave_id, f.rack_slot, f.cure_ts, f.reason_code,
                f.severity, f.residual_mpa, f.applied_weight, f.quarantined, now_ts,
            )
            for f in screening.flags
        ]
        summary_payload: dict[str, object] = {
            "kettle_id": kettle_id,
            "valid_pile_count": merged_micro.valid_count,
            "empty_rack_count": merged_micro.empty_count,
            "excluded_future_count": receipt.excluded_future,
            "quarantined_count": screening.quarantined_count,
            "pre_commit_rmse_mpa": round(merged_micro.rmse_mpa, 6),
            "post_commit_rmse_mpa": round(post_eval.rmse_mpa, 6),
            "gate_action": "APPROVE" if approved else "HOLD",
            "parity": parity_audit.to_dict(),
        }

        if approved:
            snap = StrengthSnapshot(
                commit_key, pinned.version + 1, kettle_id, merged_micro.valid_count, merged_micro.empty_count,
                screening.quarantined_count, merged_micro.mean_pred_mpa, merged_micro.mean_obs_mpa,
                post_eval.rmse_mpa, merged_micro.max_abs_residual_mpa, parity_audit.max_grad_diff,
                receipt.batch_digest, now_ts,
            )
            entry = self._store.commit_kettle_update(
                commit_key=commit_key, kettle_id=kettle_id, batch_digest=receipt.batch_digest,
                expected_version=pinned.version if expected_version is None else expected_version,
                expected_revision_token=pinned.revision_token if expected_revision_token is None else expected_revision_token,
                new_weights=proposal.new_weights, new_bias_mpa=proposal.new_bias_mpa,
                new_step_index=proposal.next_step_index, snapshot=snap,
                flagged_racks=db_flags, payload=summary_payload,
            )
        else:
            entry = self._store.record_held_kettle(
                commit_key=commit_key, kettle_id=kettle_id, batch_digest=receipt.batch_digest,
                expected_version=pinned.version if expected_version is None else expected_version,
                expected_revision_token=pinned.revision_token if expected_revision_token is None else expected_revision_token,
                flagged_racks=db_flags, payload=summary_payload,
            )
        if entry.was_resubmit:
            final_status = "resubmitted"
        elif entry.was_replay:
            final_status = "idempotent_replay"
        else:
            final_status = "committed" if approved else "held"

        return KettleReconcileReport(
            commit_key, kettle_id, final_status, entry.was_replay, entry.curve_version, entry.revision_token,
            merged_micro.valid_count, merged_micro.empty_count, receipt.excluded_future,
            screening.quarantined_count, screening.downweighted_count,
            round(merged_micro.rmse_mpa, 6), round(post_eval.rmse_mpa, 6),
            round(merged_micro.mean_pred_mpa, 6), round(merged_micro.mean_obs_mpa, 6),
            drift_spread, "APPROVE" if approved else "HOLD", tuple(gate_reasons),
            parity_audit, rack_drifts, tuple(f.to_dict() for f in screening.flags),
            adjudication=entry.adjudication,
        )

    def build_reconcile_overview(self, limit: int = 20) -> ReconcileOverview:
        """Summarize recent persisted MPa reconciliation snapshots and flagged racks.

        Only effective alerts are surfaced: flags recorded under curve versions
        that a rollback has since quarantined are excluded (they remain in the
        raw flagged_racks audit trail), and recent old-number resubmission
        adjudications are attached as evidence.
        """
        active = self._store.get_active_curve()
        stats = self._store.get_stats()
        snaps = self._store.list_recent_snapshots(limit=limit)
        flags = self._store.list_effective_flagged_racks(limit=limit)
        adjudications = self._store.list_adjudications(limit=limit)
        avg_rmse = round(math.fsum(s.rmse_mpa for s in snaps) / len(snaps), 6) if snaps else 0.0
        max_parity = max((s.parity_max_diff for s in snaps), default=0.0)
        return ReconcileOverview(
            active.version, active.revision_token, stats.total_curves, stats.quarantined_curves,
            len(snaps), avg_rmse, max_parity,
            tuple(s.to_dict() for s in snaps), tuple(f.to_dict() for f in flags),
            tuple(a.to_dict() for a in adjudications),
        )

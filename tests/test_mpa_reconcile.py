"""Unit tests for the mpa_reconcile orchestration and telemetry subsystem."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from pile_autoclave_str.mpa_reconcile import MpaReconciliationService
from pile_autoclave_str.pile_fuzz import PileVerificationHarness
from pile_autoclave_str.yard_ckpt import (
    IdempotencyConflictError,
    OptimisticLockConflict,
    YardCheckpointStore,
)


class TestMpaReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self.store = YardCheckpointStore(":memory:")
        self.service = MpaReconciliationService(self.store)
        self.harness = PileVerificationHarness(seed=3301)

    def tearDown(self) -> None:
        self.store.close()

    def test_end_to_end_kettle_commit_updates_curve_and_snapshots(self) -> None:
        cutoff_ts = 1760004000
        samples = self.harness.generate_synthetic_kettle(
            pile_count=28, empty_count=3, future_count=2, condensation_count=1, sentinel_count=1,
            cutoff_ts=cutoff_ts,
        )
        report = self.service.process_kettle_submission(
            commit_key="REC-01",
            kettle_id="AC-01",
            records=samples,
            cutoff_ts=cutoff_ts,
            micro_batch_size=6,
            pad_tail_with_empty=True,
        )
        self.assertEqual(report.status, "committed")
        self.assertEqual(report.gate_action, "APPROVE")
        self.assertEqual(report.curve_version, 2)
        self.assertTrue(report.parity.parity_exact)
        self.assertEqual(report.parity.max_grad_diff, 0.0)
        self.assertEqual(self.store.get_active_curve().version, 2)

    def test_reconcile_microbatch_vs_sharded_parity_zero_diff(self) -> None:
        samples = self.harness.generate_synthetic_kettle(
            pile_count=32, empty_count=4, future_count=0, condensation_count=1, sentinel_count=0,
        )
        report = self.service.process_kettle_submission(
            commit_key="REC-PARITY",
            kettle_id="AC-ALL",
            records=samples,
            micro_batch_size=5,
        )
        self.assertTrue(report.parity.parity_exact)
        self.assertEqual(report.parity.max_grad_diff, 0.0)
        self.assertEqual(report.parity.rmse_diff, 0.0)
        self.assertTrue(report.parity.digest_match)

    def test_anomalous_condensation_kettle_held_and_flags_recorded(self) -> None:
        samples = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=2, future_count=0, condensation_count=11, sentinel_count=1,
        )
        report = self.service.process_kettle_submission(
            commit_key="REC-HOLD",
            kettle_id="AC-02",
            records=samples,
        )
        self.assertEqual(report.status, "held")
        self.assertEqual(report.gate_action, "HOLD")
        self.assertEqual(report.curve_version, 1)
        self.assertGreaterEqual(report.quarantined_count, 11)
        self.assertGreaterEqual(len(self.store.list_flagged_racks("REC-HOLD")), 11)

    def test_future_samples_excluded_and_counted_in_report(self) -> None:
        cutoff_ts = 1760004000
        samples = self.harness.generate_synthetic_kettle(
            pile_count=16, empty_count=2, future_count=5, condensation_count=0, sentinel_count=0,
            cutoff_ts=cutoff_ts,
        )
        report = self.service.process_kettle_submission(
            commit_key="REC-FUT",
            kettle_id="AC-01",
            records=samples,
            cutoff_ts=cutoff_ts,
        )
        self.assertEqual(report.excluded_future_count, 5)
        self.assertEqual(report.valid_pile_count, 16)

    def test_cross_rack_drift_spread_computed_across_autoclaves(self) -> None:
        samples = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=0, future_count=0, condensation_count=0, sentinel_count=0,
        )
        report = self.service.process_kettle_submission(
            commit_key="REC-DRIFT",
            kettle_id="AC-YARD",
            records=samples,
        )
        self.assertEqual(len(report.rack_drifts), 4)
        self.assertGreaterEqual(report.cross_rack_drift_spread_mpa, 0.0)
        self.assertEqual(sum(d.valid_piles for d in report.rack_drifts), 24)

    def test_reconcile_overview_aggregates_recent_snapshots_and_flags(self) -> None:
        for idx in range(2):
            samples = self.harness.generate_synthetic_kettle(
                pile_count=20, empty_count=2, future_count=0, condensation_count=1, sentinel_count=0,
                seed=4000 + idx,
            )
            self.service.process_kettle_submission(
                commit_key=f"REC-OV-{idx}",
                kettle_id=f"AC-0{idx + 1}",
                records=samples,
            )
        overview = self.service.build_reconcile_overview(limit=10)
        self.assertEqual(overview.active_version, 3)
        self.assertEqual(overview.recent_snapshot_count, 2)
        self.assertEqual(overview.max_parity_diff, 0.0)
        self.assertGreaterEqual(len(overview.recent_flags), 2)

    def test_retry_after_rollback_resubmits_instead_of_returning_quarantined(self) -> None:
        cutoff_ts = 1760004000
        samples = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=2, future_count=0, condensation_count=0, sentinel_count=0,
            cutoff_ts=cutoff_ts, seed=6101,
        )
        first = self.service.process_kettle_submission(
            commit_key="REC-RB", kettle_id="AC-01", records=samples, cutoff_ts=cutoff_ts,
        )
        self.assertEqual(first.status, "committed")
        quarantined_version = first.curve_version
        self.store.rollback_to_version(target_version=1, reason="condensation_drift")

        retry = self.service.process_kettle_submission(
            commit_key="REC-RB", kettle_id="AC-01", records=samples, cutoff_ts=cutoff_ts,
        )
        self.assertEqual(retry.status, "resubmitted")
        self.assertNotEqual(retry.curve_version, quarantined_version)
        self.assertEqual(retry.curve_version, self.store.get_active_curve().version)
        self.assertEqual(retry.gate_action, "APPROVE")
        self.assertIsNotNone(retry.adjudication)
        assert retry.adjudication is not None
        self.assertEqual(retry.adjudication.decision, "resubmit_committed")
        self.assertEqual(retry.adjudication.prior_curve_version, quarantined_version)
        self.assertEqual(retry.adjudication.new_curve_version, retry.curve_version)
        # The quarantined version must never be served again for this commit_key.
        third = self.service.process_kettle_submission(
            commit_key="REC-RB", kettle_id="AC-01", records=samples, cutoff_ts=cutoff_ts,
        )
        self.assertEqual(third.status, "idempotent_replay")
        self.assertEqual(third.curve_version, retry.curve_version)
        evidence = self.store.list_adjudications("REC-RB")
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].reason, "prior_curve_version_quarantined")

    def test_overview_excludes_quarantined_version_flags_after_rollback(self) -> None:
        cutoff_ts = 1760004000
        flagged = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=2, future_count=0, condensation_count=3, sentinel_count=1,
            cutoff_ts=cutoff_ts, seed=6102,
        )
        self.service.process_kettle_submission(
            commit_key="REC-QFLAG", kettle_id="AC-02", records=flagged, cutoff_ts=cutoff_ts,
        )
        before = self.service.build_reconcile_overview(limit=50)
        self.assertTrue(any(f["commit_key"] == "REC-QFLAG" for f in before.recent_flags))

        self.store.rollback_to_version(target_version=1, reason="bad_curve")
        after = self.service.build_reconcile_overview(limit=50)
        self.assertFalse(any(f["commit_key"] == "REC-QFLAG" for f in after.recent_flags))
        # Raw forensic audit trail remains intact underneath the valid view.
        self.assertGreaterEqual(len(self.store.list_flagged_racks("REC-QFLAG")), 3)

    def test_stale_revision_submission_leaves_no_held_record(self) -> None:
        cutoff_ts = 1760004000
        v1 = self.store.get_active_curve()
        clean = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=2, future_count=0, condensation_count=0, sentinel_count=0,
            cutoff_ts=cutoff_ts, seed=6103,
        )
        self.service.process_kettle_submission(
            commit_key="REC-ADV", kettle_id="AC-01", records=clean, cutoff_ts=cutoff_ts,
        )
        anomalous = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=2, future_count=0, condensation_count=12, sentinel_count=2,
            cutoff_ts=cutoff_ts, seed=6104,
        )
        with self.assertRaises(OptimisticLockConflict):
            self.service.process_kettle_submission(
                commit_key="REC-EXPIRED", kettle_id="AC-03", records=anomalous, cutoff_ts=cutoff_ts,
                expected_version=v1.version, expected_revision_token=v1.revision_token,
            )
        # Expired submissions must not leave held records or flag residue.
        self.assertIsNone(self.store.get_commit_entry("REC-EXPIRED"))
        self.assertEqual(self.store.list_flagged_racks("REC-EXPIRED"), [])

    def test_modified_retransmission_reports_conflict(self) -> None:
        cutoff_ts = 1760004000
        clean = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=2, future_count=0, condensation_count=0, sentinel_count=0,
            cutoff_ts=cutoff_ts, seed=6105,
        )
        self.service.process_kettle_submission(
            commit_key="REC-MOD", kettle_id="AC-01", records=clean, cutoff_ts=cutoff_ts,
        )
        tampered = list(clean)
        tampered[0] = replace(clean[0], early_strength_mpa=clean[0].early_strength_mpa + 5.0)
        with self.assertRaises(IdempotencyConflictError):
            self.service.process_kettle_submission(
                commit_key="REC-MOD", kettle_id="AC-01", records=tampered, cutoff_ts=cutoff_ts,
            )
        evidence = self.store.list_adjudications("REC-MOD")
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].decision, "conflict_modified_payload")

        anomalous = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=2, future_count=0, condensation_count=12, sentinel_count=2,
            cutoff_ts=cutoff_ts, seed=6106,
        )
        held = self.service.process_kettle_submission(
            commit_key="REC-HMOD", kettle_id="AC-02", records=anomalous, cutoff_ts=cutoff_ts,
        )
        self.assertEqual(held.status, "held")
        tampered_held = list(anomalous)
        tampered_held[0] = replace(anomalous[0], soak_hours=anomalous[0].soak_hours + 1.0)
        with self.assertRaises(IdempotencyConflictError):
            self.service.process_kettle_submission(
                commit_key="REC-HMOD", kettle_id="AC-02", records=tampered_held, cutoff_ts=cutoff_ts,
            )

    def test_shuffled_batched_resubmit_matches_clean_full_kettle(self) -> None:
        cutoff_ts = 1760004000
        records = self.harness.generate_synthetic_kettle(
            pile_count=28, empty_count=2, future_count=0, condensation_count=0, sentinel_count=0,
            cutoff_ts=cutoff_ts, seed=6107,
        )
        # Reference: clean full-kettle commit in a single batch on a fresh store.
        ref_store = YardCheckpointStore(":memory:")
        try:
            ref_service = MpaReconciliationService(ref_store)
            clean_report = ref_service.process_kettle_submission(
                commit_key="REC-CLEAN", kettle_id="AC-01", records=records,
                cutoff_ts=cutoff_ts, micro_batch_size=len(records),
            )
            clean_curve = ref_store.get_active_curve()
        finally:
            ref_store.close()

        # Commit, roll back, then resubmit the same order shuffled in micro-batches.
        self.service.process_kettle_submission(
            commit_key="REC-RESUB", kettle_id="AC-01", records=records, cutoff_ts=cutoff_ts,
        )
        self.store.rollback_to_version(target_version=1, reason="drift")
        shuffled = list(records)
        random.Random(4242).shuffle(shuffled)
        resub = self.service.process_kettle_submission(
            commit_key="REC-RESUB", kettle_id="AC-01", records=shuffled,
            cutoff_ts=cutoff_ts, micro_batch_size=5,
        )
        self.assertEqual(resub.status, "resubmitted")
        resub_curve = self.store.get_active_curve()
        # Early-strength outcome is bit-identical to the clean full kettle.
        self.assertEqual(resub_curve.weights, clean_curve.weights)
        self.assertEqual(resub_curve.bias_mpa, clean_curve.bias_mpa)
        self.assertEqual(resub.mean_pred_mpa, clean_report.mean_pred_mpa)
        self.assertEqual(resub.mean_obs_mpa, clean_report.mean_obs_mpa)
        self.assertEqual(resub.post_commit_rmse_mpa, clean_report.post_commit_rmse_mpa)

    def test_overview_lists_resubmit_adjudication_evidence(self) -> None:
        cutoff_ts = 1760004000
        samples = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=2, future_count=0, condensation_count=0, sentinel_count=0,
            cutoff_ts=cutoff_ts, seed=6108,
        )
        self.service.process_kettle_submission(
            commit_key="REC-EV", kettle_id="AC-01", records=samples, cutoff_ts=cutoff_ts,
        )
        self.store.rollback_to_version(target_version=1, reason="drift")
        self.service.process_kettle_submission(
            commit_key="REC-EV", kettle_id="AC-01", records=samples, cutoff_ts=cutoff_ts,
        )
        overview = self.service.build_reconcile_overview(limit=10)
        self.assertEqual(len(overview.recent_adjudications), 1)
        entry = overview.recent_adjudications[0]
        self.assertEqual(entry["commit_key"], "REC-EV")
        self.assertEqual(entry["decision"], "resubmit_committed")
        self.assertEqual(entry["prior_curve_version"], 2)
        self.assertEqual(entry["new_curve_version"], 3)


if __name__ == "__main__":
    unittest.main()

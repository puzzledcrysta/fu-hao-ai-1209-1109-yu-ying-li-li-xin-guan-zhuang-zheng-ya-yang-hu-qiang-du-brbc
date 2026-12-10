"""Unit tests for the mpa_reconcile orchestration and telemetry subsystem."""

from __future__ import annotations

import unittest

from pile_autoclave_str.mpa_reconcile import MpaReconciliationService
from pile_autoclave_str.pile_fuzz import PileVerificationHarness
from pile_autoclave_str.yard_ckpt import YardCheckpointStore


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


if __name__ == "__main__":
    unittest.main()

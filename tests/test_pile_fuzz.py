"""Unit tests for the pile_fuzz parity, fault-replay, and memory bench subsystem."""

from __future__ import annotations

import math
import unittest

from pile_autoclave_str.pile_fuzz import PileVerificationHarness
from pile_autoclave_str.slurry_norm import SlurryNormalizer


class TestPileFuzz(unittest.TestCase):
    def setUp(self) -> None:
        self.harness = PileVerificationHarness(seed=1109)

    def test_streaming_memory_bench_stays_bounded(self) -> None:
        result = self.harness.run_memory_bench(items=400, batches=20)
        self.assertTrue(result.bounded_ok)
        self.assertEqual(result.valid_processed, 400)
        self.assertEqual(result.batches, 20)
        self.assertGreater(result.throughput_piles_per_sec, 0.0)
        self.assertLess(result.peak_memory_kb, 4096.0)

    def test_five_mode_parity_fuzzer_exact_across_seeds(self) -> None:
        for seed in (1109, 2209, 3309):
            res = self.harness.run_five_mode_parity(pile_count=32, seed=seed)
            self.assertTrue(res.all_exact)
            self.assertEqual(len(res.modes_checked), 5)
            self.assertEqual(res.max_grad_diff, 0.0)
            self.assertEqual(res.max_weight_diff, 0.0)
            self.assertEqual(res.max_bias_diff, 0.0)
            self.assertEqual(res.max_rmse_diff, 0.0)

    def test_fault_replay_verifies_lock_idempotency_and_rollback(self) -> None:
        res = self.harness.run_fault_replay()
        self.assertTrue(res.all_passed)
        self.assertTrue(res.optimistic_lock_rejected_stale)
        self.assertTrue(res.idempotent_replay_verified)
        self.assertTrue(res.anomalous_kettle_held)
        self.assertGreaterEqual(len(res.rollback_quarantined_versions), 1)
        self.assertGreater(res.post_rollback_clean_commit_version, res.rollback_quarantined_versions[-1])

    def test_rollback_stress_resubmit_matches_clean_and_stays_within_budget(self) -> None:
        res = self.harness.run_rollback_stress(cycles=16, pile_count=20, budget_ratio=1.5)
        self.assertEqual(res.resubmitted_count, res.cycles)
        # Shuffled micro-batch resubmission is bit-identical to the clean full kettle.
        self.assertTrue(res.parity_exact)
        self.assertEqual(res.max_weight_diff, 0.0)
        self.assertEqual(res.max_bias_diff, 0.0)
        # Rollback stress overhead: time and peak memory grow by at most 50%.
        self.assertTrue(res.within_budget)
        self.assertLessEqual(res.time_ratio, 1.5)
        self.assertLessEqual(res.memory_ratio, 1.5)
        self.assertGreater(res.clean_commit_median_ms, 0.0)
        self.assertGreater(res.resubmit_peak_kb, 0.0)

    def test_large_rpm_offset_synthetic_kettle_normalizes_cleanly(self) -> None:
        normalizer = SlurryNormalizer()
        unshifted = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=2, future_count=0, condensation_count=0, sentinel_count=0,
            rpm_offset=0.0, seed=77,
        )
        shifted = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=2, future_count=0, condensation_count=0, sentinel_count=0,
            rpm_offset=10_000_000.0, seed=77,
        )
        p1 = normalizer.fit_scale_profile(unshifted)
        p2 = normalizer.fit_scale_profile(shifted)
        self.assertAlmostEqual(p1.variances[2], p2.variances[2], places=6)
        self.assertTrue(all(math.isfinite(s) for s in p2.scales))

    def test_full_verification_bundle_all_checks_pass(self) -> None:
        bundle = self.harness.run_full_verification(items=180, batches=12)
        self.assertTrue(bundle.parity.all_exact)
        self.assertTrue(bundle.fault_replay.all_passed)
        self.assertTrue(bundle.memory_bench.bounded_ok)
        as_dict = bundle.to_dict()
        self.assertIn("parity", as_dict)
        self.assertIn("fault_replay", as_dict)
        self.assertIn("memory_bench", as_dict)

    def test_synthetic_generator_injects_controlled_anomalies_and_empty_racks(self) -> None:
        cutoff_ts = 1760004000
        records = self.harness.generate_synthetic_kettle(
            pile_count=16, empty_count=4, future_count=3, condensation_count=2, sentinel_count=1,
            cutoff_ts=cutoff_ts,
        )
        self.assertEqual(len(records), 23)
        self.assertEqual(sum(1 for r in records if r.is_empty_rack), 4)
        self.assertEqual(sum(1 for r in records if r.cure_ts > cutoff_ts), 3)
        self.assertEqual(sum(1 for r in records if r.steam_pressure_mpa == -999.0), 1)


if __name__ == "__main__":
    unittest.main()

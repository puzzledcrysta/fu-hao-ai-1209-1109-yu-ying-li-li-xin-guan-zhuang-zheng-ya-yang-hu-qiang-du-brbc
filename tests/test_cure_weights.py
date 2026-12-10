"""Unit tests for the cure_weights subsystem."""

from __future__ import annotations

import random
import unittest

from pile_autoclave_str.cure_weights import CureWeightOptimizer, DecayScheduleConfig
from pile_autoclave_str.kettle_merge import DeterministicKettleReducer, MergedKettleStats
from pile_autoclave_str.rack_intake import IntakeFilterPolicy, PileRackSample, RackIntakePipeline
from pile_autoclave_str.slurry_norm import SlurryNormalizer
from pile_autoclave_str.yard_ckpt import YardCheckpointStore


def _samples_for_grad(n: int = 18) -> list[PileRackSample]:
    rng = random.Random(2026)
    out: list[PileRackSample] = []
    for i in range(n):
        out.append(
            PileRackSample(
                autoclave_id=f"AC-0{(i % 2) + 1}",
                rack_slot=f"R01-C{i + 1:02d}",
                water_binder_ratio=round(rng.uniform(0.25, 0.34), 4),
                silica_flour_pct=round(rng.uniform(19.0, 30.0), 3),
                centrifuge_rpm=round(rng.uniform(600.0, 810.0), 2),
                steam_pressure_mpa=round(rng.uniform(0.95, 1.20), 4),
                soak_temp_c=round(rng.uniform(180.0, 188.0), 3),
                soak_hours=round(rng.uniform(6.8, 9.4), 3),
                early_strength_mpa=round(rng.uniform(60.0, 92.0), 3),
                pile_mass_kg=2950.0,
                is_empty_rack=False,
                cure_ts=1760001000 + i * 20,
            )
        )
    return out


class TestCureWeights(unittest.TestCase):
    def setUp(self) -> None:
        self.store = YardCheckpointStore(":memory:")
        self.curve = self.store.get_active_curve()
        self.intake = RackIntakePipeline()
        self.normalizer = SlurryNormalizer(checkpoint_store=self.store)
        self.reducer = DeterministicKettleReducer()

    def tearDown(self) -> None:
        self.store.close()

    def test_microbatch_vs_full_kettle_gradient_and_clipping_parity(self) -> None:
        samples = _samples_for_grad(18)
        optimizer = CureWeightOptimizer(DecayScheduleConfig(max_grad_norm=3.0, l2_lambda=0.02))

        micro_b, _ = self.intake.ingest_and_slice(
            samples, policy=IntakeFilterPolicy(micro_batch_size=4, pad_tail_with_empty=True)
        )
        full_b, _ = self.intake.ingest_and_slice(samples, policy=IntakeFilterPolicy(micro_batch_size=18))

        m_micro = self.reducer.reduce_batches(
            [self.normalizer.normalize_batch(b, curve=self.curve) for b in micro_b],
            self.curve.weights,
            self.curve.bias_mpa,
        )
        m_full = self.reducer.reduce_batches(
            [self.normalizer.normalize_batch(b, curve=self.curve) for b in full_b],
            self.curve.weights,
            self.curve.bias_mpa,
        )

        prop_micro = optimizer.propose_update(self.curve, m_micro)
        prop_full = optimizer.propose_update(self.curve, m_full)

        self.assertEqual(prop_micro.new_weights, prop_full.new_weights)
        self.assertEqual(prop_micro.new_bias_mpa, prop_full.new_bias_mpa)
        self.assertEqual(prop_micro.gradient_step.was_clipped, prop_full.gradient_step.was_clipped)
        self.assertTrue(prop_full.gradient_step.was_clipped)

    def test_global_norm_clipping_caps_large_residual_step(self) -> None:
        optimizer = CureWeightOptimizer(DecayScheduleConfig(max_grad_norm=5.0))
        cw, cb, pre, post, clipped = optimizer.clip_global_gradient((12.0, -9.0, 0.0, 0.0, 0.0, 0.0), 8.0)
        self.assertTrue(clipped)
        self.assertGreater(pre, 5.0)
        self.assertAlmostEqual(post, 5.0, places=9)
        self.assertEqual(len(cw), 6)
        self.assertLess(abs(cb), 8.0)

    def test_step_size_decay_schedules_monotonic_by_step_index(self) -> None:
        for kind in ("inverse_sqrt", "exponential", "cosine"):
            opt = CureWeightOptimizer(DecayScheduleConfig(schedule_kind=kind, decay_rate=0.2, min_lr=0.01))
            lrs = [opt.compute_learning_rate(0.1, step) for step in (0, 5, 20, 60)]
            self.assertGreaterEqual(lrs[0], lrs[1])
            self.assertGreaterEqual(lrs[1], lrs[2])
            self.assertGreaterEqual(lrs[2], lrs[3])
            self.assertGreaterEqual(lrs[-1], 0.01)

    def test_ridge_l2_regularization_pulls_weights_toward_zero(self) -> None:
        opt = CureWeightOptimizer(DecayScheduleConfig(l2_lambda=0.5, max_grad_norm=100.0))
        zero_grad_stats = MergedKettleStats(
            valid_count=10,
            empty_count=0,
            quarantined_count=0,
            effective_weight_sum=10.0,
            mean_grad_w=(0.0,) * 6,
            mean_grad_b=0.0,
            mean_pred_mpa=72.0,
            mean_obs_mpa=72.0,
            rmse_mpa=0.0,
            max_abs_residual_mpa=0.0,
            mean_features=(0.0,) * 6,
            canonical_digest="abc",
        )
        prop = opt.propose_update(self.curve, zero_grad_stats)
        for old_w, new_w in zip(self.curve.weights, prop.new_weights):
            self.assertLess(abs(new_w), abs(old_w))

    def test_zero_valid_piles_produces_noop_proposal(self) -> None:
        opt = CureWeightOptimizer()
        empty_stats = MergedKettleStats(
            valid_count=0,
            empty_count=4,
            quarantined_count=0,
            effective_weight_sum=0.0,
            mean_grad_w=(0.0,) * 6,
            mean_grad_b=0.0,
            mean_pred_mpa=0.0,
            mean_obs_mpa=0.0,
            rmse_mpa=0.0,
            max_abs_residual_mpa=0.0,
            mean_features=(0.0,) * 6,
            canonical_digest="zero",
        )
        prop = opt.propose_update(self.curve, empty_stats)
        self.assertEqual(prop.new_weights, self.curve.weights)
        self.assertEqual(prop.next_step_index, self.curve.step_index)
        self.assertEqual(prop.weight_delta_l2, 0.0)

    def test_evaluate_vectors_order_invariant_metrics(self) -> None:
        samples = _samples_for_grad(10)
        batches, _ = self.intake.ingest_and_slice(samples)
        vecs = list(self.normalizer.normalize_batch(batches[0], curve=self.curve).vectors)
        opt = CureWeightOptimizer()
        m1 = opt.evaluate_vectors(vecs, self.curve.weights, self.curve.bias_mpa)
        m2 = opt.evaluate_vectors(list(reversed(vecs)), self.curve.weights, self.curve.bias_mpa)
        self.assertEqual(m1, m2)
        self.assertEqual(m1.valid_count, 10)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for the kettle_merge subsystem."""

from __future__ import annotations

import random
import unittest

from pile_autoclave_str.kettle_merge import DeterministicKettleReducer, ShardAccumulator
from pile_autoclave_str.rack_intake import IntakeFilterPolicy, PileRackSample, RackIntakePipeline
from pile_autoclave_str.slurry_norm import NormFeatureVector, SlurryNormalizer
from pile_autoclave_str.yard_ckpt import YardCheckpointStore


def _build_samples(n: int = 24) -> list[PileRackSample]:
    rng = random.Random(42)
    out: list[PileRackSample] = []
    for idx in range(n):
        out.append(
            PileRackSample(
                autoclave_id=f"AC-0{(idx % 3) + 1}",
                rack_slot=f"R{(idx // 6) + 1:02d}-C{(idx % 6) + 1:02d}",
                water_binder_ratio=round(rng.uniform(0.26, 0.33), 4),
                silica_flour_pct=round(rng.uniform(20.0, 29.0), 3),
                centrifuge_rpm=round(rng.uniform(620.0, 790.0), 2),
                steam_pressure_mpa=round(rng.uniform(0.95, 1.18), 4),
                soak_temp_c=round(rng.uniform(179.0, 187.0), 3),
                soak_hours=round(rng.uniform(7.0, 9.5), 3),
                early_strength_mpa=round(rng.uniform(66.0, 82.0), 3),
                pile_mass_kg=round(rng.uniform(2200.0, 3600.0), 1),
                is_empty_rack=False,
                cure_ts=1760001000 + idx * 15,
            )
        )
    return out


class TestKettleMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.store = YardCheckpointStore(":memory:")
        self.curve = self.store.get_active_curve()
        self.intake = RackIntakePipeline()
        self.normalizer = SlurryNormalizer(checkpoint_store=self.store)
        self.reducer = DeterministicKettleReducer()

    def tearDown(self) -> None:
        self.store.close()

    def test_five_mode_reduction_bit_exact_parity(self) -> None:
        samples = _build_samples(24)
        shuffled = list(samples)
        random.Random(99).shuffle(shuffled)
        shuffled.append(self.intake.build_empty_pad("AC-01", 88, 1760001999))

        def run_mode(data: list[PileRackSample], bsize: int, pad: bool, sharded: bool):
            policy = IntakeFilterPolicy(micro_batch_size=bsize, pad_tail_with_empty=pad)
            batches, _ = self.intake.ingest_and_slice(data, policy=policy, shard_by_autoclave=sharded)
            nbs = [self.normalizer.normalize_batch(b, curve=self.curve) for b in batches]
            if sharded:
                return self.reducer.reduce_sharded_by_autoclave(nbs, self.curve.weights, self.curve.bias_mpa)
            return self.reducer.reduce_batches(nbs, self.curve.weights, self.curve.bias_mpa)

        m_single = run_mode(samples, 1, False, False)
        m_micro = run_mode(samples, 5, True, False)
        m_full = run_mode(samples, len(samples), False, False)
        m_shuf = run_mode(shuffled, 7, True, False)
        m_shard = run_mode(shuffled, 4, False, True)

        for other in (m_single, m_micro, m_shuf, m_shard):
            rep = self.reducer.compare_parity(m_full, other, tol=0.0)
            self.assertTrue(rep.is_exact)
            self.assertEqual(rep.max_grad_diff, 0.0)
            self.assertEqual(rep.bias_grad_diff, 0.0)
            self.assertEqual(rep.rmse_diff, 0.0)

    def test_empty_rack_and_quarantined_slots_zero_gradient_contribution(self) -> None:
        samples = _build_samples(6)
        batches, _ = self.intake.ingest_and_slice(samples)
        nb = self.normalizer.normalize_batch(batches[0], curve=self.curve)
        quarantined_key = nb.vectors[0].canonical_key
        stats_q = self.reducer.reduce_batches(
            [nb], self.curve.weights, self.curve.bias_mpa, sample_weights={quarantined_key: 0.0}
        )
        stats_without = self.reducer.finalize(
            self.reducer.accumulate_vectors(nb.vectors[1:], self.curve.weights, self.curve.bias_mpa)
        )
        self.assertEqual(stats_q.quarantined_count, 1)
        self.assertEqual(stats_q.mean_grad_w, stats_without.mean_grad_w)
        self.assertEqual(stats_q.mean_grad_b, stats_without.mean_grad_b)

    def test_shard_merge_associativity_and_commutativity(self) -> None:
        samples = _build_samples(15)
        batches, _ = self.intake.ingest_and_slice(samples, policy=IntakeFilterPolicy(micro_batch_size=5))
        nbs = [self.normalizer.normalize_batch(b, curve=self.curve) for b in batches]
        a = self.reducer.accumulate_batch(nbs[0], self.curve.weights, self.curve.bias_mpa)
        b = self.reducer.accumulate_batch(nbs[1], self.curve.weights, self.curve.bias_mpa)
        c = self.reducer.accumulate_batch(nbs[2], self.curve.weights, self.curve.bias_mpa)
        left_assoc = self.reducer.merge_two(self.reducer.merge_two(a, b), c)
        right_assoc = self.reducer.merge_two(a, self.reducer.merge_two(b, c))
        commuted = self.reducer.merge_two(c, self.reducer.merge_two(b, a))
        self.assertEqual(left_assoc, right_assoc)
        self.assertEqual(left_assoc, commuted)

    def test_canonical_key_digest_order_invariance(self) -> None:
        samples = _build_samples(10)
        b1, _ = self.intake.ingest_and_slice(samples)
        b2, _ = self.intake.ingest_and_slice(list(reversed(samples)))
        s1 = self.reducer.reduce_batches(
            [self.normalizer.normalize_batch(b, curve=self.curve) for b in b1],
            self.curve.weights,
            self.curve.bias_mpa,
        )
        s2 = self.reducer.reduce_batches(
            [self.normalizer.normalize_batch(b, curve=self.curve) for b in b2],
            self.curve.weights,
            self.curve.bias_mpa,
        )
        self.assertEqual(s1.canonical_digest, s2.canonical_digest)

    def test_empty_kettle_finalizes_to_safe_zeros(self) -> None:
        stats = self.reducer.finalize(ShardAccumulator.zero(6))
        self.assertEqual(stats.valid_count, 0)
        self.assertEqual(stats.mean_grad_w, (0.0,) * 6)
        self.assertEqual(stats.rmse_mpa, 0.0)

    def test_non_finite_value_rejected_during_quantization(self) -> None:
        bad_vec = NormFeatureVector(
            autoclave_id="AC-01",
            rack_slot="R01-C01",
            cure_ts=1760001000,
            features=(float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0),
            target_mpa=72.0,
            pile_mass_kg=2500.0,
            steam_pressure_mpa=1.05,
            soak_temp_c=182.0,
            is_active=True,
            mask_weight=1.0,
            sentinel_fields=(),
        )
        with self.assertRaises(ValueError):
            self.reducer.accumulate_vectors([bad_vec], self.curve.weights, self.curve.bias_mpa)


if __name__ == "__main__":
    unittest.main()

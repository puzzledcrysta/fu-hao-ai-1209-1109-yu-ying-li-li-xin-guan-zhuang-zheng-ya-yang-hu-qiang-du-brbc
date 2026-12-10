"""Unit tests for the steam_judge subsystem."""

from __future__ import annotations

import unittest

from pile_autoclave_str.cure_weights import CureWeightOptimizer
from pile_autoclave_str.kettle_merge import DeterministicKettleReducer
from pile_autoclave_str.rack_intake import PileRackSample, RackIntakePipeline
from pile_autoclave_str.slurry_norm import SlurryNormalizer
from pile_autoclave_str.steam_judge import SafetyGatePolicy, SteamQualityJudge
from pile_autoclave_str.yard_ckpt import YardCheckpointStore


def _pile(
    slot: str,
    pressure: float = 1.05,
    soak_temp: float = 183.0,
    strength: float = 72.5,
    ts: int = 1760001000,
) -> PileRackSample:
    return PileRackSample(
        autoclave_id="AC-01",
        rack_slot=slot,
        water_binder_ratio=0.29,
        silica_flour_pct=24.0,
        centrifuge_rpm=700.0,
        steam_pressure_mpa=pressure,
        soak_temp_c=soak_temp,
        soak_hours=8.0,
        early_strength_mpa=strength,
        pile_mass_kg=2900.0,
        is_empty_rack=False,
        cure_ts=ts,
    )


class TestSteamJudge(unittest.TestCase):
    def setUp(self) -> None:
        self.store = YardCheckpointStore(":memory:")
        self.curve = self.store.get_active_curve()
        self.intake = RackIntakePipeline()
        self.normalizer = SlurryNormalizer(checkpoint_store=self.store)
        self.reducer = DeterministicKettleReducer()
        self.optimizer = CureWeightOptimizer()
        self.judge = SteamQualityJudge(SafetyGatePolicy())

    def tearDown(self) -> None:
        self.store.close()

    def test_condensation_pocket_and_sentinel_quarantine(self) -> None:
        samples = [_pile(f"R01-C{i:02d}", ts=1760001000 + i) for i in range(1, 9)]
        samples.append(_pile("R02-COND", pressure=1.10, soak_temp=155.0, strength=50.0, ts=1760001090))
        samples.append(_pile("R02-SENT", pressure=-999.0, soak_temp=-999.0, strength=72.0, ts=1760001091))

        batches, _ = self.intake.ingest_and_slice(samples)
        vecs = [v for b in batches for v in self.normalizer.normalize_batch(b, curve=self.curve).vectors]
        res = self.judge.screen_racks(vecs, self.curve)

        self.assertEqual(res.quarantined_count, 2)
        self.assertEqual(res.sample_weights[("AC-01", "R02-COND", 1760001090)], 0.0)
        self.assertEqual(res.sample_weights[("AC-01", "R02-SENT", 1760001091)], 0.0)
        reasons = {f.rack_slot: f.reason_code for f in res.flags}
        self.assertIn("CONDENSATION_POCKET_SEVERE", reasons["R02-COND"])
        self.assertIn("MULTI_GAUGE_SENTINEL", reasons["R02-SENT"])

    def test_robust_mad_downweights_and_quarantines_undercured_piles(self) -> None:
        samples = [_pile(f"R01-C{i:02d}", strength=72.0 + (i % 2) * 0.4, ts=1760001000 + i) for i in range(1, 10)]
        samples.append(_pile("R02-MILD", strength=78.5, ts=1760001020))
        samples.append(_pile("R02-DROP", strength=48.0, ts=1760001021))
        batches, _ = self.intake.ingest_and_slice(samples)
        vecs = [v for b in batches for v in self.normalizer.normalize_batch(b, curve=self.curve).vectors]
        res = self.judge.screen_racks(vecs, self.curve)
        self.assertEqual(res.sample_weights[("AC-01", "R02-DROP", 1760001021)], 0.0)
        self.assertLess(res.sample_weights[("AC-01", "R02-MILD", 1760001020)], 1.0)
        self.assertGreater(res.sample_weights[("AC-01", "R02-MILD", 1760001020)], 0.0)

    def test_screening_order_invariance_across_shuffled_vectors(self) -> None:
        samples = [_pile(f"R01-C{i:02d}", strength=71.0 + i * 0.3, ts=1760001000 + i) for i in range(1, 9)]
        samples.append(_pile("R02-COND", pressure=1.12, soak_temp=160.0, strength=52.0, ts=1760001099))
        batches, _ = self.intake.ingest_and_slice(samples)
        vecs = list(self.normalizer.normalize_batch(batches[0], curve=self.curve).vectors)
        r1 = self.judge.screen_racks(vecs, self.curve)
        r2 = self.judge.screen_racks(list(reversed(vecs)), self.curve)
        self.assertEqual(r1.sample_weights, r2.sample_weights)
        self.assertEqual(r1.flags, r2.flags)

    def test_safety_gate_holds_when_quarantine_ratio_exceeded(self) -> None:
        samples = [_pile(f"R01-C{i:02d}", pressure=1.10, soak_temp=155.0, strength=45.0, ts=1760001000 + i) for i in range(1, 6)]
        samples.extend(_pile(f"R02-C{i:02d}", ts=1760001050 + i) for i in range(1, 5))
        batches, _ = self.intake.ingest_and_slice(samples)
        nbs = [self.normalizer.normalize_batch(b, curve=self.curve) for b in batches]
        vecs = [v for nb in nbs for v in nb.vectors]
        screen = self.judge.screen_racks(vecs, self.curve)
        merged = self.reducer.reduce_batches(nbs, self.curve.weights, self.curve.bias_mpa, sample_weights=screen.sample_weights)
        proposal = self.optimizer.propose_update(self.curve, merged)
        verdict = self.judge.evaluate_kettle_gate(screen, proposal, merged.mean_pred_mpa)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.action, "HOLD")
        self.assertTrue(any("quarantine_ratio_exceeded" in r for r in verdict.reasons))

    def test_safety_gate_holds_when_demold_strength_below_floor(self) -> None:
        samples = [_pile(f"R01-C{i:02d}", ts=1760001000 + i) for i in range(1, 6)]
        batches, _ = self.intake.ingest_and_slice(samples)
        nbs = [self.normalizer.normalize_batch(b, curve=self.curve) for b in batches]
        vecs = [v for nb in nbs for v in nb.vectors]
        screen = self.judge.screen_racks(vecs, self.curve)
        merged = self.reducer.reduce_batches(nbs, self.curve.weights, self.curve.bias_mpa, sample_weights=screen.sample_weights)
        proposal = self.optimizer.propose_update(self.curve, merged)
        verdict = self.judge.evaluate_kettle_gate(screen, proposal, mean_pred_mpa=38.0)
        self.assertFalse(verdict.approved)
        self.assertTrue(any("demold_strength_below_floor" in r for r in verdict.reasons))

    def test_safety_gate_approves_healthy_kettle_proposal(self) -> None:
        samples = [_pile(f"R01-C{i:02d}", strength=72.0 + i * 0.2, ts=1760001000 + i) for i in range(1, 8)]
        batches, _ = self.intake.ingest_and_slice(samples)
        nbs = [self.normalizer.normalize_batch(b, curve=self.curve) for b in batches]
        vecs = [v for nb in nbs for v in nb.vectors]
        screen = self.judge.screen_racks(vecs, self.curve)
        merged = self.reducer.reduce_batches(nbs, self.curve.weights, self.curve.bias_mpa, sample_weights=screen.sample_weights)
        proposal = self.optimizer.propose_update(self.curve, merged)
        verdict = self.judge.evaluate_kettle_gate(screen, proposal, merged.mean_pred_mpa)
        self.assertTrue(verdict.approved)
        self.assertEqual(verdict.action, "APPROVE")


if __name__ == "__main__":
    unittest.main()

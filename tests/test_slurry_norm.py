"""Unit tests for the slurry_norm subsystem."""

from __future__ import annotations

import math
import unittest

from pile_autoclave_str.rack_intake import IntakeFilterPolicy, PileRackSample, RackIntakePipeline
from pile_autoclave_str.slurry_norm import SlurryNormalizer
from pile_autoclave_str.yard_ckpt import YardCheckpointStore


def _make_pile(
    slot: str,
    wb: float = 0.29,
    silica: float = 24.0,
    rpm: float = 700.0,
    pressure: float = 1.05,
    temp: float = 182.0,
    hours: float = 8.0,
    strength: float = 73.0,
    mass: float = 2800.0,
    empty: bool = False,
    ts: int = 1760001000,
) -> PileRackSample:
    return PileRackSample(
        autoclave_id="AC-01",
        rack_slot=slot,
        water_binder_ratio=wb,
        silica_flour_pct=silica,
        centrifuge_rpm=rpm,
        steam_pressure_mpa=pressure,
        soak_temp_c=temp,
        soak_hours=hours,
        early_strength_mpa=strength,
        pile_mass_kg=mass,
        is_empty_rack=empty,
        cure_ts=ts,
    )


class TestSlurryNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.store = YardCheckpointStore(":memory:")
        self.normalizer = SlurryNormalizer(checkpoint_store=self.store)
        self.intake = RackIntakePipeline()

    def tearDown(self) -> None:
        self.store.close()

    def test_empty_rack_padding_contributes_zero_to_stats_and_vectors(self) -> None:
        base = [
            _make_pile("R01-C01", wb=0.27, silica=22.0, rpm=650.0, ts=1760001001),
            _make_pile("R01-C02", wb=0.31, silica=26.0, rpm=750.0, ts=1760001002),
            _make_pile("R01-C03", wb=0.29, silica=24.0, rpm=700.0, ts=1760001003),
        ]
        empties = [
            _make_pile("PAD-01", wb=9.9, silica=99.0, rpm=99999.0, mass=0.0, empty=True, ts=1760001004),
            _make_pile("PAD-02", wb=-5.0, silica=-10.0, rpm=0.0, mass=0.0, empty=True, ts=1760001005),
        ]
        prof_clean = self.normalizer.fit_scale_profile(base)
        prof_padded = self.normalizer.fit_scale_profile(base + empties)
        self.assertEqual(prof_clean.centers, prof_padded.centers)
        self.assertEqual(prof_clean.scales, prof_padded.scales)
        self.assertEqual(prof_padded.valid_sample_count, 3)

        vec_empty = self.normalizer.normalize_sample(empties[0], prof_clean.centers, prof_clean.scales)
        self.assertFalse(vec_empty.is_active)
        self.assertEqual(vec_empty.mask_weight, 0.0)
        self.assertEqual(vec_empty.features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_large_offset_shift_invariance_and_zero_variance_guard(self) -> None:
        offset = 10_000_000.0
        unshifted = [
            _make_pile("R01-C01", rpm=660.0, hours=8.0, ts=1760001001),
            _make_pile("R01-C02", rpm=700.0, hours=8.0, ts=1760001002),
            _make_pile("R01-C03", rpm=740.0, hours=8.0, ts=1760001003),
        ]
        shifted = [
            _make_pile("R01-C01", rpm=660.0 + offset, hours=8.0, ts=1760001001),
            _make_pile("R01-C02", rpm=700.0 + offset, hours=8.0, ts=1760001002),
            _make_pile("R01-C03", rpm=740.0 + offset, hours=8.0, ts=1760001003),
        ]
        prof_a = self.normalizer.fit_scale_profile(unshifted)
        prof_b = self.normalizer.fit_scale_profile(shifted)

        self.assertAlmostEqual(prof_a.variances[2], prof_b.variances[2], places=9)
        self.assertAlmostEqual(prof_a.scales[2], prof_b.scales[2], places=9)
        self.assertTrue(prof_a.zero_variance_dims[5])
        self.assertTrue(prof_b.zero_variance_dims[5])

        vec_a = self.normalizer.normalize_sample(
            unshifted[0], prof_a.centers, prof_a.scales, prof_a.zero_variance_dims
        )
        vec_b = self.normalizer.normalize_sample(
            shifted[0], prof_b.centers, prof_b.scales, prof_b.zero_variance_dims
        )
        self.assertAlmostEqual(vec_a.features[2], vec_b.features[2], places=9)
        self.assertEqual(vec_a.features[5], 0.0)
        self.assertTrue(all(math.isfinite(x) for x in vec_b.features))

    def test_gauge_sentinel_readings_isolated_from_profile_and_vectors(self) -> None:
        samples = [
            _make_pile("R01-C01", pressure=1.00, temp=180.0, ts=1760001001),
            _make_pile("R01-C02", pressure=1.10, temp=184.0, ts=1760001002),
            _make_pile("R01-C03", pressure=-999.0, temp=9999.0, ts=1760001003),
        ]
        prof = self.normalizer.fit_scale_profile(samples)
        self.assertAlmostEqual(prof.centers[3], 1.05, places=6)
        self.assertAlmostEqual(prof.centers[4], 182.0, places=6)

        vec = self.normalizer.normalize_sample(samples[2], prof.centers, prof.scales, prof.zero_variance_dims)
        self.assertEqual(vec.sentinel_fields, ("steam_pressure_mpa", "soak_temp_c"))
        self.assertEqual(vec.features[3], 0.0)
        self.assertEqual(vec.features[4], 0.0)

    def test_pinned_curve_normalization_independent_of_batch_split(self) -> None:
        samples = [
            _make_pile(f"R01-C0{i}", wb=0.26 + 0.01 * i, silica=21.0 + i, ts=1760001000 + i)
            for i in range(1, 7)
        ]
        curve = self.store.get_active_curve()
        single_batches, _ = self.intake.ingest_and_slice(samples, policy=IntakeFilterPolicy(micro_batch_size=1))
        full_batches, _ = self.intake.ingest_and_slice(samples, policy=IntakeFilterPolicy(micro_batch_size=6))
        single_vecs = [v for b in single_batches for v in self.normalizer.normalize_batch(b, curve=curve).vectors]
        full_vecs = list(self.normalizer.normalize_batch(full_batches[0], curve=curve).vectors)
        self.assertEqual([v.features for v in single_vecs], [v.features for v in full_vecs])

    def test_clipping_bounds_extreme_z_scores(self) -> None:
        extreme = _make_pile("R01-C01", rpm=5000.0)
        curve = self.store.get_active_curve()
        vec = self.normalizer.normalize_sample(extreme, curve.feature_centers, curve.feature_scales)
        self.assertEqual(vec.features[2], 8.0)

    def test_reads_active_curve_from_checkpoint_store(self) -> None:
        samples = [_make_pile("R01-C01"), _make_pile("R01-C02", empty=True, mass=0.0)]
        batches, _ = self.intake.ingest_and_slice(samples)
        norm_batch = self.normalizer.normalize_batch(batches[0])
        self.assertEqual(norm_batch.curve_version, 1)
        self.assertEqual(norm_batch.audit.active_count, 1)
        self.assertEqual(norm_batch.audit.empty_count, 1)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for the rack_intake subsystem."""

from __future__ import annotations

import unittest

from pile_autoclave_str.rack_intake import (
    IntakeFilterPolicy,
    PileRackSample,
    RackIntakePipeline,
)


def _sample(
    autoclave_id: str = "AC-01",
    rack_slot: str = "R01-C01",
    cure_ts: int = 1760001000,
    early_strength_mpa: float = 74.5,
    pile_mass_kg: float = 2900.0,
    is_empty_rack: bool = False,
) -> PileRackSample:
    return PileRackSample(
        autoclave_id=autoclave_id,
        rack_slot=rack_slot,
        water_binder_ratio=0.29,
        silica_flour_pct=24.0,
        centrifuge_rpm=710.0,
        steam_pressure_mpa=1.08,
        soak_temp_c=184.0,
        soak_hours=8.2,
        early_strength_mpa=early_strength_mpa,
        pile_mass_kg=pile_mass_kg,
        is_empty_rack=is_empty_rack,
        cure_ts=cure_ts,
    )


class TestRackIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = RackIntakePipeline()

    def test_future_cure_timestamp_excluded(self) -> None:
        records = [
            _sample(rack_slot="R01-C01", cure_ts=1760001000),
            _sample(rack_slot="R01-C02", cure_ts=1760002000),
            _sample(rack_slot="R01-C03", cure_ts=1760002500),
            _sample(rack_slot="R01-C04", cure_ts=1760003100),
        ]
        policy = IntakeFilterPolicy(cutoff_ts=1760002000, micro_batch_size=4)
        batches, receipt = self.pipeline.ingest_and_slice(records, policy=policy)
        self.assertEqual(receipt.accepted_valid, 2)
        self.assertEqual(receipt.excluded_future, 2)
        kept_slots = [s.rack_slot for b in batches for s in b.samples]
        self.assertEqual(kept_slots, ["R01-C01", "R01-C02"])

    def test_zero_mass_auto_tagged_empty_rack(self) -> None:
        rec = _sample(rack_slot="R01-C05", pile_mass_kg=0.0, is_empty_rack=False, early_strength_mpa=80.0)
        parsed = self.pipeline.parse_record(rec)
        self.assertTrue(parsed.is_empty_rack)
        self.assertTrue(parsed.effective_empty)
        self.assertEqual(parsed.early_strength_mpa, 0.0)

    def test_pad_tail_with_empty_masks_trailing_slots(self) -> None:
        records = [_sample(rack_slot=f"R01-C0{i}", cure_ts=1760001000 + i) for i in range(1, 6)]
        policy = IntakeFilterPolicy(cutoff_ts=1760002000, micro_batch_size=4, pad_tail_with_empty=True)
        batches, receipt = self.pipeline.ingest_and_slice(records, policy=policy)
        self.assertEqual(len(batches), 2)
        self.assertEqual(len(batches[1].samples), 4)
        self.assertEqual(batches[1].active_mask, (True, False, False, False))
        self.assertEqual(receipt.accepted_valid, 5)
        self.assertEqual(receipt.accepted_empty, 3)

    def test_deduplicates_identical_canonical_keys(self) -> None:
        dup = _sample(autoclave_id="AC-02", rack_slot="R02-C01", cure_ts=1760001100)
        unique = _sample(autoclave_id="AC-02", rack_slot="R02-C02", cure_ts=1760001100)
        batches, receipt = self.pipeline.ingest_and_slice([dup, dup, unique])
        self.assertEqual(receipt.accepted_valid, 2)
        self.assertEqual(receipt.excluded_duplicate, 1)
        self.assertEqual(sum(b.valid_count for b in batches), 2)

    def test_shard_by_autoclave_preserves_digest_order_invariance(self) -> None:
        records = [
            _sample(autoclave_id="AC-02", rack_slot="R01-C01", cure_ts=1760001001),
            _sample(autoclave_id="AC-01", rack_slot="R01-C02", cure_ts=1760001002),
            _sample(autoclave_id="AC-02", rack_slot="R01-C03", cure_ts=1760001003),
            _sample(autoclave_id="AC-01", rack_slot="R01-C01", cure_ts=1760001004),
        ]
        policy = IntakeFilterPolicy(micro_batch_size=2)
        b_cont, r_cont = self.pipeline.ingest_and_slice(records, policy=policy, shard_by_autoclave=False)
        b_sharded, r_sharded = self.pipeline.ingest_and_slice(list(reversed(records)), policy=policy, shard_by_autoclave=True)
        self.assertEqual(r_cont.batch_digest, r_sharded.batch_digest)
        self.assertEqual({b.shard_id for b in b_sharded}, {"AC-01", "AC-02"})
        self.assertEqual(sum(b.valid_count for b in b_cont), sum(b.valid_count for b in b_sharded))

    def test_invalid_payload_fields_counted_and_rejected(self) -> None:
        bad_missing = {"autoclave_id": "AC-01", "rack_slot": "R01-C01"}
        bad_strength = _sample(rack_slot="R01-C09", early_strength_mpa=250.0)
        good = _sample(rack_slot="R01-C01")
        batches, receipt = self.pipeline.ingest_and_slice([bad_missing, bad_strength, good])
        self.assertEqual(receipt.excluded_invalid, 2)
        self.assertEqual(receipt.accepted_valid, 1)
        self.assertEqual(len(batches), 1)


if __name__ == "__main__":
    unittest.main()

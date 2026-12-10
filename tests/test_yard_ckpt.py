"""Unit tests for the yard_ckpt SQLite WAL subsystem."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pile_autoclave_str.yard_ckpt import (
    FlaggedRackRecord,
    IdempotencyConflictError,
    OptimisticLockConflict,
    StrengthSnapshot,
    YardCheckpointStore,
)


def _snap(commit_key: str, ver: int, digest: str) -> StrengthSnapshot:
    return StrengthSnapshot(commit_key, ver, "AC-01", 20, 2, 0, 72.4, 73.0, 1.35, 2.6, 0.0, digest, 1760002000)


class TestYardCkpt(unittest.TestCase):
    def setUp(self) -> None:
        self.store = YardCheckpointStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_rollback_quarantines_aborted_curve_and_isolates_state(self) -> None:
        v1 = self.store.get_active_curve()
        e2 = self.store.commit_kettle_update(
            commit_key="KTL-02", kettle_id="AC-01", batch_digest="dig-02",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            new_weights=(-4.1, 2.7, 1.9, 3.0, 2.5, 2.0), new_bias_mpa=72.5, new_step_index=1,
            snapshot=_snap("KTL-02", 2, "dig-02"), flagged_racks=[], payload={"note": "good"},
        )
        e3 = self.store.commit_kettle_update(
            commit_key="KTL-03", kettle_id="AC-02", batch_digest="dig-03",
            expected_version=e2.curve_version, expected_revision_token=e2.revision_token,
            new_weights=(-9.0, 9.0, 9.0, 9.0, 9.0, 9.0), new_bias_mpa=50.0, new_step_index=2,
            snapshot=_snap("KTL-03", 3, "dig-03"), flagged_racks=[], payload={"note": "bad"},
        )
        rb = self.store.rollback_to_version(target_version=e2.curve_version, reason="bad_kettle")
        self.assertEqual(rb.rolled_back_to, 2)
        self.assertEqual(rb.quarantined_versions, (e3.curve_version,))
        active = self.store.get_active_curve()
        self.assertEqual(active.version, 2)
        self.assertEqual(active.revision_token, rb.active_revision_token)
        v3 = self.store.get_curve_version(3)
        self.assertIsNotNone(v3)
        self.assertEqual(v3.status, "quarantined")
        self.assertEqual([s.curve_version for s in self.store.list_recent_snapshots()], [2])

    def test_optimistic_lock_rejects_stale_revision_token(self) -> None:
        v1 = self.store.get_active_curve()
        self.store.commit_kettle_update(
            commit_key="KTL-W1", kettle_id="AC-01", batch_digest="dig-w1",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            new_weights=v1.weights, new_bias_mpa=72.1, new_step_index=1,
            snapshot=_snap("KTL-W1", 2, "dig-w1"), flagged_racks=[], payload={},
        )
        with self.assertRaises(OptimisticLockConflict):
            self.store.commit_kettle_update(
                commit_key="KTL-W2", kettle_id="AC-02", batch_digest="dig-w2",
                expected_version=v1.version, expected_revision_token=v1.revision_token,
                new_weights=v1.weights, new_bias_mpa=72.2, new_step_index=1,
                snapshot=_snap("KTL-W2", 2, "dig-w2"), flagged_racks=[], payload={},
            )

    def test_idempotent_commit_returns_cached_entry_without_double_step(self) -> None:
        v1 = self.store.get_active_curve()
        kwargs = dict(
            commit_key="KTL-IDEM", kettle_id="AC-01", batch_digest="dig-idem",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            new_weights=v1.weights, new_bias_mpa=72.8, new_step_index=1,
            snapshot=_snap("KTL-IDEM", 2, "dig-idem"), flagged_racks=[], payload={"k": 1},
        )
        first = self.store.commit_kettle_update(**kwargs)
        second = self.store.commit_kettle_update(**kwargs)
        self.assertFalse(first.was_replay)
        self.assertTrue(second.was_replay)
        self.assertEqual(first.curve_version, second.curve_version)
        self.assertEqual(self.store.get_stats().total_curves, 2)

    def test_idempotency_conflict_raises_on_digest_mismatch(self) -> None:
        v1 = self.store.get_active_curve()
        self.store.commit_kettle_update(
            commit_key="KTL-DUP", kettle_id="AC-01", batch_digest="dig-original",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            new_weights=v1.weights, new_bias_mpa=72.3, new_step_index=1,
            snapshot=_snap("KTL-DUP", 2, "dig-original"), flagged_racks=[], payload={},
        )
        with self.assertRaises(IdempotencyConflictError):
            self.store.commit_kettle_update(
                commit_key="KTL-DUP", kettle_id="AC-01", batch_digest="dig-tampered",
                expected_version=2, expected_revision_token="ignored",
                new_weights=v1.weights, new_bias_mpa=73.0, new_step_index=2,
                snapshot=_snap("KTL-DUP", 3, "dig-tampered"), flagged_racks=[], payload={},
            )

    def test_wal_file_persistence_reopens_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "yard.sqlite3"
            s1 = YardCheckpointStore(db_file)
            v1 = s1.get_active_curve()
            s1.commit_kettle_update(
                commit_key="KTL-WAL", kettle_id="AC-03", batch_digest="dig-wal",
                expected_version=v1.version, expected_revision_token=v1.revision_token,
                new_weights=v1.weights, new_bias_mpa=73.2, new_step_index=1,
                snapshot=_snap("KTL-WAL", 2, "dig-wal"), flagged_racks=[], payload={"ok": True},
            )
            s1.close()
            s2 = YardCheckpointStore(db_file)
            try:
                active = s2.get_active_curve()
                self.assertEqual(active.version, 2)
                self.assertAlmostEqual(active.bias_mpa, 73.2, places=6)
            finally:
                s2.close()

    def test_record_held_kettle_persists_flags_without_mutating_active_curve(self) -> None:
        v1 = self.store.get_active_curve()
        flag = FlaggedRackRecord("KTL-HOLD", "AC-02", "R03-C04", 1760001200, "CONDENSATION_POCKET_SEVERE", 0.95, -22.5, 0.0, True, 1760001300)
        entry = self.store.record_held_kettle(
            commit_key="KTL-HOLD", kettle_id="AC-02", batch_digest="dig-hold",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            flagged_racks=[flag], payload={"held": True},
        )
        self.assertEqual(entry.status, "held")
        self.assertEqual(self.store.get_active_curve().version, 1)
        stored_flags = self.store.list_flagged_racks(commit_key="KTL-HOLD")
        self.assertEqual(len(stored_flags), 1)
        self.assertTrue(stored_flags[0].quarantined)

    def test_retry_after_rollback_resubmits_against_active_curve(self) -> None:
        v1 = self.store.get_active_curve()
        flag = FlaggedRackRecord("KTL-RS", "AC-01", "R01-C01", 1760001100, "CONDENSATION_POCKET_MILD", 0.4, -3.5, 0.6, False, 1760001150)
        first = self.store.commit_kettle_update(
            commit_key="KTL-RS", kettle_id="AC-01", batch_digest="dig-rs",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            new_weights=(-4.1, 2.7, 1.9, 3.0, 2.5, 2.0), new_bias_mpa=72.5, new_step_index=1,
            snapshot=_snap("KTL-RS", 2, "dig-rs"), flagged_racks=[flag], payload={"note": "original"},
        )
        self.assertFalse(first.was_resubmit)
        rb = self.store.rollback_to_version(target_version=1, reason="condensation_drift")
        self.assertEqual(rb.quarantined_versions, (first.curve_version,))

        active = self.store.get_active_curve()
        retry = self.store.commit_kettle_update(
            commit_key="KTL-RS", kettle_id="AC-01", batch_digest="dig-rs",
            expected_version=active.version, expected_revision_token=active.revision_token,
            new_weights=(-4.0, 2.8, 2.0, 3.1, 2.6, 2.1), new_bias_mpa=72.6, new_step_index=1,
            snapshot=_snap("KTL-RS", 3, "dig-rs"), flagged_racks=[], payload={"note": "resubmitted"},
        )
        self.assertTrue(retry.was_resubmit)
        self.assertFalse(retry.was_replay)
        self.assertNotEqual(retry.curve_version, first.curve_version)
        self.assertEqual(retry.status, "committed")
        self.assertIsNotNone(retry.adjudication)
        assert retry.adjudication is not None
        self.assertEqual(retry.adjudication.decision, "resubmit_committed")
        self.assertEqual(retry.adjudication.prior_curve_version, first.curve_version)
        self.assertEqual(retry.adjudication.new_curve_version, retry.curve_version)

        bound = self.store.get_commit_entry("KTL-RS")
        self.assertIsNotNone(bound)
        assert bound is not None
        self.assertEqual(bound.curve_version, retry.curve_version)
        self.assertEqual(bound.status, "committed")
        # Stale flags evaluated under the quarantined curve are replaced.
        self.assertEqual(self.store.list_flagged_racks(commit_key="KTL-RS"), [])
        # A further retry now replays the valid binding instead of resubmitting.
        again = self.store.commit_kettle_update(
            commit_key="KTL-RS", kettle_id="AC-01", batch_digest="dig-rs",
            expected_version=999, expected_revision_token="ignored",
            new_weights=(-4.0, 2.8, 2.0, 3.1, 2.6, 2.1), new_bias_mpa=72.6, new_step_index=1,
            snapshot=_snap("KTL-RS", 99, "dig-rs"), flagged_racks=[], payload={},
        )
        self.assertTrue(again.was_replay)
        self.assertFalse(again.was_resubmit)
        self.assertEqual(again.curve_version, retry.curve_version)
        evidence = self.store.list_adjudications("KTL-RS")
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].decision, "resubmit_committed")

    def test_modified_payload_after_rollback_conflicts_and_records_evidence(self) -> None:
        v1 = self.store.get_active_curve()
        self.store.commit_kettle_update(
            commit_key="KTL-MOD", kettle_id="AC-01", batch_digest="dig-orig",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            new_weights=v1.weights, new_bias_mpa=72.3, new_step_index=1,
            snapshot=_snap("KTL-MOD", 2, "dig-orig"), flagged_racks=[], payload={},
        )
        self.store.rollback_to_version(target_version=1, reason="bad_curve")
        active = self.store.get_active_curve()
        with self.assertRaises(IdempotencyConflictError):
            self.store.commit_kettle_update(
                commit_key="KTL-MOD", kettle_id="AC-01", batch_digest="dig-tampered",
                expected_version=active.version, expected_revision_token=active.revision_token,
                new_weights=v1.weights, new_bias_mpa=72.4, new_step_index=1,
                snapshot=_snap("KTL-MOD", 3, "dig-tampered"), flagged_racks=[], payload={},
            )
        evidence = self.store.list_adjudications("KTL-MOD")
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].decision, "conflict_modified_payload")
        self.assertEqual(evidence[0].batch_digest, "dig-tampered")
        self.assertEqual(self.store.get_active_curve().version, 1)

    def test_held_kettle_rejects_stale_revision_without_leaving_record(self) -> None:
        v1 = self.store.get_active_curve()
        self.store.commit_kettle_update(
            commit_key="KTL-ADV", kettle_id="AC-01", batch_digest="dig-adv",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            new_weights=v1.weights, new_bias_mpa=72.2, new_step_index=1,
            snapshot=_snap("KTL-ADV", 2, "dig-adv"), flagged_racks=[], payload={},
        )
        with self.assertRaises(OptimisticLockConflict):
            self.store.record_held_kettle(
                commit_key="KTL-STALE-HELD", kettle_id="AC-02", batch_digest="dig-stale",
                expected_version=v1.version, expected_revision_token=v1.revision_token,
                flagged_racks=[], payload={"expired": True},
            )
        self.assertIsNone(self.store.get_commit_entry("KTL-STALE-HELD"))
        self.assertEqual(self.store.list_flagged_racks(commit_key="KTL-STALE-HELD"), [])
        self.assertEqual(self.store.list_adjudications("KTL-STALE-HELD"), [])

    def test_held_kettle_modified_payload_conflicts(self) -> None:
        v1 = self.store.get_active_curve()
        self.store.record_held_kettle(
            commit_key="KTL-HMOD", kettle_id="AC-02", batch_digest="dig-held",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            flagged_racks=[], payload={"held": True},
        )
        with self.assertRaises(IdempotencyConflictError):
            self.store.record_held_kettle(
                commit_key="KTL-HMOD", kettle_id="AC-02", batch_digest="dig-held-tampered",
                expected_version=v1.version, expected_revision_token=v1.revision_token,
                flagged_racks=[], payload={"held": True},
            )
        evidence = self.store.list_adjudications("KTL-HMOD")
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].decision, "conflict_modified_payload")

    def test_held_kettle_resubmits_after_its_curve_is_quarantined(self) -> None:
        v1 = self.store.get_active_curve()
        committed = self.store.commit_kettle_update(
            commit_key="KTL-BASE", kettle_id="AC-01", batch_digest="dig-base",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            new_weights=v1.weights, new_bias_mpa=72.2, new_step_index=1,
            snapshot=_snap("KTL-BASE", 2, "dig-base"), flagged_racks=[], payload={},
        )
        v2 = self.store.get_active_curve()
        held = self.store.record_held_kettle(
            commit_key="KTL-HRS", kettle_id="AC-02", batch_digest="dig-hrs",
            expected_version=v2.version, expected_revision_token=v2.revision_token,
            flagged_racks=[], payload={"held": True},
        )
        self.assertEqual(held.curve_version, committed.curve_version)
        self.store.rollback_to_version(target_version=1, reason="bad_curve")
        active = self.store.get_active_curve()
        retry = self.store.record_held_kettle(
            commit_key="KTL-HRS", kettle_id="AC-02", batch_digest="dig-hrs",
            expected_version=active.version, expected_revision_token=active.revision_token,
            flagged_racks=[], payload={"held": "again"},
        )
        self.assertTrue(retry.was_resubmit)
        self.assertEqual(retry.status, "held")
        self.assertEqual(retry.curve_version, active.version)
        self.assertIsNotNone(retry.adjudication)
        assert retry.adjudication is not None
        self.assertEqual(retry.adjudication.decision, "resubmit_held")
        self.assertEqual(retry.adjudication.prior_status, "held")

    def test_effective_flagged_racks_exclude_quarantined_versions(self) -> None:
        v1 = self.store.get_active_curve()
        flag = FlaggedRackRecord("KTL-FLAG", "AC-01", "R02-C02", 1760001200, "GAUGE_SENTINEL", 0.55, -4.0, 0.35, False, 1760001250)
        self.store.commit_kettle_update(
            commit_key="KTL-FLAG", kettle_id="AC-01", batch_digest="dig-flag",
            expected_version=v1.version, expected_revision_token=v1.revision_token,
            new_weights=v1.weights, new_bias_mpa=72.4, new_step_index=1,
            snapshot=_snap("KTL-FLAG", 2, "dig-flag"), flagged_racks=[flag], payload={},
        )
        self.assertEqual(len(self.store.list_effective_flagged_racks()), 1)
        self.store.rollback_to_version(target_version=1, reason="drift")
        self.assertEqual(self.store.list_effective_flagged_racks(), [])
        # Raw forensic audit trail is preserved.
        self.assertEqual(len(self.store.list_flagged_racks(commit_key="KTL-FLAG")), 1)


if __name__ == "__main__":
    unittest.main()

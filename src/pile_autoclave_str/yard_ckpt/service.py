"""SQLite WAL store for autoclave curve pinning, optimistic locking, and rollback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Sequence

from .contracts import (
    AutoclaveCurveVersion,
    CheckpointStats,
    FlaggedRackRecord,
    IdempotencyConflictError,
    KettleCommitEntry,
    OptimisticLockConflict,
    ResubmitAdjudication,
    RollbackReceipt,
    StrengthSnapshot,
)

DEFAULT_CENTERS: tuple[float, ...] = (0.29, 24.0, 700.0, 1.05, 182.0, 8.0)
DEFAULT_SCALES: tuple[float, ...] = (0.03, 4.0, 80.0, 0.12, 5.0, 1.2)
DEFAULT_WEIGHTS: tuple[float, ...] = (-4.2, 2.6, 1.8, 3.1, 2.4, 2.1)
DEFAULT_BIAS_MPA: float = 72.0

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS autoclave_curves ("
    "version INTEGER PRIMARY KEY, curve_tag TEXT NOT NULL, "
    "status TEXT NOT NULL CHECK(status IN ('active','superseded','quarantined')), "
    "feature_centers_json TEXT NOT NULL, feature_scales_json TEXT NOT NULL, "
    "weights_json TEXT NOT NULL, bias_mpa REAL NOT NULL, base_lr REAL NOT NULL, "
    "step_index INTEGER NOT NULL, revision_token TEXT NOT NULL, "
    "parent_version INTEGER, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS strength_snapshots ("
    "snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, commit_key TEXT NOT NULL UNIQUE, "
    "curve_version INTEGER NOT NULL, kettle_id TEXT NOT NULL, "
    "valid_pile_count INTEGER NOT NULL, empty_rack_count INTEGER NOT NULL, "
    "quarantined_count INTEGER NOT NULL, mean_pred_mpa REAL NOT NULL, "
    "mean_obs_mpa REAL NOT NULL, rmse_mpa REAL NOT NULL, "
    "max_abs_residual_mpa REAL NOT NULL, parity_max_diff REAL NOT NULL, "
    "batch_digest TEXT NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS kettle_commit_log ("
    "commit_key TEXT PRIMARY KEY, curve_version INTEGER NOT NULL, "
    "revision_token TEXT NOT NULL, kettle_id TEXT NOT NULL, "
    "batch_digest TEXT NOT NULL, status TEXT NOT NULL, "
    "payload_json TEXT NOT NULL, committed_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS flagged_racks ("
    "flag_id INTEGER PRIMARY KEY AUTOINCREMENT, commit_key TEXT NOT NULL, "
    "autoclave_id TEXT NOT NULL, rack_slot TEXT NOT NULL, cure_ts INTEGER NOT NULL, "
    "reason_code TEXT NOT NULL, severity REAL NOT NULL, residual_mpa REAL NOT NULL, "
    "applied_weight REAL NOT NULL, quarantined INTEGER NOT NULL, recorded_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS resubmit_adjudications ("
    "adjudication_id INTEGER PRIMARY KEY AUTOINCREMENT, commit_key TEXT NOT NULL, "
    "kettle_id TEXT NOT NULL, prior_curve_version INTEGER NOT NULL, "
    "prior_revision_token TEXT NOT NULL, prior_status TEXT NOT NULL, "
    "decision TEXT NOT NULL, new_curve_version INTEGER, new_revision_token TEXT, "
    "batch_digest TEXT NOT NULL, reason TEXT NOT NULL, decided_ts INTEGER NOT NULL);"
)


class YardCheckpointStore:
    """Thread-safe SQLite WAL repository for prestressed pile curing model checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=3000;")
        self._conn.executescript(_SCHEMA_SQL)
        self._ensure_genesis_curve()

    def _ensure_genesis_curve(self) -> None:
        with self._lock:
            if self._conn.execute("SELECT COUNT(*) FROM autoclave_curves").fetchone()[0] > 0:
                return
            token = self._derive_token(1, 0, DEFAULT_WEIGHTS, DEFAULT_BIAS_MPA, "genesis")
            self._conn.execute(
                "INSERT INTO autoclave_curves VALUES (?,?,?,?,?,?,?,?,?,?,NULL,?)",
                (1, "phc-v1-baseline", "active", json.dumps(list(DEFAULT_CENTERS)),
                 json.dumps(list(DEFAULT_SCALES)), json.dumps(list(DEFAULT_WEIGHTS)),
                 DEFAULT_BIAS_MPA, 0.08, 0, token, int(time.time())),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _derive_token(
        self, version: int, step_index: int, weights: Sequence[float], bias_mpa: float, salt: str
    ) -> str:
        raw = f"v{version}|s{step_index}|{','.join(f'{w:.10f}' for w in weights)}|{bias_mpa:.10f}|{salt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _row_to_curve(self, row: sqlite3.Row) -> AutoclaveCurveVersion:
        return AutoclaveCurveVersion(
            version=int(row["version"]),
            curve_tag=str(row["curve_tag"]),
            status=str(row["status"]),
            feature_centers=tuple(float(v) for v in json.loads(row["feature_centers_json"])),
            feature_scales=tuple(float(v) for v in json.loads(row["feature_scales_json"])),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            bias_mpa=float(row["bias_mpa"]),
            base_lr=float(row["base_lr"]),
            step_index=int(row["step_index"]),
            revision_token=str(row["revision_token"]),
            parent_version=None if row["parent_version"] is None else int(row["parent_version"]),
            created_ts=int(row["created_ts"]),
        )

    def _row_to_commit(self, row: sqlite3.Row, was_replay: bool) -> KettleCommitEntry:
        return KettleCommitEntry(
            commit_key=str(row["commit_key"]),
            curve_version=int(row["curve_version"]),
            revision_token=str(row["revision_token"]),
            kettle_id=str(row["kettle_id"]),
            batch_digest=str(row["batch_digest"]),
            status=str(row["status"]),
            payload=json.loads(row["payload_json"]),
            committed_ts=int(row["committed_ts"]),
            was_replay=was_replay,
        )

    def get_active_curve(self) -> AutoclaveCurveVersion:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM autoclave_curves WHERE status = 'active' ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("No active autoclave curing curve available")
            return self._row_to_curve(row)

    def get_curve_version(self, version: int) -> AutoclaveCurveVersion | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM autoclave_curves WHERE version = ?", (version,)).fetchone()
            return None if row is None else self._row_to_curve(row)

    def list_curves(self, include_quarantined: bool = True) -> list[AutoclaveCurveVersion]:
        with self._lock:
            sql = (
                "SELECT * FROM autoclave_curves ORDER BY version ASC"
                if include_quarantined
                else "SELECT * FROM autoclave_curves WHERE status != 'quarantined' ORDER BY version ASC"
            )
            return [self._row_to_curve(r) for r in self._conn.execute(sql).fetchall()]

    # ------------------------------------------------------------------
    # Old-commit-key (旧号) resubmission adjudication helpers
    # ------------------------------------------------------------------

    def _curve_status_txn(self, version: int) -> str | None:
        row = self._conn.execute(
            "SELECT status FROM autoclave_curves WHERE version = ?", (version,)
        ).fetchone()
        return None if row is None else str(row["status"])

    def _active_curve_txn(self) -> AutoclaveCurveVersion:
        row = self._conn.execute(
            "SELECT * FROM autoclave_curves WHERE status = 'active' ORDER BY version DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise OptimisticLockConflict("No active curve found for commit")
        return self._row_to_curve(row)

    def _check_expected_txn(self, expected_version: int, expected_revision_token: str) -> AutoclaveCurveVersion:
        active = self._active_curve_txn()
        if active.version != expected_version or active.revision_token != expected_revision_token:
            raise OptimisticLockConflict(
                f"Expected v{expected_version}/{expected_revision_token}, "
                f"found v{active.version}/{active.revision_token}"
            )
        return active

    def _insert_adjudication_txn(
        self, *, commit_key: str, kettle_id: str, prior_curve_version: int,
        prior_revision_token: str, prior_status: str, decision: str,
        new_curve_version: int | None, new_revision_token: str | None,
        batch_digest: str, reason: str, decided_ts: int,
    ) -> ResubmitAdjudication:
        """Append one adjudication evidence row (caller manages the transaction)."""
        cur = self._conn.execute(
            "INSERT INTO resubmit_adjudications (commit_key,kettle_id,prior_curve_version,"
            "prior_revision_token,prior_status,decision,new_curve_version,new_revision_token,"
            "batch_digest,reason,decided_ts) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (commit_key, kettle_id, prior_curve_version, prior_revision_token, prior_status,
             decision, new_curve_version, new_revision_token, batch_digest, reason, decided_ts),
        )
        return ResubmitAdjudication(
            int(cur.lastrowid), commit_key, kettle_id, prior_curve_version, prior_revision_token,
            prior_status, decision, new_curve_version, new_revision_token, batch_digest,
            reason, decided_ts,
        )

    def _record_denied_adjudication(self, **fields: object) -> None:
        """Persist evidence for a denied old-number decision in its own transaction."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._insert_adjudication_txn(**fields)  # type: ignore[arg-type]
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _adjudicate_existing_txn(
        self, existing: sqlite3.Row, *, commit_key: str, batch_digest: str,
        expected_version: int, expected_revision_token: str, now_ts: int,
    ) -> AutoclaveCurveVersion | None:
        """Adjudicate a repeated commit_key inside the current transaction.

        Returns ``None`` when the caller must serve the cached log entry as an
        idempotent replay (payload identical, bound curve version still valid).
        Returns the verified active curve when the identical payload is allowed
        to resubmit because its bound version was quarantined by a rollback.
        Raises (after persisting denial evidence) when the payload was modified
        or the caller's revision expectation is expired.
        """
        if str(existing["batch_digest"]) != batch_digest:
            self._conn.execute("ROLLBACK")
            self._record_denied_adjudication(
                commit_key=commit_key, kettle_id=str(existing["kettle_id"]),
                prior_curve_version=int(existing["curve_version"]),
                prior_revision_token=str(existing["revision_token"]),
                prior_status=str(existing["status"]),
                decision="conflict_modified_payload",
                new_curve_version=None, new_revision_token=None,
                batch_digest=batch_digest,
                reason=f"payload_digest_mismatch:logged={existing['batch_digest']}",
                decided_ts=now_ts,
            )
            raise IdempotencyConflictError(
                f"commit_key={commit_key} bound to digest {existing['batch_digest']}"
            )
        prior_curve_status = self._curve_status_txn(int(existing["curve_version"]))
        if prior_curve_status != "quarantined":
            return None
        try:
            return self._check_expected_txn(expected_version, expected_revision_token)
        except OptimisticLockConflict:
            self._conn.execute("ROLLBACK")
            self._record_denied_adjudication(
                commit_key=commit_key, kettle_id=str(existing["kettle_id"]),
                prior_curve_version=int(existing["curve_version"]),
                prior_revision_token=str(existing["revision_token"]),
                prior_status=str(existing["status"]),
                decision="conflict_stale_revision",
                new_curve_version=None, new_revision_token=None,
                batch_digest=batch_digest,
                reason=(
                    f"stale_revision:expected=v{expected_version}/{expected_revision_token}"
                ),
                decided_ts=now_ts,
            )
            raise

    def _commit_new_version_txn(
        self, *, commit_key: str, kettle_id: str, batch_digest: str,
        active: AutoclaveCurveVersion, new_weights: Sequence[float], new_bias_mpa: float,
        new_step_index: int, snapshot: StrengthSnapshot,
        flagged_racks: Sequence[FlaggedRackRecord], payload: dict[str, object],
        curve_tag: str | None, feature_centers: Sequence[float] | None,
        feature_scales: Sequence[float] | None, now_ts: int,
        resubmit_of: sqlite3.Row | None,
    ) -> KettleCommitEntry:
        """Insert the next curve version plus snapshot/flags/log inside a transaction."""
        next_ver = int(self._conn.execute("SELECT MAX(version) FROM autoclave_curves").fetchone()[0]) + 1
        centers = tuple(float(v) for v in (feature_centers or active.feature_centers))
        scales = tuple(float(v) for v in (feature_scales or active.feature_scales))
        weights = tuple(float(v) for v in new_weights)
        new_token = self._derive_token(next_ver, new_step_index, weights, new_bias_mpa, commit_key)
        tag = curve_tag or f"phc-v{next_ver}-{kettle_id}"

        self._conn.execute("UPDATE autoclave_curves SET status='superseded' WHERE version=?", (active.version,))
        self._conn.execute(
            "INSERT INTO autoclave_curves VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (next_ver, tag, "active", json.dumps(list(centers)), json.dumps(list(scales)),
             json.dumps(list(weights)), float(new_bias_mpa), active.base_lr,
             int(new_step_index), new_token, active.version, now_ts),
        )
        if resubmit_of is not None:
            # Rollback already purged quarantined snapshots; clear defensively so the
            # UNIQUE(commit_key) constraint cannot trip on a re-committed old number,
            # and drop flags evaluated under the quarantined curve before re-recording.
            self._conn.execute("DELETE FROM strength_snapshots WHERE commit_key = ?", (commit_key,))
            self._conn.execute("DELETE FROM flagged_racks WHERE commit_key = ?", (commit_key,))
        self._conn.execute(
            "INSERT INTO strength_snapshots (commit_key,curve_version,kettle_id,valid_pile_count,"
            "empty_rack_count,quarantined_count,mean_pred_mpa,mean_obs_mpa,rmse_mpa,"
            "max_abs_residual_mpa,parity_max_diff,batch_digest,created_ts) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (commit_key, next_ver, kettle_id, snapshot.valid_pile_count, snapshot.empty_rack_count,
             snapshot.quarantined_count, snapshot.mean_pred_mpa, snapshot.mean_obs_mpa,
             snapshot.rmse_mpa, snapshot.max_abs_residual_mpa, snapshot.parity_max_diff,
             batch_digest, now_ts),
        )
        self._insert_flagged_racks(commit_key, flagged_racks, now_ts)
        enriched = dict(payload)
        enriched["curve_version"] = next_ver
        enriched["revision_token"] = new_token
        adjudication: ResubmitAdjudication | None = None
        if resubmit_of is None:
            self._conn.execute(
                "INSERT INTO kettle_commit_log VALUES (?,?,?,?,?,'committed',?,?)",
                (commit_key, next_ver, new_token, kettle_id, batch_digest, json.dumps(enriched), now_ts),
            )
        else:
            self._conn.execute(
                "UPDATE kettle_commit_log SET curve_version=?, revision_token=?, kettle_id=?, "
                "batch_digest=?, status='committed', payload_json=?, committed_ts=? WHERE commit_key=?",
                (next_ver, new_token, kettle_id, batch_digest, json.dumps(enriched), now_ts, commit_key),
            )
            adjudication = self._insert_adjudication_txn(
                commit_key=commit_key, kettle_id=kettle_id,
                prior_curve_version=int(resubmit_of["curve_version"]),
                prior_revision_token=str(resubmit_of["revision_token"]),
                prior_status=str(resubmit_of["status"]),
                decision="resubmit_committed",
                new_curve_version=next_ver, new_revision_token=new_token,
                batch_digest=batch_digest,
                reason="prior_curve_version_quarantined",
                decided_ts=now_ts,
            )
        return KettleCommitEntry(
            commit_key, next_ver, new_token, kettle_id, batch_digest,
            "committed", enriched, now_ts, False,
            was_resubmit=resubmit_of is not None, adjudication=adjudication,
        )

    def commit_kettle_update(
        self, *, commit_key: str, kettle_id: str, batch_digest: str,
        expected_version: int, expected_revision_token: str,
        new_weights: Sequence[float], new_bias_mpa: float, new_step_index: int,
        snapshot: StrengthSnapshot, flagged_racks: Sequence[FlaggedRackRecord],
        payload: dict[str, object], curve_tag: str | None = None,
        feature_centers: Sequence[float] | None = None, feature_scales: Sequence[float] | None = None,
    ) -> KettleCommitEntry:
        """Atomically persist curve update, snapshot, commit log, and rack flags.

        Repeated commit_keys are adjudicated: identical payload bound to a
        quarantined curve version is re-committed against the active curve
        (resubmission), identical payload bound to a valid version replays the
        cached entry, and a modified payload raises IdempotencyConflictError.
        """
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM kettle_commit_log WHERE commit_key = ?", (commit_key,)
                ).fetchone()
                if existing is not None:
                    active = self._adjudicate_existing_txn(
                        existing, commit_key=commit_key,
                        batch_digest=batch_digest, expected_version=expected_version,
                        expected_revision_token=expected_revision_token, now_ts=now_ts,
                    )
                    if active is None:
                        self._conn.execute("COMMIT")
                        return self._row_to_commit(existing, was_replay=True)
                    entry = self._commit_new_version_txn(
                        commit_key=commit_key, kettle_id=kettle_id, batch_digest=batch_digest,
                        active=active, new_weights=new_weights, new_bias_mpa=new_bias_mpa,
                        new_step_index=new_step_index, snapshot=snapshot,
                        flagged_racks=flagged_racks, payload=payload, curve_tag=curve_tag,
                        feature_centers=feature_centers, feature_scales=feature_scales,
                        now_ts=now_ts, resubmit_of=existing,
                    )
                    self._conn.execute("COMMIT")
                    return entry

                active = self._check_expected_txn(expected_version, expected_revision_token)
                entry = self._commit_new_version_txn(
                    commit_key=commit_key, kettle_id=kettle_id, batch_digest=batch_digest,
                    active=active, new_weights=new_weights, new_bias_mpa=new_bias_mpa,
                    new_step_index=new_step_index, snapshot=snapshot,
                    flagged_racks=flagged_racks, payload=payload, curve_tag=curve_tag,
                    feature_centers=feature_centers, feature_scales=feature_scales,
                    now_ts=now_ts, resubmit_of=None,
                )
                self._conn.execute("COMMIT")
                return entry
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def record_held_kettle(
        self, *, commit_key: str, kettle_id: str, batch_digest: str,
        expected_version: int, expected_revision_token: str,
        flagged_racks: Sequence[FlaggedRackRecord], payload: dict[str, object],
    ) -> KettleCommitEntry:
        """Persist a gated/held kettle audit entry without mutating active curve weights.

        The caller's revision expectation is verified against the active curve
        inside the transaction, so expired submissions are rejected with
        OptimisticLockConflict and never leave a held record. Repeated
        commit_keys follow the same resubmission adjudication as commits.
        """
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM kettle_commit_log WHERE commit_key = ?", (commit_key,)
                ).fetchone()
                if existing is not None:
                    active = self._adjudicate_existing_txn(
                        existing, commit_key=commit_key,
                        batch_digest=batch_digest, expected_version=expected_version,
                        expected_revision_token=expected_revision_token, now_ts=now_ts,
                    )
                    if active is None:
                        self._conn.execute("COMMIT")
                        return self._row_to_commit(existing, was_replay=True)
                    self._conn.execute("DELETE FROM flagged_racks WHERE commit_key = ?", (commit_key,))
                    self._insert_flagged_racks(commit_key, flagged_racks, now_ts)
                    self._conn.execute(
                        "UPDATE kettle_commit_log SET curve_version=?, revision_token=?, kettle_id=?, "
                        "batch_digest=?, status='held', payload_json=?, committed_ts=? WHERE commit_key=?",
                        (active.version, active.revision_token, kettle_id, batch_digest,
                         json.dumps(payload), now_ts, commit_key),
                    )
                    adjudication = self._insert_adjudication_txn(
                        commit_key=commit_key, kettle_id=kettle_id,
                        prior_curve_version=int(existing["curve_version"]),
                        prior_revision_token=str(existing["revision_token"]),
                        prior_status=str(existing["status"]),
                        decision="resubmit_held",
                        new_curve_version=active.version, new_revision_token=active.revision_token,
                        batch_digest=batch_digest,
                        reason="prior_curve_version_quarantined",
                        decided_ts=now_ts,
                    )
                    self._conn.execute("COMMIT")
                    return KettleCommitEntry(
                        commit_key, active.version, active.revision_token, kettle_id, batch_digest,
                        "held", dict(payload), now_ts, False,
                        was_resubmit=True, adjudication=adjudication,
                    )

                active = self._check_expected_txn(expected_version, expected_revision_token)
                self._insert_flagged_racks(commit_key, flagged_racks, now_ts)
                self._conn.execute(
                    "INSERT INTO kettle_commit_log VALUES (?,?,?,?,?,'held',?,?)",
                    (commit_key, active.version, active.revision_token, kettle_id, batch_digest,
                     json.dumps(payload), now_ts),
                )
                self._conn.execute("COMMIT")
                return KettleCommitEntry(
                    commit_key, active.version, active.revision_token, kettle_id, batch_digest,
                    "held", dict(payload), now_ts, False,
                )
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: int, reason: str = "operator_rollback") -> RollbackReceipt:
        """Atomically restore target curve version and quarantine all newer versions."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target_row = self._conn.execute(
                    "SELECT * FROM autoclave_curves WHERE version = ?", (target_version,)
                ).fetchone()
                if target_row is None:
                    raise ValueError(f"Target curve version {target_version} does not exist")
                if str(target_row["status"]) == "quarantined":
                    raise ValueError(f"Cannot roll back to quarantined version {target_version}")

                newer = self._conn.execute(
                    "SELECT version FROM autoclave_curves WHERE version > ? AND status != 'quarantined' ORDER BY version",
                    (target_version,),
                ).fetchall()
                q_vers = tuple(int(r["version"]) for r in newer)
                self._conn.execute("UPDATE autoclave_curves SET status='quarantined' WHERE version > ?", (target_version,))
                self._conn.execute(
                    "UPDATE autoclave_curves SET status='superseded' WHERE version < ? AND status='active'",
                    (target_version,),
                )
                target = self._row_to_curve(target_row)
                token = self._derive_token(target.version, target.step_index, target.weights, target.bias_mpa, f"rb:{reason}:{len(q_vers)}")
                self._conn.execute(
                    "UPDATE autoclave_curves SET status='active', revision_token=? WHERE version=?",
                    (token, target_version),
                )
                if q_vers:
                    marks = ",".join("?" for _ in q_vers)
                    self._conn.execute(f"DELETE FROM strength_snapshots WHERE curve_version IN ({marks})", q_vers)
                self._conn.execute("COMMIT")
                return RollbackReceipt(target_version, q_vers, token, reason)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _insert_flagged_racks(self, commit_key: str, racks: Sequence[FlaggedRackRecord], now_ts: int) -> None:
        self._conn.executemany(
            "INSERT INTO flagged_racks (commit_key,autoclave_id,rack_slot,cure_ts,reason_code,"
            "severity,residual_mpa,applied_weight,quarantined,recorded_ts) VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(commit_key, r.autoclave_id, r.rack_slot, r.cure_ts, r.reason_code,
              r.severity, r.residual_mpa, r.applied_weight, 1 if r.quarantined else 0, now_ts)
             for r in racks],
        )

    def list_recent_snapshots(self, limit: int = 20) -> list[StrengthSnapshot]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM strength_snapshots ORDER BY snapshot_id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                StrengthSnapshot(
                    str(r["commit_key"]), int(r["curve_version"]), str(r["kettle_id"]),
                    int(r["valid_pile_count"]), int(r["empty_rack_count"]), int(r["quarantined_count"]),
                    float(r["mean_pred_mpa"]), float(r["mean_obs_mpa"]), float(r["rmse_mpa"]),
                    float(r["max_abs_residual_mpa"]), float(r["parity_max_diff"]),
                    str(r["batch_digest"]), int(r["created_ts"]),
                )
                for r in rows
            ]

    def list_flagged_racks(self, commit_key: str | None = None, limit: int = 50) -> list[FlaggedRackRecord]:
        with self._lock:
            if commit_key:
                rows = self._conn.execute(
                    "SELECT * FROM flagged_racks WHERE commit_key=? ORDER BY flag_id ASC LIMIT ?",
                    (commit_key, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM flagged_racks ORDER BY flag_id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [
                FlaggedRackRecord(
                    str(r["commit_key"]), str(r["autoclave_id"]), str(r["rack_slot"]),
                    int(r["cure_ts"]), str(r["reason_code"]), float(r["severity"]),
                    float(r["residual_mpa"]), float(r["applied_weight"]),
                    bool(r["quarantined"]), int(r["recorded_ts"]),
                )
                for r in rows
            ]

    def list_effective_flagged_racks(self, limit: int = 50) -> list[FlaggedRackRecord]:
        """List flagged racks whose commit is bound to a non-quarantined curve version.

        Reconciliation views must not surface alerts evaluated under curve
        versions that a rollback has quarantined; the raw audit rows remain
        available via list_flagged_racks for forensics.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT f.* FROM flagged_racks f "
                "JOIN kettle_commit_log k ON k.commit_key = f.commit_key "
                "JOIN autoclave_curves c ON c.version = k.curve_version "
                "WHERE c.status != 'quarantined' "
                "ORDER BY f.flag_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                FlaggedRackRecord(
                    str(r["commit_key"]), str(r["autoclave_id"]), str(r["rack_slot"]),
                    int(r["cure_ts"]), str(r["reason_code"]), float(r["severity"]),
                    float(r["residual_mpa"]), float(r["applied_weight"]),
                    bool(r["quarantined"]), int(r["recorded_ts"]),
                )
                for r in rows
            ]

    def get_commit_entry(self, commit_key: str) -> KettleCommitEntry | None:
        """Fetch the current commit-log binding for a commit_key, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM kettle_commit_log WHERE commit_key = ?", (commit_key,)
            ).fetchone()
            return None if row is None else self._row_to_commit(row, was_replay=False)

    def list_adjudications(self, commit_key: str | None = None, limit: int = 50) -> list[ResubmitAdjudication]:
        """List old-commit-key resubmission adjudication evidence, newest first."""
        with self._lock:
            if commit_key:
                rows = self._conn.execute(
                    "SELECT * FROM resubmit_adjudications WHERE commit_key=? "
                    "ORDER BY adjudication_id DESC LIMIT ?",
                    (commit_key, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM resubmit_adjudications ORDER BY adjudication_id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                ResubmitAdjudication(
                    int(r["adjudication_id"]), str(r["commit_key"]), str(r["kettle_id"]),
                    int(r["prior_curve_version"]), str(r["prior_revision_token"]),
                    str(r["prior_status"]), str(r["decision"]),
                    None if r["new_curve_version"] is None else int(r["new_curve_version"]),
                    None if r["new_revision_token"] is None else str(r["new_revision_token"]),
                    str(r["batch_digest"]), str(r["reason"]), int(r["decided_ts"]),
                )
                for r in rows
            ]

    def get_stats(self) -> CheckpointStats:
        with self._lock:
            active = self.get_active_curve()
            cnt = lambda q: int(self._conn.execute(q).fetchone()[0])
            return CheckpointStats(
                active_version=active.version,
                total_curves=cnt("SELECT COUNT(*) FROM autoclave_curves"),
                quarantined_curves=cnt("SELECT COUNT(*) FROM autoclave_curves WHERE status='quarantined'"),
                snapshot_count=cnt("SELECT COUNT(*) FROM strength_snapshots"),
                commit_log_count=cnt("SELECT COUNT(*) FROM kettle_commit_log"),
                flagged_rack_count=cnt("SELECT COUNT(*) FROM flagged_racks"),
                adjudication_count=cnt("SELECT COUNT(*) FROM resubmit_adjudications"),
            )

"""Five-mode parity fuzzer, concurrent rollback dirty-state replay, and memory bench."""

from __future__ import annotations

import math
import random
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

from ..cure_weights.contracts import DecayScheduleConfig
from ..cure_weights.service import CureWeightOptimizer
from ..kettle_merge.contracts import ShardAccumulator
from ..kettle_merge.service import DeterministicKettleReducer
from ..mpa_reconcile.service import MpaReconciliationService
from ..rack_intake.contracts import IntakeFilterPolicy, PileRackSample
from ..rack_intake.service import RackIntakePipeline
from ..slurry_norm.service import SlurryNormalizer
from ..steam_judge.service import SteamQualityJudge
from ..yard_ckpt.contracts import OptimisticLockConflict
from ..yard_ckpt.service import YardCheckpointStore
from .contracts import (
    FaultReplayResult,
    FiveModeParityResult,
    FuzzSuiteReport,
    MemoryBenchResult,
    RollbackStressResult,
)


class PileVerificationHarness:
    """Synthetic PHC curing generator and deterministic verification harness."""

    def __init__(self, seed: int = 1109) -> None:
        self._seed = int(seed)

    def generate_synthetic_kettle(
        self, pile_count: int = 48, empty_count: int = 6, future_count: int = 3,
        condensation_count: int = 2, sentinel_count: int = 1,
        base_ts: int = 1760000000, cutoff_ts: int = 1760004000,
        rpm_offset: float = 0.0, seed: int | None = None,
    ) -> list[PileRackSample]:
        """Generate realistic prestressed spun concrete pile autoclave curing samples."""
        rng = random.Random(self._seed if seed is None else seed)
        autoclaves = ("AC-01", "AC-02", "AC-03", "AC-04")
        records: list[PileRackSample] = []

        for idx in range(pile_count):
            ac_id = autoclaves[idx % len(autoclaves)]
            slot = f"R{(idx // 8) + 1:02d}-C{(idx % 8) + 1:02d}"
            wb = round(rng.uniform(0.25, 0.34), 4)
            silica = round(rng.uniform(19.0, 31.0), 3)
            rpm = round(rng.uniform(580.0, 820.0) + rpm_offset, 3)
            pressure = round(rng.uniform(0.92, 1.22), 4)
            sat_temp = 179.88 + 41.2 * math.log(pressure + 0.101325)
            soak_temp = round(sat_temp - rng.uniform(0.5, 4.0), 3)
            soak_hours = round(rng.uniform(6.5, 9.8), 3)
            mass_kg = round(rng.uniform(2100.0, 3800.0), 2)
            strength = (
                73.5 - 135.0 * (wb - 0.29) + 0.62 * (silica - 24.0)
                + 0.022 * ((rpm - rpm_offset) - 700.0) + 24.0 * (pressure - 1.05)
                + 0.42 * (soak_temp - 182.0) + 1.65 * (soak_hours - 8.0) + rng.uniform(-1.4, 1.4)
            )
            if idx < condensation_count:
                soak_temp = round(sat_temp - 26.5, 3)
                strength -= 21.0
            elif idx < condensation_count + sentinel_count:
                pressure = -999.0
            records.append(PileRackSample(
                ac_id, slot, wb, silica, rpm, pressure, soak_temp, soak_hours,
                round(max(25.0, strength), 4), mass_kg, False, base_ts + idx * 45,
            ))

        for e_idx in range(empty_count):
            records.append(PileRackSample(
                autoclaves[e_idx % len(autoclaves)], f"EMPTY-{e_idx + 1:02d}",
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, base_ts + e_idx * 30,
            ))
        for f_idx in range(future_count):
            records.append(PileRackSample(
                autoclaves[f_idx % len(autoclaves)], f"FUT-{f_idx + 1:02d}",
                0.28, 25.0, 720.0 + rpm_offset, 1.10, 184.0, 8.5, 96.0, 3100.0,
                False, cutoff_ts + 600 + f_idx * 120,
            ))
        return records

    def run_five_mode_parity(self, pile_count: int = 44, seed: int | None = None) -> FiveModeParityResult:
        """Verify bit-exact equivalence across 5 batching, shuffling, and sharding modes."""
        cutoff_ts = 1760004000
        samples = self.generate_synthetic_kettle(
            pile_count=pile_count, empty_count=5, future_count=3,
            condensation_count=2, sentinel_count=1, cutoff_ts=cutoff_ts, seed=seed,
        )
        store = YardCheckpointStore(":memory:")
        try:
            curve = store.get_active_curve()
            intake = RackIntakePipeline()
            normalizer = SlurryNormalizer(checkpoint_store=store)
            reducer = DeterministicKettleReducer()
            optimizer = CureWeightOptimizer(DecayScheduleConfig())
            judge = SteamQualityJudge()

            rng = random.Random((self._seed if seed is None else seed) + 77)
            shuffled = list(samples)
            rng.shuffle(shuffled)
            shuffled.append(intake.build_empty_pad("AC-04", 999, cutoff_ts - 10))

            mode_specs = (
                ("single_pile", samples, 1, False, False),
                ("micro_batch", samples, 7, True, False),
                ("full_kettle", samples, max(1, len(samples)), False, False),
                ("shuffled_arrival", shuffled, 5, True, False),
                ("rack_sharded", shuffled, 4, False, True),
            )
            results = {}
            for name, data, bsize, pad_tail, sharded in mode_specs:
                policy = IntakeFilterPolicy(cutoff_ts=cutoff_ts, micro_batch_size=bsize, pad_tail_with_empty=pad_tail)
                batches, _ = intake.ingest_and_slice(data, policy=policy, shard_by_autoclave=sharded)
                norm_batches = [normalizer.normalize_batch(b, curve=curve) for b in batches]
                screen = judge.screen_racks([v for nb in norm_batches for v in nb.vectors], curve)
                reduce_fn = reducer.reduce_sharded_by_autoclave if sharded else reducer.reduce_batches
                merged = reduce_fn(norm_batches, curve.weights, curve.bias_mpa, sample_weights=screen.sample_weights)
                results[name] = (merged, optimizer.propose_update(curve, merged))

            ref_merged, ref_prop = results["full_kettle"]
            max_grad = max_weight = max_bias = max_rmse = 0.0
            all_exact = True
            for merged, prop in results.values():
                parity = reducer.compare_parity(ref_merged, merged, tol=0.0)
                max_grad = max(max_grad, parity.max_grad_diff, parity.bias_grad_diff)
                max_rmse = max(max_rmse, parity.rmse_diff)
                w_diff = max(abs(a - b) for a, b in zip(ref_prop.new_weights, prop.new_weights))
                b_diff = abs(ref_prop.new_bias_mpa - prop.new_bias_mpa)
                max_weight = max(max_weight, w_diff)
                max_bias = max(max_bias, b_diff)
                if not parity.is_exact or w_diff > 0.0 or b_diff > 0.0:
                    all_exact = False

            return FiveModeParityResult(
                all_exact, tuple(s[0] for s in mode_specs), ref_merged.valid_count,
                ref_merged.empty_count, max_grad, max_weight, max_bias, max_rmse,
                ref_merged.canonical_digest, round(ref_merged.rmse_mpa, 6),
            )
        finally:
            store.close()

    def run_fault_replay(self, db_path: str | Path | None = None) -> FaultReplayResult:
        """Replay optimistic lock race, idempotent commit, kettle hold, and rollback quarantine."""
        tmp_ctx = tempfile.TemporaryDirectory() if db_path is None else None
        resolved_db = Path(tmp_ctx.name) / "fault_replay.sqlite3" if tmp_ctx else Path(db_path)  # type: ignore[arg-type]
        store = YardCheckpointStore(resolved_db)
        try:
            svc = MpaReconciliationService(store)
            cutoff_ts = 1760004000
            clean_a = self.generate_synthetic_kettle(24, 3, 2, 0, 0, cutoff_ts=cutoff_ts, seed=11091)
            clean_b = self.generate_synthetic_kettle(24, 2, 1, 0, 0, cutoff_ts=cutoff_ts, seed=11092)
            pinned_v1 = store.get_active_curve()
            rep_a = svc.process_kettle_submission(
                commit_key="REPLAY-KTL-01", kettle_id="AC-01", records=clean_a, cutoff_ts=cutoff_ts,
                expected_version=pinned_v1.version, expected_revision_token=pinned_v1.revision_token,
            )

            optimistic_rejected = False
            try:
                svc.process_kettle_submission(
                    commit_key="REPLAY-KTL-RACE", kettle_id="AC-02", records=clean_b, cutoff_ts=cutoff_ts,
                    expected_version=pinned_v1.version, expected_revision_token=pinned_v1.revision_token,
                )
            except OptimisticLockConflict:
                optimistic_rejected = True

            replay_a = svc.process_kettle_submission(
                commit_key="REPLAY-KTL-01", kettle_id="AC-01", records=clean_a, cutoff_ts=cutoff_ts,
            )
            idempotent_ok = replay_a.was_replay and replay_a.curve_version == rep_a.curve_version

            anomalous = self.generate_synthetic_kettle(20, 2, 0, 12, 2, cutoff_ts=cutoff_ts, seed=11093)
            held_rep = svc.process_kettle_submission(
                commit_key="REPLAY-KTL-HOLD", kettle_id="AC-03", records=anomalous, cutoff_ts=cutoff_ts,
            )
            anomalous_held = held_rep.status == "held" and held_rep.gate_action == "HOLD"

            svc.process_kettle_submission(
                commit_key="REPLAY-KTL-TO-ROLLBACK", kettle_id="AC-02", records=clean_b, cutoff_ts=cutoff_ts,
            )
            rb = store.rollback_to_version(target_version=rep_a.curve_version, reason="steam_fault_replay")

            clean_c = self.generate_synthetic_kettle(24, 2, 0, 0, 0, cutoff_ts=cutoff_ts, seed=11094)
            post_rb = svc.process_kettle_submission(
                commit_key="REPLAY-KTL-POST-RB", kettle_id="AC-04", records=clean_c, cutoff_ts=cutoff_ts,
            )
            active_final = store.get_active_curve()
            q_ok = all(
                (cv := store.get_curve_version(v)) is not None and cv.status == "quarantined"
                for v in rb.quarantined_versions
            )
            all_passed = (
                optimistic_rejected and idempotent_ok and anomalous_held and bool(rb.quarantined_versions)
                and q_ok and post_rb.status == "committed" and active_final.parent_version == rep_a.curve_version
            )
            return FaultReplayResult(
                all_passed, optimistic_rejected, idempotent_ok, anomalous_held,
                rb.quarantined_versions, post_rb.curve_version, active_final.version,
            )
        finally:
            store.close()
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    def run_rollback_stress(self, cycles: int = 24, pile_count: int = 24, budget_ratio: float = 1.5) -> RollbackStressResult:
        """Stress rollback + adjudicated old-number resubmission against clean commits.

        Each cycle first resets the active curve to genesis, then commits a
        clean full kettle in one batch (baseline), rolls the curve back, and
        retries the same commit_key as shuffled micro-batches, triggering an
        adjudicated resubmission. Baseline and resubmission therefore derive
        from the identical pinned curve state, so the resubmitted curve
        weights must be bit-identical to the clean full-kettle commit, and
        the resubmission's per-call elapsed time and tracemalloc peak must
        stay within ``budget_ratio`` of the clean commit baseline.
        """
        total_cycles = max(1, int(cycles))
        store = YardCheckpointStore(":memory:")
        try:
            svc = MpaReconciliationService(store)
            cutoff_ts = 1760004000
            clean_times: list[float] = []
            resubmit_times: list[float] = []
            clean_peak_kb = 0.0
            resubmit_peak_kb = 0.0
            resubmitted = 0
            max_weight_diff = 0.0
            max_bias_diff = 0.0
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            try:
                for idx in range(total_cycles):
                    # Reset to genesis so baseline and resubmission share the
                    # exact same pinned curve state within this cycle.
                    if store.get_active_curve().version != 1:
                        store.rollback_to_version(target_version=1, reason="rollback_stress_reset")
                    records = self.generate_synthetic_kettle(
                        pile_count, 2, 0, 0, 0, cutoff_ts=cutoff_ts, seed=self._seed + 9100 + idx,
                    )
                    # Baseline: clean full-kettle commit of the original order.
                    tracemalloc.reset_peak()
                    t0 = time.perf_counter()
                    svc.process_kettle_submission(
                        commit_key=f"STRESS-RB-{idx}", kettle_id="AC-02",
                        records=records, cutoff_ts=cutoff_ts,
                        micro_batch_size=max(1, len(records)),
                    )
                    clean_times.append(time.perf_counter() - t0)
                    clean_peak_kb = max(clean_peak_kb, tracemalloc.get_traced_memory()[1] / 1024.0)
                    clean_curve = store.get_active_curve()

                    # Stress: roll the curve back, then retry the same order as
                    # shuffled micro-batches (adjudicated resubmission).
                    store.rollback_to_version(target_version=1, reason="rollback_stress")
                    rng = random.Random(self._seed + 7331 + idx)
                    shuffled = list(records)
                    rng.shuffle(shuffled)
                    tracemalloc.reset_peak()
                    t0 = time.perf_counter()
                    re_rep = svc.process_kettle_submission(
                        commit_key=f"STRESS-RB-{idx}", kettle_id="AC-02",
                        records=shuffled, cutoff_ts=cutoff_ts, micro_batch_size=5,
                    )
                    resubmit_times.append(time.perf_counter() - t0)
                    resubmit_peak_kb = max(resubmit_peak_kb, tracemalloc.get_traced_memory()[1] / 1024.0)
                    if re_rep.status == "resubmitted":
                        resubmitted += 1
                    resubmit_curve = store.get_active_curve()
                    w_diff = max(abs(a - b) for a, b in zip(clean_curve.weights, resubmit_curve.weights))
                    b_diff = abs(clean_curve.bias_mpa - resubmit_curve.bias_mpa)
                    max_weight_diff = max(max_weight_diff, w_diff)
                    max_bias_diff = max(max_bias_diff, b_diff)
            finally:
                if not was_tracing:
                    tracemalloc.stop()

            clean_median_ms = statistics.median(clean_times) * 1000.0
            resubmit_median_ms = statistics.median(resubmit_times) * 1000.0
            time_ratio = resubmit_median_ms / clean_median_ms if clean_median_ms > 0.0 else 1.0
            memory_ratio = resubmit_peak_kb / clean_peak_kb if clean_peak_kb > 0.0 else 1.0
            parity_exact = max_weight_diff == 0.0 and max_bias_diff == 0.0
            within_budget = time_ratio <= budget_ratio and memory_ratio <= budget_ratio
            return RollbackStressResult(
                total_cycles, max(1, int(pile_count)), resubmitted,
                round(clean_median_ms, 4), round(resubmit_median_ms, 4), round(time_ratio, 4),
                round(clean_peak_kb, 2), round(resubmit_peak_kb, 2), round(memory_ratio, 4),
                max_weight_diff, max_bias_diff, parity_exact, float(budget_ratio), within_budget,
            )
        finally:
            store.close()

    def run_memory_bench(self, items: int = 600, batches: int = 30) -> MemoryBenchResult:
        """Stream items across batches in bounded O(1) accumulator memory under tracemalloc."""
        total_items = max(1, int(items))
        per_batch = max(1, (total_items + max(1, int(batches)) - 1) // max(1, int(batches)))
        store = YardCheckpointStore(":memory:")
        try:
            curve = store.get_active_curve()
            intake, normalizer, reducer = RackIntakePipeline(), SlurryNormalizer(store), DeterministicKettleReducer()
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()

            acc = ShardAccumulator.zero(len(curve.weights))
            emitted = b_idx = 0
            while emitted < total_items:
                chunk_size = min(per_batch, total_items - emitted)
                chunk = self.generate_synthetic_kettle(
                    chunk_size, 2, 0, 0, 0, base_ts=1760000000 + b_idx * 5000,
                    cutoff_ts=1769999999, seed=self._seed + b_idx,
                )
                mbs, _ = intake.ingest_and_slice(chunk, policy=IntakeFilterPolicy(micro_batch_size=chunk_size + 2))
                for mb in mbs:
                    nb = normalizer.normalize_batch(mb, curve=curve)
                    acc = reducer.merge_two(acc, reducer.accumulate_batch(nb, curve.weights, curve.bias_mpa))
                emitted += chunk_size
                b_idx += 1

            merged = reducer.finalize(acc)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            cur_b, peak_b = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            peak_kb = peak_b / 1024.0
            throughput = (merged.valid_count / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
            return MemoryBenchResult(
                total_items, b_idx, merged.valid_count, merged.empty_count,
                round(elapsed_ms, 3), round(throughput, 2), round(peak_kb, 2),
                round(cur_b / 1024.0, 2), peak_kb < max(2048.0, per_batch * 64.0), round(merged.rmse_mpa, 6),
            )
        finally:
            store.close()

    def run_full_verification(self, items: int = 300, batches: int = 15) -> FuzzSuiteReport:
        """Execute parity, fault-replay, and streaming memory benchmarks together."""
        return FuzzSuiteReport(
            self.run_five_mode_parity(),
            self.run_fault_replay(),
            self.run_memory_bench(items=items, batches=batches),
        )

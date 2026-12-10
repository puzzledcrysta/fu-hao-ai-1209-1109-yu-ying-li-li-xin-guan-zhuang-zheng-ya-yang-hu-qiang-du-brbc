"""Contracts for five-mode numerical parity, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FiveModeParityResult:
    """Parity outcome across single-pile, micro-batch, full-kettle, shuffled, and sharded runs."""

    all_exact: bool
    modes_checked: tuple[str, ...]
    valid_pile_count: int
    empty_rack_count: int
    max_grad_diff: float
    max_weight_diff: float
    max_bias_diff: float
    max_rmse_diff: float
    canonical_digest: str
    reference_rmse_mpa: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["modes_checked"] = list(self.modes_checked)
        return data


@dataclass(frozen=True)
class FaultReplayResult:
    """Outcome of optimistic-lock race, idempotent retry, rollback, and quarantine replay."""

    all_passed: bool
    optimistic_lock_rejected_stale: bool
    idempotent_replay_verified: bool
    anomalous_kettle_held: bool
    rollback_quarantined_versions: tuple[int, ...]
    post_rollback_clean_commit_version: int
    active_version_after_replay: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rollback_quarantined_versions"] = list(self.rollback_quarantined_versions)
        return data


@dataclass(frozen=True)
class MemoryBenchResult:
    """Streaming throughput and bounded-memory tracemalloc benchmark report."""

    items: int
    batches: int
    valid_processed: int
    empty_skipped: int
    elapsed_ms: float
    throughput_piles_per_sec: float
    peak_memory_kb: float
    current_memory_kb: float
    bounded_ok: bool
    rmse_mpa: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackStressResult:
    """Rollback stress benchmark comparing adjudicated resubmission with clean commits.

    Each cycle commits a clean full kettle (baseline), then commits, rolls back
    to genesis, and retries the same commit_key with shuffled micro-batches,
    triggering an adjudicated resubmission. The resubmitted curve weights must
    be bit-identical to the clean full-kettle commit, and the per-call elapsed
    time and tracemalloc peak must stay within ``budget_ratio`` of baseline.
    """

    cycles: int
    pile_count: int
    resubmitted_count: int
    clean_commit_median_ms: float
    resubmit_median_ms: float
    time_ratio: float
    clean_peak_kb: float
    resubmit_peak_kb: float
    memory_ratio: float
    max_weight_diff: float
    max_bias_diff: float
    parity_exact: bool
    budget_ratio: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FuzzSuiteReport:
    """Combined verification bundle spanning parity, fault-replay, and memory bench."""

    parity: FiveModeParityResult
    fault_replay: FaultReplayResult
    memory_bench: MemoryBenchResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "parity": self.parity.to_dict(),
            "fault_replay": self.fault_replay.to_dict(),
            "memory_bench": self.memory_bench.to_dict(),
        }

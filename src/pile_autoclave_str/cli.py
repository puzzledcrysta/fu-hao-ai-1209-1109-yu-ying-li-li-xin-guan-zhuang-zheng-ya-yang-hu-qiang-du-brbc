"""Command-line interface for autoclave curing strength modeling and diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .http_api import create_http_server
from .mpa_reconcile.service import MpaReconciliationService
from .pile_fuzz.service import PileVerificationHarness
from .yard_ckpt.service import YardCheckpointStore


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser with demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="pile_autoclave_str",
        description="Prestressed spun concrete pile autoclave curing strength aggregator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end kettle reconciliation and five-mode parity demo")
    p_demo.add_argument("--db-path", default=":memory:", help="SQLite WAL path (default: :memory:)")
    p_demo.add_argument("--pile-count", type=int, default=36, help="Number of synthetic active piles")

    p_bench = sub.add_parser("bench", help="Run streaming bounded-memory and throughput benchmark")
    p_bench.add_argument("--items", type=int, default=600, help="Total pile records to stream")
    p_bench.add_argument("--batches", type=int, default=30, help="Number of streaming micro-batches")

    p_fault = sub.add_parser("fault-replay", help="Replay lock conflicts, kettle holds, and rollback isolation")
    p_fault.add_argument("--db-path", default=None, help="Optional SQLite file path for replay")

    p_stress = sub.add_parser("rollback-stress", help="Stress rollback + adjudicated resubmission overhead")
    p_stress.add_argument("--cycles", type=int, default=24, help="Rollback/resubmit cycles (default: 24)")
    p_stress.add_argument("--pile-count", type=int, default=24, help="Piles per synthetic kettle (default: 24)")
    p_stress.add_argument("--budget", type=float, default=1.5, help="Max allowed time/memory growth ratio (default: 1.5)")

    p_serve = sub.add_parser("serve", help="Start standard-library HTTP API server")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=18488, help="Bind port (default: 18488)")
    p_serve.add_argument("--db-path", default=None, help="Optional SQLite WAL database path")

    return parser


def run_demo(db_path: str = ":memory:", pile_count: int = 36) -> dict[str, object]:
    """Execute a complete synthetic autoclave curing batch commit and five-mode check."""
    harness = PileVerificationHarness(seed=1109)
    cutoff_ts = 1760004000
    samples = harness.generate_synthetic_kettle(
        pile_count=pile_count,
        empty_count=4,
        future_count=2,
        condensation_count=1,
        sentinel_count=1,
        cutoff_ts=cutoff_ts,
    )
    store = YardCheckpointStore(db_path)
    try:
        reconciler = MpaReconciliationService(store)
        commit_report = reconciler.process_kettle_submission(
            commit_key="DEMO-KTL-001",
            kettle_id="AC-01",
            records=samples,
            cutoff_ts=cutoff_ts,
            micro_batch_size=8,
            pad_tail_with_empty=True,
        )
        overview = reconciler.build_reconcile_overview(limit=5)
    finally:
        store.close()

    parity = harness.run_five_mode_parity(pile_count=pile_count)
    return {
        "command": "demo",
        "commit_report": commit_report.to_dict(),
        "reconcile_overview": overview.to_dict(),
        "five_mode_parity": parity.to_dict(),
    }


def run_bench(items: int = 600, batches: int = 30) -> dict[str, object]:
    """Run streaming memory benchmark and return JSON-serializable report."""
    harness = PileVerificationHarness(seed=1109)
    result = harness.run_memory_bench(items=items, batches=batches)
    return {
        "command": "bench",
        "result": result.to_dict(),
    }


def run_fault_replay(db_path: str | None = None) -> dict[str, object]:
    """Execute concurrent optimistic lock, idempotency, and rollback quarantine replay."""
    harness = PileVerificationHarness(seed=1109)
    result = harness.run_fault_replay(db_path=db_path)
    return {
        "command": "fault-replay",
        "result": result.to_dict(),
    }


def run_rollback_stress(cycles: int = 24, pile_count: int = 24, budget_ratio: float = 1.5) -> dict[str, object]:
    """Benchmark adjudicated resubmission overhead against clean full-kettle commits."""
    harness = PileVerificationHarness(seed=1109)
    result = harness.run_rollback_stress(cycles=cycles, pile_count=pile_count, budget_ratio=budget_ratio)
    return {
        "command": "rollback-stress",
        "result": result.to_dict(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `python3 -m pile_autoclave_str.cli`."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo(db_path=args.db_path, pile_count=args.pile_count)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        parity_ok = bool(payload["five_mode_parity"]["all_exact"])  # type: ignore[index]
        return 0 if parity_ok else 1

    if args.command == "bench":
        payload = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        bounded = bool(payload["result"]["bounded_ok"])  # type: ignore[index]
        return 0 if bounded else 1

    if args.command == "fault-replay":
        payload = run_fault_replay(db_path=args.db_path)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        passed = bool(payload["result"]["all_passed"])  # type: ignore[index]
        return 0 if passed else 1

    if args.command == "rollback-stress":
        payload = run_rollback_stress(cycles=args.cycles, pile_count=args.pile_count, budget_ratio=args.budget)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        result = payload["result"]  # type: ignore[index]
        ok = bool(result["within_budget"]) and bool(result["parity_exact"])  # type: ignore[index]
        return 0 if ok else 1

    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db_path)
        bound_host, bound_port = server.server_address[:2]
        print(
            json.dumps(
                {"status": "listening", "host": bound_host, "port": bound_port},
                ensure_ascii=False,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.app.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())

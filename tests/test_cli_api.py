"""Unit and lightweight smoke tests for CLI commands and stdlib HTTP API."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from pile_autoclave_str.cli import main as cli_main
from pile_autoclave_str.http_api import PileHttpApplication, create_http_server
from pile_autoclave_str.pile_fuzz import PileVerificationHarness


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.app = PileHttpApplication(":memory:")
        self.harness = PileVerificationHarness(seed=1109)

    def tearDown(self) -> None:
        self.app.close()

    def test_dispatch_healthz_and_routes(self) -> None:
        code, health = self.app.dispatch("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_curve_version"], 1)

        code_r, routes = self.app.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/pile/kettles", paths)
        self.assertIn("/api/pile/curves", paths)
        self.assertIn("/api/pile/rollback", paths)
        self.assertIn("/api/pile/reconcile", paths)

    def test_dispatch_kettle_commit_curves_and_reconcile_flow(self) -> None:
        cutoff_ts = 1760004000
        samples = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=2, future_count=2, condensation_count=1, sentinel_count=0,
            cutoff_ts=cutoff_ts,
        )
        body = json.dumps(
            {
                "commit_key": "API-KTL-01",
                "kettle_id": "AC-01",
                "cutoff_ts": cutoff_ts,
                "micro_batch_size": 6,
                "records": [s.to_dict() for s in samples],
            }
        ).encode("utf-8")

        code, resp = self.app.dispatch("POST", "/api/pile/kettles", body)
        self.assertEqual(code, 200)
        self.assertEqual(resp["status"], "committed")
        self.assertEqual(resp["curve_version"], 2)
        self.assertTrue(resp["parity"]["parity_exact"])

        code_c, curves = self.app.dispatch("GET", "/api/pile/curves")
        self.assertEqual(code_c, 200)
        self.assertEqual(curves["active_version"], 2)
        self.assertEqual(curves["count"], 2)

        code_rec, overview = self.app.dispatch("GET", "/api/pile/reconcile?limit=5")
        self.assertEqual(code_rec, 200)
        self.assertEqual(overview["recent_snapshot_count"], 1)
        self.assertEqual(overview["max_parity_diff"], 0.0)

    def test_dispatch_rollback_and_conflict_status_codes(self) -> None:
        samples = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=1, future_count=0, condensation_count=0, sentinel_count=0,
        )
        v1 = self.app.store.get_active_curve()
        req1 = json.dumps(
            {
                "commit_key": "API-RB-01",
                "kettle_id": "AC-01",
                "expected_version": v1.version,
                "expected_revision_token": v1.revision_token,
                "records": [s.to_dict() for s in samples],
            }
        ).encode("utf-8")
        c1, _ = self.app.dispatch("POST", "/api/pile/kettles", req1)
        self.assertEqual(c1, 200)

        stale_req = json.dumps(
            {
                "commit_key": "API-RB-STALE",
                "kettle_id": "AC-02",
                "expected_version": v1.version,
                "expected_revision_token": v1.revision_token,
                "records": [s.to_dict() for s in samples],
            }
        ).encode("utf-8")
        c_conflict, _ = self.app.dispatch("POST", "/api/pile/kettles", stale_req)
        self.assertEqual(c_conflict, 409)

        rb_body = json.dumps({"target_version": 1, "reason": "api_test_rollback"}).encode("utf-8")
        c_rb, rb_resp = self.app.dispatch("POST", "/api/pile/rollback", rb_body)
        self.assertEqual(c_rb, 200)
        self.assertEqual(rb_resp["rolled_back_to"], 1)
        self.assertEqual(rb_resp["quarantined_versions"], [2])

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
                self.assertEqual(payload["service"], "pile_autoclave_str")
        finally:
            server.shutdown()
            server.server_close()
            server.app.close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_fault_replay_exit_zero(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo", "--pile-count", "24"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["five_mode_parity"]["all_exact"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = cli_main(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        fault_out = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_out["result"]["all_passed"])

    def test_cli_bench_exits_zero_and_reports_bounded_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "240", "--batches", "12"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["result"]["bounded_ok"])
        self.assertEqual(out["result"]["valid_processed"], 240)


if __name__ == "__main__":
    unittest.main()

"""Standard-library ThreadingHTTPServer JSON API for autoclave curing strength modeling."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .mpa_reconcile.service import MpaReconciliationService
from .rack_intake.contracts import RackValidationError
from .yard_ckpt.contracts import IdempotencyConflictError, OptimisticLockConflict
from .yard_ckpt.service import YardCheckpointStore


ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active curing curve version"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/pile/kettles", "description": "Submit kettle micro-batch records for reconciliation and commit"},
    {"method": "GET", "path": "/api/pile/curves", "description": "List autoclave curing curve versions and statuses"},
    {"method": "POST", "path": "/api/pile/rollback", "description": "Atomically roll back active curve and quarantine newer versions"},
    {"method": "GET", "path": "/api/pile/reconcile", "description": "Retrieve recent MPa reconciliation snapshots and flagged racks"},
    {"method": "GET", "path": "/api/pile/adjudications", "description": "List old-commit-key resubmission adjudication evidence"},
)


class PileHttpApplication:
    """In-process request dispatcher backing the stdlib HTTP server and unit tests."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._store = YardCheckpointStore(db_path)
        self._reconcile = MpaReconciliationService(self._store)

    @property
    def store(self) -> YardCheckpointStore:
        return self._store

    @property
    def reconcile_service(self) -> MpaReconciliationService:
        return self._reconcile

    def close(self) -> None:
        self._store.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP verb and URL path directly to JSON handlers."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                return self._handle_healthz()
            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(ROUTES_CATALOG)}
            if verb == "GET" and path == "/api/pile/curves":
                return self._handle_list_curves(query)
            if verb == "GET" and path == "/api/pile/reconcile":
                return self._handle_reconcile_overview(query)
            if verb == "GET" and path == "/api/pile/adjudications":
                return self._handle_adjudications(query)
            if verb == "POST" and path == "/api/pile/kettles":
                payload = self._decode_json_body(body_bytes)
                return self._handle_submit_kettle(payload)
            if verb == "POST" and path == "/api/pile/rollback":
                payload = self._decode_json_body(body_bytes)
                return self._handle_rollback(payload)
            return int(HTTPStatus.NOT_FOUND), {"error": "not_found", "path": path, "method": verb}
        except (ValueError, KeyError, TypeError, RackValidationError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "bad_request", "detail": str(exc)}
        except (OptimisticLockConflict, IdempotencyConflictError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": "conflict", "detail": str(exc)}
        except Exception as exc:  # pragma: no cover - defensive fallback
            return int(HTTPStatus.INTERNAL_SERVER_ERROR), {"error": "internal_error", "detail": str(exc)}

    def _decode_json_body(self, body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            raise ValueError("Request body must be a JSON object")
        decoded = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("JSON payload must be an object")
        return decoded

    def _handle_healthz(self) -> tuple[int, dict[str, Any]]:
        active = self._store.get_active_curve()
        stats = self._store.get_stats()
        return int(HTTPStatus.OK), {
            "status": "ok",
            "service": "pile_autoclave_str",
            "active_curve_version": active.version,
            "revision_token": active.revision_token,
            "snapshot_count": stats.snapshot_count,
            "quarantined_curves": stats.quarantined_curves,
        }

    def _handle_list_curves(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        raw_flag = (query.get("include_quarantined") or ["true"])[0].strip().lower()
        include_q = raw_flag not in {"0", "false", "no"}
        curves = self._store.list_curves(include_quarantined=include_q)
        active = self._store.get_active_curve()
        return int(HTTPStatus.OK), {
            "active_version": active.version,
            "count": len(curves),
            "curves": [c.to_dict() for c in curves],
        }

    def _handle_reconcile_overview(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        limit_str = (query.get("limit") or ["20"])[0]
        limit = max(1, min(200, int(limit_str)))
        overview = self._reconcile.build_reconcile_overview(limit=limit)
        return int(HTTPStatus.OK), overview.to_dict()

    def _handle_adjudications(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        limit_str = (query.get("limit") or ["20"])[0]
        limit = max(1, min(200, int(limit_str)))
        raw_key = (query.get("commit_key") or [""])[0].strip()
        commit_key = raw_key or None
        adjudications = self._store.list_adjudications(commit_key=commit_key, limit=limit)
        return int(HTTPStatus.OK), {
            "count": len(adjudications),
            "adjudications": [a.to_dict() for a in adjudications],
        }

    def _handle_submit_kettle(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        commit_key = str(payload.get("commit_key", "")).strip()
        kettle_id = str(payload.get("kettle_id", "")).strip()
        records = payload.get("records")
        if not commit_key or not kettle_id:
            raise ValueError("commit_key and kettle_id are required")
        if not isinstance(records, list) or not records:
            raise ValueError("records must be a non-empty list")

        cutoff_ts = None if payload.get("cutoff_ts") is None else int(payload["cutoff_ts"])
        micro_batch_size = int(payload.get("micro_batch_size", 8))
        pad_tail = bool(payload.get("pad_tail_with_empty", False))
        expected_ver = None if payload.get("expected_version") is None else int(payload["expected_version"])
        expected_tok = (
            None if payload.get("expected_revision_token") is None else str(payload["expected_revision_token"])
        )

        report = self._reconcile.process_kettle_submission(
            commit_key=commit_key,
            kettle_id=kettle_id,
            records=records,
            cutoff_ts=cutoff_ts,
            micro_batch_size=micro_batch_size,
            pad_tail_with_empty=pad_tail,
            expected_version=expected_ver,
            expected_revision_token=expected_tok,
        )
        return int(HTTPStatus.OK), report.to_dict()

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "target_version" not in payload:
            raise ValueError("target_version is required")
        target_version = int(payload["target_version"])
        reason = str(payload.get("reason", "api_rollback")).strip() or "api_rollback"
        receipt = self._store.rollback_to_version(target_version=target_version, reason=reason)
        return int(HTTPStatus.OK), {
            "rolled_back_to": receipt.rolled_back_to,
            "quarantined_versions": list(receipt.quarantined_versions),
            "active_revision_token": receipt.active_revision_token,
            "reason": receipt.reason,
        }


class PileThreadingServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a PileHttpApplication instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        app: PileHttpApplication,
    ) -> None:
        self.app = app
        super().__init__(server_address, _PileRequestHandler)


class _PileRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _serve(self, method: str) -> None:
        content_len = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(content_len) if content_len > 0 else b""
        server: PileThreadingServer = self.server  # type: ignore[assignment]
        status_code, response_obj = server.app.dispatch(method, self.path, body)
        encoded = json.dumps(response_obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        self._serve("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._serve("POST")


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18488,
    db_path: str | Path | None = None,
) -> PileThreadingServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    resolved_db = db_path if db_path is not None else os.environ.get("PILE_DB_PATH", ":memory:")
    app = PileHttpApplication(db_path=resolved_db)
    return PileThreadingServer((host, int(port)), app)

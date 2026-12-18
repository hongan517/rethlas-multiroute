from __future__ import annotations

import json
import os
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rethlas_step5.modes import ExternalActionBlocked, ModeGuard
from rethlas_step5.protocol import (
    WorkerClient,
    WorkerError,
    _WORKER_OPERATIONS,
    extract_json_object,
    validate_reasoning_response,
)


REAL_WORKER_TESTS_ENABLED = os.environ.get("RETHLAS_ALLOW_REAL_WORKER_TESTS") == "1"
requires_real_worker = unittest.skipUnless(
    REAL_WORKER_TESTS_ENABLED,
    "real WSL worker/publish test requires RETHLAS_ALLOW_REAL_WORKER_TESTS=1",
)


class ProtocolTests(unittest.TestCase):
    def test_extract_json_from_markdown_code_fence(self) -> None:
        payload = extract_json_object('```json\n{"branch": "B", "x": 1}\n```')
        self.assertEqual(payload["branch"], "B")
        self.assertEqual(payload["x"], 1)

    def test_reasoning_response_requires_all_contract_fields(self) -> None:
        valid = {
            "branch": "B",
            "current_conclusion": "candidate proof",
            "proof_or_counterexample": "detailed text",
            "dependencies": [],
            "unresolved_gaps": [],
            "next_step": "assemble draft",
        }
        self.assertEqual(validate_reasoning_response(valid)["branch"], "B")
        invalid = dict(valid)
        del invalid["unresolved_gaps"]
        with self.assertRaises(ValueError):
            validate_reasoning_response(invalid)

    def _request_worker(self, guard: ModeGuard) -> WorkerClient:
        worker = object.__new__(WorkerClient)
        worker._closed = False
        worker._lock = threading.Lock()
        worker.guard = guard
        worker.proc = Mock()
        worker.proc.stdin = Mock()
        worker._read_message = Mock(return_value={"id": "request-1", "ok": True, "result": {"accepted": True}})
        return worker

    def test_request_default_denies_unknown_worker_op_before_io(self) -> None:
        worker = self._request_worker(ModeGuard("strict"))
        with patch("rethlas_step5.protocol.uuid.uuid4", return_value=Mock(hex="request-1")):
            with self.assertRaises(ExternalActionBlocked):
                worker.request("run_shell")
        worker.proc.stdin.write.assert_not_called()
        worker._read_message.assert_not_called()

    def test_request_enforces_verify_and_publish_capabilities_directly(self) -> None:
        for op in ("verify_proof", "publish_verified"):
            with self.subTest(op=op):
                worker = self._request_worker(ModeGuard("explore", step5_enabled=True))
                with patch("rethlas_step5.protocol.uuid.uuid4", return_value=Mock(hex="request-1")):
                    with self.assertRaises(ExternalActionBlocked):
                        worker.request(op)
                worker.proc.stdin.write.assert_not_called()
                worker._read_message.assert_not_called()

    def test_request_replay_denies_every_known_worker_op_before_io(self) -> None:
        for op in sorted(_WORKER_OPERATIONS):
            with self.subTest(op=op):
                worker = self._request_worker(ModeGuard("replay"))
                with patch("rethlas_step5.protocol.uuid.uuid4", return_value=Mock(hex="request-1")):
                    with self.assertRaises(ExternalActionBlocked):
                        worker.request(op)
                worker.proc.stdin.write.assert_not_called()
                worker.proc.stdin.flush.assert_not_called()
                worker._read_message.assert_not_called()

    def test_request_authorizes_every_known_worker_op(self) -> None:
        for op in ("load_problem", "memory_tool", "write_blueprint", "artifact_status", "shutdown"):
            with self.subTest(op=op):
                worker = self._request_worker(ModeGuard("explore", step5_enabled=True))
                with patch("rethlas_step5.protocol.uuid.uuid4", return_value=Mock(hex="request-1")):
                    self.assertEqual(worker.request(op), {"accepted": True})
                worker.proc.stdin.write.assert_called_once()
                self.assertEqual(worker.guard.attempts[-1]["allowed"], True)

    def test_request_requires_boolean_true_ok(self) -> None:
        for payload in (
            {"id": "request-1", "ok": True, "result": {"accepted": True}},
            {"id": "request-1", "ok": False, "result": {"accepted": True}},
            {"id": "request-1", "ok": "true", "result": {"accepted": True}},
            {"id": "request-1", "ok": 1, "result": {"accepted": True}},
            {"id": "request-1", "result": {"accepted": True}},
        ):
            with self.subTest(payload=payload):
                worker = self._request_worker(ModeGuard("explore", step5_enabled=True))
                worker._read_message.return_value = payload
                with patch("rethlas_step5.protocol.uuid.uuid4", return_value=Mock(hex="request-1")):
                    if payload.get("ok") is True:
                        self.assertEqual(worker.request("load_problem", problem_id="P1"), {"accepted": True})
                    else:
                        with self.assertRaises(WorkerError):
                            worker.request("load_problem", problem_id="P1")

    def test_request_malformed_error_and_result_raise_worker_error(self) -> None:
        payloads = (
            {"id": "request-1", "ok": False, "error": []},
            {"id": "request-1", "ok": False, "error": None},
            {"id": "request-1", "ok": True, "result": []},
            {"id": "request-1", "ok": True, "result": None},
            {"id": "request-1", "ok": True},
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                worker = self._request_worker(ModeGuard("explore", step5_enabled=True))
                worker._read_message.return_value = payload
                with patch("rethlas_step5.protocol.uuid.uuid4", return_value=Mock(hex="request-1")):
                    with self.assertRaises(WorkerError):
                        worker.request("load_problem", problem_id="P1")

    def test_worker_startup_requires_boolean_true_ready_ok(self) -> None:
        for ready in (
            {"event": "ready", "ok": True},
            {"event": "ready", "ok": False},
            {"event": "ready", "ok": "true"},
            {"event": "ready", "ok": 1},
            {"event": "ready"},
        ):
            with self.subTest(ready=ready), patch("rethlas_step5.protocol.subprocess.Popen"), patch(
                "rethlas_step5.protocol.threading.Thread"
            ), patch.object(WorkerClient, "_read_message", return_value=ready):
                if ready.get("ok") is True:
                    self.assertEqual(WorkerClient().ready, ready)
                else:
                    with self.assertRaises(WorkerError):
                        WorkerClient()

    @requires_real_worker
    def test_worker_client_artifact_and_publish_methods(self) -> None:
        import hashlib
        import shutil
        import uuid

        problem_id = f"step5_protocol_test_{uuid.uuid4().hex}"
        result_dir = Path(
            r"\\wsl.localhost\Ubuntu\srv\rethlas\agents\generation\results"
        ) / problem_id
        self.addCleanup(lambda: shutil.rmtree(result_dir, ignore_errors=True))
        with WorkerClient() as worker:
            content = "# Draft\n\n## statement\nx\n\n## proof\ny\n"
            artifact = worker.write_blueprint(problem_id, content)
            status = worker.artifact_status(problem_id)
            self.assertTrue(status["blueprint_exists"])
            self.assertFalse(status["verified_exists"])
            report = {
                "verdict": "correct",
                "verification_report": {"summary": "ok", "critical_errors": [], "gaps": []},
                "repair_hints": "",
            }
            published = worker.publish_verified(
                problem_id,
                report,
                hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "report1",
            )
            self.assertTrue((result_dir / "blueprint_verified.md").is_file())
            self.assertEqual(published["sha256"], artifact["sha256"])

    def test_worker_client_verify_aligns_http_and_process_timeouts(self) -> None:
        worker = object.__new__(WorkerClient)
        with patch.object(worker, "request", return_value={"http_status": 200}) as request:
            result = worker.verify_proof("statement", "proof", timeout=930)
        self.assertEqual(result["http_status"], 200)
        request.assert_called_once_with(
            "verify_proof",
            statement="statement",
            proof="proof",
            http_timeout_seconds=930,
            timeout=960,
        )

    @requires_real_worker
    def test_worker_client_verify_rejects_empty_statement(self) -> None:
        with WorkerClient() as worker:
            with self.assertRaises(WorkerError):
                worker.verify_proof("", "proof")

    @requires_real_worker
    def test_worker_client_starts_real_mcp_and_loads_problem(self) -> None:
        with WorkerClient() as worker:
            ready = worker.ready
            self.assertTrue(ready["ok"])
            self.assertIn("memory_search", ready["allowed_tools"])
            loaded = worker.load_problem("example")
            self.assertIn("finite group", loaded["statement"].lower())


if __name__ == "__main__":
    unittest.main()

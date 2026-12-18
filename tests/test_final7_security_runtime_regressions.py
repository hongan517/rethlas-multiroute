from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from rethlas_step5.dependencies import suggested_dependency_ids
from rethlas_step5.orchestrator import _probe_step5, main
from rethlas_step5.offline_pipeline import _manifest_for_view, build_offline_previews
from rethlas_step5.protocol import WorkerClient, WorkerError
from rethlas_step5.publication import strict_publication_gate


def valid_verification() -> dict:
    return {
        "http_status": 200,
        "proof_sha256": "a" * 64,
        "statement_sha256": "b" * 64,
        "report": {
            "verdict": "correct",
            "verification_report": {"critical_errors": [], "gaps": []},
        },
    }


class StrictPublicationBooleanTests(unittest.TestCase):
    def gate(self, **overrides) -> list[str]:
        kwargs = {
            "verification": valid_verification(),
            "final_review": {"approved": True, "issues": []},
            "final_review_proof_sha256": "a" * 64,
            "final_review_statement_sha256": "b" * 64,
            "current_proof_sha256": "a" * 64,
            "current_statement_sha256": "b" * 64,
            "proof_status": "unconditional",
            "is_original_claim": True,
            "negative_control_executed": True,
            "negative_control_rejected": True,
            "simulated": False,
        }
        kwargs.update(overrides)
        return strict_publication_gate(**kwargs)

    def test_publication_flags_require_real_booleans(self) -> None:
        invalid_values = ("false", "true", 1, 0, 1.0, 0.0, [], {}, None)
        for field in (
            "negative_control_executed",
            "negative_control_rejected",
            "is_original_claim",
            "simulated",
        ):
            for value in invalid_values:
                with self.subTest(field=field, value=value):
                    reasons = self.gate(**{field: value})
                    self.assertTrue(
                        any(field in reason and "boolean" in reason.lower() for reason in reasons),
                        reasons,
                    )

    def test_valid_boolean_flags_still_pass(self) -> None:
        self.assertEqual(self.gate(), [])
        self.assertEqual(
            self.gate(
                proof_status="conditional",
                is_original_claim=False,
                current_statement_sha256="c" * 64,
                final_review_statement_sha256="c" * 64,
                verification={**valid_verification(), "statement_sha256": "c" * 64},
            ),
            [],
        )


class ProbeStep5ValidationTests(unittest.TestCase):
    @staticmethod
    def valid_payload() -> dict:
        return {
            "ok": True,
            "http_status": 200,
            "model": "step-5",
            "content": "STEP5_API_OK",
            "finish_reason": "stop",
        }

    def test_probe_rejects_inconsistent_success_payloads_before_saving(self) -> None:
        cases = [
            ("http_500", {"http_status": 500}),
            ("http_bool", {"http_status": True}),
            ("http_float", {"http_status": 200.0}),
            ("http_string", {"http_status": "200"}),
            ("http_null", {"http_status": None}),
            ("http_missing", {"http_status": ...}),
            ("model_wrong", {"model": "wrong"}),
            ("model_empty", {"model": ""}),
            ("model_null", {"model": None}),
            ("model_missing", {"model": ...}),
            ("content_empty", {"content": ""}),
            ("content_whitespace", {"content": " \n\t"}),
            ("content_wrong", {"content": "STEP5_API_OK extra"}),
            ("content_null", {"content": None}),
            ("content_missing", {"content": ...}),
            ("finish_error", {"finish_reason": "error"}),
            ("finish_empty", {"finish_reason": ""}),
            ("finish_null", {"finish_reason": None}),
            ("finish_missing", {"finish_reason": ...}),
            ("ok_string", {"ok": "true"}),
            ("ok_integer", {"ok": 1}),
        ]
        for name, changes in cases:
            payload = self.valid_payload()
            for key, value in changes.items():
                if value is ...:
                    payload.pop(key, None)
                else:
                    payload[key] = value
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp, patch(
                "rethlas_step5.orchestrator.PROJECT_ROOT", Path(tmp)
            ), patch("rethlas_step5.orchestrator.Step5Client") as client:
                client.return_value.request.return_value = payload
                with self.assertRaises(RuntimeError):
                    _probe_step5()
                self.assertFalse((Path(tmp) / "runs").exists())

    def test_probe_cli_returns_nonzero_and_writes_no_artifact_for_invalid_success(self) -> None:
        payload = {
            "ok": True,
            "http_status": 500,
            "model": "wrong",
            "content": "",
            "finish_reason": "error",
        }
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.orchestrator.PROJECT_ROOT", Path(tmp)
        ), patch("rethlas_step5.orchestrator.Step5Client") as client, redirect_stdout(io.StringIO()) as output:
            client.return_value.request.return_value = payload
            self.assertEqual(main(["probe-step5"]), 2)
            self.assertFalse((Path(tmp) / "runs").exists())
        self.assertEqual(json.loads(output.getvalue())["status"], "step5_api_failed")

    def test_probe_saves_exact_valid_success(self) -> None:
        payload = self.valid_payload()
        expected = dict(payload)
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.orchestrator.PROJECT_ROOT", Path(tmp)
        ), patch("rethlas_step5.orchestrator.Step5Client") as client, redirect_stdout(io.StringIO()) as output:
            client.return_value.request.return_value = payload
            self.assertEqual(main(["probe-step5"]), 0)
            reported = json.loads(output.getvalue())
            saved = Path(reported["saved_to"])
            self.assertTrue(saved.is_file())
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8")), expected)


class WorkerStartupCleanupTests(unittest.TestCase):
    def run_startup_failure(
        self,
        *,
        ready: dict | None = None,
        read_error: WorkerError | None = None,
        wait_side_effect: list | None = None,
    ) -> tuple[Mock, Mock, list, list]:
        proc = Mock()
        proc.stdin = Mock()
        proc.stdout = Mock()
        proc.poll.return_value = None
        if wait_side_effect is not None:
            proc.wait.side_effect = wait_side_effect
        reader = Mock()
        clients: list[WorkerClient] = []
        log_handle = Mock()
        log_handle.closed = False
        log_handle.close.side_effect = lambda: setattr(log_handle, "closed", True)

        def read_message(client: WorkerClient, timeout: float) -> dict:
            clients.append(client)
            if read_error is not None:
                raise read_error
            assert ready is not None
            return ready

        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.protocol.subprocess.Popen", return_value=proc
        ), patch(
            "rethlas_step5.protocol.threading.Thread", return_value=reader
        ), patch(
            "rethlas_step5.protocol.open", return_value=log_handle, create=True
        ), patch.object(WorkerClient, "_read_message", autospec=True, side_effect=read_message):
            with self.assertRaises(WorkerError):
                WorkerClient(log_path=Path(tmp) / "worker.log")
        return proc, reader, clients, [log_handle]

    def assert_common_cleanup(self, proc: Mock, reader: Mock, clients: list, handles: list) -> None:
        self.assertEqual(len(clients), 1)
        self.assertIs(clients[0]._closed, True)
        proc.stdin.close.assert_called_once_with()
        proc.stdout.close.assert_called_once_with()
        self.assertEqual(len(handles), 1)
        self.assertTrue(handles[0].closed)
        handles[0].close.assert_called_once_with()
        reader.start.assert_called_once_with()
        reader.join.assert_called_once_with(timeout=5)

    def test_malformed_ready_terminates_waits_closes_and_joins(self) -> None:
        proc, reader, clients, handles = self.run_startup_failure(ready={"event": "ready", "ok": False})
        self.assert_common_cleanup(proc, reader, clients, handles)
        proc.terminate.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=5)
        proc.kill.assert_not_called()

    def test_readiness_exception_terminates_waits_closes_and_joins(self) -> None:
        proc, reader, clients, handles = self.run_startup_failure(
            read_error=WorkerError("timed out waiting for worker response")
        )
        self.assert_common_cleanup(proc, reader, clients, handles)
        proc.terminate.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=5)
        proc.kill.assert_not_called()

    def test_startup_cleanup_kills_after_terminate_wait_timeout(self) -> None:
        proc, reader, clients, handles = self.run_startup_failure(
            ready={"event": "wrong", "ok": True},
            wait_side_effect=[subprocess.TimeoutExpired("wsl.exe", 5), 0],
        )
        self.assert_common_cleanup(proc, reader, clients, handles)
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        self.assertEqual(proc.wait.call_count, 2)
        proc.wait.assert_any_call(timeout=5)


class DependencyClassificationTests(unittest.TestCase):
    @staticmethod
    def view(field: str, value: str) -> dict:
        dependencies = {
            "packet_suggested": [],
            "draft_declared": [],
            "body_references": [],
            "original_assumptions": [],
            "extra_assumptions": [],
        }
        dependencies[field] = [value]
        return {"problem_id": "P2", "dependencies": dependencies}

    def test_windows_path_like_declarations_fail_closed_in_both_fields(self) -> None:
        path_like_values = [
            "V1_04.",
            "V1_04..",
            "V1_04 ",
            "V1_04:stream",
            "V1_04::$DATA",
            "CON",
            "con",
            "CON.txt",
            "CON .txt",
            "CLOCK$",
            "CONIN$",
            "CONOUT$",
            "COM¹",
            "LPT²",
            "NUL",
            "COM1",
            "LPT1",
            "V1_04/V2_02",
            r"V1_04\V2_02",
            "  V1_04/V2_02  ",
            r"  V1_04\V2_02  ",
            "V1_04 / V2_02",
            r"V1_04 \ V2_02",
            "/V1_04",
            r"\V1_04",
            r"C:\V1_04",
            "C:V1_04",
            r"\\server\share\V1_04",
            ".",
            "..",
            "../V1_04",
            r"..\V1_04",
            "V1_04/../V2_02",
            "V1_04/.",
            r"V1_04\..",
            "V1_04\x00V2_02",
            "V1_04|V2_02",
            "V1_04?V2_02",
            "V1_04*V2_02",
            "V1_04<V2_02",
            "V1_04\t",
            "V1_04\n",
        ]
        for field in ("packet_suggested", "draft_declared"):
            for value in path_like_values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        suggested_dependency_ids([value], field=field)
                    with patch("rethlas_step5.offline_pipeline.load_evidence_record") as loader:
                        with self.assertRaises(ValueError):
                            _manifest_for_view(Path("unused"), self.view(field, value))
                        loader.assert_not_called()

    def test_and_or_prose_is_preserved_in_both_fields(self) -> None:
        prose = "Lemma 2.5 and/or 2.7"
        for field in ("packet_suggested", "draft_declared"):
            with self.subTest(field=field):
                self.assertEqual(suggested_dependency_ids([prose], field=field), [])
                view = self.view(field, prose)
                with patch("rethlas_step5.offline_pipeline.load_evidence_record") as loader:
                    manifest = _manifest_for_view(Path("unused"), view)
                loader.assert_not_called()
                self.assertEqual(manifest["dependencies"], [])
                self.assertTrue(manifest["ready_for_final_review"])
                self.assertTrue(manifest["ready_for_publication"])
                if field == "packet_suggested":
                    self.assertEqual(manifest["packet_suggested"], [prose])
                else:
                    self.assertEqual(view["dependencies"]["draft_declared"], [prose])

    def test_historical_prose_values_remain_accepted(self) -> None:
        prose_values = [
            "Lemma 2.5 and/or 2.7",
            "see V1_04 and V2_02 for details",
            r"Dirichlet 积分对 B_n、H_{i,n} 与 B_n\H_{i,n} 的可加性",
            "Critical Sobolev inequality with q=p+1=2d/(d-2), Hölder's inequality, and scaling of cutoff derivatives.",
            "Hölder 不等式，指数满足 1/q+1/2+1/d=1。",
            "V2_01: critical parabolic rescaling and exact dissipation invariance",
            "Cauchy-Schwarz and 2 sqrt(xy)<=x+y",
            "Sobolev inequality ||v||_q <= S||grad v||_2, Hölder, and the elementary power-difference estimate.",
        ]
        for field in ("packet_suggested", "draft_declared"):
            for value in prose_values:
                with self.subTest(field=field, value=value):
                    self.assertEqual(suggested_dependency_ids([value], field=field), [])

        history_path = (
            Path(__file__).resolve().parents[1]
            / "offline_runs"
            / "replay_20261217_final7_A"
            / "history_index.json"
        )
        history = json.loads(history_path.read_text(encoding="utf-8"))
        expected_categories = {
            "V1_01": "queue_final_review",
            "V1_02": "local_revision",
            "V1_03": "new_math_derivation",
            "V1_04": "local_revision",
            "V1_05": "reconcile_timeout",
            "V2_01": "queue_final_review",
            "V2_02": "local_revision",
            "V2_03": "new_math_derivation",
            "V3_01": "queue_final_review",
            "V3_02": "queue_final_review",
            "V3_03": "new_math_derivation",
            "V4_01": "local_revision",
            "V4_02": "new_math_derivation",
            "V4_03": "prepare_route_and_subproblems",
            "V4_04": "new_math_derivation",
            "V4_05": "local_revision",
            "V5_01": "queue_final_review",
            "V5_02": "new_math_derivation",
            "V5_03": "prepare_conditional_review",
            "V5_04": "reconcile_timeout",
            "V6_01": "repair_dependency_evidence",
            "V6_02": "local_revision",
            "V6_03": "recover_readable_draft_then_local_revision",
            "V6_04": "decompose_gap",
            "V7_01": "local_revision",
            "V7_02": "local_revision",
        }
        self.assertEqual(
            {view["problem_id"]: view["next_action"]["category"] for view in history["problems"]},
            expected_categories,
        )
        for view in history["problems"]:
            for field in ("packet_suggested", "draft_declared"):
                with self.subTest(problem_id=view["problem_id"], field=field):
                    suggested_dependency_ids(view["dependencies"][field], field=field)


class Final7QueueCompatibilityTests(unittest.TestCase):
    def test_final7_queue_categories_and_statuses_are_unchanged(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        history_path = project_root / "offline_runs" / "replay_20261217_final7_A" / "history_index.json"
        expected_queue_path = project_root / "offline_runs" / "offline_previews_20261217_final7_A" / "review_queue.json"
        expected_queue = json.loads(expected_queue_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "out"
            build_offline_previews(
                project_root,
                history_path,
                output_dir,
                output_root=Path(tmp),
            )
            actual_queue = json.loads((output_dir / "review_queue.json").read_text(encoding="utf-8"))
        expected = {
            item["problem_id"]: (item["category"], item["status"])
            for item in expected_queue["items"]
        }
        actual = {
            item["problem_id"]: (item["category"], item["status"])
            for item in actual_queue["items"]
        }
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()

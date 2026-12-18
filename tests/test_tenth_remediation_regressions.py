from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from rethlas_step5.auto import run_auto
from rethlas_step5.dependencies import build_dependency_manifest, suggested_dependency_ids, validate_dependency_manifest
from rethlas_step5.offline_pipeline import _manifest_for_view
from rethlas_step5.orchestrator import main
from rethlas_step5.protocol import WorkerClient, WorkerError
from rethlas_step5.publication import strict_publication_gate
from tests.test_auto_revisions import FakeCodex, FakeMemory, FakeRunner, FakeService, FakeWorker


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


class OneNegativeWorker(FakeWorker):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.publish_calls = 0

    def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
        self.verify_calls += 1
        verdict = "wrong" if self.verify_calls == 1 else "correct"
        return {
            "http_status": 200,
            "report": {
                "verdict": verdict,
                "verification_report": {
                    "critical_errors": ["negative control flaw"] if verdict == "wrong" else [],
                    "gaps": [],
                },
            },
        }

    def publish_verified(self, problem_id: str, verification: dict, proof_sha256: str, report_id: str) -> dict:
        self.publish_calls += 1
        return super().publish_verified(problem_id, verification, proof_sha256, report_id)


class PublicationNestedBooleanRegressionTests(unittest.TestCase):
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

    def test_nested_security_markers_require_exact_booleans_when_present(self) -> None:
        for field in ("simulated", "skipped", "budget_blocked"):
            for value in ("true", "false", 1, 0, 1.0, 0.0, None, [], {}):
                with self.subTest(field=field, value=value):
                    reasons = self.gate(final_review={"approved": True, "issues": [], field: value})
                    self.assertTrue(
                        any(f"final_review.{field}" in reason and "boolean" in reason.lower() for reason in reasons),
                        reasons,
                    )
            with self.subTest(field=field, value=False):
                self.assertEqual(self.gate(final_review={"approved": True, "issues": [], field: False}), [])
            with self.subTest(field=field, value=True):
                self.assertTrue(self.gate(final_review={"approved": True, "issues": [], field: True}))

    def test_malformed_publication_containers_return_blocking_reasons(self) -> None:
        cases = [
            ("verification_none", {"verification": None}),
            ("verification_list", {"verification": []}),
            ("verification_string", {"verification": "correct"}),
            ("verification_integer", {"verification": 1}),
            ("final_status_list", {"final_review": {"approved": True, "issues": [], "status": []}}),
            ("final_status_object", {"final_review": {"approved": True, "issues": [], "status": {}}}),
            ("proof_status_list", {"proof_status": []}),
            ("proof_status_object", {"proof_status": {}}),
        ]
        for name, overrides in cases:
            with self.subTest(case=name):
                reasons = self.gate(**overrides)
                self.assertTrue(reasons)

    def test_run_auto_never_publishes_type_confused_nested_final_review(self) -> None:
        cases = [
            ("simulated", "true"),
            ("simulated", 1),
            ("skipped", "true"),
            ("budget_blocked", 1),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)

                class MarkedCodex(FakeCodex):
                    def run(self, prompt: str, run_dir: Path) -> dict:
                        result = super().run(prompt, run_dir)
                        if run_dir.name == "codex_final_review":
                            review = json.loads(result["output"])
                            review[field] = value
                            result["output"] = json.dumps(review)
                        return result

                plan = {
                    "problem_id": "paper_P1",
                    "run_id": "R1",
                    "gpt_max": 7,
                    "step5_max": 100,
                    "max_auto_revisions": 3,
                    "negative_control": {"label": "bad", "proof": "bad"},
                }
                plan_path = root / "plan.json"
                plan_path.write_text(json.dumps(plan), encoding="utf-8")
                worker = OneNegativeWorker()
                with (
                    patch("rethlas_step5.auto.WorkerClient", return_value=worker),
                    patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                    patch("rethlas_step5.auto.Step5Runner", return_value=FakeRunner()),
                    patch("rethlas_step5.auto.CodexClient", MarkedCodex),
                    patch("rethlas_step5.auto.VerificationService", FakeService),
                ):
                    report = run_auto(root, plan_path)
                self.assertEqual(report["status"], "blocked", report.get("error"))
                self.assertIn("publication blocked", report["error"])
                self.assertEqual(worker.publish_calls, 0)
                self.assertIsNot(report["checks"].get("verified_blueprint_published"), True)


class DependencyWhitespaceRegressionTests(unittest.TestCase):
    PATH_LIKE_VALUES = (
        "V1_04: stream",
        "V1_04:stream data",
        "V1_04/V2_02 copy",
        "V1_04/V2_02 .",
        r"Program Files\V1_04",
        "Program Files/V1_04",
        "V1_04 .",
        "V1_04:stream name",
    )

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

    def test_whitespace_and_ads_declarations_fail_closed_in_both_fields(self) -> None:
        for field in ("packet_suggested", "draft_declared"):
            for value in self.PATH_LIKE_VALUES:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        suggested_dependency_ids([value], field=field)
                    with patch("rethlas_step5.offline_pipeline.load_evidence_record") as loader:
                        with self.assertRaises(ValueError):
                            _manifest_for_view(Path("unused"), self.view(field, value))
                        loader.assert_not_called()

    def test_and_or_prose_variants_remain_accepted(self) -> None:
        for value in ("and/or", "AND/OR", "and / or", "AND / OR", "Lemma 2.5 and / or 2.7"):
            for field in ("packet_suggested", "draft_declared"):
                with self.subTest(field=field, value=value):
                    self.assertEqual(suggested_dependency_ids([value], field=field), [])
                    with patch("rethlas_step5.offline_pipeline.load_evidence_record") as loader:
                        manifest = _manifest_for_view(Path("unused"), self.view(field, value))
                    loader.assert_not_called()
                    self.assertEqual(manifest["dependencies"], [])
                    self.assertIs(manifest["ready_for_final_review"], True)
                    self.assertIs(manifest["ready_for_publication"], True)

    def test_validator_rejects_forged_ready_manifest_with_path_like_suggestion(self) -> None:
        for value in self.PATH_LIKE_VALUES:
            with self.subTest(value=value):
                manifest = build_dependency_manifest(problem_id="P2", body_calls=[], evidence_index={})
                manifest["packet_suggested"] = [value]
                self.assertEqual(manifest["dependencies"], [])
                self.assertIs(manifest["ready_for_final_review"], True)
                self.assertIs(manifest["ready_for_publication"], True)
                self.assertFalse(validate_dependency_manifest(manifest))


class WorkerStartupExceptionRegressionTests(unittest.TestCase):
    @staticmethod
    def handles() -> tuple[Mock, Mock, Mock]:
        proc = Mock()
        proc.stdin = Mock()
        proc.stdout = Mock()
        proc.poll.return_value = None
        proc.wait.return_value = 0
        reader = Mock()
        log_handle = Mock()
        return proc, reader, log_handle

    def assert_common_cleanup(self, proc: Mock, reader: Mock, log_handle: Mock) -> None:
        proc.stdin.close.assert_called_once_with()
        proc.stdout.close.assert_called_once_with()
        log_handle.close.assert_called_once_with()
        reader.join.assert_called_once_with(timeout=5)

    def test_terminate_oserror_falls_back_to_kill_and_wait_without_masking(self) -> None:
        proc, reader, log_handle = self.handles()
        original = WorkerError("worker failed to become ready")
        proc.terminate.side_effect = OSError("terminate failed")
        proc.stdin.close.side_effect = OSError("stdin close failed")
        proc.stdout.close.side_effect = OSError("stdout close failed")
        log_handle.close.side_effect = OSError("log close failed")
        reader.join.side_effect = RuntimeError("reader join failed")
        clients: list[WorkerClient] = []

        def read_message(client: WorkerClient, timeout: float) -> dict:
            clients.append(client)
            raise original

        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.protocol.subprocess.Popen", return_value=proc
        ), patch(
            "rethlas_step5.protocol.threading.Thread", return_value=reader
        ), patch(
            "rethlas_step5.protocol.open", return_value=log_handle, create=True
        ), patch.object(WorkerClient, "_read_message", autospec=True, side_effect=read_message):
            with self.assertRaises(WorkerError) as caught:
                WorkerClient(log_path=Path(tmp) / "worker.log")

        self.assertIs(caught.exception, original)
        self.assertIs(clients[0]._closed, True)
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=5)
        self.assert_common_cleanup(proc, reader, log_handle)

    def test_reader_start_failure_cleans_up_process_streams_log_and_reader(self) -> None:
        proc, reader, log_handle = self.handles()
        original = RuntimeError("reader start failed")
        reader.start.side_effect = original
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.protocol.subprocess.Popen", return_value=proc
        ), patch(
            "rethlas_step5.protocol.threading.Thread", return_value=reader
        ), patch(
            "rethlas_step5.protocol.open", return_value=log_handle, create=True
        ), patch.object(WorkerClient, "_read_message") as read_message:
            with self.assertRaises(RuntimeError) as caught:
                WorkerClient(log_path=Path(tmp) / "worker.log")

        self.assertIs(caught.exception, original)
        read_message.assert_not_called()
        proc.terminate.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=5)
        self.assert_common_cleanup(proc, reader, log_handle)

    def test_thread_constructor_failure_cleans_up_allocated_process(self) -> None:
        proc, _, log_handle = self.handles()
        original = RuntimeError("thread constructor failed")
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.protocol.subprocess.Popen", return_value=proc
        ), patch(
            "rethlas_step5.protocol.threading.Thread", side_effect=original
        ), patch(
            "rethlas_step5.protocol.open", return_value=log_handle, create=True
        ):
            with self.assertRaises(RuntimeError) as caught:
                WorkerClient(log_path=Path(tmp) / "worker.log")

        self.assertIs(caught.exception, original)
        proc.terminate.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=5)
        proc.stdin.close.assert_called_once_with()
        proc.stdout.close.assert_called_once_with()
        log_handle.close.assert_called_once_with()

    def test_popen_failure_closes_log_without_masking_original_exception(self) -> None:
        _, reader, log_handle = self.handles()
        original = OSError("spawn failed")
        log_handle.close.side_effect = OSError("log close failed")
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.protocol.subprocess.Popen", side_effect=original
        ), patch(
            "rethlas_step5.protocol.threading.Thread", return_value=reader
        ) as thread_constructor, patch(
            "rethlas_step5.protocol.open", return_value=log_handle, create=True
        ):
            with self.assertRaises(OSError) as caught:
                WorkerClient(log_path=Path(tmp) / "worker.log")

        self.assertIs(caught.exception, original)
        log_handle.close.assert_called_once_with()
        thread_constructor.assert_not_called()
        reader.start.assert_not_called()
        reader.join.assert_not_called()

    def test_invalid_startup_timeout_is_rejected_before_allocation(self) -> None:
        for timeout in (-1, "1", None, True, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), tempfile.TemporaryDirectory() as tmp, patch(
                "rethlas_step5.protocol.subprocess.Popen"
            ) as popen, patch(
                "rethlas_step5.protocol.threading.Thread"
            ) as thread_constructor, patch(
                "rethlas_step5.protocol.open", create=True
            ) as open_handle:
                root = Path(tmp)
                with self.assertRaises(ValueError):
                    WorkerClient(log_path=root / "logs" / "worker.log", startup_timeout=timeout)

            popen.assert_not_called()
            thread_constructor.assert_not_called()
            open_handle.assert_not_called()
            self.assertFalse((root / "logs").exists())


class ProbeExactContentRegressionTests(unittest.TestCase):
    @staticmethod
    def valid_payload() -> dict:
        return {
            "ok": True,
            "http_status": 200,
            "model": "step-5",
            "content": "STEP5_API_OK",
            "finish_reason": "stop",
        }

    def test_probe_rejects_whitespace_variants_without_saving(self) -> None:
        for content in (" STEP5_API_OK", "STEP5_API_OK\n", " \nSTEP5_API_OK\t"):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp, patch(
                "rethlas_step5.orchestrator.PROJECT_ROOT", Path(tmp)
            ), patch("rethlas_step5.orchestrator.Step5Client") as client, redirect_stdout(io.StringIO()) as output:
                payload = self.valid_payload()
                payload["content"] = content
                client.return_value.request.return_value = payload
                self.assertEqual(main(["probe-step5"]), 2)
                self.assertFalse((Path(tmp) / "runs").exists())
                self.assertEqual(json.loads(output.getvalue())["status"], "step5_api_failed")

    def test_probe_saves_only_exact_valid_content(self) -> None:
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


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rethlas_step5.auto import (
    AutoError,
    _final_review_record,
    _validate_final_review_checkpoint,
    run_auto,
    validate_final_review,
)
from rethlas_step5.dependencies import (
    _HISTORICAL_AMBIGUOUS_PROSE,
    build_dependency_manifest,
    suggested_dependency_ids,
    validate_dependency_manifest,
)
from rethlas_step5.offline_pipeline import _manifest_for_view
from rethlas_step5.protocol import WorkerClient
from rethlas_step5.publication import strict_publication_gate


class Final10DependencyAllowlistRegressionTests(unittest.TestCase):
    DOUBLED_BACKSLASH = "Dirichlet 积分对 B_n、H_{i,n} 与 B_n\\\\H_{i,n} 的可加性"

    EXPECTED_HISTORICAL_PROSE = frozenset(
        {
            "B Lemma 2.21: finite fixed orthogonal stationary-profile decomposition with strong dot H^1 remainder for a PS sequence",
            "B Lemma 3.8: transfer to the mother-ball proximity functional under vanishing large-ball remainder and vanishing annular X-energy",
            "Critical Sobolev inequality with q=p+1=2d/(d-2), Hölder's inequality, and scaling of cutoff derivatives.",
            r"Dirichlet 积分对 B_n、H_{i,n} 与 B_n\H_{i,n} 的可加性",
            "H_gap: the assumed conclusion of V5_02 for the fixed collision c, giving a positive lower bound uniform over intermediate times and empty configurations.",
            "H_len: the assumed conclusion of V5_03 for the fixed collision c and eta = eta_c, giving a uniform positive length coefficient for every eligible nonempty configuration.",
            "Hölder 不等式，指数满足 1/q+1/2+1/d=1。",
            "Standard distributional product rule, integration by parts, and continuity of F from L^q to L^(q/p).",
            "V2_01: critical parabolic rescaling and exact dissipation invariance",
            "V5_01, unconditional: ball-uniform continuity of the proximity function, the last-good-time conclusion, and existence of an admissible configuration of cost at most 2 epsilon.",
        }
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

    def test_allowlist_contains_exactly_the_ten_immutable_history_prose_values(self) -> None:
        self.assertEqual(_HISTORICAL_AMBIGUOUS_PROSE, self.EXPECTED_HISTORICAL_PROSE)

    def test_doubled_backslash_form_is_rejected_in_both_declaration_fields(self) -> None:
        for field in ("packet_suggested", "draft_declared"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    suggested_dependency_ids([self.DOUBLED_BACKSLASH], field=field)
                with patch("rethlas_step5.offline_pipeline.load_evidence_record") as loader:
                    with self.assertRaises(ValueError):
                        _manifest_for_view(Path("unused"), self.view(field, self.DOUBLED_BACKSLASH))
                loader.assert_not_called()

    def test_doubled_backslash_form_cannot_forge_a_ready_manifest(self) -> None:
        manifest = build_dependency_manifest(problem_id="P2", body_calls=[], evidence_index={})
        manifest["packet_suggested"] = [self.DOUBLED_BACKSLASH]
        self.assertFalse(validate_dependency_manifest(manifest))


class Final10FinalReviewStatusRegressionTests(unittest.TestCase):
    NEGATIVE_STATUSES = (
        "not_executed",
        "rejected",
        "failed",
        "stale",
        "unbound",
        "unknown",
        "",
        "APPROVED",
    )

    @staticmethod
    def verification() -> dict:
        return {
            "http_status": 200,
            "proof_sha256": "a" * 64,
            "statement_sha256": "b" * 64,
            "report": {
                "verdict": "correct",
                "verification_report": {"critical_errors": [], "gaps": []},
            },
        }

    def gate(self, review: dict) -> list[str]:
        return strict_publication_gate(
            verification=self.verification(),
            final_review=review,
            final_review_proof_sha256="a" * 64,
            final_review_statement_sha256="b" * 64,
            current_proof_sha256="a" * 64,
            current_statement_sha256="b" * 64,
            proof_status="unconditional",
            is_original_claim=True,
            negative_control_executed=True,
            negative_control_rejected=True,
            simulated=False,
        )

    def test_publication_gate_rejects_negative_or_unknown_final_review_status(self) -> None:
        for status in self.NEGATIVE_STATUSES:
            with self.subTest(status=status):
                reasons = self.gate({"approved": True, "issues": [], "status": status})
                self.assertTrue(any("status" in reason for reason in reasons), reasons)

    def test_publication_gate_allows_absent_or_exact_approved_status(self) -> None:
        self.assertEqual(self.gate({"approved": True, "issues": []}), [])
        self.assertEqual(self.gate({"approved": True, "issues": [], "status": "approved"}), [])

    def test_final_review_validator_rejects_negative_or_unknown_status(self) -> None:
        for status in self.NEGATIVE_STATUSES:
            with self.subTest(status=status):
                with self.assertRaises(ValueError):
                    validate_final_review({"approved": True, "issues": [], "status": status})
        self.assertEqual(
            validate_final_review({"approved": True, "issues": [], "status": "approved"})["status"],
            "approved",
        )

    def test_final_review_checkpoint_rejects_negative_or_unknown_status(self) -> None:
        hashes = {
            "proof_sha256": "a" * 64,
            "statement_sha256": "b" * 64,
            "blueprint_sha256": "c" * 64,
        }
        for status in self.NEGATIVE_STATUSES:
            with self.subTest(status=status):
                review = {"approved": True, "issues": [], "status": status}
                task = {
                    "task_id": "final-task",
                    "kind": "final_review",
                    "status": "completed",
                    "metadata": dict(hashes),
                    "result": {"review": review},
                }
                ledger = SimpleNamespace(
                    state={"problem_id": "paper_V1_04", "status": "completed", "gpt_tasks": [task]},
                    path=Path("runs/paper_V1_04/auto_R1/state.json"),
                )
                checkpoint = _final_review_record("final-task", review, **hashes)
                with self.assertRaises(AutoError):
                    _validate_final_review_checkpoint(
                        ledger,
                        checkpoint,
                        expected_problem_id="paper_V1_04",
                        expected_run_id="R1",
                        raw_review=review,
                        **hashes,
                    )

    def test_auto_path_never_publishes_a_negative_final_review_status(self) -> None:
        from tests.test_auto_revisions import (
            FakeCodex,
            FakeMemory,
            FakeRunner,
            FakeService,
            FakeWorker,
        )

        class StatusCodex(FakeCodex):
            status = "not_executed"

            def run(self, prompt: str, run_dir: Path) -> dict:
                result = super().run(prompt, run_dir)
                if run_dir.name != "codex_route":
                    payload = json.loads(result["output"])
                    payload["status"] = self.status
                    result["output"] = json.dumps(payload)
                return result

        class TrackingWorker(FakeWorker):
            instances: list[TrackingWorker] = []

            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.publish_calls = 0
                self.instances.append(self)

            def publish_verified(self, problem_id: str, verification: dict, proof_sha256: str, report_id: str) -> dict:
                self.publish_calls += 1
                return super().publish_verified(problem_id, verification, proof_sha256, report_id)

        for status in self.NEGATIVE_STATUSES:
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                TrackingWorker.instances.clear()
                StatusCodex.status = status
                root = Path(tmp)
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
                with (
                    patch("rethlas_step5.auto.WorkerClient", TrackingWorker),
                    patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                    patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                    patch("rethlas_step5.auto.CodexClient", StatusCodex),
                    patch("rethlas_step5.auto.VerificationService", FakeService),
                ):
                    report = run_auto(root, plan_path)
                self.assertEqual(report["status"], "blocked", report.get("error"))
                self.assertIn("status", report["error"])
                self.assertEqual(len(TrackingWorker.instances), 1)
                self.assertEqual(TrackingWorker.instances[0].publish_calls, 0)


class Final10WorkerCloseRegressionTests(unittest.TestCase):
    @staticmethod
    def client_for(proc: Mock, reader: Mock | None = None) -> WorkerClient:
        client = WorkerClient.__new__(WorkerClient)
        client.proc = proc
        client._stderr_handle = None
        client._reader = reader if reader is not None else Mock()
        client._closed = False
        client._cleanup_complete = False
        return client

    @staticmethod
    def process(*, poll_error: OSError | None = None, wait_side_effect: list | None = None) -> Mock:
        proc = Mock()
        proc.stdin = Mock()
        proc.stdout = Mock()
        proc.poll.return_value = None
        proc.wait.return_value = 0
        if poll_error is not None:
            proc.poll.side_effect = poll_error
        if wait_side_effect is not None:
            proc.wait.side_effect = wait_side_effect
        return proc

    def test_close_poll_oserror_still_terminates_and_reaps(self) -> None:
        proc = self.process(poll_error=OSError("poll failed"))
        reader = Mock()
        client = self.client_for(proc, reader)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.close()
        proc.terminate.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=5)
        proc.kill.assert_not_called()
        proc.stdin.close.assert_called_once_with()
        proc.stdout.close.assert_called_once_with()
        reader.join.assert_called_once_with(timeout=5)
        self.assertIs(client._closed, True)
        self.assertIs(client._cleanup_complete, True)
        self.assertEqual(caught, [])

    def test_close_escalates_after_graceful_shutdown_timeout(self) -> None:
        proc = self.process(
            wait_side_effect=[
                subprocess.TimeoutExpired("wsl.exe", 10),
                0,
            ]
        )
        client = self.client_for(proc)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.close()
        proc.terminate.assert_called_once_with()
        proc.kill.assert_not_called()
        self.assertEqual(proc.wait.call_count, 2)
        proc.wait.assert_any_call(timeout=10)
        proc.wait.assert_any_call(timeout=5)
        self.assertIs(client._cleanup_complete, True)
        self.assertEqual(caught, [])

    def test_close_kills_and_waits_after_terminate_timeout(self) -> None:
        proc = self.process(
            wait_side_effect=[
                subprocess.TimeoutExpired("wsl.exe", 10),
                subprocess.TimeoutExpired("wsl.exe", 5),
                0,
            ]
        )
        client = self.client_for(proc)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.close()
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        self.assertEqual(proc.wait.call_count, 3)
        self.assertIs(client._cleanup_complete, True)
        self.assertEqual(caught, [])

    def test_close_kills_after_terminate_oserror(self) -> None:
        proc = self.process(
            wait_side_effect=[
                subprocess.TimeoutExpired("wsl.exe", 10),
                0,
            ]
        )
        proc.terminate.side_effect = OSError("terminate failed")
        client = self.client_for(proc)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.close()
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        self.assertEqual(proc.wait.call_count, 2)
        self.assertIs(client._cleanup_complete, True)
        self.assertEqual(caught, [])

    def test_close_warns_when_unreaped_and_second_close_retries(self) -> None:
        proc = self.process(
            wait_side_effect=[
                subprocess.TimeoutExpired("wsl.exe", 10),
                subprocess.TimeoutExpired("wsl.exe", 5),
                subprocess.TimeoutExpired("wsl.exe", 5),
                0,
            ]
        )
        client = self.client_for(proc)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            client.close()
            self.assertIs(client._cleanup_complete, False)
            self.assertEqual(len(caught), 1)
            self.assertIs(caught[0].category, RuntimeWarning)
            client.close()
        self.assertIs(client._cleanup_complete, True)
        self.assertEqual(proc.wait.call_count, 4)

    def test_close_resource_errors_do_not_mask_cleanup_or_skip_other_resources(self) -> None:
        proc = self.process()
        proc.stdin.close.side_effect = OSError("stdin close failed")
        proc.stdout.close.side_effect = OSError("stdout close failed")
        reader = Mock()
        reader.join.side_effect = OSError("reader join failed")
        stderr = Mock()
        stderr.close.side_effect = OSError("stderr close failed")
        client = self.client_for(proc, reader)
        client._stderr_handle = stderr
        client.close()
        proc.stdout.close.assert_called_once_with()
        stderr.close.assert_called_once_with()
        reader.join.assert_called_once_with(timeout=5)
        self.assertIs(client._cleanup_complete, True)

    def test_successful_close_is_idempotent(self) -> None:
        proc = self.process()
        client = self.client_for(proc)
        client.close()
        waits_after_first = proc.wait.call_count
        client.close()
        self.assertEqual(proc.wait.call_count, waits_after_first)


if __name__ == "__main__":
    unittest.main()

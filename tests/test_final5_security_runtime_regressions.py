from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rethlas_step5.auto import AutoError, run_auto
from rethlas_step5.dependencies import build_dependency_manifest, validate_dependency_manifest
from rethlas_step5.history import build_recovery_view
from rethlas_step5.ledger import Ledger
from rethlas_step5.orchestrator import main
from rethlas_step5.protocol import Step5Client
from rethlas_step5.runner import Step5Runner
from tests.test_auto_revisions import FakeCodex, FakeMemory, FakeRunner, FakeService, FakeWorker
from tests.test_runner import valid_response


class Final5SecurityRuntimeRegressionTests(unittest.TestCase):
    def make_completed_run(self, root: Path) -> Path:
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
            patch("rethlas_step5.auto.WorkerClient", return_value=FakeWorker()),
            patch("rethlas_step5.auto.MemoryStore", FakeMemory),
            patch("rethlas_step5.auto.Step5Runner", return_value=FakeRunner()),
            patch("rethlas_step5.auto.CodexClient", FakeCodex),
            patch("rethlas_step5.auto.VerificationService", FakeService),
        ):
            report = run_auto(root, plan_path)
        self.assertEqual(report["status"], "completed", report.get("error"))
        return plan_path

    def test_resume_rejects_foreign_ledger_identity_before_resume_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = self.make_completed_run(root)
            state_path = root / "runs" / "paper_P1" / "auto_R1" / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["problem_id"] = "paper_FOREIGN"
            state_path.write_text(json.dumps(state), encoding="utf-8")
            before = state_path.read_bytes()
            with (
                patch("rethlas_step5.auto._resume_safe") as resume_safe,
                patch("rethlas_step5.auto.WorkerClient") as worker_ctor,
                patch("rethlas_step5.auto.MemoryStore") as memory_ctor,
                patch("rethlas_step5.auto.Step5Runner") as runner_ctor,
                patch("rethlas_step5.auto.CodexClient") as codex_ctor,
                patch("rethlas_step5.auto.VerificationService") as service_ctor,
            ):
                with self.assertRaisesRegex(AutoError, "problem_id"):
                    run_auto(root, plan_path, resume=True)
            resume_safe.assert_not_called()
            worker_ctor.assert_not_called()
            memory_ctor.assert_not_called()
            runner_ctor.assert_not_called()
            codex_ctor.assert_not_called()
            service_ctor.assert_not_called()
            self.assertEqual(state_path.read_bytes(), before)

    def test_rollback_rejects_invalid_problem_id_before_path_construction(self) -> None:
        for problem_id in ("", ".", "..", "CON", "nul.txt", "../escape", "a/b", "a\\b", "x.", "x "):
            with self.subTest(problem_id=problem_id):
                output = StringIO()
                with patch("rethlas_step5.orchestrator.Path") as path_ctor, redirect_stdout(output):
                    result = main(["rollback-verified", "--problem-id", problem_id])
                self.assertEqual(result, 2)
                self.assertEqual(json.loads(output.getvalue()), {"status": "invalid_problem_id"})
                path_ctor.assert_not_called()

    def test_history_final_review_checkpoint_requires_non_empty_exact_task_identity(self) -> None:
        cases = (
            ("missing", ..., ...),
            ("null", None, None),
            ("empty", "", ""),
            ("integer", 1, 1),
            ("mismatched", "checkpoint-task", "task-final"),
        )
        for case, checkpoint_task_id, task_id in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_dir = root / "runs" / "paper_P1" / "auto_R1"
                run_dir.mkdir(parents=True)
                statement = "P=>Q"
                proof = "proof"
                blueprint = f"## statement\n{statement}\n\n## proof\n{proof}\n"
                proof_sha = hashlib.sha256(proof.encode("utf-8")).hexdigest()
                statement_sha = hashlib.sha256(statement.encode("utf-8")).hexdigest()
                blueprint_sha = hashlib.sha256(blueprint.encode("utf-8")).hexdigest()
                review = {"approved": True, "issues": []}
                payload_sha = hashlib.sha256(
                    json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                task = {
                    "kind": "final_review",
                    "status": "completed",
                    "metadata": {
                        "proof_sha256": proof_sha,
                        "statement_sha256": statement_sha,
                        "blueprint_sha256": blueprint_sha,
                    },
                    "result": {"review": review},
                }
                checkpoint = {
                    "payload_sha256": payload_sha,
                    "proof_sha256": proof_sha,
                    "statement_sha256": statement_sha,
                    "blueprint_sha256": blueprint_sha,
                    "review": review,
                }
                if task_id is not ...:
                    task["task_id"] = task_id
                if checkpoint_task_id is not ...:
                    checkpoint["task_id"] = checkpoint_task_id
                state = {
                    "problem_id": "paper_P1",
                    "status": "completed",
                    "gpt_tasks": [task],
                    "checkpoints": {"final_review": checkpoint},
                }
                (root / "lemma_library").mkdir()
                (root / "lemma_library" / "P1.json").write_text(
                    json.dumps({"original_statement": statement}), encoding="utf-8"
                )
                (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
                (run_dir / "report.json").write_text(
                    json.dumps({"run_id": "R1", "problem_id": "paper_P1", "status": "completed"}),
                    encoding="utf-8",
                )
                (run_dir / "draft.json").write_text(
                    json.dumps({"proof": proof, "blueprint_markdown": blueprint, "proof_status": "unconditional"}),
                    encoding="utf-8",
                )
                (run_dir / "final_review.json").write_text(json.dumps(review), encoding="utf-8")
                view = build_recovery_view(root, run_dir)
                self.assertNotEqual(view["review"]["final"]["current_version_status"], "approved")

    def test_runner_requires_actual_boolean_true_and_rejects_non_object_responses(self) -> None:
        cases = (
            ("string_false", "false"),
            ("string_true", "true"),
            ("integer_one", 1),
            ("integer_zero", 0),
            ("missing", ...),
            ("null", None),
            ("false", False),
            ("true", True),
        )
        for case, ok_value in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                response = valid_response()
                if ok_value is ...:
                    response.pop("ok")
                else:
                    response["ok"] = ok_value

                class Client:
                    def request(self, messages, max_tokens=8192):
                        return response

                ledger = Ledger(root / "state.json", problem_id="P1", mode="strict", step5_max=1, gpt_max=0)
                runner = Step5Runner(Client(), ledger, root / "run")
                if ok_value is True:
                    self.assertEqual(runner.ask("draft", "prompt")["branch"], "B")
                    self.assertEqual(ledger.state["step5_calls"][0]["status"], "completed")
                else:
                    with self.assertRaises(RuntimeError):
                        runner.ask("draft", "prompt")
                    self.assertEqual(ledger.state["step5_calls"][0]["status"], "failed")

        for response in (None, "false", 1, [valid_response()]):
            with self.subTest(non_object=type(response).__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)

                class Client:
                    def request(self, messages, max_tokens=8192):
                        return response

                ledger = Ledger(root / "state.json", problem_id="P1", mode="strict", step5_max=1, gpt_max=0)
                runner = Step5Runner(Client(), ledger, root / "run")
                with self.assertRaises(RuntimeError):
                    runner.ask("draft", "prompt")
                self.assertEqual(ledger.state["step5_calls"][0]["status"], "failed")

        response = valid_response()
        response.pop("ok")
        response["http_status"] = []

        class Client:
            def request(self, messages, max_tokens=8192):
                return response

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = Ledger(root / "state.json", problem_id="P1", mode="strict", step5_max=1, gpt_max=0)
            runner = Step5Runner(Client(), ledger, root / "run")
            with self.assertRaises(RuntimeError):
                runner.ask("draft", "prompt")
            self.assertEqual(ledger.state["step5_calls"][0]["status"], "failed")

    def test_step5_client_nonzero_exit_requires_actual_boolean_true(self) -> None:
        cases = (
            ("string_false", "false"),
            ("string_true", "true"),
            ("integer_one", 1),
            ("missing", ...),
            ("null", None),
            ("false", False),
            ("true", True),
        )
        for case, ok_value in cases:
            with self.subTest(case=case):
                payload = {"error": "simulated"}
                if ok_value is not ...:
                    payload["ok"] = ok_value
                completed = SimpleNamespace(
                    returncode=7,
                    stdout=json.dumps(payload),
                    stderr="simulated failure",
                )
                with patch("rethlas_step5.protocol.subprocess.run", return_value=completed):
                    client = Step5Client(Path("unused.ps1"))
                    if ok_value is True:
                        with self.assertRaisesRegex(RuntimeError, "reported ok=true"):
                            client.request([])
                    elif ok_value is False:
                        self.assertEqual(client.request([]), payload)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "ok must be a boolean"):
                            client.request([])

    def test_step5_client_rejects_non_object_json_with_runtime_error(self) -> None:
        for payload in (None, "false", 1, []):
            for returncode in (0, 7):
                with self.subTest(payload=payload, returncode=returncode):
                    completed = SimpleNamespace(
                        returncode=returncode,
                        stdout=json.dumps(payload),
                        stderr="simulated failure",
                    )
                    with patch("rethlas_step5.protocol.subprocess.run", return_value=completed):
                        client = Step5Client(Path("unused.ps1"))
                        with self.assertRaises(RuntimeError):
                            client.request([])

    def test_dependency_manifest_readiness_requires_exact_boolean_values(self) -> None:
        ready = build_dependency_manifest(problem_id="P1", body_calls=[], evidence_index={})
        not_ready = build_dependency_manifest(
            problem_id="P1",
            body_calls=[{"dependency_id": "D1"}],
            evidence_index={},
        )
        self.assertTrue(validate_dependency_manifest(ready))
        self.assertTrue(validate_dependency_manifest(not_ready, allow_not_ready=True))
        for manifest, allow_not_ready in ((ready, False), (not_ready, True)):
            for field in ("ready_for_final_review", "ready_for_publication"):
                for value in (1, 0, "true", "false", None, ...):
                    with self.subTest(field=field, value=value, allow_not_ready=allow_not_ready):
                        tampered = copy.deepcopy(manifest)
                        if value is ...:
                            tampered.pop(field)
                        else:
                            tampered[field] = value
                        self.assertFalse(validate_dependency_manifest(tampered, allow_not_ready=allow_not_ready))


if __name__ == "__main__":
    unittest.main()

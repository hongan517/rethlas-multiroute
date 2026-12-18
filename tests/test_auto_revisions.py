from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import rethlas_step5.auto as auto_module
from rethlas_step5.auto import run_auto


class FakeWorker:
    def __init__(self, *args, **kwargs) -> None:
        self.verify_calls = 0

    def load_problem(self, problem_id: str) -> dict:
        return {"statement": "Original statement.", "references": []}

    def write_blueprint(self, problem_id: str, content: str) -> dict:
        return {"sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(), "path": "blueprint.md"}

    def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
        self.verify_calls += 1
        if self.verify_calls == 1:
            verdict = "wrong"
            errors = ["negative control flaw"]
            gaps = []
        elif self.verify_calls < 5:
            verdict = "wrong"
            errors = []
            gaps = [f"gap {self.verify_calls - 1}"]
        else:
            verdict = "correct"
            errors = []
            gaps = []
        return {
            "http_status": 200,
            "report": {
                "verdict": verdict,
                "verification_report": {"critical_errors": errors, "gaps": gaps},
            },
        }

    def publish_verified(self, problem_id: str, verification: dict, proof_sha256: str, report_id: str) -> dict:
        return {"sha256": proof_sha256, "report_path": "verification.json"}

    def artifact_status(self, problem_id: str) -> dict:
        return {"blueprint_exists": True, "verified_exists": True}

    def close(self) -> None:
        return None


class FakeMemory:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def init(self, payload: dict) -> None:
        pass

    def append(self, channel: str, payload: dict) -> None:
        pass

    def branch(self, branch: str, payload: dict) -> None:
        pass

    def search(self, *args, **kwargs) -> dict:
        return {}


class FakeRunner:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def ask(self, reason: str, prompt: str, **kwargs) -> dict:
        proof = f"Proof for {reason}."
        return {
            "branch": "B",
            "current_conclusion": "complete",
            "proof_or_counterexample": proof,
            "dependencies": [],
            "unresolved_gaps": [],
            "proof_status": "unconditional",
            "conditional_assumptions": [],
            "next_step": "verify",
            "blueprint_markdown": f"## statement\nOriginal statement.\n\n## proof\n{proof}\n",
            "proof": proof,
        }


class FakeCodex:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def run(self, prompt: str, run_dir: Path) -> dict:
        if run_dir.name == "codex_route":
            output = json.dumps(
                {
                    "recommended_branch": "B",
                    "weakest_step": "estimate",
                    "failure_criteria": [],
                    "key_lemmas": [],
                    "stop_conditions": [],
                    "obstacles": [],
                }
            )
        else:
            output = json.dumps({"approved": True, "issues": []})
        return {"output": output, "run_dir": str(run_dir), "returncode": 0, "elapsed_seconds": 0}


class FakeService:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class AutoRevisionTests(unittest.TestCase):
    def test_auto_rejects_unsafe_problem_and_run_ids_before_starting_worker(self) -> None:
        for field, value in (("problem_id", "../escape"), ("run_id", "..\\escape")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan = {
                    "problem_id": "paper_P1",
                    "run_id": "R1",
                    "negative_control": {"label": "bad", "proof": "bad"},
                    field: value,
                }
                plan_path = root / "plan.json"
                plan_path.write_text(json.dumps(plan), encoding="utf-8")
                with patch("rethlas_step5.auto.WorkerClient") as worker:
                    with self.assertRaises(ValueError):
                        run_auto(root, plan_path)
                worker.assert_not_called()
                self.assertFalse((root / "runs").exists())

    def test_auto_rejects_unsafe_negative_control_label_before_worker_or_service(self) -> None:
        unsafe_labels = (
            "../escape",
            "..\\escape",
            "/absolute",
            "C:\\absolute",
            "nested/name",
            "nested\\name",
            "CON",
            "nul.json",
        )
        for label in unsafe_labels:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan = {
                    "problem_id": "paper_P1",
                    "run_id": "R1",
                    "negative_control": {"label": label, "proof": "bad"},
                }
                plan_path = root / "plan.json"
                plan_path.write_text(json.dumps(plan), encoding="utf-8")
                with (
                    patch("rethlas_step5.auto.WorkerClient") as worker,
                    patch("rethlas_step5.auto.VerificationService") as service,
                ):
                    with self.assertRaises(ValueError):
                        run_auto(root, plan_path)
                worker.assert_not_called()
                service.assert_not_called()
                self.assertFalse((root / "runs").exists())

    def test_auto_blocks_malformed_negative_control_reports(self) -> None:
        cases = [
            {"http_status": 200, "report": {"verdict": "incorrect", "verification_report": {"critical_errors": ["x"], "gaps": []}}},
            {"http_status": 200, "report": {"verdict": "wrong", "verification_report": {"critical_errors": ["x"]}}},
            {"http_status": 200, "report": {"verdict": "wrong", "verification_report": {"critical_errors": [], "gaps": []}}},
        ]
        for negative in cases:
            with self.subTest(negative=negative), tempfile.TemporaryDirectory() as tmp:
                class InvalidNegativeWorker(FakeWorker):
                    def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
                        self.verify_calls += 1
                        if self.verify_calls == 1:
                            return negative
                        return super().verify_proof(statement, proof, timeout=timeout)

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
                    patch("rethlas_step5.auto.WorkerClient", InvalidNegativeWorker),
                    patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                    patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                    patch("rethlas_step5.auto.CodexClient", FakeCodex),
                    patch("rethlas_step5.auto.VerificationService", FakeService),
                ):
                    report = run_auto(root, plan_path)
                self.assertEqual(report["status"], "blocked")
                self.assertNotIn("actual_1", report["verification_reports"])

    def test_resume_reuses_pending_revised_draft_without_duplicate_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
            runner = FakeRunner()
            runner.ask = Mock(wraps=runner.ask)
            original_reserve = auto_module.reserve_gpt_with_memory_check

            def crash_before_retry(ledger, kind, *args, **kwargs):
                if kind == "verify_actual_retry":
                    raise RuntimeError("simulated crash before retry reservation")
                return original_reserve(ledger, kind, *args, **kwargs)

            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", return_value=runner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
                patch("rethlas_step5.auto.reserve_gpt_with_memory_check", side_effect=crash_before_retry),
            ):
                first = run_auto(root, plan_path)
            self.assertEqual(first["status"], "blocked")
            state_path = root / "runs" / "paper_P1" / "auto_R1" / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["checkpoints"]["pending_verification"]["label"], "actual_2")
            requests_after_crash = runner.ask.call_count

            class ResumeWorker(FakeWorker):
                def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
                    return {
                        "http_status": 200,
                        "report": {
                            "verdict": "correct",
                            "verification_report": {"critical_errors": [], "gaps": []},
                        },
                    }

            with (
                patch("rethlas_step5.auto.WorkerClient", ResumeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", return_value=runner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                resumed = run_auto(root, plan_path, resume=True)
            self.assertEqual(resumed["status"], "completed", resumed.get("error"))
            self.assertEqual(runner.ask.call_count, requests_after_crash)

    def test_resume_rejects_final_review_checkpoint_for_different_statement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                run_auto(root, plan_path)
                state_path = root / "runs" / "paper_P1" / "auto_R1" / "state.json"
                state = json.loads(state_path.read_text(encoding="utf-8"))
                for task in state["gpt_tasks"]:
                    if task["kind"] == "final_review":
                        task["metadata"]["statement_sha256"] = "c" * 64
                state_path.write_text(json.dumps(state), encoding="utf-8")
                report = run_auto(root, plan_path, resume=True)
                self.assertEqual(report["status"], "blocked")
                self.assertIn("final review belongs to an old or different statement", report["error"])

    def test_resume_recovers_revision_draft_checkpoint_before_pending_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
            runner = FakeRunner()
            runner.ask = Mock(wraps=runner.ask)
            original_set_checkpoint = auto_module.Ledger.set_checkpoint

            def crash_after_revision_draft(ledger, key, value):
                original_set_checkpoint(ledger, key, value)
                if key == "draft" and ledger.state.get("stage") == "revise":
                    raise RuntimeError("simulated crash after draft checkpoint")

            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", return_value=runner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
                patch.object(auto_module.Ledger, "set_checkpoint", crash_after_revision_draft),
            ):
                crashed = run_auto(root, plan_path)
            self.assertEqual(crashed["status"], "blocked")
            state_path = root / "runs" / "paper_P1" / "auto_R1" / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(
                state["checkpoints"]["draft"]["pending_verification"]["label"],
                "actual_2",
            )
            self.assertNotIn("pending_verification", state["checkpoints"])
            asks_after_crash = runner.ask.call_count

            class ResumeWorker(FakeWorker):
                def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
                    return {
                        "http_status": 200,
                        "report": {
                            "verdict": "correct",
                            "verification_report": {"critical_errors": [], "gaps": []},
                        },
                    }

            with (
                patch("rethlas_step5.auto.WorkerClient", ResumeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", return_value=runner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                resumed = run_auto(root, plan_path, resume=True)
            self.assertEqual(resumed["status"], "completed", resumed.get("error"))
            self.assertEqual(runner.ask.call_count, asks_after_crash)

    def test_worker_hash_conflicts_fail_before_report_or_task_completion(self) -> None:
        for target_call, kind, label in (
            (1, "verify_negative_control", "bad"),
            (2, "verify_actual", "actual_1"),
        ):
            for field in ("statement_sha256", "proof_sha256"):
                with self.subTest(kind=kind, field=field), tempfile.TemporaryDirectory() as tmp:
                    class ConflictingHashWorker(FakeWorker):
                        def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
                            result = super().verify_proof(statement, proof, timeout=timeout)
                            if self.verify_calls == target_call:
                                result[field] = "0" * 64
                            return result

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
                        patch("rethlas_step5.auto.WorkerClient", ConflictingHashWorker),
                        patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                        patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                        patch("rethlas_step5.auto.CodexClient", FakeCodex),
                        patch("rethlas_step5.auto.VerificationService", FakeService),
                    ):
                        report = run_auto(root, plan_path)
                    self.assertEqual(report["status"], "blocked")
                    self.assertIn(field, report["error"])
                    run_dir = root / "runs" / "paper_P1" / "auto_R1"
                    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
                    task = next(item for item in state["gpt_tasks"] if item["kind"] == kind)
                    self.assertEqual(task["status"], "failed")
                    self.assertFalse((run_dir / "verification_reports" / f"{label}.json").exists())

    def test_negative_control_checkpoint_records_hashes_and_reuses_bound_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                first = run_auto(root, plan_path)
            self.assertEqual(first["status"], "completed", first.get("error"))
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            checkpoint = state["checkpoints"]["negative_control"]
            self.assertEqual(checkpoint["proof_sha256"], hashlib.sha256(b"bad").hexdigest())
            self.assertEqual(checkpoint["statement_sha256"], hashlib.sha256(b"Original statement.").hexdigest())
            self.assertEqual(Path(checkpoint["report"]), run_dir / "verification_reports" / "bad.json")
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                resumed = run_auto(root, plan_path, resume=True)
            self.assertEqual(resumed["status"], "completed", resumed.get("error"))

    def test_resume_rejects_unbound_or_tampered_negative_control_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                first = run_auto(root, plan_path)
            self.assertEqual(first["status"], "completed", first.get("error"))
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            state_path = run_dir / "state.json"
            original_state = json.loads(state_path.read_text(encoding="utf-8"))
            report_path = run_dir / "verification_reports" / "bad.json"
            original_report = json.loads(report_path.read_text(encoding="utf-8"))
            outside_report = root / "outside.json"
            outside_report.write_text(json.dumps(original_report), encoding="utf-8")

            cases = ("traversal", "checkpoint_proof", "checkpoint_statement", "report_proof", "report_statement")
            for case in cases:
                with self.subTest(case=case):
                    state = json.loads(json.dumps(original_state))
                    report = json.loads(json.dumps(original_report))
                    checkpoint = state["checkpoints"]["negative_control"]
                    if case == "traversal":
                        checkpoint["report"] = str(outside_report)
                    elif case == "checkpoint_proof":
                        checkpoint["proof_sha256"] = "0" * 64
                    elif case == "checkpoint_statement":
                        checkpoint["statement_sha256"] = "0" * 64
                    elif case == "report_proof":
                        report["proof_sha256"] = "0" * 64
                    else:
                        report["statement_sha256"] = "0" * 64
                    state_path.write_text(json.dumps(state), encoding="utf-8")
                    report_path.write_text(json.dumps(report), encoding="utf-8")
                    with (
                        patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                        patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                        patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                        patch("rethlas_step5.auto.CodexClient", FakeCodex),
                        patch("rethlas_step5.auto.VerificationService", FakeService),
                    ):
                        resumed = run_auto(root, plan_path, resume=True)
                    self.assertEqual(resumed["status"], "blocked")
                    self.assertIn("negative_control verification checkpoint", resumed["error"])

    def test_actual_checkpoint_records_and_reuses_both_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                first = run_auto(root, plan_path)
            self.assertEqual(first["status"], "completed", first.get("error"))
            state_path = root / "runs" / "paper_P1" / "auto_R1" / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            checkpoint = state["checkpoints"]["verify_actual_4"]
            self.assertEqual(checkpoint["proof_sha256"], state["checkpoints"]["pending_verification"]["proof_sha256"])
            self.assertEqual(checkpoint["statement_sha256"], state["checkpoints"]["pending_verification"]["statement_sha256"])
            report_path = Path(checkpoint["report"])
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["statement_sha256"] = "f" * 64
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                resumed = run_auto(root, plan_path, resume=True)
            self.assertEqual(resumed["status"], "blocked")
            self.assertIn("actual_4 verification checkpoint", resumed["error"])

    def test_final_review_gate_uses_immutable_checkpoint_task_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                first = run_auto(root, plan_path)
            self.assertEqual(first["status"], "completed", first.get("error"))
            state_path = root / "runs" / "paper_P1" / "auto_R1" / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["gpt_tasks"].append(
                {
                    "task_id": "later-unbound-final-review",
                    "kind": "final_review",
                    "status": "completed",
                    "metadata": {"proof_sha256": "e" * 64, "statement_sha256": "f" * 64},
                    "result": {"review": {"approved": True, "issues": []}},
                }
            )
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                resumed = run_auto(root, plan_path, resume=True)
            self.assertEqual(resumed["status"], "completed", resumed.get("error"))

    def test_final_review_checkpoint_is_immutable_and_raw_file_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                first = run_auto(root, plan_path)
            self.assertEqual(first["status"], "completed", first.get("error"))
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            checkpoint = state["checkpoints"]["final_review"]
            self.assertEqual(set(checkpoint), {"task_id", "payload_sha256", "proof_sha256", "statement_sha256", "blueprint_sha256", "review"})
            self.assertEqual(checkpoint["review"], {"approved": True, "issues": []})
            (run_dir / "final_review.json").write_text(json.dumps({"approved": False, "issues": ["tampered"]}), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                resumed = run_auto(root, plan_path, resume=True)
            self.assertEqual(resumed["status"], "blocked")
            self.assertIn("final review", resumed["error"].lower())
            (run_dir / "final_review.json").write_text(json.dumps({"approved": True, "issues": []}), encoding="utf-8")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            final_task = next(task for task in state["gpt_tasks"] if task["kind"] == "final_review")
            final_task["result"]["review"] = {"approved": False, "issues": ["different task result"]}
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                mismatched_task = run_auto(root, plan_path, resume=True)
            self.assertEqual(mismatched_task["status"], "blocked")
            self.assertIn("final review", mismatched_task["error"].lower())
            final_task["result"]["review"] = {"approved": True, "issues": []}
            state["checkpoints"]["final_review"]["payload_sha256"] = "0" * 64
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                tampered_checkpoint = run_auto(root, plan_path, resume=True)
            self.assertEqual(tampered_checkpoint["status"], "blocked")
            self.assertIn("final review", tampered_checkpoint["error"].lower())

    def test_final_review_raw_adoption_recovers_completed_task_after_checkpoint_crash(self) -> None:
        class SimulatedCrash(BaseException):
            pass

        with tempfile.TemporaryDirectory() as tmp:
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
            runner = FakeRunner()
            runner.ask = Mock(wraps=runner.ask)
            original_set_checkpoint = auto_module.Ledger.set_checkpoint

            def crash_before_final_checkpoint(ledger, key, value):
                if key == "final_review":
                    raise SimulatedCrash("simulated crash before final review checkpoint")
                original_set_checkpoint(ledger, key, value)

            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", return_value=runner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
                patch.object(auto_module.Ledger, "set_checkpoint", crash_before_final_checkpoint),
            ):
                with self.assertRaises(SimulatedCrash):
                    run_auto(root, plan_path)
            state_path = root / "runs" / "paper_P1" / "auto_R1" / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertNotIn("final_review", state["checkpoints"])
            asks_after_crash = runner.ask.call_count
            tasks_after_crash = len(state["gpt_tasks"])
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", return_value=runner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                resumed = run_auto(root, plan_path, resume=True)
            self.assertEqual(resumed["status"], "completed", resumed.get("error"))
            self.assertEqual(runner.ask.call_count, asks_after_crash)
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(len(state["gpt_tasks"]), tasks_after_crash)
            self.assertEqual(state["checkpoints"]["final_review"]["review"], {"approved": True, "issues": []})

    def test_final_review_raw_adoption_requires_matching_completed_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                first = run_auto(root, plan_path)
            self.assertEqual(first["status"], "completed", first.get("error"))
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["checkpoints"].pop("final_review")
            for task in state["gpt_tasks"]:
                if task["kind"] == "final_review":
                    task["result"].pop("review", None)
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                resumed = run_auto(root, plan_path, resume=True)
            self.assertEqual(resumed["status"], "blocked")
            self.assertIn("final review", resumed["error"].lower())

    def test_auto_runs_three_revisions_before_final_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = {
                "problem_id": "paper_V6_01",
                "run_id": "20261217T140000Z",
                "gpt_max": 7,
                "step5_max": 100,
                "max_seconds": 10800,
                "step5_max_tokens": 32768,
                "max_auto_revisions": 3,
                "codex": {"model": "gpt-6.2-sol", "reasoning_effort": "max"},
                "negative_control": {"label": "bad", "proof": "bad proof"},
                "allow_conditional": True,
            }
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", FakeRunner),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                report = run_auto(root, plan_path)
            self.assertEqual(report["status"], "completed", report.get("error"))
            self.assertEqual(report["budgets"]["gpt_used"], 7)
            self.assertTrue(report["checks"]["final_review_used"])
            for label in ("actual_1", "actual_2", "actual_3", "actual_4"):
                self.assertIn(label, report["verification_reports"])


class ExploreAutoTests(unittest.TestCase):
    def run_explore(self, content: str):
        class Worker:
            def __init__(self):
                self.write_calls = 0
                self.write_run_ids = []
                self.verify_calls = 0
                self.publish_calls = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def close(self):
                pass

            def preflight_run(self, problem_id, run_id, *, resume=False, expected_blueprint_sha256=None):
                return {"status": "ok"}

            def load_problem(self, problem_id):
                return {"statement": "Original statement.", "references": [], "dependencies": [], "assumptions": []}

            def write_blueprint(self, problem_id, content, *, run_id=None, resume=False):
                self.write_calls += 1
                self.write_run_ids.append(run_id)
                return {"sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(), "path": "blueprint.md"}

            def verify_proof(self, *args, **kwargs):
                self.verify_calls += 1
                raise AssertionError("explore must not verify")

            def publish_verified(self, *args, **kwargs):
                self.publish_calls += 1
                raise AssertionError("explore must not publish")

        class Memory:
            def __init__(self, *args, **kwargs):
                pass

            def init(self, *args, **kwargs):
                pass

            def append(self, *args, **kwargs):
                pass

            def branch(self, *args, **kwargs):
                pass

            def search(self, *args, **kwargs):
                return {}

        class Client:
            def request(self, messages, max_tokens=8192):
                return {
                    "ok": True,
                    "http_status": 200,
                    "request_id": "req-explore",
                    "elapsed_ms": 1,
                    "model": "step-5",
                    "finish_reason": "stop",
                    "usage": {"total_tokens": 1},
                    "content": content,
                }

        class Service:
            def __init__(self, *args, **kwargs):
                self.starts = 0

            def start(self):
                self.starts += 1

            def stop(self):
                raise AssertionError("explore must not stop an unstarted verification service")

        class Codex:
            def __init__(self, *args, **kwargs):
                pass

            def run(self, *args, **kwargs):
                raise AssertionError("explore must not call Codex")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = Worker()
            service = Service()
            plan = {
                "problem_id": "paper_P1",
                "run_id": "R1",
                "enable_step5": True,
                "allow_conditional": True,
                "gpt_max": 0,
                "step5_max": 10,
                "negative_control": {"label": "bad", "proof": "bad"},
            }
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", return_value=worker),
                patch("rethlas_step5.auto.MemoryStore", return_value=Memory()),
                patch("rethlas_step5.auto.Step5Client", return_value=Client()),
                patch("rethlas_step5.auto.CodexClient", return_value=Codex()),
                patch("rethlas_step5.auto.VerificationService", return_value=service),
            ):
                report = run_auto(root, plan_path, mode="explore")
            snapshot = {
                path.relative_to(root).as_posix(): path.read_bytes()
                for path in sorted(root.rglob("*"))
                if path.is_file()
            }
            return snapshot, report, worker, service

    def test_explore_partial_draft_is_saved_without_external_review(self) -> None:
        content = '<<<META>>>\n{"kind":"partial","uses":[],"extra":[],"open":["G1"]}\n<<<BODY>>>\n## G1\n缺口。\n<<<END>>>\n'
        snapshot, report, worker, service = self.run_explore(content)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("unresolved gaps", report["error"])
        self.assertTrue(any(name.endswith("/draft.json") for name in snapshot))
        self.assertTrue(any(name.endswith("/draft_raw.txt") for name in snapshot))
        self.assertEqual(worker.write_calls, 0)
        self.assertEqual(worker.verify_calls, 0)
        self.assertEqual(worker.publish_calls, 0)
        self.assertEqual(service.starts, 0)
        self.assertEqual(report["budgets"]["gpt_used"], 0)

    def test_explore_complete_draft_writes_local_pack_only(self) -> None:
        content = '<<<META>>>\n{"kind":"complete","uses":[],"extra":[],"open":[]}\n<<<BODY>>>\n## Proof\n完整候选。\n<<<END>>>\n'
        snapshot, report, worker, service = self.run_explore(content)
        self.assertEqual(report["status"], "explore_draft_ready", report.get("error"))
        self.assertTrue(any(name.endswith("/review_packet.json") for name in snapshot))
        self.assertTrue(any(name.endswith("/actual_review_preview.md") for name in snapshot))
        self.assertTrue(any(name.endswith("/final_review_preview.md") for name in snapshot))
        route_name = next(name for name in snapshot if name.endswith("/route.json"))
        route = json.loads(snapshot[route_name].decode("utf-8"))
        self.assertEqual(route["source"], "unreviewed_explore")
        self.assertEqual(worker.write_run_ids, ["R1"])
        self.assertEqual(worker.verify_calls, 0)
        self.assertEqual(worker.publish_calls, 0)
        self.assertEqual(service.starts, 0)
        self.assertEqual(report["budgets"]["gpt_used"], 0)


if __name__ == "__main__":
    unittest.main()

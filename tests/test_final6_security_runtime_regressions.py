from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rethlas_step5.auto import AutoError, _completed_final_review_task, _final_review_record, run_auto
from rethlas_step5.dependencies import build_dependency_manifest, suggested_dependency_ids, validate_dependency_manifest
from rethlas_step5.history import build_recovery_view
from rethlas_step5.offline_pipeline import _manifest_for_view
from rethlas_step5.orchestrator import _probe_step5, main
from rethlas_step5.protocol import Step5Client
from rethlas_step5.recovery_packs import load_evidence_record
from tests.test_auto_revisions import FakeCodex, FakeMemory, FakeRunner, FakeService, FakeWorker


class CountingWorker(FakeWorker):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.publish_calls = 0

    def publish_verified(self, problem_id: str, verification: dict, proof_sha256: str, report_id: str) -> dict:
        self.publish_calls += 1
        return super().publish_verified(problem_id, verification, proof_sha256, report_id)


class Final6SecurityRuntimeRegressionTests(unittest.TestCase):
    def make_completed_run(self, root: Path) -> tuple[Path, CountingWorker, Path]:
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
        worker = CountingWorker()
        with (
            patch("rethlas_step5.auto.WorkerClient", return_value=worker),
            patch("rethlas_step5.auto.MemoryStore", FakeMemory),
            patch("rethlas_step5.auto.Step5Runner", return_value=FakeRunner()),
            patch("rethlas_step5.auto.CodexClient", FakeCodex),
            patch("rethlas_step5.auto.VerificationService", FakeService),
        ):
            report = run_auto(root, plan_path)
        self.assertEqual(report["status"], "completed", report.get("error"))
        run_dir = root / report["run_dir"]
        worker.publish_calls = 0
        return plan_path, worker, run_dir

    def test_raw_final_review_adoption_requires_task_identity_before_checkpoint_or_publication(self) -> None:
        review = {"approved": True, "issues": []}
        hashes = {"proof_sha256": "a" * 64, "statement_sha256": "b" * 64, "blueprint_sha256": "c" * 64}
        cases = (("missing", ...), ("null", None), ("empty", ""), ("integer", 1), ("whitespace", "   "))
        for case, task_id in cases:
            with self.subTest(case=case, source="helper"):
                task = {"kind": "final_review", "status": "completed", "metadata": dict(hashes), "result": {"review": review}}
                if task_id is not ...:
                    task["task_id"] = task_id
                ledger = SimpleNamespace(state={"gpt_tasks": [task]})
                self.assertIsNone(_completed_final_review_task(ledger, review=review, **hashes))
                with self.assertRaises(AutoError):
                    _final_review_record(None if task_id is ... else task_id, review, **hashes)

        valid_task = {"task_id": "final-task", "kind": "final_review", "status": "completed", "metadata": dict(hashes), "result": {"review": review}}
        ledger = SimpleNamespace(state={"gpt_tasks": [valid_task]})
        self.assertIs(_completed_final_review_task(ledger, review=review, **hashes), valid_task)
        self.assertEqual(_final_review_record("final-task", review, **hashes)["task_id"], "final-task")

        for case, task_id in cases:
            with self.subTest(case=case, source="resume"), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan_path, worker, run_dir = self.make_completed_run(root)
                state_path = run_dir / "state.json"
                state = json.loads(state_path.read_text(encoding="utf-8"))
                final_task = next(task for task in state["gpt_tasks"] if task.get("kind") == "final_review")
                if task_id is ...:
                    final_task.pop("task_id", None)
                else:
                    final_task["task_id"] = task_id
                state["checkpoints"].pop("final_review", None)
                state["checkpoints"].pop("published", None)
                state_path.write_text(json.dumps(state), encoding="utf-8")
                with (
                    patch("rethlas_step5.auto.WorkerClient", return_value=worker),
                    patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                    patch("rethlas_step5.auto.Step5Runner", return_value=FakeRunner()),
                    patch("rethlas_step5.auto.CodexClient", FakeCodex),
                    patch("rethlas_step5.auto.VerificationService", FakeService),
                ):
                    report = run_auto(root, plan_path, resume=True)
                self.assertEqual(report["status"], "blocked")
                persisted = json.loads(state_path.read_text(encoding="utf-8"))
                self.assertNotIn("final_review", persisted["checkpoints"])
                self.assertEqual(worker.publish_calls, 0)

    def test_recovery_final_approval_requires_exact_task_identity_in_every_path(self) -> None:
        review = {"approved": True, "issues": []}
        proof = "proof"
        statement = "P=>Q"
        blueprint = f"## statement\n{statement}\n\n## proof\n{proof}\n"
        proof_sha = hashlib.sha256(proof.encode("utf-8")).hexdigest()
        statement_sha = hashlib.sha256(statement.encode("utf-8")).hexdigest()
        blueprint_sha = hashlib.sha256(blueprint.encode("utf-8")).hexdigest()
        payload_sha = hashlib.sha256(
            json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        invalid_cases = (
            ("absent_checkpoint_missing_task", False, ..., ...),
            ("absent_checkpoint_null_task", False, ..., None),
            ("absent_checkpoint_empty_task", False, ..., ""),
            ("absent_checkpoint_integer_task", False, ..., 1),
            ("absent_checkpoint_whitespace_task", False, ..., "   "),
            ("checkpoint_missing_task_id", True, ..., "final-task"),
            ("checkpoint_null_task_id", True, None, "final-task"),
            ("checkpoint_empty_task_id", True, "", "final-task"),
            ("checkpoint_integer_task_id", True, 1, 1),
            ("checkpoint_whitespace_task_id", True, "   ", "   "),
            ("checkpoint_valid_task_missing_identity", True, "final-task", ...),
        )
        for case, checkpoint_present, checkpoint_task_id, task_id in invalid_cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_dir = root / "runs" / "paper_P1" / "auto_R1"
                run_dir.mkdir(parents=True)
                (root / "lemma_library").mkdir()
                (root / "lemma_library" / "P1.json").write_text(
                    json.dumps({"problem_id": "P1", "original_statement": statement, "proof": proof, "run_dir": str(run_dir)}),
                    encoding="utf-8",
                )
                (run_dir / "draft.json").write_text(
                    json.dumps({"proof": proof, "blueprint_markdown": blueprint}), encoding="utf-8"
                )
                (run_dir / "final_review.json").write_text(json.dumps(review), encoding="utf-8")
                task = {
                    "kind": "final_review",
                    "status": "completed",
                    "metadata": {"proof_sha256": proof_sha, "statement_sha256": statement_sha, "blueprint_sha256": blueprint_sha},
                    "result": {"review": review},
                }
                if task_id is not ...:
                    task["task_id"] = task_id
                state = {"gpt_tasks": [task], "checkpoints": {}}
                if checkpoint_present:
                    checkpoint = {
                        "payload_sha256": payload_sha,
                        "proof_sha256": proof_sha,
                        "statement_sha256": statement_sha,
                        "blueprint_sha256": blueprint_sha,
                        "review": review,
                    }
                    if checkpoint_task_id is not ...:
                        checkpoint["task_id"] = checkpoint_task_id
                    state["checkpoints"]["final_review"] = checkpoint
                (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
                record = load_evidence_record(root, "P1")
                self.assertIsNotNone(record)
                self.assertNotEqual(record["final_status"], "approved")
                manifest = build_dependency_manifest(
                    problem_id="P2",
                    body_calls=[{"dependency_id": "P1"}],
                    evidence_index={"P1": [record]},
                )
                self.assertNotEqual(manifest["dependencies"][0]["status"], "verified")
                self.assertFalse(manifest["ready_for_final_review"])
                self.assertFalse(manifest["ready_for_publication"])

        for checkpoint_present in (False, True):
            with self.subTest(case="valid_identity", checkpoint_present=checkpoint_present), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_dir = root / "runs" / "paper_P1" / "auto_R1"
                run_dir.mkdir(parents=True)
                (root / "lemma_library").mkdir()
                (root / "lemma_library" / "P1.json").write_text(
                    json.dumps({"problem_id": "P1", "original_statement": statement, "proof": proof, "run_dir": str(run_dir)}),
                    encoding="utf-8",
                )
                (run_dir / "draft.json").write_text(
                    json.dumps({"proof": proof, "blueprint_markdown": blueprint}), encoding="utf-8"
                )
                (run_dir / "final_review.json").write_text(json.dumps(review), encoding="utf-8")
                task = {
                    "task_id": "final-task",
                    "kind": "final_review",
                    "status": "completed",
                    "metadata": {"proof_sha256": proof_sha, "statement_sha256": statement_sha, "blueprint_sha256": blueprint_sha},
                    "result": {"review": review},
                }
                state = {"problem_id": "paper_P1", "status": "completed", "gpt_tasks": [task], "checkpoints": {}}
                if checkpoint_present:
                    state["checkpoints"]["final_review"] = {
                        "task_id": "final-task",
                        "payload_sha256": payload_sha,
                        "proof_sha256": proof_sha,
                        "statement_sha256": statement_sha,
                        "blueprint_sha256": blueprint_sha,
                        "review": review,
                    }
                (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
                (run_dir / "report.json").write_text(
                    json.dumps({"run_id": "R1", "problem_id": "paper_P1", "run_dir": str(run_dir), "status": "completed"}),
                    encoding="utf-8",
                )
                self.assertEqual(load_evidence_record(root, "P1")["final_status"], "approved")

    def test_history_current_approval_without_checkpoint_requires_exact_task_identity(self) -> None:
        review = {"approved": True, "issues": []}
        proof = "proof"
        statement = "P=>Q"
        blueprint = f"## statement\n{statement}\n\n## proof\n{proof}\n"
        proof_sha = hashlib.sha256(proof.encode("utf-8")).hexdigest()
        statement_sha = hashlib.sha256(statement.encode("utf-8")).hexdigest()
        blueprint_sha = hashlib.sha256(blueprint.encode("utf-8")).hexdigest()
        for case, task_id in (("missing", ...), ("null", None), ("empty", ""), ("integer", 1), ("whitespace", "   "), ("valid", "final-task")):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_dir = root / "runs" / "paper_P1" / "auto_R1"
                run_dir.mkdir(parents=True)
                (root / "lemma_library").mkdir()
                (root / "lemma_library" / "P1.json").write_text(
                    json.dumps({"problem_id": "P1", "original_statement": statement}), encoding="utf-8"
                )
                task = {
                    "kind": "final_review",
                    "status": "completed",
                    "metadata": {"proof_sha256": proof_sha, "statement_sha256": statement_sha, "blueprint_sha256": blueprint_sha},
                    "result": {"review": review},
                }
                if task_id is not ...:
                    task["task_id"] = task_id
                state = {"problem_id": "paper_P1", "status": "completed", "gpt_tasks": [task], "checkpoints": {}}
                (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
                (run_dir / "report.json").write_text(
                    json.dumps({"run_id": "R1", "problem_id": "paper_P1", "status": "completed"}), encoding="utf-8"
                )
                (run_dir / "draft.json").write_text(
                    json.dumps({"proof": proof, "blueprint_markdown": blueprint, "proof_status": "unconditional"}),
                    encoding="utf-8",
                )
                (run_dir / "final_review.json").write_text(json.dumps(review), encoding="utf-8")
                final = build_recovery_view(root, run_dir)["review"]["final"]
                if task_id == "final-task":
                    self.assertEqual(final["current_version_status"], "approved")
                else:
                    self.assertNotEqual(final["current_version_status"], "approved")

    def test_run_auto_rejects_non_boolean_resume_before_loading_or_writing(self) -> None:
        for resume in ("false", "true", 1, 0, None):
            with self.subTest(resume=resume), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with self.assertRaisesRegex(AutoError, "resume must be a boolean"):
                    run_auto(root, root / "missing-plan.json", resume=resume)
                self.assertFalse((root / "runs").exists())

    def test_step5_client_requires_boolean_ok_and_preserves_boolean_false_failures(self) -> None:
        client = Step5Client(Path("unused.ps1"))
        for payload in (
            {"ok": "false"},
            {"ok": "true"},
            {"ok": 1},
            {"ok": 0},
            {"ok": None},
            {},
        ):
            with self.subTest(payload=payload), patch(
                "rethlas_step5.protocol.subprocess.run",
                return_value=SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0),
            ):
                with self.assertRaisesRegex(RuntimeError, "ok.*boolean"):
                    client.request([])
        for ok in (False, True):
            payload = {"ok": ok, "http_status": 200, "model": "step-5", "content": "{}", "finish_reason": "stop"}
            with self.subTest(ok=ok), patch(
                "rethlas_step5.protocol.subprocess.run",
                return_value=SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0),
            ):
                self.assertIs(client.request([])["ok"], ok)

    def test_probe_step5_rejects_api_failure_before_saving(self) -> None:
        for payload in ({"ok": False}, {"ok": "false"}, {"ok": 1}, {}):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp, patch(
                "rethlas_step5.orchestrator.PROJECT_ROOT", Path(tmp)
            ), patch(
                "rethlas_step5.protocol.subprocess.run",
                return_value=SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0),
            ):
                root = Path(tmp)
                with self.assertRaises(RuntimeError):
                    _probe_step5()
                self.assertFalse((root / "runs").exists())

    def test_probe_step5_cli_returns_nonzero_on_api_failure(self) -> None:
        with patch("sys.argv", ["rethlas", "probe-step5"]), patch(
            "rethlas_step5.orchestrator._probe_step5", side_effect=RuntimeError("API failed")
        ), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(), 2)
        self.assertEqual(json.loads(output.getvalue())["status"], "step5_api_failed")

    def test_dependency_manifest_requires_boolean_allow_not_ready(self) -> None:
        manifest = build_dependency_manifest(
            problem_id="P2",
            body_calls=[{"dependency_id": "P1"}],
            evidence_index={},
        )
        self.assertFalse(manifest["ready_for_final_review"])
        self.assertTrue(validate_dependency_manifest(manifest, allow_not_ready=True))
        self.assertFalse(validate_dependency_manifest(manifest, allow_not_ready=False))
        for value in ("true", "false", 1, 0, None):
            with self.subTest(value=value):
                self.assertFalse(validate_dependency_manifest(manifest, allow_not_ready=value))

    def test_path_like_dependency_declarations_are_rejected_for_both_fields(self) -> None:
        for field in ("packet_suggested", "draft_declared"):
            for value in ("V1_04/V2_02", "V1_04\\V2_02", "  V1_04/V2_02  ", "  V1_04\\V2_02  "):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        suggested_dependency_ids([value], field=field)
            self.assertEqual(suggested_dependency_ids(["see V1_04 and V2_02 for details"], field=field), [])
            self.assertEqual(suggested_dependency_ids(["V1_04", "historical prose"], field=field), ["V1_04"])
        with self.assertRaises(ValueError):
            build_dependency_manifest(
                problem_id="P2",
                body_calls=[],
                evidence_index={},
                packet_suggested=["V1_04/V2_02"],
            )
        for field in ("packet_suggested", "draft_declared"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                _manifest_for_view(
                    Path("unused"),
                    {"problem_id": "P2", "dependencies": {field: ["V1_04/V2_02"]}},
                )
        prose_manifest = _manifest_for_view(
            Path("unused"),
            {
                "problem_id": "P2",
                "dependencies": {
                    "packet_suggested": ["see V1_04 and V2_02 for details"],
                    "draft_declared": ["historical prose without a path"],
                    "body_references": [],
                },
            },
        )
        self.assertEqual(prose_manifest["dependencies"], [])
        self.assertTrue(prose_manifest["ready_for_final_review"])


if __name__ == "__main__":
    unittest.main()

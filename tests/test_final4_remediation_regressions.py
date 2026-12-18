from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from rethlas_step5.auto import AutoError, _validate_draft_blueprint, auto_draft_validator, run_auto, validate_auto_draft_response
from rethlas_step5.acceptance import run_zero_gpt_acceptance, strict_negative_control_rejection, strict_verification_pass
from rethlas_step5.batch import _validate_reused_run, build_plan, run_batch, save_library_entry
from rethlas_step5.dependencies import build_dependency_manifest
from rethlas_step5.history import build_recovery_view
from rethlas_step5.ledger import Ledger
from rethlas_step5.modes import ExternalActionBlocked
from rethlas_step5.offline_pipeline import _manifest_for_view
from rethlas_step5.orchestrator import _probe_step5, main
from rethlas_step5.recovery_packs import load_evidence_record
from rethlas_step5.review_queue import ReviewQueue
from rethlas_step5.runner import Step5Runner
from rethlas_step5.verification_service import VerificationService
from tests.test_auto_revisions import FakeCodex, FakeMemory, FakeRunner, FakeService, FakeWorker
from tests.test_review_queue import dependency_manifest


class CompletedWorker(FakeWorker):
    def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
        self.verify_calls += 1
        if self.verify_calls == 1:
            return {
                "http_status": 200,
                "report": {"verdict": "wrong", "verification_report": {"critical_errors": ["negative control flaw"], "gaps": []}},
            }
        return {
            "http_status": 200,
            "report": {"verdict": "correct", "verification_report": {"critical_errors": [], "gaps": []}},
        }


def worker_with_status(status: dict):
    class StatusWorker(CompletedWorker):
        def artifact_status(self, problem_id: str) -> dict:
            return status

    return StatusWorker


class BlueprintStatementIdentityTests(unittest.TestCase):
    def draft(self, statement_section: str, proof: str = "Proof body."):
        blueprint = f"# Draft\n\n## statement\n\n{statement_section}\n\n## proof\n\n{proof}\n"
        return {
            "blueprint_markdown": blueprint,
            "blueprint_sha256": hashlib.sha256(blueprint.encode("utf-8")).hexdigest(),
            "proof": proof,
            "branch": "B",
            "current_conclusion": "complete",
            "proof_or_counterexample": proof,
            "dependencies": [],
            "unresolved_gaps": [],
            "next_step": "verify",
            "proof_status": "unconditional",
            "conditional_assumptions": [],
        }

    def test_auto_rejects_foreign_statement_that_contains_active_text(self) -> None:
        statement = "Let x = 1."
        draft = self.draft(f"{statement} Moreover, assume x is forbidden.")
        artifact = {"sha256": draft["blueprint_sha256"]}
        with self.assertRaisesRegex(AutoError, "statement"):
            _validate_draft_blueprint(draft, artifact, statement=statement, allow_conditional=False)

    def test_auto_requires_active_text_in_statement_section_not_proof(self) -> None:
        statement = "Let x = 1."
        draft = self.draft("A different statement.", proof=f"{statement}\nProof body.")
        artifact = {"sha256": draft["blueprint_sha256"]}
        with self.assertRaisesRegex(AutoError, "statement"):
            _validate_draft_blueprint(draft, artifact, statement=statement, allow_conditional=False)

    def test_auto_accepts_exact_normalized_statement(self) -> None:
        statement = "Let x = 1."
        draft = self.draft(f"  {statement}  ")
        draft["blueprint_markdown"] = draft["blueprint_markdown"].replace("\n", "\r\n")
        draft["blueprint_sha256"] = hashlib.sha256(draft["blueprint_markdown"].encode("utf-8")).hexdigest()
        artifact = {"sha256": draft["blueprint_sha256"]}
        self.assertEqual(
            _validate_draft_blueprint(draft, artifact, statement=statement, allow_conditional=False),
            draft["blueprint_sha256"],
        )

    def make_batch_run(self, root: Path, statement_section: str, *, problem_id: str = "1"):
        statement = "Let x = 1."
        proof = "Proof body."
        draft = self.draft(statement_section, proof)
        project_root = root / "projects"
        report_problem_id = f"paper_{problem_id}"
        run_dir = project_root / "runs" / report_problem_id / "auto_R1"
        run_dir.mkdir(parents=True)
        (run_dir / "draft.json").write_text(json.dumps(draft), encoding="utf-8")
        actual = {
            "http_status": 200,
            "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
            "statement_sha256": hashlib.sha256(statement.encode("utf-8")).hexdigest(),
            "report": {"verdict": "correct", "verification_report": {"critical_errors": [], "gaps": []}},
        }
        (run_dir / "actual_1.json").write_text(json.dumps(actual), encoding="utf-8")
        metadata = {
            "proof_sha256": actual["proof_sha256"],
            "statement_sha256": actual["statement_sha256"],
            "blueprint_sha256": draft["blueprint_sha256"],
        }
        task = {"task_id": "final-task", "kind": "final_review", "status": "completed", "metadata": metadata, "result": {"review": {"approved": True, "issues": []}}}
        report = {
            "status": "completed",
            "problem_id": report_problem_id,
            "run_id": "R1",
            "run_dir": str(run_dir),
            "proof_status": "unconditional",
            "review_statement_sha256": actual["statement_sha256"],
            "artifacts": {"blueprint": {"sha256": draft["blueprint_sha256"]}},
            "gpt_tasks": [task],
            "verification_reports": {"actual_1": "actual_1.json"},
        }
        review = task["result"]["review"]
        payload_sha256 = hashlib.sha256(
            json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        state = {
            "problem_id": report_problem_id,
            "status": "completed",
            "artifacts": report["artifacts"],
            "gpt_tasks": [{**task, "metadata": dict(metadata), "result": {"review": dict(review)}}],
            "checkpoints": {
                "final_review": {
                    "task_id": "final-task",
                    "payload_sha256": payload_sha256,
                    "proof_sha256": actual["proof_sha256"],
                    "statement_sha256": actual["statement_sha256"],
                    "blueprint_sha256": draft["blueprint_sha256"],
                    "review": review,
                }
            },
        }
        (run_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
        (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
        (run_dir / "final_review.json").write_text(json.dumps(review), encoding="utf-8")
        return project_root, run_dir, statement, report

    def assert_batch_reuse_rejected_before_writes(self, root: Path, project_root: Path, problem_id: str, statement: str) -> None:
        problems = root / "problems"
        problems.mkdir()
        (problems / f"{problem_id}.md").write_text(statement, encoding="utf-8")
        library = root / "library"
        run_dir = project_root / "runs" / f"paper_{problem_id}" / "auto_R1"
        quota_reader = Mock(side_effect=AssertionError("invalid reused run must not query quota"))
        auto_runner = Mock(side_effect=AssertionError("invalid reused run must not invoke auto"))
        config = {
            "project_root": project_root,
            "problem_dir": problems,
            "library_dir": library,
            "only_problems": [problem_id],
            "reused": {problem_id: {"run_dir": str(run_dir)}},
        }
        with self.assertRaisesRegex(ValueError, "final.review|state|checkpoint"):
            run_batch(config, quota_reader=quota_reader, auto_runner=auto_runner)
        quota_reader.assert_not_called()
        auto_runner.assert_not_called()
        self.assertEqual(list(library.iterdir()), [])

    def test_batch_reuse_accepts_authenticated_final_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root, run_dir, statement, report = self.make_batch_run(Path(tmp), "Let x = 1.")
            _validate_reused_run(project_root, "1", statement, run_dir, report)

    def test_batch_rejects_authoritative_final_review_rejection_before_library_writes(self) -> None:
        for case in ("coherent_rejection", "task_rejected", "state_blocked", "foreign_state", "state_blueprint_mismatch"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                project_root, run_dir, statement, _ = self.make_batch_run(root, "Let x = 1.", problem_id="V1_1")
                state_path = run_dir / "state.json"
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if case == "coherent_rejection":
                    review = {"approved": False, "issues": ["authoritative rejection"]}
                    state["gpt_tasks"][0]["result"]["review"] = review
                    state["checkpoints"]["final_review"]["review"] = review
                    state["checkpoints"]["final_review"]["payload_sha256"] = hashlib.sha256(
                        json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest()
                    (run_dir / "final_review.json").write_text(json.dumps(review), encoding="utf-8")
                elif case == "task_rejected":
                    state["gpt_tasks"][0]["result"]["review"] = {"approved": False, "issues": ["state rejection"]}
                elif case == "state_blocked":
                    state["status"] = "blocked"
                elif case == "foreign_state":
                    state["problem_id"] = "paper_V1_2"
                else:
                    state["artifacts"]["blueprint"]["sha256"] = "0" * 64
                state_path.write_text(json.dumps(state), encoding="utf-8")
                self.assert_batch_reuse_rejected_before_writes(root, project_root, "V1_1", statement)

    def test_batch_rejects_authoritative_final_review_hash_mismatch_before_library_writes(self) -> None:
        for source in ("task", "checkpoint"):
            for field in ("proof_sha256", "statement_sha256", "blueprint_sha256"):
                with self.subTest(source=source, field=field), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    project_root, run_dir, statement, _ = self.make_batch_run(root, "Let x = 1.", problem_id="V1_1")
                    state_path = run_dir / "state.json"
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                    if source == "task":
                        state["gpt_tasks"][0]["metadata"][field] = "0" * 64
                    else:
                        state["checkpoints"]["final_review"][field] = "0" * 64
                    state_path.write_text(json.dumps(state), encoding="utf-8")
                    self.assert_batch_reuse_rejected_before_writes(root, project_root, "V1_1", statement)

    def test_batch_rejects_final_review_file_mismatch_before_library_writes(self) -> None:
        for payload in ({"approved": False, "issues": ["raw rejection"]}, {"approved": True, "issues": ["different result"]}, []):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                project_root, run_dir, statement, _ = self.make_batch_run(root, "Let x = 1.", problem_id="V1_1")
                (run_dir / "final_review.json").write_text(json.dumps(payload), encoding="utf-8")
                self.assert_batch_reuse_rejected_before_writes(root, project_root, "V1_1", statement)

    def test_batch_rejects_unauthenticated_final_review_before_library_writes(self) -> None:
        cases = ("missing_state", "malformed_state", "non_object_state", "missing_final_review", "missing_checkpoint", "malformed_checkpoint", "missing_checkpoint_task", "foreign_report_task")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                problem_id = "V1_1"
                project_root, run_dir, statement, report = self.make_batch_run(root, "Let x = 1.", problem_id=problem_id)
                state_path = run_dir / "state.json"
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if case == "missing_state":
                    state_path.unlink()
                elif case == "malformed_state":
                    state_path.write_text("{bad", encoding="utf-8")
                elif case == "non_object_state":
                    state_path.write_text("[]", encoding="utf-8")
                elif case == "missing_final_review":
                    (run_dir / "final_review.json").unlink()
                elif case == "missing_checkpoint":
                    state["checkpoints"].pop("final_review")
                elif case == "malformed_checkpoint":
                    state["checkpoints"]["final_review"] = "approved"
                elif case == "missing_checkpoint_task":
                    state["checkpoints"]["final_review"]["task_id"] = "missing-task"
                else:
                    report["gpt_tasks"][0]["task_id"] = "foreign-report-task"
                    (run_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
                if case not in {"missing_state", "malformed_state", "non_object_state"}:
                    state_path.write_text(json.dumps(state), encoding="utf-8")
                self.assert_batch_reuse_rejected_before_writes(root, project_root, problem_id, statement)

    def test_batch_rejects_foreign_statement_that_contains_active_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root, run_dir, statement, report = self.make_batch_run(
                Path(tmp), "Let x = 1. Moreover, assume x is forbidden."
            )
            with self.assertRaisesRegex(ValueError, "statement"):
                _validate_reused_run(project_root, "1", statement, run_dir, report)

    def test_batch_requires_active_text_in_statement_section_not_proof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root, run_dir, statement, report = self.make_batch_run(
                Path(tmp), "A different statement."
            )
            draft_path = run_dir / "draft.json"
            draft = json.loads(draft_path.read_text(encoding="utf-8"))
            draft["blueprint_markdown"] += f"\n{statement}\n"
            draft["blueprint_sha256"] = hashlib.sha256(draft["blueprint_markdown"].encode("utf-8")).hexdigest()
            draft_path.write_text(json.dumps(draft), encoding="utf-8")
            report["artifacts"]["blueprint"]["sha256"] = draft["blueprint_sha256"]
            report["gpt_tasks"][0]["metadata"]["blueprint_sha256"] = draft["blueprint_sha256"]
            with self.assertRaisesRegex(ValueError, "statement"):
                _validate_reused_run(project_root, "1", statement, run_dir, report)


class PublishedCheckpointTests(unittest.TestCase):
    def make_completed_run(self, root: Path, status: dict):
        plan = {
            "problem_id": "paper_P1",
            "run_id": "R1",
            "negative_control": {"label": "bad", "proof": "bad"},
        }
        plan_path = root / "plan.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        with (
            patch("rethlas_step5.auto.WorkerClient", worker_with_status(status)),
            patch("rethlas_step5.auto.MemoryStore", FakeMemory),
            patch("rethlas_step5.auto.Step5Runner", return_value=FakeRunner()),
            patch("rethlas_step5.auto.CodexClient", FakeCodex),
            patch("rethlas_step5.auto.VerificationService", FakeService),
        ):
            report = run_auto(root, plan_path)
        self.assertEqual(report["status"], "completed", report.get("error"))
        return plan_path, root / report["run_dir"] / "state.json"

    def test_resume_rejects_unauthenticated_published_checkpoint(self) -> None:
        cases = ("non_dict", "wrong_hash", "missing_report_path", "artifact_missing", "artifact_status_false")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan_path, state_path = self.make_completed_run(
                    root, {"blueprint_exists": True, "verified_exists": True}
                )
                status = {"blueprint_exists": True, "verified_exists": True}
                if case == "artifact_status_false":
                    status["verified_exists"] = False
                state = json.loads(state_path.read_text(encoding="utf-8"))
                published = state["checkpoints"]["published"]
                if case == "non_dict":
                    published = "foreign"
                elif case == "wrong_hash":
                    published = {**published, "sha256": "0" * 64}
                elif case == "missing_report_path":
                    published = {"sha256": published["sha256"]}
                elif case == "artifact_missing":
                    state["artifacts"]["verified"] = {"sha256": published["sha256"], "report_path": "other.json"}
                state["checkpoints"]["published"] = published
                state_path.write_text(json.dumps(state), encoding="utf-8")
                before = state_path.read_bytes()
                with (
                    patch("rethlas_step5.auto.WorkerClient", worker_with_status(status)),
                    patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                    patch("rethlas_step5.auto.Step5Runner", return_value=FakeRunner()),
                    patch("rethlas_step5.auto.CodexClient", FakeCodex),
                    patch("rethlas_step5.auto.VerificationService", FakeService),
                ):
                    if case == "non_dict":
                        with self.assertRaisesRegex(AutoError, r"checkpoints\.published.*object"):
                            run_auto(root, plan_path, resume=True)
                    else:
                        resumed = run_auto(root, plan_path, resume=True)
                if case == "non_dict":
                    self.assertEqual(state_path.read_bytes(), before)
                else:
                    self.assertEqual(resumed["status"], "blocked")
                    self.assertIn("published", resumed["error"])

    def test_resume_accepts_authenticated_published_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path, state_path = self.make_completed_run(
                root, {"blueprint_exists": True, "verified_exists": True}
            )
            with (
                patch("rethlas_step5.auto.WorkerClient", worker_with_status({"blueprint_exists": True, "verified_exists": True})),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", return_value=FakeRunner()),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                resumed = run_auto(root, plan_path, resume=True)
            self.assertEqual(resumed["status"], "completed", resumed.get("error"))
            self.assertTrue(state_path.is_file())


class ReviewQueueAuthenticationTests(unittest.TestCase):
    def add_packet(self, queue: ReviewQueue, packet: dict, problem_id: str = "V6_01") -> None:
        queue.add(problem_id, "local_revision", packet, stage="actual", verifier_version="v1", prompt_version="p1")

    def missing_manifest(self) -> dict:
        return build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[
                {"dependency_id": "V1_04", "usage_locations": ["L1"], "satisfied_here": "here"},
                {"dependency_id": "V1_05", "usage_locations": ["L2"], "satisfied_here": "here"},
            ],
            evidence_index={},
        )

    def test_problem_id_argument_packet_and_manifest_must_match(self) -> None:
        record = dependency_manifest()["dependencies"][0]["evidence"]
        manifest = build_dependency_manifest(
            problem_id="foreign",
            body_calls=[{"dependency_id": "V1_04", "usage_locations": ["L1"], "satisfied_here": "here"}],
            evidence_index={"V1_04": [record]},
        )
        with tempfile.TemporaryDirectory() as tmp:
            queue = ReviewQueue(Path(tmp), evidence_loader=lambda dependency_id: record)
            packet = {"problem_id": "foreign", "dependency_manifest": manifest}
            with self.assertRaisesRegex(ValueError, "problem_id"):
                self.add_packet(queue, packet)
            self.assertEqual(queue.list(), [])

    def test_packet_problem_id_is_required(self) -> None:
        record = dependency_manifest()["dependencies"][0]["evidence"]
        with tempfile.TemporaryDirectory() as tmp:
            queue = ReviewQueue(Path(tmp), evidence_loader=lambda dependency_id: record)
            packet = {"dependency_manifest": dependency_manifest()}
            with self.assertRaisesRegex(ValueError, "problem_id"):
                self.add_packet(queue, packet)
            self.assertEqual(queue.list(), [])

    def test_every_missing_dependency_is_authenticated_as_none(self) -> None:
        calls = []

        def loader(dependency_id: str):
            calls.append(dependency_id)
            return None

        with tempfile.TemporaryDirectory() as tmp:
            queue = ReviewQueue(Path(tmp), evidence_loader=loader)
            self.add_packet(queue, {"problem_id": "V6_01", "dependency_manifest": self.missing_manifest()})
            self.assertEqual(calls, ["V1_04", "V1_05"])
            self.assertEqual(len(queue.list()), 1)

    def test_missing_dependency_cannot_claim_authenticated_evidence(self) -> None:
        record = dependency_manifest()["dependencies"][0]["evidence"]
        with tempfile.TemporaryDirectory() as tmp:
            queue = ReviewQueue(Path(tmp), evidence_loader=lambda dependency_id: record)
            packet = {"problem_id": "V6_01", "dependency_manifest": self.missing_manifest()}
            with self.assertRaisesRegex(ValueError, "authenticated"):
                self.add_packet(queue, packet)
            self.assertEqual(queue.list(), [])

    def test_missing_dependency_loader_failure_blocks_enqueue(self) -> None:
        def loader(dependency_id: str):
            raise RuntimeError("authoritative source unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            queue = ReviewQueue(Path(tmp), evidence_loader=loader)
            packet = {"problem_id": "V6_01", "dependency_manifest": self.missing_manifest()}
            with self.assertRaisesRegex(ValueError, "cannot authenticate"):
                self.add_packet(queue, packet)
            self.assertEqual(queue.list(), [])

    def test_missing_dependency_requires_authoritative_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = ReviewQueue(Path(tmp))
            packet = {"problem_id": "V6_01", "dependency_manifest": self.missing_manifest()}
            with self.assertRaisesRegex(ValueError, "evidence_loader"):
                self.add_packet(queue, packet)
            self.assertEqual(queue.list(), [])


class OfflineDependencyReadinessTests(unittest.TestCase):
    def view(self, suggested: list[str]) -> dict:
        return {
            "problem_id": "P",
            "dependencies": {
                "packet_suggested": suggested,
                "body_references": [],
                "draft_declared": [],
                "original_assumptions": [],
                "extra_assumptions": [],
            },
        }

    def test_invalid_dependency_id_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.offline_pipeline.load_evidence_record", return_value=None
        ) as loader:
            with self.assertRaisesRegex(ValueError, "dependency_id"):
                _manifest_for_view(Path(tmp), self.view(["../escape"]))
            loader.assert_not_called()

    def test_draft_declared_prose_is_preserved_without_becoming_a_dependency_id(self) -> None:
        view = self.view([])
        view["dependencies"]["draft_declared"] = ["Sobolev and Hölder inequalities", "D"]
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.offline_pipeline.load_evidence_record", return_value=None
        ):
            manifest = _manifest_for_view(Path(tmp), view)
        self.assertEqual([item["dependency_id"] for item in manifest["dependencies"]], ["D"])
        self.assertFalse(manifest["ready_for_final_review"])

    def test_packet_suggested_dependency_with_bad_evidence_blocks_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.offline_pipeline.load_evidence_record", side_effect=ValueError("tampered evidence")
        ):
            manifest = _manifest_for_view(Path(tmp), self.view(["D"]))
            self.assertEqual([item["dependency_id"] for item in manifest["dependencies"]], ["D"])
            self.assertEqual(manifest["dependencies"][0]["status"], "missing")
            self.assertFalse(manifest["ready_for_final_review"])
            self.assertFalse(manifest["ready_for_publication"])

    def test_packet_suggested_missing_dependency_blocks_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.offline_pipeline.load_evidence_record", return_value=None
        ):
            manifest = _manifest_for_view(Path(tmp), self.view(["D"]))
            self.assertEqual([item["dependency_id"] for item in manifest["dependencies"]], ["D"])
            self.assertFalse(manifest["ready_for_final_review"])
            self.assertFalse(manifest["ready_for_publication"])


class LibraryAndStatusPathTests(unittest.TestCase):
    def test_save_library_entry_rejects_unsafe_problem_id_before_writes(self) -> None:
        for problem_id in ("../escape", "nested/name", "nested\\name", "..", "CON", "/absolute"):
            with self.subTest(problem_id=problem_id), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                library_dir = root / "library"
                with self.assertRaisesRegex(ValueError, "problem_id"):
                    save_library_entry(library_dir, {"problem_id": problem_id, "status": "test"})
                self.assertFalse(library_dir.exists())
                self.assertEqual(list(root.glob("*.json")), [])

    def test_status_problem_id_cannot_escape_state_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "state").mkdir()
            (root / "escape.json").write_text(json.dumps({"problem_id": "foreign"}), encoding="utf-8")
            with patch("rethlas_step5.orchestrator.PROJECT_ROOT", root), redirect_stdout(io.StringIO()):
                result = main(["status", "--problem-id", "../escape"])
            self.assertEqual(result, 2)

    def test_status_problem_id_accepts_strict_component(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "state").mkdir()
            (root / "state" / "V1_01.json").write_text(json.dumps({"problem_id": "V1_01"}), encoding="utf-8")
            with patch("rethlas_step5.orchestrator.PROJECT_ROOT", root), redirect_stdout(io.StringIO()):
                result = main(["status", "--problem-id", "V1_01"])
            self.assertEqual(result, 0)


class HistoricalBlueprintAuthenticationTests(unittest.TestCase):
    def make_project(self, root: Path, *, metadata_blueprint: str | None, checkpoint_blueprint: str | None = "same"):
        run_dir = root / "runs" / "paper_P1" / "auto_R1"
        run_dir.mkdir(parents=True)
        proof = "proof"
        statement = "P=>Q"
        blueprint = "## statement\nP=>Q\n\n## proof\nproof\n"
        proof_sha = hashlib.sha256(proof.encode("utf-8")).hexdigest()
        statement_sha = hashlib.sha256(statement.encode("utf-8")).hexdigest()
        blueprint_sha = hashlib.sha256(blueprint.encode("utf-8")).hexdigest()
        (root / "lemma_library").mkdir()
        (root / "lemma_library" / "P1.json").write_text(
            json.dumps({"problem_id": "P1", "original_statement": statement, "proof": proof, "run_dir": str(run_dir)}),
            encoding="utf-8",
        )
        (run_dir / "draft.json").write_text(
            json.dumps({"proof": proof, "blueprint_markdown": blueprint, "proof_status": "unconditional"}),
            encoding="utf-8",
        )
        review = {"approved": True, "issues": []}
        (run_dir / "final_review.json").write_text(json.dumps(review), encoding="utf-8")
        metadata = {"proof_sha256": proof_sha, "statement_sha256": statement_sha}
        if metadata_blueprint == "same":
            metadata["blueprint_sha256"] = blueprint_sha
        elif metadata_blueprint is not None:
            metadata["blueprint_sha256"] = metadata_blueprint
        state = {
            "problem_id": "paper_P1",
            "status": "completed",
            "gpt_tasks": [{
                "task_id": "final-task",
                "kind": "final_review",
                "status": "completed",
                "metadata": metadata,
                "result": {"review": review},
            }],
        }
        if checkpoint_blueprint is not None:
            checkpoint = {
                "task_id": "final-task",
                "payload_sha256": hashlib.sha256(
                    json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "proof_sha256": proof_sha,
                "statement_sha256": statement_sha,
                "review": review,
            }
            if checkpoint_blueprint == "same":
                checkpoint["blueprint_sha256"] = blueprint_sha
            elif checkpoint_blueprint != "missing":
                checkpoint["blueprint_sha256"] = checkpoint_blueprint
            state["checkpoints"] = {"final_review": checkpoint}
        (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
        (run_dir / "report.json").write_text(
            json.dumps({"run_id": "R1", "problem_id": "paper_P1", "status": "completed"}), encoding="utf-8"
        )
        return run_dir, blueprint_sha

    def test_history_rejects_missing_or_foreign_metadata_blueprint_hash(self) -> None:
        for value in (None, "0" * 64):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                run_dir, _ = self.make_project(Path(tmp), metadata_blueprint=value, checkpoint_blueprint=None)
                view = build_recovery_view(Path(tmp), run_dir)
                self.assertNotEqual(view["review"]["final"]["current_version_status"], "approved")

    def test_history_rejects_missing_or_foreign_checkpoint_blueprint_hash(self) -> None:
        for value in ("missing", "0" * 64):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                run_dir, _ = self.make_project(Path(tmp), metadata_blueprint="same", checkpoint_blueprint=value)
                view = build_recovery_view(Path(tmp), run_dir)
                self.assertNotEqual(view["review"]["final"]["current_version_status"], "approved")

    def test_history_accepts_matching_blueprint_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, blueprint_sha = self.make_project(
                Path(tmp), metadata_blueprint="same", checkpoint_blueprint="same"
            )
            final = build_recovery_view(Path(tmp), run_dir)["review"]["final"]
            self.assertEqual(final["current_version_status"], "approved")
            self.assertEqual(final["blueprint_sha256"], blueprint_sha)

    def test_evidence_loader_rejects_missing_or_foreign_blueprint_hashes(self) -> None:
        for metadata_value, checkpoint_value in ((None, None), ("0" * 64, None), ("same", "missing"), ("same", "0" * 64)):
            with self.subTest(metadata=metadata_value, checkpoint=checkpoint_value), tempfile.TemporaryDirectory() as tmp:
                run_dir, _ = self.make_project(
                    Path(tmp), metadata_blueprint=metadata_value, checkpoint_blueprint=checkpoint_value
                )
                record = load_evidence_record(Path(tmp), "P1")
                self.assertNotEqual(record["final_status"], "approved")

    def test_evidence_loader_accepts_matching_blueprint_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, blueprint_sha = self.make_project(
                Path(tmp), metadata_blueprint="same", checkpoint_blueprint="same"
            )
            record = load_evidence_record(Path(tmp), "P1")
            self.assertEqual(record["final_status"], "approved")
            self.assertEqual(record["blueprint_sha256"], blueprint_sha)


class PreventiveModeGuardTests(unittest.TestCase):
    def test_zero_gpt_acceptance_blocks_before_clients_or_run_side_effects(self) -> None:
        for mode in ("replay", "explore"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan = root / "plan.json"
                plan.write_text("{}", encoding="utf-8")
                with (
                    patch("rethlas_step5.acceptance.WorkerClient") as worker,
                    patch("rethlas_step5.acceptance.Step5Client") as step5,
                    patch("rethlas_step5.acceptance.Step5Runner") as runner,
                ):
                    with self.assertRaises(ExternalActionBlocked):
                        run_zero_gpt_acceptance(root, plan, mode=mode)
                worker.assert_not_called()
                step5.assert_not_called()
                runner.assert_not_called()
                self.assertFalse((root / "runs").exists())

    def test_probe_step5_blocks_before_client_construction(self) -> None:
        with patch("rethlas_step5.orchestrator.Step5Client") as client:
            with self.assertRaises(ExternalActionBlocked):
                _probe_step5(mode="replay")
        client.assert_not_called()

    def test_check_mcp_blocks_before_worker_construction(self) -> None:
        with patch("rethlas_step5.orchestrator.WorkerClient") as worker:
            with self.assertRaises(ExternalActionBlocked):
                main(["check-mcp", "--mode", "replay"])
        worker.assert_not_called()

    def test_acceptance_cli_passes_mode_to_acceptance_entry_point(self) -> None:
        report = {"status": "completed", "run_dir": "unused"}
        with patch("rethlas_step5.acceptance.run_zero_gpt_acceptance", return_value=report) as acceptance:
            with redirect_stdout(io.StringIO()):
                result = main(["acceptance-zero-gpt", "--plan", "unused.json", "--mode", "replay"])
        self.assertEqual(result, 0)
        self.assertEqual(acceptance.call_args.kwargs["mode"], "replay")


class BatchCliStatusTests(unittest.TestCase):
    def test_completed_selected_is_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "batch.json"
            config_path.write_text("{}", encoding="utf-8")
            report = {"status": "completed_selected", "entries": [], "quota_events": [], "stopped_before": None}
            with patch("rethlas_step5.batch.run_batch", return_value=report):
                with redirect_stdout(io.StringIO()):
                    result = main(["batch", "--config", str(config_path)])
        self.assertEqual(result, 0)


class StrictAllowConditionalTests(unittest.TestCase):
    def test_auto_validator_rejects_non_boolean_plan_value(self) -> None:
        for value in (0, 1, "false", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "allow_conditional"):
                    auto_draft_validator({"allow_conditional": value})

    def test_draft_validator_requires_real_boolean_argument(self) -> None:
        payload = {
            "branch": "B",
            "current_conclusion": "done",
            "proof_or_counterexample": "proof",
            "proof": "proof",
            "blueprint_markdown": "## statement\nx\n\n## proof\n\nproof\n",
            "dependencies": [],
            "unresolved_gaps": [],
            "next_step": "verify",
            "proof_status": "unconditional",
            "conditional_assumptions": [],
        }
        with self.assertRaisesRegex(ValueError, "allow_conditional"):
            validate_auto_draft_response(payload, allow_conditional=1)

    def test_run_auto_rejects_non_boolean_before_run_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps({
                "problem_id": "paper_P1",
                "run_id": "R1",
                "negative_control": {"label": "bad", "proof": "bad"},
                "allow_conditional": 0,
            }), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", FakeWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", return_value=FakeRunner()),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                with self.assertRaisesRegex(ValueError, "allow_conditional"):
                    run_auto(root, plan_path)
            self.assertFalse((root / "runs").exists())

    def test_build_plan_requires_real_boolean(self) -> None:
        with self.assertRaisesRegex(ValueError, "allow_conditional"):
            build_plan(
                "1",
                "R1",
                {"gpt_max": 4, "step5_max": 10, "max_seconds": 100},
                {},
                1000,
                {"label": "bad", "proof": "bad"},
                allow_conditional="false",
            )

    def test_run_batch_rejects_non_boolean_before_directory_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library_dir = root / "library"
            config = {
                "project_root": str(root),
                "problem_dir": str(root / "problems"),
                "library_dir": str(library_dir),
                "allow_conditional": 1,
            }
            with self.assertRaisesRegex(ValueError, "allow_conditional"):
                run_batch(config)
            self.assertFalse(library_dir.exists())
            self.assertFalse((root / "test_plans").exists())


class StrictHttpStatusTests(unittest.TestCase):
    def test_acceptance_helpers_reject_float_http_status(self) -> None:
        verification_report = {"critical_errors": [], "gaps": []}
        correct = {"http_status": 200.0, "report": {"verdict": "correct", "verification_report": verification_report}}
        wrong = {"http_status": 200.0, "report": {"verdict": "wrong", "verification_report": {"critical_errors": ["flaw"], "gaps": []}}}
        self.assertFalse(strict_verification_pass(correct))
        self.assertFalse(strict_negative_control_rejection(wrong))
        self.assertTrue(strict_verification_pass({**correct, "http_status": 200}))
        self.assertTrue(strict_negative_control_rejection({**wrong, "http_status": 200}))

    def test_verification_health_rejects_float_status(self) -> None:
        with patch("rethlas_step5.verification_service.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.status = 200.0
            self.assertFalse(VerificationService.healthy())
            urlopen.return_value.__enter__.return_value.status = 200
            self.assertTrue(VerificationService.healthy())

    def test_runner_rejects_float_status_before_accepting_response(self) -> None:
        class FloatStatusClient:
            def request(self, messages, max_tokens=8192):
                return {
                    "ok": True,
                    "http_status": 200.0,
                    "model": "step-5",
                    "finish_reason": "stop",
                    "content": json.dumps({
                        "branch": "B",
                        "current_conclusion": "done",
                        "proof_or_counterexample": "proof",
                        "dependencies": [],
                        "unresolved_gaps": [],
                        "next_step": "verify",
                    }),
                }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = Ledger(root / "state.json", problem_id="P1", mode="strict", step5_max=5, gpt_max=0)
            runner = Step5Runner(FloatStatusClient(), ledger, root)
            with self.assertRaisesRegex(RuntimeError, "status"):
                runner.ask("draft", "prompt")

    def test_auto_rejects_float_verification_status(self) -> None:
        class FloatStatusWorker(CompletedWorker):
            def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
                result = super().verify_proof(statement, proof, timeout=timeout)
                if self.verify_calls > 1:
                    result["http_status"] = 200.0
                return result

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps({
                "problem_id": "paper_P1",
                "run_id": "R1",
                "negative_control": {"label": "bad", "proof": "bad"},
            }), encoding="utf-8")
            with (
                patch("rethlas_step5.auto.WorkerClient", FloatStatusWorker),
                patch("rethlas_step5.auto.MemoryStore", FakeMemory),
                patch("rethlas_step5.auto.Step5Runner", return_value=FakeRunner()),
                patch("rethlas_step5.auto.CodexClient", FakeCodex),
                patch("rethlas_step5.auto.VerificationService", FakeService),
            ):
                report = run_auto(root, plan_path)
            self.assertEqual(report["status"], "blocked")
            self.assertIn("HTTP 200.0", report["error"])


class ReconcileIdentityTests(unittest.TestCase):
    def make_case(self, root: Path, *, report_hashes: dict, metadata_hashes: dict | None = None):
        state_path = root / "state.json"
        ledger = Ledger(state_path, problem_id="p", mode="auto", step5_max=5, gpt_max=4)
        metadata = {
            "label": "actual_1",
            **(metadata_hashes if metadata_hashes is not None else {
                "proof_sha256": hashlib.sha256(b"proof").hexdigest(),
                "statement_sha256": hashlib.sha256(b"statement").hexdigest(),
            }),
        }
        task = ledger.reserve_gpt("verify_actual", metadata)
        ledger.fail_gpt(task["task_id"], "simulated lost response")
        report_path = root / "recovered.json"
        report_path.write_text(
            json.dumps({"http_status": 200, "report": {"verdict": "correct"}, **report_hashes}),
            encoding="utf-8",
        )
        return state_path, task["task_id"], report_path

    def test_reconcile_rejects_missing_foreign_or_conflicting_identity_hashes(self) -> None:
        proof_sha = hashlib.sha256(b"proof").hexdigest()
        statement_sha = hashlib.sha256(b"statement").hexdigest()
        valid = {"proof_sha256": proof_sha, "statement_sha256": statement_sha}
        cases = {
            "missing_both": {},
            "missing_proof": {"statement_sha256": statement_sha},
            "missing_statement": {"proof_sha256": proof_sha},
            "foreign_proof": {**valid, "proof_sha256": "0" * 64},
            "foreign_statement": {**valid, "statement_sha256": "0" * 64},
            "null_proof": {**valid, "proof_sha256": None},
        }
        for name, report_hashes in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                state_path, task_id, report_path = self.make_case(root, report_hashes=report_hashes)
                before = state_path.read_bytes()
                with redirect_stdout(io.StringIO()):
                    result = main([
                        "reconcile-verification",
                        "--state", str(state_path),
                        "--task-id", task_id,
                        "--report", str(report_path),
                    ])
                self.assertEqual(result, 2)
                self.assertEqual(state_path.read_bytes(), before)
                self.assertFalse((root / "verification_reports" / "actual_1.json").exists())

    def test_reconcile_rejects_task_without_authoritative_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path, task_id, report_path = self.make_case(
                root,
                report_hashes={"proof_sha256": "a" * 64, "statement_sha256": "b" * 64},
                metadata_hashes={},
            )
            before = state_path.read_bytes()
            with redirect_stdout(io.StringIO()):
                result = main([
                    "reconcile-verification",
                    "--state", str(state_path),
                    "--task-id", task_id,
                    "--report", str(report_path),
                ])
            self.assertEqual(result, 2)
            self.assertEqual(state_path.read_bytes(), before)
            self.assertFalse((root / "verification_reports" / "actual_1.json").exists())

    def test_reconcile_preserves_matching_raw_hashes(self) -> None:
        hashes = {"proof_sha256": "a" * 64, "statement_sha256": "b" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path, task_id, report_path = self.make_case(root, report_hashes=hashes, metadata_hashes=hashes)
            with redirect_stdout(io.StringIO()):
                result = main([
                    "reconcile-verification",
                    "--state", str(state_path),
                    "--task-id", task_id,
                    "--report", str(report_path),
                ])
            self.assertEqual(result, 0)
            wrapped = json.loads((root / "verification_reports" / "actual_1.json").read_text(encoding="utf-8"))
            self.assertEqual(wrapped["proof_sha256"], hashes["proof_sha256"])
            self.assertEqual(wrapped["statement_sha256"], hashes["statement_sha256"])


if __name__ == "__main__":
    unittest.main()

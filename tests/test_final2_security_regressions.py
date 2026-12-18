from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rethlas_step5.acceptance import run_zero_gpt_acceptance, strict_verification_pass
from rethlas_step5.auto import AutoError, run_auto
from rethlas_step5.orchestrator import main as orchestrator_main
from rethlas_step5.dependencies import build_dependency_manifest, validate_dependency_manifest
from rethlas_step5.ledger import Ledger
from rethlas_step5.modes import ExternalActionBlocked, ModeGuard
from rethlas_step5.publication import strict_publication_gate
from rethlas_step5.recovery_packs import load_evidence_record
from rethlas_step5.review_queue import ReviewQueue
from tests.test_auto_revisions import FakeCodex, FakeMemory, FakeRunner, FakeService, FakeWorker


class AcceptancePathValidationTests(unittest.TestCase):
    def test_acceptance_rejects_unsafe_ids_before_directory_state_or_worker_side_effects(self) -> None:
        for field in ("problem_id", "isolation_problem_id"):
            for value in (
                "../escaped_acceptance",
                "nested/name",
                "nested\\name",
                "CON",
                "nul.json",
                "absolute",
            ):
                with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    plan = {
                        "problem_id": "paper_P1",
                        "isolation_problem_id": "paper_P2",
                        "marker": "m",
                        "branch_a_claim": "false claim",
                        "branch_b_claim": "true claim",
                    }
                    if value == "absolute":
                        plan[field] = str(root / "absolute")
                    else:
                        plan[field] = value
                    plan_path = root / "plan.json"
                    plan_path.write_text(json.dumps(plan), encoding="utf-8")
                    with (
                        patch("rethlas_step5.acceptance.Ledger") as ledger,
                        patch("rethlas_step5.acceptance.WorkerClient") as worker,
                        patch("rethlas_step5.acceptance.Step5Runner") as runner,
                    ):
                        try:
                            run_zero_gpt_acceptance(root, plan_path)
                        except Exception as exc:
                            self.assertIsInstance(exc, ValueError)
                        else:
                            self.fail("unsafe acceptance id was accepted")
                    ledger.assert_not_called()
                    worker.assert_not_called()
                    runner.assert_not_called()
                    self.assertFalse((root / "runs").exists())
                    self.assertFalse((root / "absolute").exists())
                    if value == "../escaped_acceptance":
                        self.assertFalse((root / "escaped_acceptance").exists())


class AutoAuthorizationTests(unittest.TestCase):
    def plan(self, root: Path, **updates) -> Path:
        payload = {
            "problem_id": "paper_P1",
            "run_id": "R1",
            "negative_control": {"label": "bad", "proof": "bad"},
        }
        payload.update(updates)
        path = root / "plan.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_mode_guard_requires_an_actual_boolean_step5_flag(self) -> None:
        for mode in ("strict", "explore", "replay"):
            for value in ("false", "true", 0, 1, None):
                with self.subTest(mode=mode, value=value):
                    with self.assertRaises(ValueError):
                        ModeGuard(mode, step5_enabled=value)  # type: ignore[arg-type]

    def test_run_auto_rejects_non_boolean_enable_step5_before_side_effects(self) -> None:
        for mode in ("strict", "explore"):
            for value in ("false", "true", 0, 1, None):
                with self.subTest(mode=mode, value=value), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    plan_path = self.plan(root, enable_step5=value)
                    with (
                        patch("rethlas_step5.auto.Ledger", side_effect=RuntimeError("ledger reached")),
                        patch("rethlas_step5.auto.WorkerClient") as worker,
                    ):
                        try:
                            run_auto(root, plan_path, mode=mode)
                        except Exception as exc:
                            self.assertIsInstance(exc, ValueError)
                        else:
                            self.fail("non-boolean enable_step5 was accepted")
                    worker.assert_not_called()
                    self.assertFalse((root / "runs").exists())

    def test_run_auto_authorizes_worker_before_directory_creation_or_state_load(self) -> None:
        cases = (
            ("replay", True, False),
            ("replay", True, True),
            ("explore", False, False),
            ("explore", False, True),
        )
        for mode, enabled, resume in cases:
            with self.subTest(mode=mode, enabled=enabled, resume=resume), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan_path = self.plan(root, enable_step5=enabled)
                state_path = root / "runs" / "paper_P1" / "auto_R1" / "state.json"
                if resume:
                    state_path.parent.mkdir(parents=True)
                    state_path.write_text("{}", encoding="utf-8")
                with (
                    patch("rethlas_step5.auto.Ledger.load") as load,
                    patch("rethlas_step5.auto.WorkerClient") as worker,
                ):
                    with self.assertRaises(ExternalActionBlocked):
                        run_auto(root, plan_path, resume=resume, mode=mode)
                load.assert_not_called()
                worker.assert_not_called()
                if resume:
                    self.assertEqual(state_path.read_text(encoding="utf-8"), "{}")
                else:
                    self.assertFalse((root / "runs").exists())

    def test_run_auto_allows_enabled_explore_and_strict_to_reach_state_load(self) -> None:
        for mode, enabled in (("explore", True), ("strict", False), ("strict", True)):
            with self.subTest(mode=mode, enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan_path = self.plan(root, enable_step5=enabled)
                state_path = root / "runs" / "paper_P1" / "auto_R1" / "state.json"
                state_path.parent.mkdir(parents=True)
                state_path.write_text("{}", encoding="utf-8")
                sentinel = RuntimeError("state load reached")
                with patch("rethlas_step5.auto.Ledger.load", side_effect=sentinel) as load:
                    with self.assertRaises(RuntimeError) as caught:
                        run_auto(root, plan_path, resume=True, mode=mode)
                self.assertIs(caught.exception, sentinel)
                load.assert_called_once_with(state_path)


class AutoPathConfinementTests(unittest.TestCase):
    class CorrectWorker(FakeWorker):
        def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
            self.verify_calls += 1
            if self.verify_calls == 1:
                return {
                    "http_status": 200,
                    "report": {
                        "verdict": "wrong",
                        "verification_report": {"critical_errors": [], "gaps": ["negative control flaw"]},
                    },
                }
            return {
                "http_status": 200,
                "report": {
                    "verdict": "correct",
                    "verification_report": {"critical_errors": [], "gaps": []},
                },
            }

    def plan(self, root: Path, *, revisions: int = 1) -> Path:
        path = root / "plan.json"
        path.write_text(
            json.dumps(
                {
                    "problem_id": "paper_P1",
                    "run_id": "R1",
                    "gpt_max": 7,
                    "step5_max": 100,
                    "max_auto_revisions": revisions,
                    "negative_control": {"label": "bad", "proof": "bad"},
                }
            ),
            encoding="utf-8",
        )
        return path

    def run_with(self, root: Path, plan_path: Path, worker: FakeWorker, *, resume: bool = False) -> dict:
        with (
            patch("rethlas_step5.auto.WorkerClient", return_value=worker),
            patch("rethlas_step5.auto.MemoryStore", FakeMemory),
            patch("rethlas_step5.auto.Step5Runner", FakeRunner),
            patch("rethlas_step5.auto.CodexClient", FakeCodex),
            patch("rethlas_step5.auto.VerificationService", FakeService),
        ):
            return run_auto(root, plan_path, resume=resume)

    def test_completed_report_paths_are_confined_and_relative_paths_use_run_dir(self) -> None:
        for path_kind in ("absolute", "traversal", "relative"):
            with self.subTest(path_kind=path_kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan_path = self.plan(root)
                worker = self.CorrectWorker()
                first = self.run_with(root, plan_path, worker)
                self.assertEqual(first["status"], "completed", first.get("error"))
                run_dir = root / "runs" / "paper_P1" / "auto_R1"
                state_path = run_dir / "state.json"
                state = json.loads(state_path.read_text(encoding="utf-8"))
                task = next(item for item in state["gpt_tasks"] if item["kind"] == "verify_actual")
                report_path = run_dir / "verification_reports" / "actual_1.json"
                if path_kind == "absolute":
                    outside = root / "outside.json"
                    outside.write_bytes(report_path.read_bytes())
                    task["result"]["report_path"] = str(outside)
                elif path_kind == "traversal":
                    outside = run_dir.parent / "outside.json"
                    outside.write_bytes(report_path.read_bytes())
                    task["result"]["report_path"] = "../outside.json"
                else:
                    task["result"]["report_path"] = "verification_reports/actual_1.json"
                state["checkpoints"].pop("verify_actual_1")
                state["checkpoints"].pop("published")
                state_path.write_text(json.dumps(state), encoding="utf-8")
                with patch.object(worker, "publish_verified", wraps=worker.publish_verified) as publish:
                    resumed = self.run_with(root, plan_path, worker, resume=True)
                if path_kind == "relative":
                    self.assertEqual(resumed["status"], "completed", resumed.get("error"))
                    self.assertEqual(worker.verify_calls, 2)
                else:
                    self.assertEqual(resumed["status"], "blocked")
                    self.assertIn("report path", resumed["error"])
                    publish.assert_not_called()

    def test_resume_cannot_publish_non_200_recovered_report(self) -> None:
        class ResumeWorker(self.CorrectWorker):
            def verify_proof(self, statement: str, proof: str, *, timeout: float = 900) -> dict:
                if self.verify_calls >= 2:
                    raise RuntimeError("revision worker must not authorize the recovered report")
                return super().verify_proof(statement, proof, timeout=timeout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = self.plan(root)
            worker = ResumeWorker()
            first = self.run_with(root, plan_path, worker)
            self.assertEqual(first["status"], "completed", first.get("error"))
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            report_path = run_dir / "verification_reports" / "actual_1.json"
            wrapped = json.loads(report_path.read_text(encoding="utf-8"))
            wrapped["http_status"] = 500
            self.assertEqual(wrapped["report"]["verdict"], "correct")
            self.assertEqual(wrapped["report"]["verification_report"], {"critical_errors": [], "gaps": []})
            report_path.write_text(json.dumps(wrapped), encoding="utf-8")
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["checkpoints"].pop("verify_actual_1")
            state["checkpoints"].pop("published")
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with patch.object(worker, "publish_verified", wraps=worker.publish_verified) as publish:
                resumed = self.run_with(root, plan_path, worker, resume=True)
            self.assertEqual(resumed["status"], "blocked")
            publish.assert_not_called()

    def test_reconcile_rejects_http_503_before_resume_or_publication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = self.plan(root)
            worker = self.CorrectWorker()
            first = self.run_with(root, plan_path, worker)
            self.assertEqual(first["status"], "completed", first.get("error"))
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            destination = run_dir / "verification_reports" / "actual_1.json"
            recovered = json.loads(destination.read_text(encoding="utf-8"))
            recovered["http_status"] = 503
            self.assertEqual(recovered["report"]["verdict"], "correct")
            recovered_path = root / "recovered_actual.json"
            recovered_path.write_text(json.dumps(recovered), encoding="utf-8")
            destination.unlink()
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            task = next(item for item in state["gpt_tasks"] if item["kind"] == "verify_actual")
            task["status"] = "failed"
            task.pop("result", None)
            task["error"] = "simulated lost HTTP 503 response"
            state["checkpoints"].pop("verify_actual_1")
            state["checkpoints"].pop("published")
            state_path.write_text(json.dumps(state), encoding="utf-8")
            before = state_path.read_bytes()
            with redirect_stdout(io.StringIO()):
                exit_code = orchestrator_main(
                    [
                        "reconcile-verification",
                        "--state",
                        str(state_path),
                        "--task-id",
                        task["task_id"],
                        "--report",
                        str(recovered_path),
                    ]
                )
            self.assertEqual(exit_code, 2)
            self.assertFalse(destination.exists())
            self.assertEqual(state_path.read_bytes(), before)
            with patch.object(worker, "publish_verified", wraps=worker.publish_verified) as publish:
                with self.assertRaisesRegex(AutoError, "not completed"):
                    self.run_with(root, plan_path, worker, resume=True)
            publish.assert_not_called()
            self.assertFalse(destination.exists())

    def test_resume_rejects_blueprint_changed_with_matching_mutated_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = self.plan(root)
            worker = self.CorrectWorker()
            first = self.run_with(root, plan_path, worker)
            self.assertEqual(first["status"], "completed", first.get("error"))
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            draft_path = run_dir / "draft.json"
            draft = json.loads(draft_path.read_text(encoding="utf-8"))
            original_blueprint_sha256 = hashlib.sha256(draft["blueprint_markdown"].encode("utf-8")).hexdigest()
            draft["blueprint_markdown"] += "\nTampered after final review.\n"
            draft_path.write_text(json.dumps(draft), encoding="utf-8")
            mutated_blueprint_sha256 = hashlib.sha256(draft["blueprint_markdown"].encode("utf-8")).hexdigest()
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["artifacts"]["blueprint"]["sha256"] = mutated_blueprint_sha256
            state["checkpoints"]["draft"]["artifact"]["sha256"] = mutated_blueprint_sha256
            state["checkpoints"].pop("published")
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with patch.object(worker, "publish_verified", wraps=worker.publish_verified) as publish:
                resumed = self.run_with(root, plan_path, worker, resume=True)
            self.assertEqual(resumed["status"], "blocked")
            self.assertIn("blueprint", resumed["error"].lower())
            publish.assert_not_called()
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertNotEqual(state["status"], "completed")
            final_task = next(item for item in state["gpt_tasks"] if item["kind"] == "final_review")
            self.assertEqual(final_task["metadata"]["blueprint_sha256"], original_blueprint_sha256)
            self.assertEqual(state["checkpoints"]["final_review"]["blueprint_sha256"], original_blueprint_sha256)
            self.assertNotIn("published", state["checkpoints"])

    def test_initial_draft_checkpoint_traversal_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = self.plan(root)
            worker = self.CorrectWorker()
            first = self.run_with(root, plan_path, worker)
            self.assertEqual(first["status"], "completed", first.get("error"))
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            outside = root / "outside_draft.json"
            outside.write_bytes((run_dir / "draft.json").read_bytes())
            state["checkpoints"]["draft"]["path"] = str(outside)
            state_path.write_text(json.dumps(state), encoding="utf-8")
            resumed = self.run_with(root, plan_path, worker, resume=True)
            self.assertEqual(resumed["status"], "blocked")
            self.assertIn("draft checkpoint", resumed["error"])

    def test_revised_draft_checkpoint_traversal_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = self.plan(root, revisions=3)
            worker = FakeWorker()
            first = self.run_with(root, plan_path, worker)
            self.assertEqual(first["status"], "completed", first.get("error"))
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            outside = root / "outside_draft.json"
            outside.write_bytes((run_dir / "draft.json").read_bytes())
            original_get_checkpoint = Ledger.get_checkpoint
            draft_reads = 0

            def get_checkpoint(ledger, name):
                nonlocal draft_reads
                value = original_get_checkpoint(ledger, name)
                if name == "draft":
                    draft_reads += 1
                    if draft_reads == 3:
                        value = dict(value)
                        value["path"] = str(outside)
                return value

            with patch.object(Ledger, "get_checkpoint", get_checkpoint):
                resumed = self.run_with(root, plan_path, worker, resume=True)
            self.assertGreaterEqual(draft_reads, 3)
            self.assertEqual(resumed["status"], "blocked")
            self.assertIn("draft checkpoint", resumed["error"])


class StrictHttpStatusTests(unittest.TestCase):
    def test_strict_verification_requires_http_200(self) -> None:
        report = {"verdict": "correct", "verification_report": {"critical_errors": [], "gaps": []}}
        self.assertTrue(strict_verification_pass({"http_status": 200, "report": report}))
        self.assertTrue(strict_verification_pass({"http_status": 200, **report}))
        for payload in (
            {"report": report},
            {"http_status": 500, "report": report},
            {"http_status": 503, "report": report},
            {"http_status": "200", "report": report},
            {"http_status": True, "report": report},
        ):
            with self.subTest(payload=payload):
                self.assertFalse(strict_verification_pass(payload))

    def test_publication_gate_rejects_non_200_verification(self) -> None:
        verification = {
            "http_status": 500,
            "proof_sha256": "a" * 64,
            "statement_sha256": "b" * 64,
            "report": {
                "verdict": "correct",
                "verification_report": {"critical_errors": [], "gaps": []},
            },
        }
        reasons = strict_publication_gate(
            verification=verification,
            final_review={"approved": True, "issues": []},
            final_review_proof_sha256="a" * 64,
            final_review_statement_sha256="b" * 64,
            current_proof_sha256="a" * 64,
            current_statement_sha256="b" * 64,
            negative_control_executed=True,
            negative_control_rejected=True,
        )
        self.assertTrue(reasons)


class ReviewProvenanceTests(unittest.TestCase):
    def historical_project(self, root: Path, *, approved: bool) -> tuple[Path, dict]:
        project = root / "project"
        run_dir = project / "runs" / "paper_V1_04" / "auto_R1"
        reports = run_dir / "verification_reports"
        reports.mkdir(parents=True)
        (project / "lemma_library").mkdir()
        proof = "authentic dependency proof"
        statement = "authentic dependency statement"
        blueprint = f"## statement\n{statement}\n\n## proof\n{proof}\n"
        proof_sha256 = hashlib.sha256(proof.encode("utf-8")).hexdigest()
        statement_sha256 = hashlib.sha256(statement.encode("utf-8")).hexdigest()
        blueprint_sha256 = hashlib.sha256(blueprint.encode("utf-8")).hexdigest()
        library = {
            "problem_id": "V1_04",
            "original_statement": statement,
            "proof": proof,
            "proof_sha256": proof_sha256,
            "run_dir": str(run_dir),
        }
        (project / "lemma_library" / "V1_04.json").write_text(json.dumps(library), encoding="utf-8")
        (reports / "actual_1.json").write_text(
            json.dumps(
                {
                    "http_status": 200,
                    "proof_sha256": proof_sha256,
                    "statement_sha256": statement_sha256,
                    "report": {"verdict": "correct", "verification_report": {"critical_errors": [], "gaps": []}},
                }
            ),
            encoding="utf-8",
        )
        review = {"approved": True, "issues": []}
        (run_dir / "draft.json").write_text(
            json.dumps({"proof": proof, "blueprint_markdown": blueprint, "proof_status": "unconditional"}),
            encoding="utf-8",
        )
        (run_dir / "final_review.json").write_text(json.dumps(review), encoding="utf-8")
        metadata = {
            "proof_sha256": proof_sha256 if approved else "0" * 64,
            "statement_sha256": statement_sha256,
            "blueprint_sha256": blueprint_sha256,
        }
        state = {
            "problem_id": "paper_V1_04",
            "status": "completed",
            "gpt_tasks": [
                {
                    "task_id": "final-task",
                    "kind": "final_review",
                    "status": "completed",
                    "metadata": metadata,
                    "result": {"review": review},
                }
            ],
            "checkpoints": {},
        }
        if approved:
            payload_sha256 = hashlib.sha256(
                json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            state["checkpoints"]["final_review"] = {
                "task_id": "final-task",
                "payload_sha256": payload_sha256,
                "proof_sha256": proof_sha256,
                "statement_sha256": statement_sha256,
                "blueprint_sha256": blueprint_sha256,
                "review": review,
            }
        (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
        (run_dir / "report.json").write_text(
            json.dumps(
                {
                    "run_id": "R1",
                    "problem_id": "paper_V1_04",
                    "run_dir": str(run_dir),
                    "status": "completed",
                }
            ),
            encoding="utf-8",
        )
        return project, load_evidence_record(project, "V1_04")

    def packet(self, record: dict | None, *, problem_id: str = "V6_01") -> dict:
        statement = "P=>Q"
        statement_sha256 = hashlib.sha256(statement.encode("utf-8")).hexdigest()
        proof = "candidate proof"
        if record is None:
            manifest = build_dependency_manifest(problem_id=problem_id, body_calls=[], evidence_index={})
        else:
            manifest = build_dependency_manifest(
                problem_id=problem_id,
                body_calls=[{"dependency_id": record["dependency_id"], "usage_locations": ["L1"], "satisfied_here": "here"}],
                evidence_index={record["dependency_id"]: [record]},
            )
        return {
            "problem_id": problem_id,
            "problem_version": "v1",
            "original_statement": statement,
            "original_statement_sha256": statement_sha256,
            "review_statement": statement,
            "review_statement_sha256": statement_sha256,
            "final_statement": statement,
            "final_statement_sha256": statement_sha256,
            "publication_scope": "candidate_only",
            "assumptions": [],
            "is_original_proven": False,
            "proof": proof,
            "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
            "dependency_manifest": manifest,
        }

    def add_ready(self, queue: ReviewQueue, packet: dict) -> dict:
        return queue.add(
            packet["problem_id"],
            "ready_for_review",
            packet,
            stage="actual",
            verifier_version="v1",
            prompt_version="p1",
        )

    def test_ready_packet_requires_loader_for_final_approved_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, record = self.historical_project(root, approved=True)
            queue = ReviewQueue(root / "queue")
            with self.assertRaisesRegex(ValueError, "evidence_loader"):
                self.add_ready(queue, self.packet(record))
            self.assertEqual(queue.list(), [])

    def test_ready_packet_accepts_authentic_approved_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, record = self.historical_project(root, approved=True)
            queue = ReviewQueue(root / "queue", evidence_loader=lambda dependency_id: load_evidence_record(project, dependency_id))
            item = self.add_ready(queue, self.packet(record))
            self.assertEqual(item["status"], "pending")

    def test_ready_packet_rejects_stale_evidence_flipped_to_approved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, record = self.historical_project(root, approved=False)
            self.assertEqual(record["final_status"], "stale")
            packet = self.packet(record)
            forged = copy.deepcopy(packet)
            evidence = forged["dependency_manifest"]["dependencies"][0]["evidence"]
            evidence["final_status"] = "approved"
            evidence["final_proof_sha256"] = evidence["proof_sha256"]
            evidence["final_statement_sha256"] = evidence["statement_sha256"]
            dependency = forged["dependency_manifest"]["dependencies"][0]
            dependency["status"] = "verified"
            dependency["issue"] = None
            forged["dependency_manifest"]["issues"] = []
            forged["dependency_manifest"]["ready_for_final_review"] = True
            forged["dependency_manifest"]["ready_for_publication"] = True
            self.assertTrue(validate_dependency_manifest(forged["dependency_manifest"]))
            queue = ReviewQueue(root / "queue", evidence_loader=lambda dependency_id: load_evidence_record(project, dependency_id))
            with self.assertRaisesRegex(ValueError, "evidence"):
                self.add_ready(queue, forged)
            self.assertEqual(queue.list(), [])

    def test_ready_packet_rejects_forged_final_source_and_hash_bindings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, record = self.historical_project(root, approved=True)
            for field, value in (
                ("final_source", "runs/paper_V1_04/auto_R1/verification_reports/actual_1.json"),
                ("final_proof_sha256", "0" * 64),
                ("final_statement_sha256", "0" * 64),
            ):
                with self.subTest(field=field):
                    packet = self.packet(record)
                    packet["dependency_manifest"]["dependencies"][0]["evidence"][field] = value
                    queue = ReviewQueue(root / f"queue_{field}", evidence_loader=lambda dependency_id: load_evidence_record(project, dependency_id))
                    with self.assertRaises(ValueError):
                        self.add_ready(queue, packet)
                    self.assertEqual(queue.list(), [])

    def test_ready_packet_without_dependencies_passes_without_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = ReviewQueue(Path(tmp) / "queue")
            item = self.add_ready(queue, self.packet(None, problem_id="V6_02"))
            self.assertEqual(item["status"], "pending")


if __name__ == "__main__":
    unittest.main()

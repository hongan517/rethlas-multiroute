from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rethlas_step5.dependencies import build_dependency_manifest
from rethlas_step5.history import build_recovery_view
from rethlas_step5.recovery_packs import build_v5_03_conditional_pack, build_v6_01_dependency_pack, load_evidence_record


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RecoveryPackTests(unittest.TestCase):
    def test_evidence_loader_rejects_dependency_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            run_dir.mkdir(parents=True)
            proof = "proof"
            payload = {
                "original_statement": "P=>Q",
                "proof": proof,
                "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
                "run_dir": str(run_dir),
            }
            (root / "lemma_library").mkdir()
            (root / "secret.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_evidence_record(root, "../secret")

    def test_evidence_loader_rejects_run_dir_outside_project_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "project"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()
            proof = "proof"
            payload = {
                "problem_id": "P1",
                "original_statement": "P=>Q",
                "proof": proof,
                "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
                "run_dir": str(outside),
            }
            (root / "lemma_library").mkdir()
            (root / "lemma_library" / "P1.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_evidence_record(root, "P1")

    def test_evidence_loader_requires_matching_problem_id_and_paper_run_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matching = root / "runs" / "paper_P1" / "auto_R1"
            matching.mkdir(parents=True)
            proof = "proof"
            payload = {
                "problem_id": "P1",
                "original_statement": "P=>Q",
                "proof": proof,
                "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
                "run_dir": str(matching),
            }
            (root / "lemma_library").mkdir()
            library_path = root / "lemma_library" / "P1.json"
            library_path.write_text(json.dumps(payload), encoding="utf-8")
            record = load_evidence_record(root, "P1")
            self.assertEqual(record["run_dir"], "runs/paper_P1/auto_R1")
            self.assertEqual(record["statement_sha256"], hashlib.sha256("P=>Q".encode("utf-8")).hexdigest())
            wrong_problem = dict(payload, problem_id="P2")
            library_path.write_text(json.dumps(wrong_problem), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_evidence_record(root, "P1")
            wrong_run = root / "runs" / "paper_P2" / "auto_R1"
            wrong_run.mkdir(parents=True)
            library_path.write_text(json.dumps(dict(payload, run_dir=str(wrong_run))), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_evidence_record(root, "P1")

    def test_evidence_loader_preserves_conditional_source_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            run_dir.mkdir(parents=True)
            proof = "proof under H"
            payload = {
                "problem_id": "P1",
                "source_problem_id": "SOURCE_P1",
                "source_run_id": "SOURCE_R1",
                "original_statement": "P=>Q",
                "proof": proof,
                "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
                "run_dir": str(run_dir),
                "proof_status": "conditional",
                "conditional_assumptions": ["H"],
                "publication_scope": "conditional_only",
            }
            (root / "lemma_library").mkdir()
            (root / "lemma_library" / "P1.json").write_text(json.dumps(payload), encoding="utf-8")
            record = load_evidence_record(root, "P1")
            self.assertEqual(record["source_problem_id"], "SOURCE_P1")
            self.assertEqual(record["source_run_id"], "SOURCE_R1")
            self.assertEqual(record["proof_status"], "conditional")
            self.assertEqual(record["conditional_assumptions"], ["H"])
            self.assertEqual(record["publication_scope"], "conditional_only")

    def test_evidence_requires_matching_proof_and_statement_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            reports = run_dir / "verification_reports"
            reports.mkdir(parents=True)
            proof = "proof"
            statement = "P=>Q"
            proof_sha = hashlib.sha256(proof.encode("utf-8")).hexdigest()
            statement_sha = hashlib.sha256(statement.encode("utf-8")).hexdigest()
            library = {
                "problem_id": "P1",
                "original_statement": statement,
                "proof": proof,
                "proof_sha256": proof_sha,
                "run_dir": str(run_dir),
            }
            (root / "lemma_library").mkdir()
            (root / "lemma_library" / "P1.json").write_text(json.dumps(library), encoding="utf-8")
            wrapped = {
                "http_status": 200,
                "proof_sha256": proof_sha,
                "statement_sha256": statement_sha,
                "report": {"verdict": "correct", "verification_report": {"critical_errors": [], "gaps": []}},
            }
            (reports / "actual_1.json").write_text(json.dumps(wrapped), encoding="utf-8")
            self.assertEqual(load_evidence_record(root, "P1")["review_status"], "correct")
            wrapped["statement_sha256"] = "f" * 64
            (reports / "actual_1.json").write_text(json.dumps(wrapped), encoding="utf-8")
            record = load_evidence_record(root, "P1")
            self.assertEqual(record["review_status"], "not_reviewed")
            self.assertEqual(record["review_evidence"], [])

    def test_evidence_final_approval_must_match_both_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            run_dir.mkdir(parents=True)
            proof = "proof"
            statement = "P=>Q"
            proof_sha = hashlib.sha256(proof.encode("utf-8")).hexdigest()
            statement_sha = hashlib.sha256(statement.encode("utf-8")).hexdigest()
            blueprint = "## statement\nP=>Q\n\n## proof\nproof\n"
            blueprint_sha = hashlib.sha256(blueprint.encode("utf-8")).hexdigest()
            library = {"problem_id": "P1", "original_statement": statement, "proof": proof, "proof_sha256": proof_sha, "run_dir": str(run_dir)}
            (root / "lemma_library").mkdir()
            (root / "lemma_library" / "P1.json").write_text(json.dumps(library), encoding="utf-8")
            (run_dir / "draft.json").write_text(json.dumps({"proof": proof, "blueprint_markdown": blueprint}), encoding="utf-8")
            (run_dir / "final_review.json").write_text(json.dumps({"approved": True, "issues": []}), encoding="utf-8")
            state = {
                "problem_id": "paper_P1",
                "status": "completed",
                "gpt_tasks": [
                    {
                        "task_id": "final-task",
                        "kind": "final_review",
                        "status": "completed",
                        "metadata": {"proof_sha256": proof_sha, "statement_sha256": "f" * 64, "blueprint_sha256": blueprint_sha},
                        "result": {"review": {"approved": True, "issues": []}},
                    }
                ]
            }
            (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
            (run_dir / "report.json").write_text(
                json.dumps({"run_id": "R1", "problem_id": "paper_P1", "run_dir": str(run_dir), "status": "completed"}),
                encoding="utf-8",
            )
            self.assertNotEqual(load_evidence_record(root, "P1")["final_status"], "approved")
            state["gpt_tasks"][0]["metadata"]["statement_sha256"] = statement_sha
            (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
            self.assertEqual(load_evidence_record(root, "P1")["final_status"], "approved")
            review = {"approved": True, "issues": []}
            state["checkpoints"] = {
                "final_review": {
                    "task_id": "final-task",
                    "payload_sha256": hashlib.sha256(
                        json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest(),
                    "proof_sha256": proof_sha,
                    "statement_sha256": statement_sha,
                    "blueprint_sha256": blueprint_sha,
                    "review": review,
                }
            }
            state["gpt_tasks"].append(
                {
                    "task_id": "later-stale-final-task",
                    "kind": "final_review",
                    "status": "completed",
                    "metadata": {"proof_sha256": "e" * 64, "statement_sha256": "f" * 64, "blueprint_sha256": "0" * 64},
                    "result": {"review": review},
                }
            )
            (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
            self.assertEqual(load_evidence_record(root, "P1")["final_status"], "approved")
            (run_dir / "final_review.json").write_text(json.dumps({"approved": False, "issues": ["tampered"]}), encoding="utf-8")
            self.assertNotEqual(load_evidence_record(root, "P1")["final_status"], "approved")
            (run_dir / "final_review.json").write_text(json.dumps({"approved": True, "issues": []}), encoding="utf-8")
            state["checkpoints"] = {
                "final_review": {
                    "task_id": "final-task",
                    "payload_sha256": "0" * 64,
                    "proof_sha256": proof_sha,
                    "statement_sha256": statement_sha,
                    "blueprint_sha256": blueprint_sha,
                    "review": {"approved": True, "issues": []},
                }
            }
            (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
            self.assertNotEqual(load_evidence_record(root, "P1")["final_status"], "approved")

    def test_known_budget_skipped_finals_match_history_and_stay_not_ready(self) -> None:
        for problem_id in ("V1_01", "V2_01", "V3_01", "V3_02", "V5_01"):
            with self.subTest(problem_id=problem_id):
                record = load_evidence_record(PROJECT_ROOT, problem_id)
                self.assertIsNotNone(record)
                self.assertEqual(record["final_status"], "skipped_budget")
                self.assertIsNone(record["final_source"])
                self.assertIsNone(record["final_proof_sha256"])
                self.assertIsNone(record["final_statement_sha256"])
                view = build_recovery_view(PROJECT_ROOT, Path(record["run_dir"]))
                self.assertEqual(record["final_status"], view["review"]["final"]["status"])
                manifest = build_dependency_manifest(
                    problem_id="V6_99",
                    body_calls=[{"dependency_id": problem_id, "usage_locations": ["L1"], "satisfied_here": "not publication"}],
                    evidence_index={problem_id: [record]},
                )
                dependency = manifest["dependencies"][0]
                self.assertEqual(dependency["status"], "reviewed_without_final")
                self.assertFalse(manifest["ready_for_final_review"])
                self.assertFalse(manifest["ready_for_publication"])

    def test_v6_01_pack_shows_v1_04_evidence_without_changing_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "V6_01"
            result = build_v6_01_dependency_pack(PROJECT_ROOT, out)
            self.assertEqual(result["historical_final_status"], "rejected")
            preview = (out / "final_review_preview.md").read_text(encoding="utf-8")
            self.assertIn("V1_04", preview)
            self.assertIn("Lemma 4", preview)
            self.assertIn("proof_sha256", preview)
            manifest = json.loads((out / "dependency_manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["ready_for_publication"])
            self.assertEqual(manifest["dependencies"][0]["status"], "final_not_approved")
            self.assertEqual(manifest["dependencies"][0]["evidence"]["final_status"], "unbound")
            self.assertNotEqual(manifest["dependencies"][0]["evidence"]["proof_sha256"], result["blueprint_sha256"])

    def test_v5_03_condition_is_visible_in_actual_and_final_previews(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "V5_03"
            result = build_v5_03_conditional_pack(PROJECT_ROOT, out)
            self.assertFalse(result["is_original_proven"])
            actual = (out / "actual_review_preview.md").read_text(encoding="utf-8")
            final = (out / "final_review_preview.md").read_text(encoding="utf-8")
            self.assertIn("假设 H", actual)
            self.assertIn("假设 H", final)
            self.assertIn("V4_03", actual)
            self.assertIn("V4_04", actual)


if __name__ == "__main__":
    unittest.main()

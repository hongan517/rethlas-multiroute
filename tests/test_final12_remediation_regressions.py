from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rethlas_step5.auto import AutoError, _validate_final_review_checkpoint
from rethlas_step5.batch import _validate_reused_run, build_library_entry, run_batch
from rethlas_step5.dependencies import _relative_source, build_dependency_manifest, suggested_dependency_ids, validate_dependency_manifest
from rethlas_step5.history import build_recovery_view
from rethlas_step5.ledger import Ledger
from rethlas_step5.offline_pipeline import _manifest_for_view
from rethlas_step5.recovery_packs import load_evidence_record
from tests.test_final11_remediation_regressions import Final11FinalReviewAdmissionRegressionTests


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Final12LibraryAdmissionRegressionTests(unittest.TestCase):
    PROJECT = Final11FinalReviewAdmissionRegressionTests()

    def assert_rejected(self, mutate) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, report = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            mutate(project, run_dir, report)
            with self.assertRaises(ValueError):
                build_library_entry(self.PROJECT.PROBLEM_ID, self.PROJECT.STATEMENT, report, run_dir)

    def test_completed_library_entry_requires_authoritative_state_identity(self) -> None:
        mutations = (
            lambda project, run_dir, report: (run_dir / "state.json").unlink(),
            lambda project, run_dir, report: _write_json(
                run_dir / "state.json",
                {**json.loads((run_dir / "state.json").read_text(encoding="utf-8")), "problem_id": "paper_OTHER"},
            ),
            lambda project, run_dir, report: _write_json(
                run_dir / "state.json",
                {**json.loads((run_dir / "state.json").read_text(encoding="utf-8")), "status": "blocked"},
            ),
            lambda project, run_dir, report: report.update(problem_id="paper_OTHER"),
            lambda project, run_dir, report: report.update(run_id="OTHER"),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                self.assert_rejected(mutate)

    def test_completed_library_entry_requires_exact_proof_status(self) -> None:
        def mutate(project: Path, run_dir: Path, report: dict) -> None:
            draft_path = run_dir / "draft.json"
            draft = json.loads(draft_path.read_text(encoding="utf-8"))
            draft["proof_status"] = "mystery"
            _write_json(draft_path, draft)
            report["proof_status"] = "mystery"

        self.assert_rejected(mutate)

    def test_completed_library_entry_requires_current_strict_verification(self) -> None:
        def missing(project: Path, run_dir: Path, report: dict) -> None:
            (run_dir / "verification_reports" / "actual_1.json").unlink()
            report["verification_reports"] = {}

        def negative(project: Path, run_dir: Path, report: dict) -> None:
            path = run_dir / "verification_reports" / "actual_1.json"
            actual = json.loads(path.read_text(encoding="utf-8"))
            actual["report"]["verdict"] = "wrong"
            actual["report"]["verification_report"]["critical_errors"] = ["negative control"]
            _write_json(path, actual)

        def mismatched(project: Path, run_dir: Path, report: dict) -> None:
            path = run_dir / "verification_reports" / "actual_1.json"
            actual = json.loads(path.read_text(encoding="utf-8"))
            actual["proof_sha256"] = "0" * 64
            _write_json(path, actual)

        for mutate in (missing, negative, mismatched):
            with self.subTest(mutate=mutate.__name__):
                self.assert_rejected(mutate)

    def test_valid_completed_library_entry_remains_unconditional(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, report = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            entry = build_library_entry(self.PROJECT.PROBLEM_ID, self.PROJECT.STATEMENT, report, run_dir)
            self.assertEqual(entry["status"], "unconditional")

    def test_strict_batch_never_saves_unbound_completed_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            (problems / "V1_01.md").write_text("# Problem: V1_01\n\n## Statement\nx\n", encoding="utf-8")
            pdf_json = root / "pdf.json"
            _write_json(pdf_json, {"pages": ["p1"]})
            a_markdown = root / "a.md"
            a_markdown.write_text("# A\n\n## 3.1. First\nanalogy\n", encoding="utf-8")

            def fake_auto(project_root: Path, plan_path: Path, *, resume: bool = False) -> dict:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                run_dir = project_root / "runs" / plan["problem_id"] / f"auto_{plan['run_id']}"
                reports = run_dir / "verification_reports"
                reports.mkdir(parents=True)
                _write_json(run_dir / "draft.json", {"proof": "proof", "proof_status": "mystery"})
                _write_json(run_dir / "final_review.json", {"approved": True, "issues": []})
                _write_json(
                    reports / "actual_1.json",
                    {
                        "http_status": 200,
                        "proof_sha256": "0" * 64,
                        "statement_sha256": "0" * 64,
                        "report": {"verdict": "incorrect", "verification_report": {"critical_errors": ["negative control"], "gaps": []}},
                    },
                )
                return {"status": "completed", "problem_id": "paper_OTHER", "run_dir": str(run_dir), "proof_status": "mystery"}

            config = {
                "project_root": root / "project",
                "problem_dir": problems,
                "library_dir": root / "library",
                "generation_data_dir": root / "data",
                "pdf_text_json": pdf_json,
                "a_markdown": a_markdown,
                "b_page_ranges": {"V1_01": [[1, 1]]},
                "a_sections": {"V1_01": ["3.1"]},
                "negative_controls": {"V1_01": {"label": "bad", "proof": "bad"}},
                "budgets": {"gpt_max": 1, "step5_max": 1, "max_seconds": 60},
                "codex": {},
            }
            with self.assertRaises(ValueError):
                run_batch(
                    config,
                    mode="strict",
                    quota_reader=lambda: {"primary_remaining": 80, "secondary_remaining": 80},
                    auto_runner=fake_auto,
                )
            self.assertFalse((root / "library" / "V1_01.json").exists())


class Final12RunIdentityRegressionTests(unittest.TestCase):
    PROJECT = Final11FinalReviewAdmissionRegressionTests()

    def assert_not_authoritative(self, mutate) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, report = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            mutate(project, run_dir, report)
            record = load_evidence_record(project, self.PROJECT.PROBLEM_ID)
            self.assertIsNotNone(record)
            self.assertEqual(record["final_status"], "unbound")
            manifest = build_dependency_manifest(
                problem_id="V6_01",
                body_calls=[{"dependency_id": self.PROJECT.PROBLEM_ID}],
                evidence_index={self.PROJECT.PROBLEM_ID: [record]},
            )
            self.assertFalse(manifest["ready_for_final_review"])
            self.assertFalse(manifest["ready_for_publication"])
            view = build_recovery_view(project, run_dir)
            self.assertNotEqual(view["review"]["final"]["current_version_status"], "approved")
            self.assertNotEqual(view["next_action"]["category"], "archive_verified")
            packet_view = {
                "problem_id": "V6_01",
                "dependencies": {
                    "packet_suggested": [self.PROJECT.PROBLEM_ID],
                    "draft_declared": [],
                    "body_references": [],
                    "original_assumptions": [],
                    "extra_assumptions": [],
                },
            }
            packet_manifest = _manifest_for_view(project, packet_view)
            self.assertFalse(packet_manifest["ready_for_publication"])

    def test_foreign_or_incomplete_state_cannot_authorize_evidence_or_recovery(self) -> None:
        def mutate_state(key: str, value: object):
            def mutate(project: Path, run_dir: Path, report: dict) -> None:
                path = run_dir / "state.json"
                state = json.loads(path.read_text(encoding="utf-8"))
                state[key] = value
                _write_json(path, state)
            return mutate

        mutations = (
            mutate_state("problem_id", "paper_OTHER"),
            mutate_state("status", "blocked"),
            mutate_state("status", "running"),
            lambda project, run_dir, report: _write_json(
                run_dir / "report.json",
                {**json.loads((run_dir / "report.json").read_text(encoding="utf-8")), "problem_id": "paper_OTHER"},
            ),
            lambda project, run_dir, report: _write_json(
                run_dir / "report.json",
                {**json.loads((run_dir / "report.json").read_text(encoding="utf-8")), "run_id": "OTHER"},
            ),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                self.assert_not_authoritative(mutate)

    def test_blocked_unreviewed_run_remains_not_executed_but_cannot_approve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            state_path = run_dir / "state.json"
            report_path = run_dir / "report.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            state["status"] = "blocked"
            report["status"] = "blocked"
            _write_json(state_path, state)
            _write_json(report_path, report)
            (run_dir / "final_review.json").unlink()
            record = load_evidence_record(project, self.PROJECT.PROBLEM_ID)
            self.assertEqual(record["final_status"], "not_executed")
            self.assertIsNone(record["final_proof_sha256"])
            self.assertIsNone(record["final_statement_sha256"])

            _write_json(run_dir / "final_review.json", {"approved": True, "issues": []})
            record = load_evidence_record(project, self.PROJECT.PROBLEM_ID)
            self.assertEqual(record["final_status"], "unbound")
            self.assertIsNone(record["final_proof_sha256"])
            self.assertIsNone(record["final_statement_sha256"])

    def test_checkpoint_requires_expected_owner_and_run_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            ledger = Ledger.load(run_dir / "state.json")
            checkpoint = ledger.state["checkpoints"]["final_review"]
            hashes = {
                "proof_sha256": checkpoint["proof_sha256"],
                "statement_sha256": checkpoint["statement_sha256"],
                "blueprint_sha256": checkpoint["blueprint_sha256"],
            }
            review = _validate_final_review_checkpoint(
                ledger,
                checkpoint,
                raw_review=checkpoint["review"],
                expected_problem_id=self.PROJECT.PROBLEM_ID,
                expected_run_id="R1",
                **hashes,
            )
            self.assertTrue(review["approved"])
            prefixed_review = _validate_final_review_checkpoint(
                ledger,
                checkpoint,
                raw_review=checkpoint["review"],
                expected_problem_id="paper_V1_04",
                expected_run_id="R1",
                **hashes,
            )
            self.assertEqual(prefixed_review, review)
            ledger.state["problem_id"] = "paper_OTHER"
            with self.assertRaises(AutoError):
                _validate_final_review_checkpoint(
                    ledger,
                    checkpoint,
                    raw_review=checkpoint["review"],
                    expected_problem_id="paper_V1_04",
                    expected_run_id="R1",
                    **hashes,
                )


class Final12MalformedNestedReviewRegressionTests(unittest.TestCase):
    PROJECT = Final11FinalReviewAdmissionRegressionTests()

    def assert_malformed_task_is_fail_closed(self, field: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, report = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["gpt_tasks"][0][field] = []
            _write_json(state_path, state)

            record = load_evidence_record(project, self.PROJECT.PROBLEM_ID)
            self.assertIsNotNone(record)
            self.assertEqual(record["final_status"], "unbound")
            view = build_recovery_view(project, run_dir)
            self.assertNotEqual(view["review"]["final"]["current_version_status"], "approved")
            packet_view = {
                "problem_id": "V6_01",
                "dependencies": {
                    "packet_suggested": [self.PROJECT.PROBLEM_ID],
                    "draft_declared": [],
                    "body_references": [],
                    "original_assumptions": [],
                    "extra_assumptions": [],
                },
            }
            self.assertFalse(_manifest_for_view(project, packet_view)["ready_for_publication"])
            with self.assertRaises(ValueError):
                _validate_reused_run(project, self.PROJECT.PROBLEM_ID, self.PROJECT.STATEMENT, run_dir, report)
            ledger = Ledger.load(state_path)
            checkpoint = ledger.state["checkpoints"]["final_review"]
            with self.assertRaises(AutoError):
                _validate_final_review_checkpoint(
                    ledger,
                    checkpoint,
                    expected_problem_id="paper_V1_04",
                    expected_run_id="R1",
                    raw_review=checkpoint["review"],
                    proof_sha256=checkpoint["proof_sha256"],
                    statement_sha256=checkpoint["statement_sha256"],
                    blueprint_sha256=checkpoint["blueprint_sha256"],
                )

    def test_malformed_final_review_metadata_fails_closed(self) -> None:
        self.assert_malformed_task_is_fail_closed("metadata")

    def test_malformed_final_review_result_fails_closed(self) -> None:
        self.assert_malformed_task_is_fail_closed("result")


class Final12DependencyVariantsRegressionTests(unittest.TestCase):
    PROJECT = Final11FinalReviewAdmissionRegressionTests()

    def test_provenance_source_rejects_bidi_controls(self) -> None:
        self.assertFalse(_relative_source("runs/proof\u202ejson"))
        self.assertFalse(_relative_source("runs/proof\u200bjson"))

    def test_windows_copy_and_program_files_variants_fail_closed(self) -> None:
        values = (
            "V1_04 copy 1",
            "V1_04 - Copy",
            "Program Files x86",
            "Program Files .",
            "runs/proof\u202ejson",
        )
        with tempfile.TemporaryDirectory() as tmp:
            project, _, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            for value in values:
                for field in ("packet_suggested", "draft_declared"):
                    with self.subTest(value=value, field=field):
                        with self.assertRaises(ValueError):
                            suggested_dependency_ids(value, field=field)
                        view = {
                            "problem_id": "V6_01",
                            "dependencies": {
                                "packet_suggested": [],
                                "draft_declared": [],
                                "body_references": [],
                                "original_assumptions": [],
                                "extra_assumptions": [],
                            },
                        }
                        view["dependencies"][field] = [value]
                        try:
                            manifest = _manifest_for_view(project, view)
                        except ValueError:
                            continue
                        self.assertFalse(manifest["ready_for_final_review"])
                        self.assertFalse(manifest["ready_for_publication"])
                        with self.assertRaises(ValueError):
                            validate_dependency_manifest(
                                {**manifest, "ready_for_final_review": True, "ready_for_publication": True}
                            )


class Final12MetadataConsistencyRegressionTests(unittest.TestCase):
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

    def test_embedded_offline_report_matches_current_preview_artifact(self) -> None:
        summary = json.loads((self.PROJECT_ROOT / "offline_runs" / "final_acceptance_summary.json").read_text(encoding="utf-8"))
        preview_key = next(
            key for key in summary["double_replay"]
            if key.startswith("offline_previews_") and key.endswith("_A")
        )
        report = json.loads((self.PROJECT_ROOT / "offline_runs" / preview_key / "offline_report.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["offline_report"], report)


if __name__ == "__main__":
    unittest.main()

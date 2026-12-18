from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rethlas_step5.batch import _validate_reused_run, build_library_entry
from rethlas_step5.dependencies import build_dependency_manifest, suggested_dependency_ids, validate_dependency_manifest
from rethlas_step5.history import build_recovery_view
from rethlas_step5.offline_pipeline import _build_queue, _manifest_for_view
from rethlas_step5.recovery_packs import load_evidence_record


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Final11FinalReviewAdmissionRegressionTests(unittest.TestCase):
    PROBLEM_ID = "V1_04"
    STATEMENT = "Let x = 1."
    PROOF = "By assumption, x = 1."

    BAD_REVIEWS = (
        {"approved": True, "issues": [], "status": "not_executed"},
        {"approved": True, "issues": [], "status": "rejected"},
        {"approved": True, "issues": [], "status": "failed"},
        {"approved": True, "issues": [], "status": "stale"},
        {"approved": True, "issues": [], "status": "unbound"},
        {"approved": True, "issues": [], "status": "unknown"},
        {"approved": True, "issues": [], "status": ""},
        {"approved": True, "issues": [], "status": "APPROVED"},
        {"approved": True, "issues": [], "simulated": True},
        {"approved": True, "issues": [], "skipped": True},
        {"approved": True, "issues": [], "budget_blocked": True},
        {"approved": True, "issues": [], "simulated": "false"},
        {"approved": True, "issues": [], "skipped": 0},
        {"approved": True, "issues": [], "budget_blocked": None},
    )

    def make_project(self, root: Path, review: dict) -> tuple[Path, Path, dict]:
        project = root / "project"
        run_dir = project / "runs" / f"paper_{self.PROBLEM_ID}" / "auto_R1"
        run_dir.mkdir(parents=True)
        blueprint = f"## statement\n{self.STATEMENT}\n\n## proof\n{self.PROOF}\n"
        proof_sha256 = _sha256(self.PROOF)
        statement_sha256 = _sha256(self.STATEMENT)
        blueprint_sha256 = _sha256(blueprint)
        payload_sha256 = hashlib.sha256(
            json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        task = {
            "task_id": "final-task",
            "kind": "final_review",
            "status": "completed",
            "metadata": {
                "proof_sha256": proof_sha256,
                "statement_sha256": statement_sha256,
                "blueprint_sha256": blueprint_sha256,
            },
            "result": {"review": review},
        }
        checkpoint = {
            "task_id": "final-task",
            "payload_sha256": payload_sha256,
            "proof_sha256": proof_sha256,
            "statement_sha256": statement_sha256,
            "blueprint_sha256": blueprint_sha256,
            "review": review,
        }
        state = {
            "schema_version": 1,
            "problem_id": f"paper_{self.PROBLEM_ID}",
            "status": "completed",
            "stage": "final_review",
            "budgets": {"step5_max": 10, "step5_used": 0, "gpt_max": 10, "gpt_used": 1, "max_seconds": 100},
            "step5_calls": [],
            "gpt_tasks": [task],
            "mcp_calls": [],
            "artifacts": {"blueprint": {"sha256": blueprint_sha256}},
            "checkpoints": {"final_review": checkpoint},
            "last_error": None,
        }
        actual_rel = Path("verification_reports/actual_1.json")
        actual = {
            "http_status": 200,
            "proof_sha256": proof_sha256,
            "statement_sha256": statement_sha256,
            "report": {
                "verdict": "correct",
                "verification_report": {"critical_errors": [], "gaps": []},
            },
        }
        report = {
            "run_id": "R1",
            "status": "completed",
            "problem_id": f"paper_{self.PROBLEM_ID}",
            "run_dir": run_dir.relative_to(project).as_posix(),
            "proof_status": "unconditional",
            "review_statement_sha256": statement_sha256,
            "artifacts": {"blueprint": {"sha256": blueprint_sha256}},
            "gpt_tasks": [task],
            "verification_reports": {"actual_1": actual_rel.as_posix()},
        }
        library = {
            "problem_id": self.PROBLEM_ID,
            "proof": self.PROOF,
            "original_statement": self.STATEMENT,
            "proof_sha256": proof_sha256,
            "run_dir": run_dir.relative_to(project).as_posix(),
            "dependencies": [],
            "actual_assumptions": [],
            "conditional_assumptions": [],
        }
        _write_json(run_dir / "draft.json", {"proof": self.PROOF, "blueprint_markdown": blueprint, "proof_status": "unconditional"})
        _write_json(run_dir / "state.json", state)
        _write_json(run_dir / "report.json", report)
        _write_json(run_dir / "final_review.json", review)
        _write_json(run_dir / actual_rel, actual)
        _write_json(project / "lemma_library" / f"{self.PROBLEM_ID}.json", library)
        return project, run_dir, report

    def test_negative_or_flagged_review_is_not_approved_by_any_sibling_loader(self) -> None:
        for review in self.BAD_REVIEWS:
            with self.subTest(review=review), tempfile.TemporaryDirectory() as tmp:
                project, run_dir, report = self.make_project(Path(tmp), review)
                record = load_evidence_record(project, self.PROBLEM_ID)
                self.assertIsNotNone(record)
                self.assertNotEqual(record["final_status"], "approved")
                manifest = build_dependency_manifest(
                    problem_id="V6_01",
                    body_calls=[{"dependency_id": self.PROBLEM_ID}],
                    evidence_index={self.PROBLEM_ID: [record]},
                )
                self.assertFalse(manifest["ready_for_final_review"])
                self.assertFalse(manifest["ready_for_publication"])
                view = build_recovery_view(project, run_dir)
                self.assertNotEqual(view["review"]["final"]["status"], "approved")
                self.assertNotEqual(view["review"]["final"]["current_version_status"], "approved")
                self.assertNotEqual(view["next_action"]["category"], "archive_verified")
                with self.assertRaises(ValueError):
                    _validate_reused_run(project, self.PROBLEM_ID, self.STATEMENT, run_dir, report)
                with self.assertRaises(ValueError):
                    build_library_entry(self.PROBLEM_ID, self.STATEMENT, report, run_dir)

    def test_absent_or_exact_approved_status_remains_admissible(self) -> None:
        reviews = (
            {"approved": True, "issues": []},
            {"approved": True, "issues": [], "status": "approved"},
            {"approved": True, "issues": [], "status": "approved", "simulated": False, "skipped": False, "budget_blocked": False},
        )
        for review in reviews:
            with self.subTest(review=review), tempfile.TemporaryDirectory() as tmp:
                project, run_dir, report = self.make_project(Path(tmp), review)
                record = load_evidence_record(project, self.PROBLEM_ID)
                self.assertEqual(record["final_status"], "approved")
                view = build_recovery_view(project, run_dir)
                self.assertEqual(view["review"]["final"]["status"], "approved")
                self.assertEqual(view["next_action"]["category"], "archive_verified")
                _validate_reused_run(project, self.PROBLEM_ID, self.STATEMENT, run_dir, report)
                entry = build_library_entry(self.PROBLEM_ID, self.STATEMENT, report, run_dir)
                self.assertEqual(entry["status"], "unconditional")


class Final11DependencyClassificationRegressionTests(unittest.TestCase):
    PATH_LIKE_VALUES = (
        "Program Files",
        "Program Files.",
        "Program Files ",
        "Program Files..",
        "V1_04 copy",
        "V1_04(copy)",
        "V1_04[1]",
        "V1_04\u0085copy",
        "V1_04\u009fcopy",
        "V1_04\u00a0copy",
        "V1_04\u2003copy",
        "V1_04\u007fcopy",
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

    def test_unknown_windows_filename_and_control_forms_fail_closed_in_both_fields(self) -> None:
        for field in ("packet_suggested", "draft_declared"):
            for value in self.PATH_LIKE_VALUES:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        suggested_dependency_ids([value], field=field)

    def test_path_like_values_cannot_create_or_forge_ready_manifests(self) -> None:
        for field in ("packet_suggested", "draft_declared"):
            for value in self.PATH_LIKE_VALUES:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        _manifest_for_view(Path("unused"), self.view(field, value))
                    manifest = build_dependency_manifest(problem_id="P2", body_calls=[], evidence_index={})
                    manifest["packet_suggested"] = [value]
                    self.assertFalse(validate_dependency_manifest(manifest))


class Final11ProvenanceSourceRegressionTests(unittest.TestCase):
    BAD_SOURCES = (
        "",
        None,
        1,
        "../escape",
        "runs/../escape",
        "/absolute",
        "C:/escape",
        "C:escape",
        "//server/share",
        "\\\\server\\share",
        "runs//file",
        "./runs/file",
        "runs/./file",
        "runs/file:stream",
        "runs/file\u007f",
        "runs/file\u0085",
        " runs/file",
        "runs/file ",
    )

    @staticmethod
    def record() -> dict:
        proof = "proof"
        statement = "statement"
        proof_sha256 = _sha256(proof)
        statement_sha256 = _sha256(statement)
        return {
            "dependency_id": "V1_04",
            "version": "v1",
            "proposition": statement,
            "proposition_sha256": statement_sha256,
            "statement_sha256": statement_sha256,
            "proof": proof,
            "proof_sha256": proof_sha256,
            "blueprint_sha256": _sha256("blueprint"),
            "assumptions": [],
            "source": "lemma_library/V1_04.json",
            "run_dir": "runs/paper_V1_04/auto_R1",
            "review_status": "correct",
            "review_evidence": [
                {
                    "source": "runs/paper_V1_04/auto_R1/verification_reports/actual_1.json",
                    "proof_sha256": proof_sha256,
                    "statement_sha256": statement_sha256,
                    "verdict": "correct",
                }
            ],
            "final_status": "approved",
            "final_proof_sha256": proof_sha256,
            "final_statement_sha256": statement_sha256,
            "final_source": "runs/paper_V1_04/auto_R1/final_review.json",
        }

    def manifest(self, record: dict) -> dict:
        return build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[{"dependency_id": "V1_04"}],
            evidence_index={"V1_04": [record]},
        )

    def test_forged_relative_source_labels_cannot_authenticate_evidence(self) -> None:
        for field in ("source", "review_evidence_source", "final_source"):
            for value in self.BAD_SOURCES:
                with self.subTest(field=field, value=value):
                    record = self.record()
                    if field == "review_evidence_source":
                        record["review_evidence"][0]["source"] = value
                    else:
                        record[field] = value
                    manifest = self.manifest(record)
                    self.assertEqual(manifest["dependencies"][0]["status"], "tampered")
                    self.assertFalse(manifest["ready_for_final_review"])
                    self.assertFalse(manifest["ready_for_publication"])

    def test_normal_relative_source_labels_remain_valid(self) -> None:
        manifest = self.manifest(self.record())
        self.assertEqual(manifest["dependencies"][0]["status"], "verified")
        self.assertTrue(manifest["ready_for_publication"])


class Final11MalformedReviewRegressionTests(unittest.TestCase):
    PROJECT = Final11FinalReviewAdmissionRegressionTests()

    def test_malformed_final_review_is_rejected_without_attribute_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, _ = self.PROJECT.make_project(Path(tmp), [])
            record = load_evidence_record(project, self.PROJECT.PROBLEM_ID)
            self.assertIsNotNone(record)
            self.assertEqual(record["final_status"], "rejected")
            view = build_recovery_view(project, run_dir)
            self.assertNotEqual(view["review"]["final"]["status"], "approved")

    def test_malformed_state_is_unbound_without_attribute_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            _write_json(run_dir / "state.json", [])
            record = load_evidence_record(project, self.PROJECT.PROBLEM_ID)
            self.assertIsNotNone(record)
            self.assertNotEqual(record["final_status"], "approved")

    def test_malformed_dependency_review_cannot_create_ready_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, _, _ = self.PROJECT.make_project(Path(tmp), [])
            view = {
                "problem_id": "V6_01",
                "dependencies": {
                    "packet_suggested": [self.PROJECT.PROBLEM_ID],
                    "draft_declared": [],
                    "body_references": [],
                    "original_assumptions": [],
                    "extra_assumptions": [],
                },
            }
            manifest = _manifest_for_view(project, view)
            self.assertFalse(manifest["ready_for_final_review"])
            self.assertFalse(manifest["ready_for_publication"])

    def test_offline_queue_boundary_quarantines_malformed_review_attribute_errors(self) -> None:
        view = {
            "problem_id": "V1_01",
            "run_id": "R1",
            "run_dir": "runs/paper_V1_01/auto_R1",
            "artifact": {"version": "v1", "kind": "complete_candidate"},
            "review": {"final": {"status": "skipped_budget"}},
            "execution": {"technical_failures": []},
            "next_action": {"detail": "malformed review probe"},
        }
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rethlas_step5.offline_pipeline._base_packet",
            side_effect=AttributeError("'list' object has no attribute 'get'"),
        ):
            queue = _build_queue(Path("unused"), Path(tmp), {"V1_01": view}, {})
        items = queue.list()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["category"], "technical_unknown")
        self.assertIn("AttributeError", items[0]["packet"]["packet_error"])


class Final11MetadataConsistencyRegressionTests(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[1]

    def test_summary_and_delivery_match_current_acceptance_state(self) -> None:
        review = json.loads((self.ROOT / "offline_runs/independent_review_stepfun_final11_20261217.json").read_text(encoding="utf-8"))
        final12_review = json.loads((self.ROOT / "offline_runs/independent_review_stepfun_final12_20261217.json").read_text(encoding="utf-8"))
        final13_review = json.loads((self.ROOT / "offline_runs/independent_review_stepfun_final13_20261217.json").read_text(encoding="utf-8"))
        final14_review = json.loads((self.ROOT / "offline_runs/independent_review_stepfun_final14_20261217.json").read_text(encoding="utf-8"))
        final15_review = json.loads((self.ROOT / "offline_runs/independent_review_stepfun_final15_20261217.json").read_text(encoding="utf-8"))
        scoped_review = json.loads((self.ROOT / "offline_runs/scoped_acceptance_review_20261218.json").read_text(encoding="utf-8"))
        explore_evidence = json.loads((self.ROOT / "offline_runs/explore_run_isolation_20261218.json").read_text(encoding="utf-8"))
        explore_review = json.loads((self.ROOT / "offline_runs/independent_review_explore_run_isolation_20261218.json").read_text(encoding="utf-8"))
        windows_tests = json.loads((self.ROOT / "offline_runs/test_windows_full_summary.json").read_text(encoding="utf-8"))
        summary = json.loads((self.ROOT / "offline_runs/final_acceptance_summary.json").read_text(encoding="utf-8"))
        delivery = json.loads((self.ROOT / "offline_runs/delivery_validation.json").read_text(encoding="utf-8"))
        current_status = summary["status"]
        remediation_completed = current_status == "completed_explore_write_security_remediation"
        if remediation_completed:
            self.assertTrue(summary["acceptance_passed"])
            self.assertTrue(delivery["passed"])
        else:
            self.assertFalse(summary["acceptance_passed"])
            self.assertFalse(delivery["passed"])
        for payload in (review, final12_review, final13_review, final14_review, final15_review):
            self.assertFalse(payload["passed"])
        self.assertFalse(scoped_review["passed"])
        self.assertFalse(scoped_review["acceptance_passed"])
        self.assertEqual(scoped_review["status"], "completed_failed_closed")
        self.assertEqual(scoped_review["delegation"]["id"], "deleg_52409494")
        self.assertEqual(len(scoped_review["p0"]), 3)
        self.assertEqual(len(scoped_review["p1"]), 2)
        self.assertEqual(len(scoped_review["p2"]), 2)
        self.assertFalse(explore_review["passed"])
        self.assertFalse(explore_review["acceptance_passed"])
        self.assertEqual(explore_review["status"], "completed_failed_closed")
        self.assertEqual(explore_review["delegation"]["id"], "deleg_773ff5cd")
        self.assertEqual(explore_review["delegation"]["dispatched_at"], "2026-12-18T11:05:16+08:00")
        self.assertEqual(explore_review["p0"], 0)
        self.assertEqual(explore_review["p1"], 3)
        self.assertEqual(explore_review["p2"], 4)
        expected_discovered, expected_run = (487, 484) if remediation_completed else (482, 479)
        self.assertEqual(windows_tests["discovered"], expected_discovered)
        self.assertEqual(windows_tests["run"], expected_run)
        self.assertEqual(len(windows_tests["excluded"]), 3)
        self.assertEqual(windows_tests["skipped"], 0)
        self.assertEqual(summary["tests"]["windows"]["discovered"], windows_tests["discovered"])
        self.assertEqual(summary["tests"]["windows"]["run"], windows_tests["run"])
        self.assertEqual(summary["tests"]["windows"]["excluded"], windows_tests["excluded"])
        self.assertEqual(summary["tests"]["windows"]["skipped"], windows_tests["skipped"])
        self.assertEqual(summary["tests"]["windows"]["failures"], windows_tests["failures"])
        self.assertEqual(summary["tests"]["windows"]["errors"], windows_tests["errors"])
        self.assertEqual(summary["tests"]["windows"]["success"], windows_tests["success"])
        independent = summary["independent_review"]
        self.assertTrue(independent["final13_review_completed"])
        self.assertTrue(independent["final13_review_failed_closed"])
        self.assertFalse(independent["final13_review_passed"])
        self.assertTrue(independent["final13_offline_data_review_passed"])
        self.assertTrue(independent["final14_review_completed"])
        self.assertFalse(independent["final14_review_pending"])
        self.assertFalse(independent["final14_review_in_progress"])
        self.assertTrue(independent["final14_review_failed_closed"])
        self.assertFalse(independent["final14_review_passed"])
        self.assertFalse(independent["final14_offline_data_review_passed"])
        self.assertEqual(independent["final14_review_file"], "offline_runs/independent_review_stepfun_final14_20261217.json")
        self.assertEqual(independent["final14_review_delegation"], "deleg_240a604b")
        self.assertTrue(independent["final15_review_completed"])
        self.assertFalse(independent["final15_review_pending"])
        self.assertFalse(independent["final15_review_in_progress"])
        self.assertTrue(independent["final15_review_failed_closed"])
        self.assertFalse(independent["final15_review_passed"])
        self.assertFalse(independent["final15_offline_data_review_passed"])
        self.assertEqual(independent["final15_review_file"], "offline_runs/independent_review_stepfun_final15_20261217.json")
        self.assertEqual(independent["final15_review_delegation"], "deleg_32e396e7")
        self.assertEqual(independent["final15_review_dispatched_at"], "2026-12-18T08:31:12+08:00")

        if current_status in {
            "completed_engineering_explore_run_isolation_pending_independent_review",
            "completed_engineering_explore_run_isolation_independent_review_in_progress",
        }:
            pending = current_status == "completed_engineering_explore_run_isolation_pending_independent_review"
            expected_blockers = ["explore_run_isolation_independent_review_pending" if pending else "explore_run_isolation_independent_review_in_progress"]
            expected_review_status = "pending" if pending else "in_progress"
            self.assertEqual(delivery["acceptance_status"], f"explore_run_isolation_independent_review_{expected_review_status}")
            self.assertEqual(independent["status"], f"explore_run_isolation_independent_review_{expected_review_status}")
            self.assertEqual(independent["explore_run_isolation_review_pending"], pending)
            self.assertEqual(independent["explore_run_isolation_review_in_progress"], not pending)
            self.assertFalse(independent["explore_run_isolation_review_completed"])
            self.assertFalse(independent["explore_run_isolation_review_passed"])
            self.assertFalse(independent["explore_run_isolation_review_failed_closed"])
            if not pending:
                self.assertEqual(independent["explore_run_isolation_delegation_id"], "deleg_773ff5cd")
                self.assertEqual(independent["explore_run_isolation_dispatched_at"], "2026-12-18T11:05:16+08:00")
            self.assertEqual(independent["explore_run_isolation_evidence_file"], "offline_runs/explore_run_isolation_20261218.json")
            self.assertEqual(independent["explore_run_isolation_review_file"], "offline_runs/independent_review_explore_run_isolation_20261218.json")
            self.assertEqual(independent["mode_judgments"], {
                "offline_replay": "usable",
                "pure_step5_explore": "engineering_ready_pending_independent_review" if pending else "engineering_ready_independent_review_in_progress",
                "formal_verification_publish": "blocked_by_p0",
            })
            expected_evidence_status = "engineering_complete_pending_independent_review" if pending else "engineering_complete_independent_review_in_progress"
            self.assertEqual(explore_evidence["status"], expected_evidence_status)
            self.assertFalse(explore_evidence["acceptance_passed"])
            self.assertEqual(explore_evidence["tests"]["focused_explore"]["run"], 15)
            self.assertEqual(explore_evidence["tests"]["wsl_real_write_probe"]["checks"], 18)
            self.assertTrue(explore_evidence["tests"]["wsl_real_write_probe"]["passed"])
            self.assertEqual(explore_evidence["integrity"]["wsl_data_changes"], [])
            checks = delivery["checks"]
            self.assertTrue(checks["explore_run_isolation_engineering_completed"])
            self.assertTrue(checks["explore_run_isolation_focused_15_passed"])
            self.assertTrue(checks["explore_run_isolation_wsl_probe_18_passed"])
            self.assertEqual(checks["explore_run_isolation_review_pending"], pending)
            self.assertEqual(checks["explore_run_isolation_review_in_progress"], not pending)
            self.assertFalse(checks["explore_run_isolation_review_completed"])
            self.assertFalse(checks["explore_run_isolation_review_passed"])
            self.assertFalse(checks["explore_run_isolation_review_failed_closed"])
            self.assertTrue(checks["wsl_source_changes_limited_to_two_files"])
            self.assertTrue(checks["wsl_data_unchanged"])
            self.assertTrue(checks["offline_replay_usable"])
            self.assertFalse(checks["pure_step5_explore_usable"])
            self.assertFalse(checks["formal_verification_publish_usable"])
            self.assertTrue(checks["single_scoped_review_authorized"])
            self.assertTrue(checks["no_next_review_dispatched"])
            if not pending:
                self.assertTrue(checks["single_scoped_review_dispatched"])
                self.assertEqual(checks["single_scoped_review_delegation_id"], "deleg_773ff5cd")
                self.assertEqual(checks["single_scoped_review_dispatched_at"], "2026-12-18T11:05:16+08:00")
            self.assertEqual(checks["real_math_experiments"], 0)
        elif current_status == "completed_explore_run_isolation_independent_review_failed_closed":
            expected_blockers = [
                "P1-EXPLORE-RUN-PATH-NOT-SCOPE-CONFINED",
                "P1-ATOMIC-WRITE-TEMP-FOLLOWS-LINKS",
                "P1-JSONL-APPEND-FOLLOWS-FILE-SYMLINKS",
            ]
            self.assertEqual(delivery["acceptance_status"], "explore_run_isolation_independent_review_failed_closed")
            self.assertEqual(independent["status"], "explore_run_isolation_completed_failed_closed")
            self.assertEqual(independent["explore_run_isolation_delegation_id"], "deleg_773ff5cd")
            self.assertEqual(independent["explore_run_isolation_dispatched_at"], "2026-12-18T11:05:16+08:00")
            self.assertFalse(independent["explore_run_isolation_review_pending"])
            self.assertFalse(independent["explore_run_isolation_review_in_progress"])
            self.assertTrue(independent["explore_run_isolation_review_completed"])
            self.assertFalse(independent["explore_run_isolation_review_passed"])
            self.assertTrue(independent["explore_run_isolation_review_failed_closed"])
            self.assertEqual(independent["explore_run_isolation_review_p0"], 0)
            self.assertEqual(independent["explore_run_isolation_review_p1"], 3)
            self.assertEqual(independent["explore_run_isolation_review_p2"], 4)
            self.assertEqual(independent["explore_run_isolation_review_file"], "offline_runs/independent_review_explore_run_isolation_20261218.json")
            self.assertEqual(independent["mode_judgments"], {
                "offline_replay": "usable",
                "pure_step5_explore": "not_usable_pending_new_authorization",
                "formal_verification_publish": "blocked_by_p0",
            })
            self.assertEqual(explore_evidence["status"], "independent_review_completed_failed_closed")
            self.assertFalse(explore_evidence["acceptance_passed"])
            self.assertEqual(explore_evidence["independent_review"]["delegation_id"], "deleg_773ff5cd")
            self.assertEqual(explore_evidence["independent_review"]["dispatched_at"], "2026-12-18T11:05:16+08:00")
            self.assertEqual(explore_evidence["tests"]["focused_explore"]["run"], 15)
            self.assertEqual(explore_evidence["tests"]["wsl_real_write_probe"]["checks"], 18)
            self.assertTrue(explore_evidence["tests"]["wsl_real_write_probe"]["passed"])
            self.assertEqual(explore_evidence["integrity"]["wsl_data_changes"], [])
            checks = delivery["checks"]
            self.assertTrue(checks["explore_run_isolation_engineering_completed"])
            self.assertTrue(checks["explore_run_isolation_focused_15_passed"])
            self.assertTrue(checks["explore_run_isolation_wsl_probe_18_passed"])
            self.assertFalse(checks["explore_run_isolation_review_pending"])
            self.assertFalse(checks["explore_run_isolation_review_in_progress"])
            self.assertTrue(checks["explore_run_isolation_review_completed"])
            self.assertFalse(checks["explore_run_isolation_review_passed"])
            self.assertTrue(checks["explore_run_isolation_review_failed_closed"])
            self.assertEqual(checks["explore_run_isolation_review_p0_count"], 0)
            self.assertEqual(checks["explore_run_isolation_review_p1_count"], 3)
            self.assertEqual(checks["explore_run_isolation_review_p2_count"], 4)
            self.assertEqual(checks["single_scoped_review_delegation_id"], "deleg_773ff5cd")
            self.assertEqual(checks["single_scoped_review_dispatched_at"], "2026-12-18T11:05:16+08:00")
            self.assertTrue(checks["single_scoped_review_completed"])
            self.assertTrue(checks["no_next_review_dispatched"])
            self.assertFalse(checks["automatic_remediation_started"])
            self.assertTrue(checks["wsl_source_changes_limited_to_two_files"])
            self.assertTrue(checks["wsl_data_unchanged"])
            self.assertTrue(checks["offline_replay_usable"])
            self.assertFalse(checks["pure_step5_explore_usable"])
            self.assertFalse(checks["formal_verification_publish_usable"])
            self.assertEqual(checks["real_math_experiments"], 0)
        elif current_status == "completed_explore_write_security_remediation":
            expected_blockers = []
            security_evidence = json.loads(
                (self.ROOT / "offline_runs/explore_write_security_remediation_20261218.json").read_text(encoding="utf-8")
            )
            self.assertEqual(delivery["acceptance_status"], "explore_write_security_remediation_completed")
            self.assertTrue(delivery["passed"])
            self.assertEqual(independent["status"], "explore_write_security_remediation_completed")
            self.assertEqual(independent["remaining_blockers"], [])
            self.assertEqual(independent["mode_judgments"], {
                "offline_replay": "usable",
                "pure_step5_explore": "usable",
                "formal_verification_publish": "blocked_by_p0",
            })
            self.assertEqual(security_evidence["status"], "completed")
            self.assertTrue(security_evidence["acceptance_passed"])
            self.assertEqual(security_evidence["acceptance_scope"], "pure_step5_explore_only")
            self.assertEqual(security_evidence["tests"]["focused_explore"]["run"], 20)
            self.assertEqual(security_evidence["tests"]["focused_explore"]["passed"], 20)
            self.assertEqual(security_evidence["tests"]["wsl_real_write_isolation"]["checks"], 20)
            self.assertEqual(security_evidence["tests"]["wsl_security"]["checks"], 31)
            self.assertTrue(security_evidence["tests"]["wsl_security"]["passed"])
            self.assertTrue(security_evidence["tests"]["original_p1_reproduction_cases"]["windows"]["junction_escape_blocked"])
            self.assertTrue(security_evidence["tests"]["original_p1_reproduction_cases"]["windows"]["hardlink_temp_victim_unchanged"])
            self.assertTrue(security_evidence["tests"]["original_p1_reproduction_cases"]["wsl"]["historical_blueprint_unchanged"])
            self.assertTrue(security_evidence["tests"]["original_p1_reproduction_cases"]["wsl"]["historical_meta_unchanged"])
            self.assertTrue(security_evidence["tests"]["original_p1_reproduction_cases"]["wsl"]["historical_proof_steps_unchanged"])
            self.assertEqual(security_evidence["integrity"]["windows_protected_changed"], [])
            self.assertEqual(security_evidence["integrity"]["windows_missing"], [])
            self.assertEqual(security_evidence["integrity"]["wsl_unexpected_changes"], [])
            self.assertEqual(security_evidence["integrity"]["wsl_missing"], [])
            self.assertEqual(security_evidence["integrity"]["wsl_data_changes"], [])
            self.assertEqual(security_evidence["new_substantive_data_overwrite_risks"], [])
            checks = delivery["checks"]
            self.assertFalse(checks["acceptance_blocked"])
            self.assertTrue(checks["explore_write_security_remediation_completed"])
            self.assertTrue(checks["explore_write_security_original_p1_cases_passed"])
            self.assertTrue(checks["explore_write_security_focused_20_passed"])
            self.assertTrue(checks["explore_write_security_wsl_isolation_20_passed"])
            self.assertTrue(checks["explore_write_security_wsl_security_31_passed"])
            self.assertTrue(checks["explore_run_id_reuse_fixed"])
            self.assertTrue(checks["explore_resume_falsey_run_id_rejected"])
            self.assertTrue(checks["wsl_source_changes_limited_to_three_files"])
            self.assertTrue(checks["no_new_substantive_overwrite_risk"])
            self.assertTrue(checks["offline_replay_usable"])
            self.assertTrue(checks["pure_step5_explore_usable"])
            self.assertFalse(checks["formal_verification_publish_usable"])
            self.assertTrue(checks["no_next_review_dispatched"])
            self.assertFalse(checks["automatic_remediation_started"])
            self.assertEqual(checks["real_math_experiments"], 0)
        elif current_status == "completed_scoped_review_failed_closed":
            expected_blockers = [
                "P0-EXPLORE-RESULT-MUTATION",
                "P0-STRICT-PUBLISH-OVERWRITE",
                "P0-BATCH-DESTRUCTIVE-OVERWRITE",
            ]
            self.assertEqual(delivery["acceptance_status"], "scoped_review_failed_closed")
            self.assertEqual(independent["status"], "scoped_review_completed_failed_closed")
            self.assertEqual(independent["scoped_review_delegation"], "deleg_52409494")
            self.assertEqual(independent["scoped_review_file"], "offline_runs/scoped_acceptance_review_20261218.json")
            self.assertTrue(independent["scoped_review_completed"])
            self.assertFalse(independent["scoped_review_passed"])
            self.assertTrue(independent["scoped_review_failed_closed"])
            self.assertFalse(independent["final16_review_pending"])
            self.assertFalse(independent["final16_review_in_progress"])
            self.assertFalse(independent["final16_review_completed"])
            self.assertEqual(independent["final16_review_status"], "not_run_superseded_by_scoped_review")
            self.assertEqual(independent["mode_judgments"], {
                "offline_replay": "usable",
                "pure_step5_explore": "blocked_by_p0",
                "formal_verification_publish": "blocked_by_p0",
            })
            checks = delivery["checks"]
            self.assertTrue(checks["scoped_review_completed"])
            self.assertFalse(checks["scoped_review_passed"])
            self.assertTrue(checks["scoped_review_failed_closed"])
            self.assertEqual(checks["scoped_review_p0_count"], 3)
            self.assertEqual(checks["scoped_review_p1_count"], 2)
            self.assertEqual(checks["scoped_review_p2_count"], 2)
            self.assertTrue(checks["offline_replay_usable"])
            self.assertFalse(checks["pure_step5_explore_usable"])
            self.assertFalse(checks["formal_verification_publish_usable"])
            self.assertTrue(checks["no_next_review_dispatched"])
            self.assertEqual(checks["real_math_experiments"], 0)
        elif current_status == "completed_engineering_final16_pending_independent_review":
            expected_blockers = ["final16_independent_review_pending"]
            self.assertEqual(delivery["acceptance_status"], "final16_independent_review_pending")
            self.assertTrue(independent["final16_review_pending"])
            self.assertFalse(independent["final16_review_in_progress"])
            self.assertFalse(independent["final16_review_completed"])
            self.assertFalse(independent["final16_review_passed"])
            self.assertFalse(independent["final16_review_failed_closed"])
            self.assertEqual(independent["final16_review_file"], "offline_runs/independent_review_stepfun_final16_20261217.json")
            self.assertEqual(independent["final16_comparison_file"], "offline_runs/double_replay_comparison_final16.json")
            self.assertEqual(independent["seventeenth_remediation_status"], "completed")
            checks = delivery["checks"]
            self.assertFalse(checks["seventeenth_remediation_required"])
            self.assertFalse(checks["seventeenth_remediation_in_progress"])
            self.assertTrue(checks["seventeenth_remediation_completed"])
            self.assertEqual(checks["windows_466_passed"], windows_tests["success"])
            self.assertTrue(checks["final15_independent_review_completed"])
            self.assertTrue(checks["final15_independent_review_failed_closed"])
            self.assertFalse(checks["final15_independent_review_passed"])
        elif current_status == "completed_engineering_final15_failed_closed_seventeenth_remediation_in_progress":
            expected_blockers = [
                "F15-SEC-01", "F15-SEC-02", "F15-SEC-03", "F15-SEC-04",
                "F15-LOG-01", "F15-LOG-02", "F15-LOG-03", "F15-LOG-04",
                "F15-LOG-05", "F15-PROV-01",
            ]
            self.assertEqual(delivery["acceptance_status"], "final15_failed_closed_seventeenth_remediation_in_progress")
            self.assertEqual(independent["seventeenth_remediation_delegation"], "deleg_75f1baab")
            self.assertEqual(independent["seventeenth_remediation_status"], "in_progress")
            checks = delivery["checks"]
            self.assertTrue(checks["seventeenth_remediation_required"])
            self.assertTrue(checks["seventeenth_remediation_in_progress"])
            self.assertFalse(checks["seventeenth_remediation_completed"])
            self.assertTrue(checks["windows_444_passed"])
            self.assertTrue(checks["final15_independent_review_completed"])
            self.assertTrue(checks["final15_independent_review_failed_closed"])
            self.assertFalse(checks["final15_independent_review_passed"])
        elif current_status == "completed_engineering_sixteenth_remediation_in_progress":
            expected_blockers = [
                "F14-SEC-01", "F14-SEC-02", "F14-SEC-03",
                "F14-LOG-01", "F14-LOG-02", "F14-LOG-03",
                "F14-DOC-01", "F14-DOC-02",
            ]
            self.assertEqual(delivery["acceptance_status"], "sixteenth_remediation_in_progress")
            self.assertEqual(independent["sixteenth_remediation_delegation"], "deleg_28c00687")
            self.assertEqual(independent["sixteenth_remediation_status"], "in_progress")
            checks = delivery["checks"]
            self.assertTrue(checks["sixteenth_remediation_required"])
            self.assertTrue(checks["sixteenth_remediation_in_progress"])
            self.assertFalse(checks["sixteenth_remediation_completed"])
        elif current_status in {
            "completed_engineering_pending_final15_independent_review",
            "completed_engineering_final15_independent_review_in_progress",
        }:
            expected_blockers = ["final15_independent_review_pending"]
            pending = current_status == "completed_engineering_pending_final15_independent_review"
            self.assertEqual(delivery["acceptance_status"], "final15_independent_review_pending" if pending else "final15_independent_review_in_progress")
            self.assertEqual(independent["final15_review_pending"], pending)
            self.assertEqual(independent["final15_review_in_progress"], not pending)
            self.assertFalse(independent["final15_review_completed"])
            self.assertFalse(independent["final15_review_passed"])
            self.assertFalse(independent["final15_review_failed_closed"])
            self.assertTrue(delivery["checks"]["sixteenth_remediation_completed"])
            self.assertFalse(delivery["checks"]["sixteenth_remediation_in_progress"])
        else:
            self.fail(f"unexpected current acceptance status: {current_status}")

        self.assertEqual(summary["acceptance_blocked_by"], expected_blockers)
        self.assertEqual(delivery["acceptance_blocked_by"], expected_blockers)
        self.assertEqual(independent["remaining_blockers"], expected_blockers)
        self.assertEqual(delivery["final14_independent_review_file"], independent["final14_review_file"])
        self.assertEqual(delivery["final14_independent_review_delegation"], "deleg_240a604b")
        self.assertEqual(delivery["final13_independent_review_file"], independent["final13_review_file"])
        self.assertEqual(delivery["final13_independent_review_delegation"], "deleg_e66e2a1d")
        self.assertEqual(delivery["fifteenth_remediation_delegation"], "deleg_b43d83d2")
        self.assertTrue(delivery["checks"]["final14_independent_review_completed"])
        self.assertTrue(delivery["checks"]["final14_independent_review_failed_closed"])
        self.assertFalse(delivery["checks"]["final14_independent_review_passed"])


if __name__ == "__main__":
    unittest.main()

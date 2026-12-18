from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from rethlas_step5 import history
from rethlas_step5.auto import AutoError, _resume_safe, run_auto
from rethlas_step5.batch import _validate_reused_run, build_library_entry
from rethlas_step5.protocol import validate_reasoning_response
from rethlas_step5.recovery_packs import load_evidence_record
from tests import test_final11_remediation_regressions as final11_tests


_TEMP_ROOT = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "rethlas_final15_tests"
_TEMP_ROOT.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Final15RemediationRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = final11_tests.Final11FinalReviewAdmissionRegressionTests()

    @contextmanager
    def project(self, review=None):
        with tempfile.TemporaryDirectory(dir=_TEMP_ROOT) as tmp:
            yield self.fixture.make_project(Path(tmp), review or {"approved": True, "issues": []})

    def write_plan(self, project: Path) -> Path:
        path = project / "plan.json"
        _write_json(
            path,
            {
                "problem_id": "paper_V1_04",
                "run_id": "R1",
                "negative_control": {"label": "bad", "proof": "bad"},
                "allow_conditional": False,
            },
        )
        return path

    def test_f15_sec_01_redacts_delimiter_adjacent_posix_paths(self) -> None:
        cases = (
            "path:/root/private/state.json",
            "error:/etc/private/state.json",
            "|/root/private/state.json|",
            "失败于/root/private/state.json",
            "see:/srv/private/state.json",
            "(/root/private/state.json)",
            "[/root/private/state.json]",
            "{/root/private/state.json}",
            "，/root/private/state.json。",
        )
        for value in cases:
            with self.subTest(value=value):
                redacted = history._redact_local_paths(value)
                self.assertNotIn("/root/private/state.json", redacted)
                self.assertNotIn("/etc/private/state.json", redacted)
                self.assertNotIn("/srv/private/state.json", redacted)
                self.assertIn("<redacted-local-path>", redacted)

    def test_f15_sec_01_history_redacts_delimiter_adjacent_last_error(self) -> None:
        with self.project() as (project, run_dir, _):
            state_path = run_dir / "state.json"
            state = _read_json(state_path)
            state["last_error"] = "path:/root/private/state.json"
            _write_json(state_path, state)
            serialized = json.dumps(history.build_recovery_view(project, run_dir), ensure_ascii=False)
            self.assertNotIn("/root/private/state.json", serialized)
            self.assertIn("<redacted-local-path>", serialized)

    def rewrite_blueprint(self, project: Path, run_dir: Path, report: dict, blueprint: str) -> None:
        blueprint_sha256 = _sha256(blueprint)
        draft_path = run_dir / "draft.json"
        draft = _read_json(draft_path)
        draft["blueprint_markdown"] = blueprint
        _write_json(draft_path, draft)
        state_path = run_dir / "state.json"
        state = _read_json(state_path)
        state["artifacts"]["blueprint"]["sha256"] = blueprint_sha256
        state["checkpoints"]["final_review"]["blueprint_sha256"] = blueprint_sha256
        for task in state["gpt_tasks"]:
            task["metadata"]["blueprint_sha256"] = blueprint_sha256
        _write_json(state_path, state)
        report["artifacts"]["blueprint"]["sha256"] = blueprint_sha256
        for task in report["gpt_tasks"]:
            task["metadata"]["blueprint_sha256"] = blueprint_sha256
        _write_json(run_dir / "report.json", report)

    def test_f15_sec_03_rejects_proof_found_only_in_unrelated_section(self) -> None:
        with self.project() as (project, run_dir, report):
            blueprint = (
                "## statement\nLet x = 1.\n\n"
                "## proof\nThis is a different proof.\n\n"
                "## notes\nBy assumption, x = 1.\n"
            )
            self.rewrite_blueprint(project, run_dir, report, blueprint)
            with self.assertRaises(ValueError):
                _validate_reused_run(project, "V1_04", self.fixture.STATEMENT, run_dir, report)
            with self.assertRaises(ValueError):
                build_library_entry("V1_04", self.fixture.STATEMENT, report, run_dir)

    def test_f15_sec_03_rejects_proof_that_is_only_a_substring_of_proof_section(self) -> None:
        with self.project() as (project, run_dir, report):
            blueprint = "## statement\nLet x = 1.\n\n## proof\nBy assumption, x = 1. Extra text.\n"
            self.rewrite_blueprint(project, run_dir, report, blueprint)
            with self.assertRaises(ValueError):
                _validate_reused_run(project, "V1_04", self.fixture.STATEMENT, run_dir, report)

    def test_f15_sec_03_exact_proof_section_remains_valid(self) -> None:
        with self.project() as (project, run_dir, report):
            blueprint = "## statement\nLet x = 1.\n\n## proof\nBy assumption, x = 1.\n"
            self.rewrite_blueprint(project, run_dir, report, blueprint)
            entry = build_library_entry("V1_04", self.fixture.STATEMENT, report, run_dir)
            self.assertEqual(entry["proof"], self.fixture.PROOF)

    def set_conditional_assumptions(self, project: Path, run_dir: Path, report: dict, assumptions: object) -> None:
        draft_path = run_dir / "draft.json"
        draft = _read_json(draft_path)
        draft["proof_status"] = "conditional"
        draft["conditional_assumptions"] = assumptions
        _write_json(draft_path, draft)
        report["proof_status"] = "conditional"
        report["conditional_assumptions"] = assumptions
        report["conditional_packet"] = {
            "review_statement": self.fixture.STATEMENT,
            "original_statement_sha256": _sha256(self.fixture.STATEMENT),
            "review_statement_sha256": _sha256(self.fixture.STATEMENT),
            "proof_sha256": _sha256(self.fixture.PROOF),
            "assumptions": assumptions,
        }
        report["review_statement_sha256"] = _sha256(self.fixture.STATEMENT)
        _write_json(run_dir / "report.json", report)
        library_path = project / "lemma_library" / "V1_04.json"
        library = _read_json(library_path)
        library["conditional_assumptions"] = assumptions
        _write_json(library_path, library)

    def test_f15_sec_04_rejects_string_conditional_assumptions(self) -> None:
        with self.project() as (project, run_dir, report):
            self.set_conditional_assumptions(project, run_dir, report, "x = 1")
            with self.assertRaises(ValueError):
                _validate_reused_run(project, "V1_04", self.fixture.STATEMENT, run_dir, report)
            with self.assertRaises(ValueError):
                build_library_entry("V1_04", self.fixture.STATEMENT, report, run_dir)

    def test_f15_sec_04_rejects_empty_conditional_assumptions(self) -> None:
        with self.project() as (project, run_dir, report):
            self.set_conditional_assumptions(project, run_dir, report, [])
            with self.assertRaises(ValueError):
                _validate_reused_run(project, "V1_04", self.fixture.STATEMENT, run_dir, report)
            with self.assertRaises(ValueError):
                build_library_entry("V1_04", self.fixture.STATEMENT, report, run_dir)

    def test_f15_sec_04_rejects_non_string_conditional_assumptions(self) -> None:
        with self.project() as (project, run_dir, report):
            self.set_conditional_assumptions(project, run_dir, report, ["x = 1", 2])
            with self.assertRaises(ValueError):
                _validate_reused_run(project, "V1_04", self.fixture.STATEMENT, run_dir, report)
            with self.assertRaises(ValueError):
                build_library_entry("V1_04", self.fixture.STATEMENT, report, run_dir)

    def test_f15_sec_04_valid_conditional_assumptions_remain_valid(self) -> None:
        with self.project() as (project, run_dir, report):
            self.set_conditional_assumptions(project, run_dir, report, ["x = 1"])
            entry = build_library_entry("V1_04", self.fixture.STATEMENT, report, run_dir)
            self.assertEqual(entry["conditional_assumptions"], ["x = 1"])

    def test_f15_sec_02_recovery_malformed_artifact_fails_closed(self) -> None:
        with self.project() as (project, run_dir, _):
            state_path = run_dir / "state.json"
            state = _read_json(state_path)
            state["artifacts"]["blueprint"] = []
            _write_json(state_path, state)
            record = load_evidence_record(project, "V1_04")
            self.assertIsNotNone(record)
            self.assertEqual(record["final_status"], "unbound")
            self.assertIsNone(record.get("approved"))

    def test_f15_sec_02_recovery_malformed_checkpoint_fails_closed(self) -> None:
        with self.project() as (project, run_dir, _):
            state_path = run_dir / "state.json"
            state = _read_json(state_path)
            state["checkpoints"]["final_review"] = []
            _write_json(state_path, state)
            record = load_evidence_record(project, "V1_04")
            self.assertIsNotNone(record)
            self.assertEqual(record["final_status"], "unbound")
            self.assertIsNone(record.get("approved"))

    def test_f15_log_04_rejects_non_string_dependencies_and_unresolved_gaps(self) -> None:
        base = {
            "branch": "B",
            "current_conclusion": "done",
            "proof_or_counterexample": "proof",
            "dependencies": [],
            "unresolved_gaps": [],
            "next_step": "continue",
        }
        for field in ("dependencies", "unresolved_gaps"):
            for invalid in ([1], [None], [{"id": "V1_04"}], ["valid", 2]):
                with self.subTest(field=field, invalid=invalid):
                    payload = dict(base)
                    payload[field] = invalid
                    with self.assertRaises(ValueError):
                        validate_reasoning_response(payload)
        valid = dict(base, dependencies=["V1_04"], unresolved_gaps=["gap"])
        self.assertEqual(validate_reasoning_response(valid), valid)

    def test_f15_log_05_build_library_entry_rejects_non_dict_report(self) -> None:
        with self.project() as (_, run_dir, _):
            for report in (None, [], "completed", 1):
                with self.subTest(report=report):
                    with self.assertRaises(ValueError):
                        build_library_entry("V1_04", self.fixture.STATEMENT, report, run_dir)

    def prepare_auto_project(self, project: Path, run_dir: Path) -> Path:
        state_path = run_dir / "state.json"
        state = _read_json(state_path)
        state["created_at_utc"] = "2026-12-18T00:00:00+00:00"
        state["checkpoints"]["route_decision"] = {"recommended_branch": "B"}
        state["checkpoints"]["draft"] = {"path": "draft.json", "artifact": state["artifacts"]["blueprint"]}
        draft_path = run_dir / "draft.json"
        draft = _read_json(draft_path)
        draft.update(
            {
                "branch": "B",
                "current_conclusion": "complete",
                "proof_or_counterexample": draft["proof"],
                "dependencies": [],
                "unresolved_gaps": [],
                "next_step": "verify",
            }
        )
        _write_json(draft_path, draft)
        negative_path = run_dir / "verification_reports" / "bad.json"
        _write_json(
            negative_path,
            {
                "http_status": 200,
                "proof_sha256": _sha256("bad"),
                "statement_sha256": _sha256(self.fixture.STATEMENT),
                "report": {"verdict": "wrong", "verification_report": {"critical_errors": ["bad proof"], "gaps": []}},
            },
        )
        state["checkpoints"]["negative_control"] = {
            "report": str(negative_path),
            "proof_sha256": _sha256("bad"),
            "statement_sha256": _sha256(self.fixture.STATEMENT),
        }
        actual_path = run_dir / "verification_reports" / "actual_1.json"
        state["checkpoints"]["verify_actual_1"] = {
            "report": str(actual_path),
            "proof_sha256": _sha256(self.fixture.PROOF),
            "statement_sha256": _sha256(self.fixture.STATEMENT),
        }
        _write_json(state_path, state)
        return self.write_plan(project)

    def test_f15_log_02_resume_preflight_rejects_nested_malformations_before_side_effects(self) -> None:
        mutations = (
            ("artifacts_blueprint_list", ("artifacts", "blueprint"), []),
            ("draft_checkpoint_artifact_list", ("checkpoints", "draft", "artifact"), []),
            ("draft_checkpoint_path_list", ("checkpoints", "draft", "path"), []),
            ("draft_checkpoint_path_escape", ("checkpoints", "draft", "path"), "../outside.json"),
            ("draft_checkpoint_artifact_mismatch", ("checkpoints", "draft", "artifact"), {"sha256": "0" * 64}),
            ("final_checkpoint_review_list", ("checkpoints", "final_review", "review"), []),
            ("final_checkpoint_task_id_int", ("checkpoints", "final_review", "task_id"), 1),
            ("final_checkpoint_proof_hash_list", ("checkpoints", "final_review", "proof_sha256"), []),
            ("final_checkpoint_payload_hash_list", ("checkpoints", "final_review", "payload_sha256"), []),
            ("task_kind_list", ("gpt_tasks", 0, "kind"), []),
            ("task_result_review_list", ("gpt_tasks", 0, "result", "review"), []),
            ("route_branch_list", ("checkpoints", "route_decision", "recommended_branch"), []),
        )
        for name, path, value in mutations:
            with self.subTest(name=name), self.project() as (project, run_dir, _):
                plan_path = self.prepare_auto_project(project, run_dir)
                state_path = run_dir / "state.json"
                state = _read_json(state_path)
                cursor = state
                for key in path[:-1]:
                    cursor = cursor[key]
                cursor[path[-1]] = value
                _write_json(state_path, state)
                before = state_path.read_bytes()
                with (
                    patch("rethlas_step5.auto.VerificationService"),
                    patch("rethlas_step5.auto.WorkerClient") as worker_ctor,
                    patch("rethlas_step5.auto.MemoryStore"),
                    patch("rethlas_step5.auto.CodexClient"),
                    patch("rethlas_step5.auto.Step5Client"),
                    patch("rethlas_step5.auto.Step5Runner"),
                    patch("rethlas_step5.auto.wait_for_available_memory"),
                ):
                    report = run_auto(project, plan_path, resume=True)
                    self.assertEqual(report["status"], "blocked")
                    self.assertEqual(worker_ctor.call_count, 0)
                self.assertEqual(state_path.read_bytes(), before)

    def test_f15_log_02_resume_preflight_rejects_invalid_draft_and_final_review_files(self) -> None:
        for name in ("draft_invalid_json", "draft_wrong_shape", "final_review_invalid_json"):
            with self.subTest(name=name), self.project() as (project, run_dir, _):
                plan_path = self.prepare_auto_project(project, run_dir)
                if name == "draft_invalid_json":
                    (run_dir / "draft.json").write_text("not-json", encoding="utf-8")
                elif name == "draft_wrong_shape":
                    _write_json(run_dir / "draft.json", [])
                else:
                    (run_dir / "final_review.json").write_text("not-json", encoding="utf-8")
                state_path = run_dir / "state.json"
                before = state_path.read_bytes()
                with (
                    patch("rethlas_step5.auto.VerificationService"),
                    patch("rethlas_step5.auto.WorkerClient") as worker_ctor,
                    patch("rethlas_step5.auto.MemoryStore"),
                    patch("rethlas_step5.auto.CodexClient"),
                    patch("rethlas_step5.auto.Step5Client"),
                    patch("rethlas_step5.auto.Step5Runner"),
                    patch("rethlas_step5.auto.wait_for_available_memory"),
                ):
                    report = run_auto(project, plan_path, resume=True)
                    self.assertEqual(report["status"], "blocked")
                    self.assertEqual(worker_ctor.call_count, 0)
                self.assertEqual(state_path.read_bytes(), before)

    def test_f15_log_02_valid_completed_resume_still_constructs_worker_once(self) -> None:
        with self.project() as (project, run_dir, _):
            plan_path = self.prepare_auto_project(project, run_dir)
            with (
                patch("rethlas_step5.auto.VerificationService"),
                patch("rethlas_step5.auto.WorkerClient") as worker_ctor,
                patch("rethlas_step5.auto.MemoryStore"),
                patch("rethlas_step5.auto.CodexClient"),
                patch("rethlas_step5.auto.Step5Client"),
                patch("rethlas_step5.auto.Step5Runner"),
                patch("rethlas_step5.auto.wait_for_available_memory"),
            ):
                worker = worker_ctor.return_value
                worker.load_problem.return_value = {
                    "statement": self.fixture.STATEMENT,
                    "dependencies": [],
                    "assumptions": [],
                    "references": [],
                }
                worker.publish_verified.return_value = {
                    "report_path": "published.json",
                    "sha256": _read_json(run_dir / "state.json")["artifacts"]["blueprint"]["sha256"],
                }
                report = run_auto(project, plan_path, resume=True)
                self.assertEqual(report["status"], "completed")
                self.assertEqual(worker_ctor.call_count, 1)

    def test_f15_log_01_deep_malformed_payloads_force_unbound(self) -> None:
        cases = (
            ("state_object", "state", (), []),
            ("report_object", "report", (), []),
            ("checkpoints_object", "state", ("checkpoints",), []),
            ("checkpoint_member", "state", ("checkpoints", "final_review"), []),
            ("checkpoint_task_id", "state", ("checkpoints", "final_review", "task_id"), 1),
            ("checkpoint_review", "state", ("checkpoints", "final_review", "review"), {"approved": True, "issues": "bad"}),
            ("task_id", "state", ("gpt_tasks", 0, "task_id"), 1),
            ("task_kind", "state", ("gpt_tasks", 0, "kind"), []),
            ("task_metadata", "state", ("gpt_tasks", 0, "metadata"), []),
            ("task_result", "state", ("gpt_tasks", 0, "result"), []),
            ("artifacts_object", "state", ("artifacts",), []),
            ("artifact_member", "state", ("artifacts", "blueprint"), []),
            ("artifact_hash", "state", ("artifacts", "blueprint", "sha256"), []),
            ("budgets_object", "state", ("budgets",), []),
            ("budget_value", "state", ("budgets", "gpt_used"), "many"),
            ("report_checks", "report", ("checks",), {"actual_proof_verified": "yes"}),
            ("report_artifacts", "report", ("artifacts",), []),
            ("report_artifact_member", "report", ("artifacts", "blueprint"), []),
            ("report_tasks", "report", ("gpt_tasks",), [1]),
            ("report_task_id", "report", ("gpt_tasks", 0, "task_id"), 1),
            ("report_conditional_packet", "report", ("conditional_packet",), []),
            ("final_review_object", "final", (), []),
            ("final_review_issues", "final", ("issues",), "bad"),
            ("final_review_approved", "final", ("approved",), 1),
            ("final_review_status", "final", ("status",), ["approved"]),
            ("final_review_flag", "final", ("simulated",), "false"),
        )
        for name, target, path, value in cases:
            with self.subTest(name=name), self.project() as (project, run_dir, report):
                state = _read_json(run_dir / "state.json")
                final = _read_json(run_dir / "final_review.json")
                payloads = {"state": state, "report": report, "final": final}
                payload = payloads[target]
                if not path:
                    payloads[target] = value
                else:
                    cursor = payload
                    for key in path[:-1]:
                        cursor = cursor[key]
                    cursor[path[-1]] = value
                _write_json(run_dir / "state.json", payloads["state"])
                _write_json(run_dir / "report.json", payloads["report"])
                _write_json(run_dir / "final_review.json", payloads["final"])
                view = history.build_recovery_view(project, run_dir)
                self.assertEqual(view["review"]["final"]["status"], "unbound")
                self.assertEqual(view["review"]["final"]["current_version_status"], "unbound")
                self.assertIsNone(view["review"]["final"]["approved"])
                self.assertTrue(view["issues"])

    def test_f15_log_03_preserves_nearby_math_and_does_not_over_redact(self) -> None:
        controls = (
            "D_*/2",
            "min(D_*/2, gamma_*(d))",
            "D_*/2，存在",
            "D_*/2。存在",
            "D_*/2；存在",
            "D_*/2、存在",
            "x /y/z",
            "x /a/b",
            "x /2",
            "D_* /2",
            "(x) /2",
            "x /y/z，存在",
            "x /y/z。存在",
            r"\\[1mm]",
            "https://example.com/root/private",
            "http://example.com/a/b/c",
            "//example.com/a/b/c",
            "a/b/c",
            "x / y / z",
            "$p=(d+2)/(d-2)$, $l_{i,n}/l_{j,n}+l_{j,n}/l_{i,n}+|a_{i,n}-a_{j,n}|/l_{i,n}$, and [B, Lemma 3.8](https://arxiv.org/pdf/2512.18840v3#page=55)",
        )
        for value in controls:
            with self.subTest(value=value):
                self.assertEqual(history._redact_local_paths(value), value)
        for value in ("D_*/2x", "x /y/zx", "x /root"):
            with self.subTest(nonmath=value):
                self.assertIn("<redacted-local-path>", history._redact_local_paths(value))


if __name__ == "__main__":
    unittest.main()

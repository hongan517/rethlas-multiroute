from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rethlas_step5 import history
from rethlas_step5.auto import AutoError, _resume_safe, run_auto
from rethlas_step5.dependencies import (
    _HISTORICAL_AMBIGUOUS_PROSE,
    build_dependency_manifest,
    suggested_dependency_ids,
    validate_dependency_manifest,
)
from rethlas_step5.history import _redact_local_paths, replay_history
from rethlas_step5.offline_pipeline import _manifest_for_view
from rethlas_step5.recovery_packs import (
    build_v5_03_conditional_pack,
    build_v6_01_dependency_pack,
    load_evidence_record,
)
from tests.test_final11_remediation_regressions import (
    Final11FinalReviewAdmissionRegressionTests,
    Final11ProvenanceSourceRegressionTests,
)


class Final13DependencyControlRegressionTests(unittest.TestCase):
    CF_CONTROLS = ("\u200b", "\u202e", "\u2066", "\u2069", "\ufeff")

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

    def test_cf_controls_fail_closed_in_both_dependency_fields(self) -> None:
        for field in ("packet_suggested", "draft_declared"):
            for control in self.CF_CONTROLS:
                for value in (f"V1_04{control}copy", f"V1_04 {control} copy"):
                    with self.subTest(field=field, value=value):
                        with self.assertRaises(ValueError):
                            suggested_dependency_ids([value], field=field)

    def test_cf_controls_cannot_create_or_forge_ready_manifests(self) -> None:
        for field in ("packet_suggested", "draft_declared"):
            for control in self.CF_CONTROLS:
                value = f"V1_04{control}copy"
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        _manifest_for_view(Path("unused"), self.view(field, value))
                    manifest = build_dependency_manifest(problem_id="P2", body_calls=[], evidence_index={})
                    manifest["packet_suggested"] = [value]
                    manifest["ready_for_final_review"] = True
                    manifest["ready_for_publication"] = True
                    self.assertFalse(validate_dependency_manifest(manifest))

    def test_exact_historical_prose_allowlist_remains_accepted(self) -> None:
        self.assertEqual(len(_HISTORICAL_AMBIGUOUS_PROSE), 10)
        for value in _HISTORICAL_AMBIGUOUS_PROSE:
            with self.subTest(value=value):
                self.assertEqual(suggested_dependency_ids([value]), [])


class Final13RunConfinementRegressionTests(unittest.TestCase):
    PROJECT = Final11FinalReviewAdmissionRegressionTests()

    def test_copied_external_run_is_rejected_before_any_run_json_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project, run_dir, _ = self.PROJECT.make_project(root, {"approved": True, "issues": []})
            copied = root / "external" / "paper_V1_04" / "auto_R1"
            shutil.copytree(run_dir, copied)
            report_path = copied / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["run_dir"] = str(copied)
            report_path.write_text(json.dumps(report), encoding="utf-8")

            with patch("rethlas_step5.history._read_json", wraps=history._read_json) as read_json:
                with self.assertRaises(ValueError):
                    history.build_recovery_view(project, copied)
            read_json.assert_not_called()

    def test_noncanonical_or_invalid_run_directory_names_are_rejected_before_reads(self) -> None:
        for name in ("copy_R1", "auto_", "auto_R1!"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                project, run_dir, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
                candidate = run_dir.parent / name
                shutil.copytree(run_dir, candidate)
                report_path = candidate / "report.json"
                report = json.loads(report_path.read_text(encoding="utf-8"))
                report["run_dir"] = str(candidate)
                report_path.write_text(json.dumps(report), encoding="utf-8")
                with patch("rethlas_step5.history._read_json", wraps=history._read_json) as read_json:
                    with self.assertRaises(ValueError):
                        history.build_recovery_view(project, candidate)
                read_json.assert_not_called()

    def test_valid_canonical_run_remains_approved_and_relative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            view = history.build_recovery_view(project, run_dir)
            self.assertEqual(view["review"]["final"]["status"], "approved")
            self.assertEqual(view["review"]["final"]["current_version_status"], "approved")
            self.assertEqual(view["next_action"]["category"], "archive_verified")
            self.assertEqual(view["run_dir"], "runs/paper_V1_04/auto_R1")


class Final13UnixPathRedactionRegressionTests(unittest.TestCase):
    PROJECT = Final11FinalReviewAdmissionRegressionTests()
    UNIX_PATHS = (
        "/root/private/state.json",
        "/var/tmp/private/state.json",
        "/opt/rethlas/private/state.json",
        "/workspace/private/state.json",
        "/data/private/state.json",
        "/app/private/state.json",
        "/scratch/private/state.json",
    )

    def test_common_absolute_unix_roots_are_redacted_without_touching_urls_or_math(self) -> None:
        value = "failed at " + " ".join(self.UNIX_PATHS) + "; see https://example.com/root/private and a/b/c"
        redacted = _redact_local_paths(value)
        for path in self.UNIX_PATHS:
            self.assertNotIn(path, redacted)
        self.assertEqual(redacted.count("<redacted-local-path>"), len(self.UNIX_PATHS))
        self.assertIn("https://example.com/root/private", redacted)
        self.assertIn("a/b/c", redacted)
        math_and_url = (
            r"$p=(d+2)/(d-2)$, $l_{i,n}/l_{j,n}+l_{j,n}/l_{i,n}+|a_{i,n}-a_{j,n}|/l_{i,n}$, "
            r"and [B, Lemma 3.8](https://arxiv.org/pdf/2512.18840v3#page=55)"
        )
        self.assertEqual(_redact_local_paths(math_and_url), math_and_url)

    def test_replay_export_redacts_common_absolute_unix_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["last_error"] = "failed at " + " ".join(self.UNIX_PATHS)
            state_path.write_text(json.dumps(state), encoding="utf-8")
            batch_path = project / "lemma_library" / "batch_report.json"
            batch_path.write_text(json.dumps({"entries": ["V1_04"]}), encoding="utf-8")
            output = project / "offline_runs" / "unix-redaction"
            replay_history(
                project,
                {"batch_id": "final13", "batch_report": "lemma_library/batch_report.json"},
                output,
                output_root=project,
            )
            text = (output / "history_index.json").read_text(encoding="utf-8")
            for path in self.UNIX_PATHS:
                self.assertNotIn(path, text)
            self.assertIn("<redacted-local-path>", text)


class Final13MalformedRecoveryStateRegressionTests(unittest.TestCase):
    PROJECT = Final11FinalReviewAdmissionRegressionTests()

    def test_malformed_task_call_and_nested_containers_are_structured_and_unbound(self) -> None:
        def mutate_state(field: str, value: object):
            return lambda state, report: state.__setitem__(field, value)

        def mutate_report(field: str, value: object):
            return lambda state, report: report.__setitem__(field, value)

        def failed_task_with_null_metadata(state: dict, report: dict) -> None:
            state["gpt_tasks"] = [
                {"task_id": "failed-task", "kind": "verify_actual", "status": "failed", "metadata": None}
            ]

        def completed_task_with_list_result(state: dict, report: dict) -> None:
            state["gpt_tasks"][0]["result"] = []

        cases = (
            ("gpt_tasks_null_element", mutate_state("gpt_tasks", [None]), "gpt_tasks[0]"),
            ("gpt_tasks_wrong_container", mutate_state("gpt_tasks", {}), "gpt_tasks"),
            ("step5_calls_null_element", mutate_state("step5_calls", [None]), "step5_calls[0]"),
            ("step5_calls_wrong_container", mutate_state("step5_calls", {}), "step5_calls"),
            ("failed_task_null_metadata", failed_task_with_null_metadata, "gpt_tasks[0].metadata"),
            ("completed_task_list_result", completed_task_with_list_result, "gpt_tasks[0].result"),
            ("budgets_wrong_container", mutate_state("budgets", []), "budgets"),
            ("checkpoints_wrong_container", mutate_state("checkpoints", []), "checkpoints"),
            ("checks_wrong_container", mutate_report("checks", []), "checks"),
        )
        for name, mutate, field in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                project, run_dir, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
                state_path = run_dir / "state.json"
                report_path = run_dir / "report.json"
                state = json.loads(state_path.read_text(encoding="utf-8"))
                report = json.loads(report_path.read_text(encoding="utf-8"))
                mutate(state, report)
                state_path.write_text(json.dumps(state), encoding="utf-8")
                report_path.write_text(json.dumps(report), encoding="utf-8")

                view = history.build_recovery_view(project, run_dir)
                matching = [issue for issue in view["issues"] if issue.get("type") == "invalid_container"]
                self.assertTrue(any(issue.get("field") == field for issue in matching), matching)
                self.assertNotEqual(view["review"]["final"]["status"], "approved")
                self.assertEqual(view["review"]["final"]["current_version_status"], "unbound")
                self.assertNotEqual(view["next_action"]["category"], "archive_verified")

    def test_valid_completed_run_remains_approved_and_archive_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            view = history.build_recovery_view(project, run_dir)
            self.assertEqual(view["review"]["final"]["status"], "approved")
            self.assertEqual(view["review"]["final"]["current_version_status"], "approved")
            self.assertEqual(view["next_action"]["category"], "archive_verified")


class Final13ResumeValidationRegressionTests(unittest.TestCase):
    def test_resume_safe_requires_gpt_tasks_to_be_a_list_of_objects(self) -> None:
        for tasks in ([None], {}, None, "invalid"):
            with self.subTest(tasks=tasks):
                ledger = SimpleNamespace(state={"gpt_tasks": tasks})
                with self.assertRaisesRegex(AutoError, "gpt_tasks"):
                    _resume_safe(ledger)
        _resume_safe(SimpleNamespace(state={"gpt_tasks": []}))
        _resume_safe(SimpleNamespace(state={"gpt_tasks": [{"status": "completed"}]}))

    def test_resume_safe_rejects_malformed_nested_containers_before_side_effects(self) -> None:
        cases = (
            ({"gpt_tasks": [{"status": "completed", "metadata": None}]}, "gpt_tasks"),
            ({"gpt_tasks": [{"status": "completed", "result": []}]}, "gpt_tasks"),
            ({"gpt_tasks": [{"status": "reserved"}]}, "gpt_tasks"),
            ({"gpt_tasks": [], "step5_calls": [None]}, "step5_calls"),
            ({"gpt_tasks": [], "step5_calls": [{"metadata": None}]}, "step5_calls"),
            ({"gpt_tasks": [], "budgets": []}, "budgets"),
            ({"gpt_tasks": [], "checkpoints": []}, "checkpoints"),
        )
        for state, field in cases:
            with self.subTest(state=state):
                with self.assertRaisesRegex(AutoError, field):
                    _resume_safe(SimpleNamespace(state=state))

    def test_run_auto_resume_rejects_null_task_before_worker_or_state_side_effects(self) -> None:
        for task in (
            None,
            {"task_id": "final", "status": "completed", "metadata": None},
            {"task_id": "final", "status": "completed", "result": []},
        ):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_dir = root / "runs" / "paper_V1_04" / "auto_R1"
                run_dir.mkdir(parents=True)
                state_path = run_dir / "state.json"
                state_path.write_text(
                    json.dumps({"problem_id": "paper_V1_04", "gpt_tasks": [task]}),
                    encoding="utf-8",
                )
                plan_path = root / "plan.json"
                plan_path.write_text(
                    json.dumps(
                        {
                            "problem_id": "paper_V1_04",
                            "run_id": "R1",
                            "negative_control": {"label": "bad"},
                        }
                    ),
                    encoding="utf-8",
                )
                before = state_path.read_bytes()
                with patch("rethlas_step5.auto.WorkerClient") as worker_ctor:
                    with self.assertRaisesRegex(AutoError, "gpt_tasks"):
                        run_auto(root, plan_path, resume=True)
                worker_ctor.assert_not_called()
                self.assertEqual(state_path.read_bytes(), before)


class Final13AssumptionContainerRegressionTests(unittest.TestCase):
    PROJECT = Final11FinalReviewAdmissionRegressionTests()

    @staticmethod
    def write_pack_fixture(root: Path, problem_id: str, library: dict, draft: dict) -> Path:
        run_dir = root / "runs" / f"paper_{problem_id}" / "auto_R1"
        run_dir.mkdir(parents=True)
        (run_dir / "draft.json").write_text(json.dumps(draft), encoding="utf-8")
        library_path = root / "lemma_library" / f"{problem_id}.json"
        library_path.parent.mkdir(parents=True, exist_ok=True)
        library_path.write_text(json.dumps(library), encoding="utf-8")
        return run_dir

    def test_evidence_loader_rejects_malformed_assumption_containers(self) -> None:
        for field in ("actual_assumptions", "conditional_assumptions"):
            for value in (1, "A", {}, [1]):
                with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                    project, _, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
                    library_path = project / "lemma_library" / "V1_04.json"
                    library = json.loads(library_path.read_text(encoding="utf-8"))
                    library[field] = value
                    library_path.write_text(json.dumps(library), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_evidence_record(project, "V1_04")

    def test_evidence_loader_preserves_missing_none_and_valid_assumption_lists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project, _, _ = self.PROJECT.make_project(Path(tmp), {"approved": True, "issues": []})
            library_path = project / "lemma_library" / "V1_04.json"
            library = json.loads(library_path.read_text(encoding="utf-8"))
            library.pop("actual_assumptions")
            library["conditional_assumptions"] = None
            library_path.write_text(json.dumps(library), encoding="utf-8")
            self.assertEqual(load_evidence_record(project, "V1_04")["assumptions"], [])
            library["actual_assumptions"] = ["A"]
            library["conditional_assumptions"] = ["H"]
            library_path.write_text(json.dumps(library), encoding="utf-8")
            self.assertEqual(load_evidence_record(project, "V1_04")["assumptions"], ["A", "H"])

    def test_pack_builders_reject_malformed_assumption_containers(self) -> None:
        record = Final11ProvenanceSourceRegressionTests.record()
        cases = (
            ("V6_01", "actual_assumptions", 1),
            ("V6_01", "conditional_assumptions", 1),
            ("V5_03", "actual_assumptions", 1),
            ("V5_03", "conditional_assumptions", 1),
        )
        for problem_id, field, value in cases:
            with self.subTest(problem=problem_id, field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                library = {
                    "problem_id": problem_id,
                    "original_statement": "P=>Q",
                    "dependencies": [],
                    "actual_assumptions": [],
                }
                draft = {
                    "proof": "proof",
                    "blueprint_markdown": "## statement\nP=>Q\n\n## proof\nproof\n",
                    "conditional_assumptions": ["H"] if problem_id == "V5_03" else [],
                }
                if field == "actual_assumptions":
                    library[field] = value
                else:
                    draft[field] = value
                self.write_pack_fixture(root, problem_id, library, draft)
                output = root / "output" / problem_id
                loader_value = record if problem_id == "V6_01" else None
                with patch("rethlas_step5.recovery_packs.load_evidence_record", return_value=loader_value):
                    with self.assertRaises(ValueError):
                        if problem_id == "V6_01":
                            build_v6_01_dependency_pack(root, output)
                        else:
                            build_v5_03_conditional_pack(root, output)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

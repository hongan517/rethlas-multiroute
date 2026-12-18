from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rethlas_step5 import history
from rethlas_step5.auto import AutoError, _resume_safe, run_auto
from rethlas_step5.batch import _resolve_reused_run_dir, _validate_reused_run, build_library_entry
from rethlas_step5.recovery_packs import load_evidence_record
from tests import test_final11_remediation_regressions as final11_tests


_TEMP_ROOT = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "rethlas_final14_tests"
_TEMP_ROOT.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class Final14RemediationRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = final11_tests.Final11FinalReviewAdmissionRegressionTests()

    @contextmanager
    def project(self):
        with tempfile.TemporaryDirectory(dir=_TEMP_ROOT) as tmp:
            yield self.fixture.make_project(Path(tmp), {"approved": True, "issues": []})

    def copy_run(self, project: Path, run_dir: Path, destination: Path, *, run_id: str | None = None) -> Path:
        shutil.copytree(run_dir, destination)
        report_path = destination / "report.json"
        report = _read_json(report_path)
        report["run_id"] = run_id if run_id is not None else destination.name.removeprefix("auto_")
        report["run_dir"] = destination.relative_to(project).as_posix()
        _write_json(report_path, report)
        library_path = project / "lemma_library" / "V1_04.json"
        library = _read_json(library_path)
        library["run_dir"] = destination.relative_to(project).as_posix()
        _write_json(library_path, library)
        return destination

    def assert_no_run_reads(self, loader, run_dir: Path) -> None:
        run_reads = [
            call.args[0]
            for call in loader.call_args_list
            if call.args and call.args[0].name in {"state.json", "report.json", "draft.json", "final_review.json"}
            and run_dir in call.args[0].parents
        ]
        self.assertEqual(run_reads, [])

    def write_plan(self, project: Path) -> Path:
        path = project / "plan.json"
        _write_json(
            path,
            {
                "problem_id": "paper_V1_04",
                "run_id": "R1",
                "negative_control": {"label": "bad", "proof": "bad"},
            },
        )
        return path

    def test_recovery_rejects_noncanonical_run_dirs_before_reading_run_evidence(self) -> None:
        cases = ("foreign", "nested/auto_R1", "copy_R1", "auto_", "auto_.hidden", "auto_R1!")
        for name in cases:
            with self.subTest(name=name), self.project() as (project, run_dir, _):
                if name == "foreign":
                    candidate = project / "runs" / "paper_OTHER" / "auto_R1"
                else:
                    candidate = run_dir.parent / name
                candidate = self.copy_run(project, run_dir, candidate)
                with patch("rethlas_step5.recovery_packs._load_json", wraps=__import__("rethlas_step5.recovery_packs", fromlist=["_load_json"])._load_json) as loader:
                    with self.assertRaises(ValueError):
                        load_evidence_record(project, "V1_04")
                    self.assert_no_run_reads(loader, candidate)

    def test_recovery_rejects_empty_run_dir_instead_of_falling_back(self) -> None:
        with self.project() as (project, run_dir, _):
            library_path = project / "lemma_library" / "V1_04.json"
            library = _read_json(library_path)
            library["run_dir"] = ""
            _write_json(library_path, library)
            with patch("rethlas_step5.recovery_packs._load_json", wraps=__import__("rethlas_step5.recovery_packs", fromlist=["_load_json"])._load_json) as loader:
                with self.assertRaises(ValueError):
                    load_evidence_record(project, "V1_04")
                self.assert_no_run_reads(loader, run_dir)

    def test_recovery_discovery_rejects_noncanonical_auto_candidate(self) -> None:
        with self.project() as (project, run_dir, _):
            candidate = self.copy_run(project, run_dir, run_dir.parent / "auto_.hidden")
            shutil.rmtree(run_dir)
            library_path = project / "lemma_library" / "V1_04.json"
            library = _read_json(library_path)
            library.pop("run_dir", None)
            _write_json(library_path, library)
            with patch("rethlas_step5.recovery_packs._load_json", wraps=__import__("rethlas_step5.recovery_packs", fromlist=["_load_json"])._load_json) as loader:
                with self.assertRaises(ValueError):
                    load_evidence_record(project, "V1_04")
                self.assert_no_run_reads(loader, candidate)

    def test_batch_resolver_rejects_noncanonical_auto_names(self) -> None:
        for name in ("copy_R1", "auto_", "auto_.hidden", "auto_R1!"):
            with self.subTest(name=name), self.project() as (project, run_dir, _):
                candidate = self.copy_run(project, run_dir, run_dir.parent / name)
                with self.assertRaises(ValueError):
                    _resolve_reused_run_dir(project, "V1_04", candidate.relative_to(project).as_posix())

    def test_batch_reuse_validation_rejects_noncanonical_auto_names_before_reads(self) -> None:
        for name in ("copy_R1", "auto_", "auto_.hidden", "auto_R1!"):
            with self.subTest(name=name), self.project() as (project, run_dir, _):
                candidate = self.copy_run(project, run_dir, run_dir.parent / name)
                report = _read_json(candidate / "report.json")
                original_open = Path.open
                original_read_text = Path.read_text
                reads = []

                def recording_open(path, *args, **kwargs):
                    if candidate in path.parents:
                        reads.append(path)
                    return original_open(path, *args, **kwargs)

                def recording_read_text(path, *args, **kwargs):
                    if candidate in path.parents:
                        reads.append(path)
                    return original_read_text(path, *args, **kwargs)

                with patch.object(Path, "open", recording_open), patch.object(Path, "read_text", recording_read_text):
                    with self.assertRaises(ValueError):
                        _validate_reused_run(project, "V1_04", self.fixture.STATEMENT, candidate, report)
                self.assertEqual(reads, [])

    def test_library_admission_rejects_noncanonical_auto_names_before_reads(self) -> None:
        for name in ("copy_R1", "auto_", "auto_.hidden", "auto_R1!"):
            with self.subTest(name=name), self.project() as (project, run_dir, _):
                candidate = self.copy_run(project, run_dir, run_dir.parent / name)
                report = _read_json(candidate / "report.json")
                original_open = Path.open
                original_read_text = Path.read_text
                reads = []

                def recording_open(path, *args, **kwargs):
                    if candidate in path.parents:
                        reads.append(path)
                    return original_open(path, *args, **kwargs)

                def recording_read_text(path, *args, **kwargs):
                    if candidate in path.parents:
                        reads.append(path)
                    return original_read_text(path, *args, **kwargs)

                with patch.object(Path, "open", recording_open), patch.object(Path, "read_text", recording_read_text):
                    with self.assertRaises(ValueError):
                        build_library_entry("V1_04", self.fixture.STATEMENT, report, candidate)
                self.assertEqual(reads, [])

    def test_batch_and_library_valid_canonical_run_remains_admissible(self) -> None:
        with self.project() as (project, run_dir, report):
            self.assertEqual(_resolve_reused_run_dir(project, "V1_04", run_dir.relative_to(project).as_posix()), run_dir.resolve())
            _validate_reused_run(project, "V1_04", self.fixture.STATEMENT, run_dir, report)
            entry = build_library_entry("V1_04", self.fixture.STATEMENT, report, run_dir)
            self.assertEqual(entry["status"], "unconditional")

    def test_history_discovery_rejects_noncanonical_auto_candidates_before_report_read(self) -> None:
        for name in ("auto_", "auto_.hidden", "auto_R1!"):
            with self.subTest(name=name), self.project() as (project, run_dir, _):
                candidate = self.copy_run(project, run_dir, run_dir.parent / name)
                shutil.rmtree(run_dir)
                _write_json(project / "lemma_library" / "batch_report.json", {"entries": ["V1_04"]})
                original_read_text = Path.read_text
                reads = []

                def recording_read_text(path, *args, **kwargs):
                    reads.append(path)
                    return original_read_text(path, *args, **kwargs)

                with patch.object(Path, "read_text", recording_read_text):
                    with self.assertRaises(ValueError):
                        history.discover_selected_runs(project)
                self.assertNotIn(candidate / "report.json", reads)

    def test_history_discovery_valid_canonical_run_remains_selected(self) -> None:
        with self.project() as (project, run_dir, _):
            _write_json(project / "lemma_library" / "batch_report.json", {"entries": ["V1_04"]})
            runs = history.discover_selected_runs(project)
            self.assertEqual([(item["problem_id"], item["run_id"]) for item in runs], [("V1_04", "R1")])
            self.assertEqual(Path(runs[0]["run_dir"]), run_dir)

    def test_redaction_redacts_bare_unix_roots(self) -> None:
        for path in ("/root", "/etc", "/srv", "/root/", "/etc/"):
            for template in ("failed at {path}; next", "failed ({path})", "path={path}"):
                with self.subTest(path=path, context=template):
                    redacted = history._redact_local_paths(template.format(path=path))
                    self.assertNotIn(path, redacted)
                    self.assertIn("<redacted-local-path>", redacted)

    def test_redaction_preserves_urls_and_relative_math(self) -> None:
        controls = (
            "https://example.com/root/private",
            "http://example.com/a/b/c",
            "//example.com/a/b/c",
            "https://arxiv.org/pdf/2512.18840v3#page=55",
            "https://example.com/?next=/root/private",
            "https://example.com/?q=/a/b/c#frag",
            "a/b/c",
            "$p=(d+2)/(d-2)$",
            r"$l_{i,n}/l_{j,n}+l_{j,n}/l_{i,n}+|a_{i,n}-a_{j,n}|/l_{i,n}$",
            "x / y / z",
            "Lemma 2.5 and/or 2.7",
        )
        for value in controls:
            with self.subTest(value=value):
                self.assertEqual(history._redact_local_paths(value), value)

    def test_redaction_preserves_ambiguous_math_and_tex_line_breaks(self) -> None:
        controls = ("x /y/z", "x /a/b", r"\\[1mm]")
        for value in controls:
            with self.subTest(value=value):
                self.assertEqual(history._redact_local_paths(value), value)

    def test_redaction_preserves_single_segment_math_after_math_operand(self) -> None:
        controls = (
            "D_*/2",
            "D(c)<E_0+D_*/2",
            "E_0+D_*/2",
            r"\min(D_*/2,\gamma_*(d))",
            "D(c)<E_0+D_*/2$。对固定",
            "D(c)<E_0+D_*/2，存在",
            "x/2",
            "(a)/2",
            r"D_{*,n}/2",
        )
        for value in controls:
            with self.subTest(value=value):
                self.assertEqual(history._redact_local_paths(value), value)

    def test_redaction_still_redacts_roots_after_whitespace_or_punctuation(self) -> None:
        for value in ("failed at /root", "x /root", "x (/etc)", "value=/srv"):
            with self.subTest(value=value):
                redacted = history._redact_local_paths(value)
                self.assertNotIn(value, redacted)
                self.assertIn("<redacted-local-path>", redacted)

    def test_replay_redacts_roots_without_corrupting_math_or_tex(self) -> None:
        controls = (
            "https://example.com/root/private",
            "a/b/c",
            "(d+2)/(d-2)",
            "l_{i,n}/l_{j,n}",
            "x /y/z",
            "x /a/b",
            "D(c)<E_0+D_*/2",
            r"\\[1mm]",
        )
        with self.project() as (project, run_dir, _):
            state_path = run_dir / "state.json"
            state = _read_json(state_path)
            state["last_error"] = "failed at /root; controls: " + " | ".join(controls)
            _write_json(state_path, state)
            _write_json(project / "lemma_library" / "batch_report.json", {"entries": ["V1_04"]})
            output = project / "offline_runs" / "redaction-controls"
            history.replay_history(
                project,
                {"batch_id": "final14", "batch_report": "lemma_library/batch_report.json"},
                output,
                output_root=project,
            )
            index = _read_json(output / "history_index.json")
            error = index["problems"][0]["execution"]["last_error"]
            self.assertNotIn("failed at /root", error)
            self.assertIn("failed at <redacted-local-path>", error)
            for control in controls:
                self.assertIn(control, error)

    def test_history_malformed_state_or_report_forces_unbound_final(self) -> None:
        cases = (
            ("state_list", "state.json", [], "wrong_shape"),
            ("state_null", "state.json", None, "wrong_shape"),
            ("state_int", "state.json", 1, "wrong_shape"),
            ("state_invalid_json", "state.json", "{bad", "invalid_json"),
            ("state_missing", "state.json", ..., "missing_file"),
            ("report_list", "report.json", [], "wrong_shape"),
            ("report_null", "report.json", None, "wrong_shape"),
            ("report_string", "report.json", "bad", "wrong_shape"),
            ("report_invalid_json", "report.json", "{bad", "invalid_json"),
            ("report_missing", "report.json", ..., "missing_file"),
        )
        for name, filename, payload, issue_type in cases:
            with self.subTest(name=name), self.project() as (project, run_dir, _):
                path = run_dir / filename
                if payload is ...:
                    path.unlink()
                elif isinstance(payload, str) and payload == "{bad":
                    path.write_text(payload, encoding="utf-8")
                else:
                    _write_json(path, payload)
                view = history.build_recovery_view(project, run_dir)
                final = view["review"]["final"]
                self.assertEqual(final["status"], "unbound")
                self.assertEqual(final["current_version_status"], "unbound")
                self.assertIsNone(final["approved"])
                self.assertIn(issue_type, {issue["type"] for issue in view["issues"]})

    def test_history_malformed_state_without_final_review_is_unbound(self) -> None:
        with self.project() as (project, run_dir, _):
            _write_json(run_dir / "state.json", [])
            (run_dir / "final_review.json").unlink()
            final = history.build_recovery_view(project, run_dir)["review"]["final"]
            self.assertEqual(final["status"], "unbound")
            self.assertEqual(final["current_version_status"], "unbound")
            self.assertIsNone(final["approved"])

    def test_history_malformed_checkpoint_values_force_unbound_final(self) -> None:
        cases = (
            ("final_review", None),
            ("final_review", []),
            ("route_decision", []),
            ("draft", 1),
            ("published", "bad"),
        )
        for checkpoint_name, value in cases:
            with self.subTest(checkpoint=checkpoint_name, value=value), self.project() as (project, run_dir, _):
                state_path = run_dir / "state.json"
                state = _read_json(state_path)
                state["checkpoints"][checkpoint_name] = value
                _write_json(state_path, state)
                view = history.build_recovery_view(project, run_dir)
                final = view["review"]["final"]
                self.assertEqual(final["status"], "unbound")
                self.assertEqual(final["current_version_status"], "unbound")
                self.assertIsNone(final["approved"])
                invalid_fields = {
                    issue.get("field")
                    for issue in view["issues"]
                    if issue.get("type") == "invalid_container"
                }
                self.assertIn(f"checkpoints.{checkpoint_name}", invalid_fields)

    def test_history_valid_state_and_report_remain_approved(self) -> None:
        with self.project() as (project, run_dir, _):
            final = history.build_recovery_view(project, run_dir)["review"]["final"]
            self.assertEqual(final["status"], "approved")
            self.assertEqual(final["current_version_status"], "approved")
            self.assertIs(final["approved"], True)

    def test_resume_safe_rejects_non_object_top_level_state(self) -> None:
        for state in ([], None, 1, "bad"):
            with self.subTest(state=state):
                with self.assertRaisesRegex(AutoError, "state.*object"):
                    _resume_safe(SimpleNamespace(state=state))

    def test_resume_safe_rejects_unresolved_tasks_without_valid_ids(self) -> None:
        cases = (
            {"status": "reserved"},
            {"status": "reserved", "task_id": None},
            {"status": "reserved", "task_id": ""},
            {"kind": "verify_actual", "status": "failed"},
            {"kind": "verify_actual_retry", "status": "failed", "task_id": 1},
        )
        for task in cases:
            with self.subTest(task=task):
                with self.assertRaisesRegex(AutoError, "task_id"):
                    _resume_safe(SimpleNamespace(state={"gpt_tasks": [task]}))

    def test_resume_safe_minimal_and_completed_controls_remain_valid(self) -> None:
        self.assertIsNone(_resume_safe(SimpleNamespace(state={"gpt_tasks": []})))
        self.assertIsNone(_resume_safe(SimpleNamespace(state={"gpt_tasks": [{"status": "completed"}]})))
        with self.assertRaisesRegex(AutoError, "cannot resume automatically"):
            _resume_safe(SimpleNamespace(state={"gpt_tasks": [{"status": "reserved", "task_id": "task-1"}]}))

    def test_run_auto_rejects_non_object_state_before_side_effects(self) -> None:
        for state_payload in ([], None, 1, "bad"):
            with self.subTest(state=state_payload), self.project() as (project, run_dir, _):
                state_path = run_dir / "state.json"
                _write_json(state_path, state_payload)
                plan_path = self.write_plan(project)
                before = state_path.read_bytes()
                with patch("rethlas_step5.auto.WorkerClient") as worker_ctor, patch("rethlas_step5.auto.VerificationService") as service_ctor:
                    with self.assertRaisesRegex(AutoError, "state.*object"):
                        run_auto(project, plan_path, resume=True)
                    worker_ctor.assert_not_called()
                    service_ctor.assert_not_called()
                self.assertEqual(state_path.read_bytes(), before)

    def test_run_auto_rejects_unresolved_task_without_id_before_side_effects(self) -> None:
        with self.project() as (project, run_dir, _):
            state_path = run_dir / "state.json"
            _write_json(
                state_path,
                {
                    "problem_id": "paper_V1_04",
                    "gpt_tasks": [{"kind": "verify_actual", "status": "failed"}],
                },
            )
            plan_path = self.write_plan(project)
            before = state_path.read_bytes()
            with patch("rethlas_step5.auto.WorkerClient") as worker_ctor, patch("rethlas_step5.auto.VerificationService") as service_ctor:
                with self.assertRaisesRegex(AutoError, "task_id"):
                    run_auto(project, plan_path, resume=True)
                worker_ctor.assert_not_called()
                service_ctor.assert_not_called()
            self.assertEqual(state_path.read_bytes(), before)

    def test_resume_safe_rejects_non_object_artifacts(self) -> None:
        for artifacts in ([], 1, None, "bad"):
            with self.subTest(artifacts=artifacts):
                with self.assertRaisesRegex(AutoError, "artifacts.*object"):
                    _resume_safe(SimpleNamespace(state={"gpt_tasks": [], "artifacts": artifacts}))

    def test_resume_safe_allows_missing_or_object_artifacts(self) -> None:
        self.assertIsNone(_resume_safe(SimpleNamespace(state={"gpt_tasks": []})))
        self.assertIsNone(_resume_safe(SimpleNamespace(state={"gpt_tasks": [], "artifacts": {}})))
        self.assertIsNone(_resume_safe(SimpleNamespace(state={"gpt_tasks": [], "artifacts": {"blueprint": {"sha256": "x"}}})))

    def test_run_auto_rejects_malformed_artifacts_before_side_effects(self) -> None:
        for artifacts in ([], 1):
            with self.subTest(artifacts=artifacts), self.project() as (project, run_dir, _):
                state_path = run_dir / "state.json"
                state = _read_json(state_path)
                state["artifacts"] = artifacts
                _write_json(state_path, state)
                plan_path = self.write_plan(project)
                before = state_path.read_bytes()
                with (
                    patch("rethlas_step5.auto.VerificationService") as service_ctor,
                    patch("rethlas_step5.auto.WorkerClient", side_effect=AssertionError("worker constructed")) as worker_ctor,
                ):
                    with self.assertRaisesRegex(AutoError, "artifacts.*object"):
                        run_auto(project, plan_path, resume=True)
                    service_ctor.assert_not_called()
                    worker_ctor.assert_not_called()
                self.assertEqual(state_path.read_bytes(), before)

    def test_resume_safe_rejects_non_object_checkpoint_values(self) -> None:
        for value in (None, [], 1, "bad"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(AutoError, r"checkpoints\.draft.*object"):
                    _resume_safe(SimpleNamespace(state={"gpt_tasks": [], "checkpoints": {"draft": value}}))

    def test_resume_safe_allows_missing_empty_or_object_checkpoints(self) -> None:
        self.assertIsNone(_resume_safe(SimpleNamespace(state={"gpt_tasks": []})))
        self.assertIsNone(_resume_safe(SimpleNamespace(state={"gpt_tasks": [], "checkpoints": {}})))
        self.assertIsNone(_resume_safe(SimpleNamespace(state={"gpt_tasks": [], "checkpoints": {"draft": {"path": "draft.json"}}})))

    def test_run_auto_rejects_malformed_checkpoint_before_side_effects(self) -> None:
        for checkpoint_name, value in (("draft", []), ("final_review", None)):
            with self.subTest(checkpoint=checkpoint_name), self.project() as (project, run_dir, _):
                state_path = run_dir / "state.json"
                state = _read_json(state_path)
                state["checkpoints"][checkpoint_name] = value
                _write_json(state_path, state)
                plan_path = self.write_plan(project)
                before = state_path.read_bytes()
                with (
                    patch("rethlas_step5.auto.VerificationService") as service_ctor,
                    patch("rethlas_step5.auto.WorkerClient", side_effect=AssertionError("worker constructed")) as worker_ctor,
                ):
                    with self.assertRaisesRegex(AutoError, rf"checkpoints\.{checkpoint_name}.*object"):
                        run_auto(project, plan_path, resume=True)
                    service_ctor.assert_not_called()
                    worker_ctor.assert_not_called()
                self.assertEqual(state_path.read_bytes(), before)

    def test_resume_safe_rejects_non_numeric_known_budget_members(self) -> None:
        fields = ("step5_max", "step5_used", "gpt_max", "gpt_used", "max_seconds")
        for field in fields:
            for value in ("bad", None, True, [], {}):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(AutoError, rf"budgets\.{field}.*number"):
                        _resume_safe(SimpleNamespace(state={"gpt_tasks": [], "budgets": {field: value}}))

    def test_resume_safe_allows_partial_numeric_budgets(self) -> None:
        controls = (
            {"gpt_used": 0, "gpt_max": 1},
            {"step5_used": 0.5, "step5_max": 2.5},
            {"max_seconds": 100},
            {},
        )
        for budgets in controls:
            with self.subTest(budgets=budgets):
                self.assertIsNone(_resume_safe(SimpleNamespace(state={"gpt_tasks": [], "budgets": budgets})))

    def test_run_auto_rejects_malformed_budget_member_before_side_effects(self) -> None:
        cases = (("gpt_used", "bad"), ("gpt_max", True), ("step5_used", None), ("max_seconds", []))
        for field, value in cases:
            with self.subTest(field=field, value=value), self.project() as (project, run_dir, _):
                state_path = run_dir / "state.json"
                state = _read_json(state_path)
                state["budgets"][field] = value
                _write_json(state_path, state)
                plan_path = self.write_plan(project)
                before = state_path.read_bytes()
                with (
                    patch("rethlas_step5.auto.VerificationService") as service_ctor,
                    patch("rethlas_step5.auto.WorkerClient", side_effect=AssertionError("worker constructed")) as worker_ctor,
                ):
                    with self.assertRaisesRegex(AutoError, rf"budgets\.{field}.*number"):
                        run_auto(project, plan_path, resume=True)
                    service_ctor.assert_not_called()
                    worker_ctor.assert_not_called()
                self.assertEqual(state_path.read_bytes(), before)

    def test_recovery_valid_canonical_run_remains_approved(self) -> None:
        with self.project() as (project, run_dir, _):
            record = load_evidence_record(project, "V1_04")
            self.assertEqual(record["final_status"], "approved")
            self.assertEqual((project / record["run_dir"]).resolve(), run_dir.resolve())


if __name__ == "__main__":
    unittest.main()

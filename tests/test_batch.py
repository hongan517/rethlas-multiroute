from __future__ import annotations

import hashlib
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from rethlas_step5.batch import (
    build_library_entry,
    build_plan,
    build_wsl_sync_command,
    discover_problems,
    library_prompt,
    package_problem_files,
    parse_quota_output,
    quota_action,
    run_batch,
    save_library_entry,
)
from rethlas_step5.draft_protocol import build_conditional_proposition
from rethlas_step5.modes import ExternalActionBlocked


def write_completed_run(
    project_root: Path,
    plan: dict,
    statement: str,
    *,
    proof: str = "proof",
    proof_status: str = "unconditional",
    assumptions: list[str] | None = None,
) -> dict:
    run_dir = project_root / "runs" / plan["problem_id"] / f"auto_{plan['run_id']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    assumptions = assumptions or []
    packet = None
    active_statement = statement
    if proof_status == "conditional":
        packet = build_conditional_proposition(statement, assumptions, proof)
        active_statement = packet["review_statement"]
    blueprint = f"## statement\n{active_statement}\n\n## proof\n{proof}\n"
    proof_sha256 = hashlib.sha256(proof.encode("utf-8")).hexdigest()
    statement_sha256 = hashlib.sha256(active_statement.encode("utf-8")).hexdigest()
    blueprint_sha256 = hashlib.sha256(blueprint.encode("utf-8")).hexdigest()
    draft = {
        "proof": proof,
        "blueprint_markdown": blueprint,
        "dependencies": [],
        "proof_status": proof_status,
        "conditional_assumptions": assumptions,
    }
    review = {"approved": True, "issues": []}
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
    actual_path = run_dir / "verification_reports" / "actual_1.json"
    actual_path.parent.mkdir(parents=True, exist_ok=True)
    actual_path.write_text(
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
    artifacts = {"blueprint": {"sha256": blueprint_sha256, "path": "blueprint.md"}}
    report = {
        "status": "completed",
        "problem_id": plan["problem_id"],
        "run_id": plan["run_id"],
        "run_dir": str(run_dir),
        "proof_status": proof_status,
        "conditional_assumptions": assumptions,
        "review_statement_sha256": statement_sha256,
        "artifacts": artifacts,
        "verification_reports": {"actual_1": str(actual_path)},
        "gpt_tasks": [task],
    }
    if packet is not None:
        report["conditional_packet"] = packet
    state = {
        "problem_id": plan["problem_id"],
        "status": "completed",
        "artifacts": artifacts,
        "gpt_tasks": [task],
        "checkpoints": {
            "final_review": {
                "task_id": "final-task",
                "payload_sha256": payload_sha256,
                "proof_sha256": proof_sha256,
                "statement_sha256": statement_sha256,
                "blueprint_sha256": blueprint_sha256,
                "review": review,
            }
        },
    }
    (run_dir / "draft.json").write_text(json.dumps(draft), encoding="utf-8")
    (run_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (run_dir / "final_review.json").write_text(json.dumps(review), encoding="utf-8")
    return report


class BatchQuotaTests(unittest.TestCase):
    def test_parse_quota_output(self) -> None:
        text = """Codex quota bucket: codex (plan: plus)
  primary 5h: 52% used, 48% remaining; resets 2026-12-17T00:39:15+08:00
  secondary 168h: 34% used, 66% remaining; resets 2026-12-19T18:37:29+08:00
  extra credits: balance=0, hasCredits=False, unlimited=False
Ordinary usage allowed: True
Reset credits available: 1
Lifetime tokens: 1,171,893,554
"""
        quota = parse_quota_output(text)
        self.assertEqual(quota["plan"], "plus")
        self.assertEqual(quota["primary_remaining"], 48)
        self.assertEqual(quota["secondary_remaining"], 66)
        self.assertEqual(quota["primary_reset"].isoformat(), "2026-12-17T00:39:15+08:00")
        self.assertTrue(quota["ordinary_usage_allowed"])

    def test_quota_action_run_wait_stop(self) -> None:
        now = datetime(2026, 12, 17, 0, 10, tzinfo=timezone.utc)
        base = {
            "primary_remaining": 48,
            "primary_reset": datetime(2026, 12, 17, 0, 39, tzinfo=timezone.utc),
            "secondary_remaining": 66,
            "ordinary_usage_allowed": True,
        }
        self.assertEqual(quota_action(base, now=now)["action"], "run")
        wait = quota_action({**base, "primary_remaining": 19}, now=now)
        self.assertEqual(wait["action"], "wait")
        self.assertEqual(wait["reset_at"], base["primary_reset"])
        self.assertGreaterEqual(wait["wait_seconds"], 60)
        self.assertEqual(quota_action({**base, "secondary_remaining": 19}, now=now)["action"], "stop")
        self.assertEqual(quota_action({**base, "ordinary_usage_allowed": False}, now=now)["action"], "stop")


class BatchDiscoveryTests(unittest.TestCase):
    def test_discover_problems_sorts_numerically(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["V7_02.md", "V1_10.md", "V1_02.md", "V1_01.md", "notes.md"]:
                (root / name).write_text("# problem\n", encoding="utf-8")
            self.assertEqual(
                discover_problems(root),
                ["V1_01", "V1_02", "V1_10", "V7_02"],
            )


class BatchLibraryTests(unittest.TestCase):
    def test_build_library_entry_marks_conditional_and_keeps_assumptions(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project_root = root / "project"
            proof = "Assume V1_01. Then the conclusion follows."
            statement = "# Problem: V1_05\n\n## Statement\nx\n\n## Assumptions\nAssume V1_01.\n"
            report = write_completed_run(
                project_root,
                {"problem_id": "paper_V1_05", "run_id": "R1"},
                statement,
                proof=proof,
                proof_status="conditional",
                assumptions=["V1_01"],
            )
            run_dir = project_root / "runs" / "paper_V1_05" / "auto_R1"
            entry = build_library_entry(
                "V1_05",
                statement,
                report,
                run_dir,
            )
            self.assertEqual(entry["status"], "conditional")
            self.assertIn("V1_01", entry["actual_assumptions"])
            self.assertEqual(entry["proof_sha256"], entry["proof_sha256"])
            self.assertEqual(len(entry["proof_sha256"]), 64)

    def test_save_library_entry_and_prompt_include_dependency_details(self) -> None:
        with TemporaryDirectory() as tmp:
            library = Path(tmp)
            entry = {
                "problem_id": "V1_01",
                "status": "unconditional",
                "original_statement": "## Statement\nChoose a good time.",
                "proof_result": "## proof\nUse averaging.",
                "actual_assumptions": ["A"],
                "obstacles": [],
            }
            save_library_entry(library, entry)
            self.assertTrue((library / "V1_01.json").is_file())
            self.assertTrue((library / "V1_01.md").is_file())
            index = json.loads((library / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(index["V1_01"]["status"], "unconditional")
            prompt = library_prompt(
                "V1_05",
                [entry, {"problem_id": "V2_01", "status": "failed", "original_statement": "other", "proof_result": "", "actual_assumptions": [], "obstacles": ["x"]}],
                {"V1_05": ["V1_01"]},
            )
            self.assertIn("V1_01", prompt)
            self.assertIn("Choose a good time.", prompt)
            self.assertIn("Use averaging.", prompt)
            self.assertIn("V2_01", prompt)
            self.assertNotIn("## proof\n\n", prompt)

    def test_build_library_entry_records_failure_obstacles(self) -> None:
        with TemporaryDirectory() as tmp:
            project_root = Path(tmp)
            run_dir = project_root / "runs" / "paper_V4_04" / "auto_R1"
            run_dir.mkdir(parents=True)
            report = {"status": "blocked", "error": "AutoError: revised proof still failed strict verification"}
            reports = run_dir / "verification_reports"
            reports.mkdir()
            (reports / "actual_2.json").write_text(
                json.dumps({"report": {"verdict": "wrong", "verification_report": {"critical_errors": ["bad estimate"], "gaps": ["missing compactness"]}}}),
                encoding="utf-8",
            )
            entry = build_library_entry("V4_04", "## Assumptions\nA\n", report, run_dir)
            self.assertEqual(entry["status"], "failed")
            self.assertIn("revised proof still failed", entry["failure_reason"])
            self.assertIn("bad estimate", entry["obstacles"])
            self.assertIn("missing compactness", entry["obstacles"])


class BatchPackagingTests(unittest.TestCase):
    def test_package_problem_files_copies_statement_and_builds_references(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            statement = "# Problem: V1_01\n\n## Statement\nOriginal text.\n"
            (problems / "V1_01.md").write_text(statement, encoding="utf-8")
            pdf_json = root / "pdf.json"
            pdf_json.write_text(json.dumps({"pages": ["page one", "page two", "page three"]}), encoding="utf-8")
            a_markdown = root / "a.md"
            a_markdown.write_text("# A\n\n## 3.1. First\nanalogy one\n\n## 3.2. Second\nanalogy two\n", encoding="utf-8")
            data = root / "data"
            package_problem_files(
                problems,
                "V1_01",
                data,
                pdf_json,
                a_markdown,
                [[1, 2]],
                ["3.1"],
                "LIBRARY CONTEXT",
            )
            problem_id = "paper_V1_01"
            self.assertEqual((data / f"{problem_id}.md").read_text(encoding="utf-8"), statement)
            refs = data / f"{problem_id}.refs"
            b_text = (refs / "B_pp1_2.txt").read_text(encoding="utf-8")
            a_text = (refs / "A_s3.1.txt").read_text(encoding="utf-8")
            self.assertIn("PRINTED PAGE 1", b_text)
            self.assertIn("PRINTED PAGE 2", b_text)
            self.assertIn("ANALOGY ONLY", a_text)
            self.assertIn("analogy one", a_text)
            self.assertNotIn("analogy two", a_text)
            self.assertIn("LIBRARY CONTEXT", (refs / "00_lemma_library.md").read_text(encoding="utf-8"))


class BatchPlanTests(unittest.TestCase):
    def test_build_plan_propagates_budget_model_and_negative_control(self) -> None:
        plan = build_plan(
            "V1_01",
            "20261217T010203Z",
            {"gpt_max": 4, "step5_max": 100, "max_seconds": 10800},
            {"model": "gpt-6.2-sol", "reasoning_effort": "max", "timeout_seconds": 600},
            32768,
            {"label": "bad_time_choice", "proof": "Take sigma=t."},
            allow_conditional=True,
            max_auto_revisions=3,
        )
        self.assertEqual(plan["problem_id"], "paper_V1_01")
        self.assertEqual(plan["run_id"], "20261217T010203Z")
        self.assertEqual(plan["gpt_max"], 4)
        self.assertEqual(plan["max_auto_revisions"], 3)
        self.assertEqual(plan["step5_max"], 100)
        self.assertEqual(plan["max_seconds"], 10800)
        self.assertEqual(plan["step5_max_tokens"], 32768)
        self.assertEqual(plan["codex"]["model"], "gpt-6.2-sol")
        self.assertEqual(plan["negative_control"]["label"], "bad_time_choice")
        self.assertTrue(plan["allow_conditional"])


class BatchRunTests(unittest.TestCase):
    def test_non_strict_modes_fail_before_any_batch_side_effect(self) -> None:
        for mode in ("replay", "explore"):
            for source in ("explicit", "config"):
                with self.subTest(mode=mode, source=source), TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    quota_reader = Mock(side_effect=AssertionError("quota query must not run"))
                    auto_runner = Mock(side_effect=AssertionError("auto runner must not run"))
                    sync_runner = Mock(side_effect=AssertionError("WSL sync must not run"))
                    config = {
                        "mode": mode,
                        "project_root": root / "project",
                        "problem_dir": root / "problems",
                        "library_dir": root / "library",
                        "generation_data_dir": root / "data",
                    }
                    kwargs = {"mode": mode} if source == "explicit" else {}
                    with patch("rethlas_step5.batch.package_problem_files") as package:
                        with self.assertRaises(ExternalActionBlocked):
                            run_batch(
                                config,
                                quota_reader=quota_reader,
                                auto_runner=auto_runner,
                                sync_runner=sync_runner,
                                **kwargs,
                            )
                    quota_reader.assert_not_called()
                    auto_runner.assert_not_called()
                    sync_runner.assert_not_called()
                    package.assert_not_called()
                    self.assertFalse((root / "library").exists())
                    self.assertFalse((root / "project").exists())
                    self.assertFalse((root / "data").exists())

    def test_batch_requires_an_actual_boolean_step5_flag_before_side_effects(self) -> None:
        for value in ("false", "true", 0, 1, None):
            with self.subTest(value=value), TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = {
                    "mode": "strict",
                    "enable_step5": value,
                    "project_root": root / "project",
                    "problem_dir": root / "problems",
                    "library_dir": root / "library",
                    "generation_data_dir": root / "data",
                }
                quota_reader = Mock(side_effect=AssertionError("quota query must not run"))
                auto_runner = Mock(side_effect=AssertionError("auto runner must not run"))
                with self.assertRaises(ValueError):
                    run_batch(config, quota_reader=quota_reader, auto_runner=auto_runner)
                quota_reader.assert_not_called()
                auto_runner.assert_not_called()
                self.assertFalse((root / "project").exists())
                self.assertFalse((root / "library").exists())
                self.assertFalse((root / "data").exists())

    def test_explicit_strict_mode_preserves_batch_execution(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            (problems / "V1_01.md").write_text("# Problem: V1_01\n\n## Statement\nx\n", encoding="utf-8")
            pdf_json = root / "pdf.json"
            pdf_json.write_text(json.dumps({"pages": ["p1"]}), encoding="utf-8")
            a_markdown = root / "a.md"
            a_markdown.write_text("# A\n\n## 3.1. First\nanalogy\n", encoding="utf-8")
            calls = []

            def fake_auto(project_root: Path, plan_path: Path, *, resume: bool = False) -> dict:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                calls.append((plan["problem_id"], resume))
                statement = (problems / f"{plan['problem_id'].removeprefix('paper_')}.md").read_text(encoding="utf-8")
                return write_completed_run(project_root, plan, statement)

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
            result = run_batch(
                config,
                mode="strict",
                quota_reader=lambda: {"primary_remaining": 80, "secondary_remaining": 80},
                auto_runner=fake_auto,
            )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(calls, [("paper_V1_01", False)])

    def test_run_batch_executes_in_order_and_reuses_completed_lemma(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            for problem_id in ["V1_04", "V1_01"]:
                (problems / f"{problem_id}.md").write_text(
                    f"# Problem: {problem_id}\n\n## Statement\nOriginal {problem_id}.\n\n## Assumptions\nA\n",
                    encoding="utf-8",
                )
            pdf_json = root / "pdf.json"
            pdf_json.write_text(json.dumps({"pages": ["p1", "p2"]}), encoding="utf-8")
            a_markdown = root / "a.md"
            a_markdown.write_text("# A\n\n## 3.1. First\nanalogy\n", encoding="utf-8")

            reused_run = root / "project" / "runs" / "paper_V1_04" / "auto_REUSED"
            reused_reports = reused_run / "verification_reports"
            reused_reports.mkdir(parents=True)
            reused_proof = "reused proof"
            reused_statement = "# Problem: V1_04\n\n## Statement\nOriginal V1_04.\n\n## Assumptions\nA\n"
            reused_blueprint = f"## statement\n{reused_statement}\n\n## proof\n{reused_proof}"
            reused_proof_sha256 = hashlib.sha256(reused_proof.encode("utf-8")).hexdigest()
            reused_blueprint_sha256 = hashlib.sha256(reused_blueprint.encode("utf-8")).hexdigest()
            reused_statement_sha256 = hashlib.sha256(reused_statement.encode("utf-8")).hexdigest()
            (reused_run / "draft.json").write_text(
                json.dumps({"proof": reused_proof, "blueprint_markdown": reused_blueprint, "dependencies": [], "proof_status": "unconditional"}),
                encoding="utf-8",
            )
            actual_path = reused_reports / "actual_1.json"
            actual_path.write_text(
                json.dumps(
                    {
                        "http_status": 200,
                        "proof_sha256": reused_proof_sha256,
                        "statement_sha256": reused_statement_sha256,
                        "report": {"verdict": "correct", "verification_report": {"critical_errors": [], "gaps": []}},
                    }
                ),
                encoding="utf-8",
            )
            reused_report = {
                "status": "completed",
                "problem_id": "paper_V1_04",
                "run_id": "REUSED",
                "run_dir": str(reused_run),
                "proof_status": "unconditional",
                "review_statement_sha256": reused_statement_sha256,
                "artifacts": {"blueprint": {"sha256": reused_blueprint_sha256, "path": "blueprint.md"}},
                "verification_reports": {"actual_1": str(actual_path)},
                "gpt_tasks": [
                    {
                        "task_id": "final-task",
                        "kind": "final_review",
                        "status": "completed",
                        "metadata": {
                            "proof_sha256": reused_proof_sha256,
                            "statement_sha256": reused_statement_sha256,
                            "blueprint_sha256": reused_blueprint_sha256,
                        },
                        "result": {"review": {"approved": True, "issues": []}},
                    }
                ],
            }
            reused_review = {"approved": True, "issues": []}
            reused_payload_sha256 = hashlib.sha256(
                json.dumps(reused_review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            reused_state = {
                "problem_id": "paper_V1_04",
                "status": "completed",
                "artifacts": reused_report["artifacts"],
                "gpt_tasks": reused_report["gpt_tasks"],
                "checkpoints": {
                    "final_review": {
                        "task_id": "final-task",
                        "payload_sha256": reused_payload_sha256,
                        "proof_sha256": reused_proof_sha256,
                        "statement_sha256": reused_statement_sha256,
                        "blueprint_sha256": reused_blueprint_sha256,
                        "review": reused_review,
                    }
                },
            }
            (reused_run / "report.json").write_text(json.dumps(reused_report), encoding="utf-8")
            (reused_run / "state.json").write_text(json.dumps(reused_state), encoding="utf-8")
            (reused_run / "final_review.json").write_text(json.dumps(reused_review), encoding="utf-8")

            calls = []
            plans = []

            def fake_auto(project_root: Path, plan_path: Path, *, resume: bool = False) -> dict:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                calls.append(plan["problem_id"])
                plans.append(plan)
                statement = (problems / f"{plan['problem_id'].removeprefix('paper_')}.md").read_text(encoding="utf-8")
                return write_completed_run(project_root, plan, statement, proof="fresh proof")

            config = {
                "project_root": root / "project",
                "problem_dir": problems,
                "library_dir": root / "library",
                "generation_data_dir": root / "data",
                "pdf_text_json": pdf_json,
                "a_markdown": a_markdown,
                "b_page_ranges": {"V1_01": [[1, 2]], "V1_04": [[1, 2]]},
                "a_sections": {"V1_01": ["3.1"], "V1_04": ["3.1"]},
                "dependencies": {"V1_04": ["V1_01"]},
                "negative_controls": {"V1_01": {"label": "bad", "proof": "bad proof"}},
                "reused": {"V1_04": {"run_dir": str(reused_run)}},
                "budgets": {"gpt_max": 7, "step5_max": 100, "max_seconds": 10800},
                "codex": {"model": "gpt-6.2-sol", "reasoning_effort": "max", "timeout_seconds": 600},
                "step5_max_tokens": 32768,
                "max_auto_revisions": 3,
                "allow_conditional": True,
            }
            result = run_batch(
                config,
                quota_reader=lambda: {
                    "primary_remaining": 80,
                    "primary_reset": datetime(2026, 12, 17, 5, tzinfo=timezone.utc),
                    "secondary_remaining": 80,
                    "ordinary_usage_allowed": True,
                },
                auto_runner=fake_auto,
            )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(calls, ["paper_V1_01"])
            self.assertEqual(plans[0]["gpt_max"], 7)
            self.assertEqual(plans[0]["max_auto_revisions"], 3)
            index = json.loads((root / "library" / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(index["V1_01"]["status"], "unconditional")
            self.assertTrue(index["V1_04"]["status"] == "unconditional")
            reused_entry = json.loads((root / "library" / "V1_04.json").read_text(encoding="utf-8"))
            self.assertTrue(reused_entry["reused"])
            self.assertEqual(len(result["quota_events"]), 3)


    def test_batch_rejects_cross_problem_reused_run_before_library_write(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            problems = root / "problems"
            problems.mkdir()
            current_statement = "# Problem: V1_04\n\n## Statement\nCurrent V1_04 statement.\n"
            (problems / "V1_04.md").write_text(current_statement, encoding="utf-8")
            foreign_run = project / "runs" / "paper_V1_01" / "auto_R1"
            reports = foreign_run / "verification_reports"
            reports.mkdir(parents=True)
            proof = "foreign V1_01 proof"
            blueprint = f"## statement\nForeign V1_01 statement.\n\n## proof\n{proof}\n"
            proof_sha256 = hashlib.sha256(proof.encode("utf-8")).hexdigest()
            blueprint_sha256 = hashlib.sha256(blueprint.encode("utf-8")).hexdigest()
            statement_sha256 = hashlib.sha256(current_statement.encode("utf-8")).hexdigest()
            (foreign_run / "draft.json").write_text(
                json.dumps({"proof": proof, "blueprint_markdown": blueprint, "proof_status": "unconditional", "dependencies": []}),
                encoding="utf-8",
            )
            actual_path = reports / "actual_1.json"
            actual_path.write_text(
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
            report = {
                "status": "completed",
                "problem_id": "paper_V1_01",
                "run_dir": str(foreign_run),
                "proof_status": "unconditional",
                "review_statement_sha256": statement_sha256,
                "artifacts": {"blueprint": {"sha256": blueprint_sha256, "path": "blueprint.md"}},
                "verification_reports": {"actual_1": str(actual_path)},
                "gpt_tasks": [
                    {
                        "task_id": "final-task",
                        "kind": "final_review",
                        "status": "completed",
                        "metadata": {"proof_sha256": proof_sha256, "statement_sha256": statement_sha256, "blueprint_sha256": blueprint_sha256},
                        "result": {"review": {"approved": True, "issues": []}},
                    }
                ],
            }
            (foreign_run / "report.json").write_text(json.dumps(report), encoding="utf-8")
            library = root / "library"
            quota_reader = Mock(return_value={"primary_remaining": 80, "secondary_remaining": 80})
            auto_runner = Mock(side_effect=AssertionError("reused run must not invoke auto"))
            config = {
                "project_root": project,
                "problem_dir": problems,
                "library_dir": library,
                "only_problems": ["V1_04"],
                "reused": {"V1_04": {"run_dir": str(foreign_run)}},
            }
            with self.assertRaisesRegex(ValueError, "paper_V1_04|run_dir"):
                run_batch(config, quota_reader=quota_reader, auto_runner=auto_runner)
            quota_reader.assert_not_called()
            auto_runner.assert_not_called()
            self.assertFalse((library / "V1_04.json").exists())
            self.assertFalse((library / "V1_04.md").exists())
            self.assertFalse((library / "index.json").exists())

    def test_run_batch_resumes_without_rerunning_saved_lemmas(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            for problem_id in ["V1_01", "V1_02"]:
                (problems / f"{problem_id}.md").write_text(
                    f"# Problem: {problem_id}\n\n## Statement\nOriginal {problem_id}.\n\n## Assumptions\nA\n",
                    encoding="utf-8",
                )
            pdf_json = root / "pdf.json"
            pdf_json.write_text(json.dumps({"pages": ["p1"]}), encoding="utf-8")
            a_markdown = root / "a.md"
            a_markdown.write_text("# A\n\n## 3.1. First\nanalogy\n", encoding="utf-8")
            library = root / "library"
            library.mkdir()
            saved = {
                "problem_id": "V1_01",
                "status": "unconditional",
                "original_statement": "saved statement",
                "proof_result": "saved proof",
                "actual_assumptions": ["A"],
                "dependencies": [],
                "conditional_assumptions": [],
                "obstacles": [],
            }
            (library / "V1_01.json").write_text(json.dumps(saved), encoding="utf-8")
            (library / "batch_report.json").write_text(json.dumps({"entries": ["V1_01"]}), encoding="utf-8")

            calls = []

            def fake_auto(project_root: Path, plan_path: Path, *, resume: bool = False) -> dict:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                calls.append(plan["problem_id"])
                statement = (problems / f"{plan['problem_id'].removeprefix('paper_')}.md").read_text(encoding="utf-8")
                return write_completed_run(project_root, plan, statement)

            config = {
                "project_root": root / "project",
                "problem_dir": problems,
                "library_dir": library,
                "generation_data_dir": root / "data",
                "pdf_text_json": pdf_json,
                "a_markdown": a_markdown,
                "b_page_ranges": {"V1_01": [[1, 1]], "V1_02": [[1, 1]]},
                "a_sections": {"V1_01": ["3.1"], "V1_02": ["3.1"]},
                "dependencies": {"V1_02": ["V1_01"]},
                "negative_controls": {
                    "V1_01": {"label": "bad", "proof": "bad proof"},
                    "V1_02": {"label": "bad", "proof": "bad proof"},
                },
                "reused": {},
                "budgets": {"gpt_max": 4, "step5_max": 100, "max_seconds": 10800},
                "codex": {"model": "gpt-6.2-sol", "reasoning_effort": "max", "timeout_seconds": 600},
                "step5_max_tokens": 32768,
                "allow_conditional": True,
            }
            result = run_batch(
                config,
                quota_reader=lambda: {
                    "primary_remaining": 80,
                    "primary_reset": datetime(2026, 12, 17, 5, tzinfo=timezone.utc),
                    "secondary_remaining": 80,
                    "ordinary_usage_allowed": True,
                },
                auto_runner=fake_auto,
            )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(calls, ["paper_V1_02"])
            self.assertEqual(result["entries"], ["V1_01", "V1_02"])
            self.assertEqual([event["problem_id"] for event in result["quota_events"]], ["V1_02", "V1_02"])

    def test_run_batch_can_execute_only_selected_problems(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            for problem_id in ["V1_01", "V1_02", "V1_03"]:
                (problems / f"{problem_id}.md").write_text(
                    f"# Problem: {problem_id}\n\n## Statement\nOriginal {problem_id}.\n\n## Assumptions\nA\n",
                    encoding="utf-8",
                )
            pdf_json = root / "pdf.json"
            pdf_json.write_text(json.dumps({"pages": ["p1"]}), encoding="utf-8")
            a_markdown = root / "a.md"
            a_markdown.write_text("# A\n\n## 3.1. First\nanalogy\n", encoding="utf-8")
            calls = []

            def fake_auto(project_root: Path, plan_path: Path, *, resume: bool = False) -> dict:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                calls.append(plan["problem_id"])
                statement = (problems / f"{plan['problem_id'].removeprefix('paper_')}.md").read_text(encoding="utf-8")
                return write_completed_run(project_root, plan, statement)

            config = {
                "project_root": root / "project",
                "problem_dir": problems,
                "library_dir": root / "library",
                "generation_data_dir": root / "data",
                "pdf_text_json": pdf_json,
                "a_markdown": a_markdown,
                "b_page_ranges": {pid: [[1, 1]] for pid in ["V1_01", "V1_02", "V1_03"]},
                "a_sections": {pid: ["3.1"] for pid in ["V1_01", "V1_02", "V1_03"]},
                "dependencies": {},
                "negative_controls": {pid: {"label": "bad", "proof": "bad proof"} for pid in ["V1_01", "V1_02", "V1_03"]},
                "reused": {},
                "only_problems": ["V1_02"],
                "budgets": {"gpt_max": 4, "step5_max": 100, "max_seconds": 10800},
                "codex": {"model": "gpt-6.2-sol", "reasoning_effort": "max", "timeout_seconds": 600},
                "step5_max_tokens": 32768,
                "allow_conditional": True,
            }
            result = run_batch(
                config,
                quota_reader=lambda: {
                    "primary_remaining": 80,
                    "primary_reset": datetime(2026, 12, 17, 5, tzinfo=timezone.utc),
                    "secondary_remaining": 80,
                    "ordinary_usage_allowed": True,
                },
                auto_runner=fake_auto,
            )
            self.assertEqual(result["status"], "completed_selected")
            self.assertEqual(result["problems"], ["V1_01", "V1_02", "V1_03"])
            self.assertEqual(result["entries"], ["V1_02"])
            self.assertEqual(result["stopped_before"], "V1_03")
            self.assertEqual(calls, ["paper_V1_02"])

    def test_run_batch_stops_before_next_lemma_when_weekly_quota_is_low(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            for problem_id in ["V1_01", "V1_02"]:
                (problems / f"{problem_id}.md").write_text(
                    f"# Problem: {problem_id}\n\n## Statement\nOriginal {problem_id}.\n\n## Assumptions\nA\n",
                    encoding="utf-8",
                )
            pdf_json = root / "pdf.json"
            pdf_json.write_text(json.dumps({"pages": ["p1"]}), encoding="utf-8")
            a_markdown = root / "a.md"
            a_markdown.write_text("# A\n\n## 3.1. First\nanalogy\n", encoding="utf-8")
            calls = []

            def fake_auto(project_root: Path, plan_path: Path, *, resume: bool = False) -> dict:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                calls.append(plan["problem_id"])
                statement = (problems / f"{plan['problem_id'].removeprefix('paper_')}.md").read_text(encoding="utf-8")
                return write_completed_run(project_root, plan, statement)

            quotas = iter([
                {"primary_remaining": 80, "primary_reset": datetime(2026, 12, 17, 5, tzinfo=timezone.utc), "secondary_remaining": 80, "ordinary_usage_allowed": True},
                {"primary_remaining": 70, "primary_reset": datetime(2026, 12, 17, 5, tzinfo=timezone.utc), "secondary_remaining": 10, "ordinary_usage_allowed": True},
            ])
            config = {
                "project_root": root / "project",
                "problem_dir": problems,
                "library_dir": root / "library",
                "generation_data_dir": root / "data",
                "pdf_text_json": pdf_json,
                "a_markdown": a_markdown,
                "b_page_ranges": {"V1_01": [[1, 1]], "V1_02": [[1, 1]]},
                "a_sections": {"V1_01": ["3.1"], "V1_02": ["3.1"]},
                "dependencies": {},
                "negative_controls": {
                    "V1_01": {"label": "bad", "proof": "bad proof"},
                    "V1_02": {"label": "bad", "proof": "bad proof"},
                },
                "reused": {},
                "budgets": {"gpt_max": 4, "step5_max": 100, "max_seconds": 10800},
                "codex": {"model": "gpt-6.2-sol", "reasoning_effort": "max", "timeout_seconds": 600},
                "step5_max_tokens": 32768,
                "allow_conditional": True,
            }
            result = run_batch(config, quota_reader=lambda: next(quotas), auto_runner=fake_auto)
            self.assertEqual(result["status"], "stopped_weekly_quota")
            self.assertEqual(result["stopped_before"], "V1_02")
            self.assertEqual(calls, ["paper_V1_01"])


class BatchWslSyncTests(unittest.TestCase):
    def test_build_wsl_sync_command_replaces_stale_refs_and_copies_problem(self) -> None:
        command = build_wsl_sync_command(
            Path("C:/srv/rethlas/stage"),
            "paper_V1_01",
            "/srv/rethlas/agents/generation/data",
        )
        self.assertEqual(command[:5], ["wsl.exe", "-d", "Ubuntu", "--", "bash"])
        script = command[-1]
        self.assertIn("/srv/rethlas/stage/paper_V1_01.md", script)
        self.assertIn("rm -rf /srv/rethlas/agents/generation/data/paper_V1_01.refs", script)
        self.assertIn("cp -a", script)


    def test_run_batch_syncs_packaged_problem_before_auto(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            (problems / "V1_01.md").write_text("# Problem: V1_01\n\n## Statement\nx\n\n## Assumptions\nA\n", encoding="utf-8")
            pdf_json = root / "pdf.json"
            pdf_json.write_text(json.dumps({"pages": ["p1"]}), encoding="utf-8")
            a_markdown = root / "a.md"
            a_markdown.write_text("# A\n\n## 3.1. First\nanalogy\n", encoding="utf-8")
            events = []

            def fake_sync(command):
                events.append("sync")
                self.assertIn("paper_V1_01.md", command[-1])

            def fake_auto(project_root: Path, plan_path: Path, *, resume: bool = False) -> dict:
                events.append("auto")
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                statement = (problems / f"{plan['problem_id'].removeprefix('paper_')}.md").read_text(encoding="utf-8")
                return write_completed_run(project_root, plan, statement)

            config = {
                "project_root": root / "project",
                "problem_dir": problems,
                "library_dir": root / "library",
                "generation_data_dir": root / "stage",
                "wsl_generation_data_dir": "/srv/rethlas/agents/generation/data",
                "pdf_text_json": pdf_json,
                "a_markdown": a_markdown,
                "b_page_ranges": {"V1_01": [[1, 1]]},
                "a_sections": {"V1_01": ["3.1"]},
                "dependencies": {},
                "negative_controls": {"V1_01": {"label": "bad", "proof": "bad proof"}},
                "reused": {},
                "budgets": {"gpt_max": 4, "step5_max": 100, "max_seconds": 10800},
                "codex": {"model": "gpt-6.2-sol", "reasoning_effort": "max", "timeout_seconds": 600},
                "step5_max_tokens": 32768,
                "allow_conditional": True,
            }
            run_batch(
                config,
                quota_reader=lambda: {"primary_remaining": 80, "primary_reset": datetime(2026, 12, 17, 5, tzinfo=timezone.utc), "secondary_remaining": 80, "ordinary_usage_allowed": True},
                auto_runner=fake_auto,
                sync_runner=fake_sync,
            )
            self.assertEqual(events, ["sync", "auto"])


if __name__ == "__main__":
    unittest.main()

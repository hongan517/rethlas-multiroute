from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rethlas_step5.history import build_recovery_view, discover_selected_runs, replay_history


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class HistoryReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "runs" / "paper_P1" / "auto_R1"
        self.run_dir.mkdir(parents=True)
        write_json(
            self.root / "lemma_library" / "batch_report.json",
            {"entries": ["P1"], "problems": ["P1"]},
        )
        write_json(
            self.root / "lemma_library" / "P1.json",
            {
                "problem_id": "P1",
                "status": "failed",
                "original_statement": "P=>Q",
                "dependencies": ["P0"],
                "actual_assumptions": ["A0"],
                "conditional_assumptions": [],
                "proof_result": "old proof",
            },
        )
        write_json(
            self.run_dir / "state.json",
            {
                "problem_id": "paper_P1",
                "status": "completed",
                "stage": "revise",
                "last_error": "ValueError: auto draft must not contain unresolved gaps",
                "budgets": {"gpt_used": 2, "step5_used": 2, "gpt_max": 7, "step5_max": 100},
                "step5_calls": [
                    {"call_id": "call1", "reason": "auto_initial_draft", "status": "failed", "error": "format_error: auto draft must not contain unresolved gaps"},
                    {"call_id": "call2", "reason": "auto_revise_after_verification_1", "status": "completed", "error": None},
                ],
                "gpt_tasks": [
                    {"kind": "verify_actual", "status": "completed", "metadata": {"label": "actual_1"}},
                    {"kind": "final_review", "status": "completed", "metadata": {"proof_sha256": "a" * 64}},
                ],
                "checkpoints": {},
                "artifacts": {},
            },
        )
        write_json(
            self.run_dir / "report.json",
            {"run_id": "R1", "problem_id": "paper_P1", "status": "completed", "error": "draft contract"},
        )
        write_json(
            self.run_dir / "draft.json",
            {
                "proof": "proof text",
                "blueprint_markdown": "## statement\nP=>Q\n\n## proof\nproof text\n",
                "proof_status": "conditional",
                "conditional_assumptions": ["H1"],
                "unresolved_gaps": [],
                "dependencies": ["P0"],
            },
        )
        write_json(
            self.run_dir / "step5" / "call1.json",
            {
                "request": {"messages": [], "max_tokens": 10},
                "response": {
                    "ok": True,
                    "http_status": 200,
                    "finish_reason": "stop",
                    "content": json.dumps({"proof": "partial", "unresolved_gaps": ["G1"]}, ensure_ascii=False),
                },
            },
        )
        write_json(
            self.run_dir / "verification_reports" / "actual_1.json",
            {
                "http_status": 200,
                "proof_sha256": hashlib.sha256(b"proof text").hexdigest(),
                "statement_sha256": "b" * 64,
                "report": {
                    "verdict": "wrong",
                    "verification_report": {"critical_errors": [{"location": "L1", "issue": "bad estimate"}], "gaps": []},
                },
            },
        )
        write_json(
            self.run_dir / "verification_reports" / "nc_deliberate_error.json",
            {
                "http_status": 200,
                "proof_sha256": "c" * 64,
                "statement_sha256": "b" * 64,
                "report": {
                    "verdict": "wrong",
                    "verification_report": {"critical_errors": [{"location": "NC", "issue": "deliberate"}], "gaps": []},
                },
            },
        )
        write_json(self.run_dir / "final_review.json", {"approved": False, "issues": ["need evidence"]})

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_discover_selected_runs_uses_batch_boundary(self) -> None:
        runs = discover_selected_runs(self.root)
        self.assertEqual([(item["problem_id"], item["run_id"]) for item in runs], [("P1", "R1")])

    def test_recovery_view_separates_actual_negative_and_technical_facts(self) -> None:
        view = build_recovery_view(self.root, self.run_dir)
        self.assertEqual(view["artifact"]["kind"], "conditional_candidate")
        self.assertEqual(view["artifact"]["conditional_assumptions"], ["H1"])
        self.assertEqual(len(view["review"]["actual"]), 1)
        self.assertEqual(len(view["review"]["negative_controls"]), 1)
        self.assertEqual(view["review"]["actual"][0]["errors"][0]["issue"], "bad estimate")
        self.assertEqual(view["review"]["final"]["status"], "rejected")
        self.assertTrue(view["execution"]["technical_failures"])
        self.assertEqual(view["dependencies"]["packet_suggested"], ["P0"])
        self.assertEqual(view["dependencies"]["extra_assumptions"], ["H1"])
        self.assertIn("source_manifest", view)

    def test_replay_output_defaults_to_offline_runs_confinement(self) -> None:
        config = {"batch_id": "test-batch", "batch_report": "lemma_library/batch_report.json"}
        with tempfile.TemporaryDirectory() as outside_tmp:
            outside = Path(outside_tmp) / "outside"
            with self.assertRaises(ValueError):
                replay_history(self.root, config, outside)
            self.assertFalse(outside.exists())
            allowed = replay_history(self.root, config, outside, output_root=outside_tmp)
            self.assertEqual(allowed["status"], "completed")
            self.assertTrue((outside / "history_index.json").is_file())

    def test_replay_redacts_absolute_local_paths_from_exported_errors(self) -> None:
        state_path = self.run_dir / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["last_error"] = r"TimeoutExpired: 'C:\srv\rethlas-runtime\runs\paper_P1\auto_R1'"
        state["step5_calls"][0]["error"] = "worker failed at /srv/rethlas/Rethlas and /workspace/tester/private"
        write_json(state_path, state)
        report_path = self.run_dir / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["error"] = r"cannot read C:\srv\rethlas\secret.txt"
        write_json(report_path, report)
        config = {"batch_id": "test-batch", "batch_report": "lemma_library/batch_report.json"}
        output = self.root / "offline_runs" / "redacted-replay"
        replay_history(self.root, config, output, output_root=self.root)
        text = (output / "history_index.json").read_text(encoding="utf-8")
        for leaked in ("C:\\srv\\tester", "/srv/rethlas", "/workspace/tester"):
            self.assertNotIn(leaked, text)
        self.assertIn("<redacted-local-path>", text)

    def test_current_version_review_requires_matching_proof_and_statement(self) -> None:
        view = build_recovery_view(self.root, self.run_dir)
        self.assertFalse(view["review"]["current_version_reviewed"])
        self.assertEqual(view["review"]["final"]["current_version_status"], "unbound")
        proof_sha = view["artifact"]["proof_sha256"]
        statement_sha = view["artifact"]["statement_sha256"]
        blueprint_sha = view["artifact"]["blueprint_sha256"]
        report_path = self.run_dir / "verification_reports" / "actual_1.json"
        wrapped = json.loads(report_path.read_text(encoding="utf-8"))
        wrapped["statement_sha256"] = statement_sha
        write_json(report_path, wrapped)
        state_path = self.run_dir / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["gpt_tasks"][-1]["task_id"] = "task-final"
        state["gpt_tasks"][-1]["metadata"] = {"proof_sha256": proof_sha, "statement_sha256": statement_sha, "blueprint_sha256": blueprint_sha}
        state["gpt_tasks"][-1]["result"] = {"review": {"approved": True, "issues": []}}
        write_json(state_path, state)
        write_json(self.run_dir / "final_review.json", {"approved": True, "issues": []})
        current = build_recovery_view(self.root, self.run_dir)
        self.assertTrue(current["review"]["current_version_reviewed"])
        self.assertEqual(current["review"]["final"]["current_version_status"], "approved")
        wrapped["statement_sha256"] = "f" * 64
        write_json(report_path, wrapped)
        stale = build_recovery_view(self.root, self.run_dir)
        self.assertFalse(stale["review"]["current_version_reviewed"])
        self.assertEqual(stale["review"]["final"]["current_version_status"], "approved")

    def test_wrong_shaped_required_json_is_recorded_and_isolated(self) -> None:
        (self.run_dir / "state.json").write_text("[]", encoding="utf-8")
        view = build_recovery_view(self.root, self.run_dir)
        issues = [item for item in view["issues"] if item.get("source") == "runs/paper_P1/auto_R1/state.json"]
        self.assertTrue(issues)
        issue = issues[0]
        self.assertEqual(issue["type"], "wrong_shape")
        self.assertEqual(issue["expected"], "object")
        self.assertEqual(issue["actual"], "list")
        self.assertEqual(view["execution"]["gpt_task_count"], 0)
        self.assertNotEqual(view["review"]["final"]["current_version_status"], "approved")

    def test_malformed_final_review_cannot_be_current_approval(self) -> None:
        view = build_recovery_view(self.root, self.run_dir)
        state_path = self.run_dir / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["gpt_tasks"][-1]["metadata"] = {
            "proof_sha256": view["artifact"]["proof_sha256"],
            "statement_sha256": view["artifact"]["statement_sha256"],
        }
        write_json(state_path, state)
        write_json(self.run_dir / "final_review.json", {"approved": True})
        current = build_recovery_view(self.root, self.run_dir)
        self.assertNotEqual(current["review"]["final"]["current_version_status"], "approved")

    def test_final_review_current_binding_requires_hashes_and_matching_task_result(self) -> None:
        view = build_recovery_view(self.root, self.run_dir)
        proof_sha = view["artifact"]["proof_sha256"]
        statement_sha = view["artifact"]["statement_sha256"]
        blueprint_sha = view["artifact"]["blueprint_sha256"]
        review = {"approved": True, "issues": []}
        write_json(self.run_dir / "final_review.json", review)
        state_path = self.run_dir / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        task = state["gpt_tasks"][-1]
        task["metadata"] = {"proof_sha256": proof_sha, "statement_sha256": statement_sha, "blueprint_sha256": blueprint_sha}
        task["result"] = {"review": {"approved": False, "issues": ["different task result"]}}
        write_json(state_path, state)
        mismatched = build_recovery_view(self.root, self.run_dir)
        self.assertEqual(mismatched["review"]["final"]["status"], "approved")
        self.assertEqual(mismatched["review"]["final"]["current_version_status"], "unbound")
        task["result"] = {"review": review}
        task["metadata"].pop("statement_sha256")
        write_json(state_path, state)
        missing_hash = build_recovery_view(self.root, self.run_dir)
        self.assertEqual(missing_hash["review"]["final"]["status"], "approved")
        self.assertEqual(missing_hash["review"]["final"]["current_version_status"], "unbound")

    def test_final_review_uses_latest_completed_task_binding(self) -> None:
        view = build_recovery_view(self.root, self.run_dir)
        proof_sha = view["artifact"]["proof_sha256"]
        statement_sha = view["artifact"]["statement_sha256"]
        blueprint_sha = view["artifact"]["blueprint_sha256"]
        state_path = self.run_dir / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["gpt_tasks"] = [
            {"task_id": "old-final", "kind": "final_review", "status": "completed", "metadata": {"proof_sha256": "a" * 64, "statement_sha256": "b" * 64, "blueprint_sha256": "c" * 64}, "result": {"review": {"approved": True, "issues": []}}},
            {"task_id": "final-task", "kind": "final_review", "status": "completed", "metadata": {"proof_sha256": proof_sha, "statement_sha256": statement_sha, "blueprint_sha256": blueprint_sha}, "result": {"review": {"approved": True, "issues": []}}},
        ]
        write_json(state_path, state)
        write_json(self.run_dir / "final_review.json", {"approved": True, "issues": []})
        current = build_recovery_view(self.root, self.run_dir)
        self.assertEqual(current["review"]["final"]["proof_sha256"], proof_sha)
        self.assertEqual(current["review"]["final"]["statement_sha256"], statement_sha)
        self.assertEqual(current["review"]["final"]["current_version_status"], "approved")

    def test_final_review_checkpoint_must_match_task_and_payload(self) -> None:
        view = build_recovery_view(self.root, self.run_dir)
        proof_sha = view["artifact"]["proof_sha256"]
        statement_sha = view["artifact"]["statement_sha256"]
        blueprint_sha = view["artifact"]["blueprint_sha256"]
        review = {"approved": True, "issues": []}
        write_json(self.run_dir / "final_review.json", review)
        state_path = self.run_dir / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        task = state["gpt_tasks"][-1]
        task["task_id"] = "task-final"
        task["metadata"] = {"proof_sha256": proof_sha, "statement_sha256": statement_sha, "blueprint_sha256": blueprint_sha}
        task["result"] = {"review": review}
        payload_sha = hashlib.sha256(
            json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        checkpoint = {
            "task_id": task["task_id"],
            "payload_sha256": payload_sha,
            "proof_sha256": proof_sha,
            "statement_sha256": statement_sha,
            "blueprint_sha256": blueprint_sha,
            "review": review,
        }
        state["checkpoints"] = {"final_review": checkpoint}
        write_json(state_path, state)
        current = build_recovery_view(self.root, self.run_dir)
        self.assertEqual(current["review"]["final"]["current_version_status"], "approved")
        checkpoint["payload_sha256"] = "0" * 64
        write_json(state_path, state)
        tampered = build_recovery_view(self.root, self.run_dir)
        self.assertEqual(tampered["review"]["final"]["status"], "approved")
        self.assertEqual(tampered["review"]["final"]["current_version_status"], "unbound")
        checkpoint["payload_sha256"] = payload_sha
        checkpoint["task_id"] = "missing-task"
        write_json(state_path, state)
        mismatched = build_recovery_view(self.root, self.run_dir)
        self.assertEqual(mismatched["review"]["final"]["current_version_status"], "unbound")

    def test_non_empty_draft_without_proof_is_not_a_complete_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "paper_V1_04" / "auto_test"
            run_dir.mkdir(parents=True)
            library_dir = root / "lemma_library"
            library_dir.mkdir()
            (library_dir / "V1_04.json").write_text(json.dumps({"original_statement": "P"}), encoding="utf-8")
            (run_dir / "state.json").write_text(json.dumps({"step5_calls": [], "gpt_tasks": []}), encoding="utf-8")
            (run_dir / "report.json").write_text(json.dumps({"run_id": "test"}), encoding="utf-8")
            (run_dir / "draft.json").write_text(json.dumps({"proof_status": "unconditional"}), encoding="utf-8")
            view = build_recovery_view(root, run_dir)
            self.assertEqual(view["artifact"]["kind"], "none")
            (run_dir / "draft.json").write_text(
                json.dumps({"kind": "partial", "proof": "incomplete proof", "unresolved_gaps": []}),
                encoding="utf-8",
            )
            view = build_recovery_view(root, run_dir)
            self.assertEqual(view["artifact"]["kind"], "partial")

    def test_first_unresolved_step_rejects_actuals_missing_either_hash(self) -> None:
        (self.run_dir / "step5" / "call1.json").unlink()
        write_json(self.run_dir / "final_review.json", {"approved": True, "issues": []})
        report_path = self.run_dir / "verification_reports" / "actual_1.json"
        wrapped = json.loads(report_path.read_text(encoding="utf-8"))
        wrapped["proof_sha256"] = hashlib.sha256(b"proof text").hexdigest()
        wrapped.pop("statement_sha256", None)
        write_json(report_path, wrapped)
        view = build_recovery_view(self.root, self.run_dir)
        self.assertIsNone(view["artifact"]["first_unresolved_step"])
        wrapped["statement_sha256"] = "b" * 64
        write_json(report_path, wrapped)
        view = build_recovery_view(self.root, self.run_dir)
        self.assertIsNone(view["artifact"]["first_unresolved_step"])

    def test_recovery_list_labels_stale_review_evidence(self) -> None:
        config = {"batch_id": "test-batch", "batch_report": "lemma_library/batch_report.json"}
        output = self.root / "offline_runs" / "replay"
        replay_history(self.root, config, output)
        self.assertIn("stale", (output / "recovery_list.md").read_text(encoding="utf-8"))
        self.assertIn("stale", (output / "recovery_list.csv").read_text(encoding="utf-8"))

    def test_replay_binds_history_index_in_source_manifest_without_absolute_paths(self) -> None:
        config = {"batch_id": "test-batch", "batch_report": "lemma_library/batch_report.json"}
        output = self.root / "offline_runs" / "replay"
        replay_history(self.root, config, output)
        raw = (output / "history_index.json").read_bytes()
        manifest = json.loads((output / "source_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            manifest["__history_index__"],
            {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)},
        )
        self.assertFalse(any(Path(key).is_absolute() for key in manifest))

    def test_double_replay_is_deterministic_and_read_only(self) -> None:
        config = {"batch_id": "test-batch", "batch_report": "lemma_library/batch_report.json"}
        before = {
            path.relative_to(self.root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.root.rglob("*")
            if path.is_file()
        }
        out1 = self.root / "offline_runs" / "first"
        out2 = self.root / "offline_runs" / "second"
        first = replay_history(self.root, config, out1)
        second = replay_history(self.root, config, out2)
        self.assertEqual(first["statistics"], second["statistics"])
        self.assertEqual((out1 / "history_index.json").read_bytes(), (out2 / "history_index.json").read_bytes())
        after = {
            path.relative_to(self.root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.root.rglob("*")
            if path.is_file() and "offline_runs" not in path.parts
        }
        self.assertEqual(before, after)
        self.assertEqual(list(self.root.rglob("blueprint_verified.md")), [])


if __name__ == "__main__":
    unittest.main()

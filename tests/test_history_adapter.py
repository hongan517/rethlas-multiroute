from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rethlas_step5.history_adapter import HistoryReplayAdapter, HistoryReplayError, replay_history_index


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def history_index_payload() -> dict:
    return {
        "schema_version": 1,
        "batch_id": "batch-1",
        "selected_runs": [
            {"problem_id": "V1_01", "run_id": "R1", "run_dir": "runs/paper_V1_01/auto_R1"}
        ],
        "problems": [
            {
                "stable_id": "V1_01@R1",
                "problem_id": "V1_01",
                "run_id": "R1",
                "run_dir": "runs/paper_V1_01/auto_R1",
                "reused": False,
                "execution": {
                    "technical_failures": [],
                    "budgets": {},
                    "gpt_task_count": 0,
                    "step5_call_count": 0,
                    "gpt_task_kinds": {},
                },
                "artifact": {
                    "kind": "partial",
                    "statement_sha256": "a" * 64,
                    "conditional_assumptions": [],
                    "raw_candidates": [],
                    "unresolved_gaps": ["G1"],
                },
                "review": {"actual": [], "final": {"status": "not_executed"}},
                "dependencies": {
                    "packet_suggested": [],
                    "body_references": [],
                    "draft_declared": [],
                    "original_assumptions": [],
                    "extra_assumptions": [],
                },
                "next_action": {
                    "category": "offline_review",
                    "detail": "review saved gap",
                    "offline_continue": "true",
                },
                "source_manifest": {},
                "issues": [],
            }
        ],
        "statistics": {"total_problems": 1},
        "reference_checks": {},
        "missing_sources": [],
    }


class HistoryReplayAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.index_path = self.root / "offline_runs" / "replay" / "history_index.json"
        write_json(self.index_path, history_index_payload())

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_source_manifest(self, source: Path) -> bytes:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('{"status":"completed"}\n', encoding="utf-8")
        source_raw = source.read_bytes()
        index_raw = self.index_path.read_bytes()
        write_json(
            self.index_path.with_name("source_manifest.json"),
            {
                "__history_index__": {
                    "sha256": hashlib.sha256(index_raw).hexdigest(),
                    "bytes": len(index_raw),
                },
                source.relative_to(self.root).as_posix(): {
                    "sha256": hashlib.sha256(source_raw).hexdigest(),
                    "bytes": len(source_raw),
                },
            },
        )
        return source_raw

    def test_replay_returns_offline_snapshot_without_external_calls(self) -> None:
        with (
            patch("socket.socket", side_effect=AssertionError("network access is forbidden")) as socket_factory,
            patch("subprocess.Popen", side_effect=AssertionError("process start is forbidden")) as popen,
            patch("urllib.request.urlopen", side_effect=AssertionError("HTTP access is forbidden")) as urlopen,
            patch("rethlas_step5.protocol.WorkerClient", side_effect=AssertionError("worker access is forbidden")) as worker,
            patch("rethlas_step5.runner.Step5Runner", side_effect=AssertionError("model access is forbidden")) as runner,
            patch("rethlas_step5.codex_client.CodexClient", side_effect=AssertionError("model access is forbidden")) as codex,
        ):
            adapter = HistoryReplayAdapter(self.index_path)
            result = adapter.replay()
            convenience_result = replay_history_index(self.index_path)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["mode"], "replay")
        self.assertTrue(result["offline"])
        self.assertEqual(result["external_requests"], 0)
        self.assertEqual(result["worker_requests"], 0)
        self.assertEqual(result["batch_id"], "batch-1")
        self.assertEqual(result["problems"][0]["artifact"]["unresolved_gaps"], ["G1"])
        self.assertEqual(convenience_result, result)
        self.assertEqual(
            result["source_index"]["sha256"],
            hashlib.sha256(self.index_path.read_bytes()).hexdigest(),
        )
        for mocked in (socket_factory, popen, urlopen, worker, runner, codex):
            mocked.assert_not_called()

    def test_rejects_unsupported_schema_version(self) -> None:
        payload = history_index_payload()
        payload["schema_version"] = 2
        write_json(self.index_path, payload)

        with self.assertRaisesRegex(HistoryReplayError, "schema_version"):
            HistoryReplayAdapter(self.index_path)

    def test_rejects_hardlinked_history_index(self) -> None:
        linked = self.root / "linked_history_index.json"
        os.link(self.index_path, linked)

        with self.assertRaisesRegex(HistoryReplayError, "cannot read history index"):
            HistoryReplayAdapter(linked)

    def test_rejects_run_dir_that_escapes_project(self) -> None:
        payload = history_index_payload()
        unsafe = "runs/paper_V1_01/auto_R1/../../escape"
        payload["selected_runs"][0]["run_dir"] = unsafe
        payload["problems"][0]["run_dir"] = unsafe
        write_json(self.index_path, payload)

        with self.assertRaisesRegex(HistoryReplayError, "run_dir"):
            HistoryReplayAdapter(self.index_path)

    def test_rejects_selected_run_that_does_not_match_problem_view(self) -> None:
        payload = history_index_payload()
        payload["selected_runs"][0]["run_id"] = "R2"
        write_json(self.index_path, payload)

        with self.assertRaisesRegex(HistoryReplayError, "does not match"):
            HistoryReplayAdapter(self.index_path)

    def test_rejects_statistics_count_mismatch(self) -> None:
        payload = history_index_payload()
        payload["statistics"]["total_problems"] = 2
        write_json(self.index_path, payload)

        with self.assertRaisesRegex(HistoryReplayError, "total_problems"):
            HistoryReplayAdapter(self.index_path)

    def test_rejects_problem_view_without_source_metadata(self) -> None:
        payload = history_index_payload()
        payload["problems"][0]["source_manifest"] = []
        write_json(self.index_path, payload)

        with self.assertRaisesRegex(HistoryReplayError, "source_manifest"):
            HistoryReplayAdapter(self.index_path)

    def test_rejects_problem_view_with_incomplete_artifact(self) -> None:
        payload = history_index_payload()
        payload["problems"][0]["artifact"] = {}
        write_json(self.index_path, payload)

        with self.assertRaisesRegex(HistoryReplayError, "artifact"):
            HistoryReplayAdapter(self.index_path)

    def test_rejects_problem_view_with_incomplete_review(self) -> None:
        payload = history_index_payload()
        payload["problems"][0]["review"] = {"actual": [], "final": {}}
        write_json(self.index_path, payload)

        with self.assertRaisesRegex(HistoryReplayError, "review"):
            HistoryReplayAdapter(self.index_path)

    def test_rejects_problem_view_with_incomplete_next_action(self) -> None:
        payload = history_index_payload()
        payload["problems"][0]["next_action"] = {}
        write_json(self.index_path, payload)

        with self.assertRaisesRegex(HistoryReplayError, "next_action"):
            HistoryReplayAdapter(self.index_path)

    def test_get_problem_returns_an_isolated_copy(self) -> None:
        adapter = HistoryReplayAdapter(self.index_path)
        first = adapter.get_problem("V1_01")
        first["artifact"]["unresolved_gaps"].append("tampered")

        second = adapter.get_problem("V1_01")
        self.assertEqual(second["artifact"]["unresolved_gaps"], ["G1"])
        with self.assertRaises(KeyError):
            adapter.get_problem("V9_99")

    def test_verify_sources_accepts_matching_manifest_without_writing(self) -> None:
        source = self.root / "runs" / "paper_V1_01" / "auto_R1" / "state.json"
        source_raw = self._write_source_manifest(source)
        index_raw = self.index_path.read_bytes()

        result = HistoryReplayAdapter(self.index_path).verify_sources(self.root)

        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["source_count"], 1)
        self.assertEqual(result["history_index_sha256"], hashlib.sha256(index_raw).hexdigest())
        self.assertEqual(source.read_bytes(), source_raw)

    def test_all_public_views_strip_private_fields_and_raw_candidates(self) -> None:
        payload = history_index_payload()
        payload["private_proof"] = "SECRET-TOP"
        payload["selected_runs"][0]["private_proof"] = "SECRET-SELECTED"
        payload["statistics"]["private_proof"] = "SECRET-STATS"
        payload["reference_checks"] = {"total_problems": {
            "expected": 1, "actual": 1, "matches": True, "private_proof": "SECRET-REFERENCE"}}
        problem = payload["problems"][0]
        problem["private_proof"] = "SECRET-PROBLEM"
        problem["artifact"].update({
            "raw_candidates": [{"proof": "SECRET-RAW", "nested": {"proof": "SECRET-NESTED"}}],
            "private_proof": "SECRET-ARTIFACT",
        })
        problem["review"]["actual"] = [{
            "label": "actual_1", "verdict": "correct", "proof": "SECRET-ACTUAL",
            "private_proof": "SECRET-REVIEW",
        }]
        problem["review"]["final"]["private_proof"] = "SECRET-FINAL"
        problem["execution"]["private_proof"] = "SECRET-EXECUTION"
        problem["dependencies"]["private_proof"] = "SECRET-DEPENDENCY"
        problem["next_action"]["private_proof"] = "SECRET-ACTION"
        problem["source_manifest"] = {"runs/paper_V1_01/auto_R1/state.json": {
            "sha256": "a" * 64, "bytes": 1, "private_proof": "SECRET-SOURCE"}}
        problem["issues"] = [{"type": "test", "source": "state.json", "error": "ok",
                              "private_proof": "SECRET-ISSUE"}]
        write_json(self.index_path, payload)
        adapter = HistoryReplayAdapter(self.index_path)

        views = [adapter.replay(), adapter.get_problem("V1_01"), *list(adapter.iter_problems())]
        for view in views:
            serialized = json.dumps(view, sort_keys=True)
            self.assertNotIn("SECRET-", serialized)
            self.assertNotIn("private_proof", serialized)
            self.assertNotIn("raw_candidates", serialized)
        self.assertEqual(views[0]["problems"][0]["artifact"]["unresolved_gaps"], ["G1"])
        self.assertEqual(views[1]["review"]["actual"][0]["verdict"], "correct")
        self.assertEqual(views[1]["source_manifest"]["runs/paper_V1_01/auto_R1/state.json"]["bytes"], 1)

    def test_all_public_views_type_check_reference_numeric_fields(self) -> None:
        payload = history_index_payload()
        payload["reference_checks"] = {
            "total_problems": {"expected": "SECRET-EXPECTED", "actual": "SECRET-ACTUAL", "matches": False},
            "old_system_success": {"expected": True, "actual": False, "matches": False},
            "old_system_failed": {"expected": 1.5, "actual": -1, "matches": False},
            "actual_proof_judgments": {"expected": None, "actual": {}, "matches": False},
            "stages": {"expected": {"SECRET-KEY": "SECRET-COUNT"},
                       "actual": {"verify_actual": "SECRET-COUNT"}, "matches": False},
            "step5_requests": {"expected": 2, "actual": 2, "matches": True},
            "artifact_kinds": {"expected": {"partial": 1}, "actual": {"partial": 1}, "matches": True},
        }
        write_json(self.index_path, payload)
        adapter = HistoryReplayAdapter(self.index_path)

        views = [adapter.replay(), adapter.get_problem("V1_01"), *list(adapter.iter_problems())]
        for view in views:
            self.assertNotIn("SECRET-", json.dumps(view, sort_keys=True))
        checks = views[0]["reference_checks"]
        self.assertEqual(checks["total_problems"], {"matches": False})
        for name in ("old_system_success", "old_system_failed", "actual_proof_judgments"):
            self.assertEqual(checks[name], {"matches": False})
        self.assertEqual(checks["stages"], {"expected": {}, "actual": {}, "matches": False})
        self.assertEqual(checks["step5_requests"], {"expected": 2, "actual": 2, "matches": True})
        self.assertEqual(checks["artifact_kinds"]["actual"], {"partial": 1})

    def test_all_public_views_type_check_nested_numbers_and_enums(self) -> None:
        payload = history_index_payload()
        payload["statistics"].update({
            "step5_requests": "SECRET-COUNT",
            "stages": {"SECRET-STAGE": 1, "verify_actual": "SECRET-COUNT"},
        })
        problem = payload["problems"][0]
        problem["execution"].update({
            "status": "SECRET-STATUS", "stage": "SECRET-STAGE", "safe_resume_stage": "SECRET-STAGE",
            "gpt_task_count": 0, "step5_call_count": 0,
            "gpt_task_kinds": {"verify_actual": "SECRET-COUNT"},
            "budgets": {"gpt_max": "SECRET-NUMBER", "gpt_used": 1.5},
            "technical_failures": [{"type": "SECRET-TYPE", "stage": "SECRET-STAGE", "message": "kept"}],
        })
        problem["artifact"].update({"kind": "SECRET-KIND", "proof_status": "SECRET-STATUS"})
        problem["review"]["actual"] = [{
            "stage": "SECRET-STAGE", "verdict": "SECRET-VERDICT", "attempt": "SECRET-COUNT",
            "http_status": "SECRET-COUNT", "label": "actual_1", "source": "state.json",
        }]
        problem["review"]["final"].update({
            "status": "SECRET-STATUS", "current_version_status": "SECRET-STATUS", "source": "final_review.json",
        })
        problem["review"]["math_findings"] = [{"type": "SECRET-TYPE", "issue": "kept"}]
        problem["next_action"].update({"category": "SECRET-CATEGORY", "detail": "kept"})
        problem["issues"] = [{"type": "SECRET-TYPE", "error": "kept"}]
        write_json(self.index_path, payload)
        adapter = HistoryReplayAdapter(self.index_path)

        views = [adapter.replay(), adapter.get_problem("V1_01"), *list(adapter.iter_problems())]
        for view in views:
            self.assertNotIn("SECRET-", json.dumps(view, sort_keys=True))
        public = views[1]
        self.assertEqual(public["execution"]["budgets"], {"gpt_used": 1.5})
        self.assertEqual(public["execution"]["technical_failures"], [{"message": "kept"}])
        self.assertEqual(public["review"]["actual"], [
            {"label": "actual_1", "source": "state.json", "errors": [], "gaps": []},
        ])
        self.assertEqual(public["next_action"], {"detail": "kept", "offline_continue": "true"})
        self.assertEqual(public["issues"], [{"error": "kept"}])

    def test_public_budget_numbers_preserve_large_integers_and_reject_non_numbers(self) -> None:
        payload = history_index_payload()
        payload["problems"][0]["execution"]["budgets"] = {
            "gpt_max": 10 ** 400, "gpt_used": 1.5, "enabled": True, "bad": "SECRET-BUDGET",
        }
        write_json(self.index_path, payload)

        public = HistoryReplayAdapter(self.index_path).get_problem("V1_01")

        self.assertEqual(public["execution"]["budgets"], {"gpt_max": 10 ** 400, "gpt_used": 1.5})

    def test_verify_sources_rejects_tampered_source(self) -> None:
        source = self.root / "runs" / "paper_V1_01" / "auto_R1" / "state.json"
        self._write_source_manifest(source)
        source.write_text('{"status":"tampered"}\n', encoding="utf-8")

        with self.assertRaisesRegex(HistoryReplayError, "hash or size mismatch"):
            HistoryReplayAdapter(self.index_path).verify_sources(self.root)

    def test_verify_sources_cross_checks_each_problem_manifest(self) -> None:
        source = self.root / "runs" / "paper_V1_01" / "auto_R1" / "state.json"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('{"status":"completed"}\n', encoding="utf-8")
        source_raw = source.read_bytes()
        relative = source.relative_to(self.root).as_posix()
        descriptor = {"sha256": hashlib.sha256(source_raw).hexdigest(), "bytes": len(source_raw)}
        payload = history_index_payload()
        payload["problems"][0]["source_manifest"] = {relative: dict(descriptor)}
        write_json(self.index_path, payload)
        index_raw = self.index_path.read_bytes()
        write_json(self.index_path.with_name("source_manifest.json"), {
            "__history_index__": {"sha256": hashlib.sha256(index_raw).hexdigest(), "bytes": len(index_raw)},
            relative: descriptor,
        })

        result = HistoryReplayAdapter(self.index_path).verify_sources(self.root)
        self.assertEqual(result["problem_source_count"], 1)

        payload["problems"][0]["source_manifest"][relative]["sha256"] = "0" * 64
        write_json(self.index_path, payload)
        index_raw = self.index_path.read_bytes()
        write_json(self.index_path.with_name("source_manifest.json"), {
            "__history_index__": {"sha256": hashlib.sha256(index_raw).hexdigest(), "bytes": len(index_raw)},
            relative: descriptor,
        })
        with self.assertRaisesRegex(HistoryReplayError, "problem source_manifest mismatch"):
            HistoryReplayAdapter(self.index_path).verify_sources(self.root)

    def test_iter_problems_preserves_order_and_isolates_views(self) -> None:
        payload = history_index_payload()
        second = copy.deepcopy(payload["problems"][0])
        second.update(
            {
                "stable_id": "V1_02@R2",
                "problem_id": "V1_02",
                "run_id": "R2",
                "run_dir": "runs/paper_V1_02/auto_R2",
            }
        )
        payload["problems"].append(second)
        payload["selected_runs"].append(
            {"problem_id": "V1_02", "run_id": "R2", "run_dir": "runs/paper_V1_02/auto_R2"}
        )
        payload["statistics"]["total_problems"] = 2
        write_json(self.index_path, payload)
        adapter = HistoryReplayAdapter(self.index_path)

        views = list(adapter.iter_problems())
        self.assertEqual([view["problem_id"] for view in views], ["V1_01", "V1_02"])
        views[0]["artifact"]["unresolved_gaps"].append("tampered")
        self.assertEqual(adapter.get_problem("V1_01")["artifact"]["unresolved_gaps"], ["G1"])


if __name__ == "__main__":
    unittest.main()

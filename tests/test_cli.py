from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rethlas_step5.ledger import Ledger
from rethlas_step5.orchestrator import build_parser, main


class CliTests(unittest.TestCase):
    def test_reconcile_verification_attaches_report_and_completes_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            ledger = Ledger(state_path, problem_id="p", mode="auto", step5_max=5, gpt_max=4)
            task = ledger.reserve_gpt(
                "verify_negative_control",
                {
                    "label": "negative_control_missing_compactness",
                    "proof_sha256": "a" * 64,
                    "statement_sha256": "b" * 64,
                },
            )
            ledger.fail_gpt(task["task_id"], "simulated timeout")
            report_path = Path(tmp) / "recovered.json"
            report_path.write_text(
                json.dumps({
                    "http_status": 200,
                    "proof_sha256": "a" * 64,
                    "statement_sha256": "b" * 64,
                    "report": {"verdict": "incorrect"},
                }),
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                result = main([
                    "reconcile-verification",
                    "--state", str(state_path),
                    "--task-id", task["task_id"],
                    "--report", str(report_path),
                ])
            self.assertEqual(result, 0)
            self.assertTrue((Path(tmp) / "verification_reports" / "negative_control_missing_compactness.json").is_file())
            wrapped = json.loads((Path(tmp) / "verification_reports" / "negative_control_missing_compactness.json").read_text(encoding="utf-8"))
            self.assertEqual(wrapped["http_status"], 200)
            self.assertEqual(wrapped["report"]["verdict"], "incorrect")
            reloaded = Ledger.load(state_path)
            self.assertEqual(reloaded.state["gpt_tasks"][0]["status"], "completed")

    def test_parser_accepts_rollback_verified_command(self) -> None:
        args = build_parser().parse_args(["rollback-verified", "--problem-id", "p"])
        self.assertEqual(args.command, "rollback-verified")

    def test_parser_accepts_pause_command(self) -> None:
        args = build_parser().parse_args(["pause", "--state", "runs/state.json"])
        self.assertEqual(args.command, "pause")
        self.assertEqual(args.state, "runs/state.json")

    def test_parser_accepts_auto_command_and_resume(self) -> None:
        args = build_parser().parse_args(
            ["auto", "--plan", "test_plans/auto_boundedness.json", "--resume"]
        )
        self.assertEqual(args.command, "auto")
        self.assertTrue(args.resume)

    def test_parser_accepts_auto_mode(self) -> None:
        args = build_parser().parse_args(
            ["auto", "--plan", "test_plans/auto_boundedness.json", "--mode", "replay"]
        )
        self.assertEqual(args.mode, "replay")

    def test_parser_accepts_batch_command(self) -> None:
        args = build_parser().parse_args(["batch", "--config", "batch_problems.json"])
        self.assertEqual(args.command, "batch")
        self.assertEqual(args.config, "batch_problems.json")
        self.assertIsNone(args.mode)

    def test_parser_accepts_batch_mode(self) -> None:
        args = build_parser().parse_args(
            ["batch", "--config", "batch_problems.json", "--mode", "replay"]
        )
        self.assertEqual(args.mode, "replay")

    def test_batch_cli_passes_explicit_mode_to_batch_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "batch.json"
            config_path.write_text(json.dumps({"mode": "strict"}), encoding="utf-8")
            report = {"status": "blocked", "entries": [], "quota_events": []}
            with patch("rethlas_step5.batch.run_batch", return_value=report) as runner:
                with redirect_stdout(io.StringIO()):
                    result = main(["batch", "--config", str(config_path), "--mode", "replay"])
            self.assertEqual(result, 2)
            runner.assert_called_once_with({"mode": "strict"}, mode="replay")

    def test_parser_accepts_zero_gpt_acceptance_command(self) -> None:
        args = build_parser().parse_args(
            [
                "acceptance-zero-gpt",
                "--plan",
                "test_plans/zero_gpt_boundedness.json",
            ]
        )
        self.assertEqual(args.command, "acceptance-zero-gpt")
        self.assertEqual(args.plan, "test_plans/zero_gpt_boundedness.json")

    def test_parser_accepts_prepare_offline_command(self) -> None:
        args = build_parser().parse_args(
            [
                "prepare-offline",
                "--history-index",
                "offline_runs/replay_20261217_A/history_index.json",
                "--output",
                "offline_runs/offline_previews_20261217",
            ]
        )
        self.assertEqual(args.command, "prepare-offline")
        self.assertEqual(args.history_index, "offline_runs/replay_20261217_A/history_index.json")
        self.assertEqual(args.output, "offline_runs/offline_previews_20261217")

    def test_parser_accepts_history_replay_command(self) -> None:
        args = build_parser().parse_args(
            [
                "replay-history",
                "--config",
                "offline_configs/replay_20261217.json",
                "--output",
                "offline_runs/replay",
            ]
        )
        self.assertEqual(args.command, "replay-history")
        self.assertEqual(args.config, "offline_configs/replay_20261217.json")
        self.assertEqual(args.output, "offline_runs/replay")


if __name__ == "__main__":
    unittest.main()

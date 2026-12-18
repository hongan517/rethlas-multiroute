from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from unittest.mock import patch

from rethlas_step5.codex_client import CodexClient, validate_route_decision


class CodexRouteTests(unittest.TestCase):
    def test_command_uses_windows_wrapper_and_explicit_wsl_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "output.md").write_text("{}", encoding="utf-8")
            completed = CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            with patch("rethlas_step5.codex_client.subprocess.run", return_value=completed) as mocked:
                CodexClient().run("prompt", run_dir)
            command = mocked.call_args.args[0]
            self.assertIn("/opt/bin/codex-wrapper", command)
            self.assertIn("-C", command)
            self.assertTrue(command[command.index("-C") + 1].startswith("/mnt/"))

    def test_timeout_preserves_partial_logs(self) -> None:
        timeout = TimeoutExpired(
            cmd="codex",
            timeout=31,
            output="partial stdout",
            stderr="partial stderr",
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            with patch("rethlas_step5.codex_client.subprocess.run", side_effect=timeout):
                with self.assertRaises(TimeoutExpired):
                    CodexClient(timeout_seconds=1).run("prompt", run_dir)
            self.assertTrue((run_dir / "stdout.log").is_file())
            self.assertTrue((run_dir / "stderr.log").is_file())
            metadata = json.loads((run_dir / "command.json").read_text(encoding="utf-8"))
            self.assertTrue(metadata["timed_out"])
            self.assertEqual((run_dir / "stdout.log").read_text(encoding="utf-8"), "partial stdout")
            self.assertEqual((run_dir / "stderr.log").read_text(encoding="utf-8"), "partial stderr")

    def test_route_decision_requires_actionable_fields(self) -> None:
        payload = {
            "recommended_branch": "B",
            "weakest_step": "compact image argument",
            "failure_criteria": ["counterexample"],
            "key_lemmas": ["continuous image of compact set is compact"],
            "stop_conditions": ["budget exhausted"],
            "obstacles": [],
        }
        self.assertEqual(validate_route_decision(payload)["recommended_branch"], "B")
        invalid = dict(payload)
        del invalid["failure_criteria"]
        with self.assertRaises(ValueError):
            validate_route_decision(invalid)


if __name__ == "__main__":
    unittest.main()

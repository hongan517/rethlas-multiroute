from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rethlas_step5.modes import ExternalActionBlocked, ModeGuard
from rethlas_step5.verification_service import VerificationService


class VerificationServiceCommandTests(unittest.TestCase):
    def test_command_uses_configured_codex_model_and_effort(self) -> None:
        service = VerificationService(
            Path("runs/example"),
            model="gpt-6.2-sol",
            reasoning_effort="max",
            timeout_seconds=600,
        )
        command = "\n".join(service.build_command())
        self.assertIn("CODEX_MODEL=gpt-6.2-sol", command)
        self.assertIn("CODEX_REASONING_EFFORT=max", command)
        self.assertIn("CODEX_TIMEOUT_SECONDS=600", command)

    def test_stop_fails_closed_in_replay_and_explore_without_touching_pid(self) -> None:
        for mode in ("replay", "explore"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp)
                pid_path = run_dir / "verification_service.pid"
                pid_path.write_text("4321\n", encoding="utf-8")
                service = VerificationService(run_dir, guard=ModeGuard(mode, step5_enabled=True))
                service.process = Mock()
                with patch("rethlas_step5.verification_service.subprocess.run") as run:
                    with self.assertRaises(ExternalActionBlocked):
                        service.stop()
                run.assert_not_called()
                service.process.wait.assert_not_called()
                service.process.terminate.assert_not_called()
                self.assertEqual(pid_path.read_text(encoding="utf-8"), "4321\n")

    def test_strict_stop_cleans_up_process_and_historical_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            pid_path = run_dir / "verification_service.pid"
            pid_path.write_text("4321\n", encoding="utf-8")
            service = VerificationService(run_dir, guard=ModeGuard("strict"))
            process = Mock()
            process.poll.return_value = None
            service.process = process
            with patch("rethlas_step5.verification_service.subprocess.run") as run:
                service.stop()
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], ["wsl.exe", "-d", "Ubuntu", "--", "kill", "4321"])
            process.wait.assert_called_once_with(timeout=10)
            self.assertFalse(pid_path.exists())
            self.assertIsNone(service.process)

    def test_command_defaults_to_900_second_timeout(self) -> None:
        service = VerificationService(Path("runs/example"))
        command = "\n".join(service.build_command())
        self.assertIn("CODEX_TIMEOUT_SECONDS=900", command)


if __name__ == "__main__":
    unittest.main()

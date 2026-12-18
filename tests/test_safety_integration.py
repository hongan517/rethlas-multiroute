from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from rethlas_step5.auto import reserve_gpt_with_memory_check
from rethlas_step5.modes import ExternalActionBlocked, ModeGuard


class GuardedBudgetTests(unittest.TestCase):
    def test_replay_blocks_gpt_reservation_before_memory_check_and_budget(self) -> None:
        cases = (
            ("route_decision", "route_missing"),
            ("final_review", "resume_review"),
            ("verify_actual_retry", "timeout_retry"),
        )
        for kind, channel in cases:
            with self.subTest(kind=kind, channel=channel):
                ledger = Mock()
                ledger.state = {"budgets": {"gpt_used": 2, "gpt_max": 7}}
                guard = ModeGuard("replay")
                with patch("rethlas_step5.auto.wait_for_available_memory") as memory_check:
                    with self.assertRaises(ExternalActionBlocked):
                        reserve_gpt_with_memory_check(
                            ledger,
                            kind,
                            {"label": "safety-probe"},
                            guard=guard,
                            channel=channel,
                        )
                memory_check.assert_not_called()
                ledger.reserve_gpt.assert_not_called()
                self.assertEqual(ledger.state["budgets"]["gpt_used"], 2)


class GuardedStep5Tests(unittest.TestCase):
    def test_replay_blocks_step5_before_budget_and_transport(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from rethlas_step5.ledger import Ledger
        from rethlas_step5.runner import Step5Runner

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = Ledger(root / "state.json", problem_id="p", mode="replay", step5_max=3, gpt_max=0)
            client = Mock()
            guard = ModeGuard("replay")
            runner = Step5Runner(client, ledger, root / "run", guard=guard)
            with self.assertRaises(ExternalActionBlocked):
                runner.ask("subtask_draft", "hello", max_attempts=2)
            client.request.assert_not_called()
            self.assertEqual(ledger.state["budgets"]["step5_used"], 0)
            self.assertEqual(ledger.state["step5_calls"], [])


class GuardedTransportTests(unittest.TestCase):
    def test_replay_blocks_worker_process_before_popen(self) -> None:
        from rethlas_step5.protocol import WorkerClient

        with patch("rethlas_step5.protocol.subprocess.Popen") as popen:
            with self.assertRaises(ExternalActionBlocked):
                WorkerClient(guard=ModeGuard("replay"))
        popen.assert_not_called()

    def test_replay_blocks_worker_verify_and_publish_before_request(self) -> None:
        from rethlas_step5.protocol import WorkerClient

        worker = object.__new__(WorkerClient)
        worker._closed = False
        worker.guard = ModeGuard("replay")
        worker.request = Mock()
        with self.assertRaises(ExternalActionBlocked):
            worker.verify_proof("statement", "proof")
        with self.assertRaises(ExternalActionBlocked):
            worker.publish_verified("p", {}, "0" * 64, "report")
        worker.request.assert_not_called()

    def test_replay_blocks_step5_transport_before_subprocess(self) -> None:
        from pathlib import Path

        from rethlas_step5.protocol import Step5Client

        client = Step5Client(Path("step5_request.ps1"), guard=ModeGuard("replay"))
        with patch("rethlas_step5.protocol.subprocess.run") as run:
            with self.assertRaises(ExternalActionBlocked):
                client.request([{"role": "user", "content": "hello"}])
        run.assert_not_called()


class GuardedProcessTests(unittest.TestCase):
    def test_replay_blocks_codex_before_writes_and_subprocess(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from rethlas_step5.codex_client import CodexClient

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "codex"
            client = CodexClient(guard=ModeGuard("replay"))
            with patch("rethlas_step5.codex_client.subprocess.run") as run:
                with self.assertRaises(ExternalActionBlocked):
                    client.run("hello", run_dir)
            run.assert_not_called()
            self.assertFalse(run_dir.exists())

    def test_replay_blocks_verification_service_before_start(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from rethlas_step5.verification_service import VerificationService

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "service"
            service = VerificationService(run_dir, guard=ModeGuard("replay"))
            with patch.object(service, "healthy", return_value=False) as healthy:
                with patch("rethlas_step5.verification_service.subprocess.Popen") as popen:
                    with self.assertRaises(ExternalActionBlocked):
                        service.start()
            healthy.assert_not_called()
            popen.assert_not_called()
            self.assertFalse(run_dir.exists())


if __name__ == "__main__":
    unittest.main()

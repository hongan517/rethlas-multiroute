from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from rethlas_step5.modes import ExternalActionBlocked, ModeGuard


class ModeGuardTests(unittest.TestCase):
    def test_replay_denies_every_external_capability(self) -> None:
        guard = ModeGuard("replay")
        for action in (
            "step5_request",
            "gpt_task",
            "codex_process",
            "verification_request",
            "verification_service",
            "publish",
            "worker_process",
        ):
            with self.subTest(action=action):
                with self.assertRaises(ExternalActionBlocked):
                    guard.authorize(action)
        self.assertEqual(guard.allowed_count, 0)
        self.assertEqual(guard.blocked_count, 7)

    def test_explore_allows_only_step5_and_local_worker(self) -> None:
        guard = ModeGuard("explore", step5_enabled=True)
        guard.authorize("step5_request")
        guard.authorize("worker_process")
        for action in ("gpt_task", "codex_process", "verification_request", "publish"):
            with self.subTest(action=action):
                with self.assertRaises(ExternalActionBlocked):
                    guard.authorize(action)
        self.assertEqual(guard.allowed_count, 2)
        self.assertEqual(guard.blocked_count, 4)

    def test_unknown_action_or_channel_is_denied_in_every_mode(self) -> None:
        for mode in ("strict", "explore", "replay"):
            guard = ModeGuard(mode, step5_enabled=True)
            with self.subTest(mode=mode, target="action"):
                with self.assertRaises(ExternalActionBlocked):
                    guard.authorize("unknown_transport")
            with self.subTest(mode=mode, target="channel"):
                with self.assertRaises(ExternalActionBlocked):
                    guard.authorize("gpt_task", channel="unknown_channel")

    def test_clock_advance_does_not_unlock_replay(self) -> None:
        now = datetime(2026, 12, 17, tzinfo=timezone.utc)
        guard = ModeGuard("replay", clock=lambda: now)
        with self.assertRaises(ExternalActionBlocked):
            guard.authorize("step5_request")
        now += timedelta(hours=48)
        with self.assertRaises(ExternalActionBlocked):
            guard.authorize("step5_request")
        self.assertEqual(guard.blocked_count, 2)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from rethlas_step5.ledger import BudgetExceeded, Ledger


class LedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "state.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_step5_budget_survives_reload_and_counts_failed_calls(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="zero-gpt", step5_max=2, gpt_max=0)
        call = ledger.reserve_step5("first")
        ledger.fail_step5(call["call_id"], "simulated disconnect")

        reloaded = Ledger.load(self.path)
        self.assertEqual(reloaded.state["budgets"]["step5_used"], 1)
        second = reloaded.reserve_step5("second")
        reloaded.complete_step5(second["call_id"], {"ok": True})
        with self.assertRaises(BudgetExceeded):
            reloaded.reserve_step5("third")

    def test_gpt_reservation_is_persisted_before_task(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="auto", step5_max=5, gpt_max=4)
        task = ledger.reserve_gpt("route", {"problem_id": "p"})
        reloaded = Ledger.load(self.path)
        self.assertEqual(reloaded.state["budgets"]["gpt_used"], 1)
        self.assertEqual(reloaded.state["gpt_tasks"][0]["task_id"], task["task_id"])
        self.assertEqual(reloaded.state["gpt_tasks"][0]["status"], "reserved")

    def test_gpt_budget_exhaustion_survives_reload(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="auto", step5_max=5, gpt_max=1)
        task = ledger.reserve_gpt("route", {})
        ledger.complete_gpt(task["task_id"], {"ok": True})
        reloaded = Ledger.load(self.path)
        with self.assertRaises(BudgetExceeded):
            reloaded.reserve_gpt("verify", {})
        self.assertEqual(reloaded.state["budgets"]["gpt_used"], 1)

    def test_checkpoints_survive_reload(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="auto", step5_max=5, gpt_max=4)
        ledger.set_checkpoint("route_decision", {"recommended_branch": "B"})
        reloaded = Ledger.load(self.path)
        self.assertEqual(reloaded.get_checkpoint("route_decision"), {"recommended_branch": "B"})

    def test_time_budget_can_be_exhausted(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="auto", step5_max=5, gpt_max=4)
        ledger.state["created_at_utc"] = "2000-01-01T00:00:00+00:00"
        with self.assertRaises(BudgetExceeded):
            ledger.ensure_time_budget()

    def test_pause_request_survives_reload_and_blocks_new_calls(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="auto", step5_max=5, gpt_max=4)
        ledger.request_pause()
        reloaded = Ledger.load(self.path)
        with self.assertRaises(BudgetExceeded):
            reloaded.reserve_step5("after_pause")
        reloaded.clear_pause()
        reloaded.reserve_step5("after_resume")

    def test_zero_gpt_mode_rejects_gpt_reservation(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="zero-gpt", step5_max=5, gpt_max=0)
        with self.assertRaises(BudgetExceeded):
            ledger.reserve_gpt("route", {})

    def test_running_status_clears_stale_last_error(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="auto", step5_max=5, gpt_max=4)
        ledger.set_status("blocked", "verify", "old failure")
        ledger.set_status("running", "resume")
        self.assertNotIn("last_error", ledger.state)

    def test_state_file_is_valid_json_after_each_reservation(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="auto", step5_max=5, gpt_max=4)
        ledger.reserve_step5("probe")
        ledger.reserve_gpt("verify", {"statement_hash": "abc"})
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(payload["problem_id"], "p")
        self.assertEqual(payload["budgets"]["step5_used"], 1)
        self.assertEqual(payload["budgets"]["gpt_used"], 1)

    def test_step5_reservation_is_atomic_across_threads(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="auto", step5_max=1, gpt_max=0)
        barrier = threading.Barrier(12)

        def slow_valid_call_id(value, name="id"):
            time.sleep(0.02)
            return value

        def reserve(index):
            barrier.wait(timeout=5)
            try:
                ledger.reserve_step5(f"probe-{index}", call_id=f"call-{index}")
                return True
            except BudgetExceeded:
                return False

        with patch("rethlas_step5.ledger.require_id", side_effect=slow_valid_call_id):
            with ThreadPoolExecutor(max_workers=12) as pool:
                outcomes = list(pool.map(reserve, range(12)))
        self.assertEqual(sum(outcomes), 1)
        reloaded = Ledger.load(self.path)
        self.assertEqual(reloaded.state["budgets"]["step5_used"], 1)
        self.assertEqual(len(reloaded.state["step5_calls"]), 1)
        self.assertEqual(reloaded.state["step5_calls"][0]["status"], "reserved")

    def test_step5_reservation_is_atomic_across_instances(self) -> None:
        Ledger(self.path, problem_id="p", mode="auto", step5_max=1, gpt_max=0)
        barrier = threading.Barrier(2)

        def slow_valid_call_id(value, name="id"):
            time.sleep(0.05)
            return value

        def reserve(index):
            ledger = Ledger.load(self.path)
            barrier.wait(timeout=5)
            try:
                ledger.reserve_step5(f"probe-{index}", call_id=f"call-{index}")
                return "reserved"
            except BudgetExceeded:
                return "exhausted"

        with patch("rethlas_step5.ledger.require_id", side_effect=slow_valid_call_id):
            with ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = list(pool.map(reserve, range(2)))
        self.assertEqual(sorted(outcomes), ["exhausted", "reserved"])
        reloaded = Ledger.load(self.path)
        self.assertEqual(reloaded.state["budgets"]["step5_used"], 1)
        self.assertEqual(len(reloaded.state["step5_calls"]), 1)
        self.assertEqual(reloaded.state["step5_calls"][0]["status"], "reserved")

    def test_step5_call_id_uniqueness_is_atomic_across_instances(self) -> None:
        Ledger(self.path, problem_id="p", mode="auto", step5_max=2, gpt_max=0)
        barrier = threading.Barrier(2)

        def slow_valid_call_id(value, name="id"):
            time.sleep(0.05)
            return value

        def reserve(_):
            ledger = Ledger.load(self.path)
            barrier.wait(timeout=5)
            try:
                ledger.reserve_step5("probe", call_id="shared-call")
                return "reserved"
            except ValueError:
                return "duplicate"

        with patch("rethlas_step5.ledger.require_id", side_effect=slow_valid_call_id):
            with ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = list(pool.map(reserve, range(2)))
        self.assertEqual(sorted(outcomes), ["duplicate", "reserved"])
        reloaded = Ledger.load(self.path)
        self.assertEqual(reloaded.state["budgets"]["step5_used"], 1)
        self.assertEqual(len(reloaded.state["step5_calls"]), 1)

    def test_step5_distinct_calls_across_instances_preserve_both_reservations(self) -> None:
        Ledger(self.path, problem_id="p", mode="auto", step5_max=2, gpt_max=0)
        barrier = threading.Barrier(2)

        def reserve(index):
            ledger = Ledger.load(self.path)
            barrier.wait(timeout=5)
            ledger.reserve_step5(f"probe-{index}", call_id=f"call-{index}")
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(reserve, range(2)))
        self.assertEqual(outcomes, [True, True])
        reloaded = Ledger.load(self.path)
        self.assertEqual(reloaded.state["budgets"]["step5_used"], 2)
        self.assertEqual({call["call_id"] for call in reloaded.state["step5_calls"]}, {"call-0", "call-1"})

    def test_step5_completion_merges_newer_reservations_from_other_instances(self) -> None:
        Ledger(self.path, problem_id="p", mode="auto", step5_max=2, gpt_max=0)
        first = Ledger.load(self.path)
        second = Ledger.load(self.path)
        first.reserve_step5("first", call_id="call-1")
        second.reserve_step5("second", call_id="call-2")

        first.complete_step5("call-1", {"ok": True})

        reloaded = Ledger.load(self.path)
        self.assertEqual(reloaded.state["budgets"]["step5_used"], 2)
        self.assertEqual(
            {call["call_id"]: call["status"] for call in reloaded.state["step5_calls"]},
            {"call-1": "completed", "call-2": "reserved"},
        )
        with self.assertRaises(BudgetExceeded):
            reloaded.reserve_step5("third", call_id="call-3")

    def test_step5_call_id_rejects_traversal_without_consuming_budget(self) -> None:
        ledger = Ledger(self.path, problem_id="p", mode="auto", step5_max=2, gpt_max=0)
        for bad_id in ("../../escaped", "a/b", "..", "", "   ", 7, True):
            with self.subTest(call_id=bad_id):
                with self.assertRaises(ValueError):
                    ledger.reserve_step5("probe", call_id=bad_id)
        self.assertEqual(ledger.state["budgets"]["step5_used"], 0)
        self.assertEqual(ledger.state["step5_calls"], [])
        call = ledger.reserve_step5("probe", call_id="call-1")
        self.assertEqual(call["call_id"], "call-1")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rethlas_step5.subproblems import (
    SubproblemStore,
    build_v4_03_subproblems,
    build_v4_04_subproblems,
    render_subproblem_markdown,
)


class SubproblemTests(unittest.TestCase):
    def make_store(self, root: Path, **kwargs) -> SubproblemStore:
        request_budget = kwargs.pop("request_budget", 10)
        max_attempts = kwargs.pop("max_attempts", 2)
        return SubproblemStore(
            root,
            parent_id="V4_04",
            parent_version="parent-v1",
            original_statement="Original statement.",
            max_active=3,
            max_attempts=max_attempts,
            depth=1,
            request_budget=request_budget,
            **kwargs,
        )

    def spec(self, number: int, **overrides):
        value = {
            "number": number,
            "title": f"G{number}",
            "statement": f"Prove estimate {number}.",
            "known_conditions": ["fixed positive distance lower bound"],
            "goal": f"derive exact estimate {number}",
            "quantifiers": "for every further subsequence",
            "scale_or_region": "B(y_n, beta_n rho_n)",
            "available_results": [],
            "references": ["historical draft"],
            "constraints": ["do not use the parent conclusion"],
        }
        value.update(overrides)
        return value

    def test_stable_id_is_reused_after_restart_without_budget_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = self.make_store(root)
            first = store.derive(self.spec(1))
            self.assertFalse(store.record_attempt(first["subproblem_id"], "failed", new_derivation=False))
            reopened = self.make_store(root)
            second = reopened.derive(self.spec(1))
            self.assertEqual(first["subproblem_id"], second["subproblem_id"])
            self.assertEqual(len(reopened.list()), 1)
            self.assertEqual(reopened.budget_used(), 1)
            self.assertEqual(second["attempts"], 1)

    def test_restart_caps_persisted_budget_to_current_parent_remaining(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = self.make_store(root, request_budget=10, max_attempts=4)
            item = store.derive(self.spec(1))
            store.record_attempt(item["subproblem_id"], "failed", new_derivation=True)
            reopened = self.make_store(root, request_budget=3, max_attempts=4)
            self.assertEqual(reopened.state["policy"]["request_budget"], 3)
            self.assertEqual(reopened.budget_used(), 1)
            self.assertTrue(reopened.attempt_allowed(item["subproblem_id"]))
            reopened.record_attempt(item["subproblem_id"], "failed", new_derivation=True)
            reopened.record_attempt(item["subproblem_id"], "failed", new_derivation=True)
            self.assertEqual(reopened.budget_used(), 3)
            self.assertFalse(reopened.attempt_allowed(item["subproblem_id"]))
            exhausted = self.make_store(root, request_budget=0)
            self.assertEqual(exhausted.state["policy"]["request_budget"], 0)
            self.assertEqual(exhausted.budget_used(), 3)
            self.assertFalse(exhausted.attempt_allowed(item["subproblem_id"]))

    def test_same_gap_twice_without_new_derivation_stops_whole_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = self.make_store(Path(tmp))
            item = store.derive(self.spec(1))
            self.assertFalse(store.record_attempt(item["subproblem_id"], "failed", new_derivation=False))
            self.assertTrue(store.record_attempt(item["subproblem_id"], "failed", new_derivation=False))
            self.assertTrue(store.stop_whole_rewrite())
            self.assertFalse(store.attempt_allowed(item["subproblem_id"]))

    def test_observations_can_stop_rewrite_without_consuming_request_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = self.make_store(Path(tmp))
            item = store.derive(self.spec(1))
            self.assertFalse(store.record_observation(item["subproblem_id"], "actual_3", new_derivation=False))
            self.assertTrue(store.record_observation(item["subproblem_id"], "actual_4", new_derivation=False))
            self.assertEqual(store.budget_used(), 0)
            self.assertTrue(store.stop_whole_rewrite())

    def test_active_subproblem_limit_is_three(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = self.make_store(Path(tmp))
            for number in (1, 2, 3):
                store.derive(self.spec(number))
            with self.assertRaises(ValueError):
                store.derive(self.spec(4))

    def test_v4_04_tasks_keep_common_ball_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = self.make_store(Path(tmp))
            items = build_v4_04_subproblems(store)
            self.assertEqual([item["number"] for item in items], [1, 2, 3])
            selection_ids = {item["shared_selection_id"] for item in items}
            self.assertEqual(len(selection_ids), 1)
            self.assertEqual(items[1]["requires_same_selection_from"], items[0]["subproblem_id"])
            self.assertEqual(items[2]["requires_same_selection_from"], items[0]["subproblem_id"])
            markdown = render_subproblem_markdown(items[1])
            for heading in ("## Statement", "## Assumptions", "## Goal", "## Available Results", "## References", "## Constraints"):
                self.assertIn(heading, markdown)
            self.assertIn("同一组球", markdown)
            self.assertIn("同一子列", markdown)

    def test_v4_03_prepares_two_ends_and_propagation_conditions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = self.make_store(Path(tmp))
            store.parent_id = "V4_03"
            items = build_v4_03_subproblems(store)
            self.assertEqual(len(items), 3)
            self.assertIn("好端", items[0]["title"])
            self.assertIn("好端", items[1]["title"])
            self.assertIn("传播", items[2]["title"])
            self.assertTrue(all(item["status"] == "pending_research" for item in items))
            self.assertTrue(all(item["attempts"] == 0 for item in items))


if __name__ == "__main__":
    unittest.main()

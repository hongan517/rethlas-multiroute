from __future__ import annotations

import unittest

from rethlas_step5 import continuation
from rethlas_step5.continuation import ContinuationError


class ContinuationTests(unittest.TestCase):
    def test_merge_numbered_steps_requires_contiguous_sequence(self) -> None:
        merged = continuation.merge_numbered_steps(
            [
                {"step": 1, "body": "first"},
                {"step": 2, "body": "second"},
            ]
        )
        self.assertEqual(merged["status"], "complete")
        self.assertEqual(merged["body"], "first\n\nsecond")
        with self.assertRaises(ContinuationError):
            continuation.merge_numbered_steps([{"step": 1, "body": "first"}, {"step": 3, "body": "third"}])

    def test_conflicting_duplicate_step_preserves_both_versions(self) -> None:
        merged = continuation.merge_numbered_steps(
            [
                {"step": 1, "body": "version A"},
                {"step": 1, "body": "version B"},
            ]
        )
        self.assertEqual(merged["status"], "ambiguous")
        self.assertIsNone(merged["body"])
        self.assertEqual([item["body"] for item in merged["versions"]], ["version A", "version B"])

    def test_identical_duplicate_step_is_deduplicated(self) -> None:
        merged = continuation.merge_numbered_steps(
            [
                {"step": 1, "body": "same"},
                {"step": 1, "body": "same"},
            ]
        )
        self.assertEqual(merged["status"], "complete")
        self.assertEqual(merged["body"], "same")

    def test_continuation_prompt_carries_original_dependencies_and_last_step(self) -> None:
        prompt = continuation.build_continuation_prompt(
            original_statement="P=>Q",
            dependencies=[{"id": "V4_05", "proof_sha256": "abc"}],
            completed_steps=[{"step": 1, "body": "known"}],
            next_step=2,
            constraints="Do not use the mother conclusion.",
        )
        self.assertIn("P=>Q", prompt)
        self.assertIn("V4_05", prompt)
        self.assertIn("known", prompt)
        self.assertIn("Step 2", prompt)
        self.assertIn("Do not use the mother conclusion.", prompt)

    def test_continue_numbered_steps_uses_callback_until_complete(self) -> None:
        calls = []

        def request_step(next_step, prompt):
            calls.append((next_step, prompt))
            return {"step": next_step, "body": f"step {next_step}", "done": next_step == 3}

        merged = continuation.continue_numbered_steps(
            original_statement="P=>Q",
            dependencies=[],
            completed_steps=[{"step": 1, "body": "step 1"}],
            request_step=request_step,
            max_additional_steps=3,
        )
        self.assertEqual(merged["status"], "complete")
        self.assertEqual([item[0] for item in calls], [2, 3])
        self.assertEqual(merged["body"], "step 1\n\nstep 2\n\nstep 3")


if __name__ == "__main__":
    unittest.main()

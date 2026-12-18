from __future__ import annotations

import unittest

from rethlas_step5.acceptance import (
    flatten_memory_results,
    strict_negative_control_rejection,
    strict_verification_pass,
    validate_draft_response,
)


class AcceptanceHelperTests(unittest.TestCase):
    def test_flatten_memory_results_collects_channel_items(self) -> None:
        payload = {
            "results_by_channel": {
                "counterexamples": {"results": [{"item": {"record": {"marker": "m"}}}]},
                "branch_states": {"results": [{"item": {"record": {"branch_id": "B"}}}]},
            }
        }
        flattened = flatten_memory_results(payload)
        self.assertEqual(flattened["counterexamples"][0]["record"]["marker"], "m")
        self.assertEqual(flattened["branch_states"][0]["record"]["branch_id"], "B")

    def test_strict_verification_pass_requires_empty_lists(self) -> None:
        self.assertTrue(
            strict_verification_pass(
                {
                    "http_status": 200,
                    "verdict": "correct",
                    "verification_report": {"critical_errors": [], "gaps": []},
                }
            )
        )
        self.assertFalse(
            strict_verification_pass(
                {
                    "verdict": "correct",
                    "verification_report": {"critical_errors": [{"issue": "x"}], "gaps": []},
                }
            )
        )
        self.assertFalse(strict_verification_pass({"verdict": "correct", "verification_report": {}}))

    def test_negative_control_requires_http_200_wrong_verdict_and_math_findings(self) -> None:
        valid = {
            "http_status": 200,
            "report": {
                "verdict": "wrong",
                "verification_report": {"critical_errors": [], "gaps": ["missing compactness"]},
            },
        }
        self.assertTrue(strict_negative_control_rejection(valid))
        invalid = [
            {**valid, "http_status": 504},
            {**valid, "report": {**valid["report"], "verdict": "incorrect"}},
            {**valid, "report": {"verdict": "wrong", "verification_report": {"critical_errors": []}}},
            {**valid, "report": {"verdict": "wrong", "verification_report": {"critical_errors": {}, "gaps": ["x"]}}},
            {**valid, "report": {"verdict": "wrong", "verification_report": {"critical_errors": [], "gaps": []}}},
            {**valid, "report": {"verdict": "wrong", "verification_report": {"critical_errors": [], "gaps": [""]}}},
            {**valid, "report": {"verdict": "wrong", "verification_report": {"critical_errors": [], "gaps": [123]}}},
        ]
        for payload in invalid:
            with self.subTest(payload=payload):
                self.assertFalse(strict_negative_control_rejection(payload))

    def test_strict_verification_pass_rejects_non_object(self) -> None:
        self.assertFalse(strict_verification_pass([]))  # type: ignore[arg-type]

    def test_draft_response_requires_markdown(self) -> None:
        payload = {
            "branch": "B",
            "current_conclusion": "complete",
            "proof_or_counterexample": "proof",
            "dependencies": [],
            "unresolved_gaps": [],
            "next_step": "verify",
            "blueprint_markdown": "# Theorem\n\n## statement\nx\n\n## proof\ny\n",
        }
        self.assertEqual(validate_draft_response(payload)["branch"], "B")
        invalid = dict(payload)
        invalid["blueprint_markdown"] = ""
        with self.assertRaises(ValueError):
            validate_draft_response(invalid)


if __name__ == "__main__":
    unittest.main()

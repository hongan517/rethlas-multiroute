from __future__ import annotations

import unittest
from unittest.mock import patch

from rethlas_step5.resources import MemoryPressureError

from rethlas_step5.auto import (
    _draft_contract,
    auto_draft_validator,
    max_auto_revisions,
    reserve_gpt_with_memory_check,
    route_timeout_seconds,
    step5_max_tokens,
    validate_auto_draft_response,
    validate_final_review,
    verification_http_timeout_seconds,
    verification_timeout_seconds,
)


class AutoHelperTests(unittest.TestCase):
    def test_step5_max_tokens_defaults_and_plan_override(self) -> None:
        self.assertEqual(step5_max_tokens({}), 16384)
        self.assertEqual(step5_max_tokens({"step5_max_tokens": 32768}), 32768)
        with self.assertRaises(ValueError):
            step5_max_tokens({"step5_max_tokens": 0})
        with self.assertRaises(ValueError):
            step5_max_tokens({"step5_max_tokens": "32768"})

    def test_auto_revision_limit_defaults_and_plan_override(self) -> None:
        self.assertEqual(max_auto_revisions({}), 1)
        self.assertEqual(max_auto_revisions({"max_auto_revisions": 3}), 3)
        for invalid in (0, -1, True, "3"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    max_auto_revisions({"max_auto_revisions": invalid})

    def test_route_and_verification_timeouts_are_independent(self) -> None:
        plan = {
            "codex": {
                "timeout_seconds": 600,
                "route_timeout_seconds": 900,
                "verification_timeout_seconds": 1200,
            }
        }
        self.assertEqual(route_timeout_seconds(plan), 900)
        self.assertEqual(verification_timeout_seconds(plan), 1200)
        self.assertEqual(verification_http_timeout_seconds(plan), 1230)

    def test_timeout_defaults_and_legacy_fallback(self) -> None:
        self.assertEqual(route_timeout_seconds({}), 900)
        self.assertEqual(verification_timeout_seconds({}), 900)
        legacy = {"codex": {"timeout_seconds": 600}}
        self.assertEqual(route_timeout_seconds(legacy), 600)
        self.assertEqual(verification_timeout_seconds(legacy), 600)
        with self.assertRaises(ValueError):
            route_timeout_seconds({"codex": {"route_timeout_seconds": 0}})
        with self.assertRaises(ValueError):
            verification_timeout_seconds({"codex": {"verification_timeout_seconds": "900"}})

    def test_gpt_reservation_waits_for_memory_before_consuming_budget(self) -> None:
        events = []

        class FakeLedger:
            def reserve_gpt(self, kind, metadata):
                events.append("reserve")
                return {"task_id": "task-1"}

        with patch("rethlas_step5.auto.wait_for_available_memory", side_effect=lambda: events.append("memory")):
            task = reserve_gpt_with_memory_check(FakeLedger(), "route_decision", {"x": 1})
        self.assertEqual(task["task_id"], "task-1")
        self.assertEqual(events, ["memory", "reserve"])

    def test_gpt_reservation_is_not_consumed_when_memory_stays_low(self) -> None:
        class FakeLedger:
            def __init__(self) -> None:
                self.calls = 0

            def reserve_gpt(self, kind, metadata):
                self.calls += 1
                return {"task_id": "task-1"}

        ledger = FakeLedger()
        with patch("rethlas_step5.auto.wait_for_available_memory", side_effect=MemoryPressureError("low")):
            with self.assertRaises(MemoryPressureError):
                reserve_gpt_with_memory_check(ledger, "verify_actual", {})
        self.assertEqual(ledger.calls, 0)

    def test_auto_draft_requires_proof_verbatim_in_blueprint(self) -> None:
        proof = "By compactness, f is bounded."
        payload = {
            "branch": "B",
            "current_conclusion": "complete",
            "proof_or_counterexample": proof,
            "dependencies": ["compactness"],
            "unresolved_gaps": [],
            "next_step": "verify",
            "blueprint_markdown": f"# Draft\n\n## statement\nx\n\n## proof\n{proof}\n",
            "proof": proof,
        }
        self.assertEqual(validate_auto_draft_response(payload)["branch"], "B")
        invalid = dict(payload)
        invalid["proof"] = "A different proof."
        with self.assertRaises(ValueError):
            validate_auto_draft_response(invalid)

    def test_auto_draft_defaults_to_unconditional_for_legacy_payload(self) -> None:
        proof = "By compactness, f is bounded."
        payload = {
            "branch": "B",
            "current_conclusion": "complete",
            "proof_or_counterexample": proof,
            "dependencies": ["compactness"],
            "unresolved_gaps": [],
            "next_step": "verify",
            "blueprint_markdown": f"# Draft\n\n## statement\nx\n\n## proof\n{proof}\n",
            "proof": proof,
        }
        self.assertEqual(validate_auto_draft_response(payload)["proof_status"], "unconditional")

    def test_auto_draft_rejects_conditional_unless_allowed(self) -> None:
        proof = "Assume V1_01. Then the conclusion follows."
        payload = {
            "branch": "conditional",
            "current_conclusion": "conditional",
            "proof_or_counterexample": proof,
            "dependencies": ["V1_01"],
            "unresolved_gaps": [],
            "next_step": "verify",
            "blueprint_markdown": f"# Draft\n\n## statement\nx\n\n## proof\n{proof}\n",
            "proof": proof,
            "proof_status": "conditional",
            "conditional_assumptions": ["V1_01"],
        }
        with self.assertRaises(ValueError):
            validate_auto_draft_response(payload)
        self.assertEqual(
            validate_auto_draft_response(payload, allow_conditional=True)["proof_status"],
            "conditional",
        )

    def test_auto_draft_rejects_conditional_without_assumptions(self) -> None:
        proof = "Assume an unproved lemma. Then the conclusion follows."
        payload = {
            "branch": "conditional",
            "current_conclusion": "conditional",
            "proof_or_counterexample": proof,
            "dependencies": ["V1_01"],
            "unresolved_gaps": [],
            "next_step": "verify",
            "blueprint_markdown": f"# Draft\n\n## statement\nx\n\n## proof\n{proof}\n",
            "proof": proof,
            "proof_status": "conditional",
            "conditional_assumptions": [],
        }
        with self.assertRaises(ValueError):
            validate_auto_draft_response(payload, allow_conditional=True)

    def test_auto_draft_rejects_unconditional_with_conditional_assumptions(self) -> None:
        proof = "The conclusion follows."
        payload = {
            "branch": "B",
            "current_conclusion": "complete",
            "proof_or_counterexample": proof,
            "dependencies": [],
            "unresolved_gaps": [],
            "next_step": "verify",
            "blueprint_markdown": f"# Draft\n\n## statement\nx\n\n## proof\n{proof}\n",
            "proof": proof,
            "proof_status": "unconditional",
            "conditional_assumptions": ["V1_01"],
        }
        with self.assertRaises(ValueError):
            validate_auto_draft_response(payload, allow_conditional=True)

    def test_auto_draft_rejects_conditional_with_unresolved_gaps(self) -> None:
        proof = "Assume V1_01. Then the conclusion follows."
        payload = {
            "branch": "conditional",
            "current_conclusion": "conditional",
            "proof_or_counterexample": proof,
            "dependencies": ["V1_01"],
            "unresolved_gaps": ["missing estimate"],
            "next_step": "verify",
            "blueprint_markdown": f"# Draft\n\n## statement\nx\n\n## proof\n{proof}\n",
            "proof": proof,
            "proof_status": "conditional",
            "conditional_assumptions": ["V1_01"],
        }
        with self.assertRaises(ValueError):
            validate_auto_draft_response(payload, allow_conditional=True)

    def test_draft_contract_includes_conditional_status_fields(self) -> None:
        contract = _draft_contract()
        self.assertIn('"proof_status"', contract)
        self.assertIn('"conditional_assumptions"', contract)
        self.assertIn("conditional", contract.lower())

    def test_auto_draft_validator_propagates_conditional_permission(self) -> None:
        proof = "Assume V1_01. Then the conclusion follows."
        payload = {
            "branch": "conditional",
            "current_conclusion": "conditional",
            "proof_or_counterexample": proof,
            "dependencies": ["V1_01"],
            "unresolved_gaps": [],
            "next_step": "verify",
            "blueprint_markdown": f"# Draft\n\n## statement\nx\n\n## proof\n{proof}\n",
            "proof": proof,
            "proof_status": "conditional",
            "conditional_assumptions": ["V1_01"],
        }
        with self.assertRaises(ValueError):
            auto_draft_validator({})(payload)
        self.assertEqual(
            auto_draft_validator({"allow_conditional": True})(payload)["proof_status"],
            "conditional",
        )

    def test_final_review_requires_boolean_and_issue_list(self) -> None:
        self.assertTrue(validate_final_review({"approved": True, "issues": []})["approved"])
        with self.assertRaises(ValueError):
            validate_final_review({"approved": "yes", "issues": []})


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from rethlas_step5.publication import strict_publication_gate


def valid_verification() -> dict:
    return {
        "http_status": 200,
        "proof_sha256": "a" * 64,
        "statement_sha256": "b" * 64,
        "report": {
            "verdict": "correct",
            "verification_report": {"critical_errors": [], "gaps": []},
        },
    }


class PublicationGateTests(unittest.TestCase):
    def gate(self, verification=None, final_review=None, **overrides):
        kwargs = {
            "verification": verification or valid_verification(),
            "final_review": final_review if final_review is not None else {"approved": True, "issues": []},
            "final_review_proof_sha256": "a" * 64,
            "final_review_statement_sha256": "b" * 64,
            "current_proof_sha256": "a" * 64,
            "current_statement_sha256": "b" * 64,
            "proof_status": "unconditional",
            "is_original_claim": True,
            "negative_control_executed": True,
            "negative_control_rejected": True,
            "simulated": False,
        }
        kwargs.update(overrides)
        return strict_publication_gate(**kwargs)

    def test_skipped_or_budget_blocked_final_review_cannot_authorize_publication(self) -> None:
        for status in ("skipped", "skipped_budget", "budget_blocked"):
            with self.subTest(status=status):
                reasons = strict_publication_gate(
                    verification=valid_verification(),
                    final_review={"approved": True, "issues": [], "status": status},
                    final_review_proof_sha256="a" * 64,
                    final_review_statement_sha256="b" * 64,
                    current_proof_sha256="a" * 64,
                    current_statement_sha256="b" * 64,
                    negative_control_executed=True,
                    negative_control_rejected=True,
                )
                self.assertTrue(reasons)

    def test_valid_strict_packet_passes(self) -> None:
        self.assertEqual(self.gate(), [])

    def test_missing_fields_fake_final_old_version_and_unexecuted_negative_control_fail(self) -> None:
        missing = valid_verification()
        del missing["report"]["verification_report"]["gaps"]
        self.assertTrue(self.gate(verification=missing))
        self.assertTrue(self.gate(final_review={"approved": True, "issues": [], "simulated": True}))
        self.assertTrue(self.gate(current_proof_sha256="c" * 64))
        self.assertTrue(self.gate(final_review_statement_sha256="c" * 64))
        self.assertTrue(self.gate(final_review_statement_sha256=None))
        self.assertTrue(self.gate(negative_control_executed=False))
        self.assertTrue(self.gate(negative_control_rejected=False))

    def test_conditional_result_cannot_publish_as_original(self) -> None:
        self.assertTrue(self.gate(proof_status="conditional", is_original_claim=True))
        self.assertEqual(
            self.gate(proof_status="conditional", is_original_claim=False, current_statement_sha256="d" * 64, final_review_statement_sha256="d" * 64, verification={**valid_verification(), "statement_sha256": "d" * 64}),
            [],
        )


if __name__ == "__main__":
    unittest.main()

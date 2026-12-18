from __future__ import annotations

import subprocess
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

from rethlas_step5.dependencies import (
    build_dependency_manifest,
    suggested_dependency_ids,
    validate_dependency_manifest,
)
from rethlas_step5.offline_pipeline import _manifest_for_view
from rethlas_step5.protocol import WorkerClient, WorkerError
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


class Final9DependencyClassificationRegressionTests(unittest.TestCase):
    PATH_LIKE_VALUES = (
        "V1_04: stream",
        "V1_04:stream data",
        "V1_04/V2_02 copy",
        "V1_04/V2_02 .",
        r"Program Files\V1_04",
        "Program Files/V1_04",
        "V1_04 .",
        "V1_04:stream name",
        "V1_04: stream name",
        "V1_04: arbitrary name",
        "V1_04 : arbitrary name",
        "V1_04:  arbitrary name",
        "V1_04: foo bar",
        "V1_04: x y z",
        "V1_04: stream data",
        "V1_04:\tstream name",
        "V1_04\u00a0x:stream",
        "V1_04\u00a0x: stream name",
        "V1_04\u00a0x/V2_02",
        "V1_04\u00a0x\\V2_02",
        r"Program Files (x86)\V1_04",
        "Program Files (x86)/V1_04",
        "V1_04/V2_02 (copy)",
        "V1_04/V2_02 [copy]",
        "V1_04/V2_02\u00a0.",
        "V1_04\\V2_02\u00a0.",
        "V1_04/V2_02\u00a0copy",
        "V1_04/V2_02\u2003copy",
        "V1_04/V2_02:stream name",
        "V1_04/V2_02: stream name",
        r"Program Files (x86)\V1_04:stream name",
        "V1_04/V2_02 and/or V3_04/V4_04",
        "Program Files/V1_04 and/or Program Files/V2_02",
        "V1_04: stream and/or V2_02",
        "V1_04/V2_02 and/or",
        "and/or V1_04/V2_02",
        r"V1_04\V2_02 AND/OR V3_04",
    )

    PROSE_VALUES = (
        "Lemma 2.5 and/or 2.7",
        "Lemma 2.5 and / or 2.7",
        "and/or",
        "AND / OR",
        r"Dirichlet 积分对 B_n、H_{i,n} 与 B_n\H_{i,n} 的可加性",
        "V2_01: critical parabolic rescaling and exact dissipation invariance",
        "see V1_04 and V2_02 for details",
        "Sobolev inequality ||v||_q <= S||grad v||_2, Hölder, and the elementary power-difference estimate.",
    )

    @staticmethod
    def view(field: str, value: str) -> dict:
        dependencies = {
            "packet_suggested": [],
            "draft_declared": [],
            "body_references": [],
            "original_assumptions": [],
            "extra_assumptions": [],
        }
        dependencies[field] = [value]
        return {"problem_id": "P2", "dependencies": dependencies}

    def test_path_ads_and_unicode_declarations_fail_closed_in_both_fields(self) -> None:
        for field in ("packet_suggested", "draft_declared"):
            for value in self.PATH_LIKE_VALUES:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        suggested_dependency_ids([value], field=field)
                    with patch("rethlas_step5.offline_pipeline.load_evidence_record") as loader:
                        with self.assertRaises(ValueError):
                            _manifest_for_view(Path("unused"), self.view(field, value))
                    loader.assert_not_called()

    def test_forged_ready_manifests_with_path_shaped_suggestions_are_rejected(self) -> None:
        for value in self.PATH_LIKE_VALUES:
            with self.subTest(value=value):
                manifest = build_dependency_manifest(problem_id="P2", body_calls=[], evidence_index={})
                manifest["packet_suggested"] = [value]
                self.assertEqual(manifest["dependencies"], [])
                self.assertIs(manifest["ready_for_final_review"], True)
                self.assertIs(manifest["ready_for_publication"], True)
                self.assertFalse(validate_dependency_manifest(manifest))

    def test_ordinary_prose_and_historical_forms_remain_accepted(self) -> None:
        for field in ("packet_suggested", "draft_declared"):
            for value in self.PROSE_VALUES:
                with self.subTest(field=field, value=value):
                    self.assertEqual(suggested_dependency_ids([value], field=field), [])
                    with patch("rethlas_step5.offline_pipeline.load_evidence_record") as loader:
                        manifest = _manifest_for_view(Path("unused"), self.view(field, value))
                    loader.assert_not_called()
                    self.assertEqual(manifest["dependencies"], [])
                    self.assertIs(manifest["ready_for_final_review"], True)
                    self.assertIs(manifest["ready_for_publication"], True)


class Final9PublicationIdentityRegressionTests(unittest.TestCase):
    @staticmethod
    def gate(**overrides) -> list[str]:
        kwargs = {
            "verification": valid_verification(),
            "final_review": {"approved": True, "issues": []},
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

    def test_each_identity_hash_requires_an_exact_lowercase_sha256_string(self) -> None:
        class StringSubclass(str):
            pass

        invalid_values = (
            None,
            "",
            [],
            {},
            True,
            1,
            1.0,
            "A" * 64,
            "g" * 64,
            "a" * 63,
            "a" * 65,
            "a" * 64 + "\n",
            StringSubclass("a" * 64),
        )
        for field in (
            "current_proof_sha256",
            "current_statement_sha256",
            "final_review_proof_sha256",
            "final_review_statement_sha256",
            "verification.proof_sha256",
            "verification.statement_sha256",
        ):
            for value in invalid_values:
                with self.subTest(field=field, value=value):
                    if field.startswith("verification."):
                        verification = valid_verification()
                        verification[field.split(".", 1)[1]] = value
                        reasons = self.gate(verification=verification)
                    else:
                        reasons = self.gate(**{field: value})
                    self.assertTrue(
                        any(field in reason and "SHA-256" in reason for reason in reasons),
                        reasons,
                    )

    def test_matching_malformed_identity_hashes_cannot_authorize_publication(self) -> None:
        cases = (
            ("all_none", None, None, None, None),
            ("all_empty", "", "", "", ""),
            ("all_lists", [], [], [], []),
            ("bool_int_equality", True, 1, 1, True),
            ("all_uppercase", "A" * 64, "B" * 64, "A" * 64, "B" * 64),
            ("all_short", "a" * 63, "b" * 63, "a" * 63, "b" * 63),
        )
        for name, proof_hash, statement_hash, verification_proof, verification_statement in cases:
            with self.subTest(case=name):
                verification = valid_verification()
                verification["proof_sha256"] = verification_proof
                verification["statement_sha256"] = verification_statement
                reasons = self.gate(
                    verification=verification,
                    current_proof_sha256=proof_hash,
                    current_statement_sha256=statement_hash,
                    final_review_proof_sha256=proof_hash,
                    final_review_statement_sha256=statement_hash,
                )
                self.assertTrue(reasons)
                for field in (
                    "current_proof_sha256",
                    "current_statement_sha256",
                    "verification.proof_sha256",
                    "verification.statement_sha256",
                    "final_review_proof_sha256",
                    "final_review_statement_sha256",
                ):
                    self.assertTrue(any(field in reason for reason in reasons), (field, reasons))

    def test_valid_lowercase_sha256_controls_still_pass(self) -> None:
        proof_hash = "0123456789abcdef" * 4
        statement_hash = "fedcba9876543210" * 4
        verification = valid_verification()
        verification["proof_sha256"] = proof_hash
        verification["statement_sha256"] = statement_hash
        self.assertEqual(
            self.gate(
                verification=verification,
                current_proof_sha256=proof_hash,
                current_statement_sha256=statement_hash,
                final_review_proof_sha256=proof_hash,
                final_review_statement_sha256=statement_hash,
            ),
            [],
        )


class Final9WorkerCleanupRegressionTests(unittest.TestCase):
    def run_startup_failure(
        self,
        *,
        poll_error: OSError | None = None,
        wait_side_effect: list | None = None,
        terminate_error: OSError | None = None,
        kill_error: OSError | None = None,
    ) -> tuple[Mock, Mock, WorkerClient, list[warnings.WarningMessage]]:
        proc = Mock()
        proc.stdin = Mock()
        proc.stdout = Mock()
        proc.poll.return_value = None
        proc.wait.return_value = 0
        if poll_error is not None:
            proc.poll.side_effect = poll_error
        if wait_side_effect is not None:
            proc.wait.side_effect = wait_side_effect
        if terminate_error is not None:
            proc.terminate.side_effect = terminate_error
        if kill_error is not None:
            proc.kill.side_effect = kill_error
        reader = Mock()
        clients: list[WorkerClient] = []
        original = WorkerError("original readiness failure")

        def read_message(client: WorkerClient, timeout: float) -> dict:
            clients.append(client)
            raise original

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            with patch("rethlas_step5.protocol.subprocess.Popen", return_value=proc), patch(
                "rethlas_step5.protocol.threading.Thread", return_value=reader
            ), patch.object(WorkerClient, "_read_message", autospec=True, side_effect=read_message):
                with self.assertRaises(WorkerError) as caught:
                    WorkerClient()

        self.assertIs(caught.exception, original)
        self.assertEqual(len(clients), 1)
        self.assertIs(clients[0]._closed, True)
        proc.stdin.close.assert_called_once_with()
        proc.stdout.close.assert_called_once_with()
        reader.join.assert_called_once_with(timeout=5)
        return proc, reader, clients[0], list(caught_warnings)

    def test_poll_oserror_still_terminates_and_reaps_child(self) -> None:
        proc, _, _, caught_warnings = self.run_startup_failure(poll_error=OSError("poll failed"))
        proc.terminate.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=5)
        proc.kill.assert_not_called()
        self.assertEqual(caught_warnings, [])

    def test_wait_oserror_after_terminate_escalates_to_kill_and_reaps(self) -> None:
        proc, _, _, caught_warnings = self.run_startup_failure(
            wait_side_effect=[OSError("wait failed"), 0]
        )
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        self.assertEqual(proc.wait.call_count, 2)
        proc.wait.assert_any_call(timeout=5)
        self.assertEqual(caught_warnings, [])

    def test_repeated_wait_timeout_warns_when_child_cannot_be_reaped(self) -> None:
        proc, _, _, caught_warnings = self.run_startup_failure(
            wait_side_effect=[
                subprocess.TimeoutExpired("wsl.exe", 5),
                subprocess.TimeoutExpired("wsl.exe", 5),
            ]
        )
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        self.assertEqual(proc.wait.call_count, 2)
        self.assertEqual(len(caught_warnings), 1)
        self.assertIs(caught_warnings[0].category, RuntimeWarning)
        self.assertIn("could not be reaped", str(caught_warnings[0].message))

    def test_successful_cleanup_and_escalation_controls_do_not_warn(self) -> None:
        cases = (
            ("terminate_wait_success", None, None),
            ("terminate_error_kill_wait_success", OSError("terminate failed"), None),
            (
                "wait_timeout_kill_wait_success",
                None,
                [subprocess.TimeoutExpired("wsl.exe", 5), 0],
            ),
        )
        for name, terminate_error, wait_side_effect in cases:
            with self.subTest(case=name):
                proc, _, _, caught_warnings = self.run_startup_failure(
                    terminate_error=terminate_error,
                    wait_side_effect=wait_side_effect,
                )
                proc.terminate.assert_called_once_with()
                if terminate_error is not None or wait_side_effect is not None:
                    proc.kill.assert_called_once_with()
                else:
                    proc.kill.assert_not_called()
                self.assertEqual(proc.wait.call_count, 2 if wait_side_effect is not None else 1)
                self.assertEqual(caught_warnings, [])


if __name__ == "__main__":
    unittest.main()

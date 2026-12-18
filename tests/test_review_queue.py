from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rethlas_step5.dependencies import build_dependency_manifest, validate_dependency_manifest
from rethlas_step5.review_queue import ReviewQueue


def dependency_manifest(
    dependency_id: str = "V1_04",
    proof: str = "dependency proof",
    *,
    proposition: str | None = None,
    final_status: str = "approved",
) -> dict:
    proposition = proposition or f"{dependency_id}: precise truncated estimate"
    proposition_sha256 = hashlib.sha256(proposition.encode("utf-8")).hexdigest()
    proof_sha256 = hashlib.sha256(proof.encode("utf-8")).hexdigest()
    record = {
        "dependency_id": dependency_id,
        "version": "v1",
        "proposition": proposition,
        "proposition_sha256": proposition_sha256,
        "statement_sha256": proposition_sha256,
        "proof": proof,
        "proof_sha256": proof_sha256,
        "assumptions": ["A0"],
        "source": f"lemma_library/{dependency_id}.json",
        "run_dir": f"runs/paper_{dependency_id}/auto_R1",
        "review_status": "correct",
        "review_evidence": [
            {
                "source": f"runs/paper_{dependency_id}/auto_R1/verification_reports/actual_1.json",
                "proof_sha256": proof_sha256,
                "statement_sha256": proposition_sha256,
                "verdict": "correct",
            }
        ],
        "final_status": final_status,
        "final_proof_sha256": proof_sha256,
        "final_statement_sha256": proposition_sha256,
        "final_source": None if final_status in {"skipped_budget", "not_executed"} else f"runs/paper_{dependency_id}/auto_R1/final_review.json",
    }
    return build_dependency_manifest(
        problem_id="V6_01",
        body_calls=[{"dependency_id": dependency_id, "usage_locations": ["L1"], "satisfied_here": "here"}],
        evidence_index={dependency_id: [record]},
    )


class ReviewQueueTests(unittest.TestCase):
    def packet(self, proof="proof", dependency_hash="a" * 64):
        return {
            "problem_id": "V6_01",
            "problem_version": "v1",
            "original_statement": "P=>Q",
            "original_statement_sha256": hashlib.sha256(b"P=>Q").hexdigest(),
            "review_statement": "P=>Q",
            "review_statement_sha256": hashlib.sha256(b"P=>Q").hexdigest(),
            "final_statement": "P=>Q",
            "final_statement_sha256": hashlib.sha256(b"P=>Q").hexdigest(),
            "publication_scope": "candidate_only",
            "assumptions": [],
            "is_original_proven": False,
            "proof": proof,
            "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
            "dependency_manifest": dependency_manifest("V1_04", f"dependency proof {dependency_hash}"),
        }

    def queue(self, root: Path) -> ReviewQueue:
        record = dependency_manifest("V1_04", f"dependency proof {'a' * 64}")["dependencies"][0]["evidence"]
        return ReviewQueue(
            root,
            evidence_loader=lambda dependency_id: copy.deepcopy(record) if dependency_id == record["dependency_id"] else None,
        )

    def test_ready_packet_rejects_tampered_dependency_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            for field in ("statement_sha256", "review_evidence", "final_source", "missing_evidence"):
                with self.subTest(field=field):
                    packet = self.packet()
                    record = packet["dependency_manifest"]["dependencies"][0]["evidence"]
                    if field == "statement_sha256":
                        record[field] = "0" * 64
                    elif field == "review_evidence":
                        record[field][0]["statement_sha256"] = "0" * 64
                    elif field == "final_source":
                        record[field] = "../forged.json"
                    else:
                        packet["dependency_manifest"]["dependencies"][0]["evidence"] = None
                    with self.assertRaisesRegex(ValueError, "dependency_manifest"):
                        queue.add("V6_01", "ready_for_review", packet, stage="actual", verifier_version="v1", prompt_version="p1")
            self.assertEqual(queue.list(), [])

    def test_formal_categories_require_loader_for_final_approved_evidence(self) -> None:
        for category in ("ready_for_review", "conditional_review", "final_review_missing", "local_revision"):
            with self.subTest(category=category), tempfile.TemporaryDirectory() as tmp:
                queue = ReviewQueue(Path(tmp))
                with self.assertRaisesRegex(ValueError, "evidence_loader"):
                    queue.add("V6_01", category, self.packet(), stage="actual", verifier_version="v1", prompt_version="p1")
                self.assertEqual(queue.list(), [])

    def test_formal_categories_reject_invalid_dependency_manifest(self) -> None:
        for category in ("ready_for_review", "conditional_review", "final_review_missing", "local_revision"):
            with self.subTest(category=category), tempfile.TemporaryDirectory() as tmp:
                queue = self.queue(Path(tmp))
                packet = self.packet()
                packet["dependency_manifest"]["dependencies"][0]["evidence"]["proof_sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "dependency_manifest"):
                    queue.add("V6_01", category, packet, stage="actual", verifier_version="v1", prompt_version="p1")
                self.assertEqual(queue.list(), [])

    def test_ready_packet_requires_ready_for_final_review_exactly_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            packet = self.packet()
            for invalid in (False, 1, "true", None):
                with self.subTest(ready_for_final_review=invalid):
                    packet["dependency_manifest"]["ready_for_final_review"] = invalid
                    with self.assertRaisesRegex(ValueError, "ready_for_final_review"):
                        queue.add("V6_01", "ready_for_review", packet, stage="actual", verifier_version="v1", prompt_version="p1")
                    self.assertEqual(queue.list(), [])

    def test_non_ready_formal_categories_require_loader_and_accept_authenticated_evidence(self) -> None:
        for category in ("conditional_review", "final_review_missing", "local_revision"):
            with self.subTest(category=category), tempfile.TemporaryDirectory() as tmp:
                queue = ReviewQueue(Path(tmp))
                packet = self.packet()
                manifest = packet["dependency_manifest"]
                evidence = manifest["dependencies"][0]["evidence"]
                evidence["final_status"] = "skipped_budget"
                evidence["final_source"] = None
                evidence["final_proof_sha256"] = None
                evidence["final_statement_sha256"] = None
                manifest["dependencies"][0]["status"] = "reviewed_without_final"
                manifest["dependencies"][0]["issue"] = None
                manifest["issues"] = ["dependency V1_04 is reviewed_without_final"]
                manifest["ready_for_final_review"] = False
                manifest["ready_for_publication"] = False
                self.assertTrue(validate_dependency_manifest(manifest, allow_not_ready=True))
                with self.assertRaisesRegex(ValueError, "evidence_loader"):
                    queue.add("V6_01", category, packet, stage="actual", verifier_version="v1", prompt_version="p1")
                authenticated_queue = ReviewQueue(Path(tmp), evidence_loader=lambda dependency_id: json.loads(json.dumps(evidence)))
                item = authenticated_queue.add("V6_01", category, packet, stage="actual", verifier_version="v1", prompt_version="p1")
                self.assertEqual(item["category"], category)

    def test_ready_packet_requires_loader_for_non_approved_provenance_forgery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = ReviewQueue(Path(tmp))
            packet = self.packet()
            manifest = packet["dependency_manifest"]
            evidence = manifest["dependencies"][0]["evidence"]
            evidence["final_status"] = "skipped_budget"
            evidence["final_source"] = None
            manifest["dependencies"][0]["status"] = "reviewed_without_final"
            manifest["dependencies"][0]["issue"] = None
            manifest["issues"] = ["dependency V1_04 is reviewed_without_final"]
            manifest["ready_for_final_review"] = False
            manifest["ready_for_publication"] = False
            self.assertTrue(validate_dependency_manifest(manifest))
            with self.assertRaisesRegex(ValueError, "ready_for_final_review"):
                queue.add("V6_01", "ready_for_review", packet, stage="actual", verifier_version="v1", prompt_version="p1")
            self.assertEqual(queue.list(), [])

    def test_queue_is_idempotent_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = self.queue(root)
            first = queue.add(
                "V6_01",
                "ready_for_review",
                self.packet(),
                stage="actual",
                verifier_version="verifier-v1",
                prompt_version="prompt-v1",
            )
            reopened = self.queue(root)
            second = reopened.add(
                "V6_01",
                "ready_for_review",
                self.packet(),
                stage="actual",
                verifier_version="verifier-v1",
                prompt_version="prompt-v1",
            )
            self.assertEqual(first["stable_id"], second["stable_id"])
            self.assertEqual(len(reopened.list()), 1)
            self.assertFalse(reopened.state["auto_consumer"])

    def test_conflicting_dependency_evidence_stays_for_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            queue.add("V6_01", "partial", self.packet(), stage="actual", verifier_version="v1", prompt_version="p1")
            queue.add(
                "V6_01",
                "partial",
                self.packet(dependency_hash="d" * 64),
                stage="actual",
                verifier_version="v1",
                prompt_version="p1",
            )
            items = queue.list()
            self.assertEqual(len(items), 2)
            self.assertTrue(all(item["status"] == "needs_reconciliation" for item in items))

    def test_dedupe_key_covers_stage_verifier_and_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            ids = []
            for stage, verifier, prompt in (("actual", "v1", "p1"), ("final", "v1", "p1"), ("actual", "v2", "p1"), ("actual", "v1", "p2")):
                item = queue.add("V6_01", "ready_for_review", self.packet(), stage=stage, verifier_version=verifier, prompt_version=prompt)
                ids.append(item["stable_id"])
            self.assertEqual(len(set(ids)), 4)

    def test_dependency_hash_supports_manifest_evidence_object(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            packet = self.packet()
            record = copy.deepcopy(packet["dependency_manifest"]["dependencies"][0]["evidence"])
            packet["dependency_manifest"]["dependencies"][0]["evidence"] = record
            item = queue.add("V6_01", "ready_for_review", packet, stage="actual", verifier_version="v1", prompt_version="p1")
            self.assertEqual(item["dependency_evidence_sha256"], [record["proof_sha256"]])

    def test_ready_packet_requires_non_empty_proof_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            packet = self.packet()
            packet.pop("proof")
            with self.assertRaisesRegex(ValueError, "proof"):
                queue.add("V6_01", "ready_for_review", packet, stage="actual", verifier_version="v1", prompt_version="p1")

    def test_identity_includes_assumptions_and_statement_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            first = self.packet()
            first["assumptions"] = ["H1"]
            second = self.packet()
            second["assumptions"] = ["H2"]
            third = self.packet()
            third["assumptions"] = ["H1"]
            third["review_statement"] = "P=>R"
            third["review_statement_sha256"] = hashlib.sha256(b"P=>R").hexdigest()
            ids = [
                queue.add("V6_01", "ready_for_review", packet, stage="actual", verifier_version="v1", prompt_version="p1")["stable_id"]
                for packet in (first, second, third)
            ]
            self.assertEqual(len(set(ids)), 3)
            self.assertTrue(all(item["status"] == "pending" for item in queue.list()))

    def test_identity_covers_all_statement_hashes_assumptions_and_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            packets = [self.packet() for _ in range(6)]
            packets[0]["assumptions"] = ["H1"]
            packets[1]["original_statement"] = "P2=>Q"
            packets[1]["original_statement_sha256"] = hashlib.sha256(b"P2=>Q").hexdigest()
            packets[2]["review_statement"] = "P=>R"
            packets[2]["review_statement_sha256"] = hashlib.sha256(b"P=>R").hexdigest()
            packets[3]["final_statement"] = "P=>R"
            packets[3]["final_statement_sha256"] = hashlib.sha256(b"P=>R").hexdigest()
            packets[4]["publication_scope"] = "conditional_only"
            packets[5]["assumptions"] = ["H2"]
            ids = [
                queue.add("V6_01", "ready_for_review", packet, stage="actual", verifier_version="v1", prompt_version="p1")["stable_id"]
                for packet in packets
            ]
            self.assertEqual(len(set(ids)), 6)
            item = queue.list()[0]
            self.assertIn("original_statement_sha256", item)
            self.assertIn("review_statement_sha256", item)
            self.assertIn("final_statement_sha256", item)
            self.assertIn("publication_scope", item)
            self.assertIn("assumptions", item)

    def test_dependency_identity_covers_ids_hashes_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            packets = [self.packet() for _ in range(5)]
            packets[1]["dependency_manifest"] = dependency_manifest("V1_05", "dependency proof " + "a" * 64)
            packets[2]["dependency_manifest"] = dependency_manifest(
                "V1_04",
                "dependency proof " + "a" * 64,
                proposition="V1_04: alternate precise truncated estimate",
            )
            packets[3]["dependency_manifest"] = dependency_manifest("V1_04", "alternate dependency proof")
            packets[4]["dependency_manifest"] = dependency_manifest("V1_04", "dependency proof " + "a" * 64, final_status="skipped_budget")
            ids = [
                queue.add("V6_01", "partial", packet, stage="actual", verifier_version="v1", prompt_version="p1")["stable_id"]
                for packet in packets
            ]
            self.assertEqual(len(set(ids)), 5)
            self.assertTrue(all(item["status"] == "needs_reconciliation" for item in queue.list()))
            self.assertIn("dependency_identity", queue.list()[0])

    def test_dependency_identity_includes_dependencies_without_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            packets = [self.packet() for _ in range(3)]
            for packet in packets:
                packet["dependency_manifest"]["dependencies"][0]["evidence"] = []
            packets[1]["dependency_manifest"]["dependencies"][0]["dependency_id"] = "V1_05"
            packets[2]["dependency_manifest"]["dependencies"][0]["status"] = "missing"
            ids = [
                queue.add("V6_01", "partial", packet, stage="actual", verifier_version="v1", prompt_version="p1")["stable_id"]
                for packet in packets
            ]
            self.assertEqual(len(set(ids)), 3)
            self.assertEqual(
                {item["dependency_identity"][0]["dependency_id"] for item in queue.list()},
                {"V1_04", "V1_05"},
            )

    def test_ready_packet_requires_complete_conditional_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            for field in ("original_statement_sha256", "final_statement_sha256", "assumptions", "publication_scope", "is_original_proven"):
                with self.subTest(field=field):
                    packet = self.packet()
                    packet.pop(field)
                    with self.assertRaisesRegex(ValueError, field):
                        queue.add("V6_01", "ready_for_review", packet, stage="actual", verifier_version="v1", prompt_version="p1")

    def test_ready_packet_statement_hashes_match_statement_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            for field in ("original_statement_sha256", "review_statement_sha256", "final_statement_sha256"):
                with self.subTest(field=field):
                    packet = self.packet()
                    packet[field] = "d" * 64
                    with self.assertRaisesRegex(ValueError, "statement hash"):
                        queue.add("V6_01", "ready_for_review", packet, stage="actual", verifier_version="v1", prompt_version="p1")

    def test_partial_packet_cannot_be_queued_as_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = self.queue(Path(tmp))
            with self.assertRaises(ValueError):
                queue.add("V6_03", "ready_for_review", {"problem_id": "V6_03"}, stage="actual", verifier_version="v1", prompt_version="p1")
            item = queue.add(
                "V6_03",
                "partial",
                {"problem_id": "V6_03", "problem_version": "v1", "reason": "missing end marker"},
                stage="draft",
                verifier_version="v1",
                prompt_version="p1",
            )
            self.assertEqual(item["status"], "blocked")
            self.assertEqual(item["category"], "partial")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import copy
import hashlib
import unittest

from rethlas_step5.dependencies import (
    build_dependency_manifest,
    detect_cycles,
    downstream_impacts,
    render_dependency_markdown,
    validate_dependency_manifest,
)


def evidence(dependency_id: str, proof: str, *, final_status: str = "approved") -> dict:
    proposition = f"{dependency_id}: precise truncated estimate"
    proposition_sha256 = hashlib.sha256(proposition.encode("utf-8")).hexdigest()
    proof_sha256 = hashlib.sha256(proof.encode("utf-8")).hexdigest()
    return {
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


class DependencyManifestTests(unittest.TestCase):
    def test_manifest_renders_visible_evidence_and_rejects_tampering(self) -> None:
        record = evidence("V1_04", "The residual is bounded by C(r||u_t|| + X).")
        manifest = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[
                {
                    "dependency_id": "V1_04",
                    "usage_locations": ["Lemma 4"],
                    "satisfied_here": "v=v_n, r=r_n, y=x_n; r_n||u_t||_2->0 and X_n->0.",
                }
            ],
            evidence_index={"V1_04": [record]},
        )
        self.assertTrue(validate_dependency_manifest(manifest))
        rendered = render_dependency_markdown(manifest)
        self.assertIn("V1_04", rendered)
        self.assertIn("Lemma 4", rendered)
        self.assertIn("precise truncated estimate", rendered)
        self.assertIn(record["proof_sha256"], rendered)
        tampered = dict(record)
        tampered["proof_sha256"] = "0" * 64
        bad = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[{"dependency_id": "V1_04", "usage_locations": ["Lemma 4"], "satisfied_here": "here"}],
            evidence_index={"V1_04": [tampered]},
        )
        self.assertFalse(validate_dependency_manifest(bad))

    def test_statement_hash_tampering_marks_evidence_tampered(self) -> None:
        record = evidence("V1_04", "proof")
        manifest = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[{"dependency_id": "V1_04"}],
            evidence_index={"V1_04": [record]},
        )
        self.assertTrue(validate_dependency_manifest(manifest))
        record["statement_sha256"] = "0" * 64
        tampered = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[{"dependency_id": "V1_04"}],
            evidence_index={"V1_04": [record]},
        )
        self.assertEqual(tampered["dependencies"][0]["status"], "tampered")
        self.assertFalse(validate_dependency_manifest(tampered))

    def test_review_and_final_provenance_tampering_marks_evidence_tampered(self) -> None:
        for field in ("review_evidence", "final_source"):
            with self.subTest(field=field):
                record = evidence("V1_04", "proof")
                if field == "review_evidence":
                    record[field][0]["statement_sha256"] = "0" * 64
                else:
                    record[field] = "../forged.json"
                manifest = build_dependency_manifest(
                    problem_id="V6_01",
                    body_calls=[{"dependency_id": "V1_04"}],
                    evidence_index={"V1_04": [record]},
                )
                self.assertEqual(manifest["dependencies"][0]["status"], "tampered")
                self.assertFalse(validate_dependency_manifest(manifest))

    def test_approved_evidence_requires_final_proof_and_statement_hash_binding(self) -> None:
        for field in ("final_proof_sha256", "final_statement_sha256"):
            for operation in ("missing", "mismatched"):
                with self.subTest(field=field, operation=operation):
                    record = evidence("V1_04", "proof")
                    if operation == "missing":
                        record.pop(field)
                    else:
                        record[field] = "0" * 64
                    manifest = build_dependency_manifest(
                        problem_id="V6_01",
                        body_calls=[{"dependency_id": "V1_04"}],
                        evidence_index={"V1_04": [record]},
                    )
                    self.assertEqual(manifest["dependencies"][0]["status"], "tampered")
                    self.assertFalse(validate_dependency_manifest(manifest))

    def test_upstream_version_change_marks_only_downstream_for_recheck(self) -> None:
        graph = {"V6_01": ["V1_04"], "V7_01": ["V6_01"], "V1_04": []}
        self.assertEqual(downstream_impacts(graph, "V1_04"), ["V6_01", "V7_01"])
        old = evidence("V1_04", "old proof")
        new = evidence("V1_04", "new proof")
        new["version"] = "v2"
        manifest = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[
                {
                    "dependency_id": "V1_04",
                    "evidence_version": "v1",
                    "usage_locations": ["Lemma 4"],
                    "satisfied_here": "here",
                }
            ],
            evidence_index={"V1_04": [old, new]},
        )
        self.assertTrue(validate_dependency_manifest(manifest))
        changed = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[
                {
                    "dependency_id": "V1_04",
                    "evidence_version": "v1",
                    "usage_locations": ["Lemma 4"],
                    "satisfied_here": "here",
                }
            ],
            evidence_index={"V1_04": [new]},
        )
        self.assertFalse(validate_dependency_manifest(changed))

    def test_validator_recomputes_status_graph_and_readiness(self) -> None:
        record = evidence("V1_04", "proof", final_status="skipped_budget")
        manifest = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[{"dependency_id": "V1_04", "usage_locations": ["L1"], "satisfied_here": "here"}],
            evidence_index={"V1_04": [record]},
        )
        self.assertTrue(validate_dependency_manifest(manifest))
        tampered = copy.deepcopy(manifest)
        tampered["dependencies"][0]["status"] = "verified"
        tampered["ready_for_publication"] = True
        self.assertFalse(validate_dependency_manifest(tampered))
        tampered = copy.deepcopy(manifest)
        tampered["graph"] = {"V6_01": [], "EXTRA": []}
        self.assertFalse(validate_dependency_manifest(tampered))
        tampered = copy.deepcopy(manifest)
        tampered["ready_for_final_review"] = True
        self.assertFalse(validate_dependency_manifest(tampered))

    def test_packet_suggested_dependency_participates_in_readiness(self) -> None:
        record = evidence("V1_04", "proof")
        manifest = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[],
            evidence_index={"V1_04": [record]},
            packet_suggested=["V1_04"],
        )
        self.assertEqual([item["dependency_id"] for item in manifest["dependencies"]], ["V1_04"])
        self.assertEqual(manifest["dependencies"][0]["status"], "verified")
        self.assertTrue(manifest["ready_for_final_review"])
        self.assertTrue(validate_dependency_manifest(manifest))

    def test_packet_suggested_missing_dependency_blocks_readiness(self) -> None:
        manifest = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[],
            evidence_index={},
            packet_suggested=["V1_04"],
        )
        self.assertEqual([item["dependency_id"] for item in manifest["dependencies"]], ["V1_04"])
        self.assertEqual(manifest["dependencies"][0]["status"], "missing")
        self.assertFalse(manifest["ready_for_final_review"])
        self.assertFalse(validate_dependency_manifest(manifest))

    def test_packet_suggested_prose_is_preserved_without_becoming_a_dependency_id(self) -> None:
        prose = "Sobolev, Hölder, and the standard compactness arguments."
        manifest = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[],
            evidence_index={},
            packet_suggested=[prose],
        )
        self.assertEqual(manifest["packet_suggested"], [prose])
        self.assertEqual(manifest["dependencies"], [])
        self.assertTrue(validate_dependency_manifest(manifest))

    def test_validator_rejects_packet_suggested_only_forgery(self) -> None:
        manifest = build_dependency_manifest(problem_id="V6_01", body_calls=[], evidence_index={})
        manifest["packet_suggested"] = ["V1_04"]
        self.assertFalse(validate_dependency_manifest(manifest))

    def test_manifest_rejects_unsafe_problem_and_dependency_ids(self) -> None:
        with self.assertRaises(ValueError):
            build_dependency_manifest(problem_id="../V6_01", body_calls=[], evidence_index={})
        with self.assertRaises(ValueError):
            build_dependency_manifest(problem_id="V6_01", body_calls=[{"dependency_id": "../V1_04"}], evidence_index={})
        manifest = build_dependency_manifest(problem_id="V6_01", body_calls=[], evidence_index={})
        manifest["problem_id"] = "../V6_01"
        self.assertFalse(validate_dependency_manifest(manifest))

    def test_manifest_rejects_evidence_record_for_a_different_dependency_id(self) -> None:
        record = evidence("V1_05", "proof")
        manifest = build_dependency_manifest(
            problem_id="V6_01",
            body_calls=[{"dependency_id": "V1_04", "usage_locations": ["L1"], "satisfied_here": "here"}],
            evidence_index={"V1_04": [record]},
        )
        self.assertEqual(manifest["dependencies"][0]["status"], "tampered")
        self.assertFalse(validate_dependency_manifest(manifest))

    def test_missing_evidence_and_cycles_block_reuse(self) -> None:
        missing = build_dependency_manifest(
            problem_id="P",
            body_calls=[{"dependency_id": "V1_04", "usage_locations": ["L1"], "satisfied_here": "here"}],
            evidence_index={},
        )
        self.assertFalse(validate_dependency_manifest(missing))
        self.assertEqual(detect_cycles({"A": ["B"], "B": ["A"]}), [["A", "B", "A"]])


if __name__ == "__main__":
    unittest.main()

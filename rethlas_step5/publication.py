from __future__ import annotations

import re
from typing import Any, Dict, List

from .acceptance import strict_verification_pass
from .final_review import final_review_admission_errors


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _valid_identity_hash(value: Any) -> bool:
    return type(value) is str and _SHA256.fullmatch(value) is not None


def strict_publication_gate(
    *,
    verification: Dict[str, Any],
    final_review: Dict[str, Any] | None,
    final_review_proof_sha256: str | None,
    final_review_statement_sha256: str | None,
    current_proof_sha256: str,
    current_statement_sha256: str,
    proof_status: str = "unconditional",
    is_original_claim: bool = True,
    negative_control_executed: bool = False,
    negative_control_rejected: bool = False,
    simulated: bool = False,
) -> List[str]:
    reasons: List[str] = []
    boolean_flags = {
        "negative_control_executed": negative_control_executed,
        "negative_control_rejected": negative_control_rejected,
        "is_original_claim": is_original_claim,
        "simulated": simulated,
    }
    for field, value in boolean_flags.items():
        if type(value) is not bool:
            reasons.append(f"{field} must be a boolean")
    identity_hashes = {
        "current_proof_sha256": current_proof_sha256,
        "current_statement_sha256": current_statement_sha256,
        "final_review_proof_sha256": final_review_proof_sha256,
        "final_review_statement_sha256": final_review_statement_sha256,
    }
    if isinstance(verification, dict):
        identity_hashes.update(
            {
                "verification.proof_sha256": verification.get("proof_sha256"),
                "verification.statement_sha256": verification.get("statement_sha256"),
            }
        )
    for field, value in identity_hashes.items():
        if not _valid_identity_hash(value):
            reasons.append(f"{field} must be a lowercase 64-character SHA-256 hash")
    if simulated is True or (isinstance(final_review, dict) and final_review.get("simulated") is True):
        reasons.append("simulated review cannot authorize publication")
    if not strict_verification_pass(verification):
        reasons.append("strict verification failed or required errors/gaps fields are missing")
    if isinstance(verification, dict):
        if _valid_identity_hash(verification.get("proof_sha256")) and _valid_identity_hash(current_proof_sha256) and verification.get("proof_sha256") != current_proof_sha256:
            reasons.append("verification belongs to an old or different proof version")
        if _valid_identity_hash(verification.get("statement_sha256")) and _valid_identity_hash(current_statement_sha256) and verification.get("statement_sha256") != current_statement_sha256:
            reasons.append("verification belongs to an old or different statement version")
    else:
        reasons.append("verification must be an object")
    if not isinstance(final_review, dict):
        reasons.append("independent final review is missing, skipped, or budget-blocked")
    else:
        reasons.extend(final_review_admission_errors(final_review))
        if _valid_identity_hash(final_review_proof_sha256) and _valid_identity_hash(current_proof_sha256) and final_review_proof_sha256 != current_proof_sha256:
            reasons.append("final review belongs to an old or different proof version")
        if _valid_identity_hash(final_review_statement_sha256) and _valid_identity_hash(current_statement_sha256) and final_review_statement_sha256 != current_statement_sha256:
            reasons.append("final review belongs to an old or different statement version")
    if type(proof_status) is not str or proof_status not in ("unconditional", "conditional"):
        reasons.append("invalid proof status")
    if proof_status == "conditional" and is_original_claim is True:
        reasons.append("conditional result cannot publish as the original unconditional claim")
    if negative_control_executed is not True:
        reasons.append("negative control was not executed")
    if negative_control_rejected is not True:
        reasons.append("negative control was not rejected")
    return reasons

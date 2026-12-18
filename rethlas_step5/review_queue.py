from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List

from .dependencies import validate_dependency_manifest


SCHEMA_VERSION = 1
FORMAL_REVIEW_CATEGORIES = {"ready_for_review", "conditional_review", "final_review_missing", "local_revision"}
ALLOWED_CATEGORIES = FORMAL_REVIEW_CATEGORIES | {
    "partial",
    "missing_evidence",
    "technical_unknown",
    "suspected_cycle",
    "new_derivation",
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _dependency_hashes(packet: Dict[str, Any]) -> List[str]:
    manifest = packet.get("dependency_manifest") if isinstance(packet.get("dependency_manifest"), dict) else {}
    hashes: List[str] = []
    for dependency in manifest.get("dependencies", []):
        if not isinstance(dependency, dict):
            continue
        evidence = dependency.get("evidence", [])
        if isinstance(evidence, dict):
            evidence = [evidence]
        for record in evidence if isinstance(evidence, list) else []:
            if isinstance(record, dict) and record.get("proof_sha256"):
                hashes.append(str(record["proof_sha256"]))
    return sorted(hashes)


def _dependency_identity(packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    manifest = packet.get("dependency_manifest") if isinstance(packet.get("dependency_manifest"), dict) else {}
    identity: List[Dict[str, Any]] = []
    for dependency in manifest.get("dependencies", []):
        if not isinstance(dependency, dict):
            continue
        evidence = dependency.get("evidence", [])
        if isinstance(evidence, dict):
            evidence = [evidence]
        records = [record for record in evidence if isinstance(record, dict)] if isinstance(evidence, list) else []
        if not records:
            identity.append(
                {
                    "dependency_id": dependency.get("dependency_id"),
                    "proof_sha256": None,
                    "proposition_sha256": None,
                    "statement_sha256": None,
                    "status": dependency.get("status"),
                    "review_status": None,
                    "final_status": None,
                }
            )
            continue
        for record in records:
            proposition_sha256 = record.get("proposition_sha256") or record.get("statement_sha256")
            identity.append(
                {
                    "dependency_id": dependency.get("dependency_id"),
                    "proof_sha256": record.get("proof_sha256"),
                    "proposition_sha256": proposition_sha256,
                    "statement_sha256": record.get("statement_sha256") or proposition_sha256,
                    "status": dependency.get("status"),
                    "review_status": record.get("review_status"),
                    "final_status": record.get("final_status"),
                }
            )
    return sorted(identity, key=lambda value: _canonical(value))


class ReviewQueue:
    """Persistent local queue. It deliberately has no automatic consumer."""

    def __init__(self, root: Path, *, evidence_loader: Callable[[str], Dict[str, Any] | None] | None = None) -> None:
        self.root = Path(root)
        self.evidence_loader = evidence_loader
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "review_queue.json"
        if self.path.is_file():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
            if self.state.get("auto_consumer") is not False:
                raise ValueError("review queue must remain without an automatic consumer")
            return
        self.state = {"schema_version": SCHEMA_VERSION, "auto_consumer": False, "items": []}
        self.save()

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def list(self, category: str | None = None) -> List[Dict[str, Any]]:
        items = self.state["items"]
        if category is not None:
            items = [item for item in items if item["category"] == category]
        return copy.deepcopy(items)

    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for item in self.state["items"]:
            counts[item["category"]] = counts.get(item["category"], 0) + 1
        return {"total": len(self.state["items"]), "by_category": dict(sorted(counts.items())), "auto_consumer": False}

    def _authenticate_formal_evidence(self, packet: Dict[str, Any]) -> None:
        dependencies = packet["dependency_manifest"]["dependencies"]
        if not dependencies:
            return
        if self.evidence_loader is None:
            raise ValueError(f"{packet.get('category', 'formal-review')} packet with dependencies requires an evidence_loader")
        for dependency in dependencies:
            dependency_id = dependency["dependency_id"]
            try:
                authenticated = self.evidence_loader(dependency_id)
            except Exception as exc:
                raise ValueError(f"cannot authenticate dependency evidence for {dependency_id}: {exc}") from exc
            if authenticated is not None and not isinstance(authenticated, dict):
                raise ValueError(f"authenticated dependency evidence for {dependency_id} must be an object or None")
            record = dependency.get("evidence")
            if isinstance(record, dict):
                if authenticated != record:
                    raise ValueError(f"dependency evidence for {dependency_id} does not match the authenticated historical source")
            elif authenticated is not None:
                raise ValueError(f"missing dependency evidence for {dependency_id} conflicts with the authenticated historical source")

    @staticmethod
    def _identity(packet: Dict[str, Any], stage: str, verifier_version: str, prompt_version: str, *, include_dependencies: bool) -> Dict[str, Any]:
        identity = {
            "problem_id": packet.get("problem_id"),
            "problem_version": packet.get("problem_version") or packet.get("original_statement_sha256"),
            "original_statement_sha256": packet.get("original_statement_sha256"),
            "statement_sha256": packet.get("review_statement_sha256") or packet.get("original_statement_sha256"),
            "review_statement_sha256": packet.get("review_statement_sha256") or packet.get("original_statement_sha256"),
            "final_statement_sha256": packet.get("final_statement_sha256") or packet.get("review_statement_sha256") or packet.get("original_statement_sha256"),
            "assumptions": packet.get("assumptions", []),
            "assumptions_sha256": _sha256_text(_canonical(packet.get("assumptions", []))),
            "publication_scope": packet.get("publication_scope"),
            "proof_sha256": packet.get("proof_sha256"),
            "stage": stage,
            "verifier_version": verifier_version,
            "prompt_version": prompt_version,
        }
        if include_dependencies:
            identity["dependency_evidence_sha256"] = _dependency_hashes(packet)
            identity["dependency_identity"] = _dependency_identity(packet)
        return identity

    def add(
        self,
        problem_id: str,
        category: str,
        packet: Dict[str, Any],
        *,
        stage: str,
        verifier_version: str,
        prompt_version: str,
        reason: str = "",
        source: str | None = None,
    ) -> Dict[str, Any]:
        if not isinstance(packet, dict):
            raise ValueError("packet must be an object")
        if not isinstance(problem_id, str) or not problem_id.strip():
            raise ValueError("problem_id must be a non-empty string")
        if packet.get("problem_id") != problem_id:
            raise ValueError("packet problem_id does not match the required problem_id")
        if category not in ALLOWED_CATEGORIES:
            raise ValueError(f"unsupported review category: {category}")
        packet = copy.deepcopy(packet)
        if category in FORMAL_REVIEW_CATEGORIES:
            manifest = packet.get("dependency_manifest")
            if not isinstance(manifest, dict):
                raise ValueError(f"{category} packet dependency_manifest must be an object")
            if manifest.get("problem_id") != problem_id:
                raise ValueError(f"{category} packet dependency_manifest problem_id does not match")
            if category == "ready_for_review" and manifest.get("ready_for_final_review") is not True:
                raise ValueError("ready_for_review packet dependency_manifest.ready_for_final_review must be true")
            if not validate_dependency_manifest(manifest, allow_not_ready=True):
                raise ValueError(f"{category} packet dependency_manifest is invalid")
            self._authenticate_formal_evidence(packet)
        if category == "ready_for_review":
            required = (
                "problem_version",
                "original_statement",
                "original_statement_sha256",
                "review_statement",
                "review_statement_sha256",
                "final_statement",
                "final_statement_sha256",
                "publication_scope",
                "proof",
                "proof_sha256",
                "dependency_manifest",
            )
            missing = [key for key in required if key not in packet or packet[key] is None or packet[key] == ""]
            if missing:
                raise ValueError("ready_for_review packet missing: " + ", ".join(missing))
            if "assumptions" not in packet or not isinstance(packet["assumptions"], list):
                raise ValueError("ready_for_review packet assumptions must be a list")
            if "is_original_proven" not in packet or not isinstance(packet["is_original_proven"], bool):
                raise ValueError("ready_for_review packet is_original_proven must be boolean")
            if not isinstance(packet["dependency_manifest"], dict):
                raise ValueError("ready_for_review packet dependency_manifest must be an object")
            for statement_field, hash_field in (
                ("original_statement", "original_statement_sha256"),
                ("review_statement", "review_statement_sha256"),
                ("final_statement", "final_statement_sha256"),
            ):
                if not isinstance(packet[statement_field], str) or not packet[statement_field].strip():
                    raise ValueError(f"ready_for_review packet {statement_field} must be non-empty text")
                if _sha256_text(packet[statement_field]) != packet[hash_field]:
                    raise ValueError(f"ready_for_review packet {hash_field} statement hash does not match text")
            if not isinstance(packet["proof"], str) or not packet["proof"].strip():
                raise ValueError("ready_for_review packet proof must be non-empty text")
            if _sha256_text(packet["proof"]) != packet["proof_sha256"]:
                raise ValueError("ready_for_review packet proof hash does not match proof text")
        identity = self._identity(packet, stage, verifier_version, prompt_version, include_dependencies=True)
        dedupe_key = _sha256_text(_canonical(identity))
        existing = next((item for item in self.state["items"] if item["dedupe_key"] == dedupe_key), None)
        if existing is not None:
            return copy.deepcopy(existing)
        base_identity = self._identity(packet, stage, verifier_version, prompt_version, include_dependencies=False)
        base_key = _sha256_text(_canonical(base_identity))
        conflicts = [item for item in self.state["items"] if item["conflict_key"] == base_key and item["dedupe_key"] != dedupe_key]
        blocked_categories = {"partial", "missing_evidence", "technical_unknown", "suspected_cycle"}
        item = {
            "stable_id": f"{problem_id}__{stage}__{dedupe_key[:12]}",
            "problem_id": problem_id,
            "category": category,
            "status": "needs_reconciliation" if conflicts else ("blocked" if category in blocked_categories else "pending"),
            "stage": stage,
            "verifier_version": verifier_version,
            "prompt_version": prompt_version,
            "problem_version": packet.get("problem_version") or packet.get("original_statement_sha256"),
            "original_statement_sha256": packet.get("original_statement_sha256"),
            "statement_sha256": packet.get("review_statement_sha256") or packet.get("original_statement_sha256"),
            "review_statement_sha256": packet.get("review_statement_sha256") or packet.get("original_statement_sha256"),
            "final_statement_sha256": packet.get("final_statement_sha256") or packet.get("review_statement_sha256") or packet.get("original_statement_sha256"),
            "assumptions": copy.deepcopy(packet.get("assumptions", [])),
            "assumptions_sha256": _sha256_text(_canonical(packet.get("assumptions", []))),
            "publication_scope": packet.get("publication_scope"),
            "proof_sha256": packet.get("proof_sha256"),
            "dependency_evidence_sha256": _dependency_hashes(packet),
            "dependency_identity": _dependency_identity(packet),
            "dedupe_key": dedupe_key,
            "conflict_key": base_key,
            "reason": reason,
            "source": source,
            "packet": packet,
            "auto_consumer": False,
        }
        self.state["items"].append(item)
        if conflicts:
            for conflict in conflicts:
                conflict["status"] = "needs_reconciliation"
                conflict["reason"] = "dependency evidence conflicts with another queued packet"
        self.state["items"].sort(key=lambda value: (value["problem_id"], value["stage"], value["stable_id"]))
        self.save()
        return copy.deepcopy(item)

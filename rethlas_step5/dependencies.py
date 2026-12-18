from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Dict, List

from .paths import validate_path_component


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_cycles(graph: Dict[str, List[str]]) -> List[List[str]]:
    cycles: List[List[str]] = []
    visited: set[str] = set()
    active: List[str] = []

    def visit(node: str) -> None:
        if node in active:
            start = active.index(node)
            cycles.append(active[start:] + [node])
            return
        if node in visited:
            return
        active.append(node)
        for child in sorted(graph.get(node, [])):
            visit(child)
        active.pop()
        visited.add(node)

    for node in sorted(graph):
        visit(node)
    unique = []
    seen = set()
    for cycle in cycles:
        key = tuple(cycle)
        if key not in seen:
            seen.add(key)
            unique.append(cycle)
    return unique


def _relative_source(value: Any) -> bool:
    if not isinstance(value, str) or not value or value != value.strip():
        return False
    if any(ord(character) < 32 or 0x7F <= ord(character) <= 0x9F for character in value):
        return False
    if any(unicodedata.category(character) == "Cf" for character in value):
        return False
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized) or ":" in normalized:
        return False
    parts = normalized.split("/")
    return all(part not in {"", ".", ".."} and part == part.strip() and not part.endswith((".", " ")) for part in parts)


_DEPENDENCY_TOKEN = re.compile(r"^[A-Za-z0-9._-]+$")
_WINDOWS_PATH_SEGMENT = re.compile(r"^[A-Za-z0-9 _().\[\]-]+$")
_WINDOWS_INVALID = re.compile(r'[<>:"|?*]')
_AND_OR = re.compile(r"\band\s*/\s*or\b", re.IGNORECASE)
_WINDOWS_RESERVED_DEVICES = {"CON", "PRN", "AUX", "NUL", "CLOCK$", "CONIN$", "CONOUT$"}
_WINDOWS_RESERVED_DEVICES.update(f"{prefix}{index}" for prefix in ("COM", "LPT") for index in "123456789¹²³")


def _windows_reserved_device(value: str) -> bool:
    device = value.split(".", 1)[0].rstrip(" ").upper()
    return device in _WINDOWS_RESERVED_DEVICES


_HISTORICAL_AMBIGUOUS_PROSE = frozenset(
    {
        "B Lemma 2.21: finite fixed orthogonal stationary-profile decomposition with strong dot H^1 remainder for a PS sequence",
        "B Lemma 3.8: transfer to the mother-ball proximity functional under vanishing large-ball remainder and vanishing annular X-energy",
        "Critical Sobolev inequality with q=p+1=2d/(d-2), Hölder's inequality, and scaling of cutoff derivatives.",
        r"Dirichlet 积分对 B_n、H_{i,n} 与 B_n\H_{i,n} 的可加性",
        "H_gap: the assumed conclusion of V5_02 for the fixed collision c, giving a positive lower bound uniform over intermediate times and empty configurations.",
        "H_len: the assumed conclusion of V5_03 for the fixed collision c and eta = eta_c, giving a uniform positive length coefficient for every eligible nonempty configuration.",
        "Hölder 不等式，指数满足 1/q+1/2+1/d=1。",
        "Standard distributional product rule, integration by parts, and continuity of F from L^q to L^(q/p).",
        "V2_01: critical parabolic rescaling and exact dissipation invariance",
        "V5_01, unconditional: ball-uniform continuity of the proximity function, the last-good-time conclusion, and existence of an admissible configuration of cost at most 2 epsilon.",
    }
)


def _path_like_dependency_declaration(value: str) -> bool:
    if any(
        ord(character) < 32
        or 0x7F <= ord(character) <= 0x9F
        or unicodedata.category(character) == "Cf"
        for character in value
    ):
        return True
    if any(character.isspace() and ord(character) > 127 for character in value):
        return True
    # These exact immutable-history prose declarations contain mathematical
    # slashes, LaTeX backslashes, or colons. Unknown ambiguous forms fail closed.
    if value in _HISTORICAL_AMBIGUOUS_PROSE:
        return False
    normalized = "".join(" " if character.isspace() else character for character in value)
    stripped = normalized.strip()
    if not stripped:
        return False
    if _windows_reserved_device(stripped):
        return True
    if _WINDOWS_PATH_SEGMENT.fullmatch(stripped):
        # Filename-shaped declarations such as "V1_04 copy" and the known
        # Windows directory names and copy-suffixed dependency filenames are
        # not prose. Do not reject every multi-word phrase; ordinary prose
        # remains valid unless it starts with a path-shaped component.
        tokens = stripped.split()
        dependency_shaped = bool(re.match(r"^[Vv]\d+_\d+(?:\s|$)", stripped))
        program_files_shaped = bool(re.match(r"(?i)^Program Files(?:\s|$|\.+$)", stripped))
        if dependency_shaped or program_files_shaped or any(character in "()[]" for character in stripped):
            return True
    normalized = stripped.replace("\\", "/")
    if stripped.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", stripped):
        return True
    compact = re.sub(r"\s*/\s*", "/", normalized)
    # The conjunction itself is prose, but it must not hide adjacent path syntax.
    path_text = _AND_OR.sub("and_or", compact)
    if "/" in path_text or ":" in path_text:
        return True
    if _DEPENDENCY_TOKEN.fullmatch(stripped):
        if stripped != value:
            return True
        try:
            validate_path_component(stripped, "dependency_id")
        except ValueError:
            return True
    if re.fullmatch(r"[A-Za-z0-9._-]+[ .]+", stripped):
        return True
    if not re.search(r"\s", stripped) and _WINDOWS_INVALID.search(stripped) is not None:
        return True
    return False


def suggested_dependency_ids(values: List[str] | None, *, field: str = "packet_suggested") -> List[str]:
    if values is None:
        return []
    if not isinstance(values, list) or not all(isinstance(item, str) and item.strip() for item in values):
        raise ValueError(f"{field} must be a list of non-empty strings")
    dependency_ids: List[str] = []
    for value in values:
        try:
            dependency_ids.append(validate_path_component(value, "dependency_id"))
        except ValueError:
            if _path_like_dependency_declaration(value):
                raise ValueError(f"{field} dependency_id must be a strict path component")
            # Historical packet_suggested entries are free-form prose; only strict
            # component-shaped entries denote reusable dependency IDs.
    return dependency_ids


def _provenance_consistent(record: Dict[str, Any], statement_sha256: str) -> bool:
    if not _relative_source(record.get("source")):
        return False
    review_status = record.get("review_status")
    review_evidence = record.get("review_evidence")
    if review_status not in {"correct", "not_reviewed"} or not isinstance(review_evidence, list):
        return False
    if review_status == "correct":
        if not review_evidence:
            return False
        for item in review_evidence:
            if not isinstance(item, dict) or not _relative_source(item.get("source")):
                return False
            if item.get("proof_sha256") != record.get("proof_sha256") or item.get("statement_sha256") != statement_sha256:
                return False
            if item.get("verdict") != "correct":
                return False
    elif review_evidence:
        return False
    if "final_source" not in record:
        return False
    final_status = record.get("final_status")
    final_source = record.get("final_source")
    if final_status == "approved":
        return (
            review_status == "correct"
            and _relative_source(final_source)
            and record.get("final_proof_sha256") == record.get("proof_sha256")
            and record.get("final_statement_sha256") == statement_sha256
        )
    if final_status in {"skipped_budget", "not_executed"}:
        return final_source is None
    if final_status in {"rejected", "stale", "unbound"}:
        return _relative_source(final_source)
    return False


def _select_evidence(call: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"status": "missing", "record": None, "issue": "no evidence record"}
    selected = records
    version = call.get("evidence_version")
    proof_sha256 = call.get("evidence_proof_sha256")
    if version is not None:
        selected = [record for record in records if record.get("version") == version]
    if proof_sha256 is not None:
        selected = [record for record in selected if record.get("proof_sha256") == proof_sha256]
    if len(selected) != 1:
        return {
            "status": "ambiguous",
            "record": None,
            "issue": f"expected one evidence record after selection, found {len(selected)}",
        }
    return {"status": "selected", "record": selected[0], "issue": None}


def build_dependency_manifest(
    *,
    problem_id: str,
    body_calls: List[Dict[str, Any]],
    evidence_index: Dict[str, List[Dict[str, Any]]],
    packet_suggested: List[str] | None = None,
    original_assumptions: List[str] | None = None,
    extra_assumptions: List[str] | None = None,
) -> Dict[str, Any]:
    validate_path_component(problem_id, "problem_id")
    suggested = [] if packet_suggested is None else packet_suggested
    suggested_ids = suggested_dependency_ids(suggested)
    calls = list(body_calls)
    seen = {call.get("dependency_id") for call in calls if isinstance(call, dict)}
    for dependency_id in suggested_ids:
        if dependency_id in seen:
            continue
        calls.append(
            {
                "dependency_id": dependency_id,
                "usage_locations": ["packet suggested"],
                "satisfied_here": "packet-suggested dependency; applicability must be rechecked before formal review",
            }
        )
        seen.add(dependency_id)
    dependencies: List[Dict[str, Any]] = []
    for call in calls:
        dependency_id = call.get("dependency_id")
        if not isinstance(dependency_id, str) or not dependency_id.strip():
            raise ValueError("dependency_id must be a non-empty string")
        dependency_id = validate_path_component(dependency_id, "dependency_id")
        selection = _select_evidence(call, evidence_index.get(dependency_id, []))
        record = selection["record"]
        status = selection["status"]
        if record is not None:
            proof = record.get("proof")
            proposition = record.get("proposition")
            if record.get("dependency_id") != dependency_id:
                status = "tampered"
            elif not isinstance(proof, str) or not proof.strip() or record.get("proof_sha256") != _sha256(proof):
                status = "tampered"
            elif not isinstance(proposition, str) or not proposition.strip() or record.get("proposition_sha256") != _sha256(proposition):
                status = "tampered"
            elif record.get("statement_sha256") != record.get("proposition_sha256"):
                status = "tampered"
            elif not _provenance_consistent(record, record["proposition_sha256"]):
                status = "tampered"
            elif record.get("review_status") != "correct":
                status = "unreviewed"
            elif record.get("final_status") == "approved":
                status = "verified"
            elif record.get("final_status") == "skipped_budget":
                status = "reviewed_without_final"
            else:
                status = "final_not_approved"
        dependencies.append(
            {
                "dependency_id": dependency_id,
                "usage_locations": call.get("usage_locations", []),
                "satisfied_here": call.get("satisfied_here", ""),
                "evidence_version": call.get("evidence_version"),
                "status": status,
                "issue": selection["issue"],
                "evidence": record,
            }
        )
    graph = {problem_id: [item["dependency_id"] for item in dependencies]}
    for dependency_id in list(graph[problem_id]):
        graph.setdefault(dependency_id, [])
    cycles = detect_cycles(graph)
    issues = [item["issue"] for item in dependencies if item["issue"]]
    issues.extend(f"dependency {item['dependency_id']} is {item['status']}" for item in dependencies if item["status"] != "verified")
    if cycles:
        issues.append(f"dependency cycle detected: {cycles}")
    return {
        "problem_id": problem_id,
        "packet_suggested": packet_suggested or [],
        "original_assumptions": original_assumptions or [],
        "extra_assumptions": extra_assumptions or [],
        "dependencies": dependencies,
        "graph": graph,
        "cycles": cycles,
        "issues": issues,
        "ready_for_final_review": not issues,
        "ready_for_publication": not issues and all(item["status"] == "verified" for item in dependencies),
    }


def validate_dependency_manifest(manifest: Dict[str, Any], *, allow_not_ready: bool = False) -> bool:
    if type(allow_not_ready) is not bool:
        return False
    if not isinstance(manifest, dict):
        return False
    dependencies = manifest.get("dependencies")
    if not isinstance(dependencies, list):
        return False
    body_calls: List[Dict[str, Any]] = []
    evidence_index: Dict[str, List[Dict[str, Any]]] = {}
    for item in dependencies:
        if not isinstance(item, dict):
            return False
        dependency_id = item.get("dependency_id")
        try:
            validate_path_component(dependency_id, "dependency_id")
        except ValueError:
            return False
        record = item.get("evidence")
        if isinstance(record, dict):
            evidence_index[dependency_id] = [record]
        body_calls.append(
            {
                "dependency_id": dependency_id,
                "evidence_version": item.get("evidence_version"),
                "usage_locations": item.get("usage_locations", []),
                "satisfied_here": item.get("satisfied_here", ""),
            }
        )
    try:
        expected = build_dependency_manifest(
            problem_id=manifest.get("problem_id"),
            body_calls=body_calls,
            evidence_index=evidence_index,
            packet_suggested=manifest.get("packet_suggested", []),
            original_assumptions=manifest.get("original_assumptions", []),
            extra_assumptions=manifest.get("extra_assumptions", []),
        )
    except (TypeError, ValueError):
        return False
    allowed_statuses = {"verified", "reviewed_without_final"}
    if allow_not_ready:
        allowed_statuses.update({"missing", "unreviewed", "final_not_approved", "tampered"})
    if expected["cycles"] or any(item["status"] not in allowed_statuses for item in expected["dependencies"]):
        return False
    readiness_fields = {"ready_for_final_review", "ready_for_publication"}
    for key in (
        "problem_id",
        "packet_suggested",
        "original_assumptions",
        "extra_assumptions",
        "dependencies",
        "graph",
        "cycles",
        "issues",
        "ready_for_final_review",
        "ready_for_publication",
    ):
        if key in readiness_fields and type(manifest.get(key)) is not bool:
            return False
        if manifest.get(key) != expected[key]:
            return False
    return True


def render_dependency_markdown(manifest: Dict[str, Any]) -> str:
    lines = [
        f"# 依赖清单：{manifest.get('problem_id', '')}",
        "",
        "## 题包建议依赖",
        json.dumps(manifest.get("packet_suggested", []), ensure_ascii=False),
        "",
        "## 原题自带前提",
        json.dumps(manifest.get("original_assumptions", []), ensure_ascii=False),
        "",
        "## 新增前提",
        json.dumps(manifest.get("extra_assumptions", []), ensure_ascii=False),
        "",
        "## 正文实际调用",
    ]
    for item in manifest.get("dependencies", []):
        record = item.get("evidence") or {}
        lines.extend(
            [
                "",
                f"### {item['dependency_id']}",
                f"- 使用位置：{json.dumps(item.get('usage_locations', []), ensure_ascii=False)}",
                f"- 此处满足方式：{item.get('satisfied_here', '')}",
                f"- 状态：{item.get('status')}",
                f"- 前置命题：{record.get('proposition', '')}",
                f"- 命题哈希：{record.get('proposition_sha256', '')}",
                f"- 证明哈希：{record.get('proof_sha256', '')}",
                f"- 审查：{record.get('review_status', '')}；终审：{record.get('final_status', '')}",
                f"- 证据位置：{record.get('source', '')}",
                f"- 证明片段：\n{record.get('proof', '')}",
            ]
        )
    if manifest.get("issues"):
        lines.extend(["", "## 阻断项", *[f"- {issue}" for issue in manifest["issues"]]])
    return "\n".join(lines) + "\n"


def downstream_impacts(graph: Dict[str, List[str]], changed_node: str) -> List[str]:
    impacted: set[str] = set()
    reverse: Dict[str, List[str]] = {}
    for dependent, dependencies in graph.items():
        for dependency in dependencies:
            reverse.setdefault(dependency, []).append(dependent)

    def walk(node: str) -> None:
        for child in reverse.get(node, []):
            if child not in impacted:
                impacted.add(child)
                walk(child)

    walk(changed_node)
    return sorted(impacted)

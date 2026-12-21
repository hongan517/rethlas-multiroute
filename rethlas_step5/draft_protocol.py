from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from .ledger import atomic_write_json
from .safe_fs import atomic_write_bytes, ensure_directory


class DraftProtocolError(ValueError):
    pass


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _string_list(value: Any, field: str) -> List[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise DraftProtocolError(f"{field} must be a list of non-empty strings")
    return value


def render_blueprint(statement: str, body: str) -> str:
    if not isinstance(statement, str) or not statement.strip():
        raise DraftProtocolError("statement must be non-empty text")
    if not isinstance(body, str) or not body.strip():
        raise DraftProtocolError("body must be non-empty text")
    return f"## statement\n\n{statement}\n\n## proof\n\n{body}"


def normalize_statement_identity(statement: str) -> str:
    if not isinstance(statement, str):
        raise DraftProtocolError("statement must be text")
    return statement.replace("\r\n", "\n").replace("\r", "\n").strip()


def parse_blueprint_statement(markdown: str, *, stop_at_secondary_heading: bool = False) -> str:
    if not isinstance(markdown, str):
        raise DraftProtocolError("blueprint must be text")
    lines = normalize_statement_identity(markdown).split("\n")
    heading = re.compile(r"^##[ \t]+statement[ \t]*$", re.IGNORECASE)
    starts = [index for index, line in enumerate(lines) if heading.fullmatch(line.strip())]
    if not starts:
        raise DraftProtocolError("blueprint must contain a ## statement section")
    start = starts[0] + 1
    end = next(
        (index for index in range(start, len(lines))
         if re.fullmatch(r"##[ \t]+proof[ \t]*", lines[index].strip())
         or (stop_at_secondary_heading and re.fullmatch(r"##[ \t]+\S.*", lines[index].strip()))),
        len(lines),
    )
    statement = normalize_statement_identity("\n".join(lines[start:end]))
    if not statement:
        raise DraftProtocolError("blueprint statement section is empty")
    return statement


def parse_chunked_draft(
    content: str,
    *,
    statement: str,
    branch: str = "B",
    allowed_extra: List[str] | None = None,
) -> Dict[str, Any]:
    if not isinstance(content, str) or not content.strip():
        raise DraftProtocolError("model content is empty")
    lines = content.splitlines(keepends=True)
    if not lines or lines[0].strip() != "<<<META>>>":
        raise DraftProtocolError("missing <<<META>>> marker")
    try:
        body_marker = next(index for index, line in enumerate(lines[1:], start=1) if line.strip() == "<<<BODY>>>")
    except StopIteration as exc:
        raise DraftProtocolError("missing <<<BODY>>> marker") from exc
    try:
        end_marker = next(index for index, line in enumerate(lines[body_marker + 1 :], start=body_marker + 1) if line.strip() == "<<<END>>>")
    except StopIteration as exc:
        raise DraftProtocolError("missing <<<END>>> marker; output is truncated or ambiguous") from exc
    if any(line.strip() for line in lines[end_marker + 1 :]):
        raise DraftProtocolError("unexpected content after <<<END>>>")
    meta_text = "".join(lines[1:body_marker])
    try:
        metadata = json.loads(meta_text)
    except json.JSONDecodeError as exc:
        raise DraftProtocolError(f"invalid metadata JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise DraftProtocolError("metadata must be a JSON object")
    allowed_keys = {"kind", "uses", "extra", "open", "step"}
    unknown = sorted(set(metadata) - allowed_keys)
    if unknown:
        raise DraftProtocolError(f"unknown metadata fields: {unknown}")
    kind = metadata.get("kind")
    if kind not in {"partial", "conditional", "complete", "counterexample"}:
        raise DraftProtocolError("kind must be partial, conditional, complete, or counterexample")
    uses = _string_list(metadata.get("uses", []), "uses")
    extra = _string_list(metadata.get("extra", []), "extra")
    open_gaps = _string_list(metadata.get("open", []), "open")
    if allowed_extra is not None:
        undeclared = sorted(set(extra) - set(allowed_extra))
        if undeclared:
            raise DraftProtocolError(f"extra assumptions are not authorized by the plan: {undeclared}")
    if kind == "partial" and not open_gaps:
        raise DraftProtocolError("partial drafts must list at least one open gap")
    if kind in {"conditional", "complete"} and open_gaps:
        raise DraftProtocolError(f"{kind} drafts must not list open gaps")
    if kind == "conditional" and not extra:
        raise DraftProtocolError("conditional drafts must list every extra assumption")
    if kind in {"complete", "counterexample"} and extra:
        raise DraftProtocolError(f"{kind} drafts must not list extra assumptions")
    step = metadata.get("step")
    if step is not None and (isinstance(step, bool) or not isinstance(step, int) or step < 1):
        raise DraftProtocolError("step must be a positive integer")
    body = "".join(lines[body_marker + 1 : end_marker])
    if not body.strip():
        raise DraftProtocolError("body is empty")
    proof_status = "conditional" if kind == "conditional" else "unconditional"
    blueprint = render_blueprint(statement, body)
    return {
        "protocol": "chunked_v1",
        "branch": branch,
        "current_conclusion": kind,
        "proof_or_counterexample": body,
        "dependencies": uses,
        "unresolved_gaps": open_gaps,
        "proof_status": proof_status,
        "conditional_assumptions": extra,
        "next_step": "revise" if kind == "partial" else "verify",
        "blueprint_markdown": blueprint,
        "proof": body,
        "kind": kind,
        "metadata": metadata,
        "raw_content": content,
        "raw_content_sha256": _sha256_text(content),
        "body_sha256": _sha256_text(body),
        "blueprint_sha256": _sha256_text(blueprint),
        "review_ready": kind in {"conditional", "complete", "counterexample"},
    }


def build_conditional_proposition(
    original_statement: str,
    assumptions: List[str],
    proof: str,
    *,
    expected_original_sha256: str | None = None,
) -> Dict[str, Any]:
    if not isinstance(original_statement, str) or not original_statement.strip():
        raise DraftProtocolError("original statement must be non-empty text")
    if not isinstance(assumptions, list) or not assumptions or not all(
        isinstance(item, str) and item.strip() for item in assumptions
    ):
        raise DraftProtocolError("conditional propositions require explicit non-empty assumptions")
    if not isinstance(proof, str) or not proof.strip():
        raise DraftProtocolError("proof must be non-empty text")
    original_sha256 = _sha256_text(original_statement)
    if expected_original_sha256 is not None and original_sha256 != expected_original_sha256:
        raise DraftProtocolError("original statement hash changed; refusing to reuse the conditional packet")
    assumption_text = "\n".join(f"- {item}" for item in assumptions)
    conditional_statement = (
        f"{original_statement}\n\n"
        f"附加假设（条件命题）：\n{assumption_text}\n\n"
        "在以上全部附加假设成立时，证明原结论。原无条件命题仍未解决。"
    )
    statement_sha256 = _sha256_text(conditional_statement)
    return {
        "original_statement": original_statement,
        "original_statement_sha256": original_sha256,
        "assumptions": assumptions,
        "candidate_statement": conditional_statement,
        "review_statement": conditional_statement,
        "review_statement_sha256": statement_sha256,
        "final_statement": conditional_statement,
        "final_statement_sha256": statement_sha256,
        "conditional_statement_sha256": statement_sha256,
        "proof": proof,
        "proof_sha256": _sha256_text(proof),
        "is_original_proven": False,
        "publication_scope": "conditional_only",
    }


def render_review_preview(packet: Dict[str, Any], *, stage: str) -> str:
    if stage not in {"actual", "final"}:
        raise DraftProtocolError("stage must be actual or final")
    statement = packet.get("review_statement" if stage == "actual" else "final_statement")
    if not isinstance(statement, str) or not statement:
        raise DraftProtocolError("review packet has no statement")
    for assumption in packet.get("assumptions", []):
        if assumption not in statement:
            raise DraftProtocolError("review statement is missing a declared assumption")
    title = "实际审查预览" if stage == "actual" else "独立终审预览"
    scope = packet.get("publication_scope", "conditional_only" if packet.get("assumptions") else "candidate_only")
    if scope == "conditional_only":
        status = "条件结果只能发布在独立位置；不得标记原无条件命题已证。"
    else:
        status = "候选结果；正式发布仍须通过严格验证与独立终审。"
    lines = [
        f"# {title}",
        "",
        "## 原题",
        packet.get("original_statement", ""),
        "",
        "## 实际待审命题",
        statement,
        "",
        "## 正文",
        packet.get("proof", ""),
        "",
        "## 状态",
        status,
    ]
    dependencies = packet.get("dependency_manifest")
    if dependencies is not None:
        lines.extend(["", "## 依赖清单", json.dumps(dependencies, ensure_ascii=False, indent=2, sort_keys=True)])
    return "\n".join(lines) + "\n"


def salvage_chunked_draft(content: str) -> Dict[str, Any]:
    raw = content if isinstance(content, str) else ""
    result: Dict[str, Any] = {
        "status": "empty",
        "complete_candidate": False,
        "raw_sha256": _sha256_text(raw),
        "recoverable_body": "",
        "metadata": None,
        "end_marker_present": False,
    }
    if not raw.strip():
        return result
    lines = raw.splitlines(keepends=True)
    try:
        body_marker = next(index for index, line in enumerate(lines) if line.strip() == "<<<BODY>>>")
    except StopIteration:
        result["status"] = "invalid_protocol"
        return result
    end_marker = next(
        (index for index, line in enumerate(lines[body_marker + 1 :], start=body_marker + 1) if line.strip() == "<<<END>>>"),
        None,
    )
    result["end_marker_present"] = end_marker is not None
    result["recoverable_body"] = "".join(lines[body_marker + 1 : end_marker])
    meta_lines: List[str] = []
    if lines and lines[0].strip() == "<<<META>>>":
        meta_lines = lines[1:body_marker]
        try:
            metadata = json.loads("".join(meta_lines))
        except json.JSONDecodeError:
            result["status"] = "invalid_metadata"
        else:
            result["metadata"] = metadata if isinstance(metadata, dict) else None
            result["status"] = "salvageable_fragment" if end_marker is not None else "truncated"
    else:
        result["status"] = "invalid_protocol"
    return result


def save_draft_artifacts(run_dir: Path, content: str, draft: Dict[str, Any]) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    ensure_directory(run_dir, run_dir, exist_ok=True, field="draft run directory")
    raw_bytes = content.encode("utf-8")
    body_bytes = draft["proof"].encode("utf-8")
    atomic_write_bytes(run_dir / "draft_raw.txt", raw_bytes, root=run_dir)
    atomic_write_bytes(run_dir / "draft_body.md", body_bytes, root=run_dir)
    metadata = {
        "protocol": draft.get("protocol"),
        "kind": draft.get("kind"),
        "metadata": draft.get("metadata", {}),
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "body_sha256": hashlib.sha256(body_bytes).hexdigest(),
        "blueprint_sha256": draft.get("blueprint_sha256"),
        "review_ready": draft.get("review_ready"),
    }
    atomic_write_json(run_dir / "draft_meta.json", metadata, sort_keys=True)
    stored_draft = {key: value for key, value in draft.items() if key != "raw_content"}
    atomic_write_json(run_dir / "draft.json", stored_draft, sort_keys=True)
    return metadata

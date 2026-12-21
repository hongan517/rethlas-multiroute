from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from .acceptance import MemoryStore, strict_negative_control_rejection, strict_verification_pass, validate_draft_response
from .codex_client import CodexClient, validate_route_decision
from .dependencies import build_dependency_manifest, render_dependency_markdown
from .draft_protocol import (
    build_conditional_proposition,
    normalize_statement_identity,
    parse_blueprint_statement,
    parse_chunked_draft,
    render_review_preview,
    salvage_chunked_draft,
    save_draft_artifacts,
)
from .final_review import final_review_admission_errors, run_identity_errors
from .history import final_review_shape_errors
from .ledger import Ledger, atomic_write_json, is_valid_task_id
from .modes import ModeGuard
from .paths import confine_path, validate_path_component
from .protocol import Step5Client, WorkerClient, extract_json_object
from .publication import strict_publication_gate
from .recovery_packs import load_evidence_record
from .resources import wait_for_available_memory
from .runner import Step5Runner
from .safe_fs import atomic_write_text, ensure_directory, read_json_no_follow
from .verification_service import VerificationService


class AutoError(RuntimeError):
    pass


def reserve_gpt_with_memory_check(
    ledger: Ledger,
    kind: str,
    metadata: Dict[str, Any],
    *,
    guard: ModeGuard | None = None,
    channel: str | None = None,
) -> Dict[str, Any]:
    if guard is not None:
        guard.authorize("gpt_task", channel)
    wait_for_available_memory()
    return ledger.reserve_gpt(kind, metadata)


def step5_max_tokens(plan: Dict[str, Any]) -> int:
    value = plan.get("step5_max_tokens", 16384)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("step5_max_tokens must be a positive integer")
    return value


def max_auto_revisions(plan: Dict[str, Any]) -> int:
    value = plan.get("max_auto_revisions", 1)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("max_auto_revisions must be a positive integer")
    return value


def enable_step5(plan: Dict[str, Any]) -> bool:
    value = plan.get("enable_step5", False)
    if not isinstance(value, bool):
        raise ValueError("enable_step5 must be a boolean")
    return value


def _codex_timeout_seconds(plan: Dict[str, Any], key: str) -> int:
    codex = plan.get("codex", {})
    value = codex.get(key, codex.get("timeout_seconds", 900))
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def route_timeout_seconds(plan: Dict[str, Any]) -> int:
    return _codex_timeout_seconds(plan, "route_timeout_seconds")


def verification_timeout_seconds(plan: Dict[str, Any]) -> int:
    return _codex_timeout_seconds(plan, "verification_timeout_seconds")


def verification_http_timeout_seconds(plan: Dict[str, Any]) -> int:
    return verification_timeout_seconds(plan) + 30


def validate_allow_conditional(plan: Dict[str, Any], *, default: bool = False) -> bool:
    value = plan.get("allow_conditional", default)
    if type(value) is not bool:
        raise ValueError("allow_conditional must be a boolean")
    return value


EXPLORE_DRAFT_FIELDS = (
    "branch", "current_conclusion", "proof_or_counterexample", "dependencies",
    "unresolved_gaps", "proof_status", "conditional_assumptions", "next_step",
    "blueprint_markdown", "proof",
)

_DRAFT_FIELD_SHAPES = {
    "branch": "string",
    "current_conclusion": "string",
    "proof_or_counterexample": "string",
    "dependencies": "string[]",
    "unresolved_gaps": "string[]",
    "proof_status": '"unconditional" | "conditional"',
    "conditional_assumptions": "string[]",
    "next_step": "string",
    "blueprint_markdown": "string",
    "proof": "string",
}


def validate_auto_draft_response(
    payload: Dict[str, Any], *, allow_conditional: bool = False,
    require_contract_fields: bool = False, allow_partial: bool = False,
) -> Dict[str, Any]:
    if type(allow_conditional) is not bool:
        raise ValueError("allow_conditional must be a boolean")
    if type(require_contract_fields) is not bool or type(allow_partial) is not bool:
        raise ValueError("draft validation flags must be booleans")
    if require_contract_fields and (not isinstance(payload, dict) or set(payload) != set(EXPLORE_DRAFT_FIELDS)):
        raise ValueError("draft must contain exactly the shared Explore contract fields")
    validate_draft_response(payload)
    proof = payload.get("proof")
    if not isinstance(proof, str) or not proof.strip():
        raise ValueError("proof must be non-empty text")
    if proof.strip() not in payload["blueprint_markdown"]:
        raise ValueError("proof must appear verbatim in blueprint_markdown")
    if payload.get("unresolved_gaps") and not allow_partial:
        raise ValueError("auto draft must not contain unresolved gaps")

    proof_status = payload.get("proof_status", "unconditional")
    if proof_status not in {"unconditional", "conditional"}:
        raise ValueError("proof_status must be 'unconditional' or 'conditional'")
    conditional_assumptions = payload.get("conditional_assumptions", [])
    if not isinstance(conditional_assumptions, list) or not all(
        isinstance(item, str) and item.strip() for item in conditional_assumptions
    ):
        raise ValueError("conditional_assumptions must be a list of non-empty strings")
    if proof_status == "conditional":
        if not allow_conditional:
            raise ValueError("conditional proofs are not allowed by this plan")
        if not conditional_assumptions:
            raise ValueError("conditional proofs require explicit conditional_assumptions")
    elif conditional_assumptions:
        raise ValueError("unconditional proofs must not list conditional_assumptions")

    payload["proof_status"] = proof_status
    payload["conditional_assumptions"] = conditional_assumptions
    return payload


def auto_draft_validator(plan: Dict[str, Any]):
    allow_conditional = validate_allow_conditional(plan)
    require_contract_fields = plan.get("require_contract_fields", False)
    allow_partial = plan.get("allow_partial", False)
    if type(require_contract_fields) is not bool or type(allow_partial) is not bool:
        raise ValueError("draft protocol flags must be booleans")

    def validate(payload: Dict[str, Any]) -> Dict[str, Any]:
        return validate_auto_draft_response(
            payload, allow_conditional=allow_conditional,
            require_contract_fields=require_contract_fields, allow_partial=allow_partial)

    return validate


def build_explore_draft_contract(use_chunked_protocol: bool) -> str:
    """Return the draft contract shared by auto and multiroute entry points."""
    if type(use_chunked_protocol) is not bool:
        raise ValueError("use_chunked_protocol must be a boolean")
    return _chunked_draft_contract() if use_chunked_protocol else _draft_contract()


def execute_explore_draft(
    runner: Step5Runner,
    run_dir: Path,
    reason: str,
    prompt: str,
    *,
    statement: str,
    plan: Dict[str, Any],
    use_chunked_protocol: bool,
    max_attempts: int = 3,
    persist_draft: bool = True,
    call_id: str | None = None,
) -> Dict[str, Any]:
    """Execute the original Explore draft protocol through a supplied runner.

    Worker blueprint writes and memory updates deliberately remain in the
    caller.  Both ``auto.run_auto`` and the multiroute adapter use this
    function, so format parsing, salvage, artifact persistence and protocol
    validation cannot drift between the two entry points.
    """
    if type(use_chunked_protocol) is not bool or type(persist_draft) is not bool:
        raise ValueError("draft protocol flags must be booleans")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    run_dir = Path(run_dir)
    ask_kwargs: Dict[str, Any] = {}
    if use_chunked_protocol:
        allowed_extra = plan.get("allowed_extra_assumptions", [])
        if not isinstance(allowed_extra, list) or not all(isinstance(item, str) for item in allowed_extra):
            raise ValueError("allowed_extra_assumptions must be a list of strings")
        ask_kwargs["content_parser"] = lambda content: parse_chunked_draft(
            content,
            statement=statement,
            allowed_extra=allowed_extra,
        )

        def save_salvage(content: str, draft_call_id: str, error: str) -> None:
            salvaged = salvage_chunked_draft(content)
            salvage_dir = run_dir / "draft_salvage"
            ensure_directory(salvage_dir, run_dir, exist_ok=True, field="draft salvage directory")
            atomic_write_text(salvage_dir / f"{draft_call_id}.txt", content, root=run_dir)
            _save_json(
                salvage_dir / f"{draft_call_id}.json",
                {"call_id": draft_call_id, "error": error, **salvaged},
            )

        ask_kwargs["salvage_callback"] = save_salvage
    draft = runner.ask(
        reason,
        prompt,
        max_tokens=step5_max_tokens(plan),
        validator=auto_draft_validator(plan),
        max_attempts=max_attempts,
        call_id=call_id,
        **ask_kwargs,
    )
    if use_chunked_protocol:
        raw_content = draft.pop("raw_content", "")
        save_draft_artifacts(run_dir, raw_content, draft)
        if not draft.get("review_ready"):
            checkpoint = {
                "path": "draft.json",
                "kind": draft.get("kind"),
                "open": draft.get("unresolved_gaps", []),
                "raw_sha256": draft.get("raw_content_sha256"),
            }
            runner.ledger.state["artifacts"]["draft_partial"] = checkpoint
            runner.ledger.save()
            runner.ledger.set_checkpoint("draft_partial", checkpoint)
            raise AutoError(
                "draft saved with unresolved gaps; local recovery only, no verification or publication"
            )
        if draft.get("kind") == "counterexample":
            checkpoint = {"path": "draft.json", "kind": "counterexample"}
            runner.ledger.set_checkpoint("draft_counterexample", checkpoint)
            raise AutoError("counterexample candidate saved; separate mathematical review required")
    elif persist_draft:
        _save_json(run_dir / "draft.json", draft)
    if persist_draft:
        runner.ledger.set_checkpoint("draft", {"path": "draft.json"})
    return draft


def validate_final_review(payload: Dict[str, Any]) -> Dict[str, Any]:
    errors = final_review_admission_errors(payload)
    if errors:
        raise ValueError("; ".join(errors))
    return payload


def _payload_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _final_review_record(
    task_id: str,
    review: Dict[str, Any],
    *,
    proof_sha256: str,
    statement_sha256: str,
    blueprint_sha256: str,
) -> Dict[str, Any]:
    if not is_valid_task_id(task_id):
        raise AutoError("final review task_id must be a non-empty string")
    return {
        "task_id": task_id,
        "payload_sha256": _payload_sha256(review),
        "proof_sha256": proof_sha256,
        "statement_sha256": statement_sha256,
        "blueprint_sha256": blueprint_sha256,
        "review": review,
    }


def _completed_final_review_task(
    ledger: Ledger,
    *,
    task_id: str | None = None,
    review: Dict[str, Any] | None = None,
    proof_sha256: str | None = None,
    statement_sha256: str | None = None,
    blueprint_sha256: str | None = None,
) -> Dict[str, Any] | None:
    state = ledger.state
    tasks = state.get("gpt_tasks") if isinstance(state, dict) else None
    if not isinstance(tasks, list) or not all(isinstance(task, dict) for task in tasks):
        return None
    for task in reversed(tasks):
        if task.get("kind") != "final_review" or task.get("status") != "completed":
            continue
        if not is_valid_task_id(task.get("task_id")):
            continue
        if task_id is not None and task.get("task_id") != task_id:
            continue
        metadata = task.get("metadata")
        if not isinstance(metadata, dict):
            continue
        if proof_sha256 is not None and metadata.get("proof_sha256") != proof_sha256:
            continue
        if statement_sha256 is not None and metadata.get("statement_sha256") != statement_sha256:
            continue
        if blueprint_sha256 is not None and metadata.get("blueprint_sha256") != blueprint_sha256:
            continue
        result = task.get("result")
        if not isinstance(result, dict):
            continue
        if review is not None and result.get("review") != review:
            continue
        return task
    return None


def _validate_final_review_checkpoint(
    ledger: Ledger,
    checkpoint: Any,
    *,
    expected_problem_id: str,
    expected_run_id: str,
    raw_review: Any,
    proof_sha256: str,
    statement_sha256: str,
    blueprint_sha256: str,
) -> Dict[str, Any]:
    if not isinstance(ledger.state, dict):
        raise AutoError("final review checkpoint state is not an object")
    identity_errors = run_identity_errors(
        ledger.state,
        {"problem_id": ledger.state.get("problem_id"), "run_id": expected_run_id},
        problem_id=expected_problem_id,
        run_id=expected_run_id,
    )
    ledger_run_dir = Path(ledger.path).parent
    expected_problem_dir = expected_problem_id if expected_problem_id.startswith("paper_") else f"paper_{expected_problem_id}"
    if ledger_run_dir.name != f"auto_{expected_run_id}" or ledger_run_dir.parent.name != expected_problem_dir:
        identity_errors.append("ledger path does not match the expected problem and run")
    if identity_errors:
        raise AutoError("final review checkpoint belongs to a different problem or run")
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("review"), dict):
        raise AutoError("final review checkpoint is not an immutable review record")
    task_id = checkpoint.get("task_id")
    review = checkpoint["review"]
    try:
        validate_final_review(review)
    except ValueError as exc:
        raise AutoError(f"final review checkpoint is invalid: {exc}") from exc
    if not is_valid_task_id(task_id):
        raise AutoError("final review checkpoint is missing task_id")
    if checkpoint.get("proof_sha256") != proof_sha256 or checkpoint.get("statement_sha256") != statement_sha256:
        raise AutoError("final review checkpoint belongs to an old or different proof or statement")
    if checkpoint.get("blueprint_sha256") != blueprint_sha256:
        raise AutoError("final review checkpoint belongs to an old or different blueprint")
    if checkpoint.get("payload_sha256") != _payload_sha256(review):
        raise AutoError("final review checkpoint payload hash does not match")
    tasks = ledger.state.get("gpt_tasks")
    if not isinstance(tasks, list) or not all(isinstance(candidate, dict) for candidate in tasks):
        raise AutoError("final review checkpoint tasks are malformed")
    task = next(
        (candidate for candidate in tasks if candidate.get("task_id") == task_id),
        None,
    )
    if task is None or task.get("kind") != "final_review" or task.get("status") != "completed":
        raise AutoError("final review checkpoint does not match a completed task result")
    metadata = task.get("metadata")
    if not isinstance(metadata, dict):
        raise AutoError("final review checkpoint task metadata is malformed")
    if metadata.get("proof_sha256") != proof_sha256 or metadata.get("statement_sha256") != statement_sha256:
        raise AutoError("final review belongs to an old or different statement")
    if metadata.get("blueprint_sha256") != blueprint_sha256:
        raise AutoError("final review belongs to an old or different blueprint")
    result = task.get("result")
    if not isinstance(result, dict):
        raise AutoError("final review checkpoint task result is malformed")
    if result.get("review") != review:
        raise AutoError("final review checkpoint does not match its completed task result")
    if raw_review is not _MISSING_FINAL_REVIEW and raw_review != review:
        raise AutoError("final_review.json does not match the final review checkpoint")
    return review


_MISSING_FINAL_REVIEW = object()


def _load_actual_checkpoint(
    run_dir: Path,
    label: str,
    checkpoint: Any,
    *,
    proof_sha256: str,
    statement_sha256: str,
) -> Dict[str, Any]:
    if not isinstance(checkpoint, dict):
        raise AutoError(f"{label} verification checkpoint is malformed")
    if checkpoint.get("proof_sha256") != proof_sha256 or checkpoint.get("statement_sha256") != statement_sha256:
        raise AutoError(f"{label} verification checkpoint belongs to an old or different proof or statement")
    try:
        path = _confine_run_path(run_dir, checkpoint.get("report"), field=f"{label} report path")
    except (AutoError, OSError, KeyError, TypeError, ValueError) as exc:
        raise AutoError(f"{label} verification checkpoint has an invalid report path") from exc
    report = _load_json(path)
    if (
        not isinstance(report, dict)
        or report.get("proof_sha256") != proof_sha256
        or report.get("statement_sha256") != statement_sha256
    ):
        raise AutoError(f"{label} verification checkpoint report hashes do not match the current draft")
    return report


def _references_text(problem: Dict[str, Any]) -> str:
    if not problem.get("references"):
        return "No reference files were supplied."
    return "\n\n".join(
        f"[REFERENCE {ref['path']}]\n{ref['content']}" for ref in problem["references"]
    )


def _draft_contract() -> str:
    fields = ",\n".join(f'  "{name}": {_DRAFT_FIELD_SHAPES[name]}' for name in EXPLORE_DRAFT_FIELDS)
    return f"""Return only one JSON object with exactly these fields:
{{
{fields}
}}
The proof field must be the complete proof text and must appear verbatim in blueprint_markdown. The blueprint must contain ## statement and ## proof sections. Use proof_status="conditional" only when the plan permits conditional proofs and every unproved predecessor is listed explicitly in conditional_assumptions; in that case state in the blueprint that the original claim remains unresolved. An unconditional proof must use proof_status="unconditional" and conditional_assumptions=[]. Do not wrap JSON in markdown fences.
"""


def _chunked_draft_contract() -> str:
    return """Return exactly one chunked draft and nothing else:
<<<META>>>
{"kind":"partial|conditional|complete","uses":["dependency-id"],"extra":["H1"],"open":["G1"]}
<<<BODY>>>
## 已得到的推断
[写出从哪些假设得到什么结论，给出推导。]
## H1
[若 kind=conditional，逐字写出全部附加假设、量词与常数依赖。]
## G1
[若 kind=partial，写出第一处无法推出的式子、已知与所差。]
<<<END>>>
Rules: use kind=partial whenever the current step still has an internal gap; use kind=conditional only when the argument is complete under every explicitly listed extra assumption; use kind=complete only for an unconditional complete argument. Lists may be empty only when genuinely empty. Do not put permissions, paths, budgets, hashes, or formal status in META; the program determines them. Keep LaTeX, Chinese, and newlines verbatim in BODY.
"""


def _save_json(path: Path, payload: Any) -> None:
    atomic_write_json(path, payload)


def _load_json(path: Path) -> Any:
    return read_json_no_follow(path)


def _confine_run_path(run_dir: Path, value: Any, *, field: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise AutoError(f"{field} is missing")
    path = Path(value)
    if not path.is_absolute():
        path = Path(run_dir) / path
    try:
        return confine_path(path, run_dir, field=field)
    except (TypeError, ValueError) as exc:
        raise AutoError(f"{field} is invalid: {exc}") from exc


def _load_draft_checkpoint(run_dir: Path, checkpoint: Any) -> Dict[str, Any]:
    if not isinstance(checkpoint, dict):
        raise AutoError("draft checkpoint is malformed")
    path = _confine_run_path(run_dir, checkpoint.get("path"), field="draft checkpoint path")
    return _load_json(path)


def _validate_draft_blueprint(
    draft: Dict[str, Any],
    artifact: Any,
    *,
    statement: str,
    allow_conditional: bool,
) -> str:
    try:
        validate_auto_draft_response(draft, allow_conditional=allow_conditional)
    except (KeyError, TypeError, ValueError) as exc:
        raise AutoError(f"draft blueprint validation failed: {exc}") from exc
    if not isinstance(artifact, dict) or not isinstance(artifact.get("sha256"), str):
        raise AutoError("draft blueprint artifact is missing its content hash")
    blueprint_sha256 = hashlib.sha256(draft["blueprint_markdown"].encode("utf-8")).hexdigest()
    if artifact["sha256"] != blueprint_sha256:
        raise AutoError("draft blueprint artifact hash does not match blueprint_markdown")
    try:
        blueprint_statement = parse_blueprint_statement(draft["blueprint_markdown"])
    except ValueError as exc:
        raise AutoError(f"draft blueprint statement validation failed: {exc}") from exc
    if blueprint_statement != normalize_statement_identity(statement):
        raise AutoError("draft blueprint statement does not match the current problem")
    if draft.get("blueprint_sha256") not in (None, blueprint_sha256):
        raise AutoError("draft blueprint_sha256 does not match blueprint_markdown")
    return blueprint_sha256


def _validate_checked_draft(
    ledger: Ledger,
    draft_checkpoint: Any,
    draft: Dict[str, Any],
    *,
    statement: str,
    allow_conditional: bool,
) -> str:
    artifact = ledger.state.get("artifacts", {}).get("blueprint")
    if not isinstance(draft_checkpoint, dict) or draft_checkpoint.get("artifact") != artifact:
        raise AutoError("draft checkpoint artifact does not match the ledger blueprint artifact")
    return _validate_draft_blueprint(
        draft,
        artifact,
        statement=statement,
        allow_conditional=allow_conditional,
    )


def _validate_published_checkpoint(
    ledger: Ledger,
    published: Any,
    blueprint_artifact: Any,
    *,
    worker: WorkerClient | None = None,
    problem_id: str | None = None,
) -> Dict[str, Any]:
    if not isinstance(published, dict):
        raise AutoError("published checkpoint is invalid")
    if not isinstance(published.get("report_path"), str) or not published["report_path"].strip():
        raise AutoError("published checkpoint is missing its report path")
    if not isinstance(blueprint_artifact, dict) or published.get("sha256") != blueprint_artifact.get("sha256"):
        raise AutoError("published checkpoint does not match the reviewed blueprint artifact")
    verified_artifact = ledger.state.get("artifacts", {}).get("verified")
    if (
        not isinstance(verified_artifact, dict)
        or verified_artifact.get("sha256") != published.get("sha256")
        or verified_artifact.get("report_path") != published.get("report_path")
    ):
        raise AutoError("published checkpoint does not match the verified artifact status")
    if worker is not None:
        status = worker.artifact_status(problem_id or "")
        if (
            not isinstance(status, dict)
            or status.get("blueprint_exists") is not True
            or status.get("verified_exists") is not True
        ):
            raise AutoError("published checkpoint failed worker artifact status validation")
        if "blueprint_sha256" in status and status["blueprint_sha256"] != blueprint_artifact["sha256"]:
            raise AutoError("published checkpoint failed worker blueprint hash validation")
        if "verified_sha256" in status and status["verified_sha256"] != published["sha256"]:
            raise AutoError("published checkpoint failed worker verified hash validation")
    return published


def _resume_safe(ledger: Ledger) -> None:
    state = ledger.state
    if not isinstance(state, dict):
        raise AutoError("resume state must be an object")
    tasks = state.get("gpt_tasks")
    if not isinstance(tasks, list) or not all(isinstance(task, dict) for task in tasks):
        raise AutoError("gpt_tasks must be a list of objects")
    for index, task in enumerate(tasks):
        for nested_field in ("metadata", "result"):
            if nested_field in task and not isinstance(task[nested_field], dict):
                raise AutoError(f"gpt_tasks[{index}].{nested_field} must be an object")
        if task.get("status") == "reserved" or (
            task.get("status") == "failed" and str(task.get("kind", "")).startswith("verify_")
        ):
            if not is_valid_task_id(task.get("task_id")):
                raise AutoError(f"gpt_tasks[{index}].task_id is invalid")
    step5_calls = state.get("step5_calls", [])
    if not isinstance(step5_calls, list) or not all(isinstance(call, dict) for call in step5_calls):
        raise AutoError("step5_calls must be a list of objects")
    for index, call in enumerate(step5_calls):
        for nested_field in ("metadata", "result"):
            if nested_field in call and not isinstance(call[nested_field], dict):
                raise AutoError(f"step5_calls[{index}].{nested_field} must be an object")
    for field in ("artifacts", "budgets", "checkpoints"):
        if field in state and not isinstance(state[field], dict):
            raise AutoError(f"{field} must be an object")
    budgets = state.get("budgets")
    if isinstance(budgets, dict):
        for name in ("step5_max", "step5_used", "gpt_max", "gpt_used", "max_seconds"):
            if name in budgets:
                value = budgets[name]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise AutoError(f"budgets.{name} must be a number")
    checkpoints = state.get("checkpoints")
    if isinstance(checkpoints, dict):
        for name, value in checkpoints.items():
            if not isinstance(value, dict):
                raise AutoError(f"checkpoints.{name} must be an object")
    unresolved = [
        task
        for task in tasks
        if task.get("status") == "reserved"
        or (task.get("status") == "failed" and str(task.get("kind", "")).startswith("verify_"))
    ]
    if unresolved:
        raise AutoError(
            "cannot resume automatically because a GPT task was not completed; "
            f"review task ids {[task['task_id'] for task in unresolved]}"
        )


def _validate_resume_route(route: Any) -> None:
    if not isinstance(route, dict):
        raise AutoError("route checkpoint must be an object")
    if "recommended_branch" in route and (
        not isinstance(route["recommended_branch"], str) or not route["recommended_branch"].strip()
    ):
        raise AutoError("route checkpoint recommended_branch must be a non-empty string")
    for field in ("failure_criteria", "key_lemmas", "stop_conditions", "obstacles"):
        if field in route and (
            not isinstance(route[field], list) or any(not isinstance(item, str) for item in route[field])
        ):
            raise AutoError(f"route checkpoint {field} must be a list of strings")
    if "reviewed" in route and type(route["reviewed"]) is not bool:
        raise AutoError("route checkpoint reviewed must be a boolean")


def _load_resume_json(path: Path, *, field: str) -> Any:
    try:
        return _load_json(path)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise AutoError(f"{field} is not valid JSON") from exc


def _validate_resume_nested_state(state: Dict[str, Any]) -> None:
    tasks = state.get("gpt_tasks", [])
    for index, task in enumerate(tasks):
        if "task_id" in task and not is_valid_task_id(task.get("task_id")):
            raise AutoError(f"gpt_tasks[{index}].task_id is invalid")
        for scalar_field in ("kind", "status"):
            if scalar_field in task and not isinstance(task[scalar_field], str):
                raise AutoError(f"gpt_tasks[{index}].{scalar_field} must be a string")
        for nested_field in ("metadata", "result"):
            if nested_field in task and not isinstance(task[nested_field], dict):
                raise AutoError(f"gpt_tasks[{index}].{nested_field} must be an object")
        metadata = task.get("metadata")
        if isinstance(metadata, dict):
            for field in ("proof_sha256", "statement_sha256", "blueprint_sha256"):
                if field in metadata and not isinstance(metadata[field], str):
                    raise AutoError(f"gpt_tasks[{index}].metadata.{field} must be a string")
        result = task.get("result")
        if isinstance(result, dict) and "review" in result and final_review_shape_errors(result["review"]):
            raise AutoError(f"gpt_tasks[{index}].result.review is malformed")
    for index, call in enumerate(state.get("step5_calls", [])):
        for nested_field in ("metadata", "result"):
            if nested_field in call and not isinstance(call[nested_field], dict):
                raise AutoError(f"step5_calls[{index}].{nested_field} must be an object")
    for name, artifact in state.get("artifacts", {}).items():
        if not isinstance(artifact, dict):
            raise AutoError(f"artifacts.{name} must be an object")
        if "sha256" in artifact and not isinstance(artifact["sha256"], str):
            raise AutoError(f"artifacts.{name}.sha256 must be a string")
    for name, value in state.get("checkpoints", {}).items():
        if "task_id" in value and not is_valid_task_id(value["task_id"]):
            raise AutoError(f"checkpoints.{name}.task_id is invalid")
        for field in ("sha256", "payload_sha256", "proof_sha256", "statement_sha256", "blueprint_sha256"):
            if field in value and not isinstance(value[field], str):
                raise AutoError(f"checkpoints.{name}.{field} must be a string")
        if "review" in value and final_review_shape_errors(value["review"]):
            raise AutoError(f"checkpoints.{name}.review is malformed")
        if "artifact" in value and not isinstance(value["artifact"], dict):
            raise AutoError(f"checkpoints.{name}.artifact must be an object")
        for field in ("path", "recommended_branch"):
            if field in value and (not isinstance(value[field], str) or not value[field].strip()):
                raise AutoError(f"checkpoints.{name}.{field} must be a non-empty string")


def _resume_preflight(ledger: Ledger, run_dir: Path, *, allow_conditional: bool) -> None:
    state = ledger.state
    _validate_resume_nested_state(state)
    checkpoints = state.get("checkpoints", {})
    artifacts = state.get("artifacts", {})

    route = checkpoints.get("route_decision")
    route_path = run_dir / "route.json"
    if route is None and route_path.is_file():
        route = _load_resume_json(route_path, field="route.json")
    if route is not None:
        _validate_resume_route(route)

    draft_checkpoint = checkpoints.get("draft")
    draft_path = run_dir / "draft.json"
    draft = None
    if draft_checkpoint is not None:
        if not isinstance(draft_checkpoint, dict) or draft_checkpoint.get("artifact") != artifacts.get("blueprint"):
            raise AutoError("draft checkpoint artifact does not match the ledger blueprint artifact")
        try:
            draft_path = _confine_run_path(run_dir, draft_checkpoint.get("path"), field="draft checkpoint path")
            draft = _load_resume_json(draft_path, field="draft checkpoint")
        except AutoError:
            raise
        except (OSError, TypeError, ValueError) as exc:
            raise AutoError("draft checkpoint is invalid") from exc
    elif draft_path.is_file():
        draft = _load_resume_json(draft_path, field="draft.json")
    if draft is not None:
        if not isinstance(draft, dict):
            raise AutoError("draft checkpoint must contain an object")
        artifact = artifacts.get("blueprint")
        if not isinstance(artifact, dict):
            raise AutoError("draft blueprint artifact is missing")
        try:
            validate_auto_draft_response(draft, allow_conditional=allow_conditional)
            statement = parse_blueprint_statement(draft["blueprint_markdown"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AutoError(f"draft checkpoint validation failed: {exc}") from exc
        _validate_draft_blueprint(
            draft,
            artifact,
            statement=statement,
            allow_conditional=allow_conditional,
        )

    final_path = run_dir / "final_review.json"
    raw_review: Any = _MISSING_FINAL_REVIEW
    if final_path.is_file():
        raw_review = _load_resume_json(final_path, field="final_review.json")
        if not isinstance(raw_review, dict) or final_review_shape_errors(raw_review):
            raise AutoError("final_review.json is malformed")
    final_checkpoint = checkpoints.get("final_review")
    if final_checkpoint is not None:
        for field in ("proof_sha256", "statement_sha256", "blueprint_sha256", "payload_sha256"):
            if not isinstance(final_checkpoint.get(field), str):
                raise AutoError(f"final review checkpoint {field} is missing or malformed")
        _validate_final_review_checkpoint(
            ledger,
            final_checkpoint,
            expected_problem_id=state["problem_id"],
            expected_run_id=run_dir.name.removeprefix("auto_"),
            raw_review=raw_review,
            proof_sha256=final_checkpoint["proof_sha256"],
            statement_sha256=final_checkpoint["statement_sha256"],
            blueprint_sha256=final_checkpoint["blueprint_sha256"],
        )


def _completed_report(
    ledger: Ledger,
    kind: str,
    label: str,
    *,
    run_dir: Path,
    expected_proof_sha256: str | None = None,
    expected_statement_sha256: str | None = None,
) -> Any:
    for task in reversed(ledger.state["gpt_tasks"]):
        if (
            task.get("kind") == kind
            and task.get("status") == "completed"
            and task.get("metadata", {}).get("label") == label
        ):
            metadata = task.get("metadata", {})
            if expected_proof_sha256 is not None and metadata.get("proof_sha256") != expected_proof_sha256:
                continue
            if expected_statement_sha256 is not None and metadata.get("statement_sha256") != expected_statement_sha256:
                continue
            result = task.get("result")
            report_path = result.get("report_path") if isinstance(result, dict) else None
            path = _confine_run_path(run_dir, report_path, field=f"{kind} report path")
            if not path.is_file():
                continue
            report = _load_json(path)
            if expected_proof_sha256 is not None and report.get("proof_sha256") != expected_proof_sha256:
                continue
            if expected_statement_sha256 is not None and report.get("statement_sha256") != expected_statement_sha256:
                continue
            return report
    return None


def _expected_blueprint_sha256(ledger: Ledger) -> str | None:
    artifact = ledger.state.get("artifacts", {}).get("blueprint")
    if not isinstance(artifact, dict):
        return None
    value = artifact.get("sha256")
    return value if isinstance(value, str) and value else None


def _preflight_explore_run(
    worker: WorkerClient,
    problem_id: str,
    run_id: str,
    *,
    resume: bool,
    expected_blueprint_sha256: str | None,
) -> None:
    preflight = getattr(worker, "preflight_run", None)
    if not callable(preflight):
        raise AutoError("worker does not support explore run preflight")
    preflight(
        problem_id,
        run_id,
        resume=resume,
        expected_blueprint_sha256=expected_blueprint_sha256,
    )


def run_auto(
    project_root: Path,
    plan_path: Path,
    *,
    resume: bool = False,
    mode: str = "strict",
) -> Dict[str, Any]:
    if type(resume) is not bool:
        raise AutoError("resume must be a boolean")
    project_root = Path(project_root)
    plan = _load_json(Path(plan_path))
    allow_conditional = validate_allow_conditional(plan)
    use_chunked_protocol = mode == "explore"
    guard = (
        ModeGuard(mode, step5_enabled=enable_step5(plan))
        if mode != "strict"
        else None
    )
    if mode == "strict":
        enable_step5(plan)
    else:
        guard.authorize("worker_process")
    problem_id = validate_path_component(plan["problem_id"], "problem_id")
    if mode == "explore" and resume:
        if "run_id" not in plan or not isinstance(plan.get("run_id"), str) or not plan["run_id"].strip():
            raise AutoError("explore resume requires an explicit run_id that is a non-empty string in plan")
    run_id = plan.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = validate_path_component(run_id, "run_id")
    negative_control = plan.get("negative_control")
    if not isinstance(negative_control, dict):
        raise ValueError("negative_control must be an object")
    negative_control_label = validate_path_component(negative_control.get("label"), "negative_control.label")
    run_dir = confine_path(
        project_root / "runs" / problem_id / f"auto_{run_id}",
        project_root,
        field="explore run directory" if mode == "explore" else "run directory",
    )
    state_path = run_dir / "state.json"
    if resume:
        if not state_path.is_file():
            raise AutoError(f"no state file to resume at {state_path}")
        ledger = Ledger.load(state_path)
        if not isinstance(ledger.state, dict):
            raise AutoError("resume state must be an object")
        if ledger.state.get("problem_id") != problem_id:
            raise AutoError(
                f"resume state problem_id {ledger.state.get('problem_id')!r} does not match plan problem_id {problem_id!r}"
            )
        if mode == "explore" and ledger.state.get("run_id") != run_id:
            raise AutoError(
                f"resume state run_id {ledger.state.get('run_id')!r} does not match plan run_id {run_id!r}"
            )
        _resume_safe(ledger)
        try:
            _resume_preflight(ledger, run_dir, allow_conditional=allow_conditional)
        except AutoError as exc:
            return {
                "run_id": run_id,
                "problem_id": problem_id,
                "run_dir": str(run_dir),
                "state_path": str(state_path),
                "mode": mode,
                "status": "blocked",
                "error": f"{type(exc).__name__}: {exc}",
            }
    else:
        if os.path.lexists(run_dir):
            raise FileExistsError(f"run directory already exists: {run_dir}")

    if mode == "explore":
        preflight_worker = WorkerClient(guard=guard)
        try:
            _preflight_explore_run(
                preflight_worker,
                problem_id,
                run_id,
                resume=resume,
                expected_blueprint_sha256=_expected_blueprint_sha256(ledger) if resume else None,
            )
        finally:
            preflight_worker.close()

    if not resume:
        ensure_directory(run_dir, project_root, exist_ok=False, field="run directory")
        ledger = Ledger(
            state_path,
            problem_id=problem_id,
            run_id=run_id,
            mode="auto",
            step5_max=int(plan.get("step5_max", 100)),
            gpt_max=int(plan.get("gpt_max", 4)),
            max_seconds=int(plan.get("max_seconds", 10800)),
        )
    ledger.clear_pause()
    ledger.set_status("running", "load")
    report: Dict[str, Any] = {
        "run_id": run_id,
        "problem_id": problem_id,
        "run_dir": str(run_dir),
        "state_path": str(state_path),
        "mode": mode,
        "checks": {},
        "verification_reports": {},
        "status": "running",
    }
    codex_config = plan.get("codex", {})
    conditional_instruction = (
        "Conditional proofs are permitted by this plan. If any required predecessor is unproved, "
        "you may prove a conditional version under explicit assumptions. Set proof_status=\"conditional\", "
        "list every unproved predecessor in conditional_assumptions, and state in the blueprint that the "
        "original claim remains unresolved. Never mark a conditional result as unconditional."
        if allow_conditional
        else "Conditional proofs are not permitted by this plan. Prove the original claim without unproved predecessors."
    )
    service_kwargs: Dict[str, Any] = {
        "model": codex_config.get("model", "gpt-5.6-sol"),
        "reasoning_effort": codex_config.get("reasoning_effort", "max"),
        "timeout_seconds": verification_timeout_seconds(plan),
    }
    if guard is not None:
        service_kwargs["guard"] = guard
    service = VerificationService(run_dir, **service_kwargs)
    worker = None
    try:
        worker_kwargs: Dict[str, Any] = {"log_path": run_dir / "worker.log"}
        if guard is not None:
            worker_kwargs["guard"] = guard
        worker = WorkerClient(**worker_kwargs)
        if mode == "explore":
            _preflight_explore_run(
                worker,
                problem_id,
                run_id,
                resume=resume,
                expected_blueprint_sha256=_expected_blueprint_sha256(ledger) if resume else None,
            )
        problem = worker.load_problem(problem_id)
        memory = MemoryStore(
            worker,
            ledger,
            problem_id,
            run_id=run_id if mode == "explore" else None,
            resume=resume if mode == "explore" else False,
        )
        memory.init(
            {
                "mode": "auto",
                "run_id": run_id,
                "statement_sha256": hashlib.sha256(problem["statement"].encode("utf-8")).hexdigest(),
            }
        )
        report["checks"]["problem_loaded"] = True
        statement = problem["statement"]

        codex_kwargs: Dict[str, Any] = {
            "model": codex_config.get("model", "gpt-5.6-sol"),
            "reasoning_effort": codex_config.get("reasoning_effort", "max"),
            "timeout_seconds": route_timeout_seconds(plan),
        }
        if guard is not None:
            codex_kwargs["guard"] = guard
        codex = CodexClient(**codex_kwargs)

        ledger.set_status("running", "route_decision")
        route = ledger.get_checkpoint("route_decision")
        if route is None and (run_dir / "route.json").is_file():
            route = _load_json(run_dir / "route.json")
            ledger.set_checkpoint("route_decision", route)
        if route is None and mode == "explore":
            route = {
                "recommended_branch": "B",
                "weakest_step": "unreviewed exploratory route; inspect the first unresolved step",
                "failure_criteria": ["unresolved gap", "missing dependency evidence", "quantifier mismatch"],
                "key_lemmas": [],
                "stop_conditions": ["partial draft saved", "dependency evidence missing"],
                "obstacles": [],
                "source": "unreviewed_explore",
                "reviewed": False,
            }
            supplied_route = plan.get("explore_route")
            if isinstance(supplied_route, dict):
                route.update(supplied_route)
                route["source"] = "unreviewed_explore"
                route["reviewed"] = False
            _save_json(run_dir / "route.json", route)
            ledger.set_checkpoint("route_decision", route)
        elif route is None:
            route_prompt = f"""Act as the GPT route decision maker for a Rethlas proof task.
Work read-only. Do not run the generation loop. Use only the supplied materials.

Original statement:
{statement}

References:
{_references_text(problem)}

Return only a JSON object with exactly these fields:
{{
  "recommended_branch": string,
  "weakest_step": string,
  "failure_criteria": string[],
  "key_lemmas": string[],
  "stop_conditions": string[],
  "obstacles": string[]
}}
Recommend the most reliable route, identify the weakest step, and list concrete failure criteria. If no viable route exists, say so in obstacles.
"""
            task = reserve_gpt_with_memory_check(
                ledger,
                "route_decision",
                {"statement_sha256": hashlib.sha256(statement.encode("utf-8")).hexdigest()},
                guard=guard,
                channel="route",
            )
            try:
                codex_result = codex.run(route_prompt, run_dir / "codex_route")
                route = validate_route_decision(extract_json_object(codex_result["output"]))
                _save_json(run_dir / "route.json", route)
                ledger.complete_gpt(task["task_id"], {"run_dir": codex_result["run_dir"], "route": route})
                ledger.set_checkpoint("route_decision", route)
            except Exception as exc:
                ledger.fail_gpt(task["task_id"], f"{type(exc).__name__}: {exc}")
                raise
        report["route"] = route
        report["checks"]["route_decision"] = True

        step5_kwargs: Dict[str, Any] = {}
        if guard is not None:
            step5_kwargs["guard"] = guard
        step5 = Step5Client(project_root / "step5_request.ps1", **step5_kwargs)
        runner_kwargs: Dict[str, Any] = {}
        if guard is not None:
            runner_kwargs["guard"] = guard
        runner = Step5Runner(step5, ledger, run_dir, **runner_kwargs)
        draft_contract = build_explore_draft_contract(use_chunked_protocol)

        def make_draft(
            reason: str,
            prompt: str,
            *,
            pending_label: str | None = None,
            pending_actual_number: int | None = None,
        ) -> Dict[str, Any]:
            draft = execute_explore_draft(
                runner,
                run_dir,
                reason,
                prompt,
                statement=statement,
                plan=plan,
                use_chunked_protocol=use_chunked_protocol,
                max_attempts=3,
                persist_draft=False,
            )
            if mode == "explore":
                artifact = worker.write_blueprint(
                    problem_id,
                    draft["blueprint_markdown"],
                    run_id=run_id,
                    resume=resume,
                )
            else:
                artifact = worker.write_blueprint(problem_id, draft["blueprint_markdown"])
            ledger.state["artifacts"]["blueprint"] = artifact
            ledger.save()
            memory.append(
                "proof_steps",
                {
                    "run_id": run_id,
                    "branch_id": draft["branch"],
                    "proof": draft["proof"],
                    "dependencies": draft["dependencies"],
                },
            )
            memory.branch(
                draft["branch"],
                {"status": "current", "run_id": run_id, "route": route["recommended_branch"]},
            )
            if not use_chunked_protocol:
                _save_json(run_dir / "draft.json", draft)
            checkpoint = {"path": "draft.json", "artifact": artifact}
            _validate_draft_blueprint(
                draft,
                artifact,
                statement=statement,
                allow_conditional=allow_conditional,
            )
            if pending_label is not None and pending_actual_number is not None:
                if draft.get("proof_status", "unconditional") == "conditional":
                    if not allow_conditional:
                        raise AutoError("conditional drafts are not allowed by this plan")
                    packet = build_conditional_proposition(
                        statement,
                        draft.get("conditional_assumptions", []),
                        draft["proof"],
                        expected_original_sha256=hashlib.sha256(statement.encode("utf-8")).hexdigest(),
                    )
                    pending_statement = packet["review_statement"]
                else:
                    pending_statement = statement
                checkpoint["pending_verification"] = {
                    "label": pending_label,
                    "actual_number": pending_actual_number,
                    "draft_path": "draft.json",
                    "proof_sha256": hashlib.sha256(draft["proof"].encode("utf-8")).hexdigest(),
                    "statement_sha256": hashlib.sha256(pending_statement.encode("utf-8")).hexdigest(),
                }
            ledger.set_checkpoint("draft", checkpoint)
            return draft

        ledger.set_status("running", "draft")
        if ledger.get_checkpoint("draft_partial") is not None or ledger.get_checkpoint("draft_counterexample") is not None:
            raise AutoError("saved partial or counterexample draft requires explicit local recovery; no automatic resend")
        draft_checkpoint = ledger.get_checkpoint("draft")
        if draft_checkpoint is None and (run_dir / "draft.json").is_file() and "blueprint" in ledger.state["artifacts"]:
            draft_checkpoint = {"path": "draft.json", "artifact": ledger.state["artifacts"]["blueprint"]}
            ledger.set_checkpoint("draft", draft_checkpoint)
        if draft_checkpoint is None:
            draft_prompt = f"""Produce a complete Rethlas proof draft for the original statement.

Original statement:
{statement}

References:
{_references_text(problem)}

GPT route decision:
{json.dumps(route, ensure_ascii=False, indent=2)}

Follow the recommended route. Include every needed lemma before the main theorem. The final ## statement section must contain the original complete statement verbatim. The ## proof section must contain the full argument, not an outline. Set unresolved_gaps=[] only if the proof is actually complete. Put the exact proof text in proof as well as in blueprint_markdown.

{conditional_instruction}

{draft_contract}
"""
            draft = make_draft("auto_initial_draft", draft_prompt)
        else:
            draft = _load_draft_checkpoint(run_dir, draft_checkpoint)
            _validate_checked_draft(
                ledger,
                draft_checkpoint,
                draft,
                statement=statement,
                allow_conditional=allow_conditional,
            )
        report["checks"]["draft_written"] = True
        report["proof_status"] = draft.get("proof_status", "unconditional")
        report["conditional_assumptions"] = draft.get("conditional_assumptions", [])
        conditional_packet = None
        if report["proof_status"] == "conditional":
            if not allow_conditional:
                raise AutoError("conditional drafts are not allowed by this plan")
            conditional_packet = build_conditional_proposition(
                statement,
                report["conditional_assumptions"],
                draft["proof"],
                expected_original_sha256=hashlib.sha256(statement.encode("utf-8")).hexdigest(),
            )
            active_statement = conditional_packet["review_statement"]
        else:
            active_statement = statement
        report["review_statement_sha256"] = hashlib.sha256(active_statement.encode("utf-8")).hexdigest()
        if conditional_packet is not None:
            report["conditional_packet"] = conditional_packet

        if mode == "explore":
            evidence_index: Dict[str, List[Dict[str, Any]]] = {}
            dependency_calls: List[Dict[str, Any]] = []
            for dependency_id in draft.get("dependencies", []):
                record = load_evidence_record(project_root, dependency_id)
                if record is not None:
                    evidence_index[dependency_id] = [record]
                dependency_calls.append(
                    {
                        "dependency_id": dependency_id,
                        "usage_locations": ["draft"],
                        "satisfied_here": "declared in draft metadata; verify applicability before formal review",
                    }
                )
            manifest = build_dependency_manifest(
                problem_id=problem_id,
                body_calls=dependency_calls,
                evidence_index=evidence_index,
                packet_suggested=list(problem.get("dependencies") or []),
                original_assumptions=list(problem.get("assumptions") or []),
                extra_assumptions=list(draft.get("conditional_assumptions") or []),
            )
            if conditional_packet is not None:
                review_packet = conditional_packet
            else:
                review_packet = {
                    "problem_id": problem_id,
                    "original_statement": statement,
                    "original_statement_sha256": hashlib.sha256(statement.encode("utf-8")).hexdigest(),
                    "review_statement": statement,
                    "final_statement": statement,
                    "assumptions": [],
                    "proof": draft["proof"],
                    "proof_sha256": hashlib.sha256(draft["proof"].encode("utf-8")).hexdigest(),
                    "is_original_proven": False,
                    "publication_scope": "candidate_only",
                }
            review_packet["dependency_manifest"] = manifest
            _save_json(run_dir / "dependency_manifest.json", manifest)
            _save_json(run_dir / "review_packet.json", review_packet)
            atomic_write_text(run_dir / "dependency_pack.md", render_dependency_markdown(manifest), root=run_dir)
            atomic_write_text(run_dir / "actual_review_preview.md", render_review_preview(review_packet, stage="actual"), root=run_dir)
            atomic_write_text(run_dir / "final_review_preview.md", render_review_preview(review_packet, stage="final"), root=run_dir)
            report["checks"]["explore_pack_written"] = True
            report["checks"]["verification_service_started"] = False
            report["checks"]["verified_blueprint_published"] = False
            report["artifacts"] = ledger.state["artifacts"]
            report["gpt_tasks"] = ledger.state["gpt_tasks"]
            report["step5_calls"] = ledger.state["step5_calls"]
            report["budgets"] = ledger.state["budgets"]
            report["safety"] = guard.summary()
            report["status"] = "explore_draft_ready"
            ledger.set_status("blocked", "explore_review", "local review pack ready; external review not authorized")
            _save_json(run_dir / "report.json", report)
            return report

        service.start()
        report["checks"]["verification_service_started"] = True

        def verify_with_gpt(kind: str, label: str, proof: str, review_statement: str) -> Dict[str, Any]:
            task = reserve_gpt_with_memory_check(
                ledger,
                kind,
                {
                    "label": label,
                    "statement_sha256": hashlib.sha256(review_statement.encode("utf-8")).hexdigest(),
                    "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
                },
                guard=guard,
                channel=(
                    "negative_control"
                    if kind == "verify_negative_control"
                    else "timeout_retry"
                    if kind == "verify_actual_retry"
                    else "normal"
                ),
            )
            try:
                result = worker.verify_proof(
                    review_statement,
                    proof,
                    timeout=verification_http_timeout_seconds(plan),
                )
                status = result.get("http_status")
                if type(status) is not int or status != 200:
                    raise RuntimeError(f"verification service returned HTTP {result.get('http_status')}")
                expected_statement_sha256 = hashlib.sha256(review_statement.encode("utf-8")).hexdigest()
                expected_proof_sha256 = hashlib.sha256(proof.encode("utf-8")).hexdigest()
                for field, expected in (
                    ("statement_sha256", expected_statement_sha256),
                    ("proof_sha256", expected_proof_sha256),
                ):
                    if field in result and result[field] != expected:
                        raise RuntimeError(f"worker-supplied {field} conflicts with locally computed hash")
                result.setdefault("statement_sha256", expected_statement_sha256)
                result.setdefault("proof_sha256", expected_proof_sha256)
                report_path = run_dir / "verification_reports" / f"{label}.json"
                _save_json(report_path, result)
                ledger.complete_gpt(task["task_id"], {"report_path": str(report_path), "http_status": result["http_status"]})
                report["verification_reports"][label] = str(report_path)
                return result
            except Exception as exc:
                ledger.fail_gpt(task["task_id"], f"{type(exc).__name__}: {exc}")
                raise

        ledger.set_status("running", "negative_control")
        negative_proof_sha256 = hashlib.sha256(plan["negative_control"]["proof"].encode("utf-8")).hexdigest()
        negative_statement_sha256 = hashlib.sha256(statement.encode("utf-8")).hexdigest()
        negative_checkpoint = ledger.get_checkpoint("negative_control")
        if negative_checkpoint is None:
            negative = _completed_report(
                ledger,
                "verify_negative_control",
                plan["negative_control"]["label"],
                run_dir=run_dir,
                expected_proof_sha256=negative_proof_sha256,
                expected_statement_sha256=negative_statement_sha256,
            )
            if negative is None:
                negative = verify_with_gpt(
                    "verify_negative_control",
                    plan["negative_control"]["label"],
                    plan["negative_control"]["proof"],
                    statement,
                )
            report["verification_reports"][plan["negative_control"]["label"]] = str(run_dir / "verification_reports" / f"{plan['negative_control']['label']}.json")
            ledger.set_checkpoint(
                "negative_control",
                {
                    "report": report["verification_reports"][plan["negative_control"]["label"]],
                    "proof_sha256": negative_proof_sha256,
                    "statement_sha256": negative_statement_sha256,
                },
            )
        else:
            negative = _load_actual_checkpoint(
                run_dir,
                "negative_control",
                negative_checkpoint,
                proof_sha256=negative_proof_sha256,
                statement_sha256=negative_statement_sha256,
            )
            report["verification_reports"][plan["negative_control"]["label"]] = negative_checkpoint["report"]
        if not strict_negative_control_rejection(negative):
            raise AutoError("negative control did not return HTTP 200 with verdict wrong and mathematical errors or gaps")
        report["checks"]["negative_control_rejected"] = True

        ledger.set_status("running", "verify_actual")
        current_proof_sha256 = hashlib.sha256(draft["proof"].encode("utf-8")).hexdigest()
        current_statement_sha256 = hashlib.sha256(active_statement.encode("utf-8")).hexdigest()
        actual_checkpoint = ledger.get_checkpoint("verify_actual_1")

        final_review_used = False
        revision_limit = max_auto_revisions(plan)
        latest_actual_number = 1
        latest_actual_label = "actual_1"
        latest_actual_checkpoint = actual_checkpoint
        for actual_number in range(2, revision_limit + 2):
            retry_checkpoint = ledger.get_checkpoint(f"verify_actual_{actual_number}")
            if retry_checkpoint is not None:
                latest_actual_number = actual_number
                latest_actual_label = f"actual_{actual_number}"
                latest_actual_checkpoint = retry_checkpoint
                report["verification_reports"][latest_actual_label] = retry_checkpoint["report"]
        draft_checkpoint = ledger.get_checkpoint("draft")
        embedded_pending = draft_checkpoint.get("pending_verification") if isinstance(draft_checkpoint, dict) else None
        recovering_revision_draft = bool(
            latest_actual_number == 1
            and isinstance(embedded_pending, dict)
            and embedded_pending.get("label") == "actual_2"
            and embedded_pending.get("proof_sha256") == current_proof_sha256
            and embedded_pending.get("statement_sha256") == current_statement_sha256
        )
        if latest_actual_number > 1:
            draft_checkpoint = ledger.get_checkpoint("draft")
            if not isinstance(draft_checkpoint, dict) or not draft_checkpoint.get("path"):
                raise AutoError("revised draft checkpoint is missing")
            draft = _load_draft_checkpoint(run_dir, draft_checkpoint)
            _validate_checked_draft(
                ledger,
                draft_checkpoint,
                draft,
                statement=statement,
                allow_conditional=allow_conditional,
            )
            if draft.get("proof_status", "unconditional") == "conditional":
                if not allow_conditional:
                    raise AutoError("conditional drafts are not allowed by this plan")
                conditional_packet = build_conditional_proposition(
                    statement,
                    draft.get("conditional_assumptions", []),
                    draft["proof"],
                    expected_original_sha256=hashlib.sha256(statement.encode("utf-8")).hexdigest(),
                )
                active_statement = conditional_packet["review_statement"]
            else:
                conditional_packet = None
                active_statement = statement
            report["proof_status"] = draft.get("proof_status", "unconditional")
            report["conditional_assumptions"] = draft.get("conditional_assumptions", [])
            report["review_statement_sha256"] = hashlib.sha256(active_statement.encode("utf-8")).hexdigest()
            if conditional_packet is not None:
                report["conditional_packet"] = conditional_packet
            current_proof_sha256 = hashlib.sha256(draft["proof"].encode("utf-8")).hexdigest()
            current_statement_sha256 = hashlib.sha256(active_statement.encode("utf-8")).hexdigest()
            actual = _load_actual_checkpoint(
                run_dir,
                latest_actual_label,
                latest_actual_checkpoint,
                proof_sha256=current_proof_sha256,
                statement_sha256=current_statement_sha256,
            )
        else:
            if recovering_revision_draft:
                if not isinstance(actual_checkpoint, dict) or not actual_checkpoint.get("report"):
                    raise AutoError("actual_1 verification checkpoint is missing during revised-draft recovery")
                actual_path = _confine_run_path(run_dir, actual_checkpoint["report"], field="actual_1 report path")
                actual = _load_json(actual_path)
                report["verification_reports"]["actual_1"] = actual_checkpoint["report"]
            elif actual_checkpoint is None:
                actual = _completed_report(
                    ledger,
                    "verify_actual",
                    "actual_1",
                    run_dir=run_dir,
                    expected_proof_sha256=current_proof_sha256,
                    expected_statement_sha256=current_statement_sha256,
                )
                if actual is None:
                    actual = verify_with_gpt("verify_actual", "actual_1", draft["proof"], active_statement)
                report["verification_reports"]["actual_1"] = str(run_dir / "verification_reports" / "actual_1.json")
                ledger.set_checkpoint(
                    "verify_actual_1",
                    {
                        "report": report["verification_reports"]["actual_1"],
                        "proof_sha256": current_proof_sha256,
                        "statement_sha256": current_statement_sha256,
                    },
                )
            else:
                actual = _load_actual_checkpoint(
                    run_dir,
                    "actual_1",
                    actual_checkpoint,
                    proof_sha256=current_proof_sha256,
                    statement_sha256=current_statement_sha256,
                )
                report["verification_reports"]["actual_1"] = actual_checkpoint["report"]
        if not strict_verification_pass(actual):
            for revision in range(latest_actual_number, revision_limit + 1):
                ledger.set_status("running", "revise")
                label = f"actual_{revision + 1}"
                pending = ledger.get_checkpoint("pending_verification")
                draft_checkpoint = ledger.get_checkpoint("draft")
                embedded_pending = draft_checkpoint.get("pending_verification") if isinstance(draft_checkpoint, dict) else None
                current_proof_sha256 = hashlib.sha256(draft["proof"].encode("utf-8")).hexdigest()
                current_statement_sha256 = hashlib.sha256(active_statement.encode("utf-8")).hexdigest()
                embedded_matches = bool(
                    isinstance(embedded_pending, dict)
                    and embedded_pending.get("label") == label
                    and embedded_pending.get("proof_sha256") == current_proof_sha256
                    and embedded_pending.get("statement_sha256") == current_statement_sha256
                )
                if embedded_matches:
                    if pending is None:
                        ledger.set_checkpoint("pending_verification", embedded_pending)
                    elif pending != embedded_pending:
                        raise AutoError("pending verification conflicts with the revised draft checkpoint")
                    pending = embedded_pending
                pending_matches = bool(
                    isinstance(pending, dict)
                    and pending.get("label") == label
                    and pending.get("proof_sha256") == current_proof_sha256
                    and pending.get("statement_sha256") == current_statement_sha256
                )
                if not pending_matches:
                    if isinstance(embedded_pending, dict) and embedded_pending.get("label") == label:
                        raise AutoError("draft checkpoint pending verification hashes do not match the current draft")
                    if latest_actual_number > 1 and embedded_pending is None:
                        raise AutoError("revised draft checkpoint is missing pending-verification metadata; manual recovery required")
                    revision_prompt = f"""Revise the Rethlas proof using the independent verification report.

Original statement:
{statement}

Current draft:
{draft['blueprint_markdown']}

Verification report:
{json.dumps(actual, ensure_ascii=False, indent=2)}

Fix every reported gap or critical error. Do not weaken the original statement. Return a complete corrected draft with no unresolved gaps.

{conditional_instruction}

{draft_contract}
"""
                    draft = make_draft(
                        f"auto_revise_after_verification_{revision}",
                        revision_prompt,
                        pending_label=label,
                        pending_actual_number=revision + 1,
                    )
                if draft.get("proof_status", "unconditional") == "conditional":
                    if not allow_conditional:
                        raise AutoError("conditional drafts are not allowed by this plan")
                    conditional_packet = build_conditional_proposition(
                        statement,
                        draft.get("conditional_assumptions", []),
                        draft["proof"],
                        expected_original_sha256=hashlib.sha256(statement.encode("utf-8")).hexdigest(),
                    )
                    active_statement = conditional_packet["review_statement"]
                else:
                    conditional_packet = None
                    active_statement = statement
                report["proof_status"] = draft.get("proof_status", "unconditional")
                report["conditional_assumptions"] = draft.get("conditional_assumptions", [])
                report["review_statement_sha256"] = hashlib.sha256(active_statement.encode("utf-8")).hexdigest()
                if conditional_packet is not None:
                    report["conditional_packet"] = conditional_packet
                pending_payload = {
                    "label": label,
                    "actual_number": revision + 1,
                    "draft_path": "draft.json",
                    "proof_sha256": hashlib.sha256(draft["proof"].encode("utf-8")).hexdigest(),
                    "statement_sha256": hashlib.sha256(active_statement.encode("utf-8")).hexdigest(),
                }
                if pending_matches and any(pending.get(key) != value for key, value in pending_payload.items()):
                    raise AutoError("pending verification metadata does not match the current draft")
                if not pending_matches:
                    ledger.set_checkpoint("pending_verification", pending_payload)
                actual = _completed_report(
                    ledger,
                    "verify_actual_retry",
                    label,
                    run_dir=run_dir,
                    expected_proof_sha256=pending_payload["proof_sha256"],
                    expected_statement_sha256=pending_payload["statement_sha256"],
                )
                if actual is None:
                    actual = verify_with_gpt("verify_actual_retry", label, draft["proof"], active_statement)
                report["verification_reports"][label] = str(run_dir / "verification_reports" / f"{label}.json")
                ledger.set_checkpoint(
                    f"verify_{label}",
                    {
                        "report": report["verification_reports"][label],
                        "proof_sha256": pending_payload["proof_sha256"],
                        "statement_sha256": pending_payload["statement_sha256"],
                    },
                )
                ledger.set_checkpoint("pending_verification", {**pending_payload, "status": "completed"})
                if strict_verification_pass(actual):
                    break
            else:
                raise AutoError(f"revised proof still failed strict verification after {revision_limit} revisions")
        ledger.set_status("running", "final_review")
        final_checkpoint = ledger.get_checkpoint("final_review")
        raw_final_review = _MISSING_FINAL_REVIEW
        if (run_dir / "final_review.json").is_file():
            raw_final_review = _load_json(run_dir / "final_review.json")
        final_proof_sha256 = hashlib.sha256(draft["proof"].encode("utf-8")).hexdigest()
        final_statement_sha256 = hashlib.sha256(active_statement.encode("utf-8")).hexdigest()
        final_blueprint_sha256 = _validate_checked_draft(
            ledger,
            ledger.get_checkpoint("draft"),
            draft,
            statement=statement,
            allow_conditional=allow_conditional,
        )
        if final_checkpoint is not None:
            review = _validate_final_review_checkpoint(
                ledger,
                final_checkpoint,
                expected_problem_id=problem_id,
                expected_run_id=run_id,
                raw_review=raw_final_review,
                proof_sha256=final_proof_sha256,
                statement_sha256=final_statement_sha256,
                blueprint_sha256=final_blueprint_sha256,
            )
            final_review_used = True
            if not review["approved"] or review["issues"]:
                raise AutoError(f"final GPT review did not approve the proof: {review['issues']}")
        elif raw_final_review is not _MISSING_FINAL_REVIEW:
            if not isinstance(raw_final_review, dict):
                raise AutoError("final_review.json is not a review object")
            validate_final_review(raw_final_review)
            task = _completed_final_review_task(
                ledger,
                review=raw_final_review,
                proof_sha256=final_proof_sha256,
                statement_sha256=final_statement_sha256,
                blueprint_sha256=final_blueprint_sha256,
            )
            if task is None:
                raise AutoError("final_review.json does not match a completed final review task for the current draft")
            final_checkpoint = _final_review_record(
                task["task_id"],
                raw_final_review,
                proof_sha256=final_proof_sha256,
                statement_sha256=final_statement_sha256,
                blueprint_sha256=final_blueprint_sha256,
            )
            ledger.set_checkpoint("final_review", final_checkpoint)
            review = raw_final_review
            final_review_used = True
            if not review["approved"] or review["issues"]:
                raise AutoError(f"final GPT review did not approve the proof: {review['issues']}")
        elif ledger.state["budgets"]["gpt_used"] >= ledger.state["budgets"]["gpt_max"]:
            report["final_review_mode"] = "verification_service"
            report["checks"]["codex_final_review_skipped_budget"] = True
        else:
            review_prompt = f"""Perform the final independent GPT review of this Rethlas proof candidate.
Work read-only. Check statement fidelity, lemma order, quantifiers, dependencies, and whether the proof is complete.

Original statement:
{statement}

Actual statement under review:
{active_statement}

Proof draft:
{draft['blueprint_markdown']}

Declared proof status:
{draft.get('proof_status', 'unconditional')}

Conditional assumptions:
{json.dumps(draft.get('conditional_assumptions', []), ensure_ascii=False)}

Return only JSON:
{{"approved": boolean, "issues": string[]}}
Set approved=true only when there are no mathematical or logical issues. If the proof is conditional, approve only when the conditional status and every assumption are explicit and the blueprint does not claim the original unconditional result.
"""
            task = reserve_gpt_with_memory_check(
                ledger,
                "final_review",
                {"proof_sha256": hashlib.sha256(draft['proof'].encode('utf-8')).hexdigest(),
                 "statement_sha256": hashlib.sha256(active_statement.encode('utf-8')).hexdigest(),
                 "blueprint_sha256": final_blueprint_sha256},
                guard=guard,
                channel="resume_review" if resume else "final_review",
            )
            try:
                review_result = codex.run(review_prompt, run_dir / "codex_final_review")
                try:
                    review = validate_final_review(extract_json_object(review_result["output"]))
                except ValueError as exc:
                    raise AutoError(f"publication blocked: {exc}") from exc
                _save_json(run_dir / "final_review.json", review)
                ledger.complete_gpt(task["task_id"], {"run_dir": review_result["run_dir"], "review": review})
                final_checkpoint = _final_review_record(
                    task["task_id"],
                    review,
                    proof_sha256=final_proof_sha256,
                    statement_sha256=final_statement_sha256,
                    blueprint_sha256=final_blueprint_sha256,
                )
                ledger.set_checkpoint("final_review", final_checkpoint)
            except Exception as exc:
                ledger.fail_gpt(task["task_id"], f"{type(exc).__name__}: {exc}")
                raise
            final_review_used = True
            if not review["approved"] or review["issues"]:
                raise AutoError(f"final GPT review did not approve the proof: {review['issues']}")
        report["checks"]["actual_proof_verified"] = True
        report["checks"]["final_review_used"] = final_review_used
        report["proof_status"] = draft.get("proof_status", "unconditional")
        report["conditional_assumptions"] = draft.get("conditional_assumptions", [])
        final_review_proof_sha256 = (
            final_checkpoint.get("proof_sha256") if final_review_used and isinstance(final_checkpoint, dict) else None
        )
        final_review_statement_sha256 = (
            final_checkpoint.get("statement_sha256") if final_review_used and isinstance(final_checkpoint, dict) else None
        )
        gate_reasons = strict_publication_gate(
            verification=actual,
            final_review=review if final_review_used else None,
            final_review_proof_sha256=final_review_proof_sha256,
            final_review_statement_sha256=final_review_statement_sha256,
            current_proof_sha256=hashlib.sha256(draft["proof"].encode("utf-8")).hexdigest(),
            current_statement_sha256=hashlib.sha256(active_statement.encode("utf-8")).hexdigest(),
            proof_status=report["proof_status"],
            is_original_claim=report["proof_status"] == "unconditional",
            negative_control_executed=report["checks"].get("negative_control_rejected"),
            negative_control_rejected=report["checks"].get("negative_control_rejected"),
        )
        if gate_reasons:
            raise AutoError("publication blocked: " + "; ".join(gate_reasons))
        report["artifacts"] = ledger.state["artifacts"]
        if report["proof_status"] == "conditional":
            conditional_path = run_dir / "conditional_verified.md"
            atomic_write_text(
                conditional_path,
                conditional_packet["final_statement"] + "\n\n" + draft["proof"] + "\n",
                root=run_dir,
            )
            ledger.state["artifacts"]["conditional"] = {
                "path": conditional_path.name,
                "sha256": hashlib.sha256(conditional_path.read_bytes()).hexdigest(),
                "scope": "conditional_only",
            }
            ledger.save()
            report["checks"]["conditional_artifact_written"] = True
            report["checks"]["verified_blueprint_published"] = False
            report["status"] = "conditional_ready"
            ledger.set_status("blocked", "conditional_publication", "conditional result kept outside original publication path")
        else:
            ledger.set_status("running", "publish")
            artifact = ledger.state["artifacts"]["blueprint"]
            if ledger.get_checkpoint("published") is None:
                published = worker.publish_verified(
                    problem_id,
                    actual["report"],
                    artifact["sha256"],
                    f"auto_{run_id}",
                )
                ledger.state["artifacts"]["verified"] = published
                ledger.save()
                published = _validate_published_checkpoint(ledger, published, artifact)
                ledger.set_checkpoint("published", published)
            else:
                published = _validate_published_checkpoint(
                    ledger,
                    ledger.get_checkpoint("published"),
                    artifact,
                    worker=worker,
                    problem_id=problem_id,
                )
            report["checks"]["verified_blueprint_published"] = True
            report["status"] = "completed"
            ledger.set_status("completed", "done")
        report["gpt_tasks"] = ledger.state["gpt_tasks"]
        report["step5_calls"] = ledger.state["step5_calls"]
        report["budgets"] = ledger.state["budgets"]
        report["safety"] = guard.summary() if guard is not None else {"mode": "strict", "allowed": 0, "blocked": 0, "by_action": {}, "attempts": []}
        _save_json(run_dir / "report.json", report)
        return report
    except Exception as exc:
        ledger.set_status("blocked", ledger.state.get("stage"), f"{type(exc).__name__}: {exc}")
        report["status"] = "blocked"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["gpt_tasks"] = ledger.state["gpt_tasks"]
        report["step5_calls"] = ledger.state["step5_calls"]
        report["budgets"] = ledger.state["budgets"]
        report["safety"] = guard.summary() if guard is not None else {"mode": "strict", "allowed": 0, "blocked": 0, "by_action": {}, "attempts": []}
        _save_json(run_dir / "report.json", report)
        return report
    finally:
        if mode == "strict":
            service.stop()
        if worker is not None:
            worker.close()

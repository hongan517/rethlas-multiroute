from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from .draft_protocol import build_conditional_proposition
from .final_review import completed_run_errors, is_approved_final_review, validate_canonical_run_dir
from .ledger import is_valid_task_id
from .paths import confine_output_dir, validate_path_component


SCHEMA_VERSION = 1
HISTORY_INDEX_MANIFEST_KEY = "__history_index__"


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(
    path: Path,
    root: Path,
    sources: Dict[str, Dict[str, Any]],
    issues: List[Dict[str, Any]],
    *,
    required: bool = False,
) -> Any | None:
    if not path.is_file():
        if required:
            issues.append({"type": "missing_file", "source": _relative(path, root)})
        return None
    try:
        raw = path.read_bytes()
        sources[_relative(path, root)] = {"sha256": _sha256(raw), "bytes": len(raw)}
        text = raw.decode("utf-8")
        payload = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        issues.append(
            {
                "type": "invalid_json",
                "source": _relative(path, root),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return None
    if not isinstance(payload, dict):
        issues.append(
            {
                "type": "wrong_shape",
                "source": _relative(path, root),
                "expected": "object",
                "actual": type(payload).__name__,
            }
        )
        return None
    return payload


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _record_invalid_container(
    issues: List[Dict[str, Any]],
    *,
    source: str,
    field: str,
    expected: str,
    value: Any,
) -> None:
    issues.append(
        {
            "type": "invalid_container",
            "source": source,
            "field": field,
            "expected": expected,
            "actual": type(value).__name__,
        }
    )


_HASH_FIELDS = ("sha256", "payload_sha256", "proof_sha256", "statement_sha256", "blueprint_sha256", "draft_sha256")


def _validate_hash_fields(
    container: Dict[str, Any],
    field_prefix: str,
    source: str,
    issues: List[Dict[str, Any]],
) -> None:
    for field in _HASH_FIELDS:
        if field in container and not isinstance(container[field], str):
            _record_invalid_container(
                issues,
                source=source,
                field=f"{field_prefix}.{field}" if field_prefix else field,
                expected="string",
                value=container[field],
            )


def _validate_string_list(
    container: Dict[str, Any],
    field: str,
    source: str,
    issues: List[Dict[str, Any]],
) -> None:
    if field not in container:
        return
    value = container[field]
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        _record_invalid_container(issues, source=source, field=field, expected="list of strings", value=value)


def final_review_shape_errors(payload: Any) -> list[str]:
    if not isinstance(payload, dict):
        return ["final_review must be an object"]
    errors: list[str] = []
    if type(payload.get("approved")) is not bool:
        errors.append("final_review.approved must be a boolean")
    issues = payload.get("issues")
    if not isinstance(issues, list) or any(not isinstance(item, str) for item in issues):
        errors.append("final_review.issues must be a list of strings")
    if "status" in payload:
        status = payload["status"]
        expected = "approved" if payload.get("approved") is True else "rejected"
        if type(status) is not str or status not in {"approved", "rejected"} or status != expected:
            errors.append("final_review.status must match approved")
    for field in ("simulated", "skipped", "budget_blocked"):
        if field in payload and type(payload[field]) is not bool:
            errors.append(f"final_review.{field} must be a boolean")
    return errors


def _validate_final_review_shape(
    payload: Any,
    field: str,
    source: str,
    issues: List[Dict[str, Any]],
) -> None:
    for error in final_review_shape_errors(payload):
        issues.append({"type": "invalid_final_review", "source": source, "field": field, "error": error})


def _validate_artifacts(
    container: Dict[str, Any],
    field: str,
    source: str,
    issues: List[Dict[str, Any]],
) -> None:
    if field not in container:
        return
    artifacts = container[field]
    if not isinstance(artifacts, dict):
        _record_invalid_container(issues, source=source, field=field, expected="object", value=artifacts)
        return
    for name, artifact in artifacts.items():
        artifact_field = f"{field}.{name}"
        if not isinstance(artifact, dict):
            _record_invalid_container(issues, source=source, field=artifact_field, expected="object", value=artifact)
            continue
        _validate_hash_fields(artifact, artifact_field, source, issues)
        if "path" in artifact and not isinstance(artifact["path"], str):
            _record_invalid_container(
                issues, source=source, field=f"{artifact_field}.path", expected="string", value=artifact["path"]
            )


def _validated_object_list(
    container: Dict[str, Any],
    field: str,
    source: str,
    issues: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if field not in container:
        return []
    value = container[field]
    if not isinstance(value, list):
        _record_invalid_container(issues, source=source, field=field, expected="list", value=value)
        return []
    objects: List[Dict[str, Any]] = []
    for index, item in enumerate(value):
        item_field = f"{field}[{index}]"
        if not isinstance(item, dict):
            _record_invalid_container(issues, source=source, field=item_field, expected="object", value=item)
            continue
        objects.append(item)
        for scalar_field in ("task_id", "call_id"):
            if scalar_field in item and not is_valid_task_id(item[scalar_field]):
                _record_invalid_container(
                    issues,
                    source=source,
                    field=f"{item_field}.{scalar_field}",
                    expected="non-empty string",
                    value=item[scalar_field],
                )
        for scalar_field in ("kind", "status", "reason", "stage", "branch"):
            if scalar_field in item and item[scalar_field] is not None and not isinstance(item[scalar_field], str):
                _record_invalid_container(
                    issues,
                    source=source,
                    field=f"{item_field}.{scalar_field}",
                    expected="string",
                    value=item[scalar_field],
                )
        for nested_field in ("metadata", "result"):
            if nested_field in item and not isinstance(item[nested_field], dict):
                _record_invalid_container(
                    issues,
                    source=source,
                    field=f"{item_field}.{nested_field}",
                    expected="object",
                    value=item[nested_field],
                )
        metadata = item.get("metadata")
        if isinstance(metadata, dict):
            _validate_hash_fields(metadata, f"{item_field}.metadata", source, issues)
        result = item.get("result")
        if isinstance(result, dict) and "review" in result:
            _validate_final_review_shape(result["review"], f"{item_field}.result.review", source, issues)
    return objects


def _validate_checkpoints(
    state: Dict[str, Any],
    state_source: str,
    issues: List[Dict[str, Any]],
) -> None:
    checkpoints = state.get("checkpoints")
    if not isinstance(checkpoints, dict):
        return
    for name, checkpoint in checkpoints.items():
        field = f"checkpoints.{name}"
        if not isinstance(checkpoint, dict):
            _record_invalid_container(issues, source=state_source, field=field, expected="object", value=checkpoint)
            continue
        if "task_id" in checkpoint and not is_valid_task_id(checkpoint["task_id"]):
            _record_invalid_container(
                issues,
                source=state_source,
                field=f"{field}.task_id",
                expected="non-empty string",
                value=checkpoint["task_id"],
            )
        _validate_hash_fields(checkpoint, field, state_source, issues)
        if "review" in checkpoint:
            _validate_final_review_shape(checkpoint["review"], f"{field}.review", state_source, issues)
        if "artifact" in checkpoint and not isinstance(checkpoint["artifact"], dict):
            _record_invalid_container(
                issues, source=state_source, field=f"{field}.artifact", expected="object", value=checkpoint["artifact"]
            )
        for scalar_field in ("path", "recommended_branch"):
            if scalar_field in checkpoint and not isinstance(checkpoint[scalar_field], str):
                _record_invalid_container(
                    issues,
                    source=state_source,
                    field=f"{field}.{scalar_field}",
                    expected="string",
                    value=checkpoint[scalar_field],
                )


def _validate_recovery_containers(
    state: Dict[str, Any],
    report: Dict[str, Any],
    state_source: str,
    report_source: str,
    issues: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    issue_count = len(issues)
    gpt_tasks = _validated_object_list(state, "gpt_tasks", state_source, issues)
    step5_calls = _validated_object_list(state, "step5_calls", state_source, issues)
    _validated_object_list(report, "gpt_tasks", report_source, issues)
    for container, field, source in (
        (state, "budgets", state_source),
        (state, "checkpoints", state_source),
        (report, "checks", report_source),
    ):
        if field in container and not isinstance(container[field], dict):
            _record_invalid_container(
                issues,
                source=source,
                field=field,
                expected="object",
                value=container[field],
            )
    _validate_artifacts(state, "artifacts", state_source, issues)
    _validate_artifacts(report, "artifacts", report_source, issues)
    _validate_checkpoints(state, state_source, issues)
    budgets = state.get("budgets")
    if isinstance(budgets, dict):
        for field in ("step5_max", "step5_used", "gpt_max", "gpt_used", "max_seconds"):
            if field in budgets and type(budgets[field]) not in {int, float}:
                _record_invalid_container(
                    issues,
                    source=state_source,
                    field=f"budgets.{field}",
                    expected="number",
                    value=budgets[field],
                )
    checks = report.get("checks")
    if isinstance(checks, dict):
        for field, value in checks.items():
            if type(value) is not bool:
                _record_invalid_container(
                    issues, source=report_source, field=f"checks.{field}", expected="boolean", value=value
                )
    for container, source, fields in (
        (state, state_source, ("status", "stage", "problem_id")),
        (report, report_source, ("status", "stage", "problem_id", "run_id")),
    ):
        for field in fields:
            if field in container and not isinstance(container[field], str):
                _record_invalid_container(
                    issues, source=source, field=field, expected="string", value=container[field]
                )
    if "conditional_packet" in report:
        packet = report["conditional_packet"]
        if not isinstance(packet, dict):
            _record_invalid_container(
                issues, source=report_source, field="conditional_packet", expected="object", value=packet
            )
        else:
            _validate_string_list(packet, "assumptions", report_source, issues)
            _validate_hash_fields(packet, "conditional_packet", report_source, issues)
            for field in ("review_statement", "review_statement_sha256", "original_statement_sha256"):
                if field in packet and not isinstance(packet[field], str):
                    _record_invalid_container(
                        issues,
                        source=report_source,
                        field=f"conditional_packet.{field}",
                        expected="string",
                        value=packet[field],
                    )
    return gpt_tasks, step5_calls, len(issues) == issue_count


def _failure_category(message: str) -> str:
    lowered = message.lower()
    if "504" in lowered:
        return "verification_timeout"
    if "timeoutexpired" in lowered:
        return "process_timeout"
    if "no assistant content" in lowered or "emptyresponsebody" in lowered:
        return "empty_sse"
    if "truncated" in lowered:
        return "truncated_output"
    if "unresolved gaps" in lowered:
        return "draft_contract_gap"
    if "invalid \\escape" in lowered or "json" in lowered and "parse" in lowered:
        return "json_parse_error"
    if "proof must" in lowered:
        return "draft_contract_mismatch"
    return "technical_failure"


def _extract_raw_candidates(
    run_dir: Path,
    root: Path,
    sources: Dict[str, Dict[str, Any]],
    issues: List[Dict[str, Any]],
    step5_calls: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    calls_by_id = {str(call.get("call_id")): call for call in step5_calls}
    candidates: List[Dict[str, Any]] = []
    for path in sorted((run_dir / "step5").glob("*.json")):
        payload = _read_json(path, root, sources, issues)
        if not isinstance(payload, dict):
            continue
        response = payload.get("response") if isinstance(payload.get("response"), dict) else {}
        call = calls_by_id.get(path.stem, {})
        content = response.get("content")
        candidate: Dict[str, Any] = {
            "call_id": path.stem,
            "source": _relative(path, root),
            "call_status": call.get("status"),
            "reason": call.get("reason"),
            "finish_reason": response.get("finish_reason"),
            "http_status": response.get("http_status"),
            "ok": response.get("ok"),
            "parse_status": "not_attempted",
        }
        if isinstance(content, str) and content.strip():
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError as exc:
                candidate["parse_status"] = "invalid_json"
                candidate["parse_error"] = str(exc)
            else:
                candidate["parse_status"] = "parsed"
                if isinstance(parsed, dict):
                    candidate["has_proof"] = bool(parsed.get("proof") or parsed.get("proof_or_counterexample"))
                    candidate["proof_status"] = parsed.get("proof_status")
                    candidate["unresolved_gaps"] = _as_list(parsed.get("unresolved_gaps"))
                    candidate["conditional_assumptions"] = _as_list(parsed.get("conditional_assumptions"))
                else:
                    candidate["has_proof"] = False
        else:
            candidate["parse_status"] = "empty_content"
        candidates.append(candidate)
    return candidates


def _verification_view(
    run_dir: Path,
    root: Path,
    sources: Dict[str, Dict[str, Any]],
    issues: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    actual: List[Dict[str, Any]] = []
    negative: List[Dict[str, Any]] = []
    other: List[Dict[str, Any]] = []
    for path in sorted((run_dir / "verification_reports").glob("*.json")):
        wrapped = _read_json(path, root, sources, issues)
        if not isinstance(wrapped, dict):
            continue
        report = wrapped.get("report") if isinstance(wrapped.get("report"), dict) else {}
        details = report.get("verification_report") if isinstance(report.get("verification_report"), dict) else {}
        errors = details.get("critical_errors")
        gaps = details.get("gaps")
        label = path.stem
        match = re.fullmatch(r"actual_(\d+)", label)
        item = {
            "label": label,
            "stage": "negative_control" if label.startswith(("nc_", "negative_control")) else "verification",
            "attempt": int(match.group(1)) if match else None,
            "source": _relative(path, root),
            "statement_sha256": wrapped.get("statement_sha256"),
            "proof_sha256": wrapped.get("proof_sha256"),
            "verdict": report.get("verdict"),
            "errors": _as_list(errors),
            "gaps": _as_list(gaps),
            "errors_field_present": isinstance(errors, list),
            "gaps_field_present": isinstance(gaps, list),
            "http_status": wrapped.get("http_status"),
        }
        if item["stage"] == "negative_control":
            negative.append(item)
        elif label.startswith("actual_"):
            actual.append(item)
        else:
            other.append(item)
    actual.sort(key=lambda item: (item["attempt"] is None, item["attempt"] or 0, item["label"]))
    return actual, negative, other


def _final_review_view(
    run_dir: Path,
    state: Dict[str, Any],
    report: Dict[str, Any],
    root: Path,
    sources: Dict[str, Dict[str, Any]],
    issues: List[Dict[str, Any]],
    *,
    current_proof_sha256: str | None,
    current_statement_sha256: str | None,
    current_blueprint_sha256: str | None,
    identity_ok: bool,
    state_shape_ok: bool,
) -> Dict[str, Any]:
    path = run_dir / "final_review.json"
    payload = _read_json(path, root, sources, issues)
    if path.is_file() and not isinstance(payload, dict):
        return {
            "status": "unbound",
            "current_version_status": "unbound",
            "approved": None,
            "issues": [],
            "proof_sha256": None,
            "statement_sha256": None,
            "blueprint_sha256": None,
            "source": _relative(path, root),
        }
    proof_sha256 = None
    statement_sha256 = None
    blueprint_sha256 = None
    completed_task = None
    checkpoints = state.get("checkpoints", {}) if isinstance(state.get("checkpoints", {}), dict) else {}
    checkpoint_present = "final_review" in checkpoints
    checkpoint = checkpoints.get("final_review")
    checkpoint_task_id = checkpoint.get("task_id") if isinstance(checkpoint, dict) else None
    tasks = [task for task in _as_list(state.get("gpt_tasks")) if isinstance(task, dict)]
    if checkpoint_task_id is not None:
        completed_task = next(
            (
                task
                for task in tasks
                if task.get("task_id") == checkpoint_task_id
                and task.get("kind") == "final_review"
                and task.get("status") == "completed"
            ),
            None,
        )
    if completed_task is None:
        for task in reversed(tasks):
            if task.get("kind") == "final_review" and task.get("status") == "completed":
                completed_task = task
                metadata = task.get("metadata", {}) if isinstance(task.get("metadata"), dict) else {}
                proof_sha256 = metadata.get("proof_sha256")
                statement_sha256 = metadata.get("statement_sha256")
                blueprint_sha256 = metadata.get("blueprint_sha256")
                break
    else:
        metadata = completed_task.get("metadata", {}) if isinstance(completed_task.get("metadata"), dict) else {}
        proof_sha256 = metadata.get("proof_sha256")
        statement_sha256 = metadata.get("statement_sha256")
        blueprint_sha256 = metadata.get("blueprint_sha256")
    if isinstance(payload, dict):
        payload_shape_errors = final_review_shape_errors(payload)
        for error in payload_shape_errors:
            issues.append({"type": "invalid_final_review", "source": _relative(path, root), "error": error})
        payload_shape_ok = not payload_shape_errors
        status = "approved" if is_approved_final_review(payload) else "rejected"
        if not state_shape_ok or not payload_shape_ok:
            status = "unbound"
        hashes_present = bool(
            proof_sha256
            and statement_sha256
            and blueprint_sha256
            and current_proof_sha256
            and current_statement_sha256
            and current_blueprint_sha256
        )
        hashes_match = hashes_present and (
            proof_sha256 == current_proof_sha256
            and statement_sha256 == current_statement_sha256
            and blueprint_sha256 == current_blueprint_sha256
        )
        result = completed_task.get("result", {}) if isinstance(completed_task, dict) else {}
        task_review = result.get("review") if isinstance(result, dict) else None
        task_identity_valid = is_valid_task_id(completed_task.get("task_id")) if isinstance(completed_task, dict) else False
        checkpoint_valid = True
        if checkpoint_present:
            payload_sha256 = hashlib.sha256(
                json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            checkpoint_valid = bool(
                isinstance(checkpoint, dict)
                and is_valid_task_id(checkpoint.get("task_id"))
                and isinstance(completed_task, dict)
                and checkpoint.get("task_id") == completed_task.get("task_id")
                and checkpoint.get("payload_sha256") == payload_sha256
                and checkpoint.get("proof_sha256") == proof_sha256
                and checkpoint.get("statement_sha256") == statement_sha256
                and checkpoint.get("blueprint_sha256") == blueprint_sha256
                and checkpoint.get("review") == payload
            )
        if not identity_ok or not payload_shape_ok:
            current_version_status = "unbound"
        elif hashes_match and task_review == payload and checkpoint_valid and task_identity_valid:
            current_version_status = status
        elif hashes_present and hashes_match:
            current_version_status = "unbound"
        elif hashes_present:
            current_version_status = "stale"
        else:
            current_version_status = "unbound"
        return {
            "status": status,
            "current_version_status": current_version_status,
            "approved": payload.get("approved") if state_shape_ok and payload_shape_ok else None,
            "issues": _as_list(payload.get("issues")) if payload_shape_ok else [],
            "proof_sha256": proof_sha256,
            "statement_sha256": statement_sha256,
            "blueprint_sha256": blueprint_sha256,
            "source": _relative(path, root),
        }
    failed = any(
        task.get("kind") == "final_review" and task.get("status") == "failed"
        for task in tasks
    )
    if failed:
        status = "failed"
    else:
        checks = report.get("checks", {})
        skipped = isinstance(checks, dict) and checks.get("codex_final_review_skipped_budget") is True
        if not skipped and state.get("status") == "completed":
            budgets = state.get("budgets", {})
            if isinstance(budgets, dict):
                used = budgets.get("gpt_used")
                maximum = budgets.get("gpt_max")
                skipped = (
                    type(used) in {int, float}
                    and type(maximum) in {int, float}
                    and used >= maximum
                )
        status = "skipped_budget" if skipped else "not_executed"
    if not state_shape_ok:
        status = "unbound"
    return {
        "status": status,
        "current_version_status": status if state_shape_ok else "unbound",
        "approved": None,
        "issues": [],
        "proof_sha256": proof_sha256,
        "statement_sha256": statement_sha256,
        "blueprint_sha256": blueprint_sha256,
        "source": None,
    }


def _next_action(problem_id: str, state: Dict[str, Any], artifact: Dict[str, Any], review: Dict[str, Any]) -> Dict[str, str]:
    stage = state.get("stage")
    final = review["final"]
    final_current_status = final.get("current_version_status", final["status"])
    if problem_id == "V6_01" and final["status"] == "rejected":
        return {"category": "repair_dependency_evidence", "detail": "补 V1_04 的可见截断估计、使用位置与通过证据；正文不重写。", "offline_continue": "yes"}
    if problem_id == "V6_02" and final["status"] == "rejected":
        return {"category": "local_revision", "detail": "局部复核截断乘子与误差估计；禁止添加 0≤χ0≤1。", "offline_continue": "preparation_only"}
    if problem_id == "V5_03":
        return {"category": "prepare_conditional_review", "detail": "将原命题与 P∧H⇒Q 分开，固定 H 的量词并生成条件待审包。", "offline_continue": "yes"}
    if problem_id == "V4_03":
        return {"category": "prepare_route_and_subproblems", "detail": "路由超时，无实际证明判定；准备两个好端的局部 E→D 与 E 传播子题。", "offline_continue": "yes"}
    if problem_id == "V4_04":
        return {"category": "new_math_derivation", "detail": "输出截断后为空；准备 G1/G2/G3 共同选球子题，不写成反例或反复数学失败。", "offline_continue": "preparation_only"}
    if problem_id == "V6_03":
        return {"category": "recover_readable_draft_then_local_revision", "detail": "先恢复可读草稿，再核对幂次、符号与有限覆盖外余项；保留数学错误与后续技术失败。", "offline_continue": "preparation_only"}
    if problem_id == "V6_04":
        return {"category": "decompose_gap", "detail": "围绕有限个局部 PS 截断球外余项建立具体子题；标记疑似重述目标。", "offline_continue": "preparation_only"}
    if stage == "verify_actual" and "504" in str(state.get("last_error", "")):
        return {"category": "reconcile_timeout", "detail": "正式审查 504；先查原任务结果文件、进程与输入摘要，状态不明保持待核。", "offline_continue": "yes"}
    if stage == "negative_control" and "504" in str(state.get("last_error", "")):
        return {"category": "reconcile_timeout", "detail": "负对照 504；先查原任务结果文件、进程与输入摘要，不自动重发。", "offline_continue": "yes"}
    if state.get("status") == "completed" and final_current_status == "approved":
        return {"category": "archive_verified", "detail": "保留原始终审与发布记录。", "offline_continue": "yes"}
    if state.get("status") == "completed" and final_current_status == "skipped_budget":
        return {"category": "queue_final_review", "detail": "严格审查通过但终审因预算跳过；只生成待审包，不回写历史。", "offline_continue": "yes"}
    if artifact["kind"] in {"partial", "recoverable_candidate", "none"}:
        return {"category": "new_math_derivation", "detail": "从最后有效片段或首个缺口继续；离线仅能准备任务包。", "offline_continue": "preparation_only"}
    if review["actual"]:
        return {"category": "local_revision", "detail": "根据最近一次实际审查意见做局部修订，并保留旧版判定。", "offline_continue": "preparation_only"}
    return {"category": "queue_review", "detail": "材料完整后进入独立待审队列。", "offline_continue": "yes"}


def build_recovery_view(project_root: Path, run_dir: Path) -> Dict[str, Any]:
    project_root = Path(project_root)
    run_dir = Path(run_dir)
    run_dir = validate_canonical_run_dir(project_root, run_dir.parent.name, run_dir)
    problem_id = run_dir.parent.name.removeprefix("paper_")
    run_id = run_dir.name.removeprefix("auto_")
    sources: Dict[str, Dict[str, Any]] = {}
    issues: List[Dict[str, Any]] = []
    state_payload = _read_json(run_dir / "state.json", project_root, sources, issues, required=True)
    report_payload = _read_json(run_dir / "report.json", project_root, sources, issues, required=True)
    required_shape_ok = isinstance(state_payload, dict) and isinstance(report_payload, dict)
    state = state_payload if isinstance(state_payload, dict) else {}
    report = report_payload if isinstance(report_payload, dict) else {}
    gpt_tasks, step5_calls, containers_shape_ok = _validate_recovery_containers(
        state,
        report,
        _relative(run_dir / "state.json", project_root),
        _relative(run_dir / "report.json", project_root),
        issues,
    )
    state_shape_ok = required_shape_ok and containers_shape_ok
    reported_run_dir = report.get("run_dir")
    if reported_run_dir is None:
        report_run_matches = True
    elif isinstance(reported_run_dir, str) and reported_run_dir.strip():
        reported_run_path = Path(reported_run_dir)
        if not reported_run_path.is_absolute():
            reported_run_path = project_root / reported_run_path
        report_run_matches = reported_run_path.resolve() == run_dir.resolve()
    else:
        report_run_matches = False
    identity_ok = state_shape_ok and not completed_run_errors(
        state,
        report,
        problem_id=problem_id,
        run_id=run_id,
    ) and report_run_matches
    library_path = project_root / "lemma_library" / f"{problem_id}.json"
    library = _read_json(library_path, project_root, sources, issues)
    library = library if isinstance(library, dict) else {}

    draft_path = run_dir / "draft.json"
    draft = _read_json(draft_path, project_root, sources, issues)
    draft = draft if isinstance(draft, dict) else None
    raw_candidates = _extract_raw_candidates(
        run_dir,
        project_root,
        sources,
        issues,
        step5_calls,
    )
    actual, negative, other = _verification_view(run_dir, project_root, sources, issues)

    proof = draft.get("proof") if draft else None
    blueprint = draft.get("blueprint_markdown") if draft else None
    proof_sha256 = _sha256(proof.encode("utf-8")) if isinstance(proof, str) else None
    blueprint_sha256 = _sha256(blueprint.encode("utf-8")) if isinstance(blueprint, str) else None
    conditional_assumptions = _as_list(draft.get("conditional_assumptions")) if draft else []
    unresolved_gaps = _as_list(draft.get("unresolved_gaps")) if draft else []
    original_statement = library.get("original_statement")
    statement_sha256 = _sha256(original_statement.encode("utf-8")) if isinstance(original_statement, str) else None
    if draft and (draft.get("proof_status") == "conditional" or conditional_assumptions):
        try:
            conditional_packet = build_conditional_proposition(
                original_statement,
                conditional_assumptions,
                proof,
            )
        except ValueError as exc:
            issues.append({"type": "invalid_conditional_packet", "source": _relative(draft_path, project_root), "error": str(exc)})
        else:
            statement_sha256 = _sha256(conditional_packet["review_statement"].encode("utf-8"))
    final = _final_review_view(
        run_dir,
        state,
        report,
        project_root,
        sources,
        issues,
        current_proof_sha256=proof_sha256,
        current_statement_sha256=statement_sha256,
        current_blueprint_sha256=blueprint_sha256,
        identity_ok=identity_ok,
        state_shape_ok=state_shape_ok,
    )
    has_proof = isinstance(proof, str) and bool(proof.strip())
    if draft and has_proof:
        if draft.get("proof_status") == "conditional" or conditional_assumptions:
            kind = "conditional_candidate"
        elif draft.get("kind") == "partial" or unresolved_gaps:
            kind = "partial"
        else:
            kind = "complete_candidate"
    elif any(item.get("has_proof") for item in raw_candidates):
        recoverable = [item for item in raw_candidates if item.get("has_proof")]
        kind = "partial" if any(item.get("unresolved_gaps") or item.get("finish_reason") == "length" for item in recoverable) else "recoverable_candidate"
    else:
        kind = "none"

    first_gap = None
    if unresolved_gaps:
        first_gap = unresolved_gaps[0]
    else:
        for item in raw_candidates:
            if item.get("unresolved_gaps"):
                first_gap = item["unresolved_gaps"][0]
                break
    if first_gap is None and final["status"] == "rejected" and final.get("issues"):
        first_gap = final["issues"][0]
    if first_gap is None:
        for item in reversed(actual):
            if not proof_sha256 or not statement_sha256:
                continue
            if not item.get("proof_sha256") or not item.get("statement_sha256"):
                continue
            if item["proof_sha256"] != proof_sha256 or item["statement_sha256"] != statement_sha256:
                continue
            if item["gaps"]:
                first_gap = item["gaps"][0]
                break
            if item["errors"]:
                first_gap = item["errors"][0]
                break

    technical_failures: List[Dict[str, Any]] = []
    for call in step5_calls:
        if call.get("status") == "failed":
            message = str(call.get("error", ""))
            technical_failures.append(
                {
                    "type": _failure_category(message),
                    "stage": "step5",
                    "task_id": call.get("call_id"),
                    "reason": call.get("reason"),
                    "message": message,
                    "source": "state.json",
                }
            )
    for task in gpt_tasks:
        if task.get("status") == "failed":
            message = str(task.get("error", ""))
            metadata = task.get("metadata")
            technical_failures.append(
                {
                    "type": _failure_category(message),
                    "stage": task.get("kind"),
                    "task_id": task.get("task_id"),
                    "label": metadata.get("label") if isinstance(metadata, dict) else None,
                    "message": message,
                    "source": "state.json",
                }
            )

    math_findings: List[Dict[str, Any]] = []
    for item in actual:
        for field, key in (("errors", "critical_error"), ("gaps", "gap")):
            for finding in item[field]:
                if isinstance(finding, dict):
                    math_findings.append(
                        {
                            "type": key,
                            "label": item["label"],
                            "attempt": item["attempt"],
                            "proof_sha256": item["proof_sha256"],
                            "statement_sha256": item["statement_sha256"],
                            "current_version": bool(
                                item.get("proof_sha256") == proof_sha256
                                and item.get("statement_sha256") == statement_sha256
                            ),
                            "source": item["source"],
                            "location": finding.get("location"),
                            "issue": finding.get("issue"),
                        }
                    )

    body_text = "\n".join(
        text for text in (proof, blueprint) if isinstance(text, str)
    )
    body_references = sorted(set(re.findall(r"\bV\d_\d\d\b", body_text)))
    current_actual = [
        item for item in actual
        if item.get("proof_sha256") == proof_sha256 and item.get("statement_sha256") == statement_sha256
    ]
    current_reviewed = bool(proof_sha256 and statement_sha256 and current_actual)
    review = {
        "actual": actual,
        "current_actual": current_actual,
        "negative_controls": negative,
        "other": other,
        "math_findings": math_findings,
        "final": final,
        "current_version_reviewed": current_reviewed,
    }
    artifact = {
        "kind": kind,
        "version": proof_sha256[:12] if proof_sha256 else None,
        "draft_source": _relative(draft_path, project_root) if draft else None,
        "proof_sha256": proof_sha256,
        "statement_sha256": statement_sha256,
        "blueprint_sha256": blueprint_sha256,
        "proof_status": draft.get("proof_status") if draft else None,
        "conditional_assumptions": conditional_assumptions,
        "unresolved_gaps": unresolved_gaps,
        "first_unresolved_step": first_gap,
        "raw_candidates": raw_candidates,
    }
    execution = {
        "status": state.get("status"),
        "stage": state.get("stage"),
        "last_error": _redact_local_paths(state.get("last_error")),
        "safe_resume_stage": state.get("stage") if state.get("status") != "completed" else None,
        "technical_failures": technical_failures,
        "budgets": state.get("budgets", {}) if isinstance(state.get("budgets", {}), dict) else {},
        "gpt_task_count": len(gpt_tasks),
        "step5_call_count": len(step5_calls),
        "gpt_task_kinds": dict(sorted(Counter(str(task.get("kind")) for task in gpt_tasks).items())),
    }
    dependencies = {
        "packet_suggested": _as_list(library.get("dependencies")),
        "body_references": body_references,
        "draft_declared": _as_list(draft.get("dependencies")) if draft else [],
        "original_assumptions": _as_list(library.get("actual_assumptions")),
        "extra_assumptions": conditional_assumptions,
    }
    next_action = _next_action(problem_id, state, artifact, review)
    return {
        "stable_id": f"{problem_id}@{run_id}",
        "problem_id": problem_id,
        "run_id": run_id,
        "run_dir": _relative(run_dir, project_root),
        "reused": bool(library.get("reused")),
        "execution": execution,
        "artifact": artifact,
        "review": review,
        "dependencies": dependencies,
        "next_action": next_action,
        "source_manifest": sources,
        "issues": issues,
    }


def discover_selected_runs(
    project_root: Path,
    config: Dict[str, Any] | None = None,
) -> List[Dict[str, str]]:
    project_root = Path(project_root)
    config = config or {}
    batch_report_path = project_root / config.get("batch_report", "lemma_library/batch_report.json")
    batch = json.loads(batch_report_path.read_text(encoding="utf-8"))
    entries = _as_list(batch.get("entries"))
    if not entries:
        raise ValueError("batch report has no entries")
    selected = config.get("selected_runs")
    runs: List[Dict[str, str]] = []
    for problem_id in entries:
        if not isinstance(problem_id, str):
            raise ValueError("batch report entries must be problem id strings")
        validate_path_component(problem_id, "problem_id")
        candidates = [
            validate_canonical_run_dir(project_root, problem_id, path)
            for path in sorted((project_root / "runs" / f"paper_{problem_id}").glob("auto_*"))
        ]
        if selected:
            run_id = selected.get(problem_id)
            validate_path_component(run_id, "run_id")
            candidates = [path for path in candidates if path.name == f"auto_{run_id}"]
        if len(candidates) != 1:
            raise ValueError(
                f"expected exactly one selected run for {problem_id}, found {len(candidates)}; "
                "set selected_runs explicitly"
            )
        run_dir = candidates[0]
        report_path = run_dir / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        run_id = str(report.get("run_id") or run_dir.name.removeprefix("auto_"))
        runs.append({"problem_id": problem_id, "run_id": run_id, "run_dir": run_dir})
    return runs


def _statistics(views: List[Dict[str, Any]]) -> Dict[str, Any]:
    final_counts = Counter(view["review"]["final"]["status"] for view in views)
    artifact_counts = Counter(view["artifact"]["kind"] for view in views)
    stage_counts = Counter(str(view["execution"]["stage"]) for view in views)
    first_pass = 0
    revised_pass = 0
    final_rejected_revised = 0
    for view in views:
        actual = view["review"]["actual"]
        first = next((item for item in actual if item["attempt"] == 1), None)
        passed = any(item.get("verdict") == "correct" for item in actual)
        if first and first.get("verdict") == "correct":
            first_pass += 1
        elif passed:
            revised_pass += 1
            if view["review"]["final"]["status"] == "rejected":
                final_rejected_revised += 1
    all_calls = [call for view in views for call in view["execution"]["technical_failures"]]
    gpt_kind_counts: Counter[str] = Counter()
    for view in views:
        for kind, count in view["execution"].get("gpt_task_kinds", {}).items():
            gpt_kind_counts[kind] += count
    return {
        "total_problems": len(views),
        "old_system_success": sum(view["execution"]["status"] == "completed" for view in views),
        "old_system_failed": sum(view["execution"]["status"] != "completed" for view in views),
        "actual_proof_judgments": sum(bool(view["review"]["actual"]) for view in views),
        "no_actual_proof_judgment": sum(not view["review"]["actual"] for view in views),
        "actual_first_pass": first_pass,
        "actual_revised_pass": revised_pass,
        "final_rejected_among_revised": final_rejected_revised,
        "final_review": dict(sorted(final_counts.items())),
        "artifact_kinds": dict(sorted(artifact_counts.items())),
        "stages": dict(sorted(stage_counts.items())),
        "gpt_tasks": sum(view["execution"].get("gpt_task_count", 0) for view in views),
        "gpt_tasks_new": sum(view["execution"].get("gpt_task_count", 0) for view in views if not view["reused"]),
        "gpt_task_kinds": dict(sorted(gpt_kind_counts.items())),
        "step5_requests": sum(view["execution"].get("step5_call_count", 0) for view in views),
        "step5_requests_new": sum(view["execution"].get("step5_call_count", 0) for view in views if not view["reused"]),
        "step5_failed_lines": sum(item["stage"] == "step5" for item in all_calls),
        "draft_gap_rejections": sum(item["type"] == "draft_contract_gap" for item in all_calls),
        "negative_control_reports": sum(len(view["review"]["negative_controls"]) for view in views),
        "negative_control_tasks": gpt_kind_counts.get("verify_negative_control", 0),
        "actual_reports": sum(len(view["review"]["actual"]) for view in views),
        "actual_review_tasks": gpt_kind_counts.get("verify_actual", 0) + gpt_kind_counts.get("verify_actual_retry", 0),
        "reused_runs": sum(view["reused"] for view in views),
    }


def _reference_comparison(statistics: Dict[str, Any], references: Dict[str, Any]) -> Dict[str, Any]:
    comparison: Dict[str, Any] = {}
    for key, expected in references.items():
        if key not in statistics:
            continue
        actual = statistics[key]
        comparison[key] = {"expected": expected, "actual": actual, "matches": actual == expected}
    return comparison


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _review_evidence(view: Dict[str, Any]) -> str:
    artifact = view["artifact"]
    actual = view["review"]["actual"]
    evidence = []
    if actual:
        latest = actual[-1]
        current = (
            latest.get("proof_sha256") == artifact.get("proof_sha256")
            and latest.get("statement_sha256") == artifact.get("statement_sha256")
        )
        prefix = "" if current else "stale_historical_"
        proof_hash = latest.get("proof_sha256") or "no-hash"
        evidence.append(f"{prefix}{latest['label']}={latest.get('verdict')} ({proof_hash[:12]})")
    else:
        evidence.append("无实际判定")
    final = view["review"]["final"]
    final_status = final.get("current_version_status", final["status"])
    evidence.append(f"final={final_status}" if final_status != "stale" else f"stale_historical_final={final['status']}")
    return "; ".join(evidence)


def _recovery_markdown(views: List[Dict[str, Any]]) -> str:
    lines = [
        "# 26 题恢复清单" if len(views) == 26 else f"# {len(views)} 题恢复清单",
        "",
        "| 题号 | 最后有效版本 | 审查证据 | 当前缺口 | 下一动作 | 可否离线继续 |",
        "|---|---|---|---|---|---|",
    ]
    for view in views:
        artifact = view["artifact"]
        evidence = [_review_evidence(view)]
        gap = artifact.get("first_unresolved_step")
        if isinstance(gap, dict):
            gap = gap.get("issue") or gap.get("location") or "见审查报告"
        lines.append(
            "| {problem_id} | {version} | {evidence} | {gap} | {action} | {offline} |".format(
                problem_id=view["problem_id"],
                version=artifact.get("version") or "无",
                evidence="; ".join(evidence).replace("|", "\\|"),
                gap=str(gap or "来源待核").replace("|", "\\|"),
                action=view["next_action"]["category"],
                offline=view["next_action"]["offline_continue"],
            )
        )
    return "\n".join(lines) + "\n"


def _recovery_csv(views: List[Dict[str, Any]]) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["题号", "运行号", "最后有效版本", "审查证据", "当前缺口", "下一动作", "可否离线继续"])
    for view in views:
        latest = view["review"]["actual"][-1] if view["review"]["actual"] else None
        evidence = _review_evidence(view)
        writer.writerow(
            [
                view["problem_id"],
                view["run_id"],
                view["artifact"].get("version") or "无",
                evidence,
                json.dumps(view["artifact"].get("first_unresolved_step"), ensure_ascii=False),
                view["next_action"]["category"],
                view["next_action"]["offline_continue"],
            ]
        )
    return output.getvalue()


_LOCAL_PATH_PATTERNS = (
    re.compile(r"(?i)(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s\"'<>]+"),
    # A TeX line break such as \\[1mm] is not a UNC path.
    re.compile(r"\\\\(?!\[)[^\s\"'<>]+"),
)
_URL_PATTERN = re.compile(r"(?i)(?<![A-Za-z0-9])(?:https?://|ftp://|www\.|//)[^\s\"'<>`]+")

# A leading slash is a path only at a token boundary. Relative math, URL
# separators, and slashes immediately after math closing delimiters stay intact.
# Common prose delimiters (including full-width punctuation) terminate a path
# so they cannot hide an adjacent absolute path or turn nearby math into one.
_POSIX_PATH_PATTERN = re.compile(r"(?<![A-Za-z0-9_./])/(?!/)[^\s/\"'`<>|，。；、！？：]+(?:/[^\s/\"'`<>|，。；、！？：]+)*/?")
_MATH_LEFT_OPERAND = re.compile(
    r"(?:(?<![A-Za-z])[A-Za-z](?:_\{[^}]+\}|_[A-Za-z0-9*]+)?|\d+(?:\.\d+)?|[)\]\}|])\*?\s*$"
)
_MATH_LEFT_OPERAND_IMMEDIATE = _MATH_LEFT_OPERAND
_MATH_PATH_SEGMENT = re.compile(r"(?:[A-Za-z](?:_\{[^}]+\})?|\d+(?:\.\d+)?)")
_MATH_EXPRESSION_SEGMENT = re.compile(
    r"(?:[A-Za-z](?:_\{[^}]+\}|_[A-Za-z0-9*]+)?|\d+(?:\.\d+)?)(?:[+-](?:[A-Za-z](?:_\{[^}]+\}|_[A-Za-z0-9*]+)?|\d+(?:\.\d+)?))*[+-]?"
)
_MATH_SINGLE_SEGMENT_PREFIX = re.compile(
    r"^/(?:\d+(?:\.\d+)?|[A-Za-z](?:_\{[^}]+\}|_[A-Za-z0-9*]+)?)(?![A-Za-z0-9_])"
)
_KNOWN_PATH_ROOTS = {
    "bin", "boot", "dev", "etc", "home", "lib", "lib64", "media", "mnt",
    "opt", "proc", "root", "run", "sbin", "srv", "sys", "tmp", "usr",
    "var", "users", "windows",
}


def _math_operand_kind(prefix: str) -> str | None:
    stripped = prefix.rstrip()
    if not stripped:
        return None
    last = stripped[-1]
    if last in ")]}*|":
        return "delimiter"
    if last.isdigit() or last in "²³¹⁰⁻⁺":
        return "strong"
    if last.isascii() and last.isalpha():
        return "strong"
    if "\u0370" <= last <= "\u03ff" or "\u1f00" <= last <= "\u1fff":
        return "strong"
    return None


def _is_math_character(character: str) -> bool:
    if character.isalnum():
        return not ("\u3400" <= character <= "\u4dbf" or "\u4e00" <= character <= "\u9fff")
    if character in "\\_{}[]()*^+-,=·":
        return True
    return unicodedata.category(character) in {"Sm", "Sk"}


def _math_candidate_segments(candidate: str) -> list[str] | None:
    trimmed = candidate.rstrip(".,;:!?)]}")
    if trimmed.endswith("$"):
        trimmed = trimmed[:-1].rstrip(".,;:!?")
    segments = trimmed.strip("/").split("/")
    if not segments or any(not segment for segment in segments):
        return None
    if segments[0].lower() in _KNOWN_PATH_ROOTS:
        return None
    for segment in segments:
        if "." in segment or re.match(r"^\d+[A-Za-z_]", segment):
            return None
        if not all(_is_math_character(character) for character in segment):
            return None
    return segments


def _is_nearby_math_fraction(candidate: str, prefix: str) -> bool:
    operand = _math_operand_kind(prefix)
    segments = _math_candidate_segments(candidate)
    if operand is None or segments is None:
        return False
    has_math_marker = any(
        "_" in segment
        or "^" in segment
        or "*" in segment
        or any(ord(character) > 127 for character in segment)
        or any(character.isdigit() for character in segment)
        for segment in segments
    )
    if operand == "delimiter":
        return has_math_marker or all(len(segment) == 1 for segment in segments)
    return has_math_marker or all(len(segment) == 1 for segment in segments)


def _is_math_denominator(candidate: str) -> bool:
    if len(candidate) < 3 or candidate[0] != "/" or candidate[1] not in "([{" or candidate[-1] not in ")]}":
        return False
    opening = {"(": ")", "[": "]", "{": "}"}[candidate[1]]
    if candidate[-1] != opening:
        return False
    return _MATH_EXPRESSION_SEGMENT.fullmatch(candidate[2:-1]) is not None


def _redact_posix_path(match: re.Match[str]) -> str:
    candidate = match.group(0)
    trimmed = candidate.rstrip(".,;:!?)]}")
    math_candidate = candidate.rstrip(".,;:!?")
    if math_candidate.endswith("$"):
        math_candidate = math_candidate[:-1].rstrip(".,;:!?")
    if len(math_candidate.strip("/").split("/")) == 1:
        math_prefix = _MATH_SINGLE_SEGMENT_PREFIX.match(math_candidate)
        if math_prefix:
            math_candidate = math_prefix.group(0)
    segments = math_candidate.strip("/").split("/")
    prefix = match.string[: match.start()]
    if _is_nearby_math_fraction(math_candidate, prefix):
        return candidate
    remainder = candidate[len(math_candidate) :]
    inline_math = len(re.findall(r"(?<!\\)\$", prefix)) % 2 == 1
    if _is_math_denominator(math_candidate) and _MATH_LEFT_OPERAND.search(prefix):
        return candidate
    segments_are_math = all(_MATH_PATH_SEGMENT.fullmatch(segment) for segment in segments) or (
        inline_math and all(_MATH_EXPRESSION_SEGMENT.fullmatch(segment) for segment in segments)
    )
    if "/" not in remainder and segments_are_math and (
        (len(segments) > 1 and _MATH_LEFT_OPERAND.search(prefix))
        or (len(segments) == 1 and _MATH_LEFT_OPERAND_IMMEDIATE.search(prefix))
    ):
        return candidate
    return "<redacted-local-path>" + candidate[len(trimmed) :]


def _redact_local_path_text(value: str) -> str:
    for pattern in _LOCAL_PATH_PATTERNS:
        value = pattern.sub("<redacted-local-path>", value)
    return _POSIX_PATH_PATTERN.sub(_redact_posix_path, value)


def _redact_local_paths(value: Any) -> Any:
    if isinstance(value, str):
        pieces: List[str] = []
        start = 0
        for match in _URL_PATTERN.finditer(value):
            pieces.append(_redact_local_path_text(value[start : match.start()]))
            pieces.append(match.group(0))
            start = match.end()
        pieces.append(_redact_local_path_text(value[start:]))
        return "".join(pieces)
    if isinstance(value, list):
        return [_redact_local_paths(item) for item in value]
    if isinstance(value, dict):
        return {_redact_local_paths(key): _redact_local_paths(item) for key, item in value.items()}
    return value


def replay_history(
    project_root: Path,
    config: Dict[str, Any],
    output_dir: Path,
    *,
    output_root: Path | None = None,
) -> Dict[str, Any]:
    project_root = Path(project_root)
    output_dir = confine_output_dir(project_root, Path(output_dir), output_root=output_root)
    runs = discover_selected_runs(project_root, config)
    views = [_redact_local_paths(build_recovery_view(project_root, Path(item["run_dir"]))) for item in runs]
    statistics = _statistics(views)
    references = config.get("reference_checks", {})
    comparison = _reference_comparison(statistics, references)
    missing_sources = [
        {"problem_id": view["problem_id"], **issue}
        for view in views
        for issue in view["issues"]
    ]
    index = {
        "schema_version": SCHEMA_VERSION,
        "batch_id": config.get("batch_id", "unspecified"),
        "selected_runs": [
            {"problem_id": view["problem_id"], "run_id": view["run_id"], "run_dir": view["run_dir"]}
            for view in views
        ],
        "problems": views,
        "statistics": statistics,
        "reference_checks": comparison,
        "missing_sources": missing_sources,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    index_path = output_dir / "history_index.json"
    _write_json(index_path, index)
    _write_json(output_dir / "statistics.json", {"statistics": statistics, "reference_checks": comparison})
    _write_json(output_dir / "missing_sources.json", missing_sources)
    source_manifest = {key: value for view in views for key, value in view["source_manifest"].items()}
    index_raw = index_path.read_bytes()
    source_manifest[HISTORY_INDEX_MANIFEST_KEY] = {
        "sha256": _sha256(index_raw),
        "bytes": len(index_raw),
    }
    _write_json(output_dir / "source_manifest.json", source_manifest)
    (output_dir / "recovery_list.md").write_text(_recovery_markdown(views), encoding="utf-8", newline="\n")
    (output_dir / "recovery_list.csv").write_text(_recovery_csv(views), encoding="utf-8", newline="\n")
    return {
        "status": "completed",
        "output_dir": str(output_dir),
        "problem_count": len(views),
        "statistics": statistics,
        "reference_checks": comparison,
        "missing_source_count": len(missing_sources),
    }

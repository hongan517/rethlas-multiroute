"""Read-only adapter for persisted Rethlas history replay indexes.

The adapter intentionally has no dependency on the model, worker, verification,
or publication layers.  It only reads a local ``history_index.json`` file and
returns an isolated snapshot for offline consumers.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from .safe_fs import PathConfinementError, read_bytes_no_follow, read_json_no_follow


HISTORY_INDEX_MANIFEST_KEY = "__history_index__"


class HistoryReplayError(ValueError):
    """Raised when a persisted history index cannot be replayed safely."""


def _validate_relative_path(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise HistoryReplayError(f"{field} must be a relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise HistoryReplayError(f"{field} must be a relative POSIX path without traversal")
    return value


def _validate_component(value: Any, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise HistoryReplayError(f"{field} must be a strict path component")
    if ".." in value or value.endswith((".", " ")):
        raise HistoryReplayError(f"{field} must be a strict path component")
    return value


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _strings(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _integer(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _boolean(value: Any) -> bool | None:
    return value if type(value) is bool else None


def _sha256(value: Any) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) else None


def _fields(value: Any, names: tuple[str, ...], projector=_string) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {name: projected for name in names
            if (projected := projector(value.get(name))) is not None}


def _enum_fields(value: Any, allowed: dict[str, set[str]]) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    result = {}
    for name, choices in allowed.items():
        candidate = value.get(name)
        if isinstance(candidate, str) and candidate in choices:
            result[name] = candidate
    return result


def _string_lists(value: Any, names: tuple[str, ...]) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        return {}
    return {name: _strings(value.get(name)) for name in names}


def _count_map(value: Any, allowed_keys: set[str] | None = None) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    return {key: count for key, item in value.items()
            if isinstance(key, str) and (allowed_keys is None or key in allowed_keys)
            and (count := _integer(item)) is not None}


def _number_map(value: Any) -> dict[str, int | float]:
    if not isinstance(value, dict):
        return {}
    return {key: item for key, item in value.items()
            if isinstance(key, str)
            and (type(item) is int or type(item) is float and math.isfinite(item))}


_ARTIFACT_KINDS = {"partial", "recoverable_candidate", "none", "conditional_candidate", "complete_candidate"}
_PROOF_STATUSES = {"conditional", "unconditional"}
_EXECUTION_STATUSES = {
    "running", "completed", "blocked", "failed", "paused", "cancelled",
    "pending_independent_review", "incomplete", "unknown",
}
_STAGES = {
    "load", "route_decision", "draft", "explore_review", "negative_control",
    "verify_actual", "verify_actual_retry", "revise", "final_review",
    "conditional_publication", "publish", "done", "step5",
}
_REPORT_STAGES = {"negative_control", "verification"}
_VERDICTS = {"correct", "wrong"}
_FINAL_STATUSES = {"approved", "rejected", "unbound", "failed", "skipped_budget", "not_executed", "stale"}
_FAILURE_TYPES = {
    "verification_timeout", "process_timeout", "empty_sse", "truncated_output",
    "draft_contract_gap", "json_parse_error", "draft_contract_mismatch", "technical_failure",
}
_FINDING_TYPES = {"critical_error", "gap"}
_ISSUE_TYPES = {
    "missing_file", "invalid_json", "wrong_shape", "invalid_container",
    "invalid_final_review", "invalid_conditional_packet",
}
_ACTION_CATEGORIES = {
    "repair_dependency_evidence", "local_revision", "prepare_conditional_review",
    "prepare_route_and_subproblems", "new_math_derivation",
    "recover_readable_draft_then_local_revision", "decompose_gap", "reconcile_timeout",
    "archive_verified", "queue_final_review", "queue_review", "offline_review",
}
_OFFLINE_CONTINUE = {"yes", "no", "preparation_only", "true"}
_GPT_TASK_KINDS = {"verify_negative_control", "verify_actual", "verify_actual_retry", "final_review"}


def _report_view(value: Any) -> dict[str, Any]:
    result = _fields(value, ("label", "source"), _string)
    result.update(_enum_fields(value, {"stage": _REPORT_STAGES, "verdict": _VERDICTS}))
    result.update(_fields(value, ("attempt", "http_status"), _integer))
    result.update(_fields(value, ("statement_sha256", "proof_sha256"), _sha256))
    result.update(_fields(value, ("errors_field_present", "gaps_field_present", "current_version"), _boolean))
    result.update(_string_lists(value, ("errors", "gaps")))
    return result


def _source_manifest_view(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict):
        return {}
    result = {}
    for path, descriptor in value.items():
        if not isinstance(descriptor, dict):
            continue
        try:
            _validate_relative_path(path, "public source manifest path")
        except HistoryReplayError:
            continue
        sha256 = _sha256(descriptor.get("sha256"))
        size = _integer(descriptor.get("bytes"))
        if sha256 is not None and size is not None:
            result[path] = {"sha256": sha256, "bytes": size}
    return result


_STATISTIC_COUNTS = (
    "total_problems", "old_system_success", "old_system_failed", "actual_proof_judgments",
    "no_actual_proof_judgment", "actual_first_pass", "actual_revised_pass",
    "final_rejected_among_revised", "gpt_tasks", "gpt_tasks_new", "step5_requests",
    "step5_requests_new", "step5_failed_lines", "draft_gap_rejections",
    "negative_control_reports", "negative_control_tasks", "actual_reports",
    "actual_review_tasks", "reused_runs",
)
_STATISTIC_MAPS = ("final_review", "artifact_kinds", "stages", "gpt_task_kinds")
_STATISTIC_MAP_KEYS = {
    "final_review": _FINAL_STATUSES,
    "artifact_kinds": _ARTIFACT_KINDS,
    "stages": _STAGES,
    "gpt_task_kinds": _GPT_TASK_KINDS,
}


def _public_problem(problem: dict[str, Any]) -> dict[str, Any]:
    result = _fields(problem, ("stable_id", "problem_id", "run_id", "run_dir"))
    reused = _boolean(problem.get("reused"))
    if reused is not None:
        result["reused"] = reused
    artifact = _fields(problem.get("artifact"), ("version", "draft_source", "first_unresolved_step"))
    artifact.update(_enum_fields(problem.get("artifact"), {
        "kind": _ARTIFACT_KINDS, "proof_status": _PROOF_STATUSES,
    }))
    artifact.update(_fields(problem.get("artifact"),
                            ("proof_sha256", "statement_sha256", "blueprint_sha256"), _sha256))
    artifact.update(_string_lists(problem.get("artifact"),
                                  ("conditional_assumptions", "unresolved_gaps")))
    result["artifact"] = artifact
    execution = _fields(problem.get("execution"), ("last_error",))
    execution.update(_enum_fields(problem.get("execution"), {
        "status": _EXECUTION_STATUSES, "stage": _STAGES, "safe_resume_stage": _STAGES,
    }))
    execution.update(_fields(problem.get("execution"), ("gpt_task_count", "step5_call_count"), _integer))
    execution["budgets"] = _number_map(problem.get("execution", {}).get("budgets"))
    execution["gpt_task_kinds"] = _count_map(
        problem.get("execution", {}).get("gpt_task_kinds"), _GPT_TASK_KINDS)
    failures = problem.get("execution", {}).get("technical_failures")
    execution["technical_failures"] = [
        {**_fields(item, ("task_id", "label", "reason", "message", "source")),
         **_enum_fields(item, {"type": _FAILURE_TYPES, "stage": _STAGES})}
        for item in failures if isinstance(item, dict)
    ] if isinstance(failures, list) else []
    result["execution"] = execution
    review = problem.get("review", {})
    public_review = {}
    for name in ("actual", "negative_controls", "other"):
        rows = review.get(name)
        public_review[name] = [_report_view(item) for item in rows if isinstance(item, dict)] if isinstance(rows, list) else []
    findings = review.get("math_findings")
    public_review["math_findings"] = [
        {**_fields(item, ("label", "source", "location", "issue")),
         **_enum_fields(item, {"type": _FINDING_TYPES}),
         **_fields(item, ("attempt",), _integer),
         **_fields(item, ("proof_sha256", "statement_sha256"), _sha256),
         **_fields(item, ("current_version",), _boolean)}
        for item in findings if isinstance(item, dict)
    ] if isinstance(findings, list) else []
    final = _fields(review.get("final"), ("source",))
    final.update(_enum_fields(review.get("final"), {
        "status": _FINAL_STATUSES, "current_version_status": _FINAL_STATUSES,
    }))
    final.update(_fields(review.get("final"), ("approved",), _boolean))
    final.update(_fields(review.get("final"),
                         ("proof_sha256", "statement_sha256", "blueprint_sha256"), _sha256))
    final.update(_string_lists(review.get("final"), ("issues",)))
    public_review["final"] = final
    current = _boolean(review.get("current_version_reviewed"))
    if current is not None:
        public_review["current_version_reviewed"] = current
    result["review"] = public_review
    result["dependencies"] = _string_lists(problem.get("dependencies"),
        ("packet_suggested", "body_references", "draft_declared", "original_assumptions", "extra_assumptions"))
    result["next_action"] = _fields(problem.get("next_action"), ("detail",))
    result["next_action"].update(_enum_fields(problem.get("next_action"), {
        "category": _ACTION_CATEGORIES, "offline_continue": _OFFLINE_CONTINUE,
    }))
    result["source_manifest"] = _source_manifest_view(problem.get("source_manifest"))
    issues = problem.get("issues")
    result["issues"] = [
        {**_fields(item, ("source", "error")), **_enum_fields(item, {"type": _ISSUE_TYPES})}
        for item in issues if isinstance(item, dict)
    ] if isinstance(issues, list) else []
    return result


class HistoryReplayAdapter:
    """Adapt a saved history index into a deterministic offline snapshot."""

    def __init__(self, history_index_path: Path | str) -> None:
        self.history_index_path = Path(history_index_path)
        try:
            raw = read_bytes_no_follow(self.history_index_path, root=self.history_index_path.parent)
        except (OSError, PathConfinementError) as exc:
            raise HistoryReplayError(f"cannot read history index: {self.history_index_path}") from exc
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HistoryReplayError(f"history index is not valid UTF-8 JSON: {self.history_index_path}") from exc
        if not isinstance(payload, dict):
            raise HistoryReplayError("history index must be a JSON object")
        if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
            raise HistoryReplayError("history index schema_version must be 1")
        selected_runs = payload.get("selected_runs")
        if not isinstance(selected_runs, list):
            raise HistoryReplayError("history index selected_runs must be a list")
        selected_by_id: dict[str, dict[str, Any]] = {}
        for index, selected in enumerate(selected_runs):
            if not isinstance(selected, dict):
                raise HistoryReplayError(f"selected_runs[{index}] must be an object")
            problem_id = _validate_component(selected.get("problem_id"), f"selected_runs[{index}].problem_id")
            _validate_component(selected.get("run_id"), f"selected_runs[{index}].run_id")
            _validate_relative_path(selected.get("run_dir"), f"selected_runs[{index}].run_dir")
            if problem_id in selected_by_id:
                raise HistoryReplayError(f"history index contains duplicate problem id {problem_id}")
            selected_by_id[problem_id] = selected

        problems = payload.get("problems")
        if not isinstance(problems, list) or not problems:
            raise HistoryReplayError("history index problems must be a non-empty list")
        seen_problem_ids: set[str] = set()
        for index, problem in enumerate(problems):
            if not isinstance(problem, dict):
                raise HistoryReplayError(f"problems[{index}] must be an object")
            problem_id = _validate_component(problem.get("problem_id"), f"problems[{index}].problem_id")
            _validate_component(problem.get("run_id"), f"problems[{index}].run_id")
            _validate_relative_path(problem.get("run_dir"), f"problems[{index}].run_dir")
            if problem_id in seen_problem_ids:
                raise HistoryReplayError(f"history index contains duplicate problem id {problem_id}")
            seen_problem_ids.add(problem_id)
            required_fields = {
                "stable_id",
                "reused",
                "execution",
                "artifact",
                "review",
                "dependencies",
                "next_action",
                "source_manifest",
                "issues",
            }
            missing_fields = required_fields - set(problem)
            if missing_fields:
                raise HistoryReplayError(
                    f"problem view {problem_id} is missing fields: {', '.join(sorted(missing_fields))}"
                )
            if not isinstance(problem["stable_id"], str) or not problem["stable_id"]:
                raise HistoryReplayError(f"problem view {problem_id} stable_id must be a non-empty string")
            if type(problem["reused"]) is not bool:
                raise HistoryReplayError(f"problem view {problem_id} reused must be a boolean")
            for field in ("execution", "artifact", "review", "dependencies", "next_action", "source_manifest"):
                if not isinstance(problem[field], dict):
                    raise HistoryReplayError(f"problem view {problem_id} {field} must be an object")
            if not isinstance(problem["issues"], list):
                raise HistoryReplayError(f"problem view {problem_id} issues must be a list")
            artifact = problem["artifact"]
            artifact_fields = {
                "kind",
                "statement_sha256",
                "conditional_assumptions",
                "raw_candidates",
                "unresolved_gaps",
            }
            missing_artifact_fields = artifact_fields - set(artifact)
            if missing_artifact_fields:
                raise HistoryReplayError(
                    f"problem view {problem_id} artifact is incomplete: "
                    f"{', '.join(sorted(missing_artifact_fields))}"
                )
            if not isinstance(artifact["kind"], str) or not artifact["kind"]:
                raise HistoryReplayError(f"problem view {problem_id} artifact kind is invalid")
            if not isinstance(artifact["statement_sha256"], str) or not re.fullmatch(
                r"[0-9a-f]{64}", artifact["statement_sha256"]
            ):
                raise HistoryReplayError(f"problem view {problem_id} artifact statement_sha256 is invalid")
            for field in ("conditional_assumptions", "raw_candidates", "unresolved_gaps"):
                if not isinstance(artifact[field], list):
                    raise HistoryReplayError(f"problem view {problem_id} artifact {field} must be a list")
            review = problem["review"]
            if not isinstance(review.get("actual"), list) or not isinstance(review.get("final"), dict):
                raise HistoryReplayError(f"problem view {problem_id} review shape is invalid")
            if not isinstance(review["final"].get("status"), str) or not review["final"]["status"]:
                raise HistoryReplayError(f"problem view {problem_id} review final status is invalid")
            execution = problem["execution"]
            if not isinstance(execution.get("technical_failures"), list) or not isinstance(
                execution.get("budgets"), dict
            ):
                raise HistoryReplayError(f"problem view {problem_id} execution shape is invalid")
            for field in ("gpt_task_count", "step5_call_count"):
                value = execution.get(field)
                if type(value) is not int or value < 0:
                    raise HistoryReplayError(f"problem view {problem_id} execution {field} is invalid")
            if not isinstance(execution.get("gpt_task_kinds"), dict):
                raise HistoryReplayError(f"problem view {problem_id} execution gpt_task_kinds is invalid")
            dependencies = problem["dependencies"]
            dependency_fields = (
                "packet_suggested",
                "body_references",
                "draft_declared",
                "original_assumptions",
                "extra_assumptions",
            )
            for field in dependency_fields:
                if not isinstance(dependencies.get(field), list):
                    raise HistoryReplayError(f"problem view {problem_id} dependencies {field} is invalid")
            next_action = problem["next_action"]
            for field in ("category", "detail", "offline_continue"):
                if not isinstance(next_action.get(field), str) or not next_action[field]:
                    raise HistoryReplayError(f"problem view {problem_id} next_action {field} is invalid")
            selected = selected_by_id.get(problem_id)
            if selected is None or any(
                selected.get(field) != problem.get(field) for field in ("problem_id", "run_id", "run_dir")
            ):
                raise HistoryReplayError(f"selected run does not match problem view {problem_id}")
        if seen_problem_ids != set(selected_by_id):
            raise HistoryReplayError("selected_runs contains a run without a problem view")
        batch_id = payload.get("batch_id")
        if not isinstance(batch_id, str) or not batch_id:
            raise HistoryReplayError("history index batch_id must be a non-empty string")
        statistics = payload.get("statistics")
        if not isinstance(statistics, dict):
            raise HistoryReplayError("history index statistics must be an object")
        total_problems = statistics.get("total_problems")
        if type(total_problems) is not int or total_problems != len(problems):
            raise HistoryReplayError("history index statistics total_problems does not match problems")
        if not isinstance(payload.get("reference_checks"), dict):
            raise HistoryReplayError("history index reference_checks must be an object")
        if not isinstance(payload.get("missing_sources"), list):
            raise HistoryReplayError("history index missing_sources must be a list")
        self._payload = payload
        self._source_index = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        }
        statistics_view = _fields(statistics, _STATISTIC_COUNTS, _integer)
        statistics_view.update({name: _count_map(statistics.get(name), _STATISTIC_MAP_KEYS[name])
                                for name in _STATISTIC_MAPS})
        references = payload["reference_checks"]
        reference_view = {}
        for name in _STATISTIC_COUNTS + _STATISTIC_MAPS:
            comparison = references.get(name)
            if not isinstance(comparison, dict):
                continue
            row = {}
            for field in ("expected", "actual"):
                value = comparison.get(field)
                if name in _STATISTIC_MAPS:
                    row[field] = _count_map(value, _STATISTIC_MAP_KEYS[name])
                elif (count := _integer(value)) is not None:
                    row[field] = count
            matches = _boolean(comparison.get("matches"))
            if matches is not None:
                row["matches"] = matches
            reference_view[name] = row
        self._public_payload = {
            "schema_version": 1,
            "batch_id": batch_id,
            "selected_runs": [_fields(run, ("problem_id", "run_id", "run_dir"))
                              for run in selected_runs],
            "problems": [_public_problem(problem) for problem in problems],
            "statistics": statistics_view,
            "reference_checks": reference_view,
            "missing_sources": _strings(payload["missing_sources"]),
        }

    def replay(self) -> dict[str, Any]:
        """Return a deep-copied replay snapshot without performing any I/O."""

        snapshot = copy.deepcopy(self._public_payload)
        snapshot.update(
            {
                "status": "completed",
                "mode": "replay",
                "offline": True,
                "external_requests": 0,
                "worker_requests": 0,
                "source_index": dict(self._source_index),
            }
        )
        return snapshot

    def get_problem(self, problem_id: str) -> dict[str, Any]:
        """Return one isolated problem view by id."""

        for problem in self._public_payload["problems"]:
            if problem["problem_id"] == problem_id:
                return copy.deepcopy(problem)
        raise KeyError(problem_id)

    def iter_problems(self) -> Iterator[dict[str, Any]]:
        """Yield isolated problem views in their persisted order."""

        for problem in self._public_payload["problems"]:
            yield copy.deepcopy(problem)

    def verify_sources(
        self,
        project_root: Path | str,
        *,
        manifest_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Verify the saved source manifest without modifying any source file."""

        root = Path(project_root)
        manifest = Path(manifest_path) if manifest_path is not None else self.history_index_path.with_name(
            "source_manifest.json"
        )
        try:
            payload = read_json_no_follow(manifest, root=manifest.parent)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, PathConfinementError) as exc:
            raise HistoryReplayError(f"cannot read source manifest: {manifest}") from exc
        if not isinstance(payload, dict):
            raise HistoryReplayError("source manifest must be a JSON object")
        binding = payload.get(HISTORY_INDEX_MANIFEST_KEY)
        if not isinstance(binding, dict) or binding.get("sha256") != self._source_index["sha256"] or binding.get(
            "bytes"
        ) != self._source_index["bytes"]:
            raise HistoryReplayError("source manifest history index binding hash or size mismatch")

        source_count = 0
        manifest_entries = {}
        for relative_path, entry in payload.items():
            if relative_path == HISTORY_INDEX_MANIFEST_KEY:
                continue
            _validate_relative_path(relative_path, "source manifest path")
            if not isinstance(entry, dict):
                raise HistoryReplayError(f"source manifest entry must be an object: {relative_path}")
            expected_sha256 = entry.get("sha256")
            expected_bytes = entry.get("bytes")
            if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
                raise HistoryReplayError(f"source manifest sha256 is invalid: {relative_path}")
            if type(expected_bytes) is not int or expected_bytes < 0:
                raise HistoryReplayError(f"source manifest bytes is invalid: {relative_path}")
            manifest_entries[relative_path] = {"sha256": expected_sha256, "bytes": expected_bytes}
            source = root / Path(*PurePosixPath(relative_path).parts)
            try:
                raw = read_bytes_no_follow(source, root=root)
            except (OSError, PathConfinementError) as exc:
                raise HistoryReplayError(f"cannot read manifested source: {relative_path}") from exc
            if len(raw) != expected_bytes or hashlib.sha256(raw).hexdigest() != expected_sha256:
                raise HistoryReplayError(f"source manifest hash or size mismatch: {relative_path}")
            source_count += 1

        problem_source_count = 0
        for problem in self._payload["problems"]:
            for relative_path, entry in problem["source_manifest"].items():
                _validate_relative_path(relative_path, f"problem {problem['problem_id']} source_manifest path")
                if not isinstance(entry, dict):
                    raise HistoryReplayError(
                        f"problem {problem['problem_id']} source_manifest entry must be an object: {relative_path}"
                    )
                expected_sha256 = entry.get("sha256")
                expected_bytes = entry.get("bytes")
                if (not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
                        or type(expected_bytes) is not int or expected_bytes < 0):
                    raise HistoryReplayError(
                        f"problem {problem['problem_id']} source_manifest descriptor is invalid: {relative_path}"
                    )
                if manifest_entries.get(relative_path) != {"sha256": expected_sha256, "bytes": expected_bytes}:
                    raise HistoryReplayError(
                        f"problem source_manifest mismatch: {problem['problem_id']} {relative_path}"
                    )
                problem_source_count += 1
        return {
            "status": "verified",
            "source_count": source_count,
            "problem_source_count": problem_source_count,
            "history_index_sha256": self._source_index["sha256"],
        }


def replay_history_index(history_index_path: Path | str) -> dict[str, Any]:
    """Replay one persisted history index through the offline adapter."""

    return HistoryReplayAdapter(history_index_path).replay()

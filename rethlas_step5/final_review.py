from __future__ import annotations

from pathlib import Path
from typing import Any

from .paths import confine_path, validate_path_component


_FINAL_REVIEW_FLAGS = ("simulated", "skipped", "budget_blocked")


def validate_canonical_run_dir(project_root: Path, problem_id: str, run_dir: str | Path) -> Path:
    """Resolve a run only when it is the direct canonical child of its problem root."""
    if not isinstance(problem_id, str):
        raise ValueError("problem_id must be a strict path component")
    problem_component = validate_path_component(problem_id, "problem_id")
    normalized_problem_id = validate_path_component(problem_component.removeprefix("paper_"), "problem_id")
    if not isinstance(run_dir, (str, Path)) or not str(run_dir).strip():
        raise ValueError("run_dir must be a non-empty canonical run path")

    root = Path(project_root)
    runs_root = (root / "runs").resolve()
    expected_root = confine_path(
        runs_root / f"paper_{normalized_problem_id}",
        runs_root,
        field="canonical run root",
    )
    raw = Path(run_dir)
    candidate = raw if raw.is_absolute() else root / raw
    resolved = confine_path(candidate, expected_root, field="run_dir")
    if resolved.parent != expected_root or resolved.name != raw.name:
        raise ValueError("run_dir must be the direct canonical child of its paper_<problem_id> root")
    if not resolved.name.startswith("auto_"):
        raise ValueError("run_dir must be named auto_<run_id>")
    run_id = validate_path_component(resolved.name.removeprefix("auto_"), "run_id")
    if resolved.name != f"auto_{run_id}":
        raise ValueError("run_dir must be named auto_<run_id>")
    return resolved


def final_review_admission_errors(payload: Any) -> list[str]:
    """Return every reason an untrusted final-review payload cannot authorize reuse."""
    if not isinstance(payload, dict):
        return ["final_review must be an object"]
    errors: list[str] = []
    if payload.get("approved") is not True:
        errors.append("final_review.approved must be true")
    issues = payload.get("issues")
    if not isinstance(issues, list):
        errors.append("final_review.issues must be a list")
    elif issues:
        errors.append("final_review.issues must be empty")
    if "status" in payload and (type(payload["status"]) is not str or payload["status"] != "approved"):
        errors.append("final_review.status must be exactly 'approved' when present")
    for field in _FINAL_REVIEW_FLAGS:
        if field not in payload:
            continue
        if type(payload[field]) is not bool:
            errors.append(f"final_review.{field} must be a boolean")
        elif payload[field] is True:
            errors.append(f"final_review.{field} must be false")
    return errors


def is_approved_final_review(payload: Any) -> bool:
    return not final_review_admission_errors(payload)


def run_identity_errors(
    state: Any,
    report: Any,
    *,
    problem_id: str,
    run_id: str | None = None,
) -> list[str]:
    """Return identity mismatches that prevent a persisted run from authorizing reuse."""
    errors: list[str] = []
    expected_problem_id = problem_id if problem_id.startswith("paper_") else f"paper_{problem_id}"
    if not isinstance(state, dict):
        errors.append("state must be an object")
    elif state.get("problem_id") != expected_problem_id:
        errors.append("state problem_id does not match the expected problem")
    if not isinstance(report, dict):
        errors.append("report must be an object")
    else:
        if report.get("problem_id") != expected_problem_id:
            errors.append("report problem_id does not match the expected problem")
        if run_id is not None and report.get("run_id") != run_id:
            errors.append("report run_id does not match the expected run")
    return errors


def completed_run_errors(
    state: Any,
    report: Any,
    *,
    problem_id: str,
    run_id: str | None = None,
) -> list[str]:
    """Return identity or lifecycle errors for consumers that require a completed run."""
    errors = run_identity_errors(state, report, problem_id=problem_id, run_id=run_id)
    if isinstance(state, dict) and state.get("status") != "completed":
        errors.append("state status must be completed")
    if isinstance(report, dict) and report.get("status") != "completed":
        errors.append("report status must be completed")
    return errors

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List


class ContinuationError(ValueError):
    pass


def _normalize_step(item: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(item, dict):
        raise ContinuationError("each proof step must be an object")
    step = item.get("step")
    body = item.get("body")
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        raise ContinuationError("proof step number must be a positive integer")
    if not isinstance(body, str) or not body.strip():
        raise ContinuationError("proof step body must be non-empty text")
    return {"step": step, "body": body}


def build_continuation_prompt(
    *,
    original_statement: str,
    dependencies: List[Dict[str, Any]],
    completed_steps: List[Dict[str, Any]],
    next_step: int,
    constraints: str = "",
) -> str:
    if not isinstance(original_statement, str) or not original_statement.strip():
        raise ContinuationError("original statement is required")
    if not isinstance(next_step, int) or isinstance(next_step, bool) or next_step < 1:
        raise ContinuationError("next_step must be a positive integer")
    normalized = [_normalize_step(item) for item in completed_steps]
    last = normalized[-1]["body"] if normalized else "No completed step supplied."
    return "\n".join(
        [
            "Continue the same mathematical proof as numbered steps.",
            "",
            "## Original statement",
            original_statement,
            "",
            "## Current dependencies",
            json.dumps(dependencies, ensure_ascii=False, sort_keys=True),
            "",
            "## Last complete step",
            last,
            "",
            f"## Step {next_step}",
            "Write only the next numbered proof step. Stop at the first unsupported inference and state the exact gap.",
            "",
            "## Constraints",
            constraints or "Inherit the original problem constraints. Do not use the mother conclusion or undeclared assumptions.",
        ]
    )


def merge_numbered_steps(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    normalized = [_normalize_step(item) for item in items]
    if not normalized:
        return {"status": "empty", "body": None, "versions": [], "step_numbers": []}
    by_step: Dict[int, List[Dict[str, Any]]] = {}
    for item in normalized:
        by_step.setdefault(item["step"], []).append(item)
    ambiguous = {
        step: versions
        for step, versions in by_step.items()
        if len({version["body"] for version in versions}) > 1
    }
    if ambiguous:
        versions = [version for step in sorted(ambiguous) for version in ambiguous[step]]
        return {"status": "ambiguous", "body": None, "versions": versions, "step_numbers": sorted(ambiguous)}
    ordered = [by_step[step][0] for step in sorted(by_step)]
    numbers = [item["step"] for item in ordered]
    if numbers != list(range(1, len(numbers) + 1)):
        raise ContinuationError(f"proof steps must be contiguous from 1; got {numbers}")
    return {
        "status": "complete",
        "body": "\n\n".join(item["body"] for item in ordered),
        "versions": ordered,
        "step_numbers": numbers,
    }


def continue_numbered_steps(
    *,
    original_statement: str,
    dependencies: List[Dict[str, Any]],
    completed_steps: List[Dict[str, Any]],
    request_step: Callable[[int, str], Dict[str, Any]],
    max_additional_steps: int = 3,
    constraints: str = "",
) -> Dict[str, Any]:
    if max_additional_steps < 0:
        raise ContinuationError("max_additional_steps must be non-negative")
    steps = [_normalize_step(item) for item in completed_steps]
    merged = merge_numbered_steps(steps)
    if merged["status"] == "ambiguous":
        return merged
    for _ in range(max_additional_steps):
        next_step = max((item["step"] for item in steps), default=0) + 1
        prompt = build_continuation_prompt(
            original_statement=original_statement,
            dependencies=dependencies,
            completed_steps=steps,
            next_step=next_step,
            constraints=constraints,
        )
        raw = request_step(next_step, prompt)
        item = _normalize_step(raw)
        if item["step"] != next_step:
            raise ContinuationError(f"expected step {next_step}, got {item['step']}")
        steps.append(item)
        merged = merge_numbered_steps(steps)
        if merged["status"] == "ambiguous":
            return merged
        if raw.get("done") is True:
            return merged
    return {
        "status": "incomplete",
        "body": None,
        "versions": steps,
        "step_numbers": [item["step"] for item in steps],
        "complete_candidate": False,
    }

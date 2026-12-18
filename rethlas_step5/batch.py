from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from .acceptance import strict_verification_pass
from .auto import AutoError, _validate_final_review_checkpoint, validate_allow_conditional
from .draft_protocol import normalize_statement_identity, parse_blueprint_statement
from .final_review import is_approved_final_review, validate_canonical_run_dir
from .ledger import Ledger
from .modes import ModeGuard
from .paths import confine_path, validate_path_component


def discover_problems(problem_dir: Path) -> list[str]:
    problems = []
    for path in Path(problem_dir).glob("V*.md"):
        match = re.fullmatch(r"V(\d+)_(\d+)", path.stem)
        if match:
            problems.append((tuple(int(part) for part in match.groups()), path.stem))
    return [name for _, name in sorted(problems)]


def parse_quota_output(text: str) -> Dict[str, Any]:
    plan_match = re.search(r"plan:\s*([^\)]+)\)", text)
    primary = re.search(
        r"primary\s+5h:\s*(\d+)% used,\s*(\d+)% remaining;\s*resets\s*(\S+)",
        text,
    )
    secondary = re.search(
        r"secondary\s+168h:\s*(\d+)% used,\s*(\d+)% remaining;\s*resets\s*(\S+)",
        text,
    )
    credits = re.search(
        r"extra credits:\s*balance=([^,]+),\s*hasCredits=(True|False),\s*unlimited=(True|False)",
        text,
    )
    ordinary = re.search(r"Ordinary usage allowed:\s*(True|False)", text)
    reset_credits = re.search(r"Reset credits available:\s*(\d+)", text)
    lifetime = re.search(r"Lifetime tokens:\s*([\d,]+)", text)
    if not primary or not secondary:
        raise ValueError("quota output missing primary or secondary window")
    return {
        "plan": plan_match.group(1).strip() if plan_match else None,
        "primary_used": int(primary.group(1)),
        "primary_remaining": int(primary.group(2)),
        "primary_reset": datetime.fromisoformat(primary.group(3)),
        "secondary_used": int(secondary.group(1)),
        "secondary_remaining": int(secondary.group(2)),
        "secondary_reset": datetime.fromisoformat(secondary.group(3)),
        "credits_balance": credits.group(1).strip() if credits else None,
        "has_credits": credits.group(2) == "True" if credits else None,
        "credits_unlimited": credits.group(3) == "True" if credits else None,
        "ordinary_usage_allowed": ordinary.group(1) == "True" if ordinary else None,
        "reset_credits_available": int(reset_credits.group(1)) if reset_credits else None,
        "lifetime_tokens": int(lifetime.group(1).replace(",", "")) if lifetime else None,
    }


def build_library_entry(
    problem_id: str,
    statement: str,
    report: Dict[str, Any],
    run_dir: Path,
    *,
    quota_before: Dict[str, Any] | None = None,
    quota_after: Dict[str, Any] | None = None,
    reused: bool = False,
) -> Dict[str, Any]:
    if not isinstance(report, dict):
        raise ValueError("report must be an object")
    run_dir = Path(run_dir)
    try:
        project_root = run_dir.parents[2]
    except IndexError as exc:
        raise ValueError("run_dir must be a canonical run under runs/paper_<problem_id>") from exc
    run_dir = validate_canonical_run_dir(project_root, problem_id, run_dir)
    if report.get("status") == "completed":
        # A completed report is authority only after its owning run, draft,
        # final review, and current strict verification have all been rebound.
        # Deriving the root from the canonical runs/paper_<id>/auto_<run>
        # layout keeps direct library callers subject to the same gate as batch.
        _validate_reused_run(project_root, problem_id, statement, run_dir, report)
        final_review_path = confine_path(run_dir / "final_review.json", run_dir, field="library final review")
        try:
            final_review = json.loads(final_review_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("completed report has no valid authoritative final review") from exc
        if not is_approved_final_review(final_review):
            raise ValueError("completed report final review is not approved for library reuse")
        status = "conditional" if report.get("proof_status") == "conditional" else "unconditional"
    else:
        status = "failed"

    draft_path = run_dir / "draft.json"
    draft = json.loads(draft_path.read_text(encoding="utf-8")) if draft_path.is_file() else {}
    if not isinstance(draft, dict):
        draft = {}
    proof = draft.get("proof", "")
    blueprint = draft.get("blueprint_markdown", "")
    proof_status = report.get("proof_status")
    if "conditional_assumptions" in draft:
        conditional_assumptions = draft.get("conditional_assumptions")
    else:
        conditional_assumptions = report.get("conditional_assumptions", [])
    conditional_assumptions = _validate_conditional_assumptions(
        conditional_assumptions, require_nonempty=proof_status == "conditional"
    )
    if "conditional_assumptions" in report:
        report_conditional_assumptions = _validate_conditional_assumptions(
            report.get("conditional_assumptions"), require_nonempty=proof_status == "conditional"
        )
        if report_conditional_assumptions != conditional_assumptions:
            raise ValueError("report and draft conditional assumptions do not match")

    assumptions_match = re.search(r"## Assumptions\s*(.*?)(?=\n## |\Z)", statement, re.S)
    original_assumptions = assumptions_match.group(1).strip() if assumptions_match else ""
    actual_assumptions = [original_assumptions] if original_assumptions else []
    actual_assumptions.extend(conditional_assumptions)

    obstacles = []
    failure_reason = report.get("error")
    if failure_reason:
        obstacles.append(str(failure_reason))
    route_path = run_dir / "route.json"
    if route_path.is_file():
        route = json.loads(route_path.read_text(encoding="utf-8"))
        obstacles.extend(str(item) for item in route.get("obstacles", []))
    for report_path in sorted((run_dir / "verification_reports").glob("*.json")):
        try:
            wrapped = json.loads(report_path.read_text(encoding="utf-8"))
            verification = wrapped.get("report", wrapped)
            details = verification.get("verification_report", {})
            obstacles.extend(str(item) for item in details.get("critical_errors", []))
            obstacles.extend(str(item) for item in details.get("gaps", []))
        except (OSError, ValueError, AttributeError):
            continue

    final_review_path = run_dir / "final_review.json"
    final_review = (
        json.loads(final_review_path.read_text(encoding="utf-8")) if final_review_path.is_file() else None
    )
    return {
        "problem_id": problem_id,
        "status": status,
        "reused": reused,
        "original_statement": statement,
        "proof_result": blueprint or proof,
        "proof": proof,
        "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest() if proof else None,
        "audit_result": {
            "auto_report": report,
            "final_review": final_review,
            "verification_reports": [
                str(path) for path in sorted((run_dir / "verification_reports").glob("*.json"))
            ],
        },
        "actual_assumptions": actual_assumptions,
        "dependencies": draft.get("dependencies", []),
        "conditional_assumptions": conditional_assumptions,
        "failure_reason": failure_reason,
        "obstacles": list(dict.fromkeys(obstacles)),
        "run_dir": str(run_dir),
        "quota_before": quota_before,
        "quota_after": quota_after,
    }


def build_plan(
    problem_id: str,
    run_id: str,
    budgets: Dict[str, Any],
    codex: Dict[str, Any],
    step5_max_tokens: int,
    negative_control: Dict[str, str],
    *,
    allow_conditional: bool,
    max_auto_revisions: int = 1,
) -> Dict[str, Any]:
    if type(allow_conditional) is not bool:
        raise ValueError("allow_conditional must be a boolean")
    if isinstance(max_auto_revisions, bool) or not isinstance(max_auto_revisions, int) or max_auto_revisions <= 0:
        raise ValueError("max_auto_revisions must be a positive integer")
    return {
        "problem_id": f"paper_{problem_id}",
        "run_id": run_id,
        "gpt_max": budgets["gpt_max"],
        "step5_max": budgets["step5_max"],
        "max_seconds": budgets["max_seconds"],
        "step5_max_tokens": step5_max_tokens,
        "max_auto_revisions": max_auto_revisions,
        "codex": dict(codex),
        "negative_control": dict(negative_control),
        "allow_conditional": allow_conditional,
    }


def build_wsl_sync_command(staging_dir: Path, worker_problem_id: str, wsl_data_dir: str) -> list[str]:
    import shlex

    staging = str(staging_dir).replace("\\", "/")
    if len(staging) >= 2 and staging[1] == ":":
        staging = "/mnt/" + staging[0].lower() + staging[2:]
    source_md = shlex.quote(f"{staging.rstrip('/')}/{worker_problem_id}.md")
    source_refs = shlex.quote(f"{staging.rstrip('/')}/{worker_problem_id}.refs")
    destination = shlex.quote(wsl_data_dir.rstrip("/"))
    target_md = shlex.quote(f"{wsl_data_dir.rstrip('/')}/{worker_problem_id}.md")
    target_refs = shlex.quote(f"{wsl_data_dir.rstrip('/')}/{worker_problem_id}.refs")
    script = (
        f"mkdir -p {destination} && "
        f"cp -a {source_md} {target_md} && "
        f"rm -rf {target_refs} && "
        f"cp -a {source_refs} {target_refs}"
    )
    return ["wsl.exe", "-d", "Ubuntu", "--", "bash", "-lc", script]


def package_problem_files(
    problem_dir: Path,
    problem_id: str,
    generation_data_dir: Path,
    pdf_text_json: Path,
    a_markdown: Path,
    b_page_ranges: list[list[int]],
    a_sections: list[str],
    library_text: str,
) -> str:
    generation_data_dir = Path(generation_data_dir)
    worker_problem_id = f"paper_{problem_id}"
    source = Path(problem_dir) / f"{problem_id}.md"
    destination = generation_data_dir / f"{worker_problem_id}.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)

    refs_dir = generation_data_dir / f"{worker_problem_id}.refs"
    if refs_dir.exists():
        shutil.rmtree(refs_dir)
    refs_dir.mkdir(parents=True, exist_ok=True)

    pdf_data = json.loads(Path(pdf_text_json).read_text(encoding="utf-8"))
    pages = pdf_data["pages"]
    b_parts = []
    for start, end in b_page_ranges:
        for printed_page in range(start, end + 1):
            index = printed_page - 1
            if index < 0 or index >= len(pages):
                raise ValueError(f"printed page {printed_page} is outside the PDF")
            b_parts.append(f"===== PRINTED PAGE {printed_page} =====\n{pages[index]}")
    if len(b_page_ranges) == 1:
        b_name = f"B_pp{b_page_ranges[0][0]}_{b_page_ranges[0][1]}.txt"
    else:
        b_name = "B_selected_pages.txt"
    (refs_dir / b_name).write_text("\n\n".join(b_parts) + "\n", encoding="utf-8")

    a_text = Path(a_markdown).read_text(encoding="utf-8")
    headings = list(re.finditer(r"^##\s+([^\n]+)", a_text, re.M))
    for section in a_sections:
        selected = None
        for index, heading in enumerate(headings):
            title = heading.group(1).strip()
            if title.startswith(section + ".") or title == section:
                end = headings[index + 1].start() if index + 1 < len(headings) else len(a_text)
                selected = a_text[heading.start():end]
                break
        if selected is None:
            raise ValueError(f"A section {section} not found")
        safe_section = re.sub(r"[^A-Za-z0-9.-]+", "_", section)
        header = (
            "ANALOGY ONLY — harmonic map heat flow reference. "
            "Do not use this as a theorem for the current energy-critical heat-flow problem.\n\n"
        )
        (refs_dir / f"A_s{safe_section}.txt").write_text(header + selected + "\n", encoding="utf-8")

    (refs_dir / "00_lemma_library.md").write_text(library_text + "\n", encoding="utf-8")
    return worker_problem_id


def save_library_entry(library_dir: Path, entry: Dict[str, Any]) -> None:
    problem_id = validate_path_component(entry["problem_id"], "problem_id")
    library_dir = Path(library_dir)
    json_path = confine_path(library_dir / f"{problem_id}.json", library_dir, field="library JSON path")
    md_path = confine_path(library_dir / f"{problem_id}.md", library_dir, field="library Markdown path")
    library_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(entry, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    lines = [
        f"# {problem_id} — {entry.get('status', 'unknown')}",
        "",
        "## 原始命题",
        "",
        entry.get("original_statement", ""),
        "",
        "## 证明结果",
        "",
        entry.get("proof_result") or "（无可发布的证明结果）",
        "",
        "## 审计结果",
        "",
        f"- 自动流程状态：{entry.get('audit_result', {}).get('auto_report', {}).get('status', 'unknown')}",
        f"- 终审：{entry.get('audit_result', {}).get('final_review')}",
        f"- 验证报告：{entry.get('audit_result', {}).get('verification_reports', [])}",
        "",
        "## 实际使用的假设",
        "",
    ]
    lines.extend(f"- {item}" for item in entry.get("actual_assumptions", []))
    lines.extend(["", "## 失败原因与数学障碍", ""])
    lines.extend(f"- {item}" for item in entry.get("obstacles", []))
    if entry.get("failure_reason"):
        lines.append(f"- 失败原因：{entry['failure_reason']}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    index_path = library_dir / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {}
    index[problem_id] = {
        "status": entry.get("status"),
        "json": str(json_path),
        "markdown": str(md_path),
        "proof_sha256": entry.get("proof_sha256"),
        "dependencies": entry.get("dependencies", []),
        "conditional_assumptions": entry.get("conditional_assumptions", []),
    }
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


def library_prompt(
    problem_id: str,
    entries: list[Dict[str, Any]],
    dependency_map: Dict[str, list[str]],
) -> str:
    lines = [
        "# Predecessor lemma library",
        "",
        "Use only entries whose status is unconditional as proved results. A conditional entry may be used only as an explicit assumption. A failed entry is not a theorem.",
        "",
        "## Status index",
        "",
    ]
    for entry in entries:
        lines.append(f"- {entry['problem_id']}: {entry.get('status', 'unknown')}")
    dependencies = dependency_map.get(problem_id, [])
    lines.extend(["", "## Relevant predecessor details", ""])
    by_id = {entry["problem_id"]: entry for entry in entries}
    for dependency in dependencies:
        entry = by_id.get(dependency)
        if entry is None:
            lines.append(f"### {dependency}: not yet processed")
            lines.append("")
            continue
        lines.extend(
            [
                f"### {dependency} — {entry.get('status', 'unknown')}",
                "",
                "Original statement:",
                entry.get("original_statement", ""),
                "",
                "Actual assumptions:",
                "\n".join(f"- {item}" for item in entry.get("actual_assumptions", [])),
                "",
            ]
        )
        if entry.get("status") in {"unconditional", "conditional"} and entry.get("proof_result"):
            lines.extend(["Proof result:", entry["proof_result"], ""])
        if entry.get("obstacles"):
            lines.extend(["Obstacles:", "\n".join(f"- {item}" for item in entry["obstacles"]), ""])
    return "\n".join(lines)


def _resolve_reused_run_dir(project_root: Path, problem_id: str, value: Any) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("reused run_dir must be a non-empty path")
    run_dir = validate_canonical_run_dir(project_root, problem_id, value)
    if not run_dir.is_dir():
        raise ValueError(f"reused run_dir must be a run under paper_{problem_id}: {run_dir}")
    return run_dir


def _blueprint_proof_section(markdown: str) -> str:
    lines = markdown.splitlines()
    heading = re.compile(r"^##[ \t]+proof[ \t]*$", re.IGNORECASE)
    starts = [index for index, line in enumerate(lines) if heading.fullmatch(line.strip())]
    if len(starts) != 1:
        raise ValueError("reused draft blueprint must contain exactly one ## proof section")
    start = starts[0] + 1
    end = next(
        (index for index in range(start, len(lines)) if re.fullmatch(r"##[ \t]+.+", lines[index].strip())),
        len(lines),
    )
    proof = "\n".join(lines[start:end]).strip()
    if not proof:
        raise ValueError("reused draft blueprint ## proof section is empty")
    return proof


def _validate_conditional_assumptions(value: Any, *, require_nonempty: bool) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError("conditional_assumptions must be a list of non-empty strings")
    if require_nonempty and not value:
        raise ValueError("conditional proofs require non-empty conditional_assumptions")
    return value


def _validate_reused_run(project_root: Path, problem_id: str, statement: str, run_dir: Path, report: Dict[str, Any]) -> None:
    run_dir = validate_canonical_run_dir(project_root, problem_id, run_dir)
    if not run_dir.is_dir():
        raise ValueError("reused run_dir must be an existing canonical run directory")
    if not isinstance(report, dict) or report.get("status") != "completed" or report.get("problem_id") != f"paper_{problem_id}":
        raise ValueError(f"reused report does not belong to a completed paper_{problem_id} run")
    expected_run_id = run_dir.name.removeprefix("auto_")
    if report.get("run_id") != expected_run_id:
        raise ValueError("reused report run_id does not match the selected run")
    reported_run = report.get("run_dir")
    if not isinstance(reported_run, (str, Path)) or not str(reported_run).strip():
        raise ValueError("reused report run_dir is missing")
    reported_path = Path(reported_run)
    if not reported_path.is_absolute():
        reported_path = project_root / reported_path
    if confine_path(reported_path, project_root / "runs", field="reused report run_dir") != run_dir:
        raise ValueError("reused report run_dir does not match the selected run")

    draft_path = confine_path(run_dir / "draft.json", run_dir, field="reused draft")
    with draft_path.open("r", encoding="utf-8") as handle:
        draft = json.load(handle)
    if not isinstance(draft, dict) or not isinstance(draft.get("proof"), str) or not draft["proof"].strip():
        raise ValueError("reused draft proof is missing")
    proof = draft["proof"]
    blueprint = draft.get("blueprint_markdown")
    if not isinstance(blueprint, str) or proof not in blueprint:
        raise ValueError("reused draft proof does not match its blueprint")
    proof_sha256 = hashlib.sha256(proof.encode("utf-8")).hexdigest()
    blueprint_sha256 = hashlib.sha256(blueprint.encode("utf-8")).hexdigest()
    artifacts = report.get("artifacts")
    artifact = artifacts.get("blueprint", {}) if isinstance(artifacts, dict) else {}
    if not isinstance(artifact, dict) or artifact.get("sha256") != blueprint_sha256:
        raise ValueError("reused report blueprint artifact hash does not match the draft")

    proof_status = draft.get("proof_status")
    if report.get("proof_status") != proof_status or proof_status not in {"unconditional", "conditional"}:
        raise ValueError("reused report and draft proof status do not match")
    draft_conditional_assumptions = _validate_conditional_assumptions(
        draft.get("conditional_assumptions", []), require_nonempty=proof_status == "conditional"
    )
    if "conditional_assumptions" in report:
        report_conditional_assumptions = _validate_conditional_assumptions(
            report.get("conditional_assumptions"), require_nonempty=proof_status == "conditional"
        )
        if report_conditional_assumptions != draft_conditional_assumptions:
            raise ValueError("reused report and draft conditional assumptions do not match")
    statement_sha256 = hashlib.sha256(statement.encode("utf-8")).hexdigest()
    if proof_status == "conditional":
        packet = report.get("conditional_packet")
        if not isinstance(packet, dict):
            raise ValueError("reused conditional report packet is missing")
        packet_assumptions = _validate_conditional_assumptions(packet.get("assumptions"), require_nonempty=True)
        active_statement = packet.get("review_statement")
        if not isinstance(active_statement, str):
            raise ValueError("reused conditional review statement is missing")
        if (
            packet.get("original_statement_sha256") != statement_sha256
            or hashlib.sha256(active_statement.encode("utf-8")).hexdigest() != packet.get("review_statement_sha256")
            or packet.get("proof_sha256") != proof_sha256
            or packet_assumptions != draft_conditional_assumptions
        ):
            raise ValueError("reused conditional packet identity does not match the current problem and draft")
    else:
        active_statement = statement
    try:
        blueprint_statement = parse_blueprint_statement(blueprint)
    except ValueError as exc:
        raise ValueError(f"reused draft blueprint statement is invalid: {exc}") from exc
    if blueprint_statement != normalize_statement_identity(active_statement):
        raise ValueError("reused draft blueprint statement does not match the active problem statement")
    if _blueprint_proof_section(blueprint) != proof.strip():
        raise ValueError("reused draft proof does not exactly match the blueprint ## proof section")
    if report.get("review_statement_sha256") != hashlib.sha256(active_statement.encode("utf-8")).hexdigest():
        raise ValueError("reused report statement hash does not match the current problem")

    tasks = report.get("gpt_tasks")
    if not isinstance(tasks, list) or not all(isinstance(task, dict) for task in tasks):
        raise ValueError("reused report gpt_tasks must be a list of objects")
    final_tasks = [
        task for task in tasks
        if task.get("kind") == "final_review" and task.get("status") == "completed"
    ]
    if not final_tasks:
        raise ValueError("reused report has no completed final review")
    final_task = final_tasks[-1]
    metadata = final_task.get("metadata")
    result = final_task.get("result")
    if not isinstance(metadata, dict) or not isinstance(result, dict) or not isinstance(result.get("review"), dict):
        raise ValueError("reused final-review task metadata or result is malformed")
    if (
        metadata.get("proof_sha256") != proof_sha256
        or metadata.get("statement_sha256") != report["review_statement_sha256"]
        or metadata.get("blueprint_sha256") != blueprint_sha256
    ):
        raise ValueError("reused final-review metadata does not match the draft and statement")
    review = result["review"]
    if not is_approved_final_review(review):
        raise ValueError("reused final review is not approved")

    state_path = confine_path(run_dir / "state.json", run_dir, field="reused state")
    final_review_path = confine_path(run_dir / "final_review.json", run_dir, field="reused final review")
    try:
        ledger = Ledger.load(state_path)
        with final_review_path.open("r", encoding="utf-8") as handle:
            authoritative_review = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ValueError("reused authoritative final review state is missing or invalid") from exc
    state = ledger.state
    if not isinstance(state, dict):
        raise ValueError("reused authoritative final review state must be an object")
    if state.get("status") != "completed" or state.get("problem_id") != f"paper_{problem_id}":
        raise ValueError("reused authoritative state does not belong to a completed paper_" + problem_id + " run")
    artifacts = state.get("artifacts", {})
    state_artifact = artifacts.get("blueprint", {}) if isinstance(artifacts, dict) else {}
    if not isinstance(state_artifact, dict) or state_artifact.get("sha256") != blueprint_sha256:
        raise ValueError("reused authoritative state blueprint hash does not match the draft")
    checkpoints = state.get("checkpoints", {})
    checkpoint = checkpoints.get("final_review") if isinstance(checkpoints, dict) else None
    if not isinstance(checkpoint, dict):
        raise ValueError("reused authoritative final review checkpoint is missing")
    if final_task.get("task_id") != checkpoint.get("task_id") or review != authoritative_review:
        raise ValueError("reused report final review does not match the authoritative final review checkpoint")
    try:
        review = _validate_final_review_checkpoint(
            ledger,
            checkpoint,
            expected_problem_id=f"paper_{problem_id}",
            expected_run_id=expected_run_id,
            raw_review=authoritative_review,
            proof_sha256=proof_sha256,
            statement_sha256=report["review_statement_sha256"],
            blueprint_sha256=blueprint_sha256,
        )
    except AutoError as exc:
        raise ValueError(f"reused authoritative final review is invalid: {exc}") from exc
    if not is_approved_final_review(review):
        raise ValueError("reused authoritative final review is not approved")

    reports = report.get("verification_reports")
    if not isinstance(reports, dict) or not reports:
        raise ValueError("reused report verification evidence is missing")
    candidates = []
    for name, value in reports.items():
        if name.startswith("actual_") and isinstance(value, (str, Path)):
            suffix = name.rsplit("_", 1)[-1]
            order = int(suffix) if suffix.isdigit() else -1
            candidates.append((order, name, value))
    if not candidates:
        raise ValueError("reused report actual verification evidence is missing")
    _, _, actual_path = max(candidates, key=lambda item: (item[0], item[1]))
    raw_actual = Path(actual_path)
    if not raw_actual.is_absolute():
        raw_actual = run_dir / raw_actual
    actual_path = confine_path(raw_actual, run_dir, field="reused actual verification report")
    with actual_path.open("r", encoding="utf-8") as handle:
        actual = json.load(handle)
    if not isinstance(actual, dict):
        raise ValueError("reused actual verification evidence must be an object")
    if (
        actual.get("proof_sha256") != proof_sha256
        or actual.get("statement_sha256") != report["review_statement_sha256"]
        or not strict_verification_pass(actual)
    ):
        raise ValueError("reused actual verification evidence does not match the draft and statement")


def run_batch(
    config: Dict[str, Any],
    *,
    mode: str | None = None,
    quota_reader=None,
    auto_runner=None,
    sync_runner=None,
    clock=None,
    sleep_fn=None,
) -> Dict[str, Any]:
    import subprocess
    import sys
    import time

    step5_enabled = config.get("enable_step5", False)
    if not isinstance(step5_enabled, bool):
        raise ValueError("enable_step5 must be a boolean")
    allow_conditional = validate_allow_conditional(config, default=True)
    guard = ModeGuard(
        mode if mode is not None else config.get("mode", "strict"),
        step5_enabled=step5_enabled,
    )
    guard.authorize("gpt_task", channel="draft")

    project_root = Path(config["project_root"])
    problem_dir = Path(config["problem_dir"])
    library_dir = Path(config["library_dir"])
    library_dir.mkdir(parents=True, exist_ok=True)
    plans_dir = project_root / "test_plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    if quota_reader is None:
        from .runtime_config import configured_path

        quota_script = Path(config.get("quota_script") or configured_path("RETHLAS_QUOTA_SCRIPT"))

        def quota_reader():
            completed = subprocess.run(
                [sys.executable, str(quota_script)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=90,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(f"quota query failed with exit {completed.returncode}: {completed.stderr.strip()}")
            return parse_quota_output(completed.stdout)

    if auto_runner is None:
        from .auto import run_auto

        auto_runner = run_auto
    if clock is None:
        clock = lambda: datetime.now(timezone.utc)
    if sleep_fn is None:
        sleep_fn = time.sleep

    problems = discover_problems(problem_dir)
    entries = []
    for entry_path in sorted(library_dir.glob("V*.json")):
        try:
            entries.append(json.loads(entry_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue

    quota_events = []
    prior_entries = []
    prior_report_path = library_dir / "batch_report.json"
    if prior_report_path.is_file():
        try:
            prior_entries = json.loads(prior_report_path.read_text(encoding="utf-8")).get("entries", [])
        except (OSError, ValueError, AttributeError):
            prior_entries = []
    processed = set(prior_entries)
    result = {
        "status": "running",
        "problems": problems,
        "entries": prior_entries,
        "quota_events": quota_events,
        "started_at": clock().isoformat(),
    }

    def persist() -> None:
        (library_dir / "batch_report.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )

    only_problems = config.get("only_problems")
    selected_set = set(only_problems) if only_problems else None
    active_problems = [problem_id for problem_id in problems if selected_set is None or problem_id in selected_set]
    for active_index, problem_id in enumerate(active_problems):
        position = problems.index(problem_id)
        if problem_id in processed:
            continue
        statement = (problem_dir / f"{problem_id}.md").read_text(encoding="utf-8")
        reused_config = config.get("reused", {}).get(problem_id)
        before = None
        if reused_config is None:
            before = quota_reader()
            quota_events.append({"problem_id": problem_id, "phase": "before", "quota": before})
            persist()
            decision = quota_action(before, now=clock(), primary_threshold=int(config.get("primary_threshold", 20)))
            if decision["action"] == "stop":
                result["status"] = "stopped_weekly_quota"
                result["stopped_before"] = problem_id
                persist()
                return result
            while decision["action"] == "wait":
                delay = max(0.0, (decision["reset_at"] - clock()).total_seconds()) + 5.0
                sleep_fn(delay)
                before = quota_reader()
                quota_events.append({"problem_id": problem_id, "phase": "after_wait", "quota": before})
                persist()
                decision = quota_action(before, now=clock(), primary_threshold=int(config.get("primary_threshold", 20)))
                if decision["action"] == "stop":
                    result["status"] = "stopped_weekly_quota"
                    result["stopped_before"] = problem_id
                    persist()
                    return result

            run_id = clock().strftime("%Y%m%dT%H%M%S%fZ")
            plan = build_plan(
                problem_id,
                run_id,
                config["budgets"],
                config["codex"],
                int(config.get("step5_max_tokens", 32768)),
                config["negative_controls"][problem_id],
                allow_conditional=allow_conditional,
                max_auto_revisions=int(config.get("max_auto_revisions", 1)),
            )
            plan_path = plans_dir / f"paper_{problem_id}.json"
            plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
            library_text = library_prompt(problem_id, entries, config.get("dependencies", {}))
            package_problem_files(
                problem_dir,
                problem_id,
                Path(config["generation_data_dir"]),
                Path(config["pdf_text_json"]),
                Path(config["a_markdown"]),
                config["b_page_ranges"][problem_id],
                config["a_sections"][problem_id],
                library_text,
            )
            if config.get("wsl_generation_data_dir"):
                command = build_wsl_sync_command(
                    Path(config["generation_data_dir"]),
                    f"paper_{problem_id}",
                    str(config["wsl_generation_data_dir"]),
                )
                if sync_runner is None:
                    subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=120, check=True)
                else:
                    sync_runner(command)
            try:
                report = auto_runner(project_root, plan_path, resume=False)
            except Exception as exc:
                expected_run_dir = project_root / "runs" / f"paper_{problem_id}" / f"auto_{run_id}"
                report = {
                    "status": "blocked",
                    "run_dir": str(expected_run_dir),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            run_dir = Path(report.get("run_dir") or project_root / "runs" / f"paper_{problem_id}" / f"auto_{run_id}")
        else:
            if not isinstance(reused_config, dict):
                raise ValueError("reused configuration must be an object")
            run_dir = _resolve_reused_run_dir(project_root, problem_id, reused_config.get("run_dir"))
            report_path = confine_path(run_dir / "report.json", run_dir, field="reused report")
            with report_path.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
            _validate_reused_run(project_root, problem_id, statement, run_dir, report)

        after = quota_reader()
        quota_events.append({"problem_id": problem_id, "phase": "after", "quota": after})
        entry = build_library_entry(
            problem_id,
            statement,
            report,
            run_dir,
            quota_before=before,
            quota_after=after,
            reused=reused_config is not None,
        )
        save_library_entry(library_dir, entry)
        entries = [item for item in entries if item["problem_id"] != problem_id] + [entry]
        result["entries"].append(entry["problem_id"])
        persist()

        decision = quota_action(after, now=clock(), primary_threshold=int(config.get("primary_threshold", 20)))
        if active_index < len(active_problems) - 1 and decision["action"] == "stop":
            result["status"] = "stopped_weekly_quota"
            result["stopped_before"] = active_problems[active_index + 1]
            persist()
            return result

    if only_problems:
        last_selected = active_problems[-1] if active_problems else None
        result["status"] = "completed_selected"
        if last_selected is not None:
            last_position = problems.index(last_selected)
            result["stopped_before"] = next(
                (problem_id for problem_id in problems[last_position + 1:] if problem_id not in processed),
                None,
            )
    else:
        result["status"] = "completed"
    result["finished_at"] = clock().isoformat()
    persist()
    return result


def quota_action(
    quota: Dict[str, Any],
    *,
    primary_threshold: int = 20,
    secondary_threshold: int = 20,
    now: datetime | None = None,
) -> Dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    if quota.get("ordinary_usage_allowed") is False:
        return {"action": "stop", "reason": "ordinary usage is not allowed"}
    if quota.get("secondary_remaining", 0) < secondary_threshold:
        return {
            "action": "stop",
            "reason": f"weekly remaining {quota.get('secondary_remaining')}% is below {secondary_threshold}%",
        }
    if quota.get("primary_remaining", 0) < primary_threshold:
        reset = quota.get("primary_reset")
        wait_seconds = 60
        if isinstance(reset, datetime):
            if reset.tzinfo is None:
                reset = reset.replace(tzinfo=timezone.utc)
            wait_seconds = max(60, int((reset - now).total_seconds()) + 30)
        return {
            "action": "wait",
            "reason": f"5h remaining {quota.get('primary_remaining')}% is below {primary_threshold}%",
            "wait_seconds": wait_seconds,
            "reset_at": reset if isinstance(reset, datetime) else None,
        }
    return {"action": "run", "reason": "quota thresholds satisfied"}

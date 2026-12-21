from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from .acceptance import strict_verification_pass
from .dependencies import build_dependency_manifest, render_dependency_markdown
from .draft_protocol import build_conditional_proposition, render_review_preview
from .final_review import completed_run_errors, is_approved_final_review, run_identity_errors, validate_canonical_run_dir
from .ledger import is_valid_task_id
from .paths import validate_path_component


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assumption_list(value: Any, field: str) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return list(value)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _run_dir(project_root: Path, problem_id: str) -> Path:
    validate_path_component(problem_id, "problem_id")
    candidates = sorted((project_root / "runs" / f"paper_{problem_id}").glob("auto_*"))
    validated = [validate_canonical_run_dir(project_root, problem_id, candidate) for candidate in candidates]
    if len(validated) != 1:
        raise ValueError(f"expected one historical run for {problem_id}, found {len(validated)}")
    return validated[0]


def _final_status(run_dir: Path) -> str:
    path = run_dir / "final_review.json"
    if not path.is_file():
        try:
            report = _load_json(run_dir / "report.json") if (run_dir / "report.json").is_file() else {}
            state = _load_json(run_dir / "state.json") if (run_dir / "state.json").is_file() else {}
        except (OSError, ValueError, AttributeError):
            return "unbound"
        if not isinstance(report, dict) or not isinstance(state, dict):
            return "unbound"
        tasks = state.get("gpt_tasks", [])
        if isinstance(tasks, list) and any(
            isinstance(task, dict) and task.get("kind") == "final_review" and task.get("status") == "failed"
            for task in tasks
        ):
            return "failed"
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
        return "skipped_budget" if skipped else "not_executed"
    review = _load_json(path)
    return "approved" if is_approved_final_review(review) else "rejected"


def _bound_final_status(run_dir: Path, proof_sha256: str, statement_sha256: str, blueprint_sha256: str | None) -> str:
    status = _final_status(run_dir)
    if status != "approved":
        return status
    if not isinstance(blueprint_sha256, str) or not blueprint_sha256:
        return "unbound"
    state_path = run_dir / "state.json"
    if not state_path.is_file():
        return "unbound"
    state = _load_json(state_path)
    if not isinstance(state, dict):
        return "unbound"
    if "artifacts" in state:
        artifacts = state["artifacts"]
        if not isinstance(artifacts, dict) or not all(isinstance(artifact, dict) for artifact in artifacts.values()):
            return "unbound"
        blueprint_artifact = artifacts.get("blueprint")
        if blueprint_artifact is not None and (
            not isinstance(blueprint_artifact, dict) or blueprint_artifact.get("sha256") != blueprint_sha256
        ):
            return "unbound"
    tasks = state.get("gpt_tasks", [])
    review = _load_json(run_dir / "final_review.json")
    checkpoints = state.get("checkpoints", {})
    if not isinstance(checkpoints, dict) or not all(isinstance(checkpoint, dict) for checkpoint in checkpoints.values()):
        return "unbound"
    checkpoint_present = "final_review" in checkpoints
    checkpoint = checkpoints.get("final_review")
    completed_tasks = [
        task
        for task in (tasks if isinstance(tasks, list) else [])
        if isinstance(task, dict) and task.get("kind") == "final_review" and task.get("status") == "completed"
    ]
    if checkpoint_present:
        checkpoint_task_id = checkpoint.get("task_id") if isinstance(checkpoint, dict) else None
        if not is_valid_task_id(checkpoint_task_id):
            return "unbound"
        completed_tasks = [task for task in completed_tasks if task.get("task_id") == checkpoint_task_id]
        if not completed_tasks:
            return "unbound"
    else:
        completed_tasks = list(reversed(completed_tasks))
    for task in completed_tasks:
        if not is_valid_task_id(task.get("task_id")):
            return "unbound"
        metadata = task.get("metadata")
        if not isinstance(metadata, dict):
            return "unbound"
        if (
            metadata.get("proof_sha256") != proof_sha256
            or metadata.get("statement_sha256") != statement_sha256
            or metadata.get("blueprint_sha256") != blueprint_sha256
        ):
            return "stale"
        result = task.get("result", {}) if isinstance(task.get("result"), dict) else {}
        if result.get("review") != review:
            return "unbound"
        if checkpoint_present:
            payload_sha256 = hashlib.sha256(
                json.dumps(review, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if not (
                isinstance(checkpoint, dict)
                and checkpoint.get("task_id") == task.get("task_id")
                and checkpoint.get("payload_sha256") == payload_sha256
                and checkpoint.get("proof_sha256") == proof_sha256
                and checkpoint.get("statement_sha256") == statement_sha256
                and checkpoint.get("blueprint_sha256") == blueprint_sha256
                and checkpoint.get("review") == review
            ):
                return "unbound"
        return "approved"
    return "unbound"


def load_evidence_record(project_root: Path, problem_id: str) -> Dict[str, Any] | None:
    validate_path_component(problem_id, "dependency_id")
    library_path = project_root / "lemma_library" / f"{problem_id}.json"
    if not library_path.is_file():
        return None
    library = _load_json(library_path)
    if not isinstance(library, dict):
        raise ValueError(f"expected object in {library_path}")
    if library.get("problem_id") != problem_id:
        raise ValueError(f"library problem_id does not match {problem_id}")
    actual_assumptions = _assumption_list(library.get("actual_assumptions"), "actual_assumptions")
    conditional_assumptions = _assumption_list(library.get("conditional_assumptions"), "conditional_assumptions")
    proof = library.get("proof")
    statement = library.get("original_statement")
    if not isinstance(proof, str) or not proof.strip() or not isinstance(statement, str) or not statement.strip():
        return None
    proof_sha256 = library.get("proof_sha256") or _sha256(proof)
    if proof_sha256 != _sha256(proof):
        return None
    statement_sha256 = _sha256(statement)
    raw_run_dir = library.get("run_dir")
    if raw_run_dir is not None:
        run_dir = validate_canonical_run_dir(project_root, problem_id, raw_run_dir)
        if not run_dir.is_dir():
            raise ValueError(f"run_dir must be a run under {run_dir.parent}")
    else:
        run_dir = _run_dir(project_root, problem_id)
    run_id = run_dir.name.removeprefix("auto_")
    proof_status = library.get("proof_status") or ("conditional" if conditional_assumptions else "unconditional")
    publication_scope = library.get("publication_scope") or (
        "conditional_only" if proof_status == "conditional" else "unconditional")
    if proof_status not in {"conditional", "unconditional"}:
        raise ValueError("invalid proof_status")
    if publication_scope not in {"conditional_only", "unconditional"}:
        raise ValueError("invalid publication_scope")
    if proof_status == "conditional" and publication_scope != "conditional_only":
        raise ValueError("conditional proof must remain conditional_only")
    source_problem_id = library.get("source_problem_id") or problem_id
    source_run_id = library.get("source_run_id") or run_id
    if not isinstance(source_problem_id, str) or not isinstance(source_run_id, str):
        raise ValueError("invalid source identity")
    state = _load_json(run_dir / "state.json") if (run_dir / "state.json").is_file() else None
    report = _load_json(run_dir / "report.json") if (run_dir / "report.json").is_file() else None
    reported_run_dir = report.get("run_dir") if isinstance(report, dict) else None
    if reported_run_dir is None:
        report_run_matches = True
    elif isinstance(reported_run_dir, str) and reported_run_dir.strip():
        reported_run_path = Path(reported_run_dir)
        if not reported_run_path.is_absolute():
            reported_run_path = project_root / reported_run_path
        report_run_matches = reported_run_path.resolve() == run_dir.resolve()
    else:
        report_run_matches = False
    identity_ok = not run_identity_errors(
        state,
        report,
        problem_id=problem_id,
        run_id=run_id,
    ) and report_run_matches
    review_sources: List[Dict[str, Any]] = []
    review_status = "not_reviewed"
    for path in sorted((run_dir / "verification_reports").glob("actual_*.json")):
        wrapped = _load_json(path)
        verification_report = wrapped.get("report", {}) if isinstance(wrapped, dict) else {}
        if (
            strict_verification_pass(wrapped)
            and wrapped.get("proof_sha256") == proof_sha256
            and wrapped.get("statement_sha256") == statement_sha256
        ):
            review_status = "correct"
            review_sources.append(
                {
                    "source": _relative(path, project_root),
                    "proof_sha256": wrapped.get("proof_sha256"),
                    "statement_sha256": wrapped.get("statement_sha256"),
                    "verdict": verification_report.get("verdict"),
                }
            )
    final_path = run_dir / "final_review.json"
    draft_path = run_dir / "draft.json"
    draft = _load_json(draft_path) if draft_path.is_file() else {}
    blueprint_markdown = draft.get("blueprint_markdown") if isinstance(draft, dict) else None
    blueprint_sha256 = (
        _sha256(blueprint_markdown)
        if isinstance(blueprint_markdown, str) and draft.get("proof") == proof
        else None
    )
    final_status = _bound_final_status(run_dir, proof_sha256, statement_sha256, blueprint_sha256) if identity_ok else "unbound"
    if final_status == "approved" and completed_run_errors(
        state,
        report,
        problem_id=problem_id,
        run_id=run_id,
    ):
        final_status = "unbound"
    return {
        "dependency_id": problem_id,
        "version": proof_sha256[:12],
        "proposition": statement,
        "proposition_sha256": _sha256(statement),
        "statement_sha256": statement_sha256,
        "proof": proof,
        "proof_sha256": proof_sha256,
        "blueprint_sha256": blueprint_sha256,
        "assumptions": actual_assumptions + conditional_assumptions,
        "source_problem_id": source_problem_id,
        "source_run_id": source_run_id,
        "proof_status": proof_status,
        "conditional_assumptions": conditional_assumptions,
        "publication_scope": publication_scope,
        "source": _relative(library_path, project_root),
        "run_dir": _relative(run_dir, project_root),
        "review_status": review_status,
        "review_evidence": review_sources,
        "final_status": final_status,
        "final_proof_sha256": proof_sha256 if final_status == "approved" else None,
        "final_statement_sha256": statement_sha256 if final_status == "approved" else None,
        "final_source": _relative(final_path, project_root) if final_path.is_file() else None,
    }


def find_usage_locations(proof: str, dependency_id: str) -> List[str]:
    lines = proof.splitlines()
    heading = ""
    locations: List[str] = []
    for index, line in enumerate(lines, start=1):
        if line.startswith("#"):
            heading = line.strip()
        if dependency_id in line:
            locations.append(f"{heading or 'proof'} (line {index})")
    return locations or ["source pending"]


def _write_pack(output_dir: Path, packet: Dict[str, Any], manifest: Dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "review_packet.json", packet)
    _write_json(output_dir / "dependency_manifest.json", manifest)
    (output_dir / "dependency_pack.md").write_text(render_dependency_markdown(manifest), encoding="utf-8", newline="\n")
    (output_dir / "actual_review_preview.md").write_text(render_review_preview(packet, stage="actual"), encoding="utf-8", newline="\n")
    (output_dir / "final_review_preview.md").write_text(render_review_preview(packet, stage="final"), encoding="utf-8", newline="\n")


def build_v6_01_dependency_pack(project_root: Path, output_dir: Path) -> Dict[str, Any]:
    project_root = Path(project_root)
    output_dir = Path(output_dir)
    run_dir = _run_dir(project_root, "V6_01")
    draft = _load_json(run_dir / "draft.json")
    library = _load_json(project_root / "lemma_library" / "V6_01.json")
    record = load_evidence_record(project_root, "V1_04")
    if record is None:
        raise ValueError("V1_04 evidence is missing or tampered")
    call = {
        "dependency_id": "V1_04",
        "evidence_version": record["version"],
        "usage_locations": find_usage_locations(draft["proof"], "V1_04"),
        "satisfied_here": "v=v_n, r=r_n, y=x_n; Lemma 2 gives r_n||u_t(t_n)||_2->0 and X_n->0, exactly the inputs of the V1_04 cutoff estimate.",
    }
    manifest = build_dependency_manifest(
        problem_id="V6_01",
        body_calls=[call],
        evidence_index={"V1_04": [record]},
        packet_suggested=list(library.get("dependencies") or []),
        original_assumptions=_assumption_list(library.get("actual_assumptions"), "actual_assumptions"),
        extra_assumptions=_assumption_list(draft.get("conditional_assumptions"), "conditional_assumptions"),
    )
    statement = library["original_statement"]
    packet = {
        "problem_id": "V6_01",
        "original_statement": statement,
        "original_statement_sha256": _sha256(statement),
        "review_statement": statement,
        "final_statement": statement,
        "assumptions": [],
        "proof": draft["proof"],
        "proof_sha256": _sha256(draft["proof"]),
        "blueprint_sha256": _sha256(draft["blueprint_markdown"]),
        "is_original_proven": False,
        "publication_scope": "candidate_only",
        "historical_final_status": _final_status(run_dir),
        "publication_allowed": False,
        "dependency_manifest": manifest,
    }
    _write_pack(output_dir, packet, manifest)
    return {
        "problem_id": "V6_01",
        "output_dir": str(output_dir),
        "historical_final_status": packet["historical_final_status"],
        "publication_allowed": False,
        "proof_sha256": packet["proof_sha256"],
        "blueprint_sha256": packet["blueprint_sha256"],
        "dependency_ready": manifest["ready_for_publication"],
    }


def build_v5_03_conditional_pack(project_root: Path, output_dir: Path) -> Dict[str, Any]:
    project_root = Path(project_root)
    output_dir = Path(output_dir)
    run_dir = _run_dir(project_root, "V5_03")
    draft = _load_json(run_dir / "draft.json")
    library = _load_json(project_root / "lemma_library" / "V5_03.json")
    assumptions = _assumption_list(draft.get("conditional_assumptions"), "conditional_assumptions")
    packet = build_conditional_proposition(library["original_statement"], assumptions, draft["proof"])
    evidence_index: Dict[str, List[Dict[str, Any]]] = {}
    calls: List[Dict[str, Any]] = []
    for dependency_id in ("V4_03", "V4_04", "V4_05"):
        record = load_evidence_record(project_root, dependency_id)
        if record is not None:
            evidence_index[dependency_id] = [record]
        calls.append(
            {
                "dependency_id": dependency_id,
                "usage_locations": find_usage_locations(draft["proof"], dependency_id),
                "satisfied_here": "由条件假设 H 承担；未据此宣称上游无条件结论已证。",
            }
        )
    manifest = build_dependency_manifest(
        problem_id="V5_03",
        body_calls=calls,
        evidence_index=evidence_index,
        packet_suggested=list(library.get("dependencies") or []),
        original_assumptions=_assumption_list(library.get("actual_assumptions"), "actual_assumptions"),
        extra_assumptions=assumptions,
    )
    packet["problem_id"] = "V5_03"
    packet["problem_version"] = packet["review_statement_sha256"]
    packet["blueprint_sha256"] = _sha256(draft["blueprint_markdown"])
    packet["historical_final_status"] = _final_status(run_dir)
    packet["publication_allowed"] = False
    packet["dependency_manifest"] = manifest
    _write_pack(output_dir, packet, manifest)
    return {
        "problem_id": "V5_03",
        "output_dir": str(output_dir),
        "is_original_proven": False,
        "publication_allowed": False,
        "assumption_count": len(assumptions),
        "dependency_ready": manifest["ready_for_final_review"],
        "missing_dependencies": [item["dependency_id"] for item in manifest["dependencies"] if item["status"] == "missing"],
    }

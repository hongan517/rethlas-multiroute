from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from .dependencies import build_dependency_manifest, suggested_dependency_ids
from .draft_protocol import build_conditional_proposition
from .history import HISTORY_INDEX_MANIFEST_KEY
from .paths import PathConfinementError, confine_output_dir, confine_path, validate_path_component
from .recovery_packs import build_v5_03_conditional_pack, build_v6_01_dependency_pack, load_evidence_record
from .review_queue import ReviewQueue
from .subproblems import SubproblemStore, build_v4_03_subproblems, build_v4_04_subproblems, render_subproblem_markdown


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _load_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected object in {path}")
    return payload


_PROBLEM_ID = re.compile(r"V\d+_\d+")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def validate_history_index(index: Any) -> None:
    if not isinstance(index, dict) or index.get("schema_version") != 1:
        raise ValueError("history index schema_version must be 1")
    required_top_level = {"batch_id", "selected_runs", "problems", "statistics", "reference_checks", "missing_sources"}
    if not required_top_level <= set(index):
        raise ValueError("history index is incomplete")
    problems = index["problems"]
    if not isinstance(problems, list) or not problems:
        raise ValueError("history index problems must be a non-empty list")
    statistics = index["statistics"]
    if not isinstance(statistics, dict):
        raise ValueError("history index statistics must be an object")
    required_statistics = {
        "total_problems",
        "gpt_tasks",
        "gpt_tasks_new",
        "step5_requests",
        "step5_requests_new",
        "step5_failed_lines",
        "negative_control_tasks",
        "actual_review_tasks",
    }
    if not required_statistics <= set(statistics):
        raise ValueError("history index statistics are incomplete")
    for key in required_statistics:
        value = statistics[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"history index statistic {key} must be a non-negative integer")
    if statistics["total_problems"] != len(problems):
        raise ValueError("history index statistics total_problems does not match problems")
    if not isinstance(statistics.get("gpt_task_kinds"), dict) or not all(
        isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for key, value in statistics["gpt_task_kinds"].items()
    ):
        raise ValueError("history index statistics gpt_task_kinds must be an object of counts")
    if not isinstance(index["selected_runs"], list) or len(index["selected_runs"]) != len(problems):
        raise ValueError("history index selected_runs must match problems")
    if not isinstance(index["missing_sources"], list) or not isinstance(index["reference_checks"], dict):
        raise ValueError("history index source metadata is malformed")

    selected_by_id: Dict[str, Dict[str, Any]] = {}
    for selected in index["selected_runs"]:
        if not isinstance(selected, dict):
            raise ValueError("history index selected_runs entries must be objects")
        problem_id = selected.get("problem_id")
        if not isinstance(problem_id, str) or not _PROBLEM_ID.fullmatch(problem_id):
            raise ValueError("history index contains an invalid problem id")
        if problem_id in selected_by_id:
            raise ValueError(f"history index contains duplicate problem id {problem_id}")
        validate_path_component(selected.get("run_id"), "selected run_id")
        selected_by_id[problem_id] = selected

    required_view_fields = {
        "stable_id",
        "problem_id",
        "run_id",
        "run_dir",
        "reused",
        "execution",
        "artifact",
        "review",
        "dependencies",
        "next_action",
        "source_manifest",
        "issues",
    }
    seen: set[str] = set()
    for view in problems:
        if not isinstance(view, dict) or not required_view_fields <= set(view):
            raise ValueError("history index problem view is incomplete")
        problem_id = view["problem_id"]
        if not isinstance(problem_id, str) or not _PROBLEM_ID.fullmatch(problem_id):
            raise ValueError("history index contains an invalid problem id")
        if problem_id in seen:
            raise ValueError(f"history index contains duplicate problem id {problem_id}")
        seen.add(problem_id)
        validate_path_component(view["run_id"], "run_id")
        expected_run_dir = f"runs/paper_{problem_id}/auto_{view['run_id']}"
        if view["run_dir"] != expected_run_dir:
            raise ValueError(f"history index run_dir is invalid for {problem_id}")
        selected = selected_by_id.get(problem_id)
        if selected is None or selected.get("run_id") != view["run_id"] or selected.get("run_dir") != view["run_dir"]:
            raise ValueError(f"history index selected run does not match {problem_id}")
        if not isinstance(view["stable_id"], str) or not view["stable_id"] or not isinstance(view["reused"], bool):
            raise ValueError(f"history index view metadata is invalid for {problem_id}")
        if not isinstance(view["source_manifest"], dict) or not isinstance(view["issues"], list):
            raise ValueError(f"history index view source metadata is invalid for {problem_id}")

        artifact = view["artifact"]
        if not isinstance(artifact, dict) or not {"kind", "statement_sha256", "conditional_assumptions", "raw_candidates", "unresolved_gaps"} <= set(artifact):
            raise ValueError(f"history index artifact is incomplete for {problem_id}")
        statement_sha256 = artifact["statement_sha256"]
        if not isinstance(statement_sha256, str) or not _SHA256.fullmatch(statement_sha256):
            raise ValueError(f"history index artifact statement_sha256 is missing or invalid for {problem_id}")
        if not isinstance(artifact["kind"], str) or not artifact["kind"]:
            raise ValueError(f"history index artifact kind is invalid for {problem_id}")
        if not isinstance(artifact["conditional_assumptions"], list) or not isinstance(artifact["raw_candidates"], list) or not isinstance(artifact["unresolved_gaps"], list):
            raise ValueError(f"history index artifact lists are invalid for {problem_id}")

        review = view["review"]
        if not isinstance(review, dict) or not {"actual", "final"} <= set(review):
            raise ValueError(f"history index review is incomplete for {problem_id}")
        if not isinstance(review["actual"], list) or not isinstance(review["final"], dict):
            raise ValueError(f"history index review shape is invalid for {problem_id}")
        if not isinstance(review["final"].get("status"), str) or not review["final"]["status"]:
            raise ValueError(f"history index final review status is invalid for {problem_id}")

        execution = view["execution"]
        if not isinstance(execution, dict) or not {"technical_failures", "budgets", "gpt_task_count", "step5_call_count", "gpt_task_kinds"} <= set(execution):
            raise ValueError(f"history index execution is incomplete for {problem_id}")
        if not isinstance(execution["technical_failures"], list) or not isinstance(execution["budgets"], dict) or not isinstance(execution["gpt_task_kinds"], dict):
            raise ValueError(f"history index execution shape is invalid for {problem_id}")
        for key in ("gpt_task_count", "step5_call_count"):
            if isinstance(execution[key], bool) or not isinstance(execution[key], int) or execution[key] < 0:
                raise ValueError(f"history index execution {key} is invalid for {problem_id}")

        dependencies = view["dependencies"]
        dependency_lists = {"packet_suggested", "body_references", "draft_declared", "original_assumptions", "extra_assumptions"}
        if not isinstance(dependencies, dict) or not dependency_lists <= set(dependencies):
            raise ValueError(f"history index dependencies are incomplete for {problem_id}")
        if not all(isinstance(dependencies[key], list) for key in dependency_lists):
            raise ValueError(f"history index dependency lists are invalid for {problem_id}")

        next_action = view["next_action"]
        if not isinstance(next_action, dict) or not {"category", "detail", "offline_continue"} <= set(next_action):
            raise ValueError(f"history index next_action is incomplete for {problem_id}")
        if not all(isinstance(next_action[key], str) and next_action[key] for key in ("category", "detail", "offline_continue")):
            raise ValueError(f"history index next_action is invalid for {problem_id}")


def verify_source_manifest(
    project_root: Path,
    manifest_path: Path,
    *,
    history_index_path: Path | None = None,
) -> None:
    project_root = Path(project_root).resolve()
    manifest = _load_json(Path(manifest_path))
    if history_index_path is None:
        if HISTORY_INDEX_MANIFEST_KEY in manifest:
            raise ValueError("history index binding requires history_index_path")
    else:
        entry = manifest.pop(HISTORY_INDEX_MANIFEST_KEY, None)
        if not isinstance(entry, dict):
            raise ValueError("history index binding is missing from source manifest")
        raw = Path(history_index_path).read_bytes()
        if entry.get("bytes") != len(raw) or entry.get("sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError("history index binding hash or size mismatch")
    for relative_path, entry in manifest.items():
        if not isinstance(relative_path, str) or not isinstance(entry, dict):
            raise ValueError("invalid source manifest entry")
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"source manifest path escapes project root: {relative_path}")
        source = confine_path(project_root / relative, project_root, field="source manifest path")
        if not source.is_file():
            raise ValueError(f"source manifest file is missing: {relative_path}")
        raw = source.read_bytes()
        if len(raw) != entry.get("bytes") or hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
            raise ValueError(f"source manifest hash or size mismatch: {relative_path}")


def _library(project_root: Path, problem_id: str) -> Dict[str, Any]:
    validate_path_component(problem_id, "problem_id")
    library = _load_json(project_root / "lemma_library" / f"{problem_id}.json")
    if library.get("problem_id") != problem_id:
        raise ValueError(f"library problem_id does not match {problem_id}")
    return library


def _manifest_for_view(project_root: Path, view: Dict[str, Any]) -> Dict[str, Any]:
    suggested = list(view.get("dependencies", {}).get("packet_suggested", []))
    suggested_ids = set(suggested_dependency_ids(suggested))
    declared_ids = set(
        suggested_dependency_ids(
            list(view.get("dependencies", {}).get("draft_declared", [])),
            field="draft_declared",
        )
    )
    dependency_ids = sorted(
        suggested_ids
        | declared_ids
        | set(view.get("dependencies", {}).get("body_references", []))
    )
    dependency_ids = [dependency_id for dependency_id in dependency_ids if dependency_id != view["problem_id"]]
    evidence_index: Dict[str, List[Dict[str, Any]]] = {}
    calls: List[Dict[str, Any]] = []
    for dependency_id in dependency_ids:
        validate_path_component(dependency_id, "dependency_id")
        try:
            record = load_evidence_record(project_root, dependency_id)
        except PathConfinementError:
            raise
        except (OSError, ValueError, json.JSONDecodeError):
            record = None
        if record is not None:
            evidence_index[dependency_id] = [record]
        calls.append(
            {
                "dependency_id": dependency_id,
                "usage_locations": ["historical draft; exact line pending"],
                "satisfied_here": "historical reference only; applicability must be rechecked before formal review",
            }
        )
    return build_dependency_manifest(
        problem_id=view["problem_id"],
        body_calls=calls,
        evidence_index=evidence_index,
        packet_suggested=list(view.get("dependencies", {}).get("packet_suggested", [])),
        original_assumptions=list(view.get("dependencies", {}).get("original_assumptions", [])),
        extra_assumptions=list(view.get("dependencies", {}).get("extra_assumptions", [])),
    )


def _base_packet(project_root: Path, view: Dict[str, Any]) -> Dict[str, Any]:
    library = _library(project_root, view["problem_id"])
    statement = library.get("original_statement") or ""
    artifact = view.get("artifact", {})
    run_dir = confine_path(project_root / view["run_dir"], project_root, field="run_dir")
    draft_path = run_dir / "draft.json"
    draft = _load_json(draft_path) if draft_path.is_file() else {}
    proof = draft.get("proof")
    assumptions = list(artifact.get("conditional_assumptions") or view.get("dependencies", {}).get("extra_assumptions") or [])
    if assumptions and isinstance(proof, str) and proof.strip():
        packet = build_conditional_proposition(statement, assumptions, proof)
        packet["review_statement_sha256"] = _sha256(packet["review_statement"])
    else:
        packet = {
            "original_statement": statement,
            "original_statement_sha256": _sha256(statement),
            "assumptions": assumptions,
            "candidate_statement": statement,
            "review_statement": statement,
            "review_statement_sha256": _sha256(statement),
            "final_statement": statement,
            "final_statement_sha256": _sha256(statement),
            "proof": proof,
            "proof_sha256": _sha256(proof) if isinstance(proof, str) else None,
            "is_original_proven": False,
            "publication_scope": "candidate_only",
        }
    packet.update(
        {
            "problem_id": view["problem_id"],
            "problem_version": artifact.get("version") or view["run_id"],
            "blueprint_sha256": artifact.get("blueprint_sha256"),
            "dependency_manifest": _manifest_for_view(project_root, view),
            "historical_final_status": view["review"]["final"]["status"],
            "publication_allowed": False,
        }
    )
    return packet


def _subproblem_store(project_root: Path, output_dir: Path, view: Dict[str, Any]) -> SubproblemStore:
    library = _library(project_root, view["problem_id"])
    version = view["artifact"].get("version") or view["run_id"]
    budgets = view.get("execution", {}).get("budgets", {})
    remaining_request_budget = max(0, int(budgets.get("step5_max", 0)) - int(budgets.get("step5_used", 0)))
    return SubproblemStore(
        output_dir,
        parent_id=view["problem_id"],
        parent_version=version,
        original_statement=library.get("original_statement") or "",
        max_active=3,
        max_attempts=2,
        depth=1,
        request_budget=remaining_request_budget,
    )


def _write_subproblem_markdown(store: SubproblemStore, item: Dict[str, Any]) -> None:
    _write_text(store.root / f"{item['subproblem_id']}.md", render_subproblem_markdown(item))


def _build_v6_04_gap(project_root: Path, output_dir: Path, view: Dict[str, Any]) -> Dict[str, Any]:
    store = _subproblem_store(project_root, output_dir / "subproblems" / "V6_04", view)
    item = store.derive(
        {
            "number": 1,
            "title": "有限个局部 PS 截断球外余项",
            "statement": "追踪有限个局部 PS 截断球外的估计 X(v_n;U_n\\setminus∪_i B(x_{i,n},r_{i,n}))=o_n(1)，其中 U_n=B(y_n,β_nρ_n)。",
            "known_conditions": [
                "原题固定正距离下界且覆盖任意子列",
                "原题热流、碰撞和近极小假设",
                "必须保留 r_{i,n}||u_t(t'_n)||_2→0",
            ],
            "goal": "指出 ε 固定时能把 Cε+o_n(1) 改进到所需结论的独立动力学信息；若 H 只是重述目标，明确标记。",
            "quantifiers": "固定 ε；任意进一步子列；有限个局部 PS 截断球",
            "scale_or_region": "U_n=B(y_n,β_nρ_n)；球外余项",
            "available_results": [],
            "references": ["V6_04 actual_3", "V6_04 actual_4", "执行书第 5.3 节"],
            "constraints": [
                "不得仅由 Λ_n||u_t(t'_n)||_2→0 推出 r_{i,n}||u_t(t'_n)||_2→0",
                "不得把覆盖余项消失包装成原题合格答案",
                "静态快照只能检验局部推断，除非已实现热流、碰撞和近极小假设",
                "不得把该覆盖条件写成所有路线的必要条件",
            ],
        }
    )
    current_proof_sha256 = view["artifact"].get("proof_sha256")
    current_statement_sha256 = view["artifact"].get("statement_sha256")
    current_observations = {
        entry["label"]: entry
        for entry in view["review"]["actual"]
        if entry.get("label") in {"actual_3", "actual_4"}
        and entry.get("proof_sha256") == current_proof_sha256
        and entry.get("statement_sha256") == current_statement_sha256
        and isinstance(entry.get("verdict"), str)
        and entry.get("verdict") != "correct"
    }
    reconciled_items = store.list()
    for stored_item in reconciled_items:
        retained_history = []
        observation_count = 0
        for entry in stored_item.get("history", []):
            if "observation" not in entry:
                retained_history.append(entry)
                continue
            current = current_observations.get(entry.get("observation"))
            if (
                current is not None
                and entry.get("proof_sha256") == current_proof_sha256
                and entry.get("statement_sha256") == current_statement_sha256
                and isinstance(entry.get("verdict"), str)
                and entry.get("verdict") != "correct"
                and not entry.get("new_derivation")
            ):
                retained_history.append(entry)
                observation_count += 1
        stored_item["history"] = retained_history
        stored_item["no_progress_streak"] = observation_count
        if observation_count >= 2:
            stored_item["status"] = "stopped_no_progress"
        elif stored_item.get("status") == "stopped_no_progress":
            stored_item["status"] = "pending_research"
    store.state["items"] = reconciled_items
    store.state["stop_whole_rewrite"] = any(
        stored_item.get("status") == "stopped_no_progress" for stored_item in reconciled_items
    )
    store.save()
    persisted_observations = {
        entry.get("observation")
        for stored_item in reconciled_items
        for entry in stored_item.get("history", [])
        if "observation" in entry
    }
    observed_labels: List[str] = []
    for label in ("actual_3", "actual_4"):
        entry = current_observations.get(label)
        if entry is None:
            continue
        observed_labels.append(label)
        if label not in persisted_observations and not store.stop_whole_rewrite():
            store.record_observation(
                item["subproblem_id"],
                label,
                new_derivation=False,
                proof_sha256=entry["proof_sha256"],
                statement_sha256=entry["statement_sha256"],
                verdict=entry.get("verdict"),
            )
            persisted_observations.add(label)
    observations = [
        entry
        for stored_item in store.list()
        for entry in stored_item.get("history", [])
        if "observation" in entry
        and entry.get("proof_sha256") == current_proof_sha256
        and entry.get("statement_sha256") == current_statement_sha256
        and isinstance(entry.get("verdict"), str)
        and entry.get("verdict") != "correct"
        and not entry.get("new_derivation")
    ]
    should_stop = len(observations) >= 2
    _write_subproblem_markdown(store, item)
    v6_03 = _library(project_root, "V6_03")
    v6_04 = _library(project_root, "V6_04")
    assumptions_03 = list(v6_03.get("actual_assumptions") or [])
    assumptions_04 = list(v6_04.get("actual_assumptions") or [])
    hash_03 = _sha256(_canonical(assumptions_03))
    hash_04 = _sha256(_canonical(assumptions_04))
    conditions_match = assumptions_03 == assumptions_04
    gap = {
        "problem_id": "V6_04",
        "parent_version": view["artifact"].get("version") or view["run_id"],
        "gap_id": item["subproblem_id"],
        "fingerprint": item["fingerprint"],
        "suspected_restatement": True,
        "policy_action": "stop_whole_rewrite" if should_stop else "continue_existing_policy",
        "repeated_no_progress_observations": len(observations),
        "observation_sources": [current_observations[label]["source"] for label in observed_labels],
        "request_budget_consumed": store.budget_used(),
        "shared_breakpoint": {
            "id": "local_ps_cutoff_outside_remainder_v1",
            "required_estimate": "X(v_n;U_n\\setminus\\bigcup_i B(x_{i,n},r_{i,n}))=o_n(1), U_n=B(y_n,\\beta_n\\rho_n)",
            "required_derivative_control": "r_{i,n}||u_t(t'_n)||_2→0",
            "forbidden_inference": "不得仅由 Λ_n||u_t(t'_n)||_2→0 推出所需局部控制",
            "fixed_epsilon_question": "ε 固定时，什么动力学信息能把 Cε+o_n(1) 改进到所需结论？",
            "reuse_rule": "只有原题假设哈希完全一致才复用同一子题；否则只保留共同断点模板。",
        },
        "assumption_comparison": {
            "V6_03_assumptions_sha256": hash_03,
            "V6_04_assumptions_sha256": hash_04,
            "conditions_match": conditions_match,
            "reused_subproblem": conditions_match,
            "applicable_to": ["V6_03", "V6_04"] if conditions_match else [],
        },
        "no_new_math_claim": True,
    }
    _write_json(output_dir / "gaps" / "V6_04" / "gap_record.json", gap)
    _write_text(
        output_dir / "gaps" / "V6_04" / "gap_record.md",
        "\n".join(
            [
                "# V6_04 缺口记录",
                "",
                f"- 状态：疑似重述目标；无新增推导的持久化观察数={len(observations)}；策略=`{gap['policy_action']}`。",
                "- 不宣称任何新数学结论。",
                f"- 共同断点：`{gap['shared_breakpoint']['id']}`。",
                f"- 必须保留：`{gap['shared_breakpoint']['required_derivative_control']}`。",
                f"- 假设比较：V6_03/V6_04 conditions_match=`{conditions_match}`；未吻合时不复用子题。",
                "",
                render_subproblem_markdown(item),
            ]
        ),
    )
    return gap


def _build_local_revision_notes(project_root: Path, output_dir: Path, views: Dict[str, Dict[str, Any]]) -> None:
    v6_02 = views["V6_02"]
    issues = v6_02["review"]["final"].get("issues", [])
    old_hash = v6_02["artifact"].get("proof_sha256")
    lines = [
        "# V6_02 局部修订请求",
        "",
        f"- 旧版正文哈希：`{old_hash}`。",
        "- 旧版 actual_2=correct 只属于旧哈希；修订稿不得继承该判定。",
        "- 禁止添加 0≤χ0≤1；原题只给出光滑、单位球内为一、二倍球外为零。",
        "- 分别检查 ||χ0||∞ 与 ||1−χ0||∞ 控制乘子和误差的可行性。",
        "- 若改正文，必须生成新哈希、重新送审，并保留旧版拒绝事实。",
        "",
        "## 历史终审异议",
    ]
    lines.extend(f"- {issue}" for issue in issues)
    _write_text(output_dir / "local_revision" / "V6_02_request.md", "\n".join(lines) + "\n")

    v6_03 = views["V6_03"]
    lines = [
        "# V6_03 可读草稿恢复与局部修订预览",
        "",
        "## 数学审查事实（不属于技术失败）",
    ]
    for finding in v6_03["review"]["math_findings"]:
        lines.append(f"- {finding['label']} / {finding.get('location')}: {finding.get('issue')}")
    lines.extend(["", "## 技术失败（单独保留）"])
    for failure in v6_03["execution"]["technical_failures"]:
        lines.append(f"- {failure['type']} / {failure.get('task_id')}: {failure.get('message')}")
    lines.extend(["", "## 原始响应恢复候选"])
    for candidate in v6_03["artifact"]["raw_candidates"]:
        lines.append(
            f"- {candidate['source']}；parse={candidate['parse_status']}；finish={candidate.get('finish_reason')}；http={candidate.get('http_status')}"
        )
    lines.extend(["", "下一步：先恢复可读正文并保存原始字节，再核对幂次、符号和有限覆盖外余项；不得把技术失败计为新的数学失败。"])
    _write_text(output_dir / "local_revision" / "V6_03_recovery.md", "\n".join(lines) + "\n")


def _queue_category(view: Dict[str, Any]) -> str | None:
    problem_id = view["problem_id"]
    final_status = view["review"]["final"].get("current_version_status", view["review"]["final"]["status"])
    artifact = view["artifact"]
    artifact_kind = artifact["kind"]
    if final_status == "approved":
        return None
    if problem_id == "V6_01":
        return "missing_evidence"
    if problem_id == "V5_03":
        return "conditional_review"
    if final_status == "skipped_budget":
        return "final_review_missing"
    if problem_id in {"V4_03", "V4_04", "V6_04"}:
        return "new_derivation"
    # These historical classifications are part of the final7 recovery queue
    # contract; preserving prose declarations must not silently reclassify them.
    if problem_id in {"V1_04", "V1_05", "V4_01", "V4_05", "V5_04"}:
        return "technical_unknown"
    if artifact_kind in {"partial", "none", "recoverable_candidate"}:
        return "partial"
    if final_status == "rejected":
        return "local_revision"
    current_actual = [
        item for item in view["review"]["actual"]
        if item.get("proof_sha256") == artifact.get("proof_sha256")
        and item.get("statement_sha256") == artifact.get("statement_sha256")
    ]
    if current_actual and artifact_kind in {"complete_candidate", "conditional_candidate"}:
        latest = current_actual[-1]
        if latest.get("verdict") == "correct":
            return "ready_for_review"
    if view["execution"]["technical_failures"] and not view["review"]["actual"]:
        return "technical_unknown"
    return "local_revision"


def _build_queue(project_root: Path, output_dir: Path, views: Dict[str, Dict[str, Any]], pack_packets: Dict[str, Dict[str, Any]]) -> ReviewQueue:
    queue = ReviewQueue(
        output_dir,
        evidence_loader=lambda dependency_id: load_evidence_record(project_root, dependency_id),
    )
    for problem_id in sorted(views):
        view = views[problem_id]
        category = _queue_category(view)
        if category is None:
            continue
        try:
            packet = pack_packets.get(problem_id) or _base_packet(project_root, view)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            if isinstance(exc, PathConfinementError):
                raise
            packet = {
                "problem_id": problem_id,
                "problem_version": view.get("artifact", {}).get("version") or view.get("run_id"),
                "packet_error": f"{type(exc).__name__}: {exc}",
            }
            if category in {"ready_for_review", "conditional_review", "final_review_missing", "local_revision"}:
                category = "technical_unknown"
        if category == "ready_for_review" and not packet["dependency_manifest"].get("ready_for_final_review"):
            category = "missing_evidence"
        stage = "final" if category == "final_review_missing" else ("draft" if category in {"partial", "new_derivation"} else "actual")
        queue.add(
            problem_id,
            category,
            packet,
            stage=stage,
            verifier_version="historical-unknown",
            prompt_version="historical-unknown",
            reason=view["next_action"]["detail"],
            source=view["run_dir"],
        )
    return queue


def _preview_lines(problem_ids: List[str], views: Dict[str, Dict[str, Any]], title: str) -> List[str]:
    lines = [f"# {title}", ""]
    for problem_id in problem_ids:
        view = views[problem_id]
        lines.extend(
            [
                f"## {problem_id}",
                f"- 最后有效版本：{view['artifact'].get('version') or '无'}。",
                f"- 当前缺口：{json.dumps(view['artifact'].get('first_unresolved_step'), ensure_ascii=False)}。",
                f"- 下一动作：{view['next_action']['detail']}",
                f"- 历史运行：`{view['run_dir']}`。",
                "",
            ]
        )
    return lines


def _recovery_rows(views: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for problem_id in sorted(views):
        view = views[problem_id]
        artifact = view.get("artifact", {})
        actual = view.get("review", {}).get("actual", [])
        latest = actual[-1] if actual else None
        if latest is None:
            review_evidence = "无正式证明判定"
        else:
            current = (
                latest.get("proof_sha256") == artifact.get("proof_sha256")
                and latest.get("statement_sha256") == artifact.get("statement_sha256")
            )
            prefix = "" if current else "stale_historical_actual:"
            review_evidence = f"{prefix}{latest.get('label')}={latest.get('verdict')} proof_sha256={latest.get('proof_sha256')}"
        final = view.get("review", {}).get("final", {})
        final_status = final.get("current_version_status", final.get("status"))
        review_evidence += (
            f"; stale_historical_final={final.get('status')}"
            if final_status == "stale"
            else f"; final={final_status}"
        )
        gap = artifact.get("first_unresolved_step") or view.get("next_action", {}).get("detail") or "来源待核"
        next_action = view.get("next_action", {})
        rows.append(
            {
                "problem_id": problem_id,
                "last_valid_version": f"{artifact.get('kind', 'none')}:{artifact.get('version') or view.get('run_id')}",
                "review_evidence": review_evidence,
                "current_gap": gap,
                "next_action": f"{next_action.get('category', 'unknown')}: {next_action.get('detail', '')}",
                "offline_continue": next_action.get("offline_continue", "unknown"),
            }
        )
    return rows


def _write_recovery_list(output_dir: Path, rows: List[Dict[str, Any]]) -> None:
    _write_json(output_dir / "recovery_list.json", rows)
    fields = ["problem_id", "last_valid_version", "review_evidence", "current_gap", "next_action", "offline_continue"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _write_text(output_dir / "recovery_list.csv", buffer.getvalue())
    lines = [
        "# 26 题恢复清单",
        "",
        "| 题号 | 最后有效版本 | 审查证据 | 当前缺口 | 下一动作 | 可否离线继续 |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        values = [str(row[field]).replace("|", "\\|").replace("\n", " ") for field in fields]
        lines.append("| " + " | ".join(values) + " |")
    _write_text(output_dir / "recovery_list.md", "\n".join(lines) + "\n")


def _write_missing_optional_artifacts(
    project_root: Path,
    output_dir: Path,
    views: Dict[str, Dict[str, Any]],
    required_missing: List[Any],
) -> None:
    optional = {name: [] for name in ("draft.json", "route.json", "final_review.json")}
    for problem_id in sorted(views):
        run_dir = project_root / views[problem_id]["run_dir"]
        for name in optional:
            if not (run_dir / name).is_file():
                optional[name].append(problem_id)
    payload = {
        "required_source_missing": required_missing,
        "optional_artifact_missing": optional,
        "note": "Absence is preserved as a historical fact; no proof or verdict is reconstructed.",
    }
    _write_json(output_dir / "missing_optional_artifacts.json", payload)


def build_offline_previews(
    project_root: Path,
    history_index_path: Path,
    output_dir: Path,
    *,
    output_root: Path | None = None,
) -> Dict[str, Any]:
    project_root = Path(project_root)
    history_index_path = Path(history_index_path)
    output_dir = confine_output_dir(project_root, Path(output_dir), output_root=output_root)
    verify_source_manifest(
        project_root,
        history_index_path.parent / "source_manifest.json",
        history_index_path=history_index_path,
    )
    index = _load_json(history_index_path)
    validate_history_index(index)
    output_dir.mkdir(parents=True, exist_ok=False)
    views = {view["problem_id"]: view for view in index["problems"]}
    statistics = index["statistics"]
    recovery_rows = _recovery_rows(views)
    _write_recovery_list(output_dir, recovery_rows)
    _write_missing_optional_artifacts(project_root, output_dir, views, index.get("missing_sources", []))

    pack_results: Dict[str, Dict[str, Any]] = {}
    pack_packets: Dict[str, Dict[str, Any]] = {}
    for problem_id, builder in (("V6_01", build_v6_01_dependency_pack), ("V5_03", build_v5_03_conditional_pack)):
        pack_dir = output_dir / "packs" / problem_id
        try:
            result = builder(project_root, pack_dir)
            pack_packets[problem_id] = _load_json(pack_dir / "review_packet.json")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, PathConfinementError):
                raise
            error = f"{type(exc).__name__}: {exc}"
            _write_json(pack_dir / "error.json", {"problem_id": problem_id, "status": "blocked", "error": error})
            pack_results[problem_id] = {
                "problem_id": problem_id,
                "status": "blocked",
                "error": error,
                "output_dir": pack_dir.relative_to(output_dir).as_posix(),
            }
        else:
            result["output_dir"] = pack_dir.relative_to(output_dir).as_posix()
            pack_results[problem_id] = result

    for problem_id, builder in (("V4_03", build_v4_03_subproblems), ("V4_04", build_v4_04_subproblems)):
        error_dir = output_dir / "subproblems" / problem_id
        try:
            store = _subproblem_store(project_root, error_dir, views[problem_id])
            for item in builder(store):
                _write_subproblem_markdown(store, item)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, PathConfinementError):
                raise
            error = f"{type(exc).__name__}: {exc}"
            _write_json(error_dir / "error.json", {"problem_id": problem_id, "status": "blocked", "error": error})
    try:
        v6_04_gap = _build_v6_04_gap(project_root, output_dir, views["V6_04"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, PathConfinementError):
            raise
        error = f"{type(exc).__name__}: {exc}"
        _write_json(output_dir / "new_math" / "V6_04" / "error.json", {"problem_id": "V6_04", "status": "blocked", "error": error})
        v6_04_gap = {"suspected_restatement": False, "policy_action": "technical_unknown", "error": error}
        _write_json(output_dir / "new_math" / "V6_04" / "gap_record.json", v6_04_gap)
    _build_local_revision_notes(project_root, output_dir, views)

    queue = _build_queue(project_root, output_dir, views, pack_packets)
    reuse_ids = ["V6_01", "V1_05", "V5_04"]
    local_ids = ["V6_02", "V5_03", "V6_03"]
    new_math_ids = ["V4_03", "V4_04", "V6_04"]
    formal_ids = sorted(
        {
            item["problem_id"]
            for item in queue.list()
            if item["category"] in {"ready_for_review", "final_review_missing", "conditional_review"}
        }
    )
    previews = {
        "reuse_material": reuse_ids,
        "local_revision": local_ids,
        "new_derivation": new_math_ids,
        "formal_review": formal_ids,
    }
    for name, problem_ids in previews.items():
        _write_text(output_dir / "previews" / f"{name}.md", "\n".join(_preview_lines(problem_ids, views, name)) + "\n")
    _write_json(output_dir / "recovery_previews.json", previews)

    calibration_preview = {
        "historical_gpt_tasks": statistics["gpt_tasks"],
        "new_gpt_tasks": statistics["gpt_tasks_new"],
        "route_tasks": statistics["gpt_task_kinds"].get("route_decision", 0),
        "negative_control_candidates": statistics["negative_control_tasks"],
        "actual_review_tasks": statistics["actual_review_tasks"],
        "final_review_tasks": statistics["gpt_task_kinds"].get("final_review", 0),
        "potential_savings_tasks_under_current_evidence": 0,
        "reason": "历史材料不足以按验证器版本、提示词、题型和错误类型证明可复用校准；只列候选，不估算额度。",
        "quota_conversion": "not_performed",
    }
    report = {
        "status": "completed",
        "history_index_sha256": hashlib.sha256(history_index_path.read_bytes()).hexdigest(),
        "problem_count": len(views),
        "historical_task_counts": {
            "gpt_tasks": statistics["gpt_tasks"],
            "gpt_tasks_new": statistics["gpt_tasks_new"],
            "step5_requests": statistics["step5_requests"],
            "step5_requests_new": statistics["step5_requests_new"],
            "step5_failed_lines": statistics["step5_failed_lines"],
            "negative_control_tasks": statistics["negative_control_tasks"],
            "actual_review_tasks": statistics["actual_review_tasks"],
        },
        "directly_reusable_materials": ["V6_01 dependency pack", "V1_05 timeout reconciliation", "V5_04 timeout reconciliation"],
        "formal_review_tasks": len(formal_ids),
        "queue_summary": queue.summary(),
        "calibration_preview": calibration_preview,
        "packs": pack_results,
        "v6_04_gap": {"suspected_restatement": v6_04_gap["suspected_restatement"], "policy_action": v6_04_gap["policy_action"]},
        "external_actions": {"gpt_requests": 0, "step5_requests": 0, "codex_processes": 0, "verification_requests": 0, "publications": 0},
        "budget_change": 0,
        "new_verified_drafts": 0,
    }
    _write_json(output_dir / "offline_report.json", report)
    return report

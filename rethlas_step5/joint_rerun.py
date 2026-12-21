"""Durable, bounded coordinator for the five-problem follow-up batch."""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import re
import subprocess
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .joint_quota import validate_hermes_monitor_sample
from .ledger import Ledger, atomic_write_json
from .modes import ModeGuard
from .multiroute import FileLock, MultirouteError, canonical_hash, require_id
from .protocol import extract_json_object, validate_reasoning_response
from .runner import Step5ResponseError, Step5Runner, classify_step5_response, step5_messages, step5_request_summary

PROBLEMS = {"V4_03": 20, "V4_04": 24, "V6_04": 24, "V6_02": 8, "V5_03": 16}
PILOT_PROBLEMS = {"V4_03": 5}
EXTRA_PROBLEMS = {key: 0 for key in ("V1_03", "V1_05", "V2_02", "V2_03", "V3_03", "V4_02",
                                     "V5_02", "V5_04", "V6_01", "V6_03", "V7_02")}
NIGHT_PROBLEMS = {key: 4 for key in (
    "V1_01", "V1_02", "V1_03", "V1_04", "V1_05",
    "V2_01", "V2_02", "V2_03",
    "V3_01", "V3_02", "V3_03",
    "V4_01", "V4_02", "V4_03", "V4_04", "V4_05",
    "V5_01", "V5_02", "V5_03", "V5_04",
    "V6_01", "V6_02", "V6_03", "V6_04",
    "V7_01", "V7_02",
)}
P0_THREE_PROBLEMS = {"V4_02_a": 2, "V4_04_a": 2, "V6_04_a": 2}
SCOPE_LIMITS = {"five": PROBLEMS, "extra-11": EXTRA_PROBLEMS, "pilot-v4-03": PILOT_PROBLEMS,
                "night-26-review": NIGHT_PROBLEMS, "p0-three-incremental": P0_THREE_PROBLEMS}
CUTOFF = datetime(2026, 12, 20, tzinfo=timezone.utc)
SECTIONS = ("Statement", "Assumptions", "Goal", "Available Results", "References", "Constraints")
ROUTES = ("gpt", "step5")
FIELDS = ("statement", "assumptions", "unresolved_gaps", "dependencies")
REVIEW_FIELDS = ("decision", "scope", "location", "reason", "repair_target")
NIGHT_REVIEW_DECISIONS = {"pass", "return", "conditional", "insufficient"}
NIGHT_REVIEW_TASK_TYPES = {"night_first_review", "night_rereview"}
NIGHT_STEP5_TASK_TYPES = {"night_step5_first", "night_step5_revision", "night_step5_repair", "night_step5_recovery"}
NIGHT_CORE_REVIEW_PROBLEMS = {"V4_03", "V4_04", "V6_02"}
TECHNICAL_OUTCOMES = {
    "empty_sse", "truncated", "invalid_json", "invalid_candidate", "schema_error",
    "protocol_error", "invalid_response", "transport_failure", "http_error", "rate_limited",
}
UNKNOWN_STAGES = {"sending", "unknown"}
ACTIVE_STAGES = {"reserved", "sending", "unknown"}


def now_utc():
    return datetime.now(timezone.utc)


def instant(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("time must have an explicit UTC offset")
    return result.astimezone(timezone.utc)


def _read_bytes(path):
    path = Path(path)
    deadline = time.monotonic() + 5.0
    while True:
        try:
            return path.read_bytes()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def read(path):
    return json.loads(_read_bytes(path))


def read_case(config_path, case):
    root = config_path.resolve().parent
    paths = [case["problem"], *case["references"]]
    materials = []
    for relative in paths:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("missing or unconfined problem/reference")
        materials.append(path.read_bytes())
    if hashlib.sha256(materials[0]).hexdigest() != case["problem_sha256"]:
        raise ValueError("problem SHA-256 mismatch")
    problem, *refs = (raw.decode("utf-8-sig") for raw in materials)
    section_prefix = "#### " if case.get("input_format") == "ready-v1" else "## "
    if any(section_prefix + section not in problem.splitlines() for section in SECTIONS):
        raise ValueError("missing problem sections")
    pinned = case.get("reference_sha256")
    if pinned is not None and pinned != [hashlib.sha256(raw).hexdigest() for raw in materials[1:]]:
        raise ValueError("reference SHA-256 mismatch")
    return problem, refs


def requires_task_adjustment(row):
    """Only truncation-class failures require a changed mathematical task."""
    return row.get("outcome") == "truncated" or row.get("failure_kind") in {
        "reasoning_only_length", "truncated_content",
    }


def normalize_candidate(value):
    value = validate_reasoning_response(value)
    for key in ("statement", "new_inference"):
        if not isinstance(value.get(key), str):
            raise ValueError(f"missing {key}")
    if not value["statement"].strip():
        raise ValueError("empty statement")
    if not isinstance(value.get("assumptions"), list) or any(not isinstance(s, str) for s in value["assumptions"]):
        raise ValueError("invalid assumptions")
    if value.get("kind") not in ("complete_candidate", "local_lemma", "conditional_reduction", "unresolved"):
        raise ValueError("invalid candidate classification")
    if value["kind"] == "complete_candidate" and (value["assumptions"] or value["unresolved_gaps"]):
        raise ValueError("candidate is not complete under original assumptions")
    return value


def _quote_known_json_keys(text, known_keys):
    """Quote only known object keys outside strings, leaving proof bytes intact."""
    output = []
    index = 0
    in_string = False
    escaped = False
    while index < len(text):
        char = text[index]
        if in_string:
            output.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            output.append(char)
            index += 1
            continue
        if char in "{,":
            output.append(char)
            index += 1
            while index < len(text) and text[index].isspace():
                output.append(text[index])
                index += 1
            match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(\s*:)", text[index:])
            if match and match.group(1) in known_keys:
                output.append(f'"{match.group(1)}"{match.group(2)}')
                index += len(match.group(0))
            continue
        output.append(char)
        index += 1
    return "".join(output)


def recover_candidate_payload(content, *, allowed_methods=None):
    """Recover only deterministic JSON formatting defects; never invent proof text."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("candidate content is empty")
    text = content.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1]).strip()
    known_keys = {
        "branch", "current_conclusion", "statement", "proof_or_counterexample", "new_inference",
        "assumptions", "dependencies", "unresolved_gaps", "next_step", "kind",
    }
    quoted = _quote_known_json_keys(text, known_keys)
    attempts = (("strict_json", text, True), ("json_strict_false", text, False),
                ("quote_known_keys", quoted, True))
    errors = []
    for method, candidate_text, strict in attempts:
        if allowed_methods is not None and method not in allowed_methods:
            continue
        try:
            value = json.loads(candidate_text, strict=strict)
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{method}:{type(exc).__name__}")
            continue
        if not isinstance(value, dict):
            errors.append(f"{method}:not_object")
            continue
        missing_fields = []
        if "new_inference" not in value:
            value = dict(value)
            value["new_inference"] = ""
            missing_fields.append("new_inference")
        try:
            candidate = normalize_candidate(value)
        except ValueError as exc:
            errors.append(f"{method}:{exc}")
            continue
        return candidate, {"method": method, "missing_fields": missing_fields,
                           "original_content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
    raise ValueError("candidate content is not recoverable without inventing fields: " + "; ".join(errors))


def release_unknown_capacity(state_path, record_path, *, now=None, allowed_releases):
    """Release only an explicitly scoped local capacity lease while preserving the remote unknown."""
    state_path = Path(state_path).resolve()
    record_path = Path(record_path).resolve()
    if not isinstance(allowed_releases, dict):
        raise ValueError("unknown capacity release scope is missing")
    record = read(record_path)
    if not isinstance(record, dict) or record.get("format") != "rethlas-unknown-capacity-release-v1":
        raise ValueError("invalid unknown capacity release record")
    if record.get("user_confirmed") is not True or not isinstance(record.get("authorized_by"), str) or not record["authorized_by"].strip():
        raise ValueError("unknown capacity release is not explicitly authorized")
    if record.get("release_local_capacity") is not True or record.get("preserve_unknown") is not True:
        raise ValueError("release must preserve unknown state and release only local capacity")
    if record.get("remote_terminal_state") != "unknown" or type(record.get("allow_followup")) is not bool:
        raise ValueError("invalid unknown capacity release semantics")
    scope_key = (record.get("batch_id"), record.get("attempt_id"))
    if scope_key == ("joint-20261219", "V6_02-step5-2") and record["allow_followup"] is not False:
        raise ValueError("legacy V6_02-step5-2 must not be followed up or retransmitted")
    if scope_key not in allowed_releases or allowed_releases[scope_key] is not record["allow_followup"]:
        raise ValueError("unknown capacity release identity is outside the authorized scope")
    process_check = record.get("process_check")
    if (not isinstance(process_check, dict) or not isinstance(process_check.get("checked_at"), str)
            or process_check.get("active_processes") != []):
        raise ValueError("unknown capacity release requires a no-active-process check")
    observed = now or now_utc()
    try:
        checked_at = instant(process_check["checked_at"])
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid unknown capacity process check timestamp") from exc
    if checked_at > observed or (observed - checked_at).total_seconds() > 300:
        raise ValueError("unknown capacity process check is stale or from the future")
    record_hash = hashlib.sha256(record_path.read_bytes()).hexdigest()
    with FileLock(state_path.parent / "state.lock"):
        state = read(state_path)
        if state.get("batch_id") != record.get("batch_id"):
            raise ValueError("capacity release batch mismatch")
        if any(item.get("stage") in {"reserved", "sending"} for item in state.get("attempts", [])):
            raise ValueError("capacity release requires no active local send or reservation")
        row = next((item for item in state.get("attempts", []) if item.get("attempt_id") == record.get("attempt_id")), None)
        if row is None or row.get("stage") != "unknown" or "sent" not in row:
            raise ValueError("capacity release target is not a charged unknown")
        if row.get("local_capacity_state") == "released":
            previous = row.get("capacity_release", {})
            if previous.get("record_sha256") != record_hash:
                raise ValueError("unknown capacity was already released by a different record")
            return {"released": True, "idempotent": True, "attempt_id": row["attempt_id"]}
        state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
        if state_hash != record.get("state_sha256"):
            raise ValueError("state hash changed since capacity release authorization")
        for key in ("dispatch_id", "config_sha256", "prompt_sha256", "sent"):
            if row.get(key) != record.get(key):
                raise ValueError(f"capacity release attempt identity mismatch: {key}")
        for key, relative in (("request_sha256", "request.json"), ("dispatch_sha256", "dispatch.json")):
            if key in record:
                artifact = state_path.parent / row["attempt_id"] / relative
                if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != record[key]:
                    raise ValueError(f"capacity release artifact identity mismatch: {key}")
        receipt_path = state_path.parent / row["attempt_id"] / "receipt.json"
        if receipt_path.exists():
            raise ValueError("capacity release cannot overwrite a trusted receipt")
        min_age = record.get("min_age_seconds", 0)
        if type(min_age) is not int or min_age < 0:
            raise ValueError("invalid capacity release minimum age")
        if (observed - instant(row["sent"])).total_seconds() < min_age:
            raise ValueError("capacity release target is younger than the authorized minimum age")
        release = {"record_sha256": record_hash, "released_at": observed.isoformat(),
                   "reason": record["reason"], "allow_followup": record["allow_followup"],
                   "remote_terminal_state": "unknown", "state_sha256": state_hash,
                   "pre_state_sha256": state_hash, "process_check": copy.deepcopy(process_check)}
        atomic_write_json(state_path.parent / row["attempt_id"] / "capacity-release.json",
                          {**record, "applied_at": observed.isoformat(), "record_sha256": record_hash})
        row["local_capacity_state"] = "released"
        row["capacity_release"] = release
        state.setdefault("events", []).append({"action": "unknown_local_capacity_released",
                                               "at": observed.isoformat(), "attempt_id": row["attempt_id"],
                                               "record_sha256": record_hash, "allow_followup": record["allow_followup"],
                                               "remote_terminal_state": "unknown"})
        atomic_write_json(state_path, state)
    return {"released": True, "idempotent": False, "attempt_id": row["attempt_id"],
            "allow_followup": record["allow_followup"], "remote_terminal_state": "unknown"}


def normalize_night_review(value, row, candidate):
    """Validate a GPT review independently from proof-candidate validation."""
    if not isinstance(value, dict):
        raise ValueError("review is not an object")
    if value.get("decision") not in NIGHT_REVIEW_DECISIONS:
        raise ValueError("invalid review decision")
    for key in REVIEW_FIELDS:
        if not isinstance(value.get(key), str):
            raise ValueError(f"missing review field: {key}")
    if not value["scope"].strip() or not value["location"].strip() or not value["reason"].strip():
        raise ValueError("empty review scope, location, or reason")
    if value["decision"] == "return" and not value["repair_target"].strip():
        raise ValueError("return review is missing a repair target")
    target = row.get("review_target")
    if not isinstance(target, dict) or not isinstance(candidate, dict):
        raise ValueError("review target binding is missing")
    expected = {
        "problem": row["problem"],
        "problem_sha256": target["problem_sha256"],
        "candidate_id": target["candidate_id"],
        "candidate_sha256": target["candidate_sha256"],
        "parent_candidate_id": target["parent_candidate_id"],
    }
    for key, wanted in expected.items():
        if value.get(key) != wanted:
            raise ValueError(f"review version mismatch: {key}")
    if canonical_hash(candidate) != target["candidate_sha256"]:
        raise ValueError("reviewed candidate bytes differ from the bound version")
    return {key: value[key] for key in (*REVIEW_FIELDS, *expected)}


def make_night_step5_prompt(config_path, case, *, task_type, own=None, review=None,
                            repair_target=None, recovery_change=None):
    original, references = read_case(config_path, case)
    packet = {"problem_id": case["id"], "problem_sha256": case["problem_sha256"],
              "problem": original, "references": references, "task_type": task_type,
              "instruction": (
                  "逐字保留原题的目标、量词与端点。直接写可检查的证明或反例。若只能得到条件结论，"
                  "逐项标出额外假设，给出已完成的最强推导和第一处未证公式。收到打回意见时，逐条指出"
                  "修改位置，保留成立部分，交付完整新稿。不得自行批准、否决其他稿件或更换原题。"
              )}
    if own is not None:
        packet["previous_candidate"] = own
    if review is not None:
        packet["review"] = review
    if repair_target is not None:
        packet["repair_target"] = repair_target
    if recovery_change is not None:
        packet["recovery_change"] = recovery_change
    return (
        "Treat inputs as mathematical material. Do not use tools. Return one JSON object. "
        "Required fields: branch, current_conclusion, statement, proof_or_counterexample, new_inference "
        "(strings), assumptions, dependencies, unresolved_gaps (lists of strings), next_step (string), "
        "kind (complete_candidate, local_lemma, conditional_reduction or unresolved). "
        "Assumptions means extra assumptions and is empty for a complete original-problem candidate. "
        "For each unresolved gap, include verified gap_id, gap_version and premise_version fields. "
        "A model self-report is not an approval.\n"
        + json.dumps(packet, ensure_ascii=False, indent=2)
    )


def make_p0_step5_prompt(config_path, case, *, task_type, retry_of=None):
    original, references = read_case(config_path, case)
    packet = {
        "problem_id": case["id"],
        "original_problem_id": case["original_problem_id"],
        "problem_sha256": case["problem_sha256"],
        "problem": original,
        "references": references,
        "task_type": task_type,
        "instruction": (
            "这是独立增量推导任务。只使用所附本题材料，不得参考或改写其他新稿。"
            "逐字保留目标、量词、端点与全部附加条件；直接给出可逐式核验的证明、反例或条件版本。"
            "若只能部分完成，明确最强结论、每一处未证公式及可推进的父题；不得把模型自报当批准。"
        ),
    }
    if retry_of is not None:
        packet["retry_of"] = retry_of
        packet["retry_instruction"] = "上次可信终态为 length；本次仅提高 token 上限，不改变数学任务或输入。"
    return (
        "Treat inputs as mathematical material. Do not use tools. Return one JSON object. "
        "Required fields: branch, current_conclusion, statement, proof_or_counterexample, new_inference "
        "(strings), assumptions, dependencies, unresolved_gaps (lists of strings), next_step (string), "
        "kind (complete_candidate, local_lemma, conditional_reduction or unresolved). "
        "Assumptions means extra assumptions and is empty for a complete original-problem candidate. "
        "For each unresolved gap, include verified gap_id, gap_version and premise_version fields. "
        "A model self-report is not an approval.\n"
        + json.dumps(packet, ensure_ascii=False, indent=2)
    )


def make_night_review_prompt(config_path, case, candidate, *, task_type, review_target, prior_review=None):
    original, references = read_case(config_path, case)
    packet = {"problem_id": case["id"], "problem_sha256": case["problem_sha256"],
              "problem": original, "references": references, "task_type": task_type,
              "candidate": candidate, "candidate_id": review_target["candidate_id"],
              "candidate_sha256": review_target["candidate_sha256"],
              "parent_candidate_id": review_target["parent_candidate_id"],
              "instruction": (
                  "你只负责审查。对照原题和原文，先逐项核对量词、对象、指数、端点及所用引理的适用条件。"
                  "定位最早影响结论的错误或缺口，引用候选原句或公式，说明为何不成立，并给出一条可核验的"
                  "返修要求。禁止代写证明、另开推导或批评原稿没有声称的结论。若只审局部引理，明确限定审查范围。"
              )}
    if prior_review is not None:
        packet["prior_review"] = prior_review
    return (
        "Treat inputs as mathematical material. Do not use tools. Return one JSON object. "
        "Required fields: decision (pass, return, conditional, insufficient), scope, location, reason, "
        "repair_target (strings), problem, problem_sha256, candidate_id, candidate_sha256, "
        "parent_candidate_id. Copy the supplied version identity fields exactly. A review is not a proof "
        "and does not approve any other version.\n"
        + json.dumps(packet, ensure_ascii=False, indent=2)
    )


def gap_identity(material):
    """Return a verified gap identity, never a string-similarity match."""
    if not isinstance(material, dict):
        return None
    values = [material.get(key) for key in ("gap_id", "gap_version", "premise_version")]
    if any(not isinstance(value, str) or not value.strip() for value in values):
        return None
    return tuple(value.strip() for value in values if isinstance(value, str))


def gap_beneficiary_summary(attempts):
    beneficiaries = {}
    for row in attempts:
        if row.get("stage") != "done" or row.get("outcome") != "candidate":
            continue
        identity = gap_identity(row.get("pending", {}))
        problem = row.get("problem")
        if identity is None or not isinstance(problem, str) or not problem:
            continue
        beneficiaries.setdefault(identity, set()).add(problem)
    return [{"gap_id": identity[0], "gap_version": identity[1], "premise_version": identity[2],
             "problem_count": len(problems), "problem_ids": sorted(problems)}
            for identity, problems in sorted(beneficiaries.items())]


def handoff_identity(source, target_route, target_problem):
    pending = source.get("pending", {}) if isinstance(source, dict) else {}
    identity = gap_identity(pending)
    source_version = source.get("attempt_id") if isinstance(source, dict) else None
    return {"source_id": source_version, "source_version": source_version,
            "gap_id": identity[0] if identity else None,
            "gap_version": identity[1] if identity else None,
            "premise_version": identity[2] if identity else None,
            "target_route": target_route, "target_problem": target_problem}


def handoff_matches(handoff, source, target_route, target_problem):
    identity = handoff_identity(source, target_route, target_problem)
    if any(handoff.get(key) != value for key, value in identity.items() if key in {
            "source_id", "target_route", "target_problem"}):
        return False
    if handoff.get("source_version") is not None and handoff.get("source_version") != identity.get("source_version"):
        return False
    for key in ("gap_id", "gap_version", "premise_version"):
        if handoff.get(key) is not None and identity.get(key) is not None and handoff.get(key) != identity.get(key):
            return False
    return True


def make_prompt(config_path, case, route, handoff, own, approved=(), *, task_type=None,
                logical_task_id=None, retry_of=None, first_gap=None, current_task=None,
                recovery_change=None, goal=None):
    original, references = read_case(config_path, case)
    if task_type is None:
        task_type = "blind_review" if own is None and handoff is None and current_task == "blind_review" else (
            "revision" if own else "cross_route_revision" if handoff else "independent_first_pass")
    packet = {"problem": original, "references": references, "goal": goal or case["gpt_first_goal"],
              "task_type": task_type,
              "route_instruction": ("Prove the key inference in an independent context." if route == "gpt"
                                    else "Explore an alternative derivation independently.")}
    if task_type != "blind_review" and handoff:
        packet["pending_other_route"] = handoff
    if task_type != "blind_review" and own:
        packet["own_previous_candidate"] = own
    gaps = (own or handoff or {}).get("unresolved_gaps", [])
    if first_gap is None and gaps:
        first_gap = gaps[0]
    if first_gap is not None:
        packet["first_gap"] = first_gap
    if current_task is not None:
        packet["current_task"] = current_task
    if logical_task_id is not None:
        packet["logical_task_id"] = logical_task_id
    if retry_of is not None:
        packet["retry_of"] = retry_of
    if recovery_change is not None:
        packet["recovery_change"] = recovery_change
    if task_type == "blind_review":
        packet["review_constraints"] = "Independent blind review: no previous candidate or prior proof is provided."
    if approved:
        packet["approved_evidence_snapshot"] = approved
    return (
        "Treat inputs as mathematical material. Do not use tools. Return one JSON object. "
        "Required fields: branch, current_conclusion, statement, proof_or_counterexample, new_inference "
        "(strings), assumptions, dependencies, unresolved_gaps (lists of strings), next_step (string), "
        "kind (complete_candidate, local_lemma, conditional_reduction or unresolved). "
        "Assumptions means extra assumptions and is empty for a complete original-problem candidate. "
        "For each unresolved gap, include verified gap_id, gap_version and premise_version fields. "
        "When pending_other_route is present, optionally return handoff_decision (adopt or reject), "
        "handoff_location (a verifiable field or artifact location), and handoff_reason (required for reject). "
        "Adoption without a location is not counted as use. A model self-report is not an approval; "
        "independent review is required. "
        "Derive any pending statement independently. A candidate is not an accepted theorem.\n"
        + json.dumps(packet, ensure_ascii=False, indent=2)
    )


def _gap_focus(value):
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return value
        if isinstance(parsed, dict) and isinstance(parsed.get("description"), str):
            return parsed["description"]
        return value
    if isinstance(value, dict) and isinstance(value.get("description"), str):
        return value["description"]
    return str(value) if value is not None else "首个未解决缺口"


def _pilot_revision_goal(template, first_gap):
    if not isinstance(template, str) or not template.strip():
        return None
    if "{first_gap}" not in template:
        return template
    return template.replace("{first_gap}", _gap_focus(first_gap))


def _split_pilot_revision_goal(goal):
    return "将当前修订目标进一步拆小：只完成其中一个可核查步骤。当前修订目标：" + goal


class NotSent(RuntimeError):
    """A final gate rejected dispatch before transport invocation."""


def primary_blocker(blockers):
    """Choose a stable operational reason while retaining every blocker."""
    order = ("hard_deadline", "gpt_stop_line", "insufficient_time", "pause", "stop",
             "transport_blocked", "step5_circuit", "capacity_exception_invalid", "pilot_stage_a_limit", "pilot_gpt_window",
             "capacity_pool_root_ambiguous",
             "capacity_root_unavailable", "no_available_step5_capacity", "shared_capacity_unreadable", "capacity_full",
             "reconciliation_required", "quota_at_or_below_20", "quota_stale", "quota_unavailable",
             "quota_receipt_reused", "offline", "weekly_reset_invalid_or_elapsed", "first_pass_incomplete",
             "math_stagnation", "technical_recovery_exhausted", "technical_change_unavailable", "input_blocked",
             "problem_budget_exhausted", "route_budget_exhausted", "no_open_gap", "no_reviewable_candidate",
             "already_reviewed", "review_closed", "rereview_returned", "awaiting_rereview", "repair_incomplete",
             "first_review_budget_exhausted", "rereview_budget_exhausted", "technical_retry_not_allowed")
    return next((item for item in order if item in blockers), blockers[0] if blockers else "dispatch_blocked")


class Batch:
    def __init__(self, config_path, root, batch_id, mode, clock=now_utc, approved_snapshot=None):
        self.config_path = Path(config_path).resolve()
        self.config = read(self.config_path)
        self.root = Path(root).resolve()
        self.id = require_id(batch_id, "batch id")
        self.path = self.root / self.id
        if self.path.exists() and self.path.resolve() != self.path:
            raise ValueError("batch directory must not be redirected")
        self.mode, self.clock = mode, clock
        self.sleep = time.sleep
        self.approved_snapshot = approved_snapshot
        self.cases = {case["id"]: case for case in self.config["tasks"]}
        scope = self.config.get("scope", "five")
        expected = SCOPE_LIMITS.get(scope)
        if expected is None:
            raise ValueError("unknown joint rerun scope")
        self.night_review = scope == "night-26-review"
        self.p0_three = scope == "p0-three-incremental"
        if self.night_review and list(self.cases) != list(NIGHT_PROBLEMS):
            raise ValueError("night-26-review task order differs from the authorized order")
        if self.p0_three and list(self.cases) != list(P0_THREE_PROBLEMS):
            raise ValueError("p0-three-incremental task order differs from the authorized order")
        self.pilot_plan = self.config.get("pilot", {}).get("stage_plan") if scope == "pilot-v4-03" else None
        expected_step5 = {"V4_03": 0} if self.pilot_plan == "B" else expected
        if set(self.cases) != set(expected) or len(self.config["tasks"]) != len(expected) or any(
            self.cases[k]["step5_max"] != v for k, v in expected_step5.items()
        ):
            raise ValueError("unexpected scope identities or budgets")
        gpt_cfg = self.config.get("gpt", {})
        step5_cfg = self.config.get("step5", {})
        self.gpt_limit = gpt_cfg.get("max_tasks", 10)
        self.gpt_first_pass = gpt_cfg.get("first_pass_per_problem", 1)
        self.gpt_max_followups = gpt_cfg.get("max_followups_per_problem", 2)
        self.gpt_max_inflight = gpt_cfg.get("max_inflight", 1)
        self.gpt_first_review_limit = gpt_cfg.get("first_review_limit", 3)
        self.gpt_rereview_limit = gpt_cfg.get("rereview_limit", 2)
        self.step5_limit = step5_cfg.get("max_physical_requests", 92)
        self.max_technical_retries = step5_cfg.get("max_technical_retries_per_task", 2)
        self.max_workers = self.config.get("max_workers", 3)
        self.step5_quota_pool = step5_cfg.get("quota_pool", "step5-main")
        self.joint_mode = self.config.get("joint_mode", True) is True
        configured_roots = step5_cfg.get("capacity_roots", [])
        if not isinstance(configured_roots, list) or any(not isinstance(item, str) for item in configured_roots):
            raise ValueError("invalid Step5 capacity roots")
        self._capacity_roots_override = None
        self._configured_capacity_roots = tuple(Path(item).resolve() for item in configured_roots)
        pool_root = step5_cfg.get("capacity_pool_root")
        self.capacity_pool_root = Path(pool_root).resolve() if isinstance(pool_root, str) and pool_root else None
        if any(type(value) is not int or value < 0 for value in (
            self.gpt_limit, self.gpt_first_pass, self.gpt_max_followups, self.step5_limit,
            self.gpt_first_review_limit, self.gpt_rereview_limit,
            self.max_technical_retries, self.max_workers,
        )):
            raise ValueError("invalid scope budgets")
        if self.gpt_max_inflight != 1 or self.max_workers < 1:
            raise ValueError("invalid concurrency configuration")
        if self.night_review and (
                self.step5_limit != 104 or step5_cfg.get("max_tokens", 32768) != 32768
                or self.gpt_limit != self.gpt_first_review_limit + self.gpt_rereview_limit
                or (self.gpt_limit, self.gpt_first_review_limit, self.gpt_rereview_limit) not in {(5, 3, 2), (8, 6, 2)}
                or self.gpt_first_pass != 0 or self.gpt_max_followups != 1
                or self.max_workers not in {1, 2} or self.max_technical_retries != 1):
            raise ValueError("night-26-review budgets exceed the authorized scope")
        if self.p0_three and (
                self.step5_limit != 6 or step5_cfg.get("max_tokens", 32768) != 32768
                or self.gpt_limit != 0 or self.gpt_first_pass != 0 or self.gpt_max_followups != 0
                or self.max_workers != 1 or self.max_technical_retries != 1):
            raise ValueError("p0-three-incremental budgets exceed the authorized scope")
        if self.p0_three and any(
                case.get("input_format") != "ready-v1" or case.get("original_problem_id") != key.replace("_a", ".a")
                for key, case in self.cases.items()):
            raise ValueError("p0-three-incremental task input identity is invalid")
        if not isinstance(self.step5_quota_pool, str) or not self.step5_quota_pool.strip():
            raise ValueError("invalid Step5 quota pool")
        self.transport_budget = {
            "max_tokens": step5_cfg.get("max_tokens", 32768),
            "first_data_timeout_seconds": step5_cfg.get("first_data_timeout_seconds", 90),
            "idle_timeout_seconds": step5_cfg.get("idle_timeout_seconds", 90),
            "total_timeout_seconds": step5_cfg.get("total_timeout_seconds", 480),
            "cleanup_timeout_seconds": step5_cfg.get("cleanup_timeout_seconds", 30),
        }
        if any(type(value) is not int or value <= 0 for value in self.transport_budget.values()):
            raise ValueError("invalid Step5 transport budget")
        self.first_pass_total = len(self.cases) * self.gpt_first_pass if self.gpt_limit else 0
        if self.gpt_limit < self.first_pass_total:
            raise ValueError("GPT budget cannot cover the configured first pass")
        self.step5_limits = dict(expected_step5)
        if scope == "pilot-v4-03":
            if self.pilot_plan not in {"A", "ABC", "B"}:
                raise ValueError("pilot stage plan must be A, ABC, or B")
            if self.pilot_plan == "B":
                if (self.step5_limit != 0 or self.max_technical_retries != 0
                        or self.max_workers != 1 or self.gpt_first_pass != 1
                        or self.gpt_max_followups != 0 or self.gpt_limit != 1):
                    raise ValueError("stage B exceeds the authorized single-problem scope")
                if self.config.get("capacity_exception"):
                    raise ValueError("stage B cannot use a capacity exception")
                if self.config.get("local", {}).get("approval_stores"):
                    raise ValueError("stage B cannot use approval stores")
            elif (self.step5_limit not in {3, 5} or (self.step5_limit == 3 and self.pilot_plan != "A")
                    or self.max_workers != 1 or self.gpt_first_pass != 1
                    or self.gpt_max_followups != 0 or self.gpt_limit not in {0, 1}
                    or (self.pilot_plan == "ABC" and self.gpt_limit != 1)
                    or (self.pilot_plan == "A" and self.gpt_limit != 0)):
                raise ValueError("pilot budgets exceed the authorized single-problem scope")
        if self.config.get("capacity_exception") and scope != "pilot-v4-03":
            raise ValueError("capacity exception is only available to the pilot scope")
        self.config_hash = canonical_hash(self.config)
        cutoff = instant(self.config["hard_dispatch_stop"])
        gpt_stop = instant(self.config["gpt_no_new_tasks"])
        self.batch_authorization = self._load_batch_authorization(cutoff, gpt_stop)
        if gpt_stop > cutoff - timedelta(minutes=30):
            raise ValueError("configuration exceeds authorized absolute limits")
        self.state_path = self.path / "state.json"
        self.lock = FileLock(self.path / "state.lock")
        self.dispatch_lock = FileLock(self.path / "dispatcher.lock")
        self.capacity_lock = FileLock(self.root / ".joint-capacity.lock")
        self.initial = {
            "batch_id": self.id, "mode": mode, "config_sha256": self.config_hash,
            "batch_authorization": copy.deepcopy(self.batch_authorization),
            "deadline": cutoff.isoformat(), "gpt_stop": gpt_stop.isoformat(), "weekly_ceiling": None,
            "control": "run", "state": "initialized", "heartbeat": None, "quota": None,
            "gpt_gate": "unobserved", "next_quota_check": None, "quota_consumed_query_ids": [],
            "step5_quota_pool": self.step5_quota_pool,
            "transport_budget": self.transport_budget,
            "attempts": [], "events": [], "blocked_problems": {}, "decisions": [], "reviews": {},
        }

    def _load_batch_authorization(self, cutoff, gpt_stop):
        """Validate an optional, explicit authorization for a new independent batch."""
        reference = self.config.get("batch_authorization")
        if not reference:
            if cutoff > CUTOFF:
                raise ValueError("new batch requires explicit independent authorization")
            return None
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("invalid batch authorization reference")
        path = Path(reference)
        if not path.is_absolute():
            path = self.config_path.parent / path
        record = read(path.resolve())
        if not isinstance(record, dict) or record.get("format") != "rethlas-batch-authorization-v1":
            raise ValueError("invalid batch authorization record")
        if record.get("batch_id") != self.id or record.get("user_confirmed") is not True:
            raise ValueError("batch authorization identity or user confirmation mismatch")
        if not isinstance(record.get("authorized_by"), str) or not record["authorized_by"].strip():
            raise ValueError("batch authorization is missing its authorizer")
        if record.get("config_sha256") != self.config_hash:
            raise ValueError("batch authorization config digest mismatch")
        try:
            if instant(record["absolute_cutoff"]) != cutoff or instant(record["gpt_no_new_tasks"]) != gpt_stop:
                raise ValueError("batch authorization cutoff mismatch")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("batch authorization cutoff mismatch") from exc
        expected_budgets = {"gpt": self.gpt_limit, "step5": self.step5_limit,
                            "step5_by_problem": self.step5_limits}
        if record.get("budgets") != expected_budgets:
            raise ValueError("batch authorization budgets mismatch")
        if self.pilot_plan is not None and (
                record.get("scope") != "pilot-v4-03" or record.get("pilot_stages") != self.pilot_plan):
            raise ValueError("batch authorization pilot scope mismatch")
        if self.night_review and (
                record.get("scope") != "night-26-review"
                or record.get("review_budgets") != {"first": self.gpt_first_review_limit,
                                                    "rereview": self.gpt_rereview_limit,
                                                    "per_problem": 1}):
            raise ValueError("batch authorization night review scope mismatch")
        if self.p0_three and record.get("scope") != "p0-three-incremental":
            raise ValueError("batch authorization p0 scope mismatch")
        wrapper_hash = self.config.get("local", {}).get("artifact_sha256", {}).get("step5_script")
        if (not isinstance(wrapper_hash, str) or len(wrapper_hash) != 64 or
                any(ch not in "0123456789abcdef" for ch in wrapper_hash) or
                record.get("wrapper_sha256") != wrapper_hash):
            raise ValueError("batch authorization wrapper digest mismatch")
        return record

    def _ensure_state(self, state):
        """Additive, read-only compatibility migration for older state files."""
        for key, value in self.initial.items():
            state.setdefault(key, copy.deepcopy(value))
        state.setdefault("selection_counts", {})
        state.setdefault("last_selected", {})
        state.setdefault("approved_versions", {})
        state.setdefault("consumed_permits", [])
        state.setdefault("quota_consumed_query_ids", [])
        state.setdefault("handoffs", [])
        state.setdefault("reconciliation", {})
        return state

    def change(self, action):
        # One root-level lock serializes reservations across sibling coordinators
        # that share the same physical provider quota. No external I/O occurs here.
        with self.capacity_lock, self.lock:
            state = read(self.state_path) if self.state_path.is_file() else copy.deepcopy(self.initial)
            self._ensure_state(state)
            if state["config_sha256"] != self.config_hash or state["mode"] != self.mode:
                raise ValueError("config or execution mode differs from existing batch")
            result = action(state)
            deadline = time.monotonic() + 5.0
            while True:
                try:
                    atomic_write_json(self.state_path, state)
                    break
                except PermissionError:
                    # Windows cannot replace a file while another thread has it
                    # open for a read-only status/capacity check. Retry only the
                    # atomic replace; the state locks remain held throughout.
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)
            return result

    def status(self):
        state = read(self.state_path) if self.state_path.is_file() else copy.deepcopy(self.initial)
        self._ensure_state(state)
        if state["config_sha256"] != self.config_hash or state["mode"] != self.mode:
            raise ValueError("config or mode differs from persisted batch")
        attempts = state["attempts"]
        step5_rows = [row for row in attempts if row.get("route") == "step5"]
        gpt_rows = [row for row in attempts if row.get("route") == "gpt"]
        current_decision = self.dispatch_decision(state, now=self.clock())
        handoffs = state.get("handoffs", [])
        pilot_progress = self._pilot_progress(state) if self.pilot_plan is not None else None
        return {**state, "result_directory": str(self.path), "current_decision": current_decision,
                "pilot": pilot_progress,
                "collaboration": {"gap_beneficiaries": gap_beneficiary_summary(attempts),
                                  "handoff_stages": {stage: sum(item.get("stage") == stage for item in handoffs)
                                                     for stage in ("reserved", "sent", "returned", "approved", "needs_review")}},
                "usage": {"gpt_tasks": len(gpt_rows),
                          "gpt_first_reviews": sum(row.get("task_type") == "night_first_review" for row in gpt_rows),
                          "gpt_rereviews": sum(row.get("task_type") == "night_rereview" for row in gpt_rows),
                          "gpt_valid_reviews": sum(row.get("outcome") == "review" for row in gpt_rows),
                          "gpt_send_leases": sum("sent" in row for row in gpt_rows),
                          "gpt_physical_requests": None,
                          "step5_reservations": len(step5_rows),
                          "step5_charged": sum("sent" in row for row in step5_rows),
                          "step5_by_problem": {key: sum("sent" in row for row in step5_rows if row["problem"] == key)
                                               for key in self.cases},
                          "step5_send_leases": sum("sent" in row for row in step5_rows),
                          "step5_known_terminal": sum(row.get("stage") == "done" for row in step5_rows),
                          "step5_unknown": sum(row.get("stage") in UNKNOWN_STAGES for row in step5_rows),
                          "step5_capacity_released_unknown": sum(row.get("stage") == "unknown"
                                                                  and row.get("local_capacity_state") == "released"
                                                                  for row in step5_rows),
                          "step5_technical_failures": sum(row.get("outcome") in TECHNICAL_OUTCOMES for row in step5_rows),
                          "step5_valid_candidates": sum(row.get("outcome") == "candidate" for row in step5_rows),
                          "handoffs": len(state.get("handoffs", [])),
                          "handoffs_reserved": sum(item.get("stage") == "reserved" for item in handoffs),
                          "handoffs_sent": sum(item.get("stage") == "sent" for item in handoffs),
                          "handoffs_returned": sum(item.get("stage") == "returned" for item in handoffs),
                          "approved": sum(len(rows) for rows in state.get("approved_versions", {}).values()),
                          "reviewed_versions": len(state.get("reviews", {})),
                          "review_decisions": {decision: sum(item.get("decision") == decision
                                                              for item in state.get("reviews", {}).values())
                                               for decision in sorted(NIGHT_REVIEW_DECISIONS)},
                          "limits": {"gpt": self.gpt_limit, "step5": self.step5_limit,
                                     "step5_by_problem": self.step5_limits},
                                     "review_limits": {"first": self.gpt_first_review_limit,
                                                       "rereview": self.gpt_rereview_limit}},
                "inflight": [a["attempt_id"] for a in attempts if a["stage"] in ACTIVE_STAGES],
                "capacity_inflight": [a["attempt_id"] for a in attempts if a["stage"] in ACTIVE_STAGES
                                      and a.get("local_capacity_state") != "released"],
                "problems": list(self.cases)}

    def control(self, command):
        if command not in {"pause", "run", "stop"}:
            raise ValueError(command)
        if not self.state_path.is_file():
            return self.status()

        def apply(state):
            if state["control"] == "stop" and command != "stop":
                raise ValueError("a stopped batch cannot be restarted")
            previous_control = state["control"]
            state["control"] = command
            if command == "run":
                state.pop("transport_blocked", None)
                if previous_control != "run":
                    state["next_quota_check"] = None
            state["events"].append({"action": command, "at": self.clock().isoformat()})
        self.change(apply)
        return self.status()

    def adopt_release(self, new_config_path, new_receipt_path, expected_old_config_sha256, reason):
        """Adopt a newly tested release binding without resetting the durable batch."""
        new_config_path = Path(new_config_path).resolve()
        new_receipt_path = Path(new_receipt_path).resolve()
        if new_config_path != self.config_path:
            raise ValueError("new config must be the active config path")
        if not reason or not reason.strip():
            raise ValueError("release adoption requires a reason")
        receipt = read(new_receipt_path)
        local = self.config.get("local", {})
        if receipt.get("head") != local.get("commit"):
            raise ValueError("release head does not match config")
        if receipt.get("offline_acceptance") != "passed" or receipt.get("rerun_ready") is not True:
            raise ValueError("release acceptance is not complete")
        if any(local.get(key) is not True for key in ("rerun_ready", "codex_cutoff_attested", "step5_wrapper_attested")):
            raise ValueError("config release flags are not enabled")
        if receipt.get("config_sha256") != hashlib.sha256(new_config_path.read_bytes()).hexdigest():
            raise ValueError("release config byte hash mismatch")
        if receipt.get("artifact_sha256") != local.get("artifact_sha256"):
            raise ValueError("release artifact bindings differ")
        previous_config_path = None
        previous_config = None
        if self.night_review:
            previous_ref = receipt.get("previous_config_path")
            if not isinstance(previous_ref, str) or not Path(previous_ref).is_absolute():
                raise ValueError("night release adoption requires the previous config path")
            previous_config_path = Path(previous_ref).resolve()
            if receipt.get("previous_config_sha256") != expected_old_config_sha256:
                raise ValueError("night release previous config hash mismatch")
            previous_config = read(previous_config_path)
            if canonical_hash(previous_config) != expected_old_config_sha256:
                raise ValueError("night release previous config bytes changed")
            if previous_config.get("scope") != self.config.get("scope"):
                raise ValueError("night release scope changed")
            if self._operational_binding(previous_config) != self._operational_binding(self.config):
                raise ValueError("night release operational settings changed")
            previous_tasks = previous_config.get("tasks")
            if not isinstance(previous_tasks, list) or [item.get("id") for item in previous_tasks] != list(self.cases):
                raise ValueError("night release problem order changed")
            previous_by_id = {item["id"]: item for item in previous_tasks}
            for case in self.config["tasks"]:
                if self._task_input_binding(previous_by_id[case["id"]]) != self._task_input_binding(case):
                    raise ValueError(f"night release problem input changed: {case['id']}")
                read_case(self.config_path, case)
        with self.dispatch_lock, self.lock:
            state = read(self.state_path)
            if state["config_sha256"] != expected_old_config_sha256 or state["mode"] != self.mode:
                raise ValueError("existing batch does not match the expected old release")
            if self.night_review:
                old_gpt = (previous_config or {}).get("gpt", {})
                old_budget = (old_gpt.get("max_tasks", 10), old_gpt.get("first_review_limit", 3),
                              old_gpt.get("rereview_limit", 2))
                new_budget = (self.gpt_limit, self.gpt_first_review_limit, self.gpt_rereview_limit)
                prior_first = sum(row.get("route") == "gpt" and row.get("task_type") == "night_first_review"
                                  for row in state["attempts"])
                prior_rereview = sum(row.get("route") == "gpt" and row.get("task_type") == "night_rereview"
                                     for row in state["attempts"])
                prior_gpt = sum(row.get("route") == "gpt" for row in state["attempts"])
                if new_budget == (8, 6, 2):
                    if old_budget != (5, 3, 2) or (prior_first, prior_rereview, prior_gpt) != (3, 0, 3):
                        raise ValueError("night resume budget increase requires exactly three prior first reviews")
                elif new_budget == (5, 3, 2):
                    if old_budget != new_budget or prior_first > 3 or prior_rereview > 2 or prior_gpt > 5:
                        raise ValueError("night resume budget does not match prior GPT usage")
                else:
                    raise ValueError("night resume budget is not authorized")
            if state["control"] != "pause":
                raise ValueError("release adoption requires a paused batch")
            if any(a["stage"] in ("reserved", "sending")
                   or (a["stage"] == "unknown" and a.get("local_capacity_state") != "released")
                   for a in state["attempts"]):
                raise ValueError("release adoption requires no unreleased inflight attempts")
            previous = state["config_sha256"]
            previous_authorization = copy.deepcopy(state.get("batch_authorization"))
            previous_deadline = state["deadline"]
            previous_gpt_stop = state["gpt_stop"]
            previous_weekly_ceiling = state.get("weekly_ceiling")
            previous_quota = copy.deepcopy(state.get("quota"))
            previous_next_quota_check = state.get("next_quota_check")
            new_deadline = instant(self.config["hard_dispatch_stop"])
            if new_deadline <= instant(previous_deadline) and state.get("weekly_ceiling"):
                new_deadline = min(new_deadline, instant(state["weekly_ceiling"]))
            else:
                # A newly authorized window requires a fresh weekly-quota sample.
                state["weekly_ceiling"] = None
            new_gpt_stop = min(instant(self.config["gpt_no_new_tasks"]),
                               new_deadline - timedelta(minutes=30))
            state["config_sha256"] = self.config_hash
            state["batch_authorization"] = copy.deepcopy(self.batch_authorization)
            state["deadline"] = new_deadline.isoformat()
            state["gpt_stop"] = new_gpt_stop.isoformat()
            state.pop("quota", None)
            state.pop("next_quota_check", None)
            state.setdefault("release_history", []).append({
                "at": self.clock().isoformat(), "reason": reason,
                "previous_config_sha256": previous, "config_sha256": self.config_hash,
                "previous_config_path": str(previous_config_path) if previous_config_path is not None else None,
                "previous_batch_authorization": previous_authorization,
                "batch_authorization": copy.deepcopy(self.batch_authorization),
                "previous_deadline": previous_deadline, "deadline": state["deadline"],
                "previous_gpt_stop": previous_gpt_stop, "gpt_stop": state["gpt_stop"],
                "previous_weekly_ceiling": previous_weekly_ceiling, "weekly_ceiling": state["weekly_ceiling"],
                "previous_quota": previous_quota, "previous_next_quota_check": previous_next_quota_check,
                "head": local["commit"], "preserved_attempts": len(state["attempts"]),
            })
            state["state"] = "pause"
            state["events"].append({
                "action": "release_adopted", "at": self.clock().isoformat(), "reason": reason,
                "previous_config_sha256": previous, "config_sha256": self.config_hash,
                "head": local["commit"], "preserved_attempts": len(state["attempts"]),
            })
            atomic_write_json(self.state_path, state)
        return {"action": "release_adopted", "previous_config_sha256": previous,
                "config_sha256": self.config_hash, "head": local["commit"],
                "preserved_attempts": len(state["attempts"])}

    def reset_step5_circuit(self, reason, evidence):
        """Reset only the empty-stream circuit, retaining every charged attempt."""
        if not reason or not reason.strip():
            raise ValueError("circuit reset requires a reason")
        if not isinstance(evidence, list) or any(not isinstance(item, str) or not item for item in evidence):
            raise ValueError("circuit reset requires evidence paths")
        with self.dispatch_lock, self.lock:
            state = read(self.state_path)
            if state["config_sha256"] != self.config_hash or state["mode"] != self.mode:
                raise ValueError("config or execution mode differs from existing batch")
            if state["control"] != "pause":
                raise ValueError("circuit reset requires a manually paused batch")
            if any(a["stage"] in ("reserved", "sending", "unknown") for a in state["attempts"]):
                raise ValueError("circuit reset requires no inflight attempts")
            empties, valid = self.circuit(state["attempts"], state.get("step5_circuit_reset_at"))
            if empties < 3:
                raise ValueError("circuit reset requires three consecutive empty streams")
            now = self.clock()
            state["step5_circuit_reset_at"] = now.isoformat()
            state["step5_circuit"] = {"consecutive_empty": 0,
                                      "max_inflight": 1, "paused": False}
            state["state"] = "pause"
            state["events"].append({
                "action": "step5_circuit_reset", "at": now.isoformat(), "reason": reason,
                "evidence": evidence, "reset_consecutive_empty": empties,
                "preserved_attempts": len(state["attempts"]),
                "preserved_step5_charged": sum("sent" in a and a["route"] == "step5" for a in state["attempts"]),
            })
            atomic_write_json(self.state_path, state)
        return {"action": "step5_circuit_reset", "reset_consecutive_empty": empties,
                "preserved_attempts": len(state["attempts"]),
                "preserved_step5_charged": sum("sent" in a and a["route"] == "step5" for a in state["attempts"]),
                "at": now.isoformat()}

    def update_handoff(self, handoff_id, stage, **details):
        """Record the auditable lifecycle of one cross-route handoff."""
        allowed = {"reserved", "sent", "dispatched", "returned", "used", "adopted", "rejected", "approved", "revoked", "needs_review"}
        if stage not in allowed:
            raise ValueError("invalid handoff stage")
        def apply(state):
            handoff = next((item for item in state.get("handoffs", [])
                            if item.get("handoff_id") == handoff_id or
                            (item.get("source_id") == details.get("source_id") and
                             item.get("target_route") == details.get("target_route") and
                             item.get("target_problem") == details.get("target_problem"))), None)
            if handoff is None:
                raise ValueError("handoff not found")
            receiver = details.get("receiver_attempt_id")
            if stage in {"returned", "used", "adopted", "rejected", "approved"}:
                if not receiver:
                    raise ValueError("handoff receiver attempt is required")
                row = next((item for item in state["attempts"] if item["attempt_id"] == receiver), None)
                if row is None or row.get("stage") != "done" or row.get("source") != handoff["source_id"]:
                    raise ValueError("handoff receiver identity mismatch")
                if row.get("problem") != handoff["target_problem"] or row.get("route") != handoff["target_route"]:
                    raise ValueError("handoff receiver route or problem mismatch")
            previous = handoff.get("stage")
            handoff.update(stage=stage, history=[*handoff.get("history", []),
                                                {"at": self.clock().isoformat(), "from": previous, "to": stage}],
                           **{key: value for key, value in details.items() if key not in {"source_id", "target_route", "target_problem"}})
            state["events"].append({"action": "handoff_updated", "at": self.clock().isoformat(),
                                    "handoff_id": handoff.get("handoff_id", handoff_id), "from": previous,
                                    "to": stage, "receiver_attempt_id": receiver})
        self.change(apply)
        return self.status()

    def record_handoff_return(self, handoff_id, receiver_attempt_id, **details):
        return self.update_handoff(handoff_id, "returned", receiver_attempt_id=receiver_attempt_id, **details)

    def mark_handoff_used(self, handoff_id, receiver_attempt_id, location):
        if not location or not location.strip():
            raise ValueError("handoff use location is required")
        return self.update_handoff(handoff_id, "used", receiver_attempt_id=receiver_attempt_id, use_location=location)

    def approve_version(self, problem, route, attempt_id, reviewer, evidence):
        if route not in ROUTES or not reviewer or reviewer == route or not evidence or not evidence.strip():
            raise ValueError("independent reviewer and evidence are required")
        def apply(state):
            row = next((item for item in state["attempts"] if item["attempt_id"] == attempt_id), None)
            if row is None or row.get("problem") != problem or row.get("route") != route:
                raise ValueError("approval attempt identity mismatch")
            if row.get("stage") != "done" or row.get("outcome") != "candidate":
                raise ValueError("only a completed candidate can be approved")
            version = {"version_id": attempt_id, "attempt_id": attempt_id, "approved_by": reviewer,
                       "evidence": evidence, "approved_at": self.clock().isoformat()}
            versions = state.setdefault("approved_versions", {}).setdefault(problem, {}).setdefault(route, [])
            if not any(item.get("version_id") == attempt_id for item in versions):
                versions.append(version)
            for handoff in state.get("handoffs", []):
                if handoff.get("target_problem") == problem and handoff.get("target_route") == route and handoff.get("receiver_attempt_id") == attempt_id:
                    previous = handoff.get("stage")
                    handoff.update(stage="approved", approved=True, approved_by=reviewer,
                                   approval_evidence=evidence,
                                   history=[*handoff.get("history", []),
                                            {"at": self.clock().isoformat(), "from": previous, "to": "approved"}])
            state["events"].append({"action": "version_approved", "at": self.clock().isoformat(),
                                    "problem": problem, "route": route, "attempt_id": attempt_id,
                                    "reviewer": reviewer})
        self.change(apply)
        return self.status()

    def revoke_approval(self, problem, route, attempt_id, reason):
        if not reason or not reason.strip():
            raise ValueError("approval revocation requires a reason")
        def apply(state):
            versions = state.get("approved_versions", {}).get(problem, {}).get(route, [])
            version = next((item for item in versions if item.get("version_id") == attempt_id), None)
            if version is None:
                raise ValueError("approved version not found")
            versions.remove(version)
            state.setdefault("revoked_versions", []).append({**version, "revoked_at": self.clock().isoformat(),
                                                              "revocation_reason": reason})
            for row in state["attempts"]:
                if attempt_id in row.get("approved_version_ids", []):
                    row["needs_review"] = True
            for handoff in state.get("handoffs", []):
                if handoff.get("target_problem") == problem and handoff.get("target_route") == route and handoff.get("receiver_attempt_id") == attempt_id:
                    previous = handoff.get("stage")
                    handoff.update(stage="needs_review", approved=False, revocation_reason=reason,
                                   history=[*handoff.get("history", []),
                                            {"at": self.clock().isoformat(), "from": previous, "to": "needs_review"}])
            state["events"].append({"action": "version_revoked", "at": self.clock().isoformat(),
                                    "problem": problem, "route": route, "attempt_id": attempt_id,
                                    "reason": reason})
        self.change(apply)
        return self.status()

    def _requires_hermes_sample(self, state):
        """Live GPT dispatch and monitor-bound batches require a fresh query receipt."""
        return (self.mode == "live" or
                self.config.get("local", {}).get("quota_probe_kind") == "hermes_monitor" or
                (isinstance(state.get("quota"), dict) and
                 state["quota"].get("source") == "hermes_monitor"))

    def quota(self, state, quota, now):
        if quota is None or quota == {}:
            if self._requires_hermes_sample(state):
                state["next_quota_check"] = (now + timedelta(seconds=30)).isoformat()
                return "quota_unavailable"
            # Legacy synthetic/offline GPT samples remain supported outside live mode.
            return state.get("gpt_gate")
        state["quota"] = quota
        next_check = now + timedelta(seconds=30)
        if not state.get("next_quota_check") or instant(state["next_quota_check"]) <= now:
            state["next_quota_check"] = next_check.isoformat()
        if self._requires_hermes_sample(state):
            diagnostic, checked = validate_hermes_monitor_sample(quota, self.id, now)
            if not checked:
                state["next_quota_check"] = (now + timedelta(seconds=60)).isoformat()
                return diagnostic["status"]
            bindings = self.config.get("local", {}).get("artifact_sha256", {})
            expected_hash = bindings.get("codex_exe") if isinstance(bindings, dict) else None
            if expected_hash and checked["codex_exe_sha256"] != expected_hash:
                state["next_quota_check"] = (now + timedelta(seconds=60)).isoformat()
                return "artifact_binding_mismatch"
            if self.mode == "live" and not expected_hash:
                state["next_quota_check"] = (now + timedelta(seconds=60)).isoformat()
                return "artifact_binding_missing"
            quota = checked
            state["quota"] = quota
            if quota["query_id"] in state.setdefault("quota_consumed_query_ids", []):
                return "quota_receipt_reused"
            if diagnostic["status"] == "quota_insufficient":
                if diagnostic.get("reason") in {"weekly_exhausted", "ordinary_usage_forbidden"}:
                    return "weekly_quota_unavailable"
        try:
            observed, weekly, primary_reset = map(instant, (quota["observed"], quota["weekly_reset"],
                                                            quota["primary_reset"]))
            if timedelta() <= now - observed <= timedelta(seconds=60) and weekly <= now + timedelta(days=8):
                prior = state["weekly_ceiling"]
                if prior is None or weekly < instant(prior):
                    state["weekly_ceiling"] = weekly.isoformat()
                state["deadline"] = min(weekly, instant(state["deadline"])).isoformat()
            if not timedelta() <= now - observed <= timedelta(seconds=60):
                state["next_quota_check"] = (now + timedelta(seconds=60)).isoformat()
                return "quota_stale"
            if weekly <= now or weekly > now + timedelta(days=8):
                state["next_quota_check"] = (now + timedelta(seconds=60)).isoformat()
                return "weekly_reset_invalid_or_elapsed"
            if state["weekly_ceiling"] != weekly.isoformat():
                return "weekly_window_changed"
            if type(quota["weekly_remaining"]) is not int or not 0 < quota["weekly_remaining"] <= 100:
                return "weekly_quota_unavailable"
            if type(quota["remaining"]) is not int or not 0 <= quota["remaining"] <= 100:
                return "quota_invalid"
            if quota["remaining"] <= 20:
                if not now < primary_reset <= now + timedelta(hours=5, minutes=1):
                    return "primary_reset_invalid"
                state["next_quota_check"] = min(primary_reset, instant(state["deadline"])).isoformat()
                return "quota_at_or_below_20"
            return None
        except (ValueError, KeyError, TypeError):
            state["next_quota_check"] = (now + timedelta(seconds=60)).isoformat()
            return "quota_unavailable"

    @staticmethod
    def circuit(attempts, reset_at=None):
        results = [a for a in attempts if a["route"] == "step5" and a["stage"] == "done"]
        if reset_at:
            reset = instant(reset_at)
            results = [a for a in results if instant(a["finished"]) > reset]
        empties = 0
        for item in sorted(results, key=lambda a: (a["finished"], a["attempt_id"])):
            empties = empties + 1 if item["outcome"] == "empty_sse" else 0
        return empties, any(a["outcome"] == "candidate" for a in results)

    def _input_hash(self, case):
        return canonical_hash({"problem_sha256": case["problem_sha256"],
                               "reference_sha256": case.get("reference_sha256"),
                               "goal": case["gpt_first_goal"]})

    @staticmethod
    def _operational_binding(config):
        value = copy.deepcopy(config)
        for key in ("hard_dispatch_stop", "gpt_no_new_tasks", "max_workers",
                    "batch_authorization", "tasks"):
            value.pop(key, None)
        local = value.get("local")
        if isinstance(local, dict):
            for key in ("commit", "release_receipt", "rerun_ready", "codex_cutoff_attested",
                        "step5_wrapper_attested"):
                local.pop(key, None)
        else:
            value.pop("local", None)
        for key in ("max_tasks", "first_review_limit", "rereview_limit"):
            value.get("gpt", {}).pop(key, None)
        return canonical_hash(value)

    @staticmethod
    def _task_input_binding(case):
        return canonical_hash({key: case.get(key) for key in (
            "id", "step5_max", "gpt_first_goal", "truncation_reduced_goal",
            "problem_sha256", "reference_sha256",
        )})

    @staticmethod
    def _latest_candidate(rows):
        return next((row for row in reversed(rows)
                     if row.get("stage") == "done" and row.get("outcome") == "candidate"), None)

    def _night_candidate(self, row):
        if not row or row.get("stage") != "done" or row.get("outcome") != "candidate":
            return None
        try:
            recovery = row.get("format_recovery")
            if recovery:
                if recovery.get("reviewable") is not True:
                    return None
                record = read(self.path / row["attempt_id"] / recovery["record_path"])
                candidate = read(self.path / row["attempt_id"] / recovery["candidate_path"])
                if (record.get("attempt_id") != row["attempt_id"]
                        or record.get("candidate_sha256") != recovery.get("candidate_sha256")
                        or record.get("candidate_sha256") != canonical_hash(candidate)
                        or any(record.get(key) != recovery.get(key) for key in (
                            "receipt_sha256", "diagnostic_sha256", "request_sha256", "wire_sha256",
                            "original_content_sha256", "dispatch_sha256"))):
                    return None
                run = self.path / row["attempt_id"]
                for key, relative in (("diagnostic_sha256", f"step5/{row['attempt_id']}.diagnostic.json"),
                                      ("receipt_sha256", "receipt.json"), ("request_sha256", "request.json"),
                                      ("wire_sha256", f"step5/{row['attempt_id']}.json"),
                                      ("original_content_sha256", "recovery/original-content.txt"),
                                      ("dispatch_sha256", "dispatch.json")):
                    expected = record.get(key)
                    if expected is None:
                        return None
                    artifact = run / relative
                    if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != expected:
                        return None
                return normalize_candidate(candidate)
            return normalize_candidate(read(self.path / row["attempt_id"] / "receipt.json")["candidate"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def recover_format_failures(self):
        """Recover existing complete bodies from diagnostics without transport calls."""
        allowed = {
            "V2_02": {"json_strict_false"},
            "V4_02": {"quote_known_keys"},
            "V4_01": {"strict_json"},
        }
        notes = {
            "V4_02": ["数学疑点：驻解之和的能量有界不能直接推出各分量能量有界；恢复稿仍须独立核查。"],
            "V4_01": ["数学疑点：末步须核查如何利用截断环带上的局部 L^q 小量；原稿缺少 new_inference。"],
        }
        recovered = []
        with self.lock:
            state = read(self.state_path) if self.state_path.is_file() else copy.deepcopy(self.initial)
            self._ensure_state(state)
            if state["config_sha256"] != self.config_hash or state["mode"] != self.mode:
                raise ValueError("config or mode differs from persisted batch")
            for row in state["attempts"]:
                if (row.get("route") != "step5" or row.get("stage") != "done"
                        or row.get("outcome") not in {"invalid_json", "schema_error"}
                        or row.get("problem") not in allowed or row.get("format_recovery")):
                    continue
                attempt_id = require_id(row["attempt_id"], "attempt id")
                run = self.path / attempt_id
                diagnostic_path = run / "step5" / f"{attempt_id}.diagnostic.json"
                receipt_path = run / "receipt.json"
                if not diagnostic_path.is_file() or not receipt_path.is_file():
                    continue
                diagnostic = read(diagnostic_path)
                receipt = read(receipt_path)
                receipt_hash = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
                if row.get("receipt_sha256") != receipt_hash:
                    raise ValueError(f"format recovery receipt byte hash mismatch: {attempt_id}")
                identity_fields = ("attempt_id", "batch_id", "config_sha256", "dispatch_id", "prompt_sha256",
                                   "request_summary_sha256", "permit_id", "task_id", "route")
                if any(receipt.get(key) != row.get(key) for key in identity_fields):
                    raise ValueError(f"format recovery receipt identity mismatch: {attempt_id}")
                if receipt.get("outcome") != row.get("outcome"):
                    raise ValueError(f"format recovery receipt outcome mismatch: {attempt_id}")
                request_path = run / "request.json"
                dispatch_path = run / "dispatch.json"
                wire_path = run / "step5" / f"{attempt_id}.json"
                if (not request_path.is_file() or not wire_path.is_file() or not dispatch_path.is_file()
                        or canonical_hash(read(request_path)) != row.get("prompt_sha256")):
                    raise ValueError(f"format recovery request, wire, or dispatch provenance missing: {attempt_id}")
                request = read(request_path)
                wire = read(wire_path)
                if wire.get("response") != diagnostic.get("response"):
                    raise ValueError(f"format recovery diagnostic does not match the wire response: {attempt_id}")
                wire_request = wire.get("request", {})
                wire_messages = wire_request.get("messages")
                if (not isinstance(wire_messages, list) or len(wire_messages) < len(request.get("messages", []))
                        or wire_messages[-len(request["messages"]):] != request.get("messages")
                        or wire_request.get("max_tokens") != request.get("max_tokens")):
                    raise ValueError(f"format recovery wire request identity mismatch: {attempt_id}")
                dispatch = read(dispatch_path)
                if any(dispatch.get(key) != row.get(key) for key in (
                        "attempt_id", "batch_id", "config_sha256", "dispatch_id", "prompt_sha256",
                        "request_summary_sha256", "permit_id", "task_id", "route")):
                    raise ValueError(f"format recovery dispatch identity mismatch: {attempt_id}")
                if self._dispatch_identity(wire.get("dispatch")) != self._dispatch_identity(dispatch):
                    raise ValueError(f"format recovery wire dispatch identity mismatch: {attempt_id}")
                response = diagnostic.get("response") if isinstance(diagnostic, dict) else None
                if (not isinstance(response, dict) or response.get("done_received") is not True
                        or response.get("stream_complete") is not True
                        or response.get("terminal_state") != "confirmed"
                        or not isinstance(response.get("content"), str)):
                    raise ValueError(f"format recovery lacks a complete diagnostic body: {attempt_id}")
                content = response["content"]
                candidate, metadata = recover_candidate_payload(content, allowed_methods=allowed[row["problem"]])
                if metadata["method"] not in allowed.get(row["problem"], set()):
                    raise ValueError(f"format recovery transformation is not authorized: {attempt_id}")
                reviewable = not metadata["missing_fields"]
                recovery_dir = run / "recovery"
                original_path = recovery_dir / "original-content.txt"
                candidate_path = recovery_dir / "recovered-candidate.json"
                record_path = recovery_dir / "recovery-record.json"
                diff_path = recovery_dir / "recovery.diff"
                original_path.parent.mkdir(parents=True, exist_ok=True)
                original_path.write_bytes(content.encode("utf-8"))
                atomic_write_json(candidate_path, candidate)
                diff = "".join(difflib.unified_diff(content.splitlines(keepends=True),
                                                    json.dumps(candidate, ensure_ascii=False, indent=2).splitlines(keepends=True),
                                                    fromfile="original-content.txt", tofile="recovered-candidate.json"))
                diff_path.write_bytes(diff.encode("utf-8"))
                diagnostic_hash = hashlib.sha256(diagnostic_path.read_bytes()).hexdigest()
                record = {"format": "rethlas-offline-format-recovery-v1", "attempt_id": attempt_id,
                          "batch_id": row.get("batch_id"), "problem": row["problem"],
                          "source_diagnostic": f"step5/{attempt_id}.diagnostic.json",
                          "diagnostic_sha256": diagnostic_hash, "receipt_sha256": receipt_hash,
                          "request_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
                          "wire_sha256": hashlib.sha256(wire_path.read_bytes()).hexdigest(),
                          "dispatch_sha256": hashlib.sha256(dispatch_path.read_bytes()).hexdigest(),
                          "method": metadata["method"], "missing_fields": metadata["missing_fields"],
                          "original_content_sha256": metadata["original_content_sha256"],
                          "reviewable": reviewable, "candidate_sha256": canonical_hash(candidate),
                          "math_notes": notes.get(row["problem"], []), "model_calls": 0}
                atomic_write_json(record_path, record)
                row["original_outcome"] = row["outcome"]
                row["format_recovery"] = {"record_path": "recovery/recovery-record.json",
                                          "candidate_path": "recovery/recovered-candidate.json",
                                          "diagnostic_sha256": diagnostic_hash, "receipt_sha256": receipt_hash,
                                          "request_sha256": record["request_sha256"], "wire_sha256": record["wire_sha256"],
                                          "dispatch_sha256": record["dispatch_sha256"],
                                          "original_content_sha256": record["original_content_sha256"],
                                          "method": metadata["method"], "missing_fields": metadata["missing_fields"],
                                          "reviewable": reviewable, "candidate_sha256": canonical_hash(candidate)}
                if reviewable:
                    row["outcome"] = "candidate"
                    row["inference_sha256"] = canonical_hash(" ".join(candidate["new_inference"].split()))
                state.setdefault("events", []).append({"action": "offline_format_recovered",
                                                       "at": self.clock().isoformat(), "attempt_id": attempt_id,
                                                       "reviewable": reviewable, "method": metadata["method"],
                                                       "model_calls": 0})
                recovered.append({"attempt_id": attempt_id, "reviewable": reviewable, **metadata})
            atomic_write_json(self.state_path, state)
        return recovered

    def _night_dependency_impact(self, state):
        impact = {}
        for row in state["attempts"]:
            if row.get("route") != "step5":
                continue
            candidate = self._night_candidate(row)
            if not candidate:
                continue
            for dependency in candidate.get("dependencies", []):
                if dependency in self.cases:
                    impact[dependency] = impact.get(dependency, 0) + 1
        return impact

    def _night_release_exempt(self, row, *, allow_receipt=False):
        if row.get("batch_id") != self.id:
            return False
        if row.get("batch_id") == "joint-20261219" and row.get("attempt_id") == "V6_02-step5-2":
            return False
        return (row.get("stage") == "unknown" and row.get("local_capacity_state") == "released"
                and (allow_receipt or not (self.path / row["attempt_id"] / "receipt.json").is_file()))

    def _night_released_unknown(self, state, key):
        rows = [row for row in state["attempts"] if row.get("route") == "step5" and row.get("problem") == key]
        unknown = next((row for row in rows if self._night_release_exempt(row)), None)
        if unknown is None or any(row is not unknown for row in rows[rows.index(unknown) + 1:]):
            return None
        return unknown

    def _night_recovery_block_reason(self, state, row):
        source_id = row.get("recovery_of")
        if not source_id:
            return None
        rows = [item for item in state["attempts"]
                if item.get("route") == "step5" and item.get("problem") == row.get("problem")]
        source = next((item for item in rows if item["attempt_id"] == source_id), None)
        if (source is None or not self._night_release_exempt(source, allow_receipt=True)
                or source.get("stage") != "unknown"
                or source.get("local_capacity_state") != "released"
                or (source.get("capacity_release") or {}).get("allow_followup") is not True):
            return "recovery_source_changed"
        if (self.path / source_id / "receipt.json").is_file():
            return "late_receipt"
        later = rows[rows.index(source) + 1:]
        if any(item["attempt_id"] != row["attempt_id"] for item in later):
            return "recovery_source_changed"
        return None

    def _cancel_night_recovery_reservation(self, state, row, reason):
        match = next((item for item in state["attempts"] if item["attempt_id"] == row["attempt_id"]), None)
        if match is None:
            return
        if "sent" in match or match.get("stage") not in {"reserved", "sending"}:
            raise ValueError("cannot cancel a charged or terminal recovery attempt")
        snapshot = copy.deepcopy(match)
        run = self.path / match["attempt_id"]
        if run.exists():
            cancelled_root = self.path / "cancelled"
            cancelled_root.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
            target = cancelled_root / f"{match['attempt_id']}-{digest}"
            if target.exists():
                target = cancelled_root / f"{match['attempt_id']}-{digest}-{int(time.time())}"
            run.rename(target)
            snapshot["cancelled_artifact_path"] = str(target.relative_to(self.path))
        snapshot.update(cancelled_at=self.clock().isoformat(), reason=reason)
        state.setdefault("cancelled_reservations", []).append(snapshot)
        state["attempts"].remove(match)
        state.setdefault("events", []).append({"action": "night_recovery_reservation_cancelled",
                                               "at": self.clock().isoformat(),
                                               "attempt_id": match["attempt_id"], "reason": reason,
                                               "model_calls": 0})
        state["state"] = "reconciliation_required" if reason == "late_receipt" else "dispatch_stopped"

    def _night_review_record(self, state, candidate_id):
        value = state.get("reviews", {}).get(candidate_id)
        return value if isinstance(value, dict) else None

    def _night_review_rows(self, state, *, problem=None, task_type=None):
        return [row for row in state["attempts"]
                if row.get("route") == "gpt" and row.get("task_type") in NIGHT_REVIEW_TASK_TYPES
                and (problem is None or row.get("problem") == problem)
                and (task_type is None or row.get("task_type") == task_type)]

    def _night_reviewable_candidate(self, state, row):
        candidate = self._night_candidate(row)
        if candidate is None or candidate.get("kind") not in {"complete_candidate", "local_lemma"}:
            return False
        if candidate.get("unresolved_gaps") or not candidate.get("proof_or_counterexample", "").strip():
            return False
        digest = row.get("inference_sha256")
        if digest and any(prior.get("inference_sha256") == digest for prior in state["attempts"]
                          if prior.get("route") == "step5" and prior.get("problem") == row["problem"]
                          and prior.get("outcome") == "candidate"
                          and prior.get("attempt_id") != row["attempt_id"]
                          and state["attempts"].index(prior) < state["attempts"].index(row)):
            return False
        return True

    def _night_repair_review(self, state, candidate_row):
        prior_id = candidate_row.get("repair_of") if candidate_row else None
        review = self._night_review_record(state, prior_id)
        if not review or review.get("decision") != "return" or review.get("problem") != candidate_row.get("problem"):
            return None
        if candidate_row.get("parent") != prior_id:
            return None
        prior = next((row for row in state["attempts"] if row.get("attempt_id") == prior_id), None)
        current = self._night_candidate(candidate_row)
        previous = self._night_candidate(prior)
        if current is None or previous is None or canonical_hash(current) == canonical_hash(previous):
            return None
        if current.get("kind") not in {"complete_candidate", "local_lemma"}:
            return None
        if current.get("unresolved_gaps") or not current.get("proof_or_counterexample", "").strip():
            return None
        return review

    def _direction_key(self, case, route, gaps, approved=()):
        return canonical_hash({"input": self._input_hash(case), "route": route,
                               "gaps": sorted(set(gaps)), "approved": approved})

    def _math_stagnation(self, case, route, rows, current_direction=None):
        valid = [row for row in rows if row.get("stage") == "done" and row.get("outcome") == "candidate"]
        if len(valid) < 2:
            return None
        latest = valid[-2:]
        def assessed_no_new(row):
            assessment = row.get("progress_assessment")
            return assessment == "no_new" or (assessment is None and row.get("progress") is False)
        if any(not assessed_no_new(row) for row in latest):
            return None
        keys = [row.get("direction_key") for row in latest]
        if keys[0] is None or keys[0] != keys[1]:
            return None
        if current_direction is not None and keys[0] != current_direction:
            return None
        return keys[0]

    def _shared_step5_active(self, state):
        report = self.review_joint_capacity()
        if "shared_capacity_unreadable" in report["blockers"]:
            return report["shared_step5_active"], "shared_capacity_unreadable"
        return report["shared_step5_active"], None

    def _pilot_progress(self, state):
        """Derive the pilot phase from immutable attempts, never from wall time."""
        attempts = state["attempts"]
        if self.pilot_plan == "B":
            gpt_rows = [row for row in attempts if row.get("route") == "gpt"]
            step5_rows = [row for row in attempts if row.get("route") == "step5"]
            b_received = any(row.get("stage") == "done" and row.get("outcome") == "candidate"
                             for row in gpt_rows)
            b_complete = len(gpt_rows) == 1 and gpt_rows[0].get("stage") not in ACTIVE_STAGES
            stage = ("b_invalid" if step5_rows or len(gpt_rows) > 1
                     else "b_complete" if b_complete else "b_running")
            return {"stage": stage, "a_passed": False, "second_received_previous": False,
                    "step5_valid_candidates": 0,
                    "gpt_valid_candidates": sum(row.get("stage") == "done" and row.get("outcome") == "candidate"
                                                for row in gpt_rows),
                    "cross_check_attempt": None, "cross_model_check_recorded": False,
                    "cross_model_approved": False, "b_received": b_received, "b_complete": b_complete}
        step5_candidates = [row for row in attempts if row.get("route") == "step5"
                            and row.get("stage") == "done" and row.get("outcome") == "candidate"]
        gpt_candidates = [row for row in attempts if row.get("route") == "gpt"
                          and row.get("stage") == "done" and row.get("outcome") == "candidate"]
        a_passed = False
        second_received_previous = False
        if len(step5_candidates) >= 2:
            first, second = step5_candidates[:2]
            second_received_previous = (second.get("input_versions", {}).get("own") == first["attempt_id"])
            a_passed = second_received_previous and bool(second.get("inference_sha256"))
        cross_check = next((row for row in reversed(step5_candidates)
                            if row.get("input_versions", {}).get("other")), None)
        handoffs = [item for item in state.get("handoffs", [])
                    if item.get("source_id") == (gpt_candidates[0]["attempt_id"] if gpt_candidates else None)
                    and item.get("target_route") == "step5"]
        cross_recorded = any(item.get("stage") == "returned"
                             and item.get("decision") in {"adopt", "reject"}
                             and isinstance(item.get("decision_location"), str)
                             and bool(item["decision_location"].strip()) for item in handoffs)
        if cross_check:
            stage = "complete"
        elif a_passed and self.pilot_plan == "A":
            stage = "a_complete"
        elif gpt_candidates:
            stage = "c_ready"
        elif a_passed:
            stage = "b_ready"
        else:
            stage = "a_running"
        return {"stage": stage, "a_passed": a_passed,
                "second_received_previous": second_received_previous,
                "step5_valid_candidates": len(step5_candidates),
                "gpt_valid_candidates": len(gpt_candidates),
                "cross_check_attempt": cross_check["attempt_id"] if cross_check else None,
                "cross_model_check_recorded": cross_recorded,
                "cross_model_approved": any(item.get("approved") is True for item in handoffs)}

    def _pilot_routes(self, state):
        if self.p0_three:
            return ("step5",)
        if self.pilot_plan is None:
            return ROUTES
        if self.pilot_plan == "B":
            progress = self._pilot_progress(state)
            return () if progress["stage"] in {"b_complete", "b_invalid"} else ("gpt",)
        progress = self._pilot_progress(state)
        if progress["stage"] in {"complete", "a_complete"}:
            return ()
        if progress["stage"] == "a_running":
            return ("step5",)
        if progress["stage"] == "b_ready":
            return ("gpt",)
        return ("step5",)

    def dispatch_decision(self, state, *, route=None, problem=None, attempt_id=None, now=None,
                          allow_insufficient_reservation=False, final_gate_attempt_id=None):
        """Pure dispatch planner shared by status, reserve, recovery, and replay.

        The returned jobs are descriptions only. This method performs no writes,
        transport calls, quota probes, prompt materialization, or clock changes.
        """
        now = now or self.clock()
        deadline = instant(state["deadline"])
        attempts = state["attempts"]
        beneficiary_counts = {canonical_hash([item["gap_id"], item["gap_version"], item["premise_version"]]): item["problem_count"]
                              for item in gap_beneficiary_summary(attempts)}
        night_dependency_impact = self._night_dependency_impact(state) if self.night_review else {}
        current = next((row for row in attempts if row["attempt_id"] == attempt_id), None) if attempt_id else None
        if attempt_id and current is None:
            raise ValueError("attempt is not persisted")
        empties, valid = self.circuit(attempts, state.get("step5_circuit_reset_at"))
        step5_limit = 2 if valid and empties < 2 else 1
        capacity_report = self.review_joint_capacity(
            now=now, current_state=state, final_gate_attempt_id=final_gate_attempt_id
        )
        step5_limit = max(step5_limit, capacity_report["max_inflight"])
        if self.night_review:
            step5_limit = 1
        circuit = {"consecutive_empty": empties, "max_inflight": step5_limit, "paused": empties >= 3}
        shared_active = capacity_report["shared_step5_active"]
        shared_error = "shared_capacity_unreadable" if "shared_capacity_unreadable" in capacity_report["blockers"] else None
        own_reserved = [row for row in attempts if row.get("route") == "step5" and row.get("stage") == "reserved"]
        own_committed_step5 = any(row.get("route") == "step5" and row.get("stage") in {"reserved", "sending"}
                                  for row in attempts)
        current_holds = 1 if current is not None and current.get("stage") in {"sending", "unknown"} else 0
        joint_blockers = [item for item in capacity_report["blockers"] if item != "step5_circuit"]
        if own_committed_step5:
            joint_blockers = [item for item in joint_blockers if item != "no_available_step5_capacity"]
        explanations = []
        jobs = []
        next_checks = [instant(state["next_quota_check"])] if state.get("next_quota_check") else []
        next_checks.extend(instant(row["retry_not_before"]) for row in attempts if row.get("retry_not_before"))
        if state.get("reconciliation_next_check"):
            next_checks.append(instant(state["reconciliation_next_check"]))
        allowed = set()
        night_missing_first = [
            key for key in self.cases
            if key not in state.get("blocked_problems", {})
            and not any(row.get("route") == "step5" and row.get("problem") == key for row in attempts)
        ] if self.night_review else []

        candidate_routes = self._pilot_routes(state)
        if route is not None:
            candidate_routes = tuple(item for item in candidate_routes if item == route)
        for candidate_route in candidate_routes:
            if route is not None and candidate_route != route:
                continue
            route_items = [row for row in attempts if row["route"] == candidate_route]
            active = [row for row in route_items if row.get("stage") in ACTIVE_STAGES]
            held = 1 if current is not None and current["route"] == candidate_route and current.get("stage") in ACTIVE_STAGES else 0
            route_blockers = []
            if self.pilot_plan is not None:
                progress = self._pilot_progress(state)
                if (candidate_route == "step5" and progress["stage"] == "a_running"
                        and len(route_items) >= 4):
                    route_blockers.append("pilot_stage_a_limit")
                if (candidate_route == "gpt" and progress["stage"] in {"b_ready", "b_running"}
                        and (deadline - now).total_seconds() <= timedelta(minutes=30).total_seconds()):
                    route_blockers.append("pilot_gpt_window")
            if state.get("control") != "run":
                route_blockers.append(state.get("control"))
            if now >= deadline:
                route_blockers.append("hard_deadline")
            if state.get("transport_blocked"):
                route_blockers.append(state["transport_blocked"])
            if self.joint_mode:
                route_joint_blockers = list(joint_blockers)
                if (candidate_route == "step5" and current is not None
                        and current.get("stage") in {"reserved", "sending"}):
                    route_joint_blockers = [item for item in route_joint_blockers
                                            if item != "no_available_step5_capacity"]
                route_blockers.extend(route_joint_blockers)
            if candidate_route == "step5":
                if empties >= 3:
                    route_blockers.append("step5_circuit")
                if shared_error:
                    route_blockers.append(shared_error)
                capacity = shared_active - len(own_reserved) - current_holds
                maximum = step5_limit
                required = self.transport_budget["total_timeout_seconds"] + self.transport_budget["cleanup_timeout_seconds"]
                if not allow_insufficient_reservation and (deadline - now).total_seconds() < required:
                    route_blockers.append("insufficient_time")
            else:
                capacity = len(active) - sum(row.get("stage") == "reserved" for row in active) - current_holds
                maximum = self.gpt_max_inflight
                if state.get("gpt_gate"):
                    route_blockers.append(state["gpt_gate"])
                if now >= min(instant(state["gpt_stop"]), deadline - timedelta(minutes=30)):
                    route_blockers.append("gpt_stop_line")
            if capacity >= maximum:
                route_blockers.append("capacity_full")
                allowed.add("reconcile" if candidate_route == "step5" and shared_active else "wait")
            own_reserved_count = sum(row.get("stage") == "reserved" for row in route_items)
            if len(route_items) - own_reserved_count - current_holds >= (self.gpt_limit if candidate_route == "gpt" else self.step5_limit):
                route_blockers.append("route_budget_exhausted")
            if candidate_route == "gpt" and state.get("gpt_gate"):
                allowed.add("wait_quota")
                if state.get("next_quota_check"):
                    next_checks.append(instant(state["next_quota_check"]))

            reserved = [row for row in active if row.get("stage") == "reserved"]
            route_job_added = False
            if reserved and not route_blockers and (current is None or current.get("stage") == "reserved"):
                route_job_added = True
                row = reserved[0]
                if attempt_id is not None and row["attempt_id"] != attempt_id:
                    route_blockers.append("different_reservation")
                elif problem is not None and row["problem"] != problem:
                    route_blockers.append("different_reservation")
                else:
                    jobs.append({"route": candidate_route, "problem": row["problem"], "reserved": row,
                                 "priority": -1, "reason": "resume_existing_reservation", "alternatives": []})
            if (current is not None and current["route"] == candidate_route
                    and current.get("stage") == "sending" and not route_blockers):
                route_job_added = True
                jobs.append({"route": candidate_route, "problem": current["problem"], "reserved": current,
                             "priority": -1, "reason": "final_send_gate", "alternatives": []})

            keys = (list(self.cases) if self.night_review or self.p0_three else
                    [key for key in PROBLEMS if key in self.cases] + sorted(set(self.cases) - set(PROBLEMS)))
            last = state.get("last_selected", {}).get(candidate_route)
            if not self.p0_three and last in keys:
                keys = keys[keys.index(last) + 1:] + keys[:keys.index(last) + 1]
            selections = state.get("selection_counts", {}).get(candidate_route, {})
            created = instant(state.get("created_at", now.isoformat()))
            for key in keys:
                if problem is not None and key != problem:
                    continue
                here = [row for row in route_items if row["problem"] == key]
                blockers = list(route_blockers)
                if key in state.get("blocked_problems", {}):
                    blockers.append("input_blocked")
                released_unknown = self._night_released_unknown(state, key) if candidate_route == "step5" else None
                recovery_unknown = (released_unknown if released_unknown is not None
                                    and (released_unknown.get("capacity_release") or {}).get("allow_followup") is True else None)
                if any(row.get("stage") in UNKNOWN_STAGES and row["attempt_id"] != attempt_id
                       and not self._night_release_exempt(row)
                       for row in here):
                    blockers.append("reconciliation_required")
                    allowed.add("reconcile")
                    if state.get("reconciliation_next_check"):
                        next_checks.append(instant(state["reconciliation_next_check"]))
                if len(here) >= (1 + self.gpt_max_followups if candidate_route == "gpt" else self.step5_limits[key]):
                    blockers.append("problem_budget_exhausted")
                if here and len(route_items) < self.first_pass_total:
                    blockers.append("first_pass_incomplete")
                latest = here[-1] if here else None
                if latest and latest.get("retry_not_before") and now < instant(latest["retry_not_before"]):
                    blockers.append("technical_backoff")
                if self.p0_three:
                    p0_job = None
                    if candidate_route != "step5":
                        blockers.append("gpt_disabled")
                    else:
                        first_missing = any(not any(row.get("route") == "step5" and row.get("problem") == other
                                                    for row in attempts) for other in self.cases)
                        if here and first_missing:
                            blockers.append("first_pass_incomplete")
                        if len(here) >= 2:
                            blockers.append("problem_budget_exhausted")
                        if any(row.get("stage") in UNKNOWN_STAGES for row in here):
                            blockers.append("reconciliation_required")
                            allowed.add("reconcile")
                        latest = here[-1] if here else None
                        if not here:
                            priority, reason = 0, "p0_independent_first"
                            p0_job = {"route": "step5", "problem": key, "here": here, "other": None,
                                      "priority": priority, "reason": reason,
                                      "direction_key": canonical_hash({"problem": key, "route": "step5"}),
                                      "retry_count": 0,
                                      "sort_key": (priority, 0, 0, 0, keys.index(key), key), "alternatives": []}
                        elif (len(here) == 1 and latest is not None and latest.get("stage") == "done"
                              and latest.get("finish_reason") == "length"
                              and self._latest_candidate(here) is None):
                            priority, reason = 1, "p0_length_retry"
                            p0_job = {"route": "step5", "problem": key, "here": here, "other": None,
                                      "priority": priority, "reason": reason,
                                      "direction_key": canonical_hash({"problem": key, "route": "step5",
                                                                       "retry_of": latest["attempt_id"]}),
                                      "retry_count": 1,
                                      "sort_key": (priority, 0, 0, 0, keys.index(key), key), "alternatives": []}
                        else:
                            blockers.append("p0_retry_not_allowed")
                    explanation = {"route": candidate_route, "problem": key, "blockers": sorted(set(blockers)),
                                   "next_action": ("dispatch" if not blockers else
                                                   "reconcile_unknown" if "reconciliation_required" in blockers else
                                                   "await_manual_or_new_evidence"),
                                   "recoverable": not bool(set(blockers) & {"hard_deadline", "route_budget_exhausted",
                                                                              "problem_budget_exhausted"})}
                    explanations.append(explanation)
                    if attempt_id is None and not blockers and p0_job is not None:
                        route_job_added = True
                        jobs.append(p0_job)
                    continue
                if self.night_review:
                    night_job = None
                    priority, reason = 1, "night_step5"
                    direction = canonical_hash({"problem": key, "route": candidate_route})
                    if candidate_route == "gpt":
                        if len(here) >= 2:
                            blockers.append("problem_budget_exhausted")
                        step5_here = [row for row in attempts if row["route"] == "step5" and row["problem"] == key]
                        latest_step5 = self._latest_candidate(step5_here)
                        prior_review = self._night_repair_review(state, latest_step5)
                        target = None
                        task_type = None
                        first_reviews = self._night_review_rows(state, task_type="night_first_review")
                        rereviews = self._night_review_rows(state, task_type="night_rereview")
                        if prior_review and latest_step5 is not None and self._night_review_record(state, latest_step5["attempt_id"]) is None:
                            target, task_type = latest_step5, "night_rereview"
                            if len(rereviews) >= self.gpt_rereview_limit:
                                blockers.append("rereview_budget_exhausted")
                            priority = -1
                            reason = "night_rereview"
                        elif not any(row.get("task_type") == "night_first_review" for row in here):
                            if len(first_reviews) >= self.gpt_first_review_limit:
                                blockers.append("first_review_budget_exhausted")
                            else:
                                candidates = [row for row in step5_here
                                              if row.get("stage") == "done" and row.get("outcome") == "candidate"
                                              and not row.get("repair_of")
                                              and self._night_review_record(state, row["attempt_id"]) is None
                                              and self._night_reviewable_candidate(state, row)]
                                if candidates:
                                    target, task_type = candidates[-1], "night_first_review"
                                    if (night_missing_first and key not in NIGHT_CORE_REVIEW_PROBLEMS
                                            and night_dependency_impact.get(key, 0) < 2):
                                        blockers.append("coverage_priority_hold")
                                        target = None
                                    else:
                                        priority = -1
                                        reason = "night_first_review"
                        if target is None:
                            latest_review = self._night_review_record(state, latest_step5["attempt_id"]) if latest_step5 else None
                            if latest_review:
                                blockers.append("already_reviewed")
                            elif latest_step5 and not prior_review:
                                blockers.append("no_reviewable_candidate")
                            else:
                                blockers.append("no_reviewable_candidate")
                        else:
                            candidate = self._night_candidate(target)
                            review_target = {"candidate_id": target["attempt_id"],
                                             "candidate_sha256": canonical_hash(candidate),
                                             "parent_candidate_id": target.get("parent"),
                                             "problem_sha256": self.cases[key]["problem_sha256"]}
                            night_job = {"route": "gpt", "problem": key, "here": here, "other": target,
                                         "priority": priority, "reason": reason,
                                         "direction_key": canonical_hash(review_target), "retry_count": 0,
                                         "task_type": task_type, "review_target": review_target,
                                         "prior_review": prior_review,
                                         "sort_key": (priority,
                                                      0 if candidate.get("kind") == "complete_candidate" else 1,
                                                      0 if key in NIGHT_CORE_REVIEW_PROBLEMS or night_dependency_impact.get(key, 0) >= 2 else 1,
                                                      0 if selections.get(key, 0) == 0 else 1,
                                                      -max(0.0, (now - instant(target.get("finished", target.get("reserved", now.isoformat())))).total_seconds()),
                                                      keys.index(key), key), "alternatives": []}
                    else:
                        if len(here) >= self.step5_limits[key]:
                            blockers.append("problem_budget_exhausted")
                        missing_first = night_missing_first
                        if here and missing_first:
                            blockers.append("first_pass_incomplete")
                        latest_candidate = self._latest_candidate(here)
                        retry_count = 0
                        if recovery_unknown is not None:
                            if missing_first:
                                blockers.append("first_pass_incomplete")
                            else:
                                priority, reason = -1, "unknown_capacity_recovery"
                                night_job = {"route": "step5", "problem": key, "here": here, "other": None,
                                             "priority": priority, "reason": reason, "direction_key": direction,
                                             "retry_count": 0, "recovery_of": recovery_unknown["attempt_id"],
                                             "sort_key": (priority, 0, 0, 0, keys.index(key), key), "alternatives": []}
                        elif latest and latest.get("outcome") in TECHNICAL_OUTCOMES:
                            task_id = latest.get("task_id", latest["attempt_id"])
                            retry_count = sum(row.get("task_id") == task_id for row in here)
                            if not requires_task_adjustment(latest):
                                blockers.append("technical_retry_not_allowed")
                            elif key == "V4_03" and any(row.get("task_type") == "night_step5_recovery" for row in here):
                                blockers.append("recovery_attempt_exhausted")
                            elif retry_count > self.max_technical_retries:
                                blockers.append("technical_recovery_exhausted")
                            else:
                                priority, reason = 1, "technical_retry"
                        elif latest_candidate:
                            candidate = self._night_candidate(latest_candidate)
                            gaps = candidate.get("unresolved_gaps", []) if candidate else []
                            direction = self._direction_key(self.cases[key], candidate_route, gaps)
                            review = self._night_review_record(state, latest_candidate["attempt_id"])
                            repair_review = self._night_repair_review(state, latest_candidate)
                            if repair_review and review is None:
                                blockers.append("awaiting_rereview")
                            elif review is not None:
                                if review.get("decision") == "return" and not latest_candidate.get("repair_of"):
                                    priority, reason = 0, "review_return"
                                    night_job = {"route": "step5", "problem": key, "here": here,
                                                 "other": None, "priority": priority, "reason": reason,
                                                 "direction_key": direction, "retry_count": 0,
                                                 "repair_review": review, "repair_of": latest_candidate["attempt_id"],
                                                 "sort_key": (priority, 0, 0, -max(0.0, (now - instant(latest_candidate.get("finished", now.isoformat()))).total_seconds()),
                                                              keys.index(key), key), "alternatives": []}
                                else:
                                    blockers.append("review_closed" if review.get("decision") != "return" else "rereview_returned")
                            elif latest_candidate.get("repair_of"):
                                blockers.append("repair_incomplete")
                            elif self._night_candidate(self._latest_candidate(
                                    [row for row in here if row["attempt_id"] != latest_candidate["attempt_id"]])) == candidate:
                                blockers.append("math_stagnation")
                            elif not gaps:
                                blockers.append("no_open_gap")
                            else:
                                priority, reason = 2, "open_gap"
                        else:
                            priority, reason = 1, "night_step5_first"
                        if recovery_unknown is None and not latest_candidate and not (latest and latest.get("outcome") in TECHNICAL_OUTCOMES):
                            night_job = {"route": "step5", "problem": key, "here": here, "other": None,
                                         "priority": priority, "reason": reason, "direction_key": direction,
                                         "retry_count": 0,
                                         "sort_key": (priority, 0 if selections.get(key, 0) == 0 else 1,
                                                      -max(0.0, (now - created).total_seconds()), keys.index(key), key),
                                         "alternatives": []}
                        elif latest_candidate and not blockers and reason == "open_gap":
                            night_job = {"route": "step5", "problem": key, "here": here, "other": None,
                                         "priority": priority, "reason": reason, "direction_key": direction,
                                         "retry_count": 0,
                                         "sort_key": (priority, 0 if selections.get(key, 0) == 0 else 1,
                                                      -max(0.0, (now - instant(latest_candidate.get("finished", now.isoformat()))).total_seconds()),
                                                      keys.index(key), key), "alternatives": []}
                        elif reason == "technical_retry" and latest is not None and not blockers:
                            night_job = {"route": "step5", "problem": key, "here": here, "other": None,
                                         "priority": priority, "reason": reason, "direction_key": direction,
                                         "retry_count": retry_count,
                                         "sort_key": (priority, 0 if selections.get(key, 0) == 0 else 1,
                                                      -max(0.0, (now - instant(latest.get("finished", now.isoformat()))).total_seconds()),
                                                      keys.index(key), key), "alternatives": []}
                    explanation = {"route": candidate_route, "problem": key, "blockers": sorted(set(blockers)),
                                   "next_action": ("dispatch" if not blockers else
                                                   "reconcile_unknown" if "reconciliation_required" in blockers else
                                                   "wait_quota" if state.get("gpt_gate") and candidate_route == "gpt" else
                                                   "await_manual_or_new_evidence"),
                                   "recoverable": not bool(set(blockers) & {"hard_deadline", "route_budget_exhausted",
                                                                              "problem_budget_exhausted"})}
                    explanations.append(explanation)
                    if attempt_id is None and not blockers and night_job is not None:
                        route_job_added = True
                        jobs.append(night_job)
                    continue
                retry_count = 0
                if latest and latest.get("outcome") in TECHNICAL_OUTCOMES:
                    task_id = latest.get("task_id", latest["attempt_id"])
                    retry_count = sum(row.get("task_id") == task_id for row in here)
                    if retry_count > self.max_technical_retries:
                        blockers.append("technical_recovery_exhausted")
                    if requires_task_adjustment(latest):
                        reduced = self.cases[key].get("truncation_reduced_goal")
                        if not isinstance(reduced, str) or not reduced.strip():
                            blockers.append("technical_change_unavailable")
                        elif (isinstance(latest.get("recovery_change"), dict)
                              and latest["recovery_change"].get("kind") == "narrowed_subgoal"):
                            blockers.append("technical_change_unavailable")
                latest_candidate = self._latest_candidate(here)
                gaps = latest_candidate.get("pending", {}).get("unresolved_gaps", []) if latest_candidate else []
                approved = state.get("approved_versions", {}).get(key, {}).get(candidate_route, ())
                direction = self._direction_key(self.cases[key], candidate_route, gaps, approved)
                stagnant = self._math_stagnation(self.cases[key], candidate_route, here, direction)
                if stagnant:
                    blockers.append("math_stagnation")
                peer = [row for row in attempts if row["problem"] == key and row["route"] != candidate_route
                        and row.get("stage") == "done"]
                other = self._latest_candidate(peer)
                if self.pilot_plan is not None and candidate_route == "gpt" and not here:
                    # Pilot B is deliberately blind to Step5 proofs and labels.
                    other = None
                handoff_pending = bool(other) and not any(
                    handoff_matches(item, other, candidate_route, key)
                    for item in state.get("handoffs", [])
                )
                if latest_candidate and not gaps and not handoff_pending and len(here) >= 2:
                    blockers.append("no_open_gap")
                if not here:
                    priority, reason = 0, "independent_first_pass"
                else:
                    identity = gap_identity(latest_candidate.get("pending", {})) if latest_candidate else None
                    shared_gap = bool(identity) and beneficiary_counts.get(canonical_hash(list(identity)), 0) > 1
                    if handoff_pending:
                        priority, reason = 0, "cross_route_gap"
                        allowed.add("dispatch_cross_route")
                    elif not latest_candidate:
                        priority, reason = 1, "no_valid_output_yet"
                    elif shared_gap:
                        priority, reason = 0, "shared_gap"
                    elif not gaps and len(here) < 2:
                        priority, reason = 1, "local_review"
                    else:
                        priority, reason = 1, "open_gap"
                explanation = {"route": candidate_route, "problem": key, "blockers": sorted(set(blockers)),
                               "next_action": ("dispatch" if not blockers else
                                               "reconcile_unknown" if "reconciliation_required" in blockers else
                                               "wait_quota" if state.get("gpt_gate") and candidate_route == "gpt" else
                                               "await_manual_or_new_evidence"),
                               "recoverable": not bool(set(blockers) & {"hard_deadline", "route_budget_exhausted",
                                                                          "problem_budget_exhausted"})}
                explanations.append(explanation)
                if attempt_id is not None:
                    continue
                if not blockers:
                    waiting = (now - created).total_seconds()
                    if latest:
                        waiting = (now - instant(latest.get("finished", latest.get("reserved", now.isoformat())))).total_seconds()
                    route_job_added = True
                    jobs.append({"route": candidate_route, "problem": key, "here": here, "other": other if here else None,
                                 "priority": priority, "reason": reason, "direction_key": direction,
                                 "retry_count": retry_count,
                                 "sort_key": (priority, 0 if selections.get(key, 0) == 0 else 1,
                                              -max(0.0, waiting), keys.index(key), key),
                                 "alternatives": []})
            if not route_job_added and not route_blockers:
                explanations.append({"route": candidate_route, "problem": None,
                                     "blockers": ["no_dispatchable_problem"], "next_action": "inspect_problem_blockers",
                                     "recoverable": True})

        jobs.sort(key=lambda item: item.get("sort_key", (-1, -1, item["route"], "")))
        for index, job in enumerate(jobs):
            job["alternatives"] = [{"route": item["route"], "problem": item["problem"], "reason": item["reason"]}
                                   for item in jobs[index + 1:index + 4]]
        next_check = min(next_checks).isoformat() if next_checks else None
        if now >= deadline:
            next_check = deadline.isoformat()
        return {"eligible": bool(jobs), "jobs": jobs, "blockers": explanations,
                "next_check": next_check, "allowed_recovery_actions": sorted(allowed), "circuit": circuit,
                "shared_step5_active": shared_active, "shared_capacity_error": shared_error}

    def _reserve_night(self, state, now, job):
        route, key, here, other = job["route"], job["problem"], job["here"], job["other"]
        attempt_id = f"{key}-{route}-{len(here)+1}"
        latest = here[-1] if here else None
        technical_retry = bool(latest and latest.get("outcome") in TECHNICAL_OUTCOMES)
        task_id = latest.get("task_id", latest["attempt_id"]) if technical_retry and latest else attempt_id
        own = self._latest_candidate(here) if route == "step5" else None
        own_candidate = self._night_candidate(own) if own else None
        review_target = None
        prior_review = None
        repair_of = None
        review_attempt_id = None
        source = None
        parent = own["attempt_id"] if own else None
        source_fragment = None
        recovery_change = None
        recovery_of = job.get("recovery_of")
        possible_duplicate_billing = False
        if route == "gpt":
            task_type = job["task_type"]
            candidate = self._night_candidate(other)
            if candidate is None:
                raise ValueError("review target candidate is unavailable")
            review_target = job["review_target"]
            prior_review = job.get("prior_review")
            prompt = make_night_review_prompt(self.config_path, self.cases[key], candidate,
                                              task_type=task_type, review_target=review_target,
                                              prior_review=prior_review)
            source = other["attempt_id"]
            parent = prior_review.get("review_attempt_id") if prior_review else None
            source_fragment = canonical_hash(candidate)
        else:
            if recovery_of is not None:
                task_type = "night_step5_recovery"
                prompt = make_night_step5_prompt(self.config_path, self.cases[key], task_type=task_type)
                source = recovery_of
                source_fragment = canonical_hash({"recovery_of": recovery_of, "reason": "unknown_capacity_recovery"})
                possible_duplicate_billing = True
            elif technical_retry:
                task_type = "technical_retry"
                if latest and requires_task_adjustment(latest):
                    reduced = self.cases[key].get("truncation_reduced_goal")
                    if not isinstance(reduced, str) or not reduced.strip():
                        raise ValueError("truncation retry goal is unavailable")
                    previous_goal = self.cases[key]["gpt_first_goal"]
                    if isinstance(latest.get("recovery_change"), dict):
                        previous_goal = latest["recovery_change"].get("to", previous_goal)
                    recovery_change = {"kind": "narrowed_subgoal", "from": previous_goal, "to": reduced,
                                       "reason": latest.get("failure_kind", latest.get("outcome"))}
                prompt = make_night_step5_prompt(self.config_path, self.cases[key], task_type=task_type,
                                                 own=own_candidate, recovery_change=recovery_change)
            elif job.get("repair_review") is not None:
                task_type = "night_step5_repair"
                review = job["repair_review"]
                repair_of = job["repair_of"]
                review_attempt_id = review.get("review_attempt_id")
                prompt = make_night_step5_prompt(self.config_path, self.cases[key], task_type=task_type,
                                                 own=own_candidate, review=review,
                                                 repair_target=review.get("repair_target"))
                source = review_attempt_id
                source_fragment = canonical_hash(review)
            elif own_candidate is not None:
                task_type = "night_step5_revision"
                prompt = make_night_step5_prompt(self.config_path, self.cases[key], task_type=task_type,
                                                 own=own_candidate)
                source_fragment = canonical_hash(own_candidate)
            else:
                task_type = "night_step5_first"
                prompt = make_night_step5_prompt(self.config_path, self.cases[key], task_type=task_type)
        run = self.path / attempt_id
        request_max_tokens = self.transport_budget["max_tokens"]
        if route == "step5" and latest and (
                latest.get("outcome") in {"empty_sse", "truncated"} or latest.get("finish_reason") == "length"):
            request_max_tokens = min(max(request_max_tokens, latest.get("max_tokens", request_max_tokens)) * 2, 65536)
        request = {"attempt_id": attempt_id, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": request_max_tokens}
        atomic_write_json(run / "request.json", request)
        permit_id = canonical_hash({"attempt_id": attempt_id, "prompt_sha256": canonical_hash(request),
                                    "reserved": now.isoformat(), "config_sha256": self.config_hash})
        request_summary = (
            step5_request_summary(step5_messages(prompt), request_max_tokens)
            if route == "step5" else canonical_hash({"messages": request["messages"], "max_tokens": 32768,
                                                     "model": None, "route": "gpt"})
        )
        row = {"attempt_id": attempt_id, "task_id": task_id, "run_id": attempt_id,
               "call_id": attempt_id, "problem": key, "route": route, "stage": "reserved",
               "batch_id": self.id, "config_sha256": self.config_hash,
               "dispatch_id": uuid.uuid4().hex, "source": source, "parent": parent,
               "input_versions": {"own": own["attempt_id"] if own else None,
                                  "other": other["attempt_id"] if other else None},
               "source_fragment_sha256": source_fragment,
               "approved_snapshot_sha256": canonical_hash(()), "approved_version_ids": [],
               "reserved": now.isoformat(), "prompt_sha256": canonical_hash(request),
               "request_summary_sha256": request_summary,
               "config_summary_sha256": canonical_hash({"config": self.config_hash,
                                                         "transport": self.transport_budget}),
               "permit_id": permit_id, "retry_count": job["retry_count"],
               "max_tokens": request_max_tokens, "task_type": task_type, "logical_task_id": task_id,
               "retry_of": latest["attempt_id"] if technical_retry and latest else None,
               "recovery_of": recovery_of, "possible_duplicate_billing": possible_duplicate_billing,
               "recovery_change": recovery_change, "repair_of": repair_of,
               "review_attempt_id": review_attempt_id, "review_target": review_target,
               "direction_key": job["direction_key"], "selection_reason": job["reason"],
               "selection_alternatives": job["alternatives"]}
        state["attempts"].append(row)
        state.setdefault("last_selected", {})[route] = key
        counts = state.setdefault("selection_counts", {}).setdefault(route, {})
        counts[key] = counts.get(key, 0) + 1
        state["state"] = "active"
        return row

    def reserve(self, quota):
        """Reserve and materialize a prompt, with no transport side effect."""
        def apply(state):
            now = self.clock()
            state["heartbeat"] = now.isoformat()
            state.setdefault("created_at", now.isoformat())
            state["gpt_gate"] = self.quota(state, quota, now)
            decision = self.dispatch_decision(state, now=now, allow_insufficient_reservation=True)
            state["step5_circuit"] = decision["circuit"]
            state["last_decision"] = decision
            future_retries = [instant(row["retry_not_before"]) for row in state["attempts"]
                              if row.get("retry_not_before") and instant(row["retry_not_before"]) > now]
            state["next_dispatch_check"] = min(future_retries).isoformat() if future_retries else None
            previous_decision = ({key: value for key, value in state["decisions"][-1].items()
                                  if key not in {"at", "next_check"}}
                                 if state.get("decisions") else None)
            comparable_decision = {key: value for key, value in decision.items() if key != "next_check"}
            if previous_decision != comparable_decision:
                state["decisions"].append({"at": now.isoformat(), **decision})
            state["deferred"] = [{"route": item["route"], "problem": item["problem"], "reason": reason}
                                 for item in decision["blockers"] for reason in item["blockers"]]
            quota_blockers = {"quota_at_or_below_20", "quota_stale", "quota_unavailable", "quota_receipt_reused"}
            terminal_blockers = {"hard_deadline", "gpt_stop_line", "route_budget_exhausted", "problem_budget_exhausted"}
            if not decision["jobs"]:
                if state.get("control") != "run":
                    state["state"] = state["control"]
                elif any(row.get("stage") == "sending" for row in state["attempts"]):
                    state["state"] = "active"
                elif any(row.get("stage") == "unknown" and row.get("local_capacity_state") != "released"
                         for row in state["attempts"]):
                    state["state"] = "reconciliation_required"
                elif any(item["route"] == "gpt" and set(item["blockers"]) & quota_blockers
                         and not set(item["blockers"]) & terminal_blockers for item in decision["blockers"]):
                    state["state"] = "waiting_quota"
                elif any("step5_circuit" in item["blockers"] for item in decision["blockers"]):
                    state["state"] = "step5_paused"
                elif any("insufficient_time" in item["blockers"] for item in decision["blockers"]):
                    state["state"] = "insufficient_time"
                elif any("technical_backoff" in item["blockers"] for item in decision["blockers"]):
                    state["state"] = "technical_backoff"
                elif any("technical_change_unavailable" in item["blockers"] for item in decision["blockers"]):
                    state["state"] = "technical_blocked"
                elif decision["blockers"] and all(
                        item["problem"] is None or set(item["blockers"]) <= (
                            {"no_open_gap", "route_budget_exhausted", "problem_budget_exhausted"}
                            | ({"already_reviewed", "no_reviewable_candidate", "review_closed", "rereview_returned",
                                "awaiting_rereview", "repair_incomplete", "first_review_budget_exhausted",
                                "rereview_budget_exhausted", "technical_retry_not_allowed",
                                "technical_recovery_exhausted", "gpt_stop_line"} if self.night_review else set())
                            | ({"p0_retry_not_allowed"} if self.p0_three else set()))
                        for item in decision["blockers"]):
                    state["state"] = "finished"
                elif decision["blockers"]:
                    state["state"] = "dispatch_stopped"
                else:
                    state["state"] = "finished"
                return None
            job = decision["jobs"][0]
            if "reserved" in job:
                state["state"] = "active"
                return job["reserved"]
            if self.night_review:
                try:
                    return self._reserve_night(state, now, job)
                except (OSError, ValueError, KeyError) as exc:
                    state["blocked_problems"][job["problem"]] = type(exc).__name__
                    state["state"] = "input_blocked"
                    return None
            route, key, here, other = job["route"], job["problem"], job["here"], job["other"]
            source = copy.deepcopy(other["pending"]) if other and self.pilot_plan is not None else (
                {k: v for k, v in other["pending"].items() if k != "dependencies"} if other else None)
            own = self._latest_candidate(here)
            own_candidate = read(self.path / own["attempt_id"] / "receipt.json")["candidate"] if own else None
            attempt_id = f"{key}-{route}-{len(here)+1}"
            latest = here[-1] if here else None
            if latest and latest.get("outcome") in TECHNICAL_OUTCOMES:
                task_id = latest.get("task_id", latest["attempt_id"])
            else:
                task_id = attempt_id
            technical_retry = bool(latest and latest.get("outcome") in TECHNICAL_OUTCOMES)
            task_type = "technical_retry" if technical_retry else (
                "revision" if own else "cross_route_revision" if other else "independent_first_pass")
            if self.p0_three:
                task_type = "p0_length_retry" if job["reason"] == "p0_length_retry" else "p0_independent_first"
                if job["reason"] == "p0_length_retry" and latest is not None:
                    task_id = latest.get("task_id", latest["attempt_id"])
            if self.pilot_plan is not None and not technical_retry:
                if route == "gpt":
                    task_type = "pilot_b_independent"
                elif other:
                    task_type = "pilot_c_cross_check"
                elif own and own.get("kind") == "complete_candidate" and "pilot_a_revision_goal" not in self.cases[key]:
                    task_type = "pilot_a_self_review"
                elif own:
                    task_type = "pilot_a_revision"
                else:
                    task_type = "pilot_a_first"
            first_gap = None
            for material in (own_candidate, source):
                if material and material.get("unresolved_gaps"):
                    first_gap = material["unresolved_gaps"][0]
                    break
            recovery_change = None
            goal = None
            current_task = self.cases[key]["gpt_first_goal"]
            revision_goal = None
            if self.pilot_plan == "A" and route == "step5" and own_candidate:
                revision_goal = _pilot_revision_goal(self.cases[key].get("pilot_a_revision_goal"), first_gap)
            if latest and requires_task_adjustment(latest) and not self.p0_three:
                if revision_goal and latest.get("task_type") == "pilot_a_revision":
                    goal = _split_pilot_revision_goal(revision_goal)
                    previous_goal = revision_goal
                else:
                    goal = self.cases[key].get("truncation_reduced_goal")
                    previous_goal = self.cases[key]["gpt_first_goal"]
                    if isinstance(latest.get("recovery_change"), dict):
                        previous_goal = latest["recovery_change"].get("to", previous_goal)
                if not isinstance(goal, str) or not goal.strip():
                    state["state"] = "technical_blocked"
                    return None
                recovery_change = {"kind": "narrowed_subgoal", "from": previous_goal,
                                   "to": goal, "reason": latest.get("failure_kind", latest.get("outcome"))}
                current_task = goal
            if self.pilot_plan is not None and not technical_retry:
                if task_type == "pilot_a_first":
                    current_task = self.cases[key].get("pilot_a_first_goal", self.cases[key]["gpt_first_goal"])
                    goal = current_task
                elif task_type == "pilot_a_revision":
                    current_task = revision_goal or self.cases[key].get("pilot_a_revision_goal", current_task)
                    goal = current_task
            try:
                approved = self.approved_snapshot(key, route) if self.approved_snapshot else ()
                if self.p0_three:
                    retry_of = latest["attempt_id"] if job["reason"] == "p0_length_retry" and latest is not None else None
                    prompt = make_p0_step5_prompt(
                        self.config_path, self.cases[key], task_type=task_type,
                        retry_of=retry_of,
                    )
                else:
                    prompt = make_prompt(self.config_path, self.cases[key], route, source, own_candidate,
                                         approved, task_type=task_type, logical_task_id=task_id,
                                         retry_of=latest["attempt_id"] if technical_retry else None,
                                         first_gap=first_gap, current_task=current_task,
                                         recovery_change=recovery_change, goal=goal)
            except (OSError, ValueError, KeyError) as exc:
                state["blocked_problems"][key] = type(exc).__name__
                state["state"] = "input_blocked"
                return None
            run = self.path / attempt_id
            request_max_tokens = self.transport_budget["max_tokens"]
            if self.p0_three and job["reason"] == "p0_length_retry":
                request_max_tokens = 65536
            elif route == "step5" and latest and (
                    latest.get("outcome") in {"empty_sse", "truncated"} or latest.get("finish_reason") == "length"):
                request_max_tokens = min(max(request_max_tokens, latest.get("max_tokens", request_max_tokens)) * 2, 65536)
            request = {"attempt_id": attempt_id, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": request_max_tokens}
            atomic_write_json(run / "request.json", request)
            permit_id = canonical_hash({"attempt_id": attempt_id, "prompt_sha256": canonical_hash(request),
                                        "reserved": now.isoformat(), "config_sha256": self.config_hash})
            request_summary = (
                step5_request_summary(step5_messages(prompt), request_max_tokens)
                if route == "step5" else canonical_hash({"messages": request["messages"], "max_tokens": 32768,
                                                         "model": None, "route": "gpt"})
            )
            row = {"attempt_id": attempt_id, "task_id": task_id, "run_id": attempt_id,
                   "call_id": attempt_id, "problem": key, "route": route, "stage": "reserved",
                   "batch_id": self.id, "config_sha256": self.config_hash,
                   "dispatch_id": uuid.uuid4().hex,
                   "source": other["attempt_id"] if other else None, "parent": own["attempt_id"] if own else None,
                   "input_versions": {"own": own["attempt_id"] if own else None,
                                      "other": other["attempt_id"] if other else None},
                   "source_fragment_sha256": canonical_hash(source) if source else None,
                   "approved_snapshot_sha256": canonical_hash(approved),
                   "approved_version_ids": [item.get("version_id", item.get("attempt_id")) for item in approved
                                            if isinstance(item, dict)],
                   "reserved": now.isoformat(), "prompt_sha256": canonical_hash(request),
                   "request_summary_sha256": request_summary,
                   "config_summary_sha256": canonical_hash({"config": self.config_hash,
                                                             "transport": self.transport_budget}),
                   "permit_id": permit_id, "retry_count": job["retry_count"],
                   "max_tokens": request_max_tokens,
                   "task_type": task_type, "logical_task_id": task_id,
                   "retry_of": latest["attempt_id"] if technical_retry else None,
                   "recovery_change": recovery_change,
                   "direction_key": job["direction_key"], "selection_reason": job["reason"],
                   "selection_alternatives": job["alternatives"]}
            state["attempts"].append(row)
            state.setdefault("last_selected", {})[route] = key
            counts = state.setdefault("selection_counts", {}).setdefault(route, {})
            counts[key] = counts.get(key, 0) + 1
            if other and not any(handoff_matches(item, other, route, key)
                                 for item in state.setdefault("handoffs", [])):
                identity = handoff_identity(other, route, key)
                identity["input_sha256"] = canonical_hash(source)
                state["handoffs"].append({
                    "handoff_id": canonical_hash(identity), **identity,
                    "stage": "reserved", "reserved_at": now.isoformat(),
                    "history": [{"at": now.isoformat(), "from": None, "to": "reserved"}],
                })
            state["state"] = "active"
            return row
        return self.change(apply)

    def _capacity_scan_roots(self, capacity_roots=None):
        """Resolve the canonical, read-only scan boundary for this quota pool."""
        if self.capacity_pool_root is not None:
            roots = (self.capacity_pool_root,)
            if capacity_roots and any(Path(item).resolve() != self.capacity_pool_root for item in capacity_roots):
                return roots, True
            return roots, False
        supplied = capacity_roots if capacity_roots is not None else self._capacity_roots_override
        if supplied is None:
            supplied = self._configured_capacity_roots or (self.root,)
        roots = tuple(dict.fromkeys(Path(item).resolve() for item in supplied))
        if not roots:
            roots = (self.root,)
        self._capacity_roots_override = roots
        return roots, len(roots) > 1

    def _capacity_exception_report(self, occupants, observed, *, current_state=None,
                                   final_gate_attempt_id=None):
        """Validate the opt-in, revocable single extra seat for this pilot only."""
        reference = self.config.get("capacity_exception")
        if not reference:
            return {"configured": False, "active": False, "reason": "not_configured"}
        if self.pilot_plan is None:
            return {"configured": True, "active": False, "reason": "scope_not_allowed"}
        try:
            path = Path(reference)
            if not path.is_absolute():
                path = self.config_path.parent / path
            record = read(path.resolve())
            unknowns = [item for item in occupants if item.get("stage") in UNKNOWN_STAGES]
            exception_unknowns = unknowns
            if final_gate_attempt_id is not None and isinstance(current_state, dict):
                current = next((row for row in current_state.get("attempts", [])
                                if row.get("attempt_id") == final_gate_attempt_id), None)
                consumed = current_state.get("consumed_permits") or []
                if (current is not None
                        and current_state.get("batch_id") == self.id
                        and current.get("batch_id") == self.id
                        and current.get("config_sha256") == self.config_hash
                        and current.get("route") == "step5"
                        and current.get("stage") == "sending"
                        and "sent" not in current
                        and isinstance(current.get("permit_id"), str) and current["permit_id"]
                        and current["permit_id"] not in consumed):
                    pending = next((item for item in unknowns
                                    if item.get("batch_id") == self.id
                                    and item.get("attempt_id") == final_gate_attempt_id
                                    and item.get("dispatch_id") == current.get("dispatch_id")), None)
                    if pending is not None:
                        exception_unknowns = [item for item in unknowns if item is not pending]
            bound = next((item for item in exception_unknowns
                          if item.get("attempt_id") == record.get("old_attempt_id")), None)
            summary = canonical_hash({key: bound.get(key) for key in (
                "batch_id", "attempt_id", "dispatch_id", "stage", "outcome", "sent", "request_id"
            )}) if bound else None
            checks = {
                "format": record.get("format") == "rethlas-pilot-capacity-exception-v1",
                "identity": record.get("batch_id") == self.id and bool(record.get("exception_id")),
                "authorizer": isinstance(record.get("authorized_by"), str) and bool(record["authorized_by"].strip()),
                "config": record.get("config_sha256") == self.config_hash,
                "pool": record.get("quota_pool") == self.step5_quota_pool,
                "one_seat": record.get("max_inflight") == 1,
                "not_revoked": record.get("revoked") is False,
                "not_expired": observed < instant(record["expires_at"]) <= instant(self.config["hard_dispatch_stop"]),
                "single_unknown": len(exception_unknowns) == 1 and bound is not None,
                "old_summary": summary == record.get("old_status_summary"),
                "billing_uncleared": bound is not None and bound.get("receipt_present") is False,
            }
            active = all(checks.values())
            return {"configured": True, "active": active, "reason": "active" if active else "invalid",
                    "checks": checks, "exception_id": record.get("exception_id"),
                    "old_attempt_id": record.get("old_attempt_id"),
                    "expires_at": record.get("expires_at"), "revoked": record.get("revoked")}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return {"configured": True, "active": False, "reason": type(exc).__name__}

    def review_joint_capacity(self, *, capacity_roots=None, now=None, current_state=None,
                              final_gate_attempt_id=None):
        """Inspect the shared Step5 pool without changing any old run state.

        A pool may have one canonical storage root.  Supplying several roots is
        accepted only for an explicit ambiguity review; dispatch then remains
        blocked until one canonical ``capacity_pool_root`` is configured.
        """
        roots, ambiguous = self._capacity_scan_roots(capacity_roots)
        observed = now or self.clock()
        blockers = ["capacity_pool_root_ambiguous"] if ambiguous else []
        batches = []
        occupants = []
        released_unknowns = []
        pool_valid = False
        pool_empties = 0
        seen_states = set()
        for root in roots:
            scan_root = root / "runs" if (root / "runs").is_dir() else root
            if not scan_root.is_dir():
                if scan_root == self.root and not self.state_path.exists():
                    continue
                blockers.append("capacity_root_unavailable")
                continue
            paths = sorted(scan_root.glob("*/state.json"))
            if scan_root == self.root and (current_state is not None or self.state_path.is_file()) and self.state_path not in paths:
                paths.append(self.state_path)
            for state_path in paths:
                resolved = state_path.resolve()
                if resolved in seen_states:
                    continue
                seen_states.add(resolved)
                try:
                    if current_state is not None and resolved == self.state_path:
                        state = current_state
                    else:
                        state = read(state_path)
                    if not isinstance(state, dict) or state.get("step5_quota_pool", "step5-main") != self.step5_quota_pool:
                        continue
                    attempts = state.get("attempts", [])
                    if not isinstance(attempts, list):
                        raise ValueError("attempts is not a list")
                except (OSError, ValueError, TypeError) as exc:
                    blockers.append("shared_capacity_unreadable")
                    batches.append({"root": str(root), "state_path": str(state_path),
                                    "readable": False, "error": type(exc).__name__})
                    continue
                batch_id = state.get("batch_id", state_path.parent.name)
                state_hash = (hashlib.sha256(_read_bytes(state_path)).hexdigest() if state_path.is_file()
                              else canonical_hash(state))
                batches.append({"root": str(root), "batch_id": batch_id,
                                "state_path": str(state_path), "readable": True,
                                "state_sha256": state_hash})
                local_empties, local_valid = self.circuit(attempts, state.get("step5_circuit_reset_at"))
                pool_valid = pool_valid or local_valid
                pool_empties = max(pool_empties, local_empties)
                for row in attempts:
                    if row.get("route") != "step5":
                        continue
                    if row.get("stage") not in ACTIVE_STAGES:
                        continue
                    if row.get("stage") in UNKNOWN_STAGES and row.get("local_capacity_state") == "released":
                        release = row.get("capacity_release") or {}
                        released_unknowns.append({"batch_id": batch_id, "attempt_id": row.get("attempt_id"),
                                                  "problem": row.get("problem"), "remote_terminal_state": "unknown",
                                                  "record_sha256": release.get("record_sha256"),
                                                  "released_at": release.get("released_at"),
                                                  "allow_followup": release.get("allow_followup")})
                        continue
                    receipt_path = state_path.parent / row.get("attempt_id", "") / "receipt.json"
                    receipt = receipt_path.is_file()
                    receipt_hash = None
                    receipt_error = None
                    if receipt:
                        try:
                            receipt_hash = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
                        except OSError as exc:
                            receipt_error = type(exc).__name__
                    occupants.append({"batch_id": batch_id, "attempt_id": row.get("attempt_id"),
                                      "problem": row.get("problem"), "route": "step5",
                                      "stage": row.get("stage"), "outcome": row.get("outcome"),
                                      "dispatch_id": row.get("dispatch_id"), "sent": row.get("sent"),
                                      "request_id": row.get("request_id"),
                                      "receipt_present": receipt,
                                      "receipt_sha256": receipt_hash, "receipt_error": receipt_error,
                                      "call_id": row.get("call_id")})
        # A prior valid candidate establishes the historical two-seat pool.  It
        # never releases an unknown lease; it only makes the remaining seat legal.
        max_inflight = 2 if pool_valid and pool_empties < 2 else 1
        paused = pool_empties >= 3
        active_count = len(occupants)
        available = max(0, max_inflight - active_count)
        exception = self._capacity_exception_report(
            occupants, observed, current_state=current_state,
            final_gate_attempt_id=final_gate_attempt_id,
        )
        if exception["configured"] and not exception["active"]:
            blockers.append("capacity_exception_invalid")
        elif exception["active"] and not ambiguous and not paused and available == 0:
            max_inflight += 1
            available = 1
        if paused:
            blockers.append("step5_circuit")
        if not ambiguous and available == 0:
            blockers.append("no_available_step5_capacity")
        recovery = []
        if active_count:
            recovery.append("Obtain a matching trusted terminal receipt for every active lease; do not retransmit unknown requests.")
        if ambiguous:
            recovery.append("Bind one canonical Step5 capacity_pool_root; do not rename or switch pools.")
        if paused:
            recovery.append("Use the audited circuit-reset procedure with fresh evidence.")
        blockers = list(dict.fromkeys(blockers))
        return {"ready_for_joint_dispatch": not blockers, "blockers": blockers,
                "root": str(roots[0]), "roots": [str(item) for item in roots],
                "capacity_roots": [str(item) for item in roots],
                "quota_pool": self.step5_quota_pool, "canonical_pool_root": str(self.capacity_pool_root) if self.capacity_pool_root else None,
                "pool_root_ambiguous": ambiguous, "batches": batches, "occupants": occupants,
                "released_unknowns": released_unknowns,
                "shared_step5_active": active_count, "max_inflight": max_inflight,
                "available_slots": available, "capacity_exception": exception,
                "circuit": {"consecutive_empty": pool_empties,
                                                          "max_inflight": max_inflight, "paused": paused},
                "recovery_conditions": recovery, "observed_at": observed.isoformat(),
                "read_only": True}

    def _legacy_reserve(self, quota):
        """Reserve and materialize a prompt, with no transport side effect."""
        def apply(state):
            now = self.clock()
            state["heartbeat"] = now.isoformat()
            state["gpt_gate"] = self.quota(state, quota, now)
            deadline = instant(state["deadline"])
            if now >= min(instant(state["gpt_stop"]), deadline - timedelta(minutes=30)):
                state["gpt_gate"] = "gpt_stop_line"
            if now >= deadline or state["control"] != "run":
                state["state"] = "expired" if now >= deadline else state["control"]
                if now >= deadline:
                    state["stop_reason"] = "hard_deadline"
                return None
            if state.get("transport_blocked"):
                state["state"] = "transport_blocked"
                return None
            attempts = state["attempts"]
            empties, valid = self.circuit(attempts, state.get("step5_circuit_reset_at"))
            step5_limit = 2 if valid and empties < 2 else 1
            state["step5_circuit"] = {"consecutive_empty": empties, "max_inflight": step5_limit,
                                      "paused": empties >= 3}
            jobs = []
            deferred = []
            for route in ROUTES:
                route_items = [a for a in attempts if a["route"] == route]
                active = [a for a in route_items if a["stage"] != "done"]
                if any(a["stage"] == "unknown" for a in active):
                    continue
                gate = (state["gpt_gate"] if route == "gpt" else
                        "step5_circuit" if empties >= 3 else None)
                reserved = [a for a in active if a["stage"] == "reserved"]
                if reserved:
                    if gate:
                        deferred.append({"route": route, "reason": gate,
                                         "attempt_id": reserved[0]["attempt_id"]})
                    else:
                        jobs.append((-1, -1, route, reserved[0], None, None))
                    continue
                if len(active) >= (1 if route == "gpt" else step5_limit):
                    continue
                if len(route_items) >= (self.gpt_limit if route == "gpt" else self.step5_limit):
                    continue
                for index, key in enumerate(self.cases):
                    here = [a for a in route_items if a["problem"] == key]
                    if key in state["blocked_problems"] or any(a["stage"] != "done" for a in here):
                        continue
                    if not here:
                        priority, other = 0, None
                    else:
                        maximum = 1 + self.gpt_max_followups if route == "gpt" else self.step5_limits[key]
                        if len(here) >= maximum or (route == "gpt" and len(route_items) < self.first_pass_total):
                            continue
                        peer = [a for a in attempts if a["problem"] == key and a["route"] != route and a["stage"] == "done"]
                        if not peer and here[-1]["outcome"] == "candidate" and self.step5_limit > 0:
                            continue
                        if len(here) >= 2 and all(not a.get("progress") for a in here[-2:]):
                            continue
                        candidates = [a for a in here if a["outcome"] == "candidate"]
                        peers = [a for a in peer if a["outcome"] == "candidate"]
                        latest = candidates[-1] if candidates else None
                        other = peers[-1] if peers else None
                        if latest and not latest["pending"]["unresolved_gaps"] and not (other and len(here) == 1):
                            continue
                        priority = 1 if latest and latest["pending"]["unresolved_gaps"] else 2
                    if gate:
                        deferred.append({"route": route, "problem": key, "reason": gate})
                    else:
                        jobs.append((priority, index, route, key, here, other))
            state["deferred"] = deferred
            if not jobs:
                if any(a["stage"] == "sending" for a in attempts):
                    state["state"] = "active"
                elif any(a["stage"] == "unknown" for a in attempts):
                    state["state"] = "reconciliation_required"
                elif any(d["route"] == "gpt" and d["reason"] != "gpt_stop_line" for d in deferred):
                    state["state"] = "waiting_quota"
                elif deferred:
                    state["state"] = "dispatch_stopped" if all(d["route"] == "gpt" for d in deferred) else "step5_paused"
                else:
                    state["state"] = "finished"
                return None
            _, _, route, key, here, other = min(jobs, key=lambda j: (j[0], j[1], ROUTES.index(j[2])))
            if isinstance(key, dict):
                state["state"] = "active"
                return key
            source = {k: v for k, v in other["pending"].items() if k != "dependencies"} if other else None
            own = next((a for a in reversed(here) if a["outcome"] == "candidate"), None)
            attempt_id = f"{key}-{route}-{len(here)+1}"
            try:
                approved = self.approved_snapshot(key, route) if self.approved_snapshot else ()
                prompt = make_prompt(self.config_path, self.cases[key], route, source,
                                     read(self.path / own["attempt_id"] / "receipt.json")["candidate"] if own else None,
                                     approved)
            except (OSError, ValueError, KeyError) as exc:
                state["blocked_problems"][key] = type(exc).__name__
                state["state"] = "input_blocked"
                return None
            run = self.path / attempt_id
            request = {"attempt_id": attempt_id, "messages": [{"role": "user", "content": prompt}]}
            atomic_write_json(run / "request.json", request)
            row = {"attempt_id": attempt_id, "task_id": attempt_id, "run_id": attempt_id,
                   "call_id": attempt_id, "problem": key, "route": route, "stage": "reserved",
                   "source": other["attempt_id"] if other else None, "parent": own["attempt_id"] if own else None,
                   "input_versions": {"own": own["attempt_id"] if own else None,
                                      "other": other["attempt_id"] if other else None},
                   "source_fragment_sha256": canonical_hash(source) if source else None,
                   "approved_snapshot_sha256": canonical_hash(approved),
                   "reserved": now.isoformat(), "prompt_sha256": canonical_hash(request)}
            attempts.append(row)
            state["state"] = "active"
            return row
        return self.change(apply)

    def begin(self, row, quota):
        def apply(state):
            now = self.clock()
            recovery_block = self._night_recovery_block_reason(state, row)
            if recovery_block:
                self._cancel_night_recovery_reservation(state, row, recovery_block)
                return None
            if row["route"] == "gpt":
                state["gpt_gate"] = self.quota(state, quota, now)
            decision = self.dispatch_decision(state, route=row["route"], problem=row["problem"],
                                              attempt_id=row["attempt_id"], now=now)
            state["last_gate_decision"] = decision
            if not decision["jobs"]:
                explanation = next((item for item in decision["blockers"]
                                    if item["route"] == row["route"] and item["problem"] == row["problem"]), {})
                reason = primary_blocker(explanation.get("blockers", ["dispatch_blocked"]))
                state["state"] = ("waiting_quota" if reason.startswith("quota_") or reason == "gpt_gate" else
                                  "dispatch_stopped" if reason in ("gpt_stop_line", "hard_deadline", "insufficient_time") else
                                  "pause" if reason == "pause" else reason)
                return None
            match = next(a for a in state["attempts"] if a["attempt_id"] == row["attempt_id"])
            if match["stage"] != "reserved":
                return None
            match.update(stage="sending", leased=now.isoformat())
            state["heartbeat"] = now.isoformat()
            state["state"] = "active"
            return instant(state["deadline"])
        return self.change(apply)

    def final_gate(self, row, quota):
        """Atomically consume the single-use permit immediately before transport."""
        def apply(state):
            now = self.clock()
            recovery_block = self._night_recovery_block_reason(state, row)
            if recovery_block:
                self._cancel_night_recovery_reservation(state, row, recovery_block)
                return None
            if row["route"] == "gpt":
                state["gpt_gate"] = self.quota(state, quota, now)
            match = next(a for a in state["attempts"] if a["attempt_id"] == row["attempt_id"])
            if match["stage"] != "sending" or "sent" in match:
                raise ValueError("send lease is not available")
            decision = self.dispatch_decision(state, route=row["route"], problem=row["problem"],
                                              attempt_id=row["attempt_id"], now=now,
                                              final_gate_attempt_id=row["attempt_id"])
            state["last_gate_decision"] = decision
            if not decision["jobs"]:
                explanation = next((item for item in decision["blockers"]
                                    if item["route"] == row["route"] and item["problem"] == row["problem"]), {})
                reason = primary_blocker(explanation.get("blockers", ["dispatch_blocked"]))
                match.update(stage="reserved", last_gate=reason)
                state["state"] = ("waiting_quota" if reason.startswith("quota_") or reason == "gpt_gate" else
                                  "dispatch_stopped" if reason in ("gpt_stop_line", "hard_deadline", "insufficient_time") else
                                  "pause" if reason == "pause" else reason)
                return None
            permit = match.get("permit_id")
            if not permit or permit in state.setdefault("consumed_permits", []):
                raise ValueError("send permit is missing or already consumed")
            if row["route"] == "gpt" and isinstance(quota, dict) and quota.get("source") == "hermes_monitor":
                state.setdefault("quota_consumed_query_ids", []).append(quota["query_id"])
            state["consumed_permits"].append(permit)
            match["sent"] = now.isoformat()
            match["send_permit_consumed"] = True
            source = next((item for item in state["attempts"]
                           if item["attempt_id"] == match.get("source")), None)
            if source is not None:
                for handoff in state.get("handoffs", []):
                    if handoff.get("stage") == "reserved" and handoff_matches(
                            handoff, source, match["route"], match["problem"]):
                        previous = handoff.get("stage")
                        handoff.update(stage="sent", sent_at=now.isoformat(),
                                       history=[*handoff.get("history", []),
                                                {"at": now.isoformat(), "from": previous, "to": "sent"}])
            return instant(state["deadline"])
        deadline = self.change(apply)
        if not deadline:
            raise NotSent("final dispatch gate refused")
        return deadline

    def cancel_before_launch(self, row, reason):
        """Roll back a consumed permit only with proof transport was not invoked."""
        def apply(state):
            match = next(a for a in state["attempts"] if a["attempt_id"] == row["attempt_id"])
            if match["stage"] != "sending":
                raise ValueError("cannot cancel a non-sending lease")
            previous = match.get("permit_id")
            match.pop("sent", None)
            match.pop("leased", None)
            match.pop("send_permit_consumed", None)
            match.update(stage="reserved", last_gate=reason,
                         permit_id=canonical_hash({"previous": previous, "not_sent_proof": reason,
                                                   "at": self.clock().isoformat()}))
            state["events"].append({"action": "permit_reissued_after_proven_not_sent", "at": self.clock().isoformat(),
                                    "attempt_id": row["attempt_id"], "reason": reason})
            state["state"] = "dispatch_stopped"
        self.change(apply)

    def block_unsent(self, row, reason):
        def apply(state):
            match = next(a for a in state["attempts"] if a["attempt_id"] == row["attempt_id"])
            if match["stage"] == "sending" and "sent" not in match:
                match.update(stage="reserved", last_gate=reason)
            state["transport_blocked"] = reason
            state["state"] = "transport_blocked"
        self.change(apply)

    def _dispatch_identity(self, row):
        """The immutable identity assigned at reservation, never reconstructed on recovery."""
        return {
            "dispatch_id": row.get("dispatch_id"), "batch_id": row.get("batch_id", self.id),
            "config_sha256": row.get("config_sha256", self.config_hash), "task_id": row.get("task_id", row["attempt_id"]),
            "attempt_id": row["attempt_id"], "route": row["route"],
            "prompt_sha256": row.get("prompt_sha256"),
            "request_summary_sha256": row.get("request_summary_sha256"),
            "permit_id": row.get("permit_id"),
        }

    def _validate_dispatch_identity(self, value, row):
        if not isinstance(value, dict) or not row.get("dispatch_id"):
            raise ValueError("dispatch identity is missing")
        for key, expected in self._dispatch_identity(row).items():
            if value.get(key) != expected:
                raise ValueError(f"dispatch identity mismatch: {key}")

    def _quarantine_receipt(self, path, raw):
        digest = hashlib.sha256(raw).hexdigest()
        target = path.with_name(f"receipt.quarantine-{digest}.json")
        if target.exists():
            path.unlink(missing_ok=True)
        else:
            path.replace(target)
        return target

    def _quarantine_wire(self, path, raw, reason):
        digest = hashlib.sha256(raw).hexdigest()
        target = path.with_name(f"{path.stem}.quarantine-{digest}.json")
        if target.exists():
            path.unlink(missing_ok=True)
        else:
            path.replace(target)
        atomic_write_json(path.parent / "wire-conflict.json", {
            "at": self.clock().isoformat(), "reason": reason,
            "quarantined_as": target.name, "sha256": digest,
            "auto_resend_allowed": False,
        })
        return target

    def _mark_unknown(self, state, row, reason, *, receipt_sha256=None):
        row["stage"] = "unknown"
        row["reconciliation_error"] = reason
        checked = self.clock()
        next_check = checked + timedelta(seconds=30)
        state.setdefault("reconciliation", {})[row["attempt_id"]] = {
            "last_checked": checked.isoformat(), "next_check": next_check.isoformat(),
            "reason": reason, "receipt_sha256": receipt_sha256,
            "missing_evidence": "trusted terminal receipt matching attempt, prompt, model, and request identity",
            "available_commands": ["local receipt reconciliation only; no live status query is configured"],
            "auto_resend_allowed": False,
        }
        future_checks = [instant(item["next_check"]) for item in state["reconciliation"].values()
                         if item.get("next_check") and instant(item["next_check"]) > checked]
        state["reconciliation_next_check"] = (min(future_checks).isoformat() if future_checks else None)
        state["state"] = "reconciliation_required"

    def _schedule_technical_retry(self, state, row, receipt, now):
        """Persist bounded backoff; provider wait instructions take precedence."""
        if row.get("outcome") not in {"rate_limited", "transport_failure", "http_error"}:
            return
        metadata = receipt.get("response_metadata", {})
        retry_after = metadata.get("retry_after_seconds") if isinstance(metadata, dict) else None
        if type(retry_after) in (int, float) and 0 < retry_after <= 86400:
            delay = float(retry_after)
            source = "provider_retry_after"
        else:
            retry_number = max(1, row.get("retry_count", 1))
            delay = min(900.0, 30.0 * (2 ** (retry_number - 1)))
            jitter = int(hashlib.sha256(f"{row.get('task_id')}:{retry_number}".encode()).hexdigest()[:8], 16)
            delay += (jitter % max(1, int(delay // 10)))
            source = "bounded_exponential_backoff"
        due = now + timedelta(seconds=delay)
        row["retry_not_before"] = due.isoformat()
        row["retry_backoff"] = {"seconds": delay, "source": source, "at": now.isoformat()}
        prior = state.get("next_dispatch_check")
        state["next_dispatch_check"] = (min(instant(prior), due).isoformat() if prior else due.isoformat())

    def reconcile(self, abandoned=False):
        def apply(state):
            now = self.clock()
            # A repeated identical receipt is idempotent. A different arrival for
            # an already terminal attempt is evidence to quarantine, not a rewrite.
            for row in state["attempts"]:
                if row.get("stage") != "done":
                    continue
                path = self.path / row["attempt_id"] / "receipt.json"
                if not path.is_file():
                    continue
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                previous = row.get("receipt_sha256")
                if previous and digest != previous:
                    quarantined = self._quarantine_receipt(path, raw)
                    row["receipt_conflict"] = {"sha256": digest, "quarantined_as": quarantined.name,
                                               "at": now.isoformat()}
                    state["events"].append({"action": "receipt_conflict_quarantined", "at": now.isoformat(),
                                            "attempt_id": row["attempt_id"], "receipt_sha256": digest})
                elif not previous:
                    row["receipt_sha256"] = digest
            for row in state["attempts"]:
                if row["stage"] not in ("sending", "unknown"):
                    continue
                path = self.path / row["attempt_id"] / "receipt.json"
                if not path.is_file() and abandoned and row["route"] == "step5":
                    try:
                        self.recover_step5(row, path)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        self._mark_unknown(state, row, f"transport_receipt_unreadable:{type(exc).__name__}")
                        continue
                if not path.is_file():
                    if abandoned or row["stage"] == "unknown":
                        self._mark_unknown(state, row, "terminal_receipt_missing")
                    continue
                raw = None
                try:
                    raw = path.read_bytes()
                    receipt = json.loads(raw)
                    if not isinstance(receipt, dict):
                        raise ValueError("receipt is not an object")
                    self._validate_dispatch_identity(receipt, row)
                    allowed_outcomes = TECHNICAL_OUTCOMES | {"candidate", "unknown"}
                    if self.night_review:
                        allowed_outcomes.add("review")
                    if receipt.get("outcome") not in allowed_outcomes:
                        raise ValueError("receipt outcome is not recognized")
                    if receipt["outcome"] == "candidate":
                        normalize_candidate(receipt.get("candidate"))
                    if receipt["outcome"] == "review":
                        source = next((item for item in state["attempts"]
                                       if item["attempt_id"] == row.get("source")), None)
                        if source is None:
                            raise ValueError("review source attempt is missing")
                        reviewed_candidate = self._night_candidate(source)
                        normalize_night_review(receipt.get("review"), row, reviewed_candidate)
                except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
                    digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
                    if raw is not None:
                        self._quarantine_receipt(path, raw)
                    self._mark_unknown(state, row, f"receipt_quarantined:{type(exc).__name__}",
                                       receipt_sha256=digest)
                    continue
                if receipt["outcome"] == "unknown":
                    self._mark_unknown(state, row, "remote_terminal_state_unknown")
                    continue
                row.update(stage="done", outcome=receipt["outcome"], finished=receipt.get("finished", now.isoformat()),
                           reconciled_at=now.isoformat(), receipt_sha256=hashlib.sha256(raw).hexdigest())
                metadata = receipt.get("response_metadata", {})
                if isinstance(metadata, dict):
                    for key in ("failure_kind", "terminal_state", "finish_reason", "usage", "reasoning_chars",
                                "content_chars", "transport", "done_received", "request_id", "model"):
                        if key in metadata:
                            row[key] = metadata[key]
                if row["outcome"] == "review":
                    source = next((item for item in state["attempts"]
                                   if item["attempt_id"] == row.get("source")), None)
                    reviewed_candidate = self._night_candidate(source)
                    review = normalize_night_review(receipt.get("review"), row, reviewed_candidate)
                    row.update({key: review[key] for key in REVIEW_FIELDS})
                    state.setdefault("reviews", {})[review["candidate_id"]] = {
                        **review, "review_attempt_id": row["attempt_id"],
                        "receipt_sha256": row["receipt_sha256"], "task_type": row.get("task_type"),
                        "reviewed_at": row.get("finished"),
                    }
                self._schedule_technical_retry(state, row, receipt, now)
                state.get("reconciliation", {}).pop(row["attempt_id"], None)
                if row["outcome"] == "candidate":
                    candidate = normalize_candidate(receipt["candidate"])
                    parent_candidate = None
                    if row.get("parent"):
                        try:
                            parent_candidate = read(self.path / row["parent"] / "receipt.json").get("candidate")
                        except (OSError, ValueError, KeyError, TypeError):
                            parent_candidate = None
                    math_fields = (*FIELDS, "proof_or_counterexample", "new_inference", "next_step", "kind")
                    unchanged = isinstance(parent_candidate, dict) and all(
                        candidate.get(key) == parent_candidate.get(key) for key in math_fields
                    )
                    for handoff in state.get("handoffs", []):
                        if (handoff.get("source_id") == row.get("source") and
                                handoff.get("target_problem") == row.get("problem") and
                                handoff.get("target_route") == row.get("route") and
                                handoff.get("stage") in {"sent", "dispatched"}):
                            decision = candidate.get("handoff_decision")
                            location = candidate.get("handoff_location")
                            reason = candidate.get("handoff_reason")
                            previous = handoff.get("stage")
                            handoff.update(stage="returned", receiver_attempt_id=row["attempt_id"],
                                           receiver_artifact_id=row["attempt_id"], returned_at=now.isoformat(),
                                           decision=decision if decision in {"adopt", "reject"} else None,
                                           decision_location=location if isinstance(location, str) else None,
                                           use_location=location if isinstance(location, str) else None,
                                           decision_reason=reason if isinstance(reason, str) else None,
                                           used=decision == "adopt" and isinstance(location, str) and bool(location.strip()),
                                           approved=False,
                                           history=[*handoff.get("history", []),
                                                    {"at": now.isoformat(), "from": previous, "to": "returned"}])
                    # An unreviewed handoff never contains proof text or known-result claims.
                    row["pending"] = {key: candidate[key] for key in FIELDS}
                    row["pending"].update(candidate_id=row["attempt_id"], parent=row.get("parent"),
                                          source_run=row.get("run_id"), approved_dependencies=[],
                                          dependencies_are_untrusted=True)
                    for key in ("gap_id", "gap_version", "premise_version"):
                        if key in candidate:
                            row["pending"][key] = candidate[key]
                    digest = canonical_hash(" ".join(candidate["new_inference"].split()))
                    row.update(kind=candidate["kind"], inference_sha256=digest,
                               progress=False, progress_assessment="no_new" if unchanged else "unevaluated")
            if not any(row.get("stage") in UNKNOWN_STAGES and row.get("local_capacity_state") != "released"
                       for row in state["attempts"]):
                state.pop("reconciliation_next_check", None)
        self.change(apply)

    def recover_step5(self, row, receipt):
        dispatch_path = receipt.parent / "dispatch.json"
        if not dispatch_path.is_file():
            raise ValueError("pre-send dispatch record is missing")
        self._validate_dispatch_identity(read(dispatch_path), row)
        wire = receipt.parent / "step5" / f"{row['call_id']}.json"
        if not wire.is_file():
            return
        raw_wire = wire.read_bytes()
        try:
            payload = json.loads(raw_wire)
            if not isinstance(payload, dict):
                raise ValueError("wire record is not an object")
            self._validate_dispatch_identity(payload.get("dispatch"), row)
            saved = read(receipt.parent / "request.json")
            expected_request = {"messages": step5_messages(saved["messages"][0]["content"]),
                                "max_tokens": row.get("max_tokens", self.transport_budget["max_tokens"])}
            if payload.get("request") != expected_request:
                raise ValueError("wire request differs from the reserved request")
            if step5_request_summary(expected_request["messages"], expected_request["max_tokens"]) != row["request_summary_sha256"]:
                raise ValueError("wire request summary differs from the reserved request")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            self._quarantine_wire(wire, raw_wire, f"wire_identity_or_request_mismatch:{type(exc).__name__}")
            raise ValueError("wire identity or request binding mismatch") from exc
        raw = payload.get("response")
        if not isinstance(raw, dict):
            return
        outcome, detailed, terminal = classify_step5_response(raw)
        if terminal in {"unknown", "not_sent"}:
            return
        metadata = {
            "recovered_transport_receipt": True,
            "request_id": raw.get("request_id"), "model": raw.get("model"),
            "finish_reason": raw.get("finish_reason"), "transport": raw.get("transport"),
            "done_received": raw.get("done_received"), "usage": raw.get("usage"),
            "reasoning_chars": raw.get("reasoning_chars"), "content_chars": raw.get("content_chars"),
            "failure_kind": detailed, "terminal_state": terminal,
        }
        if outcome == "candidate":
            # A crash-recovered success must come from a complete production SSE
            # stream.  A bare object with ok=true is not terminal evidence.
            if not (raw.get("transport") == "sse" and raw.get("done_received") is True
                    and raw.get("stream_complete") is not False):
                return
            try:
                candidate = normalize_candidate(extract_json_object(raw.get("content", "")))
            except ValueError:
                outcome, detailed, terminal = "invalid_candidate", "invalid_candidate", "confirmed_failure"
                metadata.update(failure_kind=detailed, terminal_state=terminal)
            else:
                atomic_write_json(receipt, {**self._dispatch_identity(row), "outcome": "candidate",
                                            "candidate": candidate, "response_metadata": metadata,
                                            "finished": self.clock().isoformat()})
                return
        atomic_write_json(receipt, {**self._dispatch_identity(row), "outcome": outcome,
                                    "response_metadata": metadata, "finished": self.clock().isoformat()})

    def send(self, row, deadline, transports):
        run = self.path / row["attempt_id"]
        request = read(run / "request.json")
        if canonical_hash(request) != row["prompt_sha256"]:
            raise ValueError("prompt changed after reservation")
        prompt = request["messages"][0]["content"]
        data = {}
        try:
            if not transports.get("managed_gate", False):
                observer = (transports.get("observe_fresh_quota") or transports.get("observe_quota", lambda: {})
                            if row["route"] == "gpt" else (lambda: {}))
                self.final_gate(row, observer())
            atomic_write_json(run / "dispatch.json", {**self._dispatch_identity(row),
                                                      "recorded_at": self.clock().isoformat(),
                                                      "record_stage": "pre_transport"})
            if row["route"] == "step5":
                guard = ModeGuard("explore", step5_enabled=True)
                ledger = Ledger(run / "explore-ledger.json", problem_id=row["problem"], mode="explore",
                                run_id=row["run_id"], step5_max=1, gpt_max=0)
                client = transports["step5"](row, deadline)
                candidate = Step5Runner(client, ledger, run, guard=guard).ask(
                    "joint_explore", prompt, validator=normalize_candidate,
                    max_attempts=1, call_id=row["call_id"],
                    max_tokens=row.get("max_tokens", self.transport_budget["max_tokens"]),
                    dispatch_identity=self._dispatch_identity(row))
                data["response_metadata"] = ledger.state["step5_calls"][-1].get("result", {})
                data.update(outcome="candidate", candidate=candidate)
            else:
                response = transports["gpt"](row, deadline, prompt, run)
                data["response_metadata"] = response["metadata"]
                if self.night_review:
                    raw_review = extract_json_object(response["content"])
                    source = next((item for item in read(self.state_path)["attempts"]
                                   if item["attempt_id"] == row.get("source")), None)
                    reviewed_candidate = self._night_candidate(source)
                    review = normalize_night_review(raw_review, row, reviewed_candidate)
                    data.update(outcome="review", review=review, raw_review_text=response["content"])
                else:
                    candidate = normalize_candidate(extract_json_object(response["content"]))
                    data.update(outcome="candidate", candidate=candidate)
        except NotSent:
            return
        except Step5ResponseError as exc:
            metadata = {"status": exc.response.get("http_status"), "request_id": exc.response.get("request_id"),
                        "failure_kind": exc.detailed_failure_kind,
                        "terminal_state": exc.response.get("terminal_state")}
            for key in ("model", "finish_reason", "transport", "done_received", "usage", "reasoning_chars",
                        "content_chars", "retry_after_seconds"):
                if key in exc.response:
                    metadata[key] = exc.response[key]
            data.update(outcome=exc.failure_kind, response_metadata=metadata)
        except ValueError:
            data.update(outcome="invalid_candidate")
        except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
            # Missing terminal response remains charged and unresolved. This is
            # local diagnostic evidence, never a remote terminal receipt.
            saved = next((item for item in read(self.state_path)["attempts"]
                          if item["attempt_id"] == row["attempt_id"]), {})
            atomic_write_json(run / "local-diagnostic.json", {
                "attempt_id": row["attempt_id"], "at": self.clock().isoformat(),
                "stage": "local_exception", "error_type": type(exc).__name__,
                "sent": "sent" in saved, "auto_retry_allowed": False,
            })
            return
        previous = None
        if not self.night_review:
            previous = read(self.path / row["parent"] / "receipt.json")["candidate"] if row["parent"] else None
        elif data["outcome"] == "candidate" and row["parent"]:
            parent_row = next((item for item in read(self.state_path)["attempts"]
                               if item["attempt_id"] == row["parent"]), None)
            if parent_row and parent_row.get("route") == "step5":
                previous = self._night_candidate(parent_row)
        if data["outcome"] == "candidate":
            data["candidate_delta"] = {
                key: data["candidate"][key] for key in (*FIELDS, "new_inference")
                if previous is None or data["candidate"][key] != previous[key]
            }
        atomic_write_json(run / "receipt.json", {**data, **self._dispatch_identity(row),
                          "finished": self.clock().isoformat()})

    def run(self, observe_quota, transports, *, wait_quota=False):
        try:
            self.dispatch_lock.__enter__()
        except MultirouteError as exc:
            if "already running" not in str(exc):
                raise
            return self.status()
        try:
            self.reconcile(abandoned=True)

            force_quota_refresh = False
            quota_lock = threading.Lock()

            def observe_fresh_quota():
                with quota_lock:
                    return copy.deepcopy(observe_quota())

            def current_quota():
                nonlocal force_quota_refresh
                if force_quota_refresh:
                    force_quota_refresh = False
                    return observe_fresh_quota()
                status = self.status()
                due = status.get("next_quota_check")
                if due and self.clock() < instant(due):
                    return status.get("quota")
                return observe_fresh_quota()

            transports = {**transports, "observe_quota": current_quota,
                          "observe_fresh_quota": observe_fresh_quota}

            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                running = set()
                stalled = 0
                while True:
                    control_status = self.status()
                    if control_status.get("control") != "run":
                        return control_status
                    if len(running) < self.max_workers:
                        row = self.reserve(current_quota())
                        if row:
                            deadline = self.begin(row, current_quota())
                            if deadline is not None:
                                running.add(executor.submit(self.send, row, deadline, transports))
                                stalled = 0
                                continue
                            if not running:
                                stalled += 1
                                if stalled < 3:
                                    continue
                        else:
                            stalled += 1
                    if running:
                        done, running = wait(running, timeout=1, return_when=FIRST_COMPLETED)
                        for item in done:
                            item.result()
                        self.reconcile()
                        stalled = 0
                        if not running:
                            self.reconcile(abandoned=True)
                    else:
                        status = self.status()
                        if status["state"] == "input_blocked":
                            if self.night_review and self.dispatch_decision(status)["jobs"]:
                                stalled = 0
                                continue
                            return status
                        if status.get("control") != "run":
                            return status
                        if self.clock() >= instant(status["deadline"]):
                            status["stop_reason"] = "hard_deadline"
                            return status
                        recovery_wait = status["state"] in {"waiting_quota", "reconciliation_required", "technical_backoff"}
                        if wait_quota and recovery_wait:
                            all_checks = [instant(status[key]) for key in ("next_quota_check", "reconciliation_next_check",
                                                                           "next_dispatch_check")
                                          if status.get(key)]
                            if any(check <= self.clock() for check in all_checks):
                                stalled = 0
                                continue
                            checks = [check for check in all_checks if check > self.clock()]
                            if not checks:
                                status["stop_reason"] = "no_future_recovery_event"
                                return status
                            delay = min(900.0, (min(checks) - self.clock()).total_seconds())
                            self.sleep(delay)
                            force_quota_refresh = status["state"] == "waiting_quota"
                            self.reconcile(abandoned=True)
                            stalled = 0
                            continue
                        if stalled >= 3:
                            status["stop_reason"] = "no_progress"
                            return status
                        return status
        finally:
            self.dispatch_lock.__exit__(None, None, None)

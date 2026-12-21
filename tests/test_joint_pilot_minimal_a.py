from __future__ import annotations

import copy
import difflib
import json

import pytest

from joint_acceptance_helpers import (
    ScriptedTransports,
    candidate,
    candidate_response,
    dispatch_one,
    legacy_quota,
    make_batch,
    prompt_packet,
)
from rethlas_step5.joint_rerun import read


FIRST_GOAL = "Derive only the algebraic identity relating D, E and N-D, and state the endpoint difference still to control."
REVISION_GOAL = (
    "只处理首个未解决缺口：{first_gap} 保留随附首稿已成立步骤，仅补一个可核查推导；"
    "若不能完成，给出明确充分条件并标清是否已知。不得重做已完成的代数恒等式。"
)
GAP_DESCRIPTION = "Endpoint control of DeltaTheta=(N-D)(u(b_n);B_n)-(N-D)(u(s_n);B_n) is not established."
RETRY_PREFIX = "将当前修订目标进一步拆小：只完成其中一个可核查步骤。"
REDUCED_GOAL = (
    "只推导 D、E、Θ 的代数关系并写出剩余端点差；若已附首稿，只补一个可核查推导或明确充分条件。"
)
OLD_FULL_GOAL = "旧版整题目标：逐一检查驻解、解耦、截断与抽子列。"


def _pilot(tmp_path, *, minimal=True, step5_limit=3, max_technical_retries=1, stage_plan="A"):
    base = make_batch(tmp_path / "template")
    task = copy.deepcopy(base.config["tasks"][0])
    task.update(
        id="V4_03",
        step5_max=5,
        gpt_first_goal=OLD_FULL_GOAL,
        truncation_reduced_goal=REDUCED_GOAL,
    )
    if minimal:
        task.update(pilot_a_first_goal=FIRST_GOAL, pilot_a_revision_goal=REVISION_GOAL)
    return make_batch(
        tmp_path / "run",
        config_updates={
            "scope": "pilot-v4-03",
            "max_workers": 1,
            "gpt": {
                "max_tasks": 0 if stage_plan == "A" else 1,
                "first_pass_per_problem": 1,
                "max_followups_per_problem": 0,
                "max_inflight": 1,
            },
            "step5": {
                "max_physical_requests": step5_limit,
                "max_technical_retries_per_task": max_technical_retries,
                "max_tokens": 32768,
            },
            "pilot": {"stage_plan": stage_plan},
            "tasks": [task],
        },
    )


def _reasoning_only_length(**kwargs):
    return {
        "ok": False,
        "http_status": 200,
        "model": "step-5",
        "finish_reason": "length",
        "content": "",
        "reasoning_chars": 23853,
        "content_chars": 0,
        "transport": "sse",
        "done_received": True,
        "terminal_state": "confirmed_failure",
        "failure_kind": "reasoning_only_length",
        "usage": {
            "completion_tokens": 32768,
            "completion_tokens_details": {"reasoning_tokens": 32742},
        },
    }


def _candidate_with_proof(attempt_id: str, proof: str, *, statement: str, gaps=None):
    value = candidate(
        "step5",
        f"inference {attempt_id}",
        statement=statement,
        gaps=gaps if gaps is not None else [f"gap {attempt_id}"],
    )
    value["proof_or_counterexample"] = proof
    return candidate_response(
        value,
        transport="sse",
        done_received=True,
        stream_complete=True,
        terminal_state="confirmed",
    )


def test_minimal_a_accepts_stricter_three_request_budget(tmp_path):
    batch = _pilot(tmp_path, step5_limit=3)
    assert batch.step5_limit == 3


def test_minimal_a_rejects_four_request_budget(tmp_path):
    with pytest.raises(ValueError):
        _pilot(tmp_path, step5_limit=4)


def test_three_request_budget_is_rejected_outside_stage_a(tmp_path):
    with pytest.raises(ValueError):
        _pilot(tmp_path, step5_limit=3, stage_plan="ABC")


def test_minimal_a_first_and_revision_use_scoped_instructions(tmp_path):
    batch = _pilot(tmp_path, step5_limit=5)
    gap = json.dumps({"gap_id": "V4_03-step5-1-g1", "description": GAP_DESCRIPTION}, ensure_ascii=False)
    transports = ScriptedTransports(
        batch,
        batch.clock,
        outcomes={
            "V4_03-step5-1": lambda **kwargs: _candidate_with_proof(
                "V4_03-step5-1", "First proof: D=dE+mTheta.", statement="First statement", gaps=[gap]
            )
        },
    )
    first = dispatch_one(batch, legacy_quota(batch), transports)
    second = dispatch_one(batch, legacy_quota(batch), transports)
    assert first is not None and second is not None

    first_packet = prompt_packet(batch, first)
    second_packet = prompt_packet(batch, second)
    expected_revision = REVISION_GOAL.format(first_gap=GAP_DESCRIPTION)
    assert first_packet["goal"] == FIRST_GOAL
    assert first_packet["current_task"] == FIRST_GOAL
    assert second_packet["goal"] == expected_revision
    assert second_packet["current_task"] == expected_revision
    assert second_packet["goal"] != first_packet["goal"]
    assert GAP_DESCRIPTION in second_packet["goal"]
    assert second_packet["own_previous_candidate"]["statement"] == "First statement"


def test_minimal_a_normal_sequence_saves_parent_revision_and_real_diff(tmp_path):
    batch = _pilot(tmp_path, step5_limit=3)
    transports = ScriptedTransports(
        batch,
        batch.clock,
        outcomes={
            "V4_03-step5-1": lambda **kwargs: _candidate_with_proof(
                "V4_03-step5-1", "First proof: D=dE+mTheta.", statement="First statement"
            ),
            "V4_03-step5-2": lambda **kwargs: _candidate_with_proof(
                "V4_03-step5-2", "Second proof: DeltaTheta remains conditional.",
                statement="Second statement",
            ),
        },
    )
    first = dispatch_one(batch, legacy_quota(batch), transports)
    second = dispatch_one(batch, legacy_quota(batch), transports)
    assert first is not None and second is not None
    assert dispatch_one(batch, legacy_quota(batch), transports) is None

    first_receipt = read(batch.path / first["attempt_id"] / "receipt.json")
    second_receipt = read(batch.path / second["attempt_id"] / "receipt.json")
    assert first_receipt["outcome"] == second_receipt["outcome"] == "candidate"
    assert second["parent"] == first["attempt_id"]
    assert second["input_versions"]["own"] == first["attempt_id"]
    assert first_receipt["candidate"]["proof_or_counterexample"] != second_receipt["candidate"]["proof_or_counterexample"]

    raw_second = read(batch.path / second["attempt_id"] / "request.json")["messages"][0]["content"]
    assert raw_second.count('"own_previous_candidate"') == 1
    assert raw_second.count(first_receipt["candidate"]["statement"]) == 1
    assert raw_second.count(first_receipt["candidate"]["proof_or_counterexample"]) == 1
    assert OLD_FULL_GOAL not in raw_second

    diff = "".join(
        difflib.unified_diff(
            first_receipt["candidate"]["proof_or_counterexample"].splitlines(True),
            second_receipt["candidate"]["proof_or_counterexample"].splitlines(True),
            fromfile="first.proof.md",
            tofile="second.proof.md",
        )
    )
    assert "First proof" in diff and "Second proof" in diff
    status = batch.status()
    assert status["pilot"]["stage"] == "a_complete"
    assert status["usage"]["step5_charged"] == 2


def test_minimal_a_truncated_revision_is_not_a_valid_second_draft(tmp_path):
    batch = _pilot(tmp_path, step5_limit=3)
    transports = ScriptedTransports(
        batch,
        batch.clock,
        outcomes={"V4_03-step5-2": _reasoning_only_length},
    )
    first = dispatch_one(batch, legacy_quota(batch), transports)
    second = dispatch_one(batch, legacy_quota(batch), transports)
    assert first is not None and second is not None
    assert first["outcome"] == "candidate"
    assert second["outcome"] == "empty_sse"
    status = batch.status()
    assert status["usage"]["step5_valid_candidates"] == 1
    assert status["pilot"]["stage"] == "a_running"


def test_minimal_a_revision_retry_keeps_valid_first_draft_as_parent(tmp_path):
    batch = _pilot(tmp_path, step5_limit=3)
    gap = json.dumps({"gap_id": "V4_03-step5-1-g1", "description": GAP_DESCRIPTION}, ensure_ascii=False)
    transports = ScriptedTransports(
        batch,
        batch.clock,
        outcomes={
            "V4_03-step5-1": lambda **kwargs: _candidate_with_proof(
                "V4_03-step5-1", "First proof: D=dE+mTheta.", statement="First statement", gaps=[gap]
            ),
            "V4_03-step5-2": _reasoning_only_length,
        },
    )
    first = dispatch_one(batch, legacy_quota(batch), transports)
    second = dispatch_one(batch, legacy_quota(batch), transports)
    third = dispatch_one(batch, legacy_quota(batch), transports)
    assert first is not None and second is not None and third is not None
    assert second["outcome"] == "empty_sse"
    assert third["outcome"] == "candidate"
    assert third["parent"] == first["attempt_id"]
    assert third["input_versions"]["own"] == first["attempt_id"]
    packet = prompt_packet(batch, third)
    revision_goal = REVISION_GOAL.format(first_gap=GAP_DESCRIPTION)
    assert packet["goal"].startswith(RETRY_PREFIX)
    assert revision_goal in packet["goal"]
    assert packet["current_task"] == packet["goal"]
    assert packet["goal"] not in {FIRST_GOAL, REDUCED_GOAL, revision_goal}
    assert third["recovery_change"]["from"] == revision_goal
    assert third["recovery_change"]["to"] == packet["goal"]
    assert packet["own_previous_candidate"]
    assert len(transports.receiver.calls) == 3


def test_old_sequence_replays_truncate_candidate_truncate_reserved(tmp_path):
    batch = _pilot(tmp_path, minimal=False, step5_limit=5, max_technical_retries=2)
    transports = ScriptedTransports(
        batch,
        batch.clock,
        outcomes={
            "V4_03-step5-1": _reasoning_only_length,
            "V4_03-step5-3": _reasoning_only_length,
        },
    )
    rows = [dispatch_one(batch, legacy_quota(batch), transports) for _ in range(4)]
    assert all(row is not None for row in rows)
    assert [row["attempt_id"] for row in rows] == [
        "V4_03-step5-1",
        "V4_03-step5-2",
        "V4_03-step5-3",
        "V4_03-step5-4",
    ]
    assert [row.get("outcome") for row in rows] == ["empty_sse", "candidate", "empty_sse", None]
    assert [row["stage"] for row in rows] == ["done", "done", "done", "reserved"]
    assert sum(bool(row.get("sent")) for row in rows) == 3
    assert len(transports.receiver.calls) == 3
    assert rows[3] is not None
    fourth_packet = prompt_packet(batch, rows[3])
    assert fourth_packet["goal"] == fourth_packet["current_task"] == REDUCED_GOAL
    blockers = batch.status()["current_decision"]["blockers"]
    assert any("pilot_stage_a_limit" in item["blockers"] for item in blockers)

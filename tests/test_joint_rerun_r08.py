from __future__ import annotations

import json

import pytest

from joint_acceptance_helpers import (
    ScriptedTransports,
    dispatch_one,
    legacy_quota,
    make_batch,
    prompt_packet,
)


def _step5_batch(tmp_path, *, batch_id="joint-alpha", reduced_goal=None):
    base = make_batch(tmp_path / "template", batch_id="template")
    tasks = json.loads(json.dumps(base.config["tasks"]))
    for case in tasks:
        if case["id"] == "V4_03" and reduced_goal is not None:
            case["truncation_reduced_goal"] = reduced_goal
    return make_batch(
        tmp_path / "run",
        batch_id=batch_id,
        config_updates={
            "gpt": {"max_tasks": 0, "first_pass_per_problem": 0},
            "tasks": tasks,
        },
    )


def _send_once(batch, outcome):
    quota = legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(
        batch,
        batch.clock,
        quota_provider=lambda: quota,
        outcomes={"V4_03-step5-1": outcome} if callable(outcome) else {},
        default_outcome=outcome,
    )
    row = dispatch_one(batch, quota, transports)
    assert row is not None
    batch.reconcile(abandoned=True)
    return row, batch.path / row["attempt_id"]


@pytest.mark.parametrize("reverse", [False, True])
def test_foreign_wire_same_prompt_stays_unknown(tmp_path, reverse):
    source = _step5_batch(tmp_path / "source", batch_id="joint-beta" if reverse else "joint-alpha")
    target = _step5_batch(tmp_path / "target", batch_id="joint-alpha" if reverse else "joint-beta")
    src, src_run = _send_once(source, "candidate")
    dst, dst_run = _send_once(target, "timeout")
    assert src["dispatch_id"] != dst["dispatch_id"]
    assert target.status()["attempts"][0]["stage"] == "unknown"

    src_wire = src_run / "step5" / f"{src['call_id']}.json"
    dst_wire = dst_run / "step5" / f"{dst['call_id']}.json"
    dst_wire.write_bytes(src_wire.read_bytes())
    target.reconcile(abandoned=True)

    after = target.status()["attempts"][0]
    assert after["stage"] == "unknown"
    assert after.get("outcome") != "candidate"
    assert not (dst_run / "receipt.json").exists()
    assert target.reserve(legacy_quota(target, remaining=20)) is None
    assert list((dst_run / "step5").glob("*.quarantine-*.json"))
    assert (dst_run / "step5" / "wire-conflict.json").is_file()

    from scripts.run_joint_rerun import archive
    import zipfile

    archived = archive(target)
    with zipfile.ZipFile(archived["archive"]) as saved:
        report = json.loads(saved.read("report.json"))
    assert report["usage"]["step5_valid_candidates"] == 0
    assert report["usage"]["step5_charged"] == 1
    assert report["attempts"][0]["stage"] == "unknown"


def test_reasoning_only_length_changes_goal(tmp_path):
    reduced = "Derive only the algebraic identity relating D, E and N-D."
    batch = _step5_batch(tmp_path, reduced_goal=reduced)

    def cutoff(**kwargs):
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
                "completion_tokens": 8192,
                "completion_tokens_details": {"reasoning_tokens": 8186},
            },
        }

    quota = legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(
        batch,
        batch.clock,
        quota_provider=lambda: quota,
        outcomes={"V4_03-step5-1": cutoff},
    )
    first = dispatch_one(batch, quota, transports)
    assert first["outcome"] == "empty_sse"
    assert first["failure_kind"] == "reasoning_only_length"
    assert first["usage"]["completion_tokens"] == 8192

    batch.clock.advance(60)
    second = None
    for _ in range(10):
        row = dispatch_one(batch, quota, transports)
        batch.clock.advance(60)
        if row and row["problem"] == "V4_03":
            second = row
            break
    assert second and second["attempt_id"] == "V4_03-step5-2"
    assert second["task_id"] == first["task_id"]
    old_packet = prompt_packet(batch, first)
    new_packet = prompt_packet(batch, second)
    assert new_packet["task_type"] == "technical_retry"
    assert new_packet["logical_task_id"] == first["task_id"]
    assert new_packet["recovery_change"]["kind"] == "narrowed_subgoal"
    assert new_packet["goal"] == reduced
    assert new_packet["current_task"] == reduced
    assert new_packet["goal"] != old_packet["goal"]


def test_reasoning_only_length_without_reduced_goal_blocks(tmp_path):
    batch = _step5_batch(tmp_path)

    def cutoff(**kwargs):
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
            "usage": {"completion_tokens": 8192},
        }

    quota = legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(
        batch,
        batch.clock,
        quota_provider=lambda: quota,
        outcomes={"V4_03-step5-1": cutoff},
    )
    first = dispatch_one(batch, quota, transports)
    assert first["outcome"] == "empty_sse"
    batch.clock.advance(60)
    later = dispatch_one(batch, quota, transports)
    assert later is None or later["problem"] != "V4_03"
    status = batch.status()
    assert any(
        item["problem"] == "V4_03" and "technical_change_unavailable" in item["blockers"]
        for item in status["current_decision"]["blockers"]
    )
    assert len([row for row in status["attempts"] if row["problem"] == "V4_03"]) == 1


def _unknown_v4_03_second_attempt(batch):
    quota = legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(
        batch, batch.clock, quota_provider=lambda: quota,
        outcomes={"V4_03-step5-2": "timeout"}, default_outcome="candidate",
    )
    for _ in range(10):
        row = dispatch_one(batch, quota, transports)
        batch.reconcile(abandoned=True)
        batch.clock.advance(60)
        if row and row["problem"] == "V4_03" and row["attempt_id"] == "V4_03-step5-2":
            return row, batch.path / row["attempt_id"]
    raise AssertionError("second V4_03 attempt was not dispatched")


def test_same_batch_different_attempt_wire_stays_unknown(tmp_path):
    batch = _step5_batch(tmp_path)
    first, first_run = _send_once(batch, "candidate")
    second, second_run = _unknown_v4_03_second_attempt(batch)
    assert first["dispatch_id"] != second["dispatch_id"]
    source = first_run / "step5" / f"{first['call_id']}.json"
    target = second_run / "step5" / f"{second['call_id']}.json"
    target.write_bytes(source.read_bytes())
    batch.reconcile(abandoned=True)
    after = next(row for row in batch.status()["attempts"] if row["attempt_id"] == second["attempt_id"])
    assert after["stage"] == "unknown"
    assert after.get("outcome") != "candidate"


@pytest.mark.parametrize("mutation", ["parameters", "missing_identity"])
def test_wire_request_or_identity_mismatch_stays_unknown(tmp_path, mutation):
    from rethlas_step5.joint_rerun import read
    from rethlas_step5.ledger import atomic_write_json

    batch = _step5_batch(tmp_path)
    row, run = _send_once(batch, "timeout")
    wire_path = run / "step5" / f"{row['call_id']}.json"
    wire = read(wire_path)
    if mutation == "parameters":
        wire["request"]["max_tokens"] += 1
    else:
        wire.pop("dispatch", None)
    atomic_write_json(wire_path, wire)
    batch.reconcile(abandoned=True)
    after = batch.status()["attempts"][0]
    assert after["stage"] == "unknown"
    assert list(wire_path.parent.glob("*.quarantine-*.json"))


def test_fake_completed_stream_recovers_only_as_technical_failure(tmp_path):
    from joint_acceptance_helpers import candidate, candidate_response
    from rethlas_step5.joint_rerun import read
    from rethlas_step5.ledger import atomic_write_json

    batch = _step5_batch(tmp_path)
    row, run = _send_once(batch, "timeout")
    wire_path = run / "step5" / f"{row['call_id']}.json"
    wire = read(wire_path)
    wire["response"] = candidate_response(
        candidate("step5", "must not be recovered"),
        transport="sse", done_received=False, stream_complete=False,
    )
    atomic_write_json(wire_path, wire)
    batch.reconcile(abandoned=True)
    after = batch.status()["attempts"][0]
    assert after["stage"] == "done"
    assert after["outcome"] == "transport_failure"
    assert after.get("outcome") != "candidate"


def test_bound_reasoning_only_length_wire_recovers_with_diagnostics(tmp_path):
    from rethlas_step5.joint_rerun import read
    from rethlas_step5.ledger import atomic_write_json

    batch = _step5_batch(tmp_path)
    row, run = _send_once(batch, "timeout")
    wire_path = run / "step5" / f"{row['call_id']}.json"
    wire = read(wire_path)
    wire["response"] = {
        "ok": False, "http_status": 200, "model": "step-5", "finish_reason": "length",
        "content": "", "reasoning_chars": 23853, "content_chars": 0,
        "transport": "sse", "done_received": True, "terminal_state": "confirmed_failure",
        "failure_kind": "reasoning_only_length",
        "usage": {"completion_tokens": 8192,
                  "completion_tokens_details": {"reasoning_tokens": 8186}},
    }
    atomic_write_json(wire_path, wire)
    batch.reconcile(abandoned=True)
    after = batch.status()["attempts"][0]
    assert after["stage"] == "done"
    assert after["outcome"] == "empty_sse"
    assert after["failure_kind"] == "reasoning_only_length"
    assert after["usage"]["completion_tokens"] == 8192

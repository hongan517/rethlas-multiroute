from __future__ import annotations

import copy
import hashlib
import json
from datetime import timedelta
from pathlib import Path

import pytest

from joint_acceptance_helpers import (
    FakeClock, ScriptedTransports, candidate, candidate_response, dispatch_one,
    legacy_quota, make_batch, prompt_packet,
)
from rethlas_step5.joint_rerun import Batch, instant, read
from rethlas_step5.ledger import atomic_write_json
from rethlas_step5.multiroute import canonical_hash


def _pilot(tmp_path: Path, *, stage_plan="ABC", clock=None, batch_id="pilot-v4-03", root=None):
    base = make_batch(tmp_path / "template")
    task = copy.deepcopy(base.config["tasks"][0])
    task.update(id="V4_03", step5_max=5, gpt_first_goal="Derive the local energy relation and identify the first E-to-D gap.")
    return make_batch(
        tmp_path / "run", clock=clock, batch_id=batch_id,
        config_updates={
            "scope": "pilot-v4-03",
            "max_workers": 1,
            "gpt": {"max_tasks": 1 if stage_plan == "ABC" else 0,
                    "first_pass_per_problem": 1, "max_followups_per_problem": 0, "max_inflight": 1},
            "step5": {"max_physical_requests": 5, "max_technical_retries_per_task": 2,
                      "max_tokens": 32768},
            "pilot": {"stage_plan": stage_plan},
            "tasks": [task],
        },
    )


def _run_until_idle(batch, transports, limit=12):
    rows = []
    for _ in range(limit):
        row = dispatch_one(batch, legacy_quota(batch), transports)
        if row is None:
            break
        rows.append(row)
    return rows


def test_pilot_runs_step5_a_then_blind_gpt_then_step5_c(tmp_path):
    batch = _pilot(tmp_path)
    transports = ScriptedTransports(batch, batch.clock)

    def cross_check(**kwargs):
        return candidate_response(candidate(
            "step5", "Checked the GPT endpoint condition independently",
            gaps=["endpoint difference remains conditional"],
            handoff_decision="adopt", handoff_location="new_inference",
            gap_id="gap-endpoint", gap_version="v1", premise_version="p1",
        ))

    transports.outcomes["V4_03-step5-3"] = cross_check
    rows = _run_until_idle(batch, transports)
    assert [row["route"] for row in rows] == ["step5", "step5", "gpt", "step5"]
    assert [row["attempt_id"] for row in rows] == [
        "V4_03-step5-1", "V4_03-step5-2", "V4_03-gpt-1", "V4_03-step5-3",
    ]
    assert rows[1]["input_versions"]["own"] == rows[0]["attempt_id"]
    gpt_packet = prompt_packet(batch, rows[2])
    assert "own_previous_candidate" not in gpt_packet
    assert "pending_other_route" not in gpt_packet
    assert "Synthetic" not in gpt_packet["problem"]
    cross_packet = prompt_packet(batch, rows[3])
    assert cross_packet["own_previous_candidate"]
    assert cross_packet["pending_other_route"]["candidate_id"] == rows[2]["attempt_id"]
    assert rows[3]["input_versions"]["other"] == rows[2]["attempt_id"]
    status = batch.status()
    assert status["pilot"]["a_passed"] is True
    assert status["pilot"]["stage"] == "complete"
    assert status["pilot"]["cross_model_check_recorded"] is True
    assert status["usage"]["step5_charged"] == 3
    assert status["usage"]["gpt_tasks"] == 1
    handoff = status["handoffs"][0]
    assert handoff["source_version"] == rows[2]["attempt_id"]
    assert handoff["input_sha256"]
    assert handoff["decision_location"] == "new_inference"
    assert handoff["approved"] is False


def test_pilot_a_failure_never_sends_gpt(tmp_path):
    batch = _pilot(tmp_path)
    transports = ScriptedTransports(batch, batch.clock, default_outcome="empty")
    rows = _run_until_idle(batch, transports, limit=8)
    assert rows
    assert all(row["route"] == "step5" for row in rows)
    assert len(rows) <= 4
    assert not any(call.route == "gpt" for call in transports.receiver.calls)
    assert batch.status()["usage"]["gpt_tasks"] == 0


def test_pilot_stage_a_only_stops_after_two_valid_outputs(tmp_path):
    batch = _pilot(tmp_path, stage_plan="A")
    transports = ScriptedTransports(batch, batch.clock)
    rows = _run_until_idle(batch, transports)
    assert [row["route"] for row in rows] == ["step5", "step5"]
    status = batch.status()
    assert status["pilot"]["stage"] == "a_complete"
    assert status["usage"]["gpt_tasks"] == 0
    assert status["usage"]["step5_charged"] == 2


def test_pilot_gpt_window_allows_dispatch_until_thirty_minute_stop(tmp_path):
    clock = FakeClock()
    clock.now = clock.now + timedelta(hours=2) - timedelta(minutes=50)
    batch = _pilot(tmp_path, clock=clock)
    transports = ScriptedTransports(batch, clock)
    rows = _run_until_idle(batch, transports)
    assert [row["route"] for row in rows] == ["step5", "step5", "gpt", "step5"]
    assert batch.status()["pilot"]["stage"] == "complete"


def test_pilot_gpt_window_blocks_inside_thirty_minute_stop(tmp_path):
    clock = FakeClock()
    clock.now = clock.now + timedelta(hours=2) - timedelta(minutes=20)
    batch = _pilot(tmp_path, clock=clock)
    transports = ScriptedTransports(batch, clock)
    rows = _run_until_idle(batch, transports)
    assert [row["route"] for row in rows] == ["step5", "step5"]
    assert not any(call.route == "gpt" for call in transports.receiver.calls)
    blockers = batch.status()["current_decision"]["blockers"]
    assert any("pilot_gpt_window" in item["blockers"] for item in blockers)


def test_pilot_resume_does_not_refresh_budget_or_duplicate_send(tmp_path):
    batch = _pilot(tmp_path)
    transports = ScriptedTransports(batch, batch.clock)
    first = dispatch_one(batch, legacy_quota(batch), transports)
    before = batch.status()["usage"]
    resumed = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)
    second = dispatch_one(resumed, legacy_quota(resumed), transports)
    assert first["attempt_id"] == "V4_03-step5-1"
    assert second["attempt_id"] == "V4_03-step5-2"
    assert resumed.status()["usage"]["step5_charged"] == before["step5_charged"] + 1
    assert len(transports.receiver.calls) == 2


def test_pilot_crash_after_send_reconciles_without_resending(tmp_path):
    batch = _pilot(tmp_path)
    transports = ScriptedTransports(batch, batch.clock)
    quota = legacy_quota(batch)
    row = batch.reserve(quota)
    deadline = batch.begin(row, quota)
    batch.send(row, deadline, transports.as_dict())
    assert batch.status()["attempts"][0]["stage"] == "sending"
    resumed = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)
    recovery_transports = ScriptedTransports(batch, batch.clock, receiver=transports.receiver)
    result = resumed.run(lambda: legacy_quota(resumed), recovery_transports.as_dict())
    assert result["pilot"]["stage"] == "complete"
    assert len(transports.receiver.for_attempt("V4_03-step5-1")) == 1
    assert result["usage"]["step5_charged"] == 3
    assert result["usage"]["gpt_tasks"] == 1


@pytest.mark.parametrize("update", [
    {"step5": {"max_physical_requests": 6}},
    {"gpt": {"max_tasks": 2}},
    {"max_workers": 2},
    {"gpt": {"max_followups_per_problem": 1}},
])
def test_pilot_rejects_expanded_budgets(tmp_path, update):
    with pytest.raises(ValueError):
        _pilot_with_updates(tmp_path, update)


def _pilot_with_updates(tmp_path, updates):
    base = make_batch(tmp_path / "template")
    task = copy.deepcopy(base.config["tasks"][0])
    task.update(id="V4_03", step5_max=5)
    cfg = {
        "scope": "pilot-v4-03", "max_workers": 1,
        "gpt": {"max_tasks": 1, "first_pass_per_problem": 1,
                "max_followups_per_problem": 0, "max_inflight": 1},
        "step5": {"max_physical_requests": 5, "max_technical_retries_per_task": 2},
        "pilot": {"stage_plan": "ABC"}, "tasks": [task],
    }
    for key, value in updates.items():
        if isinstance(value, dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    return make_batch(tmp_path / "run", config_updates=cfg)


def _old_unknown(tmp_path: Path, batch_id="joint-old", attempt_id="V6_02-step5-2"):
    root = tmp_path / "runs"
    state_path = root / batch_id / "state.json"
    row = {"attempt_id": attempt_id, "dispatch_id": "old-dispatch", "route": "step5",
           "problem": "V6_02", "stage": "unknown", "outcome": None, "call_id": attempt_id,
           "sent": "2026-12-19T10:00:00+00:00", "request_id": "old-request"}
    atomic_write_json(state_path, {"batch_id": batch_id, "step5_quota_pool": "step5-main",
                                   "attempts": [row], "control": "run"})
    return state_path, row


def _exception_record(batch, old_row, *, revoked=False, expires_at=None):
    path = batch.config_path.parent / "capacity-exception.json"
    record = {
        "format": "rethlas-pilot-capacity-exception-v1", "exception_id": "pilot-extra-seat-1",
        "batch_id": batch.id, "old_attempt_id": old_row["attempt_id"],
        "old_status_summary": canonical_hash({
            "batch_id": "joint-old", "attempt_id": old_row["attempt_id"],
            "dispatch_id": old_row["dispatch_id"], "stage": old_row["stage"],
            "outcome": old_row["outcome"], "sent": old_row["sent"], "request_id": old_row["request_id"],
        }),
        "quota_pool": batch.step5_quota_pool, "max_inflight": 1,
        "authorized_by": "offline-test-user", "revoked": revoked,
        "expires_at": expires_at or (batch.clock() + timedelta(hours=1)).isoformat(),
        "config_sha256": batch.config_hash,
    }
    atomic_write_json(path, record)
    return path, record


def test_capacity_exception_adds_only_one_bound_seat(tmp_path):
    _old_unknown(tmp_path)
    batch = _pilot(tmp_path)
    cfg = read(batch.config_path)
    cfg["step5"]["capacity_pool_root"] = str(tmp_path)
    cfg["capacity_exception"] = "capacity-exception.json"
    atomic_write_json(batch.config_path, cfg)
    batch = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)
    _, old_row = _old_unknown(tmp_path)
    path, _ = _exception_record(batch, old_row)
    report = batch.review_joint_capacity()
    assert report["shared_step5_active"] == 1
    assert report["available_slots"] == 1
    assert report["capacity_exception"]["active"] is True
    record = read(path)
    record["revoked"] = True
    atomic_write_json(path, record)
    assert batch.review_joint_capacity()["available_slots"] == 0


def test_capacity_exception_expiry_or_second_unknown_blocks(tmp_path):
    state_path, old_row = _old_unknown(tmp_path)
    batch = _pilot(tmp_path)
    cfg = read(batch.config_path)
    cfg["step5"]["capacity_pool_root"] = str(tmp_path)
    cfg["capacity_exception"] = "capacity-exception.json"
    atomic_write_json(batch.config_path, cfg)
    batch = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)
    path, _ = _exception_record(batch, old_row, expires_at=(batch.clock() - timedelta(seconds=1)).isoformat())
    assert batch.review_joint_capacity()["available_slots"] == 0
    _, _ = _exception_record(batch, old_row)
    state = read(state_path)
    state["attempts"].append({**old_row, "attempt_id": "second-unknown", "dispatch_id": "second-dispatch"})
    atomic_write_json(state_path, state)
    report = batch.review_joint_capacity()
    assert report["shared_step5_active"] == 2
    assert report["available_slots"] == 0
    assert report["capacity_exception"]["active"] is False


def _pilot_with_capacity_exception(tmp_path, *, revoked=False, expires_at=None):
    batch = _pilot(tmp_path, stage_plan="A")
    state_path = batch.root / "joint-old" / "state.json"
    old_row = {
        "attempt_id": "V6_02-step5-2", "dispatch_id": "old-dispatch", "route": "step5",
        "problem": "V6_02", "stage": "unknown", "outcome": None, "call_id": "V6_02-step5-2",
        "sent": "2026-12-19T10:00:00+00:00", "request_id": "old-request",
    }
    atomic_write_json(state_path, {"batch_id": "joint-old", "step5_quota_pool": "step5-main",
                                   "attempts": [old_row], "control": "run"})
    cfg = read(batch.config_path)
    cfg["step5"]["capacity_pool_root"] = str(batch.root)
    cfg["capacity_exception"] = "capacity-exception.json"
    atomic_write_json(batch.config_path, cfg)
    batch = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)
    _exception_record(batch, old_row, revoked=revoked, expires_at=expires_at)
    return batch, state_path, old_row


def test_capacity_exception_final_gate_allows_current_unconsumed_send(tmp_path):
    batch, _, _ = _pilot_with_capacity_exception(tmp_path)
    transports = ScriptedTransports(batch, batch.clock)

    row = dispatch_one(batch, legacy_quota(batch), transports)

    assert row is not None
    assert row["outcome"] == "candidate"
    assert "sent" in row
    assert len(transports.receiver.calls) == 1


def test_capacity_exception_final_gate_rejects_extra_unknown(tmp_path):
    batch, state_path, old_row = _pilot_with_capacity_exception(tmp_path)
    quota = legacy_quota(batch)
    row = batch.reserve(quota)
    assert row is not None and batch.begin(row, quota) is not None
    state = read(state_path)
    state["attempts"].append({**old_row, "attempt_id": "second-unknown", "dispatch_id": "second-dispatch"})
    atomic_write_json(state_path, state)
    transports = ScriptedTransports(batch, batch.clock)

    batch.send(row, instant(batch.status()["deadline"]), transports.as_dict())
    batch.reconcile()

    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "reserved"
    assert saved["last_gate"] == "capacity_exception_invalid"
    assert "sent" not in saved
    assert len(transports.receiver.calls) == 0


def test_capacity_exception_final_gate_rejects_expired_exception(tmp_path):
    batch, _, _ = _pilot_with_capacity_exception(tmp_path)
    quota = legacy_quota(batch)
    row = batch.reserve(quota)
    assert row is not None and batch.begin(row, quota) is not None
    path = batch.config_path.parent / "capacity-exception.json"
    record = read(path)
    record["expires_at"] = (batch.clock() - timedelta(seconds=1)).isoformat()
    atomic_write_json(path, record)
    transports = ScriptedTransports(batch, batch.clock)

    batch.send(row, instant(batch.status()["deadline"]), transports.as_dict())
    batch.reconcile()

    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "reserved"
    assert saved["last_gate"] == "capacity_exception_invalid"
    assert "sent" not in saved
    assert len(transports.receiver.calls) == 0


def test_capacity_exception_final_gate_rejects_revoked_exception(tmp_path):
    batch, _, _ = _pilot_with_capacity_exception(tmp_path)
    quota = legacy_quota(batch)
    row = batch.reserve(quota)
    assert row is not None and batch.begin(row, quota) is not None
    path = batch.config_path.parent / "capacity-exception.json"
    record = read(path)
    record["revoked"] = True
    atomic_write_json(path, record)
    transports = ScriptedTransports(batch, batch.clock)

    batch.send(row, instant(batch.status()["deadline"]), transports.as_dict())
    batch.reconcile()

    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "reserved"
    assert saved["last_gate"] == "capacity_exception_invalid"
    assert "sent" not in saved
    assert len(transports.receiver.calls) == 0


def test_capacity_exception_final_gate_keeps_pending_request_in_capacity_occupancy(tmp_path):
    batch, _, _ = _pilot_with_capacity_exception(tmp_path)
    quota = legacy_quota(batch)
    row = batch.reserve(quota)
    assert row is not None and batch.begin(row, quota) is not None

    report = batch.review_joint_capacity(
        current_state=read(batch.state_path), final_gate_attempt_id=row["attempt_id"]
    )

    assert report["shared_step5_active"] == 2
    assert any(item["attempt_id"] == row["attempt_id"] for item in report["occupants"])
    assert report["capacity_exception"]["active"] is True


def test_capacity_exception_final_gate_does_not_exclude_row_with_sent_record(tmp_path):
    batch, _, _ = _pilot_with_capacity_exception(tmp_path)
    quota = legacy_quota(batch)
    row = batch.reserve(quota)
    assert row is not None and batch.begin(row, quota) is not None

    def mark_sent(state):
        state["attempts"][0]["sent"] = batch.clock().isoformat()

    batch.change(mark_sent)
    report = batch.review_joint_capacity(
        current_state=read(batch.state_path), final_gate_attempt_id=row["attempt_id"]
    )

    assert report["capacity_exception"]["active"] is False
    assert "capacity_exception_invalid" in report["blockers"]


def test_capacity_exception_final_gate_does_not_exclude_consumed_permit(tmp_path):
    batch, _, _ = _pilot_with_capacity_exception(tmp_path)
    quota = legacy_quota(batch)
    row = batch.reserve(quota)
    assert row is not None and batch.begin(row, quota) is not None

    def consume(state):
        state["consumed_permits"].append(row["permit_id"])

    batch.change(consume)
    transports = ScriptedTransports(batch, batch.clock)
    batch.send(row, instant(batch.status()["deadline"]), transports.as_dict())
    batch.reconcile()

    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "reserved"
    assert saved["last_gate"] == "capacity_exception_invalid"
    assert "sent" not in saved
    assert len(transports.receiver.calls) == 0

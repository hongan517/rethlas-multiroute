from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone

import pytest

from joint_acceptance_helpers import ScriptedTransports, dispatch_one, legacy_quota, make_batch, prompt_packet
from scripts import run_joint_rerun as cli


B_GOAL = (
    "请独立解答所附原题。以原题的 Statement、Assumptions、Goal、Available Results 和 Constraints 为准，"
    "保持全部量词。先写出待证命题，再给出可逐步核查的推导或反例，注明所用结果及适用条件。"
    "若不能完成，保留已证部分，指出第一处未证推断。额外假设单列，区分条件结论与原命题。"
    "用中文回答，遵守外层 JSON 格式。"
)


def _stage_b(tmp_path, *, step5_limit=0, step5_retries=0, task_step5_max=0, gpt_limit=1,
             followups=0, max_workers=1, extra_updates=None):
    base = make_batch(tmp_path / "template")
    task = copy.deepcopy(base.config["tasks"][0])
    task.update(id="V4_03", step5_max=task_step5_max, gpt_first_goal=B_GOAL)
    updates = {
        "scope": "pilot-v4-03",
        "max_workers": max_workers,
        "gpt": {
            "max_tasks": gpt_limit,
            "first_pass_per_problem": 1,
            "max_followups_per_problem": followups,
            "max_inflight": 1,
        },
        "step5": {
            "max_physical_requests": step5_limit,
            "max_technical_retries_per_task": step5_retries,
            "max_tokens": 32768,
        },
        "pilot": {"stage_plan": "B"},
        "tasks": [task],
    }
    if extra_updates:
        for key, value in extra_updates.items():
            if isinstance(value, dict) and isinstance(updates.get(key), dict):
                updates[key].update(value)
            else:
                updates[key] = value
    return make_batch(tmp_path / "run", config_updates=updates)


def test_stage_b_accepts_zero_step5_budget_and_single_gpt(tmp_path):
    batch = _stage_b(tmp_path)
    assert batch.pilot_plan == "B"
    assert batch.gpt_limit == 1
    assert batch.step5_limit == 0
    assert batch.step5_limits == {"V4_03": 0}
    assert batch.max_technical_retries == 0


def test_stage_b_dispatches_one_blind_gpt_task_and_stops(tmp_path):
    batch = _stage_b(tmp_path)
    transports = ScriptedTransports(batch, batch.clock)
    row = dispatch_one(batch, legacy_quota(batch), transports)
    assert row is not None
    assert row["route"] == "gpt"
    assert row["task_type"] == "pilot_b_independent"
    assert row["logical_task_id"] == "V4_03-gpt-1"
    packet = prompt_packet(batch, row)
    assert set(packet) == {
        "problem", "references", "goal", "task_type", "route_instruction", "current_task", "logical_task_id"
    }
    assert packet["goal"] == packet["current_task"] == B_GOAL
    assert dispatch_one(batch, legacy_quota(batch), transports) is None
    status = batch.status()
    assert status["pilot"]["stage"] == "b_complete"
    assert status["pilot"]["gpt_valid_candidates"] == 1
    assert status["usage"]["gpt_tasks"] == 1
    assert status["usage"]["step5_reservations"] == 0


def test_stage_b_does_not_retry_invalid_terminal_output(tmp_path):
    batch = _stage_b(tmp_path)
    transports = ScriptedTransports(
        batch, batch.clock, outcomes={"V4_03-gpt-1": "invalid_json"}
    )
    row = dispatch_one(batch, legacy_quota(batch), transports)
    assert row is not None
    assert row["outcome"] == "invalid_candidate"
    assert dispatch_one(batch, legacy_quota(batch), transports) is None
    status = batch.status()
    assert status["pilot"]["stage"] == "b_complete"
    assert status["pilot"]["b_received"] is False
    assert status["usage"]["gpt_tasks"] == 1
    assert status["usage"]["step5_reservations"] == 0


def test_stage_b_missing_receipt_is_not_retried(tmp_path):
    batch = _stage_b(tmp_path)

    class NoReceipt:
        calls = 0

        def gpt(self, row, deadline, prompt, run):
            self.calls += 1
            raise RuntimeError("terminal receipt missing")

        def step5(self, row, deadline):
            raise AssertionError("stage B must not call Step5")

        def as_dict(self):
            return {"gpt": self.gpt, "step5": self.step5}

    transports = NoReceipt()
    quota = legacy_quota(batch)
    row = batch.reserve(quota)
    assert row is not None
    deadline = batch.begin(row, quota)
    assert deadline is not None
    batch.send(row, deadline, transports.as_dict())
    batch.reconcile(abandoned=True)
    assert transports.calls == 1
    assert not (batch.path / row["attempt_id"] / "receipt.json").exists()
    assert batch.reserve(quota) is None
    status = batch.status()
    assert status["attempts"][0]["stage"] == "unknown"
    assert status["pilot"]["stage"] == "b_running"
    assert status["usage"]["gpt_tasks"] == 1
    assert status["usage"]["step5_reservations"] == 0
    assert transports.calls == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"step5_limit": 1},
        {"step5_retries": 1},
        {"task_step5_max": 5},
        {"gpt_limit": 0},
        {"gpt_limit": 2},
        {"followups": 1},
        {"max_workers": 2},
        {"extra_updates": {"capacity_exception": "capacity-exception.json"}},
        {"extra_updates": {"local": {"approval_stores": {"V4_03": {"directory": "old"}}}}},
    ],
)
def test_stage_b_rejects_out_of_scope_configuration(tmp_path, kwargs):
    with pytest.raises(ValueError):
        _stage_b(tmp_path, **kwargs)


def test_live_gpt_freezes_exact_stage_b_stdin_prompt(tmp_path, monkeypatch):
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    run = tmp_path / "run"
    run.mkdir()
    prompt = "独立推导提示\nsecond line"

    class FakeProcess:
        returncode = 0
        command = ["codex"]

        def start(self):
            return self

        def communicate(self, *, input, timeout):
            self.stdin = input
            events = [
                {"type": "thread.started", "thread_id": "fake-thread"},
                {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
                {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}},
            ]
            return ("\n".join(json.dumps(event) for event in events) + "\n").encode("utf-8"), b""

    class FakeBatch:
        config = {"gpt_no_new_tasks": (now + timedelta(minutes=30)).isoformat()}

        def __init__(self):
            self.clock_value = now

        def clock(self):
            return self.clock_value

        def final_gate(self, row, quota):
            return now + timedelta(minutes=40)

        def status(self):
            return {"control": "run"}

    batch = FakeBatch()
    live = cli.Live({"local": {"codex_cutoff_attested": True, "codex_exe": "codex.exe"}}, batch)
    monkeypatch.setattr(live, "authenticated", lambda: True)
    monkeypatch.setattr(live, "observe", lambda: {})
    monkeypatch.setattr(cli, "BoundedProcess", lambda *args, **kwargs: FakeProcess())
    row = {"task_type": "pilot_b_independent"}
    response = live.gpt(row, now + timedelta(minutes=40), prompt, run)
    assert response["metadata"]["thread_id"] == "fake-thread"
    assert (run / "prompt-stdin.txt").read_bytes() == prompt.encode("utf-8")

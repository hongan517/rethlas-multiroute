from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pytest

from joint_acceptance_helpers import (
    FakeClock,
    ScriptedTransports,
    dispatch_one as _dispatch_one,
    empty_response,
    legacy_quota,
    prompt_packet,
)
from rethlas_step5.joint_rerun import Batch, P0_THREE_PROBLEMS, SECTIONS
from rethlas_step5.ledger import atomic_write_json
from rethlas_step5.multiroute import canonical_hash


def dispatch_one(batch, quota, transports):
    return _dispatch_one(batch, quota, transports)


def make_p0_batch(tmp_path, *, updates=None):
    config_dir = tmp_path / "inputs"
    config_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for internal, original in (("V4_02_a", "V4_02.a"), ("V4_04_a", "V4_04.a"), ("V6_04_a", "V6_04.a")):
        problem = config_dir / f"{internal}.md"
        body = f"# Ready input for {original}\n\n" + "\n\n".join(
            f"#### {section}\nSynthetic {original} {section}." for section in SECTIONS
        )
        problem.write_text(body, encoding="utf-8")
        tasks.append({
            "id": internal,
            "original_problem_id": original,
            "input_format": "ready-v1",
            "step5_max": 2,
            "gpt_first_goal": "Synthetic independent goal.",
            "problem": problem.name,
            "references": [],
            "problem_sha256": hashlib.sha256(problem.read_bytes()).hexdigest(),
        })
    config = {
        "scope": "p0-three-incremental",
        "hard_dispatch_stop": "2026-12-21T16:00:00+08:00",
        "gpt_no_new_tasks": "2026-12-21T15:00:00+08:00",
        "max_workers": 1,
        "joint_mode": True,
        "local": {
            "rerun_ready": False,
            "codex_cutoff_attested": False,
            "step5_wrapper_attested": False,
            "artifact_sha256": {"step5_script": "a" * 64},
        },
        "gpt": {
            "max_tasks": 0,
            "first_pass_per_problem": 0,
            "max_followups_per_problem": 0,
            "max_inflight": 1,
            "pause_at_percent_remaining": 20,
        },
        "step5": {
            "max_physical_requests": 6,
            "max_technical_retries_per_task": 1,
            "max_tokens": 32768,
            "quota_pool": "step5-main",
            "capacity_roots": [],
        },
        "tasks": tasks,
    }
    if updates:
        for key, value in updates.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key].update(value)
            else:
                config[key] = value
    config_path = config_dir / "plan.json"
    atomic_write_json(config_path, config)
    record = {
        "format": "rethlas-batch-authorization-v1",
        "batch_id": "p0-test",
        "user_confirmed": True,
        "authorized_by": "offline-test",
        "config_sha256": canonical_hash(config),
        "absolute_cutoff": config["hard_dispatch_stop"],
        "gpt_no_new_tasks": config["gpt_no_new_tasks"],
        "budgets": {"gpt": 0, "step5": 6, "step5_by_problem": P0_THREE_PROBLEMS},
        "scope": "p0-three-incremental",
        "wrapper_sha256": "a" * 64,
    }
    auth = config_dir / "authorization.json"
    atomic_write_json(auth, record)
    config["batch_authorization"] = "authorization.json"
    atomic_write_json(config_path, config)
    record["config_sha256"] = canonical_hash(config)
    atomic_write_json(auth, record)
    clock = FakeClock(datetime(2026, 12, 21, 6, tzinfo=timezone.utc))
    return Batch(config_path, tmp_path / "runs", "p0-test", "dry", clock)


def seed_two_seat_pool(batch):
    state_path = batch.root / "seed-valid" / "state.json"
    atomic_write_json(state_path, {
        "batch_id": "seed-valid",
        "step5_quota_pool": "step5-main",
        "attempts": [{
            "attempt_id": "seed-step5-1",
            "route": "step5",
            "problem": "seed",
            "stage": "done",
            "outcome": "candidate",
            "finished": batch.clock().isoformat(),
        }],
    })


def test_p0_scope_exact_order_budgets_and_gpt_zero(tmp_path):
    batch = make_p0_batch(tmp_path)
    status = batch.status()
    assert status["problems"] == list(P0_THREE_PROBLEMS)
    assert status["usage"]["limits"] == {
        "gpt": 0, "step5": 6, "step5_by_problem": P0_THREE_PROBLEMS,
    }
    decision = batch.dispatch_decision(status)
    assert [job["problem"] for job in decision["jobs"]] == list(P0_THREE_PROBLEMS)
    assert all(job["route"] == "step5" for job in decision["jobs"])


def test_p0_first_passes_are_ordered_and_use_only_their_ready_input(tmp_path):
    batch = make_p0_batch(tmp_path)
    transports = ScriptedTransports(batch, batch.clock)
    quota = legacy_quota(batch)
    rows = [dispatch_one(batch, quota, transports) for _ in range(3)]
    assert [row["problem"] for row in rows] == list(P0_THREE_PROBLEMS)
    assert [row["max_tokens"] for row in rows] == [32768, 32768, 32768]
    assert [row["task_type"] for row in rows] == ["p0_independent_first"] * 3
    for row in rows:
        packet = prompt_packet(batch, row)
        assert packet["problem_id"] == row["problem"]
        assert packet["original_problem_id"] == row["problem"].replace("_a", ".a")
        assert packet["problem_sha256"] == batch.cases[row["problem"]]["problem_sha256"]
        assert f"Ready input for {packet['original_problem_id']}" in packet["problem"]
        assert "previous_candidate" not in packet
        assert "retry_of" not in packet
        for other in P0_THREE_PROBLEMS:
            if other != row["problem"]:
                assert other not in packet["problem"]
    assert batch.status()["usage"]["gpt_tasks"] == 0
    assert batch.status()["usage"]["step5_charged"] == 3
    assert dispatch_one(batch, quota, transports) is None
    assert batch.status()["state"] == "finished"


def test_p0_length_retry_waits_for_all_first_passes_and_uses_65536(tmp_path):
    batch = make_p0_batch(tmp_path)

    def length_without_candidate(**kwargs):
        return empty_response(finish_reason="length")

    transports = ScriptedTransports(
        batch, batch.clock, outcomes={"V4_02_a-step5-1": length_without_candidate},
    )
    quota = legacy_quota(batch)
    first = dispatch_one(batch, quota, transports)
    assert first["problem"] == "V4_02_a" and first["finish_reason"] == "length"
    second = dispatch_one(batch, quota, transports)
    third = dispatch_one(batch, quota, transports)
    assert [second["problem"], third["problem"]] == ["V4_04_a", "V6_04_a"]
    retry = dispatch_one(batch, quota, transports)
    assert retry["problem"] == "V4_02_a"
    assert retry["task_type"] == "p0_length_retry"
    assert retry["max_tokens"] == 65536
    assert retry["retry_of"] == "V4_02_a-step5-1"
    packet = prompt_packet(batch, retry)
    assert packet["retry_of"] == "V4_02_a-step5-1"
    assert packet["problem_sha256"] == batch.cases["V4_02_a"]["problem_sha256"]
    assert dispatch_one(batch, quota, transports) is None
    assert batch.status()["usage"]["step5_charged"] == 4
    assert batch.status()["usage"]["gpt_tasks"] == 0


def test_p0_non_length_failure_is_not_retried(tmp_path):
    batch = make_p0_batch(tmp_path)
    transports = ScriptedTransports(
        batch, batch.clock, outcomes={"V4_02_a-step5-1": "invalid_json"},
    )
    quota = legacy_quota(batch)
    dispatch_one(batch, quota, transports)
    dispatch_one(batch, quota, transports)
    dispatch_one(batch, quota, transports)
    assert dispatch_one(batch, quota, transports) is None
    rows = batch.status()["attempts"]
    assert len([row for row in rows if row["problem"] == "V4_02_a"]) == 1
    assert rows[0]["outcome"] != "candidate"


def test_p0_unknown_is_not_retransmitted_and_other_first_passes_continue(tmp_path):
    batch = make_p0_batch(tmp_path)
    seed_two_seat_pool(batch)
    transports = ScriptedTransports(
        batch, batch.clock, outcomes={"V4_02_a-step5-1": "timeout"},
    )
    quota = legacy_quota(batch)
    unknown = dispatch_one(batch, quota, transports)
    batch.reconcile(abandoned=True)
    unknown = batch.status()["attempts"][0]
    assert unknown["problem"] == "V4_02_a" and unknown["stage"] == "unknown"
    second = dispatch_one(batch, quota, transports)
    third = dispatch_one(batch, quota, transports)
    assert [second["problem"], third["problem"]] == ["V4_04_a", "V6_04_a"]
    assert dispatch_one(batch, quota, transports) is None
    rows = batch.status()["attempts"]
    assert len([row for row in rows if row["problem"] == "V4_02_a"]) == 1
    assert batch.status()["state"] == "reconciliation_required"
    assert batch.status()["usage"]["step5_charged"] == 3
    assert batch.status()["usage"]["gpt_tasks"] == 0


@pytest.mark.parametrize("updates", [
    {"gpt": {"max_tasks": 1}},
    {"step5": {"max_physical_requests": 7}},
    {"step5": {"max_tokens": 65536}},
    {"max_workers": 2},
])
def test_p0_scope_rejects_out_of_envelope_configuration(tmp_path, updates):
    with pytest.raises(ValueError, match="scope|budget|concurrency|authorized"):
        make_p0_batch(tmp_path, updates=updates)

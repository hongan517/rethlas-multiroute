"""R07 regressions for final GPT quota samples and cross-batch receipt identity."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from unittest import TestCase

import pytest

from joint_acceptance_helpers import dispatch_one, legacy_quota, make_batch, monitor_quota
from rethlas_step5.joint_rerun import NotSent, instant
from scripts.run_joint_rerun import Live


@pytest.mark.parametrize("empty", [{}, None])
def test_gpt_missing_final_sample(tmp_path, empty):
    batch = make_batch(tmp_path)
    sample = monitor_quota(batch)
    row = batch.reserve(sample)
    assert row["route"] == "gpt" and batch.begin(row, sample)
    batch.clock.advance(75)
    with TestCase().assertRaises(NotSent):
        batch.final_gate(row, empty)
    assert "sent" not in batch.status()["attempts"][0]
    assert batch.status()["quota_consumed_query_ids"] == []


def test_step5_final_gate_does_not_consume_or_erase_gpt_sample(tmp_path):
    batch = make_batch(tmp_path)
    gpt_sample = monitor_quota(batch)
    row = batch.reserve(gpt_sample)
    assert row["route"] == "gpt"
    other = make_batch(tmp_path / "other", batch_id="joint-step-only",
                       config_updates={"gpt": {"max_tasks": 0, "first_pass_per_problem": 0}})
    sample = monitor_quota(other)
    step_row = other.reserve(sample)
    assert step_row["route"] == "step5"
    assert other.begin(step_row, sample)
    other.final_gate(step_row, {})
    assert other.status()["quota_consumed_query_ids"] == []
    assert batch.status()["quota_consumed_query_ids"] == []


@pytest.mark.parametrize("failure", ["timeout", "process_error", "parse_error"])
def test_live_gpt_probe_failure_never_launches_model(tmp_path, monkeypatch, failure):
    batch = make_batch(tmp_path)
    sample = monitor_quota(batch)
    row = batch.reserve(sample)
    assert batch.begin(row, sample)
    batch.clock.advance(1)
    launches = []
    quota_script = Path(__file__).resolve().parents[1] / "scripts" / "hermes_quota_monitor.py"

    def fake_run(args, **kwargs):
        if args[1:3] == ["login", "status"]:
            return subprocess.CompletedProcess(args, 0, b"logged in using chatgpt", b"")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 20)
        if failure == "process_error":
            return subprocess.CompletedProcess(args, 7, b"", b"probe failed")
        return subprocess.CompletedProcess(args, 0, b"not-json", b"")

    def forbidden_process(*args, **kwargs):
        launches.append(args[0] if args else kwargs.get("args"))
        raise AssertionError("model process must not start")

    cfg = {"local": {"codex_cutoff_attested": True, "codex_exe": "forbidden",
                     "quota_probe_kind": "hermes_monitor", "quota_script": str(quota_script),
                     "artifact_sha256": {"quota_script": hashlib.sha256(quota_script.read_bytes()).hexdigest(),
                                         "codex_exe": "a" * 64}}}
    live = Live(cfg, batch)
    monkeypatch.setattr("scripts.run_joint_rerun.subprocess.run", fake_run)
    monkeypatch.setattr("scripts.run_joint_rerun.BoundedProcess", forbidden_process)
    with pytest.raises(NotSent):
        live.gpt(row, instant(batch.status()["deadline"]), "synthetic prompt", batch.path / row["attempt_id"])
    assert launches == []
    assert "sent" not in batch.status()["attempts"][0]
    assert batch.status()["quota_consumed_query_ids"] == []


@pytest.mark.parametrize("reverse", [False, True])
def test_foreign_same_attempt_receipt_stays_unknown(tmp_path, reverse):
    source = make_batch(tmp_path / "source", batch_id="joint-beta" if reverse else "joint-alpha")
    target = make_batch(tmp_path / "target", batch_id="joint-alpha" if reverse else "joint-beta")
    quota = legacy_quota(source, remaining=20)
    transports = __import__("joint_acceptance_helpers").ScriptedTransports(
        source, source.clock, quota_provider=lambda: quota
    )
    sent = dispatch_one(source, quota, transports)
    assert sent["stage"] == "done"
    quota = legacy_quota(target, remaining=20)
    dst = target.reserve(quota)
    assert dst["route"] == sent["route"]
    assert dst["attempt_id"] == sent["attempt_id"]
    assert dst["prompt_sha256"] == sent["prompt_sha256"]
    assert target.begin(dst, quota)
    target.final_gate(dst, {})
    raw = (source.path / sent["attempt_id"] / "receipt.json").read_bytes()
    (target.path / dst["attempt_id"] / "receipt.json").write_bytes(raw)
    target.reconcile(abandoned=True)
    assert target.status()["attempts"][0]["stage"] == "unknown"
    assert target.status()["attempts"][0].get("outcome") != "candidate"
    before = len(target.status()["attempts"])
    assert target.reserve(legacy_quota(target, remaining=20)) is None
    assert len(target.status()["attempts"]) == before


def test_dispatch_identity_is_unique_and_persisted_before_transport(tmp_path):
    from joint_acceptance_helpers import ScriptedTransports

    left = make_batch(tmp_path / "left", batch_id="joint-left")
    right = make_batch(tmp_path / "right", batch_id="joint-right")
    rows = []
    for batch in (left, right):
        quota = legacy_quota(batch, remaining=20)
        transports = ScriptedTransports(batch, batch.clock, quota_provider=lambda: quota)
        rows.append(dispatch_one(batch, quota, transports))
    assert rows[0]["attempt_id"] == rows[1]["attempt_id"]
    assert rows[0]["dispatch_id"] != rows[1]["dispatch_id"]
    for batch, row in zip((left, right), rows):
        receipt = json.loads((batch.path / row["attempt_id"] / "receipt.json").read_text(encoding="utf-8"))
        dispatch = json.loads((batch.path / row["attempt_id"] / "dispatch.json").read_text(encoding="utf-8"))
        assert receipt["dispatch_id"] == row["dispatch_id"]
        assert receipt["batch_id"] == batch.id
        assert dispatch["dispatch_id"] == row["dispatch_id"]
        assert dispatch["permit_id"] == row["permit_id"]
        assert dispatch["config_sha256"] == batch.config_hash


def test_wire_recovery_requires_pre_send_dispatch_identity(tmp_path):
    from joint_acceptance_helpers import candidate, candidate_response
    from rethlas_step5.ledger import atomic_write_json
    from rethlas_step5.joint_rerun import read

    batch = make_batch(tmp_path, config_updates={"gpt": {"max_tasks": 0, "first_pass_per_problem": 0}})
    row = batch.reserve(None)
    assert row is not None and row["route"] == "step5"
    deadline = batch.begin(row, None)
    assert deadline is not None
    from rethlas_step5.multiroute import canonical_hash
    assert canonical_hash(read(batch.path / row["attempt_id"] / "request.json")) == row["prompt_sha256"]

    class BrokenClient:
        def request(self, messages, max_tokens):
            raise TimeoutError("synthetic lost terminal response")

    batch.send(row, deadline, {"step5": lambda row, deadline: BrokenClient()})
    assert batch.status()["attempts"][0]["stage"] == "sending"
    run = batch.path / row["attempt_id"]
    wire_path = run / "step5" / f"{row['call_id']}.json"
    wire = read(wire_path)
    wire["response"] = candidate_response(
        candidate("step5", "recovered synthetic candidate"),
        transport="sse", done_received=True, stream_complete=True,
    )
    atomic_write_json(wire_path, wire)
    batch.reconcile(abandoned=True)
    recovered = batch.status()["attempts"][0]
    assert recovered["stage"] == "done"
    assert recovered["dispatch_id"] == row["dispatch_id"]
    receipt = read(run / "receipt.json")
    assert receipt["dispatch_id"] == row["dispatch_id"]
    assert receipt.get("response_metadata", {}).get("recovered_transport_receipt") is True, receipt

    dispatch_path = run / "dispatch.json"
    dispatch = read(dispatch_path)
    dispatch["dispatch_id"] = "foreign-dispatch"
    atomic_write_json(dispatch_path, dispatch)
    with pytest.raises(ValueError, match="dispatch_id"):
        batch.recover_step5(recovered, run / "receipt.json")


def test_duplicate_and_conflicting_receipt_arrivals_are_isolated(tmp_path):
    from joint_acceptance_helpers import ScriptedTransports, write_receipt

    batch = make_batch(tmp_path)
    quota = legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(batch, batch.clock, quota_provider=lambda: quota)
    row = dispatch_one(batch, quota, transports)
    assert row["stage"] == "done"
    path = batch.path / row["attempt_id"] / "receipt.json"
    original = path.read_bytes()
    batch.reconcile()
    assert path.read_bytes() == original
    payload = json.loads(original)
    payload["candidate"]["new_inference"] = "conflicting second arrival"
    path.write_text(json.dumps(payload), encoding="utf-8")
    batch.reconcile()
    status = batch.status()
    assert status["attempts"][0]["stage"] == "done"
    assert status["attempts"][0]["outcome"] == "candidate"
    assert status["attempts"][0]["receipt_conflict"]
    assert list(path.parent.glob("receipt.quarantine-*.json"))


def test_new_batch_requires_explicit_independent_authorization(tmp_path):
    from rethlas_step5.joint_rerun import Batch
    from rethlas_step5.ledger import atomic_write_json
    from rethlas_step5.multiroute import canonical_hash

    base = make_batch(tmp_path, batch_id="joint-future")
    config = json.loads(base.config_path.read_text(encoding="utf-8"))
    config["hard_dispatch_stop"] = "2026-12-21T08:00:00+08:00"
    config["gpt_no_new_tasks"] = "2026-12-21T07:30:00+08:00"
    config["local"]["artifact_sha256"] = {"step5_script": "b" * 64}
    atomic_write_json(base.config_path, config)
    with pytest.raises(ValueError, match="authorization|authorized"):
        Batch(base.config_path, base.root, base.id, "dry", base.clock)

    record = {
        "format": "rethlas-batch-authorization-v1", "batch_id": base.id, "user_confirmed": True,
        "authorized_by": "offline-test", "config_sha256": canonical_hash(config),
        "absolute_cutoff": config["hard_dispatch_stop"], "gpt_no_new_tasks": config["gpt_no_new_tasks"],
        "budgets": {"gpt": 10, "step5": 92, "step5_by_problem": __import__("rethlas_step5.joint_rerun", fromlist=["PROBLEMS"]).PROBLEMS},
        "wrapper_sha256": "b" * 64,
    }
    atomic_write_json(base.config_path.parent / "authorization.json", record)
    config["batch_authorization"] = "authorization.json"
    atomic_write_json(base.config_path, config)
    record["config_sha256"] = canonical_hash(config)
    atomic_write_json(base.config_path.parent / "authorization.json", record)
    authorized = Batch(base.config_path, base.root, base.id, "dry", base.clock)
    assert authorized.status()["deadline"] == "2026-12-21T00:00:00+00:00"
    assert authorized.status()["batch_authorization"]["wrapper_sha256"] == "b" * 64

    record["user_confirmed"] = False
    atomic_write_json(base.config_path.parent / "authorization.json", record)
    with pytest.raises(ValueError, match="confirmation|authorized"):
        Batch(base.config_path, base.root, base.id, "dry", base.clock)


def test_old_batch_keeps_original_cutoff_without_new_authorization(tmp_path):
    batch = make_batch(tmp_path, batch_id="joint-old")
    assert batch.status()["deadline"] == "2026-12-20T00:00:00+00:00"


def test_truncated_retry_narrows_subgoal_and_keeps_logical_task(tmp_path):
    from joint_acceptance_helpers import ScriptedTransports, prompt_packet

    base = make_batch(tmp_path / "template")
    tasks = json.loads(json.dumps(base.config["tasks"]))
    for case in tasks:
        if case["id"] == "V4_03":
            case["truncation_reduced_goal"] = "Prove only the first incomplete inference."
    batch = make_batch(tmp_path / "run", config_updates={
        "gpt": {"max_tasks": 0, "first_pass_per_problem": 0},
        "tasks": tasks,
    })
    quota = legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(batch, batch.clock, quota_provider=lambda: quota,
                                    outcomes={"V4_03-step5-1": "truncated"})
    first = dispatch_one(batch, quota, transports)
    assert first["outcome"] == "truncated"
    batch.clock.advance(1)
    second = None
    for _ in range(5):
        second = dispatch_one(batch, quota, transports)
        batch.clock.advance(1)
        if second and second["attempt_id"] == "V4_03-step5-2":
            break
    assert second and second["attempt_id"] == "V4_03-step5-2"
    assert second["task_id"] == first["task_id"]
    first_packet = prompt_packet(batch, first)
    second_packet = prompt_packet(batch, second)
    assert second_packet["task_type"] == "technical_retry"
    assert second_packet["logical_task_id"] == first["task_id"]
    assert second_packet["recovery_change"]["kind"] == "narrowed_subgoal"
    assert second_packet["goal"] != first_packet["goal"]


def test_reconciliation_check_advances_from_each_unresolved_request(tmp_path):
    batch = make_batch(tmp_path, config_updates={"gpt": {"max_tasks": 0, "first_pass_per_problem": 0}})
    quota = legacy_quota(batch, remaining=20)
    row = batch.reserve(quota)
    assert batch.begin(row, quota)
    batch.final_gate(row, {})
    batch.reconcile(abandoned=True)
    first = batch.status()["reconciliation_next_check"]
    assert first == "2026-12-19T22:00:30+00:00"
    batch.clock.advance(30)
    batch.reconcile(abandoned=True)
    assert batch.status()["reconciliation_next_check"] == "2026-12-19T22:01:00+00:00"


def test_wait_loop_uses_future_checks_and_pause_is_responsive(tmp_path):
    from joint_acceptance_helpers import ScriptedTransports

    batch = make_batch(tmp_path)
    low = lambda: legacy_quota(batch, remaining=20)
    seed = ScriptedTransports(batch, batch.clock, quota_provider=low,
                              outcomes={"V4_03-step5-1": "timeout"})
    unknown = dispatch_one(batch, low(), seed)
    batch.reconcile(abandoned=True)
    probes = []
    sleeps = []

    def observe():
        probes.append(batch.clock())
        return legacy_quota(batch, remaining=20)

    def sleep(seconds):
        sleeps.append((batch.clock(), seconds))
        batch.clock.advance(seconds)
        if len(sleeps) == 2:
            batch.control("pause")

    batch.sleep = sleep
    transports = ScriptedTransports(batch, batch.clock, quota_provider=observe)
    result = batch.run(observe, transports.as_dict(), wait_quota=True)
    assert result["control"] == "pause"
    assert len(sleeps) == 2
    assert all(seconds >= 30 for _, seconds in sleeps)
    assert len(probes) <= 4
    assert not [call for call in transports.receiver.calls if call.route == "gpt"]
    assert next(row for row in result["attempts"] if row["attempt_id"] == unknown["attempt_id"])["stage"] == "unknown"


def test_one_hour_wait_has_bounded_probes_and_no_decision_spam(tmp_path):
    from joint_acceptance_helpers import ScriptedTransports

    batch = make_batch(tmp_path)
    low = lambda: legacy_quota(batch, remaining=20)
    seed = ScriptedTransports(batch, batch.clock, quota_provider=low,
                              outcomes={"V4_03-step5-1": "timeout"})
    dispatch_one(batch, low(), seed)
    batch.reconcile(abandoned=True)
    probes = []
    sleeps = []

    def observe():
        probes.append(batch.clock())
        return low()

    def sleep(seconds):
        sleeps.append(seconds)
        remaining = 3600 - sum(sleeps[:-1])
        batch.clock.advance(min(seconds, remaining))
        if sum(sleeps) >= 3600:
            batch.control("pause")

    batch.sleep = sleep
    transports = ScriptedTransports(batch, batch.clock, quota_provider=observe)
    result = batch.run(observe, transports.as_dict(), wait_quota=True)
    assert result["control"] == "pause"
    assert len(sleeps) == 120
    assert set(sleeps) == {30.0}
    assert len(probes) <= 122
    assert len(result["decisions"]) <= 4
    assert not [call for call in transports.receiver.calls if call.route == "gpt"]


def test_rate_limit_backoff_is_persistent_and_wakes_at_due_time(tmp_path):
    from joint_acceptance_helpers import ScriptedTransports, candidate_response, candidate

    batch = make_batch(tmp_path, config_updates={"gpt": {"max_tasks": 0, "first_pass_per_problem": 0}})
    quota = legacy_quota(batch, remaining=20)

    def limited(**kwargs):
        return candidate_response(candidate("step5", "unused"), ok=False, http_status=429,
                                  finish_reason=None, error="rate limited", retry_after_seconds=45)

    transports = ScriptedTransports(batch, batch.clock, quota_provider=lambda: quota,
                                    outcomes={"V4_03-step5-1": limited})
    first = dispatch_one(batch, quota, transports)
    assert first["outcome"] == "rate_limited"
    saved = next(row for row in batch.status()["attempts"] if row["attempt_id"] == first["attempt_id"])
    assert saved["retry_not_before"] == "2026-12-19T22:00:45+00:00"
    batch.change(lambda state: state["blocked_problems"].update({key: "test_scope" for key in batch.cases if key != "V4_03"}))
    restarted = type(batch)(batch.config_path, batch.root, batch.id, batch.mode, batch.clock)
    assert restarted.reserve(quota) is None
    restarted.clock.advance(45)
    retry = restarted.reserve(quota)
    assert retry and retry["attempt_id"] == "V4_03-step5-2"
    assert retry["task_id"] == first["task_id"]


def test_blind_review_excludes_own_and_handoff_context(tmp_path):
    import json
    from rethlas_step5.joint_rerun import make_prompt

    batch = make_batch(tmp_path)
    prompt = make_prompt(
        batch.config_path,
        batch.cases["V4_03"],
        "step5",
        {"source_id": "peer", "new_inference": "peer prior"},
        {"new_inference": "own prior"},
        task_type="blind_review",
    )
    packet = json.loads(prompt.split("\n", 1)[1])
    assert packet["task_type"] == "blind_review"
    assert "own_previous_candidate" not in packet
    assert "pending_other_route" not in packet


def test_repeated_truncation_without_new_change_blocks_retry(tmp_path):
    from joint_acceptance_helpers import ScriptedTransports, dispatch_one

    base = make_batch(tmp_path / "template")
    tasks = base.config["tasks"]
    for case in tasks:
        if case["id"] == "V4_03":
            case["truncation_reduced_goal"] = "Prove only the first incomplete inference."
    batch = make_batch(tmp_path / "run", config_updates={
        "gpt": {"max_tasks": 0, "first_pass_per_problem": 0}, "tasks": tasks,
    })
    batch.change(lambda state: state["blocked_problems"].update(
        {key: "isolated" for key in batch.cases if key != "V4_03"}))
    quota = legacy_quota(batch, remaining=80)
    transports = ScriptedTransports(
        batch,
        batch.clock,
        quota_provider=lambda: quota,
        outcomes={"V4_03-step5-1": "truncated", "V4_03-step5-2": "truncated"},
    )
    first = dispatch_one(batch, quota, transports)
    assert first and first["outcome"] == "truncated"
    batch.clock.advance(1)
    second = dispatch_one(batch, quota, transports)
    assert second and second["outcome"] == "truncated"
    batch.clock.advance(1)
    assert batch.reserve(quota) is None
    assert batch.status()["state"] == "technical_blocked"


def test_revision_retains_own_context(tmp_path):
    from joint_acceptance_helpers import ScriptedTransports, prompt_packet

    batch = make_batch(tmp_path)
    quota = lambda: legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(batch, batch.clock, quota_provider=quota)
    rows = []
    for _ in range(10):
        rows.append(dispatch_one(batch, quota(), transports))
        batch.clock.advance(1)
    revisions = [row for row in rows if row and row.get("parent")]
    assert revisions
    for row in revisions:
        assert prompt_packet(batch, row).get("own_previous_candidate")

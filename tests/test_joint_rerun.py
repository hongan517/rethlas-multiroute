import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from rethlas_step5.joint_rerun import Batch, PROBLEMS, SCOPE_LIMITS, SECTIONS, instant, read
from rethlas_step5.ledger import atomic_write_json
from rethlas_step5.multiroute import canonical_hash
from rethlas_step5.multiroute_audit import ExternalActionAudit, external_action_sentinel
from scripts.run_joint_rerun import Live, archive, main, preflight, quota_diagnostic, synthetic


ROOT = Path(__file__).resolve().parents[1]


def monitor_sample(now, **changes):
    sample = {
        "source": "hermes_monitor",
        "batch_id": "joint-test",
        "query_id": "query-0001",
        "observed": now.isoformat(),
        "observed_kind": "local_query_receipt",
        "platform_sample_time_known": False,
        "platform_sample_at": None,
        "request_started_at": (now - timedelta(milliseconds=200)).isoformat(),
        "response_received_at": now.isoformat(),
        "duration_ms": 200,
        "codex_exe_sha256": "a" * 64,
        "read_status": "ok",
        "quota_bucket": "codex",
        "primary_window_minutes": 300,
        "weekly_window_minutes": 10080,
        "ordinary_usage_allowed": True,
        "remaining": 21,
        "primary_reset": (now + timedelta(hours=1)).isoformat(),
        "weekly_remaining": 60,
        "weekly_reset": (now + timedelta(days=6)).isoformat(),
    }
    sample.update(changes)
    return sample


@pytest.fixture
def setup(tmp_path):
    config_dir = tmp_path / "inputs"
    config_dir.mkdir()
    clock = [datetime(2026, 12, 19, 22, tzinfo=timezone.utc)]
    body = "\n".join(f"## {section}\nPublic dummy input." for section in SECTIONS)
    path = config_dir / "problem.md"
    path.write_text(body, encoding="utf-8")
    config = config_dir / "plan.json"
    atomic_write_json(config, {
        "hard_dispatch_stop": "2026-12-20T08:00:00+08:00",
        "gpt_no_new_tasks": "2026-12-20T07:30:00+08:00",
        "local": {"rerun_ready": False, "codex_cutoff_attested": False, "step5_wrapper_attested": False},
        "tasks": [{"id": problem, "step5_max": budget, "gpt_first_goal": "Public dummy goal.",
                   "problem": "problem.md", "references": [],
                   "problem_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for problem, budget in PROBLEMS.items()],
    })
    batch = Batch(config, tmp_path / "runs", "joint-test", "dry", lambda: clock[0])
    return batch, clock


@pytest.mark.parametrize("quota_mode", ["low", "source_failure", "forbidden"])
def test_live_preflight_distinguishes_waiting_quota_from_engineering_failure(setup, monkeypatch, quota_mode):
    batch, clock = setup
    config = read(batch.config_path)
    head = "a" * 40
    artifact = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    step5_script = ROOT / "external" / "step5_request.ps1"
    step5_core = ROOT / "scripts" / "step5_request_core.ps1"
    receipt_path = batch.config_path.parent / "release.json"
    config["local"] = {
        "commit": head,
        "release_receipt": str(receipt_path),
        "rerun_ready": True,
        "codex_cutoff_attested": True,
        "step5_wrapper_attested": True,
        "codex_exe": sys.executable,
        "quota_script": sys.executable,
        "step5_script": str(step5_script),
        "step5_core_script": str(step5_core),
        "artifact_sha256": {"codex_exe": artifact, "quota_script": artifact,
                            "step5_script": hashlib.sha256(step5_script.read_bytes()).hexdigest(),
                            "step5_core_script": hashlib.sha256(step5_core.read_bytes()).hexdigest()},
    }
    atomic_write_json(batch.config_path, config)
    atomic_write_json(receipt_path, {
        "head": head,
        "offline_acceptance": "passed",
        "rerun_ready": True,
        "config_sha256": hashlib.sha256(batch.config_path.read_bytes()).hexdigest(),
        "artifact_sha256": config["local"]["artifact_sha256"],
    })
    batch = Batch(batch.config_path, batch.root, "joint-test", "dry", lambda: clock[0])

    def git_run(args, **kwargs):
        if args[:3] == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args, 0, head + "\n", "")
        if args[:3] == ["git", "status", "--porcelain"]:
            return subprocess.CompletedProcess(args, 0, "", "")
        raise AssertionError(args)

    class FakeLive:
        def __init__(self, cfg, batch=None):
            self.batch = batch
            if quota_mode == "low":
                self.last_diagnostic = {"status": "quota_insufficient", "reason": "primary_at_or_below_20"}
            elif quota_mode == "forbidden":
                self.last_diagnostic = {"status": "quota_insufficient", "reason": "ordinary_usage_forbidden"}
            else:
                self.last_diagnostic = {"status": "script_timeout"}

        def authenticated(self):
            return True

        def observe(self):
            if quota_mode == "source_failure":
                return None
            if quota_mode == "forbidden":
                return monitor_sample(clock[0], remaining=21, ordinary_usage_allowed=False)
            return monitor_sample(clock[0], remaining=20)

    monkeypatch.setattr("scripts.run_joint_rerun.subprocess.run", git_run)
    monkeypatch.setattr("scripts.run_joint_rerun.Live", FakeLive)
    result = preflight(batch, live=True, observe=True)
    assert result["engineering_ready"] is True
    if quota_mode == "low":
        assert result["quota_status"] == "quota_insufficient"
        assert result["waiting_quota"] is True
        assert result["dispatch_ready"] is False
        assert result["ready"] is True
        assert result["blockers"] == []
    elif quota_mode == "source_failure":
        assert result["quota_status"] == "script_timeout"
        assert result["waiting_quota"] is False
        assert result["dispatch_ready"] is False
        assert result["ready"] is False
        assert result["blockers"] == ["quota source returned no trustworthy snapshot"]
    else:
        assert result["quota_status"] == "weekly_quota_unavailable"
        assert result["waiting_quota"] is False
        assert result["dispatch_ready"] is False
        assert result["ready"] is False
        assert result["blockers"] == ["ordinary usage is forbidden by the quota source"]


def test_offline_routes_handoff_and_idempotent_takeover(setup):
    batch, _ = setup
    assert preflight(batch)["ready"]
    before = batch.status()
    assert before["attempts"] == []
    audit = ExternalActionAudit()
    with external_action_sentinel(audit):
        result = batch.run(*synthetic(batch))
    assert not any(audit.snapshot()["counters"].values())
    assert result["state"] == "finished"
    assert result["usage"]["gpt_tasks"] == 10
    # Versioned handoffs no longer suppress a newer peer candidate: each
    # problem receives the initial Step5 draft plus returns for both GPT
    # versions (first pass and one follow-up).
    assert result["usage"]["step5_charged"] == 3 * len(PROBLEMS)
    assert all(
        sum(row["route"] == "step5" and row["problem"] == key for row in result["attempts"]) == 3
        for key in PROBLEMS
    )
    assert result["usage"]["gpt_physical_requests"] is None
    for route in ("gpt", "step5"):
        rows = [row for row in result["attempts"] if row["route"] == route]
        assert [r["problem"] for r in rows[:5]] == list(PROBLEMS)
        for row in rows:
            raw = read(batch.path / row["attempt_id"] / "request.json")["messages"][0]["content"]
            packet = json.loads(raw.split("\n", 1)[1])
            exists = row["source"] is not None
            assert ("pending_other_route" in packet) == exists
            if exists:
                peer = packet["pending_other_route"]
                source_row = next(item for item in result["attempts"] if item["attempt_id"] == row["source"])
                assert peer["unresolved_gaps"] == source_row["pending"]["unresolved_gaps"]
                assert "proof_or_counterexample" not in peer
                receipt = read(batch.path / row["attempt_id"] / "receipt.json")
                assert "Applied the pending" in receipt["candidate"]["new_inference"]
    assert batch.run(*synthetic(batch))["attempts"] == result["attempts"]
    assert Path(archive(batch)["archive"]).is_file()
    assert batch.status()["attempts"] == result["attempts"]


def test_pause_dry_resume_and_duplicate_lock(setup):
    batch, _ = setup
    observe, clients = synthetic(batch)
    first = batch.reserve(observe())
    batch.control("pause")
    assert batch.begin(first, observe()) is None
    assert batch.run(observe, clients)["control"] == "pause"
    assert len(batch.status()["attempts"]) == 1
    batch.control("run")
    with batch.dispatch_lock:
        other = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)
        assert other.run(observe, clients)["attempts"] == batch.status()["attempts"]
    assert batch.run(observe, clients)["attempts"][0]["attempt_id"] == first["attempt_id"]
    batch.control("stop")
    with pytest.raises(ValueError, match="stopped"):
        batch.control("run")


def test_crash_preserves_reserved_charges_and_unknown_send(setup):
    batch, _ = setup
    observe, transports = synthetic(batch)
    first = batch.reserve(observe())
    again = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)
    again.reconcile(abandoned=True)
    assert again.reserve(observe()) == first
    assert again.begin(first, observe()) is not None
    again.reconcile(abandoned=True)
    assert again.status()["attempts"][0]["stage"] == "unknown"
    assert again.reserve(observe())["route"] == "step5"
    run = batch.path / first["attempt_id"]
    prompt = read(run / "request.json")["messages"][0]["content"]
    # A late answer with the original identifiers reconciles without a second charge.
    raw = transports["gpt"](first, instant(batch.status()["deadline"]), prompt, run)
    atomic_write_json(run / "receipt.json", {
        "attempt_id": first["attempt_id"], "prompt_sha256": first["prompt_sha256"],
        "dispatch_id": first["dispatch_id"], "batch_id": again.id, "config_sha256": again.config_hash,
        "task_id": first["task_id"], "route": first["route"],
        "request_summary_sha256": first["request_summary_sha256"], "permit_id": first["permit_id"],
        "outcome": "candidate", "candidate": json.loads(raw["content"]), "finished": batch.clock().isoformat(),
    })
    for _ in range(2):
        again.reconcile(abandoned=True)
    assert again.status()["usage"]["gpt_tasks"] == 1
    assert again.status()["attempts"][0]["stage"] == "done"


def test_budget_race_and_physical_cap(setup):
    batch, _ = setup
    observe, clients = synthetic(batch)

    class ImprovingStep5:
        def __init__(self, row):
            self.row = row

        def request(self, messages, max_tokens):
            baseline = clients["step5"](self.row, None).request(messages, max_tokens)
            value = json.loads(baseline["content"])
            value.update(new_inference=self.row["attempt_id"], unresolved_gaps=["another bounded check"])
            return {**baseline, "content": json.dumps(value)}

    result = batch.run(observe, {"gpt": clients["gpt"], "step5": lambda row, _: ImprovingStep5(row)})
    assert result["usage"]["gpt_tasks"] == 10
    assert result["usage"]["step5_charged"] == result["usage"]["step5_send_leases"] == 92
    for problem, count in PROBLEMS.items():
        assert sum(r["route"] == "step5" and r["problem"] == problem for r in result["attempts"]) == count
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda _: batch.reserve(observe()), range(2))) == [None, None]


def test_empty_sse_degrades_and_pauses(setup):
    batch, clock = setup
    observe, clients = synthetic(batch)
    first = batch.reserve({**observe(), "remaining": 18})
    assert first["route"] == "step5"
    batch.send(first, batch.begin(first, observe()), clients)
    batch.reconcile()

    class Empty:
        def request(self, *args, **kwargs):
            return {"ok": False, "http_status": 200, "error": "no assistant content"}

    poor = {"gpt": clients["gpt"], "step5": lambda row, deadline: Empty()}
    for count in (1, 2, 3):
        clock[0] += timedelta(seconds=1)
        quota = {**observe(), "remaining": 18}
        row = batch.reserve(quota)
        assert row["route"] == "step5"
        batch.send(row, batch.begin(row, quota), poor)
        batch.reconcile()
        batch.reserve(quota)
        circuit = batch.status()["step5_circuit"]
        assert circuit["consecutive_empty"] == count
        assert circuit["max_inflight"] == (2 if count == 1 else 1)
        assert circuit["paused"] is (count == 3)


def test_step5_circuit_reset_preserves_failed_attempts_and_budget(setup):
    batch, clock = setup
    observe, clients = synthetic(batch)

    class Empty:
        def request(self, *args, **kwargs):
            return {"ok": False, "http_status": 200, "error": "no assistant content"}

    poor = {"gpt": clients["gpt"], "step5": lambda row, deadline: Empty()}
    for _ in range(3):
        quota = {**observe(), "remaining": 18}
        row = batch.reserve(quota)
        batch.send(row, batch.begin(row, quota), poor)
        batch.reconcile()
    batch.control("pause")
    before = batch.status()

    result = batch.reset_step5_circuit(
        "Three HTTP-200 empty streams; preserve evidence and allow one bounded diagnostic retry.",
        evidence=["V4_03-step5-1/receipt.json", "V4_04-step5-1/receipt.json", "V6_04-step5-1/receipt.json"],
    )

    after = batch.status()
    assert result["reset_consecutive_empty"] == 3
    assert after["step5_circuit_reset_at"]
    assert after["step5_circuit"] == {"consecutive_empty": 0, "max_inflight": 1, "paused": False}
    assert after["attempts"] == before["attempts"]
    assert after["usage"]["step5_charged"] == before["usage"]["step5_charged"] == 3
    assert after["events"][-1]["action"] == "step5_circuit_reset"
    assert after["events"][-1]["evidence"] == [
        "V4_03-step5-1/receipt.json", "V4_04-step5-1/receipt.json", "V6_04-step5-1/receipt.json"
    ]
    batch.control("run")
    row = batch.reserve({**observe(), "remaining": 18})
    assert row is not None and row["route"] == "step5"


def test_step5_circuit_reset_requires_pause_and_no_inflight(setup):
    batch, _ = setup
    observe, clients = synthetic(batch)

    class Empty:
        def request(self, *args, **kwargs):
            return {"ok": False, "http_status": 200, "error": "no assistant content"}

    poor = {"gpt": clients["gpt"], "step5": lambda row, deadline: Empty()}
    for _ in range(3):
        quota = {**observe(), "remaining": 18}
        row = batch.reserve(quota)
        batch.send(row, batch.begin(row, quota), poor)
        batch.reconcile()
    with pytest.raises(ValueError, match="paused"):
        batch.reset_step5_circuit("must not reset while running", evidence=[])

    row = batch.reserve(observe())
    assert batch.begin(row, observe()) is not None
    batch.control("pause")
    with pytest.raises(ValueError, match="inflight"):
        batch.reset_step5_circuit("must not reset with an active lease", evidence=[])


def test_cli_reset_step5_circuit_records_audit_event(setup, monkeypatch, capsys):
    batch, clock = setup
    batch = Batch(batch.config_path, batch.root, batch.id, "live", lambda: clock[0])
    observe, clients = synthetic(batch)

    class Empty:
        def request(self, *args, **kwargs):
            return {"ok": False, "http_status": 200, "error": "no assistant content"}

    poor = {"gpt": clients["gpt"], "step5": lambda row, deadline: Empty()}
    for _ in range(3):
        quota = {**observe(), "remaining": 18}
        row = batch.reserve(quota)
        batch.send(row, batch.begin(row, quota), poor)
        batch.reconcile()
    batch.control("pause")
    monkeypatch.setattr("scripts.run_joint_rerun.now_utc", lambda: clock[0])
    monkeypatch.setattr(sys, "argv", [
        "run_joint_rerun.py", "reset-step5-circuit", "--config", str(batch.config_path),
        "--root", str(batch.root), "--batch-id", batch.id, "--live",
        "--reason", "bounded diagnostic retry", "--evidence", "receipt.json",
    ])

    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["action"] == "step5_circuit_reset"
    assert batch.status()["events"][-1]["action"] == "step5_circuit_reset"


def test_adopt_release_updates_binding_without_resetting_budget(setup):
    batch, _ = setup
    observe, clients = synthetic(batch)
    row = batch.reserve(observe())
    batch.send(row, batch.begin(row, observe()), clients)
    batch.reconcile()
    batch.control("pause")
    before = batch.status()
    old_hash = canonical_hash(batch.config)
    artifact = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    new_config = read(batch.config_path)
    new_config["local"] = {
        "commit": "b" * 40,
        "rerun_ready": True,
        "codex_cutoff_attested": True,
        "step5_wrapper_attested": True,
        "artifact_sha256": {"codex_exe": artifact, "quota_script": artifact, "step5_script": artifact},
    }
    new_path = batch.config_path.parent / "new-plan.json"
    atomic_write_json(new_path, new_config)
    receipt_path = batch.config_path.parent / "new-release.json"
    atomic_write_json(receipt_path, {
        "head": "b" * 40,
        "offline_acceptance": "passed",
        "rerun_ready": True,
        "config_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
        "artifact_sha256": new_config["local"]["artifact_sha256"],
    })

    adopted = Batch(new_path, batch.root, batch.id, "dry", batch.clock)
    result = adopted.adopt_release(
        new_path, receipt_path, old_hash,
        "Adopt the tested circuit-reset release without reopening the batch.",
    )

    after = adopted.status()
    assert result["previous_config_sha256"] == old_hash
    assert result["config_sha256"] == canonical_hash(new_config)
    assert after["config_sha256"] == canonical_hash(new_config)
    assert after["attempts"] == before["attempts"]
    assert after["usage"]["step5_charged"] == before["usage"]["step5_charged"]
    assert after["events"][-1]["action"] == "release_adopted"


def test_joint_step5_uses_32768_initial_budget_and_one_send(setup):
    batch, _ = setup
    observe, clients = synthetic(batch)
    base = clients["step5"](None, None)
    calls = []

    class Capturing:
        def request(self, messages, max_tokens):
            calls.append(max_tokens)
            return base.request(messages, max_tokens)

    row = batch.reserve({**observe(), "remaining": 18})
    batch.send(row, batch.begin(row, observe()),
               {"gpt": clients["gpt"], "step5": lambda row, deadline: Capturing()})
    batch.reconcile()
    assert calls == [32768]
    assert batch.status()["usage"]["step5_charged"] == 1


def test_step5_empty_receipt_preserves_transport_diagnostics(setup):
    batch, _ = setup
    observe, clients = synthetic(batch)

    class Truncated:
        def request(self, messages, max_tokens):
            return {"ok": False, "http_status": 200, "error": "no assistant content",
                    "model": "step-5", "finish_reason": "length", "transport": "sse",
                    "usage": {"completion_tokens": 8192, "completion_tokens_details": {"reasoning_tokens": 8186}},
                    "reasoning_chars": 23853, "content_chars": 0}

    row = batch.reserve({**observe(), "remaining": 18})
    batch.send(row, batch.begin(row, observe()),
               {"gpt": clients["gpt"], "step5": lambda row, deadline: Truncated()})
    batch.reconcile()
    receipt = read(batch.path / row["attempt_id"] / "receipt.json")
    assert receipt["outcome"] == "empty_sse"
    assert receipt["response_metadata"] == {
        "status": 200, "request_id": None, "model": "step-5", "finish_reason": "length",
        "transport": "sse", "usage": {"completion_tokens": 8192,
                                      "completion_tokens_details": {"reasoning_tokens": 8186}},
        "reasoning_chars": 23853, "content_chars": 0,
        "failure_kind": "reasoning_only_length", "terminal_state": None,
    }


def test_time_gates_enforced_at_send_and_never_extend_week(setup):
    batch, clock = setup
    observe, _ = synthetic(batch)
    first = batch.reserve({**observe(), "remaining": 21})
    assert first["route"] == "gpt"
    assert batch.begin(first, {**observe(), "remaining": 20}) is None
    assert batch.begin(first, {}) is None
    assert batch.begin(first, {**observe(), "observed": (clock[0] - timedelta(seconds=61)).isoformat()}) is None
    assert batch.begin(first, {**observe(), "remaining": 21}) is not None
    gpt_stop = instant(batch.config["gpt_no_new_tasks"])
    clock[0] = gpt_stop - timedelta(minutes=1)
    # A fresh reserved GPT lease can reach the stop line before its physical send.
    second = Batch(batch.config_path, batch.root / "time-test-root", "time-test", "dry", batch.clock)
    next_row = second.reserve(observe())
    clock[0] = gpt_stop
    assert second.begin(next_row, observe()) is None
    clock[0] = instant(batch.config["hard_dispatch_stop"]) - timedelta(minutes=1)
    step5 = second.reserve(observe())
    assert step5["route"] == "step5"
    clock[0] += timedelta(minutes=1)
    assert second.begin(step5, observe()) is None
    assert second.reserve(observe()) is None
    clock[0] -= timedelta(hours=2)
    third = Batch(batch.config_path, batch.root / "early-test-root", "early-test", "dry", batch.clock)
    cutoff = clock[0] + timedelta(minutes=40)
    assert third.reserve({**observe(), "weekly_reset": cutoff.isoformat()})
    clock[0] = cutoff
    assert third.reserve({**observe(), "weekly_reset": (cutoff + timedelta(days=7)).isoformat()}) is None
    assert instant(third.status()["deadline"]) == cutoff


def test_two_coordinators_cannot_send_same_final_gpt_slot(setup):
    batch, _ = setup
    observe, clients = synthetic(batch)
    for index in range(9):
        row = batch.reserve(observe())
        while row["route"] != "gpt":
            deadline = batch.begin(row, observe())
            batch.send(row, deadline, clients)
            batch.reconcile()
            row = batch.reserve(observe())
        batch.send(row, batch.begin(row, observe()), clients)
        batch.reconcile()
    reserved = batch.reserve(observe())
    while reserved["route"] != "gpt":
        batch.send(reserved, batch.begin(reserved, observe()), clients)
        batch.reconcile()
        reserved = batch.reserve(observe())
    assert reserved["route"] == "gpt" and batch.status()["usage"]["gpt_tasks"] == 10
    independent = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)

    def claim(driver):
        row = driver.reserve(observe())
        if row and row["attempt_id"] == reserved["attempt_id"]:
            return driver.begin(row, observe())
        return None
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(claim, (batch, independent)))
    assert sum(result is not None for result in results) == 1
    assert batch.status()["usage"]["gpt_tasks"] == 10


@pytest.mark.parametrize("threshold", [1, 5, 8])
def test_run_waits_and_resumes_original_reservations(setup, threshold):
    batch, clock = setup
    base, clients = synthetic(batch)
    frozen = [False]
    waiting = []

    def observe():
        rows = [r for r in batch.status()["attempts"] if r["route"] == "gpt"]
        count = len(rows) if threshold == 1 else sum("sent" in r for r in rows)
        if count >= threshold and not waiting:
            frozen[0] = True
        return {**base(), "remaining": 20 if frozen[0] else 21}

    def sleep(seconds):
        state = batch.status()
        assert state["state"] == "waiting_quota"
        waiting.append(state)
        frozen[0] = False
        clock[0] += timedelta(seconds=seconds)

    class CompleteStep:
        def request(self, messages, max_tokens):
            raw = clients["step5"](None, None).request(messages, max_tokens)
            value = json.loads(raw["content"])
            value["unresolved_gaps"] = []
            return {**raw, "content": json.dumps(value)}

    batch.sleep = sleep
    result = batch.run(observe, {**clients, "step5": lambda *_: CompleteStep()}, wait_quota=True)
    assert len(waiting) == 1
    assert result["usage"]["gpt_tasks"] == 10
    assert len({r["attempt_id"] for r in result["attempts"]}) == len(result["attempts"])
    assert result["deadline"] == waiting[0]["deadline"]
    assert result["usage"]["limits"] == waiting[0]["usage"]["limits"]
    assert result["usage"]["step5_charged"] == sum(r["route"] == "step5" for r in result["attempts"])
    for row in waiting[0]["attempts"]:
        assert row["attempt_id"] in {r["attempt_id"] for r in result["attempts"]}


def test_wait_recovery_after_gpt_stop_does_not_send(setup):
    batch, clock = setup
    base, clients = synthetic(batch)
    resumed = [False]
    def observe():
        return {**base(), "remaining": 21 if resumed[0] else 20}
    def sleep(_):
        clock[0] = instant(batch.config["gpt_no_new_tasks"]) + timedelta(seconds=2)
        resumed[0] = True
    batch.sleep = sleep
    result = batch.run(observe, clients, wait_quota=True)
    assert resumed[0] and result["usage"]["gpt_tasks"] == 0
    assert result["state"] == "dispatch_stopped"
    assert all(r["route"] != "gpt" for r in result["attempts"])


def test_pause_during_quota_wait_and_reserved_resume(setup):
    batch, clock = setup
    base, clients = synthetic(batch)
    row = batch.reserve(base())
    low = lambda: {**base(), "remaining": 20}
    batch.sleep = lambda _: batch.control("pause")
    result = batch.run(low, clients, wait_quota=True)
    assert result["control"] == "pause"
    assert result["attempts"][0]["attempt_id"] == row["attempt_id"]
    assert "sent" not in result["attempts"][0]
    batch.control("run")
    result = batch.run(base, clients)
    assert result["attempts"][0]["attempt_id"] == row["attempt_id"]
    assert "sent" in result["attempts"][0]


def test_login_crossing_stop_line_never_launches(setup, monkeypatch):
    batch, clock = setup
    base, _ = synthetic(batch)
    clock[0] = instant(batch.config["gpt_no_new_tasks"]) - timedelta(seconds=1)
    row = batch.reserve(base())
    deadline = batch.begin(row, base())
    live = Live({"local": {"codex_cutoff_attested": True}}, batch)
    def login():
        clock[0] += timedelta(seconds=3)
        return True
    monkeypatch.setattr(live, "authenticated", login)
    monkeypatch.setattr(live, "observe", base)
    monkeypatch.setattr("scripts.run_joint_rerun.BoundedProcess.start",
                        lambda *a, **k: pytest.fail("GPT launched after stop"))
    from rethlas_step5.joint_rerun import NotSent
    with pytest.raises(NotSent):
        live.gpt(row, deadline, "dummy", batch.path)
    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "reserved" and "sent" not in saved


def test_archive_without_state_and_redaction(setup):
    import zipfile
    batch, _ = setup
    with zipfile.ZipFile(archive(batch)["archive"]) as z:
        assert set(z.namelist()) == {"report.json", "RERUN_REPORT.md", "SHA256SUMS"}
        assert json.loads(z.read("report.json"))["state"] == "no_state"
        for line in z.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ")
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
    base, clients = synthetic(batch)
    row = batch.reserve(base())
    batch.send(row, batch.begin(row, base()), clients)
    path = batch.path / row["attempt_id"] / "receipt.json"
    receipt = read(path)
    receipt["candidate"]["statement"] = "Bearer sensitive1234567890 C:\\Users\\Private\\file"
    atomic_write_json(path, receipt)
    batch.reconcile()
    with zipfile.ZipFile(archive(batch)["archive"]) as z:
        assert b"sensitive1234567890" not in z.read("report.json")
        assert b"Private" not in z.read("report.json")
        assert not any("events" in name or "ledger" in name for name in z.namelist())


def test_quota_diagnostic_distinguishes_missing_and_stale(setup):
    _, clock = setup
    now = clock[0]
    window = lambda mins, hours: {"windowDurationMins": mins, "remainingPercent": 21,
                                   "resetsAt": (now + timedelta(hours=hours)).isoformat()}
    payload = {"rateLimits": {"buckets": [{"limitId": "codex", "primary": window(300, 1),
                                          "secondary": window(10080, 100)}]}}
    status = lambda p: quota_diagnostic(p, "codex", now)[0]["status"]
    assert status({}) == "format_mismatch"
    assert status(payload) == "source_timestamp_missing"
    payload["observation"] = {"source": "codex_app_server", "source_observed_at": now.isoformat()}
    assert status(payload) == "ok"
    payload["observation"]["source_observed_at"] = (now - timedelta(seconds=61)).isoformat()
    assert status(payload) == "source_stale"
    del payload["rateLimits"]["buckets"][0]["secondary"]
    assert status(payload) == "weekly_window_missing"


def test_timeout_after_send_is_unknown_and_never_retried(setup, monkeypatch):
    import subprocess
    batch, _ = setup
    observe, clients = synthetic(batch)
    live = Live({"local": {"codex_cutoff_attested": True, "codex_exe": "unused"}}, batch)
    monkeypatch.setattr(live, "authenticated", lambda: True)
    monkeypatch.setattr(live, "observe", observe)
    calls = []
    def timeout(*args, **kwargs):
        calls.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired("mock-codex", kwargs["timeout"])
    monkeypatch.setattr("scripts.run_joint_rerun.BoundedProcess.start", lambda self: self)
    monkeypatch.setattr("scripts.run_joint_rerun.BoundedProcess.communicate", timeout)
    row = batch.reserve(observe())
    batch.send(row, batch.begin(row, observe()), {**clients, "gpt": live.gpt, "managed_gate": True})
    batch.reconcile(abandoned=True)
    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "unknown" and "sent" in saved
    assert batch.reserve(observe())["route"] == "step5"
    assert len(calls) == 1 and batch.status()["usage"]["gpt_tasks"] == 1


def test_hermes_monitor_receipt_is_single_use(setup):
    batch, clock = setup
    sample = monitor_sample(clock[0])
    state = batch.status()
    state["quota_consumed_query_ids"] = [sample["query_id"]]
    assert batch.quota(state, sample, clock[0]) == "quota_receipt_reused"

    first = batch.reserve(sample)
    assert first["route"] == "gpt"
    assert batch.begin(first, sample) is not None
    assert batch.final_gate(first, sample) == instant(batch.status()["deadline"])
    assert batch.status()["quota_consumed_query_ids"] == [sample["query_id"]]
    assert "sent" in batch.status()["attempts"][0]


def test_hermes_monitor_21_to_20_to_recovered(setup):
    batch, clock = setup
    _, clients = synthetic(batch)
    current = monitor_sample(clock[0], remaining=21)
    weekly_reset = current["weekly_reset"]
    recovered = [False]
    sleeps = []
    sequence = [0]

    def observe():
        sequence[0] += 1
        current.update(
            query_id=f"query-{sequence[0]:04d}",
            remaining=21 if recovered[0] or not any("sent" in row for row in batch.status()["attempts"] if row["route"] == "gpt") else 20,
            observed=clock[0].isoformat(),
            request_started_at=(clock[0] - timedelta(milliseconds=200)).isoformat(),
            response_received_at=clock[0].isoformat(),
            primary_reset=(clock[0] + timedelta(hours=1)).isoformat(),
            weekly_reset=weekly_reset,
        )
        return current

    def sleep(seconds):
        sleeps.append(seconds)
        if recovered[0]:
            clock[0] += timedelta(seconds=seconds)
        else:
            clock[0] = instant(current["primary_reset"])
        recovered[0] = True

    batch.sleep = sleep
    result = batch.run(observe, clients, wait_quota=True)
    assert sleeps and sleeps[0] == 900
    assert all(delay == 30 for delay in sleeps[1:])
    assert len(sleeps) <= 11
    assert result["usage"]["gpt_tasks"] == 10


def test_hermes_monitor_wait_uses_scheduled_recheck(setup):
    batch, clock = setup
    _, clients = synthetic(batch)
    step5_before_recovery = []
    original_step5 = clients["step5"]

    def step5(row, deadline):
        step5_before_recovery.append(row["problem"])
        return original_step5(row, deadline)

    clients["step5"] = step5
    current = monitor_sample(clock[0], remaining=20)
    sleeps = []
    recovered = [False]
    sequence = [1]

    def observe():
        if recovered[0]:
            sequence[0] += 1
            current["query_id"] = f"query-{sequence[0]:04d}"
        return current

    def sleep(seconds):
        sleeps.append(seconds)
        if recovered[0]:
            clock[0] += timedelta(seconds=seconds)
        else:
            clock[0] = instant(current["primary_reset"])
        recovered[0] = True
        current.update(
            remaining=21,
            observed=clock[0].isoformat(),
            request_started_at=clock[0].isoformat(),
            response_received_at=clock[0].isoformat(),
            primary_reset=(clock[0] + timedelta(hours=1)).isoformat(),
        )

    batch.sleep = sleep
    result = batch.run(observe, clients, wait_quota=True)
    # The first wait is the scheduled primary-window recovery.  R07 A makes
    # each quota query ID single-use, so later GPT sends require bounded
    # 30-second rechecks rather than reusing the recovered receipt.
    assert sleeps and sleeps[0] == 900
    assert all(delay == 30 for delay in sleeps[1:])
    assert len(sleeps) <= 11
    assert step5_before_recovery
    assert result["usage"]["gpt_tasks"] == 10


@pytest.mark.parametrize(
    "filename,scope",
    [
        ("joint-rerun-config.template.json", "five"),
        ("pilot-v4-03-config.template.json", "pilot-v4-03"),
        ("pilot-v4-03-minimal-a-config.template.json", "pilot-v4-03"),
    ],
)
def test_example_templates_use_authorized_scope_identities(filename: str, scope: str) -> None:
    config = json.loads((ROOT / "examples" / filename).read_text(encoding="utf-8"))

    assert [task["id"] for task in config["tasks"]] == list(SCOPE_LIMITS[scope])
    assert {task["id"]: task["step5_max"] for task in config["tasks"]} == SCOPE_LIMITS[scope]
    assert config["local"]["quota_probe_kind"] == "hermes_monitor"
    assert config["local"]["rerun_ready"] is False
    assert config["local"]["codex_cutoff_attested"] is False
    assert config["local"]["step5_wrapper_attested"] is False
    assert "allow_formal_verify" not in config
    assert "allow_publish" not in config


def test_pilot_authorization_template_uses_fixed_pilot_identity() -> None:
    authorization = json.loads(
        (ROOT / "examples" / "pilot-batch-authorization.template.json").read_text(encoding="utf-8")
    )

    assert authorization["user_confirmed"] is False
    assert authorization["budgets"]["step5_by_problem"] == {"V4_03": 5}

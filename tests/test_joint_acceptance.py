"""Offline R02-R14 acceptance and 100-seed joint-scheduler state machines.

All tests call the production Batch/Live/evidence entry points.  Only external
transports, clocks, and process boundaries are replaced.  A failing state-machine
seed records the first failing event prefix; every proper prefix has already
passed the same invariants, so this is the shortest known reproducing chain.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import threading
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from rethlas_step5 import joint_rerun
from rethlas_step5.joint_rerun import Batch, NotSent, PROBLEMS, instant, read
from rethlas_step5.ledger import atomic_write_json
from rethlas_step5.multiroute import GroupStore, canonical_hash
from rethlas_step5.multiroute_evidence import EvidenceLibrary
from scripts.run_joint_rerun import Live, archive

from joint_acceptance_helpers import (
    Crash,
    FakeClock,
    IndependentReceiver,
    ReferenceLedger,
    ScriptedTransports,
    StateMachineRun,
    candidate,
    candidate_response,
    dispatch_one,
    empty_response,
    legacy_quota,
    make_batch,
    monitor_quota,
    prompt_packet,
    seed_attempts,
    seed_replay_prefix,
    write_receipt,
)


def _driver(batch: Batch, approved_snapshot=None) -> Batch:
    return Batch(
        batch.config_path,
        batch.root,
        batch.id,
        batch.mode,
        batch.clock,
        approved_snapshot=approved_snapshot,
    )


def _adopt_fixed_release(batch: Batch) -> Batch:
    old_hash = canonical_hash(batch.config)
    config = read(batch.config_path)
    artifact = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    config.setdefault("step5", {})["max_tokens"] = 32768
    config["local"] = {
        "commit": "b" * 40,
        "rerun_ready": True,
        "codex_cutoff_attested": True,
        "step5_wrapper_attested": True,
        "artifact_sha256": {"codex_exe": artifact, "quota_script": artifact, "step5_script": artifact},
    }
    new_path = batch.config_path.parent / "fixed-plan.json"
    atomic_write_json(new_path, config)
    receipt_path = batch.config_path.parent / "fixed-release.json"
    atomic_write_json(
        receipt_path,
        {
            "head": "b" * 40,
            "offline_acceptance": "passed",
            "rerun_ready": True,
            "config_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
            "artifact_sha256": config["local"]["artifact_sha256"],
        },
    )
    adopted = Batch(new_path, batch.root, batch.id, batch.mode, batch.clock)
    adopted.adopt_release(
        new_path,
        receipt_path,
        old_hash,
        "Apply the tested 32768-token fix after the eight-send historical cut.",
    )
    return adopted


def _approval_library(tmp_path: Path) -> EvidenceLibrary:
    store_path = tmp_path / "approval-store"
    group = {
        "problem_id": "V4_03",
        "group_id": "joint-acceptance",
        "statement": {"sections": ["1", "2", "3", "4", "5", "6"]},
        "allowed_references": [],
        "forbidden": [],
        "config": {"request_limit": 3, "concurrency": 1},
        "initial_snapshot": {"approved": []},
        "deadline_utc": "2027-01-30T00:00:00Z",
    }
    store = GroupStore.create(store_path, group)
    for route in ("gpt", "step5"):
        store.add_route(
            {
                "route_id": route,
                "method": "synthetic",
                "first_estimate": "synthetic",
                "failure_criteria": [],
                "materials": [],
                "first_stop": "one round",
            }
        )
    return EvidenceLibrary(
        store,
        approval_key=b"offline-evidence-test-key-32bytes!",
        allow_test_evidence=True,
        independent_reviewers={"test-independent-reviewer"},
    )


def _approve(library: EvidenceLibrary, item: dict) -> dict:
    actual = {
        "name": "actual_1",
        "verdict": "correct",
        "critical_errors": [],
        "gaps": [],
        "reviewer": "actual-reviewer",
        "reviewer_version": "actual-1",
        "proof_sha256": item["proof_sha256"],
        "statement_sha256": item["statement_sha256"],
    }
    final = {
        "approved": True,
        "issues": [],
        "reviewer": "test-independent-reviewer",
        "reviewer_version": "test-review-1",
        "proof_sha256": item["proof_sha256"],
        "statement_sha256": item["statement_sha256"],
    }
    return library.approve(
        item["evidence_id"],
        actual,
        final,
        evidence_type="route",
        trusted_history=False,
        source="offline-acceptance",
    )


def test_r02_eight_send_cut_legal_reset_preserves_budget_and_restores_three_problems(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock, config_updates={"step5": {"max_tokens": 8192}})
    historical = seed_replay_prefix(batch, 8)
    before = batch.status()
    targets = {"V4_03", "V4_04", "V6_04"}

    assert len(historical) == 8
    assert before["usage"]["step5_charged"] == 8
    assert before["usage"]["step5_send_leases"] == 8
    assert not any(row["stage"] == "unknown" for row in before["attempts"])
    assert {
        key: sum(row["problem"] == key and row.get("outcome") == "candidate" for row in before["attempts"])
        for key in targets
    } == {key: 0 for key in targets}
    assert {
        key: PROBLEMS[key] - sum(row["problem"] == key for row in before["attempts"])
        for key in targets
    } == {"V4_03": 18, "V4_04": 22, "V6_04": 22}

    batch.control("pause")
    fixed = _adopt_fixed_release(batch)
    assert fixed.transport_budget["max_tokens"] == 32768
    reset = fixed.reset_step5_circuit(
        "Historical root cause fixed; preserve all eight charged sends.",
        [f"{row['attempt_id']}/receipt.json" for row in historical[-3:]],
    )
    assert reset["preserved_attempts"] == 8
    assert reset["preserved_step5_charged"] == 8
    fixed.control("run")

    low = lambda: legacy_quota(fixed, remaining=20)
    transports = ScriptedTransports(fixed, clock, quota_provider=low)
    restored = set()
    new_rows = []
    for _ in range(12):
        row = fixed.reserve(low())
        assert row is not None, "legal reset did not restore synthetic dispatch"
        deadline = fixed.begin(row, low())
        assert deadline is not None
        fixed.send(row, deadline, transports.as_dict())
        fixed.reconcile()
        new_rows.append(row)
        if row["problem"] in targets:
            restored.add(row["problem"])
        if restored == targets:
            break

    assert restored == targets
    assert len(new_rows) >= 3
    assert all(row["route"] == "step5" for row in new_rows)
    final_rows = {row["attempt_id"]: row for row in fixed.status()["attempts"]}
    assert all(final_rows[row["attempt_id"]]["stage"] == "done" and
               final_rows[row["attempt_id"]]["outcome"] == "candidate" for row in new_rows)
    assert not any(row["stage"] == "unknown" for row in fixed.status()["attempts"])
    assert len(transports.receiver.calls) == len(new_rows)
    assert all(call.route == "step5" for call in transports.receiver.calls)
    assert fixed.status()["usage"]["step5_charged"] == 8 + len(new_rows)
    assert {
        key: PROBLEMS[key] - sum(row["problem"] == key for row in fixed.status()["attempts"])
        for key in targets
    } == {"V4_03": 17, "V4_04": 21, "V6_04": 21}
    assert fixed.status()["events"][-1]["action"] == "run"


def test_r03_technical_failures_neither_increment_nor_clear_math_stagnation(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    batch.change(
        lambda state: state["blocked_problems"].update(
            {key: "isolated" for key in PROBLEMS if key != "V4_03"}
        )
    )
    first_pass_rows = []
    for key in PROBLEMS:
        if key == "V4_03":
            continue
        value = candidate("step5", f"synthetic first pass {key}")
        row = {
            "attempt_id": f"{key}-step5-1", "task_id": f"{key}-step5-1",
            "problem": key, "route": "step5", "stage": "done", "outcome": "candidate",
            "reserved": clock().isoformat(), "sent": clock().isoformat(),
            "finished": clock().isoformat(), "progress": True,
            "prompt_sha256": canonical_hash({"attempt_id": f"{key}-step5-1"}),
            "inference_sha256": canonical_hash(value["new_inference"]),
            "pending": {field: value[field] for field in ("statement", "assumptions", "unresolved_gaps", "dependencies")},
        }
        first_pass_rows.append(row)
        write_receipt(batch, row, value=value)
    seed_attempts(batch, first_pass_rows)
    outcomes = {
        "V4_03-step5-1": lambda **_: candidate_response(candidate("step5", "same inference", gaps=["same gap"])),
        "V4_03-step5-2": "empty",
        "V4_03-step5-3": "empty",
        "V4_03-step5-4": lambda **_: candidate_response(candidate("step5", "same inference", gaps=["same gap"])),
        "V4_03-step5-5": lambda **_: candidate_response(candidate("step5", "same inference", gaps=["same gap"])),
    }
    transports = ScriptedTransports(
        batch,
        clock,
        outcomes=outcomes,
        default_outcome="candidate",
        quota_provider=lambda: legacy_quota(batch, remaining=20),
    )
    low = lambda: legacy_quota(batch, remaining=20)

    rows = []
    for expected in range(1, 5):
        row = dispatch_one(batch, low(), transports)
        assert row is not None and row["attempt_id"] == f"V4_03-step5-{expected}"
        rows.append(row)

    fifth = batch.reserve(low())
    assert fifth is not None and fifth["attempt_id"] == "V4_03-step5-5"
    decision = batch.status()["last_decision"]
    explanation = next(
        item for item in decision["blockers"] if item["route"] == "step5" and item["problem"] == "V4_03"
    )
    assert "math_stagnation" not in explanation["blockers"]
    deadline = batch.begin(fifth, low())
    batch.send(fifth, deadline, transports.as_dict())
    batch.reconcile()
    rows.append(fifth)

    assert [row["outcome"] for row in rows[:3]] == ["candidate", "empty_sse", "empty_sse"]
    assert batch.reserve(low()) is None
    stalled = batch.status()
    assert any(
        item["route"] == "step5" and item["problem"] == "V4_03" and "math_stagnation" in item["blockers"]
        for item in stalled["last_decision"]["blockers"]
    )
    assert any(
        item["route"] == "step5" and item["problem"] == "V4_03" and item["reason"] == "math_stagnation"
        for item in stalled["deferred"]
    )

    evidence = [{"evidence_id": "approved-v2", "statement": "new valid input"}]
    batch.approved_snapshot = lambda problem, route: evidence if route == "step5" else []

    def add_approved(state):
        state.setdefault("approved_versions", {}).setdefault("V4_03", {})["step5"] = ["approved-v2"]

    batch.change(add_approved)
    activated = batch.reserve(low())
    assert activated is not None and activated["attempt_id"] == "V4_03-step5-6"
    packet = prompt_packet(batch, activated)
    assert packet["approved_evidence_snapshot"] == evidence


def test_r04_candidate_then_three_out_of_order_empties_degrades_pauses_and_resets_without_refund(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    low = lambda: legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(
        batch,
        clock,
        outcomes={"V4_03-step5-1": "candidate"},
        default_outcome="empty",
        quota_provider=low,
    )

    first = dispatch_one(batch, low(), transports)
    assert first is not None and first["outcome"] == "candidate"
    row_a = batch.reserve(low())
    assert row_a is not None
    deadline_a = batch.begin(row_a, low())
    assert deadline_a is not None
    row_b = batch.reserve(low())
    assert row_b is not None and row_b["attempt_id"] != row_a["attempt_id"]

    batch.send(row_a, deadline_a, transports.as_dict())
    receipt_a = batch.path / row_a["attempt_id"] / "receipt.json"
    held = receipt_a.with_name("receipt.arrived-later.json")
    receipt_a.replace(held)
    clock.advance(1)
    deadline_b = batch.begin(row_b, low())
    batch.send(row_b, deadline_b, transports.as_dict())
    batch.reconcile()
    one_empty = batch.dispatch_decision(batch.status(), now=clock())
    assert one_empty["circuit"] == {"consecutive_empty": 1, "max_inflight": 2, "paused": False}

    clock.advance(1)
    late = read(held)
    late["finished"] = clock().isoformat()
    atomic_write_json(held, late)
    held.replace(receipt_a)
    batch.reconcile()
    third = batch.reserve(low())
    assert third is not None
    assert batch.status()["step5_circuit"] == {
        "consecutive_empty": 2,
        "max_inflight": 1,
        "paused": False,
    }
    deadline = batch.begin(third, low())
    batch.send(third, deadline, transports.as_dict())
    batch.reconcile()
    assert batch.reserve(low()) is None
    paused = batch.status()
    assert paused["step5_circuit"] == {"consecutive_empty": 3, "max_inflight": 1, "paused": True}

    restarted = _driver(batch)
    assert restarted.reserve(low()) is None
    assert restarted.status()["step5_circuit"]["paused"] is True
    restarted.control("pause")
    before_reset = restarted.status()
    reset = restarted.reset_step5_circuit(
        "Three empty streams after a valid candidate; retain all evidence.",
        [f"{row['attempt_id']}/receipt.json" for row in before_reset["attempts"] if row["outcome"] == "empty_sse"],
    )
    after_reset = restarted.status()
    assert reset["preserved_attempts"] == 4
    assert reset["preserved_step5_charged"] == 4
    assert after_reset["attempts"] == before_reset["attempts"]
    assert after_reset["usage"]["step5_charged"] == 4
    assert len(list(restarted.path.glob("*/receipt.json"))) == 4
    assert after_reset["events"][-1]["action"] == "step5_circuit_reset"
    restarted.control("run")
    assert restarted.reserve(low()) is not None
    assert restarted.status()["usage"]["step5_charged"] == 4


def test_r05_unknown_occupies_only_real_capacity_at_limits_one_and_two(tmp_path):
    clock_one = FakeClock()
    one = make_batch(tmp_path / "limit-one", clock=clock_one, batch_id="limit-one")
    low_one = lambda: legacy_quota(one, remaining=20)
    transports_one = ScriptedTransports(
        one,
        clock_one,
        outcomes={"V4_03-step5-1": "timeout"},
        quota_provider=low_one,
    )
    unknown_one = dispatch_one(one, low_one(), transports_one)
    assert unknown_one is not None
    one.reconcile(abandoned=True)
    saved_one = one.status()["attempts"][0]
    assert saved_one["stage"] == "unknown" and "sent" in saved_one
    assert one.reserve(low_one()) is None
    assert one.status()["state"] == "reconciliation_required"
    assert len(transports_one.receiver.calls) == 1

    clock_two = FakeClock()
    two = make_batch(tmp_path / "limit-two", clock=clock_two, batch_id="limit-two")
    low_two = lambda: legacy_quota(two, remaining=20)
    transports_two = ScriptedTransports(
        two,
        clock_two,
        outcomes={"V4_04-step5-1": "timeout"},
        quota_provider=low_two,
    )
    valid = dispatch_one(two, low_two(), transports_two)
    assert valid is not None and valid["outcome"] == "candidate"
    unknown_two = dispatch_one(two, low_two(), transports_two)
    assert unknown_two is not None and unknown_two.get("outcome") is None
    two.reconcile(abandoned=True)
    unknown_row = next(row for row in two.status()["attempts"] if row["stage"] == "unknown")
    assert unknown_row["attempt_id"] == unknown_two["attempt_id"]

    independent = two.reserve(low_two())
    assert independent is not None and independent["route"] == "step5"
    assert independent["problem"] != unknown_row["problem"]
    assert independent["task_id"] != unknown_row.get("task_id", unknown_row["attempt_id"])
    assert two.begin(independent, low_two()) is not None
    assert two.reserve(low_two()) is None
    assert len(transports_two.receiver.for_attempt(unknown_row["attempt_id"])) == 1
    assert all(
        row["task_id"] != unknown_row.get("task_id", unknown_row["attempt_id"])
        for row in two.status()["attempts"]
        if row["attempt_id"] != unknown_row["attempt_id"]
    )


class _RecoveringQuota:
    def __init__(self, batch: Batch, clock: FakeClock):
        self.batch = batch
        self.clock = clock
        self.recovered = False
        self.sequence = 0
        self.recovered_at = None

    def __call__(self):
        self.sequence += 1
        return monitor_quota(
            self.batch,
            remaining=21 if self.recovered else 20,
            query_id=f"query-{self.sequence:04d}",
        )


@pytest.mark.parametrize("recover_at_deadline", [False, True], ids=["quota-recovers", "deadline-first"])
def test_r06_unknown_plus_low_gpt_quota_auto_wakes_original_driver_without_post_deadline_send(
    tmp_path, recover_at_deadline
):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    seed_transports = ScriptedTransports(
        batch,
        clock,
        outcomes={"V4_03-step5-1": "timeout"},
        quota_provider=lambda: legacy_quota(batch, remaining=20),
    )
    low = lambda: legacy_quota(batch, remaining=20)
    unknown = dispatch_one(batch, low(), seed_transports)
    assert unknown is not None
    batch.reconcile(abandoned=True)
    assert batch.status()["attempts"][0]["stage"] == "unknown"

    source = _RecoveringQuota(batch, clock)
    transports = ScriptedTransports(batch, clock, quota_provider=source)
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        source.recovered = True
        if recover_at_deadline:
            clock.now = instant(batch.config["hard_dispatch_stop"])
        else:
            clock.now = instant(source()["primary_reset"])
        source.recovered_at = clock.now if source.recovered_at is None else source.recovered_at

    batch.sleep = sleep
    result = batch.run(source, transports.as_dict(), wait_quota=True)

    assert sleeps, "original driver did not wake for quota recovery while Step5 was unknown"
    assert source.recovered_at is not None
    gpt_calls = [call for call in transports.receiver.calls if call.route == "gpt"]
    if recover_at_deadline:
        assert gpt_calls == []
        assert result["usage"]["gpt_tasks"] == 0
        assert source.recovered_at == instant(batch.config["hard_dispatch_stop"])
    else:
        # R07 C: the unresolved Step5 lease still occupies the only pool seat.
        # Quota recovery wakes the original driver, but cannot authorize the
        # first GPT mathematical request until a trusted terminal receipt frees it.
        assert gpt_calls == []
        assert result["usage"]["gpt_tasks"] == 0
        assert "no_available_step5_capacity" in {
            blocker
            for item in result["current_decision"]["blockers"]
            for blocker in item["blockers"]
        }
    assert len(seed_transports.receiver.for_attempt(unknown["attempt_id"])) == 1
    assert len(transports.receiver.for_attempt(unknown["attempt_id"])) == 0
    assert next(row for row in result["attempts"] if row["attempt_id"] == unknown["attempt_id"])["stage"] == "unknown"


@pytest.mark.parametrize(
    "case",
    ["slow_stream", "reasoning_then_content", "empty_heartbeat", "stopped_stream", "missing_done", "length", "invalid_json", "timeout"],
)
def test_r07_stream_and_terminal_evidence_classification(tmp_path, case):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    low = lambda: legacy_quota(batch, remaining=20)

    def slow(**kwargs):
        kwargs["clock"].advance(181)
        return candidate_response(
            candidate("step5", "slow synthetic inference"),
            request_id="req-slow",
            elapsed_ms=181000,
            usage={"completion_tokens": 32},
        )

    def reasoning(**kwargs):
        return candidate_response(
            candidate("step5", "reasoning then content"),
            request_id="req-reasoning",
            elapsed_ms=4000,
            usage={"completion_tokens": 64, "completion_tokens_details": {"reasoning_tokens": 32}},
        )

    def heartbeat(**kwargs):
        return candidate_response(
            candidate("step5", "heartbeat did not invalidate content"),
            request_id="req-heartbeat",
            elapsed_ms=5000,
            transport="sse",
            heartbeat_count=3,
        )

    outcomes = {
        "slow_stream": slow,
        "reasoning_then_content": reasoning,
        "empty_heartbeat": heartbeat,
        "stopped_stream": "stopped",
        "missing_done": "missing_done",
        "length": "truncated",
        "invalid_json": "invalid_json",
        "timeout": "timeout",
    }
    if case == "stopped_stream":
        scripted = lambda row, **kwargs: empty_response(error="stream stopped", request_id="req-stopped")
    elif case == "missing_done":
        scripted = lambda row, **kwargs: empty_response(error="missing DONE", request_id="req-no-done")
    else:
        scripted = outcomes[case]
    transports = ScriptedTransports(
        batch,
        clock,
        outcomes={"V4_03-step5-1": scripted},
        quota_provider=low,
    )
    row = dispatch_one(batch, low(), transports)
    assert row is not None
    if case == "timeout":
        batch.reconcile(abandoned=True)
        saved = batch.status()["attempts"][0]
        assert saved["stage"] == "unknown" and "sent" in saved
        assert not (batch.path / row["attempt_id"] / "receipt.json").exists()
        assert batch.reserve(low()) is None
        assert len(transports.receiver.calls) == 1
        return

    saved = batch.status()["attempts"][0]
    receipt = read(batch.path / row["attempt_id"] / "receipt.json")
    assert saved["stage"] == "done"
    assert batch.status()["usage"]["step5_charged"] == 1
    assert batch.status()["usage"]["step5_send_leases"] == 1
    assert len(transports.receiver.calls) == 1
    if case in {"slow_stream", "reasoning_then_content", "empty_heartbeat"}:
        assert receipt["outcome"] == "candidate"
        assert {"http_status", "request_id", "elapsed_ms", "model", "finish_reason", "usage", "content_sha256"} <= set(
            receipt["response_metadata"]
        )
        if case == "slow_stream":
            assert receipt["response_metadata"]["elapsed_ms"] >= 181000
            assert instant(saved["finished"]) - instant(saved["sent"]) >= timedelta(seconds=181)
        if case == "reasoning_then_content":
            assert receipt["response_metadata"]["usage"]["completion_tokens_details"]["reasoning_tokens"] == 32
    elif case == "length":
        assert receipt["outcome"] == "truncated"
        assert receipt["response_metadata"]["finish_reason"] == "length"
        assert receipt["response_metadata"]["usage"]["completion_tokens"] == 8192
    elif case == "invalid_json":
        assert receipt["outcome"] == "invalid_json"
    else:
        assert receipt["outcome"] in {"http_error", "invalid_response", "protocol_error"}
        assert receipt["response_metadata"]["status"] == 200
        assert receipt["response_metadata"]["request_id"].startswith("req-")


@pytest.mark.parametrize(
    "kill_point",
    ["reserved", "permit_persisted", "sent_without_receipt", "packet_not_reconciled", "writeback_complete"],
)
def test_r08_crash_boundaries_preserve_single_charge_and_never_resend(tmp_path, monkeypatch, kill_point):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    quota = legacy_quota(batch, remaining=20 if kill_point == "packet_not_reconciled" else 80)
    transports = ScriptedTransports(batch, clock, quota_provider=lambda: quota)
    row = batch.reserve(quota)
    assert row is not None

    if kill_point == "reserved":
        pass
    else:
        deadline = batch.begin(row, quota)
        assert deadline is not None
        if kill_point == "permit_persisted":
            original_gate = batch.final_gate

            def gate_then_crash(*args, **kwargs):
                original_gate(*args, **kwargs)
                raise Crash("process died after permit persistence, before transport")

            monkeypatch.setattr(batch, "final_gate", gate_then_crash)
            with pytest.raises(Crash):
                batch.send(row, deadline, transports.as_dict())
        elif kill_point == "sent_without_receipt":
            transports.outcomes[row["attempt_id"]] = "timeout"
            batch.send(row, deadline, transports.as_dict())
        elif kill_point == "packet_not_reconciled":
            original_write = joint_rerun.atomic_write_json

            def crash_before_receipt(path, payload):
                if Path(path).name == "receipt.json":
                    raise Crash("process died after transport packet, before receipt writeback")
                return original_write(path, payload)

            with monkeypatch.context() as context:
                context.setattr(joint_rerun, "atomic_write_json", crash_before_receipt)
                with pytest.raises(Crash):
                    batch.send(row, deadline, transports.as_dict())
        elif kill_point == "writeback_complete":
            original_write = joint_rerun.atomic_write_json

            def write_then_crash(path, payload):
                result = original_write(path, payload)
                if Path(path).name == "receipt.json":
                    raise Crash("process died after receipt writeback, before reconciliation")
                return result

            with monkeypatch.context() as context:
                context.setattr(joint_rerun, "atomic_write_json", write_then_crash)
                with pytest.raises(Crash):
                    batch.send(row, deadline, transports.as_dict())

    restarted = _driver(batch)
    restarted.reconcile(abandoned=True)
    status = restarted.status()
    saved = status["attempts"][0]
    assert status["usage"]["step5_charged"] + status["usage"]["gpt_tasks"] == 1
    assert len(status["attempts"]) == 1
    assert len(transports.receiver.calls) <= 1

    if kill_point == "reserved":
        assert saved["stage"] == "reserved" and "sent" not in saved
        assert transports.receiver.calls == []
        assert restarted.reserve(quota)["attempt_id"] == row["attempt_id"]
        assert restarted.status()["usage"]["step5_charged"] + restarted.status()["usage"]["gpt_tasks"] == 1
    elif kill_point in {"permit_persisted", "sent_without_receipt"}:
        assert saved["stage"] == "unknown" and "sent" in saved
        assert len(status["consumed_permits"]) == 1
        assert len(transports.receiver.calls) == (0 if kill_point == "permit_persisted" else 1)
        if kill_point == "sent_without_receipt":
            write_receipt(restarted, saved, value=candidate("gpt", "late matching receipt"))
            restarted.reconcile()
            restarted.reconcile()
            assert restarted.status()["attempts"][0]["stage"] == "done"
            assert restarted.status()["usage"]["gpt_tasks"] == 1
            assert len(transports.receiver.calls) == 1
    else:
        assert saved["stage"] == "done" and saved["outcome"] == "candidate"
        assert len(transports.receiver.calls) == 1
        if kill_point == "packet_not_reconciled":
            receipt = read(restarted.path / row["attempt_id"] / "receipt.json")
            assert receipt["response_metadata"]["recovered_transport_receipt"] is True


def test_r09_dual_coordinators_pause_and_last_gpt_slot_have_one_winner(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock, config_updates={"gpt": {"max_tasks": 5}})
    low = lambda: legacy_quota(batch, remaining=20)
    high = lambda: legacy_quota(batch, remaining=80)
    transports = ScriptedTransports(batch, clock, default_outcome="empty", quota_provider=low)
    for _ in range(3):
        assert dispatch_one(batch, low(), transports) is not None
    transports.default_outcome = "candidate"
    transports.quota_provider = high
    for _ in range(4):
        row = dispatch_one(batch, high(), transports)
        assert row is not None and row["route"] == "gpt"
    last = batch.reserve(high())
    assert last is not None and last["route"] == "gpt"
    assert batch.status()["usage"]["gpt_tasks"] == 5

    batch.control("pause")
    assert batch.begin(last, high()) is None
    assert "sent" not in batch.status()["attempts"][-1]
    batch.control("run")
    other = _driver(batch)
    barrier = threading.Barrier(2)

    def claim(driver):
        barrier.wait(timeout=5)
        return driver.begin(last, high())

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, (batch, other)))
    assert sum(result is not None for result in results) == 1
    winner = next(result for result in results if result is not None)
    batch.send(last, winner, transports.as_dict())
    batch.reconcile()
    assert batch.status()["usage"]["gpt_tasks"] == 5
    assert len([call for call in transports.receiver.calls if call.route == "gpt"]) == 5
    assert batch.reserve(high()) is None


def test_r09_quota_regression_at_final_gate_does_not_consume_permit(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    high = lambda: legacy_quota(batch, remaining=21)
    low = lambda: legacy_quota(batch, remaining=20)
    row = batch.reserve(high())
    assert row is not None and row["route"] == "gpt"
    assert batch.begin(row, low()) is None
    assert batch.begin(row, high()) is not None
    with pytest.raises(NotSent):
        batch.final_gate(row, low())
    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "reserved" and "sent" not in saved
    assert batch.status().get("consumed_permits", []) == []
    assert batch.begin(row, high()) is not None
    assert batch.final_gate(row, high()) == instant(batch.status()["deadline"])
    assert "sent" in batch.status()["attempts"][0]


def test_r09_time_jump_before_final_gate_never_launches(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    low = lambda: legacy_quota(batch, remaining=20)
    clock.now = instant(batch.config["hard_dispatch_stop"]) - timedelta(minutes=11)
    row = batch.reserve(low())
    assert row is not None and row["route"] == "step5"
    assert batch.begin(row, low()) is not None
    clock.now = instant(batch.config["hard_dispatch_stop"]) - timedelta(seconds=60)
    with pytest.raises(NotSent):
        batch.final_gate(row, low())
    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "reserved" and "sent" not in saved
    assert saved["last_gate"] == "insufficient_time"


def test_r09_login_crossing_stop_line_never_starts_process(tmp_path, monkeypatch):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    high = lambda: legacy_quota(batch, remaining=80)
    clock.now = instant(batch.config["gpt_no_new_tasks"]) - timedelta(seconds=1)
    row = batch.reserve(high())
    assert row is not None and row["route"] == "gpt"
    deadline = batch.begin(row, high())
    live = Live({"local": {"codex_cutoff_attested": True}}, batch)

    def login():
        clock.advance(3)
        return True

    monkeypatch.setattr(live, "authenticated", login)
    monkeypatch.setattr(live, "observe", high)
    starts = []
    monkeypatch.setattr(
        "scripts.run_joint_rerun.BoundedProcess.start",
        lambda self: starts.append(self) or self,
    )
    batch.send(
        row,
        deadline,
        {"gpt": live.gpt, "managed_gate": True, "observe_quota": live.observe},
    )
    assert starts == []
    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "reserved" and "sent" not in saved
    assert saved["last_gate"] == "gpt_stop_line"


def test_r10_first_drafts_are_independent_on_both_routes(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    high = lambda: legacy_quota(batch, remaining=80)
    transports = ScriptedTransports(batch, clock, quota_provider=high)
    first_gpt = dispatch_one(batch, high(), transports)
    first_step5 = dispatch_one(batch, high(), transports)
    assert first_gpt is not None and first_step5 is not None
    assert {first_gpt["route"], first_step5["route"]} == {"gpt", "step5"}
    assert first_gpt["problem"] == first_step5["problem"] == "V4_03"
    for row in (first_gpt, first_step5):
        packet = prompt_packet(batch, row)
        assert "pending_other_route" not in packet, f"first draft {row['attempt_id']} consumed peer output"
        assert row["source"] is None


def test_r10_both_cross_route_directions_record_return_adoption_or_rejection(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    batch.change(
        lambda state: state["blocked_problems"].update(
            {key: "isolated" for key in PROBLEMS if key != "V4_03"}
        )
    )
    seeded = []
    for key in PROBLEMS:
        if key == "V4_03":
            continue
        for route in ("gpt", "step5"):
            value = candidate(route, f"synthetic first pass {key} {route}")
            row = {
                "attempt_id": f"{key}-{route}-1", "task_id": f"{key}-{route}-1",
                "problem": key, "route": route, "stage": "done", "outcome": "candidate",
                "reserved": clock().isoformat(), "sent": clock().isoformat(),
                "finished": clock().isoformat(), "progress": True,
                "prompt_sha256": canonical_hash({"attempt_id": f"{key}-{route}-1"}),
                "inference_sha256": canonical_hash(value["new_inference"]),
                "pending": {field: value[field] for field in ("statement", "assumptions", "unresolved_gaps", "dependencies")},
            }
            seeded.append(row)
            write_receipt(batch, row, value=value)
    seed_attempts(batch, seeded)
    high = lambda: legacy_quota(batch, remaining=80)

    def answer(row, prompt, max_tokens, clock):
        decision = "reject" if row["route"] == "gpt" else "adopt"
        return candidate_response(
            candidate(
                row["route"],
                f"cross-route {row['attempt_id']}",
                handoff_decision=decision,
                handoff_location="new_inference",
                handoff_reason="synthetic cross-route review",
            )
        )

    transports = ScriptedTransports(batch, clock, default_outcome=answer, quota_provider=high)
    first = {}
    followups = {}
    for _ in range(16):
        row = dispatch_one(batch, high(), transports)
        assert row is not None, json.dumps(batch.status()["current_decision"], indent=2)
        number = int(row["attempt_id"].rsplit("-", 1)[1])
        if number == 1:
            first[row["route"]] = row
        elif row.get("source"):
            followups[row["route"]] = row
        if len(first) == 2 and len(followups) == 2:
            break
    assert set(first) == {"gpt", "step5"}
    assert set(followups) == {"gpt", "step5"}
    for route, row in followups.items():
        packet = prompt_packet(batch, row)
        handoff = packet["pending_other_route"]
        assert "proof_or_counterexample" not in handoff
        assert "dependencies" not in handoff
        source_row = next(item for item in batch.status()["attempts"] if item["attempt_id"] == row["source"])
        assert source_row["route"] != route and source_row["problem"] == row["problem"]
        assert source_row["stage"] == "done" and source_row["outcome"] == "candidate"

    handoffs = batch.status().get("handoffs", [])
    for route, row in followups.items():
        records = [item for item in handoffs if item.get("target_route") == route]
        assert records, f"no handoff record for {route}"
        returned = records[-1]
        assert returned.get("stage") == "returned"
        assert returned.get("receiver_artifact_id") == row["attempt_id"]
        assert returned.get("source_id") == row["source"]
        assert returned.get("input_sha256")
        assert returned.get("decision") == ("reject" if route == "gpt" else "adopt")
        assert returned.get("decision_location") == "new_inference"
        assert returned.get("used") is (route == "step5")
        assert returned.get("approved") is False


def test_r10_real_evidence_approval_and_revocation_gate_prompt_references(tmp_path):
    clock = FakeClock()
    library = _approval_library(tmp_path)
    item = library.submit(
        "gpt",
        "Approved synthetic statement",
        "UNAPPROVED-PROOF-MUST-NOT-LEAK",
        evidence_type="route",
        trusted_history=False,
        source="offline-submission",
    )

    def snapshot(problem, route):
        return library.snapshot_for_route(route)["approved"]

    batch = make_batch(tmp_path, clock=clock, approved_snapshot=snapshot,
                       config_updates={"gpt": {"first_pass_per_problem": 0}})
    batch.change(
        lambda state: state["blocked_problems"].update(
            {key: "isolated" for key in PROBLEMS if key != "V4_03"}
        )
    )
    low = lambda: legacy_quota(batch, remaining=20)

    def first_answer(row, **kwargs):
        return candidate_response(
            candidate("step5", "first synthetic inference", dependencies=[item["evidence_id"]])
        )

    transports = ScriptedTransports(
        batch,
        clock,
        outcomes={"V4_03-step5-1": first_answer},
        quota_provider=low,
    )
    first = dispatch_one(batch, low(), transports)
    assert first is not None
    first_packet = prompt_packet(batch, first)
    assert "approved_evidence_snapshot" not in first_packet
    assert item["evidence_id"] not in json.dumps(first_packet)
    assert "UNAPPROVED-PROOF-MUST-NOT-LEAK" not in json.dumps(first_packet)
    pending = batch.status()["attempts"][0]["pending"]
    assert pending["dependencies"] == [item["evidence_id"]]
    assert pending["approved_dependencies"] == []
    assert pending["dependencies_are_untrusted"] is True

    _approve(library, item)
    citation = library.reference(item["evidence_id"], "step5", "synthetic proof step", [])
    assert library.reference_state(citation["reference_id"]) == "active"
    second = dispatch_one(batch, low(), transports)
    assert second is not None
    second_packet = prompt_packet(batch, second)
    assert item["evidence_id"] in json.dumps(second_packet["approved_evidence_snapshot"])

    library.revoke(item["evidence_id"], "offline acceptance revocation")
    assert library.reference_state(citation["reference_id"]) == "needs_review"
    revoke_events = library._events("evidence_revoke")
    assert len(revoke_events) == 1
    assert revoke_events[0]["payload"]["evidence_id"] == item["evidence_id"]
    third = dispatch_one(batch, low(), transports)
    assert third is not None
    third_packet = prompt_packet(batch, third)
    assert item["evidence_id"] not in json.dumps(third_packet)
    assert "UNAPPROVED-PROOF-MUST-NOT-LEAK" not in json.dumps(third_packet)


def test_r11_equal_priority_followups_rotate_and_do_not_require_peer_output(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    low = lambda: legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(batch, clock, quota_provider=low)
    for _ in range(5):
        row = dispatch_one(batch, low(), transports)
        assert row is not None and row["route"] == "step5"
    assert batch.status()["usage"]["gpt_tasks"] == 0

    original = batch.status()
    permuted = copy.deepcopy(original)
    permuted["attempts"] = list(reversed(permuted["attempts"]))
    first_original = batch.dispatch_decision(original, route="step5", now=clock())
    first_permuted = batch.dispatch_decision(permuted, route="step5", now=clock())
    assert first_original["jobs"][0]["problem"] == first_permuted["jobs"][0]["problem"]

    followups = []
    for _ in range(10):
        row = dispatch_one(batch, low(), transports)
        assert row is not None and row["route"] == "step5"
        followups.append(row["problem"])
    counts = Counter(followups)
    assert set(followups[:5]) == set(PROBLEMS)
    assert max(counts.values()) - min(counts.values()) <= 1
    assert counts == Counter({problem: 2 for problem in PROBLEMS})
    assert batch.status()["usage"]["gpt_tasks"] == 0


def test_r12_legacy_unknown_without_new_fields_is_not_promoted_to_success(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    row = {
        "attempt_id": "V4_03-step5-1",
        "problem": "V4_03",
        "route": "step5",
        "stage": "unknown",
        "outcome": None,
        "reserved": clock().isoformat(),
        "sent": clock().isoformat(),
    }
    seed_attempts(batch, [row])
    batch.reconcile(abandoned=True)
    saved = batch.status()["attempts"][0]
    assert saved["stage"] == "unknown"
    assert saved["outcome"] is None
    assert batch.status()["usage"]["step5_charged"] == 1


@pytest.mark.parametrize("bad_receipt", ["corrupt", "foreign"])
def test_r12_corrupt_or_foreign_receipt_is_isolated_from_valid_reconciliation(tmp_path, bad_receipt):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    rows = []
    for index, problem in enumerate(("V4_03", "V4_04"), start=1):
        attempt_id = f"{problem}-step5-{index}"
        rows.append(
            {
                "attempt_id": attempt_id,
                "task_id": attempt_id,
                "run_id": attempt_id,
                "call_id": attempt_id,
                "problem": problem,
                "route": "step5",
                "stage": "sending",
                "dispatch_id": canonical_hash({"test_dispatch": attempt_id}),
                "config_sha256": batch.config_hash,
                "request_summary_sha256": canonical_hash({"test_request": attempt_id}),
                "reserved": clock().isoformat(),
                "leased": clock().isoformat(),
                "sent": clock().isoformat(),
                "prompt_sha256": canonical_hash({"attempt_id": attempt_id}),
                "permit_id": canonical_hash({"permit": attempt_id}),
            }
        )
    seed_attempts(batch, rows)
    bad_path = batch.path / rows[0]["attempt_id"] / "receipt.json"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    if bad_receipt == "corrupt":
        bad_path.write_text("{broken-json", encoding="utf-8")
    else:
        atomic_write_json(
            bad_path,
            {
                "attempt_id": "foreign-attempt",
                "prompt_sha256": rows[0]["prompt_sha256"],
                "outcome": "candidate",
                "candidate": candidate("step5", "foreign candidate"),
                "finished": clock().isoformat(),
            },
        )
    write_receipt(batch, rows[1], value=candidate("step5", "valid second receipt"))

    batch.reconcile()
    status = batch.status()
    assert status["attempts"][0]["stage"] in {"sending", "unknown"}
    assert status["attempts"][0].get("outcome") is None
    assert status["attempts"][1]["stage"] == "done"
    assert status["attempts"][1]["outcome"] == "candidate"


def test_r12_config_change_is_rejected_without_mutating_old_state(tmp_path):
    batch = make_batch(tmp_path)
    batch.change(lambda state: state.update(acceptance_marker="preserve-me"))
    before = batch.state_path.read_bytes()
    config = read(batch.config_path)
    config["gpt"]["max_followups_per_problem"] = 3
    atomic_write_json(batch.config_path, config)
    changed = Batch(batch.config_path, batch.root, batch.id, batch.mode, batch.clock)
    with pytest.raises(ValueError, match="config|mode"):
        changed.status()
    assert batch.state_path.read_bytes() == before


def test_r12_archive_distinguishes_unknown_from_completed(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    high = lambda: legacy_quota(batch, remaining=80)
    low = lambda: legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(
        batch,
        clock,
        outcomes={"V4_03-step5-1": "timeout"},
        quota_provider=high,
    )
    completed = dispatch_one(batch, high(), transports)
    assert completed is not None and completed["route"] == "gpt"
    transports.quota_provider = low
    unknown = dispatch_one(batch, low(), transports)
    assert unknown is not None and unknown["route"] == "step5"
    batch.reconcile(abandoned=True)
    result = archive(batch)
    with zipfile.ZipFile(result["archive"]) as saved:
        report = json.loads(saved.read("report.json"))
    rows = {row["attempt_id"]: row for row in report["attempts"]}
    assert rows[completed["attempt_id"]]["stage"] == "done"
    assert rows[completed["attempt_id"]]["outcome"] == "candidate"
    assert rows[unknown["attempt_id"]]["stage"] == "unknown"
    assert rows[unknown["attempt_id"]]["outcome"] is None


def test_r13_step5_only_empty_probe_preserves_gpt_wait_and_cached_gate(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    low = lambda: legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(batch, clock, quota_provider=low)
    first = dispatch_one(batch, low(), transports)
    assert first is not None and first["route"] == "step5"
    before = batch.status()
    clock.advance(1)
    second = batch.reserve({})
    assert second is not None and second["route"] == "step5"
    after = batch.status()
    assert after["gpt_gate"] == before["gpt_gate"] == "quota_at_or_below_20"
    assert after["next_quota_check"] == before["next_quota_check"]


def test_r13_slow_offline_and_duplicate_quota_samples_never_unlock_gpt(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    now = clock()
    state = batch.status()
    assert batch.quota(state, None, now) == "unobserved"
    assert batch.quota(state, {}, now) == "unobserved"
    assert batch.quota(state, legacy_quota(batch, observed=now - timedelta(seconds=61)), now) == "quota_stale"
    assert batch.quota(state, monitor_quota(batch, read_status="offline"), now) == "offline"
    duplicate_state = batch.status()
    sample = monitor_quota(batch, query_id="query-duplicate")
    assert batch.quota(duplicate_state, sample, now) is None
    row = batch.reserve(sample)
    assert row is not None and row["route"] == "gpt"
    assert batch.begin(row, sample) is not None
    assert batch.final_gate(row, sample) == instant(batch.status()["deadline"])
    assert batch.quota(batch.status(), sample, now) == "quota_receipt_reused"


def test_r13_run_uses_scheduled_quota_check_and_keeps_authorized_step5_moving(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    low = lambda: legacy_quota(batch, remaining=20)
    transports = ScriptedTransports(batch, clock, default_outcome="closed", quota_provider=low)
    reserved = batch.reserve(low())
    assert reserved is not None and reserved["route"] == "step5"
    next_check = instant(batch.status()["next_quota_check"])
    probes = []

    def observe():
        probes.append(clock())
        assert clock() >= next_check, "GPT quota was reprobed before its scheduled recheck"
        return legacy_quota(batch, remaining=80)

    result = batch.run(observe, transports.as_dict(), wait_quota=False)
    assert probes == []
    assert result["usage"]["gpt_tasks"] == 0
    assert transports.receiver.calls
    assert all(call.route == "step5" for call in transports.receiver.calls)


def test_r14_no_jobs_with_budget_remaining_reports_every_problem_route_blocker(tmp_path):
    clock = FakeClock()
    batch = make_batch(tmp_path, clock=clock)
    rows = []
    for problem in PROBLEMS:
        direction = batch._direction_key(batch.cases[problem], "step5", ["same gap"], ())
        for index in (1, 2):
            attempt_id = f"{problem}-step5-{index}"
            value = candidate("step5", "same inference", gaps=["same gap"])
            row = {
                "attempt_id": attempt_id,
                "task_id": attempt_id,
                "problem": problem,
                "route": "step5",
                "stage": "done",
                "outcome": "candidate",
                "reserved": clock().isoformat(),
                "sent": clock().isoformat(),
                "finished": clock().isoformat(),
                "progress": False,
                "direction_key": direction,
                "inference_sha256": canonical_hash("same inference"),
                "prompt_sha256": canonical_hash({"attempt_id": attempt_id}),
                "pending": {
                    key: value[key] for key in ("statement", "assumptions", "unresolved_gaps", "dependencies")
                },
            }
            rows.append(row)
            write_receipt(batch, row, value=value)
    seed_attempts(batch, rows)
    batch.change(lambda state: state["blocked_problems"].update({"V4_03": "input_blocked"}))
    low = lambda: legacy_quota(batch, remaining=20)
    assert batch.reserve(low()) is None
    status = batch.status()
    assert status["state"] != "finished"
    assert status["usage"]["step5_charged"] == 10 < status["usage"]["limits"]["step5"]
    assert status["usage"]["gpt_tasks"] == 0 < status["usage"]["limits"]["gpt"]
    explanations = [item for item in status["last_decision"]["blockers"] if item["problem"] is not None]
    assert len(explanations) == 10
    by_scope = {(item["route"], item["problem"]): item for item in explanations}
    assert set(by_scope) == {(route, problem) for route in ("gpt", "step5") for problem in PROBLEMS}
    for item in explanations:
        assert item["blockers"]
        assert item["next_action"]
        assert isinstance(item["recoverable"], bool)
    assert {"input_blocked", "math_stagnation"} <= set(by_scope[("step5", "V4_03")]["blockers"])
    assert {"input_blocked", "quota_at_or_below_20"} <= set(by_scope[("gpt", "V4_03")]["blockers"])


def _seeded_outcome(seed: int, row: dict, prompt: str | None, max_tokens: int, clock: FakeClock) -> dict:
    digest = hashlib.sha256(f"{seed}:{row['attempt_id']}".encode("utf-8")).digest()
    choice = int.from_bytes(digest[:4], "big") % 100
    if choice < 55:
        clock.advance(choice % 7)
        return candidate_response(
            candidate(
                row["route"],
                f"seed {seed} inference {row['attempt_id']}",
                gaps=["state-machine gap"],
                handoff_decision="adopt" if row["route"] == "step5" else "reject",
                handoff_location="new_inference",
            )
        )
    if choice < 70:
        return empty_response()
    if choice < 80:
        return candidate_response({}, content="{invalid-json")
    if choice < 90:
        raise TimeoutError("seeded synthetic timeout")
    if choice < 95:
        return candidate_response(candidate(row["route"], "truncated"), finish_reason="length")
    return candidate_response(candidate(row["route"], "closed", gaps=[]))


def _run_state_machine_seed(seed: int, tmp_path: Path) -> StateMachineRun:
    clock = FakeClock()
    approved: dict[tuple[str, str], dict[str, dict]] = {}
    chain: list[dict] = []

    def snapshot(problem, route):
        return list(approved.get((problem, route), {}).values())

    def approved_ids(problem, route):
        return set(approved.get((problem, route), {}))

    batch = make_batch(tmp_path, clock=clock, batch_id=f"seed-{seed}", approved_snapshot=snapshot)
    receiver = IndependentReceiver(clock, instant(batch.config["gpt_no_new_tasks"]))
    reference = ReferenceLedger(batch)
    send_remaining = [80]

    def quota_provider():
        return legacy_quota(batch, remaining=send_remaining[0])

    def rebuild_transports():
        return ScriptedTransports(
            batch,
            clock,
            default_outcome=lambda row, prompt, max_tokens, clock: _seeded_outcome(
                seed, row, prompt, max_tokens, clock
            ),
            receiver=receiver,
            quota_provider=quota_provider,
        )

    transports = rebuild_transports()

    def event(name, **details):
        chain.append({"step": len(chain), "event": name, **details})

    def check():
        return reference.check(receiver)

    try:
        # Deterministic tracer prefix guarantees one real production send per seed.
        event("reserve", quota=80)
        first = reference.reserve(legacy_quota(batch, remaining=80), approved_ids)
        assert first is not None
        event("begin", attempt_id=first["attempt_id"])
        first_deadline = batch.begin(first, legacy_quota(batch, remaining=80))
        assert first_deadline is not None
        event("send", attempt_id=first["attempt_id"])
        batch.send(first, first_deadline, transports.as_dict())
        event("reconcile", abandoned=False)
        batch.reconcile()
        check()

        rng = random.Random(seed)
        for step in range(26):
            status = batch.status()
            choice = rng.choices(
                ["reserve", "begin", "send", "reconcile", "advance", "control", "restart", "approve", "revoke", "late_receipt"],
                weights=[24, 14, 20, 10, 10, 5, 5, 3, 2, 7],
            )[0]
            if choice == "reserve":
                mode = rng.choice(["high", "low", "none", "empty"])
                quota = {
                    "high": legacy_quota(batch, remaining=80),
                    "low": legacy_quota(batch, remaining=20),
                    "none": None,
                    "empty": {},
                }[mode]
                event("reserve", quota=mode)
                reference.reserve(quota, approved_ids)
            elif choice == "begin":
                reserved = [row for row in status["attempts"] if row["stage"] == "reserved"]
                if not reserved:
                    event("begin", skipped="no-reservation")
                else:
                    row = rng.choice(reserved)
                    remaining = rng.choice([80, 80, 20])
                    event("begin", attempt_id=row["attempt_id"], quota=remaining)
                    batch.begin(row, legacy_quota(batch, remaining=remaining))
            elif choice == "send":
                sending = [row for row in status["attempts"] if row["stage"] == "sending" and "sent" not in row]
                if not sending:
                    event("send", skipped="no-sending-lease")
                else:
                    row = rng.choice(sending)
                    send_remaining[0] = rng.choice([80, 80, 20])
                    event("send", attempt_id=row["attempt_id"], quota=send_remaining[0])
                    batch.send(row, instant(status["deadline"]), transports.as_dict())
            elif choice == "reconcile":
                abandoned = rng.choice([False, True])
                event("reconcile", abandoned=abandoned)
                batch.reconcile(abandoned=abandoned)
            elif choice == "advance":
                if rng.random() < 0.04:
                    target = rng.choice([instant(batch.config["gpt_no_new_tasks"]), instant(batch.config["hard_dispatch_stop"])])
                    event("advance", to=target.isoformat())
                    clock.now = target
                else:
                    seconds = rng.choice([1, 5, 30, 120])
                    event("advance", seconds=seconds)
                    clock.advance(seconds)
            elif choice == "control":
                command = rng.choice(["pause", "run", "run"])
                event("control", command=command)
                batch.control(command)
            elif choice == "restart":
                event("restart")
                batch = _driver(batch, approved_snapshot=snapshot)
                reference.batch = batch
                transports = rebuild_transports()
                batch.reconcile(abandoned=True)
            elif choice == "approve":
                problem = rng.choice(list(PROBLEMS))
                route = rng.choice(["gpt", "step5"])
                evidence_id = f"evidence-{seed}-{step}"
                event("approve", problem=problem, route=route, evidence_id=evidence_id)
                approved.setdefault((problem, route), {})[evidence_id] = {
                    "evidence_id": evidence_id,
                    "statement": f"approved synthetic {evidence_id}",
                    "proof_sha256": canonical_hash(evidence_id),
                }
            elif choice == "revoke":
                scopes = [scope for scope, values in approved.items() if values]
                if not scopes:
                    event("revoke", skipped="no-approved-evidence")
                else:
                    scope = rng.choice(scopes)
                    evidence_id = rng.choice(sorted(approved[scope]))
                    event("revoke", problem=scope[0], route=scope[1], evidence_id=evidence_id)
                    approved[scope].pop(evidence_id)
            else:
                pending = [
                    row
                    for row in status["attempts"]
                    if row["stage"] == "unknown"
                    or (row["stage"] == "sending" and "sent" in row and not (batch.path / row["attempt_id"] / "receipt.json").exists())
                ]
                if not pending:
                    event("late_receipt", skipped="no-pending-receipt")
                else:
                    row = rng.choice(pending)
                    outcome = rng.choice(["candidate", "empty_sse"])
                    event("late_receipt", attempt_id=row["attempt_id"], outcome=outcome)
                    write_receipt(
                        batch,
                        row,
                        outcome=outcome,
                        value=candidate(row["route"], f"late seed {seed} {row['attempt_id']}") if outcome == "candidate" else None,
                    )
                    batch.reconcile()
            check()

        event("final-reconcile", abandoned=True)
        batch.reconcile(abandoned=True)
        final = check()
        assert receiver.calls, "seed never exercised a physical transport call"
        return StateMachineRun(seed=seed, events=chain, receiver_calls=len(receiver.calls), final_status=final)
    except Exception as exc:
        artifact = tmp_path / f"joint-state-machine-seed-{seed}-failure.json"
        payload = {
            "seed": seed,
            "shortest_known_event_chain": chain,
            "minimality": "every proper prefix passed the post-event invariant check",
            "receiver_calls": [
                {
                    "route": call.route,
                    "attempt_id": call.attempt_id,
                    "permit_id": call.permit_id,
                    "at": call.at,
                }
                for call in receiver.calls
            ],
            "error": f"{type(exc).__name__}: {exc}",
        }
        artifact.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        raise AssertionError(
            f"seed={seed}; shortest_known_event_chain={json.dumps(chain, ensure_ascii=False)}; "
            f"artifact={artifact}; {type(exc).__name__}: {exc}"
        ) from exc


@pytest.mark.parametrize("seed", range(100))
def test_100_fixed_seed_state_machine_sequences(seed, tmp_path):
    run = _run_state_machine_seed(seed, tmp_path)
    assert run.receiver_calls >= 1
    assert run.final_status is not None

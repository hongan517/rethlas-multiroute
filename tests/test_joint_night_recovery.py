from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from joint_acceptance_helpers import ScriptedTransports, candidate, candidate_response, dispatch_one, empty_response, legacy_quota, write_receipt
from rethlas_step5 import joint_rerun
from rethlas_step5.joint_rerun import Batch, NotSent, release_unknown_capacity
from rethlas_step5.ledger import atomic_write_json
from rethlas_step5.multiroute import canonical_hash
from test_joint_night_26_review import NightTransports, allow_problems, make_night_batch, only_problem


def make_recovery_batch(tmp_path):
    batch = make_night_batch(tmp_path)
    config = json.loads(batch.config_path.read_text(encoding="utf-8"))
    config["gpt"].update(max_tasks=8, first_review_limit=6, rereview_limit=2)
    atomic_write_json(batch.config_path, config)
    auth_path = batch.config_path.parent / "authorization.json"
    auth = json.loads(auth_path.read_text(encoding="utf-8"))
    auth["config_sha256"] = canonical_hash(config)
    auth["budgets"]["gpt"] = 8
    auth["review_budgets"] = {"first": 6, "rereview": 2, "per_problem": 1}
    atomic_write_json(auth_path, auth)
    return Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)


def unknown_row(batch: Batch, problem: str = "V4_03", *, legacy_identity=False):
    only_problem(batch, problem)
    row = batch.reserve(legacy_quota(batch))
    assert row is not None

    def apply(state):
        match = next(item for item in state["attempts"] if item["attempt_id"] == row["attempt_id"])
        match.update(stage="unknown", sent=(batch.clock() - timedelta(hours=2)).isoformat(),
                     reconciliation_error="offline interrupted stream")
        if legacy_identity:
            for key in ("batch_id", "dispatch_id", "config_sha256", "request_summary_sha256", "permit_id"):
                match.pop(key, None)
    batch.change(apply)
    return next(item for item in batch.status()["attempts"] if item["attempt_id"] == row["attempt_id"])


def release_record(batch: Batch, row: dict, *, allow_followup: bool, state_sha256: str | None = None):
    record = {
        "format": "rethlas-unknown-capacity-release-v1",
        "batch_id": batch.id,
        "attempt_id": row["attempt_id"],
        "user_confirmed": True,
        "authorized_by": "offline-test",
        "reason": "explicit offline capacity recovery test",
        "state_sha256": state_sha256 or hashlib.sha256(batch.state_path.read_bytes()).hexdigest(),
        "dispatch_id": row.get("dispatch_id"),
        "config_sha256": row.get("config_sha256"),
        "prompt_sha256": row.get("prompt_sha256"),
        "sent": row["sent"],
        "min_age_seconds": 0,
        "release_local_capacity": True,
        "preserve_unknown": True,
        "allow_followup": allow_followup,
        "remote_terminal_state": "unknown",
        "process_check": {"checked_at": batch.clock().isoformat(), "active_processes": []},
    }
    for key, relative in (("request_sha256", "request.json"), ("dispatch_sha256", "dispatch.json")):
        path = batch.path / row["attempt_id"] / relative
        if path.is_file():
            record[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return record


def release_capacity(batch, record_path, row, **kwargs):
    record = json.loads(record_path.read_text(encoding="utf-8"))
    kwargs.setdefault("now", batch.clock())
    return release_unknown_capacity(
        batch.state_path, record_path,
        allowed_releases={(batch.id, row["attempt_id"]): record["allow_followup"]}, **kwargs,
    )


def test_recovery_budget_configuration_is_authorized(tmp_path):
    batch = make_recovery_batch(tmp_path)
    assert batch.gpt_limit == 8
    assert batch.gpt_first_review_limit == 6
    assert batch.gpt_rereview_limit == 2


def test_release_unknown_capacity_preserves_unknown_and_is_idempotent(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))

    first = release_capacity(batch, record_path, row, now=batch.clock())
    second = release_capacity(batch, record_path, row, now=batch.clock())
    assert first["released"] is True and first["idempotent"] is False
    assert second["released"] is True and second["idempotent"] is True
    state = json.loads(batch.state_path.read_text(encoding="utf-8"))
    stored = state["attempts"][0]
    assert stored["stage"] == "unknown"
    assert stored["local_capacity_state"] == "released"
    assert stored["capacity_release"]["allow_followup"] is True
    assert not (batch.path / row["attempt_id"] / "receipt.json").exists()
    capacity = batch.review_joint_capacity(current_state=state)
    assert capacity["shared_step5_active"] == 0
    assert capacity["available_slots"] == 1


def test_release_unknown_capacity_supports_legacy_identity_without_followup(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch, "V6_02", legacy_identity=True)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=False))
    release_capacity(batch, record_path, row, now=batch.clock())
    stored = batch.status()["attempts"][0]
    assert stored["stage"] == "unknown"
    assert stored["capacity_release"]["allow_followup"] is False
    assert batch._night_released_unknown(batch.status(), "V6_02") is None
    decision = batch.dispatch_decision(batch.status(), route="step5")
    assert not any(job.get("reason") == "unknown_capacity_recovery" for job in decision["jobs"])


def test_release_unknown_capacity_rejects_wrong_state_hash(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True, state_sha256="0" * 64))
    with pytest.raises(ValueError, match="state|hash|changed"):
        release_capacity(batch, record_path, row, now=batch.clock())


def test_released_unknown_allows_one_new_recovery_attempt(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))
    release_capacity(batch, record_path, row, now=batch.clock())

    transports = NightTransports(batch)
    recovered = dispatch_one(batch, transports.quota(), transports)
    assert recovered["attempt_id"] == "V4_03-step5-2"
    assert recovered["task_type"] == "night_step5_recovery"
    assert recovered["recovery_of"] == "V4_03-step5-1"
    packet = json.loads(json.loads((batch.path / recovered["attempt_id"] / "request.json").read_text(encoding="utf-8"))["messages"][0]["content"].split("\n", 1)[1])
    assert packet["problem"].startswith("## Statement")
    assert "previous_candidate" not in packet


def test_coverage_precedes_single_v4_03_recovery_attempt(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch, "V4_03")
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))
    release_capacity(batch, record_path, row, now=batch.clock())
    batch.change(lambda state: state.update(blocked_problems={key: "offline-test" for key in batch.cases if key not in {"V4_03", "V4_04"}}))

    transports = NightTransports(batch)
    quota = legacy_quota(batch, remaining=20)
    decision = batch.dispatch_decision(batch.status(), route="step5")
    assert decision["jobs"][0]["problem"] == "V4_04"
    assert decision["jobs"][0]["reason"] == "night_step5_first"
    coverage = dispatch_one(batch, quota, transports)
    assert coverage is not None and coverage["problem"] == "V4_04"

    decision = batch.dispatch_decision(batch.status(), route="step5")
    assert decision["jobs"][0]["problem"] == "V4_03"
    assert decision["jobs"][0]["reason"] == "unknown_capacity_recovery"
    recovered = dispatch_one(batch, quota, transports)
    assert recovered is not None and recovered["attempt_id"] == "V4_03-step5-2"
    assert recovered["task_type"] == "night_step5_recovery"
    assert recovered["recovery_of"] == "V4_03-step5-1"
    assert recovered["possible_duplicate_billing"] is True
    assert recovered["max_tokens"] == 32768
    assert batch.dispatch_decision(batch.status(), route="step5")["jobs"] == []
    assert batch.reserve(quota) is None
    assert batch.status()["state"] in {"finished", "waiting_quota"}
    assert "reconciliation_next_check" not in batch.status()


def test_late_receipt_reconciles_unknown_and_blocks_duplicate_recovery(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))
    release_capacity(batch, record_path, row, now=batch.clock())
    write_receipt(batch, row, value=candidate("step5", "late trusted result", kind="complete_candidate"))
    batch.reconcile()
    stored = next(item for item in batch.status()["attempts"] if item["attempt_id"] == row["attempt_id"])
    assert stored["stage"] == "done" and stored["outcome"] == "candidate"
    decision = batch.dispatch_decision(batch.status(), route="step5")
    assert not any(job.get("reason") == "unknown_capacity_recovery" for job in decision["jobs"])


def test_no_followup_released_unknown_does_not_block_independent_first_draft(tmp_path):
    batch = make_night_batch(tmp_path)
    allow_problems(batch, {"V6_02"})
    row = unknown_row(batch, "V6_02")
    record_path = tmp_path / "release-v6-no-followup.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=False))
    release_capacity(batch, record_path, row)
    decision = batch.dispatch_decision(batch.status(), route="step5")
    assert not any("reconciliation_required" in item["blockers"] for item in decision["blockers"])
    assert any(job["problem"] == "V6_02" and job["reason"] == "night_step5_first" for job in decision["jobs"])
    transports = NightTransports(batch)
    sent = dispatch_one(batch, transports.quota(), transports)
    assert sent is not None and sent["problem"] == "V6_02"
    after = batch.dispatch_decision(batch.status(), route="step5")
    assert not any(item["problem"] == "V6_02" and "reconciliation_required" in item["blockers"]
                   for item in after["blockers"])


def test_late_original_receipt_does_not_reopen_v4_03_recovery_retry(tmp_path):
    batch = make_night_batch(tmp_path)
    source = unknown_row(batch, "V4_03")
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, source, allow_followup=True))
    release_capacity(batch, record_path, source)
    transports = ScriptedTransports(batch, batch.clock, outcomes={"V4_03-step5-2": "truncated"})
    recovered = dispatch_one(batch, legacy_quota(batch, remaining=20), transports)
    assert recovered is not None and recovered["attempt_id"] == "V4_03-step5-2"
    write_receipt(batch, source, value=candidate("step5", "late original result", kind="complete_candidate"))
    batch.reconcile()
    batch.clock.advance(1)
    assert dispatch_one(batch, legacy_quota(batch, remaining=20), transports) is None
    assert [row["attempt_id"] for row in batch.status()["attempts"]] == ["V4_03-step5-1", "V4_03-step5-2"]
    assert batch.status()["usage"]["step5_charged"] == 2


def test_unreconciled_late_receipt_blocks_v4_03_new_attempt(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch, "V4_03")
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))
    release_capacity(batch, record_path, row, now=batch.clock())
    write_receipt(batch, row, value=candidate("step5", "late trusted result", kind="complete_candidate"))

    decision = batch.dispatch_decision(batch.status(), route="step5")
    assert any(item["problem"] == "V4_03" and "reconciliation_required" in item["blockers"]
               for item in decision["blockers"])
    assert not any(job["problem"] == "V4_03" for job in decision["jobs"])
    batch.reconcile()
    assert not any(job["problem"] == "V4_03" for job in batch.dispatch_decision(batch.status(), route="step5")["jobs"])


def test_late_receipt_after_recovery_reservation_cancels_unsent_attempt(tmp_path):
    batch = make_night_batch(tmp_path)
    source = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, source, allow_followup=True))
    release_capacity(batch, record_path, source, now=batch.clock())
    quota = legacy_quota(batch, remaining=20)
    reserved = batch.reserve(quota)
    assert reserved is not None and reserved["recovery_of"] == source["attempt_id"]

    write_receipt(batch, source, value=candidate("step5", "late trusted result", kind="complete_candidate"))
    assert batch.begin(reserved, quota) is None
    state = batch.status()
    assert all(item["attempt_id"] != reserved["attempt_id"] for item in state["attempts"])
    assert state["usage"]["step5_charged"] == 1
    assert reserved["permit_id"] not in state["consumed_permits"]
    assert state["cancelled_reservations"][0]["attempt_id"] == reserved["attempt_id"]
    assert state["cancelled_reservations"][0]["reason"] == "late_receipt"
    assert not (batch.path / reserved["attempt_id"]).exists()
    assert list((batch.path / "cancelled").glob(f"{reserved['attempt_id']}-*/request.json"))
    batch.reconcile()
    assert next(item for item in batch.status()["attempts"] if item["attempt_id"] == source["attempt_id"])["stage"] == "done"
    assert not any(job.get("reason") == "unknown_capacity_recovery"
                   for job in batch.dispatch_decision(batch.status(), route="step5")["jobs"])


def test_late_receipt_after_begin_blocks_final_gate_without_consuming_permit(tmp_path):
    batch = make_night_batch(tmp_path)
    source = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, source, allow_followup=True))
    release_capacity(batch, record_path, source, now=batch.clock())
    quota = legacy_quota(batch, remaining=20)
    reserved = batch.reserve(quota)
    assert reserved is not None and batch.begin(reserved, quota) is not None

    write_receipt(batch, source, value=candidate("step5", "late trusted result", kind="complete_candidate"))
    with pytest.raises(NotSent):
        batch.final_gate(reserved, quota)
    state = batch.status()
    assert all(item["attempt_id"] != reserved["attempt_id"] for item in state["attempts"])
    assert state["usage"]["step5_charged"] == 1
    assert reserved["permit_id"] not in state["consumed_permits"]
    assert state["cancelled_reservations"][0]["reason"] == "late_receipt"
    assert not (batch.path / reserved["attempt_id"]).exists()


def test_recover_candidate_payload_handles_real_format_errors():
    from rethlas_step5.joint_rerun import recover_candidate_payload

    value = candidate("step5", "recoverable inference", kind="complete_candidate")
    control = json.dumps(value, ensure_ascii=False).replace("Public synthetic derivation.", "Public\nsynthetic derivation.")
    unquoted = json.dumps(value, ensure_ascii=False)
    unquoted = unquoted.replace('"proof_or_counterexample":', "proof_or_counterexample:")
    unquoted = unquoted.replace('"unresolved_gaps":', "unresolved_gaps:")
    missing = dict(value)
    missing.pop("new_inference")

    recovered_control, meta_control = recover_candidate_payload(control)
    recovered_unquoted, meta_unquoted = recover_candidate_payload(unquoted)
    recovered_missing, meta_missing = recover_candidate_payload(json.dumps(missing, ensure_ascii=False))
    assert recovered_control["proof_or_counterexample"] == "Public\nsynthetic derivation."
    assert recovered_unquoted["proof_or_counterexample"] == value["proof_or_counterexample"]
    assert recovered_missing["new_inference"] == ""
    assert meta_control["method"] == "json_strict_false"
    assert meta_unquoted["method"] == "quote_known_keys"
    assert meta_missing["missing_fields"] == ["new_inference"]
    with pytest.raises(ValueError, match="recover|truncat|JSON"):
        recover_candidate_payload(json.dumps(value)[:120])


@pytest.mark.parametrize("problem,transform,expected_reviewable", [
    ("V4_02", "unquoted", True),
    ("V4_01", "missing", False),
])
def test_offline_format_recovery_uses_diagnostic_without_new_send(tmp_path, problem, transform, expected_reviewable):
    batch = make_night_batch(tmp_path)
    only_problem(batch, problem)
    value = candidate("step5", "offline recovered inference", kind="complete_candidate")
    content = json.dumps(value, ensure_ascii=False)
    if transform == "unquoted":
        content = content.replace('"proof_or_counterexample":', "proof_or_counterexample:")
    else:
        value = dict(value)
        value.pop("new_inference")
        content = json.dumps(value, ensure_ascii=False)

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = content
        return response

    transports = ScriptedTransports(batch, batch.clock, outcomes={f"{problem}-step5-1": invalid_json})
    first = dispatch_one(batch, legacy_quota(batch), transports)
    assert first is not None and first["outcome"] in {"invalid_json", "schema_error"}
    assert batch.status()["usage"]["step5_charged"] == 1

    recovered = batch.recover_format_failures()
    assert [item["attempt_id"] for item in recovered] == [f"{problem}-step5-1"]
    assert recovered[0]["reviewable"] is expected_reviewable
    state = batch.status()
    row = state["attempts"][0]
    assert row["format_recovery"]["reviewable"] is expected_reviewable
    assert state["usage"]["step5_charged"] == 1
    assert (batch.path / f"{problem}-step5-1" / "receipt.json").is_file()
    assert (batch.path / f"{problem}-step5-1" / "recovery" / "original-content.txt").is_file()
    record = json.loads((batch.path / f"{problem}-step5-1" / "recovery" / "recovery-record.json").read_text(encoding="utf-8"))
    assert record["model_calls"] == 0
    if expected_reviewable:
        assert row["outcome"] == "candidate"
        recovered_candidate = batch._night_candidate(row)
        assert recovered_candidate is not None
        assert recovered_candidate["proof_or_counterexample"] == value["proof_or_counterexample"]
    else:
        assert row["outcome"] == "schema_error"
        assert batch._night_candidate(row) is None


def test_recovered_candidate_parent_supports_review_return_repair(tmp_path):
    batch = make_recovery_batch(tmp_path)
    only_problem(batch, "V4_02")
    value = candidate("step5", "offline recovered inference", kind="complete_candidate")
    content = json.dumps(value, ensure_ascii=False).replace('"proof_or_counterexample":', "proof_or_counterexample:")

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = content
        return response

    scripted = ScriptedTransports(batch, batch.clock, outcomes={"V4_02-step5-1": invalid_json})
    first = dispatch_one(batch, legacy_quota(batch), scripted)
    assert first is not None and first["outcome"] == "invalid_json"
    assert batch.recover_format_failures()[0]["reviewable"] is True

    transports = NightTransports(batch)
    review = dispatch_one(batch, transports.quota(), transports)  # type: ignore[arg-type]
    assert review is not None and review["task_type"] == "night_first_review"
    assert batch.status()["reviews"]["V4_02-step5-1"]["decision"] == "return"

    repair = dispatch_one(batch, transports.quota(), transports)  # type: ignore[arg-type]
    assert repair is not None and repair["task_type"] == "night_step5_repair"
    assert repair["parent"] == "V4_02-step5-1"
    assert repair["outcome"] == "candidate"
    receipt_path = batch.path / repair["attempt_id"] / "receipt.json"
    assert receipt_path.is_file()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["candidate_delta"]["new_inference"] == "repaired synthetic inference"
    assert batch._night_candidate(repair) is not None


@pytest.mark.parametrize("problem", ["V4_02", "V4_01"])
def test_format_recovery_rejects_transformations_beyond_authorized_method(tmp_path, problem):
    batch = make_night_batch(tmp_path)
    only_problem(batch, problem)
    value = candidate("step5", "offline recovered inference", kind="complete_candidate")
    content = json.dumps(value, ensure_ascii=False).replace('"proof_or_counterexample":', "proof_or_counterexample:")
    if problem == "V4_02":
        content = content.replace("offline recovered inference", "offline\nrecovered inference")

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = content
        return response

    transports = ScriptedTransports(batch, batch.clock, outcomes={f"{problem}-step5-1": invalid_json})
    dispatch_one(batch, legacy_quota(batch), transports)
    with pytest.raises(ValueError, match="transformation|recover|JSON"):
        batch.recover_format_failures()


def test_format_recovery_skips_problems_outside_authorized_set(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V1_01")
    value = candidate("step5", "not authorized for recovery", kind="complete_candidate")

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = "{not-json"
        return response

    transports = ScriptedTransports(batch, batch.clock, outcomes={"V1_01-step5-1": invalid_json})
    first = dispatch_one(batch, legacy_quota(batch), transports)
    assert first is not None and first["outcome"] == "invalid_json"
    assert batch.recover_format_failures() == []
    assert batch.status()["attempts"][0]["outcome"] == "invalid_json"


def test_format_recovery_rejects_diagnostic_substitution_from_foreign_body(tmp_path):
    batch = make_recovery_batch(tmp_path)
    only_problem(batch, "V2_02")
    value = candidate("step5", "Original proof body", kind="complete_candidate")

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = "{not-json"
        return response

    transports = ScriptedTransports(batch, batch.clock, outcomes={"V2_02-step5-1": invalid_json})
    dispatch_one(batch, legacy_quota(batch), transports)
    diagnostic_path = batch.path / "V2_02-step5-1" / "step5" / "V2_02-step5-1.diagnostic.json"
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    foreign = json.dumps(candidate("step5", "Foreign proof body", kind="complete_candidate"))
    foreign = foreign.replace("Foreign proof body", "Foreign\nproof body")
    diagnostic["response"]["content"] = foreign
    atomic_write_json(diagnostic_path, diagnostic)
    with pytest.raises(ValueError, match="wire|diagnostic|response"):
        batch.recover_format_failures()
    assert not list(batch.path.glob("V2_02-step5-1/recovered-candidate.json"))


def test_format_recovery_requires_dispatch_provenance(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_02")
    value = candidate("step5", "offline recovered inference", kind="complete_candidate")
    content = json.dumps(value, ensure_ascii=False).replace('"proof_or_counterexample":', "proof_or_counterexample:")

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = content
        return response

    transports = ScriptedTransports(batch, batch.clock, outcomes={"V4_02-step5-1": invalid_json})
    dispatch_one(batch, legacy_quota(batch), transports)
    (batch.path / "V4_02-step5-1" / "dispatch.json").unlink()
    with pytest.raises(ValueError, match="dispatch|provenance|工件|溯源"):
        batch.recover_format_failures()
    assert not (batch.path / "V4_02-step5-1" / "recovery").exists()


def test_format_recovery_preserves_original_content_bytes_and_hash(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V2_02")
    value = candidate("step5", "offline recovered inference", kind="complete_candidate")
    content = json.dumps(value, ensure_ascii=False).replace("offline recovered inference", "offline\nrecovered inference")

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = content
        return response

    transports = ScriptedTransports(batch, batch.clock, outcomes={"V2_02-step5-1": invalid_json})
    dispatch_one(batch, legacy_quota(batch), transports)
    recovered = batch.recover_format_failures()
    assert [item["attempt_id"] for item in recovered] == ["V2_02-step5-1"]
    run = batch.path / "V2_02-step5-1"
    original = (run / "recovery" / "original-content.txt").read_bytes()
    assert original == content.encode("utf-8")
    record = json.loads((run / "recovery" / "recovery-record.json").read_text(encoding="utf-8"))
    assert record["original_content_sha256"] == hashlib.sha256(original).hexdigest()
    assert batch._night_candidate(batch.status()["attempts"][0]) is not None


def test_format_recovery_rejects_receipt_byte_hash_change(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_02")
    value = candidate("step5", "offline recovered inference", kind="complete_candidate")
    content = json.dumps(value, ensure_ascii=False).replace('"proof_or_counterexample":', "proof_or_counterexample:")

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = content
        return response

    transports = ScriptedTransports(batch, batch.clock, outcomes={"V4_02-step5-1": invalid_json})
    dispatch_one(batch, legacy_quota(batch), transports)
    receipt_path = batch.path / "V4_02-step5-1" / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="receipt|hash"):
        batch.recover_format_failures()
    assert not (batch.path / "V4_02-step5-1" / "recovery").exists()


def test_format_recovery_rejects_tampered_source_receipt(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_02")
    value = candidate("step5", "offline recovered inference", kind="complete_candidate")
    content = json.dumps(value, ensure_ascii=False).replace('"proof_or_counterexample":', "proof_or_counterexample:")

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = content
        return response

    transports = ScriptedTransports(batch, batch.clock, outcomes={"V4_02-step5-1": invalid_json})
    dispatch_one(batch, legacy_quota(batch), transports)
    batch.recover_format_failures()
    row = batch.status()["attempts"][0]
    assert batch._night_candidate(row) is not None
    (batch.path / "V4_02-step5-1" / "receipt.json").write_text("{}", encoding="utf-8")
    assert batch._night_candidate(row) is None


def test_four_length_failures_retry_once_at_65536(tmp_path):
    batch = make_night_batch(tmp_path)
    quota = legacy_quota(batch)
    for key in ("V1_03", "V1_05", "V2_03", "V3_03"):
        only_problem(batch, key)
        if key == "V1_03":
            first_response = "truncated"
        else:
            def first_response(**kwargs):
                return empty_response(failure_kind="reasoning_only_length", finish_reason="length",
                                      terminal_state="confirmed_failure", transport="sse", done_received=True,
                                      stream_complete=True, reasoning_chars=1000,
                                      usage={"completion_tokens": 1000, "completion_tokens_details": {"reasoning_tokens": 1000}})
        transports = ScriptedTransports(batch, batch.clock, outcomes={
            f"{key}-step5-1": first_response,
            f"{key}-step5-2": "closed",
        })
        first = dispatch_one(batch, quota, transports)
        assert first is not None and first["finish_reason"] == "length"
        batch.clock.advance(1)
        second = dispatch_one(batch, quota, transports)
        assert second is not None and second["task_type"] == "technical_retry"
        assert second["retry_of"] == first["attempt_id"]
        assert second["max_tokens"] == 65536
        request = json.loads((batch.path / second["attempt_id"] / "request.json").read_text(encoding="utf-8"))
        assert request["max_tokens"] == 65536
        decision = batch.dispatch_decision(batch.status(), route="step5")
        assert not any(job.get("task_type") == "technical_retry" for job in decision["jobs"])


def test_gpt_first_review_priority_prefers_core_multi_impact_candidate(tmp_path):
    batch = make_recovery_batch(tmp_path)
    allow_problems(batch, {"V1_01", "V4_03", "V4_04", "V6_02"})
    rows = []
    for index, key in enumerate(("V1_01", "V6_02", "V4_04", "V4_03"), start=1):
        attempt_id = f"{key}-step5-1"
        row = {
            "attempt_id": attempt_id, "task_id": attempt_id, "run_id": attempt_id, "call_id": attempt_id,
            "problem": key, "route": "step5", "stage": "done", "outcome": "candidate",
            "batch_id": batch.id, "config_sha256": batch.config_hash, "dispatch_id": f"dispatch-{index}",
            "prompt_sha256": f"prompt-{index}", "request_summary_sha256": f"summary-{index}",
            "permit_id": f"permit-{index}", "finished": batch.clock().isoformat(),
            "inference_sha256": canonical_hash(f"inference-{key}"),
        }
        rows.append(row)
        value = candidate(
            "step5", f"inference-{key}", kind="local_lemma" if key == "V4_04" else "complete_candidate",
            dependencies=["V1_01", "V2_01"] if key == "V4_03" else [],
        )
        write_receipt(batch, row, value=value)

    def apply(state):
        state["attempts"].extend(rows)
    batch.change(apply)
    batch.change(lambda state: state.update(quota=legacy_quota(batch), gpt_gate=None))
    decision = batch.dispatch_decision(batch.status(), route="gpt")
    assert decision["jobs"][0]["problem"] == "V4_03"
    assert decision["jobs"][0]["task_type"] == "night_first_review"


def test_gpt_defers_noncore_candidates_until_first_coverage_completes(tmp_path):
    batch = make_recovery_batch(tmp_path)
    allow_problems(batch, {"V1_01", "V4_04"})
    transports = NightTransports(batch)
    first = dispatch_one(batch, transports.quota(), transports)
    assert first is not None and first["problem"] == "V1_01"
    decision = batch.dispatch_decision(batch.status(), route="gpt")
    assert not any(job["problem"] == "V1_01" for job in decision["jobs"])
    coverage = dispatch_one(batch, transports.quota(), transports)
    assert coverage is not None and coverage["problem"] == "V4_04"
    decision = batch.dispatch_decision(batch.status(), route="gpt")
    assert any(job["problem"] == "V1_01" for job in decision["jobs"])


@pytest.mark.parametrize("quota_mode", [
    "source_failure", "forbidden", "quota_receipt_stale", "quota_snapshot_error", "quota_pool_mismatch", "weekly_exhausted",
])
def test_night_live_preflight_keeps_step5_available_when_gpt_quota_is_untrusted(tmp_path, monkeypatch, quota_mode):
    from scripts.run_joint_rerun import preflight

    batch = make_night_batch(tmp_path)
    head = "a" * 40
    artifact = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    receipt_path = tmp_path / "release-receipt.json"
    batch.config["local"].update({
        "commit": head,
        "release_receipt": str(receipt_path),
        "rerun_ready": True,
        "codex_cutoff_attested": True,
        "step5_wrapper_attested": True,
        "codex_exe": sys.executable,
        "quota_script": sys.executable,
        "artifact_sha256": {"codex_exe": artifact, "quota_script": artifact, "step5_script": "a" * 64},
    })
    atomic_write_json(batch.config_path, batch.config)
    atomic_write_json(receipt_path, {
        "head": head, "offline_acceptance": "passed", "rerun_ready": True,
        "config_sha256": hashlib.sha256(batch.config_path.read_bytes()).hexdigest(),
        "artifact_sha256": batch.config["local"]["artifact_sha256"],
    })

    def git_run(command, **kwargs):
        if "rev-parse" in command:
            return subprocess.CompletedProcess(command, 0, stdout=head + "\n", stderr="")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    class FakeLive:
        def __init__(self, cfg, current_batch):
            if quota_mode == "source_failure":
                self.last_diagnostic = {"status": "script_timeout"}
            elif quota_mode == "forbidden":
                self.last_diagnostic = {"status": "quota_insufficient", "reason": "ordinary_usage_forbidden"}
            elif quota_mode == "weekly_exhausted":
                self.last_diagnostic = {"status": "ok"}
            else:
                self.last_diagnostic = {"status": quota_mode}

        def authenticated(self):
            return True

        def observe(self):
            if quota_mode in {"forbidden", "weekly_exhausted"}:
                return {"weekly_remaining": 0, "weekly_reset": (batch.clock() + timedelta(days=1)).isoformat(),
                        "remaining": 50}
            return None

    monkeypatch.setattr("scripts.run_joint_rerun.subprocess.run", git_run)
    monkeypatch.setattr("scripts.run_joint_rerun.validate_step5_binding", lambda cfg: ([], {}))
    monkeypatch.setattr("scripts.run_joint_rerun.Live", FakeLive)
    result = preflight(batch, live=True, observe=True)
    assert result["engineering_ready"] is True
    assert result["dispatch_ready"] is False
    assert result["step5_ready"] is True
    assert result["gpt_ready"] is False
    assert result["waiting_quota"] is True
    assert result["ready"] is True
    assert result["blockers"] == []


def write_resume_release(batch, *, gpt_budget=8, first=6, rereview=2, step5_updates=None, local_updates=None):
    config = json.loads(batch.config_path.read_text(encoding="utf-8"))
    config["hard_dispatch_stop"] = "2026-12-21T04:21:21+00:00"
    config["gpt_no_new_tasks"] = "2026-12-21T03:51:21+00:00"
    config["gpt"].update(max_tasks=gpt_budget, first_review_limit=first, rereview_limit=rereview)
    if step5_updates:
        config["step5"].update(step5_updates)
    config["local"].update(commit="b" * 40, rerun_ready=True, codex_cutoff_attested=True,
                           step5_wrapper_attested=True)
    if local_updates:
        config["local"].update(local_updates)
    auth_path = batch.config_path.parent / "authorization-resume.json"
    config["batch_authorization"] = auth_path.name
    new_path = batch.config_path.parent / "plan-resume.json"
    atomic_write_json(new_path, config)
    auth = json.loads((batch.config_path.parent / "authorization.json").read_text(encoding="utf-8"))
    auth.update(config_sha256=canonical_hash(config), absolute_cutoff=config["hard_dispatch_stop"],
                gpt_no_new_tasks=config["gpt_no_new_tasks"])
    auth["budgets"]["gpt"] = gpt_budget
    auth["review_budgets"] = {"first": first, "rereview": rereview, "per_problem": 1}
    if local_updates and "artifact_sha256" in local_updates:
        auth["wrapper_sha256"] = local_updates["artifact_sha256"].get("step5_script", auth.get("wrapper_sha256"))
    atomic_write_json(auth_path, auth)
    receipt_path = batch.config_path.parent / "release-resume.json"
    config["local"]["release_receipt"] = str(receipt_path)
    atomic_write_json(new_path, config)
    auth["config_sha256"] = canonical_hash(config)
    atomic_write_json(auth_path, auth)
    atomic_write_json(receipt_path, {
        "head": config["local"]["commit"], "offline_acceptance": "passed", "rerun_ready": True,
        "config_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
        "artifact_sha256": config["local"]["artifact_sha256"],
        "previous_config_path": str(batch.config_path),
        "previous_config_sha256": batch.config_hash,
    })
    return new_path, receipt_path, config


def add_prior_first_reviews(batch, count):
    def apply(state):
        for index in range(count):
            state["attempts"].append({
                "attempt_id": f"gpt-prior-first-{index + 1}", "batch_id": batch.id, "route": "gpt",
                "problem": list(batch.cases)[index], "stage": "done", "outcome": "review",
                "task_type": "night_first_review", "config_sha256": batch.config_hash,
                "finished": batch.clock().isoformat(),
            })
        usage = state.setdefault("usage", {})
        usage["gpt_tasks"] = usage.get("gpt_tasks", 0) + count
    batch.change(apply)


def test_night_resume_budget_increase_requires_three_prior_first_reviews(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))
    release_capacity(batch, record_path, row)
    batch.control("pause")
    before = batch.state_path.read_bytes()
    new_path, receipt_path, _ = write_resume_release(batch)
    changed = Batch(new_path, batch.root, batch.id, "dry", batch.clock)
    with pytest.raises(ValueError, match="prior|first|budget|usage|先|审查|预算"):
        changed.adopt_release(new_path, receipt_path, batch.config_hash, "unauthorized budget increase probe")
    assert batch.state_path.read_bytes() == before


@pytest.mark.parametrize("change_kind", ["capacity_pool", "wrapper_hash"])
def test_night_release_adoption_rejects_operational_setting_changes(tmp_path, change_kind):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))
    release_capacity(batch, record_path, row)
    batch.control("pause")
    before = batch.state_path.read_bytes()
    step5_updates = ({"capacity_pool_root": str(tmp_path / "different-empty-pool")}
                     if change_kind == "capacity_pool" else None)
    local_updates = ({"artifact_sha256": {"step5_script": "b" * 64}}
                     if change_kind == "wrapper_hash" else None)
    new_path, receipt_path, _ = write_resume_release(
        batch, gpt_budget=5, first=3, rereview=2,
        step5_updates=step5_updates, local_updates=local_updates,
    )
    changed = Batch(new_path, batch.root, batch.id, "dry", batch.clock)
    with pytest.raises(ValueError, match="operational|capacity|transport|setting|wrapper|容量|设置"):
        changed.adopt_release(new_path, receipt_path, batch.config_hash, "operational setting change probe")
    assert batch.state_path.read_bytes() == before


def test_legacy_v6_02_released_unknown_cannot_create_recovery_job(tmp_path):
    batch = make_night_batch(tmp_path)
    allow_problems(batch, {"V6_02"})
    row = unknown_row(batch, "V6_02")
    record_path = tmp_path / "release-v6-no-followup.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=False))
    release_capacity(batch, record_path, row)

    def tamper(state):
        stored = next(item for item in state["attempts"] if item["attempt_id"] == row["attempt_id"])
        stored["batch_id"] = "joint-20261219"
        stored["attempt_id"] = "V6_02-step5-2"
        stored["capacity_release"]["allow_followup"] = True

    batch.change(tamper)
    decision = batch.dispatch_decision(batch.status(), route="step5")
    assert not any(job.get("reason") == "unknown_capacity_recovery" for job in decision["jobs"])
    assert any(item["problem"] == "V6_02" and "reconciliation_required" in item["blockers"]
               for item in decision["blockers"])


@pytest.mark.parametrize("gate", ["begin", "final_gate"])
def test_legacy_v6_02_persisted_recovery_reservation_is_blocked(tmp_path, gate):
    batch = make_night_batch(tmp_path)
    allow_problems(batch, {"V6_02"})
    source = unknown_row(batch, "V6_02")
    record_path = tmp_path / "release-v6-followup.json"
    atomic_write_json(record_path, release_record(batch, source, allow_followup=True))
    release_capacity(batch, record_path, source)
    quota = legacy_quota(batch)
    reserved = batch.reserve(quota)
    assert reserved is not None and reserved["recovery_of"] == source["attempt_id"]
    if gate == "final_gate":
        assert batch.begin(reserved, quota) is not None

    def tamper(state):
        stored_recovery = next(item for item in state["attempts"] if item["attempt_id"] == reserved["attempt_id"])
        stored_source = next(item for item in state["attempts"]
                             if item is not stored_recovery and item["attempt_id"] == source["attempt_id"])
        stored_source.update(batch_id="joint-20261219", attempt_id="V6_02-step5-2")
        stored_recovery.update(attempt_id="V6_02-step5-3", recovery_of="V6_02-step5-2",
                               source="V6_02-step5-2")

    batch.change(tamper)
    stored = next(item for item in batch.status()["attempts"] if item["attempt_id"] == "V6_02-step5-3")
    if gate == "begin":
        assert batch.begin(stored, quota) is None
    else:
        with pytest.raises(NotSent):
            batch.final_gate(stored, quota)
    state = batch.status()
    assert all(item["attempt_id"] != "V6_02-step5-3" for item in state["attempts"])
    assert stored["permit_id"] not in state["consumed_permits"]
    assert state["cancelled_reservations"][-1]["reason"] == "recovery_source_changed"


def test_format_recovery_rejects_candidate_record_substitution(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_02")
    value = candidate("step5", "offline recovered inference", kind="complete_candidate")
    content = json.dumps(value, ensure_ascii=False).replace('"proof_or_counterexample":', "proof_or_counterexample:")

    def invalid_json(**kwargs):
        response = candidate_response(value, transport="sse", done_received=True, stream_complete=True,
                                      terminal_state="confirmed")
        response["content"] = content
        return response

    transports = ScriptedTransports(batch, batch.clock, outcomes={"V4_02-step5-1": invalid_json})
    dispatch_one(batch, legacy_quota(batch), transports)
    batch.recover_format_failures()
    stored = next(item for item in batch.status()["attempts"] if item["attempt_id"] == "V4_02-step5-1")
    run = batch.path / "V4_02-step5-1"
    foreign = candidate("step5", "foreign substituted proof", kind="complete_candidate")
    atomic_write_json(run / "recovery" / "recovered-candidate.json", foreign)
    record = json.loads((run / "recovery" / "recovery-record.json").read_text(encoding="utf-8"))
    record["candidate_sha256"] = canonical_hash(foreign)
    atomic_write_json(run / "recovery" / "recovery-record.json", record)
    decision = batch.dispatch_decision(batch.status(), route="gpt")
    assert not any(job["problem"] == "V4_02" for job in decision["jobs"])
    assert batch._night_candidate(stored) is None


def test_night_release_adoption_rejects_changed_problem_inputs(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))
    release_capacity(batch, record_path, row)
    batch.control("pause")
    before = batch.state_path.read_bytes()

    changed_dir = tmp_path / "changed-inputs"
    changed_dir.mkdir()
    changed_problem = changed_dir / "problem.md"
    changed_problem.write_text("Changed problem input.\n", encoding="utf-8")
    changed_hash = hashlib.sha256(changed_problem.read_bytes()).hexdigest()
    config = json.loads(batch.config_path.read_text(encoding="utf-8"))
    for task in config["tasks"]:
        task["problem_sha256"] = changed_hash
    config["local"].update({
        "commit": "b" * 40,
        "release_receipt": str(changed_dir / "release-receipt.json"),
        "rerun_ready": True,
        "codex_cutoff_attested": True,
        "step5_wrapper_attested": True,
    })
    config["batch_authorization"] = "authorization.json"
    new_path = changed_dir / "plan.json"
    atomic_write_json(new_path, config)
    auth = json.loads((batch.config_path.parent / "authorization.json").read_text(encoding="utf-8"))
    auth["config_sha256"] = canonical_hash(config)
    atomic_write_json(changed_dir / "authorization.json", auth)
    receipt_path = changed_dir / "release-receipt.json"
    atomic_write_json(receipt_path, {
        "head": "b" * 40,
        "offline_acceptance": "passed",
        "rerun_ready": True,
        "config_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
        "artifact_sha256": config["local"]["artifact_sha256"],
        "previous_config_path": str(batch.config_path),
        "previous_config_sha256": batch.config_hash,
    })
    changed = Batch(new_path, batch.root, batch.id, "dry", batch.clock)
    with pytest.raises(ValueError, match="input|problem|reference|goal|绑定|输入"):
        changed.adopt_release(new_path, receipt_path, batch.config_hash, "changed input probe")
    assert batch.state_path.read_bytes() == before


def test_adopt_resume_release_updates_absolute_deadlines_without_resetting_ledger(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch)
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))
    release_capacity(batch, record_path, row, now=batch.clock())
    batch.control("pause")
    batch.change(lambda state: state.update(quota={"observed": "2026-12-20T15:59:00+00:00", "remaining": 77},
                                            next_quota_check="2026-12-20T16:00:00+00:00"))
    add_prior_first_reviews(batch, 3)
    before = batch.status()
    old_hash = batch.config_hash

    config = json.loads(batch.config_path.read_text(encoding="utf-8"))
    config["hard_dispatch_stop"] = "2026-12-21T04:21:21+00:00"
    config["gpt_no_new_tasks"] = "2026-12-21T03:51:21+00:00"
    config["gpt"].update(max_tasks=8, first_review_limit=6, rereview_limit=2)
    config["local"].update(commit="b" * 40, rerun_ready=True, codex_cutoff_attested=True,
                           step5_wrapper_attested=True)
    auth_path = batch.config_path.parent / "authorization-resume.json"
    config["batch_authorization"] = auth_path.name
    new_path = batch.config_path.parent / "plan-resume.json"
    atomic_write_json(new_path, config)
    auth = json.loads((batch.config_path.parent / "authorization.json").read_text(encoding="utf-8"))
    auth.update(config_sha256=canonical_hash(config), absolute_cutoff=config["hard_dispatch_stop"],
                gpt_no_new_tasks=config["gpt_no_new_tasks"])
    auth["budgets"]["gpt"] = 8
    auth["review_budgets"] = {"first": 6, "rereview": 2, "per_problem": 1}
    atomic_write_json(auth_path, auth)
    receipt_path = tmp_path / "release-resume.json"
    atomic_write_json(receipt_path, {
        "head": config["local"]["commit"], "offline_acceptance": "passed", "rerun_ready": True,
        "config_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
        "artifact_sha256": config["local"]["artifact_sha256"],
        "previous_config_path": str(batch.config_path),
        "previous_config_sha256": old_hash,
    })

    adopted = Batch(new_path, batch.root, batch.id, "dry", batch.clock)
    adopted.adopt_release(new_path, receipt_path, old_hash, "Authorized four-hour resume window")
    after = adopted.status()
    assert after["deadline"] == config["hard_dispatch_stop"]
    assert after["gpt_stop"] == config["gpt_no_new_tasks"]
    assert after["attempts"] == before["attempts"]
    assert after["usage"]["step5_charged"] == before["usage"]["step5_charged"]
    assert after["batch_authorization"]["config_sha256"] == canonical_hash(config)
    assert after["release_history"][-1]["previous_deadline"] == before["deadline"]
    assert after["release_history"][-1]["previous_gpt_stop"] == before["gpt_stop"]
    assert after["release_history"][-1]["previous_quota"] == before["quota"]
    assert after["release_history"][-1]["previous_next_quota_check"] == before["next_quota_check"]
    assert not after.get("quota")
    assert not after.get("next_quota_check")


def test_state_read_retries_windows_sharing_violation(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    atomic_write_json(path, {"control": "pause"})
    real_read = Path.read_bytes
    calls = []

    def flaky_read(self):
        if self == path:
            calls.append(self)
            if len(calls) == 1:
                raise PermissionError("Windows sharing violation")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", flaky_read)
    assert joint_rerun.read(path) == {"control": "pause"}
    assert len(calls) == 2


def test_state_change_retries_windows_sharing_violation(tmp_path, monkeypatch):
    batch = make_recovery_batch(tmp_path)
    real_write = joint_rerun.atomic_write_json
    calls = []

    def flaky_write(path, state):
        calls.append(path)
        if len(calls) == 1:
            raise PermissionError("Windows sharing violation")
        return real_write(path, state)

    monkeypatch.setattr(joint_rerun, "atomic_write_json", flaky_write)
    batch.change(lambda state: state.update(control="pause"))
    assert len(calls) == 2
    assert batch.status()["control"] == "pause"


def test_capacity_release_rejects_unapproved_identity(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch, "V1_01")
    record_path = tmp_path / "release.json"
    atomic_write_json(record_path, release_record(batch, row, allow_followup=True))
    with pytest.raises(ValueError, match="scope|authorized|identity"):
        release_unknown_capacity(batch.state_path, record_path, now=batch.clock(), allowed_releases={})
    assert "local_capacity_state" not in batch.status()["attempts"][0]


def test_legacy_v6_02_release_rejects_followup(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch, "V6_02", legacy_identity=True)
    state = json.loads(batch.state_path.read_text(encoding="utf-8"))
    state["batch_id"] = "joint-20261219"
    state["attempts"][0]["attempt_id"] = "V6_02-step5-2"
    atomic_write_json(batch.state_path, state)
    row = state["attempts"][0]
    record_path = tmp_path / "release-v6.json"
    record = release_record(batch, row, allow_followup=True)
    record["batch_id"] = "joint-20261219"
    atomic_write_json(record_path, record)
    with pytest.raises(ValueError, match="V6_02|followup|补发|重发"):
        release_unknown_capacity(
            batch.state_path, record_path, now=batch.clock(),
            allowed_releases={("joint-20261219", "V6_02-step5-2"): True},
        )


def test_capacity_release_rejects_active_process_or_sending_row(tmp_path):
    batch = make_night_batch(tmp_path)
    row = unknown_row(batch)
    record_path = tmp_path / "release.json"
    record = release_record(batch, row, allow_followup=True)
    record["process_check"]["active_processes"] = ["python.exe:1234"]
    atomic_write_json(record_path, record)
    with pytest.raises(ValueError, match="process|active"):
        release_unknown_capacity(batch.state_path, record_path, now=batch.clock(),
                                 allowed_releases={(batch.id, row["attempt_id"]): True})

    record = release_record(batch, row, allow_followup=True)
    atomic_write_json(record_path, record)
    batch.change(lambda state: state["attempts"].append({
        "attempt_id": "V4_05-step5-1", "task_id": "V4_05-step5-1", "problem": "V4_05",
        "route": "step5", "stage": "sending", "sent": batch.clock().isoformat(),
    }))
    # Refresh the authorized state hash after adding the active send.
    record["state_sha256"] = hashlib.sha256(batch.state_path.read_bytes()).hexdigest()
    atomic_write_json(record_path, record)
    with pytest.raises(ValueError, match="process|active|sending|reserved"):
        release_unknown_capacity(batch.state_path, record_path, now=batch.clock(),
                                 allowed_releases={(batch.id, row["attempt_id"]): True})

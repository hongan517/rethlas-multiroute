"""R07 F regressions for verified gap identity and handoff collaboration.

The collaborative contract exercised here is additive:

* a candidate identifies an unresolved gap with ``gap_id``, ``gap_version`` and
  ``premise_version``;
* ``status()["collaboration"]["gap_beneficiaries"]`` counts distinct problem
  IDs for each verified identity;
* a handoff is identified by source version, gap version and target, and moves
  through ``reserved`` -> ``sent`` -> ``returned`` before independent review;
* adoption requires a verifiable ``handoff_location`` and is never approval;
* unreviewed text changes are ``unevaluated``, not mathematical progress.

All transports and receipts in this module are synthetic and local.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from joint_acceptance_helpers import (
    ScriptedTransports,
    candidate,
    candidate_response,
    legacy_quota,
    make_batch,
    seed_attempts,
    write_receipt,
)
from rethlas_step5.joint_rerun import FIELDS, make_prompt, normalize_candidate, read
from rethlas_step5.multiroute import canonical_hash
from scripts.run_joint_rerun import archive


def _batch(tmp_path: Path):
    return make_batch(
        tmp_path,
        config_updates={"gpt": {"first_pass_per_problem": 0}},
    )


def _isolate(batch, problem: str = "V4_03") -> None:
    batch.change(
        lambda state: state["blocked_problems"].update(
            {key: "isolated" for key in batch.cases if key != problem}
        )
    )


def _candidate_attempt(
    batch,
    problem: str,
    route: str,
    number: int,
    *,
    inference: str,
    gap_id: str = "G-shared",
    gap_version: str = "gap-v1",
    premise_version: str = "premise-v1",
    gaps: tuple[str, ...] = ("shared gap",),
    progress: bool = True,
):
    value = candidate(
        route,
        inference,
        gaps=list(gaps),
        gap_id=gap_id,
        gap_version=gap_version,
        premise_version=premise_version,
    )
    attempt_id = f"{problem}-{route}-{number}"
    row = {
        "attempt_id": attempt_id,
        "task_id": attempt_id,
        "run_id": attempt_id,
        "call_id": attempt_id,
        "problem": problem,
        "route": route,
        "stage": "done",
        "outcome": "candidate",
        "reserved": batch.clock().isoformat(),
        "sent": batch.clock().isoformat(),
        "finished": batch.clock().isoformat(),
        "progress": progress,
        "prompt_sha256": canonical_hash({"attempt_id": attempt_id}),
        "inference_sha256": canonical_hash(inference),
        "direction_key": canonical_hash(
            {"attempt_id": attempt_id, "gap_id": gap_id, "gap_version": gap_version}
        ),
        "pending": {
            field: value[field]
            for field in FIELDS
        },
    }
    row["pending"].update(
        candidate_id=attempt_id,
        gap_id=gap_id,
        gap_version=gap_version,
        premise_version=premise_version,
    )
    write_receipt(batch, row, value=value)
    return row


def _seed_gap_scenario(batch, *, shared: bool) -> list[dict]:
    rows = [
        _candidate_attempt(
            batch,
            "V4_03",
            "step5",
            1,
            inference="first V4_03 inference",
        ),
        _candidate_attempt(
            batch,
            "V4_03",
            "step5",
            2,
            inference="second V4_03 inference",
        ),
    ]
    if shared:
        rows.append(
            _candidate_attempt(
                batch,
                "V4_04",
                "step5",
                1,
                inference="V4_04 inference",
            )
        )
    seed_attempts(batch, rows)
    return rows


def _beneficiary_record(status: dict) -> dict:
    records = status["collaboration"]["gap_beneficiaries"]
    matches = [
        item
        for item in records
        if item.get("gap_id") == "G-shared"
        and item.get("gap_version") == "gap-v1"
        and item.get("premise_version") == "premise-v1"
    ]
    assert len(matches) == 1
    return matches[0]


def _handoff_record(batch, *, source_id: str | None = None) -> dict:
    handoffs = batch.status()["handoffs"]
    if source_id is not None:
        handoffs = [item for item in handoffs if item.get("source_id") == source_id]
    assert len(handoffs) == 1
    return handoffs[0]


def _prepare_cross_route(batch, target_route: str) -> tuple[dict, dict]:
    _isolate(batch)
    source_route = "step5" if target_route == "gpt" else "gpt"
    source = _candidate_attempt(
        batch,
        "V4_03",
        source_route,
        1,
        inference=f"{source_route} source inference",
    )
    own = _candidate_attempt(
        batch,
        "V4_03",
        target_route,
        1,
        inference=f"{target_route} own inference",
    )
    seed_attempts(batch, [source, own])
    return source, own


def _sent_target(batch, target_route: str = "step5") -> tuple[dict, object]:
    _prepare_cross_route(batch, target_route)
    quota = legacy_quota(batch, remaining=80 if target_route == "gpt" else 20)
    row = batch.reserve(quota)
    assert row is not None and row["route"] == target_route
    deadline = batch.begin(row, quota)
    assert deadline is not None
    batch.final_gate(row, {})
    return row, deadline


def _send_return(batch, row: dict, deadline, value: dict) -> None:
    def answer(**_kwargs):
        return candidate_response(value)

    transports = ScriptedTransports(
        batch,
        batch.clock,
        default_outcome=answer,
        quota_provider=lambda: legacy_quota(batch, remaining=20),
    )
    batch.send(row, deadline, {**transports.as_dict(), "managed_gate": True})
    batch.reconcile()


@pytest.mark.parametrize("shared,expected", [(True, 2), (False, 1)])
def test_gap_beneficiary_summary_counts_distinct_problems(tmp_path, shared, expected):
    batch = _batch(tmp_path)
    _seed_gap_scenario(batch, shared=shared)

    record = _beneficiary_record(batch.status())

    assert record["problem_count"] == expected
    assert record["problem_ids"] == (["V4_03", "V4_04"] if shared else ["V4_03"])


@pytest.mark.parametrize("shared,expected", [(True, "shared_gap"), (False, "open_gap")])
def test_shared_gap_priority_uses_distinct_beneficiary_problems(tmp_path, shared, expected):
    batch = _batch(tmp_path)
    _seed_gap_scenario(batch, shared=shared)

    status = batch.status()
    decision = batch.dispatch_decision(
        status,
        route="step5",
        problem="V4_03",
        now=batch.clock(),
    )
    job = next(item for item in decision["jobs"] if item["problem"] == "V4_03")

    assert job["reason"] == expected


@pytest.mark.parametrize(
    "changed",
    [
        {"gap_version": "gap-v2"},
        {"premise_version": "premise-v2"},
    ],
)
def test_gap_identity_does_not_cross_versions(tmp_path, changed):
    batch = _batch(tmp_path)
    first = _candidate_attempt(batch, "V4_03", "step5", 1, inference="first")
    second = _candidate_attempt(
        batch,
        "V4_04",
        "step5",
        1,
        inference="second",
        **changed,
    )
    seed_attempts(batch, [first, second])

    record = _beneficiary_record(batch.status())
    assert record["problem_count"] == 1
    decision = batch.dispatch_decision(
        batch.status(),
        route="step5",
        problem="V4_03",
        now=batch.clock(),
    )
    job = next(item for item in decision["jobs"] if item["problem"] == "V4_03")
    assert job["reason"] == "open_gap"


def test_new_source_and_gap_version_reopens_cross_route_handoff(tmp_path):
    batch = _batch(tmp_path)
    _isolate(batch)
    old_source = _candidate_attempt(
        batch,
        "V4_03",
        "gpt",
        1,
        inference="old source",
        gap_version="gap-v1",
    )
    own = _candidate_attempt(batch, "V4_03", "step5", 1, inference="own")
    seed_attempts(batch, [old_source, own])
    old_handoff = {
        "handoff_id": canonical_hash(
            {
                "source_id": old_source["attempt_id"],
                "gap_version": "gap-v1",
                "target_route": "step5",
                "target_problem": "V4_03",
            }
        ),
        "source_id": old_source["attempt_id"],
        "source_version": old_source["attempt_id"],
        "gap_id": "G-shared",
        "gap_version": "gap-v1",
        "premise_version": "premise-v1",
        "target_route": "step5",
        "target_problem": "V4_03",
        "stage": "returned",
        "receiver_attempt_id": own["attempt_id"],
        "decision": "reject",
        "decision_location": None,
        "used": False,
        "approved": False,
    }
    batch.change(lambda state: state["handoffs"].append(old_handoff))
    new_source = _candidate_attempt(
        batch,
        "V4_03",
        "gpt",
        2,
        inference="new source",
        gap_version="gap-v2",
    )
    seed_attempts(batch, [new_source])

    status = batch.status()
    decision = batch.dispatch_decision(
        status,
        route="step5",
        problem="V4_03",
        now=batch.clock(),
    )
    job = next(item for item in decision["jobs"] if item["problem"] == "V4_03")
    assert job["reason"] == "cross_route_gap"

    reserved = batch.reserve(legacy_quota(batch, remaining=20))
    assert reserved is not None and reserved["source"] == new_source["attempt_id"]
    handoffs = batch.status()["handoffs"]
    assert len(handoffs) == 2
    current = next(item for item in handoffs if item["source_id"] == new_source["attempt_id"])
    assert current["handoff_id"] != old_handoff["handoff_id"]
    assert current["source_version"] == new_source["attempt_id"]
    assert current["gap_version"] == "gap-v2"
    assert current["stage"] == "reserved"
    assert "sent" not in current and "returned_at" not in current


def test_same_source_gap_and_target_does_not_create_duplicate_handoff(tmp_path):
    batch = _batch(tmp_path)
    source, own = _prepare_cross_route(batch, "step5")
    matching = {
        "handoff_id": canonical_hash(
            {
                "source_id": source["attempt_id"],
                "gap_version": "gap-v1",
                "target_route": "step5",
                "target_problem": "V4_03",
            }
        ),
        "source_id": source["attempt_id"],
        "source_version": source["attempt_id"],
        "gap_id": "G-shared",
        "gap_version": "gap-v1",
        "premise_version": "premise-v1",
        "target_route": "step5",
        "target_problem": "V4_03",
        "stage": "returned",
        "receiver_attempt_id": own["attempt_id"],
        "decision": "reject",
        "used": False,
        "approved": False,
    }
    batch.change(lambda state: state["handoffs"].append(matching))

    reserved = batch.reserve(legacy_quota(batch, remaining=20))
    assert reserved is not None and reserved["route"] == "step5"
    handoffs = batch.status()["handoffs"]
    assert len(handoffs) == 1
    assert handoffs[0]["handoff_id"] == matching["handoff_id"]


def test_handoff_lifecycle_distinguishes_reserved_sent_and_returned(tmp_path):
    batch = _batch(tmp_path)
    _prepare_cross_route(batch, "step5")
    quota = legacy_quota(batch, remaining=20)

    reserved = batch.reserve(quota)
    assert reserved is not None and reserved["route"] == "step5"
    handoff = _handoff_record(batch)
    assert handoff["stage"] == "reserved"
    assert "sent" not in handoff and "returned_at" not in handoff
    assert batch.status()["usage"]["handoffs_reserved"] == 1
    assert batch.status()["usage"]["handoffs_sent"] == 0
    assert batch.status()["usage"]["handoffs_returned"] == 0

    assert batch.begin(reserved, quota) is not None
    assert _handoff_record(batch)["stage"] == "reserved"

    deadline = batch.final_gate(reserved, {})
    handoff = _handoff_record(batch)
    assert handoff["stage"] == "sent"
    assert handoff["sent_at"]
    assert "returned_at" not in handoff
    assert batch.status()["usage"]["handoffs_reserved"] == 0
    assert batch.status()["usage"]["handoffs_sent"] == 1
    assert batch.status()["usage"]["handoffs_returned"] == 0

    _send_return(
        batch,
        reserved,
        deadline,
        candidate(
            "step5",
            "returned synthetic inference",
            handoff_decision="adopt",
            handoff_location="new_inference",
        ),
    )
    handoff = _handoff_record(batch)
    assert handoff["stage"] == "returned"
    assert handoff["sent_at"] and handoff["returned_at"]
    assert handoff["receiver_attempt_id"] == reserved["attempt_id"]
    assert handoff["decision"] == "adopt"
    assert handoff["decision_location"] == "new_inference"
    assert handoff["used"] is True
    assert handoff["approved"] is False
    assert batch.status()["usage"]["handoffs_reserved"] == 0
    assert batch.status()["usage"]["handoffs_sent"] == 0
    assert batch.status()["usage"]["handoffs_returned"] == 1


@pytest.mark.parametrize("route", ["gpt", "step5"])
def test_production_prompt_requires_bidirectional_handoff_response(tmp_path, route):
    batch = _batch(tmp_path)
    handoff = {
        "source_id": "V4_03-step5-1",
        "gap_id": "G-shared",
        "gap_version": "gap-v1",
        "premise_version": "premise-v1",
        "unresolved_gaps": ["shared gap"],
    }
    own = candidate(route, "own previous inference")

    prompt = make_prompt(
        batch.config_path,
        batch.cases["V4_03"],
        route,
        handoff,
        own,
    )

    for field in ("handoff_decision", "handoff_location", "handoff_reason"):
        assert field in prompt
    assert "adopt" in prompt and "reject" in prompt
    assert "not approval" in prompt.lower() or "not an approval" in prompt.lower()
    packet = json.loads(prompt.split("\n", 1)[1])
    assert packet["pending_other_route"]["gap_id"] == "G-shared"
    assert packet["own_previous_candidate"]["new_inference"] == "own previous inference"


@pytest.mark.parametrize("target_route", ["gpt", "step5"])
def test_both_routes_return_handoff_response_through_production_path(tmp_path, target_route):
    batch = _batch(tmp_path)
    row, deadline = _sent_target(batch, target_route)
    prompt = read(batch.path / row["attempt_id"] / "request.json")["messages"][0]["content"]
    assert "handoff_decision" in prompt
    assert "handoff_location" in prompt

    if target_route == "step5":
        value = candidate(
            target_route,
            "step5 adopts the peer gap",
            handoff_decision="adopt",
            handoff_location="new_inference",
        )
    else:
        value = candidate(
            target_route,
            "gpt rejects the peer gap",
            handoff_decision="reject",
            handoff_reason="premise version differs",
        )
    _send_return(batch, row, deadline, value)

    handoff = _handoff_record(batch)
    assert handoff["stage"] == "returned"
    assert handoff["receiver_attempt_id"] == row["attempt_id"]
    assert handoff["decision"] == value["handoff_decision"]
    assert handoff["used"] is (target_route == "step5")
    assert handoff["approved"] is False


@pytest.mark.parametrize(
    "invalid",
    [
        {"handoff_decision": "maybe"},
        {"handoff_decision": "adopt", "handoff_location": 123},
        {"handoff_decision": "reject", "handoff_reason": "   "},
    ],
)
def test_protocol_rejects_invalid_handoff_response_fields(invalid):
    value = candidate("step5", "synthetic inference")
    value.update(invalid)
    with pytest.raises(ValueError):
        normalize_candidate(value)


def test_protocol_preserves_valid_optional_handoff_responses():
    normalize_candidate(
        candidate(
            "step5",
            "synthetic inference",
            handoff_decision="adopt",
            handoff_location="new_inference",
        )
    )
    normalize_candidate(
        candidate(
            "gpt",
            "synthetic inference",
            handoff_decision="reject",
            handoff_reason="different premise version",
        )
    )
    normalize_candidate(candidate("step5", "independent synthetic inference"))


def test_missing_location_is_not_use_and_self_report_is_not_approval(tmp_path):
    batch = _batch(tmp_path)
    row, deadline = _sent_target(batch, "step5")
    _send_return(
        batch,
        row,
        deadline,
        candidate(
            "step5",
            "self-reported adoption without a location",
            handoff_decision="adopt",
            handoff_approved=True,
            approved=True,
        ),
    )

    handoff = _handoff_record(batch)
    assert handoff["stage"] == "returned"
    assert handoff["decision"] == "adopt"
    assert handoff["decision_location"] is None
    assert handoff["used"] is False
    assert handoff["approved"] is False
    assert batch.status()["usage"]["approved"] == 0
    assert batch.status()["approved_versions"] == {}


def test_valid_use_still_requires_independent_approval_and_can_be_revoked(tmp_path):
    batch = _batch(tmp_path)
    row, deadline = _sent_target(batch, "step5")
    _send_return(
        batch,
        row,
        deadline,
        candidate(
            "step5",
            "self-reported adoption with a location",
            handoff_decision="adopt",
            handoff_location="new_inference",
            handoff_approved=True,
            approved=True,
        ),
    )

    handoff = _handoff_record(batch)
    assert handoff["used"] is True
    assert handoff["approved"] is False
    assert batch.status()["usage"]["approved"] == 0

    batch.approve_version(
        "V4_03",
        "step5",
        row["attempt_id"],
        "independent-reviewer",
        "synthetic independent review evidence",
    )
    assert _handoff_record(batch)["stage"] == "approved"
    assert _handoff_record(batch)["approved"] is True

    batch.revoke_approval(
        "V4_03",
        "step5",
        row["attempt_id"],
        "synthetic revocation",
    )
    handoff = _handoff_record(batch)
    assert handoff["stage"] == "needs_review"
    assert handoff["revocation_reason"] == "synthetic revocation"
    assert batch.status()["revoked_versions"][0]["revocation_reason"] == "synthetic revocation"


def test_reworded_inference_is_unevaluated_not_progress(tmp_path):
    batch = _batch(tmp_path)
    _isolate(batch)
    first = _candidate_attempt(
        batch,
        "V4_03",
        "step5",
        1,
        inference="The estimate x <= y follows from the hypothesis.",
    )
    seed_attempts(batch, [first])
    quota = legacy_quota(batch, remaining=20)
    second = batch.reserve(quota)
    assert second is not None and second["parent"] == first["attempt_id"]
    deadline = batch.begin(second, quota)
    assert deadline is not None
    batch.final_gate(second, {})
    _send_return(
        batch,
        second,
        deadline,
        candidate(
            "step5",
            "Under the same hypothesis, one obtains the bound x <= y.",
        ),
    )

    saved = next(
        item
        for item in batch.status()["attempts"]
        if item["attempt_id"] == second["attempt_id"]
    )
    assert saved["inference_sha256"] != first["inference_sha256"]
    assert saved["progress"] is False
    assert saved["progress_assessment"] == "unevaluated"


def test_repeated_unevaluated_candidates_do_not_claim_stagnation(tmp_path):
    batch = _batch(tmp_path)
    _isolate(batch)
    rows = [
        _candidate_attempt(
            batch,
            "V4_03",
            "step5",
            number,
            inference=f"unevaluated synthetic wording {number}",
            progress=False,
        )
        for number in (1, 2)
    ]
    direction = batch._direction_key(batch.cases["V4_03"], "step5", ["shared gap"], ())
    for row in rows:
        row["direction_key"] = direction
        row["progress_assessment"] = "unevaluated"
    seed_attempts(batch, rows)

    decision = batch.status()["current_decision"]
    assert "math_stagnation" not in {
        blocker
        for item in decision["blockers"]
        for blocker in item["blockers"]
    }
    assert batch.reserve(legacy_quota(batch, remaining=80)) is not None


def test_archive_exports_handoff_loop_revocation_blockers_and_redacted_diagnostics(tmp_path):
    batch = _batch(tmp_path)
    row, deadline = _sent_target(batch, "step5")
    _send_return(
        batch,
        row,
        deadline,
        candidate(
            "step5",
            "archived synthetic adoption",
            handoff_decision="adopt",
            handoff_location="new_inference",
        ),
    )
    batch.approve_version(
        "V4_03",
        "step5",
        row["attempt_id"],
        "independent-reviewer",
        "synthetic independent review evidence",
    )
    batch.revoke_approval(
        "V4_03",
        "step5",
        row["attempt_id"],
        "synthetic archive revocation",
    )
    batch.change(
        lambda state: (
            state["blocked_problems"].update({"V4_04": "synthetic input blocker"}),
            state["reconciliation"].update(
                {
                    "V4_04-step5-9": {
                        "reason": "Bearer " + "syntheticToken1234567890 C:\\Users\\Private\\file",
                        "auto_resend_allowed": False,
                    }
                }
            ),
        )
    )

    result = archive(batch)
    with zipfile.ZipFile(result["archive"]) as saved:
        report = json.loads(saved.read("report.json"))
        assert report["handoffs"]
        handoff = report["handoffs"][0]
        assert handoff["handoff_id"]
        assert handoff["source_id"]
        assert handoff["target_problem"] == "V4_03"
        assert handoff["target_route"] == "step5"
        assert handoff["stage"] == "needs_review"
        assert handoff.get("use_location", handoff.get("decision_location")) == "new_inference"
        assert handoff["revocation_reason"] == "synthetic archive revocation"
        transitions = [item["to"] for item in handoff["history"]]
        assert {"reserved", "sent", "returned", "approved", "needs_review"} <= set(transitions)
        assert report["revoked_versions"][0]["revocation_reason"] == "synthetic archive revocation"
        assert report["blocked_problems"]["V4_04"] == "synthetic input blocker"
        diagnostic = report["reconciliation"]["V4_04-step5-9"]["reason"]
        assert "[REDACTED]" in diagnostic
        assert "syntheticToken1234567890" not in json.dumps(report)
        assert "Private" not in json.dumps(report)
        assert not any(
            name.endswith(("request.json", "receipt.json", "events.jsonl", "ledger.json"))
            for name in saved.namelist()
        )
        for line in saved.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ")
            assert hashlib.sha256(saved.read(name)).hexdigest() == digest
        assert saved.testzip() is None

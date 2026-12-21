"""Run the E01-E10 offline integration audit with fail-closed external-action sentinels."""
from __future__ import annotations

import argparse
import contextlib
import difflib
import hashlib
import io
import inspect
import json
import os
import re
import socket
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rethlas_step5.multiroute import GroupStore, MultirouteError, canonical_hash, read_json
from rethlas_step5.multiroute_audit import ExternalActionAudit, ExternalActionBlocked, external_action_sentinel
from rethlas_step5.multiroute_budget import BudgetLedger
from rethlas_step5.multiroute_evidence import EvidenceLibrary
from rethlas_step5.multiroute_integration import (
    ScriptedTransport,
    build_help_request,
    cite_candidate_evidence,
    create_integration_store,
    deliver_help_request,
    extract_local_lemmas,
    find_approved_evidence,
    make_integration_adapters,
    map_integration_payload,
    preview_history_v1_04,
    submit_candidate_lemmas,
    validate_integration_task,
)
from rethlas_step5.multiroute_scheduler import MultirouteScheduler


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def execution_identity():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    modules = {}
    for obj in (GroupStore, cite_candidate_evidence, EvidenceLibrary, MultirouteScheduler):
        path = Path(inspect.getfile(obj)).resolve()
        modules[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"head": head, "module_sha256": modules}


def _protected_history_summary(history_root, acceptance_summary_path):
    summary = json.loads(Path(acceptance_summary_path).read_text(encoding="utf-8"))
    history = summary["history"]
    report_entry = history["report_validation"]["files"][0]
    report = Path(history_root) / report_entry["report"]
    raw = report.read_bytes()
    normalized = raw.replace(b"\r\n", b"\n")
    return {
        "protected_history_unchanged": history["checks"]["protected_history_unchanged"],
        "protected_file_count": history["protected_file_count"],
        "protected_manifest_sha256": history["protected_manifest_sha256"],
        "historical_evidence": history["evidence"]["counts"],
        "physical_request_ids_available": history["physical_request_ids_available"],
        "source_lineage_gaps": history["evidence_gaps"],
        "report_validation": {
            "original_status": report_entry["status"],
            "original_mismatch_preserved": report_entry["status"] == "mismatch" and not report_entry["hash_matches"],
            "raw_bytes": len(raw),
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "crlf_count": raw.count(b"\r\n"),
            "normalized_lf_bytes": len(normalized),
            "normalized_lf_sha256": hashlib.sha256(normalized).hexdigest(),
            "expected_bytes": report_entry["expected_bytes"],
            "expected_sha256": report_entry["expected_sha256"],
            "normalized_matches_expected": len(normalized) == report_entry["expected_bytes"]
            and hashlib.sha256(normalized).hexdigest() == report_entry["expected_sha256"],
        },
        "notes": [
            "Historical acceptance remains incomplete with exit code 2.",
            "No historical expectation or source file was modified.",
            "Private source paths and private proof content are intentionally omitted.",
        ],
    }


def _candidate(route_id, version=1, proof=None, statement="S_n<1", **extra):
    if extra:
        raise ValueError("scripted candidates must use only the shared Explore contract fields")
    proof = proof or f"proof-{route_id}-v{version}"
    return {"branch": route_id, "current_conclusion": "complete",
            "proof_or_counterexample": proof, "dependencies": [], "unresolved_gaps": [],
            "next_step": "verify", "blueprint_markdown": f"## statement\n\n{statement}\n\n## proof\n\n{proof}",
            "proof": proof, "proof_status": "unconditional", "conditional_assumptions": []}


def _partial_candidate(route_id="A", version=1):
    proof = "partial fraction identity; the induction tail remains open"
    payload = _candidate(route_id, version, proof=proof, statement="L(k)")
    payload.update({"current_conclusion": "partial", "unresolved_gaps": ["induction tail is open"],
                    "proof_status": "conditional", "conditional_assumptions": ["k>=1"],
                    "next_step": "request_help"})
    lemma = {"statement": "L(k)", "proof": "1/[k(k+1)]=1/k-1/(k+1)",
             "assumptions": ["k>=1"], "dependencies": [],
             "conditional_assumptions": [{"condition": "k>=1", "basis": "public hypothesis",
                                          "location": "partial fraction identity", "unresolved": True}],
             "proof_status": "conditional", "publication_scope": "conditional_only"}
    failure = {"statement": "S_n<=1/2", "counterexample_n": 2, "reason": "S_2=2/3"}
    payload["blueprint_markdown"] += "\n## Local lemma\n\n```json\n" + json.dumps(lemma, sort_keys=True) + "\n```\n"
    payload["blueprint_markdown"] += "\n## Rejected stronger claim\n\n```json\n" + json.dumps(failure, sort_keys=True) + "\n```\n"
    return payload


def _review(verdict, issues):
    return {"response_kind": "review", "review": {"verdict": verdict, "issues": issues, "gaps": [],
            "reviewer": "offline-independent-reviewer", "reviewer_version": "integration-v1"}}


def _empty_response(request_id):
    return {"ok": False, "http_status": 200, "model": "step-5", "finish_reason": None,
            "request_id": request_id, "elapsed_ms": 1,
            "usage": {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7},
            "content": "", "raw_body": "", "raw_body_length": 0,
            "stream_events": {"data": 2, "done": 1}, "error_type": "EmptyResponseBody",
            "error": "no assistant content"}


def _scheduler(store, transports, run_root, library=None, monotonic=None):
    return MultirouteScheduler(
        store, make_integration_adapters(store, transports, run_root), evidence_library=library,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
        monotonic=monotonic,
    )


def _section(prompt, name):
    return prompt.split(f"## {name}\n", 1)[1].split("\n## ", 1)[0].strip()


def _scenario_complete_loop(out):
    root = out / "e02" / "group"
    store = create_integration_store(root, routes=["A"], request_limit=12, concurrency=1)
    transport = ScriptedTransport("A", [
        _candidate("A", 1, proof="S_n<=1/2", statement="S_n<=1/2"),
        _review("reject", ["n=2 gives S_2=2/3, so the stronger bound is false"]),
        _candidate("A", 2, proof="S_n=1-1/(n+1)<1", statement="S_n<1"),
        _review("correct", []),
        _candidate("A", 3, proof="S_n<=1/2", statement="S_n<=1/2"),
        _review("reject", ["the stronger claim S_n<=1/2 is refuted by n=2"]),
    ])
    scheduler = _scheduler(store, {"A": transport}, out / "e02" / "runs")
    plans = {"A": [
        {"cycle": 1, "stage": "generate"},
        {"cycle": 2, "stage": "review", "context": {"parent_candidate": {"from_result": 0}}},
        {"cycle": 3, "stage": "revise", "context": {"parent_candidate": {"from_result": 0}, "review": {"from_result": 1}}},
        {"cycle": 4, "stage": "review", "context": {"parent_candidate": {"from_result": 2}}},
        {"cycle": 5, "stage": "generate", "context": {"parent_candidate": {"from_result": 2}}},
        {"cycle": 6, "stage": "review", "context": {"parent_candidate": {"from_result": 4}}},
    ]}
    result = scheduler.run_pipeline(plans)
    assert result["errors"] == {}, result["errors"]
    ids = result["candidates"]["A"]
    v1, v2, v3 = [store.load_candidate(candidate_id) for candidate_id in ids]
    before = scheduler.budget.summary()
    selection = store.select_reviewed_candidate(ids, result["reviews"]["A"],
                                                "reselect the candidate accepted by bound independent reviews")
    after = scheduler.budget.summary()
    assert v2["parent_candidate"] == v1["candidate_id"]
    assert v3["parent_candidate"] == v2["candidate_id"]
    assert before["reserved"] == after["reserved"] == len(transport.calls) == 6
    assert result["reviews"]["A"][0]["verdict"] == "reject"
    assert result["reviews"]["A"][1]["verdict"] == "correct"
    assert result["reviews"]["A"][2]["verdict"] == "reject"
    assert "author_self_evaluation" not in transport.calls[1]["messages"][1]["content"]
    payload = {"result": result, "selection": selection, "budget_before_reselection": before,
               "budget_after_reselection": after, "candidates": [v1, v2, v3],
               "final_messages": [call["messages"] for call in transport.calls],
               "requests": store._rows("requests.jsonl")}
    _json(out / "e02" / "complete-loop.json", payload)
    return {"physical_requests": len(transport.calls), "reselection_new_requests": after["reserved"] - before["reserved"],
            "candidate_ids": ids, "selected_candidate": v2["candidate_id"]}


def _scenario_three_routes(out):
    root = out / "e01" / "group"
    store = create_integration_store(root, request_limit=9, concurrency=3)
    transports = {route_id: ScriptedTransport(route_id, [_candidate(route_id)]) for route_id in "ABC"}
    scheduler = _scheduler(store, transports, out / "e01" / "runs")
    result = scheduler.run_pipeline({route_id: [{"cycle": 1, "stage": "generate"}] for route_id in "ABC"})
    assert result["errors"] == {}, result["errors"]
    prompts = {route_id: transport.calls[0]["messages"][1]["content"] for route_id, transport in transports.items()}
    section_hashes = {}
    for name in ("Statement", "Assumptions", "Goal", "Available Results", "References", "Constraints"):
        values = {_section(prompt, name) for prompt in prompts.values()}
        assert len(values) == 1
        section_hashes[name] = canonical_hash(next(iter(values)))
    for route_id, prompt in prompts.items():
        assert f"ROUTE_{route_id}_PRIVATE" in prompt
        for other in set("ABC") - {route_id}:
            assert f"ROUTE_{other}_PRIVATE" not in prompt
        assert "assuming S_n<1" in _section(prompt, "Forbidden")
    _json(out / "e01" / "messages.json", {"prompts": prompts, "section_hashes": section_hashes,
                                          "statement_sha256": canonical_hash(store.read_group()["statement"]),
                                          "result": result})
    return {"statement_sha256": canonical_hash(store.read_group()["statement"]), "routes": sorted(prompts),
            "physical_requests": result["budget"]["reserved"]}


def _scenario_invalid_preflight(out):
    root = out / "e01" / "invalid" / "group"
    store = create_integration_store(root, routes=["A", "B"], request_limit=9, concurrency=2)
    transports = {route_id: ScriptedTransport(route_id, [_candidate(route_id)]) for route_id in "AB"}
    scheduler = _scheduler(store, transports, out / "e01" / "invalid" / "runs")
    plans = {"A": [{"cycle": 1, "stage": "generate"}],
             "B": [{"cycle": 1, "stage": "generate", "context": {"expected_statement_hash": "wrong"}}]}
    try:
        scheduler.run_pipeline(plans)
    except MultirouteError as exc:
        error = str(exc)
    else:
        raise AssertionError("invalid preflight was accepted")
    assert store.runs() == [] and store._rows("requests.jsonl") == []
    assert all(transport.calls == [] for transport in transports.values())
    payload = {"error": error, "runs": store.runs(), "requests": store._rows("requests.jsonl"),
               "transport_calls": {route_id: len(transport.calls) for route_id, transport in transports.items()}}
    _json(out / "e01" / "invalid-preflight.json", payload)
    return payload


def _scenario_empty_responses(out):
    root = out / "e03" / "group"
    store = create_integration_store(root, routes=["A"], request_limit=9, concurrency=3)
    transport = ScriptedTransport("A", [{"raw_response": _empty_response(f"empty-{index}")} for index in range(1, 4)])
    scheduler = _scheduler(store, {"A": transport}, out / "e03" / "runs")
    states = []
    for index in range(3):
        result = scheduler.run_pipeline({"A": [{"cycle": index + 1, "stage": "generate"}]})
        assert result["errors"] == {"A": "Step5ResponseError"}
        states.append(scheduler.budget.summary())
    assert [state["empty_bodies"] for state in states] == [1, 2, 3]
    assert [state["effective_concurrency"] for state in states] == [3, 1, 1]
    assert [state["paused_reason"] for state in states] == [None, None, "empty_response_circuit_open"]
    rows = [row for row in store._rows("requests.jsonl") if row["event"] == "result"]
    assert len(rows) == 3 and all(row["failure_kind"] == "empty_sse" for row in rows)
    assert all(row["http_status"] == 200 and row["raw_body_length"] == 0 and row["finish_reason"] is None for row in rows)
    _json(out / "e03" / "empty-sse.json", {"states": states, "request_results": rows,
                                           "final_messages": [call["messages"] for call in transport.calls]})
    return {"states": states, "request_results": rows, "fake_transport_calls": len(transport.calls)}


def _peak_from_intervals(calls):
    events = []
    for call in calls:
        events.append((call["started_monotonic"], 1))
        events.append((call["finished_monotonic"], -1))
    active = peak = 0
    for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
        active += delta
        peak = max(peak, active)
    return peak


def _scenario_concurrency(out, limit):
    root = out / "e04" / f"limit-{limit}" / "group"
    store = create_integration_store(root, request_limit=9, concurrency=limit)
    barrier = threading.Barrier(limit)
    rendezvous_lock = threading.Lock()
    arrivals = [0]

    def rendezvous(_call):
        with rendezvous_lock:
            arrivals[0] += 1
            wait = arrivals[0] <= limit
        if wait:
            barrier.wait(timeout=10)

    transports = {route_id: ScriptedTransport(route_id, [_candidate(route_id)], before_response=rendezvous)
                  for route_id in "ABC"}
    scheduler = _scheduler(store, transports, out / "e04" / f"limit-{limit}" / "runs")
    result = scheduler.run_pipeline({route_id: [{"cycle": 1, "stage": "generate"}] for route_id in "ABC"})
    assert result["errors"] == {}, result["errors"]
    calls = [call for transport in transports.values() for call in transport.calls]
    peak = _peak_from_intervals(calls)
    assert peak == limit, (peak, limit)
    payload = {"configured_limit": limit, "independent_peak": peak,
               "intervals": [{"route_id": call["route_id"], "call_id": call["call_id"],
                              "started_monotonic": call["started_monotonic"],
                              "finished_monotonic": call["finished_monotonic"]} for call in calls],
               "transport_events": {route_id: transport.events for route_id, transport in transports.items()},
               "result": result}
    _json(out / "e04" / f"limit-{limit}.json", payload)
    return {"limit": limit, "peak": peak, "fake_transport_calls": len(calls)}


def _approval_payloads(item):
    actual = {"name": "actual_integration_1", "verdict": "correct", "critical_errors": [], "gaps": [],
              "reviewer": "offline-actual-reviewer", "reviewer_version": "integration-actual-1",
              "proof_sha256": item["proof_sha256"], "statement_sha256": item["statement_sha256"]}
    final = {"approved": True, "issues": [], "reviewer": "test-independent-reviewer",
             "reviewer_version": "integration-review-1", "proof_sha256": item["proof_sha256"],
             "statement_sha256": item["statement_sha256"]}
    return actual, final


def _scenario_demo_unapproved(out):
    root = out / "e07" / "unapproved" / "group"
    store = create_integration_store(root, routes=["A", "B"], request_limit=12, concurrency=1)
    library = EvidenceLibrary(store, approval_key=b"offline-integration-test-key-32bytes!", allow_test_evidence=True,
                              independent_reviewers={"test-independent-reviewer"})
    payload = _partial_candidate("A", 1)
    a_transport = ScriptedTransport("A", [payload])
    b_transport = ScriptedTransport("B", [_candidate("B", 1)])
    scheduler = _scheduler(store, {"A": a_transport, "B": b_transport}, out / "e07" / "unapproved" / "runs", library)
    first = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    candidate = store.load_candidate(first["candidates"]["A"][0])
    lemmas = extract_local_lemmas(candidate)
    pending = submit_candidate_lemmas(library, candidate)
    help_request = build_help_request(candidate, route=store.route("A"), forbidden=store.read_group()["forbidden"])
    delivered = deliver_help_request(store, help_request, "A", "B")
    second = scheduler.run_pipeline({"B": [{"cycle": 2, "stage": "generate"}]})
    assert second["errors"] == {}, second["errors"]
    b_prompt = b_transport.calls[0]["messages"][1]["content"]
    assert delivered["help_request_id"] in b_prompt and "L(k)" in _section(b_prompt, "Help Requests")
    assert "induction tail is open" in _section(b_prompt, "Help Requests")
    assert "assuming S_n<1" in _section(b_prompt, "Help Requests")
    assert "partial fraction identity" not in _section(b_prompt, "Help Requests")
    assert "partial fraction identity" not in _section(b_prompt, "Approved Shared Lemmas")
    assert candidate["exploration_status"] == "partial"
    assert candidate["complete_proof_eligible"] is False
    assert candidate["failed_stronger_claims"][0]["counterexample_n"] == 2
    events = store._rows("events.jsonl")
    received = [row for row in events if row.get("kind") == "help_received"]
    assert len(received) == 1 and received[0]["payload"]["route_id"] == "B"
    _json(out / "e07" / "unapproved.json", {"candidate": candidate, "extracted_lemmas": lemmas,
            "pending_evidence": pending, "help_request": help_request, "delivered_help": delivered, "received_help": received,
            "b_final_messages": b_transport.calls[0]["messages"], "events": events})
    return {"extracted": len(lemmas), "help_delivered": len(received), "pending_status": pending[0]["status"],
            "fake_transport_calls": len(a_transport.calls) + len(b_transport.calls)}


def _scenario_demo_approved(out):
    root = out / "e07" / "approved" / "group"
    store = create_integration_store(root, routes=["A", "B", "C"], request_limit=15, concurrency=1)
    library = EvidenceLibrary(store, approval_key=b"offline-integration-test-key-32bytes!", allow_test_evidence=True,
                              independent_reviewers={"test-independent-reviewer"})
    payload = _partial_candidate("A", 1)
    a_transport = ScriptedTransport("A", [payload])
    calculation = {"base_case": "1-S_1=1/2", "location": "induction-step",
                   "step": "at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+1)-1/((n+1)(n+2))=1/(n+2)"}
    query = {"statement": "L(k)", "proof": "1/[k(k+1)]=1/k-1/(k+1)",
             "assumptions": ["k>=1"], "dependencies": [], "location": "induction-step",
             "condition_uses": [{"condition": "k>=1", "substitution": "k=n+1",
                                 "basis": ["n>=1"], "unresolved": []}]}

    def b_payload(version):
        value = _candidate("B", version, proof=calculation["base_case"] + "; " + calculation["step"],
                           statement="1-S_n=1/(n+1)")
        value.update({"current_conclusion": "partial", "unresolved_gaps": ["induction tail is open"],
                      "proof_status": "conditional", "conditional_assumptions": ["k>=1"],
                      "next_step": "request_help"})
        value["blueprint_markdown"] += "\n## Induction calculation\n\n```json\n" + json.dumps(calculation, sort_keys=True) + "\n```\n"
        value["blueprint_markdown"] += "\n## Evidence use\n\n```json\n" + json.dumps(query, sort_keys=True) + "\n```\n"
        return value

    b_transport = ScriptedTransport("B", [b_payload(version) for version in (1, 2, 3)])
    c_transport = ScriptedTransport("C", [])
    scheduler = _scheduler(store, {"A": a_transport, "B": b_transport, "C": c_transport},
                           out / "e07" / "approved" / "runs", library)
    first = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    candidate = store.load_candidate(first["candidates"]["A"][0])
    target = submit_candidate_lemmas(library, candidate)[0]
    distractor = None
    for index in range(64):
        item = library.submit("C", f"unrelated {index}", f"unrelated proof {index}", source="route-C")
        if item["evidence_id"] < target["evidence_id"]:
            distractor = item
            break
    assert distractor is not None
    actual, final = _approval_payloads(distractor)
    library.approve(distractor["evidence_id"], actual, final, evidence_type="route", trusted_history=False, source="route-C")

    initial = scheduler.run_pipeline({"B": [{"cycle": 2, "stage": "generate"}]})
    assert initial["errors"] == {}
    initial_candidate = store.load_candidate(initial["candidates"]["B"][0])
    try:
        cite_candidate_evidence(library, initial_candidate, "B", "induction-step", ["k>=1"])
    except MultirouteError:
        gap_remains = True
    else:
        gap_remains = False
    assert gap_remains
    assert not [row for row in store._rows("events.jsonl") if row.get("kind") == "candidate_reference"]
    assert target["evidence_id"] not in b_transport.calls[0]["messages"][1]["content"]

    actual, final = _approval_payloads(target)
    library.approve(target["evidence_id"], actual, final, evidence_type="route", trusted_history=False, source="route-A")
    approved = library.snapshot_for_route("B")["approved"]
    approved_ids = [item["evidence_id"] for item in approved]
    assert approved_ids.index(distractor["evidence_id"]) < approved_ids.index(target["evidence_id"])
    matched = find_approved_evidence(library, "L(k)", "1/[k(k+1)]=1/k-1/(k+1)", ["k>=1"], [], route_id="B")
    assert matched is not None and matched["evidence_id"] == target["evidence_id"]
    second = scheduler.run_pipeline({"B": [{"cycle": 3, "stage": "generate"}]})
    assert second["errors"] == {}, second["errors"]
    b_candidate = store.load_candidate(second["candidates"]["B"][0])
    assert "used_evidence_id" not in b_candidate
    assert target["evidence_id"] not in json.dumps(b_payload(2))
    citation = cite_candidate_evidence(library, b_candidate, "B", "induction-step", ["k>=1"])
    assert citation["evidence_id"] == target["evidence_id"] and citation["citation_status"] == "active"
    assert "k=n+1" in citation["calculation"]
    dependent = library.submit("B", "tail formula", "uses L in the induction step",
                               dependencies=[target["evidence_id"]], source="route-B")
    actual, final = _approval_payloads(dependent)
    library.approve(dependent["evidence_id"], actual, final, evidence_type="route", trusted_history=False, source="route-B")
    dependent_usage = {"evidence_id": dependent["evidence_id"], "content_fingerprint": dependent["content_fingerprint"],
                       "proof_sha256": dependent["proof_sha256"], "statement_sha256": dependent["statement_sha256"],
                       "location": "dependent-use", "condition_uses": [
                           {"condition": "k>=1", "substitution": "k=n+1", "basis": ["n>=1"], "unresolved": []}]}
    dependent_ref = library.reference(dependent["evidence_id"], "B", "dependent-use", ["k>=1"], usage=dependent_usage)
    unrelated_ref = library.reference(distractor["evidence_id"], "C", "unrelated-use", [])
    before = {"citation": library.reference_state(citation["reference_id"]),
              "dependent": library.reference_state(dependent_ref["reference_id"]),
              "unrelated": library.reference_state(unrelated_ref["reference_id"])}
    library.revoke(target["evidence_id"], "integration revocation")
    after = {"citation": library.reference_state(citation["reference_id"]),
             "dependent": library.reference_state(dependent_ref["reference_id"]),
             "unrelated": library.reference_state(unrelated_ref["reference_id"])}
    third = scheduler.run_pipeline({"B": [{"cycle": 4, "stage": "generate"}]})
    assert third["errors"] == {}, third["errors"]
    third_candidate = store.load_candidate(third["candidates"]["B"][0])
    assert all(item["unresolved_gaps"] == ["induction tail is open"]
               for item in (initial_candidate, b_candidate, third_candidate))
    final_prompt = b_transport.calls[2]["messages"][1]["content"]
    assert target["evidence_id"] not in final_prompt and target["proof"] not in final_prompt
    try:
        cite_candidate_evidence(library, third_candidate, "B", "induction-step", ["k>=1"])
    except MultirouteError:
        revoked_cannot_be_recited = True
    else:
        revoked_cannot_be_recited = False
    assert revoked_cannot_be_recited
    assert before == {"citation": "active", "dependent": "active", "unrelated": "active"}
    assert after == {"citation": "needs_review", "dependent": "needs_review", "unrelated": "active"}
    _json(out / "e07" / "approved.json", {"target": target, "distractor": distractor, "dependent": dependent,
            "gap_remains_with_only_distractor": gap_remains, "matched_from_receiving_route": matched,
            "b_final_messages": [call["messages"] for call in b_transport.calls],
            "b_candidates": [initial_candidate, b_candidate, third_candidate],
            "citation": citation, "usage": citation["usage"], "revoked_cannot_be_recited": revoked_cannot_be_recited,
            "reference_states_before_revoke": before, "reference_states_after_revoke": after,
            "events": store._rows("events.jsonl")})
    return {"matched_evidence_id": target["evidence_id"], "distractor_evidence_id": distractor["evidence_id"],
            "gap_remains_with_only_distractor": gap_remains, "revoked_cannot_be_recited": revoked_cannot_be_recited,
            "reference_states_before_revoke": before, "reference_states_after_revoke": after,
            "fake_transport_calls": len(a_transport.calls) + len(b_transport.calls) + len(c_transport.calls)}


def _blueprint_block(heading, value):
    return f"\n\n## {heading}\n\n```json\n{json.dumps(value, sort_keys=True)}\n```"


def _receiving_draft(messages, *, initial_statement, initial_gap, initial_proof, induction):
    """The receiving substitute only sees its own final message."""
    prompt = messages[-1]["content"]
    approved = json.loads(_section(prompt, "Approved Shared Lemmas"))
    gaps = json.loads(_section(prompt, "Parent Gaps")) if "## Parent Gaps\n" in prompt else [initial_gap]
    statement, condition = gaps[0].removeprefix("Need ").rsplit(" under ", 1)
    matches = [entry for entry in approved
               if entry["statement"] == statement and entry["assumptions"] == [condition]]
    proof = initial_proof
    blocks = ""
    if len(matches) == 1:
        lemma = matches[0]
        query = {key: lemma[key] for key in ("statement", "proof", "assumptions", "dependencies")}
        if induction:
            base = initial_proof
            substitution, premise = "k=n+1", "n>=1"
            rewrite = re.sub(r"\bk\b", "(n+1)", lemma["proof"])
            rhs = rewrite.rsplit("=", 1)[1]
            step = f"at {substitution}, 1-S_{{n+1}}=1-S_n-({rhs})"
            proof = f"{base}; substitution gives {rewrite}; {step}"
            location = "induction-step"
            blocks = _blueprint_block("Induction calculation", {"base_case": base, "step": step,
                                                                "location": location})
        else:
            location = "Truncation estimate"
            substitution, premise = "multiplier=1-chi, residual=u", "abs(1-chi)<=M"
            rewrite = lemma["proof"].replace("multiplier", "(1-chi)").replace("residual", "u")
            calculation = f"Using {premise} and {substitution}, obtain {rewrite}."
            proof = f"{initial_proof}\n\n{location}\n{calculation}"
            query["derivation"] = {"calculation": calculation, "premises": [premise],
                                   "substitution": substitution}
        query.update(location=location, condition_uses=[
            {"condition": condition, "substitution": substitution, "basis": [premise], "unresolved": []},
        ])
        blocks += _blueprint_block("Evidence use", query)
        gaps = ["Use the new estimate to close the remaining argument"]
    elif len(matches) > 1:
        gaps = [gaps[0], "Resolve the approved-evidence version ambiguity"]
    result = _candidate("B", statement=initial_statement, proof=proof)
    result.update(current_conclusion="partial", unresolved_gaps=gaps, next_step="continue locally")
    result["blueprint_markdown"] += blocks
    return result


def _scenario_evidence_flow(out, *, induction):
    out = out / "a3" / ("induction" if induction else "multiplier")
    condition = "k>=1" if induction else "abs(multiplier)<=M"
    statement = ("Reciprocal-product partial fractions" if induction else "Scalar multiplier bound")
    lemma_proof = ("1/[k(k+1)]=1/k-1/(k+1)" if induction else
                   "abs(multiplier*residual)=abs(multiplier)*abs(residual)<=M*abs(residual)")
    initial_statement = "1-S_n=1/(n+1)" if induction else "Control the error from multiplying u by chi"
    initial_proof = "1-S_1=1/2" if induction else "The truncation error is (1-chi)*u."
    initial_gap = f"Need {statement} under {condition}"

    if induction:
        store = create_integration_store(out / "group", routes=("A", "B", "C"), concurrency=1)
    else:
        sections = {
            "Statement": "For real u, chi and M with abs(1-chi)<=M, bound the scalar truncation error.",
            "Assumptions": "u, chi and M are real and abs(1-chi)<=M.",
            "Goal": "Give a uniform estimate for abs(u-chi*u).",
            "Available Results": "Ordinary algebra and absolute value identities.",
            "References": "No external references are needed.",
            "Constraints": "Keep the multiplier hypothesis and identify any remaining smallness assumption.",
        }
        store = GroupStore.create(out / "group", {
            "problem_id": "public_scalar_truncation", "group_id": "public_scalar_truncation_group",
            "statement": {"summary": sections["Statement"], "sections": sections},
            "allowed_references": [], "forbidden": ["assuming the truncation error vanishes"],
            "config": {"request_limit": 15, "concurrency": 1}, "initial_snapshot": {"approved": []},
            "deadline_utc": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
        })
        for route, method in (("A", "scalar multiplier"), ("B", "truncation error"), ("C", "comparison")):
            store.add_route({"route_id": route, "method": method, "first_estimate": method,
                             "failure_criteria": ["cannot justify the multiplier bound"], "materials": [],
                             "first_stop": "retain the proved estimate", "private_marker": f"ROUTE_{route}_PRIVATE"})

    local = {"statement": statement, "proof": lemma_proof, "assumptions": [condition], "dependencies": [],
             "conditional_assumptions": [{"condition": condition, "basis": "local hypothesis",
                                          "location": "local proof", "unresolved": True}],
             "proof_status": "conditional", "publication_scope": "conditional_only"}
    stronger = {"statement": "S_n<=1/2" if induction else "The error always vanishes",
                "reason": "S_2=2/3" if induction else "Take chi=0 and u=1."}
    a_draft = _candidate("A", statement=initial_statement, proof=lemma_proof)
    a_draft.update(current_conclusion="partial", unresolved_gaps=["Finish the original problem"])
    a_draft["blueprint_markdown"] += _blueprint_block("Local lemma", local)
    a_draft["blueprint_markdown"] += _blueprint_block("Rejected stronger claim", stronger)
    a_transport = ScriptedTransport("A", [a_draft])

    def respond(messages):
        return _receiving_draft(messages, initial_statement=initial_statement,
                                initial_gap=initial_gap, initial_proof=initial_proof, induction=induction)

    b_transport = ScriptedTransport("B", [respond] * 5)
    library = EvidenceLibrary(store, approval_key=b"offline-integration-test-key-32bytes!", allow_test_evidence=True,
                              independent_reviewers={"test-independent-reviewer"})
    scheduler = _scheduler(store, {"A": a_transport, "B": b_transport,
                                   "C": ScriptedTransport("C", [])}, out / "runs", library)

    def generate(route, cycle, parent=None):
        stage = {"cycle": cycle, "stage": "generate"}
        if parent is not None:
            stage["context"] = {"parent_candidate": parent["candidate_id"]}
        result = scheduler.run_pipeline({route: [stage]})
        assert result["errors"] == {}, result["errors"]
        return store.load_candidate(result["candidates"][route][0])

    def approve(item, source):
        actual, final = _approval_payloads(item)
        return library.approve(item["evidence_id"], actual, final, evidence_type="route",
                               trusted_history=False, source=source)

    before_a = generate("B", 1)
    a_candidate = generate("A", 1)
    target, = submit_candidate_lemmas(library, a_candidate)
    assert any(row["evidence_id"] == target["evidence_id"] for row in library.export_queue()["pending"])
    distractor = library.submit("C", "Unrelated identity", "2+2=4", source="route-C")
    approve(distractor, "route-C")
    pending = generate("B", 2, before_a)
    assert pending["proof"] == before_a["proof"] and pending["unresolved_gaps"] == [initial_gap]
    assert pending["used_evidence_query"] is None

    approve(target, "route-A")
    revised = generate("B", 3, pending)
    query = revised["used_evidence_query"]
    assert "used_evidence_id" not in revised and target["proof"] == query["proof"]
    assert revised["proof"] != pending["proof"] and initial_gap not in revised["unresolved_gaps"]
    assert not revised["complete_proof_eligible"] and revised["unresolved_gaps"]
    citation = cite_candidate_evidence(library, revised, "B", query["location"], [condition])
    assert citation["evidence_id"] == target["evidence_id"] and citation["citation_status"] == "active"

    variants = {}
    if not induction:
        def variant(name, payload, snapshot, *, raises=True):
            candidate = map_integration_payload({"response_kind": "candidate", **payload}, snapshot=snapshot)["candidate"]
            saved = store.save_candidate("B", 3, candidate)
            before = len([event for event in store._rows("events.jsonl")
                          if event["kind"] in {"evidence_reference", "candidate_reference"}])
            try:
                result = cite_candidate_evidence(library, saved, "B", query["location"], [condition])
            except MultirouteError as exc:
                assert raises, exc
                after = len([event for event in store._rows("events.jsonl")
                             if event["kind"] in {"evidence_reference", "candidate_reference"}])
                assert after == before
                variants[name] = {"rejected": str(exc), "reference_delta": after - before}
            else:
                assert not raises and result["citation_status"] == "conditional"
                assert not saved["complete_proof_eligible"]
                variants[name] = {"citation_status": result["citation_status"]}

        wire = json.loads(b_transport.calls[2]["response"]["content"])
        snapshot = library.snapshot_for_route("B")
        missing = {**wire, "proof": initial_proof,
                   "blueprint_markdown": wire["blueprint_markdown"].replace(revised["proof"], initial_proof, 1)}
        variant("missing-paragraph", missing, snapshot)
        wrong_basis = {**query, "derivation": {**query["derivation"], "premises": []}}
        variant("missing-basis", {**wire, "blueprint_markdown": wire["blueprint_markdown"].replace(
            _blueprint_block("Evidence use", query), _blueprint_block("Evidence use", wrong_basis))}, snapshot)
        wrong_version = {**snapshot, "approved": [
            {**item, "proof_sha256": "0" * 64} if item["evidence_id"] == target["evidence_id"] else item
            for item in snapshot["approved"]]}
        variant("snapshot-version", wire, wrong_version)
        unresolved = {**query, "condition_uses": [
            {**query["condition_uses"][0], "unresolved": ["multiplier bound in the new space"]}]}
        variant("unresolved-premise", {**wire, "current_conclusion": "complete", "unresolved_gaps": [],
                "blueprint_markdown": wire["blueprint_markdown"].replace(
                    _blueprint_block("Evidence use", query), _blueprint_block("Evidence use", unresolved))},
                snapshot, raises=False)

    dependent = library.submit("B", "Dependent estimate", "Uses the cited local result.",
                               dependencies=[target["evidence_id"]], source="route-B")
    approve(dependent, "route-B")
    dependent_usage = {**citation["usage"], "location": "dependent"}
    for key in ("evidence_id", "content_fingerprint", "proof_sha256", "statement_sha256"):
        dependent_usage[key] = dependent[key]
    dependent_ref = library.reference(dependent["evidence_id"], "B", "dependent", [condition], usage=dependent_usage)
    unrelated = library.reference(distractor["evidence_id"], "C", "unrelated", [])
    references = {"direct": citation, "indirect": dependent_ref, "unrelated": unrelated}
    states_before = {name: library.reference_state(ref["reference_id"]) for name, ref in references.items()}
    second_version = library.submit("C", target["statement"], target["proof"],
                                    assumptions=[condition], source="route-C",
                                    conditional_assumptions=[
                                        {**target["conditional_assumptions"][0], "basis": "alternative local scope"},
                                    ])
    approve(second_version, "route-C")
    ambiguous = generate("B", 4, pending)
    assert ambiguous["used_evidence_query"] is None
    assert initial_gap in ambiguous["unresolved_gaps"] and "ambiguity" in ambiguous["unresolved_gaps"][1]
    library.revoke(second_version["evidence_id"], "offline test of alternative evidence version")
    library.revoke(target["evidence_id"], "offline test of dependency revocation")
    states_after = {name: library.reference_state(ref["reference_id"]) for name, ref in references.items()}
    after = generate("B", 5, pending)
    assert after["used_evidence_query"] is None and after["unresolved_gaps"] == [initial_gap]
    assert target["proof"] not in b_transport.calls[-1]["messages"][-1]["content"]
    assert states_before == {"direct": "active", "indirect": "active", "unrelated": "active"}
    assert states_after == {"direct": "needs_review", "indirect": "needs_review", "unrelated": "active"}
    delta = list(difflib.unified_diff(pending["blueprint_markdown"].splitlines(),
                                    revised["blueprint_markdown"].splitlines(),
                                    fromfile=pending["candidate_id"], tofile=revised["candidate_id"], lineterm=""))
    _json(out / "flow.json", {"a_candidate": a_candidate, "b_candidates": [before_a, pending, revised, ambiguous, after],
          "a_final_messages": a_transport.calls[0]["messages"],
          "b_final_messages": [call["messages"] for call in b_transport.calls],
          "blueprint_delta": delta, "events": store._rows("events.jsonl"), "citation": citation,
          "reference_states_before_revoke": states_before, "reference_states_after_revoke": states_after,
          "negative_and_conditional_controls": variants})
    return len(a_transport.calls) + len(b_transport.calls)


def _scenario_dedup_and_clock(out):
    root = out / "e08" / "group"
    store = create_integration_store(root, routes=["A", "B"], request_limit=9, concurrency=1)
    library = EvidenceLibrary(store, approval_key=b"offline-integration-test-key-32bytes!", allow_test_evidence=True,
                              independent_reviewers={"test-independent-reviewer"})

    def package(condition):
        return [{"condition": condition, "basis": "public hypothesis",
                 "location": "partial fraction identity", "unresolved": True}]

    first = library.submit("A", "L(k)", "partial fractions", ["k>=1"], [], source="route-A",
                           conditional_assumptions=package("k>=1"))
    second = library.submit("B", "L(k)", "partial fractions", ["k>=1"], [], source="route-B",
                            conditional_assumptions=package("k>=1"))
    different = library.submit("B", "L(k)", "partial fractions", ["k>=2"], [], source="route-B",
                               conditional_assumptions=package("k>=2"))
    different_proof = library.submit("B", "L(k)", "different proof", ["k>=1"], [], source="route-B",
                                     conditional_assumptions=package("k>=1"))
    different_dependency = library.submit("B", "L(k)", "partial fractions", ["k>=1"], [first["evidence_id"]],
                                          source="route-B", conditional_assumptions=package("k>=1"))
    assert first["evidence_id"] == second["evidence_id"] and second["sources"] == ["route-A", "route-B"]
    assert different["evidence_id"] != first["evidence_id"]
    assert different_proof["evidence_id"] != first["evidence_id"]
    assert different_dependency["evidence_id"] != first["evidence_id"]
    now = datetime(2026, 12, 31, 23, 59, 30, tzinfo=timezone.utc)
    clock = [now]
    clock_root = out / "e08" / "clock" / "group"
    clock_store = create_integration_store(clock_root, routes=["A"], request_limit=3, concurrency=1,
                                           now=now, deadline=now + timedelta(seconds=60), clock=lambda: clock[0])
    deadline = clock_store.read_group()["deadline_utc"]
    clock[0] = datetime(2027, 1, 1, 0, 0, 30, tzinfo=timezone.utc)
    try:
        clock_store.assert_within_deadline()
    except MultirouteError as exc:
        expired = str(exc)
    else:
        raise AssertionError("injected clock did not expire group")
    reopened = GroupStore.open(clock_root, clock=lambda: clock[0])
    assert reopened.read_group()["deadline_utc"] == deadline
    payload = {"dedup": {"first": first, "second": second, "different_conditions": different,
                         "different_proof": different_proof, "different_dependency": different_dependency},
               "clock": {"original_deadline": deadline, "reopened_deadline": reopened.read_group()["deadline_utc"],
                         "expiry_error": expired}}
    _json(out / "e08" / "dedup-and-clock.json", payload)
    return payload


def _sentinel_selftest(out):
    from rethlas_step5 import codex_client, protocol, verification_service

    audit = ExternalActionAudit()
    probes = {
        "network_requests": lambda: socket.socket(),
        "process_starts": lambda: subprocess.Popen([sys.executable, "-c", "pass"]),
        "real_requests": lambda: protocol.Step5Client.request(None, []),
        "real_worker_starts": lambda: protocol.WorkerClient(None),
        "formal_verifications": lambda: protocol.WorkerClient.verify_proof(None, "", ""),
        "formal_publications": lambda: protocol.WorkerClient.publish_verified(None, {}),
        "final_reviews": lambda: codex_client.CodexClient.run(None),
        "verification_service_starts": lambda: verification_service.VerificationService.start(None),
    }
    with external_action_sentinel(audit):
        for action, probe in probes.items():
            before = audit.snapshot()["counters"][action]
            try:
                probe()
            except ExternalActionBlocked:
                pass
            else:
                raise AssertionError(f"sentinel did not block {action}")
            assert audit.snapshot()["counters"][action] == before + 1
    snapshot = audit.snapshot()
    assert all(count == 1 for count in snapshot["counters"].values())
    _json(out / "e10" / "sentinel-selftest.json", snapshot)
    return snapshot


def _run_pytest_inprocess(out, name, paths):
    import pytest
    from _pytest import junitxml

    junit = out / f"{name}.xml"
    log_path = out / f"{name}.log"
    buffer = io.StringIO()
    # JUnit's platform.node() can invoke "ver" on Windows. Use a fixed
    # reporting hostname so the process sentinel remains active.
    junit_platform = SimpleNamespace(node=lambda: "offline-acceptance")
    with (patch.object(junitxml, "platform", junit_platform),
          contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer)):
        code = pytest.main([*paths, "-q", "--junitxml", str(junit)])
    log_path.write_text(buffer.getvalue(), encoding="utf-8")
    print(buffer.getvalue())
    return int(code), junit, log_path


def _junit_cases(path):
    if not Path(path).is_file():
        return []
    return [{"classname": node.get("classname", ""), "name": node.get("name", ""),
             "status": "failed" if node.find("failure") is not None else
                       "error" if node.find("error") is not None else
                       "skipped" if node.find("skipped") is not None else "passed"}
            for node in ET.parse(path).getroot().iter("testcase")]


def _required_cases_passed(cases, names):
    by_name = {case["name"]: case["status"] for case in cases}
    return all(any(actual == name or actual.startswith(name + "[") for actual in by_name)
               and all(status == "passed" for actual, status in by_name.items()
                       if actual == name or actual.startswith(name + "["))
               for name in names)


def _finalize_e08_e09(entries, *, history_preview, full_suite, old_acceptance, old_acceptance_status):
    """Keep public failures authoritative; report history blockers separately."""
    e08 = entries["E08"]
    if e08["status"] != "failed":
        if history_preview is None:
            e08["status"] = "blocked"
            e08["actual"] = "public dedup/date tests passed; private history root not supplied"
        elif history_preview.get("status") == "blocked":
            e08["status"] = "blocked"
            e08["actual"] = "public dedup/date tests passed; private V1_04 migration remains blocked"

    e09 = entries["E09"]
    if e09["status"] == "failed":
        return
    if old_acceptance is not None and old_acceptance.get("exit_code") not in {0, 2}:
        e09["status"] = "failed"
        e09["actual"] = f"old strict acceptance exit code {old_acceptance.get('exit_code')}"
    elif full_suite is None:
        e09["status"] = "blocked"
        e09["actual"] = "full suite not requested"
    elif full_suite.get("exit_code") != 0:
        e09["status"] = "failed"
        e09["actual"] = f"full pytest exit code {full_suite.get('exit_code')}"
    elif old_acceptance is None:
        e09["status"] = "blocked"
        e09["actual"] = "full offline suite passed; old acceptance/history not run"
    elif old_acceptance.get("exit_code") == 2 and old_acceptance_status == "incomplete":
        e09["status"] = "blocked"
        e09["actual"] = "full offline suite passed; old strict acceptance preserved incomplete exit code 2"
    elif old_acceptance.get("exit_code") == 0 and old_acceptance_status == "passed":
        e09["status"] = "passed"
        e09["actual"] = "full offline suite and old strict acceptance passed"
    else:
        e09["status"] = "failed"
        e09["actual"] = (f"old strict acceptance mismatch: status={old_acceptance_status!r}, "
                         f"exit_code={old_acceptance.get('exit_code')!r}")


def _run_command(command, log_path, junit_path=None):
    env = dict(os.environ)
    env.pop("RETHLAS_ALLOW_REAL_WORKER_TESTS", None)
    if junit_path is not None:
        Path(junit_path).unlink(missing_ok=True)
    completed = subprocess.run(command, cwd=ROOT, env=env, text=True, encoding="utf-8", errors="replace",
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    Path(log_path).write_text(completed.stdout, encoding="utf-8")
    return completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "offline_runs" / "multiroute_integration")
    parser.add_argument("--full-suite", action="store_true", help="also run the complete offline tests/ suite")
    parser.add_argument("--history-root", type=Path, help="optional read-only private history root for V1_04 preview")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"output directory must be new or empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "e09").mkdir(exist_ok=True)
    if "RETHLAS_ALLOW_REAL_WORKER_TESTS" in os.environ:
        os.environ.pop("RETHLAS_ALLOW_REAL_WORKER_TESTS")
    _json(out / "environment.json", {"python": sys.version, "real_worker_tests": "unset",
                                      "baseline_commit": "370c89ba66f2aeeb851c8a7a53fd1acc97716830",
                                      **execution_identity(),
                                      "started_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")})

    selftest = _sentinel_selftest(out)
    audit = ExternalActionAudit()
    with external_action_sentinel(audit):
        e01 = _scenario_three_routes(out)
        invalid = _scenario_invalid_preflight(out)
        e02 = _scenario_complete_loop(out)
        e03 = _scenario_empty_responses(out)
        e04 = [_scenario_concurrency(out, limit) for limit in (1, 2, 3)]
        e07_unapproved = _scenario_demo_unapproved(out)
        e07_approved = _scenario_demo_approved(out)
        a3_fake_calls = sum(_scenario_evidence_flow(out, induction=induction) for induction in (True, False))
        e08 = _scenario_dedup_and_clock(out)
        integration_exit, integration_junit, integration_log = _run_pytest_inprocess(
            out, "pytest-integration", [
                "tests/test_multiroute_integration.py",
                "tests/test_multiroute_scheduler.py",
                "tests/test_multiroute_acceptance.py",
                "tests/test_multiroute_evidence.py",
                "tests/test_multiroute_adapter.py",
                "tests/test_multiroute_budget.py",
                "tests/test_auto.py",
                "tests/test_auto_revisions.py",
                "tests/test_recovery_packs.py",
            ])
    action_snapshot = audit.snapshot()
    _json(out / "e10" / "runtime-actions.json", action_snapshot)
    assert all(count == 0 for count in action_snapshot["counters"].values()), action_snapshot

    cases = _junit_cases(integration_junit)
    e05_names = ["test_staggered_timeout_keeps_b_c_and_late_a_cannot_overwrite_v2",
                 "test_budget_exhaustion_preserves_undispatched_plan_and_stop_reason",
                 "test_last_budget_slot_race_reserves_exactly_two_requests",
                 "test_crash_recovery_repairs_partial_tail_and_ignores_unindexed_candidate"]
    e06_names = ["test_forged_approved_initial_snapshot_never_enters_route_messages",
                 "test_unapproved_proof_is_hidden_from_messages_and_cannot_be_referenced",
                 "test_conditional_reference_requires_each_condition_and_binds_hashes",
                 "test_conditional_reference_requires_version_bound_usage_package",
                 "test_candidate_citation_preflight_writes_no_reference_when_calculation_missing",
                 "test_conditional_submission_requires_bound_condition_package",
                 "test_conditional_package_tampering_is_rejected_on_reload",
                 "test_production_library_rejects_synthetic_test_evidence_and_simulated_approval",
                 "test_approval_rejects_missing_identity_same_reviewer_and_skipped",
                 "test_approval_requires_distinct_versioned_actual_and_final_reviewers",
                 "test_evidence_approval_rejects_adjacent_actual_reviewer_placeholders",
                 "test_complete_isolated_approval_receipt_remains_valid",
                 "test_candidate_citation_rejects_tampered_generation_snapshot",
                 "test_candidate_citation_rejects_tampered_query_condition_uses",
                 "test_candidate_citation_rejects_placeholder_calculation_before_reference",
                 "test_candidate_citation_accepts_nonplaceholder_algebra_calculation"]
    e04_extra = ["test_c_hanging_does_not_block_a_or_b_checkpoint_progress",
                 "test_pausing_one_route_lets_others_advance_and_resume_does_not_repeat_steps",
                 "test_group_pause_blocks_dispatch_until_resume", "test_late_route_uses_snapshot_frozen_at_pipeline_start",
                 "test_empty_route_selection_dispatches_nothing", "test_peak_inflight_is_bounded_by_explicit_limit",
                 "test_peak_inflight_is_per_round", "test_reservation_row_links_run_and_cycle",
                 "test_cross_instance_resume_clears_local_pause_gate", "test_finish_failure_leases_other_inflight_requests"]
    e03_extra = ["test_empty_empty_success_resets_circuit_and_validates_success",
                 "test_other_response_failures_are_counted_separately"]
    e08_extra = ["test_public_demo_uses_relative_deadline",
                 "test_identical_content_is_deduplicated_across_routes_without_merging_sources",
                 "test_injected_clock_crosses_year_and_resume_preserves_original_deadline",
                 "test_deadline_blocks_new_dispatch_but_allows_reconciliation_and_local_audit",
                 "test_public_dedup_failure_is_not_downgraded_to_missing_history_block"]
    e02_names = ["test_candidate_generation_reuses_shared_explore_draft_artifacts",
                 "test_strict_prompt_contract_round_trips_generation_and_revision",
                 "test_reselection_is_determined_by_bound_reviews",
                 "test_select_reviewed_candidate_rejects_placeholder_reviewer_identity",
                 "test_select_reviewed_candidate_rejects_partial_candidate",
                 "test_correct_review_requires_explicit_empty_findings",
                 "test_conflicting_review_verdicts_do_not_write_selection",
                 "test_final_messages_are_sufficient_for_draft_and_review",
                 "test_revision_rejects_review_bound_to_another_parent_before_reservation",
                 "test_complete_route_loop_revises_and_reselects_without_new_request"]
    e07_names = ["test_failed_exploration_is_saved_partial_and_yields_reviewable_local_artifacts",
                 "test_help_request_is_derived_only_from_saved_gaps_and_allowed_materials",
                 "test_help_request_rejects_unapproved_proof_self_evaluation_and_private_markers",
                 "test_matching_uses_receiving_route_latest_snapshot",
                 "test_induction_calculation_archive_preserves_base_and_full_recurrence",
                 "test_candidate_citation_rejects_incomplete_induction_archive",
                 "test_candidate_citation_accepts_structural_induction_recurrence",
                 "test_noncomplete_conclusion_without_gaps_is_not_complete_eligible",
                 "test_candidate_citation_resolves_evidence_from_route_snapshot_without_embedded_id",
                 "test_pipeline_refreshes_later_round_snapshots_after_approval_and_revocation",
                 "test_pipeline_first_round_freezes_library_snapshot_but_later_rounds_refresh",
                 "test_demo_unapproved_extracts_lemma_sanitizes_help_and_proves_delivery",
                 "test_demo_approved_matches_content_ignores_distractor_and_revocation_invalidates",
                 "test_public_demo_unapproved_still_executes_ab_round_two"]
    checks = {
        "E01": integration_exit == 0 and invalid["requests"] == [] and e01["physical_requests"] == 3,
        "E02": integration_exit == 0 and e02["reselection_new_requests"] == 0
                and _required_cases_passed(cases, e02_names),
        "E03": integration_exit == 0 and _required_cases_passed(cases, e03_extra),
        "E04": integration_exit == 0 and all(item["peak"] == item["limit"] for item in e04)
                and _required_cases_passed(cases, e04_extra),
        "E05": integration_exit == 0 and _required_cases_passed(cases, e05_names),
        "E06": integration_exit == 0 and _required_cases_passed(cases, e06_names),
        "E07": integration_exit == 0 and e07_unapproved["help_delivered"] == 1
                and e07_approved["gap_remains_with_only_distractor"]
                and e07_approved["revoked_cannot_be_recited"]
                and e07_approved["reference_states_after_revoke"]["unrelated"] == "active"
                and a3_fake_calls == 12
                and _required_cases_passed(cases, e07_names),
        "E08": integration_exit == 0 and _required_cases_passed(cases, e08_extra),
        "E10": all(count == 0 for count in action_snapshot["counters"].values()),
    }
    evidence = {
        "E01": ["e01/messages.json", "e01/invalid-preflight.json", "pytest-integration.xml"],
        "E02": ["e02/complete-loop.json", "pytest-integration.xml"],
        "E03": ["e03/empty-sse.json", "pytest-integration.xml"],
        "E04": ["e04/limit-1.json", "e04/limit-2.json", "e04/limit-3.json", "pytest-integration.xml"],
        "E05": ["pytest-integration.xml"], "E06": ["pytest-integration.xml"],
        "E07": ["e07/unapproved.json", "e07/approved.json", "a3/induction/flow.json",
                "a3/multiplier/flow.json", "pytest-integration.xml"],
        "E08": ["e08/dedup-and-clock.json", "pytest-integration.xml"],
        "E10": ["e10/sentinel-selftest.json", "e10/runtime-actions.json"],
    }
    expectations = {
        "E01": "same six-section problem, isolated methods, invalid input consumes zero reservations",
        "E02": "generate/review/revise/review/reselect with parent IDs and zero new reselection requests",
        "E03": "three empty SSE responses preserve raw fields and open the circuit; other failures stay separate",
        "E04": "independent transport intervals prove peaks 1/2/3 and route-level progress/pause behavior",
        "E05": "staggered timeout, late response, repeated recovery, last-slot race and crash recovery are bounded",
        "E06": "unapproved, conditional, identity, hash and test evidence bypasses fail closed",
        "E07": "two public demos prove extraction, help delivery, content matching, citation and revocation scope",
        "E08": "content dedup preserves sources; conditions stay separate; injected clock crosses year without extending deadline",
        "E09": "full offline regression and old acceptance/history status are preserved with protected-input evidence",
        "E10": "sentinels block every external action class while fake transport calls remain nonzero",
    }
    entries = {key: {"status": "passed" if checks.get(key) else "failed", "expected": expectations[key],
                     "actual": "see referenced artifacts", "evidence": evidence.get(key, [])}
               for key in expectations}

    history_preview = None
    if args.history_root is not None:
        history_preview = preview_history_v1_04(args.history_root)
        _json(out / "e08" / "history-v1-04-preview.json", history_preview)
        entries["E08"]["evidence"].append("e08/history-v1-04-preview.json")

    full_suite = None
    if args.full_suite:
        full_junit = out / "pytest-full.xml"
        completed = _run_command([sys.executable, "-m", "pytest", "tests/", "-q", "-ra", "--junitxml", str(full_junit)],
                                 out / "pytest-full.log", full_junit)
        full_suite = {"exit_code": completed.returncode, "junit": str(full_junit.relative_to(out)),
                      "log": "pytest-full.log"}
        _json(out / "e09" / "full-suite.json", full_suite)
        entries["E09"]["evidence"] = ["e09/full-suite.json", "pytest-full.xml", "pytest-full.log"]
        if completed.returncode == 0:
            entries["E09"]["status"] = "passed"
        else:
            entries["E09"]["status"] = "failed"
            entries["E09"]["actual"] = f"full pytest exit code {completed.returncode}"
    else:
        entries["E09"] = {"status": "blocked", "expected": expectations["E09"],
                          "actual": "full suite not requested", "evidence": []}

    old_acceptance = None
    old_acceptance_status = None
    if args.history_root is not None:
        old_log = out / "e09" / "old-acceptance.log"
        completed = _run_command([sys.executable, "scripts/run_multiroute_acceptance.py",
                                  "--history-root", str(args.history_root),
                                  "--output-dir", str(out / "e09" / "old-acceptance-artifacts")],
                                 old_log)
        (out / "e09" / "old-acceptance-exit-code.txt").write_text(str(completed.returncode) + "\n", encoding="utf-8")
        old_acceptance = {"exit_code": completed.returncode, "log": "e09/old-acceptance.log"}
        _json(out / "e09" / "old-acceptance.json", old_acceptance)
        entries["E09"]["evidence"].extend(["e09/old-acceptance.json", "e09/old-acceptance.log",
                                           "e09/old-acceptance-exit-code.txt"])
        acceptance_summary = out / "e09" / "old-acceptance-artifacts" / "acceptance_summary.json"
        if acceptance_summary.is_file():
            old_acceptance_status = json.loads(acceptance_summary.read_text(encoding="utf-8")).get("status")
            protected = _protected_history_summary(args.history_root, acceptance_summary)
            _json(out / "e09" / "protected-history.json", protected)
            entries["E09"]["evidence"].append("e09/protected-history.json")
    _finalize_e08_e09(entries, history_preview=history_preview, full_suite=full_suite,
                      old_acceptance=old_acceptance, old_acceptance_status=old_acceptance_status)

    fake_transport_calls = (e01["physical_requests"] + e02["physical_requests"]
                            + e03["fake_transport_calls"]
                            + sum(item["fake_transport_calls"] for item in e04)
                            + e07_unapproved["fake_transport_calls"] + e07_approved["fake_transport_calls"]
                            + a3_fake_calls)
    statuses = {key: entry["status"] for key, entry in entries.items()}
    overall = "passed" if all(value == "passed" for value in statuses.values()) else \
              "failed" if any(value == "failed" for value in statuses.values()) else "incomplete"
    summary = {"overall": overall, "integration_tests_exit_code": integration_exit,
               "integration_test_cases": len(cases), "fake_transport_calls": fake_transport_calls,
               "evidence_flow_fake_transport_calls": a3_fake_calls,
               "external_actions": action_snapshot["counters"], "sentinel_selftest": selftest["counters"],
               "full_suite": full_suite, "old_acceptance": old_acceptance,
               "history_preview_status": history_preview["status"] if history_preview else "not_run",
               "acceptance": entries}
    _json(out / "summary.json", summary)
    lines = ["# E01-E10 offline integration acceptance", "", f"Overall: **{overall}**", "",
             "| ID | Status | Evidence |", "|---|---|---|"]
    for key, entry in entries.items():
        lines.append(f"| {key} | {entry['status']} | {', '.join(entry['evidence']) or '-'} |")
    lines.extend(["", "## Scope", "", "Fake transport calls are nonzero. Real model, Worker, formal verification, final review and publication counters are runtime observations under the sentinel.", "",
                  "Private history sufficiency and old strict acceptance are reported separately and are not promoted to passed."])
    (out / "ACCEPTANCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"overall": overall, "output": str(out), "acceptance": statuses}, ensure_ascii=False, indent=2))
    return 0 if overall == "passed" else 2 if overall == "incomplete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

import copy
import json
import hashlib
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from rethlas_step5.multiroute import MultirouteError
from rethlas_step5.multiroute_budget import BudgetLedger
from rethlas_step5.multiroute_integration import (
    PUBLIC_PROBLEM,
    ScriptedTransport,
    build_help_request,
    build_integration_prompt,
    cite_candidate_evidence,
    create_integration_store,
    deliver_help_request,
    extract_local_lemmas,
    find_approved_evidence,
    make_integration_adapters,
    submit_candidate_lemmas,
    validate_integration_task,
)
from rethlas_step5.multiroute_scheduler import MultirouteScheduler


def candidate_payload(route_id="A", version=1, proof=None, statement=None):
    proof = proof or f"proof-{route_id}-v{version} ROUTE_{route_id}_PRIVATE_V{version}"
    statement = statement or "S_n<1"
    return {
        "branch": route_id,
        "current_conclusion": "complete",
        "proof_or_counterexample": proof,
        "dependencies": [],
        "unresolved_gaps": [],
        "proof_status": "unconditional",
        "conditional_assumptions": [],
        "next_step": "verify",
        "blueprint_markdown": f"## statement\n\n{statement}\n\n## proof\n\n{proof}",
        "proof": proof,
    }


def review_payload(verdict, issues, gaps=None):
    return {
        "response_kind": "review",
        "review": {
            "verdict": verdict,
            "issues": issues,
            "gaps": gaps or [],
            "reviewer": "offline-independent-reviewer",
            "reviewer_version": "integration-v1",
        },
    }


def test_candidate_generation_reuses_shared_explore_draft_artifacts(tmp_path):
    from rethlas_step5.ledger import Ledger

    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=3, concurrency=1)
    transport = ScriptedTransport("A", [candidate_payload("A", 1)])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    result = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    assert result["errors"] == {}
    run_dir = tmp_path / "runs" / result["runs"]["A"]
    assert (run_dir / "draft.json").is_file()
    ledger = Ledger.load(run_dir / "ledger.json")
    assert ledger.get_checkpoint("draft")["path"] == "draft.json"


def test_complete_route_loop_revises_and_reselects_without_new_request(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=12, concurrency=1)
    transport = ScriptedTransport("A", [
        candidate_payload("A", 1, proof="S_n<=1/2", statement="S_n<=1/2"),
        review_payload("reject", ["n=2 gives S_2=2/3, so the stronger bound is false"]),
        candidate_payload("A", 2, proof="S_n=1-1/(n+1)<1", statement="S_n<1"),
        review_payload("correct", []),
        candidate_payload("A", 3, proof="S_n<=1/2", statement="S_n<=1/2"),
        review_payload("reject", ["the stronger claim S_n<=1/2 is refuted by n=2"]),
    ])
    adapters = make_integration_adapters(store, {"A": transport}, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    plans = {"A": [
        {"cycle": 1, "stage": "generate"},
        {"cycle": 2, "stage": "review", "context": {"parent_candidate": {"from_result": 0}}},
        {"cycle": 3, "stage": "revise", "context": {"parent_candidate": {"from_result": 0},
                                                       "review": {"from_result": 1}}},
        {"cycle": 4, "stage": "review", "context": {"parent_candidate": {"from_result": 2}}},
        {"cycle": 5, "stage": "generate", "context": {"parent_candidate": {"from_result": 2}}},
        {"cycle": 6, "stage": "review", "context": {"parent_candidate": {"from_result": 4}}},
    ]}
    result = scheduler.run_pipeline(plans)

    assert result["errors"] == {}, result["errors"]
    assert len(transport.calls) == 6
    assert result["budget"]["reserved"] == 6
    ids = result["candidates"]["A"]
    assert len(ids) == 3
    v1, v2, v3 = [store.load_candidate(candidate_id) for candidate_id in ids]
    assert v2["parent_candidate"] == v1["candidate_id"]
    assert v2["review"]["verdict"] == "reject"
    assert v3["parent_candidate"] == v2["candidate_id"]
    assert result["reviews"]["A"][0]["verdict"] == "reject"
    assert result["reviews"]["A"][1]["verdict"] == "correct"
    assert result["reviews"]["A"][2]["verdict"] == "reject"
    review_prompt = transport.calls[1]["messages"][1]["content"]
    assert v1["proof"] in review_prompt
    assert "author_self_evaluation" not in review_prompt
    assert "actual_scope" not in review_prompt
    revise_prompt = transport.calls[2]["messages"][1]["content"]
    assert "n=2 gives S_2=2/3" in revise_prompt
    assert f"PARENT_{v1['candidate_id']}" in revise_prompt

    before = scheduler.budget.summary()
    selection = store.select_reviewed_candidate(ids, result["reviews"]["A"],
                                                "reselect the candidate accepted by bound independent reviews")
    after = scheduler.budget.summary()
    assert selection["selected_candidates"] == [v2["candidate_id"]]
    assert after["reserved"] == before["reserved"] == 6
    assert len(transport.calls) == 6
    assert store.load_candidate(v3["candidate_id"])["statement"] == "S_n<=1/2"


def _section(prompt, name):
    return prompt.split(f"## {name}\n", 1)[1].split("\n## ", 1)[0].strip()


def strict_draft_payload(route_id="A", version=1, proof=None, statement=None):
    """Return only the ten fields promised by the final Explore prompt."""
    proof = proof or f"proof-{route_id}-v{version}"
    statement = statement or "S_n<1"
    return {
        "branch": route_id,
        "current_conclusion": "complete",
        "proof_or_counterexample": proof,
        "dependencies": [],
        "unresolved_gaps": [],
        "proof_status": "unconditional",
        "conditional_assumptions": [],
        "next_step": "verify",
        "blueprint_markdown": f"## statement\n\n{statement}\n\n## proof\n\n{proof}",
        "proof": proof,
    }


def test_strict_prompt_contract_round_trips_generation_and_revision(tmp_path):
    from rethlas_step5.auto import EXPLORE_DRAFT_FIELDS

    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=12, concurrency=1)
    first = strict_draft_payload("A", 1, proof="S_n<=1/2", statement="S_n<=1/2")
    revised = strict_draft_payload("A", 2, proof="S_n=1-1/(n+1)<1", statement="S_n<1")
    assert set(first) == set(EXPLORE_DRAFT_FIELDS)
    assert "candidate_statement" not in first and "response_kind" not in first
    transport = ScriptedTransport("A", [
        first,
        review_payload("reject", ["n=2 gives S_2=2/3, so the stronger bound is false"]),
        revised,
    ])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    result = scheduler.run_pipeline({"A": [
        {"cycle": 1, "stage": "generate"},
        {"cycle": 2, "stage": "review", "context": {"parent_candidate": {"from_result": 0}}},
        {"cycle": 3, "stage": "revise", "context": {"parent_candidate": {"from_result": 0},
                                                       "review": {"from_result": 1}}},
    ]})
    assert result["errors"] == {}, result["errors"]
    assert len(transport.calls) == 3
    for call in transport.calls:
        if "Return only one JSON object" in call["messages"][1]["content"]:
            assert all(f'"{field}"' in call["messages"][1]["content"] for field in EXPLORE_DRAFT_FIELDS)
    v1, v2 = [store.load_candidate(candidate_id) for candidate_id in result["candidates"]["A"]]
    assert v1["statement"] == "S_n<=1/2"
    assert v2["statement"] == "S_n<1"
    assert v1["proof"] == "S_n<=1/2" and v2["proof"] == "S_n=1-1/(n+1)<1"
    assert store.read_group()["statement"]["sections"]["Statement"] == PUBLIC_PROBLEM["sections"]["Statement"]


def _bound_review(candidate, verdict):
    return {"candidate_id": candidate["candidate_id"],
            "candidate_sha256": __import__("rethlas_step5.multiroute", fromlist=["canonical_hash"]).canonical_hash(candidate),
            "route_id": candidate["route_id"], "verdict": verdict, "issues": [], "gaps": [],
            "reviewer": "offline-independent-reviewer", "reviewer_version": "integration-v1"}


@pytest.mark.parametrize("draft_kind", ["complete", "partial", "conditional", "malformed"])
def test_final_messages_are_sufficient_for_draft_and_review(tmp_path, draft_kind):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=8, concurrency=1)

    def draft_from_prompt(messages):
        prompt = messages[-1]["content"]
        shape = prompt.split("Return only one JSON object with exactly these fields:\n", 1)[1].split("\n}", 1)[0]
        fields = re.findall(r'^\s*"([^"]+)":', shape, re.MULTILINE)
        proof = "S_n is a finite sum; a bound is needed." if draft_kind != "complete" else "S_n=1-1/(n+1)<1"
        draft = dict.fromkeys(fields)
        draft.update(branch="test", current_conclusion="complete" if draft_kind == "complete" else "partial",
                     proof_or_counterexample=proof, dependencies=[], next_step="continue",
                     unresolved_gaps=[] if draft_kind == "complete" else ["justify the remaining bound"],
                     proof_status="conditional" if draft_kind == "conditional" else "unconditional",
                     conditional_assumptions=["extra comparison hypothesis"] if draft_kind == "conditional" else [],
                     proof=proof, blueprint_markdown=f"## statement\n\nS_n<1\n\n## proof\n\n{proof}")
        examples = {}
        for heading in ("Local lemma", "Rejected stronger claim", "Evidence use", "Induction calculation"):
            value = prompt.split(f"## {heading}\n\n```json\n", 1)[1].split("\n```", 1)[0]
            examples[heading] = json.loads(value)
        if draft_kind in {"partial", "malformed"}:
            lemma = examples["Local lemma"]
            lemma.update(statement="For n>=1 the finite sum is nonnegative",
                         proof="Each summand is positive")
            if draft_kind == "malformed":
                lemma.pop("proof")
            for heading in ("Local lemma", "Rejected stronger claim"):
                draft["blueprint_markdown"] += f"\n\n## {heading}\n\n```json\n{json.dumps(examples[heading])}\n```"
        return draft

    def review_from_prompt(messages):
        prompt = messages[-1]["content"]
        template = json.loads(prompt.rsplit("```json\n", 1)[1].split("\n```", 1)[0])
        template["review"].update(reviewer="offline-independent-reviewer", reviewer_version="v-test",
                                  verdict="reject", issues=["scope must be checked"])
        return template

    transport = ScriptedTransport("A", [draft_from_prompt, review_from_prompt, draft_from_prompt])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    result = scheduler.run_pipeline({"A": [
        {"cycle": 1, "stage": "generate"},
        {"cycle": 2, "stage": "review", "context": {"parent_candidate": {"from_result": 0}}},
        {"cycle": 3, "stage": "revise", "context": {"parent_candidate": {"from_result": 0},
                                                       "review": {"from_result": 1}}},
    ]})
    if draft_kind == "malformed":
        assert result["errors"]["A"]
        assert result["candidates"]["A"] == []
        return
    assert result["errors"] == {}, result["errors"]
    first, revision = [store.load_candidate(cid) for cid in result["candidates"]["A"]]
    assert result["reviews"]["A"][0]["verdict"] == "reject"
    assert revision["parent_candidate"] == first["candidate_id"]
    assert revision["complete_proof_eligible"] is (draft_kind == "complete")
    if draft_kind == "partial":
        library = _test_library(store)
        item, = submit_candidate_lemmas(library, revision)
        assert item["status"] == "pending"
        assert library.export_queue()["pending"][0]["evidence_id"] == item["evidence_id"]
    if draft_kind == "conditional":
        assert revision["conditional_assumptions"] == ["extra comparison hypothesis"]


def _save_citation_candidate(store, candidate, cycle=1):
    reserved = {"candidate_id", "route_id", "cycle", "problem_id", "group_id", "content_hash"}
    payload = {key: value for key, value in candidate.items() if key not in reserved}
    return store.save_candidate(candidate["route_id"], cycle, payload)


def test_reselection_is_determined_by_bound_reviews(tmp_path):
    from rethlas_step5.multiroute import GroupStore

    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=3, concurrency=1)
    candidates = []
    for version, statement in ((1, "S_n<=1/2"), (2, "S_n<1")):
        candidate_id = store.save_candidate("A", version, {
            "statement": statement, "proof": f"proof-{version}", "assumptions": [],
            "exploration_status": "complete_candidate", "complete_proof_eligible": True})["candidate_id"]
        candidates.append(store.load_candidate(candidate_id))
    ids = [candidate["candidate_id"] for candidate in candidates]
    selected = GroupStore.select_reviewed_candidate(
        store, ids, [_bound_review(candidates[0], "reject"), _bound_review(candidates[1], "correct")],
        "select the valid revision")
    assert selected["selected_candidates"] == [ids[1]]
    swapped = GroupStore.select_reviewed_candidate(
        store, ids, [_bound_review(candidates[0], "correct"), _bound_review(candidates[1], "reject")],
        "select the valid earlier candidate")
    assert swapped["selected_candidates"] == [ids[0]]
    rejected = GroupStore.select_reviewed_candidate(
        store, ids, [_bound_review(candidate, "reject") for candidate in candidates], "all rejected")
    assert rejected["selected_candidates"] == []


@pytest.mark.parametrize(("field", "invalid"), [
    ("issues", ["unresolved objection"]), ("gaps", ["missing derivation"]),
    ("critical_errors", ["incorrect estimate"]), ("issues", None),
    ("gaps", None), ("critical_errors", None), ("issues", "absent"),
    ("gaps", "absent"),
])
def test_correct_review_requires_explicit_empty_findings(tmp_path, field, invalid):
    from rethlas_step5.multiroute_integration import validate_integration_payload

    store = create_integration_store(tmp_path / "group", routes=["A"], concurrency=1)
    candidate = store.save_candidate("A", 1, {
        "statement": "S_n<1", "proof": "draft", "assumptions": [],
        "exploration_status": "complete_candidate", "complete_proof_eligible": True,
    })
    review = _bound_review(candidate, "correct")
    if invalid == "absent":
        review.pop(field)
    else:
        review[field] = invalid
    before = store._rows("events.jsonl")

    with pytest.raises(MultirouteError):
        store.select_reviewed_candidate([candidate["candidate_id"]], [review], "selection")
    assert store._rows("events.jsonl") == before
    with pytest.raises(MultirouteError):
        validate_integration_payload({"response_kind": "review", "review": review})


def test_conflicting_review_verdicts_do_not_write_selection(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], concurrency=1)
    candidate = store.save_candidate("A", 1, {
        "statement": "S_n<1", "proof": "draft", "assumptions": [],
        "exploration_status": "complete_candidate", "complete_proof_eligible": True,
    })
    before = store._rows("events.jsonl")
    reviews = [_bound_review(candidate, verdict) for verdict in ("correct", "reject")]
    with pytest.raises(MultirouteError, match="conflicting"):
        store.select_reviewed_candidate([candidate["candidate_id"]], reviews, "selection")
    assert store._rows("events.jsonl") == before


def test_revision_rejects_review_bound_to_another_parent_before_reservation(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=12, concurrency=1)
    transport = ScriptedTransport("A", [
        strict_draft_payload("A", 1, proof="S_n<=1/2", statement="S_n<=1/2"),
        strict_draft_payload("A", 2),
        review_payload("reject", ["stronger claim is false"]),
        strict_draft_payload("A", 3),
    ])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    result = scheduler.run_pipeline({"A": [
        {"cycle": 1, "stage": "generate"},
        {"cycle": 2, "stage": "generate", "context": {"parent_candidate": {"from_result": 0}}},
        {"cycle": 3, "stage": "review", "context": {"parent_candidate": {"from_result": 0}}},
        {"cycle": 4, "stage": "revise", "context": {"parent_candidate": {"from_result": 1},
                                                       "review": {"from_result": 2}}},
    ]})
    # The review is bound to v1 and cannot be attached to the v2 revision.
    assert result["errors"]["A"].startswith("preflight:")
    assert len(transport.calls) == 3
    assert scheduler.budget.summary()["reserved"] == 3


def test_three_routes_receive_same_problem_and_isolated_methods(tmp_path):
    store = create_integration_store(tmp_path / "group", request_limit=9, concurrency=3)
    transports = {route_id: ScriptedTransport(route_id, [candidate_payload(route_id, 1)])
                  for route_id in ("A", "B", "C")}
    adapters = make_integration_adapters(store, transports, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    result = scheduler.run_pipeline({route_id: [{"cycle": 1, "stage": "generate"}]
                                     for route_id in ("A", "B", "C")})

    assert result["errors"] == {}, result["errors"]
    assert result["budget"]["reserved"] == 3
    prompts = {route_id: transport.calls[0]["messages"][1]["content"]
               for route_id, transport in transports.items()}
    for name in PUBLIC_PROBLEM["sections"]:
        assert len({_section(prompt, name) for prompt in prompts.values()}) == 1
        assert _section(prompts["A"], name) == PUBLIC_PROBLEM["sections"][name]
    assert "telescoping" in _section(prompts["A"], "Route Method")
    assert "induction_tail" in _section(prompts["B"], "Route Method")
    assert "permutation_count" in _section(prompts["C"], "Route Method")
    for route_id, prompt in prompts.items():
        assert f"ROUTE_{route_id}_PRIVATE" in prompt
        for other in {"A", "B", "C"} - {route_id}:
            assert f"ROUTE_{other}_PRIVATE" not in prompt
        assert "assuming S_n<1" in _section(prompt, "Forbidden")
    assert store.read_group()["statement"] == PUBLIC_PROBLEM


def test_invalid_input_is_rejected_before_any_run_or_reservation(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=2)
    transports = {route_id: ScriptedTransport(route_id, [candidate_payload(route_id, 1)])
                  for route_id in ("A", "B")}
    adapters = make_integration_adapters(store, transports, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    plans = {
        "A": [{"cycle": 1, "stage": "generate"}],
        "B": [{"cycle": 1, "stage": "generate", "context": {"expected_statement_hash": "wrong"}}],
    }
    with pytest.raises(MultirouteError, match="statement hash mismatch"):
        scheduler.run_pipeline(plans)
    assert store.runs() == []
    assert store._rows("requests.jsonl") == []
    assert all(transport.calls == [] for transport in transports.values())


@pytest.mark.parametrize("case", ["missing_statement", "wrong_problem", "materials_hash", "parent_route", "parent_version"])
def test_preflight_rejects_bad_identity_parent_and_materials_without_reservation(tmp_path, case):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    transport = ScriptedTransport("A", [candidate_payload("A", 1)])
    other_transport = ScriptedTransport("B", [candidate_payload("B", 1)])
    scheduler = MultirouteScheduler(
        store, make_integration_adapters(store, {"A": transport, "B": other_transport}, tmp_path / "runs"),
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    context = {"cycle": 1, "stage": "generate"}
    if case == "missing_statement":
        store.data["statement"]["sections"].pop("Goal")
        expected = "six required sections"
    elif case == "wrong_problem":
        context["context"] = {"expected_problem_id": "wrong-problem"}
        expected = "problem identity mismatch"
    elif case == "materials_hash":
        context["context"] = {"materials_hash": "wrong"}
        expected = "route materials hash mismatch"
    elif case == "parent_route":
        parent = store.save_candidate("B", 1, {"statement": "other route", "proof": "other proof", "assumptions": []})
        context["context"] = {"parent_candidate": parent["candidate_id"]}
        expected = "parent candidate route mismatch"
    else:
        parent = store.save_candidate("A", 1, {"statement": "same cycle", "proof": "proof", "assumptions": []})
        context["context"] = {"parent_candidate": parent["candidate_id"]}
        expected = "parent candidate version mismatch"
    with pytest.raises(MultirouteError, match=expected):
        scheduler.run_pipeline({"A": [context]})
    assert store.runs() == []
    assert store._rows("requests.jsonl") == []
    assert transport.calls == []
    assert other_transport.calls == []


def empty_response(request_id="upstream-empty"):
    return {
        "ok": False,
        "http_status": 200,
        "model": "step-5",
        "finish_reason": None,
        "request_id": request_id,
        "elapsed_ms": 1,
        "usage": {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7},
        "content": "",
        "raw_body": "",
        "raw_body_length": 0,
        "stream_events": {"data": 2, "done": 1},
        "error_type": "EmptyResponseBody",
        "error": "no assistant content",
    }


def _one_route_scheduler(store, transport, run_root):
    adapters = make_integration_adapters(store, {"A": transport}, run_root)
    return MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )


def test_three_consecutive_empty_sse_open_circuit_and_preserve_raw_fields(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=9, concurrency=3)
    transport = ScriptedTransport("A", [{"raw_response": empty_response(f"empty-{i}")} for i in range(1, 4)])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    states = []
    for index in range(3):
        result = scheduler.run_pipeline({"A": [{"cycle": index + 1, "stage": "generate"}]})
        assert result["errors"] == {"A": "Step5ResponseError"}
        states.append(scheduler.budget.summary())
    assert [state["empty_bodies"] for state in states] == [1, 2, 3]
    assert [state["effective_concurrency"] for state in states] == [3, 1, 1]
    assert [state["paused_reason"] for state in states] == [None, None, "empty_response_circuit_open"]
    rows = [row for row in store._rows("requests.jsonl") if row["event"] == "result"]
    assert len(rows) == 3
    for index, row in enumerate(rows, 1):
        assert row["failure_kind"] == "empty_sse"
        assert row["http_status"] == 200
        assert row["raw_body_length"] == 0
        assert row["body_length"] == 0
        assert row["body_length_source"] == "raw_body_length"
        assert row["finish_reason"] is None
        assert row["stream_events"] == {"data": 2, "done": 1}
        assert row["token_stats"]["total_tokens"] == 7
        assert row["upstream_request_id"] == f"empty-{index}"
        assert row["error_type"] == "EmptyResponseBody"


def test_empty_empty_success_resets_circuit_and_validates_success(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=9, concurrency=3)
    transport = ScriptedTransport("A", [
        {"raw_response": empty_response("empty-1")},
        {"raw_response": empty_response("empty-2")},
        candidate_payload("A", 1),
    ])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    for index in range(3):
        scheduler.run_pipeline({"A": [{"cycle": index + 1, "stage": "generate"}]})
    summary = scheduler.budget.summary()
    assert summary["empty_bodies"] == 2
    assert summary["effective_concurrency"] == 3
    assert summary["paused_reason"] is None
    assert summary["reserved"] == 3
    assert len(store.candidates()) == 1
    assert store.candidates()[0]["proof"].startswith("proof-A-v1")


@pytest.mark.parametrize("name,response,expected_kind", [
    ("truncated", {"ok": True, "http_status": 200, "model": "step-5", "finish_reason": "length",
                   "request_id": "truncated-1", "content": "{\"proof\":", "usage": {}}, "truncated"),
    ("invalid_json", {"ok": True, "http_status": 200, "model": "step-5", "finish_reason": "stop",
                      "request_id": "invalid-1", "content": "not-json", "usage": {}}, "invalid_json"),
    ("rate_limited", {"ok": False, "http_status": 429, "model": "step-5", "finish_reason": None,
                      "request_id": "429-1", "content": "", "error": "rate limited", "usage": {}}, "rate_limited"),
    ("http_error", {"ok": False, "http_status": 500, "model": "step-5", "finish_reason": None,
                    "request_id": "500-1", "content": "", "error": "server error", "usage": {}}, "http_error"),
])
def test_other_response_failures_are_counted_separately(tmp_path, name, response, expected_kind):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=9, concurrency=1)
    transport = ScriptedTransport("A", [{"raw_response": response}])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    result = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    expected_error = "Step5ProtocolError" if expected_kind in {"truncated", "invalid_json", "schema_error"} else "Step5ResponseError"
    assert result["errors"] == {"A": expected_error}
    summary = scheduler.budget.summary()
    assert summary["empty_bodies"] == 0
    assert summary["failure_kinds"] == {expected_kind: 1}
    assert store.candidates() == []
    row = [row for row in store._rows("requests.jsonl") if row["event"] == "result"][0]
    assert row["failure_kind"] == expected_kind
    assert row["http_status"] == response["http_status"]


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_concurrency_peak_is_independently_computed_from_transport_events(tmp_path, limit):
    store = create_integration_store(tmp_path / "group", request_limit=9, concurrency=limit)
    barrier = threading.Barrier(limit)
    counter_lock = threading.Lock()
    seen = 0

    def synchronize(call):
        nonlocal seen
        with counter_lock:
            seen += 1
            should_wait = seen <= limit
        if should_wait:
            barrier.wait(timeout=5)

    transports = {route_id: ScriptedTransport(route_id, [candidate_payload(route_id, 1)],
                                              before_response=synchronize)
                  for route_id in ("A", "B", "C")}
    adapters = make_integration_adapters(store, transports, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    result = scheduler.run_pipeline({route_id: [{"cycle": 1, "stage": "generate"}]
                                     for route_id in ("A", "B", "C")})
    assert result["errors"] == {}, result["errors"]
    events = []
    for transport in transports.values():
        for event in transport.events:
            call = transport.calls[event["index"]]
            timestamp = call["started_monotonic"] if event["event"] == "enter" else call["finished_monotonic"]
            events.append((timestamp, event["event"], event["call_id"]))
    events.sort(key=lambda item: (item[0], 0 if item[1] == "exit" else 1))
    active = peak = 0
    for _, kind, _ in events:
        active += 1 if kind == "enter" else -1
        peak = max(peak, active)
    assert active == 0
    assert peak == limit
    assert result["peak_inflight"] == limit


def test_c_hanging_does_not_block_a_or_b_checkpoint_progress(tmp_path):
    store = create_integration_store(tmp_path / "group", request_limit=12, concurrency=3)
    release_c = threading.Event()
    c_started = threading.Event()
    b_progressed = threading.Event()

    def hang_c(call):
        c_started.set()
        release_c.wait(timeout=5)

    def mark_b(call):
        if call["index"] == 1:
            b_progressed.set()

    transports = {
        "A": ScriptedTransport("A", [candidate_payload("A", 1), review_payload("correct", [])]),
        "B": ScriptedTransport("B", [candidate_payload("B", 1), review_payload("correct", [])], before_response=mark_b),
        "C": ScriptedTransport("C", [candidate_payload("C", 1)], before_response=hang_c),
    }
    adapters = make_integration_adapters(store, transports, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    plans = {
        "A": [{"cycle": 1, "stage": "generate"},
              {"cycle": 2, "stage": "review", "context": {"parent_candidate": {"from_result": 0}}}],
        "B": [{"cycle": 1, "stage": "generate"},
              {"cycle": 2, "stage": "review", "context": {"parent_candidate": {"from_result": 0}}}],
        "C": [{"cycle": 1, "stage": "generate"}],
    }
    outcome = {}

    def run():
        outcome["result"] = scheduler.run_pipeline(plans)

    thread = threading.Thread(target=run)
    thread.start()
    assert c_started.wait(timeout=5)
    assert b_progressed.wait(timeout=5)
    assert len(transports["A"].calls) == 2
    assert len(transports["B"].calls) == 2
    assert len(transports["C"].calls) == 1
    assert thread.is_alive()
    release_c.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert outcome["result"]["errors"] == {}, outcome["result"]["errors"]
    assert len(outcome["result"]["results"]["C"]) == 1


def test_late_route_uses_snapshot_frozen_at_pipeline_start(tmp_path):
    store = create_integration_store(tmp_path / "group", request_limit=9, concurrency=2)
    release_ab = threading.Event()
    both_started = threading.Barrier(3)

    def wait_ab(call):
        both_started.wait(timeout=5)
        release_ab.wait(timeout=5)

    transports = {
        "A": ScriptedTransport("A", [candidate_payload("A", 1)], before_response=wait_ab),
        "B": ScriptedTransport("B", [candidate_payload("B", 1)], before_response=wait_ab),
        "C": ScriptedTransport("C", [candidate_payload("C", 1)]),
    }
    adapters = make_integration_adapters(store, transports, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    outcome = {}

    def run():
        outcome["result"] = scheduler.run_pipeline({route_id: [{"cycle": 1, "stage": "generate"}]
                                                     for route_id in ("A", "B", "C")})

    thread = threading.Thread(target=run)
    thread.start()
    both_started.wait(timeout=5)
    store.initial_snapshot = lambda: {"approved": [{"evidence_id": "late-evidence", "statement": "late",
                                                     "proof": "late proof"}]}
    release_ab.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert outcome["result"]["errors"] == {}, outcome["result"]["errors"]
    c_prompt = transports["C"].calls[0]["messages"][1]["content"]
    assert _section(c_prompt, "Approved Shared Lemmas") == "[]"
    assert "late-evidence" not in c_prompt


def test_pipeline_first_round_freezes_library_snapshot_but_later_rounds_refresh(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B", "C"], request_limit=12, concurrency=2)
    library = _test_library(store)
    initial = library.submit("A", "initial lemma", "initial proof", source="route-A")
    _approve_item(library, initial)
    release_ab = threading.Event()
    both_started = threading.Barrier(3)

    def wait_ab(_call):
        both_started.wait(timeout=5)
        release_ab.wait(timeout=5)

    transports = {
        "A": ScriptedTransport("A", [candidate_payload("A", 1)], before_response=wait_ab),
        "B": ScriptedTransport("B", [candidate_payload("B", 1)], before_response=wait_ab),
        "C": ScriptedTransport("C", [candidate_payload("C", 1), candidate_payload("C", 2)]),
    }
    scheduler = MultirouteScheduler(store, make_integration_adapters(store, transports, tmp_path / "runs"),
                                    evidence_library=library,
                                    preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context))
    outcome = {}

    def run():
        try:
            outcome["result"] = scheduler.run_pipeline({
                "A": [{"cycle": 1, "stage": "generate"}],
                "B": [{"cycle": 1, "stage": "generate"}],
                "C": [{"cycle": 1, "stage": "generate"}, {"cycle": 2, "stage": "generate"}],
            })
        except BaseException as exc:
            outcome["exception"] = repr(exc)

    thread = threading.Thread(target=run)
    thread.start()
    both_started.wait(timeout=5)
    late = library.submit("A", "late lemma", "late proof", source="route-A")
    _approve_item(library, late)
    release_ab.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert outcome["result"]["errors"] == {}, outcome["result"]["errors"]
    first_prompt = transports["C"].calls[0]["messages"][1]["content"]
    second_prompt = transports["C"].calls[1]["messages"][1]["content"]
    assert initial["statement"] in first_prompt and late["statement"] not in first_prompt
    assert late["statement"] in second_prompt


def test_pausing_one_route_lets_others_advance_and_resume_does_not_repeat_steps(tmp_path):
    store = create_integration_store(tmp_path / "group", request_limit=12, concurrency=3)
    release_c = threading.Event()
    c_started = threading.Event()
    b_progressed = threading.Event()

    def hang_c(call):
        if call["index"] == 0:
            c_started.set()
            release_c.wait(timeout=5)

    def mark_b(call):
        if call["index"] == 1:
            b_progressed.set()

    transports = {
        "A": ScriptedTransport("A", [candidate_payload("A", 1), review_payload("correct", [])]),
        "B": ScriptedTransport("B", [candidate_payload("B", 1), review_payload("correct", [])], before_response=mark_b),
        "C": ScriptedTransport("C", [candidate_payload("C", 1), review_payload("correct", [])], before_response=hang_c),
    }
    adapters = make_integration_adapters(store, transports, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    plans = {route_id: [
        {"cycle": 1, "stage": "generate"},
        {"cycle": 2, "stage": "review", "context": {"parent_candidate": {"from_result": 0}}},
    ] for route_id in ("A", "B", "C")}
    outcome = {}

    def run():
        outcome["result"] = scheduler.run_pipeline(plans)

    thread = threading.Thread(target=run)
    thread.start()
    assert c_started.wait(timeout=5)
    scheduler.pause_route("C", "integration-test")
    assert b_progressed.wait(timeout=5)
    assert len(transports["A"].calls) == 2
    assert len(transports["B"].calls) == 2
    assert len(transports["C"].calls) == 1
    scheduler.resume_route("C")
    release_c.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    result = outcome["result"]
    assert result["errors"] == {}, result["errors"]
    assert [record["cycle"] for record in result["results"]["C"]] == [1, 2]
    assert len(transports["C"].calls) == 2
    assert len(result["candidates"]["C"]) == 1


def test_group_pause_blocks_dispatch_until_resume(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=9, concurrency=1)
    transport = ScriptedTransport("A", [candidate_payload("A", 1)])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    scheduler.pause("integration-test")
    with pytest.raises(MultirouteError, match="scheduler paused"):
        scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    assert store.runs() == []
    assert store._rows("requests.jsonl") == []
    assert transport.calls == []
    scheduler.resume()
    result = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    assert result["errors"] == {}
    assert len(transport.calls) == 1


def _wait_until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_staggered_timeout_keeps_b_c_and_late_a_cannot_overwrite_v2(tmp_path):
    store = create_integration_store(tmp_path / "group", request_limit=9, concurrency=3,
                                     request_timeout_seconds=10)
    release_late_a = threading.Event()
    a_started = threading.Event()
    ticks = [0.0, 11.0, 11.0, 11.0]

    def monotonic():
        return ticks.pop(0) if ticks else 11.0

    def hang_first_a(call):
        if call["index"] == 0:
            a_started.set()
            release_late_a.wait(timeout=5)

    transports = {
        "A": ScriptedTransport("A", [candidate_payload("A", 1), candidate_payload("A", 2)], before_response=hang_first_a),
        "B": ScriptedTransport("B", [candidate_payload("B", 1)]),
        "C": ScriptedTransport("C", [candidate_payload("C", 1)]),
    }
    adapters = make_integration_adapters(store, transports, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters, monotonic=monotonic,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    result = scheduler.run_pipeline({route_id: [{"cycle": 1, "stage": "generate"}]
                                     for route_id in ("A", "B", "C")})
    assert a_started.is_set()
    assert result["errors"] == {"A": "request timeout"}
    assert len(result["candidates"]["B"]) == 1
    assert len(result["candidates"]["C"]) == 1
    assert result["candidates"]["A"] == []
    assert result["budget"]["reserved"] == 3
    assert result["budget"]["pending_reconciliation"] == 1
    unknown_id = next(row["request_id"] for row in store._rows("requests.jsonl")
                      if row["route_id"] == "A" and row["status"] == "pending_reconciliation")
    assert unknown_id in scheduler.physical_leases()

    release_late_a.set()
    assert _wait_until(lambda: scheduler.physical_leases() == {})
    scheduler.budget.reconcile(unknown_id, "failed")
    second = scheduler.run_pipeline({"A": [{"cycle": 2, "stage": "generate"}]})
    assert second["errors"] == {}
    assert len(second["candidates"]["A"]) == 1
    assert store.load_candidate(second["candidates"]["A"][0])["proof"].endswith("ROUTE_A_PRIVATE_V2")
    assert len(store.candidates()) == 3
    assert scheduler.budget.summary()["reserved"] == 4
    assert BudgetLedger(store).summary()["reserved"] == 4
    assert BudgetLedger(store).summary()["reserved"] == 4


def test_budget_exhaustion_preserves_undispatched_plan_and_stop_reason(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=1, concurrency=1)
    transport = ScriptedTransport("A", [candidate_payload("A", 1), candidate_payload("A", 2)])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    result = scheduler.run_pipeline({"A": [
        {"cycle": 1, "stage": "generate"},
        {"cycle": 2, "stage": "generate"},
    ]})
    assert result["errors"] == {}
    assert result["stop_reasons"] == {"A": "request budget exhausted"}
    assert result["pending"] == {"A": [{"cycle": 2, "stage": "generate"}]}
    assert result["budget"]["reserved"] == 1
    assert len(transport.calls) == 1


def test_last_budget_slot_race_reserves_exactly_two_requests(tmp_path):
    from rethlas_step5.multiroute_budget import BudgetLedger

    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=2, concurrency=3)
    barrier = threading.Barrier(4)
    outcomes = []

    def reserve(route_id):
        barrier.wait(timeout=5)
        try:
            outcomes.append(BudgetLedger(store).reserve(route_id, "generate", client_id=route_id))
        except MultirouteError as exc:
            outcomes.append(str(exc))

    threads = [threading.Thread(target=reserve, args=(route_id,)) for route_id in ("A", "B", "A")]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=5)
    for thread in threads:
        thread.join(timeout=5)
    reserved = [item for item in outcomes if isinstance(item, dict)]
    rejected = [item for item in outcomes if isinstance(item, str)]
    assert len(reserved) == 2
    assert len(rejected) == 1
    assert "exhausted" in rejected[0]
    assert len([row for row in store._rows("requests.jsonl") if row["event"] == "reserve"]) == 2
    assert len(store._rows("requests.jsonl")) == 2


def test_crash_recovery_repairs_partial_tail_and_ignores_unindexed_candidate(tmp_path):
    from rethlas_step5.multiroute import GroupStore

    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=9, concurrency=1)
    orphan = store.save_candidate("A", 1, {"statement": "orphan", "proof": "orphan proof", "assumptions": []})
    (store.path / "candidates.jsonl").write_text("", encoding="utf-8")
    assert store.candidates() == []
    with pytest.raises(MultirouteError, match="not indexed"):
        store.load_candidate(orphan["candidate_id"])

    requests_path = store.path / "requests.jsonl"
    requests_path.write_bytes(requests_path.read_bytes() + b'{"request_id":"partial"')
    reopened = GroupStore.open(store.path)
    assert reopened._rows("requests.jsonl") == []
    assert requests_path.read_bytes() == b""
    assert [candidate["candidate_id"] for candidate in reopened.candidates()] == [orphan["candidate_id"]]
    transport = ScriptedTransport("A", [candidate_payload("A", 1)])
    scheduler = _one_route_scheduler(reopened, transport, tmp_path / "runs")
    result = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    assert result["errors"] == {}
    assert len(reopened.candidates()) == 2
    assert reopened.candidates()[-1]["proof"].endswith("ROUTE_A_PRIVATE_V1")


def _approval_payloads(item, *, reviewer="test-independent-reviewer"):
    actual = {"name": "actual_1", "verdict": "correct", "critical_errors": [], "gaps": [],
              "reviewer": "offline-actual-reviewer", "reviewer_version": "integration-actual-1",
              "proof_sha256": item["proof_sha256"], "statement_sha256": item["statement_sha256"]}
    final = {"approved": True, "issues": [], "reviewer": reviewer, "reviewer_version": "integration-review-1",
             "proof_sha256": item["proof_sha256"], "statement_sha256": item["statement_sha256"]}
    return actual, final


def _test_library(store, *, allow_test_evidence=True):
    from rethlas_step5.multiroute_evidence import EvidenceLibrary

    return EvidenceLibrary(store, approval_key=b"integration-test-key-32-bytes-long!",
                           allow_test_evidence=allow_test_evidence,
                           independent_reviewers={"test-independent-reviewer", "second-reviewer"})


def test_forged_approved_initial_snapshot_never_enters_route_messages(tmp_path):
    forged = {"evidence_id": "forged-approved", "statement": "forged statement",
              "proof": "forged proof must not enter messages"}
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=9, concurrency=1,
                                     initial_snapshot={"approved": [forged]})
    transport = ScriptedTransport("A", [candidate_payload("A", 1)])
    scheduler = _one_route_scheduler(store, transport, tmp_path / "runs")
    result = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    assert result["errors"] == {}
    prompt = transport.calls[0]["messages"][1]["content"]
    assert _section(prompt, "Approved Shared Lemmas") == "[]"
    assert "forged proof must not enter messages" not in prompt


def test_unapproved_proof_is_hidden_from_messages_and_cannot_be_referenced(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    item = library.submit("A", "L(k)", "1/[k(k+1)]=1/k-1/(k+1)", source="route-A")
    transport = ScriptedTransport("B", [candidate_payload("B", 1)])
    adapters = make_integration_adapters(store, {"A": ScriptedTransport("A", []), "B": transport}, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters, evidence_library=library,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    result = scheduler.run_pipeline({"B": [{"cycle": 2, "stage": "generate"}]})
    assert result["errors"] == {}
    prompt = transport.calls[0]["messages"][1]["content"]
    assert _section(prompt, "Approved Shared Lemmas") == "[]"
    assert item["proof"] not in prompt
    with pytest.raises(MultirouteError, match="unapproved or revoked"):
        library.reference(item["evidence_id"], "B", "induction-step", [])


def test_conditional_reference_requires_each_condition_and_binds_hashes(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    item = library.submit("A", "conditional L", "proof under n>=2", assumptions=["n>=2"], source="route-A",
                          conditional_assumptions=[{"condition": "n>=2", "basis": "route hypothesis",
                                                    "location": "induction step", "unresolved": True}])
    actual, final = _approval_payloads(item)
    assert item["proof_status"] == "conditional"
    assert item["publication_scope"] == "conditional_only"
    assert item["conditional_package_sha256"]
    approved = library.approve(item["evidence_id"], actual, final, evidence_type="route",
                               trusted_history=False, source="route-A")
    assert approved["review"]["proof_status"] == "conditional"
    assert approved["review"]["publication_scope"] == "conditional_only"
    with pytest.raises(MultirouteError, match="unsatisfied conditions"):
        library.reference(item["evidence_id"], "B", "induction-step", [])
    text_only = library.reference(item["evidence_id"], "B", "induction-step", ["n>=2"])
    assert text_only["citation_status"] == "conditional"
    usage = {"evidence_id": item["evidence_id"], "content_fingerprint": item["content_fingerprint"],
             "proof_sha256": item["proof_sha256"], "statement_sha256": item["statement_sha256"],
             "location": "induction-step", "condition_uses": [
                 {"condition": "n>=2", "substitution": "n=m+1", "basis": ["m>=1"], "unresolved": []}]}
    reference = library.reference(item["evidence_id"], "B", "induction-step", ["n>=2"], usage=usage)
    assert reference["satisfied_conditions"] == ["n>=2"]
    assert library.reference_state(reference["reference_id"]) == "active"

    bad_actual, bad_final = _approval_payloads(item)
    bad_actual["proof_sha256"] = "wrong"
    other = library.submit("A", "other", "other proof", source="route-A")
    with pytest.raises(MultirouteError, match="hash mismatch"):
        library.approve(other["evidence_id"], bad_actual, bad_final, evidence_type="route",
                        trusted_history=False, source="route-A")


def test_production_library_rejects_synthetic_test_evidence_and_simulated_approval(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store, allow_test_evidence=False)
    with pytest.raises(MultirouteError, match="test evidence is forbidden"):
        library.submit("A", "test lemma", "test proof", source="synthetic-test", evidence_type="synthetic_test")
    item = library.submit("A", "route lemma", "route proof", source="route-A")
    actual, final = _approval_payloads(item)
    actual["simulated"] = True
    with pytest.raises(MultirouteError, match="simulated"):
        library.approve(item["evidence_id"], actual, final, evidence_type="route",
                        trusted_history=False, source="route-A")
    assert library._get(item["evidence_id"])["status"] == "pending"


@pytest.mark.parametrize("case", ["missing_identity", "same_reviewer", "skipped"])
def test_approval_rejects_missing_identity_same_reviewer_and_skipped(tmp_path, case):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    submit_reviewer = "test-independent-reviewer" if case == "same_reviewer" else "route-A-author"
    item = library.submit("A", "lemma", "proof", reviewer=submit_reviewer,
                          reviewer_version="author-1", source="route-A")
    actual, final = _approval_payloads(item)
    if case == "missing_identity":
        final["reviewer"] = None
    elif case == "same_reviewer":
        final["reviewer"] = submit_reviewer
    else:
        actual["skipped"] = True
    with pytest.raises(MultirouteError):
        library.approve(item["evidence_id"], actual, final, evidence_type="route",
                        trusted_history=False, source="route-A")
    assert library._get(item["evidence_id"])["status"] == "pending"


@pytest.mark.parametrize("case", ["missing_actual_reviewer", "missing_actual_version", "missing_final_reviewer",
                                  "missing_final_version", "blank_final_version", "same_actual_and_final_reviewer"])
def test_approval_requires_distinct_versioned_actual_and_final_reviewers(tmp_path, case):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    item = library.submit("A", "lemma", "proof", source="route-A")
    actual, final = _approval_payloads(item)
    if case == "missing_actual_reviewer":
        actual.pop("reviewer")
    elif case == "missing_actual_version":
        actual.pop("reviewer_version")
    elif case == "missing_final_reviewer":
        final.pop("reviewer")
    elif case == "missing_final_version":
        final.pop("reviewer_version")
    elif case == "blank_final_version":
        final["reviewer_version"] = "   "
    else:
        actual["reviewer"] = final["reviewer"]
    with pytest.raises(MultirouteError):
        library.approve(item["evidence_id"], actual, final, evidence_type="route",
                        trusted_history=False, source="route-A")
    assert library._get(item["evidence_id"])["status"] == "pending"
    assert library._events("evidence_approve") == []
    assert all(row["evidence_id"] != item["evidence_id"] for row in library.snapshot_for_route("B")["approved"])
    with pytest.raises(MultirouteError, match="unapproved or revoked"):
        library.reference(item["evidence_id"], "B", "induction-step", [])


def test_complete_isolated_approval_receipt_remains_valid(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    item = library.submit("A", "lemma", "proof", source="route-A")
    actual, final = _approval_payloads(item)
    approved = library.approve(item["evidence_id"], actual, final, evidence_type="route",
                               trusted_history=False, source="route-A")
    event = library._events("evidence_approve")[0]
    assert approved["status"] == "approved"
    assert event["payload"]["review"]["actual"]["reviewer"] == "offline-actual-reviewer"
    assert event["payload"]["review"]["actual"]["reviewer_version"] == "integration-actual-1"
    assert event["payload"]["review"]["final"]["reviewer"] == "test-independent-reviewer"
    assert event["payload"]["review"]["final"]["reviewer_version"] == "integration-review-1"


def test_candidate_citation_preflight_writes_no_reference_when_calculation_missing(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    package = [{"condition": "k>=1", "basis": "induction hypothesis", "location": "proof", "unresolved": True}]
    item = library.submit("A", "lemma", "proof", assumptions=["k>=1"], conditional_assumptions=package,
                          proof_status="conditional", publication_scope="conditional_only")
    actual, final = _approval_payloads(item)
    library.approve(item["evidence_id"], actual, final, evidence_type="route",
                    trusted_history=False, source="route-A")
    candidate = {"candidate_id": "candidate-B-1", "route_id": "B", "statement": "S_n<1",
                 "proof": "induction proof", "assumptions": [],
                 "used_evidence_query": {"statement": "lemma", "proof": "proof", "assumptions": ["k>=1"],
                                         "dependencies": [], "location": "induction-step"},
                 "evidence_snapshot": library.snapshot_for_route("B")}
    candidate = _save_citation_candidate(store, candidate)
    with pytest.raises(MultirouteError, match="calculation"):
        cite_candidate_evidence(library, candidate, "B", "induction-step", ["k>=1"])
    assert library._events("evidence_reference") == []
    assert not [row for row in store._rows("events.jsonl") if row.get("kind") == "candidate_reference"]


@pytest.mark.parametrize("calculation", ["TODO: x=y", "TBD: x=y", "OPEN: x=y", "x=...", "...", "x=?", "?", "x=？", "？", "待补: x=y"])
def test_candidate_citation_rejects_placeholder_calculation_before_reference(tmp_path, calculation):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    item = library.submit("A", "lemma", "proof", source="route-A")
    _approve_item(library, item)
    proof = f"The remaining calculation is {calculation}"
    candidate = {"candidate_id": "candidate-B-1", "route_id": "B", "statement": "S_n<1",
                 "proof": proof, "assumptions": [],
                 "used_evidence_query": {"statement": "lemma", "proof": "proof", "assumptions": [],
                                         "dependencies": [], "location": "algebra-step"},
                 "evidence_snapshot": library.snapshot_for_route("B"),
                 "algebra_step": calculation}
    candidate = _save_citation_candidate(store, candidate)
    with pytest.raises(MultirouteError, match="calculation"):
        cite_candidate_evidence(library, candidate, "B", "algebra-step")
    assert library._events("evidence_reference") == []
    assert not [row for row in store._rows("events.jsonl") if row.get("kind") == "candidate_reference"]


@pytest.mark.parametrize("calculation", ["x=y", "for the open interval (0,1), x=y", "the set is open, hence x=y"])
def test_candidate_citation_accepts_nonplaceholder_algebra_calculation(tmp_path, calculation):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    item = library.submit("A", "lemma", "proof", source="route-A")
    _approve_item(library, item)
    candidate = {"candidate_id": "candidate-B-1", "route_id": "B", "statement": "S_n<1",
                 "proof": calculation, "assumptions": [],
                 "used_evidence_query": {"statement": "lemma", "proof": "proof", "assumptions": [],
                                         "dependencies": [], "location": "algebra-step"},
                 "evidence_snapshot": library.snapshot_for_route("B"),
                 "algebra_step": calculation}
    candidate = _save_citation_candidate(store, candidate)
    citation = cite_candidate_evidence(library, candidate, "B", "algebra-step")
    assert citation["citation_status"] == "active"
    assert len([row for row in store._rows("events.jsonl") if row.get("kind") == "candidate_reference"]) == 1


def test_conditional_reference_requires_version_bound_usage_package(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    package = [{"condition": "k>=1", "basis": "induction hypothesis", "location": "proof", "unresolved": True}]
    item = library.submit("A", "lemma", "proof", assumptions=["k>=1"], conditional_assumptions=package,
                          proof_status="conditional", publication_scope="conditional_only")
    actual, final = _approval_payloads(item)
    library.approve(item["evidence_id"], actual, final, evidence_type="route",
                    trusted_history=False, source="route-A")
    text_only = library.reference(item["evidence_id"], "B", "induction-step", ["k>=1"])
    assert text_only["citation_status"] == "conditional"
    assert library.reference_state(text_only["reference_id"]) == "conditional"
    usage = {"evidence_id": item["evidence_id"], "content_fingerprint": item["content_fingerprint"],
             "proof_sha256": item["proof_sha256"], "statement_sha256": item["statement_sha256"],
             "location": "induction-step", "condition_uses": [
                 {"condition": "k>=1", "substitution": "k=n+1", "basis": ["n>=1"], "unresolved": []}]}
    active = library.reference(item["evidence_id"], "B", "induction-step", ["k>=1"], usage=usage)
    assert active["citation_status"] == "active"
    assert library.reference_state(active["reference_id"]) == "active"
    before = len(library._events("evidence_reference"))
    usage["proof_sha256"] = "0" * 64
    with pytest.raises(MultirouteError, match="usage|version|hash"):
        library.reference(item["evidence_id"], "B", "induction-step", ["k>=1"], usage=usage)
    assert len(library._events("evidence_reference")) == before


def test_candidate_citation_resolves_evidence_from_route_snapshot_without_embedded_id(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    package = [{"condition": "k>=1", "basis": "induction hypothesis", "location": "proof", "unresolved": True}]
    item = library.submit("A", "L(k)", "1/[k(k+1)]=1/k-1/(k+1)", assumptions=["k>=1"],
                          conditional_assumptions=package, source="route-A")
    _approve_item(library, item)
    calculation = {"base_case": "1-S_1=1/2", "location": "induction-step",
                   "step": "at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+2)"}
    candidate = {"candidate_id": "candidate-B-1", "route_id": "B", "statement": "S_n<1",
                 "assumptions": [], "induction_step": calculation["step"],
                 "induction_calculation": calculation,
                 "proof": calculation["base_case"] + "; " + calculation["step"],
                 "used_evidence_query": {"statement": "L(k)", "proof": "1/[k(k+1)]=1/k-1/(k+1)",
                                         "assumptions": ["k>=1"], "dependencies": [],
                                         "location": "induction-step",
                                         "condition_uses": [{"condition": "k>=1", "substitution": "k=n+1",
                                                             "basis": ["n>=1"], "unresolved": []}]},
                 "evidence_snapshot": library.snapshot_for_route("B")}
    candidate = _save_citation_candidate(store, candidate)
    assert "used_evidence_id" not in candidate
    citation = cite_candidate_evidence(library, candidate, "B", "induction-step", ["k>=1"])
    assert citation["evidence_id"] == item["evidence_id"]
    assert citation["citation_status"] == "active"
    event = next(row["payload"] for row in store._rows("events.jsonl")
                 if row.get("kind") == "candidate_reference")
    assert event["calculation"] == calculation["step"]
    assert event["citation_status"] == "active"


def test_candidate_citation_rejects_other_route_before_reference(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)
    item = library.submit("A", "lemma", "proof")
    actual, final = _approval_payloads(item)
    library.approve(item["evidence_id"], actual, final, evidence_type="route",
                    trusted_history=False, source="route-A")
    candidate = {"candidate_id": "candidate-A-1", "route_id": "A", "statement": "S_n<1",
                 "proof": "induction proof", "assumptions": [],
                 "used_evidence_query": {"statement": "lemma", "proof": "proof", "assumptions": [],
                                         "dependencies": [], "location": "induction-step"},
                 "evidence_snapshot": library.snapshot_for_route("A"), "algebra_step": "x=y"}
    candidate = _save_citation_candidate(store, candidate)
    with pytest.raises(MultirouteError, match="route|attribution"):
        cite_candidate_evidence(library, candidate, "B", "induction-step")
    assert library._events("evidence_reference") == []


def _candidate_with_local_artifacts(route_id="A"):
    proof = "partial fraction identity; the induction tail remains open"
    blueprint = (
        "## statement\n\nS_n<1\n\n## proof\n\n" + proof + "\n\n"
        "## Local lemma\n\n```json\n" + json.dumps({
            "statement": "L(k)", "proof": "1/[k(k+1)]=1/k-1/(k+1)",
            "assumptions": ["k>=1"], "dependencies": [],
            "conditional_assumptions": [{"condition": "k>=1", "basis": "public hypothesis",
                                         "location": "partial fraction identity", "unresolved": True}],
            "proof_status": "conditional", "publication_scope": "conditional_only",
        }, sort_keys=True) + "\n```\n\n"
        "## Rejected stronger claim\n\n```json\n" + json.dumps({
            "statement": "S_n<=1/2", "counterexample_n": 2, "reason": "S_2=2/3",
        }, sort_keys=True) + "\n```\n"
    )
    payload = candidate_payload(route_id, 1, proof=proof, statement="S_n<1")
    payload.update({"current_conclusion": "partial", "unresolved_gaps": ["induction tail is open"],
                    "blueprint_markdown": blueprint})
    return payload


def test_failed_exploration_is_saved_partial_and_yields_reviewable_local_artifacts(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=3, concurrency=1)
    library = _test_library(store)
    transport = ScriptedTransport("A", [_candidate_with_local_artifacts()])
    adapters = make_integration_adapters(store, {"A": transport}, tmp_path / "runs")
    scheduler = MultirouteScheduler(store, adapters, evidence_library=library,
                                    preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context))
    result = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    assert result["errors"] == {}
    candidate = store.load_candidate(result["candidates"]["A"][0])
    assert candidate["exploration_status"] == "partial"
    assert candidate["complete_proof_eligible"] is False
    assert candidate["unresolved_gaps"] == ["induction tail is open"]
    lemmas = extract_local_lemmas(candidate)
    assert len(lemmas) == 1 and lemmas[0]["statement"] == "L(k)"
    assert submit_candidate_lemmas(library, candidate)[0]["status"] == "pending"
    from rethlas_step5.multiroute_integration import extract_failed_stronger_claims
    rejected = extract_failed_stronger_claims(candidate)
    assert rejected[0]["statement"] == "S_n<=1/2"
    assert rejected[0]["counterexample_n"] == 2
    assert candidate["failed_stronger_claims"][0]["statement"] == "S_n<=1/2"


def test_demo_unapproved_extracts_lemma_sanitizes_help_and_proves_delivery(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=12, concurrency=1)
    library = _test_library(store)
    payload = _candidate_with_local_artifacts("A")
    a_transport = ScriptedTransport("A", [payload])
    b_transport = ScriptedTransport("B", [candidate_payload("B", 1)])
    adapters = make_integration_adapters(store, {"A": a_transport, "B": b_transport}, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters, evidence_library=library,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    first = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})
    candidate = store.load_candidate(first["candidates"]["A"][0])
    lemmas = extract_local_lemmas(candidate)
    assert len(lemmas) == 1
    assert lemmas[0]["source_candidate_id"] == candidate["candidate_id"]
    assert lemmas[0]["statement"] == "L(k)"
    pending = submit_candidate_lemmas(library, candidate)
    assert pending[0]["status"] == "pending"
    assert candidate["failed_stronger_claims"][0]["counterexample_n"] == 2

    help_request = build_help_request(candidate, route=store.route("A"),
                                      forbidden=store.read_group()["forbidden"])
    delivered = deliver_help_request(store, help_request, "A", "B")
    assert delivered["status"] == "sent"
    second = scheduler.run_pipeline({"B": [{"cycle": 2, "stage": "generate"}]})
    assert second["errors"] == {}
    b_prompt = b_transport.calls[0]["messages"][1]["content"]
    assert delivered["help_request_id"] in b_prompt
    assert "induction tail is open" in _section(b_prompt, "Help Requests")
    assert "assuming S_n<1" in _section(b_prompt, "Help Requests")
    assert "partial fraction identity" not in _section(b_prompt, "Help Requests")
    assert "partial fraction identity" not in _section(b_prompt, "Approved Shared Lemmas")
    assert "ROUTE_A_PRIVATE" not in _section(b_prompt, "Help Requests")
    received = [row for row in store._rows("events.jsonl") if row.get("kind") == "help_received"]
    assert len(received) == 1
    assert received[0]["payload"]["help_request_id"] == delivered["help_request_id"]
    assert received[0]["payload"]["route_id"] == "B"


def test_induction_calculation_archive_preserves_base_and_full_recurrence():
    from rethlas_step5.multiroute_integration import extract_induction_calculation, map_integration_payload
    calculation = {"base_case": "1-S_1=1/2", "location": "induction-step",
                   "step": "at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+1)-1/((n+1)(n+2))=1/(n+2)"}
    payload = candidate_payload("B", 1, proof="base case and recurrence", statement="1-S_n=1/(n+1)")
    payload["blueprint_markdown"] += "\n## Induction calculation\n\n```json\n" + json.dumps(calculation, sort_keys=True) + "\n```\n"
    query = {"statement": "L(k)", "proof": "partial fractions", "assumptions": ["k>=1"],
             "dependencies": [], "location": "induction-step"}
    payload["blueprint_markdown"] += "\n## Evidence use\n\n```json\n" + json.dumps(query, sort_keys=True) + "\n```\n"
    candidate = map_integration_payload({"response_kind": "candidate", **payload})["candidate"]
    assert candidate["induction_calculation"] == calculation
    assert candidate["induction_step"] == calculation["step"]
    assert candidate["used_evidence_query"] == query
    assert extract_induction_calculation(candidate) == calculation


def test_help_request_is_derived_only_from_saved_gaps_and_allowed_materials():
    route = {"materials": [{"id": "public-algebra", "text": "finite sums"}]}
    candidate = {"statement": "S_n<1", "assumptions": ["n>=1"],
                 "unresolved_gaps": ["induction tail is open"],
                 "help_request": {"proposition": "forged", "assumptions": [],
                                  "allowed_results": ["unapproved proof"], "restrictions": ["self-approved"]}}
    request = build_help_request(candidate, route=route, forbidden=["do not assume S_n<1"])
    task = request["task"]
    assert task["proposition"] == "S_n<1"
    assert task["assumptions"] == ["n>=1"]
    assert task["allowed_results"] == route["materials"]
    assert task["open_gaps"] == ["induction tail is open"]
    assert "do not assume S_n<1" in task["restrictions"]
    encoded = json.dumps(request, sort_keys=True)
    assert "unapproved proof" not in encoded and "self-approved" not in encoded and "forged" not in encoded
    with pytest.raises(MultirouteError, match="gap"):
        build_help_request({"statement": "S_n<1", "assumptions": [], "unresolved_gaps": []}, route=route)


def test_help_request_rejects_unapproved_proof_self_evaluation_and_private_markers(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    base = {"proposition": "L(k)", "assumptions": ["k>=1"], "allowed_results": [], "restrictions": []}
    for extra in ({"proof": "unapproved proof"}, {"self_evaluation": "looks correct"},
                  {"proposition": "ROUTE_A_PRIVATE L(k)"}):
        candidate = {"help_request": {**base, **extra}}
        with pytest.raises(MultirouteError):
            build_help_request(candidate)


def _approve_item(library, item, source="route-A"):
    actual, final = _approval_payloads(item)
    return library.approve(item["evidence_id"], actual, final, evidence_type="route",
                           trusted_history=False, source=source)


def test_group_store_and_evidence_library_use_consistent_lock_order(tmp_path, monkeypatch):
    from rethlas_step5.multiroute import FileLock

    store = create_integration_store(tmp_path / "group", routes=["A", "B"],
                                     request_limit=4, concurrency=2)
    library = _test_library(store)
    item = library.submit("A", "L(k)", "1/[k(k+1)]=1/k-1/(k+1)", source="route-A")
    _approve_item(library, item)

    reference_holds_file_lock = threading.Event()
    release_reference = threading.Event()
    writer_waiting_for_file_lock = threading.Event()
    errors = []
    original_append = store._append_unlocked
    original_enter = FileLock.__enter__

    def gated_append(name, row):
        if name == "events.jsonl" and row.get("kind") == "evidence_reference":
            reference_holds_file_lock.set()
            if not release_reference.wait(5):
                raise RuntimeError("test did not release evidence reference")
        return original_append(name, row)

    def observed_enter(lock):
        if threading.current_thread().name == "candidate-writer":
            writer_waiting_for_file_lock.set()
        return original_enter(lock)

    monkeypatch.setattr(store, "_append_unlocked", gated_append)
    monkeypatch.setattr(FileLock, "__enter__", observed_enter)

    def reference():
        try:
            library.reference(item["evidence_id"], "B", "induction-step", [])
        except BaseException as exc:  # surfaced in the main thread below
            errors.append(exc)

    def write_candidate():
        try:
            payload = candidate_payload("A", 1)
            payload.update({"statement": "S_n<1", "assumptions": []})
            store.save_candidate("A", 1, payload)
        except BaseException as exc:  # surfaced in the main thread below
            errors.append(exc)

    reference_thread = threading.Thread(target=reference, name="evidence-reference")
    writer_thread = threading.Thread(target=write_candidate, name="candidate-writer")
    reference_thread.start()
    assert reference_holds_file_lock.wait(5)
    writer_thread.start()
    assert writer_waiting_for_file_lock.wait(5)
    release_reference.set()
    reference_thread.join(3)
    writer_thread.join(3)

    assert not reference_thread.is_alive(), "evidence reference deadlocked with candidate write"
    assert not writer_thread.is_alive(), "candidate write deadlocked with evidence reference"
    assert errors == []


def test_approved_prompt_preserves_conditional_usage_metadata(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=3, concurrency=1)
    item = {"evidence_id": "e1", "statement": "L(k)", "proof": "partial fractions",
            "assumptions": ["k>=1"], "dependencies": [], "statement_sha256": "a" * 64,
            "proof_sha256": "b" * 64, "content_fingerprint": "c" * 64,
            "required_conditions": ["k>=1"],
            "conditional_assumptions": [{"condition": "k>=1", "basis": "public hypothesis",
                                          "location": "proof", "unresolved": True}],
            "proof_status": "conditional", "publication_scope": "conditional_only"}
    prompt = {"stage": "generate", "route_id": "B", "cycle": 2, "run_id": "run-B",
              "group_request_id": "request-B", "problem_id": store.read_group()["problem_id"],
              "group_id": store.read_group()["group_id"]}
    text = build_integration_prompt(store, prompt, {"approved": [item]})
    context = json.loads(_section(text, "Approved Shared Lemmas"))
    assert context[0]["content_fingerprint"] == "c" * 64
    assert context[0]["conditional_assumptions"] == item["conditional_assumptions"]
    assert context[0]["proof_status"] == "conditional"
    assert context[0]["publication_scope"] == "conditional_only"


def test_pipeline_refreshes_later_round_snapshots_after_approval_and_revocation(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=6, concurrency=1)
    library = _test_library(store)
    seen = []
    holder = {}

    class ChangingEvidenceClient:
        def request(self, prompt, snapshot):
            seen.append(copy.deepcopy(snapshot))
            if prompt["cycle"] == 1:
                item = library.submit("A", "L(k)", "partial fractions", source="route-A")
                actual, final = _approval_payloads(item)
                library.approve(item["evidence_id"], actual, final, evidence_type="route",
                                trusted_history=False, source="route-A")
                holder["id"] = item["evidence_id"]
            elif prompt["cycle"] == 2:
                library.revoke(holder["id"], "withdraw before next round")
            return {"text": "proof", "finish_reason": "stop",
                    "candidate": {"statement": "S_n<1", "proof": f"proof-{prompt['cycle']}", "assumptions": []}}

    scheduler = MultirouteScheduler(store, {"A": ChangingEvidenceClient()}, evidence_library=library)
    result = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"},
                                           {"cycle": 2, "stage": "generate"},
                                           {"cycle": 3, "stage": "generate"}]})
    assert result["errors"] == {}
    assert seen[0]["approved"] == []
    assert [item["evidence_id"] for item in seen[1]["approved"]] == [holder["id"]]
    assert seen[2]["approved"] == []


def test_matching_uses_receiving_route_latest_snapshot(tmp_path, monkeypatch):
    store = create_integration_store(tmp_path / "group", routes=["A", "B", "C"], request_limit=20, concurrency=1)
    library = _test_library(store)
    unrelated = library.submit("C", "unrelated", "unrelated proof", source="route-C")
    _approve_item(library, unrelated, source="route-C")
    seen = []
    original = library.snapshot_for_route

    def snapshot(route_id):
        seen.append(route_id)
        return original(route_id)

    monkeypatch.setattr(library, "snapshot_for_route", snapshot)
    assert find_approved_evidence(library, "L(k)", "partial fractions", ["k>=1"], [], route_id="B") is None
    target = library.submit("A", "L(k)", "partial fractions", assumptions=["k>=1"], source="route-A",
                            conditional_assumptions=[{"condition": "k>=1", "basis": "public hypothesis",
                                                      "location": "proof", "unresolved": True}])
    _approve_item(library, target)
    matched = find_approved_evidence(library, "L(k)", "partial fractions", ["k>=1"], [], route_id="B")
    assert matched["evidence_id"] == target["evidence_id"]
    library.revoke(target["evidence_id"], "withdraw for rematch")
    assert find_approved_evidence(library, "L(k)", "partial fractions", ["k>=1"], [], route_id="B") is None
    assert seen == ["B", "B", "B"]


def test_demo_approved_matches_content_ignores_distractor_and_revocation_invalidates(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B", "C"], request_limit=15, concurrency=1)
    library = _test_library(store)
    payload = _candidate_with_local_artifacts("A")
    a_transport = ScriptedTransport("A", [payload])
    b_transport = ScriptedTransport("B", [])
    c_transport = ScriptedTransport("C", [])
    adapters = make_integration_adapters(store, {"A": a_transport, "B": b_transport, "C": c_transport}, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters, evidence_library=library,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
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
    _approve_item(library, distractor, source="route-C")
    _approve_item(library, target)
    dependent = library.submit("B", "tail formula", "uses L in the induction step",
                               dependencies=[target["evidence_id"]], source="route-B")
    _approve_item(library, dependent, source="route-B")
    snapshot = library.snapshot_for_route("B")
    approved_ids = [item["evidence_id"] for item in snapshot["approved"]]
    assert approved_ids.index(distractor["evidence_id"]) < approved_ids.index(target["evidence_id"])
    matched = find_approved_evidence(library, "L(k)", "1/[k(k+1)]=1/k-1/(k+1)", ["k>=1"], [], route_id="B")
    assert matched["evidence_id"] == target["evidence_id"]

    calculation = {"base_case": "1-S_1=1/2", "location": "induction-step",
                   "step": "at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+1)-1/((n+1)(n+2))=1/(n+2)"}
    query = {"statement": "L(k)", "proof": "1/[k(k+1)]=1/k-1/(k+1)",
             "assumptions": ["k>=1"], "dependencies": [], "location": "induction-step"}
    b_payload = candidate_payload("B", 1, proof=calculation["base_case"] + "; " + calculation["step"],
                                  statement="1-S_n=1/(n+1)")
    b_payload["blueprint_markdown"] += "\n## Induction calculation\n\n```json\n" + json.dumps(calculation, sort_keys=True) + "\n```\n"
    query["condition_uses"] = [{"condition": "k>=1", "substitution": "k=n+1",
                                "basis": ["n>=1"], "unresolved": []}]
    b_payload["blueprint_markdown"] += "\n## Evidence use\n\n```json\n" + json.dumps(query, sort_keys=True) + "\n```\n"
    assert target["evidence_id"] not in json.dumps(b_payload)
    b_transport.responses.append(b_payload)
    second = scheduler.run_pipeline({"B": [{"cycle": 2, "stage": "generate"}]})
    assert second["errors"] == {}
    b_prompt = b_transport.calls[0]["messages"][1]["content"]
    assert target["evidence_id"] in b_prompt
    assert target["proof"] in b_prompt
    b_candidate = store.load_candidate(second["candidates"]["B"][0])
    assert "used_evidence_id" not in b_candidate
    citation = cite_candidate_evidence(library, b_candidate, "B", "induction-step", ["k>=1"])
    assert citation["evidence_id"] == target["evidence_id"]
    assert citation["citation_status"] == "active"
    assert "k=n+1" in citation["calculation"]
    assert b_candidate["induction_calculation"]["base_case"] == "1-S_1=1/2"
    dependent_ref = library.reference(dependent["evidence_id"], "B", "dependent-use", ["k>=1"])
    unrelated_ref = library.reference(distractor["evidence_id"], "C", "unrelated-use", [])

    library.revoke(target["evidence_id"], "integration revocation")
    assert library.reference_state(citation["reference_id"]) == "needs_review"
    assert library.reference_state(dependent_ref["reference_id"]) == "needs_review"
    assert library.reference_state(unrelated_ref["reference_id"]) == "active"
    remaining = {item["evidence_id"] for item in library.snapshot_for_route("B")["approved"]}
    assert target["evidence_id"] not in remaining
    assert dependent["evidence_id"] not in remaining
    assert distractor["evidence_id"] in remaining


def _acceptance_status_entries():
    return {
        "E08": {"status": "passed", "actual": "public dedup and date tests passed", "evidence": []},
        "E09": {"status": "passed", "actual": "full offline suite passed", "evidence": []},
    }


def test_public_dedup_failure_is_not_downgraded_to_missing_history_block():
    from scripts.run_multiroute_integration import _finalize_e08_e09

    entries = _acceptance_status_entries()
    entries["E08"]["status"] = "failed"
    _finalize_e08_e09(entries, history_preview=None, full_suite={"exit_code": 0},
                      old_acceptance=None, old_acceptance_status=None)
    assert entries["E08"]["status"] == "failed"


def test_full_suite_failure_is_not_downgraded_to_old_acceptance_block():
    from scripts.run_multiroute_integration import _finalize_e08_e09

    entries = _acceptance_status_entries()
    _finalize_e08_e09(entries, history_preview={"status": "blocked"}, full_suite={"exit_code": 1},
                      old_acceptance={"exit_code": 2}, old_acceptance_status="incomplete")
    assert entries["E09"]["status"] == "failed"


def test_old_acceptance_exit_one_is_failure_not_known_incomplete_block():
    from scripts.run_multiroute_integration import _finalize_e08_e09

    entries = _acceptance_status_entries()
    _finalize_e08_e09(entries, history_preview={"status": "blocked"}, full_suite={"exit_code": 0},
                      old_acceptance={"exit_code": 1}, old_acceptance_status="incomplete")
    assert entries["E09"]["status"] == "failed"


def test_matching_old_incomplete_exit_two_remains_a_separate_block():
    from scripts.run_multiroute_integration import _finalize_e08_e09

    entries = _acceptance_status_entries()
    _finalize_e08_e09(entries, history_preview={"status": "blocked"}, full_suite={"exit_code": 0},
                      old_acceptance={"exit_code": 2}, old_acceptance_status="incomplete")
    assert entries["E08"]["status"] == "blocked"
    assert entries["E09"]["status"] == "blocked"


def test_history_mapping_preview_is_read_only_and_redacts_private_paths(tmp_path):
    from rethlas_step5.multiroute_integration import preview_history_v1_04

    library = tmp_path / "lemma_library"
    library.mkdir()
    source = library / "V1_04.json"
    source.write_text(json.dumps({"problem_id": "V1_04", "source_problem_id": "V1_04",
                                  "original_statement": "private statement",
                                  "proof": "private proof", "proof_sha256": "a" * 64,
                                  "proof_status": "conditional", "conditional_assumptions": ["H"],
                                  "publication_scope": "conditional_only",
                                  "audit_result": {"run_id": "R1",
                                                   "final_review": {"approved": True, "issues": []},
                                                   "verification_reports": ["private-report.json"]},
                                  "dependencies": ["private dependency"]}), encoding="utf-8")
    before = source.read_bytes()
    preview = preview_history_v1_04(tmp_path)
    assert preview["status"] == "blocked"
    assert preview["source"]["sha256"] == hashlib.sha256(before).hexdigest()
    assert "normalized_statement" in preview["missing_evidence"]
    assert "reviewer_identity_and_version" in preview["missing_evidence"]
    assert "signed_attestation" in preview["missing_evidence"]
    assert {"source_problem_id", "source_run_id", "proof_status", "conditional_assumptions",
            "publication_scope"}.issubset(set(preview["recoverable_fields"]))
    assert str(tmp_path) not in json.dumps(preview)
    assert source.read_bytes() == before


def test_public_demo_uses_relative_deadline(tmp_path):
    from rethlas_step5.multiroute import read_json
    from rethlas_step5.multiroute_acceptance import run_public_demo

    now = datetime(2026, 12, 31, 12, 0, 0, tzinfo=timezone.utc)
    root = tmp_path / "public-demo"
    run_public_demo(root, now=now)
    assert read_json(root / "group.json")["deadline_utc"] == "2027-01-30T12:00:00Z"


def test_identical_content_is_deduplicated_across_routes_without_merging_sources(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=9, concurrency=1)
    library = _test_library(store)

    def package(condition):
        return [{"condition": condition, "basis": "public hypothesis",
                 "location": "partial fraction identity", "unresolved": True}]

    first = library.submit("A", "L(k)", "partial fractions", ["k>=1"], [], source="route-A",
                           conditional_assumptions=package("k>=1"))
    second = library.submit("B", "L(k)", "partial fractions", ["k>=1"], [], source="route-B",
                            conditional_assumptions=package("k>=1"))
    assert second["evidence_id"] == first["evidence_id"]
    assert second["sources"] == ["route-A", "route-B"]
    assert second["content_fingerprint"] == first["content_fingerprint"]
    assert second["content_fingerprint"] != second["evidence_id"]
    assert library._get(first["evidence_id"])["status"] == "pending"
    different = library.submit("B", "L(k)", "partial fractions", ["k>=2"], [], source="route-B",
                               conditional_assumptions=package("k>=2"))
    different_proof = library.submit("B", "L(k)", "different proof", ["k>=1"], [], source="route-B",
                                     conditional_assumptions=package("k>=1"))
    different_dependency = library.submit("B", "L(k)", "partial fractions", ["k>=1"], [first["evidence_id"]],
                                          source="route-B", conditional_assumptions=package("k>=1"))
    assert different["evidence_id"] != first["evidence_id"]
    assert different_proof["evidence_id"] != first["evidence_id"]
    assert different_dependency["evidence_id"] != first["evidence_id"]
    assert len(list((store.path / "evidence").glob("*.json"))) == 4


def test_injected_clock_crosses_year_and_resume_preserves_original_deadline(tmp_path):
    from rethlas_step5.multiroute import GroupStore, MultirouteError

    now = datetime(2026, 12, 31, 23, 59, 30, tzinfo=timezone.utc)
    clock = [now]
    root = tmp_path / "group"
    store = create_integration_store(root, routes=["A"], request_limit=3, concurrency=1,
                                     now=now, deadline=now + timedelta(seconds=60), clock=lambda: clock[0])
    original_deadline = store.read_group()["deadline_utc"]
    assert original_deadline == "2027-01-01T00:00:30Z"
    store.assert_within_deadline()
    clock[0] = datetime(2027, 1, 1, 0, 0, 30, tzinfo=timezone.utc)
    with pytest.raises(MultirouteError, match="deadline"):
        store.assert_within_deadline()
    reopened = GroupStore.open(root, clock=lambda: clock[0])
    assert reopened.read_group()["deadline_utc"] == original_deadline
    with pytest.raises(MultirouteError, match="deadline"):
        reopened.assert_within_deadline()


def test_deadline_blocks_new_dispatch_but_allows_reconciliation_and_local_audit(tmp_path):
    from rethlas_step5.multiroute_budget import BudgetLedger

    now = datetime(2026, 12, 31, 23, 59, 30, tzinfo=timezone.utc)
    clock = [now]
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1,
                                     now=now, deadline=now + timedelta(seconds=60), clock=lambda: clock[0])
    budget = BudgetLedger(store)
    request = budget.reserve("A", "generate", run_id="run-A", cycle=1)
    clock[0] = now + timedelta(seconds=61)
    before_requests = store._rows("requests.jsonl")
    with pytest.raises(MultirouteError, match="deadline"):
        budget.reserve("B", "generate", run_id="run-B", cycle=1)
    with pytest.raises(MultirouteError, match="deadline"):
        store.register_run("run-B", "B")
    assert store._rows("requests.jsonl") == before_requests
    assert store.runs() == []

    budget.finish(request["request_id"], {"text": "proof-A"})
    draft = candidate_payload("A", 1)
    candidate_id = store.save_candidate("A", 1, {"statement": "S_n<1",
                                                 "proof": draft["proof"], "assumptions": []})["candidate_id"]
    assert store.load_candidate(candidate_id)["candidate_id"] == candidate_id

    library = _test_library(store)
    item = library.submit("A", "L", "proof")
    actual, final = _approval_payloads(item)
    library.approve(item["evidence_id"], actual, final, evidence_type="route", trusted_history=False, source="route-A")
    reference = library.reference(item["evidence_id"], "B", "step", [])
    assert library.reference_state(reference["reference_id"]) == "active"
    library.revoke(item["evidence_id"], "post-deadline audit revocation")
    assert library.reference_state(reference["reference_id"]) == "needs_review"


def test_single_route_uses_real_runner_and_captures_final_messages(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=12, concurrency=1)
    transport = ScriptedTransport("A", [candidate_payload("A", 1)])
    adapters = make_integration_adapters(store, {"A": transport}, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(
            store, route_id, cycle, context),
    )
    result = scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}]})

    assert result["errors"] == {}
    candidate_id = result["candidates"]["A"][0]
    assert store.load_candidate(candidate_id)["proof"].endswith("ROUTE_A_PRIVATE_V1")
    assert len(transport.calls) == 1
    messages = transport.calls[0]["messages"]
    assert [item["role"] for item in messages] == ["system", "user"]
    prompt = messages[1]["content"]
    for section in ("Statement", "Assumptions", "Goal", "Available Results", "References", "Constraints"):
        assert f"## {section}" in prompt
    assert "ROUTE_A_PRIVATE" in prompt
    assert "ROUTE_B_PRIVATE" not in prompt
    assert "telescoping" in prompt
    assert "assuming S_n<1" in prompt
    assert len(store._rows("requests.jsonl")) == 2
    assert store._rows("requests.jsonl")[-1]["stage"] == "generate"
    assert store._rows("requests.jsonl")[-1]["single_route_call_id"] == store._rows("requests.jsonl")[-1]["request_id"]
    assert transport.calls[0]["call_id"].startswith("physical-A-")


def test_candidate_statement_stops_at_next_secondary_section():
    from rethlas_step5.multiroute_integration import map_integration_payload

    payload = candidate_payload("A", 1, statement="S_n<1")
    payload["blueprint_markdown"] = (
        "## statement\n\nS_n<1\n\n## Local lemma\n\nnot part of the statement\n\n"
        "## proof\n\n" + payload["proof"]
    )
    candidate = map_integration_payload({"response_kind": "candidate", **payload})["candidate"]
    assert candidate["statement"] == "S_n<1"


@pytest.mark.parametrize("conclusion", ["partial", "Partial", "PARTIAL", "partial ", "incomplete",
                                      "conditional", "counterexample", ""])
def test_noncomplete_conclusion_without_gaps_is_not_complete_eligible(conclusion):
    from rethlas_step5.multiroute_integration import map_integration_payload

    payload = candidate_payload("A", 1)
    payload["current_conclusion"] = conclusion
    candidate = map_integration_payload({"response_kind": "candidate", **payload})["candidate"]
    assert candidate["exploration_status"] == "partial"
    assert candidate["complete_proof_eligible"] is False


@pytest.mark.parametrize("conclusion", ["complete", "Completed", " complete candidate draft "])
def test_explicit_complete_conclusion_remains_complete_eligible(conclusion):
    from rethlas_step5.multiroute_integration import map_integration_payload

    payload = candidate_payload("A", 1)
    payload["current_conclusion"] = conclusion
    candidate = map_integration_payload({"response_kind": "candidate", **payload})["candidate"]
    assert candidate["exploration_status"] == "complete_candidate"
    assert candidate["complete_proof_eligible"] is True


@pytest.mark.parametrize("field", ["reviewer", "reviewer_version"])
def test_select_reviewed_candidate_requires_versioned_review_identity(tmp_path, field):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=3, concurrency=1)
    candidate = store.save_candidate("A", 1, {"statement": "S_n<1", "proof": "proof", "assumptions": [],
                                               "exploration_status": "complete_candidate",
                                               "complete_proof_eligible": True})
    candidate = store.load_candidate(candidate["candidate_id"])
    review = _bound_review(candidate, "correct")
    review.pop(field)
    with pytest.raises(MultirouteError, match=field):
        store.select_reviewed_candidate([candidate["candidate_id"]], [review], "select")


@pytest.mark.parametrize("reviewer", ["independent", " same_model ", "STEP5_SAME_MODEL",
                                      "same-model", "same model", "step5-same-model", "step5 same model",
                                      "independent-reviewer", "independent reviewer"])
def test_select_reviewed_candidate_rejects_placeholder_reviewer_identity(tmp_path, reviewer):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=3, concurrency=1)
    candidate = store.save_candidate("A", 1, {"statement": "S_n<1", "proof": "proof", "assumptions": [],
                                               "exploration_status": "complete_candidate",
                                               "complete_proof_eligible": True})
    review = _bound_review(candidate, "correct")
    review["reviewer"] = reviewer
    with pytest.raises(MultirouteError, match="reviewer"):
        store.select_reviewed_candidate([candidate["candidate_id"]], [review], "select")


def test_select_reviewed_candidate_rejects_partial_candidate(tmp_path):
    from rethlas_step5.multiroute import GroupStore

    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=3, concurrency=1)
    candidate = store.save_candidate("A", 1, {"statement": "S_n<1", "proof": "partial proof",
                                               "assumptions": [], "exploration_status": "partial",
                                               "complete_proof_eligible": False})["candidate_id"]
    candidate = store.load_candidate(candidate)
    with pytest.raises(MultirouteError, match="partial|complete"):
        GroupStore.select_reviewed_candidate(store, [candidate["candidate_id"]],
                                             [_bound_review(candidate, "correct")], "select partial")


def test_review_binding_mismatch_is_recorded_as_route_error(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A"], request_limit=6, concurrency=1)
    parent = store.save_candidate("A", 1, {"statement": "S_n<1", "proof": "proof", "assumptions": []})["candidate_id"]
    response = review_payload("correct", [])
    response["review"]["candidate_id"] = "forged-parent"
    transport = ScriptedTransport("A", [response])
    adapters = make_integration_adapters(store, {"A": transport}, tmp_path / "runs")
    scheduler = MultirouteScheduler(
        store, adapters,
        preflight=lambda route_id, cycle, context: validate_integration_task(store, route_id, cycle, context),
    )
    result = scheduler.run_pipeline({"A": [{"cycle": 2, "stage": "review",
                                             "context": {"parent_candidate": parent}}]})
    assert "A" in result["errors"]
    assert not [row for row in store._rows("events.jsonl") if row.get("kind") == "route_review"]


def test_legacy_conditional_reference_without_status_remains_conditional(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1)
    library = _test_library(store)
    item = library.submit("A", "L", "proof", assumptions=["k>=1"], source="route-A",
                          conditional_assumptions=[{"condition": "k>=1", "basis": "public hypothesis",
                                                    "location": "proof", "unresolved": True}])
    _approve_item(library, item)
    library._emit("evidence_reference", {"reference_id": "legacy-ref", "evidence_id": item["evidence_id"],
                                         "route_id": "B", "location": "induction-step",
                                         "satisfied_conditions": ["k>=1"]})
    assert library.reference_state("legacy-ref") == "conditional"


def _citation_payload(proof, calculation, condition_uses):
    payload = candidate_payload("B", 1, proof=proof, statement="1-S_n=1/(n+1)")
    payload["blueprint_markdown"] += "\n## Induction calculation\n\n```json\n" + json.dumps(calculation, sort_keys=True) + "\n```\n"
    query = {"statement": "L(k)", "proof": "1/[k(k+1)]=1/k-1/(k+1)",
             "assumptions": ["k>=1"], "dependencies": [], "location": "induction-step",
             "condition_uses": condition_uses}
    payload["blueprint_markdown"] += "\n## Evidence use\n\n```json\n" + json.dumps(query, sort_keys=True) + "\n```\n"
    return payload


def _conditional_citation_item(library):
    item = library.submit("A", "L(k)", "1/[k(k+1)]=1/k-1/(k+1)", assumptions=["k>=1"], source="route-A",
                          conditional_assumptions=[{"condition": "k>=1", "basis": "public hypothesis",
                                                    "location": "proof", "unresolved": True}])
    _approve_item(library, item)
    return item


def test_candidate_citation_binds_condition_uses_and_generation_snapshot(tmp_path):
    from rethlas_step5.multiroute_integration import map_integration_payload

    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1)
    library = _test_library(store)
    item = _conditional_citation_item(library)
    calculation = {"base_case": "1-S_1=1/2", "location": "induction-step",
                   "step": "at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+2)"}
    proof = "1-S_1=1/2; at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+2)"
    uses = [{"condition": "k>=1", "substitution": "k=n+1", "basis": ["n>=1"], "unresolved": []}]
    payload = _citation_payload(proof, calculation, uses)
    candidate = map_integration_payload({"response_kind": "candidate", **payload},
                                        snapshot=library.snapshot_for_route("B"))["candidate"]
    candidate = store.save_candidate("B", 1, candidate)
    citation = cite_candidate_evidence(library, candidate, "B", "induction-step", ["k>=1"])
    assert citation["citation_status"] == "active"
    assert citation["usage"]["evidence_id"] == item["evidence_id"]
    assert citation["usage"]["condition_uses"] == uses
    original_query = candidate["used_evidence_query"]
    payload["blueprint_markdown"] = payload["blueprint_markdown"].replace(
        json.dumps(original_query, sort_keys=True), json.dumps({key: value for key, value in original_query.items()
                                                               if key != "condition_uses"}, sort_keys=True))
    without_uses = map_integration_payload({"response_kind": "candidate", **payload},
                                           snapshot=library.snapshot_for_route("B"))["candidate"]
    without_uses = store.save_candidate("B", 2, without_uses)
    with pytest.raises(MultirouteError, match="bound"):
        cite_candidate_evidence(library, without_uses, "B", "induction-step", ["k>=1"],
                                usage=citation["usage"])


def test_candidate_citation_rejects_snapshot_that_did_not_see_evidence(tmp_path):
    from rethlas_step5.multiroute_integration import map_integration_payload

    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1)
    library = _test_library(store)
    calculation = {"base_case": "1-S_1=1/2", "location": "induction-step",
                   "step": "at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+2)"}
    proof = "1-S_1=1/2; at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+2)"
    uses = [{"condition": "k>=1", "substitution": "k=n+1", "basis": ["n>=1"], "unresolved": []}]
    payload = _citation_payload(proof, calculation, uses)
    candidate = map_integration_payload({"response_kind": "candidate", **payload},
                                        snapshot=library.snapshot_for_route("B"))["candidate"]
    candidate = store.save_candidate("B", 1, candidate)
    _conditional_citation_item(library)
    with pytest.raises(MultirouteError, match="snapshot"):
        cite_candidate_evidence(library, candidate, "B", "induction-step", ["k>=1"])
    assert library._events("evidence_reference") == []


def test_candidate_citation_rejects_tampered_generation_snapshot(tmp_path):
    from rethlas_step5.multiroute_integration import map_integration_payload

    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1)
    library = _test_library(store)
    calculation = {"base_case": "1-S_1=1/2", "location": "induction-step",
                   "step": "at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+2)"}
    proof = "1-S_1=1/2; at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+2)"
    uses = [{"condition": "k>=1", "substitution": "k=n+1", "basis": ["n>=1"], "unresolved": []}]
    payload = _citation_payload(proof, calculation, uses)
    candidate = map_integration_payload({"response_kind": "candidate", **payload},
                                        snapshot=library.snapshot_for_route("B"))["candidate"]
    candidate = store.save_candidate("B", 1, candidate)
    _conditional_citation_item(library)
    tampered = copy.deepcopy(candidate)
    tampered["evidence_snapshot"] = library.snapshot_for_route("B")
    with pytest.raises(MultirouteError, match="candidate|binding|hash"):
        cite_candidate_evidence(library, tampered, "B", "induction-step", ["k>=1"])
    assert library._events("evidence_reference") == []
    assert not [row for row in store._rows("events.jsonl") if row.get("kind") == "candidate_reference"]


def test_candidate_citation_rejects_tampered_query_condition_uses(tmp_path):
    from rethlas_step5.multiroute_integration import map_integration_payload

    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1)
    library = _test_library(store)
    _conditional_citation_item(library)
    calculation = {"base_case": "1-S_1=1/2", "location": "induction-step",
                   "step": "at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+2)"}
    proof = "1-S_1=1/2; at k=n+1, 1-S_{n+1}=1-S_n-1/((n+1)(n+2))=1/(n+2)"
    uses = [{"condition": "k>=1", "substitution": "k=n+1", "basis": ["n>=1"], "unresolved": ["gap"]}]
    payload = _citation_payload(proof, calculation, uses)
    candidate = map_integration_payload({"response_kind": "candidate", **payload},
                                        snapshot=library.snapshot_for_route("B"))["candidate"]
    candidate = store.save_candidate("B", 1, candidate)
    tampered = copy.deepcopy(candidate)
    tampered["used_evidence_query"]["condition_uses"][0]["unresolved"] = []
    with pytest.raises(MultirouteError, match="candidate|binding|hash"):
        cite_candidate_evidence(library, tampered, "B", "induction-step", ["k>=1"])
    assert library._events("evidence_reference") == []
    assert not [row for row in store._rows("events.jsonl") if row.get("kind") == "candidate_reference"]


@pytest.mark.parametrize("step", ["at k=n+1", "at k=n+1, 1-S_{n+1}=...",
                                  "at k=n+1, x=?", "at k=n+1, 待补",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2)",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2); the predecessor is S_n",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2), assume S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+3), assume S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) and 1-S_n=1/(n+1)",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) where S_n is the predecessor",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) given S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2)+S_n*0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2)+0*S_n",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2), S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) assuming S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) provided that S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) since S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2)+S_n*(0)",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2)+0*(S_n)",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2)+(0)*(S_n)",
                                  "at k=n+1, a_{n+1}=0*(a_n)",
                                  "at k=n+1, a_{n+1}=f(n,a_n)*0",
                                  "at k=n+1, a_{n+1}=0*f(n,a_n)",
                                  "at k=n+1, a_{n+1}=(f(n,a_n))*0",
                                  "at k=n+1, a_{n+1}=f(n,a_n*0)",
                                  "at k=n+1, a_{n+1}=f(n,0*a_n)",
                                  "at k=n+1, a_{n+1}=a_n(x)*0",
                                  "at k=n+1, a_{n+1}=b_{a_n}*0",
                                  "at k=n+1, a_{n+1}=a_n*0.",
                                  "at k=n+1, a_{n+1}=0.*a_n",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) because S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) as S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) if S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) when S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) under the assumption that S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) provided S_n>=0",
                                  "at k=n+1, 1-S_{n+1}=1/(n+2) with S_n>=0",
                                  "at k=n+1, a_{n+1}=a_n*{0}",
                                  "at k=n+1, a_{n+1}={0}*a_n",
                                  "at k=n+1, a_{n+1}={0.0}*a_n",
                                  "at k=n+1, a_{n+1}=((0))*a_n",
                                  "at k=n+1, a_{n+1}=( (0) )*a_n",
                                  r"at k=n+1, a_{n+1}=\left(0\right)*a_n",
                                  r"at k=n+1, a_{n+1}=\big(0\big)*a_n",
                                  "at k=n+1, a_{n+1}=a_n*[0]",
                                  "at k=n+1, a_{n+1}=[0]*a_n",
                                  "at k=n+1, a_{n+1}=[a_n]*0",
                                  "at k=n+1, a_{n+1}=0*[a_n]",
                                  "at k=n+1, a_{n+1}=a_n*-0",
                                  "at k=n+1, a_{n+1}=a_n*+0",
                                  "at k=n+1, a_{n+1}=a_n^2*0",
                                  "at k=n+1, a_{n+1}=(a_n)^2*0",
                                  "at k=n+1, a_{n+1}=a_n^{2}*0.0",
                                  "at k=n+1, a_{n+1}=f(n,a_n)^2*0",
                                  r"at k=n+1, a_{n+1}=a_n\times0",
                                  r"at k=n+1, a_{n+1}=0\times a_n",
                                  "at k=n+1, a_{n+1}=a_n*0.5*0",
                                  r"at k=n+1, a_{n+1}=a_n\cdot0.5*0",
                                  "at k=n+1, a_{n+1}=a_n·0.5·0",
                                  "at k=n+1, a_{n+1}=a_n*(0.5)*0",
                                  "at k=n+1, a_{n+1}=a_n*0.5*(0)",
                                  "at k=n+1, a_{n+1}=a_n*(0.5*0)",
                                  "at k=n+1, a_{n+1}=a_n*(2*0)",
                                  "at k=n+1, a_{n+1}=f(n,a_n)*0.5*0",
                                  "at k=n+1, a_{n+1}=b_{a_n}*0.5*0",
                                  "at k=n+1, a_{n+1}=a_n-a_n",
                                  "at k=n+1, a_{n+1}=a_n*(1-1)",
                                  "at k=n+1, a_{n+1}=a_n*(0.5-0.5)",
                                  "at k=n+1, a_{n+1}=f(a_n-a_n)",
                                  "at k=n+1, a_{n+1}=a_n*0.5-0.5*a_n",
                                  "at k=n+1, a_{n+1}=a_n/a_n",
                                  "at k=n+1, a_{n+1}=a_n^0",
                                  "at k=n+1, a_{n+1}=a_n-a_n+1",
                                  "at k=n+1, a_{n+1}=a_n^0+1",
                                  "at k=n+1, a_{n+1}=a_n/a_n+1",
                                  "at k=n+1, a_{n+1}=a_n^0*a_n^0",
                                  "at k=n+1, a_{n+1}=a_n/(a_n+0)",
                                  "at k=n+1, a_{n+1}=a_n/(0+a_n)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n-0)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n+0.0)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n+0*a_n)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n+(a_n-a_n))",
                                  "at k=n+1, a_{n+1}=a_n/(a_n+a_n-a_n)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n*0.5+0.5*a_n)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n^1)",
                                  "at k=n+1, a_{n+1}=a_n/(1*a_n)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n*1)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n/1)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n+a_n)",
                                  "at k=n+1, a_{n+1}=a_n/(2*a_n)",
                                  "at k=n+1, a_{n+1}=a_n/(a_n*2)",
                                  "at k=n+1, a_{n+1}=(a_n+a_n)/a_n",
                                  "at k=n+1, a_{n+1}=f(a_n^0)",
                                  "at k=n+1, a_{n+1}=f(a_n/a_n)",
                                  "at k=n+1, a_{n+1}=f(a_n/(a_n+0))",
                                  "at k=n+1, a_{n+1}=a_n*1-a_n",
                                  "at k=n+1, a_{n+1}=a_n^1-a_n",
                                  "at k=n+1, a_{n+1}=f(a_n/a_n)+1",
                                  "at k=n+1, a_{n+1}=f(a_n^0)+1",
                                  "at k=n+1, a_{n+1}=a_n/a_n^1",
                                  "at k=n+1, a_{n+1}=a_n^1/a_n",
                                  "at k=n+1, a_{n+1}=(a_n*1)/a_n",
                                  "at k=n+1, a_{n+1}=a_n/(a_n-a_n+a_n)",
                                  "at k=n+1, a_{n+1}=f(g(a_n/a_n))",
                                  "at k=n+1, a_{n+1}=f(g(a_n^0))",
                                  "at k=n+1, a_{n+1}=(a_n+1)/(a_n+1)",
                                  "at k=n+1, a_{n+1}=a_n-(a_n-1)"])
def test_candidate_citation_rejects_incomplete_induction_archive(tmp_path, step):
    from rethlas_step5.multiroute_integration import map_integration_payload

    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1)
    library = _test_library(store)
    _conditional_citation_item(library)
    calculation = {"base_case": "1-S_1=1/2", "location": "induction-step", "step": step}
    uses = [{"condition": "k>=1", "substitution": "k=n+1", "basis": ["n>=1"], "unresolved": []}]
    proof = calculation["base_case"] + "; " + step
    payload = _citation_payload(proof, calculation, uses)
    candidate = map_integration_payload({"response_kind": "candidate", **payload},
                                        snapshot=library.snapshot_for_route("B"))["candidate"]
    candidate = store.save_candidate("B", 1, candidate)
    with pytest.raises(MultirouteError, match="induction|calculation"):
        cite_candidate_evidence(library, candidate, "B", "induction-step", ["k>=1"])
    assert library._events("evidence_reference") == []


@pytest.mark.parametrize("base_case,step", [("a_1=1", "at k=n+1, a_{n+1}=a_n+1"),
                                            ("L(1)=1/2", "at k=n+1, L(k+1)=L(k)+1/((k+1)(k+2))"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n\\cdot0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n·0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(n,a_n)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*0+a_n*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*0.5+0*a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(n,a_n)*0+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=0*f(n,a_n)+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(n,a_n)*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n(x)*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=b_{a_n}*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*0.+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(0)*a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(0.0)*a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(0)*a_n*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(0)*f(n,a_n)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*f(0)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(0,a_n)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n+0"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=0+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n/0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*1"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*10"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n^2*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=(a_n)^2*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(n,a_n)^2*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=[a_n]*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}={a_n}*0.5"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(n,{a_n})"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f[n,a_n]"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(g(n,a_n),a_n)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*0.5*2"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*0.5*0+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n+a_n*0.5*0"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n-a_n+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*0.5-0.5*a_n+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n^0+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n/a_n+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(a_n-a_n)+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*(1-1)+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n^1"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n^0*a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n/(a_n+1)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n^0+f(a_n)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n/(2*a_n+1)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=(a_n+1)/a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(g(a_n))"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n*1+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n^1+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n/(a_n+0)+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(a_n/a_n)+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(a_n^0)+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n/a_n^1+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=(a_n+a_n)/a_n+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n/(a_n+a_n)+a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n^0/a_n"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=a_n/(0*a_n+1)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=(a_n+1)/(a_n+2)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(a_n/(a_n+1))"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(a_n^1)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(a_n*1)"),
                                            ("a_1=1", "at k=n+1, a_{n+1}=f(a_n/a_n+a_n)")])
def test_candidate_citation_accepts_structural_induction_recurrence(tmp_path, base_case, step):
    from rethlas_step5.multiroute_integration import map_integration_payload

    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1)
    library = _test_library(store)
    _conditional_citation_item(library)
    calculation = {"base_case": base_case, "location": "induction-step", "step": step}
    uses = [{"condition": "k>=1", "substitution": "k=n+1", "basis": ["n>=1"], "unresolved": []}]
    payload = _citation_payload(base_case + "; " + step, calculation, uses)
    candidate = map_integration_payload({"response_kind": "candidate", **payload},
                                        snapshot=library.snapshot_for_route("B"))["candidate"]
    candidate = store.save_candidate("B", 1, candidate)
    citation = cite_candidate_evidence(library, candidate, "B", "induction-step", ["k>=1"])
    assert citation["citation_status"] == "active"


def test_candidate_citation_rejects_direct_target_id_and_false_conditions(tmp_path):
    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1)
    library = _test_library(store)
    item = library.submit("A", "L", "proof", source="route-A")
    _approve_item(library, item)
    candidate = {"candidate_id": "candidate-B-1", "route_id": "B", "statement": "S_n<1",
                 "proof": "x=y", "assumptions": [], "used_evidence_id": item["evidence_id"],
                 "algebra_step": "x=y"}
    candidate = _save_citation_candidate(store, candidate)
    with pytest.raises(MultirouteError, match="query|evidence"):
        cite_candidate_evidence(library, candidate, "B", "step")
    candidate = {"candidate_id": "candidate-B-2", "route_id": "B", "statement": "S_n<1",
                 "proof": "x=y", "assumptions": [], "algebra_step": "x=y",
                 "used_evidence_query": {"statement": "L", "proof": "proof", "assumptions": [],
                                         "dependencies": [], "location": "step"},
                 "evidence_snapshot": library.snapshot_for_route("B")}
    candidate = _save_citation_candidate(store, candidate, cycle=2)
    with pytest.raises(MultirouteError, match="conditions"):
        cite_candidate_evidence(library, candidate, "B", "step", False)
    assert library._events("evidence_reference") == []


def test_deliver_help_request_rejects_forged_valid_hash_task(tmp_path):
    from rethlas_step5.multiroute import canonical_hash

    store = create_integration_store(tmp_path / "group", routes=["A", "B"], request_limit=6, concurrency=1)
    store.save_candidate("A", 1, {"statement": "S_n<1", "proof": "partial proof", "assumptions": [],
                                  "unresolved_gaps": ["induction tail is open"]})
    task = {"proposition": "S_n<1", "assumptions": [], "allowed_results": ["unapproved proof text"],
            "restrictions": [], "open_gaps": ["induction tail is open"]}
    request = {"help_request_id": f"help-{canonical_hash(task)[:20]}", "task": task}
    with pytest.raises(MultirouteError, match="saved candidate|help"):
        deliver_help_request(store, request, "A", "B")
    assert not [row for row in store._rows("events.jsonl") if row.get("kind") == "help_request"]


def test_old_acceptance_exit_one_without_full_suite_is_still_failure():
    from scripts.run_multiroute_integration import _finalize_e08_e09

    entries = _acceptance_status_entries()
    _finalize_e08_e09(entries, history_preview={"status": "blocked"}, full_suite=None,
                      old_acceptance={"exit_code": 1}, old_acceptance_status="incomplete")
    assert entries["E09"]["status"] == "failed"

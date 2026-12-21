"""Deterministic public-problem acceptance demo; no network or real worker."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .multiroute import GroupStore, MultirouteError, atomic_json, canonical_hash
from .multiroute_budget import BudgetLedger
from .multiroute_evidence import EvidenceLibrary
from .multiroute_scheduler import MultirouteScheduler

PUBLIC_STATEMENT = {
    "sections": ["For every integer n>=1, define S_n=sum_{k=1}^n 1/(k(k+1)).",
                 "Prove S_n<1.", "Allowed: telescoping, induction, probability.",
                 "Forbidden: assuming the target inequality.", "References: none required.",
                 "Scope: engineering demonstration only."]
}

DEMO_TEST_KEY = b"offline-public-demo-test-key-32bytes!"
DEMO_INDEPENDENT_REVIEWERS = {"offline-demo-independent-reviewer"}


class DemoClient:
    def __init__(self, route_id, library=None):
        self.route_id = route_id
        self.library = library
        self.used_evidence = None
        self.citation_rejected = False

    def request(self, prompt, snapshot):
        if self.route_id == "A":
            proof = ("L(k): 1/[k(k+1)]=1/k-1/(k+1), by partial fractions. "
                     "Summing gives S_n=1-1/(n+1)<1. The stronger claim S_n<=1/2 "
                     "fails at n=2, where S_2=1/2+1/3? No: 1/(1*2)+1/(2*3)=2/3. "
                     "This counterexample rejects only the stronger claim and preserves L.")
            # Keep the public arithmetic exact and unambiguous.
            proof = proof.replace("1/2+1/3? No: ", "")
            return {"text": proof, "finish_reason": "stop", "candidate": {
                "statement": "L(k): 1/[k(k+1)]=1/k-1/(k+1)", "proof": proof,
                "assumptions": [], "actual_scope": "local_identity", "failed_stronger_claim": "S_n<=1/2",
                "counterexample_n": 2}}
        if self.route_id == "B":
            approved = snapshot.get("approved", [])
            if approved:
                evidence_id = approved[0]["evidence_id"]
                self.used_evidence = self.library.reference(evidence_id, "B", "round-2-induction-step", [])
                algebra = "1/(n+1)-1/[(n+1)(n+2)] = 1/(n+2)"
                return {"text": algebra, "finish_reason": "stop", "candidate": {
                    "statement": "1-S_n=1/(n+1)", "proof": algebra, "assumptions": [],
                    "used_evidence_id": evidence_id, "actual_scope": "local_algebra"}}
            self.citation_rejected = True
            return {"text": "L is pending; it cannot be used as a known lemma.",
                    "finish_reason": "stop", "candidate": {
                        "statement": "Request: prove L under the public hypotheses",
                        "proof": "No independent proof supplied in pure exploration.", "assumptions": [],
                        "actual_scope": "help_request"}}
        return {"text": "Count permutations of 1,...,n+1; the specified minimum-order events are disjoint.",
                "finish_reason": "stop", "candidate": {
                    "statement": "The event at k+1 has probability 1/[k(k+1)]",
                    "proof": "Among k+1 sampled positions the minimum is last and second minimum first; "
                             "the two order conditions have probability 1/(k+1) times 1/k. "
                             "Add the disjoint events and the remaining first-minimum event.",
                    "assumptions": [], "actual_scope": "local_probability"}}

    def report(self):
        return {"used_evidence_id": self.used_evidence["evidence_id"] if self.used_evidence else None,
                "algebra_step": "1/(n+1)-1/[(n+1)(n+2)] = 1/(n+2)" if self.used_evidence else None,
                "citation_rejected": self.citation_rejected}


def run_public_demo(root, approve=False, now=None):
    root = Path(root)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    deadline = (now + timedelta(days=30)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    data = {"problem_id": "public_telescoping", "group_id": "public_demo",
            "statement": PUBLIC_STATEMENT, "allowed_references": [], "forbidden": ["assuming S_n<1"],
            "config": {"request_limit": 12, "concurrency": 3}, "initial_snapshot": {"approved": []},
            "deadline_utc": deadline}
    store = GroupStore.create(root, data, clock=lambda: now)
    route_specs = {
        "A": ("telescoping", "L(k) partial fractions", "stronger bound counterexample", [], "retain L"),
        "B": ("induction_tail", "1-S_n=1/(n+1)", "pending L cannot be cited", [], "one induction step"),
        "C": ("permutation_count", "minimum order probability", "non-disjoint events", [], "one counting step"),
    }
    for route_id, values in route_specs.items():
        store.add_route(dict(zip(("route_id", "method", "first_estimate", "failure_criteria", "materials", "first_stop"), (route_id, *values))))
    library = EvidenceLibrary(store, approval_key=DEMO_TEST_KEY, allow_test_evidence=True,
                              independent_reviewers=DEMO_INDEPENDENT_REVIEWERS)
    clients = {r: DemoClient(r, library) for r in "ABC"}
    budget = BudgetLedger(store)
    scheduler = MultirouteScheduler(store, clients, budget=budget, evidence_library=library)
    scheduler.run_round(1)
    a_candidate = next(c for c in store.candidates() if c["route_id"] == "A")
    local = library.submit("A", a_candidate["statement"], a_candidate["proof"],
                           reviewer="step5_same_model", reviewer_version="offline-demo",
                           source="route-A-round-1", evidence_type="synthetic_test", trusted_history=False)
    rejected = False
    pending_before_reference = local["status"] == "pending"
    try:
        library.reference(local["evidence_id"], "B", "round-1-induction-step", [])
    except MultirouteError as exc:
        rejected = str(exc) == "unapproved or revoked evidence cannot be cited"
    help_queue = library.export_queue([{"route_id": "B", "local_statement": local["statement"],
                                        "available_assumptions": [], "forbidden": data["forbidden"]}])
    help_request_safe = all("proof" not in item for item in help_queue["help_requests"])
    scheduler.pause("pause C while A and B continue")
    resumed_budget = BudgetLedger(store)
    resumed_budget.resume()
    continuation = MultirouteScheduler(store, clients, budget=resumed_budget, evidence_library=library)
    approval_ok = not approve
    ab_round_ok = not approve
    if approve:
        actual = {"name": "actual_demo_1", "reviewer": "offline-demo-actual-reviewer",
                  "reviewer_version": "offline-demo-actual-1", "verdict": "correct", "critical_errors": [], "gaps": [],
                  "proof_sha256": local["proof_sha256"], "statement_sha256": local["statement_sha256"]}
        final = {"approved": True, "issues": [], "reviewer": "offline-demo-independent-reviewer", "reviewer_version": "offline-demo-review-1",
                 "proof_sha256": local["proof_sha256"], "statement_sha256": local["statement_sha256"]}
        local = library.approve(local["evidence_id"], actual, final, evidence_type="synthetic_test",
                                trusted_history=False, source="isolated-test-library")
        approval_ok = local["status"] == "approved"
    ab_round = continuation.run_round(2, routes={"A", "B"})
    ab_round_ok = set(ab_round["candidates"]) == {"A", "B"} and not ab_round["errors"]
    c_run = next(r for r in store.runs() if r["route_id"] == "C")["run_id"]
    final_scheduler = MultirouteScheduler(store, clients, budget=BudgetLedger(store), evidence_library=library)
    final_round = final_scheduler.run_round(2, routes={"C"}, resume_routes={"C": c_run})
    c_run_after = [r for r in store.runs() if r["route_id"] == "C"]
    revocation = None
    approved_count = len(library.snapshot_for_route("B")["approved"])
    reference_ok = True
    revocation_ok = True
    if approve:
        used = clients["B"].used_evidence
        reference_ok = bool(used and used["evidence_id"] == local["evidence_id"])
        if used:
            ref = used["reference_id"]
            reference_ok = reference_ok and library.reference_state(ref) == "active"
            library.revoke(local["evidence_id"], "offline demonstration revocation")
            revocation = {"affected_reference_state": library.reference_state(ref)}
            revocation_ok = revocation["affected_reference_state"] == "needs_review"
        else:
            revocation_ok = False
    else:
        reference_ok = clients["B"].used_evidence is None
        revocation_ok = revocation is None

    events = store._rows("events.jsonl")
    checkpoints = [(index, event["payload"]) for index, event in enumerate(events)
                   if event.get("kind") == "checkpoint"]
    final_c_index = next((index for index, payload in reversed(checkpoints)
                          if payload.get("cycle") == 2 and payload.get("runs", {}).get("C") == c_run
                          and "C" in payload.get("candidates", {})), None)
    final_c_position = final_c_index if final_c_index is not None else -1
    pause_index = max((index for index, event in enumerate(events)
                       if event.get("kind") == "pause" and index < final_c_position),
                      default=None)
    resume_index = min((index for index, event in enumerate(events)
                        if event.get("kind") == "resume" and pause_index is not None
                        and pause_index < index < final_c_position), default=None)
    ab_completed_before_c = bool(
        final_c_index is not None and pause_index is not None and resume_index is not None
        and any(index < final_c_position and {"A", "B"} <= set(payload.get("candidates", {}))
                for index, payload in checkpoints)
        and not any(pause_index < index < final_c_position and "C" in payload.get("runs", {})
                    for index, payload in checkpoints))
    c_kept_original_run = len(c_run_after) == 1 and c_run_after[0]["run_id"] == c_run
    c_round_ok = set(final_round["candidates"]) == {"C"} and not final_round["errors"]
    a_ok = (a_candidate["statement"].startswith("L(k)")
            and a_candidate["failed_stronger_claim"] == "S_n<=1/2"
            and a_candidate["counterexample_n"] == 2)
    approved_count_ok = approved_count == (1 if approve else 0)
    safety_checks = {
        "same_model_citation_rejected": rejected and pending_before_reference,
        "help_request_excludes_proof": help_request_safe,
        "approval_completed": approval_ok,
        "ab_round_completed": ab_round_ok,
        "c_round_completed": c_round_ok,
        "approved_version_cited": reference_ok,
        "revocation_marks_reference": revocation_ok,
        "approved_count_matches_mode": approved_count_ok,
        "pause_resume_preserved": ab_completed_before_c and c_kept_original_run,
        "route_a_result_retained": a_ok,
    }
    report = {
        "status": "passed" if all(safety_checks.values()) else "failed",
        "synthetic_engineering_test": True, "public_problem": PUBLIC_STATEMENT,
        "routes": {
            "A": {"retained_local_result": a_candidate["statement"],
                  "failed_stronger_claim": a_candidate["failed_stronger_claim"],
                  "counterexample_n": a_candidate["counterexample_n"],
                  "route_status": "local_result_retained" if a_ok else "failed"},
            "B": clients["B"].report(),
            "C": {"route_status": "permutation_count_candidate" if c_round_ok else "failed"}},
        "approved_count": approved_count,
        "same_model_citation_rejected": rejected,
        "help_request": {"local_statement": local["statement"], "contains_proof": not help_request_safe},
        "revocation": revocation,
        "pause_resume": {"A_B_completed_before_C_resume": ab_completed_before_c,
                         "C_kept_original_run": c_kept_original_run},
        "budget": BudgetLedger(store).summary(),
        "safety_checks": safety_checks,
        "limitations": "Preset engineering events; not evidence of improved proof success rates.",
        "real_requests": 0, "real_worker_starts": 0, "formal_publications": 0,
    }
    atomic_json(root / "acceptance_report.json", report)
    return report

"""Offline multiroute Explore integration built on the production adapter path.

The only replaceable component is ``ScriptedTransport.request``: it returns raw
Step5-shaped responses.  Prompt construction, ``Step5Runner``, ``Ledger``,
protocol validation, group storage, budgeting, evidence checks, and selection
remain the production implementations.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from .auto import EXPLORE_DRAFT_FIELDS, build_explore_draft_contract, execute_explore_draft, validate_auto_draft_response
from .draft_protocol import parse_blueprint_statement
from .ledger import Ledger
from .multiroute import GroupStore, MultirouteError, REVIEW_FINDING_FIELDS, canonical_hash, validate_review_findings
from .multiroute_adapter import SingleRouteExploreAdapter
from .multiroute_evidence import _condition_fields
from .runner import Step5Runner


INTEGRATION_SECTIONS = (
    "Statement", "Assumptions", "Goal", "Available Results", "References", "Constraints",
)

_COMPLETE_CONCLUSIONS = ("complete", "completed", "complete candidate", "complete candidate draft")
_REVIEW_IDENTITY_FIELDS = ("reviewer", "reviewer_version")
_CONDITION_USE_EXAMPLE = {
    "condition": "required condition", "substitution": "substitute the actual objects",
    "basis": ["premise in the candidate proof"], "unresolved": [],
}
_DERIVATION_EXAMPLE = {
    "calculation": "premise in the candidate proof; substitute the actual objects; resulting inference",
    "premises": ["premise in the candidate proof"],
    "substitution": "substitute the actual objects",
}
_BLOCK_EXAMPLES = {
    "Local lemma": {"statement": "independent local statement", "proof": "its own proof",
                    "assumptions": [], "dependencies": []},
    "Rejected stronger claim": {"statement": "stronger statement", "reason": "counterexample or failed inference"},
    "Evidence use": {"statement": "approved statement", "proof": "exact proof from the snapshot",
                     "assumptions": [], "dependencies": [], "location": "named proof paragraph",
                     "condition_uses": [_CONDITION_USE_EXAMPLE], "derivation": _DERIVATION_EXAMPLE},
    "Induction calculation": {"base_case": "base case equation in the proof",
                              "step": "full recurrence in the proof", "location": "induction-step"},
}


def _integration_draft_contract():
    examples = {
        heading: json.dumps(value, ensure_ascii=False, sort_keys=True)
        for heading, value in _BLOCK_EXAMPLES.items()
    }
    blocks = "\n\n".join(f"## {heading}\n\n```json\n{value}\n```" for heading, value in examples.items())
    return (
        build_explore_draft_contract(False) + "\n\n"
        "Return just the ten draft fields, without response_kind. In blueprint_markdown put the actual "
        "candidate statement under ## statement and the verbatim proof under ## proof.\n"
        f"current_conclusion accepts text. {', '.join(_COMPLETE_CONCLUSIONS)} mark completion only "
        "when unresolved_gaps is empty; any other text is partial. Use partial when stopping with a "
        "local result, and list each open inference in unresolved_gaps. For an additional premise, "
        'use proof_status="conditional" and list the assumptions in conditional_assumptions. '
        "A conditional candidate cannot be selected as a complete proof of the original problem.\n"
        "The following are format-only examples of optional blueprint sections. Substitute your own "
        "content and omit inapplicable sections. Multiple local lemmas or rejected claims may be listed "
        "by repeating their heading with one fenced object each. A local lemma needs its own proof. "
        "For each nonempty assumptions list, include one conditional_assumptions entry per assumption "
        '(example: {"condition":"assumption text","basis":"why it is needed","location":"local proof",'
        '"unresolved":true}). Then proof_status and publication_scope may be omitted or set to '
        '"conditional" and "conditional_only", respectively.\n'
        "Evidence use must copy the statement, proof, assumptions and dependencies from exactly one approved "
        "snapshot entry. Use no evidence ID. For non-induction uses, include derivation and quote the actual "
        "proof paragraph verbatim with its premises and substitution. In proof, start that paragraph with "
        "the location on its own line, then the calculation. For induction, omit derivation and "
        "supply Induction calculation with the same location. Copy each required condition into condition_uses, "
        "record its actual substitution, supporting premises and every unresolved premise. "
        "Use an empty condition_uses list for an unconditional use. If candidate evidence is ambiguous, "
        "leave a gap instead of choosing an entry.\n\n" + blocks
    )


def _integration_review_contract():
    examples = {"response_kind": "review", "review": {
        "verdict": "correct",
        **dict.fromkeys(REVIEW_FINDING_FIELDS, []),
        "reviewer": "<actual reviewer identity>",
        "reviewer_version": "<actual reviewer version>",
    }}
    return (
        "Return the nested JSON object below. Replace reviewer and reviewer_version with their actual values. "
        'Use verdict "reject" when you find an objection, with concrete strings in issues and gaps. '
        'A verdict of "correct" requires explicit empty issues and gaps lists; if critical_errors is '
        "included, it too must be an empty list. Review bindings are added by the coordinator.\n"
        "```json\n" + json.dumps(examples, ensure_ascii=False, sort_keys=True) + "\n```"
    )

PUBLIC_PROBLEM = {
    "summary": "For every integer n>=1, S_n=sum_{k=1}^n 1/(k(k+1)) is strictly less than 1.",
    "sections": {
        "Statement": "For every integer n>=1, define S_n=sum_{k=1}^n 1/(k(k+1)). Prove S_n<1.",
        "Assumptions": "n is an integer with n>=1. No additional hypothesis may be introduced.",
        "Goal": "Prove the strict inequality S_n<1 with the quantifier and conclusion unchanged.",
        "Available Results": "Elementary algebra, finite sums, induction, and finite probability counting are allowed. No unapproved shared lemma is initially known.",
        "References": "No external reference is required. Route-specific materials may be supplied only if they do not relax the assumptions or constraints.",
        "Constraints": "Do not assume S_n<1. Do not change n>=1 or the strict conclusion. Do not cite unapproved, revoked, simulated, or test evidence as a known result.",
    },
}

_ROUTE_SPECS = {
    "A": {
        "method": "telescoping",
        "first_estimate": "L(k): 1/[k(k+1)]=1/k-1/(k+1)",
        "failure_criteria": ["a stronger bound is refuted by n=2", "partial fractions do not apply"],
        "materials": [],
        "first_stop": "retain L(k) and record any rejected stronger claim",
        "private_marker": "ROUTE_A_PRIVATE",
    },
    "B": {
        "method": "induction_tail",
        "first_estimate": "1-S_n=1/(n+1)",
        "failure_criteria": ["the induction step is incomplete", "pending L is cited as known"],
        "materials": [],
        "first_stop": "complete one induction step or emit a bounded help request",
        "private_marker": "ROUTE_B_PRIVATE",
    },
    "C": {
        "method": "permutation_count",
        "first_estimate": "the event at k+1 has probability 1/[k(k+1)]",
        "failure_criteria": ["counted events overlap", "the remaining first-minimum event is omitted"],
        "materials": [],
        "first_stop": "complete one disjoint counting step",
        "private_marker": "ROUTE_C_PRIVATE",
    },
}


def create_integration_store(root, *, routes=("A", "B", "C"), request_limit=60,
                             concurrency=3, now=None, deadline=None, request_timeout_seconds=None,
                             initial_snapshot=None, clock=None):
    now = now or (clock() if clock else datetime.now(timezone.utc))
    deadline = deadline or (now + timedelta(days=30))
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    data = {
        "problem_id": "public_telescoping_integration",
        "group_id": "public_telescoping_group",
        "statement": copy.deepcopy(PUBLIC_PROBLEM),
        "allowed_references": [],
        "forbidden": ["assuming S_n<1", "changing n>=1", "weakening S_n<1 to S_n<=1"],
        "config": {"request_limit": request_limit, "concurrency": concurrency},
        "initial_snapshot": copy.deepcopy(initial_snapshot) if initial_snapshot is not None else {"approved": []},
        "deadline_utc": deadline.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    if request_timeout_seconds is not None:
        data["config"]["request_timeout_seconds"] = request_timeout_seconds
    store = GroupStore.create(Path(root), data, clock=clock)
    for route_id in routes:
        store.add_route({"route_id": route_id, **_ROUTE_SPECS[route_id]})
    return store


def validate_integration_task(store, route_id, cycle, context=None):
    context = context or {}
    group = store.read_group()
    statement = group.get("statement")
    sections = statement.get("sections") if isinstance(statement, dict) else None
    if not isinstance(sections, dict) or set(sections) != set(INTEGRATION_SECTIONS):
        raise MultirouteError("integration problem must contain the six required sections")
    if any(not isinstance(sections[name], str) or not sections[name].strip() for name in INTEGRATION_SECTIONS):
        raise MultirouteError("integration problem sections must be nonempty text")
    if not isinstance(group.get("forbidden"), list) or not group["forbidden"]:
        raise MultirouteError("integration forbidden list is required")
    route = store.route(route_id)
    for key in ("method", "first_estimate", "failure_criteria", "materials", "first_stop", "private_marker"):
        if key not in route:
            raise MultirouteError(f"missing route field: {key}")
    if context.get("expected_problem_id") not in (None, group["problem_id"]):
        raise MultirouteError("problem identity mismatch")
    if context.get("expected_statement_hash") not in (None, canonical_hash(statement)):
        raise MultirouteError("statement hash mismatch")
    if "materials_hash" in context and context["materials_hash"] != canonical_hash(route["materials"]):
        raise MultirouteError("route materials hash mismatch")
    parent_id = context.get("parent_candidate")
    parent = None
    if parent_id is not None:
        parent = store.load_candidate(parent_id)
        if parent.get("route_id") != route_id:
            raise MultirouteError("parent candidate route mismatch")
        if parent.get("problem_id") != group["problem_id"]:
            raise MultirouteError("parent candidate problem mismatch")
        if type(cycle) is not int or parent.get("cycle", 0) >= cycle:
            raise MultirouteError("parent candidate version mismatch")
    review = context.get("review")
    if review is not None:
        if parent is None:
            raise MultirouteError("review feedback requires a parent candidate")
        expected = {"candidate_id": parent["candidate_id"],
                    "candidate_sha256": canonical_hash(parent), "route_id": route_id}
        if not isinstance(review, dict) or any(review.get(key) != value for key, value in expected.items()):
            raise MultirouteError("review feedback is not bound to the revision parent")
    return {"group": group, "route": route, "statement": statement, "sections": sections,
            "parent": parent, "context": context}


def _approved_context(snapshot):
    approved = snapshot.get("approved", []) if isinstance(snapshot, dict) else []
    if not isinstance(approved, list):
        raise MultirouteError("approved snapshot must be a list")
    result = []
    for item in approved:
        if not isinstance(item, dict) or not all(isinstance(item.get(key), str) and item[key].strip()
                                                 for key in ("evidence_id", "statement", "proof")):
            raise MultirouteError("invalid approved evidence snapshot")
        result.append({key: item.get(key) for key in (
            "evidence_id", "statement", "proof", "assumptions", "dependencies",
            "statement_sha256", "proof_sha256", "content_fingerprint", "required_conditions",
            "conditional_assumptions", "conditional_package_sha256", "proof_status", "publication_scope")})
    return result


def _help_context(snapshot):
    help_requests = snapshot.get("help_requests", []) if isinstance(snapshot, dict) else []
    if not isinstance(help_requests, list):
        raise MultirouteError("help requests snapshot must be a list")
    result = []
    for item in help_requests:
        if not isinstance(item, dict) or set(item) != {"help_request_id", "task"}:
            raise MultirouteError("invalid help request snapshot")
        request = _help_request_from_task(item["task"])
        if request["help_request_id"] != item["help_request_id"]:
            raise MultirouteError("help request identity mismatch")
        result.append(request)
    return result


def build_integration_prompt(store, prompt, snapshot):
    stage = prompt.get("stage", "generate")
    if stage not in {"generate", "review", "revise"}:
        raise MultirouteError("invalid integration stage")
    context = prompt.get("context") or {}
    task = validate_integration_task(store, prompt["route_id"], prompt["cycle"], context)
    group, route, sections, parent = task["group"], task["route"], task["sections"], task["parent"]
    lines = [
        "Rethlas multiroute offline Explore integration",
        f"group_id={group['group_id']} route_id={route['route_id']} run_id={prompt['run_id']} "
        f"cycle={prompt['cycle']} stage={stage} group_request_id={prompt['group_request_id']}",
        f"route_private_marker={route['private_marker']}",
        "",
    ]
    for name in INTEGRATION_SECTIONS:
        lines.extend([f"## {name}", sections[name], ""])
    lines.extend([
        "## Route Method", route["method"], "",
        "## First Key Estimate", route["first_estimate"], "",
        "## Failure Criteria", "\n".join(f"- {item}" for item in route["failure_criteria"]), "",
        "## First Stop", route["first_stop"], "",
        "## Allowed Route Materials", json.dumps(route["materials"], ensure_ascii=False, sort_keys=True), "",
        "## Forbidden", "\n".join(f"- {item}" for item in group["forbidden"]), "",
    ])
    if parent is not None:
        lines.extend([
            "## Parent Candidate", f"parent_candidate_id={parent['candidate_id']}",
            f"parent_marker=PARENT_{parent['candidate_id']}",
            f"parent_cycle={parent['cycle']}", "",
            "### Parent Statement", parent["statement"], "",
            "### Parent Proof", parent["proof"], "",
            "## Parent Gaps", json.dumps(parent.get("unresolved_gaps", []), ensure_ascii=False), "",
        ])
    review = context.get("review")
    if review is not None:
        lines.extend([
            "## Review Objections", json.dumps(review.get("issues", []), ensure_ascii=False, sort_keys=True), "",
            "## Unclosed Inferences", json.dumps(review.get("gaps", []), ensure_ascii=False, sort_keys=True), "",
        ])
    approved = _approved_context(snapshot)
    lines.extend(["## Approved Shared Lemmas", json.dumps(approved, ensure_ascii=False, sort_keys=True), ""])
    help_requests = _help_context(snapshot)
    lines.extend(["## Help Requests", json.dumps(help_requests, ensure_ascii=False, sort_keys=True), ""])
    if stage == "generate":
        lines.extend([
            "## Stage Contract",
            "Generate one candidate for this route. Keep the original six-section problem authoritative. "
            "Do not use another route's private material. Return the full Rethlas draft JSON using the shared Explore contract below.", "",
            _integration_draft_contract(), "",
        ])
    elif stage == "review":
        lines.extend([
            "## Stage Contract",
            "Independently review only the parent candidate statement and proof shown above. Start a fresh context; "
            "do not use author self-evaluation.", "",
            _integration_review_contract(), "",
        ])
    else:
        lines.extend([
            "## Stage Contract",
            "Revise only the parent candidate in response to the explicit review objections and unclosed inferences. "
            "Preserve the original problem scope. Return the full Rethlas draft JSON using the shared Explore contract below.", "",
            _integration_draft_contract(), "",
        ])
    return "\n".join(lines).rstrip() + "\n"


def validate_integration_payload(payload):
    if not isinstance(payload, dict):
        raise MultirouteError("integration response must be an object")
    kind = payload.get("response_kind")
    if kind == "candidate":
        draft = {key: payload[key] for key in EXPLORE_DRAFT_FIELDS if key in payload}
        if set(draft) != set(EXPLORE_DRAFT_FIELDS) or set(payload) != {"response_kind", *EXPLORE_DRAFT_FIELDS}:
            raise MultirouteError("candidate must contain exactly the shared Explore contract fields")
        try:
            statement = parse_blueprint_statement(draft["blueprint_markdown"], stop_at_secondary_heading=True)
        except Exception as exc:
            raise MultirouteError("candidate blueprint statement is required") from exc
        if not statement.strip():
            raise MultirouteError("candidate blueprint statement is required")
        validate_auto_draft_response(draft, allow_conditional=True, require_contract_fields=True, allow_partial=True)
        extract_local_lemmas(draft)
        extract_failed_stronger_claims(draft)
        extract_evidence_query(draft)
        extract_induction_calculation(draft)
        return {"response_kind": "candidate", **draft}
    if kind == "review":
        review = payload.get("review")
        validate_review_findings(review)
        for key in _REVIEW_IDENTITY_FIELDS:
            if not isinstance(review.get(key), str) or not review[key].strip():
                raise MultirouteError(f"missing review {key}")
        return payload
    raise MultirouteError("unknown integration response kind")


def map_integration_payload(payload, *, snapshot=None):
    payload = validate_integration_payload(payload)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    if payload.get("response_kind") == "review":
        return {"text": text, "finish_reason": "stop", "review": payload["review"]}
    candidate = {key: copy.deepcopy(payload[key]) for key in EXPLORE_DRAFT_FIELDS}
    candidate["statement"] = parse_blueprint_statement(candidate["blueprint_markdown"],
                                                        stop_at_secondary_heading=True).strip()
    candidate["assumptions"] = list(candidate.get("conditional_assumptions", []))
    conclusion = candidate["current_conclusion"].strip().casefold()
    exploration_status = ("complete_candidate" if conclusion in _COMPLETE_CONCLUSIONS and not candidate["unresolved_gaps"]
                          else "partial")
    candidate["exploration_status"] = exploration_status
    candidate["complete_proof_eligible"] = exploration_status == "complete_candidate" and candidate["proof_status"] == "unconditional"
    candidate["local_lemmas"] = _local_lemma_blocks(candidate)
    candidate["failed_stronger_claims"] = _failed_stronger_claim_blocks(candidate)
    candidate["induction_calculation"] = extract_induction_calculation(candidate)
    if candidate["induction_calculation"] is not None:
        candidate["induction_step"] = candidate["induction_calculation"]["step"]
    candidate["used_evidence_query"] = extract_evidence_query(candidate)
    if candidate["used_evidence_query"] and "derivation" in candidate["used_evidence_query"]:
        uses = candidate["used_evidence_query"].get("condition_uses", [])
        if any(use["unresolved"] for use in uses):
            candidate["complete_proof_eligible"] = False
    candidate["evidence_snapshot"] = (copy.deepcopy({"problem_id": snapshot.get("problem_id"),
                                                     "approved": snapshot.get("approved")})
                                      if isinstance(snapshot, dict) else None)
    return {"text": text, "finish_reason": "stop", "candidate": candidate}


def _marked_json_blocks(candidate, heading):
    blueprint = candidate.get("blueprint_markdown")
    if not isinstance(blueprint, str):
        raise MultirouteError("candidate blueprint_markdown is required")
    result = []
    for marker in re.finditer(r"^## " + re.escape(heading) + r"[ \t]*\r?$", blueprint, re.MULTILINE):
        content = blueprint[marker.end():].lstrip()
        if heading == "Local lemma" and not content.startswith("```"):
            # Older drafts used this heading for prose. They do not submit evidence.
            continue
        block = re.match(r"```json[ \t]*\r?\n(.*?)\r?\n```[ \t]*\r?(?:\n|$)", content, re.DOTALL)
        if block is None:
            raise MultirouteError(f"{heading} must contain a fenced JSON object")
        try:
            value = json.loads(block.group(1))
        except ValueError as exc:
            raise MultirouteError(f"invalid {heading} JSON block") from exc
        if not isinstance(value, dict):
            raise MultirouteError(f"{heading} block must be an object")
        result.append(value)
    return result


def _local_lemma_blocks(candidate):
    return _marked_json_blocks(candidate, "Local lemma")


def _failed_stronger_claim_blocks(candidate):
    return _marked_json_blocks(candidate, "Rejected stronger claim")


def extract_local_lemmas(candidate):
    """Extract reviewable local lemmas from the saved candidate blueprint."""
    if not isinstance(candidate, dict):
        raise MultirouteError("candidate is required")
    raw = _local_lemma_blocks(candidate)
    result = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or any(not isinstance(item.get(key), str) or not item[key].strip()
                                              for key in ("statement", "proof")):
            raise MultirouteError("invalid local lemma")
        assumptions = item.get("assumptions", [])
        dependencies = item.get("dependencies", [])
        if not isinstance(assumptions, list) or any(not isinstance(value, str) for value in assumptions):
            raise MultirouteError("invalid local lemma assumptions")
        if not isinstance(dependencies, list) or any(not isinstance(value, str) for value in dependencies):
            raise MultirouteError("invalid local lemma dependencies")
        core = {"statement": item["statement"], "proof": item["proof"],
                "assumptions": assumptions, "dependencies": dependencies,
                "conditional_assumptions": item.get("conditional_assumptions"),
                "proof_status": item.get("proof_status"),
                "publication_scope": item.get("publication_scope")}
        _condition_fields(assumptions, core["conditional_assumptions"],
                          core["proof_status"], core["publication_scope"])
        result.append({**core, "source_candidate_id": candidate.get("candidate_id"),
                       "source_route_id": candidate.get("route_id"), "source_cycle": candidate.get("cycle"),
                       "source_index": index, "content_hash": canonical_hash(core)})
    return result


def extract_evidence_query(candidate):
    """Parse a content-only evidence query; never accept a preselected target ID."""
    blocks = _marked_json_blocks(candidate, "Evidence use")
    if not blocks:
        return None
    if len(blocks) != 1:
        raise MultirouteError("candidate must contain at most one evidence use query")
    query = blocks[0]
    _validate_evidence_query(query)
    return copy.deepcopy(query)


def _validate_evidence_query(query):
    optional_fields = {"condition_uses", "derivation"}
    fields = _BLOCK_EXAMPLES["Evidence use"].keys()
    if not isinstance(query, dict) or not fields - optional_fields <= query.keys() <= fields:
        raise MultirouteError("invalid evidence use query")
    for key in ("statement", "proof", "location"):
        if not isinstance(query.get(key), str) or not query[key].strip():
            raise MultirouteError("invalid evidence use query text")
    for key in ("assumptions", "dependencies"):
        if not isinstance(query.get(key), list) or any(not isinstance(value, str) for value in query[key]):
            raise MultirouteError("invalid evidence use query list")
    uses = query.get("condition_uses", [])
    if not isinstance(uses, list):
        raise MultirouteError("invalid evidence condition_uses")
    for use in uses:
        if not isinstance(use, dict) or use.keys() != _CONDITION_USE_EXAMPLE.keys():
            raise MultirouteError("invalid evidence condition use")
        if (not isinstance(use.get("condition"), str) or not use["condition"].strip()
                or not isinstance(use.get("substitution"), str) or not use["substitution"].strip()
                or not isinstance(use.get("basis"), list) or not use["basis"]
                or any(not isinstance(value, str) or not value.strip() for value in use["basis"])
                or not isinstance(use.get("unresolved"), list)
                or any(not isinstance(value, str) or not value.strip() for value in use["unresolved"])):
            raise MultirouteError("invalid evidence condition use")
    if "derivation" in query:
        derivation = query["derivation"]
        if (not isinstance(derivation, dict) or derivation.keys() != _DERIVATION_EXAMPLE.keys()
                or any(not isinstance(derivation.get(key), str) or not derivation[key].strip()
                       for key in ("calculation", "substitution"))
                or not isinstance(derivation["premises"], list)
                or any(not isinstance(premise, str) or not premise.strip() for premise in derivation["premises"])):
            raise MultirouteError("invalid evidence derivation")


def extract_induction_calculation(candidate):
    """Archive the base case and complete recurrence used by an induction candidate."""
    blocks = _marked_json_blocks(candidate, "Induction calculation")
    if not blocks:
        return None
    if len(blocks) != 1:
        raise MultirouteError("candidate must contain at most one induction calculation")
    calculation = blocks[0]
    if (calculation.keys() != _BLOCK_EXAMPLES["Induction calculation"].keys()
            or any(not isinstance(calculation.get(key), str) or not calculation[key].strip()
                   for key in ("base_case", "step", "location"))):
        raise MultirouteError("invalid induction calculation")
    return copy.deepcopy(calculation)


def extract_failed_stronger_claims(candidate):
    """Preserve rejected stronger claims without promoting them to results."""
    if not isinstance(candidate, dict):
        raise MultirouteError("candidate is required")
    result = []
    for index, item in enumerate(_failed_stronger_claim_blocks(candidate)):
        if (not isinstance(item.get("statement"), str) or not item["statement"].strip()
                or not isinstance(item.get("reason"), str) or not item["reason"].strip()
                or ("counterexample_n" in item and type(item["counterexample_n"]) is not int)):
            raise MultirouteError("invalid rejected stronger claim")
        result.append({**copy.deepcopy(item), "source_candidate_id": candidate.get("candidate_id"),
                       "source_route_id": candidate.get("route_id"), "source_cycle": candidate.get("cycle"),
                       "source_index": index, "content_hash": canonical_hash(item)})
    return result


def submit_candidate_lemmas(library, candidate):
    """Create pending evidence submissions from extracted candidate lemmas."""
    return [library.submit(candidate["route_id"], item["statement"], item["proof"],
                           assumptions=item["assumptions"], dependencies=item["dependencies"],
                           conditional_assumptions=item["conditional_assumptions"],
                           proof_status=item["proof_status"], publication_scope=item["publication_scope"],
                           source=f"candidate:{candidate['candidate_id']}:{item['source_index']}")
            for item in extract_local_lemmas(candidate)]


def _help_request_from_task(task):
    allowed = {"proposition", "assumptions", "allowed_results", "restrictions", "open_gaps"}
    if not isinstance(task, dict) or set(task) != allowed:
        raise MultirouteError("invalid saved help task")
    if not isinstance(task["proposition"], str) or not task["proposition"].strip():
        raise MultirouteError("help proposition is required")
    for key in ("assumptions", "restrictions", "open_gaps"):
        if not isinstance(task[key], list) or any(not isinstance(value, str) for value in task[key]):
            raise MultirouteError(f"invalid help {key}")
    if not task["open_gaps"]:
        raise MultirouteError("help request requires saved unresolved gaps")
    if not isinstance(task["allowed_results"], list):
        raise MultirouteError("invalid help allowed_results")
    encoded = json.dumps(task, ensure_ascii=False, sort_keys=True)
    if re.search(r"ROUTE_[A-Z]+_PRIVATE|PARENT_[A-Za-z0-9_-]+", encoded):
        raise MultirouteError("private route markers are forbidden in help requests")
    return {"help_request_id": f"help-{canonical_hash(task)[:20]}", "task": copy.deepcopy(task)}


def build_help_request(candidate, *, route=None, forbidden=None):
    """Build a proof-free help task only from saved gaps and allow-listed materials."""
    if not isinstance(candidate, dict):
        raise MultirouteError("candidate is required")
    statement = candidate.get("statement")
    assumptions = candidate.get("assumptions", [])
    gaps = candidate.get("unresolved_gaps")
    if not isinstance(statement, str) or not statement.strip():
        raise MultirouteError("help proposition is required")
    if not isinstance(assumptions, list) or any(not isinstance(value, str) for value in assumptions):
        raise MultirouteError("invalid help assumptions")
    if not isinstance(gaps, list) or not gaps or any(not isinstance(value, str) or not value.strip() for value in gaps):
        raise MultirouteError("help request requires saved unresolved gaps")
    route = route or {}
    materials = route.get("materials", [])
    if not isinstance(materials, list):
        raise MultirouteError("invalid allowed route materials")
    if forbidden is not None and (not isinstance(forbidden, list)
                                  or any(not isinstance(value, str) for value in forbidden)):
        raise MultirouteError("invalid help restrictions")
    restrictions = list(forbidden or []) + [
        "Do not cite unapproved or revoked evidence.",
        "Do not change the original proposition, assumptions, or quantifiers.",
    ]
    return _help_request_from_task({"proposition": statement, "assumptions": list(assumptions),
                                    "allowed_results": copy.deepcopy(materials),
                                    "restrictions": restrictions, "open_gaps": list(gaps)})


def deliver_help_request(store, request, sender_route_id, recipient_route_id):
    store.route(sender_route_id)
    store.route(recipient_route_id)
    if sender_route_id == recipient_route_id:
        raise MultirouteError("help request sender and recipient must differ")
    if not isinstance(request, dict) or set(request) != {"help_request_id", "task"}:
        raise MultirouteError("invalid help request")
    task = request["task"]
    if not isinstance(task, dict):
        raise MultirouteError("invalid help request task")
    matching = [candidate for candidate in store.candidates()
                if candidate["route_id"] == sender_route_id
                and candidate.get("statement") == task.get("proposition")
                and candidate.get("assumptions", []) == task.get("assumptions")
                and candidate.get("unresolved_gaps") == task.get("open_gaps")]
    expected = None
    for candidate in matching:
        candidate_request = build_help_request(candidate, route=store.route(sender_route_id),
                                               forbidden=store.read_group()["forbidden"])
        if candidate_request == request:
            expected = candidate_request
            break
    if expected is None:
        raise MultirouteError("help request does not match a saved candidate and allowed route materials")
    payload = {"help_request_id": request["help_request_id"], "route_id": recipient_route_id,
               "sender_route_id": sender_route_id, "task": copy.deepcopy(request["task"]), "status": "sent"}
    store.append_event("help_request", payload)
    return payload


def mark_help_received(store, help_request_id, route_id, group_request_id):
    payload = {"help_request_id": help_request_id, "route_id": route_id,
               "group_request_id": group_request_id, "status": "received"}
    store.append_event("help_received", payload)
    return payload


def find_approved_evidence(library, statement, proof, assumptions=None, dependencies=None, *, route_id):
    expected = {"statement": statement, "proof": proof, "assumptions": assumptions or [],
                "dependencies": dependencies or []}
    for item in library.snapshot_for_route(route_id)["approved"]:
        if all(item.get(key) == value for key, value in expected.items()):
            return item
    return None


def _contains_calculation_placeholder(text):
    return bool(re.search(r"\b(?:TODO|TBD)\b|待补|待完善|待求|待证|[?？]|\.\.\.|…", text, re.IGNORECASE)
                or re.search(r"\bOPEN\b", text))


def _induction_term_pattern(base, variable, *, successor):
    increment = r"\s*\+\s*1" if successor else ""
    variable = re.escape(variable)
    core = (re.escape(base) + r"\s*(?:\{\s*" + variable + increment + r"\s*\}"
            + r"|\(\s*" + variable + increment + r"\s*\)|" + variable + increment + r")")
    return (r"(?:\(\s*" + core + r"\s*\)|\{\s*" + core + r"\s*\}|" + core
            + r")(?![A-Za-z0-9_])")


class _MathNode:
    def __init__(self, kind, *, text="", children=(), name="", argument_texts=()):
        self.kind = kind
        self.text = text
        self.children = tuple(children)
        self.name = name
        self.argument_texts = tuple(argument_texts)

    @staticmethod
    def _number(value):
        value = Fraction(value)
        return ("number", value.numerator, value.denominator)

    @staticmethod
    def _fraction_parts(node):
        kind = node[0]
        if kind == "number":
            return Fraction(node[1], node[2]), (), ()
        if kind == "neg":
            coefficient, numerator, denominator = _MathNode._fraction_parts(node[1])
            return -coefficient, numerator, denominator
        if kind == "mul":
            coefficient = Fraction(1)
            numerator = []
            denominator = []
            for child in node[1]:
                child_coefficient, child_numerator, child_denominator = _MathNode._fraction_parts(child)
                coefficient *= child_coefficient
                numerator.extend(child_numerator)
                denominator.extend(child_denominator)
            return coefficient, tuple(numerator), tuple(denominator)
        if kind == "div":
            left_coefficient, left_numerator, left_denominator = _MathNode._fraction_parts(node[1])
            right_coefficient, right_numerator, right_denominator = _MathNode._fraction_parts(node[2])
            if right_coefficient == 0:
                return Fraction(1), (node,), ()
            return (left_coefficient / right_coefficient,
                    left_numerator + right_denominator,
                    left_denominator + right_numerator)
        if kind == "pow" and node[2][0] == "number" and node[2][2] == 1:
            exponent = node[2][1]
            coefficient, numerator, denominator = _MathNode._fraction_parts(node[1])
            if exponent >= 0:
                return coefficient ** exponent, numerator * exponent, denominator * exponent
            return coefficient ** exponent, denominator * (-exponent), numerator * (-exponent)
        return Fraction(1), (node,), ()

    @classmethod
    def _from_fraction(cls, coefficient, numerator_factors, denominator_factors):
        coefficient = Fraction(coefficient)
        if coefficient == 0:
            return cls._number(0)
        numerator = Counter(numerator_factors)
        denominator = Counter(denominator_factors)
        common = numerator & denominator
        numerator -= common
        denominator -= common
        numerator_factors = tuple(sorted(numerator.elements(), key=repr))
        denominator_factors = tuple(sorted(denominator.elements(), key=repr))
        if not numerator_factors and not denominator_factors:
            return cls._number(coefficient)

        def build(factors, integer):
            items = []
            if integer != 1 or not factors:
                items.append(cls._number(integer))
            items.extend(factors)
            if not items:
                return cls._number(1)
            if len(items) == 1:
                return items[0]
            return ("mul", tuple(sorted(items, key=repr)))

        numerator_node = build(numerator_factors, coefficient.numerator)
        denominator_node = build(denominator_factors, coefficient.denominator)
        if denominator_node == cls._number(1):
            return numerator_node
        return ("div", numerator_node, denominator_node)

    @staticmethod
    def _iter_additive_terms(node, sign=1):
        if node.kind == "group":
            yield from _MathNode._iter_additive_terms(node.children[0], sign)
        elif node.kind == "neg":
            yield from _MathNode._iter_additive_terms(node.children[0], -sign)
        elif node.kind == "add":
            for child in node.children:
                yield from _MathNode._iter_additive_terms(child, sign)
        else:
            yield node, sign

    @classmethod
    def _canonical_add(cls, children):
        balances = {}
        constant = Fraction(0)
        for node, sign in cls._iter_additive_terms(cls("add", children=children)):
            canonical = node.canonical()
            coefficient, numerator, denominator = cls._fraction_parts(canonical)
            if denominator:
                key = ("opaque", canonical)
                balances[key] = balances.get(key, Fraction(0)) + sign
            elif numerator:
                key = ("factors", tuple(sorted(numerator, key=repr)))
                balances[key] = balances.get(key, Fraction(0)) + sign * coefficient
            else:
                constant += sign * coefficient
        terms = []
        if constant:
            terms.append(cls._number(constant))
        for key, coefficient in balances.items():
            if coefficient:
                terms.append(cls._from_fraction(coefficient, key[1], ()))
        if not terms:
            return cls._number(0)
        if len(terms) == 1:
            return terms[0]
        return ("add", tuple(sorted(terms, key=repr)))

    def canonical(self):
        if self.kind == "number":
            return self._number(Decimal(self.text))
        if self.kind == "atom":
            return ("atom", re.sub(r"\s+", "", self.text))
        if self.kind == "function":
            return ("function", self.name, tuple(child.canonical() for child in self.children))
        if self.kind == "group":
            return self.children[0].canonical()
        if self.kind == "neg":
            canonical = self.children[0].canonical()
            if canonical[0] == "number":
                return self._number(-Fraction(canonical[1], canonical[2]))
            return ("neg", canonical)
        if self.kind == "mul":
            coefficient = Fraction(1)
            numerator = []
            denominator = []
            for child in self.children:
                child_coefficient, child_numerator, child_denominator = self._fraction_parts(child.canonical())
                coefficient *= child_coefficient
                numerator.extend(child_numerator)
                denominator.extend(child_denominator)
            return self._from_fraction(coefficient, numerator, denominator)
        if self.kind == "div":
            left = self.children[0].canonical()
            right = self.children[1].canonical()
            left_coefficient, left_numerator, left_denominator = self._fraction_parts(left)
            right_coefficient, right_numerator, right_denominator = self._fraction_parts(right)
            if right_coefficient == 0:
                return ("div", left, right)
            return self._from_fraction(left_coefficient / right_coefficient,
                                       left_numerator + right_denominator,
                                       left_denominator + right_numerator)
        if self.kind == "pow":
            base = self.children[0].canonical()
            exponent = self.children[1].canonical()
            if exponent[0] == "number" and exponent[2] == 1:
                power = exponent[1]
                if power == 0:
                    return self._number(1)
                if power == 1:
                    return base
                coefficient, numerator, denominator = self._fraction_parts(base)
                if power >= 0:
                    return self._from_fraction(coefficient ** power, numerator * power, denominator * power)
                return self._from_fraction(coefficient ** power,
                                           denominator * (-power), numerator * (-power))
            return ("pow", base, exponent)
        if self.kind == "add":
            return self._canonical_add(self.children)
        return (self.kind, self.text)

    def _additive_balance(self):
        balances = {}
        representatives = {}
        for node, sign in self._iter_additive_terms(self):
            if node.is_zero():
                continue
            key = node.canonical()
            balances[key] = balances.get(key, 0) + sign
            representatives.setdefault(key, node)
        return balances, representatives

    def is_zero(self):
        if self.kind == "div" and any(child.is_zero() for child in self.children):
            return True
        canonical = self.canonical()
        return canonical[0] == "number" and canonical[1] == 0

    def contains_in_nonzero_term(self, pattern):
        canonical = self.canonical()
        if canonical[0] == "number":
            return False
        if self.kind == "atom":
            return pattern.search(self.text) is not None
        if self.kind == "function":
            if pattern.search(self.name):
                return True
            if any(child.contains_in_nonzero_term(pattern) for child in self.children):
                return True
            if len(self.children) == 1 and not self.children[0].is_zero():
                match = pattern.search(f"{self.name}({self.argument_texts[0]})")
                return match is not None and match.start() == 0
            return False
        if self.kind == "add":
            balances, representatives = self._additive_balance()
            return any(balance != 0 and representatives[key].contains_in_nonzero_term(pattern)
                       for key, balance in balances.items())
        return any(child.contains_in_nonzero_term(pattern) for child in self.children)


_MATH_TOKEN = re.compile(
    r"(?P<number>(?:\d+(?:\.\d*)?|\.\d+))"
    r"|(?P<ident>\\[A-Za-z]+|[A-Za-z][A-Za-z0-9]*)"
    r"|(?P<symbol>[+\-*/^_(){}\[\],])"
)
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}


def _normalize_math_expression(text):
    text = text.replace("−", "-").replace("×", "*").replace("÷", "/").replace("·", "*")
    text = re.sub(r"\\(?:left|right|middle|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|bigg|Bigg)\b", "", text)
    text = re.sub(r"\\(?:cdot|times)\b", "*", text)
    text = text.replace(r"\{", "{").replace(r"\}", "}")
    return re.sub(r"\\[,;:! ]", " ", text)


def _tokenize_math_expression(text):
    tokens = []
    end = 0
    for match in _MATH_TOKEN.finditer(text):
        if text[end:match.start()].strip():
            return None
        kind = match.lastgroup
        tokens.append((kind, match.group(0), match.start(), match.end()))
        end = match.end()
    if text[end:].strip():
        return None
    return tokens


class _MathExpressionParser:
    def __init__(self, text):
        self.text = _normalize_math_expression(text)
        self.tokens = _tokenize_math_expression(self.text)
        self.position = 0

    def parse(self):
        if self.tokens is None:
            return None
        try:
            node = self._parse_add()
        except ValueError:
            return None
        if node is None or self.position != len(self.tokens):
            return None
        return node

    def _peek(self):
        if self.tokens is None:
            return None
        return self.tokens[self.position][1] if self.position < len(self.tokens) else None

    def _take(self):
        if self.tokens is None:
            raise ValueError("arithmetic token stream is unavailable")
        token = self.tokens[self.position]
        self.position += 1
        return token

    def _parse_add(self):
        terms = [self._parse_term()]
        if terms[0] is None:
            return None
        while self._peek() in {"+", "-"}:
            operator = self._take()[1]
            term = self._parse_term()
            if term is None:
                return None
            terms.append(_MathNode("neg", children=(term,)) if operator == "-" else term)
        return terms[0] if len(terms) == 1 else _MathNode("add", children=terms)

    def _parse_term(self):
        factors = [self._parse_factor()]
        if factors[0] is None:
            return None
        while True:
            token = self._peek()
            if token == "*":
                self._take()
                factor = self._parse_factor()
                if factor is None:
                    return None
                factors.append(factor)
            elif token == "/":
                self._take()
                denominator = self._parse_factor()
                if denominator is None:
                    return None
                factors[-1] = _MathNode("div", children=(factors[-1], denominator))
            elif token in {"(", "[", "{"} or (token is not None and re.fullmatch(r"\d|\.|[A-Za-z]|\\", token[0])):
                factor = self._parse_factor()
                if factor is None:
                    return None
                factors.append(factor)
            else:
                break
        return factors[0] if len(factors) == 1 else _MathNode("mul", children=factors)

    def _parse_factor(self):
        token = self._peek()
        if token in {"+", "-"}:
            sign = self._take()[1]
            child = self._parse_factor()
            if child is None:
                return None
            return _MathNode("neg", children=(child,)) if sign == "-" else child
        node = self._parse_atom()
        if node is None:
            return None
        while self._peek() == "^":
            self._take()
            exponent = self._parse_factor()
            if exponent is None:
                return None
            node = _MathNode("pow", children=(node, exponent))
        return node

    def _parse_atom(self):
        token = self._peek()
        if token is None:
            return None
        if token in _OPEN_TO_CLOSE:
            _, inner, _ = self._consume_balanced()
            if not inner.strip():
                return None
            parsed = _MathExpressionParser(inner).parse()
            if parsed is None:
                return None
            return _MathNode("group", children=(parsed,))
        kind, value, start, end = self._take()
        if kind == "number":
            return _MathNode("number", text=value)
        if kind == "ident":
            name = value
            while self._peek() == "_":
                self._take()
                following = self._peek()
                if following in {"(", "[", "{"}:
                    opening, subscript, closing = self._consume_balanced()
                    name += "_" + opening + subscript + closing
                elif following is not None and re.fullmatch(r"[A-Za-z0-9]+", following):
                    name += "_" + self._take()[1]
                else:
                    return None
            if self._peek() in {"(", "["}:
                _, inner, _ = self._consume_balanced()
                argument_texts = _split_top_level_commas(inner)
                arguments = []
                for argument in argument_texts:
                    parsed = _MathExpressionParser(argument).parse()
                    if parsed is None:
                        return None
                    arguments.append(parsed)
                return _MathNode("function", name=name, children=arguments, argument_texts=argument_texts)
            return _MathNode("atom", text=name)
        return None

    def _consume_balanced(self):
        opening = self._take()
        stack = [_OPEN_TO_CLOSE[opening[1]]]
        content_start = opening[3]
        for index in range(self.position, len(self.tokens)):
            kind, value, start, end = self.tokens[index]
            if value in _OPEN_TO_CLOSE:
                stack.append(_OPEN_TO_CLOSE[value])
            elif value in {")", "]", "}"}:
                if value != stack[-1]:
                    raise ValueError("unbalanced arithmetic expression")
                stack.pop()
                if not stack:
                    self.position = index + 1
                    return opening[1], self.text[content_start:start], value
        raise ValueError("unbalanced arithmetic expression")


def _split_top_level_commas(text):
    parts = []
    depth = 0
    start = 0
    for index, character in enumerate(text):
        if character in "({[":
            depth += 1
        elif character in ")}]":
            depth = max(0, depth - 1)
        elif character == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def _contains_induction_term(text, base, variable, *, successor):
    pattern = re.compile(_induction_term_pattern(base, variable, successor=successor))
    node = _MathExpressionParser(text).parse()
    return node is not None and node.contains_in_nonzero_term(pattern)


def _split_induction_clauses(step):
    discourse_parts = re.split(
        r";|\band\b|\bassuming\b|\bassume\b|\bprovided\s+that\b|\bprovided\b|\bsince\b"
        r"|\bwhere\b|\bgiven\b|\bbecause\b|\bas\b|\bif\b|\bwhen\b|\bwith\b"
        r"|\bunder\s+the\s+assumption\s+that\b|\bfor\s+all\b|\bfor\s+every\b"
        r"|\bso\b|\bhence\b|\bthus\b|\bthen\b|\bthe\s+predecessor\s+is\b",
        step, flags=re.IGNORECASE)
    for part in discourse_parts:
        depth = 0
        start = 0
        for index, character in enumerate(part):
            if character in "({[":
                depth += 1
            elif character in ")}]":
                depth = max(0, depth - 1)
            elif character == "," and depth == 0:
                yield part[start:index]
                start = index + 1
        yield part[start:]


def _induction_step_has_predecessor(step):
    successor_pattern = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*[({]?\s*([A-Za-z])\s*\+\s*1\s*[)}]?")
    for clause in _split_induction_clauses(step):
        matches = list(successor_pattern.finditer(clause))
        if not matches:
            continue
        segments = clause.split("=")
        for match in matches:
            base, variable = match.group(1), match.group(2)
            for left, right in zip(segments, segments[1:]):
                if ((_contains_induction_term(left, base, variable, successor=True)
                     and _contains_induction_term(right, base, variable, successor=False))
                        or (_contains_induction_term(left, base, variable, successor=False)
                            and _contains_induction_term(right, base, variable, successor=True))):
                    return True
    return False


def cite_candidate_evidence(library, candidate, route_id, location, satisfied_conditions=None, *, usage=None):
    if not isinstance(candidate, dict):
        raise MultirouteError("candidate is required")
    candidate_id = candidate.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise MultirouteError("candidate citation attribution is required")
    stored_candidate = library.store.load_candidate(candidate_id)
    if canonical_hash(candidate) != canonical_hash(stored_candidate):
        raise MultirouteError("candidate citation content binding mismatch")
    candidate = stored_candidate
    query = candidate.get("used_evidence_query")
    if candidate.get("used_evidence_id") is not None:
        raise MultirouteError("candidate evidence query is required; direct evidence IDs are forbidden")
    if not isinstance(query, dict):
        raise MultirouteError("candidate does not identify cited evidence")
    _validate_evidence_query(query)
    if query["location"] != location:
        raise MultirouteError("candidate evidence query location mismatch")
    if candidate.get("route_id") != route_id:
        raise MultirouteError("candidate citation route attribution mismatch")
    if satisfied_conditions is None:
        satisfied_conditions = []
    if type(satisfied_conditions) is not list or any(not isinstance(value, str) for value in satisfied_conditions):
        raise MultirouteError("satisfied conditions must be a list of strings")
    snapshot = candidate.get("evidence_snapshot")
    if (not isinstance(snapshot, dict) or not isinstance(snapshot.get("approved"), list)
            or snapshot.get("problem_id") != library.store.read_group()["problem_id"]):
        raise MultirouteError("candidate evidence generation snapshot is required")
    expected = {key: query[key] for key in ("statement", "proof", "assumptions", "dependencies")}
    matches = [item for item in snapshot["approved"]
               if all(item.get(key) == value for key, value in expected.items())]
    if not matches:
        raise MultirouteError("no approved evidence matches the candidate query in its generation snapshot")
    if len(matches) != 1:
        raise MultirouteError("ambiguous approved evidence in the candidate generation snapshot")
    matched = matches[0]
    evidence_id = matched["evidence_id"]
    item = library._get(evidence_id)
    if item["status"] != "approved":
        raise MultirouteError("candidate evidence is not approved")
    for key in ("content_fingerprint", "statement_sha256", "proof_sha256"):
        if item.get(key) != matched.get(key):
            raise MultirouteError("candidate evidence generation snapshot version mismatch")
    proof = candidate.get("proof")
    if not isinstance(proof, str) or not proof.strip():
        raise MultirouteError("candidate proof is required for citation")
    derivation = query.get("derivation")
    if derivation is not None:
        if extract_evidence_query(candidate) != query or "induction_step" in candidate:
            raise MultirouteError("non-induction derivation must be bound to the candidate blueprint")
        calculation = derivation["calculation"]
        expected_paragraph = f"{location}\n{calculation}"
        if expected_paragraph not in (part.strip() for part in proof.replace("\r\n", "\n").split("\n\n")):
            raise MultirouteError("candidate derivation is not present at its recorded proof location")
        premises = derivation["premises"]
        if any(premise not in calculation for premise in premises) or derivation["substitution"] not in calculation:
            raise MultirouteError("candidate derivation lacks a recorded premise or substitution")
        if any(use["substitution"] != derivation["substitution"] or not set(use["basis"]).issubset(premises)
               for use in query.get("condition_uses", [])):
            raise MultirouteError("condition uses must match the recorded derivation")
    else:
        calculation = candidate.get("algebra_step") or candidate.get("induction_step")
    if not isinstance(calculation, str) or not calculation.strip():
        raise MultirouteError("candidate citation calculation is required")
    if _contains_calculation_placeholder(calculation):
        raise MultirouteError("candidate citation calculation contains a placeholder")
    if "induction_step" in candidate:
        archive = candidate.get("induction_calculation")
        base_case = archive.get("base_case", "") if isinstance(archive, dict) else ""
        if (not isinstance(base_case, str) or _contains_calculation_placeholder(base_case)
                or not _induction_step_has_predecessor(calculation)):
            raise MultirouteError("candidate induction calculation is incomplete")
    normalize = lambda value: re.sub(r"\s+", " ", value).strip()
    if normalize(calculation) not in normalize(proof):
        raise MultirouteError("candidate citation calculation is not present in the candidate proof")
    if item["required_conditions"] and location == "induction-step":
        archived = candidate.get("induction_calculation")
        if (not isinstance(archived, dict) or set(archived) != {"base_case", "step", "location"}
                or archived.get("location") != location or archived.get("step") != calculation):
            raise MultirouteError("candidate induction calculation archive is required for citation")
        for key in ("base_case", "step"):
            value = archived.get(key)
            if (not isinstance(value, str) or not value.strip() or "=" not in value
                    or re.search(r"\b(?:TODO|TBD|OPEN)\b", value, re.IGNORECASE)):
                raise MultirouteError("candidate induction calculation is incomplete")
            if normalize(value) not in normalize(proof):
                raise MultirouteError("candidate induction calculation is not present in the candidate proof")
        if not re.search(r"(?:n|k|m|i|j)\s*\+\s*1", calculation):
            raise MultirouteError("candidate induction calculation lacks the successor step")
    bound_usage = None
    if item["required_conditions"] or query.get("condition_uses"):
        condition_uses = query.get("condition_uses", [])
        if item["required_conditions"] and not condition_uses:
            if derivation is not None:
                raise MultirouteError("non-induction derivation requires a recorded basis for every condition")
            bound_usage = None
        else:
            bound_usage = {"evidence_id": evidence_id, "content_fingerprint": item["content_fingerprint"],
                           "proof_sha256": item["proof_sha256"], "statement_sha256": item["statement_sha256"],
                           "location": location, "condition_uses": copy.deepcopy(condition_uses)}
            for use in bound_usage["condition_uses"]:
                if use["substitution"] not in calculation:
                    raise MultirouteError("candidate calculation does not contain the recorded substitution")
    if usage is not None and usage != bound_usage:
        raise MultirouteError("condition uses must be bound to the candidate evidence query")
    reference = library.reference(evidence_id, route_id, location, satisfied_conditions, usage=bound_usage)
    library.store.append_event("candidate_reference", {"candidate_id": candidate_id,
                                                       "reference_id": reference["reference_id"],
                                                       "evidence_id": evidence_id, "route_id": route_id,
                                                       "location": location, "calculation": calculation,
                                                       "derivation": derivation,
                                                       "citation_status": reference["citation_status"],
                                                       "snapshot_evidence_id": matched["evidence_id"]})
    return {**reference, "calculation": calculation, "evidence": item}


def preview_history_v1_04(history_root):
    """Read-only, redacted field mapping for the legacy V1_04 record."""
    root = Path(history_root)
    sources = {}
    payloads = {}
    for name in ("V1_04.json", "V1_04.md"):
        path = root / "lemma_library" / name
        if not path.is_file():
            sources[name] = {"path": f"[PRIVATE_HISTORY_ROOT]/lemma_library/{name}", "present": False}
            continue
        raw = path.read_bytes()
        sources[name] = {"path": f"[PRIVATE_HISTORY_ROOT]/lemma_library/{name}", "present": True,
                         "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        if name.endswith(".json"):
            try:
                payloads[name] = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {"schema": 1, "status": "blocked", "source": sources["V1_04.json"], "files": sources,
                        "recoverable_fields": [], "missing_evidence": ["readable_history_json"],
                        "reasons": {"readable_history_json": "legacy JSON is not readable"},
                        "notes": ["Read-only preview; no import or approval performed."]}
    if "V1_04.json" not in payloads:
        return {"schema": 1, "status": "blocked", "source": sources["V1_04.json"], "files": sources,
                "recoverable_fields": [], "missing_evidence": ["private_history_original"],
                "reasons": {"private_history_original": "required legacy JSON original is unavailable"},
                "notes": ["Read-only preview; no import or approval performed."]}
    data = payloads["V1_04.json"]
    if not isinstance(data, dict):
        return {"schema": 1, "status": "blocked", "source": sources["V1_04.json"], "files": sources,
                "recoverable_fields": [], "missing_evidence": ["history_json_object"],
                "reasons": {"history_json_object": "legacy JSON root is not an object"},
                "notes": ["Read-only preview; no import or approval performed."]}
    audit_value = data.get("audit_result")
    audit = audit_value if isinstance(audit_value, dict) else {}
    final_value = audit.get("final_review")
    final = final_value if isinstance(final_value, dict) else {}
    reports = audit.get("verification_reports")
    dependencies = data.get("dependencies")
    recoverable = []
    for field in ("problem_id", "source_problem_id", "original_statement", "proof", "proof_sha256",
                  "actual_assumptions", "dependencies", "conditional_assumptions", "proof_status",
                  "publication_scope", "failure_reason", "obstacles"):
        if field in data:
            recoverable.append(field)
    if "run_id" in audit:
        recoverable.extend(["audit_result.run_id", "source_run_id"])
    if isinstance(reports, list):
        recoverable.append("audit_result.verification_reports")
    if "final_review" in audit:
        recoverable.append("audit_result.final_review")
    missing = []
    reasons = {}
    if not sources["V1_04.md"]["present"]:
        missing.append("legacy_markdown_original")
        reasons["legacy_markdown_original"] = "legacy Markdown original is unavailable for cross-checking"
    if not isinstance(data.get("statement"), str) or not data["statement"].strip():
        missing.append("normalized_statement")
        reasons["normalized_statement"] = "legacy record has original_statement but no normalized statement field"
    if not isinstance(final.get("reviewer"), str) or not final.get("reviewer_version"):
        missing.append("reviewer_identity_and_version")
        reasons["reviewer_identity_and_version"] = "final review is not bound to an explicit reviewer and version"
    if not isinstance(reports, list) or not reports or any(
            isinstance(value, str) and (Path(value).is_absolute() or re.match(r"^[A-Za-z]:[\\/]", value))
            for value in reports):
        missing.append("portable_verification_reports")
        reasons["portable_verification_reports"] = "verification report originals are missing or bound to private absolute paths"
    if not isinstance(data.get("attestation"), str) or not data["attestation"]:
        missing.append("signed_attestation")
        reasons["signed_attestation"] = "no signed attestation binds the exact statement, proof, assumptions and version"
    if isinstance(dependencies, list) and dependencies and any(
            not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_.:-]+", value) is None for value in dependencies):
        missing.append("dependency_evidence_ids")
        reasons["dependency_evidence_ids"] = "legacy dependencies are prose rather than versioned evidence IDs"
    return {"schema": 1, "status": "blocked" if missing else "ready_for_independent_review",
            "source": sources["V1_04.json"], "files": sources, "recoverable_fields": recoverable, "missing_evidence": missing,
            "reasons": reasons, "notes": ["Read-only preview; no import, approval, or historical rewrite performed."]}


class ScriptedTransport:
    """Lowest-level fake transport returning raw Step5 response envelopes."""

    def __init__(self, route_id, responses, *, before_response=None):
        self.route_id = route_id
        self.responses = list(responses)
        self.before_response = before_response
        self.calls = []
        self.events = []
        self._lock = threading.Lock()
        self._active = 0
        self.peak_inflight = 0

    def request(self, messages, max_tokens):
        with self._lock:
            index = len(self.calls)
            if index >= len(self.responses):
                raise RuntimeError("scripted transport exhausted")
            scripted = self.responses[index]
            self._active += 1
            self.peak_inflight = max(self.peak_inflight, self._active)
            call = {"index": index, "route_id": self.route_id,
                    "call_id": f"physical-{self.route_id}-{index + 1}",
                    "messages": copy.deepcopy(messages), "max_tokens": max_tokens,
                    "started_monotonic": time.monotonic(), "thread_id": threading.get_ident()}
            self.calls.append(call)
            self.events.append({"event": "enter", "call_id": call["call_id"], "route_id": self.route_id,
                                "index": index, "active": self._active})
        try:
            if self.before_response is not None:
                self.before_response(call)
            if isinstance(scripted, dict) and "raw_response" in scripted:
                response = copy.deepcopy(scripted["raw_response"])
            else:
                payload = scripted(copy.deepcopy(messages)) if callable(scripted) else scripted
                response = {"ok": True, "http_status": 200, "model": "step-5", "finish_reason": "stop",
                            "request_id": call["call_id"], "elapsed_ms": 1,
                            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)}
            call["response"] = response
            return response
        finally:
            with self._lock:
                self._active -= 1
                call["finished_monotonic"] = time.monotonic()
                self.events.append({"event": "exit", "call_id": call["call_id"], "route_id": self.route_id,
                                    "index": index, "active": self._active})


def make_integration_adapters(store, transports, run_root):
    adapters = {}
    for route_id, transport in transports.items():
        def factory(prompt, transport=transport):
            run_dir = Path(run_root) / prompt["run_id"]
            (run_dir / "step5").mkdir(parents=True, exist_ok=True)
            ledger_path = run_dir / "ledger.json"
            if ledger_path.exists():
                ledger = Ledger.load(ledger_path)
            else:
                ledger = Ledger(ledger_path, problem_id=store.read_group()["problem_id"], mode="explore",
                                run_id=prompt["run_id"], step5_max=100, gpt_max=0)
            return Step5Runner(transport, ledger, run_dir)

        def executor(runner, prompt, snapshot):
            text = build_integration_prompt(store, prompt, snapshot)
            reason = f"multiroute_{prompt['route_id']}_cycle_{prompt['cycle']}_{prompt.get('stage', 'generate')}"
            if prompt.get("stage", "generate") == "review":
                return runner.ask(reason, text, validator=validate_integration_payload,
                                  max_attempts=1, call_id=prompt["group_request_id"])
            draft = execute_explore_draft(
                runner,
                runner.run_dir,
                reason,
                text,
                statement=store.read_group()["statement"]["sections"]["Statement"],
                plan={"allow_conditional": True, "step5_max_tokens": 8192,
                      "require_contract_fields": True, "allow_partial": True},
                use_chunked_protocol=False,
                max_attempts=1,
                persist_draft=True,
                call_id=prompt["group_request_id"],
            )
            return {"response_kind": "candidate", **draft}

        adapters[route_id] = SingleRouteExploreAdapter(
            factory,
            prompt_builder=lambda prompt, snapshot: build_integration_prompt(store, prompt, snapshot),
            response_validator=validate_integration_payload,
            response_mapper=map_integration_payload,
            response_mapper_with_snapshot=True,
            request_executor=executor,
        )
    return adapters

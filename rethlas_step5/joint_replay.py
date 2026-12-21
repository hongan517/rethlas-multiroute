"""Read-only reconstruction helpers for the archived joint-rerun incident."""
from __future__ import annotations

import json
from pathlib import Path

from .multiroute import canonical_hash


REPLAY_SCHEMA = "rethlas.joint.replay.v1"
ATTEMPT_FIELDS = {
    "attempt_id", "task_id", "problem", "route", "stage", "outcome", "reserved",
    "leased", "sent", "finished", "source", "parent", "kind", "progress",
    "inference_sha256", "prompt_sha256",
}
EVENT_FIELDS = {
    "action", "at", "attempt_id", "reason", "previous_config_sha256",
    "config_sha256", "head", "preserved_attempts", "preserved_step5_charged",
    "reset_consecutive_empty",
}


def load_replay(path):
    """Load the minimal sanitized replay without inventing missing receipts."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != REPLAY_SCHEMA:
        raise ValueError("unsupported joint replay schema")
    facts = data.get("facts")
    if not isinstance(facts, dict) or not isinstance(facts.get("attempts"), list):
        raise ValueError("joint replay facts are incomplete")
    attempts = facts["attempts"]
    ids = [row.get("attempt_id") for row in attempts]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("joint replay attempt identifiers are invalid")
    for row in attempts:
        if set(row) - ATTEMPT_FIELDS:
            raise ValueError("joint replay contains non-minimal attempt fields")
        if row.get("route") not in {"gpt", "step5"}:
            raise ValueError("joint replay route is invalid")
    events = facts.get("events")
    if not isinstance(events, list) or any(set(event) - EVENT_FIELDS for event in events):
        raise ValueError("joint replay events are invalid")
    if [event["at"] for event in events] != sorted(event["at"] for event in events):
        raise ValueError("joint replay events are not in time order")
    if not isinstance(data.get("unknown_fields"), list):
        raise ValueError("joint replay must declare unknown fields")
    return data


def summarize_replay(replay):
    """Compute incident totals independently from scheduler presentation code."""
    attempts = replay["facts"]["attempts"]
    by_id = {row["attempt_id"]: row for row in attempts}
    step5 = [row for row in attempts if row["route"] == "step5"]
    outcomes = {}
    for row in step5:
        outcome = "unknown" if row["stage"] == "unknown" else row.get("outcome", "unknown")
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    limits = replay["facts"]["usage"]["limits"]["step5_by_problem"]
    remaining = {
        problem: limit - sum(row["route"] == "step5" and row["problem"] == problem for row in attempts)
        for problem, limit in limits.items()
    }
    math_rounds = {
        problem: sum(row["route"] == "step5" and row["problem"] == problem
                     and row["stage"] == "done" and row.get("outcome") == "candidate"
                     for row in attempts)
        for problem in limits
    }
    cross_route = 0
    for row in attempts:
        source = by_id.get(row.get("source"))
        if source is not None and source["route"] != row["route"]:
            cross_route += 1
    events = replay["facts"]["events"]
    return {
        "attempts": len(attempts),
        "gpt_tasks": sum(row["route"] == "gpt" for row in attempts),
        "step5_send_leases": sum(row["route"] == "step5" and "sent" in row for row in attempts),
        "step5_outcomes": outcomes,
        "cross_route_sources": cross_route,
        "math_rounds": math_rounds,
        "remaining_step5": remaining,
        "event_order_sha256": canonical_hash(events),
        "release_versions": [
            {"at": event["at"], "head": event["head"], "config_sha256": event["config_sha256"]}
            for event in events if event["action"] == "release_adopted"
        ],
    }

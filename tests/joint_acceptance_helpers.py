"""Offline fixtures and independent ledgers for joint-scheduler acceptance.

The helpers in this module never contact a model, network service, or worker.  They
only create isolated inputs and replace the external transport boundary.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from rethlas_step5.joint_rerun import Batch, PROBLEMS, SECTIONS, instant, read
from rethlas_step5.ledger import atomic_write_json
from rethlas_step5.multiroute import canonical_hash


class FakeClock:
    def __init__(self, now: datetime | None = None):
        self.now = now or datetime(2026, 12, 19, 22, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now += timedelta(seconds=seconds)
        return self.now


def _merge(base: dict, updates: dict) -> dict:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def make_batch(
    tmp_path: Path,
    *,
    clock: FakeClock | None = None,
    batch_id: str = "joint-acceptance",
    config_updates: dict | None = None,
    approved_snapshot: Callable[[str, str], list[dict]] | None = None,
    mode: str = "dry",
) -> Batch:
    clock = clock or FakeClock()
    config_dir = tmp_path / "inputs"
    config_dir.mkdir(parents=True, exist_ok=True)
    problem = config_dir / "problem.md"
    body = "\n".join(f"## {section}\nPublic dummy input." for section in SECTIONS)
    problem.write_text(body, encoding="utf-8")
    config = {
        "hard_dispatch_stop": "2026-12-20T08:00:00+08:00",
        "gpt_no_new_tasks": "2026-12-20T07:30:00+08:00",
        "local": {
            "rerun_ready": False,
            "codex_cutoff_attested": False,
            "step5_wrapper_attested": False,
        },
        "gpt": {
            "max_tasks": 10,
            "first_pass_per_problem": 1,
            "max_followups_per_problem": 2,
        },
        "step5": {
            "max_physical_requests": 92,
            "max_technical_retries_per_task": 2,
            "max_tokens": 32768,
        },
        "tasks": [
            {
                "id": key,
                "step5_max": value,
                "gpt_first_goal": "Public dummy goal.",
                "problem": "problem.md",
                "references": [],
                "problem_sha256": hashlib.sha256(problem.read_bytes()).hexdigest(),
            }
            for key, value in PROBLEMS.items()
        ],
    }
    if config_updates:
        _merge(config, config_updates)
    config_path = config_dir / "plan.json"
    atomic_write_json(config_path, config)
    return Batch(
        config_path,
        tmp_path / "runs",
        batch_id,
        mode,
        clock,
        approved_snapshot=approved_snapshot,
    )


def legacy_quota(batch: Batch, remaining: int = 80, *, observed: datetime | None = None) -> dict:
    now = observed or batch.clock()
    return {
        "observed": now.isoformat(),
        "primary_reset": (now + timedelta(hours=1)).isoformat(),
        "weekly_reset": batch.config["hard_dispatch_stop"],
        "remaining": remaining,
        "weekly_remaining": 60,
    }


def monitor_quota(
    batch: Batch,
    *,
    remaining: int = 80,
    query_id: str = "query-0001",
    observed: datetime | None = None,
    **changes: Any,
) -> dict:
    now = observed or batch.clock()
    sample = {
        "source": "hermes_monitor",
        "batch_id": batch.id,
        "query_id": query_id,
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
        "remaining": remaining,
        "primary_reset": (now + timedelta(hours=1)).isoformat(),
        "weekly_remaining": 60,
        "weekly_reset": batch.config["hard_dispatch_stop"],
    }
    sample.update(changes)
    return sample


def candidate(
    route: str,
    inference: str,
    *,
    gaps: list[str] | None = None,
    kind: str = "local_lemma",
    statement: str = "Synthetic estimate",
    dependencies: list[str] | None = None,
    **extra: Any,
) -> dict:
    gaps = ["synthetic gap"] if gaps is None else gaps
    assumptions = [] if kind == "complete_candidate" else ["synthetic hypothesis"]
    if kind == "complete_candidate":
        gaps = []
    return {
        "branch": route,
        "current_conclusion": "partial",
        "statement": statement,
        "assumptions": assumptions,
        "proof_or_counterexample": "Public synthetic derivation.",
        "new_inference": inference,
        "dependencies": dependencies or [],
        "unresolved_gaps": gaps,
        "next_step": "derive the next bound" if gaps else "none",
        "kind": kind,
        **extra,
    }


def candidate_response(value: dict, **metadata: Any) -> dict:
    return {
        "ok": True,
        "http_status": 200,
        "model": "step-5",
        "finish_reason": "stop",
        "content": json.dumps(value),
        **metadata,
    }


def empty_response(**metadata: Any) -> dict:
    return {
        "ok": False,
        "http_status": 200,
        "model": "step-5",
        "finish_reason": "stop",
        "error": "no assistant content",
        "transport": "sse",
        "usage": {"completion_tokens": 0},
        "reasoning_chars": 0,
        "content_chars": 0,
        **metadata,
    }


@dataclass
class ReceiverCall:
    route: str
    attempt_id: str
    task_id: str
    problem: str
    permit_id: str
    at: str
    deadline: str


class IndependentReceiver:
    """Counts physical transport calls without consulting scheduler usage fields."""

    def __init__(self, clock: FakeClock, gpt_stop: datetime):
        self.clock = clock
        self.gpt_stop = gpt_stop
        self.calls: list[ReceiverCall] = []
        self.permits: set[str] = set()
        self.attempts: Counter[str] = Counter()

    def record(self, route: str, row: dict, deadline: datetime, prompt: str) -> None:
        now = self.clock()
        assert now < deadline, f"{route} transport started at/after deadline: {now} >= {deadline}"
        if route == "gpt":
            assert now < self.gpt_stop, f"GPT transport started after stop line: {now} >= {self.gpt_stop}"
        attempt_id = row["attempt_id"]
        assert self.attempts[attempt_id] == 0, f"duplicate physical send for {attempt_id}"
        permit_id = row.get("permit_id")
        assert isinstance(permit_id, str) and permit_id, f"missing permit for {attempt_id}"
        assert permit_id not in self.permits, f"permit reused: {permit_id}"
        self.permits.add(permit_id)
        self.attempts[attempt_id] += 1
        self.calls.append(
            ReceiverCall(
                route=route,
                attempt_id=attempt_id,
                task_id=row.get("task_id", attempt_id),
                problem=row["problem"],
                permit_id=permit_id,
                at=now.isoformat(),
                deadline=deadline.isoformat(),
            )
        )

    def for_attempt(self, attempt_id: str) -> list[ReceiverCall]:
        return [call for call in self.calls if call.attempt_id == attempt_id]


class ScriptedStep5:
    def __init__(self, factory: "ScriptedTransports", row: dict, deadline: datetime):
        self.factory = factory
        self.row = row
        self.deadline = deadline

    def request(self, messages: list[dict], max_tokens: int) -> dict:
        return self.factory.step5_response(self.row, self.deadline, messages[-1]["content"], max_tokens)


class ScriptedTransports:
    """Deterministic transport boundary; all scheduler state remains production code."""

    def __init__(
        self,
        batch: Batch,
        clock: FakeClock,
        *,
        outcomes: dict[str, str | Callable[..., dict]] | None = None,
        default_outcome: str | Callable[..., dict] = "candidate",
        receiver: IndependentReceiver | None = None,
        quota_provider: Callable[[], dict | None] | None = None,
    ):
        self.batch = batch
        self.clock = clock
        self.outcomes = outcomes or {}
        self.default_outcome = default_outcome
        self.receiver = receiver or IndependentReceiver(clock, instant(batch.config["gpt_no_new_tasks"]))
        self.quota_provider = quota_provider or (lambda: legacy_quota(batch, remaining=80))

    def _outcome(self, row: dict) -> str | Callable[..., dict]:
        return self.outcomes.get(row["attempt_id"], self.default_outcome)

    def _candidate(self, row: dict, route: str, prompt: str | None = None) -> dict:
        gaps = ["synthetic gap"]
        if "own_previous_candidate" in (prompt or ""):
            gaps = ["synthetic follow-up gap"]
        return candidate(route, f"synthetic inference {row['attempt_id']}", gaps=gaps)

    def _response(self, route: str, row: dict, deadline: datetime, prompt: str | None, max_tokens: int) -> dict:
        self.receiver.record(route, row, deadline, prompt or "")
        outcome = self._outcome(row)
        if callable(outcome):
            return outcome(row=row, prompt=prompt, max_tokens=max_tokens, clock=self.clock)
        if outcome == "timeout":
            raise TimeoutError("synthetic transport timeout")
        if outcome == "empty":
            return empty_response()
        if outcome == "truncated":
            return candidate_response(
                candidate(route, "partial", gaps=["unfinished"]),
                finish_reason="length",
                usage={"completion_tokens": 8192, "completion_tokens_details": {"reasoning_tokens": 8186}},
                content_chars=17,
            )
        if outcome == "invalid_json":
            return candidate_response({}, content="{not-json")
        if outcome == "invalid_candidate":
            return candidate_response({"branch": route})
        if outcome == "closed":
            return candidate_response(self._candidate(row, route, prompt) | {"unresolved_gaps": [], "next_step": "none"})
        if outcome == "candidate":
            return candidate_response(
                self._candidate(row, route, prompt),
                transport="sse", done_received=True, stream_complete=True,
                terminal_state="confirmed",
            )
        raise AssertionError(f"unknown scripted outcome: {outcome}")

    def gpt(self, row: dict, deadline: datetime, prompt: str, run: Path) -> dict:
        response = self._response("gpt", row, deadline, prompt, 32768)
        if response.get("ok") is not True:
            return {"content": "", "metadata": {"model": "fake-gpt", "error": response.get("error")}}
        return {"content": response["content"], "metadata": {"model": "fake-gpt"}}

    def step5(self, row: dict, deadline: datetime) -> ScriptedStep5:
        return ScriptedStep5(self, row, deadline)

    def step5_response(self, row: dict, deadline: datetime, prompt: str, max_tokens: int) -> dict:
        return self._response("step5", row, deadline, prompt, max_tokens)

    def as_dict(self) -> dict:
        return {
            "gpt": self.gpt,
            "step5": self.step5,
            "observe_quota": self.quota_provider,
        }


def dispatch_one(batch: Batch, quota: dict | None, transports: ScriptedTransports) -> dict | None:
    row = batch.reserve(quota)
    if row is None:
        return None
    deadline = batch.begin(row, quota)
    if deadline is not None:
        batch.send(row, deadline, transports.as_dict())
        batch.reconcile()
    return next(item for item in batch.status()["attempts"] if item["attempt_id"] == row["attempt_id"])


def prompt_packet(batch: Batch, row: dict) -> dict:
    raw = read(batch.path / row["attempt_id"] / "request.json")["messages"][0]["content"]
    return json.loads(raw.split("\n", 1)[1])


def write_receipt(
    batch: Batch,
    row: dict,
    *,
    outcome: str = "candidate",
    value: dict | None = None,
    finished: datetime | None = None,
) -> Path:
    payload = {
        "attempt_id": row["attempt_id"],
        "prompt_sha256": row["prompt_sha256"],
        "dispatch_id": row.get("dispatch_id"),
        "batch_id": batch.id,
        "config_sha256": batch.config_hash,
        "task_id": row.get("task_id", row["attempt_id"]),
        "route": row["route"],
        "request_summary_sha256": row.get("request_summary_sha256"),
        "permit_id": row.get("permit_id"),
        "outcome": outcome,
        "finished": (finished or batch.clock()).isoformat(),
    }
    if outcome == "candidate":
        payload["candidate"] = value or candidate(row["route"], f"late {row['attempt_id']}")
    path = batch.path / row["attempt_id"] / "receipt.json"
    atomic_write_json(path, payload)
    return path


def seed_attempts(batch: Batch, rows: list[dict]) -> None:
    def apply(state: dict) -> None:
        state["attempts"].extend(copy.deepcopy(rows))

    batch.change(apply)


def seed_replay_prefix(batch: Batch, count: int = 8) -> list[dict]:
    """Seed synthetic replay metadata under the batch's configured problem IDs."""
    fixture = Path(__file__).with_name("fixtures") / "joint_20261219_replay.json"
    replay = read(fixture)
    rows = [copy.deepcopy(row) for row in replay["facts"]["attempts"] if row["route"] == "step5"][:count]
    problem_map = {f"P{index:02d}": problem for index, problem in enumerate(batch.cases, 1)}
    for row in rows:
        old_problem = row["problem"]
        new_problem = problem_map[old_problem]
        row["problem"] = new_problem
        row["attempt_id"] = row["attempt_id"].replace(old_problem + "-", new_problem + "-", 1)
        if row.get("parent"):
            row["parent"] = row["parent"].replace(old_problem + "-", new_problem + "-", 1)
        row["task_id"] = row["attempt_id"]
        row.setdefault("progress", False)
        if row["outcome"] == "candidate":
            value = candidate(
                "step5",
                "historical conditional candidate",
                gaps=["historical unresolved gap"],
                kind="conditional_reduction",
            )
            row["pending"] = {
                key: value[key] for key in ("statement", "assumptions", "unresolved_gaps", "dependencies")
            }
            row["pending"].update(
                candidate_id=row["attempt_id"],
                parent=None,
                source_run=row["attempt_id"],
                approved_dependencies=[],
                dependencies_are_untrusted=True,
            )
            row["inference_sha256"] = canonical_hash("historical conditional candidate")
            row["progress"] = True
            atomic_write_json(
                batch.path / row["attempt_id"] / "receipt.json",
                {
                    "attempt_id": row["attempt_id"],
                    "prompt_sha256": row["prompt_sha256"],
                    "outcome": "candidate",
                    "candidate": value,
                    "finished": row["finished"],
                },
            )
        else:
            atomic_write_json(
                batch.path / row["attempt_id"] / "receipt.json",
                {
                    "attempt_id": row["attempt_id"],
                    "prompt_sha256": row["prompt_sha256"],
                    "outcome": row["outcome"],
                    "finished": row["finished"],
                },
            )
    seed_attempts(batch, rows)
    return rows


def independent_step5_limit(rows: list[dict], reset_at: str | None = None) -> tuple[int, bool]:
    """Reference implementation of the documented Step5 capacity rule."""
    done = [row for row in rows if row.get("route") == "step5" and row.get("stage") == "done"]
    if reset_at:
        reset = instant(reset_at)
        done = [row for row in done if instant(row["finished"]) > reset]
    ordered = sorted(done, key=lambda row: (row["finished"], row["attempt_id"]))
    empties = 0
    for row in ordered:
        empties = empties + 1 if row.get("outcome") == "empty_sse" else 0
    valid = any(row.get("outcome") == "candidate" for row in ordered)
    return (2 if valid and empties < 2 else 1), valid


class ReferenceLedger:
    """Independent charge, permit, capacity, and reference checks for state machines."""

    def __init__(self, batch: Batch):
        self.batch = batch
        self.charges: Counter[str] = Counter()
        self.by_problem: Counter[tuple[str, str]] = Counter()
        self.attempt_ids: set[str] = set()
        self.prompt_authorizations: dict[str, set[str]] = {}
        self.last_status: dict | None = None

    def _unknown_tasks(self, status: dict) -> set[str]:
        return {
            row.get("task_id", row["attempt_id"])
            for row in status["attempts"]
            if row.get("stage") == "unknown"
        }

    def reserve(
        self,
        quota: dict | None,
        approved_ids: set[str] | Callable[[str, str], set[str]],
    ) -> dict | None:
        before = self.batch.status()
        unknown_tasks = self._unknown_tasks(before)
        step5_limit, _ = independent_step5_limit(
            before["attempts"], before.get("step5_circuit_reset_at")
        )
        before_active = Counter(
            row["route"] for row in before["attempts"] if row.get("stage") in {"reserved", "sending", "unknown"}
        )
        row = self.batch.reserve(quota)
        after = self.batch.status()
        before_ids = {item["attempt_id"] for item in before["attempts"]}
        new_rows = [item for item in after["attempts"] if item["attempt_id"] not in before_ids]
        assert len(new_rows) <= 1, "one reserve call created more than one charge"
        for new_row in new_rows:
            assert new_row["attempt_id"] not in self.attempt_ids, "attempt identity reused"
            assert new_row.get("task_id", new_row["attempt_id"]) not in unknown_tasks, (
                f"unknown logical task was resent: {new_row.get('task_id', new_row['attempt_id'])}"
            )
            if new_row["route"] == "step5":
                assert before_active["step5"] < step5_limit, "new Step5 reservation exceeded active capacity"
            else:
                assert before_active["gpt"] < 1, "new GPT reservation exceeded active capacity"
            assert instant(new_row["reserved"]) < instant(after["deadline"]), "reservation after hard deadline"
            if new_row["route"] == "gpt":
                assert instant(new_row["reserved"]) < instant(after["gpt_stop"]), "GPT reservation after stop line"
            self.attempt_ids.add(new_row["attempt_id"])
            self.charges[new_row["route"]] += 1
            self.by_problem[(new_row["route"], new_row["problem"])] += 1
            allowed = (
                approved_ids(new_row["problem"], new_row["route"])
                if callable(approved_ids)
                else approved_ids
            )
            self.prompt_authorizations[new_row["attempt_id"]] = set(allowed)
            self._check_prompt(new_row, after, allowed)
        self.last_status = after
        return row

    def _check_prompt(self, row: dict, status: dict, approved_ids: set[str]) -> None:
        packet = prompt_packet(self.batch, row)
        snapshot = packet.get("approved_evidence_snapshot", [])
        snapshot_ids = {item.get("evidence_id") for item in snapshot if isinstance(item, dict)}
        assert snapshot_ids <= approved_ids, f"unauthorized approved evidence in {row['attempt_id']}: {snapshot_ids - approved_ids}"
        handoff = packet.get("pending_other_route")
        if handoff is None:
            return
        assert "proof_or_counterexample" not in handoff, "unreviewed proof text crossed routes"
        assert "dependencies" not in handoff, "untrusted dependencies crossed routes"
        assert "new_inference" not in handoff, "unreviewed conclusion label crossed routes"
        source = next(
            (
                item
                for item in status["attempts"]
                if item["attempt_id"] == row.get("source")
            ),
            None,
        )
        assert source is not None, f"missing handoff source for {row['attempt_id']}"
        assert source["problem"] == row["problem"] and source["route"] != row["route"], "cross-problem handoff"
        assert source.get("stage") == "done" and source.get("outcome") == "candidate", "handoff source is not a candidate"

    def check(self, receiver: IndependentReceiver) -> dict:
        status = self.batch.status()
        rows = status["attempts"]
        assert len(self.attempt_ids) == len(rows), "scheduler attempt count differs from independent reservations"
        assert status["usage"]["gpt_tasks"] == self.charges["gpt"], "GPT budget conservation failed"
        receiver_ids = {call.attempt_id for call in receiver.calls}
        expected_step5_charged = sum(call.route == "step5" for call in receiver.calls) + sum(
            row.get("route") == "step5" and "sent" in row and row["attempt_id"] not in receiver_ids
            for row in rows
        )
        assert status["usage"]["step5_charged"] == expected_step5_charged, "Step5 budget conservation failed"
        assert self.charges["gpt"] <= self.batch.gpt_limit, "GPT global budget exceeded"
        assert self.charges["step5"] <= self.batch.step5_limit, "Step5 global budget exceeded"
        for problem in PROBLEMS:
            assert self.by_problem[("step5", problem)] <= PROBLEMS[problem], f"Step5 budget exceeded: {problem}"
            assert self.by_problem[("gpt", problem)] <= 1 + self.batch.gpt_max_followups, (
                f"GPT problem budget exceeded: {problem}"
            )
        categories = Counter()
        for row in rows:
            stage = row.get("stage")
            if stage == "done":
                categories["done"] += 1
            elif stage == "unknown":
                categories["unknown"] += 1
            elif stage == "reserved":
                categories["reserved"] += 1
            elif stage == "sending":
                categories["sending_with_sent" if "sent" in row else "sending_without_sent"] += 1
            else:
                raise AssertionError(f"unexpected stage: {stage}")
            if "sent" in row:
                assert instant(row["sent"]) < instant(status["deadline"]), "send lease after hard deadline"
                if row["route"] == "gpt":
                    assert instant(row["sent"]) < instant(status["gpt_stop"]), "GPT send lease after stop line"
        assert sum(categories.values()) == len(rows), "attempt categories are not disjoint"
        assert categories["done"] + categories["unknown"] + categories["reserved"] + categories["sending_with_sent"] + categories["sending_without_sent"] == len(rows)
        consumed = status.get("consumed_permits", [])
        assert len(consumed) == len(set(consumed)), "scheduler consumed a permit more than once"
        permit_owners: dict[str, str] = {}
        for row in rows:
            if "sent" in row:
                permit = row.get("permit_id")
                assert permit in consumed, f"sent attempt lacks consumed permit: {row['attempt_id']}"
                assert permit not in permit_owners, f"permit shared by attempts: {permit}"
                permit_owners[permit] = row["attempt_id"]
        for call in receiver.calls:
            assert call.attempt_id in self.attempt_ids, "physical call has no reserved attempt"
            assert call.permit_id in consumed, "physical call lacked a consumed permit"
            row = next(item for item in rows if item["attempt_id"] == call.attempt_id)
            assert "sent" in row, "physical call has no send lease"
        assert sum(receiver.attempts.values()) <= categories["sending_with_sent"] + categories["done"] + categories["unknown"]
        self.last_status = status
        return status


class Crash(BaseException):
    """Simulated process death; deliberately not caught as a transport failure."""


@dataclass
class StateMachineRun:
    seed: int
    events: list[dict] = field(default_factory=list)
    receiver_calls: int = 0
    final_status: dict | None = None

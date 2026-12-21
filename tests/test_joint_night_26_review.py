from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

import pytest

from joint_acceptance_helpers import FakeClock, dispatch_one as _dispatch_one, legacy_quota, prompt_packet
from rethlas_step5.joint_rerun import Batch, NIGHT_PROBLEMS, SECTIONS
from rethlas_step5.ledger import atomic_write_json
from rethlas_step5.multiroute import canonical_hash


def dispatch_one(batch, quota, transports) -> Any:
    return _dispatch_one(batch, quota, transports)


def make_night_batch(tmp_path, *, updates=None, missing_problem=None, problem_text=None,
                     gpt_budget=5, review_budgets=None):
    config_dir = tmp_path / "inputs"
    config_dir.mkdir(parents=True, exist_ok=True)
    problem = config_dir / "problem.md"
    problem.write_text(problem_text or "\n".join(f"## {section}\nPublic dummy input." for section in SECTIONS), encoding="utf-8")
    digest = hashlib.sha256(problem.read_bytes()).hexdigest()
    tasks = []
    for key in NIGHT_PROBLEMS:
        task = {"id": key, "step5_max": 4, "gpt_first_goal": "Public dummy goal.",
                "truncation_reduced_goal": "Complete only the first missing inference.",
                "problem": "problem.md", "references": [], "problem_sha256": digest}
        if key == missing_problem:
            task.update(problem="missing.md", problem_sha256="0" * 64)
        tasks.append(task)
    config = {
        "scope": "night-26-review",
        "hard_dispatch_stop": "2026-12-21T08:00:00+08:00",
        "gpt_no_new_tasks": "2026-12-21T07:30:00+08:00",
        "max_workers": 2,
        "joint_mode": True,
        "local": {"rerun_ready": False, "codex_cutoff_attested": False,
                  "step5_wrapper_attested": False, "artifact_sha256": {"step5_script": "a" * 64}},
        "gpt": {"max_tasks": gpt_budget, "first_pass_per_problem": 0, "max_followups_per_problem": 1,
                "max_inflight": 1, "pause_at_percent_remaining": 20},
        "step5": {"max_physical_requests": 104, "max_technical_retries_per_task": 1,
                  "max_tokens": 32768, "quota_pool": "step5-main", "capacity_roots": []},
        "tasks": tasks,
    }
    if updates:
        for key, value in updates.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key].update(value)
            else:
                config[key] = value
    config_path = config_dir / "plan.json"
    atomic_write_json(config_path, config)
    record = {
        "format": "rethlas-batch-authorization-v1", "batch_id": "night-test", "user_confirmed": True,
        "authorized_by": "offline-test", "config_sha256": canonical_hash(config),
        "absolute_cutoff": config["hard_dispatch_stop"], "gpt_no_new_tasks": config["gpt_no_new_tasks"],
        "budgets": {"gpt": gpt_budget, "step5": 104, "step5_by_problem": {key: 4 for key in NIGHT_PROBLEMS}},
        "scope": "night-26-review", "review_budgets": review_budgets or {"first": 3, "rereview": 2, "per_problem": 1},
        "wrapper_sha256": "a" * 64,
    }
    auth = config_dir / "authorization.json"
    atomic_write_json(auth, record)
    config["batch_authorization"] = "authorization.json"
    atomic_write_json(config_path, config)
    record["config_sha256"] = canonical_hash(config)
    atomic_write_json(auth, record)
    clock = FakeClock(datetime(2026, 12, 20, 14, tzinfo=timezone.utc))
    return Batch(config_path, tmp_path / "runs", "night-test", "dry", clock)


def only_problem(batch, key):
    allow_problems(batch, {key})


def allow_problems(batch, keys):
    def apply(state):
        state["blocked_problems"] = {other: "offline-test" for other in batch.cases if other not in keys}
    batch.change(apply)


class NightTransports:
    def __init__(self, batch, *, first_statement="Synthetic complete statement",
                 repair_changed=True, invalid_review=False, with_gaps=False):
        self.batch = batch
        self.first_statement = first_statement
        self.repair_changed = repair_changed
        self.invalid_review = invalid_review
        self.with_gaps = with_gaps
        self.calls = []
        self.receiver = __import__("joint_acceptance_helpers").IndependentReceiver(
            batch.clock, datetime.fromisoformat(batch.config["gpt_no_new_tasks"]))

    def quota(self):
        return legacy_quota(self.batch, remaining=80)

    def step5(self, row, deadline):
        outer = self

        class Client:
            def request(self, messages, max_tokens):
                prompt = messages[-1]["content"]
                packet = json.loads(prompt.split("\n", 1)[1])
                outer.receiver.record("step5", row, deadline, prompt)
                outer.calls.append((row, packet))
                repaired = packet["task_type"] == "night_step5_repair"
                value = {
                    "branch": "step5",
                    "current_conclusion": ("complete" if repaired and outer.repair_changed else "partial"),
                    "statement": (outer.first_statement if not repaired or not outer.repair_changed
                                  else "Repaired synthetic statement"),
                    "assumptions": [], "proof_or_counterexample": "Full synthetic proof body.",
                    "new_inference": ("repaired synthetic inference" if repaired and outer.repair_changed
                                      else "initial synthetic inference"),
                    "dependencies": [],
                    "unresolved_gaps": ["same verified gap"] if outer.with_gaps else [],
                    "next_step": "continue" if outer.with_gaps else "none",
                    "kind": "conditional_reduction" if outer.with_gaps else "complete_candidate",
                }
                return {"ok": True, "http_status": 200, "model": "step-5", "finish_reason": "stop",
                        "content": json.dumps(value), "transport": "sse", "done_received": True,
                        "stream_complete": True, "terminal_state": "confirmed"}
        return Client()

    def gpt(self, row, deadline, prompt, run):
        packet = json.loads(prompt.split("\n", 1)[1])
        self.receiver.record("gpt", row, deadline, prompt)
        self.calls.append((row, packet))
        review = {
            "decision": "return" if packet["task_type"] == "night_first_review" else "pass",
            "scope": "whole_problem" if packet["candidate"]["kind"] == "complete_candidate" else "local_lemma",
            "location": "proof_or_counterexample sentence 1",
            "reason": "Synthetic first unsupported inference.",
            "repair_target": "Replace the unsupported inference with a checked bound.",
            "problem": packet["problem_id"], "problem_sha256": packet["problem_sha256"],
            "candidate_id": packet["candidate_id"], "candidate_sha256": packet["candidate_sha256"],
            "parent_candidate_id": packet["parent_candidate_id"],
        }
        if self.invalid_review:
            review["candidate_id"] = "foreign-candidate"
        return {"content": json.dumps(review), "metadata": {"model": "fake-gpt"}}

    def as_dict(self):
        return {"gpt": self.gpt, "step5": self.step5, "observe_quota": self.quota}


def test_night_scope_requires_exact_order_and_review_only_budgets(tmp_path):
    batch = make_night_batch(tmp_path)
    assert batch.status()["problems"] == list(NIGHT_PROBLEMS)
    assert batch.status()["usage"]["limits"] == {
        "gpt": 5, "step5": 104, "step5_by_problem": {key: 4 for key in NIGHT_PROBLEMS}}

    raw = json.loads(batch.config_path.read_text(encoding="utf-8"))
    raw["tasks"] = list(reversed(raw["tasks"]))
    atomic_write_json(batch.config_path, raw)
    with pytest.raises(ValueError, match="order|scope"):
        Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)


def test_night_scope_rejects_changed_global_step5_max_tokens(tmp_path):
    with pytest.raises(ValueError, match="max_tokens|token|scope|预算"):
        make_night_batch(tmp_path, updates={"step5": {"max_tokens": 65536}})


@pytest.mark.parametrize("gpt_budget,first,rereview", [(9, 7, 2), (8, 5, 3)])
def test_night_scope_rejects_matching_but_unauthorized_gpt_budget(tmp_path, gpt_budget, first, rereview):
    with pytest.raises(ValueError, match="GPT|gpt|review|budget"):
        make_night_batch(
            tmp_path,
            updates={"gpt": {"max_tasks": gpt_budget, "first_review_limit": first, "rereview_limit": rereview}},
            gpt_budget=gpt_budget,
            review_budgets={"first": first, "rereview": rereview, "per_problem": 1},
        )


def test_night_resume_scope_accepts_authorized_six_two_eight_budget(tmp_path):
    batch = make_night_batch(
        tmp_path,
        updates={"gpt": {"max_tasks": 8, "first_review_limit": 6, "rereview_limit": 2}},
        gpt_budget=8,
        review_budgets={"first": 6, "rereview": 2, "per_problem": 1},
    )
    assert batch.status()["usage"]["limits"]["gpt"] == 8


def test_night_scope_allows_stricter_single_worker_capacity(tmp_path):
    batch = make_night_batch(tmp_path, updates={"max_workers": 1})
    assert batch.max_workers == 1


@pytest.mark.parametrize("updates", [
    {"gpt": {"first_pass_per_problem": 1}},
    {"gpt": {"max_tasks": 6}},
    {"step5": {"max_physical_requests": 103}},
    {"max_workers": 3},
])
def test_night_scope_rejects_out_of_envelope_configuration(tmp_path, updates):
    with pytest.raises(ValueError, match="scope|budget|concurrency|authorized"):
        make_night_batch(tmp_path, updates=updates)


def test_empty_night_queue_dispatches_step5_only(tmp_path):
    batch = make_night_batch(tmp_path)
    decision = batch.dispatch_decision(batch.status())
    assert decision["jobs"] and all(job["route"] == "step5" for job in decision["jobs"])
    assert decision["jobs"][0]["problem"] == "V1_01"


def test_night_full_review_return_repair_and_rereview_flow(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_03")
    transports = NightTransports(batch)
    quota = transports.quota()

    first = dispatch_one(batch, quota, transports)
    assert first["route"] == "step5" and first["task_type"] == "night_step5_first"
    first_packet = prompt_packet(batch, first)
    assert first_packet["problem"].startswith("## Statement")
    assert "candidate" not in first_packet

    review = dispatch_one(batch, quota, transports)
    assert review["route"] == "gpt" and review["task_type"] == "night_first_review"
    review_packet = prompt_packet(batch, review)
    assert review_packet["candidate"]["proof_or_counterexample"] == "Full synthetic proof body."
    assert review_packet["candidate_id"] == first["attempt_id"]
    assert review_packet["parent_candidate_id"] is None
    assert review_packet["problem_sha256"] == batch.cases["V4_03"]["problem_sha256"]
    assert batch.status()["reviews"][first["attempt_id"]]["decision"] == "return"

    repair = dispatch_one(batch, quota, transports)
    assert repair["route"] == "step5" and repair["task_type"] == "night_step5_repair"
    repair_packet = prompt_packet(batch, repair)
    assert repair_packet["previous_candidate"]["new_inference"] == "initial synthetic inference"
    assert repair_packet["review"]["decision"] == "return"
    assert repair_packet["repair_target"] == "Replace the unsupported inference with a checked bound."
    assert repair["repair_of"] == first["attempt_id"]
    assert repair["parent"] == first["attempt_id"]

    rereview = dispatch_one(batch, quota, transports)
    assert rereview["route"] == "gpt" and rereview["task_type"] == "night_rereview"
    rereview_packet = prompt_packet(batch, rereview)
    assert rereview_packet["candidate_id"] == repair["attempt_id"]
    assert rereview_packet["parent_candidate_id"] == first["attempt_id"]
    assert rereview_packet["prior_review"]["decision"] == "return"
    assert rereview_packet["candidate"]["new_inference"] == "repaired synthetic inference"
    assert batch.status()["reviews"][repair["attempt_id"]]["decision"] == "pass"
    assert batch.status()["approved_versions"] == {}
    assert batch.status()["usage"]["gpt_tasks"] == 2
    assert batch.status()["usage"]["step5_charged"] == 2


def test_night_review_keeps_original_target_when_step5_rewrites_it(tmp_path):
    original = "\n".join(f"## {section}\nD(u(s_n);B_n) → D(c)." for section in SECTIONS)
    batch = make_night_batch(tmp_path, problem_text=original)
    only_problem(batch, "V4_03")
    transports = NightTransports(batch, first_statement="D(u(s_n);B_n) → 0")
    quota = transports.quota()
    first = dispatch_one(batch, quota, transports)
    review = dispatch_one(batch, quota, transports)
    packet = prompt_packet(batch, review)
    assert "D(u(s_n);B_n) → 0" in packet["candidate"]["statement"]
    assert "D(u(s_n);B_n) → D(c)" in packet["problem"]
    assert batch.status()["reviews"][first["attempt_id"]]["decision"] == "return"
    repair = dispatch_one(batch, quota, transports)
    repair_packet = prompt_packet(batch, repair)
    assert "D(u(s_n);B_n) → D(c)" in repair_packet["problem"]
    assert repair_packet["review"]["location"] == "proof_or_counterexample sentence 1"
    assert batch.status()["approved_versions"] == {}


@pytest.mark.parametrize("gate", ["quota_20", "quota_missing", "gpt_stop", "budget"])
def test_night_gpt_gate_never_blocks_step5_coverage(tmp_path, gate):
    batch = make_night_batch(tmp_path)
    transports = NightTransports(batch)
    first = dispatch_one(batch, transports.quota(), transports)
    assert first["problem"] == "V1_01"
    quota = transports.quota()
    if gate == "quota_20":
        quota["remaining"] = 20
        batch.change(lambda state: state.update(gpt_gate=batch.quota(state, quota, batch.clock())))
    elif gate == "quota_missing":
        batch.change(lambda state: state.update(gpt_gate="quota_unavailable"))
    elif gate == "gpt_stop":
        batch.clock.advance(9.5 * 3600)
    else:
        def apply(state):
            for index in range(5):
                state["attempts"].append({"attempt_id": f"seed-gpt-{index}", "task_id": f"seed-{index}",
                                          "route": "gpt", "problem": "V1_01", "stage": "done",
                                          "outcome": "review", "task_type": "night_first_review"})
        batch.change(apply)
    decision = batch.dispatch_decision(batch.status(), now=batch.clock())
    assert not any(job["route"] == "gpt" for job in decision["jobs"])
    assert any(job["route"] == "step5" and job["problem"] == "V1_02" for job in decision["jobs"])
    second = dispatch_one(batch, None if gate == "quota_missing" else quota, transports)
    assert second["route"] == "step5" and second["problem"] == "V1_02"


def test_night_restart_resumes_from_original_ledger_without_duplicate_review(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_03")
    transports = NightTransports(batch)
    quota = transports.quota()
    first = dispatch_one(batch, quota, transports)
    review = dispatch_one(batch, quota, transports)
    resumed = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)
    repair = dispatch_one(resumed, quota, transports)
    assert repair["task_type"] == "night_step5_repair"
    assert repair["repair_of"] == first["attempt_id"]
    assert repair["review_attempt_id"] == review["attempt_id"]
    resumed_again = Batch(batch.config_path, batch.root, batch.id, "dry", batch.clock)
    rereview = dispatch_one(resumed_again, quota, transports)
    assert rereview["task_type"] == "night_rereview"
    assert rereview["source"] == repair["attempt_id"]
    assert resumed_again.status()["usage"]["gpt_tasks"] == 2


def test_night_missing_material_is_isolated_and_other_problems_continue(tmp_path):
    batch = make_night_batch(tmp_path, missing_problem="V1_01")
    transports = NightTransports(batch)
    quota = transports.quota()
    quota["remaining"] = 20
    status = batch.run(lambda: quota, {"step5": transports.step5, "gpt": transports.gpt})
    attempts = status["attempts"]
    assert "V1_01" in status["blocked_problems"]
    assert not any(row["problem"] == "V1_01" for row in attempts)
    assert {row["problem"] for row in attempts if row["route"] == "step5"} == set(NIGHT_PROBLEMS) - {"V1_01"}
    assert sum(row["route"] == "step5" and row["outcome"] == "candidate" for row in attempts) == 25
    assert status["state"] in {"input_blocked", "waiting_quota"}


def test_night_unknown_step5_blocks_only_that_problem(tmp_path):
    batch = make_night_batch(tmp_path)
    row = batch.reserve(legacy_quota(batch))
    assert row["problem"] == "V1_01"
    batch.begin(row, legacy_quota(batch))
    batch.final_gate(row, {})
    def apply(state):
        match = next(item for item in state["attempts"] if item["attempt_id"] == row["attempt_id"])
        match.update(stage="unknown", reconciliation_error="offline missing receipt")
    batch.change(apply)
    decision = batch.dispatch_decision(batch.status())
    assert not any(job["problem"] == "V1_01" for job in decision["jobs"])
    assert all(job["problem"] != "V1_01" for job in decision["jobs"])
    assert batch.status()["usage"]["step5_charged"] == 1


def test_night_invalid_review_is_not_retried_or_counted_as_pass(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_03")
    transports = NightTransports(batch, invalid_review=True)
    first = dispatch_one(batch, transports.quota(), transports)
    review = dispatch_one(batch, transports.quota(), transports)
    assert review["route"] == "gpt" and review["outcome"] == "invalid_candidate"
    assert batch.status()["reviews"] == {}
    assert batch.status()["approved_versions"] == {}
    assert dispatch_one(batch, transports.quota(), transports) is None
    assert batch.status()["usage"]["gpt_tasks"] == 1


def test_night_unchanged_repair_does_not_consume_rereview(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_03")
    transports = NightTransports(batch, repair_changed=False)
    first = dispatch_one(batch, transports.quota(), transports)
    review = dispatch_one(batch, transports.quota(), transports)
    repair = dispatch_one(batch, transports.quota(), transports)
    assert repair["task_type"] == "night_step5_repair"
    assert dispatch_one(batch, transports.quota(), transports) is None
    assert batch.status()["usage"]["gpt_tasks"] == 1
    assert batch.status()["reviews"][first["attempt_id"]]["decision"] == "return"
    assert repair["attempt_id"] not in batch.status()["reviews"]


def test_night_split_review_budgets_stop_after_three_first_and_two_rereviews(tmp_path):
    batch = make_night_batch(tmp_path)
    transports = NightTransports(batch)
    quota = transports.quota()
    for key in ("V4_03", "V4_04"):
        only_problem(batch, key)
        assert dispatch_one(batch, quota, transports)["route"] == "step5"
        assert dispatch_one(batch, quota, transports)["route"] == "gpt"
        assert dispatch_one(batch, quota, transports)["task_type"] == "night_step5_repair"
        assert dispatch_one(batch, quota, transports)["task_type"] == "night_rereview"
    only_problem(batch, "V4_05")
    dispatch_one(batch, quota, transports)
    dispatch_one(batch, quota, transports)
    repair = dispatch_one(batch, quota, transports)
    assert repair["task_type"] == "night_step5_repair"
    assert dispatch_one(batch, quota, transports) is None
    usage = batch.status()["usage"]
    assert usage["gpt_first_reviews"] == 3
    assert usage["gpt_rereviews"] == 2
    assert usage["gpt_tasks"] == 5
    assert repair["attempt_id"] not in batch.status()["reviews"]


def test_night_repeated_open_gap_candidate_stops_without_progress(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_03")
    transports = NightTransports(batch, with_gaps=True)
    quota = transports.quota()
    first = dispatch_one(batch, quota, transports)
    second = dispatch_one(batch, quota, transports)
    assert first["task_type"] == "night_step5_first"
    assert second["task_type"] == "night_step5_revision"
    assert dispatch_one(batch, quota, transports) is None
    assert batch.status()["usage"]["step5_charged"] == 2


def test_night_truncation_retries_once_with_same_logical_task(tmp_path):
    from joint_acceptance_helpers import ScriptedTransports

    batch = make_night_batch(tmp_path)
    only_problem(batch, "V1_01")
    transports = ScriptedTransports(batch, batch.clock, outcomes={
        "V1_01-step5-1": "truncated", "V1_01-step5-2": "truncated"})
    quota = legacy_quota(batch)
    first = dispatch_one(batch, quota, transports)
    assert first["outcome"] == "truncated"
    batch.clock.advance(1)
    second = dispatch_one(batch, quota, transports)
    assert second["task_type"] == "technical_retry"
    assert second["task_id"] == first["task_id"]
    assert second["retry_of"] == first["attempt_id"]
    assert second["outcome"] == "truncated"
    assert dispatch_one(batch, quota, transports) is None
    assert batch.status()["usage"]["step5_charged"] == 2


def test_night_review_receipt_is_idempotent_and_conflicts_are_quarantined(tmp_path):
    batch = make_night_batch(tmp_path)
    only_problem(batch, "V4_03")
    transports = NightTransports(batch)
    dispatch_one(batch, transports.quota(), transports)
    review = dispatch_one(batch, transports.quota(), transports)
    path = batch.path / review["attempt_id"] / "receipt.json"
    original = path.read_bytes()
    batch.reconcile()
    assert path.read_bytes() == original
    payload = json.loads(original)
    payload["review"]["decision"] = "pass"
    path.write_text(json.dumps(payload), encoding="utf-8")
    batch.reconcile()
    assert batch.status()["reviews"][review["source"]]["decision"] == "return"
    assert list(path.parent.glob("receipt.quarantine-*.json"))

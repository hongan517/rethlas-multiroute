import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from rethlas_step5.joint_rerun import Batch, PROBLEMS, SECTIONS


@pytest.fixture
def batch_factory(tmp_path):
    def make(overrides=None):
        config_dir = tmp_path / "inputs"
        config_dir.mkdir(exist_ok=True)
        clock = [datetime(2026, 12, 19, 22, tzinfo=timezone.utc)]
        body = "\n".join(f"## {section}\nPublic dummy input." for section in SECTIONS)
        problem = config_dir / "problem.md"
        problem.write_text(body, encoding="utf-8")
        config = config_dir / "plan.json"
        plan = {
            "hard_dispatch_stop": "2026-12-20T08:00:00+08:00",
            "gpt_no_new_tasks": "2026-12-20T07:30:00+08:00",
            "local": {"rerun_ready": False, "codex_cutoff_attested": False, "step5_wrapper_attested": False},
            "gpt": {"max_tasks": 10, "first_pass_per_problem": 1, "max_followups_per_problem": 2},
            "step5": {"max_physical_requests": 92, "max_technical_retries_per_task": 2},
            "tasks": [{"id": key, "step5_max": value, "gpt_first_goal": "Public dummy goal.",
                       "problem": "problem.md", "references": [],
                       "problem_sha256": hashlib.sha256(problem.read_bytes()).hexdigest()}
                      for key, value in PROBLEMS.items()],
        }
        plan.update(overrides or {})
        config.write_text(json.dumps(plan), encoding="utf-8")
        return Batch(config, tmp_path / "runs", "joint-test", "dry", lambda: clock[0]), clock
    return make


def quota(clock, remaining=80):
    now = clock[0]
    return {"observed": now.isoformat(), "primary_reset": (now + timedelta(hours=1)).isoformat(),
            "weekly_reset": "2026-12-20T00:00:00+00:00", "remaining": remaining,
            "weekly_remaining": 60}


def seed_attempts(batch, rows):
    def apply(state):
        state["attempts"].extend(rows)
    batch.change(apply)


def test_r03_technical_empty_streams_do_not_create_math_stagnation(batch_factory):
    batch, clock = batch_factory()
    rows = []
    for index in (1, 2):
        rows.append({"attempt_id": f"V4_03-step5-{index}", "task_id": f"V4_03-step5-{index}",
                     "problem": "V4_03", "route": "step5", "stage": "done", "outcome": "empty_sse",
                     "reserved": clock[0].isoformat(), "sent": clock[0].isoformat(),
                     "finished": clock[0].isoformat(), "progress": False})
    for key in PROBLEMS:
        if key != "V4_03":
            outcome = "candidate" if key == "V5_03" else "empty_sse"
            finished = clock[0] - timedelta(minutes=30) if outcome == "candidate" else clock[0] - timedelta(hours=1)
            row = {"attempt_id": f"{key}-step5-1", "task_id": f"{key}-step5-1",
                   "problem": key, "route": "step5", "stage": "done", "outcome": outcome,
                   "reserved": finished.isoformat(), "sent": finished.isoformat(),
                   "finished": finished.isoformat(), "progress": False}
            if outcome == "candidate":
                row["pending"] = {"statement": "synthetic", "assumptions": [],
                                  "unresolved_gaps": ["synthetic gap"], "dependencies": []}
            rows.append(row)
    seed_attempts(batch, rows)
    batch.change(lambda state: state["blocked_problems"].update({key: "isolated" for key in PROBLEMS if key != "V4_03"}))

    row = batch.reserve(quota(clock, remaining=10))

    assert row is not None
    assert row["problem"] == "V4_03" and row["route"] == "step5"
    assert row["attempt_id"] == "V4_03-step5-3"
    assert sum(row["route"] == "step5" and row["problem"] == "V4_03" and "sent" in row
               for row in batch.status()["attempts"]) == 2


def test_r11_task_input_order_does_not_change_dispatch_tiebreak(batch_factory):
    original, clock = batch_factory()
    config = json.loads(original.config_path.read_text(encoding="utf-8"))
    config["tasks"].reverse()
    reordered_path = original.config_path.with_name("plan-reordered.json")
    reordered_path.write_text(json.dumps(config), encoding="utf-8")
    reordered = Batch(reordered_path, original.root.parent / "reordered-runs", "joint-reordered",
                      "dry", lambda: clock[0])

    left = original.dispatch_decision(original.status())
    right = reordered.dispatch_decision(reordered.status())

    assert [(job["route"], job["problem"]) for job in left["jobs"]] == [
        (job["route"], job["problem"]) for job in right["jobs"]
    ]


def test_worker_pool_size_comes_from_batch_config(batch_factory, monkeypatch):
    batch, _ = batch_factory({"max_workers": 1})
    observed = []

    class Executor:
        def __init__(self, max_workers):
            observed.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("rethlas_step5.joint_rerun.ThreadPoolExecutor", Executor)
    monkeypatch.setattr(batch, "reserve", lambda quota: None)
    result = batch.run(lambda: None, {}, wait_quota=False)

    assert observed == [1]
    assert result["state"] == "initialized"

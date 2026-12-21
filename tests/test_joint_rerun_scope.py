import hashlib
from datetime import datetime, timezone

import pytest

from rethlas_step5.joint_rerun import Batch, SECTIONS
from rethlas_step5.ledger import atomic_write_json
from scripts.run_joint_rerun import synthetic

EXTRA_IDS = ["V1_03", "V1_05", "V2_02", "V2_03", "V3_03", "V4_02", "V5_02", "V5_04", "V6_01", "V6_03", "V7_02"]


def make_extra_config(tmp_path, *, tasks=None):
    config_dir = tmp_path / "inputs"
    config_dir.mkdir()
    body = "\n".join(f"## {section}\nPublic dummy input." for section in SECTIONS)
    problem = config_dir / "problem.md"
    problem.write_text(body, encoding="utf-8")
    if tasks is None:
        tasks = [{"id": problem_id, "step5_max": 0, "gpt_first_goal": "Public dummy goal.",
                  "problem": "problem.md", "references": [],
                  "problem_sha256": hashlib.sha256(problem.read_bytes()).hexdigest()}
                 for problem_id in EXTRA_IDS]
    config = config_dir / "plan.json"
    atomic_write_json(config, {
        "scope": "extra-11",
        "hard_dispatch_stop": "2026-12-20T08:00:00+08:00",
        "gpt_no_new_tasks": "2026-12-20T07:30:00+08:00",
        "local": {"rerun_ready": False, "codex_cutoff_attested": False, "step5_wrapper_attested": False},
        "gpt": {"max_tasks": 16, "first_pass_per_problem": 1, "max_followups_per_problem": 1,
                "max_inflight": 1, "pause_at_percent_remaining": 20},
        "step5": {"max_physical_requests": 0},
        "tasks": tasks,
    })
    return config


def test_extra_scope_accepts_eleven_gpt_only_tasks(tmp_path):
    config = make_extra_config(tmp_path)
    batch = Batch(config, tmp_path / "runs", "extra-test", "dry", lambda: datetime(2026, 12, 19, 22, tzinfo=timezone.utc))
    status = batch.status()
    assert status["problems"] == EXTRA_IDS
    assert status["usage"]["limits"] == {"gpt": 16, "step5": 0, "step5_by_problem": {key: 0 for key in EXTRA_IDS}}


def test_extra_scope_runs_gpt_first_pass_then_bounded_followups(tmp_path):
    config = make_extra_config(tmp_path)
    batch = Batch(config, tmp_path / "runs", "extra-test", "dry", lambda: datetime(2026, 12, 19, 22, tzinfo=timezone.utc))
    result = batch.run(*synthetic(batch))
    rows = [row for row in result["attempts"] if row["route"] == "gpt"]
    assert [row["problem"] for row in rows[:11]] == EXTRA_IDS
    assert len(rows) == 16
    assert result["usage"]["step5_charged"] == 0
    assert result["state"] == "finished"


def test_extra_scope_rejects_changed_step5_budget(tmp_path):
    config = make_extra_config(tmp_path)
    tasks = [{"id": problem_id, "step5_max": 1, "gpt_first_goal": "Public dummy goal.",
              "problem": "problem.md", "references": [],
              "problem_sha256": hashlib.sha256((tmp_path / "inputs" / "problem.md").read_bytes()).hexdigest()}
             for problem_id in EXTRA_IDS]
    raw = __import__("json").loads(config.read_text(encoding="utf-8"))
    raw["tasks"] = tasks
    atomic_write_json(config, raw)
    with pytest.raises(ValueError, match="unexpected scope"):
        Batch(config, tmp_path / "runs", "extra-test", "dry", lambda: datetime(2026, 12, 19, 22, tzinfo=timezone.utc))

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from rethlas_step5.joint_rerun import SECTIONS
from rethlas_step5.ledger import atomic_write_json


ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path, *, cutoff="2026-12-20T08:00:00+08:00", gpt_stop="2026-12-20T07:30:00+08:00"):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    problem = inputs / "problem.md"
    problem.write_text("\n".join(f"## {section}\nPublic synthetic V4_03 material." for section in SECTIONS), encoding="utf-8")
    config = {
        "scope": "pilot-v4-03", "max_workers": 1,
        "hard_dispatch_stop": cutoff, "gpt_no_new_tasks": gpt_stop,
        "local": {"rerun_ready": False, "codex_cutoff_attested": False, "step5_wrapper_attested": False},
        "gpt": {"max_tasks": 1, "first_pass_per_problem": 1, "max_followups_per_problem": 0, "max_inflight": 1},
        "step5": {"max_physical_requests": 5, "max_technical_retries_per_task": 2, "max_tokens": 32768},
        "pilot": {"stage_plan": "ABC"},
        "tasks": [{"id": "V4_03", "step5_max": 5,
                   "gpt_first_goal": "Derive the local energy relation and identify the first E-to-D gap.",
                   "truncation_reduced_goal": "Derive only the algebraic identity relating D, E and N-D.",
                   "problem": "problem.md", "references": [],
                   "problem_sha256": hashlib.sha256(problem.read_bytes()).hexdigest()}],
    }
    path = inputs / "plan.json"
    atomic_write_json(path, config)
    return path


def _run(config: Path, root: Path, batch_id: str, *, scenario=None):
    env = dict(os.environ)
    env.pop("RETHLAS_SYNTHETIC_SCENARIO", None)
    if scenario:
        env["RETHLAS_SYNTHETIC_SCENARIO"] = scenario
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_joint_rerun.py"), "dry-run",
         "--config", str(config), "--root", str(root), "--batch-id", batch_id],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=120, check=False,
    )


def test_real_cli_synthetic_pilot_a_b_c_and_archive(tmp_path):
    config = _config(tmp_path)
    root = tmp_path / "runs"
    completed = _run(config, root, "pilot-cli")
    assert completed.returncode == 0, completed.stderr + completed.stdout
    result = json.loads(completed.stdout)
    assert [row["route"] for row in result["attempts"]] == ["step5", "step5", "gpt", "step5"]
    assert result["pilot"]["stage"] == "complete"
    assert result["pilot"]["second_received_previous"] is True
    assert result["pilot"]["cross_model_check_recorded"] is True
    assert result["usage"]["step5_charged"] == 3
    assert result["usage"]["gpt_tasks"] == 1
    assert Path(result["archive"]["archive"]).is_file()
    with zipfile.ZipFile(result["archive"]["archive"]) as bundle:
        archived = json.loads(bundle.read("report.json"))
    assert archived["usage"]["step5_valid_candidates"] == 3
    assert all(row.get("receipt_status") != "identity_mismatch" for row in archived["attempts"])
    assert archived["pilot"]["cross_model_check_recorded"] is True
    assert archived["usage"]["gpt_tasks"] == 1


def test_real_cli_synthetic_a_failure_sends_no_gpt(tmp_path):
    config = _config(tmp_path)
    completed = _run(config, tmp_path / "runs", "pilot-cli-failure", scenario="a-failure")
    assert completed.returncode == 0, completed.stderr + completed.stdout
    result = json.loads(completed.stdout)
    assert result["attempts"]
    assert all(row["route"] == "step5" for row in result["attempts"])
    assert len(result["attempts"]) <= 4
    assert result["usage"]["gpt_tasks"] == 0
    assert result["pilot"]["a_passed"] is False


def test_real_cli_missing_authorization_has_zero_sends(tmp_path):
    config = _config(tmp_path, cutoff="2026-12-21T08:00:00+08:00", gpt_stop="2026-12-21T07:30:00+08:00")
    root = tmp_path / "runs"
    completed = _run(config, root, "pilot-cli-no-auth")
    assert completed.returncode != 0
    assert "new batch requires explicit independent authorization" in completed.stderr
    assert not (root / "pilot-cli-no-auth" / "state.json").exists()

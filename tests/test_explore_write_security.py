from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rethlas_step5.auto import AutoError, run_auto
from rethlas_step5.ledger import Ledger, atomic_write_json


class _PreflightWorker:
    def __init__(self, *, preflight_error=None):
        self.preflight_error = preflight_error
        self.preflight_calls = []
        self.load_calls = 0

    def preflight_run(self, problem_id, run_id, *, resume=False, expected_blueprint_sha256=None):
        self.preflight_calls.append(
            {
                "problem_id": problem_id,
                "run_id": run_id,
                "resume": resume,
                "expected_blueprint_sha256": expected_blueprint_sha256,
            }
        )
        if self.preflight_error is not None:
            raise self.preflight_error
        return {"status": "ok"}

    def load_problem(self, problem_id):
        self.load_calls += 1
        raise AssertionError("worker load must not run after a failed preflight")

    def close(self):
        return True


def _plan(problem_id: str, run_id=...):
    plan = {
        "problem_id": problem_id,
        "enable_step5": True,
        "allow_conditional": False,
        "gpt_max": 0,
        "step5_max": 3,
        "negative_control": {"label": "negative_control"},
        "codex": {},
    }
    if run_id is not ...:
        plan["run_id"] = run_id
    return plan


def _write_plan(root: Path, plan: dict) -> Path:
    path = root / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def _make_directory_link(link: Path, target: Path) -> str:
    try:
        os.symlink(target, link, target_is_directory=True)
        return "symlink"
    except OSError:
        completed = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode != 0:
            raise AssertionError(completed.stderr or completed.stdout)
        return "junction"


class ExploreWriteSecurityRegressionTests(unittest.TestCase):
    def test_atomic_json_write_does_not_follow_predictable_tmp_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "state.json"
            target.write_text('{"old": true}', encoding="utf-8")
            victim = root / "victim.txt"
            victim.write_text("VICTIM", encoding="utf-8")
            temporary = root / "state.json.tmp"
            link_kind = None
            try:
                os.symlink(victim, temporary)
                link_kind = "symlink"
            except OSError:
                try:
                    os.link(victim, temporary)
                    link_kind = "hardlink"
                except OSError:
                    pass

            atomic_write_json(target, {"new": True})

            self.assertEqual(victim.read_text(encoding="utf-8"), "VICTIM")
            self.assertFalse(target.is_symlink())
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"new": True})
            if link_kind is not None:
                self.assertTrue(temporary.is_symlink() or temporary.exists())

    def test_explore_rejects_runs_junction_before_worker_or_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            link_kind = _make_directory_link(root / "runs", outside)
            plan_path = _write_plan(root, _plan("paper_SYNTH", "R_SYM"))
            worker = _PreflightWorker()

            with patch("rethlas_step5.auto.WorkerClient", return_value=worker) as constructor:
                with self.assertRaises((AutoError, ValueError, OSError)):
                    run_auto(root, plan_path, mode="explore")

            constructor.assert_not_called()
            self.assertFalse((outside / "paper_SYNTH" / "auto_R_SYM").exists())
            if link_kind == "junction":
                os.rmdir(root / "runs")

    def test_explore_resume_rejects_null_and_empty_run_id_before_side_effects(self) -> None:
        for value in (None, ""):
            with self.subTest(run_id=value), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan_path = _write_plan(root, _plan("paper_SYNTH", value))
                worker = _PreflightWorker()
                with patch("rethlas_step5.auto.WorkerClient", return_value=worker) as constructor:
                    with self.assertRaisesRegex(AutoError, "explicit.*run_id"):
                        run_auto(root, plan_path, mode="explore", resume=True)
                constructor.assert_not_called()
                self.assertFalse((root / "runs").exists())
                self.assertEqual(worker.preflight_calls, [])

    def test_new_run_wsl_preflight_failure_creates_no_windows_run_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = _write_plan(root, _plan("paper_SYNTH", "R1"))
            worker = _PreflightWorker(preflight_error=FileExistsError("WSL run identity already exists"))
            with patch("rethlas_step5.auto.WorkerClient", return_value=worker):
                with self.assertRaises(FileExistsError):
                    run_auto(root, plan_path, mode="explore")
            self.assertEqual(len(worker.preflight_calls), 1)
            self.assertFalse((root / "runs").exists())

    def test_resume_wsl_identity_mismatch_does_not_mutate_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "paper_SYNTH" / "auto_R1"
            run_dir.mkdir(parents=True)
            ledger = Ledger(
                run_dir / "state.json",
                problem_id="paper_SYNTH",
                run_id="R1",
                mode="auto",
                step5_max=3,
                gpt_max=0,
            )
            before = (run_dir / "state.json").read_bytes()
            plan_path = _write_plan(root, _plan("paper_SYNTH", "R1"))
            worker = _PreflightWorker(preflight_error=AutoError("WSL run identity mismatch"))
            with patch("rethlas_step5.auto.WorkerClient", return_value=worker):
                with self.assertRaisesRegex(AutoError, "identity mismatch"):
                    run_auto(root, plan_path, mode="explore", resume=True)
            self.assertEqual((run_dir / "state.json").read_bytes(), before)
            self.assertEqual(worker.preflight_calls[0]["resume"], True)
            self.assertEqual(worker.load_calls, 0)


if __name__ == "__main__":
    unittest.main()

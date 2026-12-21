#!/usr/bin/env python3
"""Run the hermetic Rethlas resilience acceptance suite and emit JSON/JUnit evidence."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_invocation(output: Path, *, full: bool, transport_integration: bool) -> tuple[list[str], dict[str, str]]:
    if full:
        targets = ["tests/"]
    else:
        targets = [
            "tests/test_joint_rerun.py",
            "tests/test_joint_rerun_scope.py",
            "tests/test_joint_replay.py",
            "tests/test_joint_resilience.py",
            "tests/test_joint_acceptance.py",
            "tests/test_joint_rerun_review.py",
            "tests/test_joint_capacity_review.py",
            "tests/test_joint_collaboration_review.py",
            "tests/test_step5_transport_resilience.py",
            "tests/test_step5_response_classification.py",
            "tests/test_step5_powershell_sse_integration.py",
        ]
        targets = [target for target in targets if (ROOT / target).exists()]
    command = [sys.executable, "-m", "pytest", *targets, "-q", "-ra", f"--junitxml={output / 'junit.xml'}"]
    env = dict(os.environ)
    env.pop("RETHLAS_ALLOW_REAL_WORKER_TESTS", None)
    env.pop("RETHLAS_RUN_SLOW_STEP5", None)
    env.update({"PYTHONHASHSEED": "0", "NO_COLOR": "1"})
    if transport_integration:
        env["RETHLAS_RUN_SLOW_STEP5"] = "1"
    return command, env


def _cases(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    root = ET.parse(path).getroot()
    rows = []
    for case in root.iter("testcase"):
        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")
        status = "failed" if failure is not None or error is not None else "skipped" if skipped is not None else "passed"
        rows.append({
            "classname": case.get("classname", ""),
            "name": case.get("name", ""),
            "status": status,
            "message": (failure.get("message", "") if failure is not None else
                        error.get("message", "") if error is not None else
                        skipped.get("message", "") if skipped is not None else ""),
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "resilience-acceptance")
    parser.add_argument("--full", action="store_true", help="run the complete offline test suite")
    parser.add_argument("--transport-integration", action="store_true", help="include the explicitly slow loopback transport test")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cmd, env = build_invocation(out, full=args.full, transport_integration=args.transport_integration)
    completed = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True)
    (out / "pytest.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (out / "pytest.stderr.log").write_text(completed.stderr, encoding="utf-8")
    (out / "exit_code.txt").write_text(str(completed.returncode) + "\n", encoding="utf-8")
    cases = _cases(out / "junit.xml")
    counts = {status: sum(row["status"] == status for row in cases) for status in ("passed", "failed", "skipped")}
    report = {
        "schema": "rethlas.resilience.offline-report.v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": cmd,
        "cwd": str(ROOT),
        "python": sys.version,
        "platform": platform.platform(),
        "exit_code": completed.returncode,
        "counts": counts,
        "cases": cases,
        "external_model_calls": 0,
        "result": "offline_pass" if completed.returncode == 0 and counts["failed"] == 0 and counts["passed"] > 0 else "offline_fail",
        "real_service_performance": "not_verified",
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"result": report["result"], "counts": counts, "exit_code": completed.returncode,
                      "report": str(out / "report.json")}, ensure_ascii=False))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())

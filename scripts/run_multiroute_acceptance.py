"""Run the offline M01-M08 acceptance matrix and write metadata-only evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rethlas_step5.multiroute import atomic_json
from rethlas_step5.multiroute_acceptance import run_public_demo
from rethlas_step5.multiroute_audit import ExternalActionAudit, external_action_sentinel
from rethlas_step5.multiroute_history import (
    replay_run,
    scan_history_evidence,
    sign_history_attestation,
)
from rethlas_step5.safe_fs import PathConfinementError, read_bytes_no_follow

SELECTIONS = {
    "paper_V6_02": "auto_v6_02_explore_20261218T055207Z",
    "paper_V5_03": "auto_v5_03_partial_20261218T064050Z",
    "paper_V4_03": "auto_v4_03_partial_selected_20261218T072850Z",
    "paper_V4_04": "auto_v4_04_partial_20261218T064050Z",
    "paper_V6_04": "auto_v6_04_partial_repair3_20261218T092011Z",
}

_COUNTER_FIELDS = (
    "real_requests", "real_worker_starts", "formal_verifications",
    "final_reviews", "formal_publications",
)


def _run(command, log_path, junit_path=None):
    env = dict(os.environ)
    env.pop("RETHLAS_ALLOW_REAL_WORKER_TESTS", None)
    if junit_path is not None:
        Path(junit_path).unlink(missing_ok=True)
    completed = subprocess.run(command, cwd=ROOT, env=env, text=True, encoding="utf-8",
                               errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    Path(log_path).write_text(completed.stdout, encoding="utf-8")
    return completed


def _pytest_counts(text):
    def count(pattern):
        match = re.search(pattern, text)
        return int(match.group(1)) if match else 0
    return {
        "passed": count(r"(\d+) passed"),
        "failed": count(r"(\d+) failed"),
        "errors": count(r"(\d+) errors?"),
        "skipped": count(r"(\d+) skipped"),
    }


def _write_junit(path, cases):
    suite = ET.Element("testsuite")
    for case in cases:
        node = ET.SubElement(suite, "testcase", classname=str(case.get("classname", "")),
                             name=str(case.get("name", "")))
        status = case.get("status")
        tag = {"failed": "failure", "error": "error", "skipped": "skipped"}.get(status)
        if tag is not None:
            ET.SubElement(node, tag)
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def _junit_counts(path):
    path = Path(path)
    result = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "cases": []}
    if not path.is_file():
        return result
    root = ET.parse(path).getroot()
    for node in root.iter("testcase"):
        if node.find("failure") is not None:
            status = "failed"
        elif node.find("error") is not None:
            status = "error"
        elif node.find("skipped") is not None:
            status = "skipped"
        else:
            status = "passed"
        case = {"classname": node.get("classname", ""), "name": node.get("name", ""), "status": status}
        result["cases"].append(case)
        key = "errors" if status == "error" else status
        result[key] = result.get(key, 0) + 1
    result["total"] = len(result["cases"])
    return result


def _case_gate(case):
    module = case.get("classname", "").split(".")[-1]
    if module == "test_multiroute_cli":
        return "M01"
    if module == "test_multiroute_scheduler":
        return "M02"
    if module == "test_multiroute_budget":
        return "M05"
    if module in {"test_multiroute_evidence", "test_multiroute_auth", "test_multiroute_history",
                  "test_multiroute_adapter", "test_multiroute_audit"}:
        return "M07"
    if module in {"test_multiroute_acceptance", "test_multiroute_acceptance_script"}:
        return "M06"
    if module == "test_multiroute_core":
        name = case.get("name", "").lower()
        recovery = ("jsonl", "stale_index", "preexisting_partial", "partial_group_creation",
                    "concurrent_group_creation", "concurrent_creator", "candidate_written_before_index",
                    "open_serializes_orphan", "initial_snapshot_file")
        return "M04" if any(token in name for token in recovery) else "M03"
    return None


def _case_gate_status(cases, label):
    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for case in cases:
        status = case.get("status")
        if status in counts:
            counts[status] += 1
    if counts["failed"] or counts["error"]:
        status = "failed"
    elif counts["passed"] == 0:
        status = "not_run" if counts["skipped"] else "failed"
    elif counts["skipped"]:
        status = "passed_with_skip"
    else:
        status = "passed"
    evidence = (f"{label}: {counts['passed']} passed, {counts['skipped']} skipped, "
                f"{counts['failed']} failed, {counts['error']} errors.")
    return {"status": status, "evidence": evidence, "counts": counts}


def _derive_gates(args, report):
    test = report["tests"].get("multiroute")
    cases = test.get("cases", []) if isinstance(test, dict) else []
    grouped = {gate: [] for gate in ("M01", "M02", "M03", "M04", "M05", "M06", "M07")}
    unmapped_failed = False
    for case in cases:
        gate = _case_gate(case)
        if gate is None:
            unmapped_failed |= case.get("status") in {"failed", "error"}
        else:
            grouped[gate].append(case)
    if args.skip_tests or not isinstance(test, dict):
        gates = {gate: {"status": "not_run", "evidence": f"{gate} tests were not run."}
                 for gate in grouped}
    else:
        exit_code = test.get("exit_code")
        failed = test.get("failed", 0)
        failures = test.get("failures", 0)
        errors = test.get("errors", 0)
        skipped = test.get("skipped", 0)
        summary_counts = (test.get("passed", 0), failed, failures, errors, skipped)
        summary_valid = all(type(value) is int and value >= 0 for value in summary_counts)
        if (not summary_valid or type(exit_code) is not int or exit_code != 0
                or failed != 0 or failures != 0 or errors != 0):
            evidence = (f"Multiroute pytest failed or returned invalid evidence: exit_code={exit_code}, "
                        f"failed={failed}, failures={failures}, errors={errors}.")
            gates = {gate: {"status": "failed", "evidence": evidence} for gate in grouped}
        else:
            gates = {gate: _case_gate_status(items, gate) for gate, items in grouped.items()}
            if unmapped_failed:
                for gate in gates:
                    gates[gate] = {"status": "failed", "evidence": "Unmapped pytest failure invalidates test gates."}
            case_skips = sum(case.get("status") == "skipped" for case in cases)
            if skipped > case_skips:
                for gate, item in gates.items():
                    if item["status"] == "passed":
                        item["status"] = "passed_with_skip"
                        item["evidence"] += (f" Multiroute pytest reported {skipped - case_skips} "
                                             "additional skipped test(s) without gate attribution.")

    demos = list(report["public_demos"].values())
    if not demos:
        demo_gate = {"status": "not_run", "evidence": "Public demos were not run."}
    elif any(item.get("status") != "passed" for item in demos):
        demo_gate = {"status": "failed", "evidence": "At least one isolated public demo failed."}
    elif args.skip_tests:
        demo_gate = {"status": "passed", "evidence": "Both isolated public demos passed; pytest was skipped."}
    elif gates["M06"]["status"] == "passed":
        demo_gate = {"status": "passed", "evidence": "Both isolated public demos and M06 pytest cases passed."}
    elif gates["M06"]["status"] == "passed_with_skip":
        demo_gate = {"status": "passed_with_skip", "evidence": "Public demos passed; M06 pytest cases included skips."}
    else:
        demo_gate = {"status": gates["M06"]["status"], "evidence": gates["M06"]["evidence"]}
    gates["M06"] = demo_gate

    legacy = report["tests"].get("legacy_windows_safe")
    if args.skip_legacy or legacy is None:
        legacy_gate = {"status": "not_run", "evidence": "Windows safe legacy suite was not run."}
    else:
        run = legacy.get("run", 0)
        skipped = legacy.get("skipped", 0)
        failures = legacy.get("failures", 0)
        errors = legacy.get("errors", 0)
        executed = run - skipped
        if (legacy.get("exit_code") != 0 or legacy.get("success") is not True
                or failures != 0 or errors != 0 or run <= 0):
            legacy_gate = {"status": "failed", "evidence": "Windows safe legacy suite failed or executed no tests."}
        elif executed <= 0:
            legacy_gate = {"status": "not_run", "evidence": f"Windows safe suite: 0 executed, {skipped} skipped."}
        elif skipped:
            legacy_gate = {"status": "passed_with_skips",
                           "evidence": f"Windows safe suite: {executed} executed, {skipped} skipped."}
        else:
            legacy_gate = {"status": "passed",
                           "evidence": f"Windows safe suite: {executed} executed, 0 skipped."}
    gates["M08"] = legacy_gate
    return {key: gates[key] for key in ("M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08")}


def _overall_status(report):
    history_ok = report.get("history") is None or all(report["history"].get("checks", {}).values())
    gates_ok = all(gate.get("status") == "passed" for gate in report.get("gates", {}).values())
    actions = report.get("external_actions", {}).get("counters", {})
    actions_ok = all(actions.get(name, 0) == 0 for name in (
        "real_requests", "real_worker_starts", "formal_verifications", "final_reviews",
        "formal_publications", "network_requests", "process_starts", "verification_service_starts"))
    return "passed" if history_ok and gates_ok and actions_ok else "incomplete"


def _history_manifest(history_root):
    rows = []
    for path in sorted(history_root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            raw = read_bytes_no_follow(path, root=history_root)
            rows.append((path.relative_to(history_root).as_posix(), hashlib.sha256(raw).hexdigest()))
    return rows


def _inspect_report_validation(history_root):
    history_root = Path(history_root)
    validations = sorted(history_root.rglob("REPORT_VALIDATION.json"))
    if not validations:
        return {"status": "not_found", "passed": False, "files": []}
    files = []
    for validation_path in validations:
        item: dict = {"validation": validation_path.relative_to(history_root).as_posix()}
        try:
            payload = json.loads(read_bytes_no_follow(validation_path, root=history_root).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("validation must be an object")
            expected_sha = payload.get("report_sha256")
            expected_bytes = payload.get("report_bytes")
            report_path = payload.get("report_path")
            if not isinstance(report_path, str):
                candidates = sorted(path for path in validation_path.parent.glob("*REPORT*.md") if path.is_file())
                if not candidates:
                    raise ValueError("report file is missing")
                report_path = str(candidates[0])
            report_path = Path(report_path)
            if not report_path.is_absolute():
                report_path = validation_path.parent / report_path
            raw = read_bytes_no_follow(report_path, root=history_root)
            checks = payload.get("report_checks")
            status_ok = (payload.get("passed") is True and isinstance(checks, dict) and bool(checks)
                         and all(value is True for value in checks.values()))
            hash_ok = (isinstance(expected_sha, str) and type(expected_bytes) is int
                       and hashlib.sha256(raw).hexdigest() == expected_sha and len(raw) == expected_bytes)
            item.update({
                "report": report_path.resolve().relative_to(history_root.resolve()).as_posix(),
                "expected_sha256": expected_sha,
                "actual_sha256": hashlib.sha256(raw).hexdigest(),
                "expected_bytes": expected_bytes,
                "actual_bytes": len(raw),
                "hash_matches": hash_ok,
                "status": "passed" if status_ok and hash_ok else "failed" if not status_ok else "mismatch",
            })
        except (OSError, UnicodeError, ValueError, PathConfinementError) as exc:
            item.update({"status": "invalid", "error": str(exc)})
        files.append(item)
    passed = bool(files) and all(item["status"] == "passed" for item in files)
    if passed:
        status = "passed"
    elif any(item["status"] == "mismatch" for item in files):
        status = "mismatch"
    else:
        status = "failed"
    return {"status": status, "passed": passed, "files": files}


def _apply_audit(report, audit):
    snapshot = audit.snapshot()
    report["external_actions"] = snapshot
    for field in _COUNTER_FIELDS:
        report[field] = snapshot["counters"][field]
    return snapshot


def _merge_audit(target, source):
    for action, count in source.snapshot()["counters"].items():
        if count:
            target.record(action, count)


def _demo_with_audit(demo_root, approve, audit):
    report_path = Path(demo_root) / "acceptance_report.json"
    try:
        with external_action_sentinel(audit):
            demo = run_public_demo(demo_root, approve=approve)
    except Exception as exc:
        demo = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    else:
        if not isinstance(demo, dict):
            demo = {"status": "failed", "error": "Public demo returned a non-object report."}
        elif demo.get("status") != "passed":
            demo = dict(demo)
            demo["status"] = "failed"
            demo.setdefault("error", "Public demo did not pass.")
        else:
            safety_checks = demo.get("safety_checks")
            if (not isinstance(safety_checks, dict) or not safety_checks
                    or any(value is not True for value in safety_checks.values())):
                demo = dict(demo)
                demo["status"] = "failed"
                demo["error"] = "Public demo safety checks failed or were missing."
    if any(audit.snapshot()["counters"].values()):
        demo = dict(demo)
        demo["status"] = "failed"
        external_error = "Public demo attempted a forbidden external action."
        demo["error"] = f"{demo.get('error', '')} {external_error}".strip()
    _apply_audit(demo, audit)
    atomic_json(report_path, demo)
    return demo


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="offline_runs/multiroute_acceptance")
    parser.add_argument("--history-root")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-legacy", action="store_true")
    parser.add_argument("--attestation-key-file")
    args = parser.parse_args(argv)
    if os.environ.get("RETHLAS_ALLOW_REAL_WORKER_TESTS") is not None:
        print("refusing: RETHLAS_ALLOW_REAL_WORKER_TESTS must be unset", file=sys.stderr)
        return 2
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    if args.history_root:
        history_root = Path(args.history_root).resolve()
        if output.is_relative_to(history_root) or history_root.is_relative_to(output):
            print("refusing: acceptance output and history root must not overlap", file=sys.stderr)
            return 2
    output.mkdir(parents=True, exist_ok=True)
    audit = ExternalActionAudit()
    report = {"schema": 1, "tests": {}, "public_demos": {}, "history": None,
              "notes": ["Offline evidence only; live throughput, concurrency and proof quality remain unverified.",
                        "Private-history legacy cases are skipped in a clean checkout, not counted as passes."]}
    _apply_audit(report, audit)
    if not args.skip_tests:
        test_files = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "tests").glob("test_multiroute_*.py"))]
        junit_path = output / "multiroute_junit.xml"
        run = _run([sys.executable, "-m", "pytest", *test_files, "-q", "--junitxml", str(junit_path)],
                   output / "multiroute_tests.log", junit_path)
        counts = _junit_counts(junit_path) if junit_path.is_file() else {**_pytest_counts(run.stdout), "cases": []}
        report["tests"]["multiroute"] = {"exit_code": run.returncode, **counts}
    if not args.skip_legacy:
        run = _run([sys.executable, "scripts/run_windows_safe_tests.py"], output / "legacy_tests.log")
        summary_path = ROOT / "offline_runs/test_windows_full_summary.json"
        try:
            legacy = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            legacy = {"run": 0, "skipped": 0, "failures": 0, "errors": 0,
                      "success": False, "error": str(exc)}
        report["tests"]["legacy_windows_safe"] = {"exit_code": run.returncode, **legacy}
    for approve in (False, True):
        name = "approved" if approve else "pure_explore"
        demo_root = output / name
        if demo_root.parent != output or demo_root.name not in {"pure_explore", "approved"}:
            raise ValueError("unsafe demo output path")
        if demo_root.exists():
            shutil.rmtree(demo_root)
        demo_audit = ExternalActionAudit()
        report["public_demos"][name] = _demo_with_audit(demo_root, approve, demo_audit)
        _merge_audit(audit, demo_audit)
    if args.history_root:
        history_root = Path(args.history_root).resolve()
        before = _history_manifest(history_root)
        runs = {problem: replay_run(history_root, problem, run) for problem, run in SELECTIONS.items()}
        ids = [f"V{major}_{minor:02d}" for major in range(1, 7) for minor in range(1, 5)]
        # The requested historical interval is V1_04 through V6_01 inclusive.
        ids = [x for x in ids if (1, 4) <= (int(x[1]), int(x.split("_")[1])) <= (6, 1)]
        evidence = scan_history_evidence(history_root / "lemma_library", ids)
        report_validation = _inspect_report_validation(history_root)
        after = _history_manifest(history_root)
        expected = {"paper_V6_02": 5, "paper_V5_03": 3, "paper_V4_03": 14,
                    "paper_V4_04": 4, "paper_V6_04": 22}
        checks = {
            "call_counts_match": all(runs[problem]["calls"]["total"] == count
                                     for problem, count in expected.items() if problem in runs),
            "total_48": sum(item["calls"]["total"] for item in runs.values()) == 48,
            "gpt_zero": all(item["gpt_calls"] == 0 for item in runs.values()),
            "no_original_problem_solved": all(item["proof_solution_count"] == 0 for item in runs.values()),
            "v4_03_selected_cycle_2_zero_new": ("paper_V4_03" in runs
                and runs["paper_V4_03"]["selected_cycle"] == 2 and runs["paper_V4_03"]["calls"]["new"] == 0),
            "v6_04_chain_20_plus_2": ("paper_V6_04" in runs
                and runs["paper_V6_04"]["calls"]["inherited"] == 20 and runs["paper_V6_04"]["calls"]["new"] == 2),
            "no_eligible_historical_evidence": evidence["eligible"] == [],
            "report_validation_current": report_validation["passed"] is True,
            "protected_history_unchanged": before == after,
        }
        gaps: list[object] = ["48 counts selected-source-chain call attempts after deduplication, not a complete physical lineage."]
        for problem, item in runs.items():
            gaps.extend({"problem_id": problem, **gap} for gap in item["evidence_gaps"])
        if not report_validation["passed"]:
            gaps.append({"code": "report_validation_not_current", "status": report_validation["status"]})
        report["history"] = {
            "runs": runs, "evidence": evidence, "checks": checks,
            "protected_file_count": len(before),
            "protected_manifest_sha256": hashlib.sha256(json.dumps(before).encode()).hexdigest(),
            "physical_request_ids_available": any(item["calls"]["physical_ids_available"] for item in runs.values()),
            "report_validation": report_validation,
            "evidence_gaps": gaps,
            "audit_complete": not gaps,
            "note": "Replay request IDs are explicit run+ordinal surrogates; visible physical IDs are reported separately.",
        }
        if args.attestation_key_file:
            try:
                key = Path(args.attestation_key_file).read_bytes().strip()
                signed = sign_history_attestation(history_root / "lemma_library", key, ids)
                atomic_json(output / "history_attestation.json", signed)
                checks["attestation_generated"] = True
                report["history"]["attestation"] = "history_attestation.json"
            except (OSError, ValueError, RuntimeError) as exc:
                checks["attestation_generated"] = False
                report["history"]["evidence_gaps"].append(
                    {"code": "attestation_generation_failed", "error": str(exc)})
                report["history"]["audit_complete"] = False
    _apply_audit(report, audit)
    report["gates"] = _derive_gates(args, report)
    report["status"] = _overall_status(report)
    atomic_json(output / "acceptance_summary.json", report)
    lines = ["# 多路线离线验收摘要", "", f"状态：`{report['status']}`", "",
             "真实新请求 / Worker 启动 / 正式验证 / 终审 / 证明发布："
             + " / ".join(str(report[name]) for name in _COUNTER_FIELDS) + "。", "",
             "| 验收 | 状态 | 证据 |", "| --- | --- | --- |"]
    lines += [f"| {key} | {value['status']} | {value['evidence']} |" for key, value in report["gates"].items()]
    if report["history"]:
        lines += ["", "## 历史回放", ""]
        failed_checks = sorted(name for name, ok in report["history"]["checks"].items() if not ok)
        if failed_checks:
            lines += ["历史检查失败：" + "、".join(failed_checks) + "。未输出预期计数作为通过证据。"]
        else:
            counts = "、".join(f"{problem}={item['calls']['total']}" for problem, item in report["history"]["runs"].items())
            lines += [f"按选定来源链调用尝试去重：{counts}，总计 {sum(item['calls']['total'] for item in report['history']['runs'].values())}。",
                      "原题解决数：" + "/".join(str(item["proof_solution_count"]) for item in report["history"]["runs"].values()) + "。",
                      "48 是调用尝试去重计数，不是完整物理请求谱系；缺口已逐项记录。"]
        if not report["history"]["audit_complete"]:
            lines += ["历史审计不完整：存在 source_run_id、物理 request_id、未链接运行或报告校验缺口。"]
    lines += ["", "## 限制", "", *[f"- {item}" for item in report["notes"]], ""]
    (output / "ACCEPTANCE.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(output),
                      "real_requests": report["real_requests"]}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

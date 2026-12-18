import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PATH_VARIABLES = (
    "RETHLAS_CODEX_BIN",
    "RETHLAS_GENERATION_ROOT",
    "RETHLAS_VERIFICATION_ROOT",
    "RETHLAS_QUOTA_SCRIPT",
    "RETHLAS_VERIFIED_RESULTS_ROOT",
)


def test_acceptance_script_skips_are_incomplete_and_repeatable(tmp_path):
    command = [sys.executable, str(ROOT / "scripts/run_multiroute_acceptance.py"),
               "--skip-tests", "--skip-legacy", "--output-dir", str(tmp_path / "acceptance")]
    env = dict(os.environ)
    for name in RUNTIME_PATH_VARIABLES:
        env.pop(name, None)
    first = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
    second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
    assert first.returncode == 2, first.stdout + first.stderr
    assert second.returncode == 2, second.stdout + second.stderr
    summary = json.loads((tmp_path / "acceptance" / "acceptance_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "incomplete"
    assert summary["gates"]["M01"]["status"] == "not_run"
    assert summary["gates"]["M02"]["status"] == "not_run"
    assert summary["gates"]["M06"]["status"] == "passed"
    assert summary["gates"]["M08"]["status"] == "not_run"
    markdown = (tmp_path / "acceptance" / "ACCEPTANCE.md").read_text(encoding="utf-8")
    assert "状态：`incomplete`" in markdown
    assert "状态：`passed`" not in markdown


def test_acceptance_rejects_output_inside_history_without_changing_it(tmp_path):
    history = tmp_path / "history"
    history.mkdir()
    sentinel = history / "sentinel.txt"
    sentinel.write_text("protected", encoding="utf-8")
    output = history / "acceptance"
    command = [sys.executable, str(ROOT / "scripts/run_multiroute_acceptance.py"),
               "--skip-tests", "--skip-legacy", "--history-root", str(history),
               "--output-dir", str(output)]
    env = dict(os.environ)
    for name in RUNTIME_PATH_VARIABLES:
        env.pop(name, None)
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
    assert run.returncode == 2, run.stdout + run.stderr
    assert not output.exists()
    assert sentinel.read_text(encoding="utf-8") == "protected"
    assert "must not overlap" in run.stderr


@pytest.mark.parametrize("layout", ["history_inside_output", "same_path", "resolved_alias"])
def test_acceptance_rejects_history_output_overlap_before_cleanup(tmp_path, layout):
    if layout == "history_inside_output":
        history = tmp_path / "pure_explore"
        output = tmp_path
    else:
        history = tmp_path / "history"
        output = history if layout == "same_path" else tmp_path
    history.mkdir()
    sentinel = history / "PROTECTED_HISTORY_SENTINEL"
    sentinel.write_bytes(b"protected history\x00bytes")
    nested = history / "nested"
    nested.mkdir()
    (nested / "record.json").write_bytes(b'{"protected": true}\n')
    if layout == "history_inside_output":
        output_arg = output
    elif layout == "same_path":
        output_arg = output
    else:
        output_arg = history.parent / "nested" / ".."
    command = [sys.executable, str(ROOT / "scripts/run_multiroute_acceptance.py"),
               "--skip-tests", "--skip-legacy", "--history-root", str(history),
               "--output-dir", str(output_arg)]
    env = dict(os.environ)
    for name in RUNTIME_PATH_VARIABLES:
        env.pop(name, None)
    before = {path.relative_to(tmp_path).as_posix(): path.read_bytes()
              for path in tmp_path.rglob("*") if path.is_file()}

    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)

    after = {path.relative_to(tmp_path).as_posix(): path.read_bytes()
             for path in tmp_path.rglob("*") if path.is_file()}
    assert run.returncode == 2, run.stdout + run.stderr
    assert "must not overlap" in run.stderr
    assert sentinel.read_bytes() == b"protected history\x00bytes"
    assert after == before
    assert len(after) == 2


def test_acceptance_allows_isolated_history_and_output_directories(tmp_path):
    from scripts.run_multiroute_acceptance import SELECTIONS
    from test_multiroute_history import finalized

    history = tmp_path / "history"
    (history / "lemma_library").mkdir(parents=True)
    for problem, run in SELECTIONS.items():
        finalized(history, problem, run, calls=1)
    sentinel = history / "PROTECTED_HISTORY_SENTINEL"
    sentinel.write_bytes(b"protected history\x00bytes")
    before = {path.relative_to(history).as_posix(): path.read_bytes()
              for path in history.rglob("*") if path.is_file()}
    output = tmp_path / "acceptance"
    command = [sys.executable, str(ROOT / "scripts/run_multiroute_acceptance.py"),
               "--skip-tests", "--skip-legacy", "--history-root", str(history),
               "--output-dir", str(output)]
    env = dict(os.environ)
    for name in RUNTIME_PATH_VARIABLES:
        env.pop(name, None)

    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)

    after = {path.relative_to(history).as_posix(): path.read_bytes()
             for path in history.rglob("*") if path.is_file()}
    assert run.returncode == 2, run.stdout + run.stderr
    assert "must not overlap" not in run.stderr
    assert sentinel.read_bytes() == b"protected history\x00bytes"
    assert after == before
    assert len(after) == len(before)
    assert (output / "acceptance_summary.json").is_file()


def test_false_history_checks_are_incomplete_and_do_not_print_expected_counts(tmp_path):
    from scripts.run_multiroute_acceptance import SELECTIONS
    from test_multiroute_history import finalized

    history = tmp_path / "history"
    (history / "lemma_library").mkdir(parents=True)
    for problem, run in SELECTIONS.items():
        finalized(history, problem, run, calls=1)
    output = tmp_path / "acceptance"
    command = [sys.executable, str(ROOT / "scripts/run_multiroute_acceptance.py"),
               "--skip-tests", "--skip-legacy", "--history-root", str(history),
               "--output-dir", str(output)]
    env = dict(os.environ)
    for name in RUNTIME_PATH_VARIABLES:
        env.pop(name, None)
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
    assert run.returncode == 2, run.stdout + run.stderr
    summary = json.loads((output / "acceptance_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "incomplete"
    assert summary["history"]["checks"]["total_48"] is False
    assert summary["gates"]["M08"]["status"] == "not_run"
    markdown = (output / "ACCEPTANCE.md").read_text(encoding="utf-8")
    assert "历史检查失败" in markdown or "Historical checks failed" in markdown
    assert "V6_02=5" not in markdown
    assert "总计 48" not in markdown


def test_history_manifest_covers_nested_reports_and_validation(tmp_path):
    from scripts.run_multiroute_acceptance import _history_manifest

    run = tmp_path / "runs" / "P" / "auto_a"
    reports = run / "verification_reports"
    reports.mkdir(parents=True)
    (reports / "actual_1.json").write_text("{}", encoding="utf-8")
    (tmp_path / "REPORT.md").write_text("report", encoding="utf-8")
    (tmp_path / "REPORT_VALIDATION.json").write_text("{}", encoding="utf-8")
    before = _history_manifest(tmp_path)
    assert any(row[0] == "runs/P/auto_a/verification_reports/actual_1.json" for row in before)
    assert any(row[0] == "REPORT.md" for row in before)
    assert any(row[0] == "REPORT_VALIDATION.json" for row in before)
    (reports / "actual_1.json").write_text('{"tampered": true}', encoding="utf-8")
    assert _history_manifest(tmp_path) != before


def test_report_validation_detects_bytes_hash_and_status_mismatch(tmp_path):
    from scripts.run_multiroute_acceptance import _inspect_report_validation

    report = tmp_path / "REPORT.md"
    report.write_text("current report\n", encoding="utf-8")
    raw = report.read_bytes()
    validation = {
        "passed": True,
        "report_checks": {"pending_review_disclaimer": True},
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "report_bytes": len(raw),
    }
    validation_path = tmp_path / "REPORT_VALIDATION.json"
    validation_path.write_text(json.dumps(validation), encoding="utf-8")
    assert _inspect_report_validation(tmp_path)["status"] == "passed"

    report.write_text("tampered report\n", encoding="utf-8")
    assert _inspect_report_validation(tmp_path)["status"] == "mismatch"

    report.write_bytes(raw)
    validation["passed"] = False
    validation_path.write_text(json.dumps(validation), encoding="utf-8")
    assert _inspect_report_validation(tmp_path)["status"] == "failed"


def test_report_validation_relative_path_uses_validation_directory(tmp_path):
    from scripts.run_multiroute_acceptance import _inspect_report_validation

    history = tmp_path / "history"
    batch = history / "runs" / "batch"
    batch.mkdir(parents=True)
    report = batch / "REPORT.md"
    report.write_text("batch report\n", encoding="utf-8")
    (history / "REPORT.md").write_text("root decoy\n", encoding="utf-8")
    raw = report.read_bytes()
    validation = {
        "passed": True,
        "report_checks": {"pending_review_disclaimer": True},
        "report_path": "REPORT.md",
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "report_bytes": len(raw),
    }
    (batch / "REPORT_VALIDATION.json").write_text(json.dumps(validation), encoding="utf-8")

    result = _inspect_report_validation(history)

    assert result["status"] == "passed"
    assert result["files"][0]["report"] == "runs/batch/REPORT.md"


def _write_report_validation(path, report_path, raw):
    path.write_text(json.dumps({
        "passed": True,
        "report_checks": {"pending_review_disclaimer": True},
        "report_path": report_path,
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "report_bytes": len(raw),
    }), encoding="utf-8")


def test_report_validation_rejects_relative_escape(tmp_path):
    from scripts.run_multiroute_acceptance import _inspect_report_validation

    history = tmp_path / "history"
    batch = history / "runs" / "batch"
    batch.mkdir(parents=True)
    outside = tmp_path / "outside.md"
    outside.write_text("outside\n", encoding="utf-8")
    _write_report_validation(batch / "REPORT_VALIDATION.json", "../../../outside.md", outside.read_bytes())

    result = _inspect_report_validation(history)

    assert result["status"] == "failed"
    assert result["files"][0]["status"] == "invalid"
    assert "escapes trusted root" in result["files"][0]["error"]


def test_report_validation_rejects_hardlinked_report(tmp_path):
    from scripts.run_multiroute_acceptance import _inspect_report_validation

    history = tmp_path / "history"
    batch = history / "runs" / "batch"
    batch.mkdir(parents=True)
    report = batch / "REPORT.md"
    report.write_text("report\n", encoding="utf-8")
    linked = batch / "REPORT_LINK.md"
    try:
        os.link(report, linked)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"hardlink unavailable: {exc}")
    _write_report_validation(batch / "REPORT_VALIDATION.json", "REPORT_LINK.md", report.read_bytes())

    result = _inspect_report_validation(history)

    assert result["status"] == "failed"
    assert result["files"][0]["status"] == "invalid"
    assert "hardlinked" in result["files"][0]["error"]


def test_report_validation_rejects_symlinked_report(tmp_path):
    from scripts.run_multiroute_acceptance import _inspect_report_validation

    history = tmp_path / "history"
    batch = history / "runs" / "batch"
    batch.mkdir(parents=True)
    report = batch / "REPORT.md"
    report.write_text("report\n", encoding="utf-8")
    linked = batch / "REPORT_LINK.md"
    try:
        os.symlink(report, linked)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink unavailable: {exc}")
    _write_report_validation(batch / "REPORT_VALIDATION.json", "REPORT_LINK.md", report.read_bytes())

    result = _inspect_report_validation(history)

    assert result["status"] == "failed"
    assert result["files"][0]["status"] == "invalid"
    assert "link" in result["files"][0]["error"].lower()


def test_gates_use_junit_cases_and_never_promote_skips(tmp_path):
    from scripts.run_multiroute_acceptance import _derive_gates, _overall_status, _write_junit

    junit = tmp_path / "junit.xml"
    _write_junit(junit, [
        {"classname": "tests.test_multiroute_cli", "name": "test_ok", "status": "passed"},
        {"classname": "tests.test_multiroute_cli", "name": "test_skip", "status": "skipped"},
        {"classname": "tests.test_multiroute_scheduler", "name": "test_ok", "status": "passed"},
        {"classname": "tests.test_multiroute_budget", "name": "test_skip", "status": "skipped"},
    ])
    from scripts.run_multiroute_acceptance import _junit_counts
    counts = _junit_counts(junit)
    report = {
        "tests": {"multiroute": {"exit_code": 0, **counts},
                  "legacy_windows_safe": {"exit_code": 0, "success": True, "run": 2,
                                          "skipped": 2, "failures": 0, "errors": 0}},
        "public_demos": {"approved": {"status": "passed"}},
    }
    gates = _derive_gates(type("Args", (), {"skip_tests": False, "skip_legacy": False})(), report)
    assert gates["M01"]["status"] == "passed_with_skip"
    assert gates["M02"]["status"] == "passed"
    assert gates["M05"]["status"] == "not_run"
    assert gates["M08"]["status"] == "not_run"
    report["gates"] = gates
    assert _overall_status(report) == "incomplete"


def test_acceptance_counters_come_from_runtime_sentinel(tmp_path, monkeypatch, capsys):
    import scripts.run_multiroute_acceptance as acceptance
    from rethlas_step5.protocol import Step5Client

    def external_demo(root, approve=False):
        Step5Client.__new__(Step5Client).request([])

    monkeypatch.setattr(acceptance, "run_public_demo", external_demo)
    output = tmp_path / "acceptance"
    assert acceptance.main(["--skip-tests", "--skip-legacy", "--output-dir", str(output)]) == 2
    summary = json.loads((output / "acceptance_summary.json").read_text(encoding="utf-8"))
    assert summary["real_requests"] == 2
    assert summary["external_actions"]["counters"]["real_requests"] == 2
    assert summary["gates"]["M06"]["status"] == "failed"
    assert "均为 **0**" not in (output / "ACCEPTANCE.md").read_text(encoding="utf-8")
    capsys.readouterr()


@pytest.mark.parametrize("action", [
    "real_requests", "real_worker_starts", "formal_verifications", "final_reviews",
    "formal_publications", "network_requests", "process_starts", "verification_service_starts",
])
def test_acceptance_final_audit_fails_closed_before_status(tmp_path, monkeypatch, capsys, action):
    import socket
    import subprocess

    import scripts.run_multiroute_acceptance as acceptance
    from rethlas_step5 import codex_client, protocol, verification_service
    from rethlas_step5.multiroute_audit import ExternalActionBlocked

    probes = {
        "real_requests": lambda: protocol.Step5Client.__new__(protocol.Step5Client).request([]),
        "real_worker_starts": lambda: protocol.WorkerClient(),
        "formal_verifications": lambda: object.__new__(protocol.WorkerClient).verify_proof("statement", "proof"),
        "final_reviews": lambda: object.__new__(codex_client.CodexClient).run("prompt", tmp_path),
        "formal_publications": lambda: object.__new__(protocol.WorkerClient).publish_verified(
            "problem", {}, "proof-sha", "report-id"),
        "network_requests": lambda: socket.socket(),
        "process_starts": lambda: subprocess.Popen(["probe"]),
        "verification_service_starts": lambda: object.__new__(verification_service.VerificationService).start(),
    }

    def external_demo(root, approve=False):
        try:
            probes[action]()
        except ExternalActionBlocked:
            pass
        return {"status": "passed", "safety_checks": {"probe": True}}

    monkeypatch.setattr(acceptance, "run_public_demo", external_demo)
    gates = {gate: {"status": "passed", "evidence": "probe gate passed"}
             for gate in ("M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08")}
    monkeypatch.setattr(acceptance, "_derive_gates", lambda args, report: gates)
    output = tmp_path / "acceptance"

    assert acceptance.main(["--skip-tests", "--skip-legacy", "--output-dir", str(output)]) == 2
    summary = json.loads((output / "acceptance_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "incomplete"
    assert summary["external_actions"]["counters"][action] == 2
    assert sum(summary["external_actions"]["counters"].values()) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "incomplete"


@pytest.mark.parametrize(("override", "expected"), [
    ({"exit_code": 1}, "failed"),
    ({"failed": 1}, "failed"),
    ({"failures": 1}, "failed"),
    ({"errors": 1}, "failed"),
    ({"skipped": 1}, "passed_with_skip"),
])
def test_multiroute_pytest_summary_controls_gates(override, expected):
    from scripts.run_multiroute_acceptance import _derive_gates, _overall_status

    cases = [
        {"classname": "tests.test_multiroute_cli", "name": "test_ok", "status": "passed"},
        {"classname": "tests.test_multiroute_scheduler", "name": "test_ok", "status": "passed"},
        {"classname": "tests.test_multiroute_core", "name": "test_ok", "status": "passed"},
        {"classname": "tests.test_multiroute_core", "name": "test_jsonl_recovery", "status": "passed"},
        {"classname": "tests.test_multiroute_budget", "name": "test_ok", "status": "passed"},
        {"classname": "tests.test_multiroute_acceptance", "name": "test_ok", "status": "passed"},
        {"classname": "tests.test_multiroute_audit", "name": "test_ok", "status": "passed"},
    ]
    multiroute = {"exit_code": 0, "passed": 7, "failed": 0, "errors": 0, "skipped": 0, "cases": cases}
    multiroute.update(override)
    report = {
        "tests": {
            "multiroute": multiroute,
            "legacy_windows_safe": {"exit_code": 0, "success": True, "run": 1,
                                    "skipped": 0, "failures": 0, "errors": 0},
        },
        "public_demos": {"pure_explore": {"status": "passed"}, "approved": {"status": "passed"}},
    }
    gates = _derive_gates(type("Args", (), {"skip_tests": False, "skip_legacy": False})(), report)

    assert all(gates[gate]["status"] == expected for gate in ("M01", "M02", "M03", "M04", "M05", "M06", "M07"))
    assert gates["M08"]["status"] == "passed"
    report["gates"] = gates
    assert _overall_status(report) == "incomplete"


def test_demo_exception_never_reuses_stale_passed_report(tmp_path, monkeypatch):
    import scripts.run_multiroute_acceptance as acceptance
    from rethlas_step5.multiroute_audit import ExternalActionAudit

    demo_root = tmp_path / "demo"
    demo_root.mkdir()
    (demo_root / "acceptance_report.json").write_text(
        json.dumps({"status": "passed", "stale": True}), encoding="utf-8")

    def broken_demo(root, approve=False):
        (root / "acceptance_report.json").write_text(
            json.dumps({"status": "passed", "stale": True}), encoding="utf-8")
        raise RuntimeError("demo boom")

    monkeypatch.setattr(acceptance, "run_public_demo", broken_demo)
    demo = acceptance._demo_with_audit(demo_root, False, ExternalActionAudit())

    assert demo["status"] == "failed"
    assert "RuntimeError: demo boom" in demo["error"]
    assert "stale" not in demo
    saved = json.loads((demo_root / "acceptance_report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert saved["error"] == demo["error"]


@pytest.mark.parametrize("payload", [
    {"status": "passed", "safety_checks": {"ok": False}},
    {"status": "passed", "safety_checks": {"ok": "true"}},
    {"status": "passed", "safety_checks": {"ok": 1}},
    {"status": "passed", "safety_checks": {}},
    {"status": "passed", "safety_checks": []},
    {"status": "passed"},
])
def test_demo_with_audit_fails_closed_on_safety_checks(tmp_path, monkeypatch, payload):
    import scripts.run_multiroute_acceptance as acceptance
    from rethlas_step5.multiroute_audit import ExternalActionAudit

    monkeypatch.setattr(acceptance, "run_public_demo", lambda root, approve=False: dict(payload))
    demo = acceptance._demo_with_audit(tmp_path / "demo", False, ExternalActionAudit())

    assert demo["status"] == "failed"
    assert "safety" in demo["error"].lower()


def test_demo_with_audit_marks_caught_external_action_failed(tmp_path, monkeypatch):
    import scripts.run_multiroute_acceptance as acceptance
    from rethlas_step5.multiroute_audit import ExternalActionAudit, ExternalActionBlocked
    from rethlas_step5.protocol import Step5Client

    def external_demo(root, approve=False):
        try:
            Step5Client.__new__(Step5Client).request([])
        except ExternalActionBlocked:
            pass
        return {"status": "passed", "safety_checks": {"ok": True}}

    monkeypatch.setattr(acceptance, "run_public_demo", external_demo)
    demo = acceptance._demo_with_audit(tmp_path / "demo", False, ExternalActionAudit())

    assert demo["status"] == "failed"
    actions = demo["external_actions"]
    assert isinstance(actions, dict)
    assert actions["counters"]["real_requests"] == 1
    assert "external action" in demo["error"].lower()

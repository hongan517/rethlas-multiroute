import io
import json
import subprocess
import sys
from pathlib import Path

from scripts import read_joint_quota as probe
from scripts import run_joint_rerun as cli


class FakeProcess:
    def __init__(self, responses, errors=""):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("\n".join(json.dumps(r) for r in responses))
        self.stderr = io.StringIO(errors)
        self.writes = None

    def poll(self):
        self.writes = self.stdin.getvalue()
        return 0


def test_read_only_probe_only_calls_rate_limits(monkeypatch):
    window = {"usedPercent": 79, "windowDurationMins": 300, "resetsAt": 1797703200}
    rpc = {"rateLimitsByLimitId": {"codex": {"limitId": "codex",
           "primary": window, "secondary": {**window, "windowDurationMins": 10080}}},
           "accountId": "private-test-id", "ordinaryUsageAllowed": True}
    fake = FakeProcess([{"id": 1, "result": {}}, {"id": 2, "result": rpc}])
    calls = []
    def popen(args, **kwargs):
        calls.append(args)
        return fake
    monkeypatch.setattr(probe.subprocess, "Popen", popen)
    result = probe.read_quota(sys.executable)
    assert calls == [[sys.executable, "app-server", "--stdio"]]
    assert result["probe_status"] == "response_received"
    assert result["rateLimits"]["buckets"][0]["primary"]["remainingPercent"] == 21
    assert "private-test-id" not in json.dumps(result)
    methods = [json.loads(line)["method"] for line in fake.writes.splitlines()]
    assert methods == ["initialize", "initialized", "account/rateLimits/read"]
    assert "observation" not in result
    diagnostic, sample = cli.quota_diagnostic(result, "codex", probe.utc_now())
    assert diagnostic["status"] == "source_timestamp_missing"
    assert sample == {}


def test_initialization_permission_failure_is_specific(monkeypatch):
    fake = FakeProcess([], "SQLite: unable to open database file; permission denied; private path")
    monkeypatch.setattr(probe.subprocess, "Popen", lambda *a, **k: fake)
    assert probe.read_quota(sys.executable) == {
        "probe_status": "state_database_access_denied", "stage": "initialize"}


def test_diagnostic_binds_executable_and_reports_target_failure(monkeypatch):
    cfg = {"quota_script": str(cli.ROOT / "scripts/read_joint_quota.py"),
           "quota_probe_kind": "pinned_app_server", "codex_exe": sys.executable}
    calls = []
    def run(args, **kwargs):
        calls.append(args)
        payload = {"probe_status": "state_database_access_denied", "stage": "initialize",
                   "private": "must not escape"}
        return subprocess.CompletedProcess(args, 0, json.dumps(payload).encode(), b"")
    monkeypatch.setattr(cli.subprocess, "run", run)
    diagnostic, sample = cli.diagnose_quota(cfg)
    assert calls[0][-2:] == ["--codex-exe", sys.executable]
    assert diagnostic == {"status": "state_database_access_denied", "stage": "initialize"}
    assert sample == {}
    cfg["quota_script"] = str(Path(sys.executable))
    assert cli.diagnose_quota(cfg)[0]["status"] == "probe_binding_mismatch"
    assert len(calls) == 1

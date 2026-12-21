import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts import hermes_quota_monitor as monitor
from scripts import run_joint_rerun as cli
from rethlas_step5.joint_quota import validate_hermes_monitor_sample


def sample_receipt(now, **changes):
    receipt = {
        "source": "hermes_monitor",
        "batch_id": "joint-20261219",
        "query_id": "query-0001",
        "read_status": "ok",
        "request_started_at": (now - timedelta(milliseconds=200)).isoformat(),
        "response_received_at": now.isoformat(),
        "duration_ms": 200,
        "platform_sample_time_known": False,
        "platform_sample_at": None,
        "codex_exe_sha256": "a" * 64,
        "quota_bucket": "codex",
        "ordinary_usage_allowed": True,
        "primary_window_minutes": 300,
        "weekly_window_minutes": 10080,
        "remaining": 21,
        "primary_reset": (now + timedelta(hours=1)).isoformat(),
        "weekly_remaining": 60,
        "weekly_reset": (now + timedelta(days=6)).isoformat(),
    }
    receipt.update(changes)
    return receipt


def test_monitor_records_fresh_local_query_without_platform_time(monkeypatch):
    started = datetime(2026, 12, 19, 22, 0, tzinfo=timezone.utc)
    received = started + timedelta(milliseconds=250)
    times = iter((started, received))
    clocks = iter((10.0, 10.25))
    monkeypatch.setattr(monitor, "utc_now", lambda: next(times))
    monkeypatch.setattr(monitor.time, "monotonic", lambda: next(clocks))
    raw_window = {
        "remainingPercent": 21,
        "windowDurationMins": 300,
        "resetsAt": (started + timedelta(hours=1)).isoformat(),
    }
    monkeypatch.setattr(monitor, "read_quota", lambda executable: {
        "probe_status": "response_received",
        "rateLimits": {
            "ordinaryUsageAllowed": True,
            "buckets": [{
                "limitId": "codex",
                "primary": raw_window,
                "secondary": {**raw_window, "windowDurationMins": 10080,
                              "resetsAt": (started + timedelta(days=6)).isoformat()},
            }],
        },
        "received_at": received.isoformat(),
        "accountId": "must-not-escape",
    })

    receipt = monitor.query(sys.executable, "joint-20261219")

    assert receipt["source"] == "hermes_monitor"
    assert receipt["batch_id"] == "joint-20261219"
    assert receipt["query_id"]
    assert receipt["read_status"] == "ok"
    assert receipt["request_started_at"] == started.isoformat()
    assert receipt["response_received_at"] == received.isoformat()
    assert receipt["duration_ms"] == 250
    assert receipt["platform_sample_time_known"] is False
    assert receipt["platform_sample_at"] is None
    assert receipt["quota_bucket"] == "codex"
    assert receipt["ordinary_usage_allowed"] is True
    assert receipt["primary_window_minutes"] == 300
    assert receipt["weekly_window_minutes"] == 10080
    assert receipt["remaining"] == 21
    assert receipt["weekly_remaining"] == 21
    assert receipt["codex_exe_sha256"] == hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    assert "must-not-escape" not in json.dumps(receipt)


def test_validator_accepts_fresh_local_query_without_platform_time():
    now = datetime(2026, 12, 19, 22, 0, tzinfo=timezone.utc)
    diagnostic, sample = validate_hermes_monitor_sample(sample_receipt(now), "joint-20261219", now)
    assert diagnostic == {"status": "ok"}
    assert sample["source"] == "hermes_monitor"
    assert sample["observed"] == now.isoformat()
    assert sample["observed_kind"] == "local_query_receipt"
    assert sample["platform_sample_time_known"] is False
    assert sample["remaining"] == 21


def test_validator_rejects_stale_mismatched_unknown_and_elapsed_receipts():
    now = datetime(2026, 12, 19, 22, 0, tzinfo=timezone.utc)
    cases = [
        ({"response_received_at": (now - timedelta(seconds=61)).isoformat(),
          "request_started_at": (now - timedelta(seconds=61.2)).isoformat()}, "quota_receipt_stale"),
        ({"batch_id": "other-batch"}, "batch_mismatch"),
        ({"ordinary_usage_allowed": None}, "quota_source_unverified"),
        ({"weekly_reset": now.isoformat()}, "weekly_reset_invalid_or_elapsed"),
        ({"primary_window_minutes": 60}, "window_invalid"),
        ({"response_received_at": (now + timedelta(seconds=1)).isoformat(),
          "request_started_at": (now + timedelta(milliseconds=800)).isoformat()}, "quota_receipt_from_future"),
    ]
    for changes, expected in cases:
        diagnostic, sample = validate_hermes_monitor_sample(sample_receipt(now, **changes), "joint-20261219", now)
        assert diagnostic["status"] == expected
        assert sample == {}


def test_diagnose_quota_invokes_bound_hermes_monitor(monkeypatch):
    now = datetime(2026, 12, 19, 22, 0, tzinfo=timezone.utc)
    payload = sample_receipt(now, codex_exe_sha256=hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest())
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, json.dumps(payload).encode(), b"")

    monkeypatch.setattr(cli.subprocess, "run", run)
    cfg = {
        "quota_script": str(cli.ROOT / "scripts/hermes_quota_monitor.py"),
        "quota_probe_kind": "hermes_monitor",
        "quota_bucket": "codex",
        "codex_exe": sys.executable,
        "artifact_sha256": {
            "codex_exe": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
            "quota_script": hashlib.sha256((cli.ROOT / "scripts/hermes_quota_monitor.py").read_bytes()).hexdigest(),
        },
    }
    diagnostic, sample = cli.diagnose_quota(cfg, now=lambda: now, batch_id="joint-20261219")
    assert diagnostic == {"status": "ok"}
    assert sample["query_id"] == payload["query_id"]
    assert calls[0][-4:] == ["--codex-exe", sys.executable, "--batch-id", "joint-20261219"]


def test_diagnose_quota_rejects_changed_monitor_binding(monkeypatch):
    cfg = {
        "quota_script": str(cli.ROOT / "scripts/hermes_quota_monitor.py"),
        "quota_probe_kind": "hermes_monitor",
        "quota_bucket": "codex",
        "codex_exe": sys.executable,
        "artifact_sha256": {"quota_script": "0" * 64},
    }
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("probe must not run"))
    diagnostic, sample = cli.diagnose_quota(cfg, batch_id="joint-20261219")
    assert diagnostic == {"status": "probe_binding_mismatch"}
    assert sample == {}


def test_monitor_script_is_directly_executable():
    completed = subprocess.run(
        [sys.executable, str(cli.ROOT / "scripts/hermes_quota_monitor.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

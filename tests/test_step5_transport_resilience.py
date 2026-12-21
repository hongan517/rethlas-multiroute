from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rethlas_step5.protocol import Step5Client, Step5TransportConfig, Step5TransportError
from rethlas_step5.bounded_process import BoundedProcess


def _completed(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")


def test_step5_client_uses_layered_defaults_and_32768_tokens() -> None:
    payload = {
        "ok": True,
        "http_status": 200,
        "model": "step-5",
        "finish_reason": "stop",
        "content": "{}",
    }
    with patch("rethlas_step5.protocol.subprocess.run", return_value=_completed(payload)) as run:
        client = Step5Client(Path("unused.ps1"))
        result = client.request([{"role": "user", "content": "offline"}])

    assert result == payload
    args, kwargs = run.call_args
    command = args[0]
    assert command[command.index("-DefaultMaxTokens") + 1] == "32768"
    assert command[command.index("-TimeoutSeconds") + 1] == "480"
    assert kwargs["timeout"] == 510
    env = kwargs["env"]
    assert env["RETHLAS_STEP5_FIRST_DATA_TIMEOUT_SECONDS"] == "90"
    assert env["RETHLAS_STEP5_IDLE_TIMEOUT_SECONDS"] == "90"
    assert env["RETHLAS_STEP5_TOTAL_TIMEOUT_SECONDS"] == "480"
    assert env["RETHLAS_STEP5_CLEANUP_TIMEOUT_SECONDS"] == "30"


def test_step5_client_uses_configured_token_default() -> None:
    payload = {"ok": True, "http_status": 200, "model": "step-5", "content": "{}", "finish_reason": "stop"}
    with patch("rethlas_step5.protocol.subprocess.run", return_value=_completed(payload)) as run:
        client = Step5Client(Path("unused.ps1"), transport_config={"max_tokens": 64000})
        client.request([])

    command = run.call_args.args[0]
    assert command[command.index("-DefaultMaxTokens") + 1] == "64000"


@pytest.mark.parametrize(
    "wall_remaining,monotonic_remaining,expected_total",
    [(200, 150, 120), (100, 150, 70), (400, 100, 70)],
)
def test_step5_client_uses_earliest_wall_and_monotonic_deadline(
    wall_remaining: int, monotonic_remaining: int, expected_total: int
) -> None:
    now = [datetime(2026, 12, 20, tzinfo=timezone.utc)]
    payload = {"ok": True, "http_status": 200, "model": "step-5", "content": "{}", "finish_reason": "stop"}
    client = Step5Client(
        Path("unused.ps1"),
        transport_config=Step5TransportConfig(first_data_timeout_seconds=10, idle_timeout_seconds=10),
        hard_deadline=now[0] + timedelta(seconds=wall_remaining),
        clock=lambda: now[0],
        hard_deadline_monotonic=monotonic_remaining,
    )
    with patch("rethlas_step5.protocol.time.monotonic", return_value=0), patch(
        "rethlas_step5.protocol.subprocess.run", return_value=_completed(payload)
    ) as run:
        client.request([])

    _, kwargs = run.call_args
    assert kwargs["timeout"] == expected_total + 30
    assert kwargs["env"]["RETHLAS_STEP5_TOTAL_TIMEOUT_SECONDS"] == str(expected_total)
    assert run.call_args.args[0][run.call_args.args[0].index("-TimeoutSeconds") + 1] == str(expected_total)


def test_step5_client_blocks_before_launch_when_deadline_cannot_cover_task_and_cleanup() -> None:
    now = datetime(2026, 12, 20, tzinfo=timezone.utc)
    client = Step5Client(
        Path("unused.ps1"),
        hard_deadline=now + timedelta(seconds=200),
        clock=lambda: now,
    )
    with patch("rethlas_step5.protocol.subprocess.run") as run:
        with pytest.raises(Step5TransportError) as caught:
            client.request([])

    run.assert_not_called()
    assert caught.value.failure_kind == "insufficient_time"
    assert caught.value.response["terminal_state"] == "not_sent"
    assert caught.value.response["exit_stage"] == "preflight"


def test_step5_client_outer_timeout_is_unknown_and_never_stores_raw_output() -> None:
    secret = "raw-reasoning-sentinel"
    credential = "dummy-secret-value"
    failure = subprocess.TimeoutExpired(
        ["powershell.exe"],
        510,
        output=secret.encode(),
        stderr=credential.encode(),
    )
    client = Step5Client(Path("unused.ps1"))
    with patch("rethlas_step5.protocol.subprocess.run", side_effect=failure):
        with pytest.raises(Step5TransportError) as caught:
            client.request([])

    assert caught.value.failure_kind == "outer_timeout"
    assert caught.value.response["terminal_state"] == "unknown"
    assert secret not in str(caught.value)
    assert credential not in json.dumps(caught.value.response)


def test_step5_transport_config_rejects_non_finite_and_boolean_budgets() -> None:
    for field in (
        "max_tokens",
        "first_data_timeout_seconds",
        "idle_timeout_seconds",
        "total_timeout_seconds",
        "cleanup_timeout_seconds",
    ):
        for value in (True, 0, -1, float("inf"), float("nan")):
            with pytest.raises(ValueError):
                Step5TransportConfig(**{field: value})
    for value in ([], "bad", 1):
        with pytest.raises(ValueError):
            Step5TransportConfig.from_mapping(value)  # type: ignore[arg-type]


def test_step5_client_rejects_non_finite_monotonic_deadline() -> None:
    for value in (True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            Step5Client(Path("unused.ps1"), hard_deadline_monotonic=value)


def test_bounded_process_records_monotonic_durations_and_cleanup_budget() -> None:
    process = BoundedProcess(
        [sys.executable, "-c", "import sys; print(sys.stdin.read())"],
        text=True,
        encoding="utf-8",
        cleanup_timeout=2,
    ).start()
    stdout, stderr = process.communicate(input="offline", timeout=5)

    assert stdout.strip() == "offline"
    assert stderr == ""
    assert process.started_monotonic is not None
    assert process.exit_monotonic is not None
    assert process.elapsed_seconds >= 0
    assert process.cleanup_seconds >= 0
    assert process.cleanup_timeout == 2


def test_live_step5_uses_config_budgets_without_old_120_second_cap() -> None:
    from scripts.run_joint_rerun import Live

    now = datetime(2026, 12, 20, tzinfo=timezone.utc)
    deadline = now + timedelta(seconds=500)

    class Batch:
        transport_budget = {
            "max_tokens": 64000,
            "first_data_timeout_seconds": 12,
            "idle_timeout_seconds": 13,
            "total_timeout_seconds": 450,
            "cleanup_timeout_seconds": 7,
        }

        def __init__(self):
            self.gates = 0
            self.blocked = []

        def clock(self):
            return now

        def final_gate(self, row, quota):
            self.gates += 1
            return deadline

        def block_unsent(self, row, reason):
            self.blocked.append(reason)

    batch = Batch()
    live = Live({"local": {"step5_script": "unused.ps1"}}, batch)
    with patch("scripts.run_joint_rerun.time.monotonic", return_value=1000), patch(
        "scripts.run_joint_rerun.Step5Client"
    ) as constructor:
        gated = live.step5({"attempt_id": "a1"}, deadline)
        constructor.assert_called_once()
        kwargs = constructor.call_args.kwargs
        assert "timeout_seconds" not in kwargs
        assert kwargs["transport_config"].total_timeout_seconds == 450
        assert kwargs["transport_config"].cleanup_timeout_seconds == 7
        assert kwargs["hard_deadline"] == deadline
        assert kwargs["hard_deadline_monotonic"] == 1500
        assert kwargs["bounded_process"] is True
        constructor.return_value.hard_deadline = deadline
        constructor.return_value.hard_deadline_monotonic = 1500
        constructor.return_value.request.return_value = {"ok": True}
        assert gated.request([{"role": "user", "content": "offline"}], max_tokens=64000) == {"ok": True}

    assert batch.gates == 1
    assert batch.blocked == []
    constructor.return_value.request.assert_called_once_with(
        [{"role": "user", "content": "offline"}], 64000
    )


def test_live_step5_rechecks_an_earlier_final_gate_deadline() -> None:
    from scripts.run_joint_rerun import Live

    now = datetime(2026, 12, 20, tzinfo=timezone.utc)
    deadline = now + timedelta(seconds=600)

    class Batch:
        transport_budget = {
            "max_tokens": 32768,
            "first_data_timeout_seconds": 90,
            "idle_timeout_seconds": 90,
            "total_timeout_seconds": 480,
            "cleanup_timeout_seconds": 30,
        }

        def clock(self):
            return now

        def final_gate(self, row, quota):
            return deadline - timedelta(seconds=100)

        def block_unsent(self, row, reason):
            raise AssertionError("unexpected block")

    with patch("scripts.run_joint_rerun.time.monotonic", return_value=1000), patch(
        "scripts.run_joint_rerun.Step5Client"
    ) as constructor:
        constructor.return_value.hard_deadline = deadline
        constructor.return_value.hard_deadline_monotonic = 1600
        gated = Live({"local": {"step5_script": "unused.ps1"}}, Batch()).step5({"attempt_id": "a1"}, deadline)
        gated.request([], max_tokens=32768)

    assert constructor.call_args.kwargs["hard_deadline_monotonic"] == 1600
    assert constructor.return_value.hard_deadline == deadline - timedelta(seconds=100)
    assert constructor.return_value.hard_deadline_monotonic == 1500


def test_live_step5_blocks_without_launch_when_config_budget_does_not_fit() -> None:
    from rethlas_step5.joint_rerun import NotSent
    from scripts.run_joint_rerun import Live

    now = datetime(2026, 12, 20, tzinfo=timezone.utc)

    class Batch:
        transport_budget = {
            "max_tokens": 32768,
            "first_data_timeout_seconds": 90,
            "idle_timeout_seconds": 90,
            "total_timeout_seconds": 480,
            "cleanup_timeout_seconds": 30,
        }

        def __init__(self):
            self.blocked = []

        def clock(self):
            return now

        def block_unsent(self, row, reason):
            self.blocked.append(reason)

    batch = Batch()
    with patch("scripts.run_joint_rerun.Step5Client") as constructor:
        with pytest.raises(NotSent):
            Live({"local": {"step5_script": "unused.ps1"}}, batch).step5(
                {"attempt_id": "a1"}, now + timedelta(seconds=200)
            )

    constructor.assert_not_called()
    assert batch.blocked == ["insufficient_transport_time"]


def test_live_step5_dispatches_with_shorter_hard_deadline_when_minimum_fits() -> None:
    from scripts.run_joint_rerun import Live

    now = datetime(2026, 12, 20, tzinfo=timezone.utc)

    class Batch:
        transport_budget = {
            "total_timeout_seconds": 480,
            "first_data_timeout_seconds": 10,
            "idle_timeout_seconds": 10,
            "cleanup_timeout_seconds": 30,
        }

        def clock(self):
            return now

    with patch("scripts.run_joint_rerun.Step5Client") as constructor:
        Live({"local": {"step5_script": "unused.ps1"}}, Batch()).step5(
            {"attempt_id": "a1"}, now + timedelta(seconds=200)
        )

    constructor.assert_called_once()
    assert constructor.call_args.kwargs["hard_deadline"] == now + timedelta(seconds=200)

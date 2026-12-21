from __future__ import annotations

from pathlib import Path

from scripts.run_resilience_acceptance import build_invocation


def test_default_resilience_command_includes_real_powershell_sse_integration() -> None:
    command, env = build_invocation(Path("artifacts/resilience"), full=False, transport_integration=False)

    assert "tests/test_joint_acceptance.py" in command
    assert "tests/test_joint_replay.py" in command
    assert "tests/test_joint_rerun_review.py" in command
    assert "tests/test_joint_capacity_review.py" in command
    assert "tests/test_joint_collaboration_review.py" in command
    assert "tests/test_step5_transport_resilience.py" in command
    assert "tests/test_step5_response_classification.py" in command
    assert "tests/test_step5_powershell_sse_integration.py" in command
    assert "slow_transport_integration" not in command
    assert command.count("-m") == 1
    assert env.get("RETHLAS_RUN_SLOW_STEP5") != "1"


def test_offline_command_removes_real_worker_opt_in(monkeypatch) -> None:
    monkeypatch.setenv("RETHLAS_ALLOW_REAL_WORKER_TESTS", "1")
    monkeypatch.setenv("RETHLAS_RUN_SLOW_STEP5", "1")

    _, env = build_invocation(Path("artifacts/resilience"), full=False, transport_integration=False)

    assert "RETHLAS_ALLOW_REAL_WORKER_TESTS" not in env
    assert "RETHLAS_RUN_SLOW_STEP5" not in env


def test_transport_integration_command_opts_into_slow_loopback_test() -> None:
    command, env = build_invocation(Path("artifacts/slow"), full=False, transport_integration=True)

    assert "tests/test_step5_powershell_sse_integration.py" in command
    assert "slow_transport_integration" not in command
    assert command.count("-m") == 1
    assert env["RETHLAS_RUN_SLOW_STEP5"] == "1"


def test_full_command_uses_complete_test_tree() -> None:
    command, _ = build_invocation(Path("artifacts/full"), full=True, transport_integration=False)

    assert command[command.index("tests/")] == "tests/"
    assert "tests/test_joint_acceptance.py" not in command

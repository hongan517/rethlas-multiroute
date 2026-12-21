from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rethlas_step5.ledger import Ledger
from rethlas_step5.protocol import Step5TransportError
from rethlas_step5.runner import Step5ResponseError, Step5Runner


VALID_CONTENT = json.dumps(
    {
        "branch": "B",
        "current_conclusion": "partial",
        "proof_or_counterexample": "A complete local derivation.",
        "dependencies": [],
        "unresolved_gaps": ["one remaining gap"],
        "next_step": "check the gap",
    }
)


def _response(**updates: Any) -> dict:
    response = {
        "ok": True,
        "http_status": 200,
        "request_id": "req-offline",
        "model": "step-5",
        "finish_reason": "stop",
        "content": VALID_CONTENT,
        "transport": "sse",
        "done_received": True,
        "stream_complete": True,
        "failure_kind": "none",
        "terminal_state": "confirmed",
        "reasoning_chars": 0,
        "content_chars": len(VALID_CONTENT),
        "phase_timing": {
            "headers_ms": 1,
            "first_event_ms": 2,
            "first_reasoning_ms": None,
            "first_content_ms": 3,
            "last_valid_data_ms": 4,
            "done_ms": 5,
            "exit_stage": "done",
        },
        "deadlines": {
            "first_data_timeout_seconds": 90,
            "idle_timeout_seconds": 90,
            "total_timeout_seconds": 480,
            "cleanup_timeout_seconds": 30,
        },
    }
    response.update(updates)
    return response


def _runner(tmp_path: Path, response: dict):
    class Client:
        def __init__(self):
            self.calls = 0

        def request(self, messages, max_tokens=32768):
            self.calls += 1
            return response

    client = Client()
    ledger = Ledger(tmp_path / "ledger.json", problem_id="P1", mode="explore", step5_max=3, gpt_max=0)
    return client, Step5Runner(client, ledger, tmp_path / "run"), ledger


@pytest.mark.parametrize(
    "detailed,legacy",
    [
        ("empty_stream", "empty_sse"),
        ("reasoning_only_length", "empty_sse"),
        ("truncated_content", "truncated"),
        ("missing_done", "transport_failure"),
        ("malformed_json", "invalid_json"),
        ("rate_limited", "rate_limited"),
        ("explicit_failure", "http_error"),
    ],
)
def test_runner_classifies_wrapper_failures_and_writes_atomic_safe_diagnostics(
    tmp_path: Path, detailed: str, legacy: str
) -> None:
    response = _response(
        ok=False,
        http_status=429 if detailed == "rate_limited" else 200,
        failure_kind=detailed,
        terminal_state="confirmed_failure",
        done_received=detailed in {"empty_stream", "reasoning_only_length", "truncated_content"},
        content="partial" if detailed == "truncated_content" else "",
        finish_reason="length" if detailed in {"reasoning_only_length", "truncated_content"} else "stop",
        reasoning_chars=12 if detailed == "reasoning_only_length" else 0,
        error="dummy-credential-value",
        reasoning_content="raw-reasoning-sentinel",
    )
    client, runner, ledger = _runner(tmp_path, response)

    with pytest.raises(Step5ResponseError) as caught:
        runner.ask("draft", "offline prompt", max_attempts=1)

    assert caught.value.failure_kind == legacy
    assert caught.value.detailed_failure_kind == detailed
    assert client.calls == 1
    assert ledger.state["step5_calls"][0]["status"] == "failed"
    diagnostic_paths = list((tmp_path / "run" / "step5").glob("*.diagnostic.json"))
    assert len(diagnostic_paths) == 1
    diagnostic = json.loads(diagnostic_paths[0].read_text(encoding="utf-8"))
    assert diagnostic["local_diagnostic"] is True
    assert diagnostic["failure_kind"] == detailed
    assert diagnostic["terminal_state"] == "confirmed_failure"
    wire = json.loads((tmp_path / "run" / "step5" / f"{ledger.state['step5_calls'][0]['call_id']}.json").read_text(encoding="utf-8"))
    combined = json.dumps({"diagnostic": diagnostic, "wire": wire})
    assert "raw-reasoning-sentinel" not in combined
    assert "dummy-credential-value" not in combined
    assert not list((tmp_path / "run" / "step5").glob("*.tmp"))


@pytest.mark.parametrize(
    "detailed",
    ["interrupted_stream", "first_data_timeout", "idle_timeout", "total_timeout", "outer_timeout", "unknown"],
)
def test_runner_never_retries_or_claims_a_remote_terminal_for_unknown_streams(
    tmp_path: Path, detailed: str
) -> None:
    response = _response(
        ok=False,
        failure_kind=detailed,
        terminal_state="unknown",
        done_received=False,
        stream_complete=False,
        content="",
        error="local timeout",
    )
    client, runner, ledger = _runner(tmp_path, response)

    with pytest.raises(Step5TransportError) as caught:
        runner.ask("draft", "offline prompt", max_attempts=3)

    assert caught.value.response["terminal_state"] == "unknown"
    assert client.calls == 1
    assert ledger.state["step5_calls"][0]["status"] == "failed"
    diagnostic_paths = list((tmp_path / "run" / "step5").glob("*.diagnostic.json"))
    assert len(diagnostic_paths) == 1
    diagnostic = json.loads(diagnostic_paths[0].read_text(encoding="utf-8"))
    assert diagnostic["remote_terminal_proof"] is False
    assert diagnostic["auto_resend_allowed"] is False


def test_runner_unknown_classification_overrides_contradictory_confirmed_terminal(tmp_path: Path) -> None:
    response = _response(
        ok=False,
        failure_kind="interrupted_stream",
        terminal_state="confirmed_failure",
        done_received=False,
        stream_complete=False,
        content="",
    )
    client, runner, _ = _runner(tmp_path, response)

    with pytest.raises(Step5TransportError) as caught:
        runner.ask("draft", "offline", max_attempts=3)

    assert caught.value.response["terminal_state"] == "confirmed_failure"
    assert client.calls == 1
    diagnostic = json.loads(next((tmp_path / "run" / "step5").glob("*.diagnostic.json")).read_text(encoding="utf-8"))
    assert diagnostic["terminal_state"] == "unknown"
    assert diagnostic["remote_terminal_proof"] is False


def test_runner_rejects_success_receipt_with_incomplete_stream(tmp_path: Path) -> None:
    response = _response(stream_complete=False)
    client, runner, _ = _runner(tmp_path, response)

    with pytest.raises(Step5TransportError) as caught:
        runner.ask("draft", "offline", max_attempts=3)

    assert caught.value.detailed_failure_kind == "interrupted_stream"
    assert client.calls == 1


def test_runner_success_preserves_phase_metadata_but_drops_raw_reasoning(tmp_path: Path) -> None:
    response = _response(
        reasoning_content="raw-reasoning-sentinel",
        reasoning="second-raw-reasoning-sentinel",
        phase_timing={
            "headers_ms": 1,
            "first_event_ms": 2,
            "first_reasoning_ms": 3,
            "first_content_ms": 4,
            "last_valid_data_ms": 5,
            "done_ms": 6,
            "exit_stage": "done",
        },
    )
    _, runner, ledger = _runner(tmp_path, response)

    payload = runner.ask("draft", "offline prompt", max_attempts=1)

    assert payload["branch"] == "B"
    call = ledger.state["step5_calls"][0]
    assert call["status"] == "completed"
    assert call["result"]["phase_timing"]["first_reasoning_ms"] == 3
    assert call["result"]["deadlines"]["total_timeout_seconds"] == 480
    assert call["result"]["terminal_state"] == "confirmed"
    wire_path = tmp_path / "run" / call["result"]["response_path"]
    wire = wire_path.read_text(encoding="utf-8")
    assert "raw-reasoning-sentinel" not in wire
    assert "second-raw-reasoning-sentinel" not in wire


def test_runner_salvages_truncated_content_without_promoting_it(tmp_path: Path) -> None:
    response = _response(
        ok=False,
        failure_kind="truncated_content",
        terminal_state="confirmed_failure",
        finish_reason="length",
        content='{"branch":"B","proof_or_counterexample":"unfinished',
        done_received=True,
    )
    _, runner, _ = _runner(tmp_path, response)
    salvaged: list[tuple[str, str, str]] = []

    with pytest.raises(Step5ResponseError) as caught:
        runner.ask(
            "draft",
            "offline prompt",
            max_attempts=1,
            salvage_callback=lambda content, call_id, reason: salvaged.append((content, call_id, reason)),
        )

    assert caught.value.failure_kind == "truncated"
    assert salvaged and salvaged[0][0].startswith('{"branch"')


def test_runner_rejects_success_receipt_that_contradicts_sse_completion(tmp_path: Path) -> None:
    response = _response(done_received=False, stream_complete=False)
    _, runner, _ = _runner(tmp_path, response)

    with pytest.raises(Step5ResponseError) as caught:
        runner.ask("draft", "offline prompt", max_attempts=1)

    assert caught.value.failure_kind == "transport_failure"
    assert caught.value.detailed_failure_kind == "missing_done"


@pytest.mark.parametrize(
    "updates,legacy,detailed",
    [
        ({"content": "", "finish_reason": "stop", "reasoning_chars": 0}, "empty_sse", "empty_stream"),
        (
            {"content": "", "finish_reason": "length", "reasoning_chars": 50},
            "empty_sse",
            "reasoning_only_length",
        ),
        ({"content": "partial", "finish_reason": "length"}, "truncated", "truncated_content"),
    ],
)
def test_runner_infers_failure_from_http_200_content_and_finish_reason(
    tmp_path: Path, updates: dict, legacy: str, detailed: str
) -> None:
    _, runner, _ = _runner(tmp_path, _response(**updates))

    with pytest.raises(Step5ResponseError) as caught:
        runner.ask("draft", "offline prompt", max_attempts=1)

    assert caught.value.failure_kind == legacy
    assert caught.value.detailed_failure_kind == detailed


def test_runner_classifies_non_json_assistant_content_as_malformed_json(tmp_path: Path) -> None:
    _, runner, ledger = _runner(tmp_path, _response(content="not-json-at-all"))

    with pytest.raises(Step5ResponseError) as caught:
        runner.ask("draft", "offline", max_attempts=1)

    assert caught.value.failure_kind == "invalid_json"
    assert caught.value.detailed_failure_kind == "malformed_json"
    assert isinstance(caught.value, ValueError)
    assert ledger.state["step5_calls"][0]["status"] == "failed"


def test_runner_infers_reasoning_only_length_from_usage_without_reasoning_text(tmp_path: Path) -> None:
    response = _response(
        content="",
        finish_reason="length",
        reasoning_chars=0,
        usage={"completion_tokens": 9000, "completion_tokens_details": {"reasoning_tokens": 8990}},
    )
    _, runner, _ = _runner(tmp_path, response)

    with pytest.raises(Step5ResponseError) as caught:
        runner.ask("draft", "offline", max_attempts=1)

    assert caught.value.failure_kind == "empty_sse"
    assert caught.value.detailed_failure_kind == "reasoning_only_length"

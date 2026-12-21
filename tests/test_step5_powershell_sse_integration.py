from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from rethlas_step5.ledger import Ledger
from rethlas_step5.protocol import Step5Client, Step5TransportConfig
from rethlas_step5.runner import Step5Runner

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts" / "step5_request_offline.ps1"
PRODUCTION_WRAPPER = Path(os.environ.get(
    "RETHLAS_STEP5_PRODUCTION_WRAPPER", str(ROOT / "external" / "step5_request.ps1")
))
SHARED_CORE = Path(os.environ.get(
    "RETHLAS_STEP5_SHARED_CORE", str(ROOT / "scripts" / "step5_request_core.ps1")
))
RAW_REASONING = "raw-reasoning-sentinel"
FAKE_SECRET = "dummy-credential-sentinel"
VALID_CONTENT = json.dumps(
    {
        "branch": "B",
        "current_conclusion": "partial",
        "proof_or_counterexample": "A complete local derivation.",
        "dependencies": [],
        "unresolved_gaps": ["one remaining gap"],
        "next_step": "check the gap",
    },
    separators=(",", ":"),
)

pytestmark = pytest.mark.skipif(
    os.name != "nt" or shutil.which("powershell.exe") is None,
    reason="Windows PowerShell loopback integration",
)


def _event(payload: dict) -> bytes:
    return ("data: " + json.dumps(payload, separators=(",", ":")) + "\n\n").encode("utf-8")


def _content_event(content: str) -> bytes:
    return _event({"model": "step-5", "choices": [{"delta": {"content": content}, "finish_reason": None}]})


def _reasoning_event(reasoning: str) -> bytes:
    return _event({"model": "step-5", "choices": [{"delta": {"reasoning_content": reasoning}, "finish_reason": None}]})


def _finish_event(reason: str = "stop") -> bytes:
    return _event(
        {
            "model": "step-5",
            "choices": [],
            "finish_reason": reason,
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }
    )


@contextmanager
def _receiver(mode: str):
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            requests.append(
                {
                    "mode": self.path.strip("/"),
                    "body": json.loads(body),
                    "authorization": self.headers.get("Authorization"),
                }
            )
            try:
                self._respond(self.path.strip("/"))
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True

        def _headers(self, status: int = 200, content_type: str = "text/event-stream", length: int | None = None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Connection", "close")
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()
            self.close_connection = True

        def _write(self, data: bytes):
            self.wfile.write(data)
            self.wfile.flush()

        def _respond(self, mode: str):
            if mode == "first_data_timeout":
                time.sleep(3)
                self._headers()
                self._write(_content_event("late"))
                return
            if mode in {"rate_limited", "explicit_failure"}:
                status = 429 if mode == "rate_limited" else 500
                payload = json.dumps({"error": FAKE_SECRET}).encode("utf-8")
                self._headers(status=status, content_type="application/json", length=len(payload))
                self._write(payload)
                return
            if mode == "interrupted_stream":
                self._headers(length=100000)
                self._write(_content_event('{"branch":"B"'))
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return

            self._headers()
            if mode == "empty":
                self._write(b"data: [DONE]\n\n")
                return
            if mode == "missing_done":
                self._write(_content_event(VALID_CONTENT))
                return
            if mode == "malformed_json":
                self._write(b"data: {not-json\n\n")
                return
            if mode == "reasoning_only_length":
                self._write(_reasoning_event(RAW_REASONING))
                self._write(_finish_event("length"))
                self._write(b"data: [DONE]\n\n")
                return
            if mode == "normal":
                payload = json.loads(VALID_CONTENT)
                payload.update(
                    statement="The local energy identity holds under the recorded assumptions.",
                    new_inference="The endpoint difference remains to be controlled.",
                    assumptions=[],
                    kind="local_lemma",
                )
                self._write(_content_event(json.dumps(payload, separators=(",", ":"))))
                self._write(_finish_event())
                self._write(b"data: [DONE]\n\n")
                return
            if mode == "reasoning_refresh_idle":
                for _ in range(3):
                    self._write(_reasoning_event(RAW_REASONING))
                    time.sleep(0.6)
                self._write(_content_event(VALID_CONTENT))
                self._write(_finish_event())
                self._write(b"data: [DONE]\n\n")
                return
            if mode == "truncated_content":
                self._write(_content_event('{"branch":"B"'))
                self._write(_finish_event("length"))
                self._write(b"data: [DONE]\n\n")
                return
            if mode == "idle_timeout":
                self._write(_content_event(VALID_CONTENT[:20]))
                time.sleep(3)
                return
            if mode == "heartbeat_idle_timeout":
                self._write(_content_event(VALID_CONTENT[:20]))
                for _ in range(20):
                    time.sleep(0.2)
                    self._write(b": heartbeat\n\n")
                self._write(b"data: [DONE]\n\n")
                return
            if mode == "heartbeat_only":
                for _ in range(20):
                    time.sleep(0.2)
                    self._write(b": heartbeat\n\n")
                return
            if mode == "sustained_slow":
                chunks = [VALID_CONTENT[index:index + 24] for index in range(0, len(VALID_CONTENT), 24)]
                for index, chunk in enumerate(chunks):
                    self._write(_content_event(chunk))
                    if index < len(chunks) - 1:
                        time.sleep(0.2)
                self._write(_finish_event())
                self._write(b"data: [DONE]\n\n")
                return
            if mode == "total_timeout":
                for _ in range(20):
                    self._write(_content_event(VALID_CONTENT[:20]))
                    time.sleep(0.2)
                self._write(b"data: [DONE]\n\n")
                return
            if mode == "slow":
                payload = json.loads(VALID_CONTENT)
                payload["proof_or_counterexample"] = ""
                target_length = 152 * 32
                padding = target_length - len(json.dumps(payload, separators=(",", ":")))
                payload["proof_or_counterexample"] = "x" * padding
                content = json.dumps(payload, separators=(",", ":"))
                assert len(content) == target_length
                chunk_size = 32
                chunks = [content[i : i + chunk_size] for i in range(0, len(content), chunk_size)]
                # 152 seconds of continuous valid data exceeds the old 120+30 cap.
                for index, chunk in enumerate(chunks):
                    self._write(_content_event(chunk))
                    if index < len(chunks) - 1:
                        time.sleep(1)
                self._write(_finish_event())
                self._write(b"data: [DONE]\n\n")
                return

            if mode == "reasoning_heartbeat":
                self._write(b": heartbeat\n\n")
                self._write(_reasoning_event(RAW_REASONING))
                time.sleep(0.6)
                self._write(_reasoning_event("-continued"))
                time.sleep(0.6)
            midpoint = len(VALID_CONTENT) // 2
            self._write(_content_event(VALID_CONTENT[:midpoint]))
            self._write(b"\n: heartbeat\n\n")
            self._write(_content_event(VALID_CONTENT[midpoint:]))
            self._write(_finish_event())
            self._write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/{{mode}}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _client(endpoint: str, config: Step5TransportConfig | None = None) -> Step5Client:
    return Step5Client(WRAPPER, endpoint=endpoint, transport_config=config)


@pytest.fixture
def test_credential(tmp_path: Path) -> Path:
    credential = tmp_path / "test-credential.xml"
    script = (
        "$secret = ConvertTo-SecureString 'dummy-credential-sentinel' -AsPlainText -Force; "
        "$credential = [pscredential]::new('local-test', $secret); "
        f"$credential | Export-Clixml -LiteralPath '{credential.as_posix()}'"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], check=True, capture_output=True)
    return credential


def _record_production_evidence(
    scenario: str,
    config: Step5TransportConfig,
    result: dict,
    requests: list[dict],
    elapsed: float,
) -> None:
    evidence_root = os.environ.get("RETHLAS_R07_G_EVIDENCE_DIR")
    if not evidence_root:
        return
    evidence_dir = Path(evidence_root) / "receipts"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "rethlas.r07-g.loopback-receipt.v1",
        "scenario": scenario,
        "wrapper": str(PRODUCTION_WRAPPER),
        "wrapper_sha256": hashlib.sha256(PRODUCTION_WRAPPER.read_bytes()).hexdigest(),
        "shared_core": str(SHARED_CORE),
        "shared_core_sha256": hashlib.sha256(SHARED_CORE.read_bytes()).hexdigest(),
        "transport_config": config.as_metadata(),
        "request_count": len(requests),
        "test_credential_verified": bool(requests and requests[0]["authorization"] == f"Bearer {FAKE_SECRET}"),
        "external_model_calls": 0,
        "measured_elapsed_seconds": round(elapsed, 3),
        "receipt": result,
    }
    (evidence_dir / f"{scenario}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def test_r08_production_adapter_reasoning_length_drives_changed_retry(
    tmp_path: Path, test_credential: Path,
) -> None:
    from joint_acceptance_helpers import legacy_quota, make_batch, prompt_packet
    from rethlas_step5.modes import ModeGuard

    template = make_batch(tmp_path / "template")
    task = template.config["tasks"][0]
    task.update(id="V4_03", step5_max=5,
                gpt_first_goal="Derive the local energy relation and identify the first E-to-D gap.",
                truncation_reduced_goal="Derive only the algebraic identity relating D, E and N-D.")
    batch = make_batch(tmp_path / "run", config_updates={
        "scope": "pilot-v4-03", "max_workers": 1,
        "gpt": {"max_tasks": 0, "first_pass_per_problem": 1,
                "max_followups_per_problem": 0, "max_inflight": 1},
        "step5": {"max_physical_requests": 5, "max_technical_retries_per_task": 2},
        "pilot": {"stage_plan": "A"}, "tasks": [task],
    })
    with _receiver("reasoning_only_length") as (endpoint_template, requests):
        call_count = 0

        def factory(row, deadline):
            nonlocal call_count
            call_count += 1
            mode = "reasoning_only_length" if call_count == 1 else "normal"
            return Step5Client(
                PRODUCTION_WRAPPER,
                endpoint=endpoint_template.format(mode=mode),
                credential_path=test_credential,
                transport_config=Step5TransportConfig.from_mapping(batch.transport_budget),
                hard_deadline=deadline,
                clock=batch.clock,
                hard_deadline_monotonic=time.monotonic() + (deadline - batch.clock()).total_seconds(),
                guard=ModeGuard("explore", step5_enabled=True),
                bounded_process=True,
            )

        def no_gpt(*args, **kwargs):
            raise AssertionError("pilot A must not call GPT")

        transports = {"step5": factory, "gpt": no_gpt}
        quota = legacy_quota(batch)
        first = batch.reserve(quota)
        batch.send(first, batch.begin(first, quota), transports)
        batch.reconcile()
        second = batch.reserve(quota)
        batch.send(second, batch.begin(second, quota), transports)
        batch.reconcile()

    assert [item["mode"] for item in requests] == ["reasoning_only_length", "normal"]
    first_status = next(row for row in batch.status()["attempts"] if row["attempt_id"] == first["attempt_id"])
    second_status = next(row for row in batch.status()["attempts"] if row["attempt_id"] == second["attempt_id"])
    assert first_status["outcome"] == "empty_sse"
    assert first_status["failure_kind"] == "reasoning_only_length"
    assert second_status["outcome"] == "candidate", second_status
    assert prompt_packet(batch, second)["goal"] == task["truncation_reduced_goal"]
    assert prompt_packet(batch, second)["recovery_change"]["from"] != prompt_packet(batch, second)["goal"]
    assert len(requests) == 2
    assert requests[0]["body"]["max_tokens"] == 32768
    assert requests[1]["body"]["max_tokens"] == 65536
    assert requests[0]["authorization"] == requests[1]["authorization"] == f"Bearer {FAKE_SECRET}"
    first_wire = json.loads((batch.path / first["attempt_id"] / "step5" / f"{first['call_id']}.json").read_text(encoding="utf-8"))
    second_wire = json.loads((batch.path / second["attempt_id"] / "step5" / f"{second['call_id']}.json").read_text(encoding="utf-8"))
    assert first_wire["dispatch"]["dispatch_id"] == first["dispatch_id"]
    assert second_wire["dispatch"]["dispatch_id"] == second["dispatch_id"]
    assert first_wire["dispatch"]["request_summary_sha256"] != second_wire["dispatch"]["request_summary_sha256"]


@pytest.mark.parametrize(
    "mode,expected_failure",
    [
        ("normal", "none"),
        ("reasoning_heartbeat", "none"),
        ("empty", "empty_stream"),
        ("reasoning_only_length", "reasoning_only_length"),
        ("truncated_content", "truncated_content"),
        ("missing_done", "missing_done"),
        ("malformed_json", "malformed_json"),
        ("interrupted_stream", "interrupted_stream"),
        ("rate_limited", "rate_limited"),
        ("explicit_failure", "explicit_failure"),
    ],
)
def test_r07_powershell_sse_classification_is_countable_and_safe(mode: str, expected_failure: str) -> None:
    with _receiver(mode) as (endpoint_template, requests):
        result = _client(endpoint_template.format(mode=mode)).request(
            [{"role": "user", "content": "offline"}]
        )

    assert len(requests) == 1
    assert requests[0]["body"]["max_tokens"] == 32768
    assert requests[0]["authorization"] is None
    assert result["failure_kind"] == expected_failure
    assert result["ok"] is (expected_failure == "none")
    assert result["phase_timing"]["exit_stage"]
    assert result["deadlines"] == {
        "first_data_timeout_seconds": 90,
        "idle_timeout_seconds": 90,
        "total_timeout_seconds": 480,
        "cleanup_timeout_seconds": 30,
    }
    serialized = json.dumps(result)
    assert RAW_REASONING not in serialized
    assert FAKE_SECRET not in serialized
    if expected_failure == "none":
        assert result["done_received"] is True
        assert result["stream_complete"] is True
        assert result["terminal_state"] == "confirmed"
        assert json.loads(result["content"])["branch"] == "B"
        assert result["phase_timing"]["first_content_ms"] is not None
        assert result["phase_timing"]["last_valid_data_ms"] is not None
        assert result["phase_timing"]["done_ms"] is not None
        phase = result["phase_timing"]
        assert phase["headers_ms"] <= phase["first_event_ms"] <= phase["last_valid_data_ms"] <= phase["done_ms"]
        assert phase["first_event_ms"] <= phase["first_content_ms"] <= phase["done_ms"]
    if mode == "reasoning_heartbeat":
        assert result["reasoning_chars"] == len(RAW_REASONING) + len("-continued")
        assert result["phase_timing"]["first_reasoning_ms"] is not None
    if expected_failure in {"interrupted_stream", "rate_limited", "explicit_failure"}:
        assert result["terminal_state"] == ("unknown" if expected_failure == "interrupted_stream" else "confirmed_failure")


@pytest.mark.parametrize(
    "mode,expected_failure",
    [
        ("first_data_timeout", "first_data_timeout"),
        ("idle_timeout", "idle_timeout"),
        ("heartbeat_idle_timeout", "idle_timeout"),
        ("total_timeout", "total_timeout"),
    ],
)
def test_r07_powershell_deadlines_do_not_treat_heartbeats_as_progress(
    mode: str, expected_failure: str
) -> None:
    config = Step5TransportConfig(
        first_data_timeout_seconds=2,
        idle_timeout_seconds=1,
        total_timeout_seconds=1.2 if mode == "total_timeout" else 6,
        cleanup_timeout_seconds=1,
    )
    with _receiver(mode) as (endpoint_template, requests):
        result = _client(endpoint_template.format(mode=mode), config).request(
            [{"role": "user", "content": "offline"}]
        )

    assert len(requests) == 1
    assert result["failure_kind"] == expected_failure
    assert result["terminal_state"] == "unknown"
    assert result["phase_timing"]["exit_stage"] == expected_failure
    assert result["deadlines"]["total_timeout_seconds"] == config.total_timeout_seconds


def test_r07_production_wrapper_consumes_idle_deadline_and_reports_phase(
    test_credential: Path,
) -> None:
    config = Step5TransportConfig(
        first_data_timeout_seconds=2,
        idle_timeout_seconds=0.8,
        total_timeout_seconds=6,
        cleanup_timeout_seconds=1,
    )
    with _receiver("idle_timeout") as (endpoint_template, requests):
        started = time.monotonic()
        result = Step5Client(
            PRODUCTION_WRAPPER,
            endpoint=endpoint_template.format(mode="idle_timeout"),
            credential_path=test_credential,
            transport_config=config,
        ).request([{"role": "user", "content": "offline"}])
        elapsed = time.monotonic() - started

    assert len(requests) == 1
    assert requests[0]["authorization"] == f"Bearer {FAKE_SECRET}"
    assert result["failure_kind"] == "idle_timeout"
    assert result["terminal_state"] == "unknown"
    assert result["phase_timing"]["exit_stage"] == "idle_timeout"
    assert result["deadlines"]["idle_timeout_seconds"] == 0.8
    assert elapsed < 3


@pytest.mark.parametrize(
    "scenario,mode,expected_failure,first_data,idle,total",
    [
        ("sustained_valid_slow", "sustained_slow", "none", 2, 0.5, 6),
        ("first_packet_late", "first_data_timeout", "first_data_timeout", 0.8, 0.5, 6),
        ("silent_after_first_packet", "idle_timeout", "idle_timeout", 2, 0.6, 6),
        ("heartbeat_only", "heartbeat_only", "first_data_timeout", 0.8, 0.5, 6),
        ("reasoning_then_content", "reasoning_heartbeat", "none", 2, 0.8, 6),
        ("missing_done", "missing_done", "missing_done", 2, 1, 6),
        ("timeout_reclamation", "total_timeout", "total_timeout", 2, 0.8, 1.2),
        ("single_send", "normal", "none", 2, 1, 6),
    ],
)
def test_r07_production_wrapper_loopback_matrix(
    test_credential: Path,
    scenario: str,
    mode: str,
    expected_failure: str,
    first_data: float,
    idle: float,
    total: float,
) -> None:
    config = Step5TransportConfig(
        first_data_timeout_seconds=first_data,
        idle_timeout_seconds=idle,
        total_timeout_seconds=total,
        cleanup_timeout_seconds=1,
    )
    with _receiver(mode) as (endpoint_template, requests):
        started = time.monotonic()
        result = Step5Client(
            PRODUCTION_WRAPPER,
            endpoint=endpoint_template.format(mode=mode),
            credential_path=test_credential,
            transport_config=config,
        ).request([{"role": "user", "content": "offline"}])
        elapsed = time.monotonic() - started

    _record_production_evidence(scenario, config, result, requests, elapsed)
    assert len(requests) == 1
    assert requests[0]["authorization"] == f"Bearer {FAKE_SECRET}"
    assert requests[0]["body"]["stream"] is True
    assert result["failure_kind"] == expected_failure
    assert result["deadlines"] == {
        "first_data_timeout_seconds": first_data,
        "idle_timeout_seconds": idle,
        "total_timeout_seconds": total,
        "cleanup_timeout_seconds": 1,
    }
    phase = result["phase_timing"]
    if expected_failure == "none":
        assert result["ok"] is True
        assert result["done_received"] is True
        assert result["stream_complete"] is True
        assert result["terminal_state"] == "confirmed"
        assert phase["exit_stage"] == "done"
        assert phase["headers_ms"] <= phase["first_event_ms"] <= phase["last_valid_data_ms"] <= phase["done_ms"]
        assert phase["first_event_ms"] <= phase["first_content_ms"] <= phase["done_ms"]
        if scenario == "reasoning_then_content":
            assert phase["first_event_ms"] <= phase["first_reasoning_ms"] <= phase["first_content_ms"]
            assert result["reasoning_chars"] == len(RAW_REASONING) + len("-continued")
        if scenario == "sustained_valid_slow":
            assert elapsed >= 1.2
    elif expected_failure == "missing_done":
        assert result["ok"] is False
        assert result["done_received"] is False
        assert result["stream_complete"] is False
        assert result["terminal_state"] == "confirmed_failure"
        assert phase["exit_stage"] == "eof"
    else:
        assert result["ok"] is False
        assert result["terminal_state"] == "unknown"
        assert phase["exit_stage"] == expected_failure
        assert elapsed < 3.5
        assert result["elapsed_ms"] < 3500
        if scenario in {"first_packet_late", "heartbeat_only"}:
            assert phase["first_event_ms"] is None
        else:
            assert phase["first_event_ms"] is not None
    serialized = json.dumps(result)
    assert RAW_REASONING not in serialized
    assert FAKE_SECRET not in serialized


def test_r07_offline_and_production_adapters_share_one_implementation(
    test_credential: Path,
) -> None:
    for adapter in (WRAPPER, PRODUCTION_WRAPPER):
        text = adapter.read_text(encoding="utf-8")
        assert "step5_request_core.ps1" in text
        assert "ReadLine" not in text
    core_text = SHARED_CORE.read_text(encoding="utf-8")
    assert "ReadLineAsync" in core_text
    assert "RETHLAS_STEP5_FIRST_DATA_TIMEOUT_SECONDS" in core_text
    assert "RETHLAS_STEP5_IDLE_TIMEOUT_SECONDS" in core_text

    config = Step5TransportConfig(
        first_data_timeout_seconds=2,
        idle_timeout_seconds=0.8,
        total_timeout_seconds=6,
        cleanup_timeout_seconds=1,
    )
    receipts = {}
    with _receiver("reasoning_heartbeat") as (endpoint_template, requests):
        for name, wrapper in (("offline", WRAPPER), ("production", PRODUCTION_WRAPPER)):
            receipts[name] = Step5Client(
                wrapper,
                endpoint=endpoint_template.format(mode="reasoning_heartbeat"),
                credential_path=test_credential,
                transport_config=config,
            ).request([{"role": "user", "content": "offline"}])

    assert len(requests) == 2
    assert all(item["authorization"] == f"Bearer {FAKE_SECRET}" for item in requests)
    comparable = (
        "ok", "http_status", "model", "finish_reason", "usage", "content",
        "reasoning_chars", "content_chars", "transport", "done_received",
        "stream_complete", "failure_kind", "terminal_state", "deadlines",
    )
    for field in comparable:
        assert receipts["offline"][field] == receipts["production"][field]
    assert receipts["offline"]["phase_timing"]["exit_stage"] == receipts["production"]["phase_timing"]["exit_stage"] == "done"
    for receipt in receipts.values():
        phase = receipt["phase_timing"]
        assert phase["headers_ms"] <= phase["first_event_ms"] <= phase["first_reasoning_ms"] <= phase["first_content_ms"] <= phase["done_ms"]

    evidence_root = os.environ.get("RETHLAS_R07_G_EVIDENCE_DIR")
    if evidence_root:
        payload = {
            "schema": "rethlas.r07-g.equivalence.v1",
            "external_model_calls": 0,
            "shared_core": str(SHARED_CORE),
            "shared_core_sha256": hashlib.sha256(SHARED_CORE.read_bytes()).hexdigest(),
            "adapters": {
                name: {
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "receipt": receipts[name],
                }
                for name, path in (("offline", WRAPPER), ("production", PRODUCTION_WRAPPER))
            },
            "compared_fields": list(comparable) + ["phase_timing.exit_stage", "phase_ordering"],
            "result": "equivalent",
        }
        evidence_dir = Path(evidence_root)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "equivalence.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def test_r07_valid_reasoning_refreshes_idle_deadline() -> None:
    config = Step5TransportConfig(
        first_data_timeout_seconds=2,
        idle_timeout_seconds=0.8,
        total_timeout_seconds=6,
        cleanup_timeout_seconds=1,
    )
    with _receiver("reasoning_refresh_idle") as (endpoint_template, requests):
        result = _client(endpoint_template.format(mode="reasoning_refresh_idle"), config).request(
            [{"role": "user", "content": "offline"}]
        )

    assert len(requests) == 1
    assert result["ok"] is True
    assert result["failure_kind"] == "none"
    assert result["phase_timing"]["first_reasoning_ms"] is not None
    assert result["phase_timing"]["first_content_ms"] is not None
    assert RAW_REASONING not in json.dumps(result)


def test_r07_runner_preserves_report_fields_and_never_persists_reasoning(tmp_path: Path) -> None:
    with _receiver("reasoning_heartbeat") as (endpoint_template, requests):
        ledger = Ledger(tmp_path / "ledger.json", problem_id="P1", mode="explore", step5_max=1, gpt_max=0)
        runner = Step5Runner(
            Step5Client(WRAPPER, endpoint=endpoint_template.format(mode="reasoning_heartbeat"), bounded_process=True),
            ledger,
            tmp_path / "run",
        )
        payload = runner.ask("joint_explore", "offline", max_attempts=1)

    assert payload["branch"] == "B"
    assert len(requests) == 1
    call = ledger.state["step5_calls"][0]
    assert call["status"] == "completed"
    assert call["result"]["terminal_state"] == "confirmed"
    assert call["result"]["transport"] == "sse"
    assert call["result"]["done_received"] is True
    assert call["result"]["phase_timing"]["first_reasoning_ms"] is not None
    assert call["result"]["phase_timing"]["first_content_ms"] is not None
    assert call["result"]["phase_timing"]["done_ms"] is not None
    persisted = "\n".join(path.read_text(encoding="utf-8") for path in (tmp_path / "run").rglob("*.json"))
    assert RAW_REASONING not in persisted
    assert FAKE_SECRET not in persisted


@pytest.mark.skipif(
    os.environ.get("RETHLAS_RUN_SLOW_STEP5") != "1",
    reason="opt-in real >150s loopback stream; set RETHLAS_RUN_SLOW_STEP5=1",
)
def test_r07_slow_stream_exceeds_old_150_second_limit(test_credential: Path) -> None:
    config = Step5TransportConfig()
    with _receiver("slow") as (endpoint_template, requests):
        started = time.monotonic()
        result = Step5Client(
            PRODUCTION_WRAPPER,
            endpoint=endpoint_template.format(mode="slow"),
            credential_path=test_credential,
            transport_config=config,
        ).request([{"role": "user", "content": "offline slow stream"}])
        elapsed = time.monotonic() - started

    _record_production_evidence("sustained_valid_slow_150s", config, result, requests, elapsed)
    assert elapsed > 150
    assert result["ok"] is True
    assert result["failure_kind"] == "none"
    assert result["done_received"] is True
    assert result["elapsed_ms"] > 150000
    assert len(requests) == 1
    assert json.loads(result["content"])["branch"] == "B"

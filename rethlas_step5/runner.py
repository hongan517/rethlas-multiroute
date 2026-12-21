from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, List

from .ledger import Ledger, atomic_write_json
from .modes import ModeGuard
from .multiroute import canonical_hash, require_id
from .protocol import DEFAULT_STEP5_MAX_TOKENS, Step5TransportError, extract_json_object, validate_reasoning_response


class Step5ResponseError(RuntimeError):
    """A classified transport/protocol failure with the raw response attached."""

    def __init__(self, message, response, failure_kind, *, detailed_failure_kind=None):
        super().__init__(message)
        self.response = response if isinstance(response, dict) else {}
        self.failure_kind = failure_kind
        self.detailed_failure_kind = detailed_failure_kind or failure_kind


class Step5ProtocolError(Step5ResponseError, ValueError):
    """A classified response-protocol failure that remains a ValueError."""


def _response_failure(message, response, failure_kind, *, detailed_failure_kind=None):
    error_type = Step5ProtocolError if failure_kind in {"truncated", "invalid_json", "schema_error"} else Step5ResponseError
    return error_type(message, response, failure_kind, detailed_failure_kind=detailed_failure_kind)


_DETAILED_TO_LEGACY = {
    "empty_stream": "empty_sse",
    "reasoning_only_length": "empty_sse",
    "truncated_content": "truncated",
    "missing_done": "transport_failure",
    "interrupted_stream": "transport_failure",
    "malformed_json": "invalid_json",
    "rate_limited": "rate_limited",
    "explicit_failure": "http_error",
    "http_error": "http_error",
    "invalid_response": "invalid_response",
    "protocol_error": "protocol_error",
    "schema_error": "schema_error",
    "unknown": "unknown",
}
_UNKNOWN_DETAILED = {
    "interrupted_stream",
    "first_data_timeout",
    "idle_timeout",
    "total_timeout",
    "outer_timeout",
    "malformed_wrapper_json",
    "process_start_failed",
    "insufficient_time",
    "unknown",
}
_KNOWN_DETAILED = set(_DETAILED_TO_LEGACY) - _UNKNOWN_DETAILED


def _is_empty_sse_response(response: Dict[str, Any]) -> bool:
    detailed = str(response.get("failure_kind", ""))
    if detailed in {"empty_stream", "reasoning_only_length"}:
        return True
    error_type = str(response.get("error_type", ""))
    error = str(response.get("error", ""))
    return (
        error_type == "EmptyResponseBody"
        or "emptyresponsebody" in error_type.lower()
        or "no assistant content" in error.lower()
    )


def _reasoning_tokens(usage: Any) -> int:
    if not isinstance(usage, dict):
        return 0
    details = usage.get("completion_tokens_details")
    values = [usage.get("reasoning_tokens"), details.get("reasoning_tokens") if isinstance(details, dict) else None]
    for value in values:
        if type(value) is int and value > 0:
            return value
    return 0


def _has_reasoning(response: Dict[str, Any]) -> bool:
    chars = response.get("reasoning_chars")
    return (type(chars) is int and chars > 0) or _reasoning_tokens(response.get("usage")) > 0


def _next_step5_max_tokens(current: int, response: Dict[str, Any]) -> int:
    detailed = _infer_detailed_failure(response)
    if detailed in {"empty_stream", "reasoning_only_length", "truncated_content"} or response.get("finish_reason") == "length":
        return min(current * 2, 65536)
    return current


def step5_messages(prompt: str) -> list[dict[str, str]]:
    """Build the exact production Step5 message list for one mathematical prompt."""
    return [
        {
            "role": "system",
            "content": (
                "You are a careful mathematical research assistant. Work only from the supplied "
                "problem, references, and memory records. Never claim that a gap is closed without "
                "a complete argument. Return only the requested JSON object."
            ),
        },
        {"role": "user", "content": prompt},
    ]


def step5_request_summary(messages: list[dict], max_tokens: int) -> str:
    """Hash every message and request-shaping parameter without exposing content."""
    return canonical_hash({"messages": messages, "max_tokens": max_tokens, "model": "step-5"})


def classify_step5_response(response: Any) -> tuple[str, str, str]:
    """Return the legacy outcome, detailed failure kind and terminal classification."""
    if not isinstance(response, dict):
        return "invalid_response", "invalid_response", "confirmed_failure"
    detailed = _infer_detailed_failure(response)
    terminal = _terminal_state(response, detailed)
    if terminal == "confirmed" and detailed == "none":
        return "candidate", detailed, terminal
    return _DETAILED_TO_LEGACY.get(detailed, "unknown"), detailed, terminal


def _infer_detailed_failure(response: Dict[str, Any]) -> str:
    explicit = response.get("failure_kind")
    if explicit == "none" and response.get("ok") is True and response.get("done_received") is not False:
        if response.get("stream_complete") is not False and response.get("finish_reason") != "length" and str(response.get("content", "")).strip():
            return "none"
    if isinstance(explicit, str) and explicit != "none" and (explicit in _DETAILED_TO_LEGACY or explicit in _UNKNOWN_DETAILED):
        return explicit
    if response.get("http_status") == 429:
        return "rate_limited"
    if _is_empty_sse_response(response):
        return "reasoning_only_length" if response.get("finish_reason") == "length" and _has_reasoning(response) else "empty_stream"
    error = str(response.get("error", "")).lower()
    if "before [done]" in error:
        return "missing_done"
    if "timeout" in error or "canceled" in error or "cancelled" in error:
        return "total_timeout"
    if "json" in error and any(word in error for word in ("convert", "parse", "invalid", "deserial")):
        return "malformed_json"
    if response.get("transport") == "sse" and response.get("done_received") is False:
        return "missing_done"
    if response.get("transport") == "sse" and response.get("stream_complete") is False:
        return "interrupted_stream"
    if response.get("finish_reason") == "length":
        return "truncated_content" if str(response.get("content", "")).strip() else "reasoning_only_length"
    if response.get("ok") is True:
        return "none" if str(response.get("content", "")).strip() else (
            "reasoning_only_length" if _has_reasoning(response) else "empty_stream"
        )
    return "explicit_failure"


def _terminal_state(response: Dict[str, Any], detailed: str) -> str:
    explicit = response.get("terminal_state")
    if explicit in {"unknown", "not_sent"}:
        return explicit
    if detailed in {"insufficient_time", "process_start_failed"}:
        return "not_sent"
    if detailed in _UNKNOWN_DETAILED:
        return "unknown"
    if explicit == "confirmed_failure":
        return explicit
    if detailed == "none":
        return "confirmed"
    return "confirmed_failure"


def _safe_token(value: Any, *, pattern: str = r"[A-Za-z0-9._:/-]{1,256}") -> str | None:
    import re

    if isinstance(value, str) and re.fullmatch(pattern, value):
        return value
    return None


def _safe_numeric_tree(value: Any) -> Any:
    if value is None or type(value) in (int, float):
        return value
    if isinstance(value, dict):
        return {str(key): _safe_numeric_tree(item) for key, item in value.items() if isinstance(key, str)}
    if isinstance(value, list):
        return [_safe_numeric_tree(item) for item in value]
    return None


def _safe_response(response: Any) -> Dict[str, Any]:
    if not isinstance(response, dict):
        return {}
    detailed = _infer_detailed_failure(response)
    safe: Dict[str, Any] = {}
    if type(response.get("ok")) is bool:
        safe["ok"] = response["ok"]
    for key in ("http_status", "reasoning_chars", "content_chars", "elapsed_ms", "exit_code"):
        value = response.get(key)
        if type(value) in (int, float):
            safe[key] = value
    for key in ("request_id", "model", "finish_reason", "transport", "error_type"):
        token = _safe_token(response.get(key), pattern=r"[A-Za-z0-9._:/-]{1,256}")
        if token is not None:
            safe[key] = token
    for key in ("done_received", "stream_complete"):
        if type(response.get(key)) is bool:
            safe[key] = response[key]
    if isinstance(response.get("content"), str):
        safe["content"] = response["content"]
    if "usage" in response:
        safe["usage"] = _safe_numeric_tree(response["usage"])
    if "phase_timing" in response and isinstance(response["phase_timing"], dict):
        phase = _safe_numeric_tree(response["phase_timing"])
        exit_stage = _safe_token(response["phase_timing"].get("exit_stage"), pattern=r"[A-Za-z0-9_:-]{1,64}")
        if exit_stage is not None:
            phase["exit_stage"] = exit_stage
        safe["phase_timing"] = phase
    if "deadlines" in response and isinstance(response["deadlines"], dict):
        safe["deadlines"] = _safe_numeric_tree(response["deadlines"])
    terminal = _terminal_state(response, detailed)
    if detailed == "none":
        safe["failure_kind"] = "none"
        safe["terminal_state"] = "confirmed"
    else:
        safe["failure_kind"] = detailed
        safe["terminal_state"] = terminal
        safe["error"] = f"Step5 transport failure: {detailed}"
    return safe


def _write_diagnostic(run_dir: Path, call_id: str, response: Any, *, detailed: str | None = None) -> None:
    detailed = detailed or (_infer_detailed_failure(response) if isinstance(response, dict) else "unknown")
    terminal = _terminal_state(response, detailed) if isinstance(response, dict) else "unknown"
    _write_json(
        run_dir / "step5" / f"{call_id}.diagnostic.json",
        {
            "event": "step5_transport_diagnostic",
            "local_diagnostic": True,
            "remote_terminal_proof": False,
            "auto_resend_allowed": False,
            "failure_kind": detailed,
            "terminal_state": terminal,
            "response": _safe_response(response),
        },
    )


def _write_json(path: Path, payload: Any) -> None:
    atomic_write_json(path, payload)


class Step5Runner:
    def __init__(self, client: Any, ledger: Ledger, run_dir: Path, *, guard: ModeGuard | None = None) -> None:
        self.client = client
        self.ledger = ledger
        self.run_dir = Path(run_dir)
        self.problem_id = ledger.state["problem_id"]
        self.guard = guard

    def ask(
        self,
        reason: str,
        prompt: str,
        *,
        max_tokens: int = DEFAULT_STEP5_MAX_TOKENS,
        validator: Callable[[Dict[str, Any]], Dict[str, Any]] = validate_reasoning_response,
        max_attempts: int = 1,
        content_parser: Callable[[str], Dict[str, Any]] | None = None,
        salvage_callback: Callable[[str, str, str], None] | None = None,
        call_id: str | None = None,
        dispatch_identity: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if call_id is not None:
            require_id(call_id, "call_id")
        messages = step5_messages(prompt)
        identity = dict(dispatch_identity or {})
        if identity:
            actual_summary = step5_request_summary(messages, max_tokens)
            if identity.get("request_summary_sha256") != actual_summary:
                raise ValueError("dispatch request summary mismatch")
            identity["request_summary_sha256"] = actual_summary
        retryable_detailed = {
            "empty_stream",
            "reasoning_only_length",
            "truncated_content",
            "missing_done",
            "malformed_json",
        }
        for attempt in range(1, max_attempts + 1):
            call_reason = reason if attempt == 1 else f"{reason}_retry_{attempt}"
            if self.guard is not None:
                channel = "retry" if attempt > 1 else ("subtask" if "subtask" in reason else "draft")
                self.guard.authorize("step5_request", channel)
            call = self.ledger.reserve_step5(
                call_reason,
                {
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "max_tokens": max_tokens,
                    "attempt": attempt,
                },
                call_id=call_id if attempt == 1 else None,
            )
            call_id = require_id(call["call_id"], "call_id")
            response_path = Path("step5") / f"{call_id}.json"
            absolute_path = self.run_dir / response_path
            wire_request = {"request": {"messages": messages, "max_tokens": max_tokens}}
            if identity:
                wire_request["dispatch"] = identity
            _write_json(absolute_path, wire_request)
            try:
                response = self.client.request(messages, max_tokens=max_tokens)
                safe_response = _safe_response(response)
                wire_response = {**wire_request, "response": safe_response}
                _write_json(absolute_path, wire_response)
                if not isinstance(response, dict):
                    raise _response_failure(
                        "Step 5 API returned a non-object response", response, "invalid_response",
                        detailed_failure_kind="invalid_response")
                detailed = _infer_detailed_failure(response)
                terminal = _terminal_state(response, detailed)
                if terminal == "unknown":
                    raise Step5TransportError(
                        f"Step 5 stream ended without a trustworthy terminal state: {detailed}",
                        response, failure_kind=detailed)
                if terminal == "not_sent":
                    raise Step5TransportError(
                        "Step 5 transport did not send the request", response, failure_kind=detailed)
                if response.get("ok") is not True:
                    legacy = _DETAILED_TO_LEGACY.get(detailed, "http_error")
                    raise _response_failure(
                        f"Step 5 API failed: HTTP {response.get('http_status')} ({detailed})",
                        response, legacy, detailed_failure_kind=detailed)
                status = response.get("http_status")
                if type(status) is not int or status != 200:
                    raise _response_failure(
                        f"unexpected Step 5 HTTP status: {response.get('http_status')}", response, "http_error",
                        detailed_failure_kind="http_error")
                if response.get("model") != "step-5":
                    raise _response_failure(
                        f"unexpected Step 5 model: {response.get('model')!r}", response, "protocol_error",
                        detailed_failure_kind="protocol_error")
                content = response.get("content", "")
                if not isinstance(content, str):
                    raise _response_failure(
                        "Step 5 content must be a string", response, "invalid_response",
                        detailed_failure_kind="invalid_response")
                if response.get("transport") == "sse" and response.get("done_received") is False:
                    raise _response_failure(
                        "Step 5 SSE stream ended before [DONE]", response, "transport_failure",
                        detailed_failure_kind="missing_done")
                if response.get("failure_kind") not in (None, "none"):
                    raise _response_failure(
                        f"Step 5 success receipt reported failure: {response.get('failure_kind')}",
                        response, _DETAILED_TO_LEGACY.get(detailed, "protocol_error"),
                        detailed_failure_kind=detailed)
                if response.get("finish_reason") == "length":
                    detailed = "reasoning_only_length" if not content.strip() else "truncated_content"
                    legacy = "empty_sse" if detailed == "reasoning_only_length" else "truncated"
                    raise _response_failure(
                        "Step 5 output was truncated; refusing to accept incomplete reasoning",
                        response, legacy, detailed_failure_kind=detailed)
                if not content.strip():
                    detailed = "reasoning_only_length" if _has_reasoning(response) else "empty_stream"
                    raise _response_failure(
                        "Step 5 stream contained no assistant content", response, "empty_sse",
                        detailed_failure_kind=detailed)
                failure_kind = "schema_error"
                try:
                    if content_parser is not None:
                        payload = content_parser(content)
                    else:
                        try:
                            raw_payload = extract_json_object(content)
                        except ValueError as exc:
                            raise _response_failure(
                                str(exc), response, "invalid_json", detailed_failure_kind="malformed_json") from exc
                        payload = validator(raw_payload)
                except ValueError as exc:
                    if salvage_callback is not None:
                        salvage_callback(content, call_id, str(exc))
                    if attempt < max_attempts:
                        self.ledger.fail_step5(call_id, f"format_error: {type(exc).__name__}")
                        max_tokens = _next_step5_max_tokens(max_tokens, response)
                        messages.extend(
                            [
                                {"role": "assistant", "content": content},
                                {
                                    "role": "user",
                                    "content": (
                                        "Your previous response was invalid or incomplete: "
                                        f"{exc}. Return the corrected JSON object only, with every required field."
                                    ),
                                },
                            ]
                        )
                        continue
                    if isinstance(exc, Step5ResponseError):
                        raise
                    raise _response_failure(str(exc), response, failure_kind) from exc
                result = {
                    "http_status": response.get("http_status"),
                    "request_id": response.get("request_id"),
                    "elapsed_ms": response.get("elapsed_ms"),
                    "model": response.get("model"),
                    "finish_reason": response.get("finish_reason"),
                    "usage": safe_response.get("usage"),
                    "response_path": response_path.as_posix(),
                    "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    "failure_kind": "none",
                    "terminal_state": "confirmed",
                }
                for key in (
                    "transport",
                    "done_received",
                    "stream_complete",
                    "reasoning_chars",
                    "content_chars",
                    "phase_timing",
                    "deadlines",
                ):
                    if key in safe_response:
                        result[key] = safe_response[key]
                self.ledger.complete_step5(call_id, result)
                return payload
            except Step5TransportError as exc:
                if salvage_callback is not None:
                    content = exc.response.get("content", "")
                    if isinstance(content, str) and content:
                        salvage_callback(content, call_id, exc.detailed_failure_kind)
                _write_diagnostic(self.run_dir, call_id, exc.response, detailed=exc.detailed_failure_kind)
                self.ledger.fail_step5(call_id, f"transport_error:{exc.detailed_failure_kind}")
                raise
            except Step5ResponseError as exc:
                detailed = exc.detailed_failure_kind
                if salvage_callback is not None and detailed in {"missing_done", "truncated_content"}:
                    content = exc.response.get("content", "")
                    if isinstance(content, str) and content:
                        salvage_callback(content, call_id, detailed)
                retryable = detailed in retryable_detailed or exc.response.get("http_status") in (500, 502, 503, 504)
                if retryable and attempt < max_attempts:
                    _write_diagnostic(self.run_dir, call_id, exc.response, detailed=detailed)
                    self.ledger.fail_step5(call_id, f"transport_error:{detailed}")
                    max_tokens = _next_step5_max_tokens(max_tokens, exc.response)
                    if detailed in {"empty_stream", "reasoning_only_length"}:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "The previous request returned no assistant content. "
                                    "Retry the same task with the larger token budget and return "
                                    "the complete requested JSON object."
                                ),
                            }
                        )
                    continue
                _write_diagnostic(self.run_dir, call_id, exc.response, detailed=detailed)
                self.ledger.fail_step5(call_id, f"transport_error:{detailed}")
                raise
            except Exception as exc:
                _write_diagnostic(self.run_dir, call_id, {}, detailed="unknown")
                self.ledger.fail_step5(call_id, f"{type(exc).__name__}:unknown")
                raise
        raise RuntimeError("unreachable")

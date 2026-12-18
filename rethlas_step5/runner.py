from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, List

from .ledger import Ledger, atomic_write_json
from .modes import ModeGuard
from .multiroute import require_id
from .protocol import extract_json_object, validate_reasoning_response


def _is_empty_sse_response(response: Dict[str, Any]) -> bool:
    error_type = str(response.get("error_type", ""))
    error = str(response.get("error", ""))
    return (
        error_type == "EmptyResponseBody"
        or "emptyresponsebody" in error_type.lower()
        or "no assistant content" in error.lower()
    )


def _next_step5_max_tokens(current: int, response: Dict[str, Any]) -> int:
    if _is_empty_sse_response(response) or response.get("finish_reason") == "length":
        return min(current * 2, 65536)
    return current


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
        max_tokens: int = 8192,
        validator: Callable[[Dict[str, Any]], Dict[str, Any]] = validate_reasoning_response,
        max_attempts: int = 1,
        content_parser: Callable[[str], Dict[str, Any]] | None = None,
        salvage_callback: Callable[[str, str, str], None] | None = None,
        call_id: str | None = None,
    ) -> Dict[str, Any]:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if call_id is not None:
            require_id(call_id, "call_id")
        messages = [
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
            _write_json(absolute_path, {"request": {"messages": messages, "max_tokens": max_tokens}})
            try:
                response = self.client.request(messages, max_tokens=max_tokens)
                _write_json(absolute_path, {"request": {"messages": messages, "max_tokens": max_tokens}, "response": response})
                if not isinstance(response, dict):
                    raise RuntimeError("Step 5 API returned a non-object response")
                if response.get("ok") is not True:
                    retryable = (
                        _is_empty_sse_response(response)
                        or response.get("http_status") in (429, 500, 502, 503, 504)
                    )
                    error = f"Step 5 API failed: HTTP {response.get('http_status')} {response.get('error', '')}"
                    if retryable and attempt < max_attempts:
                        self.ledger.fail_step5(call_id, error)
                        max_tokens = _next_step5_max_tokens(max_tokens, response)
                        if _is_empty_sse_response(response):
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
                    raise RuntimeError(error)
                status = response.get("http_status")
                if type(status) is not int or status != 200:
                    raise RuntimeError(f"unexpected Step 5 HTTP status: {response.get('http_status')}")
                if response.get("model") != "step-5":
                    raise RuntimeError(f"unexpected Step 5 model: {response.get('model')!r}")
                content = response.get("content", "")
                try:
                    if response.get("finish_reason") == "length":
                        if salvage_callback is not None:
                            salvage_callback(content, call_id, "Step 5 output was truncated")
                        raise ValueError("Step 5 output was truncated; refusing to accept incomplete reasoning")
                    if content_parser is not None:
                        payload = content_parser(content)
                    else:
                        payload = validator(extract_json_object(content))
                except ValueError as exc:
                    if salvage_callback is not None and response.get("finish_reason") != "length":
                        salvage_callback(content, call_id, str(exc))
                    if attempt < max_attempts:
                        self.ledger.fail_step5(call_id, f"format_error: {exc}")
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
                    raise
                result = {
                    "http_status": response.get("http_status"),
                    "request_id": response.get("request_id"),
                    "elapsed_ms": response.get("elapsed_ms"),
                    "model": response.get("model"),
                    "finish_reason": response.get("finish_reason"),
                    "usage": response.get("usage"),
                    "response_path": response_path.as_posix(),
                    "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                }
                self.ledger.complete_step5(call_id, result)
                return payload
            except Exception as exc:
                self.ledger.fail_step5(call_id, f"{type(exc).__name__}: {exc}")
                raise
        raise RuntimeError("unreachable")

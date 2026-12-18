"""Runtime counters and fail-closed sentinels for offline acceptance demos."""
from __future__ import annotations

import socket
import subprocess
import threading
import urllib.request
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

from .multiroute import MultirouteError


_ACTIONS = (
    "real_requests",
    "real_worker_starts",
    "formal_verifications",
    "final_reviews",
    "formal_publications",
    "network_requests",
    "process_starts",
    "verification_service_starts",
)


class ExternalActionBlocked(MultirouteError):
    """Raised when an offline demo attempts a real external side effect."""


class ExternalActionAudit:
    """Thread-safe runtime evidence for external actions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters = {action: 0 for action in _ACTIONS}
        self._events: list[dict[str, Any]] = []

    def record(self, action: str, count: int = 1, *, detail: str | None = None) -> None:
        if action not in self._counters:
            raise MultirouteError(f"unknown external action: {action}")
        if type(count) is not int or count < 0:
            raise MultirouteError("external action count must be a non-negative integer")
        with self._lock:
            self._counters[action] += count
            self._events.append({"sequence": len(self._events) + 1, "action": action,
                                 "count": count, "detail": detail})

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"counters": dict(self._counters),
                    "events": [dict(event) for event in self._events]}


def _blocker(audit: ExternalActionAudit, action: str, detail: str | None = None):
    def blocked(*_args, **_kwargs):
        audit.record(action, detail=detail)
        raise ExternalActionBlocked(f"offline acceptance blocked external action: {action}")
    return blocked


def _worker_request_blocker(audit: ExternalActionAudit):
    def blocked(client, op, *args, **kwargs):
        audit.record("real_requests", detail=f"worker:{op}")
        if op == "verify_proof":
            audit.record("formal_verifications", detail="verify_request")
        elif op == "publish_verified":
            audit.record("formal_publications", detail="publish_request")
        raise ExternalActionBlocked(f"offline acceptance blocked external worker request: {op}")
    return blocked


def _process_blocker(audit: ExternalActionAudit):
    def blocked(command=None, *args, **kwargs):
        audit.record("process_starts", detail="process")
        rendered = " ".join(str(part) for part in command) if isinstance(command, (list, tuple)) else str(command)
        if "worker.py" in rendered:
            audit.record("real_worker_starts", detail="worker")
        elif "codex" in rendered.lower():
            audit.record("final_reviews", detail="codex_process")
        elif "uvicorn" in rendered or "verification" in rendered.lower():
            audit.record("verification_service_starts", detail="verification_service")
        raise ExternalActionBlocked("offline acceptance blocked external process start")
    return blocked


@contextmanager
def external_action_sentinel(audit: ExternalActionAudit):
    """Block network/process side effects while recording every attempt."""
    from . import codex_client, protocol, verification_service

    with ExitStack() as stack:
        stack.enter_context(patch(
            "socket.socket", new=_blocker(audit, "network_requests", "socket")))
        stack.enter_context(patch(
            "socket.create_connection", new=_blocker(audit, "network_requests", "connection")))
        stack.enter_context(patch(
            "urllib.request.urlopen", new=_blocker(audit, "network_requests", "http")))
        stack.enter_context(patch(
            "subprocess.Popen", new=_process_blocker(audit)))
        stack.enter_context(patch.object(
            protocol.Step5Client, "request", new=_blocker(audit, "real_requests", "step5")))
        stack.enter_context(patch.object(
            protocol.WorkerClient, "request", new=_worker_request_blocker(audit)))
        stack.enter_context(patch.object(
            protocol.WorkerClient, "__init__", new=_blocker(audit, "real_worker_starts", "worker")))
        stack.enter_context(patch.object(
            protocol.WorkerClient, "verify_proof", new=_blocker(audit, "formal_verifications", "verify")))
        stack.enter_context(patch.object(
            protocol.WorkerClient, "publish_verified", new=_blocker(audit, "formal_publications", "publish")))
        stack.enter_context(patch.object(
            codex_client.CodexClient, "run", new=_blocker(audit, "final_reviews", "codex")))
        stack.enter_context(patch.object(
            verification_service.VerificationService, "start",
            new=_blocker(audit, "verification_service_starts", "verification_service")))
        yield audit

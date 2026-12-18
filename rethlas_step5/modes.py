from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List


class ExternalActionBlocked(RuntimeError):
    """Raised before an external action or its budget reservation."""

    def __init__(self, mode: str, action: str, channel: str | None, reason: str) -> None:
        self.mode = mode
        self.action = action
        self.channel = channel
        self.reason = reason
        super().__init__(f"mode={mode} blocks action={action} channel={channel!r}: {reason}")


@dataclass(frozen=True)
class ModePolicy:
    step5: bool
    gpt: bool
    codex: bool
    verification: bool
    publish: bool
    worker: bool


_ACTION_CAPABILITY: Dict[str, str] = {
    "step5_request": "step5",
    "step5_transport": "step5",
    "gpt_task": "gpt",
    "codex_process": "codex",
    "verification_request": "verification",
    "verification_service": "verification",
    "publish": "publish",
    "worker_process": "worker",
}

_KNOWN_CHANNELS = {
    "normal",
    "route",
    "route_missing",
    "resume",
    "resume_review",
    "retry",
    "timeout_retry",
    "subtask",
    "negative_control",
    "final_review",
    "fallback",
    "draft",
    "revise",
    "replay",
    "probe",
    "memory",
    "artifact",
}


class ModeGuard:
    """Central allow/deny gate for model, process, verification and publish actions."""

    def __init__(
        self,
        mode: str,
        *,
        step5_enabled: bool = False,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if mode not in {"strict", "explore", "replay"}:
            raise ValueError("mode must be 'strict', 'explore', or 'replay'")
        if not isinstance(step5_enabled, bool):
            raise ValueError("step5_enabled must be a boolean")
        self.mode = mode
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.step5_enabled = step5_enabled
        if mode == "strict":
            self.policy = ModePolicy(True, True, True, True, True, True)
        elif mode == "explore":
            self.policy = ModePolicy(
                step5=self.step5_enabled,
                gpt=False,
                codex=False,
                verification=False,
                publish=False,
                worker=self.step5_enabled,
            )
        else:
            self.policy = ModePolicy(False, False, False, False, False, False)
        self.attempts: List[Dict[str, Any]] = []

    def authorize(self, action: str, channel: str | None = None) -> None:
        capability = _ACTION_CAPABILITY.get(action)
        if capability is None:
            reason = "unknown action"
        elif channel is not None and channel not in _KNOWN_CHANNELS:
            reason = "unknown channel"
        elif not getattr(self.policy, capability):
            reason = f"capability {capability!r} is disabled"
        else:
            reason = ""
        allowed = reason == ""
        self.attempts.append(
            {
                "sequence": len(self.attempts) + 1,
                "at_utc": self.clock().isoformat(),
                "mode": self.mode,
                "action": action,
                "channel": channel,
                "allowed": allowed,
                "reason": reason,
            }
        )
        if not allowed:
            raise ExternalActionBlocked(self.mode, action, channel, reason)

    @property
    def allowed_count(self) -> int:
        return sum(1 for item in self.attempts if item["allowed"])

    @property
    def blocked_count(self) -> int:
        return sum(1 for item in self.attempts if not item["allowed"])

    def summary(self) -> Dict[str, Any]:
        by_action: Dict[str, Dict[str, int]] = {}
        for item in self.attempts:
            row = by_action.setdefault(item["action"], {"allowed": 0, "blocked": 0})
            row["allowed" if item["allowed"] else "blocked"] += 1
        return {
            "mode": self.mode,
            "allowed": self.allowed_count,
            "blocked": self.blocked_count,
            "by_action": by_action,
            "attempts": list(self.attempts),
        }

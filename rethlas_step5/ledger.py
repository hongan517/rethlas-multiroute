from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from .safe_fs import atomic_write_json as _atomic_write_json
from .safe_fs import read_json_no_follow
from .multiroute import FileLock, require_id


def is_valid_task_id(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


class BudgetExceeded(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: Any, *, sort_keys: bool = False) -> None:
    _atomic_write_json(Path(path), payload, sort_keys=sort_keys)


class Ledger:
    def __init__(
        self,
        path: Path,
        *,
        problem_id: str,
        mode: str,
        run_id: str | None = None,
        step5_max: int,
        gpt_max: int,
        max_seconds: int = 10800,
    ) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self.state: Dict[str, Any] = {
            "schema_version": 1,
            "problem_id": problem_id,
            "mode": mode,
            "status": "initialized",
            "stage": "load",
            "created_at_utc": utc_now(),
            "updated_at_utc": utc_now(),
            "budgets": {
                "step5_max": step5_max,
                "step5_used": 0,
                "gpt_max": gpt_max,
                "gpt_used": 0,
                "max_seconds": max_seconds,
            },
            "step5_calls": [],
            "gpt_tasks": [],
            "mcp_calls": [],
            "artifacts": {},
            "checkpoints": {},
            "last_error": None,
        }
        if run_id is not None:
            if not isinstance(run_id, str) or not run_id.strip():
                raise ValueError("run_id must be a non-empty string")
            self.state["run_id"] = run_id
        self.save()

    @classmethod
    def load(cls, path: Path) -> "Ledger":
        path = Path(path)
        obj = cls.__new__(cls)
        obj.path = path
        obj._lock = threading.RLock()
        obj.state = read_json_no_follow(path)
        return obj

    def save(self) -> None:
        self.state["updated_at_utc"] = utc_now()
        atomic_write_json(self.path, self.state)

    def set_status(self, status: str, stage: str | None = None, error: str | None = None) -> None:
        self.state["status"] = status
        if stage is not None:
            self.state["stage"] = stage
        if error is not None:
            self.state["last_error"] = error
        elif status in {"running", "completed"}:
            self.state.pop("last_error", None)
        self.save()

    def ensure_time_budget(self) -> None:
        if self.state.get("pause_requested"):
            raise BudgetExceeded("pause requested")
        created = datetime.fromisoformat(self.state["created_at_utc"])
        now = datetime.now(timezone.utc)
        elapsed = (now - created).total_seconds()
        if elapsed > self.state["budgets"]["max_seconds"]:
            raise BudgetExceeded("single-problem time budget exhausted")

    def request_pause(self) -> None:
        self.state["pause_requested"] = True
        self.save()

    def clear_pause(self) -> None:
        self.state["pause_requested"] = False
        self.save()

    def set_checkpoint(self, name: str, payload: Dict[str, Any]) -> None:
        self.state.setdefault("checkpoints", {})[name] = payload
        self.save()

    def get_checkpoint(self, name: str) -> Any:
        return self.state.get("checkpoints", {}).get(name)

    def reserve_step5(self, reason: str, metadata: Dict[str, Any] | None = None, *, call_id: str | None = None) -> Dict[str, Any]:
        with self._lock, FileLock(self.path.with_name(self.path.name + ".lock")):
            # The lock covers reload, budget/identity checks, increment, and
            # atomic save so independently loaded instances cannot overspend.
            self.state = read_json_no_follow(self.path)
            self.ensure_time_budget()
            budgets = self.state["budgets"]
            if budgets["step5_used"] >= budgets["step5_max"]:
                raise BudgetExceeded("Step 5 request budget exhausted")
            if call_id is not None:
                require_id(call_id, "call_id")
                if any(call["call_id"] == call_id for call in self.state["step5_calls"]):
                    raise ValueError("call_id already exists")
            budgets["step5_used"] += 1
            call = {
                "call_id": call_id or uuid.uuid4().hex,
                "reserved_at_utc": utc_now(),
                "reason": reason,
                "status": "reserved",
                "metadata": metadata or {},
            }
            self.state["step5_calls"].append(call)
            self.save()
            return call

    def complete_step5(self, call_id: str, result: Dict[str, Any]) -> None:
        with self._lock, FileLock(self.path.with_name(self.path.name + ".lock")):
            self.state = read_json_no_follow(self.path)
            for call in self.state["step5_calls"]:
                if call["call_id"] == call_id:
                    call["status"] = "completed"
                    call["completed_at_utc"] = utc_now()
                    call["result"] = result
                    self.save()
                    return
            raise KeyError(call_id)

    def fail_step5(self, call_id: str, error: str) -> None:
        with self._lock, FileLock(self.path.with_name(self.path.name + ".lock")):
            self.state = read_json_no_follow(self.path)
            for call in self.state["step5_calls"]:
                if call["call_id"] == call_id:
                    call["status"] = "failed"
                    call["completed_at_utc"] = utc_now()
                    call["error"] = error
                    self.save()
                    return
            raise KeyError(call_id)

    def reserve_gpt(self, kind: str, metadata: Dict[str, Any] | None = None) -> Dict[str, Any]:
        self.ensure_time_budget()
        budgets = self.state["budgets"]
        if budgets["gpt_used"] >= budgets["gpt_max"]:
            raise BudgetExceeded("GPT task budget exhausted")
        budgets["gpt_used"] += 1
        task = {
            "task_id": uuid.uuid4().hex,
            "kind": kind,
            "reserved_at_utc": utc_now(),
            "status": "reserved",
            "metadata": metadata or {},
        }
        self.state["gpt_tasks"].append(task)
        self.save()
        return task

    def complete_gpt(self, task_id: str, result: Dict[str, Any]) -> None:
        for task in self.state["gpt_tasks"]:
            if task["task_id"] == task_id:
                task["status"] = "completed"
                task["completed_at_utc"] = utc_now()
                task["result"] = result
                self.save()
                return
        raise KeyError(task_id)

    def fail_gpt(self, task_id: str, error: str, status: str = "failed") -> None:
        for task in self.state["gpt_tasks"]:
            if task["task_id"] == task_id:
                task["status"] = status
                task["completed_at_utc"] = utc_now()
                task["error"] = error
                self.save()
                return
        raise KeyError(task_id)

    def record_mcp(self, tool: str, arguments: Dict[str, Any], result: Dict[str, Any]) -> None:
        self.state["mcp_calls"].append(
            {
                "timestamp_utc": utc_now(),
                "tool": tool,
                "arguments": arguments,
                "result": result,
            }
        )
        self.save()

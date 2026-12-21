"""Atomic request budgeting for offline multiroute coordination."""
from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone

from .multiroute import FileLock, MultirouteError, atomic_json, read_json, require_id


class BudgetLedger:
    def __init__(self, store, request_limit=None, concurrency=None):
        self.store = store
        configured = store.read_group()["config"]
        self.request_limit = configured.get("request_limit") if request_limit is None else request_limit
        self.configured_concurrency = configured.get("concurrency", 1) if concurrency is None else concurrency
        for value, name in ((self.request_limit, "request_limit"), (self.configured_concurrency, "concurrency")):
            if type(value) is not int or value < 1:
                raise MultirouteError(f"invalid {name}")
        if self.request_limit > configured.get("request_limit", self.request_limit):
            raise MultirouteError("budget exceeds frozen configuration")
        if self.configured_concurrency > configured.get("concurrency", self.configured_concurrency):
            raise MultirouteError("concurrency exceeds frozen configuration")
        self._lock = threading.RLock()
        self._state_path = self.store.path / "budget_state.json"
        self._state()

    def _state(self):
        if not self._state_path.exists():
            return {"paused": False, "pause_reason": None, "empty_circuit_reset_after": 0}
        state = read_json(self._state_path)
        if not isinstance(state, dict) or type(state.get("paused")) is not bool:
            raise MultirouteError("invalid budget state")
        if state.get("pause_reason") is not None and (not isinstance(state["pause_reason"], str) or not state["pause_reason"]):
            raise MultirouteError("invalid budget pause reason")
        reset_after = state.get("empty_circuit_reset_after", 0)
        if type(reset_after) is not int or reset_after < 0:
            raise MultirouteError("invalid budget circuit reset marker")
        return {"paused": state["paused"], "pause_reason": state.get("pause_reason"),
                "empty_circuit_reset_after": reset_after}

    def _write_state(self, state):
        atomic_json(self._state_path, state)

    def _assert_no_physical_leases(self):
        path = self.store.path / "physical_leases.json"
        if not path.exists():
            return
        payload = read_json(path)
        if not isinstance(payload, dict) or not isinstance(payload.get("leases"), dict):
            raise MultirouteError("invalid physical lease state")
        for request_id, lease in payload["leases"].items():
            require_id(request_id, "request_id")
            if not isinstance(lease, dict):
                raise MultirouteError("invalid physical lease state")
        if payload["leases"]:
            raise MultirouteError("physical requests still in flight")

    def _events(self):
        return self.store._rows("requests.jsonl")

    def _latest(self):
        latest = {}
        for event in self._events():
            latest[event["request_id"]] = event
        return latest

    def summary(self):
        with self._lock:
            state = self._state()
            events = self._events()
            latest = {}
            for event in events:
                latest[event["request_id"]] = event
            reserved = len(latest)
            terminal = sum(e["status"] in ("completed", "failed") for e in latest.values())
            pending = sum(e["status"] == "pending_reconciliation" for e in latest.values())
            active = sum(e["status"] == "in_flight" for e in latest.values())
            source_ids = set()
            new_ids = set()
            inherited_ids = set()
            empty = 0
            failure_kinds = {}
            for event in latest.values():
                new_ids.add(event["request_id"])
                source_ids.add(event["request_id"])
                source_ids.update(event.get("inherited_ids", []))
                inherited_ids.update(event.get("inherited_ids", []))
                if event["status"] in ("pending_reconciliation", "in_flight"):
                    continue
                empty += event.get("empty_body", False)
                kind = event.get("failure_kind")
                if kind:
                    failure_kinds[kind] = failure_kinds.get(kind, 0) + 1
            consecutive = 0
            for event in reversed(events[state["empty_circuit_reset_after"]:]):
                if event.get("event") != "result":
                    continue
                if event.get("empty_body"):
                    consecutive += 1
                else:
                    break
            paused_reason = state["pause_reason"] if state["paused"] else None
            if consecutive >= 3:
                paused_reason = "empty_response_circuit_open"
            effective = 1 if consecutive >= 2 else self.configured_concurrency
            return {"limit": self.request_limit, "reserved": reserved, "completed_or_failed": terminal,
                    "new_calls": len(new_ids), "inherited_calls": len(inherited_ids),
                    "source_call_count": len(source_ids | new_ids), "in_flight": active,
                    "pending_reconciliation": pending, "empty_bodies": empty,
                    "failure_kinds": failure_kinds,
                    "effective_concurrency": effective, "paused_reason": paused_reason,
                    "remaining": max(0, self.request_limit - reserved)}

    def reserve(self, route_id, stage, inherited_ids=None, retry_of=None, client_id=None,
                run_id=None, cycle=None):
        self.store.assert_within_deadline()
        self.store.route(route_id)
        if not isinstance(stage, str) or not stage:
            raise MultirouteError("invalid request stage")
        if run_id is not None:
            require_id(run_id, "run_id")
        if cycle is not None and (type(cycle) is not int or cycle < 1):
            raise MultirouteError("invalid request cycle")
        with self._lock, FileLock(self.store.path / ".lock"):
            # All authorization checks must run after acquiring the shared
            # lock: pause, lease, or deadline state may have changed while waiting.
            self.store.assert_within_deadline()
            self.store.route(route_id)
            # Enforce physical in-flight leases in the same cross-instance
            # critical section as the budget check and append. A scheduler that
            # passed its entry check before a timeout must not dispatch later.
            self._assert_no_physical_leases()
            summary = self.summary()
            if summary["paused_reason"]:
                raise MultirouteError(summary["paused_reason"] or "coordinator paused")
            if summary["pending_reconciliation"]:
                raise MultirouteError("reconcile unknown requests before new requests")
            if summary["in_flight"] >= summary["effective_concurrency"]:
                raise MultirouteError("concurrency limit reached")
            if summary["reserved"] >= self.request_limit:
                raise MultirouteError("request budget exhausted")
            inherited = set(inherited_ids or ())
            if any(not isinstance(x, str) or not x for x in inherited):
                raise MultirouteError("invalid inherited request ids")
            request_id = uuid.uuid4().hex
            source_ids = set()
            for event in self._latest().values():
                source_ids.add(event["request_id"])
                source_ids.update(event.get("inherited_ids", []))
            if len(source_ids | inherited | {request_id}) > self.request_limit:
                raise MultirouteError("request budget exhausted by source chain")
            attempted = {e["route_id"] for e in self._events()}
            other_unattempted = len(self.store.routes()) - len(attempted) - (0 if route_id in attempted else 1)
            if summary["reserved"] >= self.request_limit - other_unattempted:
                raise MultirouteError("fair first-attempt reserve would be exhausted")
            if retry_of and retry_of not in self._latest():
                raise MultirouteError("retry source is missing")
            now = datetime.now(timezone.utc).isoformat()
            row = {"request_id": request_id, "route_id": route_id, "stage": stage,
                   "run_id": run_id, "cycle": cycle,
                   "event": "reserve", "status": "in_flight", "reserved_at_utc": now,
                   "started_at_utc": now, "finished_at_utc": None,
                   "inherited_ids": sorted(inherited), "retry_of": retry_of,
                   "client_id": client_id, "attempt": 1}
            self.store._append_unlocked("requests.jsonl", row)
            return dict(row)

    def _read_physical_leases(self):
        path = self.store.path / "physical_leases.json"
        if not path.exists():
            return {}
        payload = read_json(path)
        if not isinstance(payload, dict) or not isinstance(payload.get("leases"), dict):
            raise MultirouteError("invalid physical lease state")
        leases = payload["leases"]
        for request_id, lease in leases.items():
            require_id(request_id, "request_id")
            if not isinstance(lease, dict):
                raise MultirouteError("invalid physical lease state")
        return dict(leases)

    def _transition(self, request_id, event, status, *, physical_lease=None, **fields):
        with self._lock, FileLock(self.store.path / ".lock"):
            latest = self._latest()
            if request_id not in latest:
                raise MultirouteError("unknown request")
            current = latest[request_id]
            if current["status"] != "in_flight" and not (event == "reconcile" and current["status"] == "pending_reconciliation"):
                raise MultirouteError("request is not in flight")
            row = {**current, "event": event, "status": status, **fields}
            if physical_lease is not None:
                if not isinstance(physical_lease, dict):
                    raise MultirouteError("invalid physical lease")
                route_id = require_id(physical_lease.get("route_id"), "route_id")
                run_id = require_id(physical_lease.get("run_id"), "run_id")
                cycle = physical_lease.get("cycle")
                if type(cycle) is not int or cycle < 1:
                    raise MultirouteError("invalid physical lease cycle")
                leases = self._read_physical_leases()
                leases[request_id] = {"route_id": route_id, "run_id": run_id, "cycle": cycle,
                                      "leased_at_utc": datetime.now(timezone.utc).isoformat()}
                # Fail closed if the subsequent ledger append fails: a durable
                # lease without a timeout row is safer than an unleased worker.
                atomic_json(self.store.path / "physical_leases.json", {"leases": leases})
            self.store._append_unlocked("requests.jsonl", row)
            return row

    def finish(self, request_id, response, technical_error=None, failure_kind=None):
        if response is None:
            response = {}
        if not isinstance(response, dict):
            raise MultirouteError("invalid response envelope")
        text = response.get("content", response.get("text"))
        error_type = str(response.get("error_type", ""))
        error = str(response.get("error", ""))
        empty = (
            failure_kind == "empty_sse"
            or error_type.casefold() == "emptyresponsebody"
            or "emptyresponsebody" in error_type.casefold()
            or "no assistant content" in error.casefold()
            or (technical_error is None and (not isinstance(text, str) or not text.strip()))
        )
        raw_body_length = response.get("raw_body_length")
        if type(raw_body_length) is not int:
            raw_body = response.get("raw_body")
            if isinstance(raw_body, bytes):
                raw_body_length = len(raw_body)
            elif isinstance(raw_body, str):
                raw_body_length = len(raw_body.encode("utf-8"))
            else:
                raw_body_length = None
        body_length = raw_body_length if raw_body_length is not None else (len(text) if isinstance(text, str) else 0)
        if technical_error is not None:
            resolved_kind = failure_kind or ("empty_sse" if empty else "technical")
            status = "failed"
        else:
            resolved_kind = failure_kind or ("empty_body" if empty else None)
            status = "completed"
        return self._transition(
            request_id, "result", status,
            finished_at_utc=datetime.now(timezone.utc).isoformat(),
            body_length=body_length,
            body_length_source="raw_body_length" if raw_body_length is not None else "content_text",
            raw_body_length=raw_body_length,
            http_status=response.get("http_status"),
            model=response.get("model"),
            upstream_request_id=response.get("request_id"),
            finish_reason=response.get("finish_reason"),
            stream_events=response.get("stream_events", {}),
            token_stats=response.get("usage", response.get("token_stats", {})),
            empty_body=empty, technical_error=technical_error,
            error_type=response.get("error_type"),
            error=response.get("error"),
            single_route_run_id=response.get("single_route_run_id"),
            single_route_call_id=response.get("single_route_call_id"),
            failure_kind=resolved_kind,
        )

    def mark_unknown(self, request_id, reason, *, physical_lease=None):
        """Atomically mark a timeout and lease any still-physical worker.

        ``physical_lease`` contains route_id, run_id and cycle. Reconciliation
        never releases it: without a confirmed completion callback it remains
        until the scheduler observes worker completion or explicit abandon.
        """
        return self._transition(request_id, "timeout", "pending_reconciliation",
                                physical_lease=physical_lease, timeout_reason=reason)

    def reconcile(self, request_id, status, response=None):
        if status not in ("completed", "failed", "unknown"):
            raise MultirouteError("invalid reconciliation status")
        latest = self._latest()
        if latest[request_id]["status"] != "pending_reconciliation":
            raise MultirouteError("only unknown requests can be reconciled")
        if status == "unknown":
            raise MultirouteError("unknown state must remain reserved")
        response = response or {}
        return self._transition(request_id, "reconcile", status,
                                finished_at_utc=datetime.now(timezone.utc).isoformat(),
                                body_length=len(response.get("text", "")),
                                empty_body=not response.get("text"), technical_error=response.get("error"))

    def pause(self, reason="operator"):
        if not isinstance(reason, str) or not reason:
            raise MultirouteError("invalid pause reason")
        with self._lock, FileLock(self.store.path / ".lock"):
            state = self._state()
            state.update({"paused": True, "pause_reason": reason})
            self._write_state(state)
            self.store.append_event_unlocked("pause", {"reason": reason})

    def resume(self, reset_empty_circuit=False):
        if type(reset_empty_circuit) is not bool:
            raise MultirouteError("invalid circuit reset flag")
        with self._lock, FileLock(self.store.path / ".lock"):
            summary = self.summary()
            if summary["pending_reconciliation"]:
                raise MultirouteError("reconcile unknown requests before resume")
            if summary["paused_reason"] == "empty_response_circuit_open" and not reset_empty_circuit:
                raise MultirouteError("empty_response_circuit_open requires explicit reset")
            state = self._state()
            state.update({"paused": False, "pause_reason": None})
            if reset_empty_circuit:
                state["empty_circuit_reset_after"] = len(self._events())
            self._write_state(state)
            self.store.append_event_unlocked("resume", {"reset_empty_circuit": reset_empty_circuit})

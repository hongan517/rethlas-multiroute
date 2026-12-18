"""Adapter from an injected single-route Step5Runner to the group scheduler.

The adapter imports no transport or worker implementation. A caller must supply
an already configured runner; offline acceptance supplies a fake client.
"""
from __future__ import annotations

import json
import threading
from typing import Any

from .multiroute import MultirouteError, canonical_bytes


def _validate_candidate_payload(value):
    if not isinstance(value, dict) or not isinstance(value.get("candidate"), dict):
        raise MultirouteError("single-route response must contain a candidate object")
    candidate = value["candidate"]
    for key in ("statement", "proof", "assumptions"):
        if key not in candidate:
            raise MultirouteError(f"single-route candidate missing {key}")
    return value


class SingleRouteExploreAdapter:
    def __init__(self, runner: Any, prompt_builder=None):
        self.runner_factory = runner if callable(runner) else None
        self.runner = None if self.runner_factory else runner
        self.prompt_builder = prompt_builder or (lambda prompt, snapshot: canonical_bytes(
            {"prompt": prompt, "snapshot": snapshot}).decode("utf-8"))
        self._runners = {}
        self._bindings = {}
        self._physical_identity_validator = None
        self._lock = threading.RLock()

    def bind_physical_identity_validator(self, validator):
        """Allow the scheduler to validate factory-produced physical identities."""
        with self._lock:
            self._physical_identity_validator = validator
            for runner in ([self.runner] if self.runner is not None else []):
                self._validate_physical_identities(runner)

    def _validate_physical_identities(self, runner):
        client = getattr(runner, "client", None)
        if client is None:
            raise MultirouteError("single-route runner client is required")
        if self._physical_identity_validator is not None:
            self._physical_identity_validator(runner, client)

    @staticmethod
    def _binding(prompt):
        return tuple(prompt[key] for key in ("problem_id", "group_id", "route_id"))

    def _assert_runner_binding(self, runner, prompt):
        state = runner.ledger.state
        if state.get("run_id") != prompt["run_id"]:
            raise MultirouteError("single-route run identity mismatch")
        if state.get("problem_id") != prompt["problem_id"]:
            raise MultirouteError("single-route problem identity mismatch")
        binding = runner.ledger.get_checkpoint("multiroute_binding")
        if binding is None:
            return
        if not isinstance(binding, dict):
            raise MultirouteError("invalid single-route binding")
        expected = {"problem_id": prompt["problem_id"], "group_id": prompt["group_id"],
                    "route_id": prompt["route_id"], "run_id": prompt["run_id"]}
        for key, value in expected.items():
            # Older checkpoints predate the explicit problem_id field; the
            # ledger identity above remains authoritative for those records.
            if key == "problem_id" and key not in binding:
                continue
            if binding.get(key) != value:
                raise MultirouteError(f"single-route {key} binding mismatch")

    def _runner_for(self, prompt):
        binding = self._binding(prompt)
        if self.runner_factory is None:
            if self.runner is None:
                raise MultirouteError("single-route runner is required")
            if self._physical_identity_validator is not None:
                self._validate_physical_identities(self.runner)
            self._assert_runner_binding(self.runner, prompt)
            return self.runner
        run_id = prompt["run_id"]
        with self._lock:
            known = self._bindings.get(run_id)
            if known is not None and known != binding:
                raise MultirouteError("single-route run binding mismatch")
            if run_id not in self._runners:
                runner = self.runner_factory(prompt)
                self._validate_physical_identities(runner)
                self._assert_runner_binding(runner, prompt)
                self._runners[run_id] = runner
            runner = self._runners[run_id]
            self._validate_physical_identities(runner)
            self._assert_runner_binding(runner, prompt)
            self._bindings[run_id] = binding
            return runner

    def request(self, prompt, snapshot):
        for key in ("problem_id", "group_id", "route_id", "run_id", "cycle", "group_request_id"):
            if not prompt.get(key):
                raise MultirouteError(f"missing scheduler binding: {key}")
        runner = self._runner_for(prompt)
        with self._lock:
            self._assert_runner_binding(runner, prompt)
            self._validate_physical_identities(runner)
            runner.ledger.set_checkpoint("multiroute_binding", {
                "problem_id": prompt["problem_id"], "group_id": prompt["group_id"],
                "group_request_id": prompt["group_request_id"], "route_id": prompt["route_id"],
                "run_id": prompt["run_id"], "cycle": prompt["cycle"]})
        payload = runner.ask(
            f"multiroute_{prompt['route_id']}_cycle_{prompt['cycle']}",
            self.prompt_builder(prompt, snapshot), validator=_validate_candidate_payload, max_attempts=1,
            call_id=prompt["group_request_id"])
        call_id = runner.ledger.state["step5_calls"][-1]["call_id"]
        return {"text": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                "finish_reason": "stop", "candidate": payload["candidate"],
                "single_route_call_id": call_id, "single_route_run_id": runner.ledger.state.get("run_id")}

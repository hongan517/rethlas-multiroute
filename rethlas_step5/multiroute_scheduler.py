"""Checkpoint-based offline scheduler; real execution is deliberately absent."""
from __future__ import annotations

import threading
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

from .multiroute import FileLock, MultirouteError, atomic_json, canonical_hash, read_json, require_id
from .multiroute_budget import BudgetLedger


class MultirouteScheduler:
    """Checkpoint-based offline scheduler; real execution is deliberately absent.

    Request timeouts are best-effort waits: ``Future.cancel`` cannot terminate a
    physical worker that has already started. Such workers leave a persistent
    physical-in-flight lease which blocks new dispatch across scheduler
    instances until the scheduler observes worker completion (the Future done
    callback for best-effort wait timeouts) or an operator explicitly calls
    :meth:`abandon_physical`. A direct client ``TimeoutError`` has no Future
    completion callback, so its conservative lease remains until explicit
    reconciliation and :meth:`abandon_physical`. Reconciliation alone never
    releases a physical lease, and timeout alone never proves completion.
    """
    def __init__(self, store, clients, budget=None, concurrency=None, evidence_library=None):
        self.store = store
        self.clients = dict(clients)
        self.evidence_library = evidence_library
        if set(self.clients) != {r["route_id"] for r in store.routes()}:
            raise MultirouteError("exactly one isolated client per route is required")
        identities = []
        for route_id, client in self.clients.items():
            identities.append(id(client))
            runner = getattr(client, "runner", None)
            if runner is not None:
                identities.append(id(runner))
        if len(identities) != len(set(identities)):
            raise MultirouteError("routes must not share a client or runner")
        self._physical_identities = {}
        self._physical_identity_lock = threading.Lock()
        for route_id, client in self.clients.items():
            self._bind_physical_identity_validator(route_id, client)
        self.budget = budget or BudgetLedger(store, concurrency=concurrency or store.read_group()["config"].get("concurrency", 1))
        timeout = store.read_group()["config"].get("request_timeout_seconds")
        if timeout is not None and (type(timeout) not in (int, float) or timeout <= 0):
            raise MultirouteError("invalid request_timeout_seconds")
        self.request_timeout_seconds = timeout
        self.concurrency = min(self.budget.summary()["effective_concurrency"], self.budget.configured_concurrency)
        self._state_lock = threading.Lock()
        self._active = 0
        self._peak = 0
        self._paused = False

    def _bind_physical_identity_validator(self, route_id, client):
        binder = getattr(client, "bind_physical_identity_validator", None)
        if binder is not None:
            binder(lambda *identities: self._assert_physical_identities(route_id, identities))

    def _assert_physical_identities(self, route_id, identities):
        identities = tuple(identities)
        if not identities or any(identity is None for identity in identities):
            raise MultirouteError("isolated physical client and runner identities are required")
        with self._physical_identity_lock:
            if any(set(identities) & set(other)
                   for other_route, other in self._physical_identities.items() if other_route != route_id):
                raise MultirouteError("routes must not share a client or runner")
            self._physical_identities[route_id] = identities

    @property
    def _physical_lease_path(self):
        return self.store.path / "physical_leases.json"

    def _read_physical_leases(self):
        if not self._physical_lease_path.exists():
            return {}
        payload = read_json(self._physical_lease_path)
        if not isinstance(payload, dict) or not isinstance(payload.get("leases"), dict):
            raise MultirouteError("invalid physical lease state")
        leases = payload["leases"]
        for request_id, lease in leases.items():
            require_id(request_id, "request_id")
            if not isinstance(lease, dict):
                raise MultirouteError("invalid physical lease state")
        return dict(leases)

    def _write_physical_leases(self, leases):
        atomic_json(self._physical_lease_path, {"leases": leases})

    def physical_leases(self):
        """Return persisted timed-out workers which may still be running."""
        with FileLock(self.store.path / ".lock"):
            return self._read_physical_leases()

    def _assert_no_physical_leases(self):
        with FileLock(self.store.path / ".lock"):
            leases = self._read_physical_leases()
        if leases:
            raise MultirouteError("physical requests still in flight")

    def abandon_physical(self, request_id=None):
        """Explicitly release one or all physical leases without killing workers.

        This is an operator assertion that the remaining concurrency risk is
        accepted; it does not terminate or confirm any physical request.
        """
        with FileLock(self.store.path / ".lock"):
            leases = self._read_physical_leases()
            if request_id is None:
                leases.clear()
            else:
                require_id(request_id, "request_id")
                leases.pop(request_id, None)
            self._write_physical_leases(leases)

    def _release_physical_lease(self, request_id):
        with FileLock(self.store.path / ".lock"):
            leases = self._read_physical_leases()
            if request_id in leases:
                del leases[request_id]
                self._write_physical_leases(leases)

    def pause(self, reason="operator"):
        self._paused = True
        self.budget.pause(reason)

    def resume(self):
        self.budget.resume()
        self._paused = False

    def _execute(self, route_id, run_id, cycle, snapshot, request_id):
        with self._state_lock:
            self._active += 1
            self._peak = max(self._peak, self._active)
        try:
            prompt = {"problem_id": self.store.read_group()["problem_id"], "route_id": route_id,
                      "run_id": run_id, "cycle": cycle, "checkpoint": "initial" if cycle == 1 else "round_end",
                      "group_id": self.store.read_group()["group_id"], "group_request_id": request_id}
            response = self.clients[route_id].request(prompt, snapshot)
            return response
        finally:
            with self._state_lock:
                self._active -= 1

    def run_round(self, cycle, routes=None, resume_routes=None, parent_candidates=None):
        """Run one checkpoint round; timeout cancellation is best-effort only."""
        if type(cycle) is not int or cycle < 1:
            raise MultirouteError("invalid cycle")
        self._assert_no_physical_leases()
        routes = set(routes or self.clients)
        resume_routes = resume_routes or {}
        parent_candidates = parent_candidates or {}
        if not routes <= set(self.clients):
            raise MultirouteError("unknown route")
        if self._paused:
            raise MultirouteError("scheduler paused")
        if not set(resume_routes) <= routes:
            raise MultirouteError("resume route is not selected")
        if not set(parent_candidates) <= routes:
            raise MultirouteError("parent candidate route is not selected")
        # Validate every parent before registering any route, so one bad parent
        # cannot leave an earlier route's run mapping behind.
        for parent_candidate in parent_candidates.values():
            if parent_candidate is not None:
                self.store.load_candidate(parent_candidate)
        for route_id, run_id in resume_routes.items():
            known = self.store.validate_run_resume(run_id, route_id)
            # register_run(resume=True) only validates the run row. Reload the
            # parent too: its authoritative identity/content may have changed
            # on disk since this scheduler last mapped the run.
            parent_candidate = known.get("parent_candidate")
            if parent_candidate is not None:
                self.store.load_candidate(parent_candidate)
        run_ids = {}
        for route_id in sorted(routes):
            if route_id in resume_routes:
                run_id = resume_routes[route_id]
                self.store.register_run(run_id, route_id, resume=True)
                known = next(r for r in self.store.runs() if r["run_id"] == run_id)
                if known["route_id"] != route_id:
                    raise MultirouteError("cross-route resume rejected")
            else:
                run_id = uuid.uuid4().hex
                self.store.register_run(run_id, route_id, parent_candidates.get(route_id))
            run_ids[route_id] = run_id
        initial_hash = self.store.read_group()["snapshot_hash"]
        if cycle == 1:
            snapshots = {route_id: self.store.initial_snapshot() for route_id in routes}
        elif self.evidence_library:
            snapshots = {route_id: self.evidence_library.snapshot_for_route(route_id) for route_id in routes}
        else:
            snapshots = {route_id: {
                "approved": [], "checkpoint_cycle": cycle - 1,
                "candidate_index": [{"candidate_id": c["candidate_id"], "route_id": c["route_id"], "cycle": c["cycle"]}
                                    for c in self.store.candidates() if c["cycle"] < cycle]}
                for route_id in routes}
        snapshot_hashes = {route_id: canonical_hash(value) for route_id, value in snapshots.items()}
        results = {"cycle": cycle, "runs": run_ids, "initial_snapshot_hash": initial_hash,
                   "snapshot_hash": next(iter(snapshot_hashes.values())) if len(set(snapshot_hashes.values())) == 1 else snapshot_hashes,
                   "snapshots": snapshot_hashes, "candidates": {}, "errors": {}}
        pending = sorted(routes)
        running = {}
        pool = ThreadPoolExecutor(max_workers=self.concurrency)
        try:
            while pending or running:
                while pending and len(running) < self.concurrency:
                    route_id = pending.pop(0)
                    try:
                        request = self.budget.reserve(route_id, "generate", client_id=route_id)
                    except Exception as exc:
                        results["errors"][route_id] = str(exc)
                        continue
                    future = pool.submit(self._execute, route_id, run_ids[route_id], cycle, snapshots[route_id], request["request_id"])
                    running[future] = (route_id, request["request_id"])
                if not running:
                    break
                done, _ = wait(running, timeout=self.request_timeout_seconds, return_when=FIRST_COMPLETED)
                if not done:
                    entries = [(future, *running[future]) for future in running]
                    cancelled = {request_id for future, route_id, request_id in entries if future.cancel()}
                    for future, (route_id, request_id) in list(running.items()):
                        lease = None if request_id in cancelled else {
                            "route_id": route_id, "run_id": run_ids[route_id], "cycle": cycle}
                        self.budget.mark_unknown(request_id, "request timeout", physical_lease=lease)
                        if request_id not in cancelled:
                            future.add_done_callback(
                                lambda _future, request_id=request_id: self._release_physical_lease(request_id))
                        results["errors"][route_id] = "request timeout"
                    running.clear()
                    pending.clear()
                    break
                for future in done:
                    route_id, request_id = running.pop(future)
                    try:
                        response = future.result()
                    except TimeoutError:
                        self.budget.mark_unknown(
                            request_id, "request timeout",
                            physical_lease={"route_id": route_id, "run_id": run_ids[route_id], "cycle": cycle})
                        results["errors"][route_id] = "request timeout"
                        continue
                    except Exception as exc:
                        self.budget.finish(request_id, None, technical_error=f"{type(exc).__name__}: {exc}")
                        results["errors"][route_id] = type(exc).__name__
                        continue
                    if not isinstance(response, dict):
                        self.budget.finish(request_id, None, technical_error="invalid response envelope")
                        results["errors"][route_id] = "invalid response envelope"
                        continue
                    self.budget.finish(request_id, response)
                    candidate = response.get("candidate")
                    if candidate:
                        try:
                            results["candidates"][route_id] = self.store.save_candidate(route_id, cycle, candidate)["candidate_id"]
                        except Exception as exc:
                            results["errors"][route_id] = f"candidate save failed: {exc}"
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        results["peak_inflight"] = self._peak
        results["budget"] = self.budget.summary()
        self.store.append_event("checkpoint", {"cycle": cycle, "runs": run_ids, "candidates": results["candidates"]})
        return results

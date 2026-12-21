"""Checkpoint-based offline scheduler; real execution is deliberately absent."""
from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

from .multiroute import FileLock, MultirouteError, atomic_json, canonical_hash, read_json, require_id
from .multiroute_budget import BudgetLedger
from .runner import Step5ResponseError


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
    def __init__(self, store, clients, budget=None, concurrency=None, evidence_library=None,
                 preflight=None, monotonic=None):
        self.store = store
        self._monotonic = monotonic or time.monotonic
        self.clients = dict(clients)
        self.evidence_library = evidence_library
        self.preflight = preflight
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
        self._paused_routes = set()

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

    def _persistent_pause_reason(self):
        return self.budget.summary()["paused_reason"]

    def pause_route(self, route_id, reason="operator"):
        if route_id not in self.clients:
            raise MultirouteError("unknown route")
        self._paused_routes.add(route_id)
        self.store.append_event("route_pause", {"route_id": route_id, "reason": reason})

    def resume_route(self, route_id):
        if route_id not in self.clients:
            raise MultirouteError("unknown route")
        self._paused_routes.discard(route_id)
        self.store.append_event("route_resume", {"route_id": route_id})

    def _execute(self, route_id, run_id, cycle, snapshot, request_id, stage="generate", context=None):
        with self._state_lock:
            self._active += 1
            self._peak = max(self._peak, self._active)
        try:
            prompt = {"problem_id": self.store.read_group()["problem_id"], "route_id": route_id,
                      "run_id": run_id, "cycle": cycle, "checkpoint": "initial" if cycle == 1 else "round_end",
                      "stage": stage, "context": context or {},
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
        routes = set(self.clients if routes is None else routes)
        resume_routes = resume_routes or {}
        parent_candidates = parent_candidates or {}
        if not routes <= set(self.clients):
            raise MultirouteError("unknown route")
        pause_reason = self._persistent_pause_reason()
        if pause_reason:
            self._paused = True
            raise MultirouteError(f"scheduler paused: {pause_reason}")
        self._paused = False
        self._peak = 0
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
        snapshot_hash = (initial_hash if not snapshot_hashes else
                         next(iter(snapshot_hashes.values())) if len(set(snapshot_hashes.values())) == 1
                         else snapshot_hashes)
        results = {"cycle": cycle, "runs": run_ids, "initial_snapshot_hash": initial_hash,
                   "snapshot_hash": snapshot_hash,
                   "snapshots": snapshot_hashes, "candidates": {}, "errors": {}}
        pending = sorted(routes)
        running = {}
        pool = ThreadPoolExecutor(max_workers=self.concurrency)
        failure = None
        try:
            while pending or running:
                while pending and len(running) < self.concurrency:
                    route_id = pending.pop(0)
                    try:
                        request = self.budget.reserve(route_id, "generate", client_id=route_id,
                                                      run_id=run_ids[route_id], cycle=cycle)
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
                    except Step5ResponseError as exc:
                        self.budget.finish(
                            request_id, exc.response,
                            technical_error=f"{type(exc).__name__}: {exc}",
                            failure_kind=exc.failure_kind)
                        results["errors"][route_id] = type(exc).__name__
                        continue
                    except Exception as exc:
                        self.budget.finish(request_id, None, technical_error=f"{type(exc).__name__}: {exc}")
                        results["errors"][route_id] = type(exc).__name__
                        continue
                    if not isinstance(response, dict):
                        self.budget.finish(request_id, None, technical_error="invalid response envelope")
                        results["errors"][route_id] = "invalid response envelope"
                        continue
                    try:
                        self.budget.finish(request_id, response)
                    except Exception as exc:
                        self.budget.mark_unknown(request_id, "budget finish failed")
                        raise
                    candidate = response.get("candidate")
                    if candidate:
                        try:
                            results["candidates"][route_id] = self.store.save_candidate(route_id, cycle, candidate)["candidate_id"]
                        except Exception as exc:
                            results["errors"][route_id] = f"candidate save failed: {exc}"
        except Exception as exc:
            failure = exc
        finally:
            # Never abandon an unprocessed physical request as merely absent.
            # Lease it before leaving so another scheduler cannot double-spend.
            for future, (route_id, request_id) in list(running.items()):
                try:
                    if future.cancel():
                        self.budget.finish(request_id, None, technical_error="cancelled before dispatch")
                    else:
                        self.budget.mark_unknown(
                            request_id, "scheduler aborted before result reconciliation",
                            physical_lease={"route_id": route_id, "run_id": run_ids[route_id], "cycle": cycle})
                        future.add_done_callback(
                            lambda _future, request_id=request_id: self._release_physical_lease(request_id))
                    results["errors"][route_id] = "scheduler aborted before result reconciliation"
                except Exception:
                    # Preserve the original failure; fail-closed lease state is
                    # still safer than silently forgetting the request.
                    pass
            running.clear()
            pool.shutdown(wait=False, cancel_futures=True)
        results["peak_inflight"] = self._peak
        results["budget"] = self.budget.summary()
        self.store.append_event("checkpoint", {"cycle": cycle, "runs": run_ids, "candidates": results["candidates"]})
        if failure is not None:
            raise failure
        return results

    def _resolve_pipeline_context(self, spec, state):
        context = dict(spec.get("context") or {})
        for field, result_field in (("parent_candidate", "candidate_id"), ("review", "review")):
            ref = context.get(field)
            if isinstance(ref, dict):
                if set(ref) != {"from_result"} or type(ref["from_result"]) is not int or ref["from_result"] < 0:
                    raise MultirouteError(f"invalid {field} reference")
                index = ref["from_result"]
                if index >= len(state["results"]):
                    raise MultirouteError(f"unresolved {field} reference")
                value = state["results"][index].get(result_field)
                if value is None:
                    raise MultirouteError(f"missing {field} in referenced result")
                context[field] = value
        return context

    def _pending_help_requests(self, route_id):
        requests = {}
        for row in self.store._rows("events.jsonl"):
            kind = row.get("kind")
            payload = row.get("payload")
            if not isinstance(payload, dict):
                continue
            help_id = payload.get("help_request_id")
            if kind == "help_request" and payload.get("route_id") == route_id:
                requests[help_id] = {"help_request_id": help_id, "task": payload.get("task")}
            elif kind == "help_received" and payload.get("route_id") == route_id:
                requests.pop(help_id, None)
        return [requests[key] for key in sorted(requests)]

    def _pipeline_snapshot(self, route_id, cycle):
        if cycle == 1:
            if self.evidence_library:
                snapshot = self.evidence_library.snapshot_for_route(route_id)
            else:
                # Initial configuration may name pending work or background, but
                # never self-assert approved lemmas.  Approval is constructed only
                # by the trusted evidence library above.
                snapshot = {"approved": []}
        elif self.evidence_library:
            snapshot = self.evidence_library.snapshot_for_route(route_id)
        else:
            snapshot = {"approved": [], "checkpoint_cycle": cycle - 1,
                        "candidate_index": [{"candidate_id": c["candidate_id"], "route_id": c["route_id"], "cycle": c["cycle"]}
                                            for c in self.store.candidates() if c["cycle"] < cycle]}
        snapshot["help_requests"] = self._pending_help_requests(route_id)
        return snapshot

    def run_pipeline(self, plans):
        """Run ordered per-route request plans with completion-driven dispatch.

        Each plan item has ``cycle``, ``stage`` and optional ``context``.  A
        context parent/review may be a literal value or ``{"from_result": n}``
        referring to an earlier result on the same route.  A route advances only
        after its own request completes; other routes are never barriers.
        """
        if not isinstance(plans, dict) or not plans or not set(plans) <= set(self.clients):
            raise MultirouteError("invalid pipeline plans")
        self._assert_no_physical_leases()
        pause_reason = self._persistent_pause_reason()
        if pause_reason:
            self._paused = True
            raise MultirouteError(f"scheduler paused: {pause_reason}")
        self._paused = False
        self._peak = 0
        for route_id, specs in plans.items():
            if not isinstance(specs, list) or not specs:
                raise MultirouteError("each pipeline route requires a nonempty plan")
            for index, spec in enumerate(specs):
                if not isinstance(spec, dict) or type(spec.get("cycle")) is not int or spec["cycle"] < 1:
                    raise MultirouteError("invalid pipeline cycle")
                stage = spec.get("stage", "generate")
                if stage not in {"generate", "review", "revise"}:
                    raise MultirouteError("invalid pipeline stage")
                context = spec.get("context") or {}
                if not isinstance(context, dict):
                    raise MultirouteError("invalid pipeline context")
                if stage in {"review", "revise"} and "parent_candidate" not in context:
                    raise MultirouteError("review and revise require a parent candidate")
                if stage == "revise" and "review" not in context:
                    raise MultirouteError("revise requires review feedback")
                for field in ("parent_candidate", "review"):
                    ref = context.get(field)
                    if isinstance(ref, dict):
                        if set(ref) != {"from_result"} or type(ref["from_result"]) is not int or not 0 <= ref["from_result"] < index:
                            raise MultirouteError(f"invalid {field} reference")
                if self.preflight is not None:
                    dynamic = any(isinstance(context.get(field), dict) for field in ("parent_candidate", "review"))
                    if not dynamic:
                        self.preflight(route_id, spec["cycle"], context)
        first_round_snapshots = {
            route_id: self._pipeline_snapshot(route_id, 1)
            for route_id, specs in plans.items() if specs[0]["cycle"] == 1
        }
        run_ids = {}
        for route_id, specs in plans.items():
            parent = (specs[0].get("context") or {}).get("parent_candidate")
            if not isinstance(parent, str):
                parent = None
            run_id = uuid.uuid4().hex
            self.store.register_run(run_id, route_id, parent)
            run_ids[route_id] = run_id
        states = {route_id: {"results": [], "candidates": [], "reviews": [], "next": 0, "blocked": False}
                  for route_id in plans}
        results = {"runs": run_ids, "results": {route_id: [] for route_id in plans},
                   "candidates": {route_id: [] for route_id in plans},
                   "reviews": {route_id: [] for route_id in plans},
                   "errors": {}, "stop_reasons": {}, "pending": {}}
        running = {}
        pool = ThreadPoolExecutor(max_workers=self.concurrency)
        completed = False
        try:
            while True:
                active_routes = {entry["route_id"] for entry in running.values()}
                for route_id in sorted(plans):
                    if len(running) >= self.concurrency:
                        break
                    state = states[route_id]
                    if state["blocked"] or state["next"] >= len(plans[route_id]) or route_id in self._paused_routes:
                        continue
                    if route_id in active_routes:
                        continue
                    pause_reason = self._persistent_pause_reason()
                    if pause_reason:
                        results["stop_reasons"]["group"] = pause_reason
                        continue
                    spec = plans[route_id][state["next"]]
                    cycle, stage = spec["cycle"], spec.get("stage", "generate")
                    try:
                        context = self._resolve_pipeline_context(spec, state)
                        if self.preflight is not None:
                            self.preflight(route_id, cycle, context)
                    except Exception as exc:
                        results["errors"][route_id] = f"preflight: {exc}"
                        state["blocked"] = True
                        continue
                    snapshot = (first_round_snapshots[route_id] if cycle == 1
                                else self._pipeline_snapshot(route_id, cycle))
                    try:
                        request = self.budget.reserve(route_id, stage, client_id=route_id,
                                                      run_id=run_ids[route_id], cycle=cycle)
                    except Exception as exc:
                        results["stop_reasons"][route_id] = str(exc)
                        continue
                    started = self._monotonic()
                    deadline = started + self.request_timeout_seconds if self.request_timeout_seconds else None
                    future = pool.submit(self._execute, route_id, run_ids[route_id], cycle, snapshot,
                                         request["request_id"], stage, context)
                    running[future] = {"route_id": route_id, "request_id": request["request_id"],
                                       "cycle": cycle, "stage": stage, "context": context,
                                       "started_monotonic": started, "deadline": deadline}
                if not running:
                    break
                now = self._monotonic()
                deadlines = [entry["deadline"] - now for entry in running.values() if entry["deadline"] is not None]
                wait_timeout = max(0.0, min(deadlines)) if deadlines else None
                done, _ = wait(running, timeout=wait_timeout, return_when=FIRST_COMPLETED)
                if not done:
                    now = self._monotonic()
                    for future, entry in list(running.items()):
                        if entry["deadline"] is None or entry["deadline"] > now:
                            continue
                        running.pop(future)
                        route_id, request_id = entry["route_id"], entry["request_id"]
                        if future.cancel():
                            self.budget.finish(request_id, None, technical_error="cancelled before dispatch")
                        else:
                            self.budget.mark_unknown(
                                request_id, "request timeout",
                                physical_lease={"route_id": route_id, "run_id": run_ids[route_id], "cycle": entry["cycle"]})
                            future.add_done_callback(
                                lambda _future, request_id=request_id: self._release_physical_lease(request_id))
                        results["errors"][route_id] = "request timeout"
                        states[route_id]["blocked"] = True
                    continue
                for future in done:
                    entry = running.pop(future)
                    route_id, request_id = entry["route_id"], entry["request_id"]
                    state = states[route_id]
                    try:
                        response = future.result()
                    except TimeoutError:
                        self.budget.mark_unknown(
                            request_id, "request timeout",
                            physical_lease={"route_id": route_id, "run_id": run_ids[route_id], "cycle": entry["cycle"]})
                        results["errors"][route_id] = "request timeout"
                        state["blocked"] = True
                        continue
                    except Step5ResponseError as exc:
                        self.budget.finish(request_id, exc.response,
                                           technical_error=f"{type(exc).__name__}: {exc}",
                                           failure_kind=exc.failure_kind)
                        results["errors"][route_id] = type(exc).__name__
                        state["blocked"] = True
                        continue
                    except Exception as exc:
                        self.budget.finish(request_id, None, technical_error=f"{type(exc).__name__}: {exc}")
                        results["errors"][route_id] = type(exc).__name__
                        state["blocked"] = True
                        continue
                    if not isinstance(response, dict):
                        self.budget.finish(request_id, None, technical_error="invalid response envelope")
                        results["errors"][route_id] = "invalid response envelope"
                        state["blocked"] = True
                        continue
                    help_request_ids = response.get("help_request_ids", [])
                    if not isinstance(help_request_ids, list) or any(not isinstance(value, str) for value in help_request_ids):
                        self.budget.finish(request_id, None, technical_error="invalid help request metadata")
                        results["errors"][route_id] = "invalid help request metadata"
                        state["blocked"] = True
                        continue
                    try:
                        self.budget.finish(request_id, response)
                    except Exception:
                        self.budget.mark_unknown(request_id, "budget finish failed")
                        raise
                    for help_id in help_request_ids:
                        self.store.append_event("help_received", {"help_request_id": help_id,
                                                                 "route_id": route_id,
                                                                 "group_request_id": request_id,
                                                                 "status": "received"})
                    record = {"cycle": entry["cycle"], "stage": entry["stage"], "request_id": request_id,
                              "run_id": run_ids[route_id], "parent_candidate": entry["context"].get("parent_candidate")}
                    candidate, review = response.get("candidate"), response.get("review")
                    if entry["stage"] == "review":
                        if not isinstance(review, dict) or candidate:
                            results["errors"][route_id] = "review stage returned invalid payload"
                            state["blocked"] = True
                            continue
                        record["review"] = review
                        parent_id = entry["context"].get("parent_candidate")
                        parent = self.store.load_candidate(parent_id)
                        review = dict(review)
                        binding = {"candidate_id": parent_id, "candidate_sha256": canonical_hash(parent),
                                   "route_id": route_id}
                        try:
                            for key, value in binding.items():
                                if key in review and review[key] != value:
                                    raise MultirouteError(f"review {key} binding mismatch")
                                review[key] = value
                        except MultirouteError as exc:
                            results["errors"][route_id] = str(exc)
                            state["blocked"] = True
                            continue
                        record["review"] = review
                        state["reviews"].append(review)
                        results["reviews"][route_id].append(review)
                        self.store.append_event("route_review", {"route_id": route_id, "run_id": run_ids[route_id],
                                                                 "cycle": entry["cycle"], "request_id": request_id,
                                                                 "candidate_id": entry["context"].get("parent_candidate"),
                                                                 "review": review})
                    else:
                        if not isinstance(candidate, dict) or review:
                            results["errors"][route_id] = "candidate stage returned invalid payload"
                            state["blocked"] = True
                            continue
                        candidate = dict(candidate)
                        candidate["run_id"] = run_ids[route_id]
                        candidate["source_request_id"] = request_id
                        if entry["context"].get("parent_candidate") is not None:
                            candidate["parent_candidate"] = entry["context"]["parent_candidate"]
                        if entry["context"].get("review") is not None:
                            candidate["review"] = entry["context"]["review"]
                        candidate_id = self.store.save_candidate(route_id, entry["cycle"], candidate)["candidate_id"]
                        record["candidate_id"] = candidate_id
                        state["candidates"].append(candidate_id)
                        results["candidates"][route_id].append(candidate_id)
                    state["results"].append(record)
                    results["results"][route_id].append(record)
                    state["next"] += 1
            completed = True
        finally:
            # Preserve physical leases for requests whose result was not reconciled.
            pending = [future for future in running if not future.done()]
            for future in pending:
                future.cancel()
            for future, entry in list(running.items()):
                if future.done() and not future.cancelled():
                    continue
                request_id = entry["request_id"]
                if future.cancelled():
                    self.budget.finish(request_id, None, technical_error="cancelled before dispatch")
                else:
                    self.budget.mark_unknown(
                        request_id, "scheduler aborted before result reconciliation",
                        physical_lease={"route_id": entry["route_id"], "run_id": run_ids[entry["route_id"]],
                                        "cycle": entry["cycle"]})
                    future.add_done_callback(
                        lambda _future, request_id=request_id: self._release_physical_lease(request_id))
            pool.shutdown(wait=False, cancel_futures=True)
            if not completed:
                self.store.append_event("pipeline_checkpoint", {
                    "runs": run_ids,
                    "completed": {r: len(states[r]["results"]) for r in plans},
                    "errors": results["errors"],
                    "pending": {r: plans[r][states[r]["next"]:] for r in plans
                                if states[r]["next"] < len(plans[r])},
                    "aborted": True,
                })
        results["pending"] = {route_id: plans[route_id][states[route_id]["next"]:]
                              for route_id in plans if states[route_id]["next"] < len(plans[route_id])}
        results["peak_inflight"] = self._peak
        results["budget"] = self.budget.summary()
        self.store.append_event("pipeline_checkpoint", {"runs": run_ids,
                                                        "completed": {r: len(states[r]["results"]) for r in plans},
                                                        "errors": results["errors"],
                                                        "pending": results["pending"]})
        return results

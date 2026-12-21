import json
import threading
import time

import pytest

from rethlas_step5.multiroute import GroupStore, MultirouteError
from rethlas_step5.ledger import Ledger
from rethlas_step5.multiroute_adapter import SingleRouteExploreAdapter
from rethlas_step5.multiroute_budget import BudgetLedger
from rethlas_step5.multiroute_scheduler import MultirouteScheduler
from rethlas_step5.runner import Step5Runner
from test_multiroute_core import group_data, route_data


class FakeClient:
    def __init__(self, route_id, delay=0.02, barrier=None):
        self.route_id = route_id
        self.delay = delay
        self.barrier = barrier
        self.seen = []

    def request(self, prompt, snapshot):
        self.seen.append((prompt, snapshot))
        if self.barrier:
            self.barrier.wait(timeout=5)
        time.sleep(self.delay)
        return {"text": f"proof-{self.route_id}", "finish_reason": "stop",
                "candidate": {"statement": "S<1", "proof": f"proof-{self.route_id}", "assumptions": []}}


def make_group(root, group_id="group_test", concurrency=3, request_timeout_seconds=None):
    data = group_data()
    data["group_id"] = group_id
    data["config"] = {"request_limit": 20, "concurrency": concurrency}
    if request_timeout_seconds is not None:
        data["config"]["request_timeout_seconds"] = request_timeout_seconds
    store = GroupStore.create(root, data)
    for route in "ABC":
        store.add_route(route_data(route))
    return store


@pytest.mark.parametrize("shared_kind", ["client", "runner"])
def test_scheduler_rejects_shared_client_or_runner(tmp_path, shared_kind):
    store = make_group(tmp_path)
    if shared_kind == "client":
        shared = FakeClient("A")
        clients = {"A": shared, "B": shared, "C": FakeClient("C")}
    else:
        runner = object()
        clients = {"A": SingleRouteExploreAdapter(runner),
                   "B": SingleRouteExploreAdapter(runner), "C": FakeClient("C")}
    with pytest.raises(MultirouteError, match="share|isolated"):
        MultirouteScheduler(store, clients)


class FactoryClient(FakeClient):
    def request(self, prompt, snapshot=None, *, max_tokens=None):
        if max_tokens is not None:
            self.seen.append((prompt, snapshot))
            return {"ok": True, "http_status": 200, "model": "step-5", "finish_reason": "stop",
                    "content": json.dumps({"candidate": {"statement": "S<1", "proof": "offline telescope",
                                                           "assumptions": []}}),
                    "usage": {"completion_tokens": 10}}
        return super().request(prompt, snapshot)


def _factory_runner(store, prompt, client):
    run_id = prompt["run_id"]
    run_dir = store.path / "single-route" / run_id
    (run_dir / "step5").mkdir(parents=True, exist_ok=True)
    ledger = Ledger(run_dir / "ledger.json", problem_id=store.read_group()["problem_id"],
                    mode="explore", run_id=run_id, step5_max=10, gpt_max=0)
    return Step5Runner(client, ledger, run_dir)


def _factory_adapters(store, shared=None):
    client = shared if shared is not None else FactoryClient("factory")
    adapters = {}
    for route in "ABC":
        def factory(prompt, client=client):
            return _factory_runner(store, prompt, client)
        adapters[route] = SingleRouteExploreAdapter(factory)
    return adapters


def test_scheduler_rejects_shared_factory_client_before_physical_call(tmp_path):
    store = make_group(tmp_path, concurrency=2)
    client = FactoryClient("factory")
    scheduler = MultirouteScheduler(store, _factory_adapters(store, client), concurrency=2)
    result = scheduler.run_round(1, routes=["A", "B"])
    assert result["errors"]["B"] == "MultirouteError"
    assert "A" in result["candidates"]
    assert "B" not in result["candidates"]
    assert len(client.seen) == 1
    assert len(store.candidates()) == 1


def test_scheduler_rejects_shared_factory_client_before_second_physical_call(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    client = FactoryClient("factory")
    scheduler = MultirouteScheduler(store, _factory_adapters(store, client), concurrency=1)
    result = scheduler.run_round(1, routes=["A", "B"])
    assert result["errors"]["B"] == "MultirouteError"
    assert "A" in result["candidates"]
    assert "B" not in result["candidates"]
    assert len(client.seen) == 1
    assert len(store.candidates()) == 1


def test_scheduler_rejects_shared_factory_runner_before_second_physical_call(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    shared_runner = None

    def make_adapter():
        def factory(prompt):
            nonlocal shared_runner
            if shared_runner is None:
                shared_runner = _factory_runner(store, prompt, FactoryClient("factory"))
            return shared_runner
        return SingleRouteExploreAdapter(factory)

    scheduler = MultirouteScheduler(store, {r: make_adapter() for r in "ABC"}, concurrency=1)
    result = scheduler.run_round(1, routes=["A", "B"])
    assert result["errors"]["B"] == "MultirouteError"
    assert "A" in result["candidates"]
    assert "B" not in result["candidates"]
    assert len(store.candidates()) == 1


def test_factory_clients_remain_isolated_across_rounds(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    clients = [FactoryClient("first"), FactoryClient("second")]
    adapters = {
        "A": SingleRouteExploreAdapter(lambda prompt: _factory_runner(store, prompt, clients[0])),
        "B": SingleRouteExploreAdapter(lambda prompt: _factory_runner(store, prompt, clients[1])),
    }
    scheduler = MultirouteScheduler(store, {**adapters, "C": FactoryClient("third")}, concurrency=1)
    first = scheduler.run_round(1, routes=["A", "B"])
    assert first["errors"] == {}
    assert len(clients[0].seen) == len(clients[1].seen) == 1
    second = scheduler.run_round(2)
    assert second["errors"] == {}
    assert len(clients[0].seen) == len(clients[1].seen) == 2


def test_scheduler_accepts_distinct_factory_runners_and_clients(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    adapters = {}
    clients = {}
    for route in "ABC":
        client = FactoryClient(route)
        clients[route] = client
        adapters[route] = SingleRouteExploreAdapter(
            lambda prompt, client=client: _factory_runner(store, prompt, client))
    result = MultirouteScheduler(store, adapters, concurrency=1).run_round(1)
    assert result["errors"] == {}
    assert set(result["candidates"]) == set("ABC")
    assert all(len(clients[route].seen) == 1 for route in "ABC")


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_peak_inflight_is_bounded_by_explicit_limit(tmp_path, limit):
    store = make_group(tmp_path, concurrency=3)
    tracker = {"active": 0, "peak": 0}
    lock = threading.Lock()
    barrier = threading.Barrier(limit)
    barrier_routes = set("ABC"[:limit])

    class TrackedClient(FakeClient):
        def request(self, prompt, snapshot):
            with lock:
                tracker["active"] += 1
                tracker["peak"] = max(tracker["peak"], tracker["active"])
            try:
                return super().request(prompt, snapshot)
            finally:
                with lock:
                    tracker["active"] -= 1

    clients = {r: TrackedClient(r, barrier=barrier if r in barrier_routes else None) for r in "ABC"}
    scheduler = MultirouteScheduler(store, clients, concurrency=limit)
    result = scheduler.run_round(1)
    assert result["peak_inflight"] == limit
    assert tracker["peak"] == limit
    assert len(store.candidates()) == 3
    assert len(store.runs()) == 3


def test_empty_route_selection_dispatches_nothing(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    clients = {r: FakeClient(r, delay=0) for r in "ABC"}
    result = MultirouteScheduler(store, clients, concurrency=1).run_round(1, routes=[])
    assert result["candidates"] == {}
    assert result["runs"] == {}
    assert result["peak_inflight"] == 0
    assert store.runs() == []
    assert store._rows("requests.jsonl") == []
    assert all(client.seen == [] for client in clients.values())


def test_peak_inflight_is_per_round(tmp_path):
    store = make_group(tmp_path, concurrency=3)
    barrier = threading.Barrier(3)

    class FirstRoundBarrierClient(FakeClient):
        def request(self, prompt, snapshot):
            if prompt["cycle"] == 1:
                barrier.wait(timeout=5)
            return super().request(prompt, snapshot)

    scheduler = MultirouteScheduler(store, {r: FirstRoundBarrierClient(r, delay=0.01) for r in "ABC"}, concurrency=3)
    first = scheduler.run_round(1)
    second = scheduler.run_round(2, routes=["A"])
    assert first["peak_inflight"] == 3
    assert second["peak_inflight"] == 1


def test_reservation_row_links_run_and_cycle(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    result = MultirouteScheduler(store, {r: FakeClient(r, delay=0) for r in "ABC"}, concurrency=1).run_round(1, routes=["A"])
    rows = store._rows("requests.jsonl")
    assert len(rows) == 2
    assert all(row["run_id"] == result["runs"]["A"] for row in rows)
    assert all(row["cycle"] == 1 for row in rows)


def test_cross_instance_resume_clears_local_pause_gate(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    first = MultirouteScheduler(store, {r: FakeClient(r, delay=0) for r in "ABC"}, concurrency=1)
    second = MultirouteScheduler(store, {r: FakeClient(r, delay=0) for r in "ABC"}, concurrency=1)
    first.pause("operator-stop")
    second.resume()
    result = first.run_round(1, routes=["A"])
    assert result["candidates"]["A"]
    assert result["errors"] == {}


@pytest.mark.parametrize("mode", ["round", "pipeline"])
def test_finish_failure_leases_other_inflight_requests(tmp_path, monkeypatch, mode):
    store = make_group(tmp_path, concurrency=2)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class BlockingClient(FakeClient):
        def request(self, prompt, snapshot):
            started.set()
            release.wait(timeout=5)
            finished.set()
            return super().request(prompt, snapshot)

    class WaitingClient(FakeClient):
        def request(self, prompt, snapshot):
            assert started.wait(timeout=2)
            return super().request(prompt, snapshot)

    scheduler = MultirouteScheduler(
        store, {"A": BlockingClient("A", delay=0), "B": WaitingClient("B", delay=0), "C": FakeClient("C")},
        concurrency=2)
    original_finish = scheduler.budget.finish

    def failing_finish(request_id, response, **kwargs):
        if response and response.get("text") == "proof-B":
            raise RuntimeError("finish boom")
        return original_finish(request_id, response, **kwargs)

    monkeypatch.setattr(scheduler.budget, "finish", failing_finish)
    with pytest.raises(RuntimeError, match="finish boom"):
        if mode == "round":
            scheduler.run_round(1, routes=["A", "B"])
        else:
            scheduler.run_pipeline({"A": [{"cycle": 1, "stage": "generate"}],
                                    "B": [{"cycle": 1, "stage": "generate"}]})
    release.set()
    assert finished.wait(timeout=5)
    assert scheduler.budget.summary()["in_flight"] == 0
    assert scheduler.budget.summary()["pending_reconciliation"] >= 1
    expected_checkpoint = "pipeline_checkpoint" if mode == "pipeline" else "checkpoint"
    assert any(event.get("kind") == expected_checkpoint for event in store._rows("events.jsonl"))


def test_late_route_initial_snapshot_is_frozen_and_groups_are_isolated(tmp_path):
    store = make_group(tmp_path / "one", "group_one")
    other = make_group(tmp_path / "two", "group_two")
    clients = {r: FakeClient(r, delay=0.03 if r == "A" else 0) for r in "ABC"}
    first = MultirouteScheduler(store, clients).run_round(1)
    second = MultirouteScheduler(other, {r: FakeClient(r) for r in "ABC"}).run_round(1)
    assert first["initial_snapshot_hash"] == second["initial_snapshot_hash"] == store.read_group()["snapshot_hash"]
    assert all(snapshot == {"approved": []} for client in clients.values() for _, snapshot in client.seen)
    assert {c["candidate_id"] for c in store.candidates()}.isdisjoint({c["candidate_id"] for c in other.candidates()})
    assert len({c["candidate_id"] for c in store.candidates()} & {c["candidate_id"] for c in other.candidates()}) == 0


def test_invalid_response_is_technical_failure_and_releases_inflight(tmp_path):
    store = make_group(tmp_path, concurrency=1)

    class InvalidClient:
        def request(self, prompt, snapshot):
            return "not-a-dict"

    scheduler = MultirouteScheduler(store, {r: InvalidClient() for r in "ABC"}, concurrency=1)
    result = scheduler.run_round(1)
    assert result["errors"]["A"] == "invalid response envelope"
    assert scheduler.budget.summary()["in_flight"] == 0
    assert scheduler.budget.summary()["completed_or_failed"] == 3
    assert scheduler.budget.summary()["paused_reason"] is None


class SlowClient(FakeClient):
    def request(self, prompt, snapshot):
        raise TimeoutError("direct timeout after physical start")


def test_direct_client_timeout_error_leaves_persistent_physical_lease(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    client = SlowClient("A")
    scheduler = MultirouteScheduler(store, {r: client if r == "A" else FakeClient(r) for r in "ABC"},
                                    concurrency=1)
    result = scheduler.run_round(1, routes=["A"])
    assert result["errors"]["A"] == "request timeout"
    assert result["budget"]["pending_reconciliation"] == 1
    assert result["budget"]["in_flight"] == 0
    request_id = store._rows("requests.jsonl")[-1]["request_id"]
    assert request_id in scheduler.physical_leases()

    scheduler.budget.reconcile(request_id, "failed")
    reopened = GroupStore.open(store.path)
    other = MultirouteScheduler(reopened, {r: FakeClient(r, delay=0) for r in "ABC"}, concurrency=1)
    with pytest.raises(MultirouteError, match="physical"):
        other.run_round(1, routes=["A"])
    assert client.seen == []

    scheduler.abandon_physical(request_id)
    assert scheduler.physical_leases() == {}
    assert other.run_round(1, routes=["A"])["candidates"]["A"]


def test_direct_timeout_lease_is_atomic_with_unknown_transition(tmp_path, monkeypatch):
    store = make_group(tmp_path, concurrency=1)
    timeout_client = SlowClient("A")
    other_client = FakeClient("B", delay=0)
    scheduler = MultirouteScheduler(
        store, {"A": timeout_client, "B": other_client, "C": FakeClient("C")}, concurrency=1)
    original = scheduler.budget.mark_unknown
    interleaved = []

    def reconcile_and_reserve_between_old_steps(request_id, reason, **kwargs):
        row = original(request_id, reason, **kwargs)
        other_budget = BudgetLedger(GroupStore.open(store.path))
        other_budget.reconcile(request_id, "failed")
        try:
            other_budget.reserve("B", "generate")
        except MultirouteError as exc:
            interleaved.append(str(exc))
        else:
            interleaved.append("reserved")
        return row

    monkeypatch.setattr(scheduler.budget, "mark_unknown", reconcile_and_reserve_between_old_steps)
    result = scheduler.run_round(1, routes=["A"])
    assert result["errors"] == {"A": "request timeout"}
    assert interleaved == ["physical requests still in flight"]
    assert other_client.seen == []
    assert len(store.runs()) == 1
    assert len(store._rows("requests.jsonl")) == 3  # reserve + timeout + reconcile, no reserve B


def test_request_timeout_marks_unknown_and_stops_new_dispatch(tmp_path, record_property):
    store = make_group(tmp_path, concurrency=1, request_timeout_seconds=0.05)
    release = threading.Event()
    started = threading.Event()
    times = {}

    class SlowClient:
        def request(self, prompt, snapshot):
            times["start"] = time.monotonic()
            started.set()
            assert release.wait(timeout=10)
            times["release"] = time.monotonic()
            return {"text": "late", "candidate": {"statement": "S<1", "proof": "late", "assumptions": []}}

    scheduler = MultirouteScheduler(store, {r: SlowClient() for r in "ABC"}, concurrency=1)
    try:
        times["dispatch"] = time.monotonic()
        result = scheduler.run_round(1, routes=["A"])
        times["returned"] = time.monotonic()
        assert started.wait(timeout=2)
        assert scheduler.physical_leases()
        with pytest.raises(MultirouteError, match="physical"):
            scheduler.run_round(2, routes=["B"])
    finally:
        times["release_requested"] = time.monotonic()
        release.set()
    assert times["dispatch"] <= times["start"] <= times["returned"] <= times["release_requested"]
    record_property("timing_monotonic", repr(times))
    record_property("timeout_seconds", scheduler.request_timeout_seconds)
    assert result["errors"]["A"] == "request timeout"
    assert result["budget"]["pending_reconciliation"] == 1
    assert result["budget"]["in_flight"] == 0
    assert result["budget"]["completed_or_failed"] == 0
    assert result["candidates"] == {}


def test_client_timeout_error_marks_unknown_instead_of_failed(tmp_path):
    store = make_group(tmp_path, concurrency=1)

    class TimeoutClient:
        def request(self, prompt, snapshot):
            raise TimeoutError("upstream deadline exceeded")

    scheduler = MultirouteScheduler(store, {r: TimeoutClient() for r in "ABC"}, concurrency=1)
    result = scheduler.run_round(1, routes=["A"])
    assert result["errors"]["A"] == "request timeout"
    assert result["budget"]["pending_reconciliation"] == 1
    assert result["budget"]["in_flight"] == 0
    assert result["budget"]["completed_or_failed"] == 0


def test_timed_out_physical_request_blocks_dispatch_until_it_finishes(tmp_path):
    store = make_group(tmp_path, concurrency=1, request_timeout_seconds=0.05)

    class BlockingClient:
        def __init__(self):
            self.calls = 0
            self.started = threading.Event()
            self.release = threading.Event()

        def request(self, prompt, snapshot):
            self.calls += 1
            if self.calls == 1:
                self.started.set()
                if not self.release.wait(timeout=2):
                    raise RuntimeError("test release timed out")
            return {"text": "proof", "finish_reason": "stop",
                    "candidate": {"statement": "S<1", "proof": "proof", "assumptions": []}}

    blocking = BlockingClient()
    scheduler = MultirouteScheduler(store, {r: blocking if r == "A" else FakeClient(r) for r in "ABC"},
                                    concurrency=1)
    first = scheduler.run_round(1, routes=["A"])
    assert blocking.started.wait(timeout=1)
    request_id = store._rows("requests.jsonl")[-1]["request_id"]
    scheduler.budget.reconcile(request_id, "failed")

    reopened = GroupStore.open(store.path)
    other = MultirouteScheduler(reopened, {r: FakeClient(r, delay=0) for r in "ABC"}, concurrency=1)
    with pytest.raises(MultirouteError, match="physical"):
        other.run_round(1, routes=["A"])
    assert blocking.calls == 1
    assert len(reopened.runs()) == 1

    blocking.release.set()
    deadline = time.time() + 2
    while scheduler.physical_leases() and time.time() < deadline:
        time.sleep(0.01)
    assert scheduler.physical_leases() == {}
    second = other.run_round(1, routes=["A"])
    assert second["candidates"]["A"]
    assert len(reopened.runs()) == 2


def test_abandon_physical_explicitly_releases_timed_out_lease(tmp_path):
    store = make_group(tmp_path, concurrency=1, request_timeout_seconds=0.05)
    release = threading.Event()

    class BlockingClient:
        def request(self, prompt, snapshot):
            release.wait(timeout=2)
            return {"text": "late"}

    scheduler = MultirouteScheduler(store, {r: BlockingClient() if r == "A" else FakeClient(r) for r in "ABC"},
                                    concurrency=1)
    try:
        scheduler.run_round(1, routes=["A"])
        request_id = store._rows("requests.jsonl")[-1]["request_id"]
        assert request_id in scheduler.physical_leases()
        scheduler.abandon_physical(request_id)
        assert scheduler.physical_leases() == {}
    finally:
        release.set()


def test_physical_lease_blocks_budget_reserve_after_unknown_reconciliation(tmp_path):
    store = make_group(tmp_path, concurrency=1, request_timeout_seconds=0.05)
    release = threading.Event()

    class BlockingClient:
        def request(self, prompt, snapshot):
            release.wait(timeout=2)
            return {"text": "late"}

    scheduler = MultirouteScheduler(store, {r: BlockingClient() if r == "A" else FakeClient(r) for r in "ABC"},
                                    concurrency=1)
    try:
        scheduler.run_round(1, routes=["A"])
        request_id = store._rows("requests.jsonl")[-1]["request_id"]
        scheduler.budget.reconcile(request_id, "failed")

        reopened = GroupStore.open(store.path)
        other = MultirouteScheduler(reopened, {r: FakeClient(r, delay=0) for r in "ABC"}, concurrency=1)
        rows_before = len(reopened._rows("requests.jsonl"))
        with pytest.raises(MultirouteError, match="physical"):
            other.budget.reserve("B", "generate")
        assert other.budget.summary()["in_flight"] == 0
        assert len(reopened._rows("requests.jsonl")) == rows_before
    finally:
        release.set()


def test_resume_unknown_run_is_rejected_without_creating_mapping(tmp_path):
    store = make_group(tmp_path)
    clients = {r: FakeClient(r) for r in "ABC"}
    scheduler = MultirouteScheduler(store, clients)
    with pytest.raises(Exception, match="unknown run"):
        scheduler.run_round(1, resume_routes={"A": "missing-run"})
    assert store.runs() == []
    assert store._rows("requests.jsonl") == []
    assert all(not client.seen for client in clients.values())


def test_resume_preflight_failure_does_not_create_other_routes(tmp_path):
    store = make_group(tmp_path / "local", "group_local")
    foreign = make_group(tmp_path / "foreign", "group_foreign")
    foreign.register_run("foreign-run", "B")
    store._append("runs.jsonl", foreign.runs()[0])
    scheduler = MultirouteScheduler(store, {r: FakeClient(r) for r in "ABC"})
    with pytest.raises(Exception, match="group"):
        scheduler.run_round(1, routes=["A", "B"], resume_routes={"B": "foreign-run"})
    assert [r for r in store.runs() if r["group_id"] == "group_local"] == []
    assert store._rows("requests.jsonl") == []


def test_resume_rejects_foreign_group_run_before_dispatch(tmp_path):
    store = make_group(tmp_path / "local", "group_local")
    foreign = make_group(tmp_path / "foreign", "group_foreign")
    foreign.register_run("foreign-run", "A")
    store._append("runs.jsonl", foreign.runs()[0])
    clients = {r: FakeClient(r) for r in "ABC"}
    scheduler = MultirouteScheduler(store, clients)
    with pytest.raises(Exception, match="group"):
        scheduler.run_round(1, resume_routes={"A": "foreign-run"})
    assert store._rows("requests.jsonl") == []
    assert all(not client.seen for client in clients.values())


def test_invalid_parent_candidate_preflight_leaves_all_routes_unwritten(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    clients = {r: FakeClient(r) for r in "ABC"}
    scheduler = MultirouteScheduler(store, clients, concurrency=1)
    tracked = ("runs.jsonl", "requests.jsonl", "events.jsonl", "index.json")
    before = {name: (store.path / name).read_bytes() for name in tracked}

    with pytest.raises(MultirouteError, match="candidate_id"):
        scheduler.run_round(1, routes=["A", "B"], parent_candidates={"B": "../escape"})

    assert store.runs() == []
    assert store._rows("requests.jsonl") == []
    assert all(not client.seen for client in clients.values())
    assert {name: (store.path / name).read_bytes() for name in tracked} == before


def test_resume_revalidates_persisted_parent_candidate_before_any_side_effect(tmp_path):
    store = make_group(tmp_path, concurrency=1)
    client = FakeClient("A")
    scheduler = MultirouteScheduler(store, {r: client if r == "A" else FakeClient(r) for r in "ABC"}, concurrency=1)
    first = scheduler.run_round(1, routes=["A"])
    parent_id = first["candidates"]["A"]
    derived = scheduler.run_round(2, routes=["A"], parent_candidates={"A": parent_id})
    run_id = derived["runs"]["A"]
    candidate_id = parent_id
    path = store.path / "candidates" / f"{candidate_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["group_id"] = "group_foreign"
    path.write_text(json.dumps(payload), encoding="utf-8")
    tracked = ("runs.jsonl", "requests.jsonl", "events.jsonl", "candidates.jsonl", "index.json")
    before = {name: (store.path / name).read_bytes() for name in tracked}
    calls_before = len(client.seen)

    with pytest.raises(MultirouteError, match="group"):
        scheduler.run_round(1, routes=["A"], resume_routes={"A": run_id})

    assert len(client.seen) == calls_before
    assert {name: (store.path / name).read_bytes() for name in tracked} == before


def test_pause_drains_inflight_and_resume_rechecks_budget(tmp_path):
    store = make_group(tmp_path)
    scheduler = MultirouteScheduler(store, {r: FakeClient(r) for r in "ABC"})
    first = scheduler.run_round(1)
    scheduler.pause("test")
    with pytest.raises(Exception, match="paused"):
        scheduler.run_round(2)
    scheduler.resume()
    second = scheduler.run_round(2, resume_routes={"A": first["runs"]["A"]})
    assert second["runs"]["A"] == first["runs"]["A"]
    request = scheduler.budget.reserve("A", "generate")
    scheduler.budget.mark_unknown(request["request_id"], "timeout")
    scheduler.pause("timeout")
    with pytest.raises(Exception, match="reconcile"):
        scheduler.resume()


def test_resume_uses_original_run_and_derivation_gets_new_run(tmp_path):
    store = make_group(tmp_path)
    clients = {r: FakeClient(r) for r in "ABC"}
    scheduler = MultirouteScheduler(store, clients)
    first = scheduler.run_round(1)
    original = next(r for r in store.runs() if r["route_id"] == "A")
    resumed = scheduler.run_round(1, resume_routes={"A": original["run_id"]})
    assert resumed["runs"]["A"] == original["run_id"]
    parent = next(c for c in store.candidates() if c["route_id"] == "A")
    derived = scheduler.run_round(2, parent_candidates={"A": parent["candidate_id"]})
    assert derived["runs"]["A"] != original["run_id"]
    run = next(r for r in store.runs() if r["run_id"] == derived["runs"]["A"])
    assert run["parent_candidate"] == parent["candidate_id"]

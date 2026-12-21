import threading

import pytest

from rethlas_step5.multiroute import GroupStore, MultirouteError
from rethlas_step5.multiroute_budget import BudgetLedger
from test_multiroute_core import group_data, route_data


def setup_budget(tmp_path, limit=3):
    data = group_data()
    data["config"] = {"request_limit": 20, "concurrency": 3}
    store = GroupStore.create(tmp_path, data)
    store.add_route(route_data("A"))
    store.add_route(route_data("B"))
    return store, BudgetLedger(store, request_limit=limit)


def test_reservation_is_atomic_for_last_slot(tmp_path):
    data = group_data()
    data["config"] = {"request_limit": 20, "concurrency": 3}
    store = GroupStore.create(tmp_path, data)
    store.add_route(route_data("A"))
    budget = BudgetLedger(store, request_limit=1)
    results = []
    barrier = threading.Barrier(12)

    def reserve(i):
        barrier.wait()
        try:
            results.append(budget.reserve("A", "generate", client_id=f"client-{i}")["request_id"])
        except MultirouteError:
            pass

    threads = [threading.Thread(target=reserve, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 1
    assert budget.summary()["reserved"] == 1


def test_retry_is_new_request_and_source_chain_is_deduplicated(tmp_path):
    _, budget = setup_budget(tmp_path, limit=4)
    parent = budget.reserve("A", "generate")
    budget.finish(parent["request_id"], response={"text": "draft"})
    child = budget.reserve("A", "generate", inherited_ids={parent["request_id"]}, retry_of=parent["request_id"])
    assert child["request_id"] != parent["request_id"]
    assert child["retry_of"] == parent["request_id"]
    summary = budget.summary()
    assert summary["source_call_count"] == 2
    assert summary["new_calls"] == 2


def test_inherited_source_chain_counts_against_group_limit(tmp_path):
    _, budget = setup_budget(tmp_path, limit=3)
    first = budget.reserve("A", "generate", inherited_ids={"historical-1", "historical-2"})
    budget.finish(first["request_id"], {"text": "draft"})
    assert budget.summary()["source_call_count"] == 3
    with pytest.raises(MultirouteError, match="budget"):
        budget.reserve("A", "generate", inherited_ids={"historical-1", "historical-2"})


def test_summary_counts_only_terminal_requests_as_completed_or_failed(tmp_path):
    store = GroupStore.create(tmp_path / "group", group_data())
    store.add_route(route_data("A"))
    ledger = BudgetLedger(store, request_limit=3)
    request = ledger.reserve("A", "generate")
    assert ledger.summary()["completed_or_failed"] == 0
    ledger.finish(request["request_id"], {"text": "ok"})
    assert ledger.summary()["completed_or_failed"] == 1
    failed = ledger.reserve("A", "generate")
    ledger.finish(failed["request_id"], None, technical_error="offline failure")
    assert ledger.summary()["completed_or_failed"] == 2


def test_cross_instance_last_slot_race_has_one_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    store = GroupStore.create(tmp_path, {**group_data(), "config": {"request_limit": 1, "concurrency": 1}})
    store.add_route(route_data("A"))
    barrier = threading.Barrier(12)

    def reserve(i):
        ledger = BudgetLedger(GroupStore.open(tmp_path))
        barrier.wait()
        try:
            ledger.reserve("A", f"draft-{i}")
            return True
        except MultirouteError:
            return False

    with ThreadPoolExecutor(max_workers=12) as pool:
        outcomes = list(pool.map(reserve, range(12)))
    assert outcomes.count(True) == 1
    assert BudgetLedger(GroupStore.open(tmp_path)).summary()["reserved"] == 1


def test_default_budget_uses_frozen_group_concurrency(tmp_path):
    data = group_data()
    data["config"] = {"request_limit": 6, "concurrency": 3}
    store = GroupStore.create(tmp_path, data)
    store.add_route(route_data("A"))
    budget = BudgetLedger(store)
    assert budget.configured_concurrency == 3
    assert budget.summary()["effective_concurrency"] == 3


def test_pause_is_persistent_across_ledger_instances(tmp_path):
    store, budget = setup_budget(tmp_path, limit=3)
    budget.pause("operator-stop")
    reopened = BudgetLedger(GroupStore.open(tmp_path))
    with pytest.raises(MultirouteError, match="operator-stop"):
        reopened.reserve("A", "draft")


def test_reserve_rechecks_deadline_after_waiting_for_cross_instance_lock(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    import rethlas_step5.multiroute as store_module
    import rethlas_step5.multiroute_budget as budget_module

    store, budget = setup_budget(tmp_path, limit=3)
    clock = {"now": datetime(2026, 12, 18, tzinfo=timezone.utc)}
    entered = threading.Event()

    class ControlledDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock["now"]

    real_assert = store.assert_within_deadline

    def signal_entry():
        entered.set()
        return real_assert()

    monkeypatch.setattr(store_module, "datetime", ControlledDateTime)
    monkeypatch.setattr(budget_module, "datetime", ControlledDateTime)
    monkeypatch.setattr(store, "assert_within_deadline", signal_entry)
    outcomes = []

    def reserve():
        try:
            budget.reserve("A", "generate")
        except MultirouteError as exc:
            outcomes.append(str(exc))
        else:
            outcomes.append("reserved")

    from rethlas_step5.multiroute import FileLock
    with FileLock(store.path / ".lock"):
        thread = threading.Thread(target=reserve)
        thread.start()
        assert entered.wait(timeout=2)
        clock["now"] = datetime(2028, 1, 1, tzinfo=timezone.utc)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert outcomes == ["group deadline exceeded"]
    assert store._rows("requests.jsonl") == []
    assert budget.summary()["reserved"] == 0


def test_expired_group_deadline_blocks_new_requests(tmp_path):
    data = group_data()
    data["deadline_utc"] = "2000-01-01T00:00:00Z"
    store = GroupStore.create(tmp_path, data)
    store.add_route(route_data("A"))
    budget = BudgetLedger(store)
    with pytest.raises(MultirouteError, match="deadline"):
        budget.reserve("A", "generate")


def test_pending_timeout_is_retained_until_explicit_reconciliation(tmp_path):
    data = group_data()
    data["config"] = {"request_limit": 20, "concurrency": 3}
    store = GroupStore.create(tmp_path, data)
    store.add_route(route_data("A"))
    budget = BudgetLedger(store, request_limit=20)
    request = budget.reserve("A", "generate")
    budget.mark_unknown(request["request_id"], "timeout")
    with pytest.raises(MultirouteError, match="reconcile"):
        budget.reserve("A", "generate")
    budget.reconcile(request["request_id"], "completed")
    assert budget.summary()["pending_reconciliation"] == 0
    assert budget.reserve("A", "generate")["request_id"]


def test_two_empty_bodies_reduce_concurrency_and_stop_after_third(tmp_path):
    store, budget = setup_budget(tmp_path, limit=6)
    for _ in range(3):
        request = budget.reserve("A", "generate")
        budget.finish(request["request_id"], response={"text": "", "finish_reason": "stop", "stream_events": {}})
    assert budget.summary()["effective_concurrency"] == 1
    assert budget.summary()["empty_bodies"] == 3
    assert budget.summary()["paused_reason"] == "empty_response_circuit_open"
    with pytest.raises(MultirouteError):
        budget.reserve("B", "generate")


def test_empty_response_circuit_requires_explicit_persistent_reset(tmp_path):
    store, budget = setup_budget(tmp_path, limit=6)
    for _ in range(3):
        request = budget.reserve("A", "generate")
        budget.finish(request["request_id"], {"text": ""})
    with pytest.raises(MultirouteError, match="empty_response_circuit_open"):
        budget.resume()
    budget.resume(reset_empty_circuit=True)
    reopened = BudgetLedger(GroupStore.open(tmp_path), concurrency=3)
    assert reopened.summary()["paused_reason"] is None
    assert reopened.summary()["effective_concurrency"] == 3
    assert reopened.reserve("B", "generate")["route_id"] == "B"


def test_first_attempt_reserves_one_slot_per_unattempted_route(tmp_path):
    _, budget = setup_budget(tmp_path, limit=2)
    first = budget.reserve("A", "generate")
    budget.finish(first["request_id"], response={"text": "one"})
    with pytest.raises(MultirouteError):
        budget.reserve("A", "retry")
    second = budget.reserve("B", "generate")
    assert second["route_id"] == "B"

import json

import pytest

from rethlas_step5.ledger import Ledger
from rethlas_step5.multiroute import GroupStore, MultirouteError
from rethlas_step5.multiroute_adapter import SingleRouteExploreAdapter
from rethlas_step5.multiroute_scheduler import MultirouteScheduler
from rethlas_step5.runner import Step5Runner
from test_multiroute_core import group_data, route_data


class OfflineStep5Client:
    def __init__(self):
        self.calls = []

    def request(self, messages, max_tokens):
        self.calls.append((messages, max_tokens))
        return {"ok": True, "http_status": 200, "model": "step-5", "finish_reason": "stop",
                "content": json.dumps({"candidate": {"statement": "S<1", "proof": "offline telescope", "assumptions": []}}),
                "usage": {"completion_tokens": 10}}


def test_adapter_reuses_single_route_runner_and_binds_group_request(tmp_path):
    store = GroupStore.create(tmp_path / "group", group_data())
    store.add_route(route_data("A"))
    client = OfflineStep5Client()
    ledgers = {}

    def make_runner(prompt):
        run_id = prompt["run_id"]
        run_dir = tmp_path / "single-route" / run_id
        (run_dir / "step5").mkdir(parents=True)
        ledger = Ledger(run_dir / "ledger.json", problem_id="paper_TEST", mode="explore",
                        run_id=run_id, step5_max=2, gpt_max=0)
        ledgers[run_id] = ledger
        return Step5Runner(client, ledger, run_dir)

    adapter = SingleRouteExploreAdapter(make_runner)
    result = MultirouteScheduler(store, {"A": adapter}).run_round(1)
    run_id = result["runs"]["A"]
    ledger = ledgers[run_id]
    assert len(client.calls) == 1
    assert ledger.state["run_id"] == run_id
    assert ledger.state["budgets"]["step5_used"] == 1
    assert ledger.state["budgets"]["gpt_used"] == 0
    binding = ledger.get_checkpoint("multiroute_binding")
    assert binding["group_id"] == "group_test"
    assert binding["group_request_id"]
    assert binding["run_id"] == run_id
    assert ledger.state["step5_calls"][0]["call_id"] == binding["group_request_id"]
    assert store._rows("requests.jsonl")[-1]["single_route_call_id"] == binding["group_request_id"]
    assert store.candidates()[0]["proof"] == "offline telescope"
    assert ledger.state["step5_calls"][0]["status"] == "completed"
    resumed = MultirouteScheduler(store, {"A": adapter}).run_round(2, resume_routes={"A": run_id})
    assert resumed["runs"]["A"] == run_id
    assert len(ledgers) == 1
    assert ledger.state["budgets"]["step5_used"] == 2
    assert len(store.candidates()) == 2


@pytest.mark.parametrize("reuse", ["cached", "restored"])
@pytest.mark.parametrize(("field", "value"), [("group_id", "group_two"), ("route_id", "B")])
def test_adapter_rejects_rebound_run_without_rewriting_binding(tmp_path, reuse, field, value):
    run_id = "shared-run"
    run_dir = tmp_path / "single-route" / run_id
    (run_dir / "step5").mkdir(parents=True)
    ledger_path = run_dir / "ledger.json"
    client = OfflineStep5Client()

    def make_runner(prompt):
        ledger = Ledger(ledger_path, problem_id="paper_TEST", mode="explore",
                        run_id=run_id, step5_max=4, gpt_max=0)
        return Step5Runner(client, ledger, run_dir)

    def restore_runner(prompt):
        return Step5Runner(client, Ledger.load(ledger_path), run_dir)

    prompt = {"problem_id": "paper_TEST", "group_id": "group_one", "route_id": "A",
              "run_id": run_id, "cycle": 1, "group_request_id": "request-1"}
    adapter = SingleRouteExploreAdapter(make_runner)
    adapter.request(prompt, {"approved": []})
    before = ledger_path.read_bytes()
    if reuse == "restored":
        adapter = SingleRouteExploreAdapter(restore_runner)
    rebound = {**prompt, field: value, "cycle": 2, "group_request_id": "request-2"}
    with pytest.raises(MultirouteError, match="binding"):
        adapter.request(rebound, {"approved": []})
    assert ledger_path.read_bytes() == before
    assert len(client.calls) == 1


def test_direct_adapter_without_scheduler_keeps_existing_runner_contract(tmp_path):
    run_dir = tmp_path / "single-route"
    (run_dir / "step5").mkdir(parents=True)
    client = OfflineStep5Client()
    ledger = Ledger(run_dir / "ledger.json", problem_id="paper_TEST", mode="explore",
                    run_id="run-A", step5_max=2, gpt_max=0)
    adapter = SingleRouteExploreAdapter(Step5Runner(client, ledger, run_dir))
    prompt = {"problem_id": "paper_TEST", "group_id": "group_one", "route_id": "A",
              "run_id": "run-A", "cycle": 1, "group_request_id": "request-1"}
    response = adapter.request(prompt, {"approved": []})
    assert response["candidate"]["proof"] == "offline telescope"
    assert len(client.calls) == 1


def test_empty_sse_is_preserved_as_empty_response_not_generic_error(tmp_path):
    store = GroupStore.create(tmp_path / "group", group_data())
    store.add_route(route_data("A"))
    raw_body = b'data: {"choices":[{"delta":{"reasoning_content":"..."}}]}\n\ndata: [DONE]\n\n'

    class EmptySSEClient:
        def request(self, messages, max_tokens):
            return {"ok": False, "http_status": 200, "model": "step-5",
                    "finish_reason": None, "content": "", "usage": {"completion_tokens": 7},
                    "error": "no assistant content", "error_type": "EmptyResponseBody",
                    "stream_events": {"data": 2, "done": 1},
                    "raw_body_length": len(raw_body), "request_id": "physical-empty-1"}

    def make_runner(prompt):
        run_id = prompt["run_id"]
        run_dir = tmp_path / "single-route" / run_id
        (run_dir / "step5").mkdir(parents=True)
        ledger = Ledger(run_dir / "ledger.json", problem_id="paper_TEST", mode="explore",
                        run_id=run_id, step5_max=2, gpt_max=0)
        return Step5Runner(EmptySSEClient(), ledger, run_dir)

    scheduler = MultirouteScheduler(store, {"A": SingleRouteExploreAdapter(make_runner)})
    result = scheduler.run_round(1)
    assert result["errors"] == {"A": "Step5ResponseError"}
    row = store._rows("requests.jsonl")[-1]
    assert row["empty_body"] is True
    assert row["failure_kind"] == "empty_sse"
    assert row["http_status"] == 200
    assert row["raw_body_length"] == len(raw_body)
    assert row["finish_reason"] is None
    assert row["error_type"] == "EmptyResponseBody"
    assert row["token_stats"] == {"completion_tokens": 7}
    assert result["budget"]["empty_bodies"] == 1
    assert store.candidates() == []


def test_direct_adapter_rejects_run_id_mismatch_without_mutation(tmp_path):
    run_dir = tmp_path / "single-route"
    (run_dir / "step5").mkdir(parents=True)
    ledger_path = run_dir / "ledger.json"
    client = OfflineStep5Client()
    ledger = Ledger(ledger_path, problem_id="paper_TEST", mode="explore",
                    run_id="run-A", step5_max=2, gpt_max=0)
    adapter = SingleRouteExploreAdapter(Step5Runner(client, ledger, run_dir))
    before = ledger_path.read_bytes()
    prompt = {"problem_id": "paper_TEST", "group_id": "group_one", "route_id": "A",
              "run_id": "run-B", "cycle": 1, "group_request_id": "request-1"}
    with pytest.raises(MultirouteError, match="run identity mismatch"):
        adapter.request(prompt, {"approved": []})
    assert ledger_path.read_bytes() == before
    assert client.calls == []

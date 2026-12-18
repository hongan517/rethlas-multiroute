from __future__ import annotations

import json
import queue
import socket
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from rethlas_step5.codex_client import CodexClient
from rethlas_step5.multiroute import MultirouteError
from rethlas_step5.multiroute_audit import (
    ExternalActionAudit,
    ExternalActionBlocked,
    external_action_sentinel,
)
from rethlas_step5.protocol import Step5Client, WorkerClient
from rethlas_step5.runner import Step5Runner
from rethlas_step5.ledger import Ledger
from rethlas_step5.verification_service import VerificationService


def test_external_action_audit_is_runtime_derived_and_thread_safe() -> None:
    audit = ExternalActionAudit()
    audit.record("real_requests", 2)
    audit.record("real_requests")
    audit.record("real_worker_starts")

    snapshot = audit.snapshot()

    assert snapshot["counters"]["real_requests"] == 3
    assert snapshot["counters"]["real_worker_starts"] == 1
    assert snapshot["counters"]["formal_verifications"] == 0
    assert len(snapshot["events"]) == 3
    with pytest.raises(MultirouteError, match="unknown external action"):
        audit.record("not_an_action")


def test_sentinel_blocks_and_counts_network_and_process_starts() -> None:
    audit = ExternalActionAudit()
    with pytest.raises(ExternalActionBlocked):
        with external_action_sentinel(audit):
            socket.socket()
    with pytest.raises(ExternalActionBlocked):
        with external_action_sentinel(audit):
            subprocess.Popen(["wsl.exe", "worker.py"])

    snapshot = audit.snapshot()
    assert snapshot["counters"]["network_requests"] == 1
    assert snapshot["counters"]["process_starts"] == 1
    assert snapshot["counters"]["real_worker_starts"] == 1


def test_sentinel_counts_high_level_external_actions_without_running_them() -> None:
    audit = ExternalActionAudit()
    with external_action_sentinel(audit):
        with pytest.raises(ExternalActionBlocked):
            Step5Client.__new__(Step5Client).request([])
        with pytest.raises(ExternalActionBlocked):
            WorkerClient.__new__(WorkerClient).verify_proof("statement", "proof")
        with pytest.raises(ExternalActionBlocked):
            WorkerClient.__new__(WorkerClient).publish_verified("P", {}, "0" * 64, "R")
        with pytest.raises(ExternalActionBlocked):
            CodexClient.__new__(CodexClient).run("prompt", Path("."))
        with pytest.raises(ExternalActionBlocked):
            VerificationService.__new__(VerificationService).start()

    counters = audit.snapshot()["counters"]
    assert counters["real_requests"] == 1
    assert counters["formal_verifications"] == 1
    assert counters["formal_publications"] == 1
    assert counters["final_reviews"] == 1
    assert counters["verification_service_starts"] == 1


class FakeWorkerStdin:
    def __init__(self):
        self.writes = []

    def write(self, message):
        self.writes.append(message)
        return len(message)

    def flush(self):
        pass


def test_sentinel_counts_direct_worker_request_at_real_entry_point():
    audit = ExternalActionAudit()
    with external_action_sentinel(audit):
        stdin = FakeWorkerStdin()
        client = WorkerClient.__new__(WorkerClient)
        client._closed = False
        client.guard = None
        client._lock = threading.Lock()
        client._messages = queue.Queue()
        client.proc = SimpleNamespace(stdin=stdin)
        with pytest.raises(ExternalActionBlocked):
            client.request("verify_proof", statement="S", proof="P")

    snapshot = audit.snapshot()
    assert snapshot["counters"]["real_requests"] == 1
    assert snapshot["counters"]["formal_verifications"] == 1
    assert snapshot["counters"]["real_worker_starts"] == 0
    assert snapshot["counters"]["network_requests"] == 0
    assert stdin.writes == []


def test_sentinel_rejects_all_direct_worker_operation_entries():
    audit = ExternalActionAudit()
    with external_action_sentinel(audit):
        for op in ("load_problem", "memory_tool", "write_blueprint", "preflight_run",
                   "artifact_status", "publish_verified", "verify_proof", "shutdown"):
            client = WorkerClient.__new__(WorkerClient)
            client._closed = False
            client.guard = None
            client._lock = threading.Lock()
            client._messages = queue.Queue()
            client.proc = SimpleNamespace(stdin=FakeWorkerStdin())
            with pytest.raises(ExternalActionBlocked):
                client.request(op)

    counters = audit.snapshot()["counters"]
    assert counters["real_requests"] == 8
    assert counters["formal_verifications"] == 1
    assert counters["formal_publications"] == 1
    assert counters["real_worker_starts"] == 0


def test_offline_runner_request_remains_unchanged_outside_sentinel(tmp_path):
    class OfflineClient:
        def request(self, messages, max_tokens):
            return {"ok": True, "http_status": 200, "model": "step-5", "finish_reason": "stop",
                    "content": json.dumps({"branch": "b", "current_conclusion": "c", "proof_or_counterexample": "p",
                                           "dependencies": [], "unresolved_gaps": [], "next_step": "n"}),
                    "usage": {"completion_tokens": 1}}

    run_dir = tmp_path / "run"
    (run_dir / "step5").mkdir(parents=True)
    ledger = Ledger(run_dir / "ledger.json", problem_id="P", mode="explore",
                    run_id="run-A", step5_max=1, gpt_max=0)
    runner = Step5Runner(OfflineClient(), ledger, run_dir)
    runner.ask("probe", "prompt", max_attempts=1, call_id="request-1")
    assert ledger.state["step5_calls"][-1]["status"] == "completed"

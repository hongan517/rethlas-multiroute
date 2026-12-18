from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rethlas_step5.ledger import Ledger
from rethlas_step5.draft_protocol import parse_chunked_draft
from rethlas_step5.runner import Step5Runner


class FakeStep5Client:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.calls = []

    def request(self, messages, max_tokens=8192):
        self.calls.append({"messages": messages, "max_tokens": max_tokens})
        return dict(self.response)


def valid_response() -> dict:
    return {
        "ok": True,
        "http_status": 200,
        "request_id": "req-1",
        "elapsed_ms": 10,
        "model": "step-5",
        "finish_reason": "stop",
        "usage": {"total_tokens": 3},
        "content": '{"branch":"B","current_conclusion":"candidate","proof_or_counterexample":"proof","dependencies":[],"unresolved_gaps":[],"next_step":"draft"}',
    }


class Step5RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ledger = Ledger(
            self.root / "state.json",
            problem_id="p",
            mode="zero-gpt",
            step5_max=3,
            gpt_max=0,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_failed_request_still_consumes_budget(self) -> None:
        client = FakeStep5Client({"ok": False, "http_status": 503, "error": "simulated"})
        runner = Step5Runner(client, self.ledger, self.root / "run")
        with self.assertRaises(RuntimeError):
            runner.ask("probe", "hello")
        self.assertEqual(self.ledger.state["budgets"]["step5_used"], 1)
        self.assertEqual(self.ledger.state["step5_calls"][0]["status"], "failed")

    def test_truncated_response_is_not_accepted(self) -> None:
        response = valid_response()
        response["finish_reason"] = "length"
        response["content"] = '{"branch":"B"'
        runner = Step5Runner(FakeStep5Client(response), self.ledger, self.root / "run")
        with self.assertRaises(ValueError):
            runner.ask("probe", "hello")
        self.assertEqual(self.ledger.state["step5_calls"][0]["status"], "failed")

    def test_retryable_empty_response_consumes_second_budget_and_succeeds(self) -> None:
        class SequenceClient:
            def __init__(self) -> None:
                self.responses = [
                    {"ok": False, "http_status": 200, "error_type": "EmptyResponseBody", "error": "empty"},
                    valid_response(),
                ]

            def request(self, messages, max_tokens=8192):
                return self.responses.pop(0)

        runner = Step5Runner(SequenceClient(), self.ledger, self.root / "run")
        payload = runner.ask("probe", "hello", max_attempts=2)
        self.assertEqual(payload["branch"], "B")
        self.assertEqual(self.ledger.state["budgets"]["step5_used"], 2)
        self.assertEqual(self.ledger.state["step5_calls"][0]["status"], "failed")
        self.assertEqual(self.ledger.state["step5_calls"][1]["status"], "completed")

    def test_empty_sse_message_is_retried_with_larger_token_budget(self) -> None:
        class SequenceClient:
            def __init__(self) -> None:
                self.responses = [
                    {
                        "ok": False,
                        "http_status": 200,
                        "error_type": "System.Management.Automation.RuntimeException",
                        "error": "StepThesis SSE stream contained no assistant content.",
                    },
                    valid_response(),
                ]
                self.calls = []

            def request(self, messages, max_tokens=8192):
                self.calls.append(max_tokens)
                return self.responses.pop(0)

        client = SequenceClient()
        runner = Step5Runner(client, self.ledger, self.root / "run")
        payload = runner.ask("probe", "hello", max_tokens=32768, max_attempts=2)
        self.assertEqual(payload["branch"], "B")
        self.assertEqual(client.calls, [32768, 65536])
        self.assertEqual(self.ledger.state["budgets"]["step5_used"], 2)

    def test_truncated_response_retry_increases_token_budget(self) -> None:
        class SequenceClient:
            def __init__(self) -> None:
                truncated = valid_response()
                truncated["finish_reason"] = "length"
                truncated["content"] = '{"branch":"B"'
                self.responses = [truncated, valid_response()]
                self.calls = []

            def request(self, messages, max_tokens=8192):
                self.calls.append(max_tokens)
                return self.responses.pop(0)

        client = SequenceClient()
        runner = Step5Runner(client, self.ledger, self.root / "run")
        payload = runner.ask("probe", "hello", max_tokens=32768, max_attempts=2)
        self.assertEqual(payload["branch"], "B")
        self.assertEqual(client.calls, [32768, 65536])
        self.assertEqual(self.ledger.state["budgets"]["step5_used"], 2)

    def test_format_error_is_retried_with_correction(self) -> None:
        class SequenceClient:
            def __init__(self) -> None:
                self.calls = []
                self.responses = [
                    {"ok": True, "http_status": 200, "model": "step-5", "finish_reason": "stop", "content": "not json"},
                    valid_response(),
                ]

            def request(self, messages, max_tokens=8192):
                self.calls.append(list(messages))
                return self.responses.pop(0)

        client = SequenceClient()
        runner = Step5Runner(client, self.ledger, self.root / "run")
        payload = runner.ask("probe", "hello", max_attempts=2)
        self.assertEqual(payload["branch"], "B")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[1][-1]["role"], "user")
        self.assertIn("invalid", client.calls[1][-1]["content"].lower())
        self.assertEqual(self.ledger.state["budgets"]["step5_used"], 2)

    def test_chunked_parser_accepts_partial_and_salvages_truncated_raw(self) -> None:
        partial = '<<<META>>>\n{"kind":"partial","uses":[],"extra":[],"open":["G1"]}\n<<<BODY>>>\n## G1\n缺口。\n<<<END>>>\n'
        response = valid_response()
        response["content"] = partial
        runner = Step5Runner(FakeStep5Client(response), self.ledger, self.root / "run")
        payload = runner.ask(
            "draft",
            "hello",
            content_parser=lambda content: parse_chunked_draft(content, statement="P"),
        )
        self.assertEqual(payload["kind"], "partial")
        self.assertEqual(self.ledger.state["step5_calls"][0]["status"], "completed")

        truncated = partial.replace("<<<END>>>\n", "")
        response2 = valid_response()
        response2["content"] = truncated
        salvaged = []
        runner2 = Step5Runner(FakeStep5Client(response2), self.ledger, self.root / "run2")
        with self.assertRaises(ValueError):
            runner2.ask(
                "draft",
                "hello",
                content_parser=lambda content: parse_chunked_draft(content, statement="P"),
                salvage_callback=lambda content, call_id, error: salvaged.append((content, call_id, str(error))),
            )
        self.assertEqual(len(salvaged), 1)
        self.assertIn("缺口。", salvaged[0][0])

    def test_valid_json_is_recorded_with_model_metadata(self) -> None:
        runner = Step5Runner(FakeStep5Client(valid_response()), self.ledger, self.root / "run")
        payload = runner.ask("probe", "hello")
        self.assertEqual(payload["branch"], "B")
        call = self.ledger.state["step5_calls"][0]
        self.assertEqual(call["status"], "completed")
        self.assertEqual(call["result"]["model"], "step-5")
        self.assertEqual(call["result"]["finish_reason"], "stop")
        self.assertTrue((self.root / "run" / call["result"]["response_path"]).is_file())

    def test_runner_rejects_unsafe_returned_call_id_before_writing(self) -> None:
        client = FakeStep5Client(valid_response())
        runner = Step5Runner(client, self.ledger, self.root / "run")
        outside = self.root / "escaped.json"
        with patch.object(self.ledger, "reserve_step5", return_value={"call_id": "../../escaped"}):
            with self.assertRaises(ValueError):
                runner.ask("probe", "hello", call_id="request-1")
        self.assertFalse(outside.exists())
        self.assertEqual(client.calls, [])

    def test_runner_rejects_unsafe_caller_call_id_before_reservation(self) -> None:
        client = FakeStep5Client(valid_response())
        runner = Step5Runner(client, self.ledger, self.root / "run")
        with patch.object(self.ledger, "reserve_step5") as reserve:
            with self.assertRaises(ValueError):
                runner.ask("probe", "hello", call_id="../../escaped")
        reserve.assert_not_called()
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()

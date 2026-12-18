from __future__ import annotations

import json
import selectors
import subprocess
import sys
import unittest
from pathlib import Path


GENERATION_ROOT = Path(__file__).resolve().parents[2]
WORKER = GENERATION_ROOT / "step5" / "worker.py"


class WorkerProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKER)],
            cwd=str(GENERATION_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.ready = self._read_json()

    def tearDown(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream is not None:
                stream.close()

    def _read_json(self, timeout: float = 20.0):
        assert self.proc.stdout is not None
        selector = selectors.DefaultSelector()
        selector.register(self.proc.stdout, selectors.EVENT_READ)
        try:
            if not selector.select(timeout):
                self.fail("worker produced no JSON line before timeout")
            line = self.proc.stdout.readline()
        finally:
            selector.close()
        self.assertTrue(line, "worker closed stdout before producing JSON")
        return json.loads(line)

    def _request(self, op: str, **payload) -> dict:
        assert self.proc.stdin is not None
        request_id = f"test-{op}-{id(payload)}"
        self.proc.stdin.write(json.dumps({"id": request_id, "op": op, **payload}, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        response = self._read_json()
        self.assertEqual(response.get("id"), request_id, response)
        return response

    def test_write_blueprint_writes_only_draft(self) -> None:
        import shutil
        import uuid

        problem_id = f"step5_worker_test_{uuid.uuid4().hex}"
        result_dir = GENERATION_ROOT / "results" / problem_id
        self.addCleanup(lambda: shutil.rmtree(result_dir, ignore_errors=True))
        response = self._request(
            "write_blueprint",
            problem_id=problem_id,
            content="# Draft\n\nProof text.\n",
        )
        self.assertTrue(response.get("ok"), response)
        self.assertTrue((result_dir / "blueprint.md").is_file())
        self.assertFalse((result_dir / "blueprint_verified.md").exists())

        rejected = self._request(
            "write_blueprint",
            problem_id=problem_id,
            filename="blueprint_verified.md",
            content="# Not allowed\n",
        )
        self.assertFalse(rejected.get("ok"))

    def test_publish_verified_requires_strict_pass_and_matching_draft(self) -> None:
        import hashlib
        import shutil
        import uuid

        problem_id = f"step5_worker_test_{uuid.uuid4().hex}"
        result_dir = GENERATION_ROOT / "results" / problem_id
        self.addCleanup(lambda: shutil.rmtree(result_dir, ignore_errors=True))
        content = "# Draft\n\n## statement\nx\n\n## proof\ny\n"
        self._request("write_blueprint", problem_id=problem_id, content=content)
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        passing = {
            "verdict": "correct",
            "verification_report": {"summary": "ok", "critical_errors": [], "gaps": []},
            "repair_hints": "",
        }
        published = self._request(
            "publish_verified",
            problem_id=problem_id,
            verification=passing,
            proof_sha256=digest,
            report_id="report1",
        )
        self.assertTrue(published.get("ok"), published)
        self.assertTrue((result_dir / "blueprint_verified.md").is_file())
        self.assertTrue((result_dir / "verification_reports" / "report1.json").is_file())

        rejected = self._request(
            "publish_verified",
            problem_id=problem_id,
            verification={"verdict": "correct", "verification_report": {"critical_errors": [], "gaps": [{"issue": "x"}]}},
            proof_sha256=digest,
            report_id="report2",
        )
        self.assertFalse(rejected.get("ok"))

    def test_artifact_status_reports_draft_and_verified_files(self) -> None:
        import shutil
        import uuid

        problem_id = f"step5_worker_test_{uuid.uuid4().hex}"
        result_dir = GENERATION_ROOT / "results" / problem_id
        self.addCleanup(lambda: shutil.rmtree(result_dir, ignore_errors=True))
        self._request("write_blueprint", problem_id=problem_id, content="# Draft\n")
        status = self._request("artifact_status", problem_id=problem_id)
        self.assertTrue(status.get("ok"), status)
        self.assertTrue(status["result"]["blueprint_exists"])
        self.assertFalse(status["result"]["verified_exists"])

    def test_verify_proof_rejects_empty_statement_before_network(self) -> None:
        response = self._request("verify_proof", statement="", proof="proof")
        self.assertFalse(response.get("ok"))
        self.assertIn("statement", response["error"]["message"].lower())

    def test_unsafe_paths_and_verify_tool_are_rejected(self) -> None:
        traversal = self._request("load_problem", problem_id="../AGENTS")
        self.assertFalse(traversal.get("ok"))
        verify = self._request(
            "memory_tool",
            problem_id="example",
            tool="verify_proof_service",
            arguments={
                "problem_id": "example",
                "statement": "x",
                "proof": "x",
            },
        )
        self.assertFalse(verify.get("ok"))

    def test_memory_roundtrip_survives_worker_restart(self) -> None:
        import shutil
        import uuid

        problem_id = f"step5_worker_test_{uuid.uuid4().hex}"
        marker = f"marker{uuid.uuid4().hex}"
        memory_dir = GENERATION_ROOT / "memory" / problem_id
        self.addCleanup(lambda: shutil.rmtree(memory_dir, ignore_errors=True))

        init = self._request(
            "memory_tool",
            problem_id=problem_id,
            tool="memory_init",
            arguments={"problem_id": problem_id, "meta": {"test": True}},
        )
        self.assertTrue(init.get("ok"), init)
        appended = self._request(
            "memory_tool",
            problem_id=problem_id,
            tool="memory_append",
            arguments={
                "problem_id": problem_id,
                "channel": "counterexamples",
                "record": {"marker": marker, "claim": "1/x on (0,1) is unbounded"},
            },
        )
        self.assertTrue(appended.get("ok"), appended)
        branch = self._request(
            "memory_tool",
            problem_id=problem_id,
            tool="branch_update",
            arguments={
                "problem_id": problem_id,
                "branch_id": "B",
                "state": {"status": "current", "marker": marker},
            },
        )
        self.assertTrue(branch.get("ok"), branch)

        self.tearDown()
        self.setUp()
        found = self._request(
            "memory_tool",
            problem_id=problem_id,
            tool="memory_search",
            arguments={
                "problem_id": problem_id,
                "query": marker,
                "channels": ["counterexamples", "branch_states"],
                "limit_per_channel": 10,
            },
        )
        self.assertTrue(found.get("ok"), found)
        self.assertGreaterEqual(found["result"]["count"], 2)

    def test_load_problem_reads_statement_inside_workspace(self) -> None:
        response = self._request("load_problem", problem_id="example")
        self.assertTrue(response.get("ok"), response)
        result = response["result"]
        self.assertEqual(result["problem_id"], "example")
        self.assertEqual(result["problem_path"], "data/example.md")
        self.assertIn("finite group", result["statement"].lower())
        self.assertEqual(result["references"], [])

    def test_ready_exposes_only_allowed_memory_tools(self) -> None:
        ready = self.ready
        self.assertEqual(ready.get("event"), "ready")
        self.assertTrue(ready.get("ok"))
        allowed = set(ready.get("allowed_tools", []))
        self.assertTrue({"memory_init", "memory_append", "memory_search", "branch_update"}.issubset(allowed))
        self.assertNotIn("verify_proof_service", allowed)


if __name__ == "__main__":
    unittest.main()

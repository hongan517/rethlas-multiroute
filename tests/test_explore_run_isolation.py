from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from rethlas_step5.acceptance import MemoryStore
from rethlas_step5.auto import AutoError, run_auto
from rethlas_step5.ledger import Ledger
from rethlas_step5.protocol import WorkerClient


class _RecordingWorker:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def memory_tool(self, problem_id, tool, arguments, *, run_id=None, resume=False):
        self.calls.append(
            {
                "problem_id": problem_id,
                "tool": tool,
                "arguments": arguments,
                "run_id": run_id,
            }
        )
        return {"status": "ok"}


class _RecordingLedger:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def record_mcp(self, tool, arguments, result) -> None:
        self.calls.append({"tool": tool, "arguments": arguments, "result": result})


class _FilesystemWorker:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.write_calls: list[dict] = []
        self.memory_calls: list[dict] = []
        self.preflight_calls: list[dict] = []

    def preflight_run(self, problem_id, run_id, *, resume=False, expected_blueprint_sha256=None):
        self.preflight_calls.append(
            {
                "problem_id": problem_id,
                "run_id": run_id,
                "resume": resume,
                "expected_blueprint_sha256": expected_blueprint_sha256,
            }
        )
        memory_id = f"runs/{problem_id}/{run_id}"
        memory_dir = self.root / "memory" / memory_id
        result_dir = self.root / "results" / "runs" / problem_id / run_id
        if not resume:
            if memory_dir.exists() or result_dir.exists():
                raise FileExistsError("WSL run identity already exists")
            return {"status": "ok"}
        meta_path = memory_dir / "meta.json"
        if not meta_path.is_file():
            raise AutoError("WSL run identity mismatch")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("problem_id") != memory_id or meta.get("run_id") != run_id:
            raise AutoError("WSL run identity mismatch")
        blueprint = result_dir / "blueprint.md"
        if expected_blueprint_sha256 is not None:
            if not blueprint.is_file():
                raise AutoError("WSL run identity mismatch")
            actual = hashlib.sha256(blueprint.read_bytes()).hexdigest()
            if actual != expected_blueprint_sha256:
                raise AutoError("WSL run identity mismatch")
        return {"status": "ok"}

    def load_problem(self, problem_id):
        return {
            "statement": "Original statement.",
            "references": [],
            "dependencies": [],
            "assumptions": [],
        }

    def memory_tool(self, problem_id, tool, arguments, *, run_id=None, resume=False):
        self.memory_calls.append(
            {"problem_id": problem_id, "tool": tool, "arguments": arguments, "run_id": run_id}
        )
        memory_id = f"runs/{problem_id}/{run_id}" if run_id is not None else problem_id
        memory_dir = self.root / "memory" / memory_id
        if tool == "memory_init":
            if run_id is not None and resume:
                meta_path = memory_dir / "meta.json"
                if not meta_path.is_file():
                    raise AutoError("WSL run identity mismatch")
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
                if existing.get("problem_id") != memory_id or existing.get("run_id") != run_id:
                    raise AutoError("WSL run identity mismatch")
                memory_dir.mkdir(parents=True, exist_ok=True)
            elif run_id is not None:
                memory_dir.mkdir(parents=True, exist_ok=False)
            else:
                memory_dir.mkdir(parents=True, exist_ok=True)
            meta = {"problem_id": memory_id, **arguments.get("meta", {})}
            if run_id is not None:
                meta["run_id"] = run_id
            (memory_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            for channel in (
                "immediate_conclusions",
                "toy_examples",
                "counterexamples",
                "big_decisions",
                "subgoals",
                "proof_steps",
                "failed_paths",
                "verification_reports",
                "branch_states",
                "events",
            ):
                (memory_dir / f"{channel}.jsonl").touch(exist_ok=True)
            return {"problem_id": memory_id, "memory_dir": str(memory_dir)}
        memory_dir.mkdir(parents=True, exist_ok=True)
        if tool == "memory_append":
            channel = arguments["channel"]
            with (memory_dir / f"{channel}.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(arguments["record"], ensure_ascii=False) + "\n")
            return {"status": "ok", "problem_id": memory_id, "channel": channel}
        if tool == "branch_update":
            with (memory_dir / "branch_states.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {"branch_id": arguments["branch_id"], "state": arguments["state"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            return {"status": "ok", "problem_id": memory_id}
        if tool == "memory_search":
            return {"problem_id": memory_id, "results_by_channel": {}}
        raise AssertionError(f"unexpected memory tool: {tool}")

    def write_blueprint(self, problem_id, content, *, run_id=None, resume=False):
        self.write_calls.append(
            {"problem_id": problem_id, "content": content, "run_id": run_id, "resume": resume}
        )
        result_dir = self.root / "results" / "runs" / problem_id
        if run_id is not None:
            result_dir = result_dir / run_id
            result_dir.mkdir(parents=True, exist_ok=resume)
        else:
            result_dir.mkdir(parents=True, exist_ok=True)
        target = result_dir / "blueprint.md"
        target.write_bytes(content.encode("utf-8"))
        return {
            "problem_id": problem_id,
            "path": target.relative_to(self.root).as_posix(),
            "bytes": len(content.encode("utf-8")),
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        }

    def verify_proof(self, *args, **kwargs):
        raise AssertionError("explore must not verify")

    def publish_verified(self, *args, **kwargs):
        raise AssertionError("explore must not publish")

    def close(self):
        pass


class _Step5Client:
    def __init__(self, content: str) -> None:
        self.content = content
        self.requests = 0

    def request(self, messages, max_tokens=8192):
        self.requests += 1
        return {
            "ok": True,
            "http_status": 200,
            "request_id": "req-explore",
            "elapsed_ms": 1,
            "model": "step-5",
            "finish_reason": "stop",
            "usage": {"total_tokens": 1},
            "content": self.content,
        }


class _NoRequestClient:
    def __init__(self) -> None:
        self.requests = 0

    def request(self, messages, max_tokens=8192):
        self.requests += 1
        raise AssertionError("resume must reuse the saved draft checkpoint")


class _ForbiddenCodex:
    def __init__(self, *args, **kwargs):
        pass

    def run(self, *args, **kwargs):
        raise AssertionError("explore must not call Codex")


class _ForbiddenVerificationService:
    def __init__(self, *args, **kwargs):
        self.starts = 0

    def start(self):
        self.starts += 1
        raise AssertionError("explore must not start verification")

    def stop(self):
        raise AssertionError("explore must not stop an unstarted verification service")


def _draft_content(body: str, *, kind: str = "complete", open_gaps=None) -> str:
    metadata = {"kind": kind, "uses": [], "extra": [], "open": open_gaps or []}
    return f"<<<META>>>\n{json.dumps(metadata)}\n<<<BODY>>>\n{body}\n<<<END>>>\n"


def _run_explore(
    project_root: Path,
    worker_root: Path,
    run_id: str,
    content: str,
    *,
    client=None,
    resume: bool = False,
    save_json=None,
    include_run_id: bool = True,
):
    plan = {
        "problem_id": "paper_SYNTH",
        "enable_step5": True,
        "allow_conditional": True,
        "gpt_max": 0,
        "step5_max": 10,
        "negative_control": {"label": "bad", "proof": "bad"},
    }
    if include_run_id:
        plan["run_id"] = run_id
    plan_path = project_root / f"plan_{run_id}.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    worker = _FilesystemWorker(worker_root)
    client = client or _Step5Client(content)
    with (
        patch("rethlas_step5.auto.WorkerClient", return_value=worker),
        patch("rethlas_step5.auto.Step5Client", return_value=client),
        patch("rethlas_step5.auto.CodexClient", _ForbiddenCodex),
        patch("rethlas_step5.auto.VerificationService", _ForbiddenVerificationService),
        patch("rethlas_step5.auto._save_json", save_json) if save_json is not None else nullcontext(),
    ):
        report = run_auto(project_root, plan_path, mode="explore", resume=resume)
    return report, worker, client


def _snapshot(paths: list[Path]) -> dict[str, bytes]:
    snapshot = {}
    for path in paths:
        if path.is_dir():
            for item in path.rglob("*"):
                if item.is_file():
                    snapshot[item.relative_to(path).as_posix()] = item.read_bytes()
        elif path.is_file():
            snapshot[path.name] = path.read_bytes()
    return snapshot


class ExploreRunIsolationUnitTests(unittest.TestCase):
    def test_memory_store_scopes_every_tool_call_to_the_run(self) -> None:
        worker = _RecordingWorker()
        ledger = _RecordingLedger()

        memory = MemoryStore(worker, ledger, "paper_SYNTH", run_id="R1")
        memory.init({"run_id": "R1"})
        memory.append("proof_steps", {"run_id": "R1"})
        memory.branch("B", {"run_id": "R1"})
        memory.search("proof")

        self.assertEqual([call["run_id"] for call in worker.calls], ["R1"] * 4)
        self.assertEqual({call["problem_id"] for call in worker.calls}, {"paper_SYNTH"})
        self.assertEqual({call["arguments"]["problem_id"] for call in worker.calls}, {"paper_SYNTH"})
        self.assertEqual(len(ledger.calls), 4)

    def test_worker_client_sends_run_id_with_blueprint_write(self) -> None:
        client = WorkerClient.__new__(WorkerClient)
        calls = []

        def fake_request(op, **payload):
            calls.append({"op": op, **payload})
            return {"sha256": "0" * 64}

        client.request = fake_request
        client.write_blueprint("paper_SYNTH", "## statement\nx\n\n## proof\np\n", run_id="R1")

        self.assertEqual(
            calls,
            [
                {
                    "op": "write_blueprint",
                    "problem_id": "paper_SYNTH",
                    "content": "## statement\nx\n\n## proof\np\n",
                    "run_id": "R1",
                }
            ],
        )

    def test_ledger_persists_run_identity_separately_from_problem_identity(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            ledger = Ledger(
                path,
                problem_id="paper_SYNTH",
                run_id="R1",
                mode="auto",
                step5_max=1,
                gpt_max=0,
            )
            self.assertEqual(ledger.state["problem_id"], "paper_SYNTH")
            self.assertEqual(ledger.state["run_id"], "R1")
            self.assertEqual(Ledger.load(path).state["run_id"], "R1")

    def test_atomic_json_write_preserves_previous_valid_file_on_replace_failure(self) -> None:
        import tempfile
        from unittest.mock import patch

        from rethlas_step5.ledger import atomic_write_json

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "critical.json"
            original = b'{"version": 1}\n'
            path.write_bytes(original)
            with patch("pathlib.Path.replace", side_effect=OSError("simulated interruption")):
                with self.assertRaises(OSError):
                    atomic_write_json(path, {"version": 2})
            self.assertEqual(path.read_bytes(), original)

    def test_auto_json_save_preserves_previous_valid_file_on_replace_failure(self) -> None:
        import tempfile
        from unittest.mock import patch

        from rethlas_step5.auto import _save_json

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            original = b'{"status": "previous"}\n'
            path.write_bytes(original)
            with patch("pathlib.Path.replace", side_effect=OSError("simulated interruption")):
                with self.assertRaises(OSError):
                    _save_json(path, {"status": "current"})
            self.assertEqual(path.read_bytes(), original)

    def test_draft_artifacts_preserve_previous_valid_json_on_replace_failure(self) -> None:
        import tempfile
        from unittest.mock import patch

        from rethlas_step5.draft_protocol import save_draft_artifacts

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            meta_path = run_dir / "draft_meta.json"
            draft_path = run_dir / "draft.json"
            original_meta = b'{"kind": "previous"}\n'
            original_draft = b'{"proof": "previous"}\n'
            meta_path.write_bytes(original_meta)
            draft_path.write_bytes(original_draft)
            draft = {
                "protocol": "chunked_v1",
                "kind": "complete",
                "metadata": {"kind": "complete"},
                "proof": "current proof",
                "blueprint_sha256": "0" * 64,
                "review_ready": True,
            }
            with patch("pathlib.Path.replace", side_effect=OSError("simulated interruption")):
                with self.assertRaises(OSError):
                    save_draft_artifacts(run_dir, "raw", draft)
            self.assertEqual(meta_path.read_bytes(), original_meta)
            self.assertEqual(draft_path.read_bytes(), original_draft)

    def test_step5_transport_json_uses_shared_atomic_writer(self) -> None:
        from unittest.mock import patch

        from rethlas_step5.runner import _write_json

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step5.json"
            with patch("rethlas_step5.runner.atomic_write_json") as atomic:
                _write_json(path, {"request": {}})
            atomic.assert_called_once_with(path, {"request": {}})


class ExploreRunIsolationIntegrationTests(unittest.TestCase):
    def test_explore_resume_requires_an_explicit_run_id_before_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            worker_root = Path(tmp) / "wsl"
            root.mkdir()
            worker_root.mkdir()

            with self.assertRaisesRegex(AutoError, "explicit run_id"):
                _run_explore(
                    root,
                    worker_root,
                    "R1",
                    _draft_content("Proof."),
                    resume=True,
                    include_run_id=False,
                )

            self.assertFalse((root / "runs").exists())
            self.assertEqual(list(worker_root.iterdir()), [])

    def test_new_run_cannot_reuse_an_existing_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            worker_root = Path(tmp) / "wsl"
            root.mkdir()
            worker_root.mkdir()
            first, _, _ = _run_explore(root, worker_root, "R1", _draft_content("First proof."))
            self.assertEqual(first["status"], "explore_draft_ready", first.get("error"))
            protected = [
                root / "runs" / "paper_SYNTH" / "auto_R1",
                worker_root / "results" / "runs" / "paper_SYNTH" / "R1",
                worker_root / "memory" / "runs" / "paper_SYNTH" / "R1",
            ]
            before = _snapshot(protected)

            with self.assertRaises(FileExistsError):
                _run_explore(root, worker_root, "R1", _draft_content("Replacement proof."))

            self.assertEqual(_snapshot(protected), before)

    def test_consecutive_runs_preserve_first_run_and_historical_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            worker_root = Path(tmp) / "wsl"
            root.mkdir()
            worker_root.mkdir()
            historical_blueprint = worker_root / "results" / "paper_SYNTH" / "blueprint.md"
            historical_blueprint.parent.mkdir(parents=True)
            historical_blueprint.write_text("historical blueprint", encoding="utf-8")
            historical_memory = worker_root / "memory" / "paper_SYNTH"
            historical_memory.mkdir(parents=True)
            (historical_memory / "meta.json").write_text('{"historical": true}\n', encoding="utf-8")
            (historical_memory / "proof_steps.jsonl").write_text('{"historical": true}\n', encoding="utf-8")
            historical_before = _snapshot([historical_blueprint, historical_memory])

            first, first_worker, first_client = _run_explore(
                root, worker_root, "R1", _draft_content("First run proof.")
            )
            self.assertEqual(first["status"], "explore_draft_ready", first.get("error"))
            self.assertEqual(_snapshot([historical_blueprint, historical_memory]), historical_before)
            self.assertEqual(first_worker.write_calls[0]["run_id"], "R1")
            self.assertEqual({call["run_id"] for call in first_worker.memory_calls}, {"R1"})
            self.assertEqual(first_client.requests, 1)
            self.assertEqual(first["budgets"]["gpt_used"], 0)

            first_paths = [
                root / "runs" / "paper_SYNTH" / "auto_R1",
                worker_root / "results" / "runs" / "paper_SYNTH" / "R1",
                worker_root / "memory" / "runs" / "paper_SYNTH" / "R1",
            ]
            first_before = _snapshot(first_paths)

            second, second_worker, second_client = _run_explore(
                root, worker_root, "R2", _draft_content("Second run proof.")
            )
            self.assertEqual(second["status"], "explore_draft_ready", second.get("error"))
            self.assertEqual(_snapshot(first_paths), first_before)
            self.assertEqual(_snapshot([historical_blueprint, historical_memory]), historical_before)
            self.assertEqual(second_worker.write_calls[0]["run_id"], "R2")
            self.assertEqual({call["run_id"] for call in second_worker.memory_calls}, {"R2"})
            self.assertEqual(second_client.requests, 1)
            self.assertEqual(second["budgets"]["gpt_used"], 0)

            first_blueprint = worker_root / "results" / "runs" / "paper_SYNTH" / "R1" / "blueprint.md"
            second_blueprint = worker_root / "results" / "runs" / "paper_SYNTH" / "R2" / "blueprint.md"
            self.assertIn("First run proof.", first_blueprint.read_text(encoding="utf-8"))
            self.assertIn("Second run proof.", second_blueprint.read_text(encoding="utf-8"))
            self.assertNotEqual(first_blueprint.read_bytes(), second_blueprint.read_bytes())

    def test_two_runs_coexist_without_memory_or_branch_cross_contamination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            worker_root = Path(tmp) / "wsl"
            root.mkdir()
            worker_root.mkdir()

            first, _, _ = _run_explore(root, worker_root, "R1", _draft_content("Proof owned by R1."))
            second, _, _ = _run_explore(root, worker_root, "R2", _draft_content("Proof owned by R2."))
            self.assertEqual(first["status"], "explore_draft_ready", first.get("error"))
            self.assertEqual(second["status"], "explore_draft_ready", second.get("error"))

            first_memory = worker_root / "memory" / "runs" / "paper_SYNTH" / "R1"
            second_memory = worker_root / "memory" / "runs" / "paper_SYNTH" / "R2"
            first_proof = (first_memory / "proof_steps.jsonl").read_text(encoding="utf-8")
            second_proof = (second_memory / "proof_steps.jsonl").read_text(encoding="utf-8")
            first_branch = (first_memory / "branch_states.jsonl").read_text(encoding="utf-8")
            second_branch = (second_memory / "branch_states.jsonl").read_text(encoding="utf-8")

            self.assertIn("Proof owned by R1.", first_proof)
            self.assertNotIn("Proof owned by R2.", first_proof)
            self.assertIn('"run_id": "R1"', first_proof)
            self.assertIn("Proof owned by R2.", second_proof)
            self.assertNotIn("Proof owned by R1.", second_proof)
            self.assertIn('"run_id": "R2"', second_proof)
            self.assertIn('"run_id": "R1"', first_branch)
            self.assertNotIn('"run_id": "R2"', first_branch)
            self.assertIn('"run_id": "R2"', second_branch)
            self.assertNotIn('"run_id": "R1"', second_branch)

    def test_failed_draft_validation_leaves_all_historical_results_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            worker_root = Path(tmp) / "wsl"
            root.mkdir()
            worker_root.mkdir()
            historical_blueprint = worker_root / "results" / "paper_SYNTH" / "blueprint.md"
            historical_blueprint.parent.mkdir(parents=True)
            historical_blueprint.write_text("historical blueprint", encoding="utf-8")
            historical_memory = worker_root / "memory" / "paper_SYNTH"
            historical_memory.mkdir(parents=True)
            (historical_memory / "meta.json").write_text('{"historical": true}\n', encoding="utf-8")
            (historical_memory / "proof_steps.jsonl").write_text('{"historical": true}\n', encoding="utf-8")
            historical_before = _snapshot([historical_blueprint, historical_memory])

            report, worker, client = _run_explore(
                root,
                worker_root,
                "R_BAD",
                _draft_content("Incomplete proof.", kind="partial", open_gaps=["G1"]),
            )

            self.assertEqual(report["status"], "blocked")
            self.assertIn("unresolved gaps", report["error"])
            self.assertEqual(client.requests, 1)
            self.assertEqual(worker.write_calls, [])
            self.assertEqual(_snapshot([historical_blueprint, historical_memory]), historical_before)
            run_dir = root / "runs" / "paper_SYNTH" / "auto_R_BAD"
            self.assertTrue((run_dir / "draft.json").is_file())
            self.assertTrue((run_dir / "draft_raw.txt").is_file())
            self.assertTrue((worker_root / "memory" / "runs" / "paper_SYNTH" / "R_BAD" / "meta.json").is_file())
            self.assertFalse((worker_root / "results" / "runs" / "paper_SYNTH" / "R_BAD").exists())

    def test_interrupted_run_resumes_only_the_specified_run(self) -> None:
        from rethlas_step5.auto import AutoError, _save_json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            worker_root = Path(tmp) / "wsl"
            root.mkdir()
            worker_root.mkdir()

            second, _, _ = _run_explore(root, worker_root, "R2", _draft_content("R2 must remain unchanged."))
            self.assertEqual(second["status"], "explore_draft_ready", second.get("error"))
            second_paths = [
                root / "runs" / "paper_SYNTH" / "auto_R2",
                worker_root / "results" / "runs" / "paper_SYNTH" / "R2",
                worker_root / "memory" / "runs" / "paper_SYNTH" / "R2",
            ]
            second_before = _snapshot(second_paths)

            interrupted = False

            def interrupt_review_packet(path, payload):
                nonlocal interrupted
                if path.name == "review_packet.json" and not interrupted:
                    interrupted = True
                    raise OSError("simulated interruption before review pack")
                return _save_json(path, payload)

            first, _, first_client = _run_explore(
                root,
                worker_root,
                "R1",
                _draft_content("R1 saved before interruption."),
                save_json=interrupt_review_packet,
            )
            self.assertEqual(first["status"], "blocked")
            self.assertIn("simulated interruption", first["error"])
            self.assertEqual(first_client.requests, 1)
            first_state = json.loads(
                (root / "runs" / "paper_SYNTH" / "auto_R1" / "state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(first_state["run_id"], "R1")
            self.assertIn("draft", first_state["checkpoints"])

            first_paths = [
                root / "runs" / "paper_SYNTH" / "auto_R1",
                worker_root / "results" / "runs" / "paper_SYNTH" / "R1",
                worker_root / "memory" / "runs" / "paper_SYNTH" / "R1",
            ]
            first_before_resume = _snapshot(first_paths)
            resume_client = _NoRequestClient()
            resumed, _, _ = _run_explore(
                root,
                worker_root,
                "R1",
                "unused on resume",
                client=resume_client,
                resume=True,
            )
            self.assertEqual(resumed["status"], "explore_draft_ready", resumed.get("error"))
            self.assertEqual(resume_client.requests, 0)
            self.assertEqual(_snapshot(second_paths), second_before)
            self.assertNotEqual(_snapshot(first_paths), first_before_resume)

            first_before_bad_resume = _snapshot(first_paths)
            with self.assertRaises(AutoError):
                _run_explore(root, worker_root, "R_MISSING", "unused", resume=True)
            self.assertEqual(_snapshot(first_paths), first_before_bad_resume)
            self.assertEqual(_snapshot(second_paths), second_before)


if __name__ == "__main__":
    unittest.main()

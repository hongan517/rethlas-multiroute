from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch


class _ToolResult:
    isError = False

    def __init__(self, structured):
        self.structuredContent = structured


class _LocalSession:
    def __init__(self, server):
        self.server = server

    async def call_tool(self, tool, arguments):
        if tool == "memory_init":
            result = self.server.memory_init(**arguments)
        elif tool == "memory_append":
            result = self.server.memory_append(**arguments)
        elif tool == "branch_update":
            result = self.server.branch_update(**arguments)
        elif tool == "memory_search":
            result = self.server.memory_search(**arguments)
        else:
            raise AssertionError(f"unexpected tool: {tool}")
        return _ToolResult(result)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _call_worker(worker, session, payload):
    return asyncio.run(worker.handle_request(session, payload))


def run_probe(source_root: Path) -> dict:
    checks = 0

    def check(condition, message):
        nonlocal checks
        if not condition:
            raise AssertionError(message)
        checks += 1

    with tempfile.TemporaryDirectory(prefix="rethlas-explore-wsl-") as tmp:
        root = Path(tmp)
        (root / "step5").mkdir()
        (root / "mcp").mkdir()
        shutil.copy2(source_root / "step5" / "worker.py", root / "step5" / "worker.py")
        shutil.copy2(source_root / "mcp" / "server.py", root / "mcp" / "server.py")
        shutil.copy2(source_root / "safe_fs.py", root / "safe_fs.py")

        worker = _load_module("worker_under_test", root / "step5" / "worker.py")
        server = _load_module("server_under_test", root / "mcp" / "server.py")
        worker.ROOT = root
        server.REPO_ROOT = root
        server.MEMORY_ROOT = root / "memory"
        session = _LocalSession(server)

        def forbidden_network(*args, **kwargs):
            raise AssertionError("network access is forbidden in this probe")

        server.requests.post = forbidden_network
        worker.verify_proof = forbidden_network

        historical_blueprint = root / "results" / "paper_SYNTH" / "blueprint.md"
        historical_blueprint.parent.mkdir(parents=True)
        historical_blueprint.write_text("historical blueprint\n", encoding="utf-8")
        historical_memory = root / "memory" / "paper_SYNTH"
        historical_memory.mkdir(parents=True)
        (historical_memory / "meta.json").write_text('{"historical": true}\n', encoding="utf-8")
        (historical_memory / "proof_steps.jsonl").write_text('{"historical": true}\n', encoding="utf-8")
        historical_before = {
            "blueprint": historical_blueprint.read_bytes(),
            "meta": (historical_memory / "meta.json").read_bytes(),
            "proof_steps": (historical_memory / "proof_steps.jsonl").read_bytes(),
        }

        for run_id in ("R1", "R2"):
            preflight = _call_worker(
                worker,
                session,
                {
                    "op": "preflight_run",
                    "problem_id": "paper_SYNTH",
                    "run_id": run_id,
                    "resume": False,
                },
            )
            check(preflight["status"] == "ok", f"{run_id} preflight failed")

        first = _call_worker(
            worker,
            session,
            {
                "op": "write_blueprint",
                "problem_id": "paper_SYNTH",
                "run_id": "R1",
                "content": "## statement\nOriginal statement.\n\n## proof\nR1 proof.\n",
            },
        )
        second = _call_worker(
            worker,
            session,
            {
                "op": "write_blueprint",
                "problem_id": "paper_SYNTH",
                "run_id": "R2",
                "content": "## statement\nOriginal statement.\n\n## proof\nR2 proof.\n",
            },
        )
        check(first["path"] == "results/runs/paper_SYNTH/R1/blueprint.md", "R1 blueprint path is not run-scoped")
        check(second["path"] == "results/runs/paper_SYNTH/R2/blueprint.md", "R2 blueprint path is not run-scoped")
        check(first["sha256"] != second["sha256"], "run blueprints unexpectedly match")

        for run_id in ("R1", "R2"):
            initialized = _call_worker(
                worker,
                session,
                {
                    "op": "memory_tool",
                    "problem_id": "paper_SYNTH",
                    "run_id": run_id,
                    "tool": "memory_init",
                    "arguments": {"problem_id": "paper_SYNTH", "meta": {"run_id": run_id}},
                },
            )
            check(
                initialized["problem_id"] == f"runs/paper_SYNTH/{run_id}",
                f"{run_id} memory init is not run-scoped",
            )
            _call_worker(
                worker,
                session,
                {
                    "op": "memory_tool",
                    "problem_id": "paper_SYNTH",
                    "run_id": run_id,
                    "tool": "memory_append",
                    "arguments": {
                        "problem_id": "paper_SYNTH",
                        "channel": "proof_steps",
                        "record": {"run_id": run_id, "proof": f"{run_id} proof"},
                    },
                },
            )
            _call_worker(
                worker,
                session,
                {
                    "op": "memory_tool",
                    "problem_id": "paper_SYNTH",
                    "run_id": run_id,
                    "tool": "branch_update",
                    "arguments": {
                        "problem_id": "paper_SYNTH",
                        "branch_id": "B",
                        "state": {"run_id": run_id},
                    },
                },
            )

        check(historical_blueprint.read_bytes() == historical_before["blueprint"], "historical blueprint was modified")
        check((historical_memory / "meta.json").read_bytes() == historical_before["meta"], "historical meta was modified")
        check(
            (historical_memory / "proof_steps.jsonl").read_bytes() == historical_before["proof_steps"],
            "historical proof steps were modified",
        )

        first_memory = root / "memory" / "runs" / "paper_SYNTH" / "R1"
        second_memory = root / "memory" / "runs" / "paper_SYNTH" / "R2"
        first_proof = (first_memory / "proof_steps.jsonl").read_text(encoding="utf-8")
        second_proof = (second_memory / "proof_steps.jsonl").read_text(encoding="utf-8")
        first_branch = (first_memory / "branch_states.jsonl").read_text(encoding="utf-8")
        second_branch = (second_memory / "branch_states.jsonl").read_text(encoding="utf-8")
        check("R1 proof" in first_proof and "R2 proof" not in first_proof, "R1 memory contains R2 data")
        check("R2 proof" in second_proof and "R1 proof" not in second_proof, "R2 memory contains R1 data")
        check('"run_id": "R1"' in first_branch and 'run_id": "R2"' not in first_branch, "R1 branch contains R2 data")
        check('"run_id": "R2"' in second_branch and 'run_id": "R1"' not in second_branch, "R2 branch contains R1 data")

        for payload in (
            {"op": "write_blueprint", "problem_id": "paper_SYNTH", "run_id": "../escape", "content": "bad"},
            {
                "op": "memory_tool",
                "problem_id": "paper_SYNTH",
                "run_id": "../escape",
                "tool": "memory_init",
                "arguments": {"problem_id": "paper_SYNTH", "meta": {}},
            },
        ):
            try:
                _call_worker(worker, session, payload)
            except ValueError:
                checks += 1
            else:
                raise AssertionError("unsafe run_id was accepted")

        meta_path = first_memory / "meta.json"
        original_meta = meta_path.read_bytes()
        with patch("pathlib.Path.replace", side_effect=OSError("simulated meta interruption")):
            try:
                server.memory_init("runs/paper_SYNTH/R1", {"run_id": "changed"}, resume=True)
            except OSError:
                checks += 1
            else:
                raise AssertionError("meta interruption did not surface")
        check(meta_path.read_bytes() == original_meta, "atomic meta write damaged the previous valid file")

        blueprint_path = root / "results" / "runs" / "paper_SYNTH" / "R1" / "blueprint.md"
        original_blueprint = blueprint_path.read_bytes()
        with patch("pathlib.Path.replace", side_effect=OSError("simulated blueprint interruption")):
            try:
                worker.write_blueprint(
                    "paper_SYNTH",
                    original_blueprint.decode("utf-8"),
                    run_id="R1",
                    resume=True,
                )
            except OSError:
                checks += 1
            else:
                raise AssertionError("blueprint interruption did not surface")
        check(blueprint_path.read_bytes() == original_blueprint, "atomic blueprint write damaged the previous valid file")

        return {
            "passed": True,
            "checks": checks,
            "run_ids": ["R1", "R2"],
            "historical_preserved": True,
            "memory_isolated": True,
            "atomic_json_preserved": True,
            "network_calls": 0,
            "worker_sha256": hashlib.sha256((root / "step5" / "worker.py").read_bytes()).hexdigest(),
            "mcp_server_sha256": hashlib.sha256((root / "mcp" / "server.py").read_bytes()).hexdigest(),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    args = parser.parse_args()
    result = run_probe(Path(args.source_root))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

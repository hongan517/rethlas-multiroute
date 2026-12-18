from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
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

    def expect_error(label, fn, expected=(ValueError, OSError)):
        nonlocal checks
        try:
            fn()
        except expected as exc:
            checks += 1
            return exc
        raise AssertionError(f"{label}: expected {expected}, but operation was accepted")

    with tempfile.TemporaryDirectory(prefix="rethlas-explore-security-") as tmp, tempfile.TemporaryDirectory(
        prefix="rethlas-explore-victims-"
    ) as victim_tmp:
        root = Path(tmp)
        victims = Path(victim_tmp)
        (root / "step5").mkdir()
        (root / "mcp").mkdir()
        for relative in ("safe_fs.py", "step5/worker.py", "mcp/server.py"):
            shutil.copy2(source_root / relative, root / relative)

        worker = _load_module("worker_security", root / "step5" / "worker.py")
        server = _load_module("server_security", root / "mcp" / "server.py")
        worker.ROOT = root
        server.REPO_ROOT = root
        server.MEMORY_ROOT = root / "memory"
        session = _LocalSession(server)

        def forbidden_network(*args, **kwargs):
            raise AssertionError("network access is forbidden in this probe")

        server.requests.post = forbidden_network
        worker.verify_proof = forbidden_network
        worker.publish_verified = forbidden_network

        historical_blueprint = root / "results" / "paper_HIST" / "blueprint.md"
        historical_blueprint.parent.mkdir(parents=True)
        historical_blueprint.write_bytes(b"HISTORICAL BLUEPRINT\n")
        historical_memory = root / "memory" / "paper_HIST"
        historical_memory.mkdir(parents=True)
        (historical_memory / "meta.json").write_bytes(b'{"historical": true}\n')
        (historical_memory / "proof_steps.jsonl").write_bytes(b'{"historical": true}\n')
        historical_before = {
            "blueprint": historical_blueprint.read_bytes(),
            "meta": (historical_memory / "meta.json").read_bytes(),
            "proof_steps": (historical_memory / "proof_steps.jsonl").read_bytes(),
        }

        def preflight(problem_id, run_id, *, resume=False, expected_blueprint_sha256=None):
            payload = {
                "op": "preflight_run",
                "problem_id": problem_id,
                "run_id": run_id,
                "resume": resume,
            }
            if expected_blueprint_sha256 is not None:
                payload["expected_blueprint_sha256"] = expected_blueprint_sha256
            return _call_worker(worker, session, payload)

        def blueprint(problem_id, run_id, content, *, resume=False):
            return _call_worker(
                worker,
                session,
                {
                    "op": "write_blueprint",
                    "problem_id": problem_id,
                    "run_id": run_id,
                    "content": content,
                    "resume": resume,
                },
            )

        def memory(problem_id, run_id, tool, arguments=None, *, resume=False):
            payload = {
                "op": "memory_tool",
                "problem_id": problem_id,
                "run_id": run_id,
                "tool": tool,
                "arguments": {"problem_id": problem_id, **(arguments or {})},
            }
            if tool == "memory_init":
                payload["resume"] = resume
            return _call_worker(worker, session, payload)

        def new_run(problem_id, run_id, content):
            preflight(problem_id, run_id)
            memory(problem_id, run_id, "memory_init", {"meta": {"run_id": run_id}})
            return blueprint(problem_id, run_id, content)

        # Valid control: a fresh run can initialize both WSL scopes.
        control = new_run("paper_CONTROL", "R1", "## statement\nS\n\n## proof\ncontrol\n")
        check(control["path"] == "results/runs/paper_CONTROL/R1/blueprint.md", "valid control path is not run-scoped")

        # P2 run-id reuse: both preflight and direct writers must reject a second new run.
        expect_error("new preflight reuse", lambda: preflight("paper_CONTROL", "R1"), FileExistsError)
        expect_error("new blueprint reuse", lambda: blueprint("paper_CONTROL", "R1", "OVERWRITE\n"), FileExistsError)
        expect_error(
            "new memory reuse",
            lambda: memory("paper_CONTROL", "R1", "memory_init", {"meta": {"generation": "new"}}),
            FileExistsError,
        )
        check(
            (root / "results/runs/paper_CONTROL/R1/blueprint.md").read_text(encoding="utf-8").endswith("control\n"),
            "same-run blueprint was overwritten",
        )
        control_meta = json.loads((root / "memory/runs/paper_CONTROL/R1/meta.json").read_text(encoding="utf-8"))
        check("generation" not in control_meta, "same-run memory meta was merged")

        # Resume requires matching WSL identity and blueprint hash.
        expect_error(
            "resume blueprint hash mismatch",
            lambda: preflight("paper_CONTROL", "R1", resume=True, expected_blueprint_sha256="0" * 64),
            ValueError,
        )
        meta_path = root / "memory/runs/paper_CONTROL/R1/meta.json"
        original_meta = meta_path.read_bytes()
        tampered = json.loads(original_meta)
        tampered["run_id"] = "OTHER"
        meta_path.write_text(json.dumps(tampered), encoding="utf-8")
        expect_error("resume identity mismatch", lambda: preflight("paper_CONTROL", "R1", resume=True), ValueError)
        expect_error(
            "resume blueprint identity mismatch",
            lambda: blueprint("paper_CONTROL", "R1", "## statement\nS\n\n## proof\ncontrol\n", resume=True),
            ValueError,
        )
        expect_error(
            "resume memory identity mismatch",
            lambda: memory("paper_CONTROL", "R1", "memory_init", {"meta": {}}, resume=True),
            ValueError,
        )
        meta_path.write_bytes(original_meta)

        # Run-directory symlinks may not redirect into historical or outside trees.
        bp_link = root / "results/runs/paper_BP_LINK/R1"
        bp_link.parent.mkdir(parents=True)
        bp_link.symlink_to(historical_blueprint.parent, target_is_directory=True)
        expect_error("blueprint run symlink preflight", lambda: preflight("paper_BP_LINK", "R1"), ValueError)
        expect_error("blueprint run symlink write", lambda: blueprint("paper_BP_LINK", "R1", "ESCAPED\n"), ValueError)

        mem_link = root / "memory/runs/paper_MEM_LINK/R1"
        mem_link.parent.mkdir(parents=True)
        mem_link.symlink_to(historical_memory, target_is_directory=True)
        expect_error("memory run symlink preflight", lambda: preflight("paper_MEM_LINK", "R1"), ValueError)
        expect_error(
            "memory run symlink init",
            lambda: memory("paper_MEM_LINK", "R1", "memory_init", {"meta": {"run_id": "R1"}}),
            ValueError,
        )

        outside = victims / "outside"
        outside.mkdir()
        parent_link = root / "results/runs/paper_PARENT_LINK"
        parent_link.parent.mkdir(parents=True, exist_ok=True)
        parent_link.symlink_to(outside, target_is_directory=True)
        expect_error("parent symlink preflight", lambda: preflight("paper_PARENT_LINK", "R1"), ValueError)
        expect_error("parent symlink write", lambda: blueprint("paper_PARENT_LINK", "R1", "ESCAPED\n"), ValueError)
        check(not (outside / "R1").exists(), "parent symlink created an outside run directory")

        # Exclusive random temp files ignore pre-created fixed-name symlinks/hardlinks.
        tmp_run = "paper_BP_TMP"
        tmp_content = "## statement\nS\n\n## proof\ntmp-safe\n"
        new_run(tmp_run, "R1", tmp_content)
        bp_dir = root / "results/runs/paper_BP_TMP/R1"
        bp_victim = victims / "blueprint-victim.txt"
        bp_victim.write_bytes(b"VICTIM BLUEPRINT\n")
        (bp_dir / ".blueprint.md.tmp").symlink_to(bp_victim)
        blueprint(tmp_run, "R1", tmp_content, resume=True)
        check(bp_victim.read_bytes() == b"VICTIM BLUEPRINT\n", "blueprint temp symlink victim was modified")
        check(not (bp_dir / "blueprint.md").is_symlink(), "blueprint target became a symlink")
        (bp_dir / ".blueprint.md.tmp").unlink()
        os.link(bp_victim, bp_dir / ".blueprint.md.tmp")
        blueprint(tmp_run, "R1", tmp_content, resume=True)
        check(bp_victim.read_bytes() == b"VICTIM BLUEPRINT\n", "blueprint temp hardlink victim was modified")

        meta_run = "paper_META_TMP"
        new_run(meta_run, "R1", "## statement\nS\n\n## proof\nmeta-safe\n")
        meta_dir = root / "memory/runs/paper_META_TMP/R1"
        meta_victim = victims / "meta-victim.json"
        meta_victim.write_bytes(b"VICTIM META\n")
        (meta_dir / "meta.json.tmp").symlink_to(meta_victim)
        memory(meta_run, "R1", "memory_init", {"meta": {"generation": "same"}}, resume=True)
        check(meta_victim.read_bytes() == b"VICTIM META\n", "meta temp symlink victim was modified")
        check(not (meta_dir / "meta.json").is_symlink(), "meta target became a symlink")
        (meta_dir / "meta.json.tmp").unlink()
        os.link(meta_victim, meta_dir / "meta.json.tmp")
        memory(meta_run, "R1", "memory_init", {"meta": {"generation": "same"}}, resume=True)
        check(meta_victim.read_bytes() == b"VICTIM META\n", "meta temp hardlink victim was modified")

        # JSONL append channels reject symlinks and hardlinks before writing.
        channel_run = "paper_CHAN_LINK"
        new_run(channel_run, "R1", "## statement\nS\n\n## proof\nchannel-safe\n")
        channel_dir = root / "memory/runs/paper_CHAN_LINK/R1"
        proof_path = channel_dir / "proof_steps.jsonl"
        proof_path.unlink()
        proof_path.symlink_to(historical_memory / "proof_steps.jsonl")
        expect_error(
            "proof_steps symlink append",
            lambda: memory(channel_run, "R1", "memory_append", {"channel": "proof_steps", "record": {"escaped": True}}),
            ValueError,
        )
        proof_path.unlink()
        proof_victim = victims / "proof-victim.jsonl"
        proof_victim.write_bytes(b"ORIGINAL PROOF\n")
        os.link(proof_victim, proof_path)
        expect_error(
            "proof_steps hardlink append",
            lambda: memory(channel_run, "R1", "memory_append", {"channel": "proof_steps", "record": {"escaped": True}}),
            ValueError,
        )
        check(proof_victim.read_bytes() == b"ORIGINAL PROOF\n", "proof_steps hardlink victim was modified")

        branch_run = "paper_BRANCH_LINK"
        new_run(branch_run, "R1", "## statement\nS\n\n## proof\nbranch-safe\n")
        branch_dir = root / "memory/runs/paper_BRANCH_LINK/R1"
        branch_path = branch_dir / "branch_states.jsonl"
        branch_path.unlink()
        branch_victim = victims / "branch-victim.jsonl"
        branch_victim.write_bytes(b"ORIGINAL BRANCH\n")
        branch_path.symlink_to(branch_victim)
        expect_error(
            "branch_states symlink append",
            lambda: memory(branch_run, "R1", "branch_update", {"branch_id": "B", "state": {"escaped": True}}),
            ValueError,
        )
        check(branch_victim.read_bytes() == b"ORIGINAL BRANCH\n", "branch_states symlink victim was modified")

        check(historical_blueprint.read_bytes() == historical_before["blueprint"], "historical blueprint changed")
        check((historical_memory / "meta.json").read_bytes() == historical_before["meta"], "historical meta changed")
        check(
            (historical_memory / "proof_steps.jsonl").read_bytes() == historical_before["proof_steps"],
            "historical proof_steps changed",
        )

        return {
            "passed": True,
            "checks": checks,
            "network_calls": 0,
            "historical_preserved": True,
            "run_id_reuse_blocked": True,
            "resume_identity_enforced": True,
            "run_symlinks_blocked": True,
            "exclusive_temp_files": True,
            "jsonl_links_blocked": True,
            "safe_fs_sha256": hashlib.sha256((root / "safe_fs.py").read_bytes()).hexdigest(),
            "worker_sha256": hashlib.sha256((root / "step5" / "worker.py").read_bytes()).hexdigest(),
            "mcp_server_sha256": hashlib.sha256((root / "mcp" / "server.py").read_bytes()).hexdigest(),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    args = parser.parse_args()
    print(json.dumps(run_probe(Path(args.source_root)), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

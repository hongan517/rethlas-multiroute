from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Dict

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safe_fs import (  # noqa: E402
    PathConfinementError,
    atomic_write_text,
    confine_path,
    ensure_directory,
    file_sha256,
    read_bytes_no_follow,
    read_json_no_follow,
)

ALLOWED_TOOLS = {
    "memory_init",
    "memory_append",
    "memory_search",
    "branch_update",
}


def emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def safe_problem_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("problem_id must be a non-empty string")
    normalized = raw.strip().replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise ValueError("problem_id must be relative")
    parts = []
    for part in normalized.split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            raise ValueError("problem_id must not contain '..'")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", part):
            raise ValueError(f"unsafe problem_id component: {part!r}")
        parts.append(part)
    if not parts:
        raise ValueError("problem_id is empty after normalization")
    return "/".join(parts)


def safe_run_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("run_id must be a non-empty string")
    normalized = raw.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", normalized) or normalized in {".", ".."}:
        raise ValueError("run_id must be a single safe path component")
    return normalized


def _run_paths(problem_id: str, run_id: str) -> tuple[Path, Path]:
    root = ROOT
    safe_id = safe_run_id(run_id)
    result_dir = confine_path(
        root / "results" / "runs" / problem_id / safe_id,
        root,
        field="WSL result run directory",
    )
    memory_dir = confine_path(
        root / "memory" / "runs" / problem_id / safe_id,
        root,
        field="WSL memory run directory",
    )
    return result_dir, memory_dir


def _validate_resume_identity(
    problem_id: str,
    run_id: str,
    *,
    expected_blueprint_sha256: str | None = None,
) -> tuple[Path, Path]:
    result_dir, memory_dir = _run_paths(problem_id, run_id)
    if not memory_dir.is_dir():
        raise ValueError("WSL run identity mismatch: memory run directory is missing")
    meta_path = memory_dir / "meta.json"
    try:
        meta = read_json_no_follow(meta_path, root=ROOT)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("WSL run identity mismatch: memory meta is unavailable") from exc
    expected_problem_id = f"runs/{problem_id}/{safe_run_id(run_id)}"
    if not isinstance(meta, dict) or meta.get("problem_id") != expected_problem_id or meta.get("run_id") != safe_run_id(run_id):
        raise ValueError("WSL run identity mismatch: memory meta identity does not match")
    if expected_blueprint_sha256 is not None:
        if not isinstance(expected_blueprint_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_blueprint_sha256):
            raise ValueError("expected_blueprint_sha256 must be a lowercase SHA-256 hex digest")
        blueprint = result_dir / "blueprint.md"
        try:
            actual = file_sha256(blueprint, root=ROOT)
        except OSError as exc:
            raise ValueError("WSL run identity mismatch: blueprint is unavailable") from exc
        if actual != expected_blueprint_sha256:
            raise ValueError("WSL run identity mismatch: blueprint hash does not match")
    return result_dir, memory_dir


def preflight_run(
    problem_id: str,
    run_id: str,
    *,
    resume: bool = False,
    expected_blueprint_sha256: str | None = None,
) -> Dict[str, Any]:
    if type(resume) is not bool:
        raise ValueError("resume must be a boolean")
    problem_id = safe_problem_id(problem_id)
    run_id = safe_run_id(run_id)
    result_dir, memory_dir = _run_paths(problem_id, run_id)
    if resume:
        _validate_resume_identity(
            problem_id,
            run_id,
            expected_blueprint_sha256=expected_blueprint_sha256,
        )
    else:
        if os.path.lexists(result_dir) or os.path.lexists(memory_dir):
            raise FileExistsError("WSL run identity already exists")
        confine_path(result_dir, ROOT, field="WSL result run directory")
        confine_path(memory_dir, ROOT, field="WSL memory run directory")
    return {
        "status": "ok",
        "problem_id": problem_id,
        "run_id": run_id,
        "resume": resume,
        "result_dir": str(result_dir.relative_to(ROOT)),
        "memory_dir": str(memory_dir.relative_to(ROOT)),
    }


def decode_tool_result(result: Any) -> Dict[str, Any]:
    if getattr(result, "isError", False):
        raise RuntimeError(f"MCP tool returned an error: {result}")
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None) or []
    for item in content:
        text = getattr(item, "text", None)
        if text:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return {"raw": str(result)}


def load_problem(problem_id: str) -> Dict[str, Any]:
    root = ROOT.resolve()
    problem_path = (root / "data" / f"{problem_id}.md").resolve()
    if not problem_path.is_relative_to(root):
        raise ValueError("problem path resolves outside workspace")
    if not problem_path.is_file():
        raise FileNotFoundError(f"problem file not found: data/{problem_id}.md")

    references = []
    ref_dir = (root / "data" / f"{problem_id}.refs").resolve()
    if ref_dir.is_relative_to(root) and ref_dir.is_dir():
        candidates = []
        for path in ref_dir.iterdir():
            if path.is_file() and path.suffix.lower() in {".md", ".tex", ".txt"}:
                candidates.append(path)
        extracted = ref_dir / ".extracted"
        if extracted.is_dir():
            candidates.extend(sorted(extracted.rglob("*.txt")))
        for path in sorted(set(candidates)):
            resolved = path.resolve()
            if not resolved.is_relative_to(ref_dir):
                continue
            if resolved.stat().st_size > 2_000_000:
                raise ValueError(f"reference file too large: {resolved.relative_to(root)}")
            references.append(
                {
                    "path": str(resolved.relative_to(root)),
                    "content": resolved.read_text(encoding="utf-8"),
                }
            )
    if sum(len(item["content"]) for item in references) > 8_000_000:
        raise ValueError("combined reference text exceeds 8,000,000 characters")

    return {
        "problem_id": problem_id,
        "problem_path": str(problem_path.relative_to(root)),
        "statement": problem_path.read_text(encoding="utf-8"),
        "references": references,
    }


def write_blueprint(
    problem_id: str,
    content: Any,
    filename: Any = "blueprint.md",
    run_id: Any = None,
    resume: bool = False,
) -> Dict[str, Any]:
    if filename != "blueprint.md":
        raise ValueError("only blueprint.md may be written by the worker")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("blueprint content must be non-empty text")
    if type(resume) is not bool:
        raise ValueError("resume must be a boolean")
    root = ROOT
    if run_id is None:
        result_dir = confine_path(root / "results" / safe_problem_id(problem_id), root, field="result directory")
        ensure_directory(result_dir, root, exist_ok=True, field="result directory")
    else:
        problem_id = safe_problem_id(problem_id)
        run_id = safe_run_id(run_id)
        result_dir, _ = _run_paths(problem_id, run_id)
        if resume:
            _validate_resume_identity(problem_id, run_id)
            ensure_directory(result_dir, root, exist_ok=True, field="WSL result run directory")
        else:
            if os.path.lexists(result_dir):
                raise FileExistsError("WSL result run identity already exists")
            ensure_directory(result_dir, root, exist_ok=False, field="WSL result run directory")
    target = result_dir / "blueprint.md"
    data = content.encode("utf-8")
    if run_id is not None and resume and os.path.lexists(target):
        existing = read_bytes_no_follow(target, root=root)
        if existing != data:
            raise ValueError("WSL run identity mismatch: resume would overwrite a different blueprint")
    atomic_write_text(target, content, root=root)
    data = read_bytes_no_follow(target, root=root)
    return {
        "problem_id": problem_id,
        "path": str(target.relative_to(root)),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def artifact_status(problem_id: str) -> Dict[str, Any]:
    root = ROOT.resolve()
    result_dir = (root / "results" / problem_id).resolve()
    if not result_dir.is_relative_to(root):
        raise ValueError("result path resolves outside workspace")
    blueprint = result_dir / "blueprint.md"
    verified = result_dir / "blueprint_verified.md"
    return {
        "problem_id": problem_id,
        "blueprint_exists": blueprint.is_file(),
        "verified_exists": verified.is_file(),
        "blueprint_path": str(blueprint.relative_to(root)),
        "verified_path": str(verified.relative_to(root)),
    }


def verify_proof(
    statement: Any,
    proof: Any,
    http_timeout_seconds: float = 900,
) -> Dict[str, Any]:
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError("statement must be non-empty text")
    if not isinstance(proof, str) or not proof.strip():
        raise ValueError("proof must be non-empty text")
    if isinstance(http_timeout_seconds, bool) or not isinstance(http_timeout_seconds, (int, float)) or http_timeout_seconds <= 0:
        raise ValueError("http_timeout_seconds must be a positive number")
    body = json.dumps({"statement": statement, "proof": proof}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:8091/verify",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=http_timeout_seconds) as response:
            status = response.status
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw = exc.read().decode("utf-8", errors="replace")
    try:
        report = json.loads(raw)
    except json.JSONDecodeError:
        report = {"raw_text": raw}
    return {
        "http_status": status,
        "statement_sha256": hashlib.sha256(statement.encode("utf-8")).hexdigest(),
        "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
        "report": report,
    }


def strict_verification_pass(payload: Any) -> bool:
    if not isinstance(payload, dict) or payload.get("verdict") != "correct":
        return False
    report = payload.get("verification_report")
    if not isinstance(report, dict):
        return False
    for key in ("critical_errors", "gaps"):
        if key not in report or not isinstance(report[key], list) or report[key]:
            return False
    return True


def publish_verified(
    problem_id: str,
    verification: Any,
    proof_sha256: str,
    report_id: str,
) -> Dict[str, Any]:
    if not strict_verification_pass(verification):
        raise ValueError("verification report did not pass the strict correct/empty-errors/empty-gaps rule")
    if not isinstance(proof_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", proof_sha256):
        raise ValueError("proof_sha256 must be a lowercase SHA-256 hex digest")
    if not isinstance(report_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", report_id):
        raise ValueError("report_id contains unsafe characters")
    root = ROOT.resolve()
    result_dir = (root / "results" / problem_id).resolve()
    if not result_dir.is_relative_to(root):
        raise ValueError("result path resolves outside workspace")
    blueprint = result_dir / "blueprint.md"
    if not blueprint.is_file():
        raise FileNotFoundError("blueprint.md is missing")
    data = blueprint.read_bytes()
    if hashlib.sha256(data).hexdigest() != proof_sha256:
        raise ValueError("blueprint.md changed after verification")
    report_dir = result_dir / "verification_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{report_id}.json"
    report_path.write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    verified = result_dir / "blueprint_verified.md"
    temporary = result_dir / ".blueprint_verified.md.tmp"
    temporary.write_bytes(data)
    temporary.replace(verified)
    return {
        "problem_id": problem_id,
        "verified_path": str(verified.relative_to(root)),
        "report_path": str(report_path.relative_to(root)),
        "sha256": proof_sha256,
    }


async def handle_request(session: ClientSession, request: Dict[str, Any]) -> Dict[str, Any]:
    op = request.get("op")
    if op == "shutdown":
        return {"shutdown": True}
    if op == "load_problem":
        return load_problem(safe_problem_id(request.get("problem_id")))
    if op == "write_blueprint":
        problem_id = safe_problem_id(request.get("problem_id"))
        return write_blueprint(
            problem_id,
            request.get("content"),
            request.get("filename", "blueprint.md"),
            request.get("run_id"),
            resume=request.get("resume", False),
        )
    if op == "preflight_run":
        return preflight_run(
            safe_problem_id(request.get("problem_id")),
            request.get("run_id"),
            resume=request.get("resume", False),
            expected_blueprint_sha256=request.get("expected_blueprint_sha256"),
        )
    if op == "artifact_status":
        return artifact_status(safe_problem_id(request.get("problem_id")))
    if op == "publish_verified":
        problem_id = safe_problem_id(request.get("problem_id"))
        return publish_verified(
            problem_id,
            request.get("verification"),
            request.get("proof_sha256"),
            request.get("report_id"),
        )
    if op == "verify_proof":
        return verify_proof(
            request.get("statement"),
            request.get("proof"),
            request.get("http_timeout_seconds", 900),
        )
    if op == "memory_tool":
        tool = request.get("tool")
        if tool not in ALLOWED_TOOLS:
            raise ValueError(f"tool is not allowed: {tool!r}")
        arguments = request.get("arguments")
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        problem_id = safe_problem_id(request.get("problem_id"))
        if arguments.get("problem_id") != problem_id:
            raise ValueError("tool problem_id does not match request problem_id")
        run_id = request.get("run_id")
        memory_problem_id = problem_id
        if run_id is not None:
            memory_problem_id = f"runs/{problem_id}/{safe_run_id(run_id)}"
        scoped_arguments = dict(arguments)
        scoped_arguments["problem_id"] = memory_problem_id
        if tool == "memory_init":
            resume = request.get("resume", False)
            if type(resume) is not bool:
                raise ValueError("resume must be a boolean")
            scoped_arguments["resume"] = resume
        result = await session.call_tool(tool, arguments=scoped_arguments)
        return decode_tool_result(result)
    raise ValueError(f"unknown op: {op!r}")


async def run() -> None:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    await loop.connect_read_pipe(lambda: protocol, sys.stdin)

    params = StdioServerParameters(
        command=str(ROOT / ".venv" / "bin" / "python"),
        args=[str(ROOT / "mcp" / "server.py")],
        cwd=str(ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            discovered = [tool.name for tool in listed.tools]
            emit(
                {
                    "event": "ready",
                    "ok": True,
                    "server": "reasoning-agent",
                    "discovered_tools": discovered,
                    "allowed_tools": sorted(ALLOWED_TOOLS),
                }
            )
            while True:
                line = await reader.readline()
                if not line:
                    break
                request_id = None
                try:
                    request = json.loads(line.decode("utf-8"))
                    if not isinstance(request, dict):
                        raise ValueError("request must be a JSON object")
                    request_id = request.get("id")
                    result = await handle_request(session, request)
                    if result.get("shutdown"):
                        break
                    emit({"id": request_id, "ok": True, "result": result})
                except Exception as exc:
                    emit(
                        {
                            "id": request_id,
                            "ok": False,
                            "error": {"type": type(exc).__name__, "message": str(exc)},
                        }
                    )


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass

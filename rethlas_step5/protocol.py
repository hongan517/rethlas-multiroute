from __future__ import annotations

import json
import math
import queue
import subprocess
import threading
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, List

from .modes import ModeGuard
from .runtime_config import configured_path
from .safe_fs import open_append_text

# Keep the module-level open seam used by existing cleanup tests while routing
# every production worker-log open through the shared no-follow helper.
open = open_append_text


_WORKER_OPERATIONS = {
    "load_problem": ("worker_process", "normal"),
    "memory_tool": ("worker_process", "memory"),
    "write_blueprint": ("worker_process", "artifact"),
    "preflight_run": ("worker_process", "normal"),
    "artifact_status": ("worker_process", "artifact"),
    "publish_verified": ("publish", "normal"),
    "verify_proof": ("verification_request", "normal"),
    "shutdown": ("worker_process", "normal"),
}


class WorkerError(RuntimeError):
    pass


class WorkerClient:
    def __init__(
        self,
        distro: str = "Ubuntu",
        generation_root: str | None = None,
        log_path: Path | None = None,
        startup_timeout: float = 30.0,
        guard: ModeGuard | None = None,
    ) -> None:
        if type(startup_timeout) not in (int, float) or not math.isfinite(startup_timeout) or startup_timeout < 0:
            raise ValueError("startup_timeout must be a finite non-negative number")
        generation_root = generation_root.strip() if isinstance(generation_root, str) and generation_root.strip() else configured_path("RETHLAS_GENERATION_ROOT")
        self.guard = guard
        if self.guard is not None:
            self.guard.authorize("worker_process", "normal")
        self._messages: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self._cleanup_complete = False
        stderr = None
        if log_path is not None:
            stderr = open(log_path, root=Path(log_path).parent)
        self._stderr_handle = stderr
        command = [
            "wsl.exe",
            "-d",
            distro,
            "--cd",
            generation_root,
            "--",
            f"{generation_root}/.venv/bin/python",
            f"{generation_root}/step5/worker.py",
        ]
        try:
            self.proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr if stderr is not None else subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except BaseException:
            self._closed = True
            if stderr is not None:
                try:
                    stderr.close()
                except Exception:
                    pass
            raise
        try:
            self._reader = threading.Thread(target=self._read_stdout, daemon=True)
            self._reader.start()
            ready = self._read_message(startup_timeout)
            if ready.get("event") != "ready" or ready.get("ok") is not True:
                raise WorkerError(f"worker failed to become ready: {ready}")
        except BaseException:
            self._cleanup_startup_failure()
            raise
        self.ready = ready

    def _process_running(self) -> bool:
        try:
            return self.proc.poll() is None
        except OSError:
            return True

    def _wait_for_exit(self, timeout: float) -> bool:
        try:
            self.proc.wait(timeout=timeout)
            return True
        except (subprocess.TimeoutExpired, OSError):
            return False

    def _terminate_and_reap(self) -> bool:
        if not self._process_running():
            return self._wait_for_exit(5)
        try:
            self.proc.terminate()
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
            return self._wait_for_exit(5)
        if self._wait_for_exit(5):
            return True
        try:
            self.proc.kill()
        except Exception:
            pass
        return self._wait_for_exit(5)

    def _close_resources(self) -> None:
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
        reader = getattr(self, "_reader", None)
        if reader is not None and reader is not threading.current_thread():
            try:
                reader.join(timeout=5)
            except Exception:
                pass

    def _cleanup_process(self, *, graceful: bool) -> bool:
        reaped = False
        try:
            poll_failed = False
            try:
                running = self.proc.poll() is None
            except OSError:
                running = True
                poll_failed = True
            if graceful and running and not poll_failed and self.proc.stdin is not None:
                try:
                    self.proc.stdin.write(json.dumps({"id": "shutdown", "op": "shutdown"}) + "\n")
                    self.proc.stdin.flush()
                except Exception:
                    pass
                reaped = self._wait_for_exit(10)
            if not reaped:
                reaped = self._terminate_and_reap()
        except Exception:
            reaped = False
        finally:
            self._close_resources()
            if not reaped:
                try:
                    reaped = not self._process_running()
                except Exception:
                    pass
            if not reaped:
                try:
                    warnings.warn(
                        "worker child could not be reaped during cleanup",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                except Exception:
                    pass
        return reaped

    def _cleanup_startup_failure(self) -> None:
        self._closed = True
        self._cleanup_complete = self._cleanup_process(graceful=False)

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._messages.put(line.rstrip("\n"))
        self._messages.put("")

    def _read_message(self, timeout: float) -> Dict[str, Any]:
        try:
            line = self._messages.get(timeout=timeout)
        except queue.Empty as exc:
            raise WorkerError("timed out waiting for worker response") from exc
        if not line:
            raise WorkerError(f"worker closed stdout (exit={self.proc.poll()})")
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise WorkerError(f"worker emitted invalid JSON: {line[:500]!r}") from exc
        if not isinstance(payload, dict):
            raise WorkerError("worker response must be a JSON object")
        return payload

    def request(self, op: str, *, timeout: float = 120.0, **payload: Any) -> Dict[str, Any]:
        if self._closed:
            raise WorkerError("worker client is closed")
        operation = _WORKER_OPERATIONS.get(op)
        if operation is None:
            if self.guard is not None:
                self.guard.authorize(f"unknown_worker_op:{op}", "normal")
            raise WorkerError(f"unknown worker operation: {op!r}")
        if self.guard is not None:
            self.guard.authorize(operation[0], operation[1])
        request_id = uuid.uuid4().hex
        message = json.dumps({"id": request_id, "op": op, **payload}, ensure_ascii=False)
        with self._lock:
            assert self.proc.stdin is not None
            self.proc.stdin.write(message + "\n")
            self.proc.stdin.flush()
            response = self._read_message(timeout)
        if not isinstance(response, dict):
            raise WorkerError("worker response must be a JSON object")
        if response.get("id") != request_id:
            raise WorkerError(f"unexpected response id: {response.get('id')!r}")
        if response.get("ok") is not True:
            error = response.get("error")
            if not isinstance(error, dict):
                raise WorkerError(f"{op} failed: malformed worker error response")
            raise WorkerError(f"{op} failed: {error.get('type')}: {error.get('message')}")
        result = response.get("result")
        if not isinstance(result, dict):
            raise WorkerError(f"{op} returned a malformed result")
        return result

    def load_problem(self, problem_id: str) -> Dict[str, Any]:
        return self.request("load_problem", problem_id=problem_id)

    def preflight_run(
        self,
        problem_id: str,
        run_id: str,
        *,
        resume: bool = False,
        expected_blueprint_sha256: str | None = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "problem_id": problem_id,
            "run_id": run_id,
            "resume": resume,
        }
        if expected_blueprint_sha256 is not None:
            payload["expected_blueprint_sha256"] = expected_blueprint_sha256
        return self.request("preflight_run", **payload)

    def memory_tool(
        self,
        problem_id: str,
        tool: str,
        arguments: Dict[str, Any],
        *,
        run_id: str | None = None,
        resume: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "problem_id": problem_id,
            "tool": tool,
            "arguments": arguments,
        }
        if run_id is not None:
            payload["run_id"] = run_id
            if resume:
                payload["resume"] = True
        return self.request("memory_tool", **payload)

    def write_blueprint(
        self,
        problem_id: str,
        content: str,
        *,
        run_id: str | None = None,
        resume: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"problem_id": problem_id, "content": content}
        if run_id is not None:
            payload["run_id"] = run_id
            if resume:
                payload["resume"] = True
        return self.request("write_blueprint", **payload)

    def artifact_status(self, problem_id: str) -> Dict[str, Any]:
        return self.request("artifact_status", problem_id=problem_id)

    def publish_verified(
        self,
        problem_id: str,
        verification: Dict[str, Any],
        proof_sha256: str,
        report_id: str,
    ) -> Dict[str, Any]:
        if getattr(self, "guard", None) is not None:
            self.guard.authorize("publish", "normal")
        return self.request(
            "publish_verified",
            problem_id=problem_id,
            verification=verification,
            proof_sha256=proof_sha256,
            report_id=report_id,
        )

    def verify_proof(self, statement: str, proof: str, *, timeout: float = 900.0) -> Dict[str, Any]:
        if getattr(self, "guard", None) is not None:
            self.guard.authorize("verification_request", "normal")
        return self.request(
            "verify_proof",
            statement=statement,
            proof=proof,
            http_timeout_seconds=timeout,
            timeout=timeout + 30,
        )

    def close(self) -> None:
        if self._cleanup_complete:
            return
        self._closed = True
        self._cleanup_complete = self._cleanup_process(graceful=True)

    def __enter__(self) -> "WorkerClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class Step5Client:
    def __init__(self, script_path: Path, timeout_seconds: int = 600, *, guard: ModeGuard | None = None) -> None:
        self.script_path = Path(script_path)
        self.timeout_seconds = timeout_seconds
        self.guard = guard

    def request(self, messages: List[Dict[str, str]], max_tokens: int = 8192) -> Dict[str, Any]:
        if self.guard is not None:
            self.guard.authorize("step5_transport", "normal")
        payload = {"messages": messages, "max_tokens": max_tokens}
        completed = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(self.script_path),
                "-DefaultMaxTokens",
                str(max_tokens),
                "-TimeoutSeconds",
                str(self.timeout_seconds),
            ],
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self.timeout_seconds + 30,
            check=False,
        )
        stdout = completed.stdout.strip()
        if not stdout:
            raise RuntimeError(
                f"Step 5 wrapper returned no JSON (exit={completed.returncode}): {completed.stderr[-1000:]}"
            )
        try:
            result = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Step 5 wrapper returned invalid JSON: {stdout[:1000]}") from exc
        if not isinstance(result, dict):
            raise RuntimeError("Step 5 wrapper returned a non-object JSON response")
        if type(result.get("ok")) is not bool:
            raise RuntimeError("Step 5 wrapper response ok must be a boolean")
        if completed.returncode != 0 and result.get("ok") is True:
            raise RuntimeError(f"Step 5 wrapper exit={completed.returncode} but reported ok=true")
        return result


def extract_json_object(content: str) -> Dict[str, Any]:
    if not isinstance(content, str) or not content.strip():
        raise ValueError("model content is empty")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("model content does not contain a JSON object")
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("model JSON must be an object")
    return parsed


def validate_reasoning_response(payload: Dict[str, Any]) -> Dict[str, Any]:
    required = {
        "branch": str,
        "current_conclusion": str,
        "proof_or_counterexample": str,
        "dependencies": list,
        "unresolved_gaps": list,
        "next_step": str,
    }
    for key, expected_type in required.items():
        if key not in payload or not isinstance(payload[key], expected_type):
            raise ValueError(f"invalid or missing field: {key}")
    for key in ("dependencies", "unresolved_gaps"):
        if any(not isinstance(item, str) for item in payload[key]):
            raise ValueError(f"{key} must contain only strings")
    if not payload["branch"].strip():
        raise ValueError("branch must be non-empty")
    if not payload["proof_or_counterexample"].strip():
        raise ValueError("proof_or_counterexample must be non-empty")
    return payload

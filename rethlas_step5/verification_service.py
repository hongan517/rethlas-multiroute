from __future__ import annotations

import shlex
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Optional

from .codex_client import windows_to_wsl
from .modes import ModeGuard
from .runtime_config import configured_path


class VerificationService:
    def __init__(
        self,
        run_dir: Path,
        distro: str = "Ubuntu",
        *,
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "max",
        timeout_seconds: int = 900,
        guard: ModeGuard | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.distro = distro
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout_seconds = int(timeout_seconds)
        self.process: Optional[subprocess.Popen] = None
        self.pid_path = self.run_dir / "verification_service.pid"
        self.log_path = self.run_dir / "verification_service.log"
        self.guard = guard

    @staticmethod
    def healthy() -> bool:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=2) as response:
                status = response.status
                return type(status) is int and status == 200
        except Exception:
            return False

    def build_command(self) -> list[str]:
        wsl_pid_path = windows_to_wsl(self.pid_path)
        work_dir = configured_path("RETHLAS_VERIFICATION_ROOT")
        codex_bin = configured_path("RETHLAS_CODEX_BIN")
        return [
            "wsl.exe",
            "-d",
            self.distro,
            "--",
            "bash",
            "-lc",
            (
                f"cd {shlex.quote(work_dir)} && "
                f"echo $$ > {shlex.quote(wsl_pid_path)} && "
                f"exec env CODEX_BIN={shlex.quote(codex_bin)} "
                f"CODEX_MODEL={shlex.quote(self.model)} "
                f"CODEX_REASONING_EFFORT={shlex.quote(self.reasoning_effort)} "
                f"CODEX_TIMEOUT_SECONDS={self.timeout_seconds} "
                ".venv/bin/python -m uvicorn api.server:app --host 127.0.0.1 --port 8091"
            ),
        ]

    def start(self) -> None:
        if self.guard is not None:
            self.guard.authorize("verification_service", "normal")
        if self.healthy():
            raise RuntimeError("port 8091 is already serving; refusing to adopt an unknown verification service")
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", 8091)) == 0:
                raise RuntimeError("port 8091 is already in use")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        command = self.build_command()
        log_handle = self.log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        log_handle.close()
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if self.healthy():
                return
            if self.process.poll() is not None:
                log_handle.close()
                raise RuntimeError(f"verification service exited early; see {self.log_path}")
            time.sleep(0.5)
        log_handle.close()
        self.stop()
        raise RuntimeError(f"verification service did not become healthy; see {self.log_path}")

    def stop(self) -> None:
        if self.guard is not None:
            self.guard.authorize("verification_service", "normal")
        pid = None
        if self.pid_path.is_file():
            try:
                pid = int(self.pid_path.read_text(encoding="utf-8").strip())
            except ValueError:
                pid = None
        if pid is not None:
            subprocess.run(
                ["wsl.exe", "-d", self.distro, "--", "kill", str(pid)],
                capture_output=True,
                text=True,
                check=False,
            )
        if self.process is not None:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            self.process = None
        if self.pid_path.exists():
            self.pid_path.unlink(missing_ok=True)

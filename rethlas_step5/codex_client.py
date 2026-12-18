from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

from .modes import ModeGuard
from .runtime_config import configured_path


def validate_route_decision(payload: Dict[str, Any]) -> Dict[str, Any]:
    string_fields = ("recommended_branch", "weakest_step")
    list_fields = ("failure_criteria", "key_lemmas", "stop_conditions", "obstacles")
    for key in string_fields:
        if key not in payload or not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"invalid or missing field: {key}")
    for key in list_fields:
        if key not in payload or not isinstance(payload[key], list):
            raise ValueError(f"invalid or missing field: {key}")
    return payload


def windows_to_wsl(path: Path) -> str:
    text = str(path.resolve()).replace("\\", "/")
    if len(text) >= 3 and text[1] == ":" and text[2] == "/":
        return "/mnt/" + text[0].lower() + text[2:]
    return text


class CodexClient:
    def __init__(
        self,
        distro: str = "Ubuntu",
        codex_bin: str | None = None,
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "max",
        timeout_seconds: int = 600,
        guard: ModeGuard | None = None,
    ) -> None:
        self.distro = distro
        self.codex_bin = codex_bin.strip() if isinstance(codex_bin, str) and codex_bin.strip() else configured_path("RETHLAS_CODEX_BIN")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout_seconds = timeout_seconds
        self.guard = guard

    def run(self, prompt: str, run_dir: Path) -> Dict[str, Any]:
        if self.guard is not None:
            self.guard.authorize("codex_process", "normal")
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "prompt.md").write_text(prompt, encoding="utf-8")
        wsl_dir = windows_to_wsl(run_dir)
        command = [
            "wsl.exe",
            "-d",
            self.distro,
            "--cd",
            wsl_dir,
            "--",
            self.codex_bin,
            "exec",
            "-C",
            wsl_dir,
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--color",
            "never",
            "-m",
            self.model,
            "-c",
            f'model_reasoning_effort="{self.reasoning_effort}"',
            "-c",
            'web_search="disabled"',
            "-o",
            "output.md",
            "-",
        ]
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout_seconds + 30,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - started
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            (run_dir / "stdout.log").write_text(stdout, encoding="utf-8")
            (run_dir / "stderr.log").write_text(stderr, encoding="utf-8")
            (run_dir / "command.json").write_text(
                json.dumps(
                    {
                        "command": command,
                        "returncode": None,
                        "timed_out": True,
                        "timeout_seconds": self.timeout_seconds + 30,
                        "elapsed_seconds": elapsed,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            raise
        elapsed = time.monotonic() - started
        (run_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
        (run_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
        (run_dir / "command.json").write_text(
            json.dumps({"command": command, "returncode": completed.returncode, "elapsed_seconds": elapsed}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        output_path = run_dir / "output.md"
        if completed.returncode != 0:
            raise RuntimeError(
                f"Codex task failed with exit {completed.returncode}: {completed.stderr[-2000:]}"
            )
        if not output_path.is_file() or not output_path.read_text(encoding="utf-8").strip():
            raise RuntimeError("Codex task completed without a non-empty output.md")
        return {
            "output": output_path.read_text(encoding="utf-8"),
            "returncode": completed.returncode,
            "elapsed_seconds": elapsed,
            "run_dir": str(run_dir),
        }

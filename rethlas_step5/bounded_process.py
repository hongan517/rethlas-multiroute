"""Bounded subprocess execution with deterministic process-tree cleanup."""
from __future__ import annotations

import math
import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def _utc_now():
    return datetime.now(timezone.utc)


class BoundedProcess:
    def __init__(self, command, *, cwd=None, env=None, text=False, encoding=None, cleanup_timeout=30):
        if (isinstance(cleanup_timeout, bool) or not isinstance(cleanup_timeout, (int, float))
                or not math.isfinite(cleanup_timeout) or cleanup_timeout <= 0):
            raise ValueError("cleanup_timeout must be a finite positive number")
        self.command = list(command)
        self.cwd = Path(cwd) if cwd is not None else None
        self.env = env
        self.text = text
        self.encoding = encoding
        self.cleanup_timeout = float(cleanup_timeout)
        self.process = None
        self.pid = None
        self.started_at = None
        self.started_monotonic = None
        self.terminate_requested_at = None
        self.terminate_requested_monotonic = None
        self.exit_at = None
        self.exit_monotonic = None

    @property
    def elapsed_seconds(self):
        if self.started_monotonic is None:
            return None
        end = self.exit_monotonic if self.exit_monotonic is not None else time.monotonic()
        return max(0.0, end - self.started_monotonic)

    @property
    def cleanup_seconds(self):
        if self.terminate_requested_monotonic is None:
            return 0.0
        end = self.exit_monotonic if self.exit_monotonic is not None else time.monotonic()
        return max(0.0, end - self.terminate_requested_monotonic)

    def _mark_exit(self):
        if self.exit_monotonic is None:
            self.exit_monotonic = time.monotonic()
            self.exit_at = _utc_now()

    def start(self):
        if self.process is not None:
            raise RuntimeError("process already started")
        kwargs = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "env": self.env,
            "cwd": str(self.cwd) if self.cwd is not None else None,
            "text": self.text,
        }
        if self.encoding is not None:
            kwargs["encoding"] = self.encoding
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        self.started_at = _utc_now()
        self.started_monotonic = time.monotonic()
        self.process = subprocess.Popen(self.command, **kwargs)
        self.pid = self.process.pid
        return self

    @property
    def returncode(self):
        return self.process.returncode if self.process is not None else None

    def communicate(self, input=None, timeout=None):
        if self.process is None:
            raise RuntimeError("process not started")
        try:
            result = self.process.communicate(input=input, timeout=timeout)
            self._mark_exit()
            return result
        except subprocess.TimeoutExpired as exc:
            self.terminate()
            try:
                stdout, stderr = self.process.communicate(timeout=max(0.05, self.cleanup_timeout - self.cleanup_seconds))
            except (subprocess.TimeoutExpired, ValueError):
                stdout, stderr = exc.output, exc.stderr
            self._mark_exit()
            raise subprocess.TimeoutExpired(
                self.command, timeout if timeout is not None else 0, output=stdout, stderr=stderr
            ) from exc

    def wait(self, timeout=None):
        if self.process is None:
            raise RuntimeError("process not started")
        try:
            result = self.process.wait(timeout=timeout)
            self._mark_exit()
            return result
        except subprocess.TimeoutExpired:
            self.terminate()
            raise

    def terminate(self):
        if self.process is None:
            raise RuntimeError("process not started")
        if self.terminate_requested_monotonic is None:
            self.terminate_requested_monotonic = time.monotonic()
            self.terminate_requested_at = _utc_now()
        if self.process.poll() is None:
            remaining = max(0.05, self.cleanup_timeout - self.cleanup_seconds)
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(self.pid), "/T", "/F"],
                        capture_output=True,
                        timeout=min(10, remaining),
                        check=False,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        self.process.kill()
                    except Exception:
                        pass
            else:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                self.process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    self.process.kill()
                except Exception:
                    pass
                try:
                    self.process.wait(timeout=max(0.05, self.cleanup_timeout - self.cleanup_seconds))
                except subprocess.TimeoutExpired:
                    pass
        self._mark_exit()
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        return self.returncode

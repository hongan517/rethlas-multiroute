#!/usr/bin/env python3
"""Run no-inference channel drills and write sanitized evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rethlas_step5.bounded_process import BoundedProcess
from rethlas_step5.protocol import Step5Client


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def process_snapshot(pid: int):
    command = (
        "$rows = Get-CimInstance Win32_Process | Where-Object { "
        "$_.ProcessId -eq " + str(pid) + " -or $_.ParentProcessId -eq " + str(pid) + " } | "
        "Select-Object ProcessId,ParentProcessId,Name; "
        "if ($null -eq $rows) { '[]' } else { $rows | ConvertTo-Json -Compress }"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if completed.returncode != 0:
        return {"query_ok": False, "returncode": completed.returncode, "processes": []}
    try:
        rows = json.loads(completed.stdout.strip() or "[]")
    except json.JSONDecodeError:
        return {"query_ok": False, "returncode": 0, "processes": []}
    if isinstance(rows, dict):
        rows = [rows]
    return {"query_ok": True, "returncode": 0, "processes": rows}


def codex_drill(codex_exe: Path):
    version = subprocess.run(
        [str(codex_exe), "--version"], capture_output=True, text=True, timeout=20, check=False
    )
    process = BoundedProcess([str(codex_exe), "app-server", "--stdio"]).start()
    pid = process.pid
    if pid is None:
        raise RuntimeError("Codex process did not expose a PID")
    time.sleep(0.75)
    before = process_snapshot(pid)
    timed_out = False
    started = time.monotonic()
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        timed_out = True
    elapsed = time.monotonic() - started
    after = process_snapshot(pid)
    survivors = [
        row for row in after.get("processes", [])
        if row.get("ProcessId") == pid or row.get("ParentProcessId") == pid
    ]
    terminate_at = process.terminate_requested_at
    exit_at = process.exit_at
    return {
        "path": str(codex_exe),
        "sha256": sha256(codex_exe),
        "version_stdout": version.stdout.strip(),
        "version_returncode": version.returncode,
        "operation": "app-server --stdio (no inference request)",
        "pid": pid,
        "started_at": process.started_at.isoformat(),
        "terminate_requested_at": terminate_at.isoformat() if terminate_at else None,
        "exit_at": exit_at.isoformat() if exit_at else None,
        "returncode": process.returncode,
        "controlled_timeout_reached": timed_out,
        "elapsed_after_wait_seconds": round(elapsed, 3),
        "processes_before": before,
        "processes_after": after,
        "survivors": survivors,
        "local_process_terminated": process.returncode is not None and not survivors,
        "server_billing_stop_verified": False,
        "evidence_boundary": "Only local process-tree termination is verified; no claim about server-side billing.",
    }


def make_test_credential(path: Path):
    script = (
        "$secret = ConvertTo-SecureString 'dummy-test-key' -AsPlainText -Force; "
        "$credential = [pscredential]::new('local-test', $secret); "
        f"$credential | Export-Clixml -LiteralPath '{path.as_posix()}'"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], check=True, capture_output=True)


def step5_drill(wrapper: Path):
    counts = {name: 0 for name in ("normal", "empty", "timeout", "error")}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            mode = self.path.strip("/")
            counts[mode] = counts.get(mode, 0) + 1
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if mode == "timeout":
                time.sleep(2)
            if mode == "error":
                payload = b'{"error":"local test failure"}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if mode == "empty":
                payload = b"data: [DONE]\n\n"
            else:
                payload = (
                    'data: {"model":"step-5","choices":[{"delta":{"content":"local-ok"},"finish_reason":null}]}\n\n'
                    'data: {"model":"step-5","choices":[],"usage":{}}\n\n'
                    'data: [DONE]\n\n'
                ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    results = []
    with tempfile.TemporaryDirectory(prefix="rethlas-step5-drill-") as temp:
        credential = Path(temp) / "test-credential.xml"
        make_test_credential(credential)
        try:
            for mode in counts:
                client = Step5Client(
                    wrapper,
                    timeout_seconds=1 if mode == "timeout" else 5,
                    endpoint=f"http://127.0.0.1:{server.server_port}/{mode}",
                    credential_path=credential,
                )
                result = client.request([{"role": "user", "content": "local drill"}], max_tokens=16)
                results.append(
                    {
                        "mode": mode,
                        "receiver_count": counts[mode],
                        "ok": result.get("ok"),
                        "http_status": result.get("http_status"),
                        "elapsed_ms": result.get("elapsed_ms"),
                        "transport": result.get("transport"),
                        "error_type": result.get("error_type"),
                        "error": result.get("error"),
                        "content": result.get("content") if mode == "normal" else None,
                    }
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
    return {
        "path": str(wrapper),
        "sha256": sha256(wrapper),
        "endpoint_kind": "loopback HTTP counting receiver",
        "credential_kind": "dummy test credential",
        "results": results,
        "each_outer_call_sent_once": all(row["receiver_count"] == 1 for row in results),
        "external_model_requests": 0,
    }


def login_stop_line_check():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_joint_rerun.py::test_login_crossing_stop_line_never_launches",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return {
        "test": "tests/test_joint_rerun.py::test_login_crossing_stop_line_never_launches",
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
        "inference_launched": False if completed.returncode == 0 else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--codex-exe", required=True, type=Path)
    parser.add_argument("--step5-wrapper", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "codex": codex_drill(args.codex_exe),
        "step5": step5_drill(args.step5_wrapper),
        "login_stop_line": login_stop_line_check(),
    }
    report["all_passed"] = bool(
        report["codex"]["controlled_timeout_reached"]
        and report["codex"]["local_process_terminated"]
        and report["step5"]["each_outer_call_sent_once"]
        and report["login_stop_line"]["returncode"] == 0
    )
    target = args.out / "channel_drills.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(target), "all_passed": report["all_passed"]}, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Read the pinned Codex app-server quota only. Never starts a model turn."""
import argparse
import json
import os
import queue
import re
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc)


def safe_env():
    return {k: v for k, v in os.environ.items() if k.upper() not in {
        "OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "CODEX_API_BASE",
    }}


def error_category(stderr):
    text = stderr.lower()
    if "sqlite" in text or "database" in text:
        if re.search(r"unable to open database|permission denied|access is denied|os error 5|readonly database", text):
            return "state_database_access_denied"
        return "state_database_error"
    if re.search(r"permission denied|access is denied|os error 5", text):
        return "permission_denied"
    return "app_server_closed"


def window(raw):
    if not isinstance(raw, dict):
        return None
    used, minutes, reset = (raw.get(k) for k in ("usedPercent", "windowDurationMins", "resetsAt"))
    if type(used) is not int or not 0 <= used <= 100 or type(minutes) is not int or type(reset) is not int:
        return None
    try:
        reset_at = datetime.fromtimestamp(reset, timezone.utc).isoformat()
    except (ValueError, OSError, OverflowError):
        return None
    return {"remainingPercent": 100 - used, "windowDurationMins": minutes, "resetsAt": reset_at}


def sanitized_limits(result):
    if not isinstance(result, dict):
        raise ValueError("invalid quota response")
    by_id = result.get("rateLimitsByLimitId")
    if isinstance(by_id, dict) and by_id:
        snapshots = list(by_id.values())
    else:
        snapshots = [result.get("rateLimits")]
    if not all(isinstance(s, dict) for s in snapshots):
        raise ValueError("missing quota snapshots")
    # Only fixed quota fields; do not copy account IDs, credit balances or raw payload.
    buckets = [{"limitId": s.get("limitId") if s.get("limitId") == "codex" else None,
                "primary": window(s.get("primary")), "secondary": window(s.get("secondary"))}
               for s in snapshots]
    allowed = result.get("ordinaryUsageAllowed")
    return {"ordinaryUsageAllowed": allowed if type(allowed) is bool else None, "buckets": buckets}


def read_quota(executable, timeout=12):
    if not Path(executable).is_absolute() or not Path(executable).is_file():
        return {"probe_status": "executable_unavailable"}
    try:
        proc = subprocess.Popen([str(executable), "app-server", "--stdio"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", errors="replace", env=safe_env())
    except OSError:
        return {"probe_status": "app_server_launch_failed"}
    replies = queue.Queue()
    stderr = []

    def output_reader():
        for line in proc.stdout:
            try:
                replies.put(json.loads(line))
            except ValueError:
                continue
        replies.put(None)

    def error_reader():
        for line in proc.stderr:
            if len(stderr) < 100:
                stderr.append(line[:2000])

    reader = threading.Thread(target=output_reader, daemon=True)
    errors = threading.Thread(target=error_reader, daemon=True)
    reader.start()
    errors.start()
    deadline = time.monotonic() + timeout
    stage = "initialize"

    def send(message):
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()

    def receive(request_id):
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError()
            try:
                reply = replies.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError() from None
            if reply is None:
                raise EOFError()
            if isinstance(reply, dict) and reply.get("id") == request_id:
                return reply

    try:
        send({"id": 1, "method": "initialize", "params": {
            "clientInfo": {"name": "rethlas-quota", "version": "1.0"}}})
        if "result" not in receive(1):
            return {"probe_status": "rpc_rejected", "stage": stage}
        send({"method": "initialized"})
        stage = "rate_limits_read"
        send({"id": 2, "method": "account/rateLimits/read", "params": {}})
        reply = receive(2)
        if "result" not in reply:
            return {"probe_status": "rpc_rejected", "stage": stage}
        return {"probe_status": "response_received", "rateLimits": sanitized_limits(reply["result"]),
                "received_at": utc_now().isoformat()}
        # The receipt time is NOT a source observation time. Do not synthesize one.
    except (EOFError, BrokenPipeError, OSError) as exc:
        if isinstance(exc, TimeoutError):
            return {"probe_status": "rpc_timeout", "stage": stage}
        errors.join(timeout=0.5)
        return {"probe_status": error_category(" ".join(stderr)), "stage": stage}
    except ValueError:
        return {"probe_status": "format_mismatch", "stage": stage}
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex-exe", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    print(json.dumps(read_quota(args.codex_exe), ensure_ascii=False))

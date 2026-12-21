"""Issue one fresh, sanitized Hermes quota query for a joint batch."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.read_joint_quota import read_quota


def utc_now():
    return datetime.now(timezone.utc)


def _selected_bucket(limits):
    if not isinstance(limits, dict) or not isinstance(limits.get("buckets"), list):
        raise ValueError("missing quota buckets")
    selected = [bucket for bucket in limits["buckets"]
                if isinstance(bucket, dict) and bucket.get("limitId") == "codex"]
    if len(selected) != 1:
        raise ValueError("codex bucket missing or ambiguous")
    bucket = selected[0]
    primary, weekly = bucket.get("primary"), bucket.get("secondary")
    if not isinstance(primary, dict) or not isinstance(weekly, dict):
        raise ValueError("quota windows missing")
    if primary.get("windowDurationMins") != 300 or weekly.get("windowDurationMins") != 10080:
        raise ValueError("quota window durations differ")
    for window in (primary, weekly):
        if type(window.get("remainingPercent")) is not int or not 0 <= window["remainingPercent"] <= 100:
            raise ValueError("invalid remaining percentage")
        if not isinstance(window.get("resetsAt"), str):
            raise ValueError("invalid reset time")
    return primary, weekly


def query(codex_exe: str, batch_id: str) -> dict:
    started = utc_now()
    started_monotonic = time.monotonic()
    try:
        executable_sha256 = hashlib.sha256(Path(codex_exe).read_bytes()).hexdigest()
    except OSError:
        executable_sha256 = None
    raw = read_quota(codex_exe)
    received = utc_now()
    duration_ms = max(0, int((time.monotonic() - started_monotonic) * 1000))
    receipt = {
        "source": "hermes_monitor",
        "batch_id": batch_id,
        "query_id": uuid.uuid4().hex,
        "read_status": raw.get("probe_status", "format_mismatch"),
        "request_started_at": started.isoformat(),
        "response_received_at": received.isoformat(),
        "duration_ms": duration_ms,
        "platform_sample_time_known": False,
        "platform_sample_at": None,
        "codex_exe_sha256": executable_sha256,
    }
    if raw.get("probe_status") != "response_received":
        return receipt
    try:
        primary, weekly = _selected_bucket(raw.get("rateLimits"))
        allowed = raw["rateLimits"].get("ordinaryUsageAllowed")
        receipt.update({
            "read_status": "ok",
            "quota_bucket": "codex",
            "ordinary_usage_allowed": allowed if type(allowed) is bool else None,
            "primary_window_minutes": 300,
            "weekly_window_minutes": 10080,
            "remaining": primary["remainingPercent"],
            "primary_reset": primary["resetsAt"],
            "weekly_remaining": weekly["remainingPercent"],
            "weekly_reset": weekly["resetsAt"],
        })
    except (KeyError, TypeError, ValueError):
        receipt["read_status"] = "format_mismatch"
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex-exe", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    print(json.dumps(query(args.codex_exe, args.batch_id), ensure_ascii=False))

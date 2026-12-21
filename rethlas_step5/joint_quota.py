"""Shared validation for Hermes-issued live quota query receipts."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone


def instant(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("time must have an explicit UTC offset")
    return result.astimezone(timezone.utc)


def validate_hermes_monitor_sample(payload, expected_batch, now):
    """Validate one fresh local query; never infer a platform sample time."""
    if not isinstance(payload, dict):
        return {"status": "format_mismatch"}, {}
    if payload.get("source") != "hermes_monitor":
        return {"status": "source_mismatch"}, {}
    if payload.get("batch_id") != expected_batch:
        return {"status": "batch_mismatch"}, {}
    query_id = payload.get("query_id")
    if not isinstance(query_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", query_id):
        return {"status": "query_id_invalid"}, {}
    if payload.get("read_status") != "ok":
        status = payload.get("read_status")
        return {"status": status if isinstance(status, str) else "quota_source_unverified"}, {}
    if payload.get("platform_sample_time_known") is not False or payload.get("platform_sample_at") is not None:
        return {"status": "platform_time_contract_mismatch"}, {}
    if payload.get("quota_bucket") != "codex":
        return {"status": "bucket_mismatch"}, {}
    executable_hash = payload.get("codex_exe_sha256")
    if not isinstance(executable_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", executable_hash):
        return {"status": "artifact_binding_missing"}, {}
    allowed = payload.get("ordinary_usage_allowed")
    if allowed is None:
        return {"status": "quota_source_unverified"}, {}
    if type(allowed) is not bool:
        return {"status": "format_mismatch"}, {}
    try:
        started = instant(payload["request_started_at"])
        received = instant(payload["response_received_at"])
        primary_reset = instant(payload["primary_reset"])
        weekly_reset = instant(payload["weekly_reset"])
        remaining = payload["remaining"]
        weekly_remaining = payload["weekly_remaining"]
        duration_ms = payload["duration_ms"]
        if type(remaining) is not int or not 0 <= remaining <= 100:
            return {"status": "quota_invalid"}, {}
        if type(weekly_remaining) is not int or not 0 <= weekly_remaining <= 100:
            return {"status": "quota_invalid"}, {}
        if type(duration_ms) is not int or duration_ms < 0:
            return {"status": "format_mismatch"}, {}
        if payload.get("primary_window_minutes") != 300 or payload.get("weekly_window_minutes") != 10080:
            return {"status": "window_invalid"}, {}
        if not timedelta() <= now - received <= timedelta(seconds=60):
            return {"status": "quota_receipt_stale" if now > received else "quota_receipt_from_future"}, {}
        if not timedelta() <= now - started <= timedelta(seconds=60):
            return {"status": "quota_receipt_stale"}, {}
        if received < started or abs((received - started).total_seconds() * 1000 - duration_ms) > 5000:
            return {"status": "quota_receipt_invalid"}, {}
        if not now < primary_reset <= now + timedelta(hours=5, minutes=1):
            return {"status": "primary_reset_invalid"}, {}
        if not now < weekly_reset <= now + timedelta(days=8):
            return {"status": "weekly_reset_invalid_or_elapsed"}, {}
    except (KeyError, TypeError, ValueError):
        return {"status": "format_mismatch"}, {}
    sample = {
        "source": "hermes_monitor",
        "batch_id": expected_batch,
        "query_id": query_id,
        "observed": received.isoformat(),
        "observed_kind": "local_query_receipt",
        "platform_sample_time_known": False,
        "platform_sample_at": None,
        "request_started_at": started.isoformat(),
        "response_received_at": received.isoformat(),
        "duration_ms": duration_ms,
        "codex_exe_sha256": executable_hash,
        "read_status": "ok",
        "quota_bucket": "codex",
        "primary_window_minutes": 300,
        "weekly_window_minutes": 10080,
        "ordinary_usage_allowed": allowed,
        "remaining": remaining,
        "primary_reset": primary_reset.isoformat(),
        "weekly_remaining": weekly_remaining,
        "weekly_reset": weekly_reset.isoformat(),
    }
    if allowed is False:
        return {"status": "quota_insufficient", "reason": "ordinary_usage_forbidden"}, sample
    if weekly_remaining == 0:
        return {"status": "quota_insufficient", "reason": "weekly_exhausted"}, sample
    if remaining <= 20:
        return {"status": "quota_insufficient", "reason": "primary_at_or_below_20"}, sample
    return {"status": "ok"}, sample

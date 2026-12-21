"""Allowlisted, sanitized archives. Raw transport logs remain local."""
import hashlib
import json
import re
import time
import zipfile

PATTERNS = (
    r"(?i)\b(?:sk-(?:proj-)?[a-z0-9_-]{20,}|gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,})\b",
    r"(?i)\bBearer\s+[a-z0-9._~+/=-]+",
    r"(?i)\b(?:api[_-]?key|password|access[_-]?token|client[_-]?secret)\s*['\"]?\s*[:=]\s*['\"]?[^\s,;'\"}]+",
    r"(?i)\b[a-z]:[\\/][^\s\"'<>]*",
    r"(?i)/(?:home|Users|mnt/[a-z]/Users)/[^\s\"'<>]*",
    r"\\\\[^\s\\]+\\[^\s\"'<>]+",
    r"(?i)https?://[^\s/@]+:[^\s/@]+@[^\s]+",
    r"(?i)https?://(?:localhost|127\.0\.0\.1|10(?:\.\d+){3}|192\.168(?:\.\d+){2}|[a-z0-9.-]+\.(?:internal|local|ts\.net))(?::\d+)?[^\s\"'<>]*",
    r"\beyJ[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\b",
)


def redact(value):
    if isinstance(value, str):
        for pattern in PATTERNS:
            value = re.sub(pattern, "[REDACTED]", value)
        return value
    if isinstance(value, list):
        return [redact(x) for x in value]
    if isinstance(value, dict):
        return {redact(k): redact(v) for k, v in value.items()
                if not re.search(r"(?i)password|secret|api.?key|access.?token|authorization|credential", k)}
    return value


def archive_batch(batch):
    batch.root.mkdir(parents=True, exist_ok=True)
    if batch.state_path.is_file():
        state = batch.status()
        rows = []
        for item in state["attempts"]:
            row = {k: item[k] for k in ("attempt_id", "problem", "route", "stage", "outcome",
                   "kind", "source", "parent", "input_versions", "source_fragment_sha256",
                   "task_type", "recovery_change", "reserved", "sent", "finished", "last_gate") if k in item}
            row["outcome"] = item.get("outcome")
            rows.append(row)
            path = batch.path / item["attempt_id"] / "receipt.json"
            if path.is_file():
                receipt = json.loads(path.read_bytes())
                identity_keys = ("attempt_id", "prompt_sha256", "dispatch_id", "batch_id", "config_sha256",
                                 "task_id", "route", "request_summary_sha256", "permit_id")
                if any(receipt.get(key) != item.get(key) for key in identity_keys):
                    row["receipt_status"] = "identity_mismatch"
                else:
                    metadata = receipt.get("response_metadata", {})
                    for key in ("phase_timing", "finish_reason", "usage", "http_status", "model",
                                "failure_kind", "terminal_state", "reasoning_chars", "content_chars",
                                "transport", "done_received", "request_id"):
                        value = receipt.get(key, metadata.get(key) if isinstance(metadata, dict) else None)
                        if value is not None:
                            row[key] = value
                if isinstance(receipt.get("candidate"), dict):
                    candidate = receipt["candidate"]
                    row["candidate"] = {k: candidate[k] for k in ("statement", "assumptions",
                        "proof_or_counterexample", "new_inference", "unresolved_gaps", "next_step", "kind") if k in candidate}
        report = {"batch_id": batch.id, "state": state["state"], "control": state["control"],
                  "deadline": state["deadline"], "gpt_stop": state["gpt_stop"], "usage": state["usage"],
                  "attempts": rows, "deferred": state.get("deferred", []),
                  "handoffs": state.get("handoffs", []), "pilot": state.get("pilot"),
                  "revoked_versions": state.get("revoked_versions", []),
                  "reconciliation": state.get("reconciliation", {}),
                  "collaboration": state.get("collaboration", {}),
                  "blocked_problems": state.get("blocked_problems", {})}
    else:
        report = {"batch_id": batch.id, "state": "no_state", "diagnostic": "No persisted batch state exists.",
                  "config_sha256": batch.config_hash, "dispatch_started": False}
    report = redact(report)
    lines = ["# Rethlas rerun report", "", f"Batch: {batch.id}", f"State: {report['state']}", "",
             "Candidates remain unapproved. Raw transport logs and credentials are excluded.", ""]
    for row in report.get("attempts", []):
        lines.append(f"- {row['attempt_id']}: {row['stage']} ({row.get('outcome', 'pending')})")
    files = {"report.json": (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode(),
             "RERUN_REPORT.md": redact("\n".join(lines)).encode()}
    sums = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items()))
    files["SHA256SUMS"] = sums.encode()
    target = batch.root / f"rethlas-gpt-step5-rerun-{batch.id}-{time.time_ns()}.zip"
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as out:
        for name, data in sorted(files.items()):
            out.writestr(name, data)
    with zipfile.ZipFile(target) as check:
        if check.testzip() is not None or any(check.read(k) != v for k, v in files.items()):
            raise ValueError("archive verification failed")
    return {"archive": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "state": report["state"], "verified": True}

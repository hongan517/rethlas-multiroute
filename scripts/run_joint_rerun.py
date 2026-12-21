"""Rethlas GPT/Step5 follow-up entry point. Dry-run and live share the coordinator."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rethlas_step5.bounded_process import BoundedProcess
from rethlas_step5.joint_quota import validate_hermes_monitor_sample
from rethlas_step5.joint_rerun import (Batch, NIGHT_REVIEW_TASK_TYPES, NotSent, instant, now_utc,
                                      read, read_case)
from rethlas_step5.modes import ModeGuard
from rethlas_step5.multiroute import GroupStore
from rethlas_step5.multiroute_evidence import EvidenceLibrary
from rethlas_step5.protocol import DEFAULT_STEP5_MAX_TOKENS, Step5Client, Step5TransportConfig


def clean_env():
    return {key: value for key, value in os.environ.items() if key.upper() not in {
        "OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "CODEX_API_BASE",
    }}


def quota_diagnostic(payload, bucket_id, now):
    """Interpret source-provided timestamps only. Never timestamp cached values as fresh."""
    if not isinstance(payload, dict) or not isinstance(payload.get("rateLimits"), dict):
        return {"status": "format_mismatch"}, {}
    limits = payload["rateLimits"]
    buckets = limits.get("buckets")
    if not isinstance(buckets, list):
        return {"status": "format_mismatch", "fields": sorted(limits)}, {}
    selected = [b for b in buckets if isinstance(b, dict) and b.get("limitId") == bucket_id]
    if len(selected) != 1:
        return {"status": "bucket_missing_or_ambiguous"}, {}
    bucket = selected[0]
    primary, weekly = bucket.get("primary"), bucket.get("secondary")
    if not isinstance(primary, dict) or primary.get("windowDurationMins") != 300:
        return {"status": "five_hour_window_missing"}, {}
    if not isinstance(weekly, dict) or weekly.get("windowDurationMins") != 10080:
        return {"status": "weekly_window_missing"}, {}
    observation = payload.get("observation")
    if not isinstance(observation, dict) or observation.get("source") != "codex_app_server":
        return {"status": "source_timestamp_missing", "fields": sorted(payload)}, {}
    try:
        observed = instant(observation["source_observed_at"])
        if not timedelta() <= now - observed <= timedelta(seconds=60):
            return {"status": "source_stale"}, {}
        sample = {"observed": observed.isoformat(), "remaining": primary["remainingPercent"],
                  "primary_reset": instant(primary["resetsAt"]).isoformat(),
                  "weekly_remaining": weekly["remainingPercent"],
                  "weekly_reset": instant(weekly["resetsAt"]).isoformat()}
        if (any(type(sample[k]) is not int or not 0 <= sample[k] <= 100
                for k in ("remaining", "weekly_remaining")) or
                not now < instant(sample["weekly_reset"]) <= now + timedelta(days=8) or
                not now < instant(sample["primary_reset"]) <= now + timedelta(hours=5, minutes=1)):
            return {"status": "window_invalid"}, {}
        if limits.get("ordinaryUsageAllowed") is False or sample["weekly_remaining"] == 0:
            return {"status": "quota_insufficient"}, {}
        if sample["remaining"] <= 20:
            return {"status": "quota_insufficient"}, sample
        return {"status": "ok"}, sample
    except (ValueError, KeyError, TypeError):
        return {"status": "format_mismatch"}, {}


def diagnose_quota(cfg, now=now_utc, batch_id=None):
    """Read-only probe. Output contains no raw output, credentials, or account identifiers."""
    try:
        command = [sys.executable, cfg["quota_script"], "--json"]
        if cfg.get("quota_probe_kind") == "pinned_app_server":
            if Path(cfg["quota_script"]).resolve() != (ROOT / "scripts/read_joint_quota.py").resolve():
                return {"status": "probe_binding_mismatch"}, {}
            command += ["--codex-exe", cfg["codex_exe"]]
        elif cfg.get("quota_probe_kind") == "hermes_monitor":
            script = Path(cfg["quota_script"])
            if script.resolve() != (ROOT / "scripts/hermes_quota_monitor.py").resolve():
                return {"status": "probe_binding_mismatch"}, {}
            expected_script_hash = cfg.get("artifact_sha256", {}).get("quota_script")
            if not expected_script_hash or hashlib.sha256(script.read_bytes()).hexdigest() != expected_script_hash:
                return {"status": "probe_binding_mismatch"}, {}
            if not batch_id:
                return {"status": "batch_id_missing"}, {}
            command += ["--codex-exe", cfg["codex_exe"], "--batch-id", batch_id]
        result = subprocess.run(command,
                                capture_output=True, timeout=20, env=clean_env(), check=False)
    except subprocess.TimeoutExpired:
        return {"status": "script_timeout"}, {}
    except (OSError, KeyError, subprocess.SubprocessError):
        return {"status": "script_unavailable"}, {}
    if result.returncode:
        return {"status": "script_failed", "exit_code": result.returncode}, {}
    try:
        payload = json.loads(result.stdout)
    except (ValueError, UnicodeError):
        return {"status": "format_mismatch"}, {}
    if cfg.get("quota_probe_kind") == "hermes_monitor":
        if not isinstance(payload, dict):
            return {"status": "format_mismatch"}, {}
        if payload.get("read_status") == "ok":
            expected_hash = cfg.get("artifact_sha256", {}).get("codex_exe")
            if not expected_hash or payload.get("codex_exe_sha256") != expected_hash:
                return {"status": "artifact_binding_mismatch"}, {}
        return validate_hermes_monitor_sample(payload, batch_id, now())
    if cfg.get("quota_probe_kind") == "pinned_app_server":
        if not isinstance(payload, dict):
            return {"status": "format_mismatch"}, {}
        known_errors = {"executable_unavailable", "app_server_launch_failed", "rpc_rejected",
                        "rpc_timeout", "state_database_access_denied", "state_database_error",
                        "permission_denied", "app_server_closed", "format_mismatch"}
        probe = payload.get("probe_status")
        if isinstance(probe, str) and probe in known_errors:
            diagnostic = {"status": probe}
            if payload.get("stage") in ("initialize", "rate_limits_read"):
                diagnostic["stage"] = payload["stage"]
            return diagnostic, {}
        if probe != "response_received":
            return {"status": "format_mismatch"}, {}
        diagnostic, sample = quota_diagnostic(payload, cfg.get("quota_bucket"), now())
        # Display unverified receipt values separately from a usable dispatch sample.
        # No source measurement time is defined by this helper.
        if diagnostic["status"] == "source_timestamp_missing":
            diagnostic["unverified_limits"] = payload["rateLimits"]
            diagnostic["received_at"] = payload.get("received_at")
        return diagnostic, sample
    return quota_diagnostic(payload, cfg.get("quota_bucket"), now())


class Live:
    def __init__(self, cfg, batch=None):
        self.cfg = cfg["local"]
        self.batch = batch
        self.sample = {}
        self.last_diagnostic = {}
        self.refresh = 0.0

    def observe(self):
        if self.cfg.get("quota_probe_kind") != "hermes_monitor" and time.monotonic() < self.refresh:
            return self.sample
        batch_id = self.batch.id if self.batch is not None else self.cfg.get("quota_batch_id")
        self.last_diagnostic, self.sample = diagnose_quota(self.cfg, batch_id=batch_id)
        if self.cfg.get("quota_probe_kind") != "hermes_monitor":
            self.refresh = time.monotonic() + 20
        return self.sample

    def authenticated(self):
        try:
            output = subprocess.run([self.cfg["codex_exe"], "login", "status"], env=clean_env(),
                                    capture_output=True, timeout=8, check=True)
            return b"logged in using chatgpt" in (output.stdout + output.stderr).lower()
        except (OSError, subprocess.SubprocessError):
            return False

    def snapshot(self, problem, route):
        location = self.cfg.get("approval_stores", {}).get(problem)
        if location is None:
            return []
        store = GroupStore.open(Path(location["directory"]))
        if store.read_group()["problem_id"] != problem:
            raise ValueError("approval store problem differs from current problem")
        library = EvidenceLibrary(store, approval_key=Path(location["key_file"]).read_bytes(),
                                  independent_reviewers=location["independent_reviewers"])
        return library.snapshot_for_route(location["routes"][route])["approved"]

    def gpt(self, row, deadline, prompt, run):
        if not self.cfg["codex_cutoff_attested"] or not self.authenticated():
            self.batch.block_unsent(row, "authentication_or_attestation_unavailable")
            raise NotSent("ChatGPT authorization or deadline enforcement is unavailable")
        # Login can be slow. Recheck control, the effective deadline and quota
        # after it completes, immediately before the process launch.
        if self.batch is None:
            raise NotSent("missing dispatch gate")
        deadline = min(deadline, self.batch.final_gate(row, self.observe()))
        control = self.batch.status()["control"]
        launch_limit = min(instant(self.batch.config["gpt_no_new_tasks"]), deadline - timedelta(minutes=30))
        if control != "run" or self.batch.clock() >= launch_limit:
            self.batch.cancel_before_launch(row, "control_or_gpt_stop_before_launch")
            raise NotSent("GPT launch stopped")
        remaining = (deadline - self.batch.clock()).total_seconds()
        if remaining <= 1:
            raise TimeoutError("GPT deadline has elapsed")
        process = BoundedProcess(
            [self.cfg["codex_exe"], "-a", "never", "--disable", "shell_tool", "--disable", "multi_agent",
             "--disable", "multi_agent_v2", "-c", 'web_search="disabled"', "-c", 'model_provider="openai"',
             "-c", "mcp_servers={}", "exec", "--skip-git-repo-check", "--ignore-user-config",
             "--ephemeral", "--sandbox", "read-only",
             "--json", "-"], cwd=run, env=clean_env(),
        ).start()
        if row.get("task_type") == "pilot_b_independent" or row.get("task_type") in NIGHT_REVIEW_TASK_TYPES:
            (run / "prompt-stdin.txt").write_bytes(prompt.encode("utf-8"))
        stdout, stderr = process.communicate(input=prompt.encode("utf-8"), timeout=min(remaining, 480))
        if process.returncode is None:
            process.terminate()
            raise RuntimeError("Codex process did not report an exit status")
        result = subprocess.CompletedProcess(process.command, process.returncode, stdout, stderr)
        (run / "codex-events.jsonl").write_bytes(result.stdout)
        if result.returncode != 0:
            raise RuntimeError("Codex ended without a trustworthy terminal receipt")
        events = [json.loads(line) for line in result.stdout.splitlines()]
        done = [e for e in events if e.get("type") == "turn.completed"]
        outputs = [e["item"]["text"] for e in events if e.get("type") == "item.completed"
                   and e.get("item", {}).get("type") == "agent_message"]
        if len(done) != 1 or not outputs:
            raise RuntimeError("Codex terminal response missing")
        return {"content": outputs[-1], "metadata": {
            "thread_id": next((e.get("thread_id") for e in events if e.get("type") == "thread.started"), None),
            "model": None, "usage": done[0].get("usage"), "physical_requests": None}}

    def step5(self, row, deadline):
        if self.batch is None:
            raise NotSent("missing dispatch gate")
        transport = Step5TransportConfig.from_mapping(self.batch.transport_budget)
        remaining = (deadline - self.batch.clock()).total_seconds()
        available_total = max(0.0, remaining - transport.cleanup_timeout_seconds)
        if available_total < transport.minimum_dispatch_seconds:
            self.batch.block_unsent(row, "insufficient_transport_time")
            raise NotSent("too little time for the Step5 transport")
        client = Step5Client(
            Path(self.cfg["step5_script"]),
            transport_config=transport,
            hard_deadline=deadline,
            clock=self.batch.clock,
            hard_deadline_monotonic=time.monotonic() + remaining,
            guard=ModeGuard("explore", step5_enabled=True),
            bounded_process=True,
        )
        batch = self.batch

        class GatedClient:
            def request(self, messages, max_tokens=DEFAULT_STEP5_MAX_TOKENS):
                if batch is None:
                    raise NotSent("missing dispatch gate")
                effective_deadline = batch.final_gate(row, {})
                if effective_deadline < client.hard_deadline:
                    client.hard_deadline = effective_deadline
                    monotonic_deadline = time.monotonic() + (effective_deadline - batch.clock()).total_seconds()
                    client.hard_deadline_monotonic = (
                        min(client.hard_deadline_monotonic, monotonic_deadline)
                        if client.hard_deadline_monotonic is not None
                        else monotonic_deadline
                    )
                return client.request(messages, max_tokens)

        return GatedClient()


def synthetic(batch):
    """Public, deterministic transport objects. All state is written by Batch."""
    scenario = os.environ.get("RETHLAS_SYNTHETIC_SCENARIO", "success")
    if scenario not in {"success", "a-failure"}:
        raise ValueError("unknown synthetic scenario")

    def answer(prompt, route):
        packet = json.loads(prompt.split("\n", 1)[1])
        subsequent = "pending_other_route" in packet or "own_previous_candidate" in packet
        if packet.get("task_type") == "pilot_c_cross_check":
            return {"branch": route, "current_conclusion": "partial", "statement": "Synthetic endpoint check",
                    "assumptions": ["synthetic hypothesis"],
                    "proof_or_counterexample": "Public synthetic cross-check.",
                    "new_inference": "Checked the synthetic GPT endpoint condition",
                    "dependencies": [], "unresolved_gaps": ["synthetic endpoint difference remains"],
                    "next_step": "control the endpoint difference", "kind": "conditional_reduction",
                    "handoff_decision": "adopt", "handoff_location": "new_inference",
                    "gap_id": "synthetic-endpoint-gap", "gap_version": "v1", "premise_version": "p1"}
        return {"branch": route, "current_conclusion": "partial", "statement": "Synthetic estimate",
                "assumptions": ["synthetic hypothesis"],
                "proof_or_counterexample": "Public synthetic derivation.",
                "new_inference": "Applied the pending synthetic estimate" if subsequent else "Initial synthetic inequality",
                "dependencies": [], "unresolved_gaps": [] if subsequent else ["prove the synthetic bound"],
                "next_step": "none" if subsequent else "derive the bound", "kind": "local_lemma"}

    def gpt(row, deadline, prompt, run):
        return {"content": json.dumps(answer(prompt, "gpt")), "metadata": {"model": "fake-gpt"}}

    class Step5:
        def request(self, messages, max_tokens):
            if scenario == "a-failure":
                return {"ok": False, "http_status": 200, "model": "step-5", "finish_reason": "stop",
                        "error": "synthetic empty stream", "transport": "sse",
                        "usage": {"completion_tokens": 0}, "reasoning_chars": 0, "content_chars": 0}
            return {"ok": True, "http_status": 200, "model": "step-5", "finish_reason": "stop",
                    "content": json.dumps(answer(messages[-1]["content"], "step5"))}

    def quota():
        now = batch.clock()
        return {"observed": now.isoformat(), "primary_reset": (now + timedelta(hours=1)).isoformat(),
                "weekly_reset": batch.config["hard_dispatch_stop"], "remaining": 80, "weekly_remaining": 60}

    return quota, {"gpt": gpt, "step5": lambda row, deadline: Step5(), "observe_quota": quota}


def resolve_step5_core(adapter_path):
    """Resolve the one shared core loaded by the production adapter."""
    adapter = Path(adapter_path).resolve()
    text = adapter.read_text(encoding="utf-8-sig")
    directive = ". (Join-Path (Split-Path $PSScriptRoot -Parent) 'scripts/step5_request_core.ps1')"
    if text.count(directive) != 1:
        raise ValueError("production adapter does not load the pinned shared core")
    return adapter.parent.parent / "scripts" / "step5_request_core.ps1"


def validate_step5_binding(cfg):
    """Return deployment blockers and the actual adapter/core binding evidence."""
    reasons = []
    evidence = {}
    adapter = Path(cfg["step5_script"]).resolve() if cfg.get("step5_script") else None
    core = None
    try:
        if adapter is None or not adapter.is_file():
            raise ValueError("step5_script unavailable")
        core = resolve_step5_core(adapter)
        configured_core = Path(cfg.get("step5_core_script", "")).resolve() if cfg.get("step5_core_script") else None
        if configured_core != core:
            reasons.append("step5_core_script binding mismatch")
        for key, path in (("step5_script", adapter), ("step5_core_script", core)):
            if not path.is_file():
                reasons.append(f"{key} unavailable")
            elif cfg.get("artifact_sha256", {}).get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
                reasons.append(f"{key} binding mismatch")
        evidence = {"step5_script": str(adapter), "step5_core_script": str(core),
                    "step5_script_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest() if adapter.is_file() else None,
                    "step5_core_script_sha256": hashlib.sha256(core.read_bytes()).hexdigest() if core.is_file() else None}
    except (OSError, ValueError, TypeError) as exc:
        reasons.append(f"step5_deployment_binding_invalid:{type(exc).__name__}")
    return reasons, evidence


def preflight(batch, *, live=False, observe=False):
    reasons = []
    engineering_ready = False
    quota_status = "not_observed"
    waiting_quota = False
    dispatch_ready = False
    step5_binding = {}
    zero_gpt = batch.p0_three and batch.gpt_limit == 0
    for case in batch.cases.values():
        try:
            read_case(batch.config_path, case)
        except (OSError, ValueError, KeyError) as exc:
            reasons.append(f"{case['id']}: {type(exc).__name__}")
    for source in (ROOT, batch.config_path.parent):
        if batch.root.is_relative_to(source) or source.is_relative_to(batch.root):
            reasons.append("batch output overlaps source files")
    if not batch.root.parent.is_dir() or not os.access(batch.root.parent, os.W_OK):
        reasons.append("batch output parent is unavailable")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True)
    head = revision.stdout.strip()
    config_sha = hashlib.sha256(batch.config_path.read_bytes()).hexdigest()
    cfg = batch.config.get("local", {})
    if live:
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True,
                               capture_output=True, check=True)
        if dirty.stdout.strip():
            reasons.append("release checkout is dirty")
        if cfg.get("commit") != head:
            reasons.append("release commit mismatch")
        if not all(cfg.get(key) is True for key in ("rerun_ready", "codex_cutoff_attested", "step5_wrapper_attested")):
            reasons.append("joint release, bounded Codex, or one-send Step5 approval is missing")
        if batch.clock() >= instant(batch.status()["deadline"]):
            reasons.append("batch expired")
        try:
            receipt = read(Path(cfg["release_receipt"]))
            if (receipt.get("head") != head or receipt.get("offline_acceptance") != "passed"
                    or receipt.get("rerun_ready") is not True
                    or receipt.get("config_sha256") != config_sha
                    or receipt.get("artifact_sha256") != cfg.get("artifact_sha256")):
                reasons.append("verified release receipt does not authorize dispatch")
        except (OSError, ValueError, KeyError, TypeError):
            reasons.append("verified release receipt unavailable")
        binding_reasons, step5_binding = validate_step5_binding(cfg)
        reasons.extend(binding_reasons)
        for key in ("codex_exe", "quota_script"):
            path = Path(cfg[key]) if cfg.get(key) else None
            if not path or not path.is_file():
                reasons.append(f"{key} unavailable")
            elif cfg.get("artifact_sha256", {}).get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
                reasons.append(f"{key} binding mismatch")
        engineering_ready = not reasons
        quota_status = "not_observed_engineering_blocked" if reasons else "not_observed"
        waiting_quota = False
        dispatch_ready = False
        if observe and not reasons:
            if zero_gpt:
                quota_status = "not_required_zero_gpt"
                waiting_quota = False
                dispatch_ready = False
            else:
                channel = Live(batch.config, batch)
                if not channel.authenticated():
                    if batch.night_review:
                        waiting_quota = True
                    else:
                        reasons.append("ChatGPT login not verified")
                    quota_status = "auth_unavailable"
                else:
                    sample = channel.observe()
                    diagnostic = channel.last_diagnostic
                    diagnostic_status = diagnostic.get("status")
                    diagnostic_reason = diagnostic.get("reason")
                    night_quota_wait = batch.night_review and diagnostic_status != "ok"
                    if not sample:
                        if night_quota_wait:
                            waiting_quota = True
                        else:
                            reasons.append("quota source returned no trustworthy snapshot")
                        quota_status = diagnostic_status or "source_unavailable"
                    elif diagnostic_status == "quota_insufficient" and diagnostic_reason == "ordinary_usage_forbidden":
                        if night_quota_wait:
                            waiting_quota = True
                        else:
                            reasons.append("ordinary usage is forbidden by the quota source")
                        quota_status = "weekly_quota_unavailable"
                    elif diagnostic_status == "quota_insufficient" and diagnostic_reason == "weekly_exhausted":
                        if night_quota_wait:
                            waiting_quota = True
                        else:
                            reasons.append("weekly quota is exhausted")
                        quota_status = "weekly_quota_unavailable"
                    elif sample["weekly_remaining"] <= 0 or instant(sample["weekly_reset"]) <= batch.clock():
                        if batch.night_review:
                            waiting_quota = True
                        else:
                            reasons.append("weekly window unavailable")
                        quota_status = "weekly_unavailable"
                    else:
                        quota_status = diagnostic_status or ("ok" if sample["remaining"] > 20 else "quota_insufficient")
                        waiting_quota = quota_status == "quota_insufficient" or (batch.night_review and diagnostic_status != "ok")
                        dispatch_ready = quota_status == "ok"
        elif not observe:
            reasons.append("live authorization and quota not observed")
            quota_status = "not_observed"
    if not live:
        engineering_ready = not reasons
    if any(a["stage"] in ("sending", "unknown") for a in batch.status()["attempts"]):
        # Existing runs are allowed to enter the driver to reconcile durable receipts.
        pending = True
    else:
        pending = False
    capacity = batch.review_joint_capacity()
    if not capacity["ready_for_joint_dispatch"]:
        dispatch_ready = False
        if live and not pending:
            reasons.extend(capacity["blockers"])
    step5_ready = engineering_ready and capacity["ready_for_joint_dispatch"] and batch.clock() < instant(batch.status()["deadline"])
    gpt_ready = step5_ready and dispatch_ready
    return {"ready": not reasons, "blockers": reasons, "head": head, "python": sys.executable,
            "deadline": batch.status()["deadline"], "pending_reconciliation": pending,
            "batch_exists": batch.state_path.is_file(),
            "config_sha256": config_sha, "engineering_ready": engineering_ready,
            "quota_status": quota_status, "waiting_quota": waiting_quota,
            "dispatch_ready": dispatch_ready, "step5_ready": step5_ready, "gpt_ready": gpt_ready,
            "capacity": capacity,
            "step5_binding": step5_binding if live else None}


def archive(batch):
    from rethlas_step5.joint_archive import archive_batch
    return archive_batch(batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("preflight", "diagnose-quota", "dry-run", "start", "status", "pause", "resume",
                                             "stop", "archive", "adopt-release", "reset-step5-circuit"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--live", action="store_true", help="explicitly authorize live start/resume")
    parser.add_argument("--observe-quota", action="store_true", help="read-only live preflight")
    parser.add_argument("--new-receipt", type=Path, help="new release receipt for adopt-release")
    parser.add_argument("--expected-old-config-sha256", help="canonical hash of the existing batch config")
    parser.add_argument("--reason", help="audited reason for a release adoption or circuit reset")
    parser.add_argument("--evidence", action="append", default=[], help="evidence path for a circuit reset")
    args = parser.parse_args()
    is_live = args.live
    if args.operation == "dry-run" and is_live:
        parser.error("dry-run never takes --live")
    if args.operation == "start" and not is_live:
        parser.error("use dry-run or give explicit --live")
    if args.operation in ("adopt-release", "reset-step5-circuit") and not is_live:
        parser.error("administrative batch changes require --live")
    if args.operation == "adopt-release" and (not args.new_receipt or not args.expected_old_config_sha256):
        parser.error("adopt-release requires --new-receipt and --expected-old-config-sha256")
    if args.operation in ("adopt-release", "reset-step5-circuit") and not args.reason:
        parser.error("this operation requires --reason")
    if args.operation == "reset-step5-circuit" and not args.evidence:
        parser.error("reset-step5-circuit requires at least one --evidence path")
    cfg = read(args.config)
    clock = now_utc if is_live else lambda: instant(cfg["hard_dispatch_stop"]) - timedelta(hours=2)
    batch = Batch(args.config, args.root, args.batch_id, "live" if is_live else "dry", clock)
    code = 0
    if args.operation == "diagnose-quota":
        diagnostic, _ = diagnose_quota(cfg.get("local", {}), batch_id=args.batch_id)
        result = {**diagnostic, "dispatch_unlocked": diagnostic["status"] == "ok"}
        code = 0 if diagnostic["status"] == "ok" else 2
    elif args.operation == "status":
        result = batch.status()
        result["batch_exists"] = batch.state_path.is_file()
    elif args.operation in ("pause", "stop"):
        result = batch.control(args.operation)
    elif args.operation == "adopt-release":
        result = batch.adopt_release(args.config, args.new_receipt,
                                     args.expected_old_config_sha256, args.reason)
    elif args.operation == "reset-step5-circuit":
        result = batch.reset_step5_circuit(args.reason, args.evidence)
    elif args.operation == "archive":
        result = archive(batch)
    elif args.operation == "preflight":
        result = preflight(batch, live=is_live, observe=args.observe_quota)
        code = 0 if result["ready"] else 2
    else:
        result = preflight(batch, live=is_live, observe=is_live)
        if not result["ready"]:
            code = 2
        else:
            if args.operation == "resume" and not batch.state_path.is_file():
                raise ValueError("resume requires an existing batch")
            if args.operation == "resume":
                batch.control("run")
            if is_live:
                client = Live(batch.config, batch)
                batch.approved_snapshot = client.snapshot
                result = batch.run(client.observe, {"gpt": client.gpt, "step5": client.step5,
                                                  "managed_gate": True}, wait_quota=True)
            else:
                result = batch.run(*synthetic(batch))
            if batch.pilot_plan is not None and result.get("pilot", {}).get("stage") in {"complete", "a_complete"}:
                result["archive"] = archive(batch)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

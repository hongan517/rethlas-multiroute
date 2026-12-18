from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .modes import ModeGuard
from .paths import confine_path, validate_path_component
from .protocol import Step5Client, WorkerClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SHA256 = re.compile(r"[0-9a-f]{64}")
_STEP5_PROBE_MODEL = "step-5"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rethlas Step 5 local orchestrator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    acceptance = subparsers.add_parser("acceptance-zero-gpt", help="Run the zero-GPT Rethlas acceptance test")
    acceptance.add_argument("--plan", required=True, help="Path to the zero-GPT test plan JSON")
    acceptance.add_argument("--mode", choices=("strict", "explore", "replay"), default="strict")

    replay = subparsers.add_parser("replay-history", help="Replay historical artifacts read-only into an offline recovery view")
    replay.add_argument("--config", required=True, help="Path to the offline replay configuration JSON")
    replay.add_argument("--output", required=True, help="New output directory under offline_runs")

    prepare = subparsers.add_parser("prepare-offline", help="Build local subproblem packs, review queue, and recovery previews")
    prepare.add_argument("--history-index", required=True, help="Path to a replay history_index.json")
    prepare.add_argument("--output", required=True, help="New output directory under offline_runs")

    auto = subparsers.add_parser("auto", help="Run the GPT + Step 5 closed-loop public test")
    auto.add_argument("--plan", required=True, help="Path to the auto test plan JSON")
    auto.add_argument("--resume", action="store_true", help="Resume the run_id declared in the plan")
    auto.add_argument(
        "--mode",
        choices=("strict", "explore", "replay"),
        default="strict",
        help="External-action policy; strict preserves the legacy entry point",
    )

    batch = subparsers.add_parser("batch", help="Run an ordered quota-aware lemma batch")
    batch.add_argument("--config", required=True, help="Path to the batch configuration JSON")
    batch.add_argument(
        "--mode",
        choices=("strict", "explore", "replay"),
        default=None,
        help="External-action policy; defaults to the batch configuration mode or strict",
    )

    probe = subparsers.add_parser("probe-step5", help="Call Step 5 with a tiny public prompt")
    probe.add_argument("--mode", choices=("strict", "explore", "replay"), default="strict")
    check_mcp = subparsers.add_parser("check-mcp", help="Start the WSL worker and list real MCP tools")
    check_mcp.add_argument("--mode", choices=("strict", "explore", "replay"), default="strict")

    status = subparsers.add_parser("status", help="Show a persisted problem state")
    status.add_argument("--problem-id")
    status.add_argument("--state", help="Explicit state.json path")

    pause = subparsers.add_parser("pause", help="Request a graceful pause after the current call")
    pause.add_argument("--state", required=True, help="Explicit state.json path")

    rollback = subparsers.add_parser("rollback-verified", help="Move a verified blueprint to a timestamped backup")
    rollback.add_argument("--problem-id", required=True)

    reconcile = subparsers.add_parser("reconcile-verification", help="Attach a recovered verification report to a failed task")
    reconcile.add_argument("--state", required=True, help="Explicit state.json path")
    reconcile.add_argument("--task-id", required=True, help="Failed verification task id")
    reconcile.add_argument("--report", required=True, help="Recovered verification JSON path")

    return parser


def _probe_step5(mode: str = "strict") -> dict[str, Any]:
    guard = ModeGuard(mode)
    guard.authorize("step5_request", "draft")
    client = Step5Client(PROJECT_ROOT / "step5_request.ps1", timeout_seconds=180, guard=guard)
    result = client.request(
        [{"role": "user", "content": "Answer with exactly STEP5_API_OK and nothing else."}],
        max_tokens=512,
    )
    if result.get("ok") is not True:
        raise RuntimeError(f"Step 5 API failed: HTTP {result.get('http_status')} {result.get('error', '')}")
    http_status = result.get("http_status")
    if type(http_status) is not int or http_status != 200:
        raise RuntimeError(f"Step 5 API probe returned invalid HTTP status: {http_status!r}")
    if result.get("model") != _STEP5_PROBE_MODEL:
        raise RuntimeError(f"Step 5 API probe returned invalid model: {result.get('model')!r}")
    if result.get("finish_reason") != "stop":
        raise RuntimeError(f"Step 5 API probe returned invalid finish_reason: {result.get('finish_reason')!r}")
    content = result.get("content")
    if not isinstance(content, str) or content != "STEP5_API_OK":
        raise RuntimeError("Step 5 API probe returned invalid content")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = PROJECT_ROOT / "runs" / f"step5_probe_{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["saved_to"] = str(path)
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "acceptance-zero-gpt":
        from .acceptance import run_zero_gpt_acceptance

        report = run_zero_gpt_acceptance(PROJECT_ROOT, Path(args.plan), mode=args.mode)
        print(json.dumps({"status": report["status"], "run_dir": report["run_dir"]}, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "completed" else 1
    if args.command == "replay-history":
        from .history import replay_history

        config_path = Path(args.config)
        output_path = Path(args.output)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path
        config = json.loads(config_path.read_text(encoding="utf-8"))
        report = replay_history(PROJECT_ROOT, config, output_path)
        print(json.dumps({
            "status": report["status"],
            "output_dir": report["output_dir"],
            "problem_count": report["problem_count"],
            "missing_source_count": report["missing_source_count"],
        }, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "completed" else 1
    if args.command == "prepare-offline":
        from .offline_pipeline import build_offline_previews

        history_index_path = Path(args.history_index)
        output_path = Path(args.output)
        if not history_index_path.is_absolute():
            history_index_path = PROJECT_ROOT / history_index_path
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path
        report = build_offline_previews(PROJECT_ROOT, history_index_path, output_path)
        print(json.dumps({
            "status": report["status"],
            "output_dir": str(output_path),
            "problem_count": report["problem_count"],
            "queue_summary": report["queue_summary"],
            "external_actions": report["external_actions"],
        }, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "completed" else 1
    if args.command == "auto":
        from .auto import run_auto

        report = run_auto(PROJECT_ROOT, Path(args.plan), resume=args.resume, mode=args.mode)
        print(json.dumps({"status": report["status"], "run_dir": report["run_dir"], "error": report.get("error")}, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "completed" else 1
    if args.command == "batch":
        from .batch import run_batch

        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        report = run_batch(config, mode=args.mode)
        print(json.dumps({
            "status": report["status"],
            "entries": report["entries"],
            "stopped_before": report.get("stopped_before"),
            "quota_events": len(report["quota_events"]),
        }, ensure_ascii=False, indent=2))
        return 0 if report["status"] in {"completed", "completed_selected"} else 2
    if args.command == "probe-step5":
        try:
            result = _probe_step5(mode=args.mode)
        except RuntimeError as exc:
            print(json.dumps({"status": "step5_api_failed", "error": str(exc)}, ensure_ascii=False))
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "check-mcp":
        guard = ModeGuard(args.mode)
        guard.authorize("worker_process", "probe")
        with WorkerClient(guard=guard) as worker:
            print(json.dumps(worker.ready, ensure_ascii=False, indent=2))
        return 0
    if args.command == "pause":
        from .ledger import Ledger

        ledger = Ledger.load(Path(args.state))
        ledger.request_pause()
        print(json.dumps({"status": "pause_requested", "state": args.state}, ensure_ascii=False))
        return 0
    if args.command == "rollback-verified":
        try:
            problem_id = validate_path_component(args.problem_id, "problem_id")
        except ValueError:
            print(json.dumps({"status": "invalid_problem_id"}, ensure_ascii=False))
            return 2
        from .runtime_config import configured_path

        root = Path(configured_path("RETHLAS_VERIFIED_RESULTS_ROOT"))
        verified = root / problem_id / "blueprint_verified.md"
        if not verified.is_file():
            print(json.dumps({"status": "not_found", "path": str(verified)}, ensure_ascii=False))
            return 1
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = verified.with_name(f"blueprint_verified.md.rolled-back-{stamp}")
        verified.replace(backup)
        print(json.dumps({"status": "rolled_back", "backup": str(backup)}, ensure_ascii=False))
        return 0
    if args.command == "reconcile-verification":
        from .ledger import Ledger

        ledger = Ledger.load(Path(args.state))
        task = next((item for item in ledger.state["gpt_tasks"] if item["task_id"] == args.task_id), None)
        if task is None or task.get("status") != "failed" or not str(task.get("kind", "")).startswith("verify_"):
            print(json.dumps({"status": "invalid_task", "task_id": args.task_id}, ensure_ascii=False))
            return 2
        report_path = Path(args.report)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            print(json.dumps({"status": "invalid_report", "path": str(report_path)}, ensure_ascii=False))
            return 2
        http_status = report.get("http_status")
        if type(http_status) is not int or http_status != 200 or not isinstance(report.get("report"), dict):
            print(json.dumps({"status": "invalid_report_http_status", "http_status": http_status}, ensure_ascii=False))
            return 2
        supported_kinds = {"verify_negative_control", "verify_actual", "verify_actual_retry"}
        if task["kind"] not in supported_kinds:
            print(json.dumps({"status": "unsupported_task_kind", "kind": task["kind"]}, ensure_ascii=False))
            return 2
        metadata = task.get("metadata")
        label = str(metadata.get("label", "")).strip() if isinstance(metadata, dict) else ""
        try:
            validate_path_component(label, "verification label")
        except ValueError:
            print(json.dumps({"status": "invalid_label", "label": label}, ensure_ascii=False))
            return 2
        destination = Path(args.state).parent / "verification_reports" / f"{label}.json"
        if not isinstance(metadata, dict):
            print(json.dumps({"status": "invalid_task_identity", "task_id": args.task_id}, ensure_ascii=False))
            return 2
        for field in ("proof_sha256", "statement_sha256"):
            raw_hash = report.get(field)
            task_hash = metadata.get(field)
            if (
                not isinstance(raw_hash, str)
                or _SHA256.fullmatch(raw_hash) is None
                or raw_hash != task_hash
            ):
                print(json.dumps({"status": "invalid_report_identity", "field": field}, ensure_ascii=False))
                return 2
        destination.parent.mkdir(parents=True, exist_ok=True)
        wrapped = {
            "http_status": http_status,
            "statement_sha256": report["statement_sha256"],
            "proof_sha256": report["proof_sha256"],
            "report": report["report"],
        }
        destination.write_text(json.dumps(wrapped, ensure_ascii=False, indent=2), encoding="utf-8")
        ledger.complete_gpt(args.task_id, {"report_path": str(destination), "reconciled_from_report": str(report_path), "http_status": http_status})
        print(json.dumps({"status": "reconciled", "task_id": args.task_id, "report": str(destination)}, ensure_ascii=False))
        return 0
    if args.command == "status":
        if args.state:
            path = Path(args.state)
        elif args.problem_id:
            try:
                problem_id = validate_path_component(args.problem_id, "problem_id")
                path = confine_path(
                    PROJECT_ROOT / "state" / f"{problem_id}.json",
                    PROJECT_ROOT / "state",
                    field="status state path",
                )
            except ValueError:
                print(json.dumps({"status": "invalid_problem_id"}, ensure_ascii=False))
                return 2
        else:
            print(json.dumps({"status": "missing_argument", "message": "provide --state or --problem-id"}, ensure_ascii=False))
            return 2
        if not path.is_file():
            print(json.dumps({"status": "not_found", "path": str(path)}, ensure_ascii=False))
            return 1
        state = json.loads(path.read_text(encoding="utf-8"))
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return 0
    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from .ledger import Ledger
from .modes import ModeGuard
from .paths import validate_path_component
from .protocol import Step5Client, WorkerClient, validate_reasoning_response
from .runner import Step5Runner


class AcceptanceError(RuntimeError):
    pass


def flatten_memory_results(payload: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    flattened: Dict[str, List[Dict[str, Any]]] = {}
    for channel, bucket in (payload.get("results_by_channel") or {}).items():
        items = []
        for ranked in bucket.get("results", []):
            item = ranked.get("item")
            if isinstance(item, dict):
                items.append(item)
        flattened[channel] = items
    return flattened


def strict_verification_pass(payload: Dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    status = payload.get("http_status")
    if type(status) is not int or status != 200:
        return False
    report = payload.get("report", payload)
    if not isinstance(report, dict) or report.get("verdict") != "correct":
        return False
    verification_report = report.get("verification_report")
    if not isinstance(verification_report, dict):
        return False
    for key in ("critical_errors", "gaps"):
        if key not in verification_report or not isinstance(verification_report[key], list) or verification_report[key]:
            return False
    return True


def strict_negative_control_rejection(payload: Dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    status = payload.get("http_status")
    if type(status) is not int or status != 200:
        return False
    report = payload.get("report")
    if not isinstance(report, dict) or report.get("verdict") != "wrong":
        return False
    details = report.get("verification_report")
    if not isinstance(details, dict):
        return False
    errors = details.get("critical_errors")
    gaps = details.get("gaps")
    if not isinstance(errors, list) or not isinstance(gaps, list):
        return False
    findings = errors + gaps
    if any(not isinstance(item, str) for item in findings):
        return False
    return any(item.strip() for item in findings)


def validate_draft_response(payload: Dict[str, Any]) -> Dict[str, Any]:
    validate_reasoning_response(payload)
    markdown = payload.get("blueprint_markdown")
    if not isinstance(markdown, str) or not markdown.strip():
        raise ValueError("blueprint_markdown must be non-empty text")
    if "## statement" not in markdown or "## proof" not in markdown:
        raise ValueError("blueprint_markdown must contain ## statement and ## proof sections")
    return payload


class MemoryStore:
    def __init__(
        self,
        worker: WorkerClient,
        ledger: Ledger,
        problem_id: str,
        *,
        run_id: str | None = None,
        resume: bool = False,
    ) -> None:
        self.worker = worker
        self.ledger = ledger
        self.problem_id = problem_id
        self.run_id = validate_path_component(run_id, "run_id") if run_id is not None else None
        self.resume = bool(resume)

    def call(self, tool: str, **arguments: Any) -> Dict[str, Any]:
        arguments = {"problem_id": self.problem_id, **arguments}
        if self.run_id is None:
            result = self.worker.memory_tool(self.problem_id, tool, arguments)
        else:
            result = self.worker.memory_tool(
                self.problem_id,
                tool,
                arguments,
                run_id=self.run_id,
                resume=self.resume if tool == "memory_init" else False,
            )
        self.ledger.record_mcp(tool, arguments, result)
        return result

    def init(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("memory_init", meta=meta)

    def append(self, channel: str, record: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("memory_append", channel=channel, record=record)

    def search(
        self,
        query: str,
        channels: List[str] | None = None,
        limit_per_channel: int = 20,
    ) -> Dict[str, Any]:
        return self.call(
            "memory_search",
            query=query,
            channels=channels,
            limit_per_channel=limit_per_channel,
        )

    def branch(self, branch_id: str, state: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("branch_update", branch_id=branch_id, state=state)


def _json_contract(extra: str = "") -> str:
    return (
        "Return only one JSON object with exactly these fields:\n"
        "{\n"
        '  "branch": string,\n'
        '  "current_conclusion": string,\n'
        '  "proof_or_counterexample": string,\n'
        '  "dependencies": string[],\n'
        '  "unresolved_gaps": string[],\n'
        '  "next_step": string'
        + (" ,\n  \"blueprint_markdown\": string" if extra else "")
        + "\n}\n"
        "Do not wrap the JSON in markdown fences. Do not omit any field. "
        "Use an empty array for dependencies or unresolved_gaps only when genuinely empty."
    )


def _references_text(problem: Dict[str, Any]) -> str:
    if not problem.get("references"):
        return "No reference files were supplied."
    sections = []
    for ref in problem["references"]:
        sections.append(f"[REFERENCE {ref['path']}]\n{ref['content']}")
    return "\n\n".join(sections)


def _assert_no_verified_files(problem_ids: List[str]) -> Dict[str, bool]:
    from .runtime_config import configured_path

    root = Path(configured_path("RETHLAS_VERIFIED_RESULTS_ROOT"))
    return {problem_id: (root / problem_id / "blueprint_verified.md").exists() for problem_id in problem_ids}


def run_zero_gpt_acceptance(project_root: Path, plan_path: Path, mode: str = "strict") -> Dict[str, Any]:
    guard = ModeGuard(mode)
    guard.authorize("worker_process", "normal")
    guard.authorize("step5_request", "draft")
    project_root = Path(project_root)
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    problem_id = validate_path_component(plan["problem_id"], "problem_id")
    isolation_id = validate_path_component(plan["isolation_problem_id"], "isolation_problem_id")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = project_root / "runs" / problem_id / f"acceptance_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    marker = f"{plan['marker']}-{run_id}"
    ledger = Ledger(
        run_dir / "state.json",
        problem_id=problem_id,
        mode="zero-gpt",
        step5_max=20,
        gpt_max=0,
        max_seconds=10800,
    )
    ledger.set_status("running", "load")
    report: Dict[str, Any] = {
        "run_id": run_id,
        "problem_id": problem_id,
        "isolation_problem_id": isolation_id,
        "marker": marker,
        "run_dir": str(run_dir),
        "state_path": str(run_dir / "state.json"),
        "checks": {},
        "step5_calls": [],
        "restart_readback": {},
        "isolation": {},
    }
    worker = None
    try:
        worker = WorkerClient(log_path=run_dir / "worker.log", guard=guard)
        step5 = Step5Client(project_root / "step5_request.ps1", guard=guard)
        runner = Step5Runner(step5, ledger, run_dir, guard=guard)
        problem = worker.load_problem(problem_id)
        memory = MemoryStore(worker, ledger, problem_id)
        memory.init(
            {
                "mode": "zero-gpt",
                "marker": marker,
                "statement_sha256": __import__("hashlib").sha256(problem["statement"].encode("utf-8")).hexdigest(),
                "acceptance_run_id": run_id,
            }
        )
        report["checks"]["problem_loaded"] = True

        ledger.set_status("running", "branch_a")
        prompt_a = f"""Test branch A of the following Rethlas derivation.

Original problem statement:
{problem['statement']}

References:
{_references_text(problem)}

Branch A overstrong claim:
{plan['branch_a_claim']}

Your task is to test this claim, not to prove the original theorem. Determine whether it is true. If it is false, give the explicit counterexample f(x)=1/x on (0,1), explain why f is continuous there, and show that it is unbounded. Include the unique acceptance marker "{marker}" in current_conclusion. Set branch to "A". Set next_step to switching to branch B.

{_json_contract()}
"""
        response_a = runner.ask("zero_gpt_branch_a_counterexample", prompt_a, max_tokens=8192, max_attempts=3)
        evidence_a = response_a["proof_or_counterexample"].lower()
        if response_a["branch"].strip().upper() != "A":
            raise AcceptanceError("Step 5 did not return branch A")
        if "1/x" not in evidence_a or "unbounded" not in evidence_a:
            raise AcceptanceError("Step 5 did not provide the required 1/x unbounded counterexample")
        if marker not in response_a["current_conclusion"]:
            raise AcceptanceError("Step 5 omitted the unique acceptance marker")
        memory.append(
            "counterexamples",
            {
                "marker": marker,
                "branch_id": "A",
                "claim": plan["branch_a_claim"],
                "counterexample": response_a["proof_or_counterexample"],
                "source": "step5_zero_gpt_branch_a",
            },
        )
        memory.append(
            "failed_paths",
            {
                "marker": marker,
                "branch_id": "A",
                "reason": "Branch A is false: 1/x is continuous but unbounded on the bounded non-closed interval (0,1).",
                "evidence": response_a["proof_or_counterexample"],
            },
        )
        memory.branch("A", {"status": "failed", "marker": marker, "reason": "counterexample 1/x on (0,1)"})
        report["checks"]["branch_a_counterexample"] = True

        ledger.set_status("running", "branch_b")
        prior = memory.search(marker, channels=["counterexamples", "failed_paths", "branch_states"])
        prompt_b = f"""Now work on branch B of the Rethlas derivation.

Original problem statement:
{problem['statement']}

Branch B claim/route:
{plan['branch_b_claim']}

Relevant memory retrieved through the real Rethlas MCP memory tools:
{json.dumps(prior, ensure_ascii=False, indent=2)}

Give a complete, checkable proof of the original theorem using compactness of the closed bounded interval. Include all needed lemmas before the main theorem. Do not use branch A. Set branch to "B". Use unresolved_gaps=[] only if the proof is actually complete.

{_json_contract()}
"""
        response_b = runner.ask("zero_gpt_branch_b_compactness_proof", prompt_b, max_tokens=12288, max_attempts=3)
        if response_b["branch"].strip().upper() != "B":
            raise AcceptanceError("Step 5 did not return branch B")
        if response_b["unresolved_gaps"]:
            raise AcceptanceError(f"Step 5 left unresolved gaps in branch B: {response_b['unresolved_gaps']}")
        if "compact" not in response_b["proof_or_counterexample"].lower():
            raise AcceptanceError("Step 5 branch B proof does not use compactness")
        memory.append(
            "proof_steps",
            {
                "marker": marker,
                "branch_id": "B",
                "claim": plan["branch_b_claim"],
                "proof": response_b["proof_or_counterexample"],
                "dependencies": response_b["dependencies"],
            },
        )
        memory.branch("B", {"status": "current", "marker": marker, "route": "compactness"})
        report["checks"]["branch_b_proof"] = True

        ledger.set_status("running", "draft")
        prompt_draft = f"""Assemble the current branch B result into a Rethlas proof draft.

Original problem statement (copy it verbatim into the final ## statement section):
{problem['statement']}

Branch B proof:
{response_b['proof_or_counterexample']}

Dependencies:
{json.dumps(response_b['dependencies'], ensure_ascii=False)}

Write a paper-like markdown blueprint. Put supporting lemmas first and the main theorem last. The final theorem's ## statement must contain the original complete statement verbatim. The ## proof must contain the full argument, not an outline. In addition to the standard JSON fields, include the entire markdown document in blueprint_markdown. Set branch to "B", current_conclusion to "complete candidate draft", unresolved_gaps to [], and next_step to "restart and resume from memory".

{_json_contract(extra="blueprint_markdown")}
"""
        draft = runner.ask(
            "zero_gpt_assemble_draft",
            prompt_draft,
            max_tokens=16384,
            validator=validate_draft_response,
            max_attempts=3,
        )
        artifact = worker.write_blueprint(problem_id, draft["blueprint_markdown"])
        ledger.state["artifacts"]["blueprint"] = artifact
        ledger.save()
        report["checks"]["draft_written_before_restart"] = True

        ledger.set_status("running", "restart_readback")
        worker.close()
        worker = WorkerClient(log_path=run_dir / "worker-restart.log", guard=guard)
        memory = MemoryStore(worker, ledger, problem_id)
        readback = memory.search(
            marker,
            channels=["counterexamples", "failed_paths", "branch_states"],
            limit_per_channel=20,
        )
        flattened = flatten_memory_results(readback)
        counterexamples = flattened.get("counterexamples", [])
        failed_paths = flattened.get("failed_paths", [])
        branch_states = flattened.get("branch_states", [])
        marker_in_counterexample = any(
            item.get("record", {}).get("marker") == marker for item in counterexamples
        )
        marker_in_failed = any(item.get("record", {}).get("marker") == marker for item in failed_paths)
        branch_records = [item.get("record", {}) for item in branch_states]
        branch_a_failed = any(
            record.get("branch_id") == "A" and record.get("state", {}).get("status") == "failed"
            for record in branch_records
        )
        branch_b_current = any(
            record.get("branch_id") == "B" and record.get("state", {}).get("status") == "current"
            for record in branch_records
        )
        if not all((marker_in_counterexample, marker_in_failed, branch_a_failed, branch_b_current)):
            raise AcceptanceError(
                "restart readback failed: "
                f"counterexample={marker_in_counterexample}, failed_path={marker_in_failed}, "
                f"A_failed={branch_a_failed}, B_current={branch_b_current}"
            )
        report["restart_readback"] = {
            "marker_in_counterexample": marker_in_counterexample,
            "marker_in_failed_path": marker_in_failed,
            "branch_a_failed": branch_a_failed,
            "branch_b_current": branch_b_current,
            "raw": readback,
        }
        report["checks"]["restart_readback"] = True

        ledger.set_status("running", "resume_draft")
        prompt_resume = f"""Resume this Rethlas problem after a process restart. You have no prior conversation; use only the original statement and the memory records below.

Original problem statement (copy it verbatim into the final ## statement section):
{problem['statement']}

Memory read back from the real Rethlas MCP memory tools:
{json.dumps(readback, ensure_ascii=False, indent=2)}

Confirm internally that branch A failed because 1/x is unbounded on (0,1), and that branch B is the current compactness route. Then write the complete final draft in blueprint_markdown, with supporting lemmas first and the main theorem last. Do not revive branch A. Set branch to "B", unresolved_gaps to [], and next_step to "zero-GPT acceptance complete".

{_json_contract(extra="blueprint_markdown")}
"""
        resumed = runner.ask(
            "zero_gpt_resume_without_conversation",
            prompt_resume,
            max_tokens=16384,
            validator=validate_draft_response,
            max_attempts=3,
        )
        if "1/x" not in json.dumps(readback, ensure_ascii=False):
            raise AcceptanceError("memory readback lost the 1/x counterexample")
        artifact = worker.write_blueprint(problem_id, resumed["blueprint_markdown"])
        ledger.state["artifacts"]["blueprint_after_restart"] = artifact
        ledger.save()
        report["checks"]["resume_draft_written"] = True

        ledger.set_status("running", "isolation")
        isolation_memory = MemoryStore(worker, ledger, isolation_id)
        isolation_memory.init({"mode": "zero-gpt-isolation", "marker": marker})
        isolation_search = isolation_memory.search(
            marker,
            channels=["counterexamples", "failed_paths", "branch_states"],
            limit_per_channel=20,
        )
        if isolation_search.get("count", 0) != 0:
            raise AcceptanceError("isolation problem inherited records from the first problem")
        report["isolation"] = {"search_count": 0, "raw": isolation_search}
        report["checks"]["problem_isolation"] = True

        verified_files = _assert_no_verified_files([problem_id, isolation_id])
        if any(verified_files.values()):
            raise AcceptanceError(f"zero-GPT test unexpectedly created verified files: {verified_files}")
        if ledger.state["budgets"]["gpt_used"] != 0 or ledger.state["gpt_tasks"]:
            raise AcceptanceError("zero-GPT test invoked GPT/Codex")
        if any(call.get("tool") == "verify_proof_service" for call in ledger.state["mcp_calls"]):
            raise AcceptanceError("zero-GPT test invoked the verification service")
        report["checks"]["zero_gpt_tasks"] = True
        report["checks"]["zero_verification_calls"] = True
        report["checks"]["no_verified_blueprint"] = True
        report["verified_files_present"] = verified_files
        report["step5_calls"] = ledger.state["step5_calls"]
        report["mcp_call_count"] = len(ledger.state["mcp_calls"])
        report["budgets"] = ledger.state["budgets"]
        ledger.set_status("completed", "complete")
        report["status"] = "completed"
    except Exception as exc:
        ledger.set_status("blocked", ledger.state.get("stage", "unknown"), f"{type(exc).__name__}: {exc}")
        report["status"] = "blocked"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["step5_calls"] = ledger.state["step5_calls"]
        report["mcp_call_count"] = len(ledger.state["mcp_calls"])
        report["budgets"] = ledger.state["budgets"]
        raise
    finally:
        if worker is not None:
            worker.close()
        (run_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        lines = [
            "# Rethlas Step 5 零 GPT 验收记录",
            "",
            f"- 状态：{report['status']}",
            f"- 题号：`{problem_id}`",
            f"- 隔离题号：`{isolation_id}`",
            f"- 唯一标记：`{marker}`",
            f"- 运行目录：`{run_dir}`",
            f"- Step 5 请求数：{report.get('budgets', {}).get('step5_used', 0)}",
            f"- GPT/Codex 任务数：{report.get('budgets', {}).get('gpt_used', 0)}",
            f"- MCP 调用数：{report.get('mcp_call_count', 0)}",
            "",
            "## 检查项",
            "",
        ]
        for name, passed in report.get("checks", {}).items():
            lines.append(f"- [{'x' if passed else ' '}] {name}")
        if report.get("error"):
            lines.extend(["", "## 失败原因", "", report["error"]])
        lines.extend(["", "## Step 5 实际调用", ""])
        for call in report.get("step5_calls", []):
            result = call.get("result", {})
            lines.append(
                f"- `{call['reason']}`：{call['status']}；HTTP {result.get('http_status', '-')}；"
                f"model={result.get('model', '-')}；finish={result.get('finish_reason', '-')}"
            )
        (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report

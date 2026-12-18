from __future__ import annotations

import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "lemma_library"
CONFIG_PATH = ROOT / "batch_configs" / "problems_20261217.json"
OUTPUT = LIB / "FULL_REPORT_20261217.md"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def md_inline(value: Any) -> str:
    return str(value).replace("`", "\\`").replace("\n", " ").strip()


def rel(path: str | Path | None) -> str:
    if not path:
        return "—"
    p = Path(path)
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def extract_title(statement: str) -> str:
    match = re.search(r"\*\*(.+?)\*\*", statement)
    if match:
        return match.group(1).strip()
    for line in statement.splitlines():
        if line.strip():
            return line.strip().lstrip("#").strip()
    return "未命名引理"


def quota_text(quota: dict[str, Any] | None) -> str:
    if not quota:
        return "—"
    return f"5h {quota.get('primary_remaining', '?')}% / 7d {quota.get('secondary_remaining', '?')}%"


def quota_reset(quota: dict[str, Any] | None) -> str:
    if not quota:
        return "—"
    return f"5h reset {quota.get('primary_reset', '?')}; 7d reset {quota.get('secondary_reset', '?')}"


def format_obstacle(value: Any) -> str:
    if isinstance(value, dict):
        location = value.get("location", "")
        issue = value.get("issue", value.get("error", ""))
        return f"**{location}**：{issue}" if location else str(issue)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = ast.literal_eval(stripped)
                if isinstance(parsed, dict):
                    return format_obstacle(parsed)
            except (ValueError, SyntaxError):
                pass
        return value
    return str(value)


def verification_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, path in report.get("verification_reports", {}).items():
        p = Path(path)
        if not p.exists():
            rows.append({"label": label, "path": path, "verdict": "缺失", "critical": "—", "gaps": "—"})
            continue
        data = load_json(p)
        payload = data.get("report", data)
        verdict = payload.get("verdict", data.get("verdict", "—"))
        vr = payload.get("verification_report", {}) or {}
        critical = vr.get("critical_errors", [])
        gaps = vr.get("gaps", [])
        rows.append(
            {
                "label": label,
                "path": path,
                "verdict": verdict,
                "critical": len(critical) if isinstance(critical, list) else critical,
                "gaps": len(gaps) if isinstance(gaps, list) else gaps,
            }
        )
    return rows


def final_review_info(report: dict[str, Any], run_dir: Path) -> tuple[str, Any]:
    path = run_dir / "final_review.json"
    if path.exists():
        return "已执行", load_json(path)
    for task in report.get("gpt_tasks", []):
        if task.get("kind") == "final_review" and task.get("status") == "completed":
            review = (task.get("result") or {}).get("review")
            if review is not None:
                return "已执行", review
    return "未执行", None


def step5_rows(report: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for call in report.get("step5_calls", []):
        raw_path = run_dir / "step5" / f"{call.get('call_id')}.json"
        finish_reason = "—"
        reasoning_tokens = "—"
        if raw_path.exists():
            raw = load_json(raw_path)
            response = raw.get("response", {}) or {}
            finish_reason = response.get("finish_reason", "—")
            usage = response.get("usage", {}) or {}
            details = usage.get("completion_tokens_details", {}) or {}
            reasoning_tokens = details.get("reasoning_tokens", "—")
        rows.append(
            {
                "reason": call.get("reason", "—"),
                "status": call.get("status", "—"),
                "max_tokens": (call.get("metadata") or {}).get("max_tokens", "—"),
                "finish_reason": finish_reason,
                "reasoning_tokens": reasoning_tokens,
                "error": call.get("error", ""),
            }
        )
    return rows


def gpt_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in report.get("gpt_tasks", []):
        metadata = task.get("metadata") or {}
        rows.append(
            {
                "kind": task.get("kind", "—"),
                "label": metadata.get("label", "—"),
                "status": task.get("status", "—"),
                "error": task.get("error", ""),
            }
        )
    return rows


def last_gate(report: dict[str, Any], state: dict[str, Any]) -> str:
    checks = report.get("checks", {})
    if checks.get("verified_blueprint_published"):
        return "已验证蓝图发布"
    if checks.get("actual_proof_verified"):
        return "实际证明严格验证通过"
    if state.get("stage") == "final_review":
        return "终审阶段（未通过或未完成）"
    if state.get("stage") == "revise":
        return "自动修订阶段"
    if checks.get("negative_control_rejected"):
        return "负对照有效拒绝"
    if checks.get("draft_written"):
        return "草稿已写入"
    if checks.get("route_decision"):
        return "路由决策完成"
    if checks.get("problem_loaded"):
        return "题面已加载"
    return state.get("stage") or "—"


def failure_category(reason: str) -> str:
    reason = reason or ""
    if "no assistant content" in reason:
        return "空 SSE"
    if "HTTP 504" in reason:
        return "验证 HTTP 504"
    if "TimeoutExpired" in reason:
        return "路由超时"
    if "proof must be non-empty text" in reason or "unresolved gaps" in reason:
        return "JSON 合同 / 格式"
    if "final GPT review did not approve" in reason:
        return "终审拒绝"
    if "revised proof still failed strict verification" in reason:
        return "修订后严格验证失败"
    return "其他"


def main() -> None:
    config = load_json(CONFIG_PATH)
    configured_ids = set(config["b_page_ranges"]) | set(config.get("reused", {}))
    problem_ids = sorted(configured_ids, key=lambda x: tuple(int(part) for part in re.findall(r"\d+", x)))
    entries: dict[str, dict[str, Any]] = {}
    reports: dict[str, dict[str, Any]] = {}
    states: dict[str, dict[str, Any]] = {}
    drafts: dict[str, dict[str, Any]] = {}

    for problem_id in problem_ids:
        entry = load_json(LIB / f"{problem_id}.json")
        run_dir = Path(entry["run_dir"])
        report = load_json(run_dir / "report.json")
        state = load_json(run_dir / "state.json")
        draft_path = run_dir / "draft.json"
        entries[problem_id] = entry
        reports[problem_id] = report
        states[problem_id] = state
        drafts[problem_id] = load_json(draft_path) if draft_path.exists() else {}

    status_counts = Counter(entry["status"] for entry in entries.values())
    total_gpt = sum(report.get("budgets", {}).get("gpt_used", 0) for report in reports.values())
    total_step5 = sum(report.get("budgets", {}).get("step5_used", 0) for report in reports.values())
    reused_gpt = sum(reports[pid].get("budgets", {}).get("gpt_used", 0) for pid in problem_ids if entries[pid].get("reused"))
    reused_step5 = sum(reports[pid].get("budgets", {}).get("step5_used", 0) for pid in problem_ids if entries[pid].get("reused"))
    by_status: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for problem_id, entry in entries.items():
        budgets = reports[problem_id].get("budgets", {})
        by_status[entry["status"]][0] += 1
        by_status[entry["status"]][1] += budgets.get("gpt_used", 0)
        by_status[entry["status"]][2] += budgets.get("step5_used", 0)

    failed = [pid for pid in problem_ids if entries[pid]["status"] == "failed"]
    category_map: dict[str, list[str]] = defaultdict(list)
    for pid in failed:
        category_map[failure_category(entries[pid].get("failure_reason", ""))].append(pid)

    lines: list[str] = []
    lines.append("# Rethlas Step 5 论文引理批次完整报告")
    lines.append("")
    lines.append("> 报告日期：2026-12-17（中国标准时间）  ")
    lines.append("> 范围：`V1_01` 至 `V7_02`，共 26 个引理  ")
    lines.append("> 数据来源：`lemma_library/*.json`、各运行目录的 `report.json` / `state.json` / 验证报告 / Step 5 原始响应 / Codex 日志")
    lines.append("")

    lines.append("## 1. 执行摘要")
    lines.append("")
    lines.append(f"- 已处理引理：**{len(problem_ids)} / {len(problem_ids)}**。")
    lines.append(f"- 无条件完成：**{status_counts.get('unconditional', 0)}**；已验收条件成立：**{status_counts.get('conditional', 0)}**；失败 / blocked：**{status_counts.get('failed', 0)}**。")
    lines.append(f"- 全批次累计（含 `V1_04` 复用运行的历史消耗）：GPT **{total_gpt}** 次，Step 5 **{total_step5}** 次。")
    lines.append(f"- 剔除 `V1_04` 复用后，本批次新增消耗：GPT **{total_gpt - reused_gpt}** 次，Step 5 **{total_step5 - reused_step5}** 次。")
    lines.append("- `V1_04` 复用此前已严格验收的结果，本批次没有为它重复调用模型。")
    lines.append("- 最后一项 `V7_02` 完成后，批次状态为 `completed_selected`，`stopped_before=null`。")
    lines.append("- 结束时五小时额度剩余 **24%**，七日额度剩余 **15%**；没有未执行题目。")
    lines.append("- 本地验证服务已关闭，`127.0.0.1:8091` 无监听，无残留 worker/verifier。")
    lines.append("")

    lines.append("## 2. 执行范围与配置")
    lines.append("")
    lines.append("### 2.1 题目与依赖")
    lines.append("")
    lines.append("题面依赖来自批量配置；实际证明中使用的假设、文献结果和依赖另见各题详细报告。")
    lines.append("")
    lines.append("| 引理 | 标题 | 题面依赖 |")
    lines.append("|---|---|---|")
    for pid in problem_ids:
        title = extract_title(entries[pid].get("original_statement", ""))
        deps = config.get("dependencies", {}).get(pid, [])
        lines.append(f"| {pid} | {md_cell(title)} | {md_cell('、'.join(deps) if deps else '无')} |")
    lines.append("")

    lines.append("### 2.2 预算与模型")
    lines.append("")
    lines.append("| 项目 | 配置 |")
    lines.append("|---|---|")
    lines.append(f"| GPT 路由 / 验证 / 终审模型 | `{config['codex']['model']}`，reasoning effort `{config['codex']['reasoning_effort']}` |")
    lines.append(f"| 每题 GPT 上限 | {config['budgets']['gpt_max']} |")
    lines.append(f"| 每题 Step 5 上限 | {config['budgets']['step5_max']} |")
    lines.append(f"| 每题时间上限 | {config['budgets']['max_seconds']} 秒（3 小时） |")
    lines.append(f"| Step 5 初始 token 上限 | {config.get('step5_max_tokens')}，空 SSE / 截断重试时升级，最高 65536 |")
    lines.append(f"| 自动修订上限 | {config.get('max_auto_revisions')} 次 |")
    lines.append(f"| 路由超时 | {config['codex'].get('route_timeout_seconds')} 秒 |")
    lines.append(f"| 验证服务超时 | {config['codex'].get('verification_timeout_seconds')} 秒 |")
    lines.append("| worker HTTP / Windows 等待 | 930 秒 / 960 秒 |")
    lines.append("| 五小时警戒线 | 剩余低于 20% 时等待刷新或停止 |")
    lines.append("| 七日警戒线 | 剩余低于 20% 且仍有题目时停止 |")
    lines.append("| 付费 OpenAI API | 未使用 |")
    lines.append("")

    lines.append("### 2.3 验收门槛")
    lines.append("")
    lines.append("1. 题面、假设、量词和约束原样加载。")
    lines.append("2. 路由决策必须包含可执行分支、最弱步骤、失败判据、关键引理和停止条件。")
    lines.append("3. 草稿必须符合 JSON 合同；`proof` 必须非空且逐字出现在 `blueprint_markdown` 中。")
    lines.append("4. 负对照必须被有效拒绝。")
    lines.append("5. 实际证明必须满足 `verdict=correct`、`critical_errors=[]`、`gaps=[]`。")
    lines.append("6. 自动修订后仍须重新严格验证；最多 3 次。")
    lines.append("7. 终审须 `approved=true` 且 `issues=[]`；早期 4 GPT 预算下，部分成功条目的终审因预算耗尽而跳过，详见各题。")
    lines.append("8. 条件证明必须显式列出全部未证前提，并明确原命题仍未无条件解决；只有验证和终审都通过后才可标记为条件成立。")
    lines.append("9. HTTP 500/504、空 SSE、超时、进程崩溃、JSON 合同失败均按技术阻塞记录，不冒充数学结论。")
    lines.append("")

    lines.append("## 3. 流程时间线")
    lines.append("")
    lines.append("| 时间 | 事件 |")
    lines.append("|---|---|")
    lines.append("| 2026-12-16 | 完成 Windows/WSL、Codex、Step 5、验证服务和题包预检；实现账本、协议、运行器、验收与批量编排。 |")
    lines.append("| 2026-12-16 | 完成 `V1_04` 严格验收；处理首轮空 SSE 和随后验证 HTTP 500（Codex 内存分配失败）。 |")
    lines.append("| 2026-12-16 至 2026-12-17 | 启动 26 题串行批次；实现条件证明合同、证明库、额度等待、断点续跑和 WSL 同步。 |")
    lines.append("| 2026-12-17 | 批次在 `V3_01` 后因额度等待结果缺少 `reset_at` 崩溃；修复测试后续跑。 |")
    lines.append("| 2026-12-17 | 执行至 `V5_03` 后按用户要求暂停；随后单独执行 `V5_04`。 |")
    lines.append("| 2026-12-17 | 修复空 SSE、路由超时、验证 504、验证 500 内存预检四类执行层问题。 |")
    lines.append("| 2026-12-17 | 自动修订上限改为 3，GPT 预算提高到 7；从 `V6_01` 恢复剩余 6 题。 |")
    lines.append("| 2026-12-17 | `V7_02` 完成，26 题全部处理；批次结束。 |")
    lines.append("")

    lines.append("## 4. 执行层故障与修复")
    lines.append("")
    lines.append("| 问题 | 历史表现 | 修复 | 验证 |")
    lines.append("|---|---|---|---|")
    lines.append("| 空 SSE | HTTP 200 但无 assistant content；早期 5 个最终 blocked 引理受此影响 | 识别 `EmptyResponseBody` / `no assistant content` / `finish_reason=length`；预算内重试并升级 token，最高 65536 | Windows 回归测试；恢复批次中 `V6_03`、`V6_04` 实际触发并恢复 |")
    lines.append("| 路由超时 | 两个引理卡在 630 秒路由调用 | 路由与验证超时分离，默认 900 秒；超时保留部分 stdout/stderr 和 `command.json` | Windows 回归测试 |")
    lines.append("| 验证 HTTP 504 | 本地验证服务 600 秒超时，未返回结构化报告 | 验证服务 900 秒、worker HTTP 930 秒、Windows 等待 960 秒；边界已有有效 `verification.json` 时接受 | Windows/WSL 回归测试 |")
    lines.append("| 验证 HTTP 500 | WSL Codex 日志出现 `memory allocation of ... bytes failed` | GPT 预算预留前检查 Windows 可用物理内存；低于 1 GiB 最多等待 120 秒，仍不足则不预留新任务 | Windows 回归测试 |")
    lines.append("| JSON 合同失败 | 截断、`proof` 缺失、`proof` 与蓝图不逐字一致、`unresolved_gaps` 非空 | 当前保留严格校验并记录原始响应；暴露出 Step 5 长输出合同稳定性问题 | `V6_03` 的完整原始响应已保存 |")
    lines.append("")
    lines.append("离线回归结果：Windows **70 项通过**；WSL generation worker **10 项通过**；WSL verification **3 项通过**；`compileall` 通过。")
    lines.append("")

    lines.append("## 5. 总体结果")
    lines.append("")
    lines.append("### 5.1 汇总表")
    lines.append("")
    lines.append("| 引理 | 标题 | 状态 | 复用 | GPT | Step 5 | 终审 | 5h 额度 | 7d 额度 |")
    lines.append("|---|---|---|---|---:|---:|---|---|---|")
    for pid in problem_ids:
        entry = entries[pid]
        report = reports[pid]
        budgets = report.get("budgets", {})
        before = entry.get("quota_before") or {}
        after = entry.get("quota_after") or {}
        if entry.get("reused"):
            quota_5h = "复用"
            quota_7d = "复用"
        else:
            quota_5h = f"{before.get('primary_remaining', '?')}% → {after.get('primary_remaining', '?')}%"
            quota_7d = f"{before.get('secondary_remaining', '?')}% → {after.get('secondary_remaining', '?')}%"
        final_used = report.get("checks", {}).get("final_review_used")
        final_text = "是" if final_used else ("否（预算）" if entry["status"] == "unconditional" else "—")
        lines.append(
            f"| {pid} | {md_cell(extract_title(entry.get('original_statement', '')))} | "
            f"{entry['status']} | {'是' if entry.get('reused') else '否'} | "
            f"{budgets.get('gpt_used', 0)}/{budgets.get('gpt_max', '?')} | "
            f"{budgets.get('step5_used', 0)}/{budgets.get('step5_max', '?')} | {final_text} | "
            f"{quota_5h} | {quota_7d} |"
        )
    lines.append("")

    lines.append("### 5.2 成功列表")
    lines.append("")
    for pid in problem_ids:
        if entries[pid]["status"] == "unconditional":
            lines.append(f"- **{pid} — {extract_title(entries[pid]['original_statement'])}**")
    lines.append("")
    lines.append("### 5.3 失败列表")
    lines.append("")
    for pid in failed:
        lines.append(f"- **{pid} — {extract_title(entries[pid]['original_statement'])}**：{md_inline(entries[pid].get('failure_reason', ''))}")
    lines.append("")

    lines.append("### 5.4 失败分类")
    lines.append("")
    lines.append("| 类别 | 数量 | 引理 |")
    lines.append("|---|---:|---|")
    for category in ["空 SSE", "验证 HTTP 504", "路由超时", "JSON 合同 / 格式", "终审拒绝", "修订后严格验证失败", "其他"]:
        ids = category_map.get(category, [])
        if ids:
            lines.append(f"| {category} | {len(ids)} | {'、'.join(ids)} |")
    lines.append("")
    lines.append("技术性阻塞与数学/审计失败已分开记录；二者都不能标记为完成。")
    lines.append("")

    lines.append("## 6. 额度与预算统计")
    lines.append("")
    lines.append("| 状态 | 引理数 | GPT 调用 | Step 5 调用 |")
    lines.append("|---|---:|---:|---:|")
    for status in ["unconditional", "conditional", "failed"]:
        count, gpt, step5 = by_status.get(status, [0, 0, 0])
        lines.append(f"| {status} | {count} | {gpt} | {step5} |")
    lines.append(f"| **合计** | **{len(problem_ids)}** | **{total_gpt}** | **{total_step5}** |")
    lines.append("")
    lines.append(f"上表合计包含 `V1_04` 复用运行的历史消耗。剔除该复用条目后，本批次新增为 GPT **{total_gpt - reused_gpt}** 次、Step 5 **{total_step5 - reused_step5}** 次。")
    lines.append("")
    lines.append("### 6.1 恢复批次额度事件")
    lines.append("")
    lines.append("| 引理 | 阶段 | 5h 剩余 | 7d 剩余 | 5h 重置时间 |")
    lines.append("|---|---|---:|---:|---|")
    batch_report = load_json(LIB / "batch_report.json")
    for event in batch_report.get("quota_events", []):
        q = event.get("quota", {})
        lines.append(
            f"| {event.get('problem_id')} | {event.get('phase')} | {q.get('primary_remaining', '?')}% | "
            f"{q.get('secondary_remaining', '?')}% | {q.get('primary_reset', '—')} |"
        )
    lines.append("")
    lines.append("`V6_03` 运行期间五小时窗口刷新，因此其额度快照从 52% 跳到 99%；这不是额度重置失败，而是查询落在了新的窗口。")
    lines.append("")

    lines.append("## 7. 逐题详细报告")
    lines.append("")
    for pid in problem_ids:
        entry = entries[pid]
        report = reports[pid]
        state = states[pid]
        draft = drafts[pid]
        run_dir = Path(entry["run_dir"])
        title = extract_title(entry.get("original_statement", ""))
        budgets = report.get("budgets", {})
        before = entry.get("quota_before") or {}
        after = entry.get("quota_after") or {}
        checks = report.get("checks", {})
        ver_rows = verification_rows(report)
        final_status, final_review = final_review_info(report, run_dir)
        s5_rows = step5_rows(report, run_dir)
        g_rows = gpt_rows(report)
        route = report.get("route") or (entry.get("audit_result") or {}).get("auto_report", {}).get("route", {})

        lines.append(f"### {pid} — {title}")
        lines.append("")
        lines.append(f"- **最终状态**：`{entry['status']}`")
        lines.append(f"- **是否复用**：{'是' if entry.get('reused') else '否'}")
        lines.append(f"- **运行 ID**：`{report.get('run_id', '—')}`")
        lines.append(f"- **运行目录**：`{rel(run_dir)}`")
        lines.append(f"- **最后阶段**：{last_gate(report, state)}")
        lines.append(f"- **预算**：GPT {budgets.get('gpt_used', 0)}/{budgets.get('gpt_max', '?')}；Step 5 {budgets.get('step5_used', 0)}/{budgets.get('step5_max', '?')}；时间上限 {budgets.get('max_seconds', '?')} 秒")
        if entry.get("reused"):
            lines.append("- **额度**：复用已有结果，未重复消耗模型额度")
        else:
            lines.append(f"- **额度**：5h {before.get('primary_remaining', '?')}% → {after.get('primary_remaining', '?')}%；7d {before.get('secondary_remaining', '?')}% → {after.get('secondary_remaining', '?')}%")
        lines.append(f"- **题面依赖**：{'、'.join(config.get('dependencies', {}).get(pid, [])) or '无'}")
        proof_status = report.get("proof_status") or (entry.get("audit_result", {}).get("auto_report", {}) or {}).get("proof_status") or ("unconditional (reused)" if entry.get("reused") else "—")
        lines.append(f"- **证明状态**：`{proof_status}`")
        assumptions = entry.get("conditional_assumptions", [])
        lines.append(f"- **条件假设**：{'；'.join(assumptions) if assumptions else '无'}")
        actual_assumptions = entry.get("actual_assumptions", [])
        if actual_assumptions:
            lines.append("- **实际使用假设**：")
            for item in actual_assumptions:
                lines.append(f"  - {md_inline(item)}")
        else:
            lines.append("- **实际使用假设**：未单列（详见证明产物）")
        conclusion = draft.get("current_conclusion")
        if conclusion:
            lines.append(f"- **证明结论**：{md_inline(conclusion)}")
        proof_sha = entry.get("proof_sha256")
        if proof_sha:
            lines.append(f"- **证明 SHA-256**：`{proof_sha}`")
        else:
            lines.append("- **证明 SHA-256**：无（未产生可发布证明）")
        lines.append("")

        lines.append("**验收门槛**")
        lines.append("")
        for key in ["problem_loaded", "route_decision", "draft_written", "verification_service_started", "negative_control_rejected", "actual_proof_verified", "final_review_used", "verified_blueprint_published"]:
            if key in checks:
                lines.append(f"- `{key}`：{'通过' if checks[key] else '未通过'}")
        missing = [key for key in ["problem_loaded", "route_decision", "draft_written", "verification_service_started", "negative_control_rejected", "actual_proof_verified", "final_review_used", "verified_blueprint_published"] if key not in checks]
        if missing:
            lines.append(f"- 未到达 / 未记录：{', '.join(missing)}")
        lines.append("")

        lines.append("**验证报告**")
        lines.append("")
        if ver_rows:
            lines.append("| 标签 | verdict | critical errors | gaps | 文件 |")
            lines.append("|---|---|---:|---:|---|")
            for row in ver_rows:
                lines.append(f"| {md_cell(row['label'])} | {md_cell(row['verdict'])} | {row['critical']} | {row['gaps']} | `{rel(row['path'])}` |")
        else:
            lines.append("无验证报告；流程在进入实际证明验证前失败。")
        lines.append("")

        lines.append("**终审**")
        lines.append("")
        if final_review is None:
            lines.append("未执行。")
        else:
            lines.append(f"- `approved`：{final_review.get('approved')}")
            issues = final_review.get("issues", [])
            if issues:
                lines.append("- `issues`：")
                for issue in issues:
                    lines.append(f"  - {md_inline(issue)}")
            else:
                lines.append("- `issues`：空")
        lines.append("")

        artifacts = report.get("artifacts") or {}
        if artifacts:
            lines.append("**证明产物**")
            lines.append("")
            blueprint = artifacts.get("blueprint", {})
            verified = artifacts.get("verified", {})
            if blueprint:
                lines.append(f"- 蓝图：`{rel(blueprint.get('path'))}`；SHA-256 `{blueprint.get('sha256')}`")
            if verified:
                lines.append(f"- 已验证蓝图：`{rel(verified.get('verified_path'))}`")
                lines.append(f"- 验证报告：`{rel(verified.get('report_path'))}`")
            lines.append("")

        if entry["status"] == "failed":
            lines.append("**失败原因**")
            lines.append("")
            lines.append("```text")
            lines.append(entry.get("failure_reason") or report.get("error") or "未记录")
            lines.append("```")
            lines.append("")
            obstacles = entry.get("obstacles", [])
            if obstacles:
                lines.append("**障碍与错误记录**")
                lines.append("")
                for obstacle in obstacles:
                    lines.append(f"- {format_obstacle(obstacle)}")
                lines.append("")

        if s5_rows:
            lines.append("<details>")
            lines.append("<summary>Step 5 调用明细</summary>")
            lines.append("")
            lines.append("| reason | 状态 | max_tokens | finish_reason | reasoning tokens | error |")
            lines.append("|---|---|---:|---|---:|---|")
            for row in s5_rows:
                lines.append(
                    f"| {md_cell(row['reason'])} | {md_cell(row['status'])} | {row['max_tokens']} | "
                    f"{md_cell(row['finish_reason'])} | {row['reasoning_tokens']} | {md_cell(row['error'] or '—')} |"
                )
            lines.append("")
            lines.append("</details>")
            lines.append("")

        if g_rows:
            lines.append("<details>")
            lines.append("<summary>GPT 任务明细</summary>")
            lines.append("")
            lines.append("| kind | label | 状态 | error |")
            lines.append("|---|---|---|---|")
            for row in g_rows:
                lines.append(f"| {md_cell(row['kind'])} | {md_cell(row['label'])} | {md_cell(row['status'])} | {md_cell(row['error'] or '—')} |")
            lines.append("")
            lines.append("</details>")
            lines.append("")

        if route:
            lines.append("<details>")
            lines.append("<summary>路由审计摘要</summary>")
            lines.append("")
            lines.append(f"- **推荐分支**：{md_inline(route.get('recommended_branch', '—'))}")
            lines.append(f"- **最弱步骤**：{md_inline(route.get('weakest_step', '—'))}")
            for key, label in [("failure_criteria", "失败判据"), ("key_lemmas", "关键引理"), ("stop_conditions", "停止条件"), ("obstacles", "审计障碍")]:
                values = route.get(key, [])
                if values:
                    lines.append(f"- **{label}**：")
                    for value in values:
                        lines.append(f"  - {md_inline(value)}")
            lines.append("")
            lines.append("</details>")
            lines.append("")

        lines.append("<details>")
        lines.append("<summary>原始命题</summary>")
        lines.append("")
        lines.append("```text")
        lines.append(entry.get("original_statement", ""))
        lines.append("```")
        lines.append("")
        lines.append("</details>")
        lines.append("")

    lines.append("## 8. 数学瓶颈分析")
    lines.append("")
    lines.append("### 8.1 最早且影响最深的中断：`V1_05`")
    lines.append("")
    lines.append("`V1_05` 要从坏时列构造碰撞，核心缺口是：从坏端 `t_n` 的单时刻环带小量和正距离下界，构造严格更早的好端 `σ_n`，使 `t_n−σ_n=o(ρ_n²)` 且 `δ_{B_n}(u(σ_n))→0`。后续 `V4_03`、`V5_01`、`V7_02` 等都把这一结果作为前置；它未解决，导致多条下游路线只能条件化。")
    lines.append("")
    lines.append("### 8.2 持续坏区间：`V5_04`")
    lines.append("")
    lines.append("`V5_04` 需要从近极小碰撞构造最后好时刻 `s_n`、对应构型尺度 `Λ_n`，以及长度为 `aΛ_n²`、全程保持坏性的区间 `J_n`。`V5_02` 的空构型排除和 `V5_03` 的剩余时长下界均未通过，因而 `V5_04` 只有 HTTP 504 时的条件草稿，没有验收。")
    lines.append("")
    lines.append("### 8.3 坏区间上的导数下界：`V6_04`")
    lines.append("")
    lines.append("`V6_04` 要在固定充分小阈值下证明 `liminf_n inf_{t∈J_n} Λ_n‖u_t(t)‖₂ > 0`，或等价地排除某些坏时刻上尺度化导数趋零。3 次修订后仍未通过严格验证；主要困难是从局部 PS、固定阈值构型和近极小性推出扩大母球的余项控制。")
    lines.append("")
    lines.append("### 8.4 局部 PS、截断与有限覆盖：`V6_01`–`V6_03`")
    lines.append("")
    lines.append("- `V6_01` 的证明使用了 `V1_04`，但终审认为依赖声明不够明确，且草稿没有把原题未解决部分与条件版本区分好。")
    lines.append("- `V6_02` 的终审指出草稿擅自假设 `0≤χ_n≤1`，超出原题允许的截断条件。")
    lines.append("- `V6_03` 首轮验证发现梯度项幂次、非线性截断幂次、对偶范数估计和余项符号等错误；修订又因 JSON 合同失败中断。")
    lines.append("")
    lines.append("### 8.5 最终组装：`V7_02`")
    lines.append("")
    lines.append("`V7_02` 需要同时接入 `V1_05`、`V5_04`、`V6_04` 和 `V7_01`。前三者均为 `failed`，因此条件草稿把未证结果列为 `A1`–`A3`。3 次修订后仍未通过；至少一次提交还直接引用了题面禁用的 B 定理 1.10，被验证器明确拒绝。")
    lines.append("")

    lines.append("## 9. 记录完整性与产物索引")
    lines.append("")
    lines.append("- 14 个早期失败/blocked 条目与后续 `V6_01`–`V7_02` 失败条目均保存了 `failure_reason`、`obstacles`、`report.json`、`state.json`。")
    lines.append("- 所有运行目录中共记录 29 次失败 Step 5 调用、4 次失败 GPT 任务；没有缺失 error 字段。")
    lines.append("- Step 5 原始请求与响应：各运行目录 `step5/*.json`。")
    lines.append("- 验证报告：各运行目录 `verification_reports/*.json`。")
    lines.append("- Codex 路由 / 终审日志：各运行目录 `codex_route/`、`codex_final_review/`。")
    lines.append("- 证明库索引：`lemma_library/index.json`。")
    lines.append("- 单题完整记录：`lemma_library/Vx_xx.json` 与 `lemma_library/Vx_xx.md`。")
    lines.append("- 批量报告：`lemma_library/batch_report.json`。")
    lines.append("- 本报告：`lemma_library/FULL_REPORT_20261217.md`。")
    lines.append("")

    lines.append("## 10. 限制与说明")
    lines.append("")
    lines.append("1. 本报告中的“完成”指通过当时配置下的严格验证与发布门槛，不等于 Lean 等形式化验证。")
    lines.append("2. 早期 4 GPT 预算下，`V1_01`、`V2_01`、`V3_01`、`V3_02`、`V5_01` 的 `final_review_used=false`，原因是 GPT 预算耗尽；它们仍有实际证明严格验证通过和发布记录。后续批次已将 GPT 预算提高到 7，并启用 3 次自动修订。")
    lines.append("3. `V1_04` 为复用结果；其证明条目 SHA-256 为 `8c524b7d92195f882e4aaf950d7a77bfd0617049e312b794f7c205b0ef799bee`，严格发布蓝图 SHA-256 为 `945f319456e6082b9abbdf2b8b6057e836635634349bfa2453f2a16f8b45fd2a`。")
    lines.append("4. 条件草稿不等于条件成立。只有修订后的条件证明通过严格验证和终审，才能进入 `conditional` 状态；本批次没有这样的条目。")
    lines.append("5. 失败运行保留原始预算消耗，没有因重启、恢复或派生任务清零。")
    lines.append("6. 未使用付费 OpenAI API，未自动执行 `git pull`、`commit` 或 `push`。")
    lines.append("")

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

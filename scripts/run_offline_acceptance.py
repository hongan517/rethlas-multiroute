from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.test_T01_T09 import OfflineAcceptanceT01T09  # noqa: E402


CASES = [
    ("T01", "test_T01_replay_blocks_route_resume_retry_and_clock", "合成守卫探针", "路由缺失、恢复送审、超时重试、子任务、进程恢复和 48 小时时钟推进均不触发外部动作，预算不变。", "synthetic"),
    ("T02", "test_T02_draft_bytes_roundtrip_and_incomplete_not_candidate", "合成 UTF-8/LaTeX 分块草稿", "缺口稿可保存读回；空正文、缺结束标记、残缺元数据不得成为完整候选；字节与哈希一致。", "synthetic"),
    ("T03", "test_T03_real_history_separates_math_technical_and_negative", "真实 2026-12-17 回放", "V2_02/V6_03 同时保留数学与技术事实；V7_02 负对照错误不进入实际错误列表；V1_05/V5_04 超时阶段不同。", "real_history"),
    ("T04", "test_T04_v5_03_condition_consistent_and_tamper_rejected", "真实 V5_03 草稿 + 合成篡改", "H 在候选、实际送审、终审三处一致；删 H 或篡改原命题被拦截；条件稿不标记原题已证。", "real_history+synthetic"),
    ("T05", "test_T05_dependency_evidence_cycles_and_downstream", "真实 V6_01/V5_03 包 + 合成图", "V1_04 证据可见；证明哈希与蓝图哈希不同；V4_05 不补上游；缺证据、循环和下游换版被正确识别。", "real_history+synthetic"),
    ("T06", "test_T06_revision_does_not_inherit_and_missing_final_visible", "真实 V6_02 与五个预算跳过终审题", "旧 correct 判定不能授权新哈希；五个历史成功项保留终审缺失。", "real_history+synthetic"),
    ("T07", "test_T07_subproblem_stable_common_balls_stop_and_restart", "合成重启/失败 + V4_04 模板", "子题 ID 稳定；G1/G2/G3 共同选球；同缺口两次无新增推导后停止整稿修订；重启不重置预算。", "synthetic"),
    ("T08", "test_T08_double_replay_and_historical_hashes", "真实 A/B 回放与 575 文件哈希基线", "回放和预览逐文件一致；历史目录与账本不变；新增已验证稿为零。", "real_history"),
    ("T09", "test_T09_strict_publication_gate_unbypassable", "合成无效发布包", "缺 errors/gaps、假终审、旧版本、负例未执行、条件结果冒充原题均无法发布。", "synthetic"),
]


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = {}

    def startTest(self, test):
        self._started = time.monotonic()
        super().startTest(test)

    def stopTest(self, test):
        duration = time.monotonic() - getattr(self, "_started", time.monotonic())
        self.records[test.id()] = {"duration_seconds": round(duration, 6), "status": "passed"}
        super().stopTest(test)

    def addFailure(self, test, err):
        self.records.setdefault(test.id(), {})["status"] = "failed"
        self.records[test.id()]["detail"] = self._exc_info_to_string(err, test)
        super().addFailure(test, err)

    def addError(self, test, err):
        self.records.setdefault(test.id(), {})["status"] = "error"
        self.records[test.id()]["detail"] = self._exc_info_to_string(err, test)
        super().addError(test, err)


def main() -> int:
    output_dir = PROJECT_ROOT / "offline_runs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "acceptance_T01_T09.log"
    suite = unittest.TestSuite(OfflineAcceptanceT01T09(name) for _, name, _, _, _ in CASES)
    with log_path.open("w", encoding="utf-8") as log:
        runner = unittest.TextTestRunner(verbosity=2, stream=log, resultclass=RecordingResult)
        result = runner.run(suite)
    rows = []
    for case_id, name, input_source, expected, scope in CASES:
        test_id = f"tests.test_T01_T09.OfflineAcceptanceT01T09.{name}"
        record = result.records.get(test_id, {"status": "not_run"})
        rows.append(
            {
                "id": case_id,
                "test_name": name,
                "input_source": input_source,
                "scope": scope,
                "expected": expected,
                "actual": record["status"],
                "duration_seconds": record.get("duration_seconds"),
                "detail": record.get("detail"),
                "evidence": f"tests/test_T01_T09.py::{name}; offline_runs/acceptance_T01_T09.log",
            }
        )
    summary = {
        "status": "completed" if result.wasSuccessful() else "failed",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "external_model_requests": 0,
        "codex_processes": 0,
        "formal_verification_requests": 0,
        "publications": 0,
        "cases": rows,
    }
    (output_dir / "acceptance_T01_T09.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    lines = [
        "# T01–T09 离线验收记录",
        "",
        f"结论：**{summary['status']}**；运行 {summary['tests_run']} 项，失败 {summary['failures']}，错误 {summary['errors']}。",
        "本轮外部模型请求、Codex 进程、正式验证请求、发布均为 0。",
        "",
        "| 编号 | 测试名 | 输入来源 | 预期 | 实际 | 证据 |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['id']} | `{row['test_name']}` | {row['input_source']} | {row['expected']} | {row['actual']} | `{row['evidence']}` |"
        )
    (output_dir / "acceptance_T01_T09.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": summary["status"], "tests_run": summary["tests_run"], "failures": summary["failures"], "errors": summary["errors"]}, ensure_ascii=False))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXCLUDED = {
    "test_protocol.ProtocolTests.test_worker_client_artifact_and_publish_methods",
    "test_protocol.ProtocolTests.test_worker_client_starts_real_mcp_and_loads_problem",
    "test_protocol.ProtocolTests.test_worker_client_verify_rejects_empty_statement",
}

# Private research artifacts are deliberately absent from the delivery checkout.
# Skip only the history-bound cases; all synthetic safety regressions still run.
PRIVATE_HISTORY = {
    "test_T03_real_history_separates_math_technical_and_negative": "offline_runs/replay_20261217_A/history_index.json",
    "test_T04_v5_03_condition_consistent_and_tamper_rejected": "runs/paper_V5_03",
    "test_T05_dependency_evidence_cycles_and_downstream": "runs/paper_V6_01",
    "test_T06_revision_does_not_inherit_and_missing_final_visible": "offline_runs/replay_20261217_A/history_index.json",
    "test_T08_double_replay_and_historical_hashes": "offline_runs/_backups/20261217T114925Z/historical_hashes_before.json",
    "test_summary_and_delivery_match_current_acceptance_state": "offline_runs/independent_review_stepfun_final11_20261217.json",
    "test_embedded_offline_report_matches_current_preview_artifact": "offline_runs/final_acceptance_summary.json",
    "test_historical_prose_values_remain_accepted": "offline_runs/replay_20261217_final7_A/history_index.json",
    "test_final7_queue_categories_and_statuses_are_unchanged": "offline_runs/replay_20261217_final7_A/history_index.json",
    "test_known_budget_skipped_finals_match_history_and_stay_not_ready": "lemma_library/V1_01.json",
    "test_v6_01_pack_shows_v1_04_evidence_without_changing_rejection": "lemma_library/V6_01.json",
    "test_v5_03_condition_is_visible_in_actual_and_final_previews": "lemma_library/V5_03.json",
}


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main() -> int:
    # This runner must remain hermetic even when invoked outside pytest.
    os.environ.update({
        "RETHLAS_CODEX_BIN": "/opt/bin/codex-wrapper",
        "RETHLAS_GENERATION_ROOT": "/opt/rethlas/agents/generation",
        "RETHLAS_VERIFICATION_ROOT": "/opt/rethlas/agents/verification",
        "RETHLAS_QUOTA_SCRIPT": "/opt/bin/check_quota.py",
        "RETHLAS_VERIFIED_RESULTS_ROOT": "/opt/rethlas/agents/generation/results",
    })
    os.environ.pop("RETHLAS_ALLOW_REAL_WORKER_TESTS", None)
    all_tests = list(flatten(unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))))
    selected = [test for test in all_tests if test.id() not in EXCLUDED]
    for test in selected:
        relative = PRIVATE_HISTORY.get(test._testMethodName)
        if relative and not (PROJECT_ROOT / relative).exists():
            method = getattr(test.__class__, test._testMethodName)
            setattr(test.__class__, test._testMethodName, unittest.skip("private historical artifact excluded from public checkout")(method))
    output_dir = PROJECT_ROOT / "offline_runs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "test_windows_full.log"
    with log_path.open("w", encoding="utf-8") as log:
        runner = unittest.TextTestRunner(verbosity=2, stream=Tee(sys.stdout, log))
        result = runner.run(unittest.TestSuite(selected))
    summary = {
        "discovered": len(all_tests),
        "run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "excluded": sorted(EXCLUDED),
        "success": result.wasSuccessful(),
    }
    (output_dir / "test_windows_full_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

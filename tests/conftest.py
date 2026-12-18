"""Keep the public checkout hermetic without fabricating private history."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_HISTORY_TESTS = {
    "test_T03_real_history_separates_math_technical_and_negative": ROOT / "offline_runs/replay_20261217_A/history_index.json",
    "test_T04_v5_03_condition_consistent_and_tamper_rejected": ROOT / "runs/paper_V5_03",
    "test_T05_dependency_evidence_cycles_and_downstream": ROOT / "runs/paper_V6_01",
    "test_T06_revision_does_not_inherit_and_missing_final_visible": ROOT / "offline_runs/replay_20261217_A/history_index.json",
    "test_T08_double_replay_and_historical_hashes": ROOT / "offline_runs/_backups/20261217T114925Z/historical_hashes_before.json",
    "test_summary_and_delivery_match_current_acceptance_state": ROOT / "offline_runs/independent_review_stepfun_final11_20261217.json",
    "test_embedded_offline_report_matches_current_preview_artifact": ROOT / "offline_runs/final_acceptance_summary.json",
    "test_historical_prose_values_remain_accepted": ROOT / "offline_runs/replay_20261217_final7_A/history_index.json",
    "test_final7_queue_categories_and_statuses_are_unchanged": ROOT / "offline_runs/replay_20261217_final7_A/history_index.json",
    "test_known_budget_skipped_finals_match_history_and_stay_not_ready": ROOT / "lemma_library/V1_01.json",
    "test_v6_01_pack_shows_v1_04_evidence_without_changing_rejection": ROOT / "lemma_library/V6_01.json",
    "test_v5_03_condition_is_visible_in_actual_and_final_previews": ROOT / "lemma_library/V5_03.json",
}


@pytest.fixture(autouse=True)
def synthetic_runtime_paths(monkeypatch):
    defaults = {
        "RETHLAS_CODEX_BIN": "/opt/bin/codex-wrapper",
        "RETHLAS_GENERATION_ROOT": "/opt/rethlas/agents/generation",
        "RETHLAS_VERIFICATION_ROOT": "/opt/rethlas/agents/verification",
        "RETHLAS_QUOTA_SCRIPT": "/opt/bin/check_quota.py",
    }
    for name, value in defaults.items():
        monkeypatch.setenv(name, value)


def pytest_collection_modifyitems(items):
    for item in items:
        required = PRIVATE_HISTORY_TESTS.get(item.name)
        if required is not None and not required.exists():
            item.add_marker(pytest.mark.skip(reason="private historical artifact excluded from public checkout"))
        if item.name == "test_v5_03_condition_is_visible_in_actual_and_final_previews" and not (ROOT / "runs/paper_V5_03").exists():
            item.add_marker(pytest.mark.skip(reason="private historical artifact excluded from public checkout"))

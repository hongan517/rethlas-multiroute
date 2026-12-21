import json
from pathlib import Path

from rethlas_step5.joint_replay import load_replay, summarize_replay


FIXTURE = Path(__file__).with_name("fixtures") / "joint_20261219_replay.json"


def test_r01_read_only_replay_preserves_historical_counts_and_order():
    replay = load_replay(FIXTURE)
    summary = summarize_replay(replay)

    assert summary["attempts"] == 19
    assert summary["gpt_tasks"] == 10
    assert summary["step5_send_leases"] == 9
    assert summary["step5_outcomes"] == {"empty_sse": 7, "candidate": 1, "unknown": 1}
    assert summary["cross_route_sources"] == 0
    assert summary["math_rounds"] == {"P01": 0, "P02": 0, "P03": 0, "P04": 0, "P05": 1}
    assert summary["remaining_step5"] == {"P01": 18, "P02": 22, "P03": 22, "P04": 6, "P05": 15}
    assert summary["event_order_sha256"]
    assert replay["unknown_fields"] == [
        "per_attempt_raw_receipts",
        "provider_billing",
        "gpt_physical_requests",
        "step5_9_provider_billing",
    ]
    assert [event["at"] for event in replay["facts"]["events"]] == sorted(
        event["at"] for event in replay["facts"]["events"]
    )
    assert json.loads(FIXTURE.read_text(encoding="utf-8"))["batch_id"] == "joint-fixture"

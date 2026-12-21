"""R07-C: read-only joint-capacity regressions before the first dispatch.

The fixtures use isolated temporary roots, a fake clock, and synthetic receipts.
No test contacts a model, starts a worker, or writes to a real run root.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from joint_acceptance_helpers import (
    ScriptedTransports,
    candidate,
    dispatch_one,
    legacy_quota,
    make_batch,
)
from rethlas_step5.joint_rerun import Batch
from rethlas_step5.ledger import atomic_write_json
from rethlas_step5.multiroute import canonical_hash


POOL = "step5-main"
UNKNOWN_ID = "V6_02-step5-2"


def _batch(root: Path, batch_id: str) -> Batch:
    return make_batch(
        root,
        batch_id=batch_id,
        config_updates={"step5": {"quota_pool": POOL}},
    )


def _row(batch: Batch, attempt_id: str, stage: str, *, outcome: str | None = None) -> dict:
    now = batch.clock().isoformat()
    row = {
        "attempt_id": attempt_id,
        "task_id": attempt_id,
        "run_id": attempt_id,
        "call_id": attempt_id,
        "dispatch_id": canonical_hash({"batch_id": batch.id, "attempt_id": attempt_id}),
        "config_sha256": batch.config_hash,
        "request_summary_sha256": canonical_hash({"attempt_id": attempt_id, "synthetic": True}),
        "permit_id": canonical_hash({"permit_for": attempt_id}),
        "problem": "V6_02",
        "route": "step5",
        "stage": stage,
        "reserved": now,
        "prompt_sha256": canonical_hash({"attempt_id": attempt_id, "synthetic": True}),
    }
    if stage in {"sending", "unknown", "done"}:
        row["sent"] = now
    if stage == "done":
        row["finished"] = now
        row["outcome"] = outcome
    return row


def _seed_old_batch(root: Path, *, valid_candidate: bool, unknown: bool = True) -> Batch:
    old = _batch(root, "joint-old")
    rows = []
    if valid_candidate:
        valid = _row(old, "V6_02-step5-1", "done", outcome="candidate")
        rows.append(valid)
        atomic_write_json(
            old.path / valid["attempt_id"] / "receipt.json",
            {
                "attempt_id": valid["attempt_id"],
                "prompt_sha256": valid["prompt_sha256"],
                "outcome": "candidate",
                "candidate": candidate("step5", "synthetic prior candidate"),
                "finished": valid["finished"],
            },
        )
    if unknown:
        rows.append(_row(old, UNKNOWN_ID, "unknown"))
    old.change(lambda state: state["attempts"].extend(rows))
    return old


def _snapshot(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def _receipt_identity(batch: Batch, row: dict) -> dict:
    return {
        "dispatch_id": row["dispatch_id"],
        "batch_id": batch.id,
        "config_sha256": row["config_sha256"],
        "task_id": row["task_id"],
        "attempt_id": row["attempt_id"],
        "route": row["route"],
        "prompt_sha256": row["prompt_sha256"],
        "request_summary_sha256": row["request_summary_sha256"],
        "permit_id": row["permit_id"],
    }


def _decision(batch: Batch) -> tuple[dict, set[str]]:
    decision = batch.dispatch_decision(batch.status(), now=batch.clock())
    return decision, {job["route"] for job in decision["jobs"]}


def _quota(batch: Batch) -> dict:
    return legacy_quota(batch, remaining=80)


def _observe_valid_quota(batch: Batch) -> None:
    sample = _quota(batch)
    batch.change(
        lambda state: state.update(
            gpt_gate=batch.quota(state, sample, batch.clock()),
            quota=sample,
        )
    )


def test_r07c_unknown_full_blocks_first_joint_dispatch(tmp_path):
    old = _seed_old_batch(tmp_path, valid_candidate=False)
    new = _batch(tmp_path, "joint-new")
    _observe_valid_quota(new)
    before = _snapshot(old.path)

    decision, routes = _decision(new)
    assert decision["shared_step5_active"] == 1
    assert routes == set(), (
        "joint mode must stop before the first GPT mathematical request when the "
        f"shared Step5 pool has no seat; decision={decision}"
    )

    transports = ScriptedTransports(new, new.clock, quota_provider=lambda: _quota(new))
    assert dispatch_one(new, _quota(new), transports) is None
    assert transports.receiver.calls == []
    assert new.status()["attempts"] == []
    assert _snapshot(old.path) == before


def test_r07c_one_legal_empty_seat_is_joint_ready(tmp_path):
    old = _seed_old_batch(tmp_path, valid_candidate=True)
    new = _batch(tmp_path, "joint-new")
    _observe_valid_quota(new)
    before = _snapshot(old.path)

    decision, routes = _decision(new)
    assert decision["shared_step5_active"] == 1
    assert "step5" in routes, (
        "the prior batch's valid candidate establishes a two-seat pool; its unknown "
        f"lease leaves one legal seat, but decision={decision}"
    )
    assert "gpt" in routes

    transports = ScriptedTransports(new, new.clock, quota_provider=lambda: _quota(new))
    result = dispatch_one(new, _quota(new), transports)
    assert result is not None
    assert len(transports.receiver.calls) == 1
    assert _snapshot(old.path) == before


def test_r07c_confirmed_release_is_joint_ready(tmp_path):
    old = _seed_old_batch(tmp_path, valid_candidate=False)
    unknown = next(row for row in old.status()["attempts"] if row["attempt_id"] == UNKNOWN_ID)
    atomic_write_json(
        old.path / UNKNOWN_ID / "receipt.json",
        {
            **_receipt_identity(old, unknown),
            "outcome": "empty_sse",
            "finished": old.clock().isoformat(),
        },
    )
    old.reconcile()
    assert next(row for row in old.status()["attempts"] if row["attempt_id"] == UNKNOWN_ID)["stage"] == "done"

    new = _batch(tmp_path, "joint-new")
    _observe_valid_quota(new)
    before = _snapshot(old.path)
    decision, routes = _decision(new)
    assert decision["shared_step5_active"] == 0
    assert routes == {"gpt", "step5"}, decision

    transports = ScriptedTransports(new, new.clock, quota_provider=lambda: _quota(new))
    result = dispatch_one(new, _quota(new), transports)
    assert result is not None
    assert len(transports.receiver.calls) == 1
    assert _snapshot(old.path) == before


def test_r07c_preflight_reports_read_only_capacity_blocker(tmp_path):
    from scripts.run_joint_rerun import preflight

    old = _seed_old_batch(tmp_path, valid_candidate=False)
    new = _batch(tmp_path, "joint-new")
    before = _snapshot(old.path)
    report = preflight(new, live=False)
    assert report["capacity"]["ready_for_joint_dispatch"] is False
    assert "no_available_step5_capacity" in report["capacity"]["blockers"]
    assert report["dispatch_ready"] is False
    assert _snapshot(old.path) == before


def test_r07c_same_pool_different_roots_are_rejected(tmp_path):
    root_a = tmp_path / "root-a"
    root_b = tmp_path / "root-b"
    old = _seed_old_batch(root_a, valid_candidate=False)
    new = _batch(root_b, "joint-new")
    before_a = _snapshot(root_a)
    before_b = _snapshot(root_b)

    review: Any = getattr(new, "review_joint_capacity", None)
    assert callable(review), "missing read-only Batch.review_joint_capacity API"
    report = review(capacity_roots=[root_a, root_b])
    assert report["ready_for_joint_dispatch"] is False
    assert "capacity_pool_root_ambiguous" in report["blockers"]
    assert report["quota_pool"] == POOL
    assert sorted(report["roots"]) == sorted([str(root_a.resolve()), str(root_b.resolve())])
    assert any(
        occupant["batch_id"] == "joint-old"
        and occupant["attempt_id"] == UNKNOWN_ID
        and occupant["stage"] == "unknown"
        for occupant in report["occupants"]
    )
    assert _snapshot(root_a) == before_a
    assert _snapshot(root_b) == before_b

    transports = ScriptedTransports(new, new.clock, quota_provider=lambda: _quota(new))
    assert dispatch_one(new, _quota(new), transports) is None
    assert transports.receiver.calls == []
    assert _snapshot(root_a) == before_a

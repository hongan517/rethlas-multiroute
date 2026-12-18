from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from rethlas_step5.auto import reserve_gpt_with_memory_check
from rethlas_step5.dependencies import build_dependency_manifest, detect_cycles, downstream_impacts
from rethlas_step5.draft_protocol import (
    build_conditional_proposition,
    parse_chunked_draft,
    render_review_preview,
    salvage_chunked_draft,
    save_draft_artifacts,
)
from rethlas_step5.history import build_recovery_view
from rethlas_step5.modes import ExternalActionBlocked, ModeGuard
from rethlas_step5.protocol import WorkerClient
from rethlas_step5.publication import strict_publication_gate
from rethlas_step5.recovery_packs import build_v5_03_conditional_pack, build_v6_01_dependency_pack
from rethlas_step5.runner import Step5Runner
from rethlas_step5.subproblems import SubproblemStore, build_v4_04_subproblems


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORY_INDEX = PROJECT_ROOT / "offline_runs" / "replay_20261217_A" / "history_index.json"


def _index() -> dict:
    return json.loads(HISTORY_INDEX.read_text(encoding="utf-8"))


def _view(problem_id: str) -> dict:
    return next(item for item in _index()["problems"] if item["problem_id"] == problem_id)


def _valid_verification() -> dict:
    return {
        "http_status": 200,
        "proof_sha256": "a" * 64,
        "statement_sha256": "b" * 64,
        "report": {"verdict": "correct", "verification_report": {"critical_errors": [], "gaps": []}},
    }


def _gate(**overrides) -> list[str]:
    kwargs = {
        "verification": _valid_verification(),
        "final_review": {"approved": True, "issues": []},
        "final_review_proof_sha256": "a" * 64,
        "final_review_statement_sha256": "b" * 64,
        "current_proof_sha256": "a" * 64,
        "current_statement_sha256": "b" * 64,
        "proof_status": "unconditional",
        "is_original_claim": True,
        "negative_control_executed": True,
        "negative_control_rejected": True,
    }
    kwargs.update(overrides)
    return strict_publication_gate(**kwargs)


class OfflineAcceptanceT01T09(unittest.TestCase):
    def test_T01_replay_blocks_route_resume_retry_and_clock(self) -> None:
        """Input: synthetic guard probes. Expected: no request, process, or budget change."""
        now = datetime(2026, 12, 17, tzinfo=timezone.utc)
        guard = ModeGuard("replay", clock=lambda: now)
        for channel in ("route_missing", "resume_review", "timeout_retry"):
            ledger = Mock()
            ledger.state = {"budgets": {"gpt_used": 2, "gpt_max": 7}}
            with patch("rethlas_step5.auto.wait_for_available_memory") as memory_check:
                with self.assertRaises(ExternalActionBlocked):
                    reserve_gpt_with_memory_check(ledger, "verify_actual_retry", {"label": channel}, guard=guard, channel=channel)
            memory_check.assert_not_called()
            ledger.reserve_gpt.assert_not_called()
            self.assertEqual(ledger.state["budgets"]["gpt_used"], 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            client = Mock()
            ledger = Mock()
            ledger.state = {"problem_id": "p", "budgets": {"step5_used": 0, "step5_max": 3}, "step5_calls": []}
            runner = Step5Runner(client, ledger, root, guard=guard)
            with self.assertRaises(ExternalActionBlocked):
                runner.ask("subtask", "hello")
            client.request.assert_not_called()
        with patch("rethlas_step5.protocol.subprocess.Popen") as popen:
            with self.assertRaises(ExternalActionBlocked):
                WorkerClient(guard=guard)
            popen.assert_not_called()
        now += timedelta(hours=48)
        with self.assertRaises(ExternalActionBlocked):
            guard.authorize("step5_request")

    def test_T02_draft_bytes_roundtrip_and_incomplete_not_candidate(self) -> None:
        """Input: synthetic UTF-8/LaTeX chunked draft. Expected: exact bytes; incomplete isolated."""
        body = "## 推导\n令 $\\alpha_n\\to0$，保留中文与换行。\n"
        content = '<<<META>>>\n{"kind":"partial","uses":[],"extra":[],"open":["G1"]}\n<<<BODY>>>\n' + body + "<<<END>>>\n"
        draft = parse_chunked_draft(content, statement="P=>Q")
        self.assertEqual(draft["proof"], body)
        self.assertFalse(draft["review_ready"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_draft_artifacts(root, content, draft)
            self.assertEqual((root / "draft_raw.txt").read_bytes(), content.encode("utf-8"))
            self.assertEqual((root / "draft_body.md").read_bytes(), body.encode("utf-8"))
            stored = json.loads((root / "draft.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["proof"], body)
            self.assertEqual(stored["body_sha256"], hashlib.sha256(body.encode("utf-8")).hexdigest())
        for invalid in ("", '<<<META>>>\n{"kind":"complete"}\n<<<BODY>>>\nbody\n', '<<<META>>>\n{bad}\n<<<BODY>>>\nbody\n<<<END>>>\n'):
            salvaged = salvage_chunked_draft(invalid)
            self.assertFalse(salvaged["complete_candidate"])

    def test_T03_real_history_separates_math_technical_and_negative(self) -> None:
        """Input: real 2026-12-17 replay. Expected: math/technical/negative facts remain distinct."""
        for problem_id in ("V2_02", "V6_03"):
            view = _view(problem_id)
            self.assertTrue(view["review"]["math_findings"])
            self.assertTrue(view["execution"]["technical_failures"])
        v7 = _view("V7_02")
        self.assertTrue(v7["review"]["negative_controls"])
        self.assertTrue(v7["review"]["math_findings"])
        self.assertTrue(all("/actual_" in finding["source"] for finding in v7["review"]["math_findings"]))
        self.assertFalse(any("nc_" in finding["source"] for finding in v7["review"]["math_findings"]))
        self.assertEqual(_view("V1_05")["execution"]["technical_failures"][0]["stage"], "verify_actual")
        self.assertEqual(_view("V5_04")["execution"]["technical_failures"][-1]["stage"], "verify_negative_control")

    def test_T04_v5_03_condition_consistent_and_tamper_rejected(self) -> None:
        """Input: real V5_03 draft plus synthetic tamper. Expected: H identical in three statements."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "V5_03"
            result = build_v5_03_conditional_pack(PROJECT_ROOT, out)
            packet = json.loads((out / "review_packet.json").read_text(encoding="utf-8"))
            self.assertFalse(result["is_original_proven"])
            self.assertEqual(packet["problem_version"], packet["review_statement_sha256"])
            self.assertNotEqual(packet["problem_version"], packet["original_statement_sha256"])
            self.assertEqual(packet["candidate_statement"], packet["review_statement"])
            self.assertEqual(packet["review_statement"], packet["final_statement"])
            for assumption in packet["assumptions"]:
                self.assertIn(assumption, packet["candidate_statement"])
                self.assertIn(assumption, render_review_preview(packet, stage="actual"))
                self.assertIn(assumption, render_review_preview(packet, stage="final"))
            with self.assertRaises(ValueError):
                build_conditional_proposition(packet["original_statement"], [], packet["proof"])
            with self.assertRaises(ValueError):
                build_conditional_proposition(
                    packet["original_statement"],
                    packet["assumptions"],
                    packet["proof"],
                    expected_original_sha256="0" * 64,
                )

    def test_T05_dependency_evidence_cycles_and_downstream(self) -> None:
        """Input: real V6_01/V5_03 packs plus synthetic graph. Expected: missing/tampered/cyclic reuse blocked."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = build_v6_01_dependency_pack(PROJECT_ROOT, root / "V6_01")
            preview = (root / "V6_01" / "final_review_preview.md").read_text(encoding="utf-8")
            self.assertIn("V1_04", preview)
            self.assertIn("Lemma 4", preview)
            self.assertIn("proof_sha256", preview)
            self.assertNotEqual(result["proof_sha256"], result["blueprint_sha256"])
            build_v5_03_conditional_pack(PROJECT_ROOT, root / "V5_03")
            manifest = json.loads((root / "V5_03" / "dependency_manifest.json").read_text(encoding="utf-8"))
            statuses = {item["dependency_id"]: item["status"] for item in manifest["dependencies"]}
            self.assertEqual(statuses["V4_03"], "missing")
            self.assertEqual(statuses["V4_04"], "missing")
            self.assertEqual(statuses["V4_05"], "final_not_approved")
        missing = build_dependency_manifest(problem_id="P", body_calls=[{"dependency_id": "D"}], evidence_index={})
        self.assertEqual(missing["dependencies"][0]["status"], "missing")
        self.assertFalse(missing["ready_for_final_review"])
        self.assertTrue(detect_cycles({"A": ["B"], "B": ["A"]}))
        self.assertEqual(downstream_impacts({"A": [], "B": ["A"], "C": ["B"]}, "A"), ["B", "C"])

    def test_T06_revision_does_not_inherit_and_missing_final_visible(self) -> None:
        """Input: real V6_02 and five budget-skipped finals. Expected: old review cannot authorize new hash."""
        v6_02 = _view("V6_02")
        old_hash = v6_02["artifact"]["proof_sha256"]
        self.assertTrue(any(item["label"] == "actual_2" and item["verdict"] == "correct" for item in v6_02["review"]["actual"]))
        self.assertTrue(_gate(final_review_proof_sha256=old_hash, current_proof_sha256="f" * 64))
        missing = [view["problem_id"] for view in _index()["problems"] if view["review"]["final"]["status"] == "skipped_budget"]
        self.assertEqual(set(missing), {"V1_01", "V2_01", "V3_01", "V3_02", "V5_01"})
        self.assertTrue(all(_view(problem_id)["review"]["final"]["status"] == "skipped_budget" for problem_id in missing))

    def test_T07_subproblem_stable_common_balls_stop_and_restart(self) -> None:
        """Input: synthetic restart/failure plus V4_04 template. Expected: stable IDs, shared balls, stop rule."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kwargs = dict(parent_id="V4_04", parent_version="v1", original_statement="P=>Q", request_budget=10)
            store = SubproblemStore(root, **kwargs)
            items = build_v4_04_subproblems(store)
            self.assertEqual(len({item["shared_selection_id"] for item in items}), 1)
            self.assertEqual(items[1]["requires_same_selection_from"], items[0]["subproblem_id"])
            self.assertEqual(items[2]["requires_same_selection_from"], items[0]["subproblem_id"])
            self.assertFalse(store.record_attempt(items[0]["subproblem_id"], "failed", new_derivation=False))
            reopened = SubproblemStore(root, **kwargs)
            same = reopened.derive(items[0])
            self.assertEqual(same["subproblem_id"], items[0]["subproblem_id"])
            self.assertEqual(same["fingerprint"], items[0]["fingerprint"])
            self.assertEqual(same["attempts"], 1)
            self.assertEqual(reopened.budget_used(), 1)
            self.assertTrue(reopened.record_attempt(items[0]["subproblem_id"], "failed", new_derivation=False))
            self.assertTrue(reopened.stop_whole_rewrite())
            self.assertFalse(reopened.attempt_allowed(items[0]["subproblem_id"]))

    def test_T08_double_replay_and_historical_hashes(self) -> None:
        """Input: real A/B replay and hash baseline. Expected: byte-identical outputs; 575 protected files unchanged."""
        def manifest(root: Path) -> dict[str, str]:
            return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}

        history_a = PROJECT_ROOT / "offline_runs" / "replay_20261217_A"
        history_b = PROJECT_ROOT / "offline_runs" / "replay_20261217_B"
        previews_a = PROJECT_ROOT / "offline_runs" / "offline_previews_20261217_A"
        previews_b = PROJECT_ROOT / "offline_runs" / "offline_previews_20261217_B"
        self.assertEqual(manifest(history_a), manifest(history_b))
        self.assertEqual(manifest(previews_a), manifest(previews_b))
        baseline = json.loads((PROJECT_ROOT / "offline_runs" / "_backups" / "20261217T114925Z" / "historical_hashes_before.json").read_text(encoding="utf-8"))
        protected = {key: value for key, value in baseline.items() if key.startswith(("runs/", "lemma_library/", "batch_configs/"))}
        self.assertEqual(len(protected), 575)
        for relative, expected in protected.items():
            path = PROJECT_ROOT / relative
            self.assertTrue(path.is_file(), relative)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected["sha256"], relative)
        self.assertEqual(list(previews_a.rglob("blueprint_verified.md")), [])

    def test_T09_strict_publication_gate_unbypassable(self) -> None:
        """Input: synthetic invalid publication packets. Expected: every invalid packet blocked."""
        self.assertEqual(_gate(), [])
        non_200 = _valid_verification()
        non_200["http_status"] = 500
        self.assertTrue(_gate(verification=non_200))
        missing = _valid_verification()
        del missing["report"]["verification_report"]["gaps"]
        self.assertTrue(_gate(verification=missing))
        self.assertTrue(_gate(final_review={"approved": True, "issues": [], "simulated": True}))
        self.assertTrue(_gate(current_proof_sha256="c" * 64))
        self.assertTrue(_gate(final_review_statement_sha256="c" * 64))
        self.assertTrue(_gate(final_review={"approved": True, "issues": [], "status": "skipped_budget"}))
        self.assertTrue(_gate(negative_control_executed=False))
        self.assertTrue(_gate(negative_control_rejected=False))
        self.assertTrue(_gate(proof_status="conditional", is_original_claim=True))
        self.assertTrue(_gate(final_review=None))


if __name__ == "__main__":
    unittest.main()

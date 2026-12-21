import json

from rethlas_step5.multiroute_acceptance import DEMO_TEST_KEY, run_public_demo
from rethlas_step5.multiroute_evidence import EvidenceLibrary
from rethlas_step5.multiroute_scheduler import MultirouteScheduler


def test_public_demo_reports_failed_when_same_model_guard_breaks(tmp_path, monkeypatch):
    def allow_pending_reference(self, evidence_id, route_id, location, satisfied_conditions):
        return {"reference_id": "forged", "evidence_id": evidence_id, "route_id": route_id,
                "location": location, "satisfied_conditions": satisfied_conditions or []}

    monkeypatch.setattr(EvidenceLibrary, "reference", allow_pending_reference)
    report = run_public_demo(tmp_path / "demo", approve=False)
    assert report["status"] == "failed"
    assert report["same_model_citation_rejected"] is False
    saved = json.loads((tmp_path / "demo" / "acceptance_report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert saved["safety_checks"]["same_model_citation_rejected"] is False


def test_public_demo_reports_failed_when_pause_resume_invariant_breaks(tmp_path, monkeypatch):
    monkeypatch.setattr(MultirouteScheduler, "pause", lambda self, reason="operator": None)
    report = run_public_demo(tmp_path / "demo", approve=False)
    assert report["status"] == "failed"
    assert report["pause_resume"]["A_B_completed_before_C_resume"] is False
    saved = json.loads((tmp_path / "demo" / "acceptance_report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert saved["safety_checks"]["pause_resume_preserved"] is False


def test_public_demo_signing_key_is_explicit_and_never_persisted(tmp_path):
    root = tmp_path / "demo"
    report = run_public_demo(root, approve=True)
    assert report["status"] == "passed"
    assert all(DEMO_TEST_KEY not in path.read_bytes() for path in root.rglob("*") if path.is_file())
    events = [json.loads(line) for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(event["kind"] == "evidence_approve" and event.get("signature") for event in events)


def test_public_demo_once_keeps_same_model_recognition_pending(tmp_path):
    report = run_public_demo(tmp_path / "demo1", approve=False)
    assert report["status"] == "passed"
    assert report["routes"]["A"]["retained_local_result"].startswith("L(k)")
    assert report["routes"]["A"]["failed_stronger_claim"] == "S_n<=1/2"
    assert report["routes"]["A"]["counterexample_n"] == 2
    assert report["approved_count"] == 0
    assert report["same_model_citation_rejected"] is True
    assert report["help_request"]["contains_proof"] is False


def test_public_demo_unapproved_still_executes_ab_round_two(tmp_path):
    root = tmp_path / "demo"
    report = run_public_demo(root, approve=False)
    assert report["status"] == "passed"
    events = [json.loads(line) for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    round_two = [event["payload"] for event in events
                 if event.get("kind") == "checkpoint" and event["payload"].get("cycle") == 2]
    assert any({"A", "B"} <= set(payload.get("candidates", {})) for payload in round_two)
    assert any("C" in payload.get("candidates", {}) for payload in round_two)


def test_public_demo_twice_cites_approved_version_and_revocation_marks_review(tmp_path):
    report = run_public_demo(tmp_path / "demo2", approve=True)
    assert report["status"] == "passed"
    assert report["approved_count"] == 1
    assert report["routes"]["B"]["used_evidence_id"]
    assert report["routes"]["B"]["algebra_step"].startswith("1/(n+1)-1/")
    assert report["revocation"]["affected_reference_state"] == "needs_review"
    assert report["pause_resume"]["A_B_completed_before_C_resume"] is True
    assert report["pause_resume"]["C_kept_original_run"] is True

import base64
import hashlib
import hmac
import json
import threading

import pytest

from rethlas_step5.multiroute import GroupStore, MultirouteError, canonical_bytes, canonical_hash
from rethlas_step5.multiroute_auth import sign_attestation
from rethlas_step5.multiroute_evidence import EvidenceLibrary
from rethlas_step5.multiroute_history import sign_history_attestation
from test_multiroute_core import group_data, route_data
from test_multiroute_history import evidence_entry


TEST_KEY = b"offline-evidence-test-key-32bytes!"
TEST_REVIEWERS = {"test-independent-reviewer"}


def setup_library(tmp_path, allow_test=True):
    store = GroupStore.create(tmp_path, group_data())
    for route in "ABC":
        store.add_route(route_data(route))
    return store, EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=allow_test,
                                  independent_reviewers=TEST_REVIEWERS)


def approvals(item):
    actual = {"name": "actual_1", "verdict": "correct", "critical_errors": [], "gaps": [],
              "reviewer": "actual-reviewer", "reviewer_version": "actual-1",
              "proof_sha256": item["proof_sha256"], "statement_sha256": item["statement_sha256"]}
    final = {"approved": True, "issues": [], "reviewer": "test-independent-reviewer", "reviewer_version": "test-review-1",
             "proof_sha256": item["proof_sha256"], "statement_sha256": item["statement_sha256"]}
    return actual, final


def conditional_package(*conditions):
    return [{"condition": condition, "basis": f"assumption {condition}",
             "location": "proof hypothesis", "unresolved": True}
            for condition in conditions]


def _store_bytes(store):
    return {path.relative_to(store.path).as_posix(): path.read_bytes()
            for path in store.path.rglob("*") if path.is_file()}


def test_evidence_requires_explicit_approval_key(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    with pytest.raises(MultirouteError, match="approval key"):
        EvidenceLibrary(store, allow_test_evidence=False)


def _rewrite_evidence_chain(store, mutate, *, drop_kind=None, update_head=True):
    rows = store._rows("events.jsonl")
    previous = None
    kept_rows = []
    evidence_rows = []
    for row in rows:
        if not row.get("kind", "").startswith("evidence_"):
            kept_rows.append(row)
            continue
        if row.get("kind") == drop_kind:
            continue
        mutate(row)
        row["previous_hash"] = previous
        row["event_hash"] = canonical_hash({"kind": row["kind"], "payload": row["payload"],
                                            "previous_hash": previous})
        previous = row["event_hash"]
        evidence_rows.append(row)
        kept_rows.append(row)
    (store.path / "events.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                for row in kept_rows), encoding="utf-8")
    head_path = store.path / "evidence_chain_head.json"
    if update_head and evidence_rows and head_path.exists():
        head_path.write_text(json.dumps({"token": sign_attestation({
            "kind": "rethlas.evidence_chain_head", "schema_version": 1,
            "event_hash": previous, "previous_hash": evidence_rows[-1]["previous_hash"],
            "sequence": len(evidence_rows)}, TEST_KEY)}), encoding="utf-8")


def _erase_evidence_history(store):
    # Without an external anchor, this is indistinguishable from a crash after
    # content creation but before the submission event was appended.
    rows = store._rows("events.jsonl")
    (store.path / "events.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows if not row.get("kind", "").startswith("evidence_")), encoding="utf-8")
    (store.path / "evidence_chain_head.json").unlink(missing_ok=True)


def test_approval_is_hmac_signed_and_key_never_enters_ledger(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    approved = lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                           trusted_history=False, source="control")
    event = lib._events("evidence_approve")[0]
    assert isinstance(event.get("signature"), str) and event["signature"]
    assert approved["status"] == "approved"
    assert EvidenceLibrary(store, approval_key=TEST_KEY,
                           independent_reviewers=TEST_REVIEWERS)._get(item["evidence_id"])["status"] == "approved"
    assert all(TEST_KEY not in path.read_bytes() for path in store.path.rglob("*") if path.is_file())
    with pytest.raises(MultirouteError, match="signature"):
        EvidenceLibrary(store, approval_key=b"w" * 32,
                        independent_reviewers=TEST_REVIEWERS)._get(item["evidence_id"])


@pytest.mark.parametrize("mode", ["missing", "tampered"])
def test_loading_rejects_missing_or_tampered_approval_signature(tmp_path, mode):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                trusted_history=False, source="control")

    def mutate(event):
        if mode == "missing":
            event.pop("signature", None)
        else:
            signature = event.get("signature", "")
            event["signature"] = (("A" if signature[0] != "A" else "B") + signature[1:]
                                  if signature else "invalid")

    _rewrite_evidence_chain(store, mutate)
    with pytest.raises(MultirouteError, match="signature"):
        lib.reference(item["evidence_id"], "B", "step", [])


def test_loading_revalidates_signed_approval_semantics(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                trusted_history=False, source="control")

    def mutate(event):
        if event["kind"] == "evidence_approve":
            event["payload"]["review"]["final"]["proof_sha256"] = "0" * 64
            body = canonical_bytes({"kind": event["kind"], "payload": event["payload"]})
            event["signature"] = base64.urlsafe_b64encode(
                hmac.new(TEST_KEY, body, hashlib.sha256).digest()).rstrip(b"=").decode("ascii")

    _rewrite_evidence_chain(store, mutate)
    with pytest.raises(MultirouteError, match="final review hash"):
        lib.reference(item["evidence_id"], "B", "step", [])


def history_attestation(item, *, source="multiroute-history/V1_04", actual=None, final=None):
    actual, final = approvals(item) if actual is None else (actual, final)
    return sign_attestation({"actual": actual, "final": final, "source": source}, TEST_KEY)


def test_trusted_history_approval_requires_signed_attestation(tmp_path):
    _, lib = setup_library(tmp_path / "production", allow_test=False)
    item = lib.submit("A", "S<1", "telescoping", evidence_type="trusted_history",
                      trusted_history=True)
    actual, final = approvals(item)
    with pytest.raises(MultirouteError, match="attestation"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="trusted_history",
                    trusted_history=True, source="caller-self-report")
    assert lib._get(item["evidence_id"])["status"] == "pending"


def test_trusted_history_uses_only_verified_attestation_fields(tmp_path):
    lib, item, signed, _ = trusted_history_setup(tmp_path)
    forged_actual = {"name": "actual_forged", "verdict": "wrong", "critical_errors": ["x"], "gaps": ["y"]}
    forged_final = {"approved": False, "issues": ["forged"]}
    approved = lib.approve(item["evidence_id"], forged_actual, forged_final,
                           evidence_type="trusted_history", trusted_history=True,
                           source="caller-self-report", attestation=signed["token"])
    assert approved["status"] == "approved"
    assert approved["review"]["actual"]["name"] == "actual_1"
    assert approved["review"]["actual"]["verdict"] == "correct"
    assert approved["review"]["final"]["reviewer"] == "codex-offline-reviewer"
    assert approved["review"]["source"] == "lemma_library/V1_04.json"
    assert EvidenceLibrary(lib.store, approval_key=TEST_KEY, allow_test_evidence=False,
                           independent_reviewers={"codex-offline-reviewer"})._get(item["evidence_id"])["status"] == "approved"


@pytest.mark.parametrize("mode", ["malformed", "wrong_key"])
def test_trusted_history_rejects_invalid_attestation(tmp_path, mode):
    _, lib = setup_library(tmp_path / "production", allow_test=False)
    item = lib.submit("A", "S<1", "telescoping", evidence_type="trusted_history",
                      trusted_history=True)
    actual, final = approvals(item)
    token = "not-an-attestation" if mode == "malformed" else history_attestation(item, actual=actual, final=final)
    if mode == "wrong_key":
        token = sign_attestation({"actual": actual, "final": final, "source": "forged"}, b"x" * 32)
    with pytest.raises(MultirouteError, match="attestation"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="trusted_history",
                    trusted_history=True, source="caller", attestation=token)
    assert lib._get(item["evidence_id"])["status"] == "pending"


def test_trusted_history_attestation_must_match_evidence_hashes(tmp_path):
    lib, item, signed, _ = trusted_history_setup(tmp_path)
    payload = json.loads(json.dumps(signed["payload"]))
    payload["records"][0]["proof_sha256"] = "0" * 64
    token = sign_attestation(payload, TEST_KEY)
    with pytest.raises(MultirouteError, match="history"):
        lib.approve(item["evidence_id"], {}, {}, evidence_type="trusted_history",
                    trusted_history=True, source="caller", attestation=token)
    assert lib._get(item["evidence_id"])["status"] == "pending"


def test_loading_reverifies_persisted_history_attestation(tmp_path):
    lib, item, signed, _ = trusted_history_setup(tmp_path)
    lib.approve(item["evidence_id"], {}, {}, evidence_type="trusted_history",
                trusted_history=True, source="caller", attestation=signed["token"])

    def mutate(event):
        if event["kind"] == "evidence_approve":
            event["payload"]["review"]["attestation"] = "tampered"
            body = canonical_bytes({"kind": event["kind"], "payload": event["payload"]})
            event["signature"] = base64.urlsafe_b64encode(
                hmac.new(TEST_KEY, body, hashlib.sha256).digest()).rstrip(b"=").decode("ascii")

    _rewrite_evidence_chain(lib.store, mutate)
    with pytest.raises(MultirouteError, match="attestation"):
        lib.reference(item["evidence_id"], item["route_id"], "step", [])


def test_loading_rejects_persisted_fields_that_disagree_with_attestation(tmp_path):
    lib, item, signed, _ = trusted_history_setup(tmp_path)
    lib.approve(item["evidence_id"], {}, {}, evidence_type="trusted_history",
                trusted_history=True, source="caller", attestation=signed["token"])

    def mutate(event):
        if event["kind"] == "evidence_approve":
            event["payload"]["review"]["final"]["proof_sha256"] = "0" * 64
            body = canonical_bytes({"kind": event["kind"], "payload": event["payload"]})
            event["signature"] = base64.urlsafe_b64encode(
                hmac.new(TEST_KEY, body, hashlib.sha256).digest()).rstrip(b"=").decode("ascii")

    _rewrite_evidence_chain(lib.store, mutate)
    with pytest.raises(MultirouteError, match="attestation"):
        lib.reference(item["evidence_id"], item["route_id"], "step", [])


def test_production_requires_explicit_independent_reviewer_allowlist(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    with pytest.raises(MultirouteError, match="independent reviewer"):
        EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=False)


def test_same_model_cannot_approve_with_independent_role_label(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping", reviewer="step5_same_model",
                      reviewer_version="step5-test")
    actual, final = approvals(item)
    final["reviewer"] = "independent"
    with pytest.raises(MultirouteError, match="reviewer"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                    trusted_history=False, source="control")
    assert lib._get(item["evidence_id"])["status"] == "pending"


def test_final_reviewer_must_differ_from_submit_reviewer(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping", reviewer="test-independent-reviewer",
                      reviewer_version="submit-1")
    actual, final = approvals(item)
    with pytest.raises(MultirouteError, match="differ"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                    trusted_history=False, source="control")
    assert lib._get(item["evidence_id"])["status"] == "pending"


def test_final_review_must_bind_the_approved_statement_and_proof(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    final["proof_sha256"] = "0" * 64
    with pytest.raises(MultirouteError, match="final review hash"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                    trusted_history=False, source="control")
    assert lib._get(item["evidence_id"])["status"] == "pending"


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_allow_test_evidence_requires_a_real_boolean(tmp_path, value):
    store = GroupStore.create(tmp_path, group_data())
    with pytest.raises(MultirouteError, match="allow_test_evidence.*boolean"):
        EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=value,
                        independent_reviewers=TEST_REVIEWERS)


@pytest.mark.parametrize("value", [False, True])
def test_allow_test_evidence_accepts_real_booleans(tmp_path, value):
    store = GroupStore.create(tmp_path, group_data())
    assert EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=value,
                           independent_reviewers=TEST_REVIEWERS).allow_test_evidence is value


def test_approval_cannot_relabel_route_evidence_as_trusted_history(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping", source="route-A-round-1")
    actual, final = approvals(item)
    with pytest.raises(MultirouteError, match="origin"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="trusted_history",
                    trusted_history=True, source="forged-history")
    assert lib._get(item["evidence_id"])["status"] == "pending"
    assert lib.snapshot_for_route("B")["approved"] == []


def test_synthetic_test_evidence_cannot_be_relabeled_as_trusted_history(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping", evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(item)
    with pytest.raises(MultirouteError, match="origin"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="trusted_history",
                    trusted_history=True, source="forged-history")
    assert lib._get(item["evidence_id"])["status"] == "pending"


def test_evidence_origin_is_part_of_the_immutable_identity(tmp_path):
    _, lib = setup_library(tmp_path)
    route = lib.submit("A", "S<1", "telescoping", evidence_type="route", trusted_history=False)
    synthetic = lib.submit("A", "S<1", "telescoping", evidence_type="synthetic_test", trusted_history=False)
    trusted = lib.submit("A", "S<1", "telescoping", evidence_type="trusted_history", trusted_history=True)
    assert len({route["evidence_id"], synthetic["evidence_id"], trusted["evidence_id"]}) == 3
    assert (route["evidence_type"], route["trusted_history"]) == ("route", False)
    assert (synthetic["evidence_type"], synthetic["trusted_history"]) == ("synthetic_test", False)
    assert (trusted["evidence_type"], trusted["trusted_history"]) == ("trusted_history", True)


@pytest.mark.parametrize("evidence_type,trusted_history,allow_test", [
    ("route", False, False),
    ("synthetic_test", False, True),
    ("trusted_history", True, False),
])
def test_valid_evidence_origins_remain_approvable(tmp_path, evidence_type, trusted_history, allow_test):
    if evidence_type == "trusted_history":
        lib, item, signed, _ = trusted_history_setup(tmp_path)
        approved = lib.approve(item["evidence_id"], {}, {}, evidence_type=evidence_type,
                               trusted_history=trusted_history, source="control", attestation=signed["token"])
        assert approved["status"] == "approved"
        assert approved["review"]["evidence_type"] == evidence_type
        assert approved["review"]["trusted_history"] is trusted_history
        assert lib.reference(approved["evidence_id"], item["route_id"], "step", [])["evidence_id"] == approved["evidence_id"]
        return
    _, lib = setup_library(tmp_path, allow_test=allow_test)
    item = lib.submit("A", "S<1", "telescoping", evidence_type=evidence_type,
                      trusted_history=trusted_history)
    actual, final = approvals(item)
    approved = lib.approve(item["evidence_id"], actual, final, evidence_type=evidence_type,
                           trusted_history=trusted_history, source="control")
    assert approved["status"] == "approved"
    assert approved["review"]["evidence_type"] == evidence_type
    assert approved["review"]["trusted_history"] is trusted_history
    assert lib.reference(approved["evidence_id"], "B", "step", [])["evidence_id"] == approved["evidence_id"]


@pytest.mark.parametrize("evidence_type,trusted_history", [
    ("trusted_history", False),
    ("trusted_history", "true"),
    ("route", True),
    ("synthetic_test", True),
    ("synthetic_test", 0),
])
def test_submit_rejects_invalid_origin_combinations(tmp_path, evidence_type, trusted_history):
    _, lib = setup_library(tmp_path)
    with pytest.raises(MultirouteError):
        lib.submit("A", "S<1", "telescoping", evidence_type=evidence_type,
                   trusted_history=trusted_history)


def test_production_loading_synthetic_test_evidence_fails_closed(tmp_path):
    store, test_lib = setup_library(tmp_path)
    item = test_lib.submit("A", "S<1", "telescoping", evidence_type="synthetic_test",
                           trusted_history=False)
    actual, final = approvals(item)
    item = test_lib.approve(item["evidence_id"], actual, final, evidence_type="synthetic_test",
                            trusted_history=False, source="test-library")
    production = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=False,
                                 independent_reviewers=TEST_REVIEWERS)
    with pytest.raises(MultirouteError, match="test evidence"):
        production._get(item["evidence_id"])
    with pytest.raises(MultirouteError, match="test evidence"):
        production.snapshot_for_route("B")
    with pytest.raises(MultirouteError, match="test evidence"):
        production.reference(item["evidence_id"], "B", "step", [])


def test_same_model_recognition_never_becomes_citable(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "1/(k(k+1))=1/k-1/(k+1)", "partial fractions", reviewer="step5_same_model", reviewer_version="step5-test")
    assert item["status"] == "pending"
    assert lib.snapshot_for_route("B")["approved"] == []
    with pytest.raises(MultirouteError):
        lib.reference(item["evidence_id"], "B", "round-1-step-2", [])


def test_approved_version_can_be_cited_and_revocation_marks_downstream(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping", evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(item)
    approved = lib.approve(item["evidence_id"], actual, final, evidence_type="synthetic_test",
                           trusted_history=False, source="test-library")
    reference = lib.reference(approved["evidence_id"], "B", "round-1-step-2", [])
    assert reference["evidence_id"] == approved["evidence_id"]
    assert lib.snapshot_for_route("B")["approved"][0]["evidence_id"] == approved["evidence_id"]
    lib.revoke(approved["evidence_id"], "test revocation")
    assert lib.reference_state(reference["reference_id"]) == "needs_review"
    assert lib.snapshot_for_route("B")["approved"] == []
    with pytest.raises(MultirouteError):
        lib.reference(approved["evidence_id"], "C", "round-2-step-1", [])


@pytest.mark.parametrize("source", ["synthetic_test", "test-library", "isolated-test-library"])
def test_production_submit_rejects_test_source_markers(tmp_path, source):
    _, production = setup_library(tmp_path / "production", allow_test=False)
    with pytest.raises(MultirouteError, match="test evidence"):
        production.submit("A", "S<1", "telescoping", evidence_type="route",
                          trusted_history=False, source=source)
    assert production.pending() == []


def test_isolated_test_library_can_use_explicit_test_markers(tmp_path):
    _, lib = setup_library(tmp_path / "test", allow_test=True)
    item = lib.submit("A", "S<1", "telescoping", evidence_type="route",
                      trusted_history=False, source="test-library")
    actual, final = approvals(item)
    approved = lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                           trusted_history=False, source="test-library")
    assert approved["status"] == "approved"


def test_production_loading_rejects_test_source_markers(tmp_path):
    store, test_lib = setup_library(tmp_path, allow_test=True)
    item = test_lib.submit("A", "S<1", "telescoping", evidence_type="route",
                           trusted_history=False, source="test-library")
    actual, final = approvals(item)
    item = test_lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                            trusted_history=False, source="test-library")
    production = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=False,
                                 independent_reviewers=TEST_REVIEWERS)
    with pytest.raises(MultirouteError, match="test evidence"):
        production._get(item["evidence_id"])


def test_production_rejects_test_evidence_and_missing_review_fields(tmp_path):
    _, production = setup_library(tmp_path / "prod", allow_test=False)
    with pytest.raises(MultirouteError, match="test evidence"):
        production.submit("A", "S<1", "telescoping", evidence_type="synthetic_test", trusted_history=False)
    _, lib = setup_library(tmp_path / "test")
    item = lib.submit("A", "S<1", "telescoping", evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(item)
    del actual["gaps"]
    with pytest.raises(MultirouteError):
        lib.approve(item["evidence_id"], actual, final, evidence_type="synthetic_test",
                    trusted_history=False, source="test-library")
    actual, final = approvals(item)
    final["approved"] = "true"
    with pytest.raises(MultirouteError):
        lib.approve(item["evidence_id"], actual, final, evidence_type="synthetic_test",
                    trusted_history=False, source="test-library")


def test_forged_approval_event_does_not_authorize_citation(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    store.append_event("evidence_approve", {"evidence_id": item["evidence_id"], "review": {
        "actual": actual, "final": final, "evidence_type": "synthetic_test", "source": "forged"}})
    with pytest.raises(MultirouteError):
        lib.reference(item["evidence_id"], "B", "step", [])


def test_tampered_evidence_content_cannot_be_cited(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping", evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(item)
    item = lib.approve(item["evidence_id"], actual, final, evidence_type="synthetic_test",
                       trusted_history=False, source="test-library")
    path = store.path / "evidence" / f'{item["evidence_id"]}.json'
    content = json.loads(path.read_text(encoding="utf-8"))
    content["proof"] = "forged"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(MultirouteError, match="integrity"):
        lib.reference(item["evidence_id"], "B", "step", [])


@pytest.mark.parametrize("field,value", [
    ("evidence_type", "trusted_history"),
    ("trusted_history", True),
])
def test_tampered_evidence_origin_cannot_be_cited(tmp_path, field, value):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping", evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(item)
    item = lib.approve(item["evidence_id"], actual, final, evidence_type="synthetic_test",
                       trusted_history=False, source="test-library")
    path = store.path / "evidence" / f'{item["evidence_id"]}.json'
    content = json.loads(path.read_text(encoding="utf-8"))
    content[field] = value
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(MultirouteError, match="integrity"):
        lib.reference(item["evidence_id"], "B", "step", [])


def test_conditional_submission_requires_bound_condition_package(tmp_path):
    _, lib = setup_library(tmp_path)
    with pytest.raises(MultirouteError, match="conditional package"):
        lib.submit("A", "(P and H) implies Q", "argument", assumptions=["H"],
                   evidence_type="synthetic_test", trusted_history=False)
    assert lib.pending() == []


def test_conditional_package_tampering_is_rejected_on_reload(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "(P and H) implies Q", "argument", assumptions=["H"],
                      conditional_assumptions=conditional_package("H"),
                      evidence_type="synthetic_test", trusted_history=False)
    path = store.path / "evidence" / f"{item['evidence_id']}.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["conditional_assumptions"][0]["basis"] = "forged basis"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(MultirouteError, match="integrity mismatch"):
        lib._get(item["evidence_id"])


def test_conditional_evidence_requires_exact_condition_discharge(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "(P and H) implies Q", "argument", assumptions=["H"],
                      conditional_assumptions=conditional_package("H"),
                      evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(item)
    item = lib.approve(item["evidence_id"], actual, final, evidence_type="synthetic_test",
                       trusted_history=False, source="test-library")
    with pytest.raises(MultirouteError):
        lib.reference(item["evidence_id"], "B", "step-1", [])
    ref = lib.reference(item["evidence_id"], "B", "step-1", ["H"])
    assert ref["satisfied_conditions"] == ["H"]


@pytest.mark.parametrize("conditions", [
    "H", b"H", bytearray(b"H"), ("H",), None, {"H"}, 1,
    ["H", 1], [["H"]], [{"condition": "H"}],
])
def test_reference_rejects_non_list_or_non_string_conditions_without_writes(tmp_path, conditions):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "(P and H) implies Q", "argument", assumptions=["H"],
                      conditional_assumptions=conditional_package("H"),
                      evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(item)
    item = lib.approve(item["evidence_id"], actual, final, evidence_type="synthetic_test",
                       trusted_history=False, source="test-library")
    before = _store_bytes(store)

    with pytest.raises(MultirouteError, match="list of strings"):
        lib.reference(item["evidence_id"], "B", "step-1", conditions)

    assert _store_bytes(store) == before
    assert lib._events("evidence_reference") == []


def test_reference_preserves_valid_condition_list_and_writes_one_event(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "(P and H) implies Q", "argument", assumptions=["H"],
                      conditional_assumptions=conditional_package("H"),
                      evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(item)
    item = lib.approve(item["evidence_id"], actual, final, evidence_type="synthetic_test",
                       trusted_history=False, source="test-library")

    ref = lib.reference(item["evidence_id"], "B", "step-1", ["H"])

    assert ref["satisfied_conditions"] == ["H"]
    events = lib._events("evidence_reference")
    assert len(events) == 1
    assert events[0]["payload"]["satisfied_conditions"] == ["H"]


def test_reference_requires_recursively_merged_dependency_conditions(tmp_path):
    _, lib = setup_library(tmp_path)
    base = lib.submit("A", "base", "proof", assumptions=["H1"],
                      conditional_assumptions=conditional_package("H1"),
                      evidence_type="route", trusted_history=False)
    actual, final = approvals(base)
    base = lib.approve(base["evidence_id"], actual, final, evidence_type="route",
                       trusted_history=False, source="route")
    child = lib.submit("B", "child", "proof", assumptions=["H2"], dependencies=[base["evidence_id"]],
                       conditional_assumptions=conditional_package("H2"),
                       evidence_type="route", trusted_history=False)
    actual, final = approvals(child)
    child = lib.approve(child["evidence_id"], actual, final, evidence_type="route",
                        trusted_history=False, source="route")
    leaf = lib.submit("C", "leaf", "proof", assumptions=["H3"], dependencies=[child["evidence_id"]],
                      conditional_assumptions=conditional_package("H3"),
                      evidence_type="route", trusted_history=False)
    actual, final = approvals(leaf)
    leaf = lib.approve(leaf["evidence_id"], actual, final, evidence_type="route",
                       trusted_history=False, source="route")
    with pytest.raises(MultirouteError, match="unsatisfied conditions"):
        lib.reference(leaf["evidence_id"], "A", "step", ["H3"])
    assert leaf["required_conditions"] == ["H1", "H2", "H3"]
    ref = lib.reference(leaf["evidence_id"], "A", "step", ["H3", "H1", "H2"])
    assert ref["satisfied_conditions"] == ["H3", "H1", "H2"]
    snapshot = lib.snapshot_for_route("A")
    exported = next(item for item in snapshot["approved"] if item["evidence_id"] == leaf["evidence_id"])
    assert exported["required_conditions"] == ["H1", "H2", "H3"]


def test_review_queue_exports_recursively_merged_conditions(tmp_path):
    _, lib = setup_library(tmp_path)
    base = lib.submit("A", "base", "proof", assumptions=["H1"],
                      conditional_assumptions=conditional_package("H1"),
                      evidence_type="route", trusted_history=False)
    child = lib.submit("B", "child", "proof", assumptions=["H2"], dependencies=[base["evidence_id"]],
                       conditional_assumptions=conditional_package("H2"),
                       evidence_type="route", trusted_history=False)
    queue = lib.export_queue()
    exported = next(item for item in queue["pending"] if item["evidence_id"] == child["evidence_id"])
    assert exported["required_conditions"] == ["H1", "H2"]


def test_concurrent_duplicate_submission_preserves_all_sources(tmp_path):
    _, lib = setup_library(tmp_path)
    barrier = threading.Barrier(8)
    errors = []

    def submit(i):
        try:
            barrier.wait()
            lib.submit("A", "S<1", "same proof", source=f"source-{i}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=submit, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(lib.pending()) == 1
    assert set(lib.pending()[0]["sources"]) == {f"source-{i}" for i in range(8)}


def test_reference_and_revoke_are_serialized_by_storage_lock(tmp_path, monkeypatch):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    item = lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                       trusted_history=False, source="control")
    ref_lib = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=True,
                              independent_reviewers=TEST_REVIEWERS)
    revoke_lib = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=True,
                                 independent_reviewers=TEST_REVIEWERS)
    checked = threading.Event()
    release = threading.Event()
    revoke_done = threading.Event()
    errors = []
    original_emit = ref_lib._emit

    def paused_emit(kind, payload):
        if kind == "evidence_reference":
            checked.set()
            assert release.wait(timeout=3)
        return original_emit(kind, payload)

    def reference():
        try:
            ref_lib.reference(item["evidence_id"], "B", "step", [])
        except Exception as exc:
            errors.append(exc)

    def revoke():
        try:
            revoke_lib.revoke(item["evidence_id"], "withdrawn")
        except Exception as exc:
            errors.append(exc)
        finally:
            revoke_done.set()

    monkeypatch.setattr(ref_lib, "_emit", paused_emit)
    ref_thread = threading.Thread(target=reference)
    revoke_thread = threading.Thread(target=revoke)
    ref_thread.start()
    assert checked.wait(timeout=3)
    revoke_thread.start()
    revoke_done.wait(timeout=0.3)
    release.set()
    ref_thread.join(timeout=3)
    revoke_thread.join(timeout=3)
    assert not errors
    kinds = [event["kind"] for event in lib._events()]
    assert kinds.index("evidence_reference") < kinds.index("evidence_revoke")


def test_revoke_cannot_be_deleted_and_remaining_chain_reanchored(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    item = lib.approve(item["evidence_id"], *approvals(item), evidence_type="route",
                       trusted_history=False, source="control")
    lib.revoke(item["evidence_id"], "withdrawn")
    assert lib._get(item["evidence_id"])["status"] == "revoked"

    _rewrite_evidence_chain(store, lambda event: None, drop_kind="evidence_revoke",
                            update_head=False)
    assert "evidence_revoke" not in [event["kind"] for event in store._rows("events.jsonl")]

    with pytest.raises(MultirouteError, match="chain head"):
        lib.reference(item["evidence_id"], "B", "step", [])


@pytest.mark.parametrize("head_mode", ["original", "malformed", "wrong_key"])
def test_empty_event_stream_cannot_bypass_existing_authenticated_head(tmp_path, head_mode):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    lib.approve(item["evidence_id"], *approvals(item), evidence_type="route",
                trusted_history=False, source="control")
    events_path = store.path / "events.jsonl"
    rows = store._rows("events.jsonl")
    events_path.write_text("".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows if not row.get("kind", "").startswith("evidence_")), encoding="utf-8")
    if head_mode == "malformed":
        (store.path / "evidence_chain_head.json").write_text(json.dumps({"token": "invalid"}), encoding="utf-8")
    elif head_mode == "wrong_key":
        (store.path / "evidence_chain_head.json").write_text(json.dumps({"token": sign_attestation({
            "kind": "rethlas.evidence_chain_head", "schema_version": 1,
            "event_hash": None, "previous_hash": None, "sequence": 0,
        }, b"w" * 32)}), encoding="utf-8")

    with pytest.raises(MultirouteError, match="chain head"):
        lib.snapshot_for_route("B")
    with pytest.raises(MultirouteError, match="chain head"):
        lib.pending()


def test_empty_event_stream_and_content_cannot_bypass_existing_head(tmp_path):
    store, lib = setup_library(tmp_path)
    lib.submit("A", "S<1", "telescoping")
    (store.path / "events.jsonl").write_text("", encoding="utf-8")
    for path in (store.path / "evidence").glob("*.json"):
        path.unlink()

    with pytest.raises(MultirouteError, match="chain head"):
        lib.snapshot_for_route("B")
    with pytest.raises(MultirouteError, match="chain head"):
        lib.pending()


def test_submit_rejects_broken_chain_before_writing_content(tmp_path):
    store, lib = setup_library(tmp_path)
    lib.submit("A", "S<1", "telescoping")
    rows = store._rows("events.jsonl")
    (store.path / "events.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows if not row.get("kind", "").startswith("evidence_")), encoding="utf-8")
    assert (store.path / "evidence_chain_head.json").is_file()
    before = _store_bytes(store)
    content_before = set((store.path / "evidence").glob("*.json"))

    with pytest.raises(MultirouteError, match="chain head"):
        lib.submit("A", "S<2", "new proof")

    assert _store_bytes(store) == before
    assert set((store.path / "evidence").glob("*.json")) == content_before


def test_submit_to_new_library_writes_content_and_event(tmp_path):
    store, lib = setup_library(tmp_path)

    item = lib.submit("A", "S<1", "telescoping")

    assert (store.path / "evidence" / f'{item["evidence_id"]}.json').is_file()
    assert [event["payload"]["evidence_id"] for event in lib._events("evidence_submit")] == [item["evidence_id"]]
    assert item["status"] == "pending"


def test_new_library_without_chain_head_has_empty_snapshot(tmp_path):
    _, lib = setup_library(tmp_path)

    assert lib.snapshot_for_route("B")["approved"] == []
    assert lib.pending() == []


def test_evidence_chain_requires_authenticated_head(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    lib.approve(item["evidence_id"], *approvals(item), evidence_type="route",
                trusted_history=False, source="control")
    (store.path / "evidence_chain_head.json").unlink(missing_ok=True)

    with pytest.raises(MultirouteError, match="chain head"):
        lib.reference(item["evidence_id"], "B", "step", [])


def test_approve_rejects_orphan_content_before_emitting_event(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    _erase_evidence_history(store)
    assert lib._get(item["evidence_id"])["status"] == "pending"
    before = _store_bytes(store)

    with pytest.raises(MultirouteError, match="no submission"):
        lib.approve(item["evidence_id"], *approvals(item), evidence_type="route",
                    trusted_history=False, source="control")

    assert _store_bytes(store) == before
    assert lib._events() == []


def test_orphan_content_remains_reconcilable_by_resubmission(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping", source="crashed-source")
    content_path = store.path / "evidence" / f'{item["evidence_id"]}.json'
    content_before = content_path.read_bytes()
    _erase_evidence_history(store)

    assert [pending["evidence_id"] for pending in lib.pending()] == [item["evidence_id"]]
    recovered = lib.submit("A", "S<1", "telescoping", source="recovered-source")

    assert recovered["evidence_id"] == item["evidence_id"]
    assert recovered["status"] == "pending"
    assert recovered["sources"] == ["recovered-source"]
    assert content_path.read_bytes() == content_before
    assert len(lib._events("evidence_submit")) == 1
    approved = lib.approve(recovered["evidence_id"], *approvals(recovered),
                           evidence_type="route", trusted_history=False, source="control")
    assert approved["status"] == "approved"


def test_revoke_and_chain_head_cannot_both_be_erased(tmp_path):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    lib.approve(item["evidence_id"], *approvals(item), evidence_type="route",
                trusted_history=False, source="control")
    lib.revoke(item["evidence_id"], "withdrawn")

    _rewrite_evidence_chain(store, lambda event: None, drop_kind="evidence_revoke",
                            update_head=False)
    assert "evidence_revoke" not in [event["kind"] for event in store._rows("events.jsonl")]
    (store.path / "evidence_chain_head.json").unlink(missing_ok=True)

    with pytest.raises(MultirouteError, match="chain head"):
        lib.reference(item["evidence_id"], "B", "step", [])


def test_snapshot_cannot_capture_revocation_after_its_check(tmp_path, monkeypatch):
    store, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    item = lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                       trusted_history=False, source="control")
    snapshot_lib = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=True,
                                   independent_reviewers=TEST_REVIEWERS)
    revoke_lib = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=True,
                                 independent_reviewers=TEST_REVIEWERS)
    loaded = threading.Event()
    release = threading.Event()
    revoke_done = threading.Event()
    observed_at_save = []
    errors = []
    original_load = snapshot_lib._load
    original_save = store.save_snapshot

    def paused_load(evidence_id):
        result = original_load(evidence_id)
        if evidence_id == item["evidence_id"]:
            loaded.set()
            assert release.wait(timeout=3)
        return result

    def checked_save(snapshot):
        status = original_load(item["evidence_id"])["status"]
        contains = any(row["evidence_id"] == item["evidence_id"] for row in snapshot["approved"])
        observed_at_save.append((contains, status))
        return original_save(snapshot)

    def snapshot():
        try:
            snapshot_lib.snapshot_for_route("B")
        except Exception as exc:
            errors.append(exc)

    def revoke():
        try:
            revoke_lib.revoke(item["evidence_id"], "withdrawn")
        except Exception as exc:
            errors.append(exc)
        finally:
            revoke_done.set()

    monkeypatch.setattr(snapshot_lib, "_load", paused_load)
    monkeypatch.setattr(store, "save_snapshot", checked_save)
    snapshot_thread = threading.Thread(target=snapshot)
    revoke_thread = threading.Thread(target=revoke)
    snapshot_thread.start()
    assert loaded.wait(timeout=3)
    revoke_thread.start()
    revoke_done.wait(timeout=0.3)
    release.set()
    snapshot_thread.join(timeout=3)
    revoke_thread.join(timeout=3)
    assert not errors
    assert observed_at_save == [(True, "approved")]
    assert lib._get(item["evidence_id"])["status"] == "revoked"


def test_dependency_approval_and_revoke_are_serialized_by_storage_lock(tmp_path, monkeypatch):
    store, lib = setup_library(tmp_path)
    base = lib.submit("A", "base", "proof")
    actual, final = approvals(base)
    base = lib.approve(base["evidence_id"], actual, final, evidence_type="route",
                       trusted_history=False, source="control")
    child = lib.submit("B", "child", "proof", dependencies=[base["evidence_id"]])
    approve_lib = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=True,
                                  independent_reviewers=TEST_REVIEWERS)
    revoke_lib = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=True,
                                 independent_reviewers=TEST_REVIEWERS)
    checked = threading.Event()
    release = threading.Event()
    revoke_done = threading.Event()
    errors = []
    original_emit = approve_lib._emit

    def paused_emit(kind, payload):
        if kind == "evidence_approve":
            checked.set()
            assert release.wait(timeout=3)
        return original_emit(kind, payload)

    def approve():
        try:
            actual, final = approvals(child)
            approve_lib.approve(child["evidence_id"], actual, final, evidence_type="route",
                                trusted_history=False, source="control")
        except Exception as exc:
            errors.append(exc)

    def revoke():
        try:
            revoke_lib.revoke(base["evidence_id"], "withdrawn")
        except Exception as exc:
            errors.append(exc)
        finally:
            revoke_done.set()

    monkeypatch.setattr(approve_lib, "_emit", paused_emit)
    approve_thread = threading.Thread(target=approve)
    revoke_thread = threading.Thread(target=revoke)
    approve_thread.start()
    assert checked.wait(timeout=3)
    revoke_thread.start()
    revoke_done.wait(timeout=0.3)
    release.set()
    approve_thread.join(timeout=3)
    revoke_thread.join(timeout=3)
    assert not errors
    events = lib._events()
    approve_index = next(index for index, event in enumerate(events)
                         if event["kind"] == "evidence_approve"
                         and event["payload"]["evidence_id"] == child["evidence_id"])
    revoke_index = next(index for index, event in enumerate(events)
                        if event["kind"] == "evidence_revoke"
                        and event["payload"]["evidence_id"] == base["evidence_id"])
    assert approve_index < revoke_index
    assert lib._get(child["evidence_id"])["status"] == "revoked"


def test_cross_route_dependency_cycle_is_rejected(tmp_path):
    _, lib = setup_library(tmp_path)
    one = lib.submit("A", "L1", "proof", dependencies=[])
    two = lib.submit("B", "L2", "proof", dependencies=[one["evidence_id"]])
    three = lib.submit("C", "L3", "proof", dependencies=[two["evidence_id"]])
    with pytest.raises(MultirouteError):
        lib.add_dependency(one["evidence_id"], three["evidence_id"])


def test_revocation_propagates_only_to_actual_dependents(tmp_path):
    _, lib = setup_library(tmp_path)
    base = lib.submit("A", "L", "proof", evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(base)
    base = lib.approve(base["evidence_id"], actual, final, evidence_type="synthetic_test",
                       trusted_history=False, source="test-library")
    child = lib.submit("B", "M", "proof", dependencies=[base["evidence_id"]],
                       evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(child)
    child = lib.approve(child["evidence_id"], actual, final, evidence_type="synthetic_test",
                        trusted_history=False, source="test-library")
    ref = lib.reference(child["evidence_id"], "C", "step", [])
    independent = lib.submit("A", "N", "other proof", evidence_type="synthetic_test", trusted_history=False)
    actual, final = approvals(independent)
    independent = lib.approve(independent["evidence_id"], actual, final, evidence_type="synthetic_test",
                              trusted_history=False, source="test-library")
    lib.revoke(base["evidence_id"], "withdrawn")
    assert lib.reference_state(ref["reference_id"]) == "needs_review"
    assert lib._get(child["evidence_id"])["status"] == "revoked"
    assert lib._get(independent["evidence_id"])["status"] == "approved"


@pytest.mark.parametrize("field,value", [
    ("simulated", True), ("simulated", "false"), ("simulated", 0),
    ("skipped", True), ("skipped", None), ("budget_blocked", True),
    ("status", "failed"), ("status", "skipped"), ("status", "rejected"),
])
def test_evidence_approval_rejects_simulated_skipped_or_failed_actual(tmp_path, field, value):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    actual[field] = value
    with pytest.raises(MultirouteError, match="actual"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                    trusted_history=False, source="control")
    assert lib._get(item["evidence_id"])["status"] == "pending"


def test_evidence_final_reviewer_must_differ_from_actual_reviewer(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    actual["reviewer"] = "test-independent-reviewer"
    actual["reviewer_version"] = "actual-1"
    with pytest.raises(MultirouteError, match="differ"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                    trusted_history=False, source="control")
    assert lib._get(item["evidence_id"])["status"] == "pending"


def test_evidence_actual_false_flags_and_distinct_reviewer_remain_valid(tmp_path):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    actual.update({"simulated": False, "skipped": False, "budget_blocked": False,
                   "status": "completed", "reviewer": "actual-reviewer",
                   "reviewer_version": "actual-1"})
    assert lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                       trusted_history=False, source="control")["status"] == "approved"


@pytest.mark.parametrize("reviewer", ["same-model", "same model", "step5-same-model", "step5 same model",
                                      "independent-reviewer", "independent reviewer"])
def test_evidence_approval_rejects_adjacent_actual_reviewer_placeholders(tmp_path, reviewer):
    _, lib = setup_library(tmp_path)
    item = lib.submit("A", "S<1", "telescoping")
    actual, final = approvals(item)
    actual["reviewer"] = reviewer
    with pytest.raises(MultirouteError, match="identity"):
        lib.approve(item["evidence_id"], actual, final, evidence_type="route",
                    trusted_history=False, source="control")
    assert lib._get(item["evidence_id"])["status"] == "pending"


def trusted_history_setup(tmp_path, entry=None):
    entry = entry or evidence_entry("V1_04")
    history = tmp_path / "history"
    library = history / "lemma_library"
    library.mkdir(parents=True)
    (library / f"{entry['problem_id']}.json").write_text(json.dumps(entry), encoding="utf-8")
    data = group_data()
    data["problem_id"] = entry["problem_id"]
    store = GroupStore.create(tmp_path / "store", data)
    store.add_route(route_data(entry["run_id"]))
    lib = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=False,
                          independent_reviewers={"codex-offline-reviewer"})
    conditions = entry.get("assumptions", entry.get("actual_assumptions", []))
    item = lib.submit(entry["run_id"], entry["statement"], entry["proof"], assumptions=conditions,
                      evidence_type="trusted_history", trusted_history=True)
    signed = sign_history_attestation(library, TEST_KEY, [entry["problem_id"]])
    return lib, item, signed, library


def test_real_signed_history_attestation_approves_from_bound_source(tmp_path):
    lib, item, signed, _ = trusted_history_setup(tmp_path)
    approved = lib.approve(item["evidence_id"], {"name": "actual_forged", "verdict": "wrong"},
                           {"approved": False, "issues": ["caller"]},
                           evidence_type="trusted_history", trusted_history=True,
                           source="caller-self-report", attestation=signed["token"])

    assert approved["status"] == "approved"
    assert approved["review"]["actual"]["name"] == "actual_1"
    assert approved["review"]["actual"]["verdict"] == "correct"
    assert approved["review"]["final"]["reviewer"] == "codex-offline-reviewer"
    assert approved["review"]["source"] == "lemma_library/V1_04.json"
    reloaded = EvidenceLibrary(lib.store, approval_key=TEST_KEY, allow_test_evidence=False,
                               independent_reviewers={"codex-offline-reviewer"})._get(item["evidence_id"])
    assert reloaded["status"] == "approved"
    assert reloaded["review"] == approved["review"]


def test_history_attestation_cannot_be_replayed_across_problems(tmp_path):
    _, first, signed, _ = trusted_history_setup(tmp_path / "one", evidence_entry("V1_04"))
    data = group_data()
    data["problem_id"] = "V1_05"
    store = GroupStore.create(tmp_path / "two" / "store", data)
    store.add_route(route_data(first["route_id"]))
    lib = EvidenceLibrary(store, approval_key=TEST_KEY, allow_test_evidence=False,
                          independent_reviewers={"codex-offline-reviewer"})
    second = lib.submit(first["route_id"], first["statement"], first["proof"],
                        evidence_type="trusted_history", trusted_history=True)

    with pytest.raises(MultirouteError, match="history"):
        lib.approve(second["evidence_id"], {}, {}, evidence_type="trusted_history",
                    trusted_history=True, source="caller", attestation=signed["token"])
    assert lib._get(second["evidence_id"])["status"] == "pending"


@pytest.mark.parametrize("field,value", [("kind", "forged"), ("schema_version", 2), ("schema_version", True)])
def test_history_approval_rejects_wrong_attestation_contract(tmp_path, field, value):
    lib, item, signed, _ = trusted_history_setup(tmp_path)
    payload = json.loads(json.dumps(signed["payload"]))
    payload[field] = value
    token = sign_attestation(payload, TEST_KEY)

    with pytest.raises(MultirouteError, match="attestation"):
        lib.approve(item["evidence_id"], {}, {}, evidence_type="trusted_history",
                    trusted_history=True, source="caller", attestation=token)
    assert lib._get(item["evidence_id"])["status"] == "pending"


@pytest.mark.parametrize("mode", ["missing_source", "tampered_source", "extra_source", "duplicate_record", "ineligible_record"])
def test_history_approval_rejects_unbound_or_ambiguous_sources(tmp_path, mode):
    lib, item, signed, library = trusted_history_setup(tmp_path)
    payload = json.loads(json.dumps(signed["payload"]))
    if mode == "missing_source":
        payload["records"][0]["source"] = "does/not/exist.json"
    elif mode == "tampered_source":
        (library / "V1_04.json").write_text(json.dumps(evidence_entry("V1_04", proof="tampered")), encoding="utf-8")
    elif mode == "extra_source":
        payload["sources"]["does/not/exist.json"] = {"sha256": "0" * 64, "bytes": 0}
    elif mode == "duplicate_record":
        payload["records"].append(dict(payload["records"][0]))
    else:
        payload["records"][0]["eligible"] = False
    token = sign_attestation(payload, TEST_KEY)

    with pytest.raises(MultirouteError, match="history|source|record|attestation"):
        lib.approve(item["evidence_id"], {}, {}, evidence_type="trusted_history",
                    trusted_history=True, source="caller", attestation=token)
    assert lib._get(item["evidence_id"])["status"] == "pending"


def test_history_approval_ignores_unbound_caller_actual_final_and_source(tmp_path):
    lib, item, signed, _ = trusted_history_setup(tmp_path)
    payload = json.loads(json.dumps(signed["payload"]))
    payload.update({"actual": {"name": "actual_forged", "verdict": "wrong"},
                    "final": {"approved": False}, "source": "does/not/exist.json"})
    token = sign_attestation(payload, TEST_KEY)

    approved = lib.approve(item["evidence_id"], {"name": "actual_caller", "verdict": "wrong"},
                           {"approved": False}, evidence_type="trusted_history",
                           trusted_history=True, source="caller", attestation=token)
    assert approved["status"] == "approved"
    assert approved["review"]["source"] == "lemma_library/V1_04.json"

import hashlib
import json
import os

import pytest

from rethlas_step5.multiroute import MultirouteError
from rethlas_step5.multiroute_auth import sign_attestation
from rethlas_step5.multiroute_history import (
    replay_run, scan_history_evidence, sign_history_attestation, verify_history_attestation,
)


def finalized(root, problem, run, *, source=None, calls=1, gpt=0, total=None,
              status="pending_independent_review", pending=True, statement_sha=None):
    path = root / "runs" / problem / run
    path.mkdir(parents=True)
    proof = path / "partial_result.md"
    proof.write_text("synthetic proof", encoding="utf-8")
    data = {"problem_id": problem, "run_id": run,
            "step5_calls_used": calls, "gpt_calls_used": gpt,
            "status": status, "all_math_results_pending_independent_review": pending,
            "final_proof_path": str(proof), "final_proof_sha256": hashlib.sha256(proof.read_bytes()).hexdigest(),
            "selected_cycle": 2 if source else None}
    if statement_sha is not None:
        data["statement_sha256"] = statement_sha
    if source:
        data["source_run_id"] = source.removeprefix("auto_")
    if total is not None:
        data["step5_calls_used_total"] = total
    (path / "finalized.json").write_text(json.dumps(data), encoding="utf-8")
    return path


def evidence_entry(problem_id, *, dependencies=None, statement=None, proof=None):
    statement = statement or f"statement-{problem_id}"
    proof = proof or f"proof-{problem_id}"
    proof_sha = hashlib.sha256(proof.encode("utf-8")).hexdigest()
    statement_sha = hashlib.sha256(statement.encode("utf-8")).hexdigest()
    run_id = "auto_R1"
    actual = verification_envelope(f"paper_{problem_id}", run_id, statement_sha, proof_sha)
    actual.update({"name": "actual_1", "reviewer": "actual-reviewer", "reviewer_version": "actual-1"})
    negative = verification_envelope(
        f"paper_{problem_id}", run_id, statement_sha, proof_sha, verdict="wrong")
    negative["name"] = "nc_1"
    return {
        "problem_id": problem_id,
        "run_id": run_id,
        "statement": statement,
        "statement_sha256": statement_sha,
        "proof": proof,
        "proof_sha256": proof_sha,
        "dependencies": [] if dependencies is None else dependencies,
        "audit_result": {
            "auto_report": {
                "http_status": 200, "problem_id": f"paper_{problem_id}", "run_id": run_id,
                "statement_sha256": statement_sha, "proof_sha256": proof_sha,
                "actual_verdict": "correct", "actual_critical_errors": [],
                "actual_unresolved_gaps": [], "negative_control_rejected": True,
                "final_review_mode": "codex", "connective": "and"},
            "verification_reports": [actual, negative],
            "final_review": {
                "approved": True, "issues": [], "status": "approved",
                "reviewer": "codex-offline-reviewer", "reviewer_version": "codex-offline-test",
                "proof_sha256": proof_sha, "statement_sha256": statement_sha,
                "connective": "therefore"},
        },
    }


def dependency_ref(entry):
    return {"problem_id": entry["problem_id"],
            "statement_sha256": entry["statement_sha256"],
            "proof_sha256": entry["proof_sha256"]}


def verification_envelope(problem, run, statement_sha, proof_sha, *, verdict="correct"):
    findings = [] if verdict == "correct" else ["negative control found a defect"]
    return {
        "http_status": 200,
        "problem_id": problem,
        "run_id": run,
        "statement_sha256": statement_sha,
        "proof_sha256": proof_sha,
        "report": {
            "verdict": verdict,
            "verification_report": {"critical_errors": findings, "gaps": []},
        },
    }


def completed_finalized(root, problem="P", run="auto_a"):
    path = finalized(root, problem, run, status="completed", pending=False)
    data = json.loads((path / "finalized.json").read_text())
    statement_sha = hashlib.sha256(b"synthetic statement").hexdigest()
    actual = verification_envelope(problem, run, statement_sha, data["final_proof_sha256"])
    actual.update({"name": "actual_1", "reviewer": "actual-reviewer", "reviewer_version": "actual-1"})
    data.update({
        "statement_sha256": statement_sha,
        "verification_report": actual,
        "negative_control_report": verification_envelope(
            problem, run, statement_sha, data["final_proof_sha256"], verdict="wrong"),
        "negative_control_rejected": True,
        "reviewer": "submit-reviewer",
        "reviewer_version": "submit-1",
        "final_review_mode": "codex",
        "final_review": {
            "approved": True, "issues": [], "status": "approved",
            "reviewer": "codex-offline-reviewer", "reviewer_version": "codex-offline-test",
            "proof_sha256": data["final_proof_sha256"], "statement_sha256": statement_sha,
        },
    })
    (path / "finalized.json").write_text(json.dumps(data), encoding="utf-8")
    return path


def test_proof_solution_count_requires_explicit_completed_verified_history(tmp_path):
    path = completed_finalized(tmp_path)
    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 1

    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    data["status"] = "pending_independent_review"
    finalized_path.write_text(json.dumps(data), encoding="utf-8")
    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


def test_proof_solution_count_does_not_promote_same_model_task_metadata(tmp_path):
    path = completed_finalized(tmp_path)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    review = data.pop("final_review")
    review["reviewer"] = "step5_same_model"
    finalized_path.write_text(json.dumps(data), encoding="utf-8")
    (path / "report.json").write_text(json.dumps({
        "gpt_tasks": [{"kind": "final_review", "status": "completed", "metadata": review}],
    }), encoding="utf-8")

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


@pytest.mark.parametrize("case", [
    "http_status", "verdict", "critical_errors", "gaps", "proof_identity",
    "statement_identity", "final_rejected", "same_model_review",
])
def test_proof_solution_count_rejects_untrusted_verification_or_review(tmp_path, case):
    path = completed_finalized(tmp_path)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    if case == "http_status":
        data["verification_report"]["http_status"] = 503
    elif case == "verdict":
        data["verification_report"]["report"]["verdict"] = "wrong"
    elif case == "critical_errors":
        data["verification_report"]["report"]["verification_report"]["critical_errors"] = ["bad"]
    elif case == "gaps":
        data["verification_report"]["report"]["verification_report"]["gaps"] = ["gap"]
    elif case == "proof_identity":
        data["verification_report"]["proof_sha256"] = "0" * 64
    elif case == "statement_identity":
        data["verification_report"]["statement_sha256"] = "0" * 64
    elif case == "final_rejected":
        data["final_review"]["approved"] = False
    else:
        data["final_review"]["reviewer"] = "step5_same_model"
    finalized_path.write_text(json.dumps(data), encoding="utf-8")

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


def test_replay_reports_physical_lineage_gaps_instead_of_claiming_full_audit(tmp_path):
    parent = finalized(tmp_path, "P", "auto_parent", calls=2)
    child = finalized(tmp_path, "P", "auto_child", source="auto_parent", calls=2, total=4)
    finalized(tmp_path, "P", "auto_unlinked", calls=7)
    (parent / "state.json").write_text(json.dumps({
        "step5_calls": [{"result": {"request_id": "phys-parent-1"}},
                        {"result": {"request_id": "phys-parent-2"}}],
    }), encoding="utf-8")
    (child / "state.json").write_text(json.dumps({
        "step5_calls": [{"result": {"request_id": "phys-child-1"}},
                        {"status": "failed", "error": "timeout"}],
    }), encoding="utf-8")
    child_final = json.loads((child / "finalized.json").read_text())
    child_final["failed_step5_calls"] = [{"call_id": "internal-only", "status": "failed"}]
    (child / "finalized.json").write_text(json.dumps(child_final), encoding="utf-8")

    result = replay_run(tmp_path, "P", "auto_child")

    assert result["calls"]["total"] == 4
    assert result["calls"]["physical_id_count"] == 3
    assert result["calls"]["physical_ids_complete"] is False
    assert result["calls"]["count_semantics"] == "selected_source_chain_call_attempts_deduplicated"
    assert result["audit_complete"] is False
    gaps = {item["code"]: item for item in result["evidence_gaps"]}
    assert gaps["missing_source_run_id"]["run_id"] == "auto_parent"
    assert gaps["failed_call_without_request_id"]["count"] == 1
    assert gaps["unlinked_runs"]["count"] == 1


def test_source_chain_deduplicates_and_selection_costs_zero(tmp_path):
    finalized(tmp_path, "P", "auto_parent", calls=4)
    child = finalized(tmp_path, "P", "auto_selected", source="auto_parent", calls=0, total=4)
    result = replay_run(tmp_path, "P", "auto_selected")
    assert [r["run_id"] for r in result["chain"]] == ["auto_parent", "auto_selected"]
    assert {k: result["calls"][k] for k in ("inherited", "new", "total")} == {"inherited": 4, "new": 0, "total": 4}
    assert result["gpt_calls"] == 0
    assert result["selected_cycle"] == 2
    assert result["proof_sha256"]
    assert "proof" not in result and str(child) not in json.dumps(result)
    again = replay_run(tmp_path, "P", "auto_selected")
    assert again == result


def test_replay_whitelists_untrusted_status_cycle_and_raw_text(tmp_path):
    path = finalized(tmp_path, "P", "auto_a")
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    data["status"] = "SECRET-status"
    data["selected_cycle"] = {"nested": "SECRET-cycle"}
    data["raw_candidates"] = ["SECRET-candidate"]
    finalized_path.write_text(json.dumps(data))

    result = replay_run(tmp_path, "P", "auto_a")

    assert "SECRET-" not in json.dumps(result)
    assert result["chain"][0]["status"] == "unknown"
    assert result["selected_cycle"] is None
    assert "raw_candidates" not in result


def test_replay_does_not_copy_unlinked_directory_names(tmp_path):
    finalized(tmp_path, "P", "auto_a")
    unlinked = tmp_path / "runs" / "P" / "SECRET-unlinked"
    unlinked.mkdir()
    (unlinked / "finalized.json").write_text("{}", encoding="utf-8")

    result = replay_run(tmp_path, "P", "auto_a")

    assert "SECRET-" not in json.dumps(result)
    gap = next(item for item in result["evidence_gaps"] if item["code"] == "unlinked_runs")
    assert gap["count"] == 1
    assert "run_ids" not in gap


def test_replay_rejects_hardlinked_proof_source(tmp_path):
    path = finalized(tmp_path, "P", "auto_a")
    linked = path / "linked_proof.md"
    os.link(path / "partial_result.md", linked)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    data["final_proof_path"] = str(linked)
    finalized_path.write_text(json.dumps(data))

    with pytest.raises(MultirouteError, match="hardlink"):
        replay_run(tmp_path, "P", "auto_a")


def test_replay_rejects_escape_cycles_and_tampered_proof(tmp_path):
    finalized(tmp_path, "P", "auto_a")
    with pytest.raises(MultirouteError):
        replay_run(tmp_path, "P", "../P/auto_a")
    p = tmp_path / "runs/P/auto_a/finalized.json"
    data = json.loads(p.read_text())
    data["source_run_id"] = "a"
    p.write_text(json.dumps(data))
    with pytest.raises(MultirouteError, match="cycle"):
        replay_run(tmp_path, "P", "auto_a")
    data.pop("source_run_id")
    data["final_proof_sha256"] = "0" * 64
    p.write_text(json.dumps(data))
    with pytest.raises(MultirouteError, match="proof"):
        replay_run(tmp_path, "P", "auto_a")


def test_replay_binds_finalized_identity_to_requested_run(tmp_path):
    path = finalized(tmp_path, "P", "auto_a")
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    data["problem_id"] = "OTHER"
    data["run_id"] = "auto_other"
    finalized_path.write_text(json.dumps(data))
    with pytest.raises(MultirouteError, match="historical identity mismatch"):
        replay_run(tmp_path, "P", "auto_a")


def test_replay_missing_source_reports_unreadable_artifact(tmp_path):
    path = finalized(tmp_path, "P", "auto_a")
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    data["source_run_id"] = "auto_missing"
    finalized_path.write_text(json.dumps(data))
    with pytest.raises(MultirouteError, match="history artifact unreadable"):
        replay_run(tmp_path, "P", "auto_a")


@pytest.mark.parametrize("source", [123, True, {}, []])
def test_replay_rejects_non_string_source_identity(tmp_path, source):
    path = finalized(tmp_path, "P", "auto_a")
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    data["source_run_id"] = source
    finalized_path.write_text(json.dumps(data))
    with pytest.raises(MultirouteError, match="invalid history identity"):
        replay_run(tmp_path, "P", "auto_a")


@pytest.mark.parametrize("total", [-1, 1.0, True])
def test_replay_rejects_invalid_cumulative_total_type_or_sign(tmp_path, total):
    path = finalized(tmp_path, "P", "auto_a", calls=1)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    data["step5_calls_used_total"] = total
    finalized_path.write_text(json.dumps(data))
    with pytest.raises(MultirouteError, match="invalid historical cumulative count"):
        replay_run(tmp_path, "P", "auto_a")


def test_replay_accepts_documented_stripped_text_hash(tmp_path):
    path = finalized(tmp_path, "P", "auto_a")
    data = json.loads((path / "finalized.json").read_text())
    data["final_proof_sha256"] = hashlib.sha256(b"synthetic proof").hexdigest()
    (path / "partial_result.md").write_bytes(b"synthetic proof\r\n")
    (path / "finalized.json").write_text(json.dumps(data))
    result = replay_run(tmp_path, "P", "auto_a")
    assert result["proof_hash_contract"] == "utf8_lf_strip"
    assert result["proof_file_sha256"] != result["proof_sha256"]


def test_replay_rejects_proof_outside_history_root(tmp_path):
    history = tmp_path / "history"
    path = finalized(history, "P", "auto_a")
    outside = tmp_path / "outside.md"
    outside.write_text("synthetic proof", encoding="utf-8")
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    data["final_proof_path"] = str(outside)
    finalized_path.write_text(json.dumps(data))
    with pytest.raises(MultirouteError, match="escapes allowed root"):
        replay_run(history, "P", "auto_a")


@pytest.mark.parametrize("case", [
    "simulated", "skipped", "rejected", "same_model", "final_proof_hash",
    "verification_statement_hash", "actual_protocol", "negative_control",
    "missing_reviewer", "missing_status",
])
def test_history_evidence_rejects_malicious_final_or_verification_variants(tmp_path, case):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04")
    final = entry["audit_result"]["final_review"]
    actual, negative = entry["audit_result"]["verification_reports"]
    if case == "simulated":
        final["simulated"] = True
    elif case == "skipped":
        final["skipped"] = True
    elif case == "rejected":
        final["approved"] = False
    elif case == "same_model":
        final["reviewer"] = "step5_same_model"
    elif case == "missing_reviewer":
        final.pop("reviewer", None)
    elif case == "missing_status":
        final.pop("status", None)
    elif case == "final_proof_hash":
        final["proof_sha256"] = "0" * 64
    elif case == "verification_statement_hash":
        actual["statement_sha256"] = "0" * 64
    elif case == "actual_protocol":
        actual["http_status"] = 503
        actual["report"]["verdict"] = "wrong"
    else:
        negative["report"]["verdict"] = "correct"
        negative["report"]["verification_report"] = {"critical_errors": [], "gaps": []}
    (library / "V1_04.json").write_text(json.dumps(entry), encoding="utf-8")

    rows = scan_history_evidence(library, ["V1_04"])

    assert rows["eligible"] == []
    assert rows["rejected"]["V1_04"]


def test_history_evidence_rejects_hardlinked_dependency_file(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    dependency = evidence_entry("V1_01")
    root = evidence_entry("V1_02", dependencies=[dependency_ref(dependency)])
    (library / "V1_01.json").write_text(json.dumps(dependency), encoding="utf-8")
    (library / "V1_02.json").write_text(json.dumps(root), encoding="utf-8")
    linked = library / "V1_01_linked.json"
    os.link(library / "V1_01.json", linked)

    with pytest.raises(MultirouteError, match="hardlink"):
        scan_history_evidence(library, ["V1_02"])


def test_history_evidence_rejects_hardlinked_verification_report(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04")
    actual, negative = entry["audit_result"]["verification_reports"]
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    actual_path = report_dir / "actual_1.json"
    negative_path = report_dir / "nc_1.json"
    actual_path.write_text(json.dumps(actual), encoding="utf-8")
    negative_path.write_text(json.dumps(negative), encoding="utf-8")
    os.link(actual_path, report_dir / "actual_linked.json")
    entry["audit_result"]["verification_reports"] = [str(report_dir / "actual_linked.json"), str(negative_path)]
    (library / "V1_04.json").write_text(json.dumps(entry), encoding="utf-8")

    with pytest.raises(MultirouteError, match="hardlink"):
        scan_history_evidence(library, ["V1_04"])


def test_signed_history_attestation_binds_verified_files_without_proof_text(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04", statement="P implies Q", proof="private-proof-text")
    entry_path = library / "V1_04.json"
    entry_path.write_text(json.dumps(entry), encoding="utf-8")
    key = b"k" * 32

    signed = sign_history_attestation(library, key, ["V1_04"])
    payload = verify_history_attestation(signed["token"], key, library, ["V1_04"])

    assert payload["eligible"] == ["V1_04"]
    assert payload["records"][0]["statement_sha256"] == entry["statement_sha256"]
    assert payload["records"][0]["proof_sha256"] == entry["proof_sha256"]
    assert "private-proof-text" not in json.dumps(payload)
    assert payload["sources"]

    entry["statement"] = "tampered statement"
    entry_path.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(MultirouteError, match="source hash or size mismatch|does not match"):
        verify_history_attestation(signed["token"], key, library, ["V1_04"])
    with pytest.raises(MultirouteError, match="signature"):
        verify_history_attestation(signed["token"], b"z" * 32, library, ["V1_04"])


def test_signed_history_attestation_binds_rejected_history_files_without_proof_text(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04", proof="private-rejected-proof")
    entry["audit_result"]["final_review"]["approved"] = False
    path = library / "V1_04.json"
    path.write_text(json.dumps(entry), encoding="utf-8")
    key = b"k" * 32

    signed = sign_history_attestation(library, key, ["V1_04"])
    payload = verify_history_attestation(signed["token"], key, library, ["V1_04"])

    assert payload["eligible"] == []
    assert payload["rejected"]["V1_04"]
    assert payload["sources"]["lemma_library/V1_04.json"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "private-rejected-proof" not in json.dumps(payload)


def test_history_evidence_scope_can_be_limited(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    (library / "V1_04.json").write_text("{}")
    (library / "index.json").write_text("{}")
    rows = scan_history_evidence(library, ["V1_04"])
    assert set(rows["rejected"]) == {"V1_04"}


def test_history_evidence_requires_real_actual_and_final_approval(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    base = evidence_entry("V1_04", statement="P implies Q", proof="synthetic")
    (library / "V1_04.json").write_text(json.dumps(base))
    bad = json.loads(json.dumps(base))
    bad["problem_id"] = "V1_05"
    bad["proof_sha256"] = "f" * 64
    (library / "V1_05.json").write_text(json.dumps(bad))
    rows = scan_history_evidence(library)
    assert rows["eligible"] == ["V1_04"]
    assert rows["rejected"]["V1_05"] == "proof_sha256 mismatch"
    assert "synthetic" not in json.dumps(rows)


def test_history_evidence_requires_problem_id_to_match_filename(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    (library / "V1_04.json").write_text(json.dumps(evidence_entry("V1_05")), encoding="utf-8")
    rows = scan_history_evidence(library, ["V1_04"])
    assert rows["eligible"] == []
    assert rows["rejected"]["V1_04"] == "problem_id mismatch"


@pytest.mark.parametrize("section,reason", [
    ("auto_report", "missing actual connective"),
    ("final_review", "missing final connective"),
])
@pytest.mark.parametrize("value", [None, "", "   ", 7])
def test_history_evidence_requires_nonempty_actual_and_final_connectives(tmp_path, section, reason, value):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04")
    entry["audit_result"][section]["connective"] = value
    (library / "V1_04.json").write_text(json.dumps(entry), encoding="utf-8")
    rows = scan_history_evidence(library, ["V1_04"])
    assert rows["eligible"] == []
    assert rows["rejected"]["V1_04"] == reason


@pytest.mark.parametrize("case,reason", [
    ("non_list", "invalid dependencies"),
    ("string_ref", "invalid dependency"),
    ("empty_id", "invalid dependency"),
    ("unknown", "unknown dependency: V9_99"),
    ("duplicate", "duplicate dependency: V1_01"),
    ("statement_relation_hash", "dependency relation hash mismatch: V1_01"),
    ("proof_relation_hash", "dependency relation hash mismatch: V1_01"),
])
def test_history_evidence_rejects_malformed_dependency_declarations(tmp_path, case, reason):
    library = tmp_path / "lemma_library"
    library.mkdir()
    dependency = evidence_entry("V1_01")
    reference = dependency_ref(dependency)
    if case == "non_list":
        dependencies = {}
    elif case == "string_ref":
        dependencies = ["V1_01"]
    elif case == "empty_id":
        dependencies = [{"problem_id": "", "statement_sha256": "", "proof_sha256": ""}]
    elif case == "unknown":
        dependencies = [dependency_ref(evidence_entry("V9_99"))]
    elif case == "duplicate":
        dependencies = [reference, dict(reference)]
    else:
        reference = dict(reference)
        reference["statement_sha256" if case == "statement_relation_hash" else "proof_sha256"] = "0" * 64
        dependencies = [reference]
    root = evidence_entry("V1_02", dependencies=dependencies)
    (library / "V1_01.json").write_text(json.dumps(dependency), encoding="utf-8")
    (library / "V1_02.json").write_text(json.dumps(root), encoding="utf-8")
    rows = scan_history_evidence(library, ["V1_02"])
    assert rows["eligible"] == []
    assert rows["rejected"]["V1_02"] == reason


def test_history_evidence_rejects_dependency_cycles(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    first = evidence_entry("V1_01")
    second = evidence_entry("V1_02")
    first["dependencies"] = [dependency_ref(second)]
    second["dependencies"] = [dependency_ref(first)]
    (library / "V1_01.json").write_text(json.dumps(first), encoding="utf-8")
    (library / "V1_02.json").write_text(json.dumps(second), encoding="utf-8")
    rows = scan_history_evidence(library, ["V1_01"])
    assert rows["eligible"] == []
    assert rows["rejected"]["V1_01"] == "dependency cycle: V1_01 -> V1_02 -> V1_01"


@pytest.mark.parametrize("field", ["statement", "statement_sha256", "proof", "proof_sha256"])
def test_history_evidence_requires_statement_and_proof_hashes_transitively(tmp_path, field):
    library = tmp_path / "lemma_library"
    library.mkdir()
    dependency = evidence_entry("V1_01")
    reference = dependency_ref(dependency)
    dependency.pop(field)
    root = evidence_entry("V1_02", dependencies=[reference])
    (library / "V1_01.json").write_text(json.dumps(dependency), encoding="utf-8")
    (library / "V1_02.json").write_text(json.dumps(root), encoding="utf-8")
    rows = scan_history_evidence(library, ["V1_02"])
    assert rows["eligible"] == []
    expected = ("dependency relation hash mismatch: V1_01" if field.endswith("_sha256")
                else "dependency not eligible: V1_01")
    assert rows["rejected"]["V1_02"] == expected


def test_history_evidence_recursively_requires_transitive_dependencies_eligible(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    bad_base = evidence_entry("V1_01")
    bad_base["audit_result"]["final_review"]["approved"] = False
    bad_middle = evidence_entry("V1_02", dependencies=[dependency_ref(bad_base)])
    bad_root = evidence_entry("V1_03", dependencies=[dependency_ref(bad_middle)])
    good_base = evidence_entry("V1_04")
    good_middle = evidence_entry("V1_05", dependencies=[dependency_ref(good_base)])
    good_root = evidence_entry("V1_06", dependencies=[dependency_ref(good_middle)])
    for entry in (bad_base, bad_middle, bad_root, good_base, good_middle, good_root):
        (library / f"{entry['problem_id']}.json").write_text(json.dumps(entry), encoding="utf-8")
    rows = scan_history_evidence(library)
    assert rows["eligible"] == ["V1_04", "V1_05", "V1_06"]
    assert rows["rejected"]["V1_02"] == "dependency not eligible: V1_01"
    assert rows["rejected"]["V1_03"] == "dependency not eligible: V1_02"


@pytest.mark.parametrize("section,field,value", [
    ("auto_report", "simulated", True),
    ("auto_report", "simulated", "false"),
    ("auto_report", "skipped", True),
    ("auto_report", "status", "failed"),
    ("verification_report", "simulated", True),
    ("verification_report", "skipped", 0),
    ("verification_report", "status", "failed"),
])
def test_history_evidence_rejects_simulated_skipped_or_failed_actual(tmp_path, section, field, value):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04")
    target = (entry["audit_result"]["auto_report"] if section == "auto_report"
              else entry["audit_result"]["verification_reports"][0]["report"])
    target[field] = value
    (library / "V1_04.json").write_text(json.dumps(entry), encoding="utf-8")

    rows = scan_history_evidence(library, ["V1_04"])

    assert rows["eligible"] == []
    assert rows["rejected"]["V1_04"]


@pytest.mark.parametrize("identity_source", ["submit", "actual"])
def test_history_final_reviewer_must_differ_from_submit_and_actual(tmp_path, identity_source):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04")
    reviewer = "codex-offline-reviewer"
    if identity_source == "submit":
        entry["reviewer"] = reviewer
        entry["reviewer_version"] = "submit-1"
    else:
        entry["audit_result"]["verification_reports"][0]["reviewer"] = reviewer
        entry["audit_result"]["verification_reports"][0]["reviewer_version"] = "actual-1"
    (library / "V1_04.json").write_text(json.dumps(entry), encoding="utf-8")

    rows = scan_history_evidence(library, ["V1_04"])

    assert rows["eligible"] == []
    assert "differ" in rows["rejected"]["V1_04"]


@pytest.mark.parametrize("reviewer", [None, "", "independent", "   "])
def test_history_final_review_requires_explicit_non_generic_identity(tmp_path, reviewer):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04")
    if reviewer is None:
        entry["audit_result"]["final_review"].pop("reviewer")
    else:
        entry["audit_result"]["final_review"]["reviewer"] = reviewer
    (library / "V1_04.json").write_text(json.dumps(entry), encoding="utf-8")

    rows = scan_history_evidence(library, ["V1_04"])

    assert rows["eligible"] == []
    assert "reviewer" in rows["rejected"]["V1_04"]


def test_history_actual_false_flags_and_distinct_reviewers_remain_eligible(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04")
    entry["reviewer"] = "submit-model"
    entry["reviewer_version"] = "submit-1"
    entry["audit_result"]["auto_report"].update({"simulated": False, "skipped": False, "status": "completed"})
    actual = entry["audit_result"]["verification_reports"][0]
    actual.update({"reviewer": "actual-model", "reviewer_version": "actual-1",
                   "simulated": False, "skipped": False, "status": "completed"})
    (library / "V1_04.json").write_text(json.dumps(entry), encoding="utf-8")

    assert scan_history_evidence(library, ["V1_04"])["eligible"] == ["V1_04"]


def test_conditional_history_remains_eligible_but_attestation_preserves_conditions(tmp_path):
    library = tmp_path / "lemma_library"
    library.mkdir()
    entry = evidence_entry("V1_04")
    entry.update({"proof_status": "conditional", "conditional_assumptions": ["H"],
                  "assumptions": ["H"], "actual_assumptions": []})
    (library / "V1_04.json").write_text(json.dumps(entry), encoding="utf-8")
    key = b"k" * 32

    assert scan_history_evidence(library, ["V1_04"])["eligible"] == ["V1_04"]
    signed = sign_history_attestation(library, key, ["V1_04"])
    record = signed["payload"]["records"][0]
    assert record["proof_status"] == "conditional"
    assert record["conditional_assumptions"] == ["H"]
    assert record["assumptions"] == ["H"]
    assert "private" not in json.dumps(record)


def test_conditional_completed_history_does_not_count_as_unconditional_solution(tmp_path):
    path = completed_finalized(tmp_path)
    data = json.loads((path / "finalized.json").read_text())
    data.update({"proof_status": "conditional", "conditional_assumptions": ["H"],
                 "assumptions": ["H"]})
    (path / "finalized.json").write_text(json.dumps(data))

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


def test_raw_bytes_proof_hash_contract_is_used_for_solution_count(tmp_path):
    path = completed_finalized(tmp_path)
    proof = path / "partial_result.md"
    proof.write_bytes(b"synthetic proof\r\n")
    raw_sha = hashlib.sha256(proof.read_bytes()).hexdigest()
    data = json.loads((path / "finalized.json").read_text())
    data["final_proof_sha256"] = raw_sha
    data["verification_report"]["proof_sha256"] = raw_sha
    data["negative_control_report"]["proof_sha256"] = raw_sha
    data["final_review"]["proof_sha256"] = raw_sha
    (path / "finalized.json").write_text(json.dumps(data))

    result = replay_run(tmp_path, "P", "auto_a")
    assert result["proof_hash_contract"] == "raw_bytes"
    assert result["proof_file_sha256"] == raw_sha
    assert result["proof_solution_count"] == 1


@pytest.mark.parametrize("stage", [None, "", "actual", "nc_1", "unrelated_stage", 1, {}])
def test_solution_count_requires_explicit_actual_stage(tmp_path, stage):
    path = completed_finalized(tmp_path)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    if stage is None:
        data["verification_report"].pop("name", None)
    else:
        data["verification_report"]["name"] = stage
    finalized_path.write_text(json.dumps(data))

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


@pytest.mark.parametrize("container,stage", [
    ("report_list", None), ("report_list", "nc_1"), ("report_map", "nc_1"),
    ("gpt_metadata", None), ("gpt_metadata", "nc_1"),
])
def test_solution_count_requires_actual_stage_in_every_report_container(tmp_path, container, stage):
    path = completed_finalized(tmp_path)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    actual = data.pop("verification_report")
    if stage is None:
        actual.pop("name", None)
    else:
        actual["name"] = stage
    report_path = path / "report.json"
    if container == "gpt_metadata":
        report_path.write_text(json.dumps({"gpt_tasks": [
            {"kind": "actual", "status": "completed", "metadata": actual},
        ]}))
    else:
        reports = [actual] if container == "report_list" else {"actual_1": actual}
        report_path.write_text(json.dumps({"verification_reports": reports}))
    finalized_path.write_text(json.dumps(data))

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


@pytest.mark.parametrize("container", ["report_map", "gpt_metadata"])
@pytest.mark.parametrize("name", [None, "", 0, False, "actual", "nc_1"])
def test_solution_count_rejects_implicit_or_invalid_actual_stage_in_report_containers(
        tmp_path, container, name):
    path = completed_finalized(tmp_path)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    actual = data.pop("verification_report")
    if name is None:
        actual.pop("name", None)
    else:
        actual["name"] = name
    if container == "gpt_metadata":
        report = {"gpt_tasks": [{
            "kind": "actual", "status": "completed", "label": "actual_1", "metadata": actual,
        }]}
    else:
        report = {"verification_reports": {"actual_1": actual}}
    (path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    finalized_path.write_text(json.dumps(data), encoding="utf-8")

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


@pytest.mark.parametrize("container", ["report_map", "gpt_metadata"])
def test_solution_count_accepts_explicit_actual_stage_in_report_containers(tmp_path, container):
    path = completed_finalized(tmp_path)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    actual = data.pop("verification_report")
    if container == "gpt_metadata":
        report = {"gpt_tasks": [{
            "kind": "actual", "status": "completed", "label": "actual_1", "metadata": actual,
        }]}
    else:
        report = {"verification_reports": {"actual_1": actual}}
    (path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    finalized_path.write_text(json.dumps(data), encoding="utf-8")

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 1


def test_solution_count_preserves_negative_control_map_key_compatibility(tmp_path):
    path = completed_finalized(tmp_path)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    negative = data.pop("negative_control_report")
    (path / "report.json").write_text(json.dumps({
        "verification_reports": {"nc_1": negative},
    }), encoding="utf-8")
    finalized_path.write_text(json.dumps(data), encoding="utf-8")

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 1


@pytest.mark.parametrize("identity_source", ["submit", "actual", "actual_nested"])
def test_solution_count_final_reviewer_must_differ_from_submit_and_actual(tmp_path, identity_source):
    path = completed_finalized(tmp_path)
    finalized_path = path / "finalized.json"
    data = json.loads(finalized_path.read_text())
    reviewer = data["final_review"]["reviewer"]
    if identity_source == "submit":
        data["reviewer"] = reviewer
    elif identity_source == "actual":
        data["verification_report"]["reviewer"] = reviewer
    else:
        data["verification_report"]["report"]["reviewer"] = reviewer
    finalized_path.write_text(json.dumps(data))

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


def test_solution_count_rejects_unrelated_actual_stage(tmp_path):
    path = completed_finalized(tmp_path)
    data = json.loads((path / "finalized.json").read_text())
    data["verification_report"]["name"] = "unrelated_stage"
    (path / "finalized.json").write_text(json.dumps(data))

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


@pytest.mark.parametrize("mode", [None, "", "same_model", "verification_service", 1, True, {}, []])
def test_solution_count_requires_explicit_final_review_mode(tmp_path, mode):
    path = completed_finalized(tmp_path)
    data = json.loads((path / "finalized.json").read_text())
    if mode is None:
        data.pop("final_review_mode")
    else:
        data["final_review_mode"] = mode
    (path / "finalized.json").write_text(json.dumps(data))

    assert replay_run(tmp_path, "P", "auto_a")["proof_solution_count"] == 0


@pytest.mark.parametrize("mode", ["kind", "schema", "missing_root", "traversal_source"])
def test_history_attestation_verification_rejects_invalid_manifest_contract(tmp_path, mode):
    library = tmp_path / "lemma_library"
    library.mkdir()
    (library / "V1_04.json").write_text(json.dumps(evidence_entry("V1_04")), encoding="utf-8")
    signed = sign_history_attestation(library, b"k" * 32, ["V1_04"])
    payload = json.loads(json.dumps(signed["payload"]))
    if mode == "kind":
        payload["kind"] = "forged"
    elif mode == "schema":
        payload["schema_version"] = True
    elif mode == "missing_root":
        payload.pop("library_root")
    else:
        payload["sources"]["../escape.json"] = {"sha256": "0" * 64, "bytes": 0}
    token = sign_attestation(payload, b"k" * 32)

    with pytest.raises(MultirouteError, match="history attestation"):
        verify_history_attestation(token, b"k" * 32)

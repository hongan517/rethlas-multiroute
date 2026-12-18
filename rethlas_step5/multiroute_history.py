"""Read-only provenance replay and strict historical-evidence inspection.

No model, worker, verifier, network, or publication client is imported here.
Outputs contain hashes and metadata only, never mathematical proof text.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath

from .multiroute import MultirouteError, canonical_hash
from .multiroute_auth import sign_attestation, verify_attestation
from .safe_fs import PathConfinementError, read_bytes_no_follow

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,191}\Z")


def _name(value) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise MultirouteError("invalid history identity")
    return value


_HISTORY_STATUSES = {
    "running", "completed", "pending_independent_review", "conditional_ready",
    "blocked", "failed", "incomplete", "cancelled", "paused", "unknown",
}


def _status(value) -> str:
    return value if isinstance(value, str) and value in _HISTORY_STATUSES else "unknown"


def _cycle(value):
    return value if type(value) is int and 0 <= value <= 1_000_000 else None


def _read(path: Path, boundary: Path) -> bytes:
    # Inspect the lexical path before resolving it.  The no-follow reader repeats
    # these checks on the opened descriptor, closing the stat/resolve race.
    boundary_abs = Path(os.path.abspath(boundary))
    path_abs = Path(os.path.abspath(path))
    try:
        path_abs.relative_to(boundary_abs)
    except ValueError as exc:
        raise MultirouteError("history path escapes allowed root") from exc
    try:
        info = os.lstat(path_abs)
    except OSError as exc:
        raise MultirouteError(f"history artifact unreadable: {path_abs.name}") from exc
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise MultirouteError("history symlink rejected")
    if stat.S_ISREG(info.st_mode) and getattr(info, "st_nlink", 1) != 1:
        raise MultirouteError("history hardlink rejected")
    boundary_resolved = boundary_abs.resolve()
    path_resolved = path_abs.resolve()
    if not path_resolved.is_relative_to(boundary_resolved):
        raise MultirouteError("history path escapes allowed root")
    try:
        return read_bytes_no_follow(path_abs, root=boundary_abs)
    except PathConfinementError as exc:
        if "hardlink" in str(exc).lower():
            raise MultirouteError("history hardlink rejected") from exc
        if "link" in str(exc).lower():
            raise MultirouteError("history symlink rejected") from exc
        raise MultirouteError(f"history artifact unreadable: {path_abs.name}") from exc
    except OSError as exc:
        raise MultirouteError(f"history artifact unreadable: {path_abs.name}") from exc


def _json(path: Path, boundary: Path):
    try:
        value = json.loads(_read(path, boundary))
    except MultirouteError:
        raise
    except (ValueError, UnicodeError) as exc:
        raise MultirouteError("invalid history JSON") from exc
    if not isinstance(value, dict):
        raise MultirouteError("history JSON must be an object")
    return value


def _report_usable(payload) -> bool:
    """Reject synthetic execution markers and non-success lifecycle states."""
    if not isinstance(payload, dict):
        return False
    for value in (payload, payload.get("report"), payload.get("verification_report")):
        if not isinstance(value, dict):
            continue
        for flag in ("simulated", "skipped", "budget_blocked"):
            if flag in value and value[flag] is not False:
                return False
        if "status" in value and value["status"] not in {"completed", "correct", "passed", "approved"}:
            return False
    return True


def _strict_actual(payload) -> bool:
    if not _report_usable(payload):
        return False
    if not isinstance(payload, dict) or payload.get("http_status") != 200 or type(payload.get("http_status")) is not int:
        return False
    if "name" in payload and (not isinstance(payload["name"], str)
                              or re.fullmatch(r"actual_[A-Za-z0-9][A-Za-z0-9_.-]*", payload["name"]) is None):
        return False
    report = payload.get("report", payload)
    if not isinstance(report, dict) or report.get("verdict") != "correct":
        return False
    details = report.get("verification_report")
    return (isinstance(details, dict)
            and isinstance(details.get("critical_errors"), list) and details["critical_errors"] == []
            and isinstance(details.get("gaps"), list) and details["gaps"] == [])


def _strict_negative(payload) -> bool:
    if not _report_usable(payload):
        return False
    if not isinstance(payload, dict) or payload.get("http_status") != 200 or type(payload.get("http_status")) is not int:
        return False
    report = payload.get("report")
    if not isinstance(report, dict) or report.get("verdict") != "wrong":
        return False
    details = report.get("verification_report")
    if not isinstance(details, dict):
        return False
    errors, gaps = details.get("critical_errors"), details.get("gaps")
    if not isinstance(errors, list) or not isinstance(gaps, list):
        return False
    findings = errors + gaps
    return all(isinstance(item, str) for item in findings) and any(item.strip() for item in findings)


def _identity(payload, key):
    if not isinstance(payload, dict):
        return None
    if key in payload:
        return payload[key]
    report = payload.get("report")
    if isinstance(report, dict) and key in report:
        return report[key]
    details = report.get("verification_report") if isinstance(report, dict) else None
    return details.get(key) if isinstance(details, dict) else None


def _matches_history_identity(payload, problem_id, run_id) -> bool:
    recorded_problem = _identity(payload, "problem_id")
    recorded_run = _identity(payload, "run_id")
    problem_forms = {problem_id, f"paper_{problem_id}", problem_id.removeprefix("paper_")}
    return recorded_problem in problem_forms and recorded_run in {run_id, run_id.removeprefix("auto_")}


def _approved_independent_review(payload, proof_sha, statement_sha) -> bool:
    if not _report_usable(payload):
        return False
    if not isinstance(payload, dict) or payload.get("approved") is not True or payload.get("issues") != []:
        return False
    if payload.get("status") != "approved":
        return False
    reviewer = payload.get("reviewer")
    if (not isinstance(reviewer, str) or not reviewer.strip()
            or reviewer.strip().casefold() in {"independent", "same_model", "step5_same_model"}):
        return False
    if not isinstance(payload.get("reviewer_version"), str) or not payload["reviewer_version"].strip():
        return False
    return payload.get("proof_sha256") == proof_sha and payload.get("statement_sha256") == statement_sha


def _run_verification_material(final, run_dir, root):
    report = {}
    report_path = run_dir / "report.json"
    if report_path.exists():
        try:
            report = _json(report_path, run_dir)
        except MultirouteError:
            report = {}
    actual = []
    negative = []
    for key in ("verification_report", "actual_verification", "actual"):
        value = final.get(key)
        if (isinstance(value, dict) and isinstance(value.get("name"), str)
                and re.fullmatch(r"actual_[A-Za-z0-9][A-Za-z0-9_.-]*", value["name"])):
            actual.append(value)
    for key in ("negative_control_report", "negative_control_verification", "nc_report"):
        value = final.get(key)
        if isinstance(value, dict):
            negative.append(value)
    reports = report.get("verification_reports")
    if isinstance(reports, dict):
        values = []
        for key, value in reports.items():
            if (isinstance(value, dict) and not value.get("name")
                    and isinstance(key, str)
                    and re.fullmatch(r"nc_[A-Za-z0-9][A-Za-z0-9_.-]*", key)):
                value = {**value, "name": key}
            values.append(value)
    else:
        values = reports if isinstance(reports, list) else []
    for value in values:
        if not isinstance(value, dict):
            continue
        name = value.get("name")
        if isinstance(name, str) and re.fullmatch(r"nc_[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            negative.append(value)
        elif (isinstance(name, str)
              and re.fullmatch(r"actual_[A-Za-z0-9][A-Za-z0-9_.-]*", name)):
            actual.append(value)
    for task in report.get("gpt_tasks", []) if isinstance(report.get("gpt_tasks"), list) else []:
        if not isinstance(task, dict) or task.get("status") != "completed":
            continue
        raw_metadata = task.get("metadata")
        metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
        if task.get("kind") == "negative_control":
            negative.append(metadata)
        elif task.get("kind") == "actual":
            metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
            if (isinstance(metadata.get("name"), str)
                    and re.fullmatch(r"actual_[A-Za-z0-9][A-Za-z0-9_.-]*", metadata["name"])):
                actual.append(metadata)
    return report, actual, negative


def _proof_solution_count(final, run_dir, root, problem_id, run_id, proof_sha) -> int:
    if final.get("status") not in {"solved", "completed"}:
        return 0
    if final.get("all_math_results_pending_independent_review") is not False:
        return 0
    try:
        conditions = _history_conditions(final)
    except MultirouteError:
        return 0
    if conditions["proof_status"] != "unconditional" or conditions["assumptions"]:
        return 0
    statement_sha = final.get("statement_sha256")
    if not isinstance(statement_sha, str) or re.fullmatch(r"[0-9a-f]{64}", statement_sha) is None:
        return 0
    report, actual_reports, negative_reports = _run_verification_material(final, run_dir, root)
    try:
        report_conditions = _history_conditions(report)
    except MultirouteError:
        return 0
    if report_conditions["proof_status"] != "unconditional" or report_conditions["assumptions"]:
        return 0
    qualified_actual = [
        item for item in actual_reports
        if _strict_actual(item) and _matches_history_identity(item, problem_id, run_id)
        and _identity(item, "proof_sha256") == proof_sha
        and _identity(item, "statement_sha256") == statement_sha
    ]
    actual_ok = bool(qualified_actual)
    prior_reviewers = set()
    for item in qualified_actual:
        candidates = [item.get("reviewer")]
        body = item.get("report") if isinstance(item.get("report"), dict) else {}
        candidates.append(body.get("reviewer"))
        details = body.get("verification_report") if isinstance(body.get("verification_report"), dict) else {}
        candidates.append(details.get("reviewer"))
        for reviewer in candidates:
            if isinstance(reviewer, str) and reviewer.strip():
                prior_reviewers.add(reviewer.strip())
    for entry in (final, report):
        if not isinstance(entry, dict):
            continue
        reviewer = entry.get("reviewer")
        if isinstance(reviewer, str) and reviewer.strip():
            prior_reviewers.add(reviewer.strip())
    negative_ok = final.get("negative_control_rejected") is True and any(
        _strict_negative(item) and _matches_history_identity(item, problem_id, run_id)
        and _identity(item, "proof_sha256") == proof_sha
        and _identity(item, "statement_sha256") == statement_sha
        for item in negative_reports)
    reviews = []
    for key in ("final_review", "review"):
        if isinstance(final.get(key), dict):
            reviews.append(final[key])
    review_path = run_dir / "final_review.json"
    if review_path.exists():
        try:
            reviews.append(_json(review_path, run_dir))
        except MultirouteError:
            pass
    for task in report.get("gpt_tasks", []) if isinstance(report.get("gpt_tasks"), list) else []:
        if isinstance(task, dict) and task.get("kind") == "final_review" and task.get("status") == "completed":
            raw_metadata = task.get("metadata")
            metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
            reviews.append(metadata)
    mode = final.get("final_review_mode", report.get("final_review_mode"))
    review_ok = isinstance(mode, str) and mode in {"codex", "independent"} and any(
        _approved_independent_review(item, proof_sha, statement_sha)
        and item["reviewer"].strip() not in prior_reviewers for item in reviews)
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    if checks and checks.get("final_review_used") is not True:
        review_ok = False
    return int(actual_ok and negative_ok and review_ok)


def _collect_request_ids(value, output: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"request_id", "physical_request_id"} and isinstance(item, str) and _ID.fullmatch(item):
                output.add(item)
            else:
                _collect_request_ids(item, output)
    elif isinstance(value, list):
        for item in value:
            _collect_request_ids(item, output)


def _physical_material(run_dir: Path, final: dict, root: Path) -> tuple[set[str], int]:
    request_ids = set()
    for name in ("state.json", "report.json"):
        path = run_dir / name
        if path.exists():
            _collect_request_ids(_json(path, run_dir), request_ids)
    failed = final.get("failed_step5_calls")
    if isinstance(failed, list):
        missing = sum(1 for item in failed if not isinstance(item, dict)
                      or not (isinstance(item.get("request_id"), str)
                              or (isinstance(item.get("result"), dict)
                                  and isinstance(item["result"].get("request_id"), str))))
    else:
        missing = 0
        state_path = run_dir / "state.json"
        if state_path.exists():
            state = _json(state_path, run_dir)
            raw_calls = state.get("step5_calls")
            calls = raw_calls if isinstance(raw_calls, list) else []
            missing = sum(1 for item in calls if isinstance(item, dict) and item.get("status") == "failed"
                          and not (isinstance(item.get("result"), dict)
                                   and isinstance(item["result"].get("request_id"), str)))
    return request_ids, missing


def replay_run(history_root: str | Path, problem_id: str, run_id: str) -> dict:
    """Follow source_run_id links and deduplicate source-chain request counts.

    Counts are derived from the immutable finalized records, not by adding
    inherited cumulative totals. Stable replay IDs are run+ordinal because the
    historical files do not persist every successful physical request ID.
    """
    root = Path(history_root).resolve()
    _name(problem_id)
    _name(run_id)
    chain = []
    chain_data = {}
    physical_ids = set()
    failed_without_id = 0
    evidence_gaps = []
    seen = set()
    current = run_id
    inherited = 0
    gpt_calls = 0
    request_ids = []
    while current:
        if current in seen:
            raise MultirouteError("history source cycle")
        seen.add(current)
        run_dir = root / "runs" / problem_id / current
        data = _json(run_dir / "finalized.json", root)
        chain_data[current] = data
        run_physical_ids, run_failed_without_id = _physical_material(run_dir, data, root)
        physical_ids.update(run_physical_ids)
        failed_without_id += run_failed_without_id
        recorded_run = data.get("run_id")
        if (data.get("problem_id") != problem_id
                or recorded_run not in {current, current.removeprefix("auto_")}):
            raise MultirouteError("historical identity mismatch")
        new = data.get("step5_calls_used")
        if type(new) is not int or new < 0:
            raise MultirouteError("invalid historical request count")
        chain.append({"run_id": current, "new_requests": new,
                      "selected_cycle": _cycle(data.get("selected_cycle")),
                      "status": _status(data.get("status")),
                      "pending_independent_review": data.get("all_math_results_pending_independent_review") is True})
        request_ids.extend(f"{current}:{i}" for i in range(new))
        explicit_gpt = data.get("gpt_calls_used")
        if explicit_gpt is not None:
            if type(explicit_gpt) is not int or explicit_gpt < 0:
                raise MultirouteError("invalid historical GPT count")
            gpt_calls += explicit_gpt
        else:
            # Older finalized records omit this counter; guard actions are the
            # available primary evidence. Missing GPT data is not assumed zero.
            guard = data.get("guard", {})
            if not isinstance(guard, dict) or "attempts" not in guard:
                raise MultirouteError("missing historical GPT accounting")
            gpt_calls += sum(1 for a in guard["attempts"] if isinstance(a, dict)
                             and str(a.get("action", "")).startswith("gpt_"))
        source = data.get("source_run_id")
        if source is not None:
            source = _name(source)
            current = source if source.startswith("auto_") else f"auto_{source}"
            inherited += new
        else:
            evidence_gaps.append({"code": "missing_source_run_id", "run_id": run_dir.name})
            current = None
    if failed_without_id:
        evidence_gaps.append({"code": "failed_call_without_request_id", "count": failed_without_id})
    unlinked = []
    problem_root = root / "runs" / problem_id
    if problem_root.is_dir():
        for candidate in problem_root.iterdir():
            try:
                info = os.lstat(candidate)
            except OSError:
                continue
            if (stat.S_ISDIR(info.st_mode) and candidate.name not in seen
                    and (candidate / "finalized.json").is_file()):
                unlinked.append(candidate.name)
    if unlinked:
        evidence_gaps.append({"code": "unlinked_runs", "count": len(unlinked)})
    total = len(request_ids)
    chain.reverse()
    # Walk again to verify every recorded cumulative total against its parent.
    for index, item in enumerate(chain):
        data = _json(root / "runs" / problem_id / item["run_id"] / "finalized.json", root)
        if "step5_calls_used_total" in data:
            recorded_total = data["step5_calls_used_total"]
            if type(recorded_total) is not int or recorded_total < 0:
                raise MultirouteError("invalid historical cumulative count")
            parent_total = sum(c["new_requests"] for c in chain[:index + 1])
            if recorded_total != parent_total:
                raise MultirouteError("historical cumulative count mismatch")
    final = _json(root / "runs" / problem_id / run_id / "finalized.json", root)
    proof_path = Path(final.get("final_proof_path", ""))
    if not proof_path.is_absolute():
        raise MultirouteError("historical proof path must be absolute")
    proof = _read(proof_path, root / "runs" / problem_id / run_id)
    file_sha = hashlib.sha256(proof).hexdigest()
    try:
        text = proof.decode("utf-8").replace("\r\n", "\n").strip()
    except UnicodeError as exc:
        raise MultirouteError("historical proof is not UTF-8") from exc
    proof_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if final.get("final_proof_sha256") == file_sha:
        hash_contract = "raw_bytes"
    elif final.get("final_proof_sha256") == proof_sha:
        # Rethlas historical finalization hashes normalized, stripped text.
        hash_contract = "utf8_lf_strip"
    else:
        raise MultirouteError("historical proof hash mismatch")
    return {"problem_id": problem_id, "run_id": run_id, "chain": chain,
            "calls": {"inherited": total - final["step5_calls_used"], "new": final["step5_calls_used"], "total": total,
                      "physical_ids_available": bool(physical_ids),
                      "physical_request_ids": sorted(physical_ids),
                      "physical_id_count": len(physical_ids),
                      "surrogate_request_id_count": total,
                      "physical_ids_complete": len(physical_ids) == total and failed_without_id == 0,
                      "count_semantics": "selected_source_chain_call_attempts_deduplicated",
                      "replay_request_ids": request_ids},
            "gpt_calls": gpt_calls, "proof_sha256": proof_sha, "proof_file_sha256": file_sha,
            "proof_hash_contract": hash_contract, "selected_cycle": _cycle(final.get("selected_cycle")),
            "evidence_gaps": evidence_gaps, "audit_complete": not evidence_gaps,
            "proof_solution_count": _proof_solution_count(
                final, root / "runs" / problem_id / run_id, root, problem_id, run_id,
                file_sha if hash_contract == "raw_bytes" else proof_sha)}


def _empty(value) -> bool:
    return isinstance(value, list) and value == []


def _history_conditions(entry: dict) -> dict:
    """Normalize conditional-proof metadata without treating it as unconditional."""
    raw_status = entry.get("proof_status")
    if raw_status is None and entry.get("status") in {"conditional", "unconditional"}:
        raw_status = entry["status"]
    raw_status = "unconditional" if raw_status is None else raw_status
    if raw_status not in {"conditional", "unconditional"}:
        raise MultirouteError("invalid proof_status")
    conditional = entry.get("conditional_assumptions", [])
    assumptions = entry.get("assumptions", entry.get("actual_assumptions", conditional))
    for field, value in (("conditional_assumptions", conditional), ("assumptions", assumptions)):
        if (not isinstance(value, list)
                or any(not isinstance(item, str) or not item.strip() for item in value)):
            raise MultirouteError(f"invalid {field}")
    if raw_status == "conditional" and not conditional:
        raise MultirouteError("conditional proof requires conditional_assumptions")
    if raw_status == "unconditional" and conditional:
        raise MultirouteError("unconditional proof cannot list conditional_assumptions")
    if not set(conditional).issubset(set(assumptions)):
        raise MultirouteError("conditional assumptions must be included in assumptions")
    return {"proof_status": raw_status, "conditional_assumptions": list(conditional),
            "assumptions": list(assumptions)}


def _eligible(entry: dict, library: Path, root: Path, expected_id: str | None = None,
              stack: tuple[str, ...] = (), cache: dict | None = None) -> tuple[bool, str]:
    cache = {} if cache is None else cache
    if expected_id is not None and entry.get("problem_id") != expected_id:
        return False, "problem_id mismatch"
    statement = entry.get("statement")
    if not isinstance(statement, str) or not statement.strip():
        return False, "missing statement"
    statement_sha = hashlib.sha256(statement.encode("utf-8")).hexdigest()
    if entry.get("statement_sha256") != statement_sha:
        return False, "statement_sha256 mismatch"
    proof = entry.get("proof")
    if not isinstance(proof, str) or not proof.strip():
        return False, "missing proof"
    if entry.get("proof_sha256") != hashlib.sha256(proof.encode("utf-8")).hexdigest():
        return False, "proof_sha256 mismatch"
    try:
        _history_conditions(entry)
    except MultirouteError as exc:
        return False, str(exc)
    audit = entry.get("audit_result")
    if not isinstance(audit, dict):
        return False, "missing audit_result"
    actual = audit.get("auto_report")
    if not isinstance(actual, dict) or actual.get("actual_verdict") != "correct":
        return False, "actual_verdict not correct"
    if not _report_usable(actual):
        return False, "actual verification was simulated, skipped, or unsuccessful"
    if type(actual.get("http_status")) is not int or actual.get("http_status") != 200:
        return False, "actual http status not 200"
    run_id = entry.get("run_id")
    try:
        run_id = _name(run_id)
    except MultirouteError:
        return False, "invalid run_id"
    if not _matches_history_identity(actual, entry["problem_id"], run_id):
        return False, "actual report identity mismatch"
    if (actual.get("statement_sha256") != statement_sha
            or actual.get("proof_sha256") != entry["proof_sha256"]):
        return False, "actual report hash mismatch"
    if not isinstance(actual.get("connective"), str) or not actual["connective"].strip():
        return False, "missing actual connective"
    if not _empty(actual.get("actual_critical_errors")) or not _empty(actual.get("actual_unresolved_gaps")):
        return False, "actual critical errors or gaps"
    if actual.get("negative_control_rejected") is not True:
        return False, "negative control not rejected"
    if actual.get("final_review_mode") not in {None, "codex", "independent"}:
        return False, "final review is not independent"
    reports = audit.get("verification_reports")
    if not isinstance(reports, list) or not reports:
        return False, "missing verification reports"
    qualified = False
    actual_reviewers = set()
    negative_qualified = False
    for report in reports:
        report_path = None
        if isinstance(report, str):
            report_path = Path(report)
            if not report_path.is_absolute():
                return False, "verification report path not absolute"
            try:
                report = _json(report_path, root)
            except MultirouteError as exc:
                if "hardlink" in str(exc) or "symlink" in str(exc):
                    raise
                return False, "verification report unavailable or outside history"
        if not isinstance(report, dict):
            return False, "invalid verification report"
        name = report.get("name") or (report_path.stem if report_path is not None else "")
        if not isinstance(name, str):
            return False, "invalid verification stage"
        identity_ok = (_matches_history_identity(report, entry["problem_id"], run_id)
                       and _identity(report, "statement_sha256") == statement_sha
                       and _identity(report, "proof_sha256") == entry["proof_sha256"])
        if name.startswith("actual_") and identity_ok and _strict_actual(report):
            qualified = True
            reviewer = _identity(report, "reviewer")
            if isinstance(reviewer, str) and reviewer.strip():
                actual_reviewers.add(reviewer.strip())
        if name.startswith("nc_") and identity_ok and _strict_negative(report):
            negative_qualified = True
    if not qualified:
        return False, "no actual verification report matching proof"
    if not negative_qualified:
        return False, "no valid negative-control report"
    final = audit.get("final_review")
    if not isinstance(final, dict) or final.get("approved") is not True or not _empty(final.get("issues")):
        return False, "independent final review not approved"
    if not _approved_independent_review(final, entry["proof_sha256"], statement_sha):
        return False, "final reviewer identity, status, or hash mismatch"
    final_reviewer = final["reviewer"].strip()
    prior_reviewers = actual_reviewers | {_identity(actual, "reviewer")}
    submit_reviewer = entry.get("reviewer", _identity(actual, "reviewer"))
    if isinstance(submit_reviewer, str) and submit_reviewer.strip():
        prior_reviewers.add(submit_reviewer.strip())
    if final_reviewer in prior_reviewers:
        return False, "final reviewer must differ from submit and actual reviewers"
    if not isinstance(final.get("connective"), str) or not final["connective"].strip():
        return False, "missing final connective"

    dependencies = entry.get("dependencies")
    if not isinstance(dependencies, list):
        return False, "invalid dependencies"
    seen = set()
    for reference in dependencies:
        if not isinstance(reference, dict):
            return False, "invalid dependency"
        dependency_id = reference.get("problem_id")
        if not isinstance(dependency_id, str):
            return False, "invalid dependency"
        try:
            dependency_id = _name(dependency_id)
        except MultirouteError:
            return False, "invalid dependency"
        if dependency_id in seen:
            return False, f"duplicate dependency: {dependency_id}"
        seen.add(dependency_id)
        dependency_path = library / f"{dependency_id}.json"
        if not dependency_path.is_file():
            return False, f"unknown dependency: {dependency_id}"
        try:
            dependency = _json(dependency_path, library)
        except MultirouteError as exc:
            if "hardlink" in str(exc) or "symlink" in str(exc):
                raise
            return False, f"dependency unavailable: {dependency_id}"
        if dependency.get("problem_id") != dependency_id:
            return False, f"dependency problem_id mismatch: {dependency_id}"
        if (reference.get("statement_sha256") != dependency.get("statement_sha256")
                or reference.get("proof_sha256") != dependency.get("proof_sha256")):
            return False, f"dependency relation hash mismatch: {dependency_id}"
        if dependency_id in stack:
            return False, "dependency cycle: " + " -> ".join((*stack, dependency_id))
        if dependency_id not in cache:
            ok, dependency_reason = _eligible(dependency, library, root, dependency_id,
                                              (*stack, dependency_id), cache)
            cache[dependency_id] = ok
            if not ok and dependency_reason.startswith("dependency cycle:"):
                return False, dependency_reason
        if not cache[dependency_id]:
            return False, f"dependency not eligible: {dependency_id}"
    return True, "eligible"


def scan_history_evidence(library_root: str | Path, problem_ids: list[str] | None = None) -> dict:
    """Inspect historical lemma records without exporting private proof text."""
    library = Path(library_root).resolve()
    if not library.is_dir():
        raise MultirouteError("history library missing")
    root = library.parent
    selected = None if problem_ids is None else {_name(x) for x in problem_ids}
    result = {"eligible": [], "rejected": {}}
    cache = {}
    for path in sorted(library.glob("*.json")):
        if selected is not None and path.stem not in selected:
            continue
        if path.is_symlink():
            raise MultirouteError("history library symlink rejected")
        entry = _json(path, library)
        ok, reason = _eligible(entry, library, root, path.stem, (path.stem,), cache)
        if ok:
            result["eligible"].append(path.stem)
        else:
            result["rejected"][path.stem] = reason
    result["counts"] = {"eligible": len(result["eligible"]), "rejected": len(result["rejected"]),
                        "total": len(result["eligible"]) + len(result["rejected"])}
    return result


def _source_descriptor(path: Path, root: Path) -> tuple[str, dict]:
    raw = _read(path, root)
    try:
        relative = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise MultirouteError("history attestation source escapes history root") from exc
    return relative, {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def build_history_attestation(library_root: str | Path, problem_ids: list[str] | None = None) -> dict:
    """Build a proof-free manifest only after strict history qualification."""
    library = Path(library_root).resolve()
    scan = scan_history_evidence(library, problem_ids)
    root = library.parent
    sources = {}
    records = []
    visited = set()

    def visit(problem_id: str) -> None:
        if problem_id in visited:
            return
        visited.add(problem_id)
        path = library / f"{problem_id}.json"
        relative, descriptor = _source_descriptor(path, root)
        sources[relative] = descriptor
        entry = _json(path, library)
        raw_dependencies = entry.get("dependencies")
        dependencies = raw_dependencies if isinstance(raw_dependencies, list) else []
        dependency_ids = [item.get("problem_id") for item in dependencies if isinstance(item, dict)]
        eligible = problem_id in scan["eligible"]
        conditions = _history_conditions(entry)
        records.append({
            "problem_id": problem_id,
            "run_id": entry.get("run_id"),
            "statement_sha256": entry.get("statement_sha256"),
            "proof_sha256": entry.get("proof_sha256"),
            "dependencies": dependency_ids,
            "eligible": eligible,
            "rejection_reason": None if eligible else scan["rejected"].get(problem_id),
            "source": relative,
            **conditions,
        })
        raw_audit = entry.get("audit_result")
        audit = raw_audit if isinstance(raw_audit, dict) else {}
        raw_reports = audit.get("verification_reports")
        reports = raw_reports if isinstance(raw_reports, list) else []
        for report in reports:
            if isinstance(report, str):
                report_path = Path(report)
                report_relative, report_descriptor = _source_descriptor(report_path, root)
                sources[report_relative] = report_descriptor
        if eligible:
            for dependency_id in dependency_ids:
                if isinstance(dependency_id, str):
                    visit(dependency_id)

    for problem_id in sorted([*scan["eligible"], *scan["rejected"]]):
        visit(problem_id)
    ordered_records = sorted(records, key=lambda item: item["problem_id"])
    return {
        "schema_version": 1,
        "kind": "rethlas.trusted_history",
        "library_root": str(library.resolve()),
        "eligible": list(scan["eligible"]),
        "rejected": dict(sorted(scan["rejected"].items())),
        "records": ordered_records,
        "sources": dict(sorted(sources.items())),
        "counts": dict(scan["counts"]),
    }


def _manifest_source_path(root: Path, value) -> Path:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise MultirouteError("invalid history attestation source")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise MultirouteError("invalid history attestation source")
    return root.joinpath(*path.parts)


def _validate_history_manifest(payload: dict) -> tuple[Path, Path]:
    if payload.get("kind") != "rethlas.trusted_history":
        raise MultirouteError("history attestation kind mismatch")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise MultirouteError("history attestation schema_version mismatch")
    raw_library = payload.get("library_root")
    if not isinstance(raw_library, str) or not raw_library.strip():
        raise MultirouteError("history attestation library root required")
    library = Path(raw_library)
    if not library.is_absolute() or not library.is_dir():
        raise MultirouteError("history attestation library root is invalid")
    library = library.resolve()
    root = library.parent
    sources = payload.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise MultirouteError("history attestation sources required")
    for relative, descriptor in sources.items():
        path = _manifest_source_path(root, relative)
        if (not isinstance(descriptor, dict) or set(descriptor) != {"sha256", "bytes"}
                or not isinstance(descriptor.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", descriptor["sha256"]) is None
                or type(descriptor.get("bytes")) is not int or descriptor["bytes"] < 0):
            raise MultirouteError("invalid history attestation source descriptor")
        raw = _read(path, root)
        if len(raw) != descriptor["bytes"] or hashlib.sha256(raw).hexdigest() != descriptor["sha256"]:
            raise MultirouteError("history attestation source hash or size mismatch")
    if not isinstance(payload.get("records"), list) or not payload["records"]:
        raise MultirouteError("history attestation records required")
    return library, root


def _history_report(value, root: Path) -> dict:
    if isinstance(value, str):
        path = Path(value)
        if not path.is_absolute():
            raise MultirouteError("history verification report path must be absolute")
        value = _json(path, root)
    if not isinstance(value, dict):
        raise MultirouteError("invalid history verification report")
    return value


def _history_approval_material(payload: dict, problem_id: str, run_id: str,
                               statement_sha: str, proof_sha: str,
                               assumptions: list[str]) -> dict:
    """Extract approval fields only from the unique, byte-bound eligible record."""
    library, root = _validate_history_manifest(payload)
    matches = []
    for record in payload["records"]:
        if not isinstance(record, dict) or record.get("eligible") is not True:
            continue
        recorded_run = record.get("run_id")
        if (record.get("problem_id") == problem_id
                and recorded_run in {run_id, run_id.removeprefix("auto_")}
                and record.get("statement_sha256") == statement_sha
                and record.get("proof_sha256") == proof_sha):
            matches.append(record)
    if len(matches) != 1:
        raise MultirouteError("history attestation must contain one unique eligible record")
    record = matches[0]
    source = record.get("source")
    source_path = _manifest_source_path(root, source)
    if source not in payload["sources"] or source_path.resolve() != (library / f"{problem_id}.json").resolve():
        raise MultirouteError("history attestation record source is not bound")
    entry = _json(source_path, root)
    if (entry.get("problem_id") != problem_id
            or entry.get("run_id") not in {run_id, run_id.removeprefix("auto_")}
            or entry.get("statement_sha256") != statement_sha
            or entry.get("proof_sha256") != proof_sha):
        raise MultirouteError("history attestation record identity mismatch")
    conditions = _history_conditions(entry)
    if any(record.get(key) != value for key, value in conditions.items()):
        raise MultirouteError("history attestation conditions mismatch")
    if conditions["assumptions"] != list(assumptions):
        raise MultirouteError("history attestation assumptions do not match evidence")
    ok, reason = _eligible(entry, library, root, problem_id)
    if not ok:
        raise MultirouteError(f"history attestation record is not eligible: {reason}")
    audit = entry["audit_result"]
    actual = None
    for value in audit.get("verification_reports", []):
        report = _history_report(value, root)
        name = report.get("name") or (Path(value).stem if isinstance(value, str) else "")
        if (isinstance(name, str) and name.startswith("actual_")
                and _matches_history_identity(report, problem_id, run_id)
                and _identity(report, "statement_sha256") == statement_sha
                and _identity(report, "proof_sha256") == proof_sha
                and _strict_actual(report)):
            body = report.get("report", report)
            details = body.get("verification_report", {})
            actual = {"name": name, "verdict": body.get("verdict"),
                      "critical_errors": details.get("critical_errors"), "gaps": details.get("gaps"),
                      "proof_sha256": proof_sha, "statement_sha256": statement_sha,
                      "http_status": report.get("http_status")}
            for key in ("reviewer", "reviewer_version", "verifier", "verifier_version",
                        "simulated", "skipped", "budget_blocked", "status"):
                if key in report:
                    actual[key] = report[key]
            break
    if actual is None:
        raise MultirouteError("history attestation has no eligible actual report")
    final = audit.get("final_review")
    if not isinstance(final, dict):
        raise MultirouteError("history attestation has no final review")
    allowed_final = {"approved", "issues", "status", "reviewer", "reviewer_version",
                     "proof_sha256", "statement_sha256", "blueprint_sha256", "connective",
                     "simulated", "skipped", "budget_blocked"}
    final = {key: value for key, value in final.items() if key in allowed_final}
    return {"actual": actual, "final": final, "source": source, **conditions}


def sign_history_attestation(library_root: str | Path, key: bytes,
                             problem_ids: list[str] | None = None) -> dict:
    payload = build_history_attestation(library_root, problem_ids)
    return {"payload": payload, "token": sign_attestation(payload, key)}


def verify_history_attestation(token: str, key: bytes, library_root: str | Path | None = None,
                               problem_ids: list[str] | None = None) -> dict:
    payload = verify_attestation(token, key)
    library, _ = _validate_history_manifest(payload)
    if library_root is not None:
        if Path(library_root).resolve() != library:
            raise MultirouteError("history attestation library root mismatch")
        current = build_history_attestation(library_root, problem_ids)
        if current != payload:
            raise MultirouteError("history attestation does not match current files")
    return payload

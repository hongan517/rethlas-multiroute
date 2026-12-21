"""Versioned evidence import, citation, revocation and review-queue export."""
from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import hmac
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from functools import wraps

from .multiroute import (FileLock, MultirouteError, _is_placeholder_reviewer, atomic_json,
                         canonical_bytes, canonical_hash, read_json, require_bool)
from .multiroute_auth import _require_key, sign_attestation, verify_attestation
from .multiroute_history import _history_approval_material


_EVIDENCE_TYPES = ("route", "synthetic_test", "trusted_history")


def _content_hash(value, evidence_type):
    if evidence_type == "trusted_history":
        return hashlib.sha256(value.encode("utf-8")).hexdigest()
    return canonical_hash(value)


def _condition_fields(assumptions, conditional_assumptions, proof_status, publication_scope):
    assumptions = list(assumptions or [])
    if assumptions:
        if proof_status is None:
            proof_status = "conditional"
        if publication_scope is None:
            publication_scope = "conditional_only"
        if proof_status != "conditional" or publication_scope != "conditional_only":
            raise MultirouteError("conditional evidence requires conditional proof status and scope")
        if not isinstance(conditional_assumptions, list) or len(conditional_assumptions) != len(assumptions):
            raise MultirouteError("conditional package must cover every assumption exactly once")
        normalized = []
        for entry in conditional_assumptions:
            if not isinstance(entry, dict) or set(entry) != {"condition", "basis", "location", "unresolved"}:
                raise MultirouteError("invalid conditional package entry")
            if any(not isinstance(entry[key], str) or not entry[key].strip()
                   for key in ("condition", "basis", "location")):
                raise MultirouteError("conditional package requires condition, basis, and location")
            if entry["unresolved"] is not True:
                raise MultirouteError("conditional package must preserve unresolved conditions")
            normalized.append({key: entry[key] for key in ("condition", "basis", "location", "unresolved")})
        if sorted(entry["condition"] for entry in normalized) != sorted(assumptions):
            raise MultirouteError("conditional package does not match evidence assumptions")
        conditional_assumptions = sorted(normalized, key=lambda entry: entry["condition"])
    else:
        if conditional_assumptions not in (None, []):
            raise MultirouteError("unconditional evidence cannot carry a conditional package")
        if proof_status is None:
            proof_status = "unconditional"
        if publication_scope is None:
            publication_scope = "unconditional"
        if proof_status != "unconditional" or publication_scope != "unconditional":
            raise MultirouteError("unconditional evidence has invalid proof status or scope")
        conditional_assumptions = []
    return {"conditional_assumptions": conditional_assumptions,
            "conditional_package_sha256": canonical_hash(conditional_assumptions),
            "proof_status": proof_status, "publication_scope": publication_scope}


def _math_fingerprint(content):
    conditions = _condition_fields(content.get("assumptions"), content.get("conditional_assumptions"),
                                   content.get("proof_status"), content.get("publication_scope"))
    return canonical_hash({**{key: content.get(key) for key in
                              ("problem_id", "statement", "proof", "assumptions", "dependencies")},
                           "conditional_package_sha256": conditions["conditional_package_sha256"],
                           "proof_status": conditions["proof_status"],
                           "publication_scope": conditions["publication_scope"]})


def _validate_origin(evidence_type, trusted_history):
    if evidence_type not in _EVIDENCE_TYPES:
        raise MultirouteError("unsupported evidence type")
    require_bool(trusted_history, "trusted_history")
    if evidence_type == "trusted_history":
        if trusted_history is not True:
            raise MultirouteError("trusted history origin required")
    elif trusted_history is not False:
        raise MultirouteError("trusted history origin is invalid for this evidence type")


def _is_test_marker(value):
    if not isinstance(value, str):
        return False
    tokens = re.findall(r"[a-z0-9]+", value.casefold().replace("_", "-"))
    return any(tokens[index:index + 2] in (["synthetic", "test"], ["test", "library"])
               for index in range(max(0, len(tokens) - 1)))


def _approval_signature(key, kind, payload):
    body = canonical_bytes({"kind": kind, "payload": payload})
    digest = hmac.new(key, body, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _verify_approval_signature(event, key):
    signature = event.get("signature")
    if not isinstance(signature, str) or not signature:
        raise MultirouteError("evidence approval signature missing")
    try:
        supplied = base64.b64decode(signature + "=" * (-len(signature) % 4),
                                    altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MultirouteError("evidence approval signature mismatch") from exc
    expected = _approval_signature(key, event["kind"], event.get("payload"))
    try:
        valid = hmac.compare_digest(supplied, base64.b64decode(
            expected + "=" * (-len(expected) % 4), altchars=b"-_", validate=True))
    except (binascii.Error, ValueError) as exc:
        raise MultirouteError("evidence approval signature mismatch") from exc
    if not valid:
        raise MultirouteError("evidence approval signature mismatch")


def _synchronized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._locked():
            return method(self, *args, **kwargs)
    return wrapped


class EvidenceLibrary:
    def __init__(self, store, approval_key=None, allow_test_evidence=False,
                 independent_reviewers=None):
        self.store = store
        try:
            self._approval_key = _require_key(approval_key)
        except MultirouteError as exc:
            raise MultirouteError("approval key must be explicit bytes of at least 32 bytes") from exc
        self.allow_test_evidence = require_bool(allow_test_evidence, "allow_test_evidence")
        if independent_reviewers is None:
            if not self.allow_test_evidence:
                raise MultirouteError("independent reviewer allowlist must be explicit in production")
            independent_reviewers = {"test-independent-reviewer"}
        if isinstance(independent_reviewers, (str, bytes)):
            raise MultirouteError("independent reviewer allowlist must be a collection of identities")
        try:
            reviewers = frozenset(independent_reviewers)
        except TypeError as exc:
            raise MultirouteError("independent reviewer allowlist must be a collection of identities") from exc
        if (not reviewers or any(not isinstance(value, str) or not value.strip() or value == "independent"
                                 for value in reviewers)):
            raise MultirouteError("independent reviewer identities must be explicit and non-generic")
        self.independent_reviewers = reviewers
        self._lock = threading.RLock()
        self._local = threading.local()

    @contextmanager
    def _locked(self):
        depth = getattr(self._local, "depth", 0)
        if depth:
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth = depth
            return
        with self._lock, FileLock(self.store.path / ".lock"):
            self._local.depth = 1
            try:
                yield
            finally:
                self._local.depth = 0

    @_synchronized
    def _events(self, kind=None):
        events = []
        previous = None
        count = 0
        last_previous = None
        for event in self.store._rows("events.jsonl"):
            event_kind = event.get("kind", "")
            if not event_kind.startswith("evidence_"):
                continue
            expected = canonical_hash({"kind": event_kind, "payload": event.get("payload"),
                                       "previous_hash": event.get("previous_hash")})
            if event.get("previous_hash") != previous or event.get("event_hash") != expected:
                raise MultirouteError("evidence event integrity mismatch")
            if event_kind == "evidence_approve":
                _verify_approval_signature(event, self._approval_key)
            previous = expected
            last_previous = event.get("previous_hash")
            count += 1
            if kind is None or event_kind == kind:
                events.append(event)
        self._verify_chain_head(previous, last_previous, count)
        return events

    def _verify_chain_head(self, event_hash, previous_hash, count):
        # An empty stream without a head is also the valid crash-recovery state
        # for content written before its submission event. If every event and
        # the head are deleted and no external anchor exists, that erasure is
        # indistinguishable from a crash; approve() still requires an explicit
        # submission event before any approval can be emitted.
        if (event_hash is None and count == 0
                and not os.path.lexists(self.store.path / "evidence_chain_head.json")):
            return
        try:
            head = read_json(self.store.path / "evidence_chain_head.json")
        except (MultirouteError, OSError) as exc:
            raise MultirouteError("evidence chain head missing or unreadable") from exc
        token = head.get("token") if isinstance(head, dict) else None
        if not isinstance(token, str):
            raise MultirouteError("evidence chain head signature mismatch")
        try:
            payload = verify_attestation(token, self._approval_key)
        except MultirouteError as exc:
            raise MultirouteError("evidence chain head signature mismatch") from exc
        expected = {"kind": "rethlas.evidence_chain_head", "schema_version": 1,
                    "event_hash": event_hash, "previous_hash": previous_hash,
                    "sequence": count}
        if payload != expected:
            raise MultirouteError("evidence chain head mismatch")

    def _write_chain_head(self, events):
        atomic_json(self.store.path / "evidence_chain_head.json", {"token": sign_attestation({
            "kind": "rethlas.evidence_chain_head", "schema_version": 1,
            "event_hash": events[-1]["event_hash"],
            "previous_hash": events[-1]["previous_hash"],
            "sequence": len(events)}, self._approval_key)})

    def _content_path(self, evidence_id):
        return self.store.path / "evidence" / f"{evidence_id}.json"

    def _load(self, evidence_id):
        content = read_json(self._content_path(evidence_id))
        core = {k: content.get(k) for k in ("problem_id", "route_id", "statement", "proof", "assumptions",
                                            "dependencies", "evidence_type", "trusted_history")}
        fingerprint = _math_fingerprint(content)
        if (content.get("evidence_id") != evidence_id or canonical_hash(core) != evidence_id
                or content.get("statement_sha256") != _content_hash(content.get("statement"), content.get("evidence_type"))
                or content.get("proof_sha256") != _content_hash(content.get("proof"), content.get("evidence_type"))
                or content.get("content_fingerprint", fingerprint) != fingerprint):
            raise MultirouteError("evidence content integrity mismatch")
        _validate_origin(content.get("evidence_type"), content.get("trusted_history"))
        condition_fields = _condition_fields(content.get("assumptions"), content.get("conditional_assumptions"),
                                             content.get("proof_status"), content.get("publication_scope"))
        if content.get("conditional_package_sha256") != condition_fields["conditional_package_sha256"]:
            raise MultirouteError("conditional package integrity mismatch")
        if content.get("evidence_type") == "synthetic_test" and not self.allow_test_evidence:
            raise MultirouteError("test evidence is forbidden in production")
        events = [e for e in self._events() if e["payload"].get("evidence_id") == evidence_id]
        status = "pending"
        sources = []
        review = None
        submitted = False
        for event in events:
            payload = event["payload"]
            if event["kind"] == "evidence_submit":
                submitted = True
                sources.extend(payload.get("sources", []))
            elif event["kind"] == "evidence_approve":
                if not submitted:
                    raise MultirouteError("evidence approval has no submission")
                persisted = payload.get("review")
                if not isinstance(persisted, dict):
                    raise MultirouteError("invalid persisted approval")
                validated = self._validate_approval(
                    content, persisted.get("actual"), persisted.get("final"),
                    persisted.get("evidence_type"), persisted.get("trusted_history"),
                    persisted.get("source"), check_dependencies=False,
                    attestation=persisted.get("attestation"))
                if persisted != validated:
                    raise MultirouteError("persisted approval does not match attestation")
                status = "approved"
                review = validated
            elif event["kind"] == "evidence_revoke":
                status = "revoked"
                review = payload.get("review")
        if not self.allow_test_evidence and any(_is_test_marker(value) for value in sources):
            raise MultirouteError("test evidence is forbidden in production")
        if status == "approved" and any(self._get(dep)["status"] == "revoked" for dep in content["dependencies"]):
            status = "revoked"
        required_conditions = set(content["assumptions"])
        for dep in content["dependencies"]:
            required_conditions.update(self._get(dep)["required_conditions"])
        return {**content, "content_fingerprint": fingerprint, "status": status, "sources": sorted(set(sources)), "review": review,
                "required_conditions": sorted(required_conditions)}

    @_synchronized
    def _get(self, evidence_id):
        if not isinstance(evidence_id, str) or not evidence_id:
            raise MultirouteError("invalid evidence id")
        if not self._content_path(evidence_id).is_file():
            raise MultirouteError("missing evidence")
        return self._load(evidence_id)

    @_synchronized
    def _emit(self, kind, payload):
        with self._locked():
            events = self._events()
            previous = events[-1]["event_hash"] if events else None
            event_hash = canonical_hash({"kind": kind, "payload": payload, "previous_hash": previous})
            row = {"event_id": canonical_hash([kind, payload, previous, time.time_ns()]),
                   "kind": kind, "payload": payload, "previous_hash": previous,
                   "event_hash": event_hash, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            if kind == "evidence_approve":
                row["signature"] = _approval_signature(self._approval_key, kind, payload)
            self.store._append_unlocked("events.jsonl", row)
            self._write_chain_head(events + [row])

    @_synchronized
    def submit(self, route_id, statement, proof, assumptions=None, dependencies=None,
               reviewer=None, reviewer_version=None, source="route", evidence_type="route",
               trusted_history=False, conditional_assumptions=None, proof_status=None,
               publication_scope=None):
        self.store.route(route_id)
        _validate_origin(evidence_type, trusted_history)
        if evidence_type == "synthetic_test" and not self.allow_test_evidence:
            raise MultirouteError("test evidence is forbidden in production")
        if not self.allow_test_evidence and _is_test_marker(source):
            raise MultirouteError("test evidence is forbidden in production")
        for value in (statement, proof):
            if not isinstance(value, str) or not value.strip():
                raise MultirouteError("statement and proof must be nonempty text")
        assumptions = assumptions or []
        dependencies = dependencies or []
        if not isinstance(assumptions, list) or not all(isinstance(x, str) for x in assumptions):
            raise MultirouteError("invalid assumptions")
        condition_fields = _condition_fields(assumptions, conditional_assumptions, proof_status, publication_scope)
        for dep in dependencies:
            item = self._get(dep)
            if item["problem_id"] != self.store.read_group()["problem_id"]:
                raise MultirouteError("cross-problem evidence")
        if reviewer and (not isinstance(reviewer_version, str) or not reviewer_version):
            raise MultirouteError("reviewer version required")
        core = {"problem_id": self.store.read_group()["problem_id"], "route_id": route_id,
                "statement": statement, "proof": proof, "assumptions": assumptions,
                "dependencies": list(dependencies), "evidence_type": evidence_type,
                "trusted_history": trusted_history}
        evidence_id = canonical_hash(core)
        fingerprint = _math_fingerprint({**core, **condition_fields})
        equivalent_id = None
        with self._locked():
            self._events()
            for path in sorted((self.store.path / "evidence").glob("*.json")):
                existing = read_json(path, root=self.store.path)
                if (existing.get("problem_id") == core["problem_id"]
                        and existing.get("evidence_type") == core["evidence_type"]
                        and existing.get("trusted_history") == core["trusted_history"]
                        and _math_fingerprint(existing) == fingerprint):
                    equivalent_id = existing.get("evidence_id")
                    break
            if equivalent_id is not None:
                evidence_id = equivalent_id
            else:
                content = {**core, **condition_fields, "evidence_id": evidence_id,
                           "content_fingerprint": fingerprint,
                           "statement_sha256": _content_hash(statement, evidence_type),
                           "proof_sha256": _content_hash(proof, evidence_type),
                           "reviewer": reviewer, "reviewer_version": reviewer_version}
                path = self._content_path(evidence_id)
                if not path.exists():
                    atomic_json(path, content)
        self._emit("evidence_submit", {"evidence_id": evidence_id, "sources": [source]})
        return self._get(evidence_id)

    def _validate_approval(self, item, actual, final_review, evidence_type, trusted_history,
                           source, check_dependencies=True, attestation=None):
        material = None
        _validate_origin(evidence_type, trusted_history)
        if evidence_type != item["evidence_type"] or trusted_history is not item["trusted_history"]:
            raise MultirouteError("evidence origin does not match submission")
        if evidence_type == "trusted_history":
            if not isinstance(attestation, str) or not attestation:
                raise MultirouteError("trusted history attestation required")
            attested = verify_attestation(attestation, self._approval_key)
            material = _history_approval_material(
                attested, item["problem_id"], item["route_id"], item["statement_sha256"],
                item["proof_sha256"], item["assumptions"])
            actual = material["actual"]
            final_review = material["final"]
            source = material["source"]
        if not self.allow_test_evidence and _is_test_marker(source):
            raise MultirouteError("test evidence is forbidden in production")
        if evidence_type == "synthetic_test" and not self.allow_test_evidence:
            raise MultirouteError("test evidence is forbidden in production")
        if not isinstance(actual, dict) or not isinstance(actual.get("name"), str) or re.fullmatch(
                r"actual_[A-Za-z0-9][A-Za-z0-9_.-]*", actual["name"]) is None:
            raise MultirouteError("actual verification report required")
        for flag in ("simulated", "skipped", "budget_blocked"):
            if flag in actual and actual[flag] is not False:
                raise MultirouteError("actual verification was simulated, skipped, or blocked")
        if "status" in actual and actual["status"] not in {"completed", "correct", "passed"}:
            raise MultirouteError("actual verification was not successful")
        if actual.get("verdict") != "correct":
            raise MultirouteError("verification did not pass")
        for key in ("critical_errors", "gaps"):
            if key not in actual or actual[key] != []:
                raise MultirouteError(f"missing or nonempty {key}")
        if actual.get("proof_sha256") != item["proof_sha256"] or actual.get("statement_sha256") != item["statement_sha256"]:
            raise MultirouteError("verification hash mismatch")
        if not isinstance(final_review, dict):
            raise MultirouteError("invalid final review")
        require_bool(final_review.get("approved"), "approved")
        for flag in ("simulated", "skipped", "budget_blocked"):
            if flag in final_review and final_review[flag] is not False:
                raise MultirouteError("independent final review was simulated, skipped, or blocked")
        if "status" in final_review and final_review["status"] != "approved":
            raise MultirouteError("independent final review was not approved")
        if final_review["approved"] is not True or final_review.get("issues") != []:
            raise MultirouteError("independent final review did not pass")
        reviewer = final_review.get("reviewer")
        if (not isinstance(reviewer, str) or reviewer not in self.independent_reviewers
                or _is_placeholder_reviewer(reviewer)):
            raise MultirouteError("independent reviewer identity is not allowed")
        submit_reviewer = item.get("reviewer")
        if submit_reviewer is not None and reviewer == submit_reviewer:
            raise MultirouteError("final reviewer must differ from submit reviewer")
        actual_reviewer = actual.get("reviewer")
        if not isinstance(actual_reviewer, str) or _is_placeholder_reviewer(actual_reviewer):
            raise MultirouteError("actual reviewer identity is not explicit")
        if not isinstance(actual.get("reviewer_version"), str) or not actual["reviewer_version"].strip():
            raise MultirouteError("actual reviewer version required")
        if reviewer == actual_reviewer.strip():
            raise MultirouteError("final reviewer must differ from actual reviewer")
        if not isinstance(final_review.get("reviewer_version"), str) or not final_review["reviewer_version"].strip():
            raise MultirouteError("independent reviewer version required")
        if (final_review.get("proof_sha256") != item["proof_sha256"]
                or final_review.get("statement_sha256") != item["statement_sha256"]):
            raise MultirouteError("final review hash mismatch")
        if check_dependencies:
            for dep in item["dependencies"]:
                if self._get(dep)["status"] != "approved":
                    raise MultirouteError("dependency is not approved")
        review = {"actual": actual, "final": final_review, "evidence_type": evidence_type,
                  "trusted_history": trusted_history, "source": source}
        review.update(_condition_fields(item.get("assumptions"), item.get("conditional_assumptions"),
                                        item.get("proof_status"), item.get("publication_scope")))
        if material is not None:
            review.update({key: material[key] for key in
                           ("assumptions", "conditional_assumptions", "proof_status")})
        if attestation is not None:
            review["attestation"] = attestation
        return review

    @_synchronized
    def approve(self, evidence_id, actual, final_review, evidence_type, trusted_history, source,
                attestation=None):
        item = self._get(evidence_id)
        if not any(event["payload"].get("evidence_id") == evidence_id
                   for event in self._events("evidence_submit")):
            raise MultirouteError("evidence approval has no submission")
        review = self._validate_approval(item, actual, final_review, evidence_type,
                                         trusted_history, source, attestation=attestation)
        self._emit("evidence_approve", {"evidence_id": evidence_id, "review": review})
        return self._get(evidence_id)

    @_synchronized
    def revoke(self, evidence_id, reason):
        item = self._get(evidence_id)
        if item["status"] != "approved":
            raise MultirouteError("only approved evidence can be revoked")
        self._emit("evidence_revoke", {"evidence_id": evidence_id,
                                       "review": {"reason": reason, "reviewer": "operator", "reviewer_version": "1"}})
        return self._get(evidence_id)

    def _check_cycle(self, evidence_id, new_dependencies):
        graph = {}

        def visit(node, stack):
            if node in stack:
                raise MultirouteError("evidence dependency cycle")
            if node in graph:
                return
            deps = new_dependencies if node == evidence_id else self._get(node)["dependencies"]
            graph[node] = deps
            for dep in deps:
                self._get(dep)
                visit(dep, stack | {node})

        visit(evidence_id, set())

    @_synchronized
    def add_dependency(self, evidence_id, dependency_id):
        item = self._get(evidence_id)
        self._get(dependency_id)
        deps = list(dict.fromkeys(item["dependencies"] + [dependency_id]))
        self._check_cycle(evidence_id, deps)
        return self.submit(item["route_id"], item["statement"], item["proof"], item["assumptions"],
                           deps, item["reviewer"], item["reviewer_version"], source="dependency-revision",
                           evidence_type=item["evidence_type"], trusted_history=item["trusted_history"],
                           conditional_assumptions=item["conditional_assumptions"],
                           proof_status=item["proof_status"], publication_scope=item["publication_scope"])

    @_synchronized
    def reference(self, evidence_id, route_id, location, satisfied_conditions, *, usage=None):
        if (type(satisfied_conditions) is not list
                or any(not isinstance(condition, str) for condition in satisfied_conditions)):
            raise MultirouteError("satisfied conditions must be a list of strings")
        if not isinstance(location, str) or not location.strip():
            raise MultirouteError("citation location required")
        conditions = list(satisfied_conditions)
        self.store.route(route_id)
        item = self._get(evidence_id)
        if item["status"] != "approved":
            raise MultirouteError("unapproved or revoked evidence cannot be cited")
        if item["problem_id"] != self.store.read_group()["problem_id"]:
            raise MultirouteError("cross-problem citation")
        required = set(item["required_conditions"])
        missing = required - set(conditions)
        if missing:
            raise MultirouteError(f"unsatisfied conditions: {sorted(missing)}")
        citation_status = "active"
        validated_usage = None
        if required:
            if usage is None:
                citation_status = "conditional"
                validated_usage = {"provided_conditions": conditions,
                                   "missing": ["version_bound_condition_uses"]}
            else:
                validated_usage = self._validate_condition_usage(item, location, required, usage)
                if any(use["unresolved"] for use in validated_usage["condition_uses"]):
                    citation_status = "conditional"
        elif usage is not None:
            validated_usage = self._validate_condition_usage(item, location, set(), usage)
        reference_id = uuid.uuid4().hex
        self._emit("evidence_reference", {"reference_id": reference_id, "evidence_id": evidence_id,
                                          "route_id": route_id, "location": location,
                                          "satisfied_conditions": conditions,
                                          "citation_status": citation_status,
                                          "usage": validated_usage})
        return {"reference_id": reference_id, "evidence_id": evidence_id, "route_id": route_id,
                "location": location, "satisfied_conditions": conditions,
                "citation_status": citation_status, "usage": validated_usage}

    @staticmethod
    def _validate_condition_usage(item, location, required, usage):
        keys = {"evidence_id", "content_fingerprint", "proof_sha256", "statement_sha256",
                "location", "condition_uses"}
        if not isinstance(usage, dict) or set(usage) != keys:
            raise MultirouteError("conditional usage package has invalid fields")
        for key in ("evidence_id", "content_fingerprint", "proof_sha256", "statement_sha256"):
            if usage[key] != item[key]:
                raise MultirouteError("conditional usage evidence version or hash mismatch")
        if usage["location"] != location:
            raise MultirouteError("conditional usage location mismatch")
        uses = usage["condition_uses"]
        if not isinstance(uses, list):
            raise MultirouteError("conditional usage condition_uses must be a list")
        validated = []
        for use in uses:
            if not isinstance(use, dict) or set(use) != {"condition", "substitution", "basis", "unresolved"}:
                raise MultirouteError("conditional usage item has invalid fields")
            if not isinstance(use["condition"], str) or not isinstance(use["substitution"], str) or not use["substitution"].strip():
                raise MultirouteError("conditional usage requires condition and substitution")
            if (not isinstance(use["basis"], list) or not use["basis"]
                    or any(not isinstance(value, str) or not value.strip() for value in use["basis"])):
                raise MultirouteError("conditional usage requires a nonempty textual basis")
            if (not isinstance(use["unresolved"], list)
                    or any(not isinstance(value, str) or not value.strip() for value in use["unresolved"])):
                raise MultirouteError("conditional usage unresolved must be a list of findings")
            validated.append(copy.deepcopy(use))
        if {use["condition"] for use in validated} != required or len(validated) != len(required):
            raise MultirouteError("conditional usage must bind every required condition exactly once")
        return {**copy.deepcopy(usage), "condition_uses": validated}

    @_synchronized
    def reference_state(self, reference_id):
        refs = [e["payload"] for e in self._events("evidence_reference") if e["payload"]["reference_id"] == reference_id]
        if not refs:
            raise MultirouteError("missing reference")
        ref = refs[0]
        if self._get(ref["evidence_id"])["status"] == "revoked":
            return "needs_review"
        if "citation_status" in ref:
            return ref["citation_status"]
        item = self._get(ref["evidence_id"])
        if item["required_conditions"] or ref.get("satisfied_conditions"):
            return "conditional"
        return "active"

    @_synchronized
    def snapshot_for_route(self, route_id):
        self.store.route(route_id)
        self._events()
        approved = []
        for path in sorted((self.store.path / "evidence").glob("*.json")):
            item = self._load(path.stem)
            if item["status"] == "approved":
                approved.append({k: item[k] for k in ("evidence_id", "content_fingerprint", "statement", "proof", "assumptions",
                                                       "dependencies", "statement_sha256", "proof_sha256",
                                                       "reviewer", "reviewer_version", "sources", "review",
                                                       "evidence_type", "trusted_history", "required_conditions",
                                                       "conditional_assumptions", "conditional_package_sha256",
                                                       "proof_status", "publication_scope")})
        snapshot = {"problem_id": self.store.read_group()["problem_id"], "approved": approved}
        self.store.save_snapshot(snapshot)
        return snapshot

    @_synchronized
    def pending(self):
        self._events()
        result = []
        for path in sorted((self.store.path / "evidence").glob("*.json")):
            item = self._load(path.stem)
            if item["status"] == "pending":
                result.append(item)
        return result

    @_synchronized
    def export_queue(self, help_requests=None):
        queue = {"schema": 1, "pending": [
            {"evidence_id": e["evidence_id"], "route_id": e["route_id"], "statement": e["statement"],
             "assumptions": e["assumptions"], "dependencies": e["dependencies"],
             "required_conditions": e["required_conditions"], "sources": e["sources"],
             "conditional_assumptions": e["conditional_assumptions"],
             "conditional_package_sha256": e["conditional_package_sha256"],
             "proof_status": e["proof_status"], "publication_scope": e["publication_scope"]}
            for e in self.pending()],
            "help_requests": help_requests or []}
        atomic_json(self.store.path / "review_queue.json", queue)
        return queue

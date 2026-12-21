"""Fail-closed, immutable storage primitives for the multiroute coordinator."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class MultirouteError(ValueError):
    pass


REVIEW_FINDING_FIELDS = ("issues", "gaps")


def validate_review_findings(review):
    if not isinstance(review, dict) or review.get("verdict") not in ("correct", "reject"):
        raise MultirouteError("invalid review verdict")
    fields = REVIEW_FINDING_FIELDS
    if "critical_errors" in review:
        fields += ("critical_errors",)
    for field in fields:
        findings = review.get(field)
        if not isinstance(findings, list) or any(not isinstance(item, str) for item in findings):
            raise MultirouteError(f"invalid review {field}")
        if review["verdict"] == "correct" and findings:
            raise MultirouteError(f"a correct review must have empty {field}")
    return review["verdict"]


def canonical_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_hash(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def require_id(value, name="id"):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise MultirouteError(f"invalid {name}")
    return value


def require_bool(value, name):
    if type(value) is not bool:
        raise MultirouteError(f"{name} must be a JSON boolean")
    return value


def _is_placeholder_reviewer(value):
    if not isinstance(value, str) or not value.strip():
        return True
    normalized = re.sub(r"[^a-z0-9]+", "", value.casefold())
    return normalized in {"independent", "independentreviewer", "samemodel", "step5samemodel"}


def _lstat(path: Path):
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _is_link(path: Path) -> bool:
    info = _lstat(path)
    if info is None:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _reject_links(path: Path):
    current = Path(os.path.abspath(path))
    while True:
        if _is_link(current):
            raise MultirouteError("link in coordinator path")
        if current == current.parent:
            break
        current = current.parent


def _validate_path(path: Path, *, root: Path | None = None) -> Path:
    path = Path(os.path.abspath(path))
    if root is not None:
        root = Path(os.path.abspath(root))
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise MultirouteError("path escapes group root") from exc
    _reject_links(path)
    info = _lstat(path)
    if info is not None:
        if not stat.S_ISREG(info.st_mode):
            raise MultirouteError("coordinator path is not a regular file")
        if getattr(info, "st_nlink", 1) != 1:
            raise MultirouteError("hardlinked file is not allowed")
    if root is not None:
        try:
            path.resolve(strict=False).relative_to(root.resolve(strict=False))
        except ValueError as exc:
            raise MultirouteError("path escapes group root") from exc
    return path


def _validate_open_file(fd: int, path: Path) -> None:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise MultirouteError("coordinator path is not a regular file")
    attributes = getattr(info, "st_file_attributes", 0)
    if attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise MultirouteError("link in coordinator path")
    if getattr(info, "st_nlink", 1) != 1:
        raise MultirouteError("hardlinked file is not allowed")
    try:
        path_info = os.stat(path, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise MultirouteError("coordinator file disappeared while opening") from exc
    if not stat.S_ISREG(path_info.st_mode):
        raise MultirouteError("coordinator path is not a regular file")
    if getattr(path_info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise MultirouteError("link in coordinator path")
    if (path_info.st_dev, path_info.st_ino) != (info.st_dev, info.st_ino):
        raise MultirouteError("coordinator file changed while opening")


def _open_checked(path: Path, flags: int, *, root: Path | None = None) -> int:
    path = _validate_path(path, root=root)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    binary = getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags | nofollow | binary, 0o600)
    try:
        # Re-check after opening so a parent junction or final path swap
        # between validation and open cannot redirect the descriptor.
        _validate_path(path, root=root)
        _validate_open_file(fd, path)
    except Exception:
        os.close(fd)
        raise
    return fd


def _read_bytes(path: Path, *, root: Path | None = None) -> bytes:
    fd = _open_checked(path, os.O_RDONLY, root=root)
    with os.fdopen(fd, "rb") as handle:
        return handle.read()


def atomic_json(path: Path, value):
    path = _validate_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _validate_path(path)
    fd, tmp = tempfile.mkstemp(prefix=".multiroute-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(canonical_bytes(value))
            f.flush()
            os.fsync(f.fileno())
        _validate_path(path)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path: Path, *, root: Path | None = None):
    try:
        return json.loads(_read_bytes(path, root=root).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MultirouteError(f"unreadable or corrupt JSON: {Path(path).name}") from exc


def _select_file_lock_backend():
    try:
        import msvcrt
    except ImportError:
        import fcntl
        return "fcntl", fcntl
    return "msvcrt", msvcrt


class FileLock:
    """Exclusive coordinator lock; also serializes threads on Windows."""
    def __init__(self, path: Path):
        self.path = path
        self.thread_lock = threading.Lock()
        self.handle = None
        self.backend_name = None
        self.backend = None

    def __enter__(self):
        self.thread_lock.acquire()
        try:
            self.backend_name, self.backend = _select_file_lock_backend()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = _open_checked(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND,
                               root=self.path.parent)
            self.handle = os.fdopen(fd, "a+b")
            self.handle.seek(0)
            deadline = time.monotonic() + 5
            while True:
                try:
                    if self.backend_name == "msvcrt":
                        self.backend.locking(self.handle.fileno(), self.backend.LK_NBLCK, 1)
                    else:
                        self.backend.flock(self.handle.fileno(), self.backend.LOCK_EX | self.backend.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise MultirouteError("coordinator is already running")
                    time.sleep(0.01)
            # Initialize only while holding the byte lock; concurrent creators
            # must not race an unprotected read/write on a fresh lock file.
            self.handle.seek(0)
            if self.handle.read(1) == b"":
                self.handle.write(b"0")
                self.handle.flush()
            return self
        except Exception:
            if self.handle:
                self.handle.close()
            self.thread_lock.release()
            raise

    def __exit__(self, *args):
        try:
            if self.handle:
                assert self.backend is not None
                try:
                    if self.backend_name == "msvcrt":
                        self.handle.seek(0)
                        self.backend.locking(self.handle.fileno(), self.backend.LK_UNLCK, 1)
                    else:
                        self.backend.flock(self.handle.fileno(), self.backend.LOCK_UN)
                finally:
                    self.handle.close()
        finally:
            self.thread_lock.release()


class GroupStore:
    def __init__(self, root: Path, data: dict, clock=None):
        self.path = Path(root)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        require_id(data["problem_id"], "problem_id")
        require_id(data["group_id"], "group_id")
        for key in ("statement", "allowed_references", "forbidden", "config", "initial_snapshot", "deadline_utc"):
            if key not in data:
                raise MultirouteError(f"missing {key}")
        if len(data["statement"].get("sections", [])) != 6:
            raise MultirouteError("problem statement must have six sections")
        self._parse_deadline(data["deadline_utc"])
        _reject_links(self.path)
        self.data = dict(data)
        self.data["statement_sha256"] = canonical_hash(data["statement"])
        self.data["snapshot_hash"] = canonical_hash(data["initial_snapshot"])
        self.data["config_sha256"] = canonical_hash(data["config"])
        self.data["identity_hash"] = canonical_hash({k: data[k] for k in
            ("problem_id", "group_id", "statement", "allowed_references", "forbidden", "config", "initial_snapshot", "deadline_utc")})
        self.data["schema"] = 1
        self._lock = threading.RLock()

    @classmethod
    def create(cls, root: Path, data: dict, clock=None) -> "GroupStore":
        store = cls(root, data, clock=clock)
        root = Path(root)
        root_existed = root.exists()
        root_was_empty = root_existed and not any(root.iterdir())

        def mark_pending(error_type, error):
            record = {"status": "pending_reconciliation", "problem_id": store.data["problem_id"],
                      "group_id": store.data["group_id"], "error_type": error_type,
                      "error": error, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            try:
                with (root / "creation_failure.json").open("xb") as handle:
                    handle.write(canonical_bytes(record))
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError:
                pass

        try:
            # Inspect and mutate creation state only under the same cross-process
            # lock. A concurrent creator must wait for normal creation to finish
            # rather than mistaking the lock file for an incomplete group.
            with FileLock(root / ".lock"):
                if (root / "group.json").exists():
                    raise MultirouteError("conflicting group directory")
                entries = list(root.iterdir())
                if (any(path.name != ".lock" for path in entries)
                        or (root_existed and not root_was_empty)):
                    mark_pending("IncompleteGroup", "group directory is not empty")
                    raise MultirouteError("group creation is pending reconciliation")
                root.mkdir(parents=True, exist_ok=True)
                atomic_json(root / "group.json", store.data)
                atomic_json(root / "snapshots" / f'{store.data["snapshot_hash"]}.json', data["initial_snapshot"])
                for name in ("routes.jsonl", "runs.jsonl", "requests.jsonl", "events.jsonl", "candidates.jsonl"):
                    (root / name).touch(exist_ok=False)
                atomic_json(root / "selections.json", {"selected_candidates": []})
                atomic_json(root / "review_queue.json", {"items": []})
        except MultirouteError:
            raise
        except Exception as exc:
            # Never remove a partially created group: recovery must inspect it.
            required = [root / "group.json", root / "snapshots" / f'{store.data["snapshot_hash"]}.json',
                        root / "selections.json", root / "review_queue.json"]
            required.extend(root / name for name in ("routes.jsonl", "runs.jsonl", "requests.jsonl", "events.jsonl", "candidates.jsonl"))
            if not all(path.exists() for path in required):
                mark_pending(type(exc).__name__, str(exc))
            raise
        return store

    @classmethod
    def open(cls, root: Path, clock=None) -> "GroupStore":
        root = Path(root)
        with FileLock(root / ".lock"):
            if (root / "creation_failure.json").exists():
                raise MultirouteError("group creation is pending reconciliation")
            data = read_json(root / "group.json", root=root)
            expected_identity = canonical_hash({k: data[k] for k in
                ("problem_id", "group_id", "statement", "allowed_references", "forbidden", "config", "initial_snapshot", "deadline_utc")})
            if data.get("identity_hash") != expected_identity:
                raise MultirouteError("group identity metadata corruption")
            store = cls(root, data, clock=clock)
            if canonical_hash(data["statement"]) != data["statement_sha256"]:
                raise MultirouteError("statement hash mismatch")
            if canonical_hash(data["config"]) != data["config_sha256"]:
                raise MultirouteError("config hash mismatch")
            store._repair_tails()
            store._reconcile_candidate_index()
            # Indexed candidates are authoritative too; opening a group must
            # not legitimize metadata that was modified after indexing.
            store.candidates()
            return store

    def _validate_candidate(self, candidate, candidate_id):
        if not isinstance(candidate, dict):
            raise MultirouteError("candidate must be a JSON object")
        require_id(candidate_id, "candidate_id")
        if candidate.get("candidate_id") != candidate_id:
            raise MultirouteError("candidate id mismatch")
        route_id = require_id(candidate.get("route_id"), "route_id")
        cycle = candidate.get("cycle")
        if type(cycle) is not int or cycle < 1:
            raise MultirouteError("invalid candidate cycle")
        if candidate.get("problem_id") != self.data["problem_id"]:
            raise MultirouteError("candidate problem identity mismatch")
        if candidate.get("group_id") != self.data["group_id"]:
            raise MultirouteError("candidate group identity mismatch")
        core = {k: v for k, v in candidate.items() if k not in
                ("candidate_id", "route_id", "cycle", "problem_id", "group_id", "content_hash")}
        digest = canonical_hash(core)
        if candidate.get("content_hash") != digest:
            raise MultirouteError("candidate hash mismatch")
        expected_id = f"{self.data['group_id'][:24]}-{route_id}-c{cycle}-{digest[:16]}"
        if candidate_id != expected_id:
            raise MultirouteError("candidate id/content mismatch")
        self.route(route_id)
        return candidate

    def _reconcile_candidate_index(self):
        directory = self.path / "candidates"
        _reject_links(directory)
        indexed = {row.get("candidate_id") for row in self._rows("candidates.jsonl")}
        missing = []
        for path in sorted(directory.glob("*.json")):
            candidate_id = path.stem
            if candidate_id in indexed:
                continue
            candidate = read_json(path, root=self.path)
            self._validate_candidate(candidate, candidate_id)
            missing.append({"candidate_id": candidate_id})
        for row in missing:
            self._append_unlocked("candidates.jsonl", row)

    @staticmethod
    def _parse_deadline(value):
        if not isinstance(value, str) or not value:
            raise MultirouteError("invalid deadline_utc")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise MultirouteError("invalid deadline_utc") from exc
        if parsed.tzinfo is None:
            raise MultirouteError("deadline_utc must include a timezone")
        return parsed.astimezone(timezone.utc)

    def assert_within_deadline(self):
        if self._clock() >= self._parse_deadline(self.data["deadline_utc"]):
            raise MultirouteError("group deadline exceeded")

    def assert_identity(self, data: dict):
        other = GroupStore(self.path, data)
        for key in ("problem_id", "group_id", "statement_sha256", "snapshot_hash", "config_sha256",
                    "allowed_references", "forbidden", "deadline_utc"):
            if other.data[key] != self.data[key]:
                raise MultirouteError(f"identity mismatch: {key}")

    def _repair_tails(self):
        for name in ("routes.jsonl", "runs.jsonl", "requests.jsonl", "events.jsonl", "candidates.jsonl"):
            path = self.path / name
            path = _validate_path(path, root=self.path)
            if not path.exists():
                raise MultirouteError(f"invalid ledger: {name}")
            raw = _read_bytes(path, root=self.path)
            if not raw or raw.endswith(b"\n"):
                continue
            cut = raw.rfind(b"\n") + 1
            for line in raw[:cut].splitlines():
                try:
                    json.loads(line)
                except json.JSONDecodeError as exc:
                    raise MultirouteError(f"corrupt complete row in {name}") from exc
            try:
                tail = json.loads(raw[cut:])
            except (json.JSONDecodeError, UnicodeDecodeError):
                tail = None
            fd = _open_checked(path, os.O_RDWR, root=self.path)
            with os.fdopen(fd, "r+b") as f:
                if isinstance(tail, dict):
                    # A complete JSON object without its line terminator is a
                    # committed row, not a partial write. Preserve it.
                    f.seek(0, os.SEEK_END)
                    f.write(b"\n")
                else:
                    # Only a syntactically incomplete final row may be discarded.
                    f.truncate(cut)
                f.flush()
                os.fsync(f.fileno())

    def _rows(self, name):
        path = self.path / name
        try:
            text = _read_bytes(path, root=self.path).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MultirouteError(f"corrupt ledger: {name}") from exc
        rows = []
        for line in text.splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise MultirouteError(f"corrupt ledger: {name}") from exc
        return rows

    def _append(self, name, row):
        with FileLock(self.path / ".lock"), self._lock:
            self._append_unlocked(name, row)

    def _append_unlocked(self, name, row):
        """Append while the caller already holds the coordinator file lock."""
        with self._lock:
            path = _validate_path(self.path / name, root=self.path)
            fd = _open_checked(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT,
                               root=self.path)
            with os.fdopen(fd, "ab") as f:
                f.write(canonical_bytes(row) + b"\n")
                f.flush()
                os.fsync(f.fileno())
            self.write_index()

    def write_index(self):
        counts = {name[:-6]: len(self._rows(name)) for name in
                  ("routes.jsonl", "runs.jsonl", "requests.jsonl", "events.jsonl", "candidates.jsonl")}
        counts["schema"] = 1
        atomic_json(self.path / "index.json", counts)

    def read_index(self):
        expected = {name[:-6]: len(self._rows(name)) for name in
                    ("routes.jsonl", "runs.jsonl", "requests.jsonl", "events.jsonl", "candidates.jsonl")}
        expected["schema"] = 1
        try:
            if read_json(self.path / "index.json", root=self.path) == expected:
                return expected
        except MultirouteError:
            pass
        self.write_index()
        return expected

    def read_group(self):
        return deepcopy(self.data)

    def initial_snapshot(self):
        snapshot = read_json(self.path / "snapshots" / f'{self.data["snapshot_hash"]}.json', root=self.path)
        if canonical_hash(snapshot) != self.data["snapshot_hash"]:
            raise MultirouteError("initial snapshot hash mismatch")
        return snapshot

    def save_snapshot(self, snapshot):
        digest = canonical_hash(snapshot)
        path = self.path / "snapshots" / f"{digest}.json"
        if not path.exists():
            atomic_json(path, snapshot)
        return digest

    def append_event(self, kind, payload):
        row = self._event_row(kind, payload)
        self._append("events.jsonl", row)
        return row

    @staticmethod
    def _event_row(kind, payload):
        return {"event_id": canonical_hash([kind, payload, time.time_ns()]), "kind": kind, "payload": payload,
                "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def append_event_unlocked(self, kind, payload):
        row = self._event_row(kind, payload)
        self._append_unlocked("events.jsonl", row)
        return row

    def add_route(self, route):
        require_id(route.get("route_id"), "route_id")
        for key in ("method", "first_estimate", "failure_criteria", "materials", "first_stop"):
            if key not in route:
                raise MultirouteError(f"missing route field: {key}")
        if any(r["route_id"] == route["route_id"] for r in self.routes()):
            raise MultirouteError("duplicate route")
        self._append("routes.jsonl", route)
        return route

    def routes(self):
        return self._rows("routes.jsonl")

    def route(self, route_id):
        for route in self.routes():
            if route["route_id"] == route_id:
                return route
        raise MultirouteError("unknown route")

    def validate_run_resume(self, run_id, route_id):
        require_id(run_id, "run_id")
        self.route(route_id)
        known = next((r for r in self.runs() if r["run_id"] == run_id), None)
        if known is None:
            raise MultirouteError("unknown run for resume")
        if known.get("problem_id") != self.data["problem_id"] or known.get("group_id") != self.data["group_id"]:
            raise MultirouteError("run identity group mismatch")
        if known.get("route_id") != route_id:
            raise MultirouteError("run identity route mismatch")
        return known

    def register_run(self, run_id, route_id, parent_candidate=None, resume=False):
        require_id(run_id, "run_id")
        with FileLock(self.path / ".lock"), self._lock:
            self.route(route_id)
            old = self.runs()
            known = next((r for r in old if r["run_id"] == run_id), None)
            if known is None and resume:
                raise MultirouteError("unknown run for resume")
            if known is not None:
                if not resume:
                    raise MultirouteError("run id already exists")
                return self.validate_run_resume(run_id, route_id)
            self.assert_within_deadline()
            row = {"run_id": run_id, "route_id": route_id, "problem_id": self.data["problem_id"],
                   "group_id": self.data["group_id"], "parent_candidate": parent_candidate}
            if parent_candidate is not None:
                self.load_candidate(parent_candidate)
            self._append_unlocked("runs.jsonl", row)
            return row

    def runs(self):
        return self._rows("runs.jsonl")

    def save_candidate(self, route_id, cycle, payload, candidate_id=None):
        self.route(route_id)
        if type(cycle) is not int or cycle < 1:
            raise MultirouteError("invalid cycle")
        reserved = {"candidate_id", "route_id", "cycle", "problem_id", "group_id", "content_hash"}
        if reserved.intersection(payload):
            raise MultirouteError("candidate payload contains authoritative identity")
        for key in ("statement", "proof", "assumptions"):
            if key not in payload:
                raise MultirouteError(f"missing candidate field: {key}")
        digest = canonical_hash(payload)
        computed_id = f"{self.data['group_id'][:24]}-{route_id}-c{cycle}-{digest[:16]}"
        if candidate_id is not None and candidate_id != computed_id:
            raise MultirouteError("candidate id/content mismatch")
        candidate_id = computed_id
        row = {**payload, "candidate_id": candidate_id, "route_id": route_id, "cycle": cycle,
               "problem_id": self.data["problem_id"], "group_id": self.data["group_id"],
               "content_hash": digest}
        path = self.path / "candidates" / f"{candidate_id}.json"
        with FileLock(self.path / ".lock"), self._lock:
            if path.exists():
                old = read_json(path, root=self.path)
                if canonical_hash(old) != canonical_hash(row):
                    raise MultirouteError("immutable candidate conflict")
                return old
            atomic_json(path, row)
            self._append_unlocked("candidates.jsonl", {"candidate_id": candidate_id})
        return row

    def candidates(self):
        result = []
        for item in self._rows("candidates.jsonl"):
            candidate_id = require_id(item.get("candidate_id"), "candidate_id")
            result.append(self.load_candidate(candidate_id))
        return result

    def load_candidate(self, candidate_id):
        require_id(candidate_id, "candidate_id")
        indexed = {item.get("candidate_id") for item in self._rows("candidates.jsonl")}
        if candidate_id not in indexed:
            raise MultirouteError("candidate is not indexed in this group")
        path = self.path / "candidates" / f"{candidate_id}.json"
        try:
            candidate = read_json(path, root=self.path)
        except MultirouteError as exc:
            raise MultirouteError("missing or unreadable candidate") from exc
        return self._validate_candidate(candidate, candidate_id)

    def select_reviewed_candidate(self, candidate_ids, reviews, reason):
        """Select only a candidate whose exact content has a correct bound review."""
        if not isinstance(candidate_ids, list) or any(not isinstance(value, str) for value in candidate_ids):
            raise MultirouteError("candidate_ids must be a list of strings")
        if not isinstance(reviews, list) or any(not isinstance(value, dict) for value in reviews):
            raise MultirouteError("reviews must be a list of bound review records")
        if not isinstance(reason, str) or not reason.strip():
            raise MultirouteError("selection reason is required")
        candidates = [self.load_candidate(candidate_id) for candidate_id in candidate_ids]
        by_id = {candidate["candidate_id"]: candidate for candidate in candidates}
        verdicts = {}
        for review in reviews:
            candidate_id = review.get("candidate_id")
            if candidate_id not in by_id:
                raise MultirouteError("review does not belong to a supplied candidate")
            candidate = by_id[candidate_id]
            for field in ("reviewer", "reviewer_version"):
                if not isinstance(review.get(field), str) or not review[field].strip():
                    raise MultirouteError(f"selection requires review {field}")
            if _is_placeholder_reviewer(review["reviewer"]):
                raise MultirouteError("selection requires an explicit reviewer identity")
            if review.get("candidate_sha256") != canonical_hash(candidate) or review.get("route_id") != candidate["route_id"]:
                raise MultirouteError("review content binding mismatch")
            verdict = validate_review_findings(review)
            if candidate_id in verdicts and verdicts[candidate_id] != verdict:
                raise MultirouteError("conflicting reviews for candidate")
            verdicts[candidate_id] = verdict
        eligible = [candidate["candidate_id"] for candidate in candidates
                    if verdicts.get(candidate["candidate_id"]) == "correct"
                    and candidate.get("exploration_status") == "complete_candidate"
                    and candidate.get("complete_proof_eligible") is True]
        if any(candidate.get("exploration_status") == "partial" or candidate.get("complete_proof_eligible") is not True
               for candidate in candidates):
            raise MultirouteError("partial or incomplete candidates cannot be selected as complete proofs")
        return self.select(eligible[-1:], reason)

    def select(self, candidate_ids, reason):
        candidates = [self.load_candidate(cid) for cid in candidate_ids]
        selections = read_json(self.path / "selections.json", root=self.path)
        selections.setdefault("history", []).append({"candidate_ids": candidate_ids, "reason": reason})
        selections["selected_candidates"] = candidate_ids
        selections["latest_candidate"] = candidates[-1]["candidate_id"] if candidates else None
        atomic_json(self.path / "selections.json", selections)
        self.append_event("selection", selections["history"][-1])
        return selections

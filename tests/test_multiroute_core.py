import json
import os
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from rethlas_step5.multiroute import FileLock, GroupStore, MultirouteError, canonical_hash


_GROUP_DEADLINE = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat().replace("+00:00", "Z")


def group_data():
    return {
        "problem_id": "paper_TEST",
        "group_id": "group_test",
        "statement": {"sections": ["1", "2", "3", "4", "5", "6"]},
        "allowed_references": ["B Lemma 1"],
        "forbidden": ["target theorem"],
        "config": {"request_limit": 3, "concurrency": 1},
        "initial_snapshot": {"approved": []},
        "deadline_utc": _GROUP_DEADLINE,
    }


def route_data(route_id="A"):
    return {"route_id": route_id, "method": "telescoping", "first_estimate": "S<1",
            "failure_criteria": ["counterexample"], "materials": [], "first_stop": "one round"}


def test_group_creation_freezes_identity_and_initial_snapshot(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    first = store.read_group()
    assert first["statement_sha256"] == canonical_hash(group_data()["statement"])
    assert first["snapshot_hash"] == canonical_hash(group_data()["initial_snapshot"])
    assert store.initial_snapshot() == {"approved": []}
    with pytest.raises(MultirouteError):
        store.route("bad")


def test_read_group_mutation_cannot_relax_frozen_budget(tmp_path):
    from rethlas_step5.multiroute_budget import BudgetLedger

    data = group_data()
    data["config"] = {"request_limit": 1, "concurrency": 2}
    store = GroupStore.create(tmp_path, data)
    store.add_route(route_data("A"))
    view = store.read_group()
    view["config"]["request_limit"] = 10

    budget = BudgetLedger(store, concurrency=2)
    budget.reserve("A", "generate")
    with pytest.raises(MultirouteError, match="request budget exhausted"):
        budget.reserve("A", "generate")
    assert budget.summary()["limit"] == 1
    assert budget.summary()["reserved"] == 1
    assert GroupStore.open(tmp_path).read_group()["config"] == {"request_limit": 1, "concurrency": 2}


def test_read_group_returns_usable_frozen_configuration(tmp_path):
    from rethlas_step5.multiroute_budget import BudgetLedger

    data = group_data()
    data["config"] = {"request_limit": 1, "concurrency": 1}
    store = GroupStore.create(tmp_path, data)
    store.add_route(route_data("A"))
    view = store.read_group()

    assert view["config"] == {"request_limit": 1, "concurrency": 1}
    budget = BudgetLedger(store)
    assert budget.summary()["remaining"] == 1
    assert budget.reserve("A", "generate")["route_id"] == "A"


def test_group_rejects_conflicting_creation_and_identity(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    with pytest.raises(MultirouteError):
        GroupStore.create(tmp_path, group_data())
    data = group_data()
    data["group_id"] = "other"
    with pytest.raises(MultirouteError):
        store.assert_identity(data)
    with pytest.raises(MultirouteError):
        store.assert_identity({**group_data(), "problem_id": "../escape"})


@pytest.mark.parametrize(("field", "value"), [
    ("allowed_references", ["C Lemma 2"]),
    ("forbidden", ["other theorem"]),
])
def test_assert_identity_compares_reference_policy(tmp_path, field, value):
    store = GroupStore.create(tmp_path, group_data())
    store.assert_identity(group_data())
    with pytest.raises(MultirouteError, match=field):
        store.assert_identity({**group_data(), field: value})


def test_jsonl_tail_corruption_and_index_rebuild_do_not_duplicate(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data())
    events = store.path / "events.jsonl"
    with events.open("ab") as f:
        f.write(b'{"broken":')
    rebuilt = GroupStore.open(tmp_path)
    assert rebuilt.read_group()["group_id"] == "group_test"
    assert rebuilt.routes()[0]["route_id"] == "A"
    rebuilt.append_event("event", {"route_id": "A"})
    rebuilt.append_event("event", {"route_id": "A"})
    again = GroupStore.open(tmp_path)
    assert again.read_index()["events"] == 2


def test_complete_jsonl_tail_without_newline_is_preserved(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data())
    ledger = store.path / "requests.jsonl"
    row = {"request_id": "req-1", "route_id": "A", "state": "reserved"}
    ledger.write_text(json.dumps(row), encoding="utf-8")
    recovered = GroupStore.open(tmp_path)
    assert recovered._rows("requests.jsonl") == [row]
    assert ledger.read_bytes().endswith(b"\n")


def test_immutable_candidate_version_cannot_be_overwritten(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data())
    payload = {"statement": "S<1", "proof": "telescope", "assumptions": []}
    one = store.save_candidate("A", 1, payload)
    with pytest.raises(MultirouteError):
        store.save_candidate("A", 1, {**payload, "proof": "rewrite"}, candidate_id=one["candidate_id"])
    assert store.load_candidate(one["candidate_id"])["proof"] == "telescope"
    assert one["candidate_id"] == store.candidates()[0]["candidate_id"]


def test_candidate_payload_cannot_override_authoritative_identity(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data("A"))
    payload = {"statement": "S<1", "proof": "telescope", "assumptions": []}
    valid = store.save_candidate("A", 1, payload)
    reserved = {
        "candidate_id": "forged-candidate",
        "route_id": "B",
        "cycle": 999,
        "problem_id": "forged-problem",
        "group_id": "forged-group",
        "content_hash": "forged-hash",
    }
    for key, value in reserved.items():
        with pytest.raises(MultirouteError, match="authoritative identity"):
            store.save_candidate("A", 1, {**payload, key: value})
    assert store.candidates() == [valid]


def test_stale_index_is_rebuilt_from_ledgers(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    store.append_event("one", {})
    (store.path / "index.json").write_text('{"events": 999}', encoding="utf-8")
    assert GroupStore.open(tmp_path).read_index()["events"] == 1


@pytest.mark.parametrize("bad_id", ["../escape", "a/b", "", None, 7])
def test_candidates_requires_valid_candidate_id(tmp_path, bad_id):
    store = GroupStore.create(tmp_path, group_data())
    (store.path / "escape.json").write_text("{}", encoding="utf-8")
    (store.path / "candidates.jsonl").write_text(
        json.dumps({"candidate_id": bad_id}) + "\n", encoding="utf-8")
    with pytest.raises(MultirouteError, match="candidate_id"):
        store.candidates()


def test_symlink_and_metadata_corruption_are_rejected(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    group = store.path / "group.json"
    original = group.read_bytes()
    group.write_bytes(original.replace(b"paper_TEST", b"paper_OTHER"))
    with pytest.raises(MultirouteError):
        GroupStore.open(tmp_path)
    group.write_bytes(original)
    victim = tmp_path / "victim"
    victim.write_text("unchanged", encoding="utf-8")
    ledger = store.path / "events.jsonl"
    ledger.unlink()
    try:
        ledger.symlink_to(victim)
    except OSError:
        pytest.skip("symlink privilege unavailable")
    with pytest.raises(MultirouteError):
        store.append_event("attack", {})
    assert victim.read_text(encoding="utf-8") == "unchanged"


def test_initial_snapshot_file_is_bound_to_frozen_hash(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    path = store.path / "snapshots" / f'{store.read_group()["snapshot_hash"]}.json'
    path.write_text('{"approved":[{"evidence_id":"forged"}]}', encoding="utf-8")
    recovered = GroupStore.open(tmp_path)
    with pytest.raises(MultirouteError, match="snapshot"):
        recovered.initial_snapshot()


def test_preexisting_partial_group_directory_is_marked_pending(tmp_path):
    root = tmp_path / "partial"
    root.mkdir()
    (root / ".lock").write_bytes(b"0")
    with pytest.raises(MultirouteError, match="pending reconciliation"):
        GroupStore.create(root, group_data())
    record = json.loads((root / "creation_failure.json").read_text(encoding="utf-8"))
    assert record["status"] == "pending_reconciliation"
    with pytest.raises(MultirouteError, match="creation"):
        GroupStore.open(root)


def test_partial_group_creation_leaves_pending_reconciliation_record(tmp_path, monkeypatch):
    import rethlas_step5.multiroute as module
    real_atomic_json = module.atomic_json
    calls = 0

    def fail_second(path, value):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected snapshot failure")
        return real_atomic_json(path, value)

    monkeypatch.setattr(module, "atomic_json", fail_second)
    root = tmp_path / "partial"
    with pytest.raises(OSError, match="injected"):
        GroupStore.create(root, group_data())
    record = json.loads((root / "creation_failure.json").read_text(encoding="utf-8"))
    assert record["status"] == "pending_reconciliation"
    assert record["problem_id"] == "paper_TEST"
    assert record["group_id"] == "group_test"
    with pytest.raises(MultirouteError, match="creation"):
        GroupStore.open(root)


def test_concurrent_group_creation_has_exactly_one_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    root = tmp_path / "race"
    barrier = threading.Barrier(8)

    def create(_):
        barrier.wait()
        try:
            GroupStore.create(root, group_data())
            return True
        except MultirouteError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(create, range(8)))
    assert outcomes.count(True) == 1
    assert GroupStore.open(root).read_group()["group_id"] == "group_test"


def test_concurrent_creator_does_not_mark_normal_creation_as_pending(tmp_path, monkeypatch):
    import rethlas_step5.multiroute as module
    real_atomic_json = module.atomic_json
    entered = threading.Event()
    release = threading.Event()
    second_attempted = threading.Event()
    second_done = threading.Event()
    root = tmp_path / "race"

    def paused_group_write(path, value):
        if path.name == "group.json":
            entered.set()
            if not release.wait(timeout=5):
                raise RuntimeError("test release timed out")
        return real_atomic_json(path, value)

    def create(target):
        try:
            GroupStore.create(root, group_data())
            target.append("created")
        except MultirouteError as exc:
            target.append(str(exc))
        finally:
            if target is second_outcomes:
                second_done.set()

    def create_second():
        second_attempted.set()
        create(second_outcomes)

    monkeypatch.setattr(module, "atomic_json", paused_group_write)
    first_outcomes = []
    second_outcomes = []
    first = threading.Thread(target=create, args=(first_outcomes,))
    second = threading.Thread(target=create_second)
    first.start()
    try:
        assert entered.wait(timeout=5)
        second.start()
        assert second_attempted.wait(timeout=5)
        time.sleep(0.05)
        assert not second_done.wait(timeout=0.1)
        assert not (root / "creation_failure.json").exists()
    finally:
        release.set()
        first.join(timeout=5)
        if second.ident is not None:
            second.join(timeout=5)
    assert first_outcomes == ["created"]
    assert len(second_outcomes) == 1
    assert "conflicting group" in second_outcomes[0]
    assert GroupStore.open(root).read_group()["group_id"] == "group_test"


def test_candidate_written_before_index_is_recovered_without_duplicate(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data())
    candidate = store.save_candidate("A", 1, {"statement": "S<1", "proof": "telescope", "assumptions": []})
    (store.path / "candidates.jsonl").write_bytes(b"")
    (store.path / "index.json").write_text('{"candidates": 99}')
    recovered = GroupStore.open(tmp_path)
    assert [c["candidate_id"] for c in recovered.candidates()] == [candidate["candidate_id"]]
    assert recovered.read_index()["candidates"] == 1
    recovered.save_candidate("A", 1, {"statement": "S<1", "proof": "telescope", "assumptions": []})
    assert len(recovered.candidates()) == 1


def test_concurrent_duplicate_candidate_save_indexes_once_across_instances(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import rethlas_step5.multiroute as module

    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data("A"))
    first = GroupStore.open(tmp_path)
    second = GroupStore.open(tmp_path)
    payload = {"statement": "S<1", "proof": "telescope", "assumptions": []}
    first_write = threading.Event()
    second_write = threading.Event()
    second_attempted = threading.Event()
    release = threading.Event()
    writes = 0
    writes_lock = threading.Lock()
    real_atomic_json = module.atomic_json

    def controlled_candidate_write(path, value):
        nonlocal writes
        if path.parent.name == "candidates":
            with writes_lock:
                writes += 1
                write_number = writes
            (first_write if write_number == 1 else second_write).set()
            if not release.wait(timeout=5):
                raise RuntimeError("test release timed out")
        return real_atomic_json(path, value)

    def save_second():
        second_attempted.set()
        return second.save_candidate("A", 1, payload)

    monkeypatch.setattr(module, "atomic_json", controlled_candidate_write)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_result = pool.submit(first.save_candidate, "A", 1, payload)
        try:
            assert first_write.wait(timeout=5)
            second_result = pool.submit(save_second)
            assert second_attempted.wait(timeout=5)
            second_write.wait(timeout=0.5)
        finally:
            release.set()
        saved = [first_result.result(timeout=5), second_result.result(timeout=5)]

    assert saved[0] == saved[1]
    assert writes == 1
    assert store._rows("candidates.jsonl") == [{"candidate_id": saved[0]["candidate_id"]}]
    assert store.candidates() == [saved[0]]
    assert store.read_index()["candidates"] == 1


def test_concurrent_distinct_candidate_saves_do_not_lose_index_entries(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data("A"))
    stores = [GroupStore.open(tmp_path), GroupStore.open(tmp_path)]
    barrier = threading.Barrier(2)

    def save(index):
        barrier.wait(timeout=5)
        return stores[index].save_candidate(
            "A", 1, {"statement": "S<1", "proof": f"proof-{index}", "assumptions": []})

    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = list(pool.map(save, range(2)))

    expected_ids = {candidate["candidate_id"] for candidate in saved}
    assert len(expected_ids) == 2
    assert {row["candidate_id"] for row in store._rows("candidates.jsonl")} == expected_ids
    assert {candidate["candidate_id"] for candidate in store.candidates()} == expected_ids
    assert store.read_index()["candidates"] == 2


def test_open_serializes_orphan_reconciliation_across_instances(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data("A"))
    candidate = store.save_candidate("A", 1, {"statement": "S<1", "proof": "telescope", "assumptions": []})
    (store.path / "candidates.jsonl").write_bytes(b"")
    barrier = threading.Barrier(2)
    real_enter = FileLock.__enter__

    def synchronized_enter(lock):
        barrier.wait(timeout=5)
        return real_enter(lock)

    monkeypatch.setattr(FileLock, "__enter__", synchronized_enter)
    with ThreadPoolExecutor(max_workers=2) as pool:
        opened = list(pool.map(lambda _: GroupStore.open(tmp_path), range(2)))
    assert all([c["candidate_id"] for c in item.candidates()] == [candidate["candidate_id"]] for item in opened)
    assert len(store._rows("candidates.jsonl")) == 1


def test_directory_junction_cannot_replace_group_ledger(tmp_path):
    import subprocess
    store = GroupStore.create(tmp_path / "work", group_data())
    victim = tmp_path / "victim"
    victim.mkdir()
    protected = victim / "events.jsonl"
    protected.write_bytes(b"protected\n")
    ledger = store.path / "events.jsonl"
    ledger.unlink()
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(ledger), str(victim)], capture_output=True)
    if made.returncode != 0:
        pytest.skip("directory junctions unavailable")
    with pytest.raises(MultirouteError, match="link"):
        store.append_event("attack", {})
    assert protected.read_bytes() == b"protected\n"


@pytest.mark.parametrize("operation", ["append", "truncate", "atomic"])
def test_hardlinked_group_files_are_rejected_without_touching_victim(tmp_path, operation):
    store = GroupStore.create(tmp_path / "group", group_data())
    victim = tmp_path / "victim"
    if operation == "append":
        original = b"protected\n"
        target = store.path / "events.jsonl"
        victim.write_bytes(original)
        target.unlink()
        try:
            os.link(victim, target)
        except OSError:
            pytest.skip("hardlinks unavailable")
        with pytest.raises(MultirouteError, match="hardlink"):
            store.append_event("attack", {})
    elif operation == "truncate":
        original = b'{"broken":'
        target = store.path / "events.jsonl"
        victim.write_bytes(original)
        target.unlink()
        try:
            os.link(victim, target)
        except OSError:
            pytest.skip("hardlinks unavailable")
        with pytest.raises(MultirouteError, match="hardlink"):
            GroupStore.open(store.path)
    else:
        original = b"protected"
        target = store.path / "index.json"
        store.write_index()
        victim.write_bytes(original)
        target.unlink()
        try:
            os.link(victim, target)
        except OSError:
            pytest.skip("hardlinks unavailable")
        with pytest.raises(MultirouteError, match="hardlink"):
            store.write_index()
    assert victim.read_bytes() == original
    assert target.stat().st_ino == victim.stat().st_ino


def test_append_rejects_paths_outside_group(tmp_path):
    store = GroupStore.create(tmp_path / "group", group_data())
    outside = tmp_path / "escaped.jsonl"
    for name in ("../escaped.jsonl", str(outside)):
        with pytest.raises(MultirouteError, match="outside|escapes"):
            store._append(name, {"escaped": True})
    assert not outside.exists()


def test_junction_detection_works_without_path_is_junction(tmp_path, monkeypatch):
    store = GroupStore.create(tmp_path / "work", group_data())
    store.add_route(route_data("A"))
    victim = tmp_path / "victim"
    victim.mkdir()
    candidates = store.path / "candidates"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(candidates), str(victim)], capture_output=True)
    if made.returncode != 0:
        pytest.skip("directory junctions unavailable")
    monkeypatch.setattr(Path, "is_junction", lambda self: False, raising=False)
    with pytest.raises(MultirouteError, match="link"):
        store.save_candidate("A", 1, {"statement": "S<1", "proof": "telescope", "assumptions": []})
    assert list(victim.iterdir()) == []


def test_identity_rejects_empty_and_traversal_ids(tmp_path):
    for bad in ("", "../escape", "a/b", ".."):
        data = group_data()
        data["run_id"] = bad
        with pytest.raises(MultirouteError):
            from rethlas_step5.multiroute import require_id
            require_id(bad, "run_id")


@pytest.mark.parametrize(("field", "value"), [
    ("candidate_id", "forged-candidate"),
    ("route_id", "B"),
    ("cycle", 999),
    ("problem_id", "forged-problem"),
    ("group_id", "forged-group"),
])
@pytest.mark.parametrize("operation", ["load", "candidates", "select", "open", "register_run"])
def test_indexed_candidate_identity_tampering_is_rejected(tmp_path, field, value, operation):
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data("A"))
    store.add_route(route_data("B"))
    candidate = store.save_candidate("A", 1, {"statement": "S<1", "proof": "telescope", "assumptions": []})
    path = store.path / "candidates" / f'{candidate["candidate_id"]}.json'
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered[field] = value
    path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(MultirouteError):
        if operation == "load":
            store.load_candidate(candidate["candidate_id"])
        elif operation == "candidates":
            store.candidates()
        elif operation == "select":
            store.select([candidate["candidate_id"]], "tampered")
        elif operation == "open":
            GroupStore.open(tmp_path)
        else:
            store.register_run("run-1", "A", parent_candidate=candidate["candidate_id"])


def test_candidate_filename_and_index_cannot_forge_identity(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data("A"))
    candidate = store.save_candidate("A", 1, {"statement": "S<1", "proof": "telescope", "assumptions": []})
    original = store.path / "candidates" / f'{candidate["candidate_id"]}.json'
    forged_id = "forged-candidate"
    forged = json.loads(original.read_text(encoding="utf-8"))
    forged["candidate_id"] = forged_id
    original.unlink()
    (store.path / "candidates" / f"{forged_id}.json").write_text(json.dumps(forged), encoding="utf-8")
    (store.path / "candidates.jsonl").write_text(json.dumps({"candidate_id": forged_id}) + "\n", encoding="utf-8")

    with pytest.raises(MultirouteError):
        store.load_candidate(forged_id)
    with pytest.raises(MultirouteError):
        GroupStore.open(tmp_path)


@pytest.mark.parametrize("operation", ["load", "register_run"])
def test_candidate_copied_to_another_group_is_rejected(tmp_path, operation):
    first = GroupStore.create(tmp_path / "a", group_data())
    first.add_route(route_data("A"))
    candidate = first.save_candidate("A", 1, {"statement": "S<1", "proof": "telescope", "assumptions": []})
    second_data = group_data()
    second_data["group_id"] = "group_b"
    second = GroupStore.create(tmp_path / "b", second_data)
    second.add_route(route_data("A"))
    source = first.path / "candidates" / f'{candidate["candidate_id"]}.json'
    target = second.path / "candidates" / source.name
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(source.read_bytes())
    with (second.path / "candidates.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"candidate_id": candidate["candidate_id"]}) + "\n")

    with pytest.raises(MultirouteError):
        if operation == "load":
            second.load_candidate(candidate["candidate_id"])
        else:
            second.register_run("run-1", "A", parent_candidate=candidate["candidate_id"])
    assert second.runs() == []


def test_valid_candidate_identity_is_accepted_by_all_entry_points(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data("A"))
    candidate = store.save_candidate("A", 1, {"statement": "S<1", "proof": "telescope", "assumptions": []})
    assert store.load_candidate(candidate["candidate_id"]) == candidate
    assert store.candidates() == [candidate]
    assert store.select([candidate["candidate_id"]], "valid")["latest_candidate"] == candidate["candidate_id"]
    assert GroupStore.open(tmp_path).load_candidate(candidate["candidate_id"]) == candidate
    run = store.register_run("run-1", "A", parent_candidate=candidate["candidate_id"])
    assert run["parent_candidate"] == candidate["candidate_id"]


def test_read_json_rejects_hardlink_swap_after_validation(tmp_path, monkeypatch):
    import rethlas_step5.multiroute as module

    path = tmp_path / "group.json"
    path.write_text('{"safe":true}', encoding="utf-8")
    secret = tmp_path / "secret.json"
    secret.write_text('{"secret":"escaped"}', encoding="utf-8")
    real_validate = module._validate_path
    swapped = False

    def validate_then_swap(target, **kwargs):
        nonlocal swapped
        validated = real_validate(target, **kwargs)
        if Path(validated) == path and not swapped:
            swapped = True
            path.unlink()
            os.link(secret, path)
        return validated

    monkeypatch.setattr(module, "_validate_path", validate_then_swap)
    with pytest.raises(MultirouteError, match="hardlink"):
        module.read_json(path)
    assert secret.read_text(encoding="utf-8") == '{"secret":"escaped"}'


def test_rows_reject_hardlinked_group_ledger(tmp_path):
    store = GroupStore.create(tmp_path / "group", group_data())
    secret = tmp_path / "secret.jsonl"
    original = b'{"secret":"escaped"}\n'
    secret.write_bytes(original)
    ledger = store.path / "events.jsonl"
    ledger.unlink()
    try:
        os.link(secret, ledger)
    except OSError:
        pytest.skip("hardlinks unavailable")
    with pytest.raises(MultirouteError, match="hardlink"):
        store._rows("events.jsonl")
    assert secret.read_bytes() == original


def test_tail_repair_rejects_hardlink_swap_after_validation(tmp_path, monkeypatch):
    import rethlas_step5.multiroute as module

    store = GroupStore.create(tmp_path / "group", group_data())
    secret = tmp_path / "secret.jsonl"
    original = b'{"secret":"escaped"}\n'
    secret.write_bytes(original)
    ledger = store.path / "events.jsonl"
    real_validate = module._validate_path
    swapped = False

    def validate_then_swap(target, **kwargs):
        nonlocal swapped
        validated = real_validate(target, **kwargs)
        if Path(validated) == ledger and not swapped:
            swapped = True
            ledger.unlink()
            os.link(secret, ledger)
        return validated

    monkeypatch.setattr(module, "_validate_path", validate_then_swap)
    with pytest.raises(MultirouteError, match="hardlink"):
        GroupStore.open(store.path)
    assert secret.read_bytes() == original


@pytest.mark.parametrize("operation", ["read_json", "rows"])
def test_group_reads_reject_symlink_escape(tmp_path, operation):
    import rethlas_step5.multiroute as module

    store = GroupStore.create(tmp_path / "group", group_data())
    secret = tmp_path / "secret.json"
    original = '{"secret":"escaped"}'
    secret.write_text(original, encoding="utf-8")
    if operation == "read_json":
        target = store.path / "group.json"
    else:
        target = store.path / "events.jsonl"
    target.unlink()
    try:
        target.symlink_to(secret)
    except OSError:
        pytest.skip("symlink privilege unavailable")
    with pytest.raises(MultirouteError, match="link"):
        if operation == "read_json":
            module.read_json(target)
        else:
            store._rows("events.jsonl")
    assert secret.read_text(encoding="utf-8") == original


def test_rows_reject_paths_outside_group(tmp_path):
    store = GroupStore.create(tmp_path / "group", group_data())
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"escaped":true}\n', encoding="utf-8")
    with pytest.raises(MultirouteError, match="outside|escapes"):
        store._rows("../outside.jsonl")
    assert outside.read_text(encoding="utf-8") == '{"escaped":true}\n'


def test_register_run_duplicate_check_and_append_are_atomic_across_instances(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data("A"))
    first = GroupStore.open(tmp_path)
    second = GroupStore.open(tmp_path)
    barrier = threading.Barrier(2)
    real_append = GroupStore._append

    def synchronized_append(self, name, row):
        barrier.wait(timeout=5)
        return real_append(self, name, row)

    monkeypatch.setattr(GroupStore, "_append", synchronized_append)

    def register(target):
        try:
            target.register_run("shared-run", "A")
            return "created"
        except MultirouteError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(register, (first, second)))
    assert sorted(outcomes) == ["created", "duplicate"]
    assert len(store.runs()) == 1
    assert store.runs()[0]["run_id"] == "shared-run"


def test_register_run_resume_remains_valid_after_concurrent_duplicate(tmp_path):
    store = GroupStore.create(tmp_path, group_data())
    store.add_route(route_data("A"))
    store.register_run("run-1", "A")
    resumed = GroupStore.open(tmp_path).register_run("run-1", "A", resume=True)
    assert resumed["run_id"] == "run-1"
    assert len(store.runs()) == 1


def test_file_lock_falls_back_to_flock_when_msvcrt_is_unavailable(tmp_path, monkeypatch):
    import builtins
    import types

    real_import = builtins.__import__
    backend_lock = threading.Lock()
    calls = []

    def flock(fd, operation):
        calls.append(operation)
        if operation == 2 | 4:  # LOCK_EX | LOCK_NB
            if not backend_lock.acquire(blocking=False):
                raise BlockingIOError("locked")
        elif operation == 8:  # LOCK_UN
            backend_lock.release()
        else:
            raise AssertionError(f"unexpected flock operation: {operation}")

    fake_fcntl = types.SimpleNamespace(LOCK_EX=2, LOCK_NB=4, LOCK_UN=8, flock=flock)

    def import_without_msvcrt(name, *args, **kwargs):
        if name == "msvcrt":
            raise ImportError("simulated POSIX host")
        if name == "fcntl":
            return fake_fcntl
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_msvcrt)
    with FileLock(tmp_path / "fallback.lock"):
        pass
    assert calls == [2 | 4, 8]


def test_file_lock_flock_fallback_excludes_other_instances(tmp_path, monkeypatch):
    import builtins
    import types

    real_import = builtins.__import__
    backend_lock = threading.Lock()

    def flock(fd, operation):
        if operation == 2 | 4:
            if not backend_lock.acquire(blocking=False):
                raise BlockingIOError("locked")
        elif operation == 8:
            backend_lock.release()
        else:
            raise AssertionError(f"unexpected flock operation: {operation}")

    fake_fcntl = types.SimpleNamespace(LOCK_EX=2, LOCK_NB=4, LOCK_UN=8, flock=flock)

    def import_without_msvcrt(name, *args, **kwargs):
        if name == "msvcrt":
            raise ImportError("simulated POSIX host")
        if name == "fcntl":
            return fake_fcntl
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_msvcrt)
    path = tmp_path / "fallback.lock"
    acquired = threading.Event()

    def second_holder():
        with FileLock(path):
            acquired.set()

    with FileLock(path):
        thread = threading.Thread(target=second_holder)
        thread.start()
        assert not acquired.wait(timeout=0.1)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert acquired.is_set()

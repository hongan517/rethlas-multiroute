import hashlib
import json

import pytest

from rethlas_step5.multiroute import GroupStore
from rethlas_step5.multiroute_cli import main
from test_multiroute_core import group_data, route_data


def test_plan_and_inspect_are_offline_and_explicit(tmp_path, capsys):
    source = tmp_path / "plan.json"
    data = group_data()
    data["routes"] = [route_data("A")]
    source.write_text(json.dumps(data), encoding="utf-8")
    assert main(["multiroute", "plan", "--input", str(source), "--work", str(tmp_path / "work")]) == 0
    root = tmp_path / "work" / "multiroute" / "paper_TEST" / "group_test"
    assert GroupStore.open(root).routes()[0]["route_id"] == "A"
    capsys.readouterr()
    assert main(["multiroute", "inspect", "--root", str(root)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["group"]["group_id"] == "group_test"
    assert output["real_requests"] == 0


@pytest.mark.parametrize("flag", ["false", "0", "true"])
def test_explore_is_always_blocked_and_does_not_create_group(tmp_path, flag, monkeypatch, capsys):
    monkeypatch.setenv("RETHLAS_ALLOW_REAL_WORKER_TESTS", flag)
    source = tmp_path / "plan.json"
    source.write_text(json.dumps(group_data()), encoding="utf-8")
    assert main(["multiroute", "explore", "--input", str(source), "--work", str(tmp_path / "work"),
                 "--allow-real", flag]) == 2
    assert not (tmp_path / "work").exists()
    assert "disabled" in capsys.readouterr().err


def test_replay_is_metadata_only_and_requires_identity(tmp_path, capsys):
    from test_multiroute_history import finalized
    history = tmp_path / "history"
    finalized(history, "P", "auto_a")
    output = tmp_path / "report.json"
    assert main(["multiroute", "replay", "--history-root", str(history), "--output", str(output),
                 "--problem-id", "P", "--run-id", "auto_a"]) == 0
    capsys.readouterr()
    report = json.loads(output.read_text())
    assert report["calls"]["total"] == 1
    assert "synthetic proof" not in output.read_text()
    assert main(["multiroute", "replay", "--history-root", str(history), "--output", str(output)]) == 2


def test_replay_rejects_output_inside_history_without_changing_it(tmp_path, capsys):
    from test_multiroute_history import finalized

    finalized(tmp_path, "P", "auto_a")
    victim = tmp_path / "runs" / "P" / "auto_a" / "finalized.json"
    before = {str(path.relative_to(tmp_path)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in tmp_path.rglob("*") if path.is_file()}
    assert main(["multiroute", "replay", "--history-root", str(tmp_path), "--output", str(victim),
                 "--problem-id", "P", "--run-id", "auto_a"]) == 2
    after = {str(path.relative_to(tmp_path)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in tmp_path.rglob("*") if path.is_file()}
    assert after == before
    assert "history" in capsys.readouterr().err


def test_old_batch_and_strict_are_not_rerouted(tmp_path):
    assert main(["batch", "--mode", "replay"]) == 2
    assert main(["strict"]) == 2
    assert main(["auto"]) == 2

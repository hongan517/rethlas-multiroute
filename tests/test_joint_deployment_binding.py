from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from scripts.run_joint_rerun import resolve_step5_core, validate_step5_binding


ROOT = Path(__file__).resolve().parents[1]


def _deployment(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "deployment" / "rethlas-r08"
    (root / "external").mkdir(parents=True)
    (root / "scripts").mkdir()
    adapter = root / "external" / "step5_request.ps1"
    core = root / "scripts" / "step5_request_core.ps1"
    shutil.copy2(ROOT / "external" / "step5_request.ps1", adapter)
    shutil.copy2(ROOT / "scripts" / "step5_request_core.ps1", core)
    return adapter, core


def _config(adapter: Path, core: Path) -> dict:
    return {
        "step5_script": str(adapter),
        "step5_core_script": str(core),
        "artifact_sha256": {
            "step5_script": hashlib.sha256(adapter.read_bytes()).hexdigest(),
            "step5_core_script": hashlib.sha256(core.read_bytes()).hexdigest(),
        },
    }


def test_production_adapter_resolves_versioned_shared_core(tmp_path):
    adapter, core = _deployment(tmp_path)
    assert resolve_step5_core(adapter) == core.resolve()
    reasons, evidence = validate_step5_binding(_config(adapter, core))
    assert reasons == []
    assert evidence["step5_core_script_sha256"] == hashlib.sha256(core.read_bytes()).hexdigest()


def test_missing_shared_core_blocks_binding(tmp_path):
    adapter, core = _deployment(tmp_path)
    cfg = _config(adapter, core)
    core.unlink()
    reasons, _ = validate_step5_binding(cfg)
    assert "step5_core_script unavailable" in reasons


def test_changed_shared_core_blocks_binding(tmp_path):
    adapter, core = _deployment(tmp_path)
    cfg = _config(adapter, core)
    core.write_text(core.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    reasons, _ = validate_step5_binding(cfg)
    assert "step5_core_script binding mismatch" in reasons


def test_adapter_pointing_to_other_core_blocks_binding(tmp_path):
    adapter, core = _deployment(tmp_path)
    cfg = _config(adapter, core)
    other = tmp_path / "other-core.ps1"
    shutil.copy2(core, other)
    cfg["step5_core_script"] = str(other)
    cfg["artifact_sha256"]["step5_core_script"] = hashlib.sha256(other.read_bytes()).hexdigest()
    reasons, _ = validate_step5_binding(cfg)
    assert "step5_core_script binding mismatch" in reasons


def test_adapter_directive_change_blocks_binding(tmp_path):
    adapter, core = _deployment(tmp_path)
    cfg = _config(adapter, core)
    adapter.write_text(
        adapter.read_text(encoding="utf-8").replace(
            "scripts/step5_request_core.ps1", "scripts/other_core.ps1"
        ),
        encoding="utf-8",
    )
    cfg["artifact_sha256"]["step5_script"] = hashlib.sha256(adapter.read_bytes()).hexdigest()
    reasons, _ = validate_step5_binding(cfg)
    assert any("step5_deployment_binding_invalid" in reason for reason in reasons)


@pytest.mark.parametrize("relative", ["external/step5_request.ps1", "scripts/step5_request_core.ps1"])
def test_repo_production_files_are_bindable(tmp_path, relative):
    adapter, core = _deployment(tmp_path)
    if relative.startswith("external"):
        assert adapter.read_bytes() == (ROOT / relative).read_bytes()
    else:
        assert core.read_bytes() == (ROOT / relative).read_bytes()

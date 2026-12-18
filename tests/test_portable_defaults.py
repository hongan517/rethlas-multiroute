import re
from pathlib import Path

import pytest

from rethlas_step5.codex_client import CodexClient
from rethlas_step5.protocol import WorkerClient
from rethlas_step5.verification_service import VerificationService

ROOT = Path(__file__).resolve().parents[1]


def test_external_runtime_paths_must_be_configured(monkeypatch, tmp_path):
    monkeypatch.delenv("RETHLAS_CODEX_BIN", raising=False)
    monkeypatch.delenv("RETHLAS_GENERATION_ROOT", raising=False)
    monkeypatch.delenv("RETHLAS_VERIFICATION_ROOT", raising=False)
    with pytest.raises(ValueError, match="RETHLAS_CODEX_BIN"):
        CodexClient()
    with pytest.raises(ValueError, match="RETHLAS_GENERATION_ROOT"):
        WorkerClient()
    with pytest.raises(ValueError, match="RETHLAS_VERIFICATION_ROOT"):
        VerificationService(tmp_path).build_command()


def test_external_runtime_paths_accept_explicit_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("RETHLAS_CODEX_BIN", "/opt/bin/codex-wrapper")
    monkeypatch.setenv("RETHLAS_GENERATION_ROOT", "/opt/rethlas/agents/generation")
    monkeypatch.setenv("RETHLAS_VERIFICATION_ROOT", "/opt/rethlas/agents/verification")
    assert CodexClient().codex_bin == "/opt/bin/codex-wrapper"
    assert "/opt/rethlas/agents/verification" in VerificationService(tmp_path).build_command()[6]


def test_production_package_has_no_machine_specific_paths():
    forbidden = re.compile(r"(?:[A-Za-z]:\\Users\\|/home/|/mnt/c/)")
    hits = []
    for path in (ROOT / "rethlas_step5").glob("*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if forbidden.search(line):
                hits.append(f"{path.name}:{number}")
    assert hits == []

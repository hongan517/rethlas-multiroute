from __future__ import annotations

import io
import json
import zipfile
import xml.etree.ElementTree as ET

import pytest

from scripts.package_resilience import _archive, _parse_artifacts, _scan


def test_git_archive_helper_returns_zip_bytes() -> None:
    assert zipfile.is_zipfile(io.BytesIO(_archive("HEAD")))


def test_sensitive_scan_rejects_secret_like_content_and_forbidden_names() -> None:
    findings = _scan({
        "repo/config.json": b'{"api_key": "' + b"sk-" + b'abcdefghijklmnopqrstuvwxyz' + b'"}',
        "repo/.env": b"PUBLIC=1",
    })

    assert any("secret-like content" in item for item in findings)
    assert any("forbidden name" in item for item in findings)


def test_sensitive_scan_allows_explicit_dummy_test_tokens() -> None:
    assert _scan({"repo/test_fake.py": b'headers = {"Authorization": "Bearer dummy-test-key"}'}) == []


def test_artifact_parser_accepts_json_and_xml() -> None:
    _parse_artifacts({
        "report.json": json.dumps({"result": "offline_pass"}).encode(),
        "junit.xml": b"<testsuite tests='1' failures='0'/>",
    })


@pytest.mark.parametrize("name,data", [
    ("report.json", b"not-json"),
    ("junit.xml", b"<testsuite>"),
])
def test_artifact_parser_rejects_unparseable_delivery_evidence(name, data) -> None:
    with pytest.raises((json.JSONDecodeError, ET.ParseError)):
        _parse_artifacts({name: data})

#!/usr/bin/env python3
"""Build and verify the local-only Rethlas resilience delivery archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "370c89ba66f2aeeb851c8a7a53fd1acc97716830"
SECRET_PATTERNS = (
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)Bearer\s+(?!sensitive1234567890\b|dummy-test-key\b)[A-Za-z0-9._~+/=-]{12,}"),
)
FORBIDDEN_NAMES = {".env", "id_rsa", "id_ed25519", "credentials", "sessions", "raw_requests"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def _archive(ref: str) -> bytes:
    return subprocess.check_output(["git", "archive", "--format=zip", ref], cwd=ROOT)


def _scan(files: dict[str, bytes]) -> list[str]:
    findings = []
    for name, data in files.items():
        if any(part.lower() in FORBIDDEN_NAMES for part in Path(name).parts):
            findings.append(f"forbidden name: {name}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                findings.append(f"secret-like content: {name}")
                break
    return findings


def _parse_artifacts(files: dict[str, bytes]) -> None:
    for name, data in files.items():
        if name.endswith(".json"):
            json.loads(data.decode("utf-8"))
        elif name.endswith(".xml"):
            ET.fromstring(data.decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True, help="directory containing sanitized logs/reports")
    parser.add_argument("--report", type=Path, required=True, help="final markdown report")
    parser.add_argument("--wrapper", type=Path, default=ROOT / "external" / "step5_request.ps1")
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    head = _git("rev-parse", "HEAD")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise SystemExit("commit or remove all worktree changes before packaging")
    patch = subprocess.check_output(["git", "diff", "--binary", BASE, "HEAD"], cwd=ROOT)
    with tempfile.TemporaryDirectory(prefix="rethlas-package-", dir=os.environ.get("TMPDIR")) as temp:
        temp = Path(temp)
        baseline = temp / "baseline"
        baseline.mkdir()
        archive = _archive(BASE)
        import io
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            zf.extractall(baseline)
        (temp / "changes.patch").write_bytes(patch)
        subprocess.run(["git", "apply", "--check", str(temp / "changes.patch")], cwd=baseline, check=True)
        snapshot = temp / "snapshot"
        snapshot.mkdir()
        archive = _archive("HEAD")
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            zf.extractall(snapshot)
        files: dict[str, bytes] = {}
        for path in snapshot.rglob("*"):
            if path.is_file():
                files[f"repo/{path.relative_to(snapshot).as_posix()}"] = path.read_bytes()
        files["changes.patch"] = patch
        files["external/step5_request.ps1"] = args.wrapper.read_bytes()
        files["DELIVERY_REPORT.md"] = args.report.read_bytes()
        for path in args.evidence.rglob("*"):
            if path.is_file():
                files[f"evidence/{path.relative_to(args.evidence).as_posix()}"] = path.read_bytes()
        findings = _scan(files)
        if findings:
            raise SystemExit("sensitive scan failed: " + "; ".join(findings))
        _parse_artifacts(files)
        sums = "".join(f"{_sha(data)}  {name}\n" for name, data in sorted(files.items()))
        files["SHA256SUMS"] = sums.encode("utf-8")
        short = head[:10]
        target = args.output / f"rethlas-hermes-resilience-{short}.zip"
        with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, data in sorted(files.items()):
                zf.writestr(name, data)
        with zipfile.ZipFile(target) as check:
            if check.testzip() is not None:
                raise SystemExit("ZIP CRC verification failed")
            for name, data in files.items():
                if check.read(name) != data:
                    raise SystemExit(f"ZIP content mismatch: {name}")
        result = {
            "archive": str(target), "sha256": _sha(target.read_bytes()), "head": head,
            "base": BASE, "files": len(files), "crc_verified": True,
            "sha256sums_verified": True, "json_xml_parsed": True,
            "patch_applies_to_base": True, "sensitive_scan": "pass",
        }
        target.with_suffix(".verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

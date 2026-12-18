"""Offline confinement/append checks for either platform's safe_fs module."""
from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from pathlib import Path


def load_safe_fs(path: Path):
    spec = importlib.util.spec_from_file_location("rethlas_safe_fs_under_test", path)
    if spec is None or spec.loader is None:
        raise ValueError("safe_fs module cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_checks(safe_fs_path: Path) -> dict:
    module = load_safe_fs(safe_fs_path)
    checks = {}
    with tempfile.TemporaryDirectory(prefix="rethlas-safe-fs-") as temporary:
        base = Path(temporary)
        root = base / "root"
        root.mkdir()
        module.ensure_directory(root / "a" / "b", root=root)
        checks["directory_creation"] = (root / "a" / "b").is_dir()
        try:
            module.confine_path(root / ".." / "escape", root)
        except module.PathConfinementError:
            checks["traversal_rejected"] = True
        else:
            checks["traversal_rejected"] = False
        outside = base / "outside"
        outside.mkdir()
        try:
            (root / "link").symlink_to(outside, target_is_directory=True)
            module.confine_path(root / "link" / "x", root)
        except module.PathConfinementError:
            checks["symlink_rejected"] = True
        except OSError:
            checks["symlink_rejected"] = None
        else:
            checks["symlink_rejected"] = False
        ledger = root / "a" / "ledger.jsonl"
        module.append_bytes(ledger, b"one\n", root=root)
        module.append_bytes(ledger, b"two\n", root=root)
        checks["safe_append_exact"] = ledger.read_bytes() == b"one\ntwo\n"
        state = root / "a" / "state.json"
        module.atomic_write_json(state, {"ok": True}, root=root)
        checks["atomic_json_roundtrip"] = module.read_json_no_follow(state, root=root) == {"ok": True}
        try:
            module.ensure_directory(root / "a", root=root, exist_ok=False)
        except FileExistsError:
            checks["exclusive_directory_rejected"] = True
        else:
            checks["exclusive_directory_rejected"] = False
    return {
        "scope": "safe_fs offline isolation only; no worker, network, verification or publication",
        "checks": checks,
        "passed": all(value is not False for value in checks.values()),
        "real_worker_starts": 0,
        "network_requests": 0,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--safe-fs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = run_checks(args.safe_fs.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

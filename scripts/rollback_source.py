from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Dict, List


MANAGED_DIRS = ("rethlas_step5", "tests")
MANAGED_FILES = ("README.md",)


def _files(root: Path, relative: str) -> List[str]:
    path = root / relative
    if not path.exists():
        return []
    if path.is_file():
        return [relative]
    return [p.relative_to(root).as_posix() for p in path.rglob("*") if p.is_file()]


def plan_rollback(backup: Path, target: Path) -> Dict[str, Any]:
    backup = Path(backup).resolve()
    target = Path(target).resolve()
    if not backup.is_dir():
        raise ValueError(f"backup directory does not exist: {backup}")
    if not target.is_dir():
        raise ValueError(f"target directory does not exist: {target}")
    if backup == target:
        raise ValueError("backup and target must differ")
    managed = list(MANAGED_DIRS) + list(MANAGED_FILES)
    backup_files = {relative for name in managed for relative in _files(backup, name)}
    target_files = {relative for name in managed for relative in _files(target, name)}
    return {
        "backup": backup,
        "target": target,
        "copy": sorted(backup_files),
        "delete": sorted(target_files - backup_files),
    }


def apply_rollback(plan: Dict[str, Any]) -> None:
    backup = Path(plan["backup"])
    target = Path(plan["target"])
    for relative in plan["delete"]:
        path = target / relative
        if path.is_file():
            path.unlink()
    for relative in plan["copy"]:
        source = backup / relative
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    for directory in MANAGED_DIRS:
        root = target / directory
        if root.is_dir():
            for path in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
                try:
                    path.rmdir()
                except OSError:
                    pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Mirror backed-up Rethlas source/tests/README into an explicit target. Default is dry-run.")
    parser.add_argument("--backup", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--apply", action="store_true", help="actually copy and delete managed source files")
    args = parser.parse_args()
    plan = plan_rollback(args.backup, args.target)
    print(f"backup: {plan['backup']}")
    print(f"target: {plan['target']}")
    print(f"copy: {len(plan['copy'])} file(s)")
    print(f"delete: {len(plan['delete'])} file(s)")
    if not args.apply:
        print("dry-run only; pass --apply to modify the target")
        return 0
    apply_rollback(plan)
    print("rollback applied; offline_runs and historical data were not touched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

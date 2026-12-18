from __future__ import annotations

import re
from pathlib import Path

from .safe_fs import PathConfinementError
from .safe_fs import confine_path as _confine_path


_PATH_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"}
_RESERVED_NAMES.update(f"COM{index}" for index in range(1, 10))
_RESERVED_NAMES.update(f"LPT{index}" for index in range(1, 10))


def validate_path_component(value: str, field: str) -> str:
    """Return a single safe path component or reject it before filesystem use."""
    if not isinstance(value, str) or not _PATH_COMPONENT.fullmatch(value):
        raise ValueError(f"{field} must be a strict path component")
    if ".." in value or value.endswith((".", " ")) or value.split(".", 1)[0].upper() in _RESERVED_NAMES:
        raise ValueError(f"{field} must be a strict path component")
    return value


def confine_path(path: Path, root: Path, *, field: str) -> Path:
    """Resolve *path* and require it to remain within *root* without links."""
    return _confine_path(path, root, field=field)


def confine_output_dir(
    project_root: Path,
    output_dir: Path,
    *,
    output_root: Path | None = None,
) -> Path:
    """Confine offline output to project_root/offline_runs unless a test root is supplied."""
    root = Path(project_root).resolve()
    output = Path(output_dir)
    if not output.is_absolute():
        output = root / output
    allowed_root = Path(output_root).resolve() if output_root is not None else root / "offline_runs"
    return confine_path(output, allowed_root, field="offline output")

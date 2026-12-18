from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any


class PathConfinementError(ValueError):
    """Raised when a path would leave its trusted tree or traverse a link."""


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def is_link(path: Path) -> bool:
    """Return True for symlinks, junctions, and Windows reparse points."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _absolute(path: Path | str) -> Path:
    return Path(os.path.abspath(Path(path)))


def confine_path(
    path: Path | str,
    root: Path | str,
    *,
    field: str = "path",
    trusted_root: bool = False,
) -> Path:
    """Confine *path* to *root* without traversing symlinks/junctions.

    The root is the trust anchor.  Every existing component below it is checked
    with lstat, so a junction below an otherwise valid root cannot redirect a
    write outside the intended run subtree.
    """
    root_abs = _absolute(root)
    path_abs = _absolute(path)
    if not trusted_root:
        root_info = _lstat(root_abs)
        if root_info is not None and is_link(root_abs):
            raise PathConfinementError(f"{field}: trusted root is a link: {root_abs}")
        if root_info is not None and not stat.S_ISDIR(root_info.st_mode):
            raise PathConfinementError(f"{field}: trusted root is not a directory: {root_abs}")
    try:
        relative = path_abs.relative_to(root_abs)
    except ValueError as exc:
        raise PathConfinementError(f"{field}: escapes trusted root {root_abs}: {path_abs}") from exc

    current = root_abs
    parts = relative.parts
    for index, part in enumerate(parts):
        current = current / part
        info = _lstat(current)
        if info is None:
            continue
        if is_link(current):
            raise PathConfinementError(f"{field}: link component is not allowed: {current}")
        if index < len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise PathConfinementError(f"{field}: parent is not a directory: {current}")

    resolved_root = root_abs.resolve(strict=False)
    resolved_path = path_abs.resolve(strict=False)
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise PathConfinementError(f"{field}: resolved path escapes trusted root: {path_abs}") from exc
    return resolved_path


def ensure_directory(
    path: Path | str,
    root: Path | str | None = None,
    *,
    exist_ok: bool = True,
    field: str = "directory",
) -> Path:
    """Create a directory chain while rejecting link components."""
    path_abs = _absolute(path)
    root_abs = _absolute(root) if root is not None else Path(path_abs.anchor)
    if not exist_ok and os.path.lexists(path_abs):
        raise FileExistsError(f"{field} already exists: {path_abs}")
    confine_path(path_abs, root_abs, field=field)
    try:
        relative = path_abs.relative_to(root_abs)
    except ValueError as exc:
        raise PathConfinementError(f"{field}: escapes trusted root: {path_abs}") from exc

    current = root_abs
    root_info = _lstat(current)
    if root_info is None:
        current.mkdir(parents=True, exist_ok=True)
        root_info = _lstat(current)
    if root_info is None or is_link(current) or not stat.S_ISDIR(root_info.st_mode):
        raise PathConfinementError(f"{field}: invalid trusted root: {current}")

    parts = relative.parts
    for index, part in enumerate(parts):
        current = current / part
        info = _lstat(current)
        if index == len(parts) - 1 and not exist_ok and info is not None:
            raise FileExistsError(f"{field} already exists: {current}")
        if info is None:
            try:
                current.mkdir()
            except FileExistsError:
                info = _lstat(current)
                if info is None:
                    raise
                if index == len(parts) - 1 and not exist_ok:
                    raise FileExistsError(f"{field} already exists: {current}")
            else:
                info = _lstat(current)
        if info is None or is_link(current) or not stat.S_ISDIR(info.st_mode):
            raise PathConfinementError(f"{field}: unsafe directory component: {current}")
    return confine_path(path_abs, root_abs, field=field)


def _validate_open_file(fd: int, path: Path, *, require_single_link: bool) -> None:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise PathConfinementError(f"not a regular file: {path}")
    if is_link(path):
        raise PathConfinementError(f"link file is not allowed: {path}")
    attributes = getattr(info, "st_file_attributes", 0)
    if attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise PathConfinementError(f"reparse-point file is not allowed: {path}")
    if require_single_link and getattr(info, "st_nlink", 1) != 1:
        raise PathConfinementError(f"hardlinked file is not allowed: {path}")
    try:
        path_info = os.stat(path, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise PathConfinementError(f"file disappeared while opening: {path}") from exc
    if (path_info.st_dev, path_info.st_ino) != (info.st_dev, info.st_ino):
        raise PathConfinementError(f"file changed while opening: {path}")


def open_no_follow(path: Path | str, *, flags: int, mode: int = 0o600) -> int:
    path = Path(path)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    binary = getattr(os, "O_BINARY", 0)
    return os.open(path, flags | binary | nofollow, mode)


def append_bytes(path: Path | str, data: bytes, *, root: Path | str | None = None) -> None:
    """Append without following symlinks or writing through hardlinks."""
    path = _absolute(path)
    root_abs = _absolute(root) if root is not None else Path(path.anchor)
    ensure_directory(path.parent, root_abs, exist_ok=True, field="append parent")
    confine_path(path, root_abs, field="append path")
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
    try:
        fd = open_no_follow(path, flags=flags | os.O_EXCL, mode=0o600)
    except FileExistsError:
        fd = open_no_follow(path, flags=flags)
    try:
        _validate_open_file(fd, path, require_single_link=True)
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError(f"short append to {path}")
            view = view[written:]
    finally:
        os.close(fd)


def open_append_text(
    path: Path | str,
    *,
    root: Path | str | None = None,
    encoding: str = "utf-8",
):
    path = _absolute(path)
    root_abs = _absolute(root) if root is not None else Path(path.anchor)
    ensure_directory(path.parent, root_abs, exist_ok=True, field="append parent")
    confine_path(path, root_abs, field="append path")
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
    try:
        fd = open_no_follow(path, flags=flags | os.O_EXCL, mode=0o600)
    except FileExistsError:
        fd = open_no_follow(path, flags=flags)
    try:
        _validate_open_file(fd, path, require_single_link=True)
        return os.fdopen(fd, "a", encoding=encoding, newline="")
    except Exception:
        os.close(fd)
        raise


def ensure_regular_file(path: Path | str, *, root: Path | str | None = None) -> Path:
    """Create an empty file if absent, never truncate or follow a link."""
    path = _absolute(path)
    root_abs = _absolute(root) if root is not None else Path(path.anchor)
    ensure_directory(path.parent, root_abs, exist_ok=True, field="file parent")
    confine_path(path, root_abs, field="file path")
    flags = os.O_WRONLY | os.O_CREAT
    try:
        fd = open_no_follow(path, flags=flags | os.O_EXCL, mode=0o600)
    except FileExistsError:
        fd = open_no_follow(path, flags=flags)
    try:
        _validate_open_file(fd, path, require_single_link=True)
    finally:
        os.close(fd)
    return path


def atomic_write_bytes(path: Path | str, data: bytes, *, root: Path | str | None = None) -> Path:
    """Atomically replace a file using an exclusively created random temp file."""
    path = _absolute(path)
    root_abs = _absolute(root) if root is not None else Path(path.anchor)
    ensure_directory(path.parent, root_abs, exist_ok=True, field="write parent")
    confine_path(path, root_abs, field="write path")
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        confine_path(path, root_abs, field="write path")
        temporary.replace(path)
    except Exception:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    return path


def atomic_write_text(
    path: Path | str,
    text: str,
    *,
    root: Path | str | None = None,
    encoding: str = "utf-8",
) -> Path:
    return atomic_write_bytes(path, text.encode(encoding), root=root)


def atomic_write_json(
    path: Path | str,
    payload: Any,
    *,
    root: Path | str | None = None,
    sort_keys: bool = True,
) -> Path:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=sort_keys) + "\n"
    return atomic_write_text(path, text, root=root)


def read_bytes_no_follow(path: Path | str, *, root: Path | str | None = None) -> bytes:
    path = _absolute(path)
    root_abs = _absolute(root) if root is not None else Path(path.anchor)
    confine_path(path, root_abs, field="read path")
    fd = open_no_follow(path, flags=os.O_RDONLY)
    try:
        _validate_open_file(fd, path, require_single_link=True)
        chunks = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_json_no_follow(path: Path | str, *, root: Path | str | None = None) -> Any:
    return json.loads(read_bytes_no_follow(path, root=root).decode("utf-8"))


def file_sha256(path: Path | str, *, root: Path | str | None = None) -> str:
    digest = hashlib.sha256()
    path = _absolute(path)
    root_abs = _absolute(root) if root is not None else Path(path.anchor)
    confine_path(path, root_abs, field="hash path")
    fd = open_no_follow(path, flags=os.O_RDONLY)
    try:
        _validate_open_file(fd, path, require_single_link=True)
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    finally:
        os.close(fd)
    return digest.hexdigest()

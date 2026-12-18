from __future__ import annotations

import ctypes
import os
import time
from ctypes import wintypes
from typing import Callable


class MemoryPressureError(RuntimeError):
    pass


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def windows_available_memory_bytes() -> int:
    if os.name != "nt":
        raise RuntimeError("Windows memory preflight is only available on Windows")
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(status.ullAvailPhys)


def wait_for_available_memory(
    *,
    min_bytes: int = 1024**3,
    timeout_seconds: float = 120.0,
    poll_seconds: float = 5.0,
    probe: Callable[[], int] | None = None,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> int:
    if isinstance(min_bytes, bool) or not isinstance(min_bytes, int) or min_bytes <= 0:
        raise ValueError("min_bytes must be a positive integer")
    if timeout_seconds <= 0 or poll_seconds <= 0:
        raise ValueError("timeout_seconds and poll_seconds must be positive")
    probe = probe or windows_available_memory_bytes
    sleep = sleep or time.sleep
    monotonic = monotonic or time.monotonic
    deadline = monotonic() + timeout_seconds
    while True:
        available = int(probe())
        if available >= min_bytes:
            return available
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise MemoryPressureError(
                f"insufficient Windows memory after {timeout_seconds:g}s: "
                f"available={available} bytes, required={min_bytes} bytes"
            )
        sleep(min(poll_seconds, remaining))

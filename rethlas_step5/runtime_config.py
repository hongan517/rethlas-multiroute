"""Resolve explicitly configured external runtime paths without host defaults."""
from __future__ import annotations

import os


def configured_path(environment_name: str) -> str:
    value = os.environ.get(environment_name, "").strip()
    if not value:
        raise ValueError(f"{environment_name} must be configured explicitly")
    return value

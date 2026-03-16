"""YAML config helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config into a nested dictionary."""

    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise TypeError("Config root must be a mapping.")
    return config


def dump_config(config: dict[str, Any], path: str | Path) -> None:
    """Persist a config dictionary to YAML."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def get_by_path(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Read a nested config value with dotted-path syntax."""

    current: Any = config
    for key in dotted_key.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current

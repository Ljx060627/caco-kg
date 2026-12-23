"""Configuration loading and merging helpers."""

from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Load a UTF-8 YAML mapping from ``path``."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in YAML config: {p}")
    return data


def load_config(
    default_path: Path | str = "configs/default.yaml",
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load default YAML configuration and apply an optional dictionary override."""
    p = Path(default_path)
    cfg = load_yaml(p) if p.exists() else {}
    if override:
        cfg = deep_update(cfg, override)
    return cfg

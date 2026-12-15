"""Load configs/default.json with optional configs/local.json overrides."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load default config. If config_path is set, load that file instead.
    Otherwise merge configs/default.json with configs/local.json when present.
    """
    root = repo_root()
    if config_path is not None:
        path = Path(config_path)
        with path.open() as f:
            return json.load(f)

    default_path = root / "configs" / "default.json"
    with default_path.open() as f:
        cfg = json.load(f)

    local_path = root / "configs" / "local.json"
    if local_path.is_file():
        with local_path.open() as f:
            cfg = _deep_merge(cfg, json.load(f))
    return cfg

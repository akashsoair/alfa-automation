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


# Camera stages may override generation limits, never the shared VLM endpoint.
_CAMERA_VLM_OVERRIDE_KEYS = {
    "timeout_s",
    "max_new_tokens",
    "max_side",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
}


def camera_vlm_config(cfg: dict[str, Any], camera_key: str) -> dict[str, Any]:
    """Build a VLM client config for one camera stage.

    Most cameras use the shared ``vlm`` block. HandCam always uses ``vlm_8B``.
    Camera blocks may change token / timeout / image-size limits only.
    """
    profile = "vlm_8B" if camera_key == "handcam" else "vlm"
    base = dict(cfg.get(profile) or {})
    if not str(base.get("base_url") or "").strip():
        raise ValueError(f"configs {profile}.base_url is required")
    overlay = dict(((cfg.get("cameras") or {}).get(camera_key) or {}).get("vlm") or {})
    for key, value in overlay.items():
        if key in _CAMERA_VLM_OVERRIDE_KEYS:
            base[key] = value
    return base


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

"""Result folders named <source_exp>_YYYYMMDD_HHMMSS under outputs/results/."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from alfa_automation.utils.config import load_config, repo_root

RESULT_ENV = "ALFA_RESULT_ID"
SOURCE_EXP_ENV = "ALFA_SOURCE_EXP"
_STAMP_RE = re.compile(r"_\d{8}_\d{6}(?:_\d+)?$")


def outputs_root(config: dict[str, Any] | None = None) -> Path:
    cfg = config if config is not None else load_config()
    root = Path(cfg.get("paths", {}).get("outputs_root", "outputs/results"))
    return root if root.is_absolute() else repo_root() / root


def safe_exp_name(source_exp: str) -> str:
    """Keep the original experiment folder name, minus path separators."""
    text = (source_exp or "").strip().replace("\\", "/").rstrip("/")
    text = text.split("/")[-1] if text else ""
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return text or "exp"


def new_result_id(source_exp: str, now: datetime | None = None) -> str:
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return f"{safe_exp_name(source_exp)}_{stamp}"


def allocate_result_id(
    source_exp: str,
    config: dict[str, Any] | None = None,
) -> str:
    """Return an unused <source_exp>_<datetime> folder name."""
    root = outputs_root(config)
    base = new_result_id(source_exp)
    candidate = base
    n = 2
    while (root / candidate).exists():
        candidate = f"{base}_{n}"
        n += 1
    return candidate


def resolve_result_id(
    explicit: str | None = None,
    *,
    source_exp: str | None = None,
    config: dict[str, Any] | None = None,
) -> str:
    """Reuse --result / the current run id, otherwise allocate <source_exp>_<datetime>."""
    value = (explicit or os.environ.get(RESULT_ENV) or "").strip()
    if value:
        os.environ[RESULT_ENV] = value
        return value
    exp_name = (source_exp or os.environ.get(SOURCE_EXP_ENV) or "").strip()
    if exp_name:
        os.environ[SOURCE_EXP_ENV] = exp_name
    result_id = allocate_result_id(exp_name or "exp", config)
    os.environ[RESULT_ENV] = result_id
    return result_id


def result_dir(
    result_id: str | None = None,
    *,
    source_exp: str | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    rid = resolve_result_id(result_id, source_exp=source_exp, config=config)
    dest = outputs_root(config) / rid
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def write_run_manifest(
    source_exp: str,
    result_id: str | None = None,
    *,
    config: dict[str, Any] | None = None,
) -> Path:
    """Record which raw experiment folder this result belongs to."""
    os.environ[SOURCE_EXP_ENV] = source_exp
    rid = resolve_result_id(result_id, source_exp=source_exp, config=config)
    dest = result_dir(rid, source_exp=source_exp, config=config) / "run.json"
    payload = {
        "result_id": rid,
        "source_exp": source_exp,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    if dest.is_file():
        try:
            existing = json.loads(dest.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                payload["started_at"] = existing.get("started_at", payload["started_at"])
        except json.JSONDecodeError:
            pass
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


def source_exp_for(result_id: str, *, config: dict[str, Any] | None = None) -> str:
    """Raw-media experiment name for a result folder."""
    manifest = outputs_root(config) / result_id / "run.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
        source = str((data or {}).get("source_exp") or "").strip()
        if source:
            return source
    stripped = _STAMP_RE.sub("", result_id)
    return stripped or result_id


def prepare_result_run(
    source_exp: str,
    explicit_result: str | None = None,
    *,
    config: dict[str, Any] | None = None,
) -> str:
    os.environ[SOURCE_EXP_ENV] = source_exp
    result_id = resolve_result_id(
        explicit_result, source_exp=source_exp, config=config
    )
    write_run_manifest(source_exp, result_id, config=config)
    return result_id

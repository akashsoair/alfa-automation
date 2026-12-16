#!/usr/bin/env python3
"""Draw one progress bar per launched module from launch_logs/*.progress."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alfa_automation.utils.progress import format_bar


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def render(log_dir: Path, names: list[str]) -> str:
    lines = []
    for name in names:
        data = _load(log_dir / f"{name}.progress")
        done = int(data.get("done") or 0)
        total = int(data.get("total") or 0)
        status = str(data.get("status") or "starting")
        current = str(data.get("current") or "")
        bar = format_bar(done, total)
        extra = f"  {current}" if current else ""
        lines.append(f"{name:<20} {bar}  {status}{extra}")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("usage: watch_stage_progress.py LOG_DIR name [name...]")
    log_dir = Path(sys.argv[1])
    names = sys.argv[2:]
    last = ""
    while True:
        text = render(log_dir, names)
        if text != last:
            if last and sys.stdout.isatty():
                sys.stdout.write(f"\033[{len(names)}A")
            sys.stdout.write(text + "\n")
            sys.stdout.flush()
            last = text
        statuses = [
            str(_load(log_dir / f"{name}.progress").get("status") or "")
            for name in names
        ]
        if statuses and all(s in {"completed", "failed"} for s in statuses):
            break
        time.sleep(0.5)


if __name__ == "__main__":
    main()

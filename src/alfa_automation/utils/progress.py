"""Per-module progress bars and launch-time progress files."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2

PROGRESS_ENV = "ALFA_PROGRESS_FILE"
STAGE_ENV = "ALFA_STAGE_NAME"


def count_sampled_frames(
    video_path: str | Path,
    sample_fps: float,
    *,
    max_frames: int | None = None,
) -> int:
    """Count frames that would be sampled at ``sample_fps`` (one every 1/fps sec)."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    interval_s = 1.0 / float(sample_fps)
    next_t = 0.0
    sample_i = 0
    try:
        while True:
            if max_frames is not None and sample_i >= max_frames:
                break
            ok, _frame = cap.read()
            if not ok:
                break
            t_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            t_s = t_ms / 1000.0
            if t_s <= 0 and src_fps > 0:
                frame_no = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
                t_s = max(0.0, (frame_no - 1) / src_fps)
            if t_s + 1e-6 < next_t:
                continue
            sample_i += 1
            next_t += interval_s
    finally:
        cap.release()
    return sample_i


def format_bar(done: int, total: int, *, width: int = 28) -> str:
    total = max(0, int(total))
    done = max(0, int(done))
    if total <= 0:
        filled = 0
        pct = 0
    else:
        pct = min(100, int(round(100.0 * done / total)))
        filled = min(width, int(round(width * done / total)))
    bar = "#" * filled + "-" * (width - filled)
    shown_total = total if total > 0 else "?"
    return f"[{bar}] {done}/{shown_total} {pct:3d}%"


class StageProgress:
    """Track one module's item progress and persist it for the launcher."""

    def __init__(self, total: int, *, desc: str | None = None):
        self.total = max(0, int(total))
        self.done = 0
        self.desc = desc or os.environ.get(STAGE_ENV) or "stage"
        self.current = ""
        self.status = "running"
        self.path = os.environ.get(PROGRESS_ENV) or ""
        self._write()
        self._print()

    def update(self, n: int = 1, *, current: str | None = None) -> None:
        self.done += int(n)
        if current is not None:
            self.current = current
        if self.total and self.done > self.total:
            self.total = self.done
        self._write()
        self._print()

    def close(self, *, status: str = "completed") -> None:
        self.status = status
        if self.total <= 0:
            self.total = self.done
        if status == "completed" and self.total:
            self.done = max(self.done, self.total)
        self._write()
        self._print(final=True)

    def _payload(self) -> dict[str, Any]:
        return {
            "stage": self.desc,
            "done": self.done,
            "total": self.total,
            "current": self.current,
            "status": self.status,
        }

    def _write(self) -> None:
        if not self.path:
            return
        dest = Path(self.path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(json.dumps(self._payload()) + "\n", encoding="utf-8")
        tmp.replace(dest)

    def _print(self, *, final: bool = False) -> None:
        line = f"{self.desc} {format_bar(self.done, self.total)}"
        if self.current:
            line += f"  {self.current}"
        end = "\n" if final or not sys.stderr.isatty() else "\r"
        print(line, end=end, file=sys.stderr, flush=True)

    def __enter__(self) -> "StageProgress":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(status="failed" if exc_type else "completed")

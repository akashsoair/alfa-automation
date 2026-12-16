"""Wall-clock helpers for per-image and per-stage run timing."""

from __future__ import annotations

import time


def start_timer() -> float:
    return time.perf_counter()


def elapsed_s(started: float) -> float:
    return round(time.perf_counter() - started, 3)

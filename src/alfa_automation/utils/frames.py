"""Find pre-dumped video frames under an experiment camera folder."""

from __future__ import annotations

import re
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_frame_groups(folder: Path) -> list[tuple[str, list[Path]]]:
    """Return nested frame folders as ``(stem, images)``.

    Top-level images in ``folder`` are ignored so still-image cameras keep
    their existing scan. Nested dumps such as ``frames_0.4fps/<video>/`` are
    grouped by the immediate parent directory name.
    """
    if not folder.is_dir():
        return []
    groups: dict[Path, list[Path]] = {}
    for path in folder.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        if path.parent == folder:
            continue
        groups.setdefault(path.parent, []).append(path)
    out: list[tuple[str, list[Path]]] = []
    for parent, images in groups.items():
        out.append((parent.name, sorted(images)))
    return sorted(out, key=lambda item: item[0])


def frame_index_from_path(path: Path, fallback: int) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if match:
        return int(match.group(1))
    return fallback

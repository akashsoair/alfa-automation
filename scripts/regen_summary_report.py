#!/usr/bin/env python3
"""Regenerate per-experiment markdown summary reports from outputs/results.

When image filenames are mentioned, embed a low-res thumbnail beside the name.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alfa_automation.utils.results import source_exp_for
from alfa_automation.vision.field_values import (
    ABSENT,
    annotate_absent,
    coerce_annex1_sign,
    coerce_cleanliness,
    coerce_container_condition,
    coerce_dry_ice,
    coerce_qr_code,
    coerce_received,
    coerce_seal_integrity,
    decode_qr_code,
    fill_absent,
    is_absent,
)

RESULTS = ROOT / "outputs" / "results"
RAW = ROOT / "data" / "raw"

# Longest side for report thumbnails. Larger so HandCam / schema pages stay sharp.
THUMB_MAX_SIDE = 960
THUMB_JPEG_QUALITY = 82

DOC_NULL = fill_absent(
    {
        "gate_entry_num": ABSENT,
        "delivery_challan_num": ABSENT,
        "delivery_challan_date": ABSENT,
        "invoice_num": ABSENT,
        "invoice_date": ABSENT,
        "purchase_order_num": ABSENT,
        "purchase_order_date": ABSENT,
        "supplier_name": ABSENT,
        "material_id": ABSENT,
        "material_description": ABSENT,
        "material_qty": ABSENT,
        "manufacturer_name": ABSENT,
        "coa_received": ABSENT,
        "coa_batch_num": ABSENT,
        "coa_mfg_date": ABSENT,
        "coa_exp_retest_date": ABSENT,
        "msds_received": ABSENT,
        "annex1_received_by_sign": ABSENT,
        "annex1_received_date": ABSENT,
        "annex1_stamp": ABSENT,
    }
)


def strip_doc_bboxes(fields: dict) -> dict:
    """Summary reports keep DocCam values only — drop bbox / bbox_norm."""
    out = {}
    for key in DOC_NULL:
        item = fields.get(key) if isinstance(fields, dict) else None
        if isinstance(item, dict):
            value = item.get("value")
        else:
            value = item
        if key == "coa_received":
            value = coerce_received(value)
        elif key == "msds_received":
            value = coerce_received(value, allow_na=True)
        elif key == "annex1_received_by_sign":
            value = coerce_annex1_sign(value)
        out[key] = annotate_absent(value, key=key) if is_absent(value) else value
    return out


UNLOAD_NULL = fill_absent(
    {
        "item_count": ABSENT,
        "data_logger_num": ABSENT,
        "dry_ice_cold_dogs": ABSENT,
        "items": [],
    }
)

UNLOAD_ITEM_KEYS = (
    "qr_code",
    "seal_integrity",
    "container_condition",
    "batch_num",
    "mfg_date",
    "exp_retest_date",
    "net_qty",
)
HANDCAM_ITEM_KEYS = (
    "qr_code",
    "seal_integrity",
    "container_condition",
)
EVENTCAM_REPORT_ITEM_KEYS = (
    "seal_integrity",
    "container_condition",
)


def eventcam_report_schema(schema: dict | None) -> dict:
    """EventCam PDF/dump schema: counts, logger, ice, seal, and container only."""
    src = schema if isinstance(schema, dict) else {}
    items = []
    for entry in src.get("items") or []:
        if not isinstance(entry, dict):
            continue
        items.append({key: entry.get(key) for key in EVENTCAM_REPORT_ITEM_KEYS})
    return fill_absent(
        {
            "item_count": src.get("item_count"),
            "data_logger_num": src.get("data_logger_num"),
            "dry_ice_cold_dogs": src.get("dry_ice_cold_dogs"),
            "items": items,
        }
    )


def _first_nonempty(values: list, *, key: str | None = None):
    chosen = None
    for value in values:
        if is_absent(value) or value == "":
            continue
        if chosen is None or chosen == "NA" or is_absent(chosen):
            chosen = value
        if chosen not in (None, "NA") and not is_absent(chosen):
            return chosen
    return annotate_absent(key=key) if chosen is None else chosen


def dumps(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def majority(values, *, key: str | None = None):
    vals = [v for v in values if not is_absent(v) and v != ""]
    if not vals:
        return annotate_absent(key=key)
    return Counter(vals).most_common(1)[0][0]


def majority_bool(values):
    vals = [v for v in values if v is not None and not is_absent(v)]
    if not vals:
        return annotate_absent(reason="interior not clear enough to judge")
    return Counter(vals).most_common(1)[0][0]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem)


def _report_path(value: Any) -> str:
    """Show report paths relative to the repo root, never as absolute paths."""
    text = str(value or "").strip()
    if not text:
        return text
    path = Path(text)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return path.name
    root = str(ROOT).rstrip("/") + "/"
    if text.startswith(root):
        return text[len(root) :]
    return text


def _strip_absolute_paths(text: str) -> str:
    """Drop repo-root prefixes from any remaining absolute report paths."""
    root = str(ROOT).rstrip("/") + "/"
    return text.replace(root, "")


def write_lowres_thumb(src: Path, dest: Path, max_side: int = THUMB_MAX_SIDE) -> bool:
    """Resize image so longest side <= max_side and write JPEG thumbnail."""
    if not src.is_file():
        return False
    image = cv2.imread(str(src))
    if image is None:
        return False
    height, width = image.shape[:2]
    long_side = max(width, height)
    if long_side > max_side:
        scale = max_side / float(long_side)
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(
        str(dest),
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), THUMB_JPEG_QUALITY],
    )
    return bool(ok)


def resolve_source_image(exp: str, camera: str, name: str) -> Path | None:
    """Find the original (or annotated) image for a reported filename."""
    name = Path(name).name
    # JSON result names → look up matching media stem.
    stem = Path(name).stem
    if name.lower().endswith(".json"):
        stem = Path(name).stem

    candidates: list[Path] = []
    raw_dir = RAW / source_exp_for(exp) / camera
    out_dir = RESULTS / exp / camera

    for folder in (raw_dir, out_dir):
        if not folder.is_dir():
            continue
        for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".JPG", ".JPEG", ".PNG"):
            candidates.append(folder / f"{stem}{ext}")
        # DocCam annotated overlays
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            candidates.append(out_dir / f"{stem}_annotated{ext}")

    # Exact path if name was already a full path stored in JSON.
    as_path = Path(name)
    if as_path.is_file():
        return as_path

    for c in candidates:
        if c.is_file():
            return c
    # Fuzzy: any image in raw/out whose stem matches. Skip JSON sidecars.
    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for folder in (raw_dir, out_dir):
        if not folder.is_dir():
            continue
        for p in folder.iterdir():
            if not p.is_file() or p.suffix.lower() not in image_exts:
                continue
            if p.stem == stem or p.stem == f"{stem}_annotated":
                return p
        # EventCam / video dumps live under <video_stem>/frames/.
        for p in folder.rglob("*"):
            if p.is_file() and p.stem == stem and p.suffix.lower() in image_exts:
                return p
    return None


def ensure_thumb(
    exp: str,
    camera: str,
    name: str,
    thumbs_dir: Path,
) -> str | None:
    """
    Create/reuse a low-res JPEG under summary_thumbs/ and return a path
    relative to the summary_report.md (same folder as thumbs_dir.parent).
    """
    src = resolve_source_image(exp, camera, name)
    if src is None:
        return None
    thumb_name = f"{camera}__{_safe_stem(name)}.jpg"
    dest = thumbs_dir / thumb_name
    if not dest.is_file():
        if not write_lowres_thumb(src, dest):
            return None
    # summary_report.md lives in RESULTS/exp/ → relative path:
    return f"summary_thumbs/{thumb_name}"


def md_named_image(
    exp: str,
    camera: str,
    name: str,
    thumbs_dir: Path,
    *,
    preview_class: str = "frame-preview",
) -> list[str]:
    """Centered preview with the filename caption directly under the image."""
    import html as html_lib

    display = Path(name).name
    rel = ensure_thumb(exp, camera, name, thumbs_dir)
    lines = [f'<div class="{preview_class}">']
    if rel:
        lines.append(
            f'<img src="{html_lib.escape(rel)}" alt="{html_lib.escape(display)}"/>'
        )
    lines.append(f'<p class="frame-caption">{html_lib.escape(display)}</p>')
    lines.append("</div>")
    lines.append("")
    return lines


def _doccam_annotated_thumb(
    exp: str, row: dict, thumbs_dir: Path
) -> tuple[str, str] | None:
    """Return ``(thumb_relpath, caption)`` for an annotated DocCam image."""
    name = row.get("image") or ""
    ann = row.get("annotated_image")
    if not ann:
        stem = Path(name).stem
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            cand = RESULTS / exp / "doccam" / f"{stem}_annotated{ext}"
            if cand.is_file():
                ann = str(cand)
                break
    if not (ann and Path(ann).is_file()):
        return None
    thumb_name = f"doccam__{_safe_stem(Path(ann).name)}.jpg"
    dest = thumbs_dir / thumb_name
    if not dest.is_file():
        write_lowres_thumb(Path(ann), dest)
    if not dest.is_file():
        return None
    caption = Path(name).name or Path(ann).name
    return f"summary_thumbs/{thumb_name}", caption


def _append_image_grid(
    lines: list[str], items: list[tuple[str, str]], *, cols: int = 2
) -> None:
    """Place images in centered rows of ``cols``."""
    import html as html_lib

    if not items:
        return
    lines.append('<table class="image-grid">')
    for i in range(0, len(items), cols):
        chunk = items[i : i + cols]
        lines.append("<tr>")
        span = cols if len(chunk) == 1 else 1
        for src, caption in chunk:
            span_attr = f' colspan="{span}"' if span > 1 else ""
            lines.append(f"<td{span_attr}>")
            lines.append(
                f'<img src="{html_lib.escape(src)}" alt="{html_lib.escape(caption)}"/>'
            )
            lines.append(
                f'<p class="frame-caption">{html_lib.escape(caption)}</p>'
            )
            lines.append("</td>")
        lines.append("</tr>")
    lines.append("</table>")
    lines.append("")


def aggregate_interior(summary_path: Path) -> tuple[dict, dict]:
    s = load_json(summary_path)
    frames = s.get("frames") or []
    keys = [
        "vehicle_number",
        "vehicle_cleanliness_score",
        "raw_material_spillage",
        "wet_floor",
        "foreign_item_present",
        "foreign_item_present_desc",
        "insects_infestation",
        "insect_droppings",
        "wall_ceiling_holes",
        "wall_ceiling_light_gaps",
    ]
    bool_keys = {
        "raw_material_spillage",
        "wet_floor",
        "foreign_item_present",
        "insects_infestation",
        "insect_droppings",
        "wall_ceiling_holes",
        "wall_ceiling_light_gaps",
    }
    schema = {}
    for k in keys:
        vals = [(f.get("fields") or {}).get(k) for f in frames]
        if k in bool_keys:
            schema[k] = majority_bool(vals)
        elif k == "vehicle_cleanliness_score":
            schema[k] = majority([coerce_cleanliness(v) for v in vals], key=k)
        else:
            schema[k] = majority(vals, key=k)
    schema = fill_absent(schema)
    meta = {
        "status": "completed",
        "media": s.get("video"),
        "sample_fps": s.get("sample_fps"),
        "frame_count": s.get("frame_count"),
        # Two frames whose values match the final majority summary.
        "sample_frames": [],
    }
    if frames:
        ranked = sorted(
            frames,
            key=lambda fr: (
                _interior_match_score(fr.get("fields") or {}, schema),
                0 if is_absent((fr.get("fields") or {}).get("vehicle_cleanliness_score")) else 1,
            ),
            reverse=True,
        )
        useful = [
            fr
            for fr in ranked
            if not is_absent((fr.get("fields") or {}).get("vehicle_cleanliness_score"))
        ]
        pool = useful or ranked
        chosen = _spread_pick(
            sorted(pool[: max(INTERIOR_REPORT_FRAMES, min(len(pool), 6))],
                   key=lambda fr: fr.get("frame_index") or 0),
            INTERIOR_REPORT_FRAMES,
        )
        if len(chosen) < INTERIOR_REPORT_FRAMES:
            chosen = _spread_pick(frames, min(INTERIOR_REPORT_FRAMES, len(frames)))
        for fr in chosen:
            meta["sample_frames"].append(
                {
                    "frame_index": fr.get("frame_index"),
                    "frame": fr.get("frame"),
                    "timestamp_s": fr.get("timestamp_s"),
                    "elapsed_s": fr.get("elapsed_s"),
                    "vehicle_cleanliness_score": (fr.get("fields") or {}).get(
                        "vehicle_cleanliness_score"
                    ),
                }
            )
    meta["elapsed_s"] = s.get("elapsed_s")
    meta["frame_timings"] = [
        {
            "frame_index": fr.get("frame_index"),
            "image": Path(fr.get("frame") or "").name,
            "elapsed_s": fr.get("elapsed_s"),
        }
        for fr in frames
    ]
    return schema, meta


def _fmt_s(value) -> str:
    if value is None:
        return "—"
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "—"
    if seconds >= 60:
        mins = int(seconds // 60)
        rem = seconds - mins * 60
        return f"{seconds:.1f} s ({mins} min {rem:.1f} s)"
    return f"{seconds:.1f} s"


def _sum_elapsed(values: list) -> float | None:
    nums = []
    for value in values:
        try:
            if value is not None:
                nums.append(float(value))
        except (TypeError, ValueError):
            continue
    if not nums:
        return None
    return round(sum(nums), 3)


def _unload_result_files(folder: Path) -> list[Path]:
    """Collect per-image JSON, plus EventCam video frame JSON dumps."""
    if not folder.is_dir():
        return []
    files = [
        p
        for p in folder.glob("*.json")
        if p.name not in {"timing.json", "summary.json"}
    ]
    files.extend(sorted(folder.glob("*/frames/frame_*.json")))
    return sorted(files, key=lambda p: str(p))


def _unload_items_from_fields(fields: dict, src_image: str) -> list[dict]:
    items = []
    decoded_qr = None
    if src_image and Path(src_image).is_file():
        decoded_qr = decode_qr_code(src_image)
    for it in fields.get("items") or []:
        label_details = it.get("label_details")
        labels_desc = it.get("labels_desc")
        # HandCam keeps batch/dates/qty only inside structured label_details.
        if isinstance(label_details, dict):
            item = {key: it.get(key) for key in HANDCAM_ITEM_KEYS}
        else:
            item = {key: it.get(key) for key in UNLOAD_ITEM_KEYS}
        item["qr_code"] = decoded_qr or coerce_qr_code(it.get("qr_code"))
        item["seal_integrity"] = coerce_seal_integrity(it.get("seal_integrity"))
        item["container_condition"] = coerce_container_condition(
            it.get("container_condition")
        )
        if isinstance(label_details, dict):
            item["labels_desc"] = labels_desc
            item["label_details"] = label_details
        else:
            # EventCam / legacy HandCam stored free-text in label_details.
            if labels_desc is None and isinstance(label_details, str):
                item["label_details"] = label_details
            else:
                item["label_details"] = (
                    label_details if isinstance(label_details, str) else None
                )
                if labels_desc is not None:
                    item["labels_desc"] = labels_desc
        items.append(fill_absent(item))
    return items


def _unload_image_schema(fields: dict, src_image: str) -> dict:
    """Per-image unload schema used to pair a HandCam photo with its table."""
    fields = fields or {}
    items = _unload_items_from_fields(fields, src_image or "")
    count = fields.get("item_count")
    if not isinstance(count, int):
        count = len(items) if items else None
    return fill_absent(
        {
            "item_count": count,
            "data_logger_num": fields.get("data_logger_num"),
            "dry_ice_cold_dogs": coerce_dry_ice(fields.get("dry_ice_cold_dogs")),
            "items": items,
        }
    )


REPORT_FRAME_LIMIT = 3
BACKSIDE_REPORT_FRAMES = 1
INTERIOR_REPORT_FRAMES = 2


def _frame_readability_score(fields: dict) -> tuple[int, int]:
    """Prefer the video frame with more readable item fields."""
    items = fields.get("items") or []
    readable = 0
    for it in items:
        if not isinstance(it, dict):
            continue
        for key in ("qr_code", "batch_num", "mfg_date", "net_qty", "label_details"):
            if not is_absent(it.get(key)):
                readable += 1
    count = fields.get("item_count")
    count_n = count if isinstance(count, int) else len(items)
    return (readable, count_n)


def _spread_pick(items: list, limit: int = REPORT_FRAME_LIMIT) -> list:
    """Keep up to ``limit`` items, preferring first / middle / last."""
    if len(items) <= limit:
        return list(items)
    if limit <= 1:
        return [items[len(items) // 2]]
    if limit == 2:
        return [items[0], items[-1]]
    idxs = sorted({0, len(items) // 2, len(items) - 1})
    return [items[i] for i in idxs]


def _interior_match_score(fields: dict, schema: dict) -> int:
    """Higher score means the frame agrees with the final interior summary."""
    score = 0
    for key, expected in schema.items():
        value = fields.get(key)
        if key == "vehicle_cleanliness_score":
            value = coerce_cleanliness(value)
        if value == expected or (is_absent(value) and is_absent(expected)):
            score += 1
    if not is_absent(fields.get("vehicle_cleanliness_score")):
        score += 2
    return score


def collect_unload(folder: Path) -> tuple[dict, dict]:
    files = _unload_result_files(folder)
    still_files = [p for p in files if p.parent.name != "frames"]
    frame_files = [p for p in files if p.parent.name == "frames"]
    items = []
    image_entries: list[dict] = []
    logger_vals: list = []
    ice_vals: list = []
    counts: list[int] = []

    def _add_entry(path: Path, data: dict) -> dict:
        fields = data.get("fields") or {}
        src_image = data.get("image") or ""
        display_name = Path(src_image).name if src_image else path.name
        image_entries.append(
            {
                "json": path.name,
                "image": display_name,
                "image_path": src_image or None,
                "elapsed_s": data.get("elapsed_s"),
                "schema": _unload_image_schema(fields, src_image),
            }
        )
        logger_vals.append(fields.get("data_logger_num"))
        ice_vals.append(fields.get("dry_ice_cold_dogs"))
        count = fields.get("item_count")
        if isinstance(count, int):
            counts.append(count)
        return fields

    for p in still_files:
        data = load_json(p)
        fields = _add_entry(p, data)
        items.extend(_unload_items_from_fields(fields, data.get("image") or ""))

    best_frame_fields: dict | None = None
    best_frame_image = ""
    best_score = (-1, -1)
    for p in frame_files:
        data = load_json(p)
        fields = _add_entry(p, data)
        score = _frame_readability_score(fields)
        if score > best_score:
            best_score = score
            best_frame_fields = fields
            best_frame_image = data.get("image") or ""
    if best_frame_fields is not None and not still_files:
        items.extend(_unload_items_from_fields(best_frame_fields, best_frame_image))

    schema = {
        "item_count": max(counts) if counts else (len(items) if items else None),
        "data_logger_num": _first_nonempty(logger_vals, key="data_logger_num"),
        "dry_ice_cold_dogs": coerce_dry_ice(
            _first_nonempty(ice_vals, key="dry_ice_cold_dogs")
        ),
        "items": items,
    }
    schema = fill_absent(schema)
    timing_path = folder / "timing.json" if folder.is_dir() else None
    timing = load_json(timing_path) if timing_path and timing_path.is_file() else {}
    elapsed = timing.get("elapsed_s")
    if elapsed is None:
        elapsed = _sum_elapsed([e.get("elapsed_s") for e in image_entries])
    video_stopped = bool(frame_files) and not any(folder.glob("*/summary.json"))
    if not files:
        status = "not_run"
    elif video_stopped:
        status = "partial"
    else:
        status = "completed"

    report_entries = list(image_entries)
    if frame_files:
        schema_count = schema.get("item_count")
        scored = []
        entry_by_json = {e.get("json"): e for e in image_entries}
        for path in frame_files:
            data = load_json(path)
            fields = data.get("fields") or {}
            entry = entry_by_json.get(path.name) or {
                "json": path.name,
                "image": Path(data.get("image") or path.name).name,
                "image_path": data.get("image"),
                "elapsed_s": data.get("elapsed_s"),
            }
            scored.append(
                {
                    **entry,
                    "score": _frame_readability_score(fields),
                    "item_count": fields.get("item_count"),
                    "frame_index": data.get("frame_index"),
                }
            )
        matching = [
            row
            for row in scored
            if isinstance(schema_count, int) and row.get("item_count") == schema_count
        ]
        pool = matching or scored
        pool = sorted(pool, key=lambda row: row.get("score") or (0, 0), reverse=True)
        chosen = pool[:REPORT_FRAME_LIMIT]
        if len(chosen) < 2:
            extras = [row for row in scored if row not in chosen]
            extras = sorted(extras, key=lambda row: row.get("score") or (0, 0), reverse=True)
            chosen.extend(extras[: max(0, 2 - len(chosen))])
        chosen = sorted(chosen, key=lambda row: row.get("frame_index") or 0)
        still_entries = [
            e for e in image_entries if not Path(e.get("json") or "").name.startswith("frame_")
        ]
        report_entries = still_entries + [
            {k: v for k, v in row.items() if k not in {"score", "item_count", "frame_index"}}
            for row in chosen
        ]

    meta = {
        "status": status,
        "image_count": len(files),
        "images": [e["image"] for e in report_entries],
        "image_entries": image_entries,
        "report_image_entries": report_entries,
        "elapsed_s": elapsed,
    }
    return schema, meta


def collect_doccam(exp: str) -> tuple[dict, dict]:
    out_dir = RESULTS / exp / "doccam"
    aggregate = out_dir / "doccam.json"
    # Prefer per-image JSONs (<stem>.json), skip aggregate + unrelated files.
    per_image_files = sorted(
        p
        for p in out_dir.glob("*.json")
        if p.name not in {"doccam.json", "timing.json"}
        and not p.name.endswith("_annotated.json")
    )

    def _row_from_doc(d: dict) -> dict:
        return {
            "image": Path(d.get("image", "")).name,
            "image_path": d.get("image"),
            "annotated_image": d.get("annotated_image"),
            "elapsed_s": d.get("elapsed_s"),
            "fields": strip_doc_bboxes(d.get("fields") or {}),
        }

    if per_image_files:
        rows = [load_json(p) for p in per_image_files]
        raw_dir = RAW / source_exp_for(exp) / "doccam"
        raw_names = {
            p.name
            for p in raw_dir.glob("*")
            if p.is_file() and p.name != ".gitkeep"
        } if raw_dir.is_dir() else set()
        if raw_names:
            filtered = []
            filtered_files = []
            for row, path in zip(rows, per_image_files):
                image_name = Path(row.get("image") or "").name
                image_path = str(row.get("image") or "")
                if image_name in raw_names or "/doccam/" in image_path.replace("\\", "/"):
                    filtered.append(row)
                    filtered_files.append(path)
            if filtered:
                rows = filtered
                per_image_files = filtered_files
        best = rows[0]
        for row in rows:
            fields = row.get("fields") or {}
            if any(
                (fields.get(k) or {}).get("value")
                if isinstance(fields.get(k), dict)
                else fields.get(k)
                for k in fields
            ):
                best = row
                break
        schema = strip_doc_bboxes(best.get("fields") or {})
        timing_path = out_dir / "timing.json"
        timing = load_json(timing_path) if timing_path.is_file() else {}
        per_image = [_row_from_doc(r) for r in rows]
        elapsed = timing.get("elapsed_s")
        if elapsed is None:
            elapsed = _sum_elapsed([r.get("elapsed_s") for r in per_image])
        meta = {
            "status": "completed",
            "image_count": len(rows),
            "images": [Path(r.get("image", p.name)).name for r, p in zip(rows, per_image_files)],
            "per_image": per_image,
            "elapsed_s": elapsed,
        }
        return schema, meta

    if aggregate.is_file():
        payload = load_json(aggregate)
        if isinstance(payload, list) and payload:
            best = payload[0]
            for row in payload:
                fields = row.get("fields") or {}
                if any(
                    (fields.get(k) or {}).get("value")
                    if isinstance(fields.get(k), dict)
                    else fields.get(k)
                    for k in fields
                ):
                    best = row
                    break
            schema = strip_doc_bboxes(best.get("fields") or {})
            meta = {
                "status": "completed",
                "image_count": len(payload),
                "images": [Path(r.get("image", "")).name for r in payload],
                "aggregate": str(aggregate),
                "per_image": [_row_from_doc(r) for r in payload],
            }
            return schema, meta


    raw_exp = source_exp_for(exp)
    raw_imgs = list((RAW / raw_exp / "doccam").glob("*"))
    raw_imgs = [p for p in raw_imgs if p.is_file() and p.name != ".gitkeep"]
    if raw_imgs:
        return DOC_NULL, {
            "status": "not_run",
            "note": f"Media present ({len(raw_imgs)} images) but DocCam not executed.",
        }
    return DOC_NULL, {
        "status": "no_media",
        "note": "No images in doccam/",
    }


def build_exp(exp: str) -> dict:
    stages: dict = {}

    # Stage 1 backside
    back_summaries = list((RESULTS / exp / "bodycam_backside").glob("*/summary.json"))
    if back_summaries:
        s = load_json(back_summaries[0])
        plates = [(f.get("fields") or {}).get("vehicle_number") for f in s.get("frames") or []]
        frames = s.get("frames") or []
        final_plate = majority(plates, key="vehicle_number")
        contributing = [
            f
            for f in frames
            if (f.get("fields") or {}).get("vehicle_number") == final_plate
            and not is_absent((f.get("fields") or {}).get("vehicle_number"))
        ]
        if len(contributing) < 2:
            contributing = [
                f
                for f in frames
                if not is_absent((f.get("fields") or {}).get("vehicle_number"))
            ] or frames
        unique_samples = [
            {
                "frame_index": f.get("frame_index"),
                "frame": f.get("frame"),
                "timestamp_s": f.get("timestamp_s"),
                "vehicle_number": (f.get("fields") or {}).get("vehicle_number"),
            }
            for f in _spread_pick(contributing, BACKSIDE_REPORT_FRAMES)
        ]
        stages["1_bodycam_backside"] = {
            "camera": "BodyCam backside",
            "folder": "bodycam_backside/",
            "steps": [
                "Card arrives and reverses.",
                "Vehicle scan for number plate.",
                "Cleanliness scanning for the car / dicky.",
                "Hatch opened; scan item count; check for other items in the car.",
            ],
            "status": "completed",
            "run": {
                "status": "completed",
                "media": s.get("video"),
                "sample_fps": s.get("sample_fps"),
                "frame_count": s.get("frame_count"),
                "vehicle_number_counts": {
                    (
                        str(k)
                        if not is_absent(k)
                        else annotate_absent(k, key="vehicle_number")
                    ): v
                    for k, v in Counter(plates).items()
                },
                "sample_frames": unique_samples,
                "elapsed_s": s.get("elapsed_s"),
                "frame_timings": [
                    {
                        "frame_index": f.get("frame_index"),
                        "image": Path(f.get("frame") or "").name,
                        "elapsed_s": f.get("elapsed_s"),
                    }
                    for f in frames
                ],
            },
            "schema_result": fill_absent(
                {"vehicle_number": majority(plates, key="vehicle_number")}
            ),
        }
    else:
        stages["1_bodycam_backside"] = {
            "camera": "BodyCam backside",
            "folder": "bodycam_backside/",
            "steps": [
                "Card arrives and reverses.",
                "Vehicle scan for number plate.",
                "Cleanliness scanning for the car / dicky.",
                "Hatch opened; scan item count; check for other items in the car.",
            ],
            "status": "no_media"
            if not list((RAW / source_exp_for(exp) / "bodycam_backside").glob("*"))
            else "not_run",
            "run": {
                "status": "no_media"
                if not any((RAW / source_exp_for(exp) / "bodycam_backside").glob("*.*"))
                else "not_run"
            },
            "schema_result": {
                "vehicle_number": annotate_absent(key="vehicle_number")
            },
        }

    # Stage 2 doccam
    doc_schema, doc_meta = collect_doccam(exp)
    stages["2_doccam"] = {
        "camera": "DocCam",
        "folder": "doccam/",
        "steps": ["Extract challan / invoice / PO field values."],
        "status": doc_meta.get("status"),
        "run": doc_meta,
        "schema_result": doc_schema,
    }

    # Stage 3 interior
    int_summaries = list((RESULTS / exp / "bodycam_interior").glob("*/summary.json"))
    if int_summaries:
        schema, meta = aggregate_interior(int_summaries[0])
        stages["3_bodycam_interior"] = {
            "camera": "BodyCam interior",
            "folder": "bodycam_interior/",
            "steps": [
                "Inside-truck cleanliness / pest / integrity scan (CLEAN / LITTERED / WET FLOOR). Interior-only focus."
            ],
            "status": "completed",
            "run": meta,
            "schema_result": schema,
        }
    else:
        stages["3_bodycam_interior"] = {
            "camera": "BodyCam interior",
            "folder": "bodycam_interior/",
            "steps": [
                "Inside-truck cleanliness / pest / integrity scan (CLEAN / LITTERED / WET FLOOR). Interior-only focus."
            ],
            "status": "not_run",
            "run": {"status": "not_run"},
            "schema_result": fill_absent(
                {
                    "vehicle_number": ABSENT,
                    "vehicle_cleanliness_score": ABSENT,
                    "raw_material_spillage": ABSENT,
                    "wet_floor": ABSENT,
                    "foreign_item_present": ABSENT,
                    "foreign_item_present_desc": ABSENT,
                    "insects_infestation": ABSENT,
                    "insect_droppings": ABSENT,
                    "wall_ceiling_holes": ABSENT,
                    "wall_ceiling_light_gaps": ABSENT,
                }
            ),
        }

    # Stage 4 event + hand separately
    ev_schema, ev_meta = collect_unload(RESULTS / exp / "eventcam")
    hc_schema, hc_meta = collect_unload(RESULTS / exp / "handcam")
    combined_items = list(hc_schema.get("items") or [])
    if not combined_items:
        combined_items = list(ev_schema.get("items") or [])
    combined_count = hc_schema.get("item_count")
    if combined_count is None:
        combined_count = ev_schema.get("item_count")
    combined_logger = _first_nonempty(
        [hc_schema.get("data_logger_num"), ev_schema.get("data_logger_num")],
        key="data_logger_num",
    )
    combined_ice = _first_nonempty(
        [hc_schema.get("dry_ice_cold_dogs"), ev_schema.get("dry_ice_cold_dogs")],
        key="dry_ice_cold_dogs",
    )
    stage4_elapsed = _sum_elapsed(
        [ev_meta.get("elapsed_s"), hc_meta.get("elapsed_s")]
    )
    status = "completed"
    if ev_meta["status"] != "completed" and hc_meta["status"] != "completed":
        status = (
            "not_run"
            if (ev_meta["status"] == "not_run" or hc_meta["status"] == "not_run")
            else "no_media"
        )
        if ev_meta["status"] == "not_run" and hc_meta["status"] == "not_run":
            raw_exp = source_exp_for(exp)
            has_raw = any((RAW / raw_exp / "eventcam").glob("*.*")) or any(
                (RAW / raw_exp / "handcam").glob("*.*")
            )
            status = "not_run" if has_raw else "no_media"
    elif ev_meta["status"] != "completed" or hc_meta["status"] != "completed":
        status = "partial"

    stages["4_eventcam_handcam"] = {
        "camera": "EventCam + HandCam",
        "folder": ["eventcam/", "handcam/"],
        "steps": [
            "EventCam — items on table / front area.",
            "HandCam — close-up labels and seals.",
        ],
        "status": status,
        "run": {
            "eventcam": ev_meta,
            "handcam": hc_meta,
            "eventcam_schema": eventcam_report_schema(ev_schema)
            if ev_meta["status"] in {"completed", "partial"}
            else eventcam_report_schema(UNLOAD_NULL),
            "handcam_schema": hc_schema
            if hc_meta["status"] in {"completed", "partial"}
            else UNLOAD_NULL,
            "elapsed_s": stage4_elapsed,
        },
        "schema_result": {
            "item_count": combined_count,
            "data_logger_num": combined_logger,
            "dry_ice_cold_dogs": combined_ice,
            "items": combined_items,
        },
    }

    wall = None
    launch_timing = RESULTS / exp / "launch_logs" / "timing.json"
    if launch_timing.is_file():
        payload = load_json(launch_timing)
        wall = payload.get("wall_elapsed_s")
        stage_times = payload.get("stages") or {}
        mapping = {
            "bodycam_backside": "1_bodycam_backside",
            "doccam": "2_doccam",
            "bodycam_interior": "3_bodycam_interior",
            "eventcam": "4_eventcam_handcam",
            "handcam": "4_eventcam_handcam",
        }
        # Prefer launch wall times for each camera process.
        for cam_name, stage_key in mapping.items():
            info = stage_times.get(cam_name) or {}
            elapsed = info.get("elapsed_s")
            if elapsed is None:
                continue
            run = stages[stage_key].setdefault("run", {})
            if stage_key != "4_eventcam_handcam":
                run["elapsed_s"] = elapsed
            elif cam_name == "eventcam":
                (run.setdefault("eventcam", {}))["elapsed_s"] = elapsed
            else:
                (run.setdefault("handcam", {}))["elapsed_s"] = elapsed
        if stages["4_eventcam_handcam"].get("run"):
            run4 = stages["4_eventcam_handcam"]["run"]
            ev_e = (run4.get("eventcam") or {}).get("elapsed_s")
            hc_e = (run4.get("handcam") or {}).get("elapsed_s")
            # Parallel cameras: stage time is the longer of the two, not the sum.
            vals = [v for v in (ev_e, hc_e) if v is not None]
            if vals:
                run4["elapsed_s"] = max(float(v) for v in vals)

    return {"stages": stages, "wall_elapsed_s": wall}


STAGE_ORDER = [
    ("1_bodycam_backside", "Stage 1 — BodyCam backside"),
    ("2_doccam", "Stage 2 — DocCam (documents)"),
    ("3_bodycam_interior", "Stage 3 — BodyCam interior"),
    ("4_eventcam_handcam", "Stage 4 — EventCam + HandCam (unload)"),
]


def _append_frame_previews(
    lines: list[str],
    exp: str,
    camera: str,
    sample_frames: list[dict],
    thumbs_dir: Path,
) -> None:
    import html as html_lib

    if not sample_frames:
        return
    heading = "Relevant frame" if len(sample_frames) == 1 else "Relevant frames"
    lines.append("")
    lines.append(f"#### {heading} (low-res)")
    lines.append("")
    for fr in sample_frames:
        frame_path = fr.get("frame")
        if not frame_path:
            continue
        name = Path(frame_path).name
        label = f"frame_{fr.get('frame_index')}" if fr.get("frame_index") else name
        # Source is already a dumped frame under outputs — copy/resize from that path.
        src = Path(frame_path)
        thumb_name = f"{camera}__{_safe_stem(name)}.jpg"
        dest = thumbs_dir / thumb_name
        if src.is_file() and (not dest.is_file()):
            write_lowres_thumb(src, dest)
        extra = ""
        if fr.get("vehicle_number"):
            extra = f" — vehicle_number={fr.get('vehicle_number')}"
        elif fr.get("vehicle_cleanliness_score"):
            extra = f" — cleanliness={fr.get('vehicle_cleanliness_score')}"
        caption = f"{label} ({name}){extra}"
        lines.append('<div class="frame-preview">')
        if dest.is_file():
            lines.append(
                f'<img src="summary_thumbs/{html_lib.escape(thumb_name)}" '
                f'alt="{html_lib.escape(label)}"/>'
            )
        lines.append(f'<p class="frame-caption">{html_lib.escape(caption)}</p>')
        lines.append("</div>")
        lines.append("")


def write_md(exp: str, data: dict) -> Path:
    lines: list[str] = []
    a = lines.append
    stages = data["stages"]
    thumbs_dir = RESULTS / exp / "summary_thumbs"
    if thumbs_dir.exists():
        shutil.rmtree(thumbs_dir)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    a("# Automation report")
    a("")
    a(f"Experiment: `{exp}`")
    a("")
    a("Stage-by-stage results following the README scanning plan.")
    a("")
    a("## Stages")
    a("")
    a("| Step | Status | Images / frames |")
    a("| --- | --- | --- |")
    for key, heading in STAGE_ORDER:
        st = stages[key]
        run = st.get("run") or {}
        count = run.get("frame_count")
        if count is None:
            count = run.get("image_count")
        if key == "4_eventcam_handcam":
            ev_n = (run.get("eventcam") or {}).get("image_count") or 0
            hc_n = (run.get("handcam") or {}).get("image_count") or 0
            count = ev_n + hc_n
        a(
            f"| {heading} | `{st.get('status')}` | "
            f"{count if count is not None else '—'} |"
        )
    a("")

    for key, heading in STAGE_ORDER:
        st = stages[key]
        folder = st["folder"]
        folder_s = (
            f"`{folder}`"
            if isinstance(folder, str)
            else ", ".join(f"`{f}`" for f in folder)
        )
        run = st.get("run") or {}
        # Keep the stage heading with the images that belong to it.
        a('<div class="stage-lead" markdown="1">')
        a("")
        a(f"## {heading}")
        a("")
        a(f"- **Camera:** {st['camera']}")
        a(f"- **Folder:** {folder_s}")
        a(f"- **Status:** `{st['status']}`")
        a("")
        # Images sit directly under the related stage / camera heading.
        if key in {"1_bodycam_backside", "3_bodycam_interior"}:
            camera = "bodycam_backside" if key.startswith("1_") else "bodycam_interior"
            _append_frame_previews(
                lines,
                exp,
                camera,
                run.get("sample_frames") or [],
                thumbs_dir,
            )
            a("</div>")
            a("")
        elif key == "2_doccam":
            per_image = run.get("per_image") or []
            grid_items: list[tuple[str, str]] = []
            for row in per_image:
                thumb = _doccam_annotated_thumb(exp, row, thumbs_dir)
                if thumb:
                    grid_items.append(thumb)
            if grid_items:
                a("#### DocCam images")
                a("")
                _append_image_grid(lines, grid_items, cols=2)
            a("</div>")
            a("")
        elif key == "4_eventcam_handcam":
            ev = run.get("eventcam") or {}
            hc = run.get("handcam") or {}
            event_entries = ev.get("report_image_entries") or ev.get("image_entries") or []
            a("## EventCam images")
            a("")
            if event_entries:
                first = event_entries[0]
                first_name = first.get("image") or first.get("json") or ""
                lines.extend(md_named_image(exp, "eventcam", first_name, thumbs_dir))
            else:
                a("- _(none)_")
                a("")
            a("</div>")
            a("")
            for entry in event_entries[1:]:
                name = entry.get("image") or entry.get("json") or ""
                lines.extend(md_named_image(exp, "eventcam", name, thumbs_dir))
            a("## EventCam schema")
            a("")
            a("```json")
            a(dumps(eventcam_report_schema(run.get("eventcam_schema") or UNLOAD_NULL)))
            a("```")
            a("")
            hand_entries = hc.get("image_entries") or []
            a('<div class="stage-lead" markdown="1">')
            a("")
            a("## HandCam schema")
            a("")
            if hand_entries:
                first_hand = hand_entries[0]
                first_hand_name = first_hand.get("image") or first_hand.get("json") or ""
                lines.extend(
                    md_named_image(
                        exp,
                        "handcam",
                        first_hand_name,
                        thumbs_dir,
                        preview_class="frame-preview handcam",
                    )
                )
            else:
                a("- _(none)_")
                a("")
            a("</div>")
            a("")
            if hand_entries:
                a("```json")
                a(dumps(hand_entries[0].get("schema") or UNLOAD_NULL))
                a("```")
                a("")
            for entry in hand_entries[1:]:
                name = entry.get("image") or entry.get("json") or ""
                lines.extend(
                    md_named_image(
                        exp,
                        "handcam",
                        name,
                        thumbs_dir,
                        preview_class="frame-preview handcam",
                    )
                )
                a("```json")
                a(dumps(entry.get("schema") or UNLOAD_NULL))
                a("```")
                a("")
        a("### Steps (from README)")
        a("")
        for i, step in enumerate(st["steps"], 1):
            a(f"{i}. {step}")
        a("")
        a("### Run notes")
        a("")
        if key in {"1_bodycam_backside", "3_bodycam_interior"} and run.get(
            "frame_count"
        ) is not None:
            a(
                f"- Frames processed: **{run['frame_count']}** @ "
                f"`{run.get('sample_fps')}` FPS"
            )
            a("")
            if key == "1_bodycam_backside":
                a("#### BodyCam backside result")
            else:
                a("#### BodyCam interior result")
            a("")
            a("```json")
            a(dumps(st.get("schema_result") or {}))
            a("```")
        elif key == "2_doccam":
            if run.get("image_count") is not None:
                a(f"- Images processed: **{run['image_count']}**")
            if run.get("note"):
                a(f"- {run['note']}")
            per_image = run.get("per_image") or []
            if per_image:
                a("")
                a("#### Per-image DocCam values (bboxes dropped)")
                a("")
                for row in per_image:
                    name = row.get("image") or ""
                    a(f"- `{name}`")
                    a("")
                    a("```json")
                    a(dumps(row.get("fields") or DOC_NULL))
                    a("```")
                    a("")
            elif run.get("images"):
                a("")
                a("#### Images")
                a("")
                for name in run["images"]:
                    a(f"- `{name}`")
                    a("")
        elif key == "4_eventcam_handcam":
            ev = run.get("eventcam") or {}
            hc = run.get("handcam") or {}
            a(
                f"- EventCam: `{ev.get('status')}` — images: {ev.get('image_count', 0)}"
            )
            a(
                f"- HandCam: `{hc.get('status')}` — images: {hc.get('image_count', 0)}"
            )
        else:
            if run.get("note"):
                a(f"- {run['note']}")
            else:
                a(f"- Status: `{run.get('status', st['status'])}`")
        a("")

    out = RESULTS / exp / f"{exp}_summary_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_strip_absolute_paths("\n".join(lines) + "\n"), encoding="utf-8")
    return out


def _pdf_cell(value: Any) -> str:
    import html as html_lib

    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return html_lib.escape(str(value))
    text = str(value).strip()
    if not text or text.lower() in {"null", "none"}:
        return "—"
    return html_lib.escape(text)


def _pdf_kv_table(rows: list[tuple[str, Any]], caption: str | None = None) -> str:
    import html as html_lib

    parts: list[str] = ['<div class="kv-block">']
    if caption:
        parts.append(f'<div class="kv-caption">{html_lib.escape(caption)}</div>')
    parts.append('<table class="kv-table">')
    parts.append("<thead><tr><th>Key</th><th>Value</th></tr></thead><tbody>")
    for key, value in rows:
        parts.append(
            "<tr>"
            f"<td class='k'>{html_lib.escape(str(key))}</td>"
            f"<td class='v'>{_pdf_cell(value)}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></div>")
    return "\n".join(parts)


def _pdf_json_to_tables(obj: Any) -> str:
    """Render schema JSON as clean Key/Value HTML tables for PDF."""
    if isinstance(obj, dict):
        scalar_rows: list[tuple[str, Any]] = []
        nested_html: list[str] = []

        for key, value in obj.items():
            if isinstance(value, dict):
                nested_rows = [(k, v) for k, v in value.items()]
                nested_html.append(_pdf_kv_table(nested_rows, caption=str(key)))
            elif isinstance(value, list):
                if not value:
                    scalar_rows.append((key, "[]"))
                elif all(isinstance(x, dict) for x in value):
                    for i, item in enumerate(value, 1):
                        item_scalars: list[tuple[str, Any]] = []
                        item_nested: list[str] = []
                        for ik, iv in item.items():
                            if isinstance(iv, dict):
                                item_nested.append(
                                    _pdf_kv_table(
                                        [(k, v) for k, v in iv.items()],
                                        caption=f"{key}[{i}].{ik}",
                                    )
                                )
                            else:
                                item_scalars.append((ik, iv))
                        if item_scalars:
                            nested_html.append(
                                _pdf_kv_table(item_scalars, caption=f"{key}[{i}]")
                            )
                        nested_html.extend(item_nested)
                else:
                    scalar_rows.append((key, ", ".join(str(x) for x in value)))
            else:
                scalar_rows.append((key, value))

        parts: list[str] = []
        if scalar_rows:
            parts.append(_pdf_kv_table(scalar_rows))
        parts.extend(nested_html)
        return "\n".join(parts) if parts else _pdf_kv_table([])

    if isinstance(obj, list):
        return _pdf_json_to_tables({"items": obj})

    return _pdf_kv_table([("value", obj)])


def _replace_json_fences_with_tables(md_text: str) -> str:
    """Swap ```json ... ``` blocks for HTML tables (PDF-friendly)."""
    pattern = re.compile(r"```json\s*([\s\S]*?)```", re.MULTILINE)

    def _sub(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return match.group(0)
        return "\n" + _pdf_json_to_tables(obj) + "\n"

    return pattern.sub(_sub, md_text)


def write_pdf(md_path: Path) -> Path:
    """Convert a summary markdown report to PDF (embeds local thumbs).

    JSON schema dumps are rendered as Key/Value tables instead of code blocks.
    Header and footer follow the Aliment site branding from https://aliment.co/.
    """
    try:
        import markdown
        from weasyprint import HTML
    except ImportError as exc:
        raise SystemExit(
            "PDF export requires: pip install markdown weasyprint\n"
            f"Import error: {exc}"
        ) from exc

    text = _replace_json_fences_with_tables(
        _strip_absolute_paths(md_path.read_text(encoding="utf-8"))
    )
    body = markdown.markdown(
        text,
        extensions=["fenced_code", "tables", "sane_lists", "md_in_html"],
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Automation report</title>
<style>
  @import url("https://fonts.googleapis.com/css2?family=Inter+Tight:ital,wght@0,400;0,500;0,700;1,400;1,700&family=Hanken+Grotesk:ital,wght@0,700;1,700&family=IBM+Plex+Mono:wght@400;500&display=swap");
  @page {{
    size: A4;
    margin: 24mm 12mm 30mm 12mm;
    @top-center {{
      content: element(report-header);
      width: 100%;
    }}
    @bottom-center {{
      content: element(report-footer);
      width: 100%;
    }}
  }}
  html, body, * {{
    -webkit-user-select: text;
    user-select: text;
  }}
  body {{
    font-family: "Inter Tight", "DejaVu Sans", sans-serif;
    font-size: 10.5pt;
    line-height: 1.4;
    color: #1a1a1a;
    margin: 0;
  }}
  .brand {{
    font-family: "Hanken Grotesk", "DejaVu Sans", sans-serif;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1;
    color: #F7F4EF;
  }}
  .brand .al {{
    font-style: italic;
    color: #C8963E;
  }}
  .brand .dot {{ color: #C8963E; }}
  .report-header {{
    position: running(report-header);
    background: #080808;
    color: #F2F2EF;
    padding: 8px 12mm 7px 12mm;
    border-bottom: 2px solid #C8963E;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .report-header .brand {{ font-size: 18pt; }}
  .report-header .header-meta {{
    font-family: "IBM Plex Mono", "DejaVu Sans Mono", monospace;
    font-size: 8pt;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #C7C7C7;
  }}
  .report-footer {{
    position: running(report-footer);
    background: #080808;
    color: #F2F2EF;
    padding: 7px 12mm 8px 12mm;
    border-top: 2px solid #C8963E;
  }}
  .report-footer .footer-top {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 10px;
  }}
  .report-footer .brand {{ font-size: 13pt; }}
  .report-footer .contact {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px 12px;
    align-items: baseline;
    font-size: 8pt;
    color: #F2F2EF;
  }}
  .report-footer .contact .label {{
    font-family: "IBM Plex Mono", "DejaVu Sans Mono", monospace;
    font-size: 7pt;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #939390;
  }}
  .report-footer .contact .muted {{ color: #A9A9A7; }}
  .report-footer .legal {{
    margin-top: 5px;
    padding-top: 4px;
    border-top: 1px solid #292929;
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-family: "IBM Plex Mono", "DejaVu Sans Mono", monospace;
    font-size: 7pt;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #939390;
  }}
  .report-footer .page-num::after {{
    content: "Page " counter(page) " / " counter(pages);
  }}
  h1 {{
    font-size: 22pt;
    font-weight: 500;
    letter-spacing: -0.04em;
    margin: 0 0 8px 0;
    color: #080808;
  }}
  h2 {{
    font-size: 13.5pt;
    font-weight: 600;
    margin: 1.15em 0 0.45em 0;
    padding-bottom: 0.22em;
    border-bottom: 1px solid #C8963E;
    color: #080808;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 11.5pt;
    margin: 0.9em 0 0.35em 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h4, h5 {{
    font-size: 10.5pt;
    margin: 0.7em 0 0.3em 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  .stage-lead {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  p {{ margin: 0.35em 0; }}
  code, pre {{ font-family: "IBM Plex Mono", "DejaVu Sans Mono", monospace; font-size: 8.5pt; }}
  code {{
    background: #f4f1ea;
    padding: 0 3px;
  }}
  pre {{
    background: #f6f4ef;
    padding: 8px;
    white-space: pre-wrap;
    word-break: break-word;
    border-left: 3px solid #C8963E;
  }}
  img {{
    display: block;
    max-width: 100%;
    max-height: 145mm;
    width: auto;
    height: auto;
    margin: 6px auto 10px auto;
    border: 1px solid #e4e0d8;
  }}
  .frame-preview {{
    text-align: center;
    margin: 10px 0 16px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .frame-preview img {{
    display: block;
    max-width: 92%;
    max-height: 145mm;
    width: auto;
    height: auto;
    margin: 0 auto 6px auto;
  }}
  .frame-preview.handcam img {{
    max-width: 92%;
    max-height: 195mm;
  }}
  .kv-block, table.kv-table {{
    width: 100%;
  }}
  .kv-block {{
    text-align: left;
  }}
  .frame-preview .frame-caption,
  .image-grid .frame-caption {{
    text-align: center;
    font-size: 9.5pt;
    color: #333;
    margin: 0;
  }}
  table.image-grid {{
    width: 100%;
    border: none;
    margin: 8px auto 14px auto;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  table.image-grid tr,
  table.image-grid td {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  table.image-grid td {{
    width: 50%;
    border: none;
    background: transparent;
    text-align: center;
    vertical-align: top;
    padding: 6px 8px;
  }}
  table.image-grid img {{
    display: block;
    max-width: 100%;
    max-height: 115mm;
    width: auto;
    height: auto;
    margin: 0 auto 6px auto;
  }}
  ul {{ padding-left: 1.2em; margin: 0.3em 0 0.7em 0; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 0.5em 0 0.9em 0;
    font-size: 9.5pt;
  }}
  th, td {{
    border: 1px solid #ddd6c8;
    padding: 6px 8px;
    vertical-align: top;
    text-align: left;
  }}
  th {{
    background: #080808;
    color: #F2F2EF;
    font-weight: 600;
  }}
  .kv-block {{ margin: 0.8em 0 1.1em 0; }}
  .kv-caption {{
    font-weight: 600;
    font-size: 10pt;
    margin: 0.4em 0 0.25em 0;
    color: #080808;
  }}
  table.kv-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.5pt;
    table-layout: fixed;
  }}
  table.kv-table th,
  table.kv-table td {{
    border: 1px solid #ddd6c8;
    padding: 5px 7px;
    vertical-align: top;
    word-wrap: break-word;
  }}
  table.kv-table th {{
    background: #080808;
    color: #F2F2EF;
    text-align: left;
    width: 32%;
  }}
  table.kv-table td.k {{
    width: 32%;
    font-weight: 600;
    background: #f7f4ee;
  }}
  table.kv-table td.v {{ width: 68%; }}
  table.image-grid,
  table.image-grid td {{
    border: none;
    background: transparent;
  }}
  table.image-grid td {{
    width: 50%;
    text-align: center;
    vertical-align: top;
  }}
  table.image-grid img {{
    display: block;
    margin-left: auto;
    margin-right: auto;
  }}
</style>
</head>
<body>
  <div class="report-header">
    <div class="brand"><span class="al">al</span>iment<span class="dot">.</span></div>
    <div class="header-meta">Automation report</div>
  </div>
  <div class="report-footer">
    <div class="footer-top">
      <div class="brand"><span class="al">al</span>iment<span class="dot">.</span></div>
      <div class="contact">
        <span class="label">Contact</span>
        <span>sanket@soaire.com</span>
        <span>+91 91582 02910</span>
        <span class="muted">Pune, India</span>
      </div>
    </div>
    <div class="legal">
      <span>© Aliment 2026</span>
      <span class="page-num"></span>
      <span>Intelligence shaped by reality.</span>
    </div>
  </div>
  <main>
{body}
  </main>
</body>
</html>"""
    pdf_path = md_path.with_suffix(".pdf")
    # Keep real PDF text objects so values can be selected and copied.
    HTML(string=html, base_url=str(md_path.parent.resolve())).write_pdf(
        str(pdf_path),
        pdf_tags=True,
        full_fonts=True,
    )
    return pdf_path


def _dump_copy_image(src: Path | None, dest_dir: Path) -> None:
    if src is None or not src.is_file():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest_dir / src.name)


def _dump_write_json(dest: Path, payload: Any) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(dumps(payload) + "\n", encoding="utf-8")


def dump_report_bundle(exp: str, data: dict) -> Path:
    """Write relevant extracted images and report JSONs into ``<result>_dump/``."""
    dump_root = RESULTS / f"{exp}_dump"
    if dump_root.exists():
        shutil.rmtree(dump_root)
    dump_root.mkdir(parents=True, exist_ok=True)
    stages = data.get("stages") or {}

    # BodyCam backside: frames whose plate matches the final extracted value.
    back_dir = dump_root / "bodycam_backside"
    back_stage = stages.get("1_bodycam_backside") or {}
    back_schema = back_stage.get("schema_result") or {}
    _dump_write_json(back_dir / "result.json", back_schema)
    final_plate = back_schema.get("vehicle_number")
    for summary_path in (RESULTS / exp / "bodycam_backside").glob("*/summary.json"):
        summary = load_json(summary_path)
        for frame in summary.get("frames") or []:
            plate = (frame.get("fields") or {}).get("vehicle_number")
            if plate == final_plate and not is_absent(plate):
                _dump_copy_image(Path(frame.get("frame") or ""), back_dir)

    # BodyCam interior: frames whose extracted values match the final summary.
    int_dir = dump_root / "bodycam_interior"
    int_stage = stages.get("3_bodycam_interior") or {}
    int_schema = int_stage.get("schema_result") or {}
    _dump_write_json(int_dir / "result.json", int_schema)
    for summary_path in (RESULTS / exp / "bodycam_interior").glob("*/summary.json"):
        summary = load_json(summary_path)
        for frame in summary.get("frames") or []:
            fields = frame.get("fields") or {}
            cleanliness = coerce_cleanliness(fields.get("vehicle_cleanliness_score"))
            final_clean = coerce_cleanliness(int_schema.get("vehicle_cleanliness_score"))
            if cleanliness == final_clean and not is_absent(cleanliness):
                _dump_copy_image(Path(frame.get("frame") or ""), int_dir)

    # DocCam: processed images that produced extracted field values.
    doc_dir = dump_root / "doccam"
    doc_stage = stages.get("2_doccam") or {}
    for row in (doc_stage.get("run") or {}).get("per_image") or []:
        fields = row.get("fields") or {}
        if not any(not is_absent(v) for v in fields.values()):
            continue
        name = row.get("image") or "doccam"
        _dump_write_json(doc_dir / f"{Path(name).stem}.json", fields)
        ann = row.get("annotated_image")
        src = Path(ann) if ann else None
        if src is None or not src.is_file():
            src = resolve_source_image(exp, "doccam", name)
        _dump_copy_image(src, doc_dir)

    # EventCam: frames/images whose item_count matches the final extracted count.
    ev_dir = dump_root / "eventcam"
    stage4 = stages.get("4_eventcam_handcam") or {}
    run4 = stage4.get("run") or {}
    ev_schema = eventcam_report_schema(run4.get("eventcam_schema") or UNLOAD_NULL)
    _dump_write_json(ev_dir / "result.json", ev_schema)
    final_count = ev_schema.get("item_count")
    ev_meta = run4.get("eventcam") or {}
    for entry in ev_meta.get("image_entries") or []:
        json_name = entry.get("json") or ""
        json_path = None
        for cand in (RESULTS / exp / "eventcam").rglob(json_name):
            json_path = cand
            break
        fields = {}
        if json_path and json_path.is_file():
            fields = (load_json(json_path).get("fields") or {})
        count = fields.get("item_count")
        if isinstance(final_count, int) and count != final_count:
            continue
        src = Path(entry.get("image_path") or "")
        if not src.is_file():
            src = resolve_source_image(exp, "eventcam", entry.get("image") or "")
        _dump_copy_image(src, ev_dir)

    # HandCam: images that produced extracted label / seal values.
    hc_dir = dump_root / "handcam"
    hc_schema = run4.get("handcam_schema") or UNLOAD_NULL
    _dump_write_json(hc_dir / "result.json", hc_schema)
    hc_meta = run4.get("handcam") or {}
    for entry in hc_meta.get("image_entries") or []:
        json_name = entry.get("json") or ""
        json_path = RESULTS / exp / "handcam" / json_name
        fields = {}
        if json_path.is_file():
            fields = load_json(json_path).get("fields") or {}
        items = fields.get("items") or []
        if not items and is_absent(fields.get("item_count")):
            continue
        src = Path(entry.get("image_path") or "")
        if not src.is_file():
            src = resolve_source_image(exp, "handcam", entry.get("image") or "")
        _dump_copy_image(src, hc_dir)

    return dump_root


def main() -> None:
    if sys.argv[1:]:
        exps = sys.argv[1:]
    else:
        stamped = sorted(
            p.name
            for p in RESULTS.iterdir()
            if p.is_dir() and p.name.startswith("exp_") and (p / "run.json").is_file()
        )
        exps = stamped or ["exp_1", "exp_2"]
    report = {
        "title": "Automation report",
        "experiments": {},
    }
    for exp in exps:
        data = build_exp(exp)
        report["experiments"][exp] = data
        md = write_md(exp, data)
        print(f"wrote {md}")
        pdf = write_pdf(md)
        print(f"wrote {pdf}")
        dump = dump_report_bundle(exp, data)
        print(f"wrote {dump}")
    combined = RESULTS / "experiment_summary_report.json"
    combined.write_text(dumps(report) + "\n", encoding="utf-8")
    print(f"wrote {combined}")


if __name__ == "__main__":
    main()

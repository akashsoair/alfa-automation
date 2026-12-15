#!/usr/bin/env python3
"""Regenerate per-experiment markdown summary reports from outputs/results.

When image filenames are mentioned, embed a low-res thumbnail beside the name.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RESULTS = ROOT / "outputs" / "results"
RAW = ROOT / "data" / "raw"

# Longest side for report thumbnails (keeps markdown light).
THUMB_MAX_SIDE = 480
THUMB_JPEG_QUALITY = 75

DOC_NULL = {
    "delivery_challan_num": None,
    "invoice_num": None,
    "purchase_order_num": None,
    "material_id": None,
    "material_qty": None,
    "manufacturer_name": None,
    "annex1_stamp": None,
}


def strip_doc_bboxes(fields: dict) -> dict:
    """Summary reports keep DocCam values only — drop bbox / bbox_norm."""
    out = {}
    for key in DOC_NULL:
        item = fields.get(key) if isinstance(fields, dict) else None
        if isinstance(item, dict):
            out[key] = item.get("value")
        else:
            out[key] = item
    return out


UNLOAD_NULL = {"item_count": None, "items": []}


def dumps(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def majority(values):
    vals = [v for v in values if v is not None and v != ""]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


def majority_bool(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem)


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
    raw_dir = RAW / exp / camera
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
    # Fuzzy: any file in raw/out whose stem matches.
    for folder in (raw_dir, out_dir):
        if not folder.is_dir():
            continue
        for p in folder.iterdir():
            if p.is_file() and p.stem == stem:
                return p
            if p.is_file() and p.stem == f"{stem}_annotated":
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


def md_named_image(exp: str, camera: str, name: str, thumbs_dir: Path) -> list[str]:
    """Markdown lines: filename + optional low-res preview."""
    display = Path(name).name
    lines = [f"- `{display}`"]
    rel = ensure_thumb(exp, camera, name, thumbs_dir)
    if rel:
        lines.append("")
        lines.append(f"![{display}]({rel})")
    lines.append("")
    return lines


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
        schema[k] = majority_bool(vals) if k in bool_keys else majority(vals)
    meta = {
        "status": "completed",
        "media": s.get("video"),
        "sample_fps": s.get("sample_fps"),
        "frame_count": s.get("frame_count"),
        # A few representative frames for the report (first / mid / last).
        "sample_frames": [],
    }
    if frames:
        idxs = sorted({0, len(frames) // 2, len(frames) - 1})
        for i in idxs:
            fr = frames[i]
            meta["sample_frames"].append(
                {
                    "frame_index": fr.get("frame_index"),
                    "frame": fr.get("frame"),
                    "timestamp_s": fr.get("timestamp_s"),
                }
            )
    return schema, meta


def collect_unload(folder: Path) -> tuple[dict, dict]:
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    items = []
    image_entries: list[dict] = []
    for p in files:
        d = load_json(p)
        fields = d.get("fields") or {}
        src_image = d.get("image") or ""
        display_name = Path(src_image).name if src_image else p.name
        image_entries.append(
            {
                "json": p.name,
                "image": display_name,
                "image_path": src_image or None,
            }
        )
        for it in fields.get("items") or []:
            label_details = it.get("label_details")
            labels_desc = it.get("labels_desc")
            # Legacy runs stored free-text in label_details.
            if labels_desc is None and isinstance(label_details, str):
                labels_desc = label_details
                label_details = None
            items.append(
                {
                    "seal_integrity": it.get("seal_integrity"),
                    "labels_desc": labels_desc,
                    "label_details": label_details
                    if isinstance(label_details, dict)
                    else None,
                }
            )

    counts = []
    for p in files:
        c = (load_json(p).get("fields") or {}).get("item_count")
        if isinstance(c, int):
            counts.append(c)
    schema = {
        "item_count": max(counts) if counts else (len(items) if items else None),
        "items": items,
    }
    meta = {
        "status": "completed" if files else "not_run",
        "image_count": len(files),
        "images": [e["image"] for e in image_entries],
        "image_entries": image_entries,
    }
    return schema, meta


def collect_doccam(exp: str) -> tuple[dict, dict]:
    out_dir = RESULTS / exp / "doccam"
    aggregate = out_dir / "doccam.json"
    # Prefer per-image JSONs (<stem>.json), skip aggregate + unrelated files.
    per_image_files = sorted(
        p
        for p in out_dir.glob("*.json")
        if p.name != "doccam.json" and not p.name.endswith("_annotated.json")
    )

    def _row_from_doc(d: dict) -> dict:
        return {
            "image": Path(d.get("image", "")).name,
            "image_path": d.get("image"),
            "annotated_image": d.get("annotated_image"),
            "fields": strip_doc_bboxes(d.get("fields") or {}),
        }

    if per_image_files:
        rows = [load_json(p) for p in per_image_files]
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
        meta = {
            "status": "completed",
            "image_count": len(rows),
            "images": [Path(r.get("image", p.name)).name for r, p in zip(rows, per_image_files)],
            "per_image": [_row_from_doc(r) for r in rows],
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


    raw_imgs = list((RAW / exp / "doccam").glob("*"))
    raw_imgs = [p for p in raw_imgs if p.is_file() and p.name != ".gitkeep"]
    if raw_imgs:
        return DOC_NULL, {
            "status": "not_run",
            "note": f"Media present ({len(raw_imgs)} images) but DocCam not executed.",
        }
    return DOC_NULL, {
        "status": "no_media",
        "note": f"No images under data/raw/{exp}/doccam/",
    }


def build_exp(exp: str) -> dict:
    stages: dict = {}

    # Stage 1 backside
    back_summaries = list((RESULTS / exp / "bodycam_backside").glob("*/summary.json"))
    if back_summaries:
        s = load_json(back_summaries[0])
        plates = [(f.get("fields") or {}).get("vehicle_number") for f in s.get("frames") or []]
        # Prefer a frame that actually read a plate for the preview, else first.
        sample_frames = []
        frames = s.get("frames") or []
        plate_frame = next(
            (
                f
                for f in frames
                if (f.get("fields") or {}).get("vehicle_number")
            ),
            None,
        )
        if plate_frame:
            sample_frames.append(plate_frame)
        if frames:
            sample_frames.append(frames[0])
        # de-dupe by frame path
        seen = set()
        unique_samples = []
        for f in sample_frames:
            key = f.get("frame")
            if key in seen:
                continue
            seen.add(key)
            unique_samples.append(
                {
                    "frame_index": f.get("frame_index"),
                    "frame": f.get("frame"),
                    "timestamp_s": f.get("timestamp_s"),
                    "vehicle_number": (f.get("fields") or {}).get("vehicle_number"),
                }
            )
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
                    (str(k) if k is not None else "null"): v
                    for k, v in Counter(plates).items()
                },
                "sample_frames": unique_samples,
            },
            "schema_result": {"vehicle_number": majority(plates)},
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
            if not list((RAW / exp / "bodycam_backside").glob("*"))
            else "not_run",
            "run": {
                "status": "no_media"
                if not any((RAW / exp / "bodycam_backside").glob("*.*"))
                else "not_run"
            },
            "schema_result": {"vehicle_number": None},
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
            "schema_result": {
                "vehicle_number": None,
                "vehicle_cleanliness_score": None,
                "raw_material_spillage": None,
                "wet_floor": None,
                "foreign_item_present": None,
                "foreign_item_present_desc": None,
                "insects_infestation": None,
                "insect_droppings": None,
                "wall_ceiling_holes": None,
                "wall_ceiling_light_gaps": None,
            },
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
    status = "completed"
    if ev_meta["status"] != "completed" and hc_meta["status"] != "completed":
        status = (
            "not_run"
            if (ev_meta["status"] == "not_run" or hc_meta["status"] == "not_run")
            else "no_media"
        )
        if ev_meta["status"] == "not_run" and hc_meta["status"] == "not_run":
            has_raw = any((RAW / exp / "eventcam").glob("*.*")) or any(
                (RAW / exp / "handcam").glob("*.*")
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
            "eventcam_schema": ev_schema
            if ev_meta["status"] == "completed"
            else UNLOAD_NULL,
            "handcam_schema": hc_schema
            if hc_meta["status"] == "completed"
            else UNLOAD_NULL,
        },
        "schema_result": {
            "item_count": combined_count,
            "items": combined_items,
        },
    }

    return {"stages": stages}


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
    if not sample_frames:
        return
    lines.append("")
    lines.append("#### Sample frames (low-res)")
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
        lines.append(f"- `{label}` (`{name}`)" + (
            f" — vehicle_number=`{fr.get('vehicle_number')}`"
            if fr.get("vehicle_number")
            else ""
        ))
        if dest.is_file():
            lines.append("")
            lines.append(f"![{label}](summary_thumbs/{thumb_name})")
        lines.append("")


def write_md(exp: str, data: dict) -> Path:
    lines: list[str] = []
    a = lines.append
    stages = data["stages"]
    thumbs_dir = RESULTS / exp / "summary_thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    a(f"# AlfaAutomation summary report — `{exp}`")
    a("")
    a("Stage-by-stage results following the README scanning plan.")
    a("Each stage embeds the README schema JSON.")
    a("Image names include a low-res preview (`summary_thumbs/`, max side "
      f"{THUMB_MAX_SIDE}px).")
    a("")

    for key, heading in STAGE_ORDER:
        st = stages[key]
        folder = st["folder"]
        folder_s = (
            f"`{folder}`"
            if isinstance(folder, str)
            else ", ".join(f"`{f}`" for f in folder)
        )
        a(f"## {heading}")
        a("")
        a(f"- **Camera:** {st['camera']}")
        a(f"- **Folder:** {folder_s}")
        a(f"- **Status:** `{st['status']}`")
        a("")
        a("### Steps (from README)")
        a("")
        for i, step in enumerate(st["steps"], 1):
            a(f"{i}. {step}")
        a("")
        run = st.get("run") or {}
        a("### Run notes")
        a("")
        if key in {"1_bodycam_backside", "3_bodycam_interior"} and run.get(
            "frame_count"
        ) is not None:
            a(
                f"- Frames processed: **{run['frame_count']}** @ "
                f"`{run.get('sample_fps')}` FPS"
            )
            if run.get("media"):
                a(f"- Media: `{run['media']}`")
            if key == "1_bodycam_backside" and run.get("vehicle_number_counts"):
                a(
                    "- Plate value counts: "
                    f"`{json.dumps(run['vehicle_number_counts'], ensure_ascii=False)}`"
                )
            camera = "bodycam_backside" if key.startswith("1_") else "bodycam_interior"
            _append_frame_previews(
                lines,
                exp,
                camera,
                run.get("sample_frames") or [],
                thumbs_dir,
            )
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
                    # Only attach annotated overlay thumbs (not raw images).
                    ann = row.get("annotated_image")
                    if not ann:
                        # Fallback: conventional annotated path next to results.
                        stem = Path(name).stem
                        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                            cand = RESULTS / exp / "doccam" / f"{stem}_annotated{ext}"
                            if cand.is_file():
                                ann = str(cand)
                                break
                    if ann and Path(ann).is_file():
                        thumb_name = f"doccam__{_safe_stem(Path(ann).name)}.jpg"
                        dest = thumbs_dir / thumb_name
                        if not dest.is_file():
                            write_lowres_thumb(Path(ann), dest)
                        if dest.is_file():
                            a(f"![{Path(ann).name}](summary_thumbs/{thumb_name})")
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
            a(f"- EventCam: `{ev.get('status')}` — images: {ev.get('image_count', 0)}")
            a("")
            a("##### EventCam images")
            a("")
            for entry in ev.get("image_entries") or []:
                name = entry.get("image") or entry.get("json") or ""
                lines.extend(md_named_image(exp, "eventcam", name, thumbs_dir))
            if not (ev.get("image_entries") or ev.get("images")):
                a("- _(none)_")
                a("")

            a(f"- HandCam: `{hc.get('status')}` — images: {hc.get('image_count', 0)}")
            a("")
            a("##### HandCam images")
            a("")
            for entry in hc.get("image_entries") or []:
                name = entry.get("image") or entry.get("json") or ""
                lines.extend(md_named_image(exp, "handcam", name, thumbs_dir))
            if not (hc.get("image_entries") or hc.get("images")):
                a("- _(none)_")
                a("")

            a("#### EventCam schema")
            a("")
            a("```json")
            a(dumps(run.get("eventcam_schema") or UNLOAD_NULL))
            a("```")
            a("")
            a("#### HandCam schema")
            a("")
            a("```json")
            a(dumps(run.get("handcam_schema") or UNLOAD_NULL))
            a("```")
        else:
            if run.get("note"):
                a(f"- {run['note']}")
            else:
                a(f"- Status: `{run.get('status', st['status'])}`")
        a("")
        a("### Schema result (README JSON)")
        a("")
        a("```json")
        a(dumps(st["schema_result"]))
        a("```")
        a("")

    out = RESULTS / exp / f"{exp}_summary_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    """
    try:
        import markdown
        from weasyprint import HTML
    except ImportError as exc:
        raise SystemExit(
            "PDF export requires: pip install markdown weasyprint\n"
            f"Import error: {exc}"
        ) from exc

    text = _replace_json_fences_with_tables(md_path.read_text(encoding="utf-8"))
    body = markdown.markdown(
        text,
        extensions=["fenced_code", "tables", "sane_lists"],
    )
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<title>{md_path.stem}</title>
<style>
  @page {{ size: A4; margin: 16mm; }}
  body {{
    font-family: DejaVu Sans, sans-serif;
    font-size: 11pt;
    line-height: 1.35;
    color: #111;
  }}
  h1 {{ font-size: 18pt; margin-top: 0; }}
  h2 {{
    font-size: 14pt;
    margin-top: 1.2em;
    border-bottom: 1px solid #ccc;
    padding-bottom: 0.2em;
  }}
  h3, h4, h5 {{ font-size: 12pt; }}
  code, pre {{ font-family: DejaVu Sans Mono, monospace; font-size: 9pt; }}
  pre {{
    background: #f6f6f6;
    padding: 8px;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  img {{ max-width: 100%; height: auto; margin: 6px 0; }}
  ul {{ padding-left: 1.2em; }}
  .kv-block {{ margin: 0.8em 0 1.1em 0; }}
  .kv-caption {{
    font-weight: 600;
    font-size: 10.5pt;
    margin: 0.4em 0 0.25em 0;
  }}
  table.kv-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.5pt;
    table-layout: fixed;
  }}
  table.kv-table th,
  table.kv-table td {{
    border: 1px solid #ccc;
    padding: 5px 7px;
    vertical-align: top;
    word-wrap: break-word;
  }}
  table.kv-table th {{
    background: #f0f0f0;
    text-align: left;
    width: 32%;
  }}
  table.kv-table td.k {{
    width: 32%;
    font-weight: 600;
    background: #fafafa;
  }}
  table.kv-table td.v {{ width: 68%; }}
</style>
</head>
<body>
{body}
</body>
</html>"""
    pdf_path = md_path.with_suffix(".pdf")
    HTML(string=html, base_url=str(md_path.parent.resolve())).write_pdf(str(pdf_path))
    return pdf_path


def main() -> None:
    exps = sys.argv[1:] or ["exp_1", "exp_2"]
    report = {
        "title": "AlfaAutomation experiment summary report",
        "experiments": {},
    }
    for exp in exps:
        data = build_exp(exp)
        report["experiments"][exp] = data
        md = write_md(exp, data)
        print(f"wrote {md}")
        pdf = write_pdf(md)
        print(f"wrote {pdf}")
    combined = RESULTS / "experiment_summary_report.json"
    combined.write_text(dumps(report) + "\n", encoding="utf-8")
    print(f"wrote {combined}")


if __name__ == "__main__":
    main()

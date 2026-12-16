"""HandCam — extract seal + label fields from handcam close-up images via VLM."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2

from alfa_automation.utils.config import camera_vlm_config, load_config, repo_root
from alfa_automation.utils.frames import list_frame_groups
from alfa_automation.utils.progress import StageProgress
from alfa_automation.utils.results import prepare_result_run, resolve_result_id
from alfa_automation.utils.timing import elapsed_s, start_timer
from alfa_automation.utils.vlm_client import VlmClient
from alfa_automation.vision.field_values import (
    ABSENT,
    coerce_container_condition,
    coerce_dry_ice,
    coerce_qr_code,
    coerce_seal_integrity,
    decode_qr_code,
    fill_absent,
    is_absent,
)

# Schema keys from README.md / WIP Scanning Flows checklist — unload
HANDCAM_TOP_FIELDS = ("item_count", "data_logger_num", "dry_ice_cold_dogs", "items")
ITEM_FIELDS = (
    "qr_code",
    "seal_integrity",
    "container_condition",
    "labels_desc",
    "label_details",
)
LABEL_DETAIL_FIELDS = (
    "company_name",
    "company_address",
    "material_type",
    "status",
    "material_code",
    "material_name",
    "batch_no",
    "container",
    "mfg_date",
    "exp_date",
    "retest_date",
    "net_qty",
    "total_qty",
    "manufacturer",
    "supplier",
    "po_no",
    "invoice_no",
    "received_on",
    "challan_no",
    "coa_ref",
    "storage_condition",
)

IMAGE_GLOBS = (
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.webp",
    "*.bmp",
    "*.JPG",
    "*.JPEG",
    "*.PNG",
    "*.WEBP",
    "*.BMP",
)

SYSTEM_PROMPT = (
    "You are a careful package inspection extractor for inbound unload HandCam "
    "close-ups (labels and seals). Extract the label only from the single box "
    "with the largest visible area. Leave every other box. Inspect that whole "
    "package, including corners, edges, flaps, and cardboard, not only the "
    "printed label. Always return one JSON object with every required key "
    "present. No markdown fences, no commentary, no extra keys."
)

USER_PROMPT = """Look at this HandCam close-up image of a package label and/or seal.

Extract the label only from the single box / package that has the largest
visible area in this image. Leave every other box. Do not create an items[]
entry for any smaller, cropped, background, or partially visible package,
even if part of its label is readable. Do not copy label text from another
box onto the selected box. items must contain at most one object.

Before deciding seal_integrity and container_condition, inspect the whole
visible package: corners, edges, flaps, tape, and cardboard. A clean printed
label does not mean the box is intact. The example values below are only a
JSON shape; do not copy INTACT or OK unless the package itself is undamaged.

Extract the unload inspection fields below. Every key must appear — never omit a key.

Return exactly:
{
  "item_count": "ABSENT",
  "data_logger_num": "ABSENT",
  "dry_ice_cold_dogs": "ABSENT",
  "items": [
    {
      "qr_code": "ABSENT",
      "seal_integrity": "ABSENT",
      "container_condition": "ABSENT",
      "labels_desc": "ABSENT",
      "label_details": {
        "company_name": "ABSENT",
        "company_address": "ABSENT",
        "material_type": "ABSENT",
        "status": "ABSENT",
        "material_code": "ABSENT",
        "material_name": "ABSENT",
        "batch_no": "ABSENT",
        "container": "ABSENT",
        "mfg_date": "ABSENT",
        "exp_date": "ABSENT",
        "retest_date": "ABSENT",
        "net_qty": "ABSENT",
        "total_qty": "ABSENT",
        "manufacturer": "ABSENT",
        "supplier": "ABSENT",
        "po_no": "ABSENT",
        "invoice_no": "ABSENT",
        "received_on": "ABSENT",
        "challan_no": "ABSENT",
        "coa_ref": "ABSENT",
        "storage_condition": "ABSENT"
      }
    }
  ]
}

Rules:
- item_count: 1 if the largest-visible box is present, else 0. Never count
  the other boxes. Use "ABSENT" only if it is unclear whether any box is
  present.
- data_logger_num: data logger number if a cold-chain logger is visible in
  this close-up. MUST be "NA" when the goods are clearly not cold-chain. Else
  "ABSENT" if not visible.
- dry_ice_cold_dogs: MUST be exactly "PRESENT", "ABSENT", or "NA".
  Use "PRESENT" / "ABSENT" only for cold-chain unloads. Use "NA" when not
  cold-chain. "ABSENT" only if cold-chain status is unclear.
- items: exactly one object for the box with the largest visible area.
  Skip every other package.
  - qr_code: decoded 2D barcode / QR payload if a code is found and readable.
    If no QR / barcode is found or it cannot be read, MUST be "ABSENT".
  - seal_integrity: package / seal condition. MUST be exactly "INTACT" or
    "DAMAGED". Use "DAMAGED" if the seal or pack is torn, open, broken,
    crushed, split, missing, or tampered, including a torn or crushed box
    corner or edge. Use "INTACT" only after checking the corners and edges
    and finding no such damage. A readable label is not enough for INTACT.
  - container_condition: MUST use only these tokens: "OK", "DAMAGE", "LEAK",
    "WET", "DIRTY". Use "DAMAGE" if the box / bag / drum is torn, crushed,
    dented, split, or has a damaged corner or edge. Use "OK" only when none
    of the defects are visible. If several defects apply, join them with
    comma+space in this order: "DAMAGE, LEAK, WET, DIRTY".
  - labels_desc: free-text readable label dump / summary as ONE string
    (all key printed lines you can read). "ABSENT" if unreadable / absent.
  - label_details: structured parse of the same label. Always include every
    key below; use "ABSENT" when missing. Do not invent values.
    Put batch, dates, and quantity only here — do not repeat them as extra
    item keys.
      company_name, company_address, material_type (e.g. RAW MATERIAL),
      status (e.g. QUARANTINE), material_code, material_name, batch_no,
      container (e.g. 01/40), mfg_date, exp_date, retest_date, net_qty,
      total_qty, manufacturer, supplier, po_no, invoice_no, received_on,
      challan_no, coa_ref, storage_condition.
- Do not invent values. Unreadable / absent → "ABSENT".
- If no box is visible, use item_count: 0 and items: [].
"""

def _parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    candidates = [text]
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        candidates.append(match.group(0))
    # Prefer the largest balanced {...} block when the model adds chatter.
    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : i + 1])
                start = None

    errors: list[str] = []
    for cand in candidates:
        for attempt in (cand, re.sub(r",\s*}", "}", re.sub(r",\s*]", "]", cand))):
            try:
                data = json.loads(attempt)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError as exc:
                errors.append(str(exc))
    raise ValueError(
        f"No JSON object in VLM output: {text[:400]!r} ({'; '.join(errors[:2])})"
    )


def _coerce_value(raw: Any, *, keep_na: bool = False) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return _coerce_value(raw.get("value"), keep_na=keep_na)
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none"}:
        return None
    if text.lower() in {"n/a", "na"}:
        return "NA" if keep_na else None
    return text


def _coerce_int(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na"}:
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def _empty_label_details() -> dict[str, Any]:
    return {key: ABSENT for key in LABEL_DETAIL_FIELDS}


def normalize_label_details(raw: Any, labels_desc: str | None) -> dict[str, Any]:
    """Always return every LABEL_DETAIL_FIELDS key; ABSENT when missing."""
    out = _empty_label_details()
    if isinstance(raw, str):
        # Legacy free-text label_details → keep structured ABSENT; caller puts
        # the string into labels_desc.
        return out
    if not isinstance(raw, dict):
        return out
    for key in LABEL_DETAIL_FIELDS:
        value = _coerce_value(raw.get(key))
        out[key] = ABSENT if is_absent(value) else value
    return out


def _item_readability_score(item: dict[str, Any]) -> tuple[int, int]:
    """Prefer the item with more readable label fields when several boxes remain."""
    details = item.get("label_details") if isinstance(item.get("label_details"), dict) else {}
    readable_details = sum(
        1 for key in LABEL_DETAIL_FIELDS if not is_absent(details.get(key))
    )
    readable_top = sum(
        1
        for key in ("qr_code", "labels_desc")
        if not is_absent(item.get(key))
    )
    return (readable_details + readable_top, readable_details)


def keep_max_visible_item(fields: dict[str, Any]) -> dict[str, Any]:
    """Keep only one HandCam item: the box with the largest visible area."""
    items = [it for it in (fields.get("items") or []) if isinstance(it, dict)]
    if len(items) > 1:
        items = [max(items, key=_item_readability_score)]
    fields["items"] = items
    fields["item_count"] = 1 if items else 0
    return fields


def normalize_handcam_result(raw: dict[str, Any]) -> dict[str, Any]:
    """Always return unload checklist keys plus structured HandCam label parse."""
    items_raw = raw.get("items", [])
    items: list[dict[str, Any]] = []
    if isinstance(items_raw, dict):
        items_raw = [items_raw]
    if isinstance(items_raw, list):
        for entry in items_raw:
            if not isinstance(entry, dict):
                continue
            # New field labels_desc; fall back to legacy string label_details.
            labels_desc = _coerce_value(entry.get("labels_desc"))
            label_details_raw = entry.get("label_details")
            if labels_desc is None and isinstance(label_details_raw, str):
                labels_desc = _coerce_value(label_details_raw)
            details = normalize_label_details(label_details_raw, labels_desc)
            # Legacy HandCam JSON stored batch/dates/qty on the item as well.
            # Keep those values only inside label_details.
            if is_absent(details.get("batch_no")):
                details["batch_no"] = (
                    _coerce_value(entry.get("batch_num") or entry.get("batch_no"))
                    or ABSENT
                )
            if is_absent(details.get("mfg_date")):
                details["mfg_date"] = _coerce_value(entry.get("mfg_date")) or ABSENT
            if is_absent(details.get("exp_date")):
                details["exp_date"] = (
                    _coerce_value(entry.get("exp_retest_date") or entry.get("exp_date"))
                    or ABSENT
                )
            if is_absent(details.get("net_qty")):
                details["net_qty"] = _coerce_value(entry.get("net_qty")) or ABSENT
            items.append(
                fill_absent(
                    {
                        "qr_code": coerce_qr_code(entry.get("qr_code")),
                        "seal_integrity": coerce_seal_integrity(
                            entry.get("seal_integrity")
                        ),
                        "container_condition": coerce_container_condition(
                            entry.get("container_condition")
                        ),
                        "labels_desc": labels_desc,
                        "label_details": details,
                    }
                )
            )

    item_count = _coerce_int(raw.get("item_count"))
    if item_count is None:
        item_count = len(items) if items else None
    elif item_count < 0:
        item_count = None

    return keep_max_visible_item(
        fill_absent(
            {
                "item_count": item_count,
                "data_logger_num": _coerce_value(raw.get("data_logger_num"), keep_na=True),
                "dry_ice_cold_dogs": coerce_dry_ice(raw.get("dry_ice_cold_dogs")),
                "items": items,
            }
        )
    )


class HandCam:
    """Extract README HandCam seal/label schema from one image or an experiment."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
        vlm: VlmClient | None = None,
    ):
        self.config = config if config is not None else load_config(config_path)
        cam = self.config.get("cameras", {}).get("handcam", {})
        self.folder_name = cam.get("folder", "handcam")
        self.raw_root = Path(self.config.get("paths", {}).get("raw_root", "data/raw"))
        out_root = self.config.get("paths", {}).get("outputs_root", "outputs/results")
        self.outputs_root = Path(out_root)

        if vlm is not None:
            self.vlm = vlm
        else:
            self.vlm = VlmClient(camera_vlm_config(self.config, "handcam"))

    def _abs(self, path: Path) -> Path:
        return path if path.is_absolute() else repo_root() / path

    def exp_dir(self, exp_name: str) -> Path:
        return self._abs(self.raw_root) / exp_name / self.folder_name

    def list_images(self, exp_name: str) -> list[Path]:
        folder = self.exp_dir(exp_name)
        if not folder.is_dir():
            raise FileNotFoundError(f"HandCam folder not found: {folder}")
        images: list[Path] = []
        for pattern in IMAGE_GLOBS:
            images.extend(folder.glob(pattern))
        top_level = sorted({p.resolve() for p in images if p.is_file()})
        if top_level:
            return top_level
        # No stills: use nested dumped frames such as frames_1fps/<video>/.
        nested: list[Path] = []
        for _stem, group in list_frame_groups(folder):
            nested.extend(group)
        return sorted({p.resolve() for p in nested if p.is_file()})

    def _result_dir(self, exp_name: str) -> Path:
        dest = self._abs(self.outputs_root) / resolve_result_id() / "handcam"
        dest.mkdir(parents=True, exist_ok=True)
        return dest

    def extract(
        self,
        image_path: str | Path,
        *,
        exp_name: str | None = None,
        save_json: bool = True,
    ) -> dict[str, Any]:
        """
        Hit the VLM on one HandCam image.

        Returns:
          {
            "image": <path>,
            "image_size": {"width": W, "height": H},
            "fields": {
              "item_count": int|null,
              "data_logger_num": str|null,
              "dry_ice_cold_dogs": str|null,
              "items": [
                {
                  "qr_code": ...,
                  "seal_integrity": ...,
                  "container_condition": ...,
                  "labels_desc": ...,
                  "label_details": { ... structured fields ... }
                },
                ...
              ]
            },
            "json": <path or null>
          }
        """
        path = Path(image_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"Failed to read image: {path}")
        height, width = image_bgr.shape[:2]

        t0 = start_timer()
        text = self.vlm.generate_text(
            prompt=USER_PROMPT,
            image_paths=[path],
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=int(
                getattr(self.vlm, "defaults", {}).get("max_new_tokens", 2048)
            ),
            temperature=0.0,
        )

        fields = normalize_handcam_result(_parse_json_object(text))
        decoded_qr = decode_qr_code(path)
        for item in fields.get("items") or []:
            if decoded_qr:
                item["qr_code"] = decoded_qr
            else:
                item["qr_code"] = coerce_qr_code(item.get("qr_code"))
            item["seal_integrity"] = coerce_seal_integrity(item.get("seal_integrity"))
        fields = fill_absent(keep_max_visible_item(fields))

        result: dict[str, Any] = {
            "image": str(path),
            "image_size": {"width": width, "height": height},
            "fields": fields,
            "elapsed_s": elapsed_s(t0),
            "json": None,
        }

        if save_json and exp_name:
            dest = self._result_dir(exp_name) / f"{path.stem}.json"
            dest.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            result["json"] = str(dest.resolve())

        return result

    def run_exp(self, exp_name: str, save_json: bool = True) -> list[dict[str, Any]]:
        """Process every image under data/raw/<exp_name>/handcam/.

        Writes one JSON per image:
          outputs/results/<exp>/handcam/<image_stem>.json
        """
        t0 = start_timer()
        results: list[dict[str, Any]] = []
        result_dir = self._result_dir(exp_name) if save_json else None
        images = self.list_images(exp_name)
        progress = StageProgress(len(images), desc="handcam")
        try:
            for image in images:
                existing = (result_dir / f"{image.stem}.json") if result_dir else None
                if existing is not None and existing.is_file():
                    try:
                        cached = json.loads(existing.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        cached = None
                    if isinstance(cached, dict) and cached.get("fields"):
                        cached["fields"] = normalize_handcam_result(cached["fields"])
                        existing.write_text(
                            json.dumps(cached, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        cached["json"] = str(existing.resolve())
                        results.append(cached)
                        progress.update(current=image.name)
                        continue
                results.append(
                    self.extract(image, exp_name=exp_name, save_json=save_json)
                )
                progress.update(current=image.name)
            progress.close()
        except Exception:
            progress.close(status="failed")
            raise
        if save_json:
            timing = {
                "stage": "handcam",
                "elapsed_s": elapsed_s(t0),
                "image_count": len(results),
                "images": [
                    {
                        "image": Path(r.get("image") or "").name,
                        "elapsed_s": r.get("elapsed_s"),
                    }
                    for r in results
                ],
            }
            dest = self._result_dir(exp_name) / "timing.json"
            dest.write_text(
                json.dumps(timing, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Run HandCam VLM extraction (seal + labels_desc + structured "
            "label_details); one JSON per image."
        )
    )

    parser.add_argument(
        "--exp",
        required=True,
        help="Experiment name under data/raw/ (e.g. exp_1)",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Optional single image path (skips folder scan)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional config JSON path (default: configs/default.json)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional directory for per-image JSON (default: outputs/results/<result_id>/handcam)",
    )
    parser.add_argument(
        "--result",
        default=None,
        help="Result folder name under outputs/results/ (default: <exp>_YYYYMMDD_HHMMSS)",
    )
    args = parser.parse_args()

    result_id = prepare_result_run(args.exp, args.result, config=load_config(args.config) if args.config else None)
    print(f"result_id: {result_id}")
    cam = HandCam(config_path=args.config)
    if args.out_dir:
        # Redirect result dir by temporarily overriding outputs_root layout.
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def _result_dir(_exp_name: str) -> Path:
            return out_dir

        cam._result_dir = _result_dir  # type: ignore[method-assign]

    if args.image:
        payload: Any = cam.extract(args.image, exp_name=args.exp, save_json=True)
    else:
        payload = cam.run_exp(args.exp, save_json=True)

    text = json.dumps(payload, indent=2, ensure_ascii=False)
    print(text)


if __name__ == "__main__":
    main()

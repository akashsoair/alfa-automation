"""DocCam — extract document fields + bboxes from doccam images via VLM."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from alfa_automation.utils.config import load_config, repo_root
from alfa_automation.utils.vlm_client import VlmClient

# Schema keys from README.md — DocCam scanning schema
DOC_FIELDS = (
    "delivery_challan_num",
    "invoice_num",
    "purchase_order_num",
    "material_id",
    "material_qty",
    "manufacturer_name",
    "annex1_stamp",
)

# Distinct BGR colors for overlays
FIELD_COLORS = {
    "delivery_challan_num": (255, 128, 0),
    "invoice_num": (0, 200, 0),
    "purchase_order_num": (0, 165, 255),
    "material_id": (255, 0, 255),
    "material_qty": (255, 255, 0),
    "manufacturer_name": (0, 255, 255),
    "annex1_stamp": (0, 0, 255),
}

SYSTEM_PROMPT = (
    "You are a careful document OCR + grounding extractor for inbound truck "
    "paperwork. Always return one JSON object with every required key present. "
    "No markdown fences, no commentary, no extra keys."
)

USER_PROMPT = """Read this document image carefully (invoice / delivery challan / PO).
Extract ALL fields below. Every key must appear in the JSON — never omit a key.

For each field return an object with:
- "value": extracted text, or null if missing / unreadable
- "bbox": [x1, y1, x2, y2] in normalized coordinates from 0 to 1000
  relative to the full image (x right, y down). x1<x2, y1<y2.
  bbox must tightly cover the region where that value (or stamp) appears.
  If value is null, set bbox to null.

Return exactly:
{
  "delivery_challan_num": {"value": null, "bbox": null},
  "invoice_num": {"value": null, "bbox": null},
  "purchase_order_num": {"value": null, "bbox": null},
  "material_id": {"value": null, "bbox": null},
  "material_qty": {"value": null, "bbox": null},
  "manufacturer_name": {"value": null, "bbox": null},
  "annex1_stamp": {"value": null, "bbox": null}
}

Field mapping rules:
- invoice_num: Invoice No / Bill No / Tax Invoice number (e.g. VEC-…).
- delivery_challan_num: Delivery Challan / DC / Challan No. If the title is
  "Tax Invoice cum Delivery Challan" (or similar) and there is no separate DC
  number, copy the same value as invoice_num and use the same bbox.
- purchase_order_num: Purchase Order / PO No / Buyer's Order No. Also check
  Remarks / Order / Reference lines (e.g. "Order (#15454)" → "15454").
- material_id: primary product / material / item / SKU / part / HSN or product
  code from the line items.
- material_qty: total quantity from the items table (number + unit if written).
- manufacturer_name: seller / supplier / manufacturer company name in the header
  (not the Bill To / buyer).
- annex1_stamp: whenever any rubber stamp / seal is visible (Annex-1, company,
  authorized signatory), describe it briefly and bbox the stamp region.
  Example value: "blue circular stamp: Vishal Peripherals". If no stamp, value
  and bbox are null.

Always include every key. Unreadable / absent fields → value: null, bbox: null.
Read printed text accurately; do not invent values. Bboxes must be on the page.
"""

IMAGE_GLOBS = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.JPG", "*.JPEG", "*.PNG")


def _parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"No JSON object in VLM output: {text[:300]!r}")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("VLM JSON was not an object")
    return data


def _as_bbox(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        for key in ("bbox", "bbox_2d", "box"):
            if key in raw:
                return _as_bbox(raw[key])
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    x1, y1, x2, y2 = vals
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _norm_to_pixels(
    bbox_norm: list[float], width: int, height: int
) -> list[int]:
    """Map Qwen-style 0–1000 (or already-pixel) box to integer pixel xyxy."""
    x1, y1, x2, y2 = bbox_norm
    # Heuristic: if any coord > 1000 or box spans near image size in absolute
    # units larger than 1000, treat as pixels; else treat as 0–1000 norm.
    if max(bbox_norm) <= 1000.0 + 1e-6:
        px = [
            int(round(x1 / 1000.0 * width)),
            int(round(y1 / 1000.0 * height)),
            int(round(x2 / 1000.0 * width)),
            int(round(y2 / 1000.0 * height)),
        ]
    else:
        px = [int(round(v)) for v in bbox_norm]
    px[0] = max(0, min(width - 1, px[0]))
    px[2] = max(0, min(width - 1, px[2]))
    px[1] = max(0, min(height - 1, px[1]))
    px[3] = max(0, min(height - 1, px[3]))
    if px[2] < px[0]:
        px[0], px[2] = px[2], px[0]
    if px[3] < px[1]:
        px[1], px[3] = px[3], px[1]
    return px


def _coerce_value(raw: Any) -> str | None:
    """Missing / empty / null → None; otherwise stripped string."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na"}:
        return None
    return text


def normalize_doc_result(
    raw: dict[str, Any], width: int, height: int
) -> dict[str, dict[str, Any]]:
    """Always return every DOC_FIELDS key; use null when not extracted."""
    out: dict[str, dict[str, Any]] = {}
    for key in DOC_FIELDS:
        item = raw.get(key, None)
        if isinstance(item, str):
            value = _coerce_value(item)
            bbox_raw = None
        elif isinstance(item, dict):
            value = _coerce_value(item.get("value"))
            bbox_raw = item.get("bbox", item.get("bbox_2d"))
        else:
            # Missing key or unexpected type → still emit the field as null
            value = None
            bbox_raw = None

        bbox_norm = _as_bbox(bbox_raw)
        bbox_px: list[int] | None
        if value is None:
            bbox_norm = None
            bbox_px = None
        elif bbox_norm is None:
            bbox_px = None
        else:
            if max(bbox_norm) <= max(width, height) and max(bbox_norm) > 1000:
                bbox_px = _norm_to_pixels(bbox_norm, width, height)
                bbox_norm = [
                    round(bbox_px[0] / width * 1000.0, 2),
                    round(bbox_px[1] / height * 1000.0, 2),
                    round(bbox_px[2] / width * 1000.0, 2),
                    round(bbox_px[3] / height * 1000.0, 2),
                ]
            else:
                bbox_px = _norm_to_pixels(bbox_norm, width, height)
                bbox_norm = [round(v, 2) for v in bbox_norm]

        out[key] = {
            "value": value,
            "bbox": bbox_px,
            "bbox_norm": bbox_norm,
        }
    return out


def draw_field_boxes(
    image_bgr: np.ndarray, fields: dict[str, dict[str, Any]]
) -> np.ndarray:
    """Draw labeled bboxes onto a copy of the original image."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(w, h) / 600)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(w, h) / 1400.0)

    for key, item in fields.items():
        bbox = item.get("bbox")
        value = item.get("value")
        if not bbox or value is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = FIELD_COLORS.get(key, (0, 255, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{key}: {value}"
        if len(label) > 60:
            label = label[:57] + "..."
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(
            canvas,
            (x1, ty - th - 4),
            (x1 + tw + 4, ty + baseline),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 2, ty - 2),
            font,
            font_scale,
            (0, 0, 0),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas


# Local OpenAI-compatible VLM defaults (overridable via cameras.doccam.vlm).
DEFAULT_LOCAL_VLM = {
    "base_url": "http://127.0.0.1:8000",
    "api_style": "openai_chat",
    "chat_path": "/v1/chat/completions",
    "docs_url": "http://127.0.0.1:8000/docs",
    "model": "Qwen3-VL-32B-Instruct",
    "timeout_s": 300,
    "max_new_tokens": 2048,
    "max_side": 1024,
    "temperature": 0.0,
    "top_p": 1.0,
}


def _merge_vlm_cfg(base: dict, overlay: dict) -> dict:
    out = dict(base)
    out.update(overlay)
    return out


class DocCam:
    """Extract plan.md DocCam fields + bboxes from one image or an experiment."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
        vlm: VlmClient | None = None,
    ):
        self.config = config if config is not None else load_config(config_path)
        cam = self.config.get("cameras", {}).get("doccam", {})
        self.folder_name = cam.get("folder", "doccam")
        self.raw_root = Path(self.config.get("paths", {}).get("raw_root", "data/raw"))
        out_root = self.config.get("paths", {}).get("outputs_root", "outputs/results")
        self.outputs_root = Path(out_root)

        if vlm is not None:
            self.vlm = vlm
        else:
            global_vlm = dict(self.config.get("vlm", {}))
            camera_vlm = dict(cam.get("vlm", {}))
            if camera_vlm:
                vlm_cfg = _merge_vlm_cfg(global_vlm, camera_vlm)
            elif str(global_vlm.get("api_style", "")).lower() in {
                "openai_chat",
                "chat",
                "openai",
            }:
                vlm_cfg = global_vlm
            else:
                # Prefer local chat API for DocCam when no camera override is set.
                vlm_cfg = dict(DEFAULT_LOCAL_VLM)
            self.vlm = VlmClient(vlm_cfg)

    def exp_doccam_dir(self, exp_name: str) -> Path:
        root = self.raw_root if self.raw_root.is_absolute() else repo_root() / self.raw_root
        return root / exp_name / self.folder_name

    def list_images(self, exp_name: str) -> list[Path]:
        folder = self.exp_doccam_dir(exp_name)
        if not folder.is_dir():
            raise FileNotFoundError(f"DocCam folder not found: {folder}")
        images: list[Path] = []
        for pattern in IMAGE_GLOBS:
            images.extend(folder.glob(pattern))
        return sorted({p.resolve() for p in images if p.is_file()})

    def _result_dir(self, exp_name: str | None = None) -> Path:
        out_root = (
            self.outputs_root
            if self.outputs_root.is_absolute()
            else repo_root() / self.outputs_root
        )
        dest_dir = out_root / exp_name / "doccam" if exp_name else out_root / "doccam"
        dest_dir.mkdir(parents=True, exist_ok=True)
        return dest_dir

    def _annotated_path(self, image_path: Path, exp_name: str | None = None) -> Path:
        return self._result_dir(exp_name) / (
            f"{image_path.stem}_annotated{image_path.suffix}"
        )

    def _json_path(self, image_path: Path, exp_name: str | None = None) -> Path:
        return self._result_dir(exp_name) / f"{image_path.stem}.json"

    def extract(
        self,
        image_path: str | Path,
        *,
        exp_name: str | None = None,
        save_annotated: bool = True,
        save_json: bool = True,
        annotated_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Hit the VLM on one document image.

        Writes one JSON per image when ``save_json`` and ``exp_name`` are set:
          outputs/results/<exp>/doccam/<stem>.json

        Returns:
          {
            "image": <path>,
            "annotated_image": <path or null>,
            "json": <path or null>,
            "image_size": {"width": W, "height": H},
            "fields": {
              "<key>": {"value": str, "bbox": [x1,y1,x2,y2]|null, "bbox_norm": ...}
            }
          }
        """
        path = Path(image_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"Failed to read image: {path}")
        height, width = image_bgr.shape[:2]

        text = self.vlm.generate_text(
            prompt=USER_PROMPT,
            image_paths=[path],
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=int(
                getattr(self.vlm, "defaults", {}).get("max_new_tokens", 2048)
            ),
            temperature=0.0,
            max_side=int(getattr(self.vlm, "defaults", {}).get("max_side", 1024)),
        )
        fields = normalize_doc_result(_parse_json_object(text), width, height)

        annotated_out: str | None = None
        if save_annotated:
            dest = Path(annotated_path) if annotated_path else self._annotated_path(
                path, exp_name=exp_name
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            drawn = draw_field_boxes(image_bgr, fields)
            if not cv2.imwrite(str(dest), drawn):
                raise RuntimeError(f"Failed to write annotated image: {dest}")
            annotated_out = str(dest.resolve())

        result: dict[str, Any] = {
            "image": str(path),
            "annotated_image": annotated_out,
            "image_size": {"width": width, "height": height},
            "fields": fields,
            "json": None,
        }

        if save_json and exp_name:
            json_dest = self._json_path(path, exp_name=exp_name)
            json_dest.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            result["json"] = str(json_dest.resolve())

        return result

    def run_exp(
        self,
        exp_name: str,
        save_annotated: bool = True,
        save_json: bool = True,
    ) -> list[dict[str, Any]]:
        """Process every image under data/raw/<exp_name>/doccam/.

        Writes one JSON per image under outputs/results/<exp>/doccam/<stem>.json
        """
        results: list[dict[str, Any]] = []
        for image in self.list_images(exp_name):
            results.append(
                self.extract(
                    image,
                    exp_name=exp_name,
                    save_annotated=save_annotated,
                    save_json=save_json,
                )
            )
        return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run DocCam VLM extraction (+ bbox overlays) for an experiment."
    )
    parser.add_argument(
        "--exp",
        required=True,
        help="Experiment name under data/raw/ (e.g. exp_name)",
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
        "--out",
        default=None,
        help="Optional aggregate JSON path (per-image JSONs are always written)",
    )
    parser.add_argument(
        "--no-draw",
        action="store_true",
        help="Skip writing annotated images",
    )
    args = parser.parse_args()

    cam = DocCam(config_path=args.config)
    if args.image:
        payload: Any = cam.extract(
            args.image,
            exp_name=args.exp,
            save_annotated=not args.no_draw,
            save_json=True,
        )
    else:
        payload = cam.run_exp(
            args.exp,
            save_annotated=not args.no_draw,
            save_json=True,
        )

    text = json.dumps(payload, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

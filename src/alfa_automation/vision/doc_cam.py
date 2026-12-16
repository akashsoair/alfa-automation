"""DocCam — extract document fields + bboxes from doccam images via VLM."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from alfa_automation.utils.config import camera_vlm_config, load_config, repo_root
from alfa_automation.utils.progress import StageProgress
from alfa_automation.utils.results import prepare_result_run, resolve_result_id
from alfa_automation.utils.timing import elapsed_s, start_timer
from alfa_automation.utils.vlm_client import VlmClient
from alfa_automation.vision.field_values import (
    ABSENT,
    coerce_annex1_sign,
    coerce_received,
    fill_absent,
    is_absent,
)

# Schema keys from README.md / WIP Scanning Flows checklist — DocCam
DOC_FIELDS = (
    "gate_entry_num",
    "delivery_challan_num",
    "delivery_challan_date",
    "invoice_num",
    "invoice_date",
    "purchase_order_num",
    "purchase_order_date",
    "supplier_name",
    "material_id",
    "material_description",
    "material_qty",
    "manufacturer_name",
    "coa_received",
    "coa_batch_num",
    "coa_mfg_date",
    "coa_exp_retest_date",
    "msds_received",
    "annex1_received_by_sign",
    "annex1_received_date",
    "annex1_stamp",
)

# Fields that may legitimately be "NA" rather than null.
DOC_NA_FIELDS = {"msds_received"}

# Distinct BGR colors for overlays
FIELD_COLORS = {
    "gate_entry_num": (180, 80, 255),
    "delivery_challan_num": (255, 128, 0),
    "delivery_challan_date": (200, 100, 0),
    "invoice_num": (0, 200, 0),
    "invoice_date": (0, 140, 0),
    "purchase_order_num": (0, 165, 255),
    "purchase_order_date": (0, 120, 200),
    "supplier_name": (255, 80, 80),
    "material_id": (255, 0, 255),
    "material_description": (200, 0, 200),
    "material_qty": (255, 255, 0),
    "manufacturer_name": (0, 255, 255),
    "coa_received": (128, 255, 128),
    "coa_batch_num": (80, 200, 80),
    "coa_mfg_date": (40, 160, 40),
    "coa_exp_retest_date": (20, 120, 20),
    "msds_received": (0, 128, 255),
    "annex1_received_by_sign": (80, 80, 255),
    "annex1_received_date": (40, 40, 200),
    "annex1_stamp": (0, 0, 255),
}


def _doc_json_template() -> str:
    inner = ",\n".join(
        f'  "{key}": {{"value": "ABSENT", "bbox": null}}' for key in DOC_FIELDS
    )
    return "{\n" + inner + "\n}"


SYSTEM_PROMPT = (
    "You are a careful document OCR + grounding extractor for inbound truck "
    "paperwork. Always return one JSON object with every required key present. "
    "No markdown fences, no commentary, no extra keys."
)

USER_PROMPT = f"""Read this document image carefully (invoice / delivery challan /
PO / gate pass / CoA / MSDS / Annex-1 receiving form).
Extract ALL fields below. Every key must appear in the JSON — never omit a key.

For each field return an object with:
- "value": extracted text, or "ABSENT" if missing / unreadable
- "bbox": [x1, y1, x2, y2] in normalized coordinates from 0 to 1000
  relative to the full image (x right, y down). x1<x2, y1<y2.
  bbox must tightly cover the region where that value (or stamp / sign) appears.
  If value is "ABSENT", set bbox to null. If value is "NA", bbox may be null.

Return exactly:
{_doc_json_template()}

Field mapping rules:
- gate_entry_num: Gate Entry No. from a gate pass, if given on this page.
- delivery_challan_num: Delivery Challan / DC / Challan No. If the title is
  "Tax Invoice cum Delivery Challan" (or similar) and there is no separate DC
  number, copy the same value as invoice_num and use the same bbox.
- delivery_challan_date: date printed for the delivery challan / DC.
- invoice_num: Invoice No / Bill No / Tax Invoice number (e.g. VEC-…).
- invoice_date: invoice / bill date.
- purchase_order_num: Purchase Order / PO No / Buyer's Order No. Also check
  Remarks / Order / Reference lines (e.g. "Order (#15454)" → "15454").
- purchase_order_date: PO / Buyer's Order date if printed.
- supplier_name: supplier / seller / vendor company name (not Bill To / buyer).
- material_id: primary product / material / item / SKU / part / HSN or product
  code from the line items.
- material_description: material / product description / name on the line items.
- material_qty: DC / invoice quantity from the items table (number + unit if written).
- manufacturer_name: manufacturer company name if stated; if only the seller is
  shown and it is the manufacturer, use that name.
- coa_received: MUST be exactly "RECEIVED" or "NOT RECEIVED".
  Use "RECEIVED" only if a Certificate of Analysis / CoA is present on this
  page or clearly attached. Use "NOT RECEIVED" if this paperwork has no CoA.
- coa_batch_num / coa_mfg_date / coa_exp_retest_date: batch, mfg date, and
  Exp/Retest date as printed on the CoA. Only if coa_received is "RECEIVED";
  else "ABSENT".
- msds_received: MUST be exactly "RECEIVED", "NOT RECEIVED", or "NA".
  Use "NA" when the material is clearly not hazardous (MSDS not applicable).
- annex1_received_by_sign: MUST be "SIGNED" or "NOT SIGNED" for the Annex-1
  "Received By" box. If the signer name is readable, you may use that name
  instead of "SIGNED".
- annex1_received_date: date written/stamped in the Annex-1 received stamp area.
- annex1_stamp: whenever any rubber stamp / seal is visible (Annex-1, company,
  authorized signatory), describe it briefly and bbox the stamp region.
  Example value: "blue circular stamp: Vishal Peripherals". If no stamp, value
  and bbox are null.

Always include every key. Unreadable / absent fields → value: "ABSENT", bbox: null.
Read printed text accurately; do not invent values. Bboxes must be on the page.
"""

IMAGE_GLOBS = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.JPG", "*.JPEG", "*.PNG")
PDF_GLOBS = ("*.pdf", "*.PDF")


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


def _coerce_value(raw: Any, *, keep_na: bool = False) -> str | None:
    """Missing / empty / null → None; otherwise stripped string."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none"}:
        return None
    if text.lower() in {"n/a", "na"}:
        return "NA" if keep_na else None
    return text


def normalize_doc_result(
    raw: dict[str, Any], width: int, height: int
) -> dict[str, dict[str, Any]]:
    """Always return every DOC_FIELDS key; use null when not extracted."""
    out: dict[str, dict[str, Any]] = {}
    for key in DOC_FIELDS:
        item = raw.get(key, None)
        keep_na = key in DOC_NA_FIELDS
        if isinstance(item, str):
            value = _coerce_value(item, keep_na=keep_na)
            bbox_raw = None
        elif isinstance(item, dict):
            value = _coerce_value(item.get("value"), keep_na=keep_na)
            bbox_raw = item.get("bbox", item.get("bbox_2d"))
        else:
            # Missing key or unexpected type → still emit the field as null
            value = None
            bbox_raw = None

        if key == "coa_received":
            value = coerce_received(value)
        elif key == "msds_received":
            value = coerce_received(value, allow_na=True)
        elif key == "annex1_received_by_sign":
            value = coerce_annex1_sign(value)
        elif value is None:
            value = ABSENT

        bbox_norm = _as_bbox(bbox_raw)
        bbox_px: list[int] | None
        if is_absent(value):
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
            "value": value if value is not None else ABSENT,
            "bbox": bbox_px,
            "bbox_norm": bbox_norm,
        }
    return fill_absent(out)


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
        if not bbox or is_absent(value):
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
            self.vlm = VlmClient(camera_vlm_config(self.config, "doccam"))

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

    def list_pdfs(self, exp_name: str) -> list[Path]:
        folder = self.exp_doccam_dir(exp_name)
        if not folder.is_dir():
            raise FileNotFoundError(f"DocCam folder not found: {folder}")
        pdfs: list[Path] = []
        for pattern in PDF_GLOBS:
            pdfs.extend(folder.glob(pattern))
        return sorted({p.resolve() for p in pdfs if p.is_file()})

    def rasterize_pdf(self, pdf_path: Path, exp_name: str | None = None) -> list[Path]:
        """Convert PDF pages to JPEG under the DocCam result dir."""
        import subprocess

        pdf_path = Path(pdf_path).resolve()
        pages_dir = self._result_dir(exp_name) / "_pdf_pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = pdf_path.stem.replace(" ", "_")
        prefix = pages_dir / safe_stem
        # pdftoppm writes <prefix>-1.jpg, <prefix>-2.jpg, ...
        cmd = [
            "pdftoppm",
            "-jpeg",
            "-r",
            "200",
            str(pdf_path),
            str(prefix),
        ]
        subprocess.run(cmd, check=True)
        pages = sorted(pages_dir.glob(f"{safe_stem}-*.jpg"))
        if not pages:
            raise RuntimeError(f"Failed to rasterize PDF: {pdf_path}")
        return pages

    def _result_dir(self, exp_name: str | None = None) -> Path:
        out_root = (
            self.outputs_root
            if self.outputs_root.is_absolute()
            else repo_root() / self.outputs_root
        )
        dest_dir = (
            out_root / resolve_result_id() / "doccam" if exp_name else out_root / "doccam"
        )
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

        # PDF: rasterize first page (use run_exp / extract_pdf for all pages).
        if path.suffix.lower() == ".pdf":
            pages = self.rasterize_pdf(path, exp_name=exp_name)
            return self.extract(
                pages[0],
                exp_name=exp_name,
                save_annotated=save_annotated,
                save_json=save_json,
                annotated_path=annotated_path,
            )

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
            max_side=int(getattr(self.vlm, "defaults", {}).get("max_side", 1024)),
        )
        fields = normalize_doc_result(_parse_json_object(text), width, height)
        image_elapsed = elapsed_s(t0)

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
            "elapsed_s": image_elapsed,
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
        t0 = start_timer()
        jobs: list[Path] = list(self.list_images(exp_name))
        for pdf in self.list_pdfs(exp_name):
            jobs.extend(self.rasterize_pdf(pdf, exp_name=exp_name))
        results: list[dict[str, Any]] = []
        progress = StageProgress(len(jobs), desc="doccam")
        try:
            for image in jobs:
                results.append(
                    self.extract(
                        image,
                        exp_name=exp_name,
                        save_annotated=save_annotated,
                        save_json=save_json,
                    )
                )
                progress.update(current=image.name)
            progress.close()
        except Exception:
            progress.close(status="failed")
            raise
        if save_json:
            timing = {
                "stage": "doccam",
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
    parser.add_argument(
        "--result",
        default=None,
        help="Result folder name under outputs/results/ (default: <exp>_YYYYMMDD_HHMMSS)",
    )
    args = parser.parse_args()

    result_id = prepare_result_run(args.exp, args.result, config=load_config(args.config) if args.config else None)
    print(f"result_id: {result_id}")
    cam = DocCam(config_path=args.config)
    if args.image:
        image_path = Path(args.image)
        if image_path.suffix.lower() == ".pdf":
            payload = []
            for page in cam.rasterize_pdf(image_path, exp_name=args.exp):
                payload.append(
                    cam.extract(
                        page,
                        exp_name=args.exp,
                        save_annotated=not args.no_draw,
                        save_json=True,
                    )
                )
        else:
            payload = cam.extract(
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

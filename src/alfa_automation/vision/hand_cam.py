"""HandCam — extract seal + label fields from handcam close-up images via VLM."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2

from alfa_automation.utils.config import load_config, repo_root
from alfa_automation.utils.vlm_client import VlmClient

# Schema keys from README.md — EventCam + HandCam unload schema
HANDCAM_TOP_FIELDS = ("item_count", "items")
ITEM_FIELDS = ("seal_integrity", "labels_desc", "label_details")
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
    "close-ups (labels and seals). Always return one JSON object with every "
    "required key present. No markdown fences, no commentary, no extra keys."
)

USER_PROMPT = """Look at this HandCam close-up image of a package label and/or seal.

Extract the unload inspection fields below. Every key must appear — never omit a key.

Return exactly:
{
  "item_count": null,
  "items": [
    {
      "seal_integrity": null,
      "labels_desc": null,
      "label_details": {
        "company_name": null,
        "company_address": null,
        "material_type": null,
        "status": null,
        "material_code": null,
        "material_name": null,
        "batch_no": null,
        "container": null,
        "mfg_date": null,
        "exp_date": null,
        "retest_date": null,
        "net_qty": null,
        "total_qty": null,
        "manufacturer": null,
        "supplier": null,
        "po_no": null,
        "invoice_no": null,
        "received_on": null,
        "challan_no": null,
        "coa_ref": null,
        "storage_condition": null
      }
    }
  ]
}

Rules:
- item_count: how many distinct packages / items are clearly visible in this
  close-up (usually 1 for HandCam). Use null if unclear.
- items: one object per visible item (length should match item_count when set).
  - seal_integrity: short status of the seal / tape / tamper evidence
    (e.g. "intact", "broken", "missing", "tampered"). null if no seal visible.
  - labels_desc: free-text readable label dump / summary as ONE string
    (all key printed lines you can read). null if unreadable / absent.
  - label_details: structured parse of the same label. Always include every
    key below; use null when missing. Do not invent values.
      company_name, company_address, material_type (e.g. RAW MATERIAL),
      status (e.g. QUARANTINE), material_code, material_name, batch_no,
      container (e.g. 01/40), mfg_date, exp_date, retest_date, net_qty,
      total_qty, manufacturer, supplier, po_no, invoice_no, received_on,
      challan_no, coa_ref, storage_condition.
- Do not invent values. Unreadable / absent → null.
- If nothing useful is visible, use item_count: 0 and items: [].
"""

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


def _coerce_value(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return _coerce_value(raw.get("value"))
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na"}:
        return None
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
    return {key: None for key in LABEL_DETAIL_FIELDS}


def normalize_label_details(raw: Any, labels_desc: str | None) -> dict[str, Any]:
    """Always return every LABEL_DETAIL_FIELDS key; null when missing."""
    out = _empty_label_details()
    if isinstance(raw, str):
        # Legacy free-text label_details → keep structured nulls; caller puts
        # the string into labels_desc.
        return out
    if not isinstance(raw, dict):
        return out
    for key in LABEL_DETAIL_FIELDS:
        out[key] = _coerce_value(raw.get(key))
    return out


def normalize_handcam_result(raw: dict[str, Any]) -> dict[str, Any]:
    """Always return item_count + items[{seal_integrity, labels_desc, label_details}]."""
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
            items.append(
                {
                    "seal_integrity": _coerce_value(entry.get("seal_integrity")),
                    "labels_desc": labels_desc,
                    "label_details": normalize_label_details(
                        label_details_raw, labels_desc
                    ),
                }
            )

    item_count = _coerce_int(raw.get("item_count"))
    if item_count is None:
        item_count = len(items) if items else None
    elif item_count < 0:
        item_count = None

    return {
        "item_count": item_count,
        "items": items,
    }


def _merge_vlm_cfg(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    out.update(overlay)
    return out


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
                vlm_cfg = dict(DEFAULT_LOCAL_VLM)
            self.vlm = VlmClient(vlm_cfg)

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
        return sorted({p.resolve() for p in images if p.is_file()})

    def _result_dir(self, exp_name: str) -> Path:
        dest = self._abs(self.outputs_root) / exp_name / "handcam"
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
              "items": [
                {
                  "seal_integrity": ...,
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

        result: dict[str, Any] = {
            "image": str(path),
            "image_size": {"width": width, "height": height},
            "fields": fields,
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
        results: list[dict[str, Any]] = []
        for image in self.list_images(exp_name):
            results.append(
                self.extract(image, exp_name=exp_name, save_json=save_json)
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
        help="Optional directory for per-image JSON (default: outputs/results/<exp>/handcam)",
    )
    args = parser.parse_args()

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

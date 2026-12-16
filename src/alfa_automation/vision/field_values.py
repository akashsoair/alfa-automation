"""Closed vocabularies for checklist fields that have allowed values."""

from __future__ import annotations

import re
from typing import Any

ABSENT = "ABSENT"
_ABSENT_RE = re.compile(r"^ABSENT(?:\s*\((.*)\))?$", re.IGNORECASE)

# DocCam
COA_RECEIVED_VALUES = ("RECEIVED", "NOT RECEIVED")
MSDS_RECEIVED_VALUES = ("RECEIVED", "NOT RECEIVED", "NA")
ANNEX1_SIGN_VALUES = ("SIGNED", "NOT SIGNED")

# BodyCam interior
CLEANLINESS_VALUES = ("CLEAN", "LITTERED", "WET FLOOR")

# Unload
SEAL_INTEGRITY_VALUES = ("INTACT", "DAMAGED")
QR_CODE_ABSENT = ABSENT
CONTAINER_DEFECT_VALUES = ("DAMAGE", "LEAK", "WET", "DIRTY")
CONTAINER_CONDITION_VALUES = ("OK",) + CONTAINER_DEFECT_VALUES
DRY_ICE_VALUES = ("PRESENT", "ABSENT", "NA")

# Coordinate fields keep JSON null; extracted checklist values use ABSENT.
_KEEP_NULL_KEYS = {"bbox", "bbox_norm"}

# One-line reasons written next to ABSENT in stored JSON and reports.
ABSENT_REASONS = {
    "vehicle_number": "plate not visible or unreadable",
    "gate_entry_num": "gate entry number not on this document",
    "delivery_challan_num": "challan number not found on this document",
    "delivery_challan_date": "challan date not found on this document",
    "invoice_num": "invoice number not found on this document",
    "invoice_date": "invoice date not found on this document",
    "purchase_order_num": "PO number not found on this document",
    "purchase_order_date": "PO date not found on this document",
    "supplier_name": "supplier name not found on this document",
    "material_id": "material id not found on this document",
    "material_description": "material description not found on this document",
    "material_qty": "quantity not found on this document",
    "manufacturer_name": "manufacturer name not found on this document",
    "coa_received": "CoA receipt status unclear",
    "coa_batch_num": "CoA batch not available",
    "coa_mfg_date": "CoA mfg date not available",
    "coa_exp_retest_date": "CoA exp or retest date not available",
    "msds_received": "MSDS receipt status unclear",
    "annex1_received_by_sign": "Annex-1 signature not visible",
    "annex1_received_date": "Annex-1 received date not written",
    "annex1_stamp": "no stamp visible on this document",
    "vehicle_cleanliness_score": "interior cleanliness unclear",
    "raw_material_spillage": "interior not clear enough to judge spillage",
    "wet_floor": "interior floor not visible",
    "foreign_item_present": "interior not clear enough to judge foreign items",
    "foreign_item_present_desc": "no foreign item to describe",
    "insects_infestation": "interior not clear enough to judge insects",
    "insect_droppings": "interior not clear enough to judge droppings",
    "wall_ceiling_holes": "interior walls or ceiling not visible",
    "wall_ceiling_light_gaps": "interior walls or ceiling not visible",
    "item_count": "item count unclear in this view",
    "data_logger_num": "data logger not visible",
    "dry_ice_cold_dogs": "cold-chain status unclear",
    "qr_code": "no readable QR or barcode in this image",
    "batch_num": "batch number not readable on this label",
    "batch_no": "batch number not readable on this label",
    "mfg_date": "mfg date not readable on this label",
    "exp_retest_date": "expiry or retest date not readable on this label",
    "exp_date": "expiry date not readable on this label",
    "retest_date": "retest date not readable on this label",
    "net_qty": "net quantity not readable on this label",
    "labels_desc": "label text not readable in this image",
    "label_details": "label text not readable in this image",
    "company_name": "company name not printed or not readable",
    "company_address": "company address not printed or not readable",
    "material_type": "material type not printed or not readable",
    "status": "status not printed or not readable",
    "material_code": "material code not printed or not readable",
    "material_name": "material name not printed or not readable",
    "container": "container number not printed or not readable",
    "total_qty": "total quantity not printed or not readable",
    "manufacturer": "manufacturer not printed or not readable",
    "supplier": "supplier not printed or not readable",
    "po_no": "PO number not printed or not readable",
    "invoice_no": "invoice number not printed or not readable",
    "received_on": "received-on date not printed or not readable",
    "challan_no": "challan number not printed on this label",
    "coa_ref": "CoA reference not printed or not readable",
    "storage_condition": "storage condition not printed or not readable",
    "value": "not found or unreadable",
}
_DEFAULT_ABSENT_REASON = "not found or unreadable"


def absent_reason(value: Any) -> str | None:
    """Return the bracketed reason from an ABSENT value, if present."""
    if not isinstance(value, str):
        return None
    match = _ABSENT_RE.match(value.strip())
    if not match:
        return None
    reason = (match.group(1) or "").strip()
    return reason or None


def is_absent(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        text = value.strip()
        if text.upper() in {"", "NULL", "NONE"}:
            return True
        return bool(_ABSENT_RE.match(text))
    return False


def annotate_absent(
    value: Any = None,
    *,
    key: str | None = None,
    reason: str | None = None,
) -> str:
    """Return ABSENT with a one-line reason in brackets."""
    existing = absent_reason(value)
    chosen = existing or (reason or "").strip() or ABSENT_REASONS.get(key or "", "")
    if not chosen:
        chosen = _DEFAULT_ABSENT_REASON
    return f"{ABSENT} ({chosen})"


def fill_absent(obj: Any, *, key: str | None = None) -> Any:
    """Replace missing extracted values with ABSENT (reason). Leave bbox nulls alone."""
    if key in _KEEP_NULL_KEYS:
        return obj
    if obj is None or (isinstance(obj, str) and is_absent(obj)):
        return annotate_absent(obj, key=key)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for child_key, child in obj.items():
            if child_key in _KEEP_NULL_KEYS:
                out[child_key] = child
                continue
            # DocCam stores each field as {value, bbox, bbox_norm}.
            if isinstance(child, dict) and "value" in child:
                field = dict(child)
                field_value = field.get("value")
                if field_value is None or is_absent(field_value):
                    field["value"] = annotate_absent(field_value, key=child_key)
                else:
                    field["value"] = fill_absent(field_value, key=child_key)
                for sub_key, sub_val in list(field.items()):
                    if sub_key == "value" or sub_key in _KEEP_NULL_KEYS:
                        continue
                    field[sub_key] = fill_absent(sub_val, key=sub_key)
                out[child_key] = field
            else:
                out[child_key] = fill_absent(child, key=child_key)
        return out
    if isinstance(obj, list):
        return [fill_absent(v, key=key) for v in obj]
    return obj


def _text(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return _text(raw.get("value"))
    if isinstance(raw, bool):
        return "TRUE" if raw else "FALSE"
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none"}:
        return None
    return text


def coerce_received(raw: Any, *, allow_na: bool = False) -> str:
    """Map CoA / MSDS flags onto RECEIVED / NOT RECEIVED (/ NA)."""
    text = _text(raw)
    key_name = "msds_received" if allow_na else "coa_received"
    if text is None or is_absent(text):
        return annotate_absent(text, key=key_name)
    key = re.sub(r"[\s_\-]+", " ", text.lower()).strip()
    if allow_na and key in {"na", "n/a", "not applicable"}:
        return "NA"
    if key in {
        "received",
        "yes",
        "y",
        "true",
        "present",
        "coa received",
        "msds received",
    }:
        return "RECEIVED"
    if key in {
        "not received",
        "not_received",
        "no",
        "n",
        "false",
        "absent",
        "missing",
        "coa not received",
        "msds not received",
    }:
        return "NOT RECEIVED"
    return annotate_absent(key=key_name)


def coerce_annex1_sign(raw: Any) -> str:
    """SIGNED / NOT SIGNED, or the readable signer name."""
    text = _text(raw)
    if text is None or is_absent(text):
        return annotate_absent(text, key="annex1_received_by_sign")
    key = re.sub(r"[\s_\-]+", " ", text.lower()).strip()
    if key in {"signed", "sign", "yes", "present", "true"}:
        return "SIGNED"
    if key in {
        "not signed",
        "unsigned",
        "not_signed",
        "no",
        "empty",
        "absent",
        "false",
    }:
        return "NOT SIGNED"
    if key in {"na", "n/a"}:
        return annotate_absent(key="annex1_received_by_sign")
    return text


def coerce_cleanliness(raw: Any) -> str:
    """CLEAN / LITTERED / WET FLOOR only."""
    text = _text(raw)
    if text is None or is_absent(text):
        return annotate_absent(text, key="vehicle_cleanliness_score")
    key = re.sub(r"[\s_\-/]+", " ", text.upper()).strip()
    if key in {"CLEAN", "CLEAN FLOOR", "OK"}:
        return "CLEAN"
    if "LITTER" in key or key in {"DIRTY", "DIRT", "UNCLEAN"}:
        return "LITTERED"
    if "WET" in key:
        return "WET FLOOR"
    return annotate_absent(key="vehicle_cleanliness_score")


def coerce_seal_integrity(raw: Any) -> str:
    """Seal / package condition is only INTACT or DAMAGED.

    Anything that is not damaged is INTACT.
    """
    text = _text(raw)
    if text is None or is_absent(text):
        return "INTACT"
    key = text.lower()
    if any(
        tok in key
        for tok in (
            "broken",
            "torn",
            "open",
            "cut",
            "tamper",
            "missing",
            "no seal",
            "unsealed",
            "damaged",
            "damage",
            "defect",
        )
    ):
        return "DAMAGED"
    return "INTACT"


def coerce_qr_code(raw: Any) -> str:
    """Decoded QR payload, or ABSENT when none was found."""
    text = _text(raw)
    if text is None or is_absent(text):
        return annotate_absent(text, key="qr_code")
    key = re.sub(r"[\s_\-/]+", " ", text.lower()).strip()
    if key in {
        "absent",
        "not found",
        "notfound",
        "none",
        "null",
        "n a",
        "na",
        "unreadable",
        "not visible",
        "no qr",
        "no qr code",
        "missing",
    }:
        return annotate_absent(key="qr_code")
    return text


def decode_qr_code(image_path: Any) -> str | None:
    """Decode the first readable QR code from an image, if OpenCV can find one."""
    import cv2

    path = str(image_path)
    image = cv2.imread(path)
    if image is None:
        return None
    detector = cv2.QRCodeDetector()
    height, width = image.shape[:2]
    frames = [image]
    long_side = max(height, width)
    if long_side > 1600:
        scale = 1600 / float(long_side)
        frames.append(
            cv2.resize(
                image,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        )
    rotations = (
        None,
        cv2.ROTATE_90_CLOCKWISE,
        cv2.ROTATE_90_COUNTERCLOCKWISE,
        cv2.ROTATE_180,
    )
    for frame in frames:
        for rot in rotations:
            candidate = frame if rot is None else cv2.rotate(frame, rot)
            data, _, _ = detector.detectAndDecode(candidate)
            if isinstance(data, str) and data.strip():
                return data.strip()
            try:
                ok, decoded, _, _ = detector.detectAndDecodeMulti(candidate)
            except Exception:
                ok, decoded = False, ()
            if ok:
                for value in decoded or ():
                    if isinstance(value, str) and value.strip():
                        return value.strip()
    return None


def coerce_container_condition(raw: Any) -> str:
    """OK, or one/more of DAMAGE, LEAK, WET, DIRTY (comma-separated)."""
    text = _text(raw)
    if text is None or is_absent(text) or text.lower() in {"na", "n/a"}:
        # Visible pack with no listed defect is OK.
        return "OK"
    key = text.lower()

    found: list[str] = []
    if any(tok in key for tok in ("damage", "damaged", "torn", "dent", "crush", "broken pack")):
        found.append("DAMAGE")
    if any(tok in key for tok in ("leak", "leaking", "leaked", "spill")):
        found.append("LEAK")
    if any(tok in key for tok in ("wet", "moist", "soaked")):
        found.append("WET")
    if any(tok in key for tok in ("dirty", "dirt", "soiled", "stained", "unclean")):
        found.append("DIRTY")
    if found:
        ordered = [tok for tok in CONTAINER_DEFECT_VALUES if tok in found]
        return ", ".join(ordered)

    if any(tok in key for tok in ("ok", "good", "clean", "intact", "acceptable", "undamaged")):
        return "OK"
    return "OK"


def coerce_dry_ice(raw: Any) -> str:
    text = _text(raw)
    if text is None:
        return annotate_absent(
            key="dry_ice_cold_dogs", reason="cold-chain status unclear"
        )
    if is_absent(text):
        existing = absent_reason(text)
        if existing:
            return annotate_absent(text, key="dry_ice_cold_dogs")
        return annotate_absent(
            key="dry_ice_cold_dogs", reason="dry ice or cold dogs not present"
        )
    key = re.sub(r"[\s_\-/]+", " ", text.lower()).strip()
    if key in {"na", "n/a", "not applicable"}:
        return "NA"
    if any(tok in key for tok in ("present", "yes", "visible", "dry ice", "cold dog")):
        if any(tok in key for tok in ("absent", "missing", "no dry", "not present")):
            return annotate_absent(
                key="dry_ice_cold_dogs", reason="dry ice or cold dogs not present"
            )
        return "PRESENT"
    if any(tok in key for tok in ("absent", "missing", "none", "no", "not present")):
        return annotate_absent(
            key="dry_ice_cold_dogs", reason="dry ice or cold dogs not present"
        )
    if text.upper() in DRY_ICE_VALUES:
        if text.upper() == "ABSENT":
            return annotate_absent(
                key="dry_ice_cold_dogs", reason="dry ice or cold dogs not present"
            )
        return text.upper()
    return annotate_absent(key="dry_ice_cold_dogs", reason="cold-chain status unclear")

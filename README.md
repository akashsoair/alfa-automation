# AlfaAutomation

Computer-vision automation for inbound truck / material inspection across
**BodyCam**, **DocCam**, **EventCam**, and **HandCam**.

**This is the only project README.** Layout, schemas, config, APIs, and DocCam
usage are all documented here.

Shared experiment Drive:
[experiment data](https://drive.google.com/drive/folders/13SoDrHRMYlaiZYlHtNvcpk7f2bouPkae?usp=sharing)

---

## Stages overview

| Stage | Camera | Media | Folder |
| --- | --- | --- | --- |
| 1 | BodyCam backside | vehicle reverse / plate / dicky / hatch video | `bodycam_backside/` |
| 2 | DocCam | document images | `doccam/` |
| 3 | BodyCam interior | inside-truck cleanliness / pest / integrity video | `bodycam_interior/` |
| 4 | EventCam + HandCam | table unload video + label/seal close-ups | `eventcam/`, `handcam/` |

**Implemented today:** BodyCam backside, DocCam, BodyCam interior, EventCam,
HandCam (`vlm_8B.base_url`), plus summary report generation.

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

| Dependency | Use |
| --- | --- |
| `requests` | VLM HTTP client |
| `opencv-python-headless` | Read images + draw bboxes |
| `numpy` | Image arrays |

Shared VLM (camera stages call `VlmClient`; there are no hardcoded hosts in
the camera code). BodyCam, DocCam, and EventCam use `vlm.base_url`. HandCam
always uses `vlm_8B.base_url`.

| Stage | Config | URL |
| --- | --- | --- |
| BodyCam / DocCam / EventCam | `vlm` | [http://100.124.166.8:8091/](http://100.124.166.8:8091/) |
| HandCam | `vlm_8B` | [http://217.18.55.127:8091/](http://217.18.55.127:8091/) |

Confirm the servers are up before a full cycle:

```bash
curl -s http://100.124.166.8:8091/health
curl -s http://217.18.55.127:8091/health
```

---

## Full cycle run

End-to-end path for a new experiment: prepare folders → run each stage →
write a result folder `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/`.

Replace `EXP` with the **source media** folder under `data/raw/` (e.g. `exp_1`).
Each run keeps the original experiment folder name and adds the datetime, for
example `exp1_16DEC1300_20261216_102300`.
Use `PYTHONPATH=src` and the project venv for every command.

### 0. Prepare experiment media

```bash
# Copy empty camera folders
cp -r data/raw/_template data/raw/EXP

# Drop media into the stage folders:
#   data/raw/EXP/bodycam_backside/   *.mp4 / *.mov
#   data/raw/EXP/doccam/             *.jpg / *.png
#   data/raw/EXP/bodycam_interior/   *.mp4 / *.mov
#   data/raw/EXP/eventcam/           images and/or video
#   data/raw/EXP/handcam/            *.jpg / *.png
```

| Stage | Code | CLI |
| --- | --- | --- |
| 1 BodyCam backside | `src/alfa_automation/vision/body_cam_backside.py` | `scripts/run_bodycam_backside.py` |
| 2 DocCam | `src/alfa_automation/vision/doc_cam.py` | `scripts/run_doc_cam.py` |
| 3 BodyCam interior | `src/alfa_automation/vision/body_cam_interior.py` | `scripts/run_bodycam_interior.py` |
| 4a EventCam | `src/alfa_automation/vision/event_cam.py` | `scripts/run_eventcam.py` |
| 4b HandCam | `src/alfa_automation/vision/hand_cam.py` | `scripts/run_handcam.py` |
| Summary | `scripts/regen_summary_report.py` | same |

Video stages sample at **0.5 FPS** (one frame every 2 seconds). HandCam uses still images, so FPS does not apply. Each module prints a progress bar while it runs.

### 1. BodyCam backside

```bash
PYTHONPATH=src python scripts/run_bodycam_backside.py --exp EXP
# optional single video:
PYTHONPATH=src python scripts/run_bodycam_backside.py --exp EXP \
  --video "data/raw/EXP/bodycam_backside/your_video.mp4"
```

Outputs: `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/bodycam_backside/<video_stem>/frames/*.jpg|*.json`
and `summary.json`.

### 2. DocCam

```bash
PYTHONPATH=src python scripts/run_doc_cam.py --exp EXP
# optional single image:
PYTHONPATH=src python scripts/run_doc_cam.py --exp EXP \
  --image data/raw/EXP/doccam/IMG.jpg
# optional aggregate JSON as well:
PYTHONPATH=src python scripts/run_doc_cam.py --exp EXP \
  --out outputs/results/<source_exp>_YYYYMMDD_HHMMSS/doccam/doccam.json
```

Outputs: one JSON per image `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/doccam/<stem>.json`,
plus `*_annotated.jpg` (and optional aggregate via `--out`).

### 3. BodyCam interior

Interior-only prompt (ignores outside-the-vehicle content).

```bash
PYTHONPATH=src python scripts/run_bodycam_interior.py --exp EXP
# optional single video:
PYTHONPATH=src python scripts/run_bodycam_interior.py --exp EXP \
  --video "data/raw/EXP/bodycam_interior/your_video.MOV"
```

Outputs: `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/bodycam_interior/<video_stem>/frames/*.jpg|*.json`
and `summary.json`.

### 4a. EventCam

Still images are processed one by one. Video is sampled at **0.5 FPS**
(one frame every 2 seconds). EventCam inspects the whole visible box,
including corners, edges, flaps, and cardboard. Damage anywhere on the box
is `"DAMAGED"` / `"DAMAGE"`, even when the printed label is readable.

```bash
PYTHONPATH=src python scripts/run_eventcam.py --exp EXP
```

Outputs: `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/eventcam/<stem>.json` (and video frame dumps if
video is present).

### 4b. HandCam

HandCam extracts the label only from the box with the largest visible area
in the image. Every other box is left out, even if part of its label is
readable. HandCam item fields are `qr_code`, `seal_integrity`, `container_condition`,
free-text `labels_desc`, and structured `label_details`. Batch, dates, and
quantity live only in `label_details` and are not repeated on the item.
`qr_code` is the decoded QR payload, or `"ABSENT (no readable QR or barcode in this image)"` if none is found. `seal_integrity` is `"INTACT"` or
`"DAMAGED"`. HandCam must inspect corners and edges; a torn box corner is
`"DAMAGED"` and `container_condition` `"DAMAGE"`.

```bash
PYTHONPATH=src python scripts/run_handcam.py --exp EXP
```

Outputs: `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/handcam/<stem>.json` (one JSON per image).

### 5. Summary report

After the stages you need have finished:

```bash
PYTHONPATH=src python scripts/regen_summary_report.py <source_exp>_YYYYMMDD_HHMMSS
```

Writes:

- `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/<source_exp>_YYYYMMDD_HHMMSS_summary_report.md` — stage-by-stage README schemas
  (DocCam bboxes dropped; low-res image thumbs under `summary_thumbs/`;
  HandCam schema lists each image and then that image's table)
- `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/<source_exp>_YYYYMMDD_HHMMSS_summary_report.pdf` — same report as PDF (images embedded; text is selectable and copyable)
- `outputs/results/experiment_summary_report.json` — machine-readable twin

### One-shot example (`exp_1`)

All stages in parallel, then summary MD + PDF:

```bash
bash scripts/launch_exp.sh exp_1
```

Logs: `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/launch_logs/<stage>.log`

Stages in sequence (same result, slower):

```bash
source .venv/bin/activate
export PYTHONPATH=src

python scripts/run_bodycam_backside.py --exp exp_1
python scripts/run_doc_cam.py --exp exp_1
python scripts/run_bodycam_interior.py --exp exp_1
python scripts/run_eventcam.py --exp exp_1
python scripts/run_handcam.py --exp exp_1
python scripts/regen_summary_report.py <source_exp>_YYYYMMDD_HHMMSS
```

Open the printed `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/<source_exp>_YYYYMMDD_HHMMSS_summary_report.md` (and `.pdf`)

Skip any stage whose `data/raw/EXP/<camera>/` folder has no media. Stages can
be re-run independently; regenerate the summary whenever outputs change.

---

## Repo layout

| Path | Purpose |
| --- | --- |
| `src/alfa_automation/` | Package: `vision`, `capture`, `control`, `pipeline`, `automation`, `utils` |
| `src/alfa_automation/vision/body_cam_backside.py` | BodyCam backside |
| `src/alfa_automation/vision/doc_cam.py` | DocCam |
| `src/alfa_automation/vision/body_cam_interior.py` | BodyCam interior |
| `src/alfa_automation/vision/event_cam.py` | EventCam |
| `src/alfa_automation/vision/hand_cam.py` | HandCam |
| `scripts/run_*.py` | Per-camera CLIs |
| `scripts/launch_exp.sh` | Run all stages in parallel, then summary MD/PDF |
| `scripts/regen_summary_report.py` | Build `EXP_summary_report.md` + `.pdf` |
| `configs/field_population.json` | Stage-wise fields and allowed values |
| `data/raw/<exp_name>/` | Per-experiment captures (camera subfolders) |
| `data/raw/_template/` | Empty camera folder template for new experiments |
| `data/{processed,datasets,annotations,templates}/` | Derived / training data |
| `models/{weights,checkpoints}/` | Model artifacts (do not commit large weights) |
| `configs/default.json` | Drive URL, VLM/OCR/detector API links, camera map |
| `configs/local.json` | Optional local overrides (**gitignored**) |
| `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/` | Per-run artifacts (JSON + annotated images + summary) |
| `docs/adr/` | Architecture Decision Records (optional history) |

---

## Data layout

Root of each capture run is the **experiment name**. Camera folders are fixed:

```text
data/raw/<exp_name>/
├── bodycam_backside/     # 1. backside video (number plate, dicky, hatch)
├── doccam/               # 2. document images (challan, invoice, PO, etc.)
├── bodycam_interior/     # 3. inside-truck video (cleanliness, spillage, pests)
├── eventcam/             # 4. table unload video (items laid in front area)
└── handcam/              # 4. label + seal close-up images
```

Example:

```text
data/raw/exp_2026_12_15_truck_01/
├── bodycam_backside/
├── doccam/
├── bodycam_interior/
├── eventcam/
└── handcam/
```

Copy `data/raw/_template/` when starting a new experiment.

Intended pipeline:

```text
data/raw/<exp_name>/<camera>/
    → vision (DocCam / detect / cleanliness / seal+label)
    → outputs/results/<source_exp>_YYYYMMDD_HHMMSS/
```

---

## Config / APIs

Edit [`configs/default.json`](configs/default.json) for shared defaults.
Machine-specific hosts: copy `configs/local.json.example` → `configs/local.json`
(not committed). API keys are **not** stored in JSON — set env vars.

| Key | Purpose |
| --- | --- |
| `vlm.base_url` | [http://100.124.166.8:8091/](http://100.124.166.8:8091/) |
| `vlm.api_style` | `generate` (`POST /generate`) |
| `vlm.generate_path` | `POST /generate` (multipart: prompt + images) |
| `vlm.model` | `Qwen3-VL-32B-Instruct` |
| `vlm_8B.base_url` | [http://217.18.55.127:8091/](http://217.18.55.127:8091/) — HandCam only |
| `vlm_8B.model` | `Qwen/Qwen3-VL-8B-Instruct-FP8` |
| `vlm.api_key_header` | `X-API-Key` from env `ALFA_VLM_API_KEY` |
| `vlm.docs_url` | http://100.124.166.8:8091/docs |
| `vlm.health_url` | http://100.124.166.8:8091/health |
| `ocr.base_url` | Optional OCR service |
| `detector.base_url` | Optional detector / YOLO service |
| `drive.experiment_data_url` | Shared Drive folder |
| `paths.raw_root` | `data/raw` |
| `paths.outputs_root` | `outputs/results` |

---

## Scanning plan & schemas

Allowed values for every field are listed in
[`configs/field_population.json`](configs/field_population.json).
Where the PDF gives a closed list, extractors must emit only those tokens
in CAPITAL. Unreadable / not visible values are `"ABSENT (one-line reason)"`.

### 1. BodyCam backside

Video of vehicle backside.

Steps:

1. Card arrives and reverses.
2. Vehicle scan for number plate.
3. Cleanliness scanning for the car / dicky.
4. Hatch opened; scan item count; check for other items in the car.

```json
{
  "vehicle_number": "ABSENT (plate not visible or unreadable)"
}
```

### 2. DocCam (documents) — implemented

Images of challan / invoice / PO / gate pass / CoA / MSDS / Annex-1. Each field
has `value` + pixel `bbox` `[x1,y1,x2,y2]` on the **original** image, plus
`bbox_norm` (0–1000).

**All twenty keys are always returned.** If a field cannot be extracted,
`value` is `"ABSENT (one-line reason)"` and `bbox` / `bbox_norm` are `null` (never omit the key).
`coa_received` is `"RECEIVED"` or `"NOT RECEIVED"`.
`msds_received` is `"RECEIVED"`, `"NOT RECEIVED"`, or `"NA"` when the material
is not hazardous. CoA batch/date fields are filled only when a CoA is received.

```json
{
  "gate_entry_num": {
    "value": "ABSENT (gate entry number not on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "delivery_challan_num": {
    "value": "ABSENT (challan number not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "delivery_challan_date": {
    "value": "ABSENT (challan date not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "invoice_num": {
    "value": "ABSENT (invoice number not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "invoice_date": {
    "value": "ABSENT (invoice date not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "purchase_order_num": {
    "value": "ABSENT (PO number not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "purchase_order_date": {
    "value": "ABSENT (PO date not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "supplier_name": {
    "value": "ABSENT (supplier name not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "material_id": {
    "value": "ABSENT (material id not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "material_description": {
    "value": "ABSENT (material description not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "material_qty": {
    "value": "ABSENT (quantity not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "manufacturer_name": {
    "value": "ABSENT (manufacturer name not found on this document)",
    "bbox": null,
    "bbox_norm": null
  },
  "coa_received": {
    "value": "ABSENT (CoA receipt status unclear)",
    "bbox": null,
    "bbox_norm": null
  },
  "coa_batch_num": {
    "value": "ABSENT (CoA batch not available)",
    "bbox": null,
    "bbox_norm": null
  },
  "coa_mfg_date": {
    "value": "ABSENT (CoA mfg date not available)",
    "bbox": null,
    "bbox_norm": null
  },
  "coa_exp_retest_date": {
    "value": "ABSENT (CoA exp or retest date not available)",
    "bbox": null,
    "bbox_norm": null
  },
  "msds_received": {
    "value": "ABSENT (MSDS receipt status unclear)",
    "bbox": null,
    "bbox_norm": null
  },
  "annex1_received_by_sign": {
    "value": "ABSENT (Annex-1 signature not visible)",
    "bbox": null,
    "bbox_norm": null
  },
  "annex1_received_date": {
    "value": "ABSENT (Annex-1 received date not written)",
    "bbox": null,
    "bbox_norm": null
  },
  "annex1_stamp": {
    "value": "ABSENT (no stamp visible on this document)",
    "bbox": null,
    "bbox_norm": null
  }
}
```

### 3. BodyCam interior

Video of truck interior (CLEAN / LITTERED / WET FLOOR focus).
`vehicle_cleanliness_score` must be one of those three labels.
Intact cargo packets and labels on boxes are cargo, not litter.
Boolean interior flags are `true` / `false` / `"ABSENT (one-line reason)"`.

```json
{
  "vehicle_number": "ABSENT (plate not visible or unreadable)",
  "vehicle_cleanliness_score": "ABSENT (interior cleanliness unclear)",
  "raw_material_spillage": "ABSENT (interior not clear enough to judge spillage)",
  "wet_floor": "ABSENT (interior floor not visible)",
  "foreign_item_present": "ABSENT (interior not clear enough to judge foreign items)",
  "foreign_item_present_desc": "ABSENT (no foreign item to describe)",
  "insects_infestation": "ABSENT (interior not clear enough to judge insects)",
  "insect_droppings": "ABSENT (interior not clear enough to judge droppings)",
  "wall_ceiling_holes": "ABSENT (interior walls or ceiling not visible)",
  "wall_ceiling_light_gaps": "ABSENT (interior walls or ceiling not visible)"
}
```

### 4. EventCam + HandCam (unload)

- EventCam — video of items on the table / front area
- HandCam — close-up images of labels and seals

`data_logger_num` is the logger number or `"NA"` when not cold chain.
`dry_ice_cold_dogs` is `"PRESENT"`, `"ABSENT (dry ice or cold dogs not present)"`, or `"NA"`.
`seal_integrity` is `"INTACT"` or `"DAMAGED"` only. If the pack / seal is not
damaged, it is `"INTACT"`. A torn, crushed, or split box corner or edge is
`"DAMAGED"`, even when the printed label is readable.
`qr_code` is the decoded QR / barcode payload, or `"ABSENT (no readable QR or barcode in this image)"` when none is found.
`container_condition` uses only `"OK"`, `"DAMAGE"`, `"LEAK"`, `"WET"`, `"DIRTY"`
(comma-separated if several defects apply). Use `"OK"` when none of those
defects are visible. Missing extracted values are `"ABSENT (one-line reason)"`.
EventCam stores `label_details` as a short string and keeps checklist item
fields (`batch_num`, `mfg_date`, `exp_retest_date`, `net_qty`). HandCam
keeps structured `label_details` plus free-text `labels_desc`. HandCam item
objects do not repeat batch, dates, or quantity outside `label_details`.

```json
{
  "item_count": "ABSENT (item count unclear in this view)",
  "data_logger_num": "ABSENT (data logger not visible)",
  "dry_ice_cold_dogs": "ABSENT (cold-chain status unclear)",
  "items": [
    {
      "qr_code": "ABSENT (no readable QR or barcode in this image)",
      "seal_integrity": "INTACT",
      "container_condition": "OK",
      "labels_desc": "ABSENT (label text not readable in this image)",
      "label_details": {
        "company_name": "ABSENT (company name not printed or not readable)",
        "company_address": "ABSENT (company address not printed or not readable)",
        "material_type": "ABSENT (material type not printed or not readable)",
        "status": "ABSENT (status not printed or not readable)",
        "material_code": "ABSENT (material code not printed or not readable)",
        "material_name": "ABSENT (material name not printed or not readable)",
        "batch_no": "ABSENT (batch number not readable on this label)",
        "container": "ABSENT (container number not printed or not readable)",
        "mfg_date": "ABSENT (mfg date not readable on this label)",
        "exp_date": "ABSENT (expiry date not readable on this label)",
        "retest_date": "ABSENT (retest date not readable on this label)",
        "net_qty": "ABSENT (net quantity not readable on this label)",
        "total_qty": "ABSENT (total quantity not printed or not readable)",
        "manufacturer": "ABSENT (manufacturer not printed or not readable)",
        "supplier": "ABSENT (supplier not printed or not readable)",
        "po_no": "ABSENT (PO number not printed or not readable)",
        "invoice_no": "ABSENT (invoice number not printed or not readable)",
        "received_on": "ABSENT (received-on date not printed or not readable)",
        "challan_no": "ABSENT (challan number not printed on this label)",
        "coa_ref": "ABSENT (CoA reference not printed or not readable)",
        "storage_condition": "ABSENT (storage condition not printed or not readable)"
      }
    }
  ]
}
```

---

## DocCam usage

Source: [`src/alfa_automation/vision/doc_cam.py`](src/alfa_automation/vision/doc_cam.py)

`DocCam` reads `data/raw/<exp_name>/doccam/`, calls the VLM
(`POST /generate`), returns every schema field with `value` + `bbox`, and
writes an annotated overlay under `outputs/results/<source_exp>_YYYYMMDD_HHMMSS/doccam/`.

### CLI

```bash
# All images → one JSON per image under outputs/results/exp_name/doccam/
PYTHONPATH=src python scripts/run_doc_cam.py --exp exp_name

# Single image
PYTHONPATH=src python scripts/run_doc_cam.py --exp exp_name \
  --image data/raw/exp_name/doccam/IMG_2439.jpg

# Skip drawing boxes; optional aggregate JSON
PYTHONPATH=src python scripts/run_doc_cam.py --exp exp_name --no-draw \
  --out outputs/results/exp_name/doccam/doccam.json
```

| Flag | Meaning |
| --- | --- |
| `--exp` | Experiment name under `data/raw/` |
| `--image` | Optional single image (skips folder scan) |
| `--out` | Write JSON to this path |
| `--config` | Optional config JSON (default: `configs/default.json`) |
| `--no-draw` | Do not write `*_annotated.jpg` |

### Outputs

| Path | Description |
| --- | --- |
| `outputs/results/<exp>/doccam/<stem>.json` | Per-image extraction JSON |
| `outputs/results/<exp>/doccam/doccam.json` | Optional aggregate (`--out`) |
| `outputs/results/<exp>/doccam/<stem>_annotated.jpg` | Original with field bboxes |

### Python API

```python
from alfa_automation.vision import DocCam

cam = DocCam()  # loads configs/default.json (+ local.json if present)

# One image
result = cam.extract(
    "data/raw/exp_name/doccam/IMG_2439.jpg",
    exp_name="exp_name",
)
# result["fields"]["invoice_num"]["value"]
# result["fields"]["invoice_num"]["bbox"]   # [x1, y1, x2, y2] pixels or null
# result["annotated_image"]                 # overlay path or None

# Whole experiment folder
results = cam.run_exp("exp_name")
```

```bash
PYTHONPATH=src python -m alfa_automation.vision.doc_cam --exp exp_name \
  --out outputs/results/exp_name/doccam.json
```

### Example result (per image)

```json
{
  "image": ".../doccam/IMG_2439.jpg",
  "annotated_image": ".../doccam/IMG_2439_annotated.jpg",
  "image_size": {
    "width": 5712,
    "height": 4284
  },
  "fields": {
    "delivery_challan_num": {
      "value": "VEC-26-27/9764",
      "bbox": [
        4758,
        643,
        5141,
        694
      ],
      "bbox_norm": [
        833.0,
        150.0,
        900.0,
        162.0
      ]
    },
    "invoice_num": {
      "value": "VEC-26-27/9764",
      "bbox": [
        4758,
        643,
        5141,
        694
      ],
      "bbox_norm": [
        833.0,
        150.0,
        900.0,
        162.0
      ]
    },
    "purchase_order_num": {
      "value": "15454",
      "bbox": [
        971,
        2870,
        1468,
        2922
      ],
      "bbox_norm": [
        170.0,
        670.0,
        257.0,
        682.0
      ]
    },
    "material_id": {
      "value": "84713010",
      "bbox": [
        2211,
        1401,
        2428,
        1452
      ],
      "bbox_norm": [
        387.0,
        327.0,
        425.0,
        339.0
      ]
    },
    "material_qty": {
      "value": "1",
      "bbox": [
        2496,
        1452,
        2548,
        1499
      ],
      "bbox_norm": [
        437.0,
        339.0,
        446.0,
        350.0
      ]
    },
    "manufacturer_name": {
      "value": "Vishal Peripherals",
      "bbox": [
        1240,
        441,
        1782,
        715
      ],
      "bbox_norm": [
        217.0,
        103.0,
        312.0,
        167.0
      ]
    },
    "annex1_stamp": {
      "value": "blue circular stamp: Vishal Peripherals",
      "bbox": [
        4838,
        3213,
        5369,
        3586
      ],
      "bbox_norm": [
        847.0,
        750.0,
        940.0,
        837.0
      ]
    }
  }
}
```

The live extractor always emits every DocCam key (gate entry, dates, supplier,
material description, CoA / MSDS, Annex-1 sign/date). Fields omitted from this
short sample are returned as `null`.

---

## Architecture decisions

| ADR | Title | Status |
| --- | --- | --- |
| [0001](docs/adr/0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](docs/adr/0002-exp-camera-folder-layout.md) | Experiment-rooted camera folder layout | Accepted |

---

## Gotchas

- Keep Drive and `data/raw/<exp_name>/` mirrored by experiment name when possible.
- Stage 1 and stage 3 both use BodyCam but **different folders** — do not mix media.
- DocCam always returns all twenty checklist keys; use `null` for misses.
  Closed-list fields must use the tokens in `configs/field_population.json`.
- `container_condition` accepts only `ok`, `damage`, `leak`, `wet`, `dirty`.
- Do not commit large model weights or raw video dumps (`configs/local.json` is gitignored).

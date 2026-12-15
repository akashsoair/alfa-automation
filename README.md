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
HandCam (local OpenAI-compatible VLM), plus summary report generation.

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

Local VLM (default for camera stages in `configs/default.json`):

| Endpoint | URL |
| --- | --- |
| Docs | http://127.0.0.1:8000/docs |
| Models | http://127.0.0.1:8000/v1/models |
| Chat | http://127.0.0.1:8000/v1/chat/completions |

Confirm the server is up before a full cycle:

```bash
curl -s http://127.0.0.1:8000/health
```

---

## Full cycle run

End-to-end path for a new experiment: prepare folders → run each stage →
write `EXP_summary_report.md` / `.pdf`.

Replace `EXP` with your experiment name (e.g. `exp_1`). Use
`PYTHONPATH=src` and the project venv for every command.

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

Video stages sample at **1 FPS** (one frame + JSON per second of video).

### 1. BodyCam backside

```bash
PYTHONPATH=src python scripts/run_bodycam_backside.py --exp EXP
# optional single video:
PYTHONPATH=src python scripts/run_bodycam_backside.py --exp EXP \
  --video "data/raw/EXP/bodycam_backside/your_video.mp4"
```

Outputs: `outputs/results/EXP/bodycam_backside/<video_stem>/frames/*.jpg|*.json`
and `summary.json`.

### 2. DocCam

```bash
PYTHONPATH=src python scripts/run_doc_cam.py --exp EXP
# optional single image:
PYTHONPATH=src python scripts/run_doc_cam.py --exp EXP \
  --image data/raw/EXP/doccam/IMG.jpg
# optional aggregate JSON as well:
PYTHONPATH=src python scripts/run_doc_cam.py --exp EXP \
  --out outputs/results/EXP/doccam/doccam.json
```

Outputs: one JSON per image `outputs/results/EXP/doccam/<stem>.json`,
plus `*_annotated.jpg` (and optional aggregate via `--out`).

### 3. BodyCam interior

Interior-only prompt (ignores outside-the-vehicle content).

```bash
PYTHONPATH=src python scripts/run_bodycam_interior.py --exp EXP
# optional single video:
PYTHONPATH=src python scripts/run_bodycam_interior.py --exp EXP \
  --video "data/raw/EXP/bodycam_interior/your_video.MOV"
```

Outputs: `outputs/results/EXP/bodycam_interior/<video_stem>/frames/*.jpg|*.json`
and `summary.json`.

### 4a. EventCam

```bash
PYTHONPATH=src python scripts/run_eventcam.py --exp EXP
```

Outputs: `outputs/results/EXP/eventcam/<stem>.json` (and video frame dumps if
video is present).

### 4b. HandCam

Structured `label_details` + free-text `labels_desc` per item (see schema
below).

```bash
PYTHONPATH=src python scripts/run_handcam.py --exp EXP
```

Outputs: `outputs/results/EXP/handcam/<stem>.json` (one JSON per image).

### 5. Summary report

After the stages you need have finished:

```bash
PYTHONPATH=src python scripts/regen_summary_report.py EXP
```

Writes:

- `outputs/results/EXP/EXP_summary_report.md` — stage-by-stage README schemas
  (DocCam bboxes dropped; low-res image thumbs under `summary_thumbs/`)
- `outputs/results/EXP/EXP_summary_report.pdf` — same report as PDF (images embedded)
- `outputs/results/experiment_summary_report.json` — machine-readable twin

### One-shot example (`exp_1`)

```bash
source .venv/bin/activate
export PYTHONPATH=src

python scripts/run_bodycam_backside.py --exp exp_1
python scripts/run_doc_cam.py --exp exp_1
python scripts/run_bodycam_interior.py --exp exp_1
python scripts/run_eventcam.py --exp exp_1
python scripts/run_handcam.py --exp exp_1
python scripts/regen_summary_report.py exp_1
```

Open: `outputs/results/exp_1/exp_1_summary_report.md` (and `.pdf`)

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
| `scripts/regen_summary_report.py` | Build `EXP_summary_report.md` + `.pdf` |
| `data/raw/<exp_name>/` | Per-experiment captures (camera subfolders) |
| `data/raw/_template/` | Empty camera folder template for new experiments |
| `data/{processed,datasets,annotations,templates}/` | Derived / training data |
| `models/{weights,checkpoints}/` | Model artifacts (do not commit large weights) |
| `configs/default.json` | Drive URL, VLM/OCR/detector API links, camera map |
| `configs/local.json` | Optional local overrides (**gitignored**) |
| `outputs/results/` | Run artifacts (JSON + annotated images + summary) |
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
    → outputs/results/<exp_name>/
```

---

## Config / APIs

Edit [`configs/default.json`](configs/default.json) for shared defaults.
Machine-specific hosts: copy `configs/local.json.example` → `configs/local.json`
(not committed). API keys are **not** stored in JSON — set env vars.

| Key | Purpose |
| --- | --- |
| `vlm.base_url` | [http://217.18.55.127:8091/](http://217.18.55.127:8091/) |
| `vlm.generate_path` | `POST /generate` (multipart: prompt + images) |
| `vlm.model` | `Qwen/Qwen3-VL-8B-Instruct-FP8` |
| `vlm.api_key_header` | `X-API-Key` from env `ALFA_VLM_API_KEY` |
| `vlm.docs_url` | http://217.18.55.127:8091/docs |
| `vlm.health_url` | http://217.18.55.127:8091/health |
| `ocr.base_url` | Optional OCR service |
| `detector.base_url` | Optional detector / YOLO service |
| `drive.experiment_data_url` | Shared Drive folder |
| `paths.raw_root` | `data/raw` |
| `paths.outputs_root` | `outputs/results` |

---

## Scanning plan & schemas

### 1. BodyCam backside

Video of vehicle backside.

Steps:

1. Card arrives and reverses.
2. Vehicle scan for number plate.
3. Cleanliness scanning for the car / dicky.
4. Hatch opened; scan item count; check for other items in the car.

```json
{
  "vehicle_number": null
}
```

### 2. DocCam (documents) — implemented

Images of challan / invoice / PO. Each field has `value` + pixel `bbox`
`[x1,y1,x2,y2]` on the **original** image, plus `bbox_norm` (0–1000).

**All seven keys are always returned.** If a field cannot be extracted,
`value` / `bbox` / `bbox_norm` are `null` (never omit the key).

```json
{
  "delivery_challan_num": {"value": null, "bbox": null, "bbox_norm": null},
  "invoice_num": {"value": null, "bbox": null, "bbox_norm": null},
  "purchase_order_num": {"value": null, "bbox": null, "bbox_norm": null},
  "material_id": {"value": null, "bbox": null, "bbox_norm": null},
  "material_qty": {"value": null, "bbox": null, "bbox_norm": null},
  "manufacturer_name": {"value": null, "bbox": null, "bbox_norm": null},
  "annex1_stamp": {"value": null, "bbox": null, "bbox_norm": null}
}
```

### 3. BodyCam interior

Video of truck interior (CLEAN / LITTERED / WET FLOOR focus).

```json
{
  "vehicle_number": null,
  "vehicle_cleanliness_score": null,
  "raw_material_spillage": null,
  "wet_floor": null,
  "foreign_item_present": null,
  "foreign_item_present_desc": null,
  "insects_infestation": null,
  "insect_droppings": null,
  "wall_ceiling_holes": null,
  "wall_ceiling_light_gaps": null
}
```

### 4. EventCam + HandCam (unload)

- EventCam — video of items on the table / front area
- HandCam — close-up images of labels and seals

`labels_desc` is the free-text label summary (what used to live in
`label_details` as a string). `label_details` is the structured parse of
that label.

```json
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
```

---

## DocCam usage

Source: [`src/alfa_automation/vision/doc_cam.py`](src/alfa_automation/vision/doc_cam.py)

`DocCam` reads `data/raw/<exp_name>/doccam/`, calls the VLM
(`POST /generate`), returns every schema field with `value` + `bbox`, and
writes an annotated overlay under `outputs/results/<exp_name>/doccam/`.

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
  "image_size": {"width": 5712, "height": 4284},
  "fields": {
    "delivery_challan_num": {
      "value": "VEC-26-27/9764",
      "bbox": [4758, 643, 5141, 694],
      "bbox_norm": [833.0, 150.0, 900.0, 162.0]
    },
    "invoice_num": {
      "value": "VEC-26-27/9764",
      "bbox": [4758, 643, 5141, 694],
      "bbox_norm": [833.0, 150.0, 900.0, 162.0]
    },
    "purchase_order_num": {
      "value": "15454",
      "bbox": [971, 2870, 1468, 2922],
      "bbox_norm": [170.0, 670.0, 257.0, 682.0]
    },
    "material_id": {
      "value": "84713010",
      "bbox": [2211, 1401, 2428, 1452],
      "bbox_norm": [387.0, 327.0, 425.0, 339.0]
    },
    "material_qty": {
      "value": "1",
      "bbox": [2496, 1452, 2548, 1499],
      "bbox_norm": [437.0, 339.0, 446.0, 350.0]
    },
    "manufacturer_name": {
      "value": "Vishal Peripherals",
      "bbox": [1240, 441, 1782, 715],
      "bbox_norm": [217.0, 103.0, 312.0, 167.0]
    },
    "annex1_stamp": {
      "value": "blue circular stamp: Vishal Peripherals",
      "bbox": [4838, 3213, 5369, 3586],
      "bbox_norm": [847.0, 750.0, 940.0, 837.0]
    }
  }
}
```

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
- DocCam always returns all seven keys; use `null` for misses.
- Do not commit large model weights or raw video dumps (`configs/local.json` is gitignored).

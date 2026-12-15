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

**Implemented today:** DocCam (VLM field + bbox extraction). Other stages are
planned schemas only.

---

## Setup

```bash
pip install -r requirements.txt
```

| Dependency | Use |
| --- | --- |
| `requests` | VLM HTTP client |
| `opencv-python-headless` | Read images + draw bboxes |
| `numpy` | Image arrays |

---

## Repo layout

| Path | Purpose |
| --- | --- |
| `src/alfa_automation/` | Package: `vision`, `capture`, `control`, `pipeline`, `automation`, `utils` |
| `src/alfa_automation/vision/doc_cam.py` | DocCam class |
| `scripts/run_doc_cam.py` | DocCam CLI |
| `data/raw/<exp_name>/` | Per-experiment captures (camera subfolders) |
| `data/raw/_template/` | Empty camera folder template for new experiments |
| `data/{processed,datasets,annotations,templates}/` | Derived / training data |
| `models/{weights,checkpoints}/` | Model artifacts (do not commit large weights) |
| `configs/default.json` | Drive URL, VLM/OCR/detector API links, camera map |
| `configs/local.json` | Optional local overrides (**gitignored**) |
| `outputs/results/` | Run artifacts (JSON + annotated images) |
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

```json
{
  "item_count": null,
  "items": [
    {
      "seal_integrity": null,
      "label_details": null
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
# All images in the experiment doccam folder
PYTHONPATH=src python scripts/run_doc_cam.py --exp exp_name \
  --out outputs/results/exp_name/doccam.json

# Single image
PYTHONPATH=src python scripts/run_doc_cam.py --exp exp_name \
  --image data/raw/exp_name/doccam/IMG_2439.jpg \
  --out outputs/results/exp_name/doccam.json

# Skip drawing boxes
PYTHONPATH=src python scripts/run_doc_cam.py --exp exp_name --no-draw \
  --out outputs/results/exp_name/doccam.json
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
| `outputs/results/<exp>/doccam.json` | Extraction JSON (`--out`) |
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

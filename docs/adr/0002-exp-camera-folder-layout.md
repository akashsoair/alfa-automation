# ADR-0002: Experiment-rooted camera folder layout

- **Status:** Accepted
- **Date:** 2026-12-15
- **Deciders:** AlfaAutomation

## Context

Inbound truck scanning uses several cameras and stages (BodyCam backside,
DocCam, BodyCam interior, EventCam, HandCam). Captures must stay grouped by
run so annotation, training, and inference pipelines can find the right media
without guessing filenames.

Shared experiment media also lives on Drive:
https://drive.google.com/drive/folders/13SoDrHRMYlaiZYlHtNvcpk7f2bouPkae?usp=sharing

## Decision

Store raw captures under `data/raw/<exp_name>/` with one folder per camera /
stage:

```text
data/raw/<exp_name>/
├── bodycam_backside/
├── doccam/
├── bodycam_interior/
├── eventcam/
└── handcam/
```

`<exp_name>` is the experiment / run id (e.g. `exp_2026_12_15_truck_01`).
A copyable template lives at `data/raw/_template/`.

Output JSON schemas for each stage are defined in root `README.md`.

## Alternatives considered

- **Flat dump by date** — simple drop folder, but mixes cameras and breaks
  stage-specific pipelines.
- **Per-camera roots** (`data/raw/bodycam/...`) — easy for one camera, hard to
  join a single truck visit across stages.
- **Filename prefixes only** — fragile; sorting and filters become ad hoc.

## Consequences

- Every experiment is self-contained and easy to sync with Drive.
- Pipelines can hard-code relative paths per stage.
- New cameras require a new subfolder name + ADR/spec update.
- Agents should create new runs by copying `data/raw/_template/`.

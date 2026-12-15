# ADR-0001: Record architecture decisions

- **Status:** Accepted
- **Date:** 2026-12-15
- **Deciders:** AlfaAutomation

## Context

AlfaAutomation is a multi-camera computer-vision automation project (truck
inbound scanning, document OCR, unload inspection). Choices about data layout,
camera roles, schemas, and model/runtime policy have lasting effects and are
easy to lose once chat context is gone.

## Decision

Record significant decisions as Architecture Decision Records in `docs/adr/`,
using `docs/adr/template.md`. Files are numbered `NNNN-short-title.md` and are
immutable once accepted; changes are made by superseding with a new ADR.

Project documentation (layout, schemas, usage) lives in root `README.md`.

## Alternatives considered

- **No written record** — zero overhead, but the rationale is lost.
- **Wiki / external docs** — drifts from the code and is not versioned with it.

## Consequences

- Decisions are reviewable next to the code.
- Agents and new contributors can recover the “why” from the repo alone.
- Small ongoing cost of writing an ADR for each significant decision.

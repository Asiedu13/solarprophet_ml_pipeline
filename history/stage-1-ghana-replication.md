# Stage 1 — Ghana replication (2026-06-30)

[← Back to roadmap](session.md) · Prev: [Stage 0 — Origins](stage-0-origins-ibadan.md) ·
Next: [Stage 2 — Training strategies →](stage-2-training-strategies-dayahead.md)

**Date:** 2026-06-30 · **Author:** Prince Asiedu
**Commits:** `0c7b766` (initial GH train replication) · `93311ec` (retrained w/ solar zenith + DL)
**Docs:** `docs/2026-06-30-accra-ghana-replication.md` · `ACCRA_RUNBOOK.md`

---

## Context

Take the proven Ibadan pipeline (Stage 0) and move it to **Ghana**, beginning with Accra. This is the first
step of "Era 2" — adapting a single-site Nigerian model into a national Ghanaian forecasting system.

## What was tried

- **Fetched NSRDB for Ghanaian cities** (a new `datasets/fetch_nsrdb_ghana.py` + an NREL API key; the runbook
  `ACCRA_RUNBOOK.md` documents the end-to-end reproduce).
- **Re-ran the two-stage RF pipeline** on Ghana data.
- **Added Solar Zenith Angle** as an explicit geometry feature.
- Re-trained the **CNN/LSTM** (TensorFlow) path alongside RF for completeness.

## Results / what was learned

- The methodology **transfers cleanly** from Nigeria to Ghana.
- **Solar zenith** is a useful predictor (it encodes where the sun is, which the model otherwise only sees
  indirectly through time-of-day).
- Confirmed RF remains the workhorse; set the stage for scaling from one city to all 16.

## Open question it raised

A single-city replication is a proof-of-transfer, not a national result. **How should we train across 16
cities** — reuse the old model, pool them, or hold cities out? That question drives Stage 2.

## Key artifacts

- `datasets/fetch_nsrdb_ghana.py`, `ACCRA_RUNBOOK.md`
- `docs/2026-06-30-accra-ghana-replication.md`

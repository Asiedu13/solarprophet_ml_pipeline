# Stage 1 — Ghana replication (2026-06-30)

[← Back to roadmap](session.md) · Prev: [Stage 0 — Origins](stage-0-origins-ibadan.md) ·
Next: [Stage 2 — Training strategies →](stage-2-training-strategies-dayahead.md)

**Date:** 2026-06-30 · **Author:** Prince Asiedu
**Commits:** `0c7b766` (initial GH train replication) · `93311ec` (retrained w/ solar zenith + DL)
**Docs:** `docs/2026-06-30-accra-ghana-replication.md` · `docs/2026-07-10-accra-improvements.md` · `ACCRA_RUNBOOK.md`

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

- The methodology **transfers cleanly** from Nigeria to Ghana. On Accra NSRDB (Meteosat PSM v4, 2017–2019;
  train 2017–2018 80/20, hold out 2019), the two-stage annual RF gave an honest 2019 hold-out of
  **GHI RMSE 83.4 W/m² / nRMSE 0.195 / R² 0.914; DNI 112.5 / 0.416 / 0.795; DHI 65.5 / 0.279 / 0.812** —
  Accra's GHI nRMSE 0.195 essentially matches Ibadan's reported ~0.19.
- The **annual** model beat per-season variants on every component (GHI 0.195 vs 0.199, DNI 0.416 vs 0.426),
  so Accra ships annual — season granularity isn't worth it here.
- **Solar zenith** is a useful predictor (it encodes where the sun is, which the model otherwise only sees
  indirectly through time-of-day) — though on Accra alone its effect was small/mixed (DNI 0.419 → 0.416).
- RF remained best over CNN/LSTM; confirmed RF is the workhorse; set the stage for scaling to all 16.
- **PV energy (PVLIB, 2019):** ~**704 kWh/year**, specific yield ~1,408 kWh/kW, best day 2.76 kWh (16 Sep 2019),
  on a Trina TSM-500DE18M-II 500 W module + Fronius Primo GEN24 3.8.

## Follow-up hardening (2026-07-10) — leakage-free split + clear-sky-index target

Documented in `docs/2026-07-10-accra-improvements.md`. Two methodology fixes to the Accra pipeline, ahead of
the multi-city push:

1. **Day-blocked train/test split** (`GroupShuffleSplit` on date) replacing a random-row shuffle — a random
   shuffle leaks near-duplicate adjacent hours across the split. The honest split made the *internal* test
   error rise (GHI nRMSE 0.141 → 0.165), exposing that leakage; the 2019 hold-out was unaffected (GHI 0.195).
2. **Clear-sky-index target** `k = GHI / Clearsky-GHI`, but **GHI-only** after an ablation: applying the index
   to all three components collapsed **DHI R² 0.81 → 0.55** — the index is component-specific (valid for the
   global beam, harmful for diffuse). The shipped config (day-blocked + GHI-only index) is
   **performance-neutral** on the hold-out (GHI 0.195/0.914; PV energy ~708 kWh/year) — its value is
   methodological rigour, not a metric bump.

## Open question it raised

A single-city replication is a proof-of-transfer, not a national result. **How should we train across 16
cities** — reuse the old model, pool them, or hold cities out? That question drives Stage 2.

## Key artifacts

- `datasets/fetch_nsrdb_ghana.py`, `ACCRA_RUNBOOK.md`, `models/accra/` (the 54-file two-stage RF/CNN/LSTM grid)
- `docs/2026-06-30-accra-ghana-replication.md`, `docs/2026-07-10-accra-improvements.md`

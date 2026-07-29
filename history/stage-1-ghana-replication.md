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

> **In plain terms**
> *What:* The starting move of the Ghana era — take the model that already works for one Nigerian site and point it at Accra.
> *Why:* Proving the recipe survives a move to a new country (and one city) is the safe first step before scaling to all 16.
> *How it shaped the project:* A clean single-city transfer is what gave the confidence to invest in the national, multi-city build that follows.

## What was tried

- **Fetched NSRDB for Ghanaian cities** (a new `datasets/fetch_nsrdb_ghana.py` + an NREL API key; the runbook
  `ACCRA_RUNBOOK.md` documents the end-to-end reproduce).
- **Re-ran the two-stage RF pipeline** on Ghana data.
- **Added Solar Zenith Angle** as an explicit geometry feature.
- Re-trained the **CNN/LSTM** (TensorFlow) path alongside RF for completeness.

> **In plain terms**
> *What:* They downloaded satellite weather data for Ghana, re-ran the same two-step Random Forest pipeline, and added "solar zenith angle" (exactly where the sun sits in the sky) as a new input — re-running the neural nets too for completeness.
> *Why:* Zenith angle hands the model the sun's geometry directly instead of making it guess from the clock, which usually sharpens predictions.
> *How it shaped the project:* Zenith became a permanent geometry feature, and this run set up the tooling used to fetch and train on Ghanaian cities.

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

> **In plain terms**
> *What:* The Nigeria recipe worked just as well in Ghana — Accra's accuracy essentially matched Ibadan's — the single annual model beat season-by-season models, and Random Forest stayed on top. A year of Accra sunlight works out to about 704 kWh from a 500 W panel.
> *Why:* Matching the original accuracy in a new country is the proof that the method genuinely transfers, not a fluke.
> *How it shaped the project:* This green light is what justified scaling from one city to all 16 in Stage 2.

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

> **In plain terms**
> *What:* Two rigour fixes before scaling up: (1) split train/test by whole days instead of random rows, so the model can't secretly peek at near-identical neighbouring hours; and (2) predict the "clear-sky index" (actual ÷ cloudless-sky), but only for GHI — applying that trick to the diffuse component actually hurt it.
> *Why:* A random split flatters the score by leaking answers across the split; honest day-blocking exposes the true error. And the clear-sky trick is only valid for the global beam, not every component — testing caught that.
> *How it shaped the project:* The day-blocked split and GHI-only clear-sky target became the standard, honest evaluation setup every later stage used.

## Open question it raised

A single-city replication is a proof-of-transfer, not a national result. **How should we train across 16
cities** — reuse the old model, pool them, or hold cities out? That question drives Stage 2.

> **In plain terms**
> *What:* One city proves the method moves across a border, but it isn't a national result — so the obvious next question is *how* to train across all 16 cities: reuse the old model, pool them, or hold whole cities out?
> *Why:* Each of those choices tests a different, harder kind of "does this generalise?" — and you can't claim a Ghana-wide forecaster until you answer it.
> *How it shaped the project:* This exact question is the entire agenda of Stage 2.

## Key artifacts

- `datasets/fetch_nsrdb_ghana.py`, `ACCRA_RUNBOOK.md`, `models/accra/` (the 54-file two-stage RF/CNN/LSTM grid)
- `docs/2026-06-30-accra-ghana-replication.md`, `docs/2026-07-10-accra-improvements.md`

> **In plain terms**
> *What:* The files this stage produced — the Ghana data fetcher, the reproduce runbook, the saved Accra models, and the two Accra write-ups.
> *Why:* They're the record and the re-run path for the single-city Ghana proof.
> *How it shaped the project:* `fetch_nsrdb_ghana.py` and the runbook are the tools the multi-city stage builds straight on top of.

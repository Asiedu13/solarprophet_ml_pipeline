# Stage 5 — Monthly horizon: the climatology ceiling (2026-07-16)

[← Back to roadmap](session.md) · Prev: [Stage 4 — Weekly decay](stage-4-weekly-decay.md) ·
Next: [Stage 6 — Inference API design →](stage-6-inference-api-design.md)

**Date:** 2026-07-16 · **Author:** Prince Asiedu
**Commit:** `cbb0036` (monthly prediction v1)
**Doc:** `docs/2026-07-16-ghana-monthly-forecast.md`
**Scripts:** `monthly_climatology_ceiling_experiment.py` · `monthly_climatology_ceiling_figures.py`

---

## Context

The weekly study proved deterministic NWP skill is gone by ~2 weeks. So a **monthly** forecast can't be an
extended-weather problem — it's a **climatology problem**. The job flips from "how much does the forecast
help?" to "how good is the seasonal normal, and can anything beat it?"

## What was tried

- **Target:** monthly-mean daytime irradiance per (city, month) — a proxy for deliverable energy.
- **Data:** Ghana NSRDB **2017–2019** (`datasets/ghana_pooled/merged_data.csv`); the day/week 2025 data is a
  single year and can't support leave-one-year-out.
- **Validation — leave-one-year-out (LOYO):** hold out a whole year, build the normal from the others,
  predict the held-out year. 444 held-out city-month points (cities with ≥2 years).
- **Benchmarks:** `climatology` (the deployable forecaster), `year_persistence`, `prevmonth_persistence`,
  `clearsky`. **No ML model is trained** — the "model" is a per-(city,month) average.

## Results (pooled LOYO; mean actuals GHI≈449, DNI≈296, DHI≈235 W/m²)

| Component | climatology RMSE / nRMSE / R² | best cheap alternative (skill vs clim) |
|---|---|---|
| **GHI** | 33.3 / **0.074** / 0.714 | year_persistence +0.02 (noise) |
| **DNI** | 60.5 / **0.206** / 0.482 | year_persistence +0.04 (noise) |
| **DHI** | 27.5 / **0.117** / 0.221 | year_persistence −0.03 |

- **Climatology is near-optimal at monthly range** — GHI forecastable to ~7%, DNI ~21%.
- **Nothing cheap beats it**: year-persistence "ties" within 3-year noise (and *loses* on DHI); prev-month is
  firmly worse (adjacent months differ by design under a strong seasonal cycle). Clear-sky overshoots wildly
  (DNI nRMSE 0.887, R² −8.6) — that gap is the atmosphere's monthly footprint.
- The residual inter-annual anomaly (~30% of GHI, ~50% of DNI variance) needs a **real seasonal-forecast
  system** to chase → deferred (Stage 6/roadmap).

## Two honesty notes

- **The −0.95 anomaly correlation is an artifact.** With only 2 training years, the leave-one-out mean is
  *mechanically* anti-correlated with the held-out year — small-sample arithmetic, not a finding. So the
  ceiling claim rests on absolute accuracy + skill_vs_clim, not on anomaly-corr.
- **The Harmattan reconciliation** (a lovely first-principles moment): day-ahead, DNI was *hardest* in the
  north because Harmattan **dust** makes the beam erratic day-to-day. Yet monthly, DNI is **highest** in the
  dry season — the same Harmattan months. No contradiction: **dust's damage lives in day-to-day variability,
  which averages out over a month; on the monthly mean, dry clear skies beat wet cloudy ones.** (A first
  figure draft wrongly annotated a "Harmattan dip" and was corrected.)

## Answering "was a monthly model trained?"

No ML model — the deployable monthly forecaster is a **per-city, per-month climatological normal** (a lookup
table). Training an RF here would just re-derive that average, and the study proved nothing cheap beats it.

## Key artifacts

- `docs/2026-07-16-ghana-monthly-forecast.md`, `results/ghana/monthly_climatology.csv`,
  `docs/figures/monthly_seasonal_cycle.png`, `docs/figures/monthly_forecast_skill.png`

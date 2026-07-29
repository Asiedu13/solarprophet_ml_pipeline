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

> **In plain terms**
> *What:* Since the weekly study showed weather forecasts are useless past ~2 weeks, a monthly forecast can't be about weather at all — it has to be about the *typical* conditions for that month. The question flips from "how much does the forecast help?" to "how good is the seasonal average, and can anything beat it?"
> *Why:* You can't forecast weather that isn't determined yet, so at a month out the honest target is the long-run normal, not a specific day's sky.
> *How it shaped the project:* This reframing is why the monthly "model" ends up being a lookup table, not a trained learner — and why the day→week→month arc becomes the project's organizing story.

## What was tried

- **Target:** monthly-mean daytime irradiance per (city, month) — a proxy for deliverable energy.
- **Data:** Ghana NSRDB **2017–2019** (`datasets/ghana_pooled/merged_data.csv`); the day/week 2025 data is a
  single year and can't support leave-one-year-out.
- **Validation — leave-one-year-out (LOYO):** hold out a whole year, build the normal from the others,
  predict the held-out year. 444 held-out city-month points (cities with ≥2 years).
- **Benchmarks:** `climatology` (the deployable forecaster), `year_persistence`, `prevmonth_persistence`,
  `clearsky`. **No ML model is trained** — the "model" is a per-(city,month) average.

> **In plain terms**
> *What:* The target became each city's average daytime sunlight per month. To test it fairly they used "leave-one-year-out" — build the average from the other years, then predict the year held back — and compared it against cheap rivals like "same month last year" and "clear-sky." No machine-learning model was trained; the forecaster *is* the per-city, per-month average.
> *Why:* Leave-one-year-out is the honest way to ask "would this normal have predicted a year it never saw?" — the real question for a climatology.
> *How it shaped the project:* This lookup-table climatology is exactly what gets exported and served as the monthly forecast in Stage 7.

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

> **In plain terms**
> *What:* The seasonal average is about as good as it gets at monthly range — GHI predictable to ~7%, DNI to ~21% — and nothing cheap beats it (last-year ties within noise, last-month is worse, clear-sky wildly overshoots). The leftover year-to-year wobble would need a real seasonal-forecast system, which is deferred.
> *Why:* If simple rivals can't beat the plain average, the average genuinely is the ceiling for cheap methods — beating it takes a whole new class of data (like ECMWF SEAS5).
> *How it shaped the project:* This "climatology is near-optimal" result is what makes SEAS5 a clearly-scoped future item rather than a quick tweak, and it justifies shipping the simple lookup as the monthly product.

## Two honesty notes

- **The −0.95 anomaly correlation is an artifact.** With only 2 training years, the leave-one-out mean is
  *mechanically* anti-correlated with the held-out year — small-sample arithmetic, not a finding. So the
  ceiling claim rests on absolute accuracy + skill_vs_clim, not on anomaly-corr.
- **The Harmattan reconciliation** (a lovely first-principles moment): day-ahead, DNI was *hardest* in the
  north because Harmattan **dust** makes the beam erratic day-to-day. Yet monthly, DNI is **highest** in the
  dry season — the same Harmattan months. No contradiction: **dust's damage lives in day-to-day variability,
  which averages out over a month; on the monthly mean, dry clear skies beat wet cloudy ones.** (A first
  figure draft wrongly annotated a "Harmattan dip" and was corrected.)

> **In plain terms**
> *What:* Two caveats kept honest. First, a scary-looking −0.95 "anomaly correlation" is just an arithmetic artifact of having only 2 training years, not a real finding. Second — the lovely part — dust makes DNI *hardest* day-to-day in the north, yet the *monthly* DNI is *highest* there in the dry season; no contradiction, because dust's damage is short-term jitter that averages out, and dry clear skies beat wet cloudy ones over a whole month.
> *Why:* Both notes stop a reader from over-reading a number — one from a small-sample trap, the other from confusing day-to-day variability with the monthly mean.
> *How it shaped the project:* The Harmattan reconciliation ties the day-ahead and monthly stories together and became a favourite first-principles teaching example in the explainer.

## Answering "was a monthly model trained?"

No ML model — the deployable monthly forecaster is a **per-city, per-month climatological normal** (a lookup
table). Training an RF here would just re-derive that average, and the study proved nothing cheap beats it.

> **In plain terms**
> *What:* The direct answer — no, no ML model was trained. The monthly forecaster is a per-city, per-month average lookup, because training a Random Forest here would just re-learn that same average.
> *Why:* When the study has already shown nothing beats the average, adding a model would add complexity for no accuracy.
> *How it shaped the project:* It keeps the monthly service the simplest, most robust piece of the deployed API.

## Key artifacts

- `docs/2026-07-16-ghana-monthly-forecast.md`, `results/ghana/monthly_climatology.csv`,
  `docs/figures/monthly_seasonal_cycle.png`, `docs/figures/monthly_forecast_skill.png`

> **In plain terms**
> *What:* The monthly write-up, the climatology result CSV, and the seasonal-cycle / skill figures.
> *Why:* They're the evidence and visuals behind the "climatology is the ceiling" claim.
> *How it shaped the project:* `monthly_climatology.csv` is the direct source for the exported monthly forecaster.

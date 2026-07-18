# Stage 3 — The DNI ceiling and the NWP breakthrough (2026-07-14)

[← Back to roadmap](session.md) · Prev: [Stage 2 — Training strategies](stage-2-training-strategies-dayahead.md) ·
Next: [Stage 4 — Weekly decay →](stage-4-weekly-decay.md)

**Date:** 2026-07-14 · **Author:** Prince Asiedu
**Commits:** `e7cdfb9` (DNI errors fixed by lag + NWP) · `c40d376` (day-ahead improvements, all 16 cities)
**Doc:** `docs/2026-07-14-ghana-nwp-dayahead-full.md` (graduates a 3-city POC to all 16)

---

## Context

This is the **central insight of the whole project.** Day-ahead DNI was stuck at nRMSE ≈ 0.40 / R² ≈ 0.45
and no change of target or learner moved it more than ~1%.

## What was tried

- **Diagnosis:** the missing lever is **numerical weather prediction (NWP) forecast weather** — a view of
  *tomorrow's* clouds/dust — not a better regressor.
- Added a **+24 h NWP forecast block** as input (Open-Meteo **Previous-Runs API**, `*_previous_day1` — the
  value forecast ~1 day before each valid hour, so no leakage): forecast GHI/DNI/DHI, cloud cover,
  temperature, humidity, dew point, pressure, wind.
- Four arms, identical RF (`n_estimators=200, min_samples_leaf=5`), so any gap is due to *information*:
  `lag_only` (astronomy + τ−24 h lags), `lag_nwp` (+ the NWP block), `raw_nwp` (Open-Meteo's forecast used
  directly), `smart` (persistence).
- **Data:** calendar 2025, hourly, all 16 cities; ground truth from Open-Meteo **Satellite Radiation API**.
  (2025 not 2017–2019 because the fixed-lead forecast archive only reaches ~mid-2024.)

## Results

Pooled over 16 cities (13,984 held-out daytime hours):

| Component | lag_only → lag+NWP (RMSE) | nRMSE | R² |
|---|---|---|---|
| **DNI** | 175.3 → **118.1** (−33%) | 0.401 → **0.270** | 0.448 → **0.749** |
| GHI | 87.0 → 59.9 | 0.199 → 0.137 | 0.898 → 0.952 |
| DHI | 38.7 → 31.3 | 0.274 → 0.222 | 0.714 → 0.812 |

- **The improvement scales with latitude** — the two DNI-vs-latitude fits fan apart toward the north
  (slope −0.031 vs −0.012 nRMSE/°lat). South coast gains ~17–25% on DNI RMSE; the far-north Sahel gains
  43–56%. **Tamale** is the extreme: DNI R² **0.43 → 0.89** (−56% RMSE).
- `lag_nwp` beats `raw_nwp` on every component — the ML post-processing (MOS) on top of the forecast adds
  consistent value at national scale.

## What was learned

- **DNI's weakness was an information ceiling, not a model deficiency** — and the information that lifts it is
  *forecast weather*, most of all in the dusty north where the project struggled most.

## Honest caveat (found in Stage 4)

- The **−33%** headline is a **best-season slice**: the chronological 80/20 split tested only Oct 20–Dec 31
  (peak Harmattan, most NWP-skilled). On an all-season split the same `raw_nwp` DNI R² falls 0.66 → 0.44 and
  the marginal DNI benefit drops to **≈ +9%**. Direction, MOS gain, and latitude pattern all still hold.

## Key artifacts

- `notebooks/nwp_ghana_fetch.py`, `notebooks/nwp_ghana_experiment.py`, `notebooks/nwp_poc_*.py`
- `docs/2026-07-14-ghana-nwp-dayahead-full.md`

# Stage 4 — Weekly horizon: the skill-decay study (2026-07-16)

[← Back to roadmap](session.md) · Prev: [Stage 3 — DNI ceiling & NWP](stage-3-dni-ceiling-nwp.md) ·
Next: [Stage 5 — Monthly climatology →](stage-5-monthly-climatology.md)

**Date:** 2026-07-16 · **Author:** Prince Asiedu
**Commits:** `407437b` (7 direct per-lead models) · `f5db795` (docs explanation + figure-label fix)
**Doc:** `docs/2026-07-15-ghana-weekly-forecast.md`
**Scripts:** `nwp_ghana_weekly_fetch.py` · `nwp_ghana_weekly_experiment.py` ·
`weekly_nwp_perlead_decay_figures.py`

---

## Context

Day-ahead (Stage 3) showed NWP fixes DNI at +24 h. The natural question: **how far into the future does
forecast weather keep adding value?** This is a *diagnostic study*, not a product.

## What was tried

- **7 direct per-lead models** (forecast distance 1…7 days), each fed the NWP forecast issued at its matching
  lead (`*_previous_dayN`). Chosen over **recursion** (predict day 1, feed it back for day 2…) which compounds
  error and — worse — has *no fresh weather* for days 2–7, re-inflicting the day-ahead ceiling.
- **Six arms** per lead so any difference is attributable to inputs: `lag_nwp`, `lag_only`, `raw_nwp`,
  `smart`, `clim` (climatology `k(city,month,hour)·clear-sky`), `clear`.
- **Headline metric:** `skill_vs_lagonly = 1 − RMSE(lag_nwp)/RMSE(lag_only)` — the marginal value of the
  forecast over the astronomy+history floor, which *must* decay as the forecast anomaly signal dies.

## Results

- Forecast-vs-actual **DNI correlation falls monotonically** with lead (day 1 ≈ 0.6–0.77 → day 7 ≈ 0.25–0.52)
  — a genuine weakening forecast, not a copied-forward value.
- **Marginal skill decays to ~1–4% by day 7** and heads to zero — the atmosphere's predictability limit
  (weather is chaotic past ~10–14 days).
- **Anomaly correlation** (raw corr with the shared diurnal/seasonal cycle removed) falls DNI 0.34 → 0.13,
  GHI 0.33 → 0.12 from day 1 → day 7 — the true decaying signal.
- **North holds forecast value longest** — the latitude–skill correlation *rises* with lead (+0.30 day 1 →
  +0.46 day 7).

## Bugs caught & pivots

- **Spurious flat decay curve.** The first run showed `skill_vs_clim` flat at +0.31 out to day 7. Diagnosed
  as two defects: (a) a **degenerate climatology baseline** — a single-year chronological split left Nov/Dec
  out of training, so `k_clim(city,Month,Hour)` missed and **83.6%** of test rows fell back to one
  annual-mean scalar; (b) no `lag_only` arm for attribution. **Fixed** with an **interleaved every-5th-day
  split** (`dayofyear % 5 == 0`, all 12 months in both splits) + the `lag_only` arm + `skill_vs_lagonly`.
- **Reconciled the day-ahead −33%** to an all-season **≈ +9%** using a `raw_nwp` control (identical variable,
  DNI R² 0.66 → 0.44) — proving the inflation was the Oct–Dec *test season*, not the feature block.
- **Figure-label fix:** "Lag-only (no forecast)" → "Lag-only (astronomy + history)" — since both arms *are*
  forecasts; only `lag_nwp` is *given* a weather forecast as input.

## Deployable-model absolute accuracy (lag_nwp, pooled)

Reported per lead in the doc (mean actuals GHI≈432, DNI≈367, DHI≈170 W/m²). Value is real, modest, and
decays across the week — most on day 1, ~1–4% by day 7, longest in the north.

## Considered & deferred

- **Temporal Fusion Transformer** — right for a future operational weekly product (native quantiles,
  static/known-future/observed-past input separation, multi-city joint training), wrong for *this* diagnostic
  (informational ceiling, too few rows, undercuts attribution).

## Key artifacts

- `docs/2026-07-15-ghana-weekly-forecast.md`, `results/ghana/nwp_weekly.csv`,
  `docs/figures/weekly_nwp_*.png`

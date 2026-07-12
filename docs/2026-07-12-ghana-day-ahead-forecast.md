# Ghana 24-hour day-ahead solar forecast

*Dated 2026-07-12*

## Question

The pooled Ghana model (see the strategy assessment) is a **same-timestamp** regression: it maps the
weather *at* an hour to the irradiance *at* that hour. That makes it an excellent estimator, but it is
**not a forecaster** — to predict tomorrow 10 a.m. it would need tomorrow 10 a.m.'s weather, which you
don't have. This document builds a **genuine 24-hour day-ahead model**: predict an hour's GHI/DNI/DHI
using only information available **≥ 24 hours earlier**, and measure whether it beats the standard
persistence benchmarks.

## What's "free" and what must be lagged

The two-stage clear-sky→cloud chain of the earlier model is dropped here, because it isn't needed:

- **Known 24 h in advance (no forecast required):** the target hour's calendar and **solar geometry** —
  Month, Day, Hour, Latitude/Longitude/Elevation, Solar Zenith Angle, and the **Clearsky GHI/DNI/DHI**
  (the physical clear-sky maximum). These come from astronomy, so we feed the *actual* target-time
  values with no cheating.
- **Not known in advance (must be inferred from the past):** the **weather/cloud state**. With no
  weather forecasts available (NSRDB is historical observation only), the model's only window onto
  tomorrow's atmosphere is **lagged observations** — yesterday's irradiance and weather, and especially
  the recent **clear-sky index** `k = GHI / Clearsky GHI` (the fraction of the clear-sky maximum that
  actually reached the ground — a compact "how cloudy has it been" signal).

So the model learns: *given tomorrow's exact clear-sky geometry and how cloudy/humid it has been
recently, what irradiance should I expect?*

## Method

- **Data:** the pooled 16-city NSRDB set (`datasets/ghana_pooled/merged_data.csv`), hourly, 2017–2019.
  Lags are built on the full 24 h series per city (so a 24-step shift is exactly one day), then filtered
  to daytime targets (Hour 7–18, gap-fills removed).
- **Features:** the *known-in-advance* geometry/clear-sky block above **+** lagged observations at the
  issue time (τ−24 h): yesterday's GHI/DNI/DHI and per-component clear-sky index, yesterday's weather
  (temperature, dew point, RH, pressure, precipitable water, wind, cloud type), a 2-day-back index, and
  a rolling mean of `k` over the day before issue.
- **Target:** actual DHI/DNI/GHI at hour τ. **Model:** Random Forest (`MultiOutputRegressor`,
  100 trees, `min_samples_leaf=5`), scalers fit on the training split only.
- **Evaluation:** per-city chronological 80/20 temporal hold-out (same protocol as Strategy 2) — train
  on each city's earlier data, forecast its unseen recent tail.
- **Baselines:** *naive persistence* (tomorrow = today, same hour); **smart persistence** (carry the
  clear-sky index forward: `Î(τ) = k(τ−24)·Clearsky(τ)` — the standard solar day-ahead benchmark);
  *clear-sky reference* (`k = 1`).
- **Skill score:** `S = 1 − RMSE_model / RMSE_smart-persistence` (> 0 means the model beats persistence).

> **No-NWP caveat.** These figures assume **no weather forecast inputs** — the honest situation for this
> dataset. A real operational system with numerical weather-prediction (NWP) cloud forecasts would do
> better; here the model must infer tomorrow's clouds purely from the recent past, so persistence is the
> fair yardstick.

## Result — the lag model adds real skill at 24 h (annual, mean over 16 cities)

RMSE (W/m²) / nRMSE / R², and skill vs smart persistence.

| Component | Method | RMSE | nRMSE | R² | Skill |
|---|---|---|---|---|---|
| **GHI** | **Day-ahead RF** | **130.5** | **0.318** | **0.769** | **+0.26** |
| | Smart persistence | 176.0 | 0.428 | 0.581 | 0.00 |
| | Naive persistence | 177.6 | 0.432 | 0.575 | −0.02 |
| | Clear-sky reference | 216.3 | 0.530 | 0.336 | −0.20 |
| **DNI** | **Day-ahead RF** | **211.5** | **0.721** | **0.434** | **+0.25** |
| | Smart persistence | 283.6 | 0.966 | −0.02 | 0.00 |
| | Naive persistence | 295.0 | 1.001 | −0.09 | −0.06 |
| | Clear-sky reference | 380.8 | 1.313 | −0.89 | −0.31 |
| **DHI** | **Day-ahead RF** | **72.8** | **0.350** | **0.727** | **+0.28** |
| | Smart persistence | 101.6 | 0.487 | 0.469 | 0.00 |
| | Naive persistence | 105.1 | 0.505 | 0.437 | −0.06 |
| | Clear-sky reference | 116.4 | 0.558 | 0.292 | −0.13 |

![24h day-ahead nRMSE — RF vs persistence baselines, 95% CI error bars](figures/fig5_dayahead_nrmse.png)

*Figure 1. Day-ahead error by component. The RF (green) is clearly below every baseline; smart
persistence beats naive, which beats the clear-sky reference — the expected ordering. Bars are the mean
across the 16 cities; error bars are the 95% CI of that spread.*

![Day-ahead forecast skill of the RF over smart persistence, by latitude](figures/fig6_dayahead_skill.png)

*Figure 2. Forecast skill `S = 1 − RMSE_RF/RMSE_smart` for every city. It is **positive everywhere**
(≈ +0.19 to +0.31), with mean skill +0.26 (GHI), +0.25 (DNI), +0.28 (DHI) and no systematic latitude
trend — the lag model genuinely improves on persistence right across Ghana.*

## Interpretation

- **The strategy works.** At a 24 h horizon the RF removes about a **quarter of smart persistence's
  error** for every component, in every city — a solid, consistent skill gain. It clearly beats the
  benchmark any operational solar forecaster is judged against.
- **But day-ahead is genuinely harder than the same-time model**, and the gap is instructive. Feeding
  the *actual* target-hour weather (the earlier pooled model) gives GHI nRMSE **0.18**; forecasting it a
  day ahead without tomorrow's weather gives **0.32**. That ~0.14 gap is the **cost of actually
  forecasting** — the part of the error that comes purely from not knowing tomorrow's clouds.
- **The cost is very uneven across components:**
  - **DHI barely changes** (0.31 → 0.35): diffuse light is dominated by clear-sky geometry and slow
    aerosol trends, both of which persistence + geometry capture well.
  - **GHI and DNI degrade a lot** (0.18 → 0.32; 0.40 → 0.72): these are **cloud/beam-driven**, and
    tomorrow's clouds are exactly what lagged observations can't see. DNI (direct beam) is the hardest
    — its clear-sky reference even has negative R², i.e. clouds dominate the signal.
- **This is why the deferred weekly experiment matters:** the small skill the lag model has at 24 h
  comes from weather autocorrelation, which fades within a day or two. The same-shaped curve should
  decay toward zero skill as the horizon grows — quantifying exactly where is the natural next step.

## Conclusion

A lag-feature Random Forest gives a **usable 24-hour day-ahead forecast for Ghana**: positive skill over
smart persistence everywhere, GHI/DHI R² ≈ 0.73–0.77. Absolute accuracy is bounded not by the model but
by the **absence of weather forecasts** — the model is essentially as good as recent-past information
allows, and the residual error lives in the unpredictable cloud component (worst for DNI). For a system
that needs better beam (DNI) accuracy, the lever is weather-forecast (NWP) inputs, not a different
regressor.

## Reproducing

```bash
python notebooks/ghana_dayahead_pipeline.py      # trains the RF, writes results/ghana/ghana_dayahead.csv
python notebooks/ghana_figures.py                # (re)builds Figures 1–2 into docs/figures/
```

`GHANA_QUICK=1` runs a fast smoke version (fewer trees, capped training rows). The horizon is the
constant `H = 24` at the top of `ghana_dayahead_pipeline.py`; it is written so the same code extends to
longer horizons (the deferred weekly forecast) by changing `H`. The RF artifact lands in
`models/ghana_dayahead/` (gitignored like the other model sets); per-city metrics are committed in
`results/ghana/ghana_dayahead.csv`.

**Companion doc:** the same-time model and the three-strategy comparison are in
`docs/2026-07-12-ghana-solar-forecasting-strategy-assessment.md`.

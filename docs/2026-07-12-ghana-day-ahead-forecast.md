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

## Can the weak DNI be improved? (an experiment)

DNI is the poorest component (nRMSE 0.72, R² 0.43), so we tested whether a better target or learner
could recover it **using no new data** — same features, same temporal hold-out
(`notebooks/ghana_dni_experiment.py`):

- **rf_csi** — RF predicting the clear-sky index `k = DNI/ClearskyDNI` instead of raw DNI, then
  reconstructing `DNI = k̂·ClearskyDNI(τ)`.
- **hgb_csi** — HistGradientBoosting on that same index (better at DNI's sharp, skewed cloud response).
- **decomp** — forecast the (easier) GHI, then derive DNI with the Erbs GHI→DNI separation model.

Results (mean over the 16 cities, DNI only):

| Approach | RMSE | nRMSE | R² |
|---|---|---|---|
| current (RF, raw DNI) | 211.5 | 0.721 | 0.434 |
| rf_csi (RF, clear-sky index) | 211.9 | 0.723 | 0.432 |
| **hgb_csi (GBM, clear-sky index)** | **209.2** | **0.713** | **0.446** |
| decomp (GHI→DNI, Erbs) | 232.1 | 0.789 | 0.324 |
| smart persistence (ref) | 283.6 | 0.966 | −0.02 |

**Finding: the recoverable gain is small.** The clear-sky-index target does **not** help the RF (it
already has Clearsky DNI as a feature, so it can rescale internally); gradient boosting on the index is
the best, but only by **~1% RMSE / +0.01 R²** (and it wins in 13 of 16 cities). Deriving DNI from the
GHI forecast is clearly **worse** — a generic decomposition discards information the direct model keeps.

**Interpretation: DNI's weakness is a ceiling, not a modelling deficiency.** The direct-beam signal is
dominated by *tomorrow's* clouds and Harmattan dust, which lagged observations simply cannot see —
smart persistence for DNI has R² ≈ 0. No target/learner change fixes that. The levers that actually
would are **new information**, not a new regressor: (1) **NWP cloud forecasts** — the perfect-weather
ceiling (same-time model) is DNI nRMSE **0.40**, roughly the best a 24 h model could reach; and
(2) **aerosol/AOD features** for the dusty north (absent from the current NSRDB export). Both require
additional data and are out of scope here.

## Follow-up: does NWP forecast weather actually fix DNI? (proof-of-concept)

The section above argued DNI is *information-limited* and predicted that **NWP forecast weather** —
not a better model — is the fix. We tested that directly with a small proof-of-concept.

**Why this is a separate, recent dataset.** Archived NWP forecasts only reach back to ~mid-2024, while
the NSRDB data above is 2017–2019 — no overlap. So NWP can't be bolted onto the existing model; it needs
a fresh recent-window build. Scope: **3 cities** (Accra 5.6°N, Tamale 9.4°N, Bolgatanga 10.8°N — south /
mid / far-north), **calendar 2025**, hourly, all from **Open-Meteo** (free, no key):

- **Ground-truth actuals** — Open-Meteo **Satellite Radiation API** (EUMETSAT-derived GHI/DNI/DHI).
- **+24 h forecast features** — Open-Meteo **Previous Runs API** (`*_previous_day1`: the value forecast
  ~1 day earlier for each hour — an honest day-ahead lead, no leakage): forecast cloud cover, GHI, DNI,
  DHI, temperature, humidity, dew point, pressure, wind.
- **Geometry** (Solar Zenith Angle + clear-sky GHI/DNI/DHI) via `pvlib`.

Four predictors on a per-city chronological 80/20 hold-out: **lag_only** (RF on geometry + τ−24 h lags,
reproducing the day-ahead floor), **lag_nwp** (same + the forecast block — the test), **raw_nwp**
(Open-Meteo's own forecast irradiance used directly), and **smart persistence** (reference).

**Result — NWP fixes DNI (overall test set):**

| Component | Model | nRMSE | R² |
|---|---|---|---|
| **DNI** | lag_only (no forecast) | 0.346 | 0.529 |
| | **lag + NWP** | **0.207** | **0.831** |
| | raw NWP (forecast direct) | 0.210 | 0.826 |
| | smart persistence | 0.295 | 0.657 |
| GHI | lag_only → lag+NWP | 0.182 → **0.110** | 0.913 → **0.968** |
| DHI | lag_only → lag+NWP | 0.235 → **0.194** | 0.776 → **0.848** |

Adding the forecast block cuts **DNI RMSE ~40%** and lifts **R² 0.53 → 0.83**. Every component improves,
but DNI most — because forecast cloud cover is exactly the information the lag model lacked.

**And it helps most where DNI was worst — the dusty north:**

| City | lag_only DNI R² | lag+NWP DNI R² | DNI RMSE gain |
|---|---|---|---|
| Accra (coastal south) | 0.51 | 0.69 | −20% |
| Tamale (mid-north) | 0.58 | 0.90 | **−52%** |
| Bolgatanga (far north) | 0.48 | 0.88 | **−52%** |

This is the direct confirmation of the diagnosis: **DNI's weakness was an information ceiling, not a
model deficiency.** Hand the model tomorrow's forecast cloud state and the beam becomes forecastable —
most dramatically in the northern cities that the whole project struggled with.

**Honest caveats.**
- These absolute numbers are **not comparable to the 0.72 / 0.40 figures above** — different dataset and
  period (2025 Open-Meteo satellite vs 2017–2019 NSRDB). The valid comparison is *within* this POC
  (lag_only vs lag_nwp on identical data), where the gap is large and real.
- **Possible optimism:** Open-Meteo's satellite "actual" and its NWP forecast may share modelling
  lineage, so their agreement could be flattered versus fully-independent ground truth (a physical
  pyranometer). The direction and magnitude are unambiguous; treat the absolute values as best-case.
- **Raw NWP ≈ lag+NWP** (0.210 vs 0.207): Open-Meteo's own forecast irradiance is already excellent, so
  here most of the gain is the NWP itself, not the ML post-processing on top.

**Status:** proof-of-concept on 3 cities / 1 year. This has since been **graduated to all 16 cities** —
see [`2026-07-14-ghana-nwp-dayahead-full.md`](2026-07-14-ghana-nwp-dayahead-full.md), which confirms the
result at national scale (DNI RMSE −33% overall, and the gain scaling with latitude from ~+20% on the
coast to +50–56% in the far north).

**Reproducing:**

```bash
python notebooks/nwp_poc_fetch.py         # pull Open-Meteo actuals + +24h forecasts -> datasets/nwp_poc/
python notebooks/nwp_poc_experiment.py    # train/evaluate -> results/ghana/nwp_poc.csv
```

## Conclusion

A lag-feature Random Forest gives a **usable 24-hour day-ahead forecast for Ghana**: positive skill over
smart persistence everywhere, GHI/DHI R² ≈ 0.73–0.77. Absolute accuracy is bounded not by the model but
by the **absence of weather forecasts** — the model is essentially as good as recent-past information
allows, and the residual error lives in the unpredictable cloud component (worst for DNI). The NWP
proof-of-concept above **confirms this directly**: adding +24 h forecast weather cuts day-ahead DNI error
~40 % and lifts R² from 0.53 to 0.83, most of all in the northern cities. The lever for beam (DNI)
accuracy is **weather-forecast (NWP) inputs, not a different regressor** — an information problem, now
demonstrated, not a modelling one.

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

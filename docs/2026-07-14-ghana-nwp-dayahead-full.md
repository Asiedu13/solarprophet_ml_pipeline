# Day-ahead solar forecasting for Ghana with NWP forecast weather — full 16-city build

*2026-07-14. Graduates the 3-city proof-of-concept in
[`2026-07-12-ghana-day-ahead-forecast.md`](2026-07-12-ghana-day-ahead-forecast.md) (§ "does NWP forecast
weather actually fix DNI?") to all 16 Ghana cities.*

## Why this build

The lag-only day-ahead model is **information-limited on DNI**: with no view of tomorrow's clouds or
dust it plateaus at DNI nRMSE ≈ 0.40, R² ≈ 0.45, and no change of target or learner recovered more than
~1%. The diagnosis was that the missing lever is **numerical weather prediction (NWP)** — forecast
weather as an input — not a better regressor. A 3-city proof-of-concept (Accra / Tamale / Bolgatanga)
supported that, cutting DNI RMSE ~40% and lifting R² from 0.53 to 0.83.

Three cities is a hint, not a result. This build repeats the experiment across **all 16 Ghana cities** —
the full latitude sweep from Takoradi (4.9°N, coastal south) to Bolgatanga (10.8°N, Sahel north) and the
Harmattan-dust gradient — to test whether the effect is a national result and whether, as predicted, the
benefit concentrates in the dusty north where DNI was worst.

## Setup

Same recent-window, single-source design as the POC (archived NWP forecasts only reach back to ~mid-2024,
so this cannot reuse the 2017–2019 NSRDB data — it is a fresh 2025 build).

- **Cities:** all 16, coordinates/elevation taken from the pooled dataset (`datasets/ghana_pooled/merged_data.csv`)
  so they match the rest of the project.
- **Period:** calendar **2025**, hourly, UTC.
- **Ground-truth actuals (targets):** Open-Meteo **Satellite Radiation API** (EUMETSAT-derived GHI/DNI/DHI).
- **+24 h forecast features (no leakage):** Open-Meteo **Previous Runs API**, `*_previous_day1` variables
  — the value forecast ~1 day *before* each valid hour, an honest day-ahead lead: forecast cloud cover,
  GHI, DNI, DHI, temperature, humidity, dew point, pressure, wind.
- **Geometry (known in advance):** Solar Zenith Angle + clear-sky GHI/DNI/DHI via `pvlib` (Ineichen).

Four predictors, pooled across the 16 cities on a per-city chronological **80/20 hold-out** (55,904 train
/ 13,984 test daytime hours):

| Model | What it is |
|---|---|
| **lag_only** | RF on geometry/clear-sky + lagged actuals (τ−24 h). The day-ahead floor. |
| **lag_nwp** | RF on the same features **plus the +24 h NWP forecast block**. The test. |
| **raw_nwp** | Open-Meteo's own forecast irradiance, used directly (pure physics, no ML). |
| **smart** | Smart persistence, k(τ−24 h)·clear-sky(τ). Reference benchmark. |

Both **lag_only** and **lag_nwp** forecast the same future irradiance; the only difference is the inputs
each may use. lag_only relies on astronomy (geometry/clear-sky at the target hour) + recent history (the
τ−24 h lags) alone, while lag_nwp additionally sees the +24 h NWP *weather* forecast (cloud/temperature/
humidity/irradiance) for the target hour — so their gap is exactly the value that forecast weather adds.
(Fuller explanation in [`2026-07-15-ghana-weekly-forecast.md`](2026-07-15-ghana-weekly-forecast.md).)

RF: `n_estimators=200, min_samples_leaf=5`; `StandardScaler` fit on the training split only. Leakage
checks: every NWP feature is a `*_previous_day1` value issued before τ; every lag is ≤ τ−24 h.

## Headline result

Pooled over all 16 cities (13,984 held-out daytime hours), RMSE in W/m²:

| Component | Model | RMSE | nRMSE | R² |
|---|---|---|---|---|
| **DNI** | lag_only (no forecast) | 175.3 | 0.401 | 0.448 |
| | **lag + NWP** | **118.1** | **0.270** | **0.749** |
| | raw NWP (forecast direct) | 137.3 | 0.314 | 0.661 |
| | smart persistence | 155.8 | 0.356 | 0.563 |
| **GHI** | lag_only | 87.0 | 0.199 | 0.898 |
| | **lag + NWP** | **59.9** | **0.137** | **0.952** |
| **DHI** | lag_only | 38.7 | 0.274 | 0.714 |
| | **lag + NWP** | **31.3** | **0.222** | **0.812** |

Adding the +24 h forecast block cuts **DNI RMSE −33%** and lifts **R² 0.45 → 0.75** at national scale.
Every component improves (GHI R² 0.90 → 0.95; DHI 0.71 → 0.81), but DNI most — forecast cloud cover is
exactly the information the lag model lacked. And **lag+NWP beats raw_nwp on every component**: unlike the
3-city POC (where raw NWP was already near-perfect), across all 16 cities the ML post-processing (MOS) on
top of the forecast adds clear, consistent value.

![Day-ahead error by component with NWP](figures/fig7_nwp_component_nrmse.png)

*Per-component nRMSE, four predictors, 95% CI across the 16 cities. Lag+NWP (green) is lowest everywhere;
the DNI gap over lag-only (orange) is the largest.*

## The headline finding: NWP fixes DNI most in the dusty north

The improvement is not uniform — it **scales with latitude**, exactly as the physics predicted. In the
south, lagged persistence already captures most of the (more stable, maritime) sky; in the north, where
Harmattan dust and convective variability made DNI near-unforecastable from the past alone, forecast
weather transforms it.

![DNI nRMSE vs latitude, lag-only vs lag+NWP](figures/fig8_nwp_dni_latitude.png)

*Day-ahead DNI nRMSE vs latitude. The two regression fits fan apart toward the north — lag+NWP falls
almost three times as fast with latitude (slope −0.031 vs −0.012 nRMSE/°lat), i.e. the benefit of NWP
widens the further north you go. Shaded = 95% regression confidence band.*

Per-city DNI, south → north:

| City | Lat °N | lag_only nRMSE → lag+NWP | lag_only R² → lag+NWP | RMSE cut |
|---|---|---|---|---|
| takoradi | 4.89 | 0.413 → 0.334 | 0.404 → 0.611 | −19% |
| cape_coast | 5.13 | 0.380 → 0.317 | 0.462 → 0.628 | −17% |
| accra | 5.61 | 0.396 → 0.297 | 0.433 → 0.682 | −25% |
| koforidua | 6.09 | 0.445 → 0.346 | 0.450 → 0.669 | −22% |
| sefwi_wiawso | 6.21 | 0.476 → 0.372 | 0.389 → 0.627 | −22% |
| ho | 6.61 | 0.435 → 0.299 | 0.429 → 0.731 | −31% |
| kumasi | 6.69 | 0.417 → 0.299 | 0.440 → 0.712 | −28% |
| goaso | 6.81 | 0.429 → 0.307 | 0.440 → 0.714 | −29% |
| sunyani | 7.33 | 0.439 → 0.327 | 0.407 → 0.670 | −25% |
| techiman | 7.57 | 0.425 → 0.277 | 0.359 → 0.729 | −35% |
| dambai | 8.05 | 0.327 → 0.221 | 0.558 → 0.799 | −33% |
| damongo | 9.09 | 0.384 → 0.198 | 0.401 → 0.840 | −48% |
| **tamale** | 9.41 | **0.365 → 0.160** | **0.434 → 0.892** | **−56%** |
| wa | 10.05 | 0.387 → 0.220 | 0.445 → 0.820 | −43% |
| nalerigu | 10.53 | 0.359 → 0.184 | 0.436 → 0.851 | −49% |
| bolgatanga | 10.77 | 0.356 → 0.179 | 0.470 → 0.866 | −50% |

South-coast cities gain ~17–25% on DNI RMSE; the far-north Sahel cities gain 43–56%, with Tamale the
extreme (DNI R² 0.43 → 0.89). This is the direct, national-scale confirmation that **DNI's weakness was
an information ceiling, not a model deficiency** — and that the information which lifts it is forecast
weather, most of all where the whole project struggled: the north.

## Honest caveats

- **Not comparable to the 2017–2019 NSRDB numbers** (nRMSE 0.72 / R² 0.43 in the main day-ahead doc):
  different dataset, period, and ground truth. The valid comparison is *within* this build — lag_only vs
  lag_nwp on identical data — where the gap is large, consistent across 16 cities, and physically ordered.
- **The headline is a best-season slice.** The chronological 80/20 split tested only Oct 20–Dec 31 — peak
  Harmattan, the driest and most synoptically-predictable window, where NWP is at its most skillful. The
  follow-on weekly study ([`2026-07-15-ghana-weekly-forecast.md`](2026-07-15-ghana-weekly-forecast.md))
  re-ran the identical day-1 forecast on an **all-season** interleaved split and found the same `raw_nwp`
  variable's DNI R² falls 0.66 → 0.44 and the marginal DNI benefit drops from +33 % to **~+9 %**. The
  direction, the MOS gain, and the latitude pattern all hold, but read the −33 % as the dry-season best
  case; the representative, all-season day-ahead DNI benefit is closer to +9 %.
- **Possible shared-lineage optimism:** Open-Meteo's satellite "actual" and its NWP forecast may share
  modelling lineage, so their agreement could be flattered relative to a fully independent ground truth
  (a physical pyranometer). The direction and the latitude pattern are unambiguous; treat the absolute
  values as best-case.
- **Single year (2025):** one annual cycle per city. It spans a full wet/dry/Harmattan cycle, but
  inter-annual variability is not captured.

## Reproducing

```bash
python notebooks/nwp_ghana_fetch.py        # Open-Meteo actuals + +24h forecasts, 16 cities -> datasets/nwp_dayahead/
python notebooks/nwp_ghana_experiment.py   # train/evaluate 4 predictors -> results/ghana/nwp_dayahead.csv
python notebooks/ghana_figures.py          # regenerate figures (incl. fig7, fig8) -> docs/figures/
```

Cities, coordinates and elevation are read directly from `datasets/ghana_pooled/merged_data.csv`, so the
build stays in sync with the pooled dataset with no hardcoded values.

## What this unlocks

With NWP shown to fix the day-ahead beam problem nationally, the natural next step is the **weekly
(168 h) horizon**: direct per-lead models for day 1…7 using Open-Meteo's `*_previous_day1 … _previous_day7`
fixed-lead forecasts, benchmarked against climatology, reported as a skill-vs-horizon decay curve. That
build is now done — see [`2026-07-15-ghana-weekly-forecast.md`](2026-07-15-ghana-weekly-forecast.md). It
finds forecast weather adds decaying-but-positive value across the whole week (most on day 1, ~1–4 % by
day 7), longest in the north — and, on its all-season split, puts the honest day-ahead DNI benefit at
~+9 % (see the best-season caveat above).

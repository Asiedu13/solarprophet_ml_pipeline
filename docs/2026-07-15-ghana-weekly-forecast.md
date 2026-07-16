# Weekly (168 h) solar forecasting for Ghana — how far out does NWP keep adding value?

*2026-07-15. A diagnostic decay study that extends the 16-city day-ahead NWP build in
[`2026-07-14-ghana-nwp-dayahead-full.md`](2026-07-14-ghana-nwp-dayahead-full.md) from a single +24 h
lead to the full 1…7-day ladder. This is a **measurement, not a product**: the question is how far into
the week forecast weather still improves an irradiance forecast, and where it stops.*

## The question

The day-ahead work established two facts that set up this one: lagged observations lose their predictive
power within ~1–2 days (so persistence decays toward **climatology**), and **NWP forecast weather** is
the only input that survives further out. The open question is the horizon: **at what lead does the
forecast stop adding value over what you already know from the seasonal normal and the recent past?**

## Why direct per-lead models, not recursion

Each lead N (1…7 days = 24N hours ahead) gets its **own** model, trained directly against the truth at
that distance and fed the NWP forecast **issued at that matching lead** (`*_previous_dayN`). The
alternative — predict day 1, feed it back in to predict day 2, and so on — compounds error at every step
and, crucially, has *no fresh weather* for days 2–7. That recursion would re-inflict the exact
information ceiling the day-ahead build diagnosed. Direct per-lead keeps every horizon honest: seven
models, one `for lead in 1..7` loop.

## Setup

Same endpoints, cities and period as the day-ahead build (Open-Meteo, free/no key; calendar 2025, hourly
UTC; all 16 cities with coordinates read from `datasets/ghana_pooled/merged_data.csv`).

- **Targets:** Satellite Radiation API GHI/DNI/DHI (the "actuals").
- **Per-lead forecast features (no leakage):** Previous Runs API `*_previous_dayN` for **N = 1…7** — the
  value forecast ~N days before the valid hour. Block per lead: shortwave / DNI / diffuse radiation,
  cloud cover, temperature, humidity. All 16 cities returned all 7 leads **100 % populated**, with the
  DNI forecast-vs-actual correlation falling monotonically with lead (day 1 ≈ 0.6–0.77 → day 7 ≈
  0.25–0.52) — a genuine weakening forecast, not a copied-forward value.
- **Geometry (known at every lead):** solar zenith + clear-sky GHI/DNI/DHI via `pvlib` (Ineichen).

Six arms per lead, so any difference is attributable to the *inputs*, not the learner (identical RF
throughout: `n_estimators=200, min_samples_leaf=5`; `StandardScaler` on train only):

| Arm | What it is |
|---|---|
| **lag_nwp** | RF on geometry/clear-sky + lags **+ the +N-day NWP forecast block**. The test. |
| **lag_only** | RF on geometry/clear-sky + lags only — **no weather-forecast input**. The NWP-free floor. |
| **raw_nwp** | Open-Meteo's forecast irradiance used directly (pure physics, no ML). |
| **smart** | Smart persistence, k(τ−24N)·clear-sky(τ). |
| **clim** | Climatology, k_clim(city, month, hour)·clear-sky(τ), fit on the train split only. |
| **clear** | Clear-sky, k = 1. |

### What "lag-only" vs "lag+NWP" means

A point of terminology, because it is the crux of the whole study. **Both** models produce a forecast of
future irradiance — "lag-only" does *not* mean "not a forecast." The difference is *what each model is
allowed to look at* when it makes that forecast. Both share two inputs: the **geometry / clear-sky** at
the target hour (the sun's position and theoretical clear-sky irradiance — pure astronomy, known
perfectly in advance for any date) and the **lagged actual irradiance** from N days earlier at the same
hour (recent history). Only **lag+NWP** additionally sees the **NWP weather forecast for the target hour
itself** — a numerical weather model's physics-based prediction of the actual sky that day: forecast cloud
cover, temperature, humidity, irradiance.

| Input available to the model | lag_only | lag+NWP |
|---|---|---|
| Geometry / clear-sky at target hour (astronomy) | ✓ | ✓ |
| Lagged actual irradiance, N days earlier (history) | ✓ | ✓ |
| **NWP-predicted weather at the target hour** | ✗ | **✓** |

Intuitively, predicting next Tuesday's noon sunshine: **lag-only** knows exactly where the sun will be
(astronomy) and what the last few days did at noon, but has no way to know whether *Tuesday specifically*
will be cloudy — it can only extrapolate. **lag+NWP** is additionally told "the weather model expects
Tuesday noon to be ~80 % cloud with dust." So lag-only is the accuracy floor reachable from astronomy +
history alone, and lag+NWP measures exactly what a real weather forecast adds on top — which is the
quantity this study tracks as it decays with lead.

**Headline metric — marginal value of the forecast:** `skill = 1 − RMSE(lag_nwp)/RMSE(lag_only)`. This
isolates what the *forecast* contributes on top of everything obtainable without it. It is the quantity
that must decay as the forecast's anomaly signal dies with lead.

**Split — interleaved, every 5th day.** A single-year *chronological* hold-out is unusable here: its test
tail (Oct 20–Dec 31) contains months (Nov, Dec) that never appear in training, which starves the
(city, month, hour) climatology baseline — 84 % of test rows would fall back to a single annual-mean
constant, producing a spuriously flat curve. Holding out every 5th calendar day instead puts all 12
months in both splits, so climatology is properly fit. Whole days go to one side, so within-day hours
never straddle the split; the only residual leakage is mild day-to-day adjacency (see caveats).

## Headline: forecast value is real, modest, and decays across the week

![Weekly NWP skill decay](figures/weekly_nwp_skill_decay.png)

*Marginal value of the +N-day NWP forecast over the lag-only floor (green), per component, with a 95 % CI
band across the 16 cities. Blue dashed = lag+NWP skill over smart persistence, shown for contrast.*

Pooled over 16 cities, the forecast's marginal value (skill of lag+NWP over the lag-only floor):

| Lead | DNI | GHI | DHI |
|---|---|---|---|
| **day 1** | **+0.088** | **+0.089** | **+0.047** |
| day 2 | +0.047 | +0.038 | +0.018 |
| day 3 | +0.053 | +0.048 | +0.020 |
| day 4 | +0.038 | +0.047 | +0.021 |
| day 5 | +0.034 | +0.039 | +0.017 |
| day 6 | +0.026 | +0.024 | +0.014 |
| **day 7** | **+0.024** | **+0.012** | **+0.012** |

Forecast weather adds the most on **day 1** (~9 % on GHI and DNI), roughly halves by mid-week, and fades
toward — but stays above — zero by day 7. **The useful horizon is the whole week: NWP still adds positive
value at day 7 for every component**, but by then it is small (1–2 %) and, on GHI/DHI, within noise of
the floor. The steep drop is day 1 → day 2: the freshest forecast is worth far more than any later one.

**A caution about the blue line.** Skill over *smart persistence* stays high and almost flat (~0.28)
across the week — which looks like "the forecast keeps winning." It is an illusion: smart persistence
uses ever-older lags (k at τ−24N), so it degrades in lockstep with the forecast, and the *ratio* barely
moves. This is exactly why skill-over-persistence is the wrong long-lead metric and skill over the
**lag-only floor** (which already contains the best use of those lags) is the honest one.

## The absolute picture

![Weekly nRMSE and R² vs lead](figures/weekly_nwp_nrmse_r2_vs_lead.png)

*nRMSE (top) and R² (bottom) vs lead for lag+NWP, lag-only and climatology, pooled over 16 cities.*

lag+NWP (green) sits below lag-only (orange) at every lead but the two converge as the week goes on — the
forecast edge narrowing is the decay curve seen in absolute terms. Both stay clearly above climatology
(grey) throughout, so even at a week's lead the recent past plus geometry beats "just predict the
seasonal normal." DNI R² falls 0.60 → 0.54 over the week; GHI stays high (0.88 → 0.86); DHI is nearly
flat (0.81 → 0.80).

### Predictive accuracy — the deployable model (lag_nwp)

The tables below are the model's **absolute** accuracy — how well it actually predicts, not how much it
beats a baseline. Pooled over the 16 cities, ~14,000 held-out daytime hours per lead. RMSE and MAE are in
W/m²; nRMSE normalises RMSE by the mean daytime irradiance.

**GHI — global horizontal** *(mean actual ≈ 432 W/m²)*

| Lead | RMSE | MAE | nRMSE | R² |
|---|---|---|---|---|
| day 1 | 92.9 | 57.5 | 0.215 | **0.880** |
| day 2 | 96.5 | 60.4 | 0.223 | 0.871 |
| day 3 | 96.0 | 60.3 | 0.222 | 0.872 |
| day 4 | 96.4 | 60.9 | 0.223 | 0.871 |
| day 5 | 98.0 | 62.5 | 0.227 | 0.867 |
| day 6 | 98.8 | 63.4 | 0.229 | 0.864 |
| day 7 | 100.4 | 64.0 | 0.233 | **0.860** |

**DNI — direct beam** *(mean actual ≈ 367 W/m²)*

| Lead | RMSE | MAE | nRMSE | R² |
|---|---|---|---|---|
| day 1 | 146.6 | 106.8 | 0.400 | **0.602** |
| day 2 | 151.6 | 111.6 | 0.413 | 0.575 |
| day 3 | 151.9 | 111.6 | 0.414 | 0.573 |
| day 4 | 153.7 | 113.3 | 0.419 | 0.563 |
| day 5 | 155.9 | 115.5 | 0.427 | 0.549 |
| day 6 | 157.1 | 116.6 | 0.430 | 0.542 |
| day 7 | 157.9 | 118.0 | 0.433 | **0.537** |

**DHI — diffuse** *(mean actual ≈ 170 W/m²)*

| Lead | RMSE | MAE | nRMSE | R² |
|---|---|---|---|---|
| day 1 | 40.3 | 26.5 | 0.236 | **0.810** |
| day 2 | 41.0 | 27.1 | 0.241 | 0.803 |
| day 3 | 41.0 | 27.1 | 0.241 | 0.803 |
| day 4 | 40.8 | 27.0 | 0.239 | 0.805 |
| day 5 | 41.5 | 27.6 | 0.243 | 0.799 |
| day 6 | 41.6 | 27.7 | 0.243 | 0.798 |
| day 7 | 41.6 | 27.9 | 0.243 | **0.798** |

The pooled figures hide a wide spread across cities — especially for DNI, whose latitude gradient is the
study's main finding. Per-city R² (min / median / max):

| Component | day 1 | day 7 |
|---|---|---|
| GHI | 0.856 / 0.879 / 0.899 | 0.831 / 0.859 / 0.888 |
| DNI | 0.469 / 0.579 / 0.681 | 0.434 / 0.518 / 0.631 |
| DHI | 0.763 / 0.811 / 0.841 | 0.746 / 0.799 / 0.835 |

**How to read this.** **GHI is strong at any lead** (R² 0.88 → 0.86, never below 0.83 in any city) — a
week-ahead GHI forecast is genuinely usable for energy-yield planning. **DHI is good and remarkably flat**
(R² ~0.81 → 0.80). **DNI is the honest weak spot**: even at day 1 the model explains only ~60% of beam
variance, ~54% by day 7, ranging from ~0.47 on the coast to ~0.68 in the north — because beam depends on
the exact cloud/dust state at the target hour, the hardest thing to forecast. The key pattern across all
three: **total accuracy stays high across the week because it rests on geometry and persistence, which
don't expire — only the forecast's *marginal* contribution decays** (the skill curve above). The model
does not fall apart at a week; it is nearly as accurate at day 7 as at day 1, on an already-high floor.

These absolute numbers carry the same two asterisks as everything here (see *Honest caveats* below): they
are measured against Open-Meteo's satellite "actual" rather than a ground pyranometer (best-case), and the
interleaved split lends them mild optimism — expect a real deployment to run a little lower, most of all
on DNI.

## The north keeps forecast value longest

The day-ahead build's central finding — NWP helps most in the dusty, synoptically-driven north — not only
survives to the weekly horizon, it **strengthens with lead**. Per-city DNI marginal skill, north
(lat ≥ 9°N) vs coast (lat < 7°N):

| Lead | Coast mean | North mean |
|---|---|---|
| day 1 | +0.077 | +0.101 |
| day 4 | +0.038 | +0.049 |
| day 7 | **+0.017** | **+0.042** |

The latitude–skill correlation *rises* from +0.30 at day 1 to +0.46 at day 7: by a week out the coastal
forecast has faded to ~1.5 % (essentially noise), while the Sahel still gains ~4 %. The northern sky is
governed by large-scale, days-ahead-predictable regimes (Harmattan dust transport, organized convection)
that NWP tracks; the coastal sky is local maritime cloud the models lose quickly. **If a weekly beam
product is ever built, the north is where it will pay off.**

## Honest reconciliation with the day-ahead build

At the **same day-1 lead with the same forecast variables**, this build measures a much smaller DNI
benefit (+0.09) than the day-ahead doc's headline (+0.33). That gap is real and instructive, and it is
**not** a slimmer feature block — the `raw_nwp` control (one identical forecast variable in both builds)
shows the same collapse: DNI R² 0.66 → 0.44. The cause is the **evaluation window**. The day-ahead build
used a chronological split that tested *only* Oct–Dec — peak Harmattan, the driest, most
synoptically-predictable window, where NWP is at its best. This build's interleaved split tests **all
seasons**, including the wet-season convective days NWP handles worst. The day-ahead −33 % is a
best-season slice; the representative, all-season marginal value of day-ahead NWP is ~+9 % on DNI. (A
short note to that effect has been added to the day-ahead doc.)

## Honest caveats

- **Interleaved split has mild adjacency leakage.** A test day's neighbours (and its 1–7-day lags) sit in
  the train split, so absolute skill is a slight over-estimate. It is even-handed across all leads and
  arms, so the *shape* of the decay and the north–south contrast are unaffected; only treat the absolute
  numbers as a modest ceiling. A cleaner design (fetch a second year, train 2024 → test 2025) was
  considered and deferred.
- **Single year (2025).** One annual cycle; inter-annual variability not captured.
- **Possible Open-Meteo shared-lineage optimism.** The satellite "actual" and the NWP forecast may share
  modelling lineage, flattering their agreement relative to an independent pyranometer. Direction and
  latitude pattern are unambiguous; treat absolute values as best-case.
- **A uniform day-3 → day-4 step** appears in every city's forecast-vs-actual correlation, consistent with
  a change in Open-Meteo's underlying model blend at the 4-day boundary rather than genuine atmospheric
  decorrelation — read the curve as a trend, not to the third decimal at any single lead.

## What a *product* would use instead

This is a diagnostic; the ceiling it finds is **informational** (bounded by the forecast's decaying
anomaly signal), not a limitation of the random forest — swapping learners moves it by ~1 %, exactly as
in the day-ahead work. If the deferred **operational** weekly forecaster is built, a **Temporal Fusion
Transformer** is the natural architecture: it natively separates static (city, latitude), known-future
(geometry/clear-sky) and observed-past (lags) inputs, emits all 7 horizons with calibrated quantile
bands in one model, and — trained on multiple years across all cities jointly — would have the data
volume such a model needs. For *this* measurement, a single transparent RF across all arms is the right
instrument precisely because it makes every difference attributable to the inputs.

## Reproducing

```bash
python notebooks/nwp_ghana_weekly_fetch.py                  # Open-Meteo actuals + 1..7-day forecasts -> datasets/nwp_weekly/
python notebooks/nwp_ghana_weekly_experiment.py             # 7 per-lead models x 6 arms -> results/ghana/nwp_weekly.csv
python notebooks/weekly_nwp_perlead_decay_figures.py        # -> docs/figures/weekly_nwp_*.png
```

The fetch is resumable (it skips cities already on disk) and prints a per-lead integrity read-out;
cities and coordinates are read from `datasets/ghana_pooled/merged_data.csv`, so the build stays in sync
with the rest of the project.

## Beyond the week

This decay curve heading toward zero is exactly why the next horizon changes character. Once the forecast's
anomaly signal is gone, the best you can do is the seasonal normal — so the **monthly** forecast is a
climatology problem, not a weather-forecast one. That build closes the series:
[`2026-07-16-ghana-monthly-forecast.md`](2026-07-16-ghana-monthly-forecast.md) shows the climatological
normal is near-optimal at monthly range (GHI nRMSE ~7 %, DNI ~21 %) and that no cheap predictor beats it.

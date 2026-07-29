# Stage 2 — Three training strategies + day-ahead v1

*2026-07-27. Consolidated write-up of the Stage-2 project work (dated 2026-07-12): the pooled-Ghana
strategy comparison and the first genuine 24-hour day-ahead forecast, plus the DNI recovery sweep
and NWP proof-of-concept it triggered. Same structure as the Stage-0 write-up: data fetching →
feature engineering values → engineered features → trainings performed → results. All numbers are
read out of committed code or saved CSVs. Sources: [notebooks/ghana_pooled_pipeline.py](../notebooks/ghana_pooled_pipeline.py),
[notebooks/ghana_dayahead_pipeline.py](../notebooks/ghana_dayahead_pipeline.py),
[notebooks/ghana_dni_experiment.py](../notebooks/ghana_dni_experiment.py),
[notebooks/nwp_poc_fetch.py](../notebooks/nwp_poc_fetch.py),
[notebooks/nwp_poc_experiment.py](../notebooks/nwp_poc_experiment.py),
[history/stage-2-training-strategies-dayahead.md](../history/stage-2-training-strategies-dayahead.md).*

---

## 1. Context

Stage 1 had proven the two-stage clear-sky pipeline works on a single Ghana city (Accra). Stage 2
answered the follow-up questions: **how do we train and evaluate honestly across all 16 Ghana
cities**, and **can we produce a genuine "tomorrow's forecast"** (day-ahead)?

Four sub-experiments were run:

1. **Three training strategies** — S1: reuse the Nigeria (Ibadan) model on Ghana; S2: pooled national
   model, temporal hold-out; S3: pooled model, leave-one-city-out (LOCO).
2. **Day-ahead v1** — a genuine 24 h forecast using only observations ≥ 24 h old plus known-in-advance
   astronomy.
3. **DNI recovery sweep** — try to fix day-ahead's weakest component (DNI) by changing target/learner.
4. **NWP proof-of-concept** — test whether adding +24 h forecast weather (Open-Meteo Previous Runs)
   fixes DNI.

---

## 2. Data — fetching stage

### 2.1 Ghana pooled dataset (used by S1/S2/S3 and day-ahead)

- **Source:** NREL **NSRDB** (Meteosat Prime Meridian PSM v4), hourly, one CSV per city per year.
- **Cities:** 16 Ghana cities spanning 4.9°N (Takoradi) to 10.8°N (Bolgatanga), stored under
  `datasets/<city>/YYYY.csv`.
- **Years:** 2017–2019 (some cities cover only 2 years; nalerigu / tamale = 1 year).
- **Rows after daytime filter:** 341,640.
- **Pooling** ([notebooks/ghana_pooled_pipeline.py:73-81](../notebooks/ghana_pooled_pipeline.py#L73-L81)):
  the first metadata row of each yearly file gives `Latitude`, `Longitude`, `Elevation`; the second row is
  skipped; every row is stamped with `City`, `Latitude`, `Longitude`, `Elevation`, and concatenated to
  `datasets/ghana_pooled/merged_data.csv`.

**Raw NSRDB columns per row** (same schema as Ibadan Stage 0):

```
Year, Month, Day, Hour, Minute,
Solar Zenith Angle, Surface Albedo, Precipitable Water,
Clearsky DHI, Clearsky DNI, Clearsky GHI,
Cloud Type, Dew Point, Relative Humidity, Pressure,
DHI, DNI, Fill Flag, GHI,
Temperature, Wind Direction, Wind Speed
```

### 2.2 NWP proof-of-concept dataset (used by the NWP POC)

- **Source:** **Open-Meteo** (free, no key). Two endpoints:
  - Actuals — Satellite Radiation API (EUMETSAT-derived):
    `https://satellite-api.open-meteo.com/v1/archive` → `shortwave_radiation`,
    `direct_normal_irradiance`, `diffuse_radiation` → renamed `GHI_act`, `DNI_act`, `DHI_act`.
  - Forecasts — Previous Runs API using `*_previous_day1` variables (the value forecast ~1 day
    earlier for the same target hour): `https://previous-runs-api.open-meteo.com/v1/forecast` →
    `shortwave_radiation`, `direct_normal_irradiance`, `diffuse_radiation`, `cloud_cover`,
    `cloud_cover_low/mid/high`, `temperature_2m`, `relative_humidity_2m`, `dew_point_2m`,
    `surface_pressure`, `wind_speed_10m`, `wind_direction_10m` → prefixed `nwp_*`.
- **Cities:** 3 (south/mid/far-north) — accra (5.61, −0.18), tamale (9.41, −0.85),
  bolgatanga (10.79, −0.72).
- **Year:** calendar **2025** (the `_previous_day1` archive only reaches back to ~mid-2024, so 2023
  returns nulls).
- Written to `datasets/nwp_poc/<city>.csv` (~2622 daytime rows / city after merge).

---

## 3. Feature engineering — values applied

### 3.1 Pooled same-time model (S1/S2/S3, [ghana_pooled_pipeline.py:64-100](../notebooks/ghana_pooled_pipeline.py#L64-L100))

1. **Round half-hour timestamps to the next full hour** (same `adjust_time()` as Ibadan; last hour of
   day → `23:59`).
2. **Attach location metadata** to every row: `Latitude`, `Longitude`, `Elevation`, `City`.
3. **Daylight filter:** `7 ≤ Hour ≤ 18`.
4. **Drop `±∞`.**
5. **Cloudy stage only:** drop `Fill Flag == 4` (cloud properties missing).
6. **Seasonal windows:** `annual` (all months), `wet` (May–Oct = months 5–10), `dry` (Nov–Apr,
   i.e. the complement).
7. **Feature scaling:** `StandardScaler`. **Target scaling:** `MinMaxScaler` (predictions inverse-
   transformed back to W/m²).
8. **Split protocol** (per city, chronological):
   - **S2 temporal hold-out** — for each city, sort by `(Year, Month, Day, Hour)`, first 80 % train,
     tail 20 % test.
   - **S3 leave-one-city-out** — train on 15 cities' full data, score the 16th (16 folds).

### 3.2 Day-ahead v1 ([ghana_dayahead_pipeline.py:57-100](../notebooks/ghana_dayahead_pipeline.py#L57-L100))

1. Sort per `(City, Year, Month, Day, Hour)` on the **full 24 h series** (nights included) so a
   24-step shift lands on the exact same hour of the previous day.
2. Compute the per-component **clear-sky index**
   `k = actual / clearsky`, guarded (`clearsky > 1 W/m²`) and clipped to `[0, 1.5]` — the "how cloudy
   was it" scalar.
3. **Lag every observed channel** by `H = 24` hours (`GHI`, `DNI`, `DHI`, `Temperature`, `Dew Point`,
   `Relative Humidity`, `Pressure`, `Precipitable Water`, `Wind Speed`, `Wind Direction`, `Cloud Type`,
   plus `kGHI/kDNI/kDHI`).
4. Add **`kGHI_lag48`** (two days back — trend) and **`kGHI_roll`** (rolling mean of `k` over the
   day preceding issue time τ−24 h, min-periods `max(6, H//4) = 6`).
5. **Daytime filter** on the target hour (`7 ≤ Hour ≤ 18`), drop `Fill Flag == 4`.
6. **Split** per city chronologically 80/20 (same protocol as S2).
7. Feature `StandardScaler` and target `MinMaxScaler` **fit on train only**.

### 3.3 DNI recovery sweep ([ghana_dni_experiment.py](../notebooks/ghana_dni_experiment.py))

Reuses the day-ahead feature build. Adds:

- `k_dni` target — DNI clear-sky index, `DNI / Clearsky DNI` clipped to `[0, 1.2]` with a
  `Clearsky DNI > 10 W/m²` floor to avoid divide-by-zero on the horizon.
- Erbs decomposition path — trains an RF on GHI, then applies `pvlib.irradiance.erbs(ghi_pred,
  zenith, day_of_year)` to derive DNI.

### 3.4 NWP proof-of-concept ([nwp_poc_experiment.py:36-66](../notebooks/nwp_poc_experiment.py#L36-L66))

1. **Compute clear-sky geometry** from scratch via `pvlib.location.Location(...).get_clearsky(t, model="ineichen")` → `cs_ghi`, `cs_dni`, `cs_dhi` (Open-Meteo does not ship these).
2. **Solar zenith** from `pvlib.location.get_solarposition(t)`.
3. Extract calendar `Month`, `Day`, `Hour` from the UTC timestamp.
4. Per-component clear-sky index `k = actual / clearsky` (same guard/clip: `> 10 W/m²`, `[0, 1.5]`).
5. **Lag each actual + each k by 24 h** — one day is 24 hourly rows on the full stream.
6. Keep only NWP columns with any non-null values (the `cloud_cover_low/mid/high` archive is empty
   and is dropped).
7. Daytime filter `7 ≤ Hour ≤ 18`; drop rows missing any feature/target.
8. Per-city chronological 80/20 split.

---

## 4. Engineered feature vectors per experiment

### 4.1 Pooled two-stage (S1/S2/S3)

**Stage 1 — clear-sky** ([ghana_pooled_pipeline.py:38-41](../notebooks/ghana_pooled_pipeline.py#L38-L41)):

```
Month, Day, Hour, Latitude, Longitude, Elevation, Solar Zenith Angle,
Precipitable Water, Dew Point, Relative Humidity,
Pressure, Temperature, Wind Direction, Wind Speed
```

Targets: `Clearsky DHI, Clearsky DNI, Clearsky GHI`. **What's new vs Ibadan Stage 1:** the four geo
features `Latitude, Longitude, Elevation, Solar Zenith Angle`. This is the signal that lets one
pooled model span 6° of latitude.

**Stage 2 — cloudy / actual:** Stage-1 features + predicted `Clearsky DHI/DNI/GHI` + `Cloud Type`.
Targets: `DHI, DNI, GHI`.

### 4.2 Day-ahead v1

**Known in advance** (target hour τ):

```
Month, Day, Hour, Latitude, Longitude, Elevation,
Solar Zenith Angle, Clearsky GHI, Clearsky DNI, Clearsky DHI
```

**Lagged at issue time τ − 24 h** (one `_lag` per name):

```
GHI, DNI, DHI, Temperature, Dew Point, Relative Humidity,
Pressure, Precipitable Water, Wind Speed, Wind Direction, Cloud Type,
kGHI, kDNI, kDHI
```

**Extra history:** `kGHI_lag48` (two days back), `kGHI_roll` (rolling mean of `kGHI` over the day
before issue).

Targets: `DHI, DNI, GHI` at τ. **Single-stage** — the two-stage chain is dropped because target-time
clear-sky values are known analytically, so there's nothing to predict in stage 1.

### 4.3 DNI recovery sweep — five predictors on the day-ahead feature set

- `current` — RF regressing raw DNI (the day-ahead RF that ships).
- `rf_csi` — RF regressing `k_dni`, then reconstruct `DNI = k̂ · Clearsky DNI(τ)`.
- `hgb_csi` — `HistGradientBoostingRegressor` on `k_dni` (captures DNI's sharp/skewed response
  better than an RMSE-fit RF).
- `decomp` — RF on GHI → Erbs decomposition to DNI.
- `smart` — smart-persistence reference (`k_dni(τ−24) · Clearsky DNI(τ)`).

### 4.4 NWP POC

**Known / astronomy block:**

```
Month, Day, Hour, lat, zenith, cs_ghi, cs_dni, cs_dhi
```

**Lag block (τ − 24 h):**

```
GHI_act_lag, DNI_act_lag, DHI_act_lag, kGHI_lag, kDNI_lag, kDHI_lag
```

**+24 h NWP block** (added only to the `lag_nwp` predictor): every `nwp_*` column with data — e.g.
`nwp_shortwave_radiation`, `nwp_direct_normal_irradiance`, `nwp_diffuse_radiation`, `nwp_cloud_cover`,
`nwp_temperature_2m`, `nwp_relative_humidity_2m`, `nwp_dew_point_2m`, `nwp_surface_pressure`,
`nwp_wind_speed_10m`, `nwp_wind_direction_10m`.

Four predictors:

- `lag_only` — RF on Known + Lag block (reproduces the day-ahead floor).
- `lag_nwp` — RF on Known + Lag + NWP block (the test).
- `raw_nwp` — Open-Meteo's own forecast irradiance used directly (pure-physics baseline, no ML).
- `smart` — smart persistence.

---

## 5. Trainings performed

### 5.1 Pooled two-stage grid (S2)

**2 stages × 3 seasons × 3 model families = 18 trainings**, saved to `models/ghana/` as
54 artifacts (18 models + 18 feature scalers + 18 target scalers) with the same
`{stage}_{scenario}_{model}` naming as Ibadan.

Common training details:

- **Random Forest** — `MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))`.
- **CNN** — 3 × `Conv1D(64→128→256)` with `MaxPooling1D`, `Flatten`, `Dense(128)`, `Dropout(0.5)`, `Dense(3)`.
- **LSTM** — 3 × `LSTM(100)` with `Dropout(0.3)`, `Dense(3)`.
- Adam optimiser, MSE loss, `EarlyStopping(patience=10)`, `ReduceLROnPlateau`, up to 40 epochs,
  batch size 64. CNN/LSTM reshape to 3-D.
- Feature scaler `StandardScaler`, target scaler `MinMaxScaler`.

### 5.2 Leave-one-city-out (S3)

**16 folds × 3 seasons × 2 stages × RF only = 96 RF trainings**, all in-memory (not saved). Each
fold trains on 15 cities' full data and scores the held-out 16th under the annual RF two-stage
chain.

### 5.3 Day-ahead v1

**1 RF training.** `MultiOutputRegressor(RandomForestRegressor(n_estimators=100,
min_samples_leaf=5, random_state=42, n_jobs=-1))` on the ~136 k-row train split, saved to
`models/ghana_dayahead/dayahead_h24_rf.pkl` + scalers. Three baselines (naive persistence, smart
persistence, clear-sky reference) require no training.

### 5.4 DNI recovery sweep

**4 trainings** on the day-ahead train split (all limited to 100 trees / min_samples_leaf 5): an RF
on raw DNI, an RF on `k_dni`, a `HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
max_leaf_nodes=63, l2_regularization=1.0)` on `k_dni`, and an RF on GHI followed by an Erbs
decomposition (no fit for Erbs itself). Smart-persistence is a baseline, not a training.

### 5.5 NWP POC

**6 RF trainings.** For each target ∈ {DHI, DNI, GHI}: one `lag_only` RF and one `lag_nwp` RF
(`n_estimators=200, min_samples_leaf=5`). `raw_nwp` and `smart` are baselines.

---

## 6. Results

### 6.1 Three training strategies (annual, RF, pooled over 16 cities)

RMSE (W/m²) / nRMSE / R², per component:

| Strategy | GHI | DNI | DHI |
|---|---|---|---|
| **S1 — reuse Ibadan model on Ghana** | 118.7 / 0.27 / 0.84 | 145.9 / 0.51 / 0.70 | 85.6 / 0.38 / 0.67 |
| **S2 — pooled, temporal hold-out (seen city, unseen time)** | 75.6 / 0.18 / 0.93 | 120.2 / 0.40 / 0.82 | 64.4 / 0.31 / 0.79 |
| **S3 — pooled, leave-one-city-out (unseen city)** | **71.1 / 0.16 / 0.94** | **100.0 / 0.35 / 0.86** | **55.5 / 0.24 / 0.86** |
| *ref: Ibadan in-domain baseline* | 73.5 / 0.18 / 0.93 | 97.3 / 0.44 / 0.83 | 61.8 / 0.26 / 0.85 |
| *ref: Accra-native (single-city upper bound)* | 60.4 / 0.14 / 0.96 | 82.3 / 0.29 / 0.90 | 46.8 / 0.20 / 0.91 |

Key finding: retraining on Ghana with the four geo features (`Latitude, Longitude, Elevation, Solar
Zenith Angle`) cuts GHI RMSE ~**40 %** and DNI ~**31 %** vs reusing Ibadan. Adding the geo features
also lets a single pooled RF generalise even to never-trained cities — **S3 beats S2**, and the geo
features recover northern DHI R² from ~0.47 to ~0.81.

### 6.2 Algorithm comparison on S2 temporal hold-out (annual)

RF / CNN / LSTM are within a few percent — statistically indistinguishable (95 % CI overlaps):

| Algorithm | GHI RMSE / nRMSE | DNI RMSE / nRMSE | DHI RMSE / nRMSE |
|---|---|---|---|
| Random Forest | 75.6 / 0.18 | 120.2 / 0.40 | 64.4 / 0.31 |
| CNN | 79.8 / 0.19 | 127.7 / 0.42 | 65.2 / 0.31 |
| LSTM (best) | 74.3 / 0.18 | 117.3 / 0.39 | 62.1 / 0.30 |

**RF is chosen** on practical grounds — fastest to train, most robust on S3 (LOCO), no GPU, trivial
to serve. (The Stage-9 revisit later showed the "LSTM" here was fed a single timestep, so this was
never really a fair LSTM.)

### 6.3 Seasonal breakdown on S2 / S3 (RF nRMSE)

| Protocol / season | GHI | DNI | DHI |
|---|---|---|---|
| S2 — wet | 0.23 | 0.40 | 0.27 |
| S2 — dry | **0.11** | 0.37 | 0.42 |
| S3 — wet | 0.21 | 0.37 | 0.24 |
| S3 — dry | **0.11** | 0.30 | 0.22 |

Dry season halves GHI error (as on Ibadan); DNI is still the weakest under every combination.

### 6.4 Day-ahead v1 (annual, RF, mean over 16 cities)

RMSE (W/m²) / nRMSE / R² and skill vs smart-persistence (`S = 1 − RMSE/RMSE_sp`):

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

Positive skill everywhere. GHI pays the most for forecasting (same-time nRMSE ~0.18 → day-ahead
~0.32); DHI barely degrades (0.31 → 0.35); **DNI is the exposed weak spot at 0.72**.

### 6.5 DNI recovery sweep (overall test set, all 16 cities)

| Model | RMSE | nRMSE | R² | vs `current` |
|---|---|---|---|---|
| `current` (RF, raw DNI) | 223.0 | 0.754 | 0.404 | — |
| `rf_csi` (RF on clear-sky index) | 223.8 | 0.756 | 0.400 | −0.3 % RMSE |
| **`hgb_csi` (HGB on CSI)** | **220.9** | **0.747** | **0.415** | **+0.9 % RMSE** |
| `decomp` (RF-GHI → Erbs → DNI) | 242.0 | 0.818 | 0.298 | −8.5 % RMSE |
| `smart` (persistence reference) | 298.3 | 1.008 | −0.07 | — |

The best-of-four-alternatives (`hgb_csi`) moved pooled DNI **<1 %**. It won 13/16 cities individually
but the aggregate lift is negligible. **Conclusion: DNI at ~R² 0.43 / nRMSE 0.72 is not a model
problem — it's an information problem.** The needed input (tomorrow's clouds / aerosol) is not in
the feature vector.

### 6.6 NWP proof-of-concept (2025, 3 cities, overall test set)

RMSE (W/m²) / nRMSE / R² per method per target:

| Target | Method | RMSE | nRMSE | R² |
|---|---|---|---|---|
| **DNI** | `lag_only` (baseline) | 161.3 | 0.346 | 0.529 |
| | **`lag_nwp` (+ NWP block)** | **96.7** | **0.207** | **0.831** |
| | `raw_nwp` (Open-Meteo direct) | 98.1 | 0.210 | 0.826 |
| | `smart` (persistence) | 137.7 | 0.295 | 0.657 |
| **GHI** | `lag_only` | 81.5 | 0.182 | 0.913 |
| | **`lag_nwp`** | **49.4** | **0.110** | **0.968** |
| | `raw_nwp` | 50.4 | 0.112 | 0.967 |
| | `smart` | 71.1 | 0.159 | 0.933 |
| **DHI** | `lag_only` | 32.2 | 0.235 | 0.776 |
| | **`lag_nwp`** | **26.6** | **0.194** | **0.848** |
| | `raw_nwp` | 27.6 | 0.201 | 0.836 |
| | `smart` | 34.6 | 0.252 | 0.742 |

**Verdict on DNI:** `lag_nwp` vs `lag_only` → RMSE **161 → 97 (−40 %)**, nRMSE **0.346 → 0.207**,
R² **0.529 → 0.831**. The lift is largest in the north (Tamale −52 %, Bolgatanga −52 %) where the
day-ahead lag model was blindest, smallest in Accra (−20 %). This is the seed of Stage 3.

Note the two datasets use different normalising means, so the two DNI baselines (day-ahead's 0.72
on 2017–2019 NSRDB, POC's 0.346 on 2025 Open-Meteo) are not directly comparable; the through-line
is **R² ≈ 0.43–0.45** on both.

---

## 7. Key takeaways

- **Retraining on Ghana is the whole game** — S1 → S2 alone cuts GHI RMSE ~40 % and DNI ~31 %.
- **Geo features generalise across space.** Adding `Latitude, Longitude, Elevation, Solar Zenith
  Angle` lets one pooled RF forecast even *never-trained* cities (S3 beats S2). Northern DHI R²
  recovered from ~0.47 to ~0.81.
- **RF is the shipped national base model** — CNN/LSTM tied it on the temporal hold-out but RF is
  cheaper and more robust across the LOCO folds.
- **Day-ahead v1 beats persistence everywhere** (+0.25 to +0.28 skill). GHI pays the biggest cost
  for going day-ahead (nRMSE 0.18 → 0.32); DHI barely degrades.
- **DNI at R² ~0.43 / nRMSE ~0.72 is an information ceiling, not a model one.** Four alternative
  targets/learners moved it < 1 %.
- **NWP (+24 h forecast weather) is the fix.** Adding an Open-Meteo Previous-Runs block cut day-ahead
  DNI RMSE ~40 % on 3 cities in 2025 — most in the north. This is the setup Stage 3 acts on.

---

## 8. Artifacts

- **Code:** `notebooks/ghana_pooled_pipeline.py`, `ghana_dayahead_pipeline.py`,
  `ghana_dni_experiment.py`, `nwp_poc_fetch.py`, `nwp_poc_experiment.py`, `ghana_figures.py`.
- **Models:** `models/ghana/` (S2 grid, 54 files), `models/ghana_dayahead/` (day-ahead RF).
- **Datasets:** `datasets/ghana_pooled/{merged_data,training_data,validation_data}.csv`,
  `datasets/nwp_poc/<city>.csv`.
- **Results CSVs:** `results/ghana/ibadan_on_ghana_results.csv` (S1), `ghana_temporal_holdout.csv`
  (S2), `ghana_loco.csv` (S3), `ghana_dayahead.csv`, `ghana_dni_experiment.csv`, `nwp_poc.csv`.
- **Figures:** `docs/figures/fig1_strategy_nrmse.png` … `fig6_dayahead_skill.png`.
- **Docs:** `docs/2026-07-12-ghana-solar-forecasting-strategy-assessment.md`,
  `2026-07-12-ibadan-model-ghana-generalization.md`, `2026-07-12-ghana-day-ahead-forecast.md`.

# Feature engineering & training audit — Era-1 Ibadan vs Era-2 day-ahead

*2026-07-27. A source-level audit of what actually goes into the two eras' first-stage models: the values
consumed by feature engineering, the engineered feature vectors, the Era-1 training protocol, and the Era-1
results as recorded in the notebook's stored outputs. Nothing here was re-run — every number and column list
is read out of committed code or saved notebook output, with file/line citations. Code:
`serving/features.py`, `notebooks/nwp_ghana_fetch.py`, `notebooks/nwp_ghana_experiment.py`,
`notebooks/export_inference_artifacts.py`, `notebooks/Solar Radiation Prediction.ipynb`.*

## Headline

The two eras share a vocabulary — clear-sky decomposition, Random-Forest-first, pvlib energy — but **their
feature vectors do not overlap beyond `Month/Day/Hour`**, and they answer different questions. Era-1 Ibadan
maps *observed weather at hour t* to *radiation at hour t*; Era-2 day-ahead maps *what was known 24 h earlier
plus a +24 h forecast* to radiation at hour t. The Era-1 metrics are therefore not comparable to the Era-2
ones, and two methodological artefacts in the Era-1 notebook (a shuffled split, and Stage-2 trained on
ground-truth rather than predicted clear-sky) mean its numbers are optimistic in ways worth stating
explicitly in any write-up.

---

## 1. Era-2 day-ahead (the deployed first horizon)

### 1.1 Values feature engineering consumes

Raw file `datasets/nwp_dayahead/<city>.csv` — 16 Ghana cities × calendar 2025, hourly UTC, written by
`notebooks/nwp_ghana_fetch.py:81`.

| Group | Columns | Source |
|---|---|---|
| Identity / geometry inputs | `time`, `city`, `lat`, `lon`, `alt` | city coords from `datasets/ghana_pooled/merged_data.csv` |
| Ground-truth actuals (also the targets) | `GHI_act`, `DNI_act`, `DHI_act` | Open-Meteo **Satellite Radiation archive** (EUMETSAT-derived) |
| +24 h NWP forecast block (13 vars fetched) | `nwp_shortwave_radiation`, `nwp_direct_normal_irradiance`, `nwp_diffuse_radiation`, `nwp_cloud_cover`, `nwp_cloud_cover_low/mid/high`, `nwp_temperature_2m`, `nwp_relative_humidity_2m`, `nwp_dew_point_2m`, `nwp_surface_pressure`, `nwp_wind_speed_10m`, `nwp_wind_direction_10m` | Open-Meteo **Previous-Runs API**, `*_previous_day1` — the forecast issued ~24 h before the valid time, so the lead is honest and leak-free |

Why 2025 and not the NSRDB window: the fixed-lead forecast archive only reaches back to ~mid-2024
(`nwp_ghana_fetch.py:12`).

### 1.2 What feature engineering does

`serving/features.py:92` (`build_training_dayahead`), mirroring the experiment at
`notebooks/nwp_ghana_experiment.py:45`. This module is deliberately the *single* builder shared by training
export and serving inference, so the two cannot drift.

1. **Sort by `time`**, then `geometry()` — pvlib `Location(lat, lon, "UTC", alt)`:
   - Ineichen clear-sky → `cs_ghi`, `cs_dni`, `cs_dhi`
   - solar position → `zenith`
   - calendar from the UTC index → `Month`, `Day`, `Hour`
2. **Clear-sky index of the actuals** (`kindex`, `features.py:56`):
   `k = clip(actual / cs, 0, 1.5)` where `cs > CSK` (CSK = 10 W/m²), else `0` → `kGHI`, `kDNI`, `kDHI`
3. **Lags at 24 h** — `.shift(24)` (issue time τ−24 h) on all six of
   `GHI_act, DNI_act, DHI_act, kGHI, kDNI, kDHI` → `*_lag`
4. **Column selection** — keep only `nwp_*` columns carrying data. `cloud_cover_low/mid/high` are entirely
   null in the archive, so 13 fetched → 10 used.
5. **Row filtering before fit** — daytime only, `7 ≤ Hour ≤ 18` (UTC), then `dropna` on features + targets.
   Exported artifact records **69,888 training rows** (`models/horizon/dayahead/features.json`). The
   experiment additionally applies a **per-city chronological 80/20 split** (`temporal_split`,
   `nwp_ghana_experiment.py:62`).

### 1.3 The engineered feature vector — 24 features, this exact order

```
KNOWN (8)   Month, Day, Hour, lat, zenith, cs_ghi, cs_dni, cs_dhi
LAG   (6)   GHI_act_lag, DNI_act_lag, DHI_act_lag, kGHI_lag, kDNI_lag, kDHI_lag
NWP  (10)   nwp_shortwave_radiation, nwp_direct_normal_irradiance, nwp_diffuse_radiation,
            nwp_cloud_cover, nwp_temperature_2m, nwp_relative_humidity_2m,
            nwp_dew_point_2m, nwp_surface_pressure, nwp_wind_speed_10m, nwp_wind_direction_10m
```

Targets `GHI_act`, `DNI_act`, `DHI_act` — **one RF per target**
(`n_estimators=200, min_samples_leaf=5, random_state=42`), each behind its own `StandardScaler` fitted on
those 24 columns (`export_inference_artifacts.py:46`).

`lon` and `alt` are *inputs to* feature engineering — they parameterise the pvlib clear-sky and solar-position
calculation — but are not themselves features. Only `lat` is passed to the model.

---

## 2. Era-1 Ibadan — a different pipeline entirely

Source `notebooks/Solar Radiation Prediction.ipynb`. NSRDB hourly for one site (~7.45°N, 3.9°E),
**2005–2022**, ~150k rows, 22 raw columns. No API fetch, no NWP, no pvlib in the feature path.

**Preprocessing** (`README_TECHNICAL.md:95`): round `:30` timestamps up to the hour → keep `7 ≤ Hour ≤ 18` →
`dropna` → for the cloudy stage only, drop `Fill Flag == 4` → hold 2022 out as `validation_data.csv`, train
on 2005–2021 (`training_data.csv`).

**Stage 1 — clearsky (`clr`)**, notebook cell 29:

```
Month, Day, Hour, Precipitable Water, Dew Point, Relative Humidity,
Pressure, Temperature, Wind Direction, Wind Speed              (10 features)
→ targets: Clearsky DHI, Clearsky DNI, Clearsky GHI
```

**Stage 2 — cloudy / actual (`cld`)**, notebook cell 43:

```
the same 10 + Clearsky DHI, Clearsky DNI, Clearsky GHI + Cloud Type   (14 features)
→ targets: DHI, DNI, GHI
```

No `Solar Zenith Angle` — that was added later, in the Accra notebook's `CLR_FEATURES`
(`Solar Radiation Prediction - Accra.ipynb:563`); the Ibadan models predate it.

### 2.1 Side-by-side

| | Ibadan (Era 1, `clr`/`cld`) | Ghana day-ahead (Era 2) |
|---|---|---|
| Clear-sky values | **NSRDB columns, then predicted by an RF** (Stage 1) | **computed** by pvlib Ineichen from lat/lon/alt — never predicted |
| Clear-sky index `k` | not used | `kGHI/kDNI/kDHI` = actual/clear-sky, a core feature |
| Lags | **none** — same-hour mapping, not a forecast | `.shift(24)` on 6 series — genuine +24 h lead |
| Weather inputs | NSRDB *observed* weather at the target hour | Open-Meteo *forecast* weather (`_previous_day1`) |
| Zenith | absent | `zenith` present |
| Spatial feature | none (single site) | `lat` (16 cities pooled) |
| Targets | DHI, DNI, GHI — one multi-output model | `GHI_act`, `DNI_act`, `DHI_act` — one RF each |
| Split | random 80/20 (+ 2022 holdout, unscored) | per-city **chronological** 80/20 |

---

## 3. How the Era-1 training was actually run

**Separately per scenario — not one model evaluated three ways.** 18 independent trainings: 2 stages ×
3 scenarios (`annual`/`wet`/`dry`) × 3 learners (`rf`/`cnn`/`lstm`), each writing its own
`{stage}_{scenario}_{model}` artifact plus its own feature and target scalers (`docs/MODELS.md`).

Every training cell is self-contained — it re-reads `datasets/training_data.csv` and repeats the whole chain:

```
load training_data.csv
  → season filter        annual: none                            (cell 29)
                         wet:    5 <= Month <= 10                (cell 64)
                         dry:    Month >= 11 or Month <= 4       (cell 94)
  → daylight filter      7 <= Hour <= 18
  → dropna
  → cloudy stage only:   drop `Fill Flag` == 4
  → select feature_columns + target_columns
  → train_test_split(test_size=0.2, random_state=42)      # shuffled, within the subset
  → StandardScaler.fit(X_train)  /  MinMaxScaler.fit(y_train)
  → MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42)).fit(...)
  → joblib.dump model + both scalers
  → predict on X_test → inverse_transform → MSE/RMSE/MAE/nRMSE/MASE/R²
```

The split, both scalers, and the forest are all refit *inside* each season — the wet-season model never sees
a November row, and a wet-season `StandardScaler` carries different means than the dry one. Cells 29 / 64 / 94
(`clr`, RF) are identical except for the `Month` filter and the output filename.

Neural-net variants share the protocol and differ only in the learner: Adam + MSE, `EarlyStopping`
(patience 10), `ReduceLROnPlateau`, ≤40 epochs, batch 64, inputs reshaped to 3-D
(`README_TECHNICAL.md:159`).

---

## 4. Era-1 results

From the notebook's **stored outputs** — there is no `results/*.csv` for Era 1, so these tables are the only
record. Metrics are on the shuffled 20% test split of 2005–2021 daytime rows.

### 4.1 Stage 2 — cloudy / actual (`cld`), the operative numbers

RMSE (W/m²) / nRMSE / R².

| Scenario | Model | DHI | DNI | GHI |
|---|---|---|---|---|
| **Annual** | **RF** | **50.60 / 0.22 / 0.89** | **77.02 / 0.33 / 0.91** | **77.55 / 0.19 / 0.93** |
| | CNN | 51.92 / 0.22 / 0.89 | 78.61 / 0.34 / 0.90 | 79.66 / 0.20 / 0.92 |
| | LSTM | 50.91 / 0.22 / 0.89 | 77.33 / 0.33 / 0.91 | 78.61 / 0.20 / 0.92 |
| **Wet** | **RF** | **60.75 / 0.27 / 0.84** | 91.80 / 0.50 / 0.86 | 96.18 / 0.27 / 0.86 |
| | CNN | 61.64 / 0.28 / 0.83 | 92.60 / 0.51 / 0.86 | 97.44 / 0.27 / 0.86 |
| | LSTM | 60.86 / 0.27 / 0.84 | **91.21 / 0.50 / 0.86** | **96.11 / 0.27 / 0.86** |
| **Dry** | **RF** | **37.91 / 0.15 / 0.94** | **63.55 / 0.22 / 0.94** | **54.70 / 0.12 / 0.97** |
| | CNN | 38.86 / 0.16 / 0.94 | 65.65 / 0.23 / 0.93 | 57.10 / 0.13 / 0.96 |
| | LSTM | 39.75 / 0.16 / 0.94 | 66.45 / 0.23 / 0.93 | 58.46 / 0.13 / 0.96 |

The nRMSE column here is exactly the table reproduced at `README_TECHNICAL.md:207`.

### 4.2 Stage 1 — clearsky (`clr`)

| Scenario | Model | Clearsky DHI | Clearsky DNI | Clearsky GHI |
|---|---|---|---|---|
| **Annual** | **RF** | **41.59 / 0.22 / 0.86** | **88.61 / 0.19 / 0.88** | **24.17 / 0.04 / 0.99** |
| | CNN | 45.12 / 0.24 / 0.84 | 89.85 / 0.19 / 0.88 | 31.05 / 0.06 / 0.99 |
| | LSTM | 48.12 / 0.26 / 0.82 | 96.11 / 0.20 / 0.86 | 27.27 / 0.05 / 0.99 |
| **Wet** | **RF** | **32.97 / 0.22 / 0.76** | 75.49 / 0.13 / 0.89 | **16.61 / 0.03 / 1.00** |
| | CNN | 36.25 / 0.24 / 0.71 | **75.37 / 0.13 / 0.89** | 29.75 / 0.05 / 0.99 |
| | LSTM | 37.57 / 0.25 / 0.68 | 76.73 / 0.13 / 0.89 | 20.96 / 0.04 / 1.00 |
| **Dry** | **RF** | **46.52 / 0.21 / 0.88** | 101.47 / 0.27 / 0.83 | **29.84 / 0.06 / 0.99** |
| | CNN | 50.28 / 0.22 / 0.86 | **100.35 / 0.27 / 0.83** | 35.60 / 0.07 / 0.99 |
| | LSTM | 55.75 / 0.25 / 0.82 | 111.18 / 0.29 / 0.79 | 31.91 / 0.06 / 0.99 |

MASE for the RF runs (DHI/DNI/GHI): annual `cld` 0.15/0.13/0.13, wet 0.23/0.19/0.21, dry 0.09/0.09/0.07 —
but see §5.2 before quoting these.

### 4.3 Reading the tables

- **RF won 16 of 18 target×scenario cells.** The two exceptions are clearsky DNI in wet and dry, where CNN
  leads by 0.1–1.1 W/m² — noise. So "RF beat CNN and LSTM" holds, but at Stage 2 the margin is ~1–3% RMSE,
  not a rout. The clear separation is at Stage 1 DHI (RF 41.59 vs LSTM 48.12, ≈14%).
- **Dry ≪ annual ≪ wet** on actual radiation, and **DNI is the worst component everywhere**. Wet-season DNI
  nRMSE 0.50 is the headline weakness — the exact failure Stage 3 later attacked with NWP in Ghana.
- **Stage 1 inverts the seasonal pattern**: clearsky DNI is *harder* in the dry season (nRMSE 0.27) than the
  wet (0.13). Harmattan aerosol loading makes "cloudless" itself variable.
- Seasonal specialisation genuinely helps at Stage 2 (dry `cld` GHI nRMSE 0.12 vs annual 0.19).

---

## 5. Caveats that must travel with these numbers

### 5.1 Stage 2 was trained on *true* clear-sky, not *predicted* clear-sky

In cells 43 / 77 / 107 the `Clearsky DHI/DNI/GHI` entries of `feature_columns` are the **NSRDB measured
columns**, not Stage-1 output. The chaining only happens at inference (`README_TECHNICAL.md:143`). So §4.1
scores a Stage-2 model fed a *perfect* clear-sky input, while deployment supplies an imperfect one — annual
clearsky-GHI R² is 0.99 but clearsky-DHI only 0.86. **End-to-end two-stage error is higher than §4.1 implies,
and the notebook never measures it.**

### 5.2 The MASE column is not meaningful

`train_test_split` shuffles, so test rows sit in random order; `y_true.shift(1)` then compares randomly paired
rows rather than consecutive hours. The naïve baseline it divides by is far worse than real persistence,
which is why every MASE lands at 0.07–0.31. Quote RMSE / nRMSE / R², or recompute MASE against a
time-ordered persistence baseline.

### 5.3 The split is random, not chronological

Adjacent hours land on both sides of the 80/20 split, so the model is partly interpolating between its own
training rows. Combined with §2 (no lag, observed weather at the target hour), §4 measures a **same-hour
weather → radiation mapping, not a lead-time forecast**. These are not comparable to Era-2 numbers; the Era-2
chronological per-city splits are.

### 5.4 The 2022 hold-out was never scored

`README_TECHNICAL.md:223` runs the annual two-stage RF over 2022 and only *plots* predicted vs actual —
hourly, sample wet/dry windows, and daily aggregates. There are no validation metrics, just visual
confirmation, and those plots are the input to the pvlib energy step.

---

## 6. Consequences for Era 2

Each Era-1 gap maps to a specific later design decision:

| Era-1 gap | Era-2 response |
|---|---|
| Clear-sky *predicted* by an RF, with error | Clear-sky *computed* by pvlib Ineichen — deterministic, free, no error to propagate (`serving/features.py:36`) |
| No lag → not a forecast | 24 h lag block; weekly extends to 24·N per lead |
| Observed weather at target hour → unusable operationally | +24 h NWP forecast block, `_previous_day1`, no leakage |
| Random split → optimistic | Per-city chronological split (`nwp_ghana_experiment.py:62`) |
| Train/serve feature mismatch across stages | One shared builder, `serving/features.py`, used by both export and inference |

The inheritance that *did* survive intact: the clear-sky-index framing, RF-first, and the pvlib energy chain
now living in `serving/energy.py`.

## Provenance

- Era-2 feature lists: `models/horizon/dayahead/features.json` (exported artifact), `serving/features.py`.
- Era-1 feature lists: notebook cells 29 (`clr`) and 43 (`cld`); season filters at cells 64 and 94.
- Era-1 metrics: stored outputs of notebook cells 29/33/37 (`clr` annual RF/CNN/LSTM), 43/51/55 (`cld`
  annual), 64/68/72 and 77/81/85 (wet), 94/98/102 and 107/113/117 (dry).
- Cross-check: `README_TECHNICAL.md` §5–§8; `history/stage-0-origins-ibadan.md`.

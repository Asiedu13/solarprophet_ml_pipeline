# Accra (Ghana) Replication — Results & Methodology Report

**Date:** 2026-06-30
**Author:** generated for Prince Asiedu
**Scope:** Replicating the Ibadan solar-radiation forecasting + PV energy pipeline
for **Accra, Ghana**, end-to-end, on NSRDB data.

Related docs: [`README_TECHNICAL.md`](../README_TECHNICAL.md) (full pipeline),
[`ACCRA_RUNBOOK.md`](../ACCRA_RUNBOOK.md) (how to run), and the notebook
[`notebooks/Solar Radiation Prediction - Accra.ipynb`](../notebooks/Solar%20Radiation%20Prediction%20-%20Accra.ipynb).

---

## 1. Goal
Reproduce, for Accra, the exact methodology used for Ibadan: a **two-stage** machine-learning
forecast of solar radiation (weather → clearsky → actual DHI/DNI/GHI), then a **PVLIB** energy
simulation — and answer the design question of whether one model can serve all of Ghana via
lat/lon, or whether per-region models are needed.

## 2. Key investigation findings (decided before building)

1. **One model cannot generalize across Ghana by lat/lon.** In the NSRDB CSVs, latitude/longitude
   live only in the 2 metadata header rows (stripped by `skiprows=2`); the per-row data has no
   lat/lon column, and the model features are purely meteorological/temporal. Geography is never
   an input, so a model only "knows" the single point it was trained on. → **per-region models**.

2. **Granularity = per-region (strong) × per-season (modest), not per-month.** `Month` is already
   a feature, and Ghana has only 3 years of data, so per-month slices would be data-starved and
   overfit. Backend routing: `region → (season from month) → model set`.

3. **Data constraint.** Ghana is covered only by NSRDB **Meteosat Prime Meridian (PSM v4)**,
   **2017–2019** (3 years), 4 km / 15-min (downloaded at 60-min to match Ibadan). No NSRDB product
   has more history for Ghana; TMY/TGY/TDY are single typical-years (useful only for PV sizing).
   Same 3-year window applies to *every* Ghana region (same satellite disc).

4. **Validation split.** Train/test on **2017–2018** (internal 80/20), hold out **2019** as the
   unseen validation year (mirrors Ibadan's 2005–2021 train / 2022 hold-out).

## 3. Data

- **Source:** NSRDB Meteosat Prime Meridian (PSM v4), point **5.6037°N, −0.1870°E** (Accra centre,
  elevation 55 m, Time Zone GMT).
- **Files:** `datasets/accra/2017.csv … 2019.csv` (~908 KB each), downloaded via
  `datasets/fetch_nsrdb_ghana.py`.
- **Format check:** identical column *set* to the Ibadan files (22 columns, different order, which
  is irrelevant since the pipeline selects by name); 2 metadata header rows; timestamps on `:30`
  (so `round_half_hour=True` is correct).
- **Merged:** 26,280 hourly rows = 3 years × 8,760 h.
- **Derived:** `merged_data.csv`, `training_data.csv` (2017–2018), `validation_data.csv` (2019).

## 4. Method (unchanged from Ibadan)

- **Stage 1 (clearsky):** weather → `Clearsky DHI/DNI/GHI`.
- **Stage 2 (cloudy/actual):** weather + predicted clearsky + `Cloud Type` → `DHI/DNI/GHI`.
- **Models:** Random Forest (`MultiOutputRegressor(RandomForestRegressor(100))`); CNN/LSTM are
  optional and were **skipped this run** (TensorFlow not installed — see §8).
- **Scaling:** `StandardScaler` (features), `MinMaxScaler` (targets).
- **Scenarios:** annual, wet (May–Oct), dry (Nov–Apr) — Ibadan's split kept for faithfulness.
- **Metrics:** MSE, RMSE, MAE, nRMSE, MASE, R².
- **Preprocessing reused:** half-hour rounding, daylight filter (7 ≤ Hour ≤ 18), NaN drop,
  `Fill Flag != 4` for the cloudy stage.

## 5. Results

### 5.1 Test set (2017–2018, 80/20) — Random Forest

**Clearsky stage**
| Scenario | Target | nRMSE | R² |
|---|---|---|---|
| Annual | Clearsky GHI | 0.038 | 0.995 |
| Annual | Clearsky DNI | 0.148 | 0.919 |
| Annual | Clearsky DHI | 0.177 | 0.903 |
| Dry | Clearsky GHI | 0.050 | 0.993 |
| Wet | Clearsky GHI | 0.028 | 0.997 |

**Cloudy / actual stage**
| Scenario | GHI nRMSE | DNI nRMSE | DHI nRMSE | GHI R² |
|---|---|---|---|---|
| **Annual** | 0.141 | 0.268 | 0.172 | 0.949 |
| **Wet** | 0.208 | 0.398 | 0.219 | 0.902 |
| **Dry** | 0.113 | 0.217 | 0.152 | 0.970 |

Pattern matches Ibadan: dry season easiest, wet season hardest, DNI the hardest component.

### 5.2 Validation on the 2019 hold-out (annual RF, two-stage, truly unseen)
| Target | RMSE (W/m²) | MAE | nRMSE | R² |
|---|---|---|---|---|
| GHI | 82.5 | 48.8 | **0.193** | 0.916 |
| DHI | 67.0 | 45.5 | 0.286 | 0.803 |
| DNI | 113.3 | 79.9 | 0.419 | 0.792 |

Accra's validation GHI nRMSE (0.193) is essentially identical to Ibadan's reported annual GHI
nRMSE (0.19) — the replication holds up on unseen data.

> **Why these numbers are higher than the §5.1 test set** (e.g. DNI 0.419 here vs 0.268 in
> §5.1): two reasons. (1) **Different data** — §5.1 is a random split *within* the 2017–2018
> training years; this is the **unseen 2019** year. (2) **Error propagation** — §5.1 scores the
> cloudy model using the *actual* clearsky values as inputs, whereas this is the true **two-stage**
> pipeline where stage-1 *predicts* clearsky and that error feeds stage-2. DNI, the most
> cloud-sensitive component, is hit hardest. The §5.2 figures are the realistic, honest ones to quote.

### 5.3 Annual vs seasonal (decision)
On the 2019 hold-out, the single **annual** model beat the wet/dry seasonal approach on every metric:

| Approach | GHI nRMSE | DNI nRMSE | DHI nRMSE |
|---|---|---|---|
| **Annual** | **0.193** | **0.419** | **0.286** |
| Seasonal | 0.199 | 0.427 | 0.295 |

**Recommendation: use the annual model for Accra.** With only 2 training years, the data lost to
per-season slicing outweighs the benefit of specialization. (Both are saved; this is a defensible,
data-backed choice for the dissertation.)

### 5.4 PV energy (PVLIB, 2019 predicted irradiance)
Single **Trina TSM-500DE18M-II** (500 W) panel + **Fronius Primo GEN24 3.8** inverter, tilt = latitude,
azimuth 180°, albedo 0.155, Haydavies transposition, Faiman cell temperature:

| Metric | Value |
|---|---|
| Total AC energy | **705.8 kWh/year** |
| Specific yield | **1,411 kWh per kW installed** |
| Mean daily | 1.93 kWh/day |
| Best day | 2.75 kWh (16 Sep 2019) |

~1,400 kWh/kWp is a realistic specific yield for coastal West Africa.

## 6. Architecture for a backend
`region → (season inferred from month) → load that region's model set → two-stage RF predict
→ optional PVLIB`. For Accra specifically, route month→annual model (per §5.3). The FastAPI
blueprint in `README_TECHNICAL.md` §10 applies directly; point it at `models/accra/`.

## 7. Artifacts produced
- `datasets/accra/{2017,2018,2019}.csv`, `merged_data.csv`, `training_data.csv`, `validation_data.csv`
- `models/accra/` — 6 RF model sets + their scalers (18 `.pkl` files), named
  `{clr|cld}_{annual|wet|dry}_rf.pkl` (+ `feature_scaler_*`, `target_scaler_*`)
- `notebooks/Solar Radiation Prediction - Accra.ipynb` — executed, with plots
- `datasets/fetch_nsrdb_ghana.py`, `requirements.txt`, `ACCRA_RUNBOOK.md`

## 8. Caveats & follow-ups
- **CNN/LSTM not trained** — TensorFlow didn't install (network DNS issue, not a Python 3.13
  incompatibility). To add: `pip install tensorflow`, then re-run the notebook; they train and
  save automatically. RF was the selected best model in Ibadan regardless.
- **3-year data limit** is inherent to NSRDB's Ghana coverage; for a longer record, a non-NSRDB
  source (CAMS / PVGIS / ERA5) would be required.
- **Accra is bimodal** (two rainy seasons) unlike Ibadan; the kept May–Oct/Nov–Apr split is a
  simplification, but §5.3 shows the annual model is preferable here anyway.
- **Security:** the NREL API key used for the download appeared in the working transcript and
  should be regenerated.

## 9. How to reproduce
See [`ACCRA_RUNBOOK.md`](../ACCRA_RUNBOOK.md). In short: install `requirements.txt`, set an NREL
API key, run `python datasets/fetch_nsrdb_ghana.py`, then run the notebook top-to-bottom. To
target another region (Kumasi, Tamale, …), re-run the fetch with `--lat/--lon/--out` and update
the notebook's CONFIG cell.
</content>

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
- **Features:** temporal + meteorological inputs **plus `Solar Zenith Angle`** — the sun's
  geometry, which physically governs the components (`GHI ≈ DHI + DNI·cos(zenith)`). It is a
  Stage-1 feature and therefore flows into Stage 2 as well. (Added after the first run; effect
  is small but it is a physically principled, confound-removing input — see §5.5.)
- **Models:** Random Forest (`MultiOutputRegressor(RandomForestRegressor(100))`) — selected.
  CNN and LSTM were **also trained** (TensorFlow 2.21.0) but RF stayed best across the board,
  matching Ibadan.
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
| Annual | Clearsky GHI | 0.036 | 0.996 |
| Annual | Clearsky DNI | 0.158 | 0.907 |
| Annual | Clearsky DHI | 0.181 | 0.898 |
| Dry | Clearsky GHI | 0.049 | 0.994 |
| Wet | Clearsky GHI | 0.026 | 0.998 |

**Cloudy / actual stage**
| Scenario | GHI nRMSE | DNI nRMSE | DHI nRMSE | GHI R² |
|---|---|---|---|---|
| **Annual** | 0.142 | 0.269 | 0.173 | 0.948 |
| **Wet** | 0.207 | 0.399 | 0.222 | 0.903 |
| **Dry** | 0.118 | 0.215 | 0.156 | 0.967 |

Pattern matches Ibadan: dry season easiest, wet season hardest, DNI the hardest component.

### 5.2 Validation on the 2019 hold-out (annual RF, two-stage, truly unseen)
| Target | RMSE (W/m²) | MAE | nRMSE | R² |
|---|---|---|---|---|
| GHI | 83.4 | 49.0 | **0.195** | 0.914 |
| DHI | 65.5 | 44.4 | 0.279 | 0.812 |
| DNI | 112.5 | 80.1 | 0.416 | 0.795 |

Accra's validation GHI nRMSE (0.195) is essentially identical to Ibadan's reported annual GHI
nRMSE (0.19) — the replication holds up on unseen data.

> **Why these numbers are higher than the §5.1 test set** (e.g. DNI 0.416 here vs 0.269 in
> §5.1): two reasons. (1) **Different data** — §5.1 is a random split *within* the 2017–2018
> training years; this is the **unseen 2019** year. (2) **Error propagation** — §5.1 scores the
> cloudy model using the *actual* clearsky values as inputs, whereas this is the true **two-stage**
> pipeline where stage-1 *predicts* clearsky and that error feeds stage-2. DNI, the most
> cloud-sensitive component, is hit hardest. The §5.2 figures are the realistic, honest ones to quote.

### 5.3 Annual vs seasonal (decision)
On the 2019 hold-out, the single **annual** model beat the wet/dry seasonal approach on every metric:

| Approach | GHI nRMSE | DNI nRMSE | DHI nRMSE |
|---|---|---|---|
| **Annual** | **0.195** | **0.416** | **0.279** |
| Seasonal | 0.199 | 0.426 | 0.290 |

**Recommendation: use the annual model for Accra.** With only 2 training years, the data lost to
per-season slicing outweighs the benefit of specialization. (Both are saved; this is a defensible,
data-backed choice for the dissertation.)

### 5.5 Effect of adding `Solar Zenith Angle`
Zenith was added as a feature after the first run, since it physically governs the radiation
split (`GHI ≈ DHI + DNI·cos(zenith)`). On the 2019 hold-out the effect is **small and mixed**:
DHI nRMSE improved 0.286 → 0.279 and DNI 0.419 → 0.416, while GHI nudged 0.193 → 0.195. The
test-set (§5.1) numbers are likewise essentially unchanged. It is kept regardless — a
principled, low-cost input that removes a geometric confound, which is the defensible choice for
the dissertation even when the measured gain is marginal.

### 5.4 PV energy (PVLIB, 2019 predicted irradiance)
Single **Trina TSM-500DE18M-II** (500 W) panel + **Fronius Primo GEN24 3.8** inverter, tilt = latitude,
azimuth 180°, albedo 0.155, Haydavies transposition, Faiman cell temperature:

| Metric | Value |
|---|---|
| Total AC energy | **704.0 kWh/year** |
| Specific yield | **1,408 kWh per kW installed** |
| Mean daily | 1.93 kWh/day |
| Best day | 2.76 kWh (16 Sep 2019) |

~1,400 kWh/kWp is a realistic specific yield for coastal West Africa.

## 6. Architecture for a backend
`region → (season inferred from month) → load that region's model set → two-stage RF predict
→ optional PVLIB`. For Accra specifically, route month→annual model (per §5.3). The FastAPI
blueprint in `README_TECHNICAL.md` §10 applies directly; point it at `models/accra/`.

## 7. Artifacts produced
- `datasets/accra/{2017,2018,2019}.csv`, `merged_data.csv`, `training_data.csv`, `validation_data.csv`
- `models/accra/` — for each of the 6 stage×scenario combos (`{clr|cld}_{annual|wet|dry}`),
  an RF (`_rf.pkl`), a CNN (`_cnn.keras`) and an LSTM (`_lstm.keras`), each with its own
  `feature_scaler_*`/`target_scaler_*.pkl`. RF is the served model; all features now include
  `Solar Zenith Angle`.
- `notebooks/Solar Radiation Prediction - Accra.ipynb` — executed, with plots
- `datasets/fetch_nsrdb_ghana.py`, `pyproject.toml`, `ACCRA_RUNBOOK.md`

## 8. Caveats & follow-ups
- **CNN/LSTM trained** (TensorFlow 2.21.0) and saved alongside RF, but RF remained the best
  model across every stage/scenario/component — consistent with Ibadan, so RF is the one quoted
  and served. (No GPU on native Windows for TF ≥ 2.11; CPU training is fine at this data size.)
- **3-year data limit** is inherent to NSRDB's Ghana coverage; for a longer record, a non-NSRDB
  source (CAMS / PVGIS / ERA5) would be required.
- **Accra is bimodal** (two rainy seasons) unlike Ibadan; the kept May–Oct/Nov–Apr split is a
  simplification, but §5.3 shows the annual model is preferable here anyway.
- **Security:** the NREL API key used for the download appeared in the working transcript and
  should be regenerated.

## 9. How to reproduce
See [`ACCRA_RUNBOOK.md`](../ACCRA_RUNBOOK.md). In short: `uv sync --all-extras`, set an NREL
API key, run `uv run python datasets/fetch_nsrdb_ghana.py`, then run the notebook top-to-bottom. To
target another region (Kumasi, Tamale, …), re-run the fetch with `--lat/--lon/--out` and update
the notebook's CONFIG cell.
</content>

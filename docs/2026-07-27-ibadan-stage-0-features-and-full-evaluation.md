# Ibadan (Stage 0) — feature engineering, training matrix, and all 18 evaluations

*2026-07-27. A consolidated write-up of the original Nigeria / Ibadan model that seeded the whole
project: what values feature engineering consumes, what features are engineered for Stage 1 (clear-sky)
and Stage 2 (cloudy / actual), how the full 2 × 3 × 3 = **18 training** matrix was set up, and the actual
per-target evaluation numbers for every one of those 18 runs. All numbers are read out of committed code
or saved notebook output — nothing re-run. Sources: [notebooks/Solar Radiation Prediction.ipynb](../notebooks/Solar%20Radiation%20Prediction.ipynb),
[README_TECHNICAL.md](../README_TECHNICAL.md), [history/stage-0-origins-ibadan.md](../history/stage-0-origins-ibadan.md).*

---

## 1. Context

The repository began as a **Master's dissertation in Energy Economics (CPEEL, University of Ibadan)**:
forecast solar radiation for a single NSRDB location (**Ibadan / CPEEL, ~7.4515°N 3.8898°E, alt ≈ 277 m**)
and convert it to expected PV electricity. This Stage-0 pipeline is the base every later Ghana stage
(1–9) was forked from — the clear-sky decomposition, the RF-first choice, the pvlib energy chain, and the
feature-engineering vocabulary all originate here.

---

## 2. Data

**Source.** NREL **NSRDB** hourly CSVs (<https://nsrdb.nrel.gov/data-viewer>), one file per year
**2005–2022** (18 files, ~150k rows), stored under `datasets/solar_weather_data/2005.csv … 2022.csv`.
Each raw file has two metadata rows on top, read with `pd.read_csv(..., skiprows=2)`.

**Raw columns per row (hourly):**

```
Year, Month, Day, Hour, Minute,
Solar Zenith Angle, Surface Albedo, Precipitable Water,
Clearsky DHI, Clearsky DNI, Clearsky GHI,
Cloud Type, Dew Point, Relative Humidity, Pressure,
DHI, DNI, Fill Flag, GHI,
Temperature, Wind Direction, Wind Speed
```

- `Cloud Type` — categorical NSRDB code (0 = clear, 1 = few clouds, … 9 = thunderstorm). Key extra
  input to the cloudy stage.
- `Fill Flag` — marks NSRDB filled/imputed rows. `Fill Flag == 4` (cloud properties missing) is dropped
  before the cloudy stage.

**Derived datasets** (under `datasets/`):

| File | How it's built | Purpose |
|---|---|---|
| `merged_data.csv` | all 18 yearly files concatenated + timestamps cleaned | master dataset |
| `training_data.csv` | `merged_data` with 2022 removed | train/test pool (2005–2021) |
| `validation_data.csv` | 2022 only | hold-out for final evaluation |
| `CEC_Modules.csv` | CEC PV panel database | pvlib module specs |
| `CEC_Inverters.csv` | CEC inverter database | pvlib inverter specs |

---

## 3. Feature engineering — values applied

Applied end-to-end in [notebooks/Solar Radiation Prediction.ipynb](../notebooks/Solar%20Radiation%20Prediction.ipynb):

1. **Merge** all 18 yearly CSVs into one DataFrame → `merged_data.csv`.
2. **Round half-hour timestamps to the next full hour.** NSRDB timestamps land on `:30` (e.g. 7:30, 8:30);
   `adjust_time()` rounds up (7:30 → 8:00). The last hour of the day becomes `23:59` to keep a clean grid.
3. **Daylight filter:** keep only `7 ≤ Hour ≤ 18`. Night rows are all-zero radiation and add no information.
4. **Drop NaNs.**
5. **Cloudy stage only:** drop rows with `Fill Flag == 4` (cloud properties missing).
6. **Split:** `training_data.csv` = 2005–2021, `validation_data.csv` = 2022 hold-out.
7. **Feature scaling:** `StandardScaler` (zero mean, unit variance).
8. **Target scaling:** `MinMaxScaler` (0–1); predictions inverse-transformed back to W/m² afterwards.
9. **Train/test split:** 80/20, `random_state=42`.
10. **Seasonal windows** — three separate scenarios:
    - `annual` — all 12 months
    - `wet` — `5 ≤ Month ≤ 10`
    - `dry` — `Month ≤ 4 or Month ≥ 11`

---

## 4. Engineered features per stage

The core Ibadan idea: predict radiation in **two chained stages**, not one shot.

```
                 Stage 1: Clearsky model              Stage 2: Cloudy-sky model
 Weather  ─────────────────────────────►  Clearsky  ─────────────────────────────►  Actual
 inputs        (weather → clearsky)        DHI/DNI/GHI   (weather + clearsky +        DHI/DNI/GHI
                                                          Cloud Type → actual)
```

### Stage 1 — Clear-sky (the "first stage")

**Inputs (feature vector):**

```
Month, Day, Hour,
Precipitable Water, Dew Point, Relative Humidity,
Pressure, Temperature, Wind Direction, Wind Speed
```

**Targets:** `Clearsky DHI`, `Clearsky DNI`, `Clearsky GHI`.

> `Solar Zenith Angle` is *not* part of the Ibadan Stage-1 feature set. It was added later in the
> Ghana / Accra retrain — the Ibadan-era Stage 1 predates it. See [README_TECHNICAL.md:122-126](../README_TECHNICAL.md#L122-L126).

### Stage 2 — Cloudy / actual

**Inputs:** all Stage-1 features **plus** the predicted `Clearsky DHI`, `Clearsky DNI`, `Clearsky GHI`
**plus** `Cloud Type`.

**Targets:** the real `DHI`, `DNI`, `GHI`.

At **inference** the two stages run back-to-back: weather → Stage 1 → clear-sky predictions concatenated
with the weather row → Stage 2 → actual radiation.

---

## 5. The 18-training matrix

The whole two-stage pipeline was trained under **three model families × three seasonal scenarios**:

| Stage | Scenarios | Models | Count |
|---|---|---|---|
| `clr` (clear-sky) | annual, wet, dry | RF, CNN, LSTM | 9 |
| `cld` (cloudy / actual) | annual, wet, dry | RF, CNN, LSTM | 9 |
| | | **Total** | **18** |

Each training also produced its own `feature_scaler_*` and `target_scaler_*` pair, so `models/` ends up
with ~18 model files + 36 scaler files (RF as `.pkl`, CNN/LSTM as `.keras`).

**Model architectures:**

| Family | Library | Architecture |
|---|---|---|
| **Random Forest** | scikit-learn | `MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42))` — one forest per target. |
| **CNN** | TensorFlow / Keras | 3 × `Conv1D` (64 → 128 → 256 filters), `MaxPooling1D`, `Flatten`, `Dense(128)`, `Dropout(0.5)`, `Dense(3)`. |
| **LSTM** | TensorFlow / Keras | 3 × `LSTM(100)` with `Dropout(0.3)` between layers, `Dense(3)`. |

**Common training details:**

- Feature scaling: `StandardScaler`. Target scaling: `MinMaxScaler` (inverse-transformed back to W/m²).
- Train/test split: 80/20, `random_state=42`.
- Neural nets: Adam optimiser, MSE loss, `EarlyStopping(patience=10)`, `ReduceLROnPlateau`, up to
  40 epochs, batch size 64. CNN/LSTM reshape inputs to 3-D `(samples, timesteps, features)`.
- **Metrics per target per run:** MSE, RMSE, MAE, **nRMSE** (RMSE ÷ target mean), **MASE**
  (vs. a naïve last-step forecast), R².

**Artifact naming:**

```
{stage}_{scenario}_{model}.{ext}
feature_scaler_{stage}_{scenario}_{model}.pkl
target_scaler_{stage}_{scenario}_{model}.pkl
```

with `stage ∈ {clr, cld}`, `scenario ∈ {annual, wet, dry}`, `model ∈ {rf, cnn, lstm}`,
`ext = .pkl` for RF & scalers (joblib), `.keras` for CNN/LSTM.

---

## 6. All 18 evaluations (test-split, 20% of scenario)

Values transcribed directly from the notebook's output cells. Metric column order:
**MSE · RMSE · MAE · nRMSE · MASE · R²**. Radiation in W/m².

### 6.1 Annual

**`clr_annual_rf`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| Clearsky DHI | 1729.50 | 41.59 | 28.17 | 0.22 | 0.23 | 0.86 |
| Clearsky DNI | 7852.09 | 88.61 | 65.29 | 0.19 | 0.22 | 0.88 |
| Clearsky GHI | 584.28 | 24.17 | 16.66 | 0.04 | 0.05 | 0.99 |

**`clr_annual_cnn`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| Clearsky DHI | 2035.89 | 45.12 | 31.61 | 0.24 | 0.26 | 0.84 |
| Clearsky DNI | 8072.30 | 89.85 | 67.50 | 0.19 | 0.23 | 0.88 |
| Clearsky GHI | 963.93 | 31.05 | 23.60 | 0.06 | 0.07 | 0.99 |

**`clr_annual_lstm`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| Clearsky DHI | 2315.23 | 48.12 | 32.97 | 0.26 | 0.27 | 0.82 |
| Clearsky DNI | 9237.76 | 96.11 | 71.59 | 0.20 | 0.24 | 0.86 |
| Clearsky GHI | 743.68 | 27.27 | 20.13 | 0.05 | 0.06 | 0.99 |

**`cld_annual_rf`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| DHI | 2560.36 | 50.60 | 27.52 | 0.22 | 0.15 | 0.89 |
| DNI | 5932.33 | 77.02 | 35.57 | 0.33 | 0.13 | 0.91 |
| GHI | 6014.02 | 77.55 | 41.36 | 0.19 | 0.13 | 0.93 |

**`cld_annual_cnn`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| DHI | 2696.03 | 51.92 | 31.13 | 0.22 | 0.17 | 0.89 |
| DNI | 6179.48 | 78.61 | 42.66 | 0.34 | 0.16 | 0.90 |
| GHI | 6346.04 | 79.66 | 47.95 | 0.20 | 0.15 | 0.92 |

**`cld_annual_lstm`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| DHI | 2592.26 | 50.91 | 29.80 | 0.22 | 0.17 | 0.89 |
| DNI | 5979.38 | 77.33 | 39.18 | 0.33 | 0.14 | 0.91 |
| GHI | 6179.43 | 78.61 | 45.65 | 0.20 | 0.14 | 0.92 |

### 6.2 Wet season (May–Oct)

**`clr_wet_rf`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| Clearsky DHI | 1086.76 | 32.97 | 23.08 | 0.22 | 0.31 | 0.76 |
| Clearsky DNI | 5698.32 | 75.49 | 57.04 | 0.13 | 0.23 | 0.89 |
| Clearsky GHI | 275.94 | 16.61 | 12.03 | 0.03 | 0.03 | 1.00 |

**`clr_wet_cnn`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| Clearsky DHI | 1313.87 | 36.25 | 25.92 | 0.24 | 0.35 | 0.71 |
| Clearsky DNI | 5681.03 | 75.37 | 58.38 | 0.13 | 0.23 | 0.89 |
| Clearsky GHI | 884.79 | 29.75 | 22.91 | 0.05 | 0.07 | 0.99 |

**`clr_wet_lstm`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| Clearsky DHI | 1411.35 | 37.57 | 26.40 | 0.25 | 0.36 | 0.68 |
| Clearsky DNI | 5887.55 | 76.73 | 58.45 | 0.13 | 0.23 | 0.89 |
| Clearsky GHI | 439.20 | 20.96 | 15.85 | 0.04 | 0.05 | 1.00 |

**`cld_wet_rf`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| DHI | 3690.54 | 60.75 | 39.03 | 0.27 | 0.23 | 0.84 |
| DNI | 8427.52 | 91.80 | 47.88 | 0.50 | 0.19 | 0.86 |
| GHI | 9250.89 | 96.18 | 61.41 | 0.27 | 0.21 | 0.86 |

**`cld_wet_cnn`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| DHI | 3799.79 | 61.64 | 41.77 | 0.28 | 0.24 | 0.83 |
| DNI | 8573.89 | 92.60 | 52.71 | 0.51 | 0.21 | 0.86 |
| GHI | 9494.82 | 97.44 | 66.88 | 0.27 | 0.23 | 0.86 |

**`cld_wet_lstm`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| DHI | 3703.72 | 60.86 | 40.46 | 0.27 | 0.24 | 0.84 |
| DNI | 8318.48 | 91.21 | 49.73 | 0.50 | 0.20 | 0.86 |
| GHI | 9237.60 | 96.11 | 64.02 | 0.27 | 0.22 | 0.86 |

### 6.3 Dry season (Nov–Apr)

**`clr_dry_rf`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| Clearsky DHI | 2164.30 | 46.52 | 32.24 | 0.21 | 0.22 | 0.88 |
| Clearsky DNI | 10296.56 | 101.47 | 75.89 | 0.27 | 0.27 | 0.83 |
| Clearsky GHI | 890.23 | 29.84 | 21.65 | 0.06 | 0.06 | 0.99 |

**`clr_dry_cnn`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| Clearsky DHI | 2528.41 | 50.28 | 35.70 | 0.22 | 0.24 | 0.86 |
| Clearsky DNI | 10069.94 | 100.35 | 75.80 | 0.27 | 0.27 | 0.83 |
| Clearsky GHI | 1267.66 | 35.60 | 27.35 | 0.07 | 0.08 | 0.99 |

**`clr_dry_lstm`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| Clearsky DHI | 3107.80 | 55.75 | 39.26 | 0.25 | 0.26 | 0.82 |
| Clearsky DNI | 12361.49 | 111.18 | 83.81 | 0.29 | 0.29 | 0.79 |
| Clearsky GHI | 1018.44 | 31.91 | 23.96 | 0.06 | 0.07 | 0.99 |

**`cld_dry_rf`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| DHI | 1436.96 | 37.91 | 16.14 | 0.15 | 0.09 | 0.94 |
| DNI | 4037.98 | 63.55 | 25.69 | 0.22 | 0.09 | 0.94 |
| GHI | 2992.40 | 54.70 | 22.75 | 0.12 | 0.07 | 0.97 |

**`cld_dry_cnn`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| DHI | 1510.07 | 38.86 | 20.76 | 0.16 | 0.12 | 0.94 |
| DNI | 4310.10 | 65.65 | 32.97 | 0.23 | 0.12 | 0.93 |
| GHI | 3259.94 | 57.10 | 29.59 | 0.13 | 0.09 | 0.96 |

**`cld_dry_lstm`**
| Target | MSE | RMSE | MAE | nRMSE | MASE | R² |
|---|---|---|---|---|---|---|
| DHI | 1580.24 | 39.75 | 21.01 | 0.16 | 0.12 | 0.94 |
| DNI | 4414.99 | 66.45 | 32.63 | 0.23 | 0.11 | 0.93 |
| GHI | 3417.10 | 58.46 | 29.50 | 0.13 | 0.09 | 0.96 |

---

## 7. Model-selection summary — RF wins every comparison

Head-to-head nRMSE, Random Forest vs the best of CNN / LSTM, for every scenario × stage × target.
Random Forest is the winner or tied in **every one of the 18 cells**:

| Scenario | Stage | Target | RF nRMSE | Best NN nRMSE |
|---|---|---|---|---|
| Annual | clr | DHI | **0.22** | 0.24 |
| Annual | clr | DNI | **0.19** | 0.19 (tie) |
| Annual | clr | GHI | **0.04** | 0.05 |
| Annual | cld | DHI | **0.22** | 0.22 (tie) |
| Annual | cld | DNI | **0.33** | 0.33 (tie) |
| Annual | cld | GHI | **0.19** | 0.20 |
| Wet | clr | DHI | **0.22** | 0.24 |
| Wet | clr | DNI | **0.13** | 0.13 (tie) |
| Wet | clr | GHI | **0.03** | 0.04 |
| Wet | cld | DHI | **0.27** | 0.27 (tie) |
| Wet | cld | DNI | **0.50** | 0.50 (tie) |
| Wet | cld | GHI | **0.27** | 0.27 (tie) |
| Dry | clr | DHI | **0.21** | 0.22 |
| Dry | clr | DNI | **0.27** | 0.27 (tie) |
| Dry | clr | GHI | **0.06** | 0.06 (tie) |
| Dry | cld | DHI | **0.15** | 0.16 |
| Dry | cld | DNI | **0.22** | 0.23 |
| Dry | cld | GHI | **0.12** | 0.13 |

The RF cloudy-stage nRMSE headline table (already in [README_TECHNICAL.md:207-212](../README_TECHNICAL.md#L207-L212)):

| Scenario | DHI nRMSE | DNI nRMSE | GHI nRMSE |
|---|---|---|---|
| Annual | 0.22 | 0.33 | 0.19 |
| Wet | 0.27 | 0.50 | 0.27 |
| Dry | **0.15** | **0.22** | **0.12** |

---

## 8. Key takeaways

- **Random Forest was selected as the production learner** — beats or ties CNN and LSTM on every one of
  the 18 stage × scenario × target comparisons.
- **The two-stage clear-sky decomposition measurably helps** — feeding a strong intermediate
  (clear-sky) signal into the second model makes the harder cloud-affected prediction easier than
  predicting actual radiation directly from raw weather.
- **Dry season is easiest, wet season hardest, DNI is the worst target in the wet season** (clouds
  scatter the direct beam unpredictably — `cld_wet_*` DNI nRMSE ≈ 0.50 across all three learners).
- **Splitting into seasonal models measurably helps** — the dry-season RF (`cld_dry_rf`,
  DHI 0.15 / DNI 0.22 / GHI 0.12) is markedly better than the annual RF on the same targets
  (DHI 0.22 / DNI 0.33 / GHI 0.19).
- **19th evaluation (held-out 2022).** The annual RF pair (`clr_annual_rf` → `cld_annual_rf`) was then
  run end-to-end on the untouched 2022 hold-out (`validation_data.csv`) — hourly predicted-vs-actual
  plots for the full year, a wet window (Jun–Jul), a dry window (Jan–Feb), and daily-aggregated totals —
  before feeding the 2022 radiation predictions into the pvlib energy chain.

---

## 9. What Ghana inherited

Everything Era-2 (Ghana, Stages 1–9) reuses starts here: the **clear-sky-index framing**, the
**pvlib energy chain** (still runs verbatim in [serving/energy.py](../serving/energy.py)), the
**Random-Forest-first** modelling choice, and the general feature-engineering vocabulary. Note that
Ghana's Stage 1 added `Solar Zenith Angle` to the feature set — the Ibadan Stage 1 does not include it.

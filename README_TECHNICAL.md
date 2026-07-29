# Solar Energy Forecasting & PV System Modelling — Technical Documentation

> A deep, end-to-end walkthrough of everything in this project: the data, the
> preprocessing, the two-stage machine-learning pipeline, the seasonal models,
> the validation strategy, the PV (photovoltaic) energy simulation with PVLIB,
> and — at the end — a concrete blueprint for putting a **backend system** in
> front of the trained models so other applications can request forecasts.

If you want the friendly, no-jargon version, read [`README_EXPLAINED.md`](./README_EXPLAINED.md).

---

## 1. What this project does (in one paragraph)

It forecasts **solar radiation** (how much sunlight energy hits the ground) for
**Ibadan, Oyo State, Nigeria**, and then converts that forecast into the
**electricity** a real solar-panel system would produce. Radiation is predicted
from ordinary weather variables (temperature, humidity, pressure, wind, etc.)
using machine-learning models. The radiation forecast is then fed into
[**PVLIB**](https://pvlib-python.readthedocs.io/) — an industry-standard solar
modelling library — together with the electrical specifications of real solar
panels and inverters, to estimate the AC energy output of the system.

This was built as an **MSc Energy Economics dissertation** at the **Centre for
Petroleum, Energy Economics, and Law (CPEEL), University of Ibadan**.

---

## 2. The three radiation components

Everything in this project revolves around three numbers, each measured in
**watts per square metre (W/m²)**:

| Symbol | Name | Meaning |
|--------|------|---------|
| **GHI** | Global Horizontal Irradiance | Total sunlight on a flat horizontal surface (the headline number). |
| **DNI** | Direct Normal Irradiance | Sunlight coming straight from the sun's disc (drives concentrating systems and tilted panels). |
| **DHI** | Diffuse Horizontal Irradiance | Sunlight scattered by the atmosphere/clouds arriving from the whole sky. |

Physically, `GHI ≈ DHI + DNI × cos(solar zenith angle)`. The models predict all
three because the PV simulation needs each one separately.

Each component also comes in a **"Clearsky"** flavour (`Clearsky GHI`, etc.) —
the radiation you would get if the sky were perfectly clear. The difference
between clearsky and actual radiation is essentially the effect of clouds.

---

## 3. Data

### 3.1 Source
- **National Solar Radiation Database (NSRDB)** from **NREL** — <https://nsrdb.nrel.gov/data-viewer>.
- One CSV per year, **2005–2022** (18 files), stored in
  `datasets/solar_weather_data/2005.csv … 2022.csv`.
- Each raw file has **two metadata rows** on top (location, timezone, elevation),
  so they are read with `pd.read_csv(..., skiprows=2)`.
- The target location is **CPEEL, University of Ibadan**: latitude
  `7.451541…`, longitude `3.889851…`, altitude ≈ 277 m.

### 3.2 Columns in the merged dataset
After merging, every row is one hour of one day and contains:

```
Year, Month, Day, Hour, Minute,
Solar Zenith Angle, Surface Albedo, Precipitable Water,
Clearsky DHI, Clearsky DNI, Clearsky GHI,
Cloud Type, Dew Point, Relative Humidity, Pressure,
DHI, DNI, Fill Flag, GHI,
Temperature, Wind Direction, Wind Speed
```

- **`Cloud Type`** is a categorical code (0 = clear, 1 = few clouds, … 9 =
  thunderstorm, etc.). It is the key extra input for the "cloudy sky" stage.
- **`Fill Flag`** marks rows where NSRDB had to fill in missing data;
  `Fill Flag == 4` means cloud properties were missing, and those rows are
  dropped before training the cloudy-sky models.

### 3.3 Derived datasets (in `datasets/`)
| File | How it is made | Purpose |
|------|----------------|---------|
| `merged_data.csv` | all 18 yearly files concatenated, timestamps cleaned | master dataset |
| `training_data.csv` | `merged_data` with **year 2022 removed** | model training/testing (2005–2021) |
| `validation_data.csv` | **only year 2022** | unseen hold-out for final evaluation |
| `CEC_Modules.csv` | California Energy Commission module database | PV panel specs for PVLIB |
| `CEC_Inverters.csv` | CEC inverter database | inverter specs for PVLIB |

---

## 4. Preprocessing pipeline

The notebook (`notebooks/Solar Radiation Prediction.ipynb`) performs these steps:

1. **Merge** all yearly CSVs into one DataFrame.
2. **Round half-hour timestamps to the nearest hour.** NSRDB timestamps land on
   `:30` (e.g. 7:30, 8:30). `adjust_time()` rounds them up to the next full hour
   (7:30 → 8:00), except the last hour of the day which becomes `23:59`, to keep
   a clean hourly grid.
3. **Save** to `merged_data.csv`.
4. **Filter to daylight hours** — keep only `7 ≤ Hour ≤ 18`. Night-time rows are
   all-zero radiation and add no information ("inutile" data).
5. **Drop NaNs.**
6. **For cloudy-sky models only:** drop rows with `Fill Flag == 4` (missing
   cloud properties).
7. **Split off 2022** as the validation set; everything from 2005–2021 becomes
   the training/testing pool.

---

## 5. The two-stage forecasting architecture

This is the core idea of the project. Radiation is predicted in **two chained
stages** rather than in one shot.

```
                 Stage 1: Clearsky model              Stage 2: Cloudy-sky model
 Weather  ─────────────────────────────►  Clearsky  ─────────────────────────────►  Actual
 inputs        (weather → clearsky)        DHI/DNI/GHI   (weather + clearsky +        DHI/DNI/GHI
                                                          Cloud Type → actual)
```

### Stage 1 — Clearsky forecasting
- **Inputs (features):** `Month, Day, Hour, Solar Zenith Angle, Precipitable Water,
  Dew Point, Relative Humidity, Pressure, Temperature, Wind Direction, Wind Speed`.
  > `Solar Zenith Angle` (the sun's geometry, which governs `GHI ≈ DHI + DNI·cos(zenith)`)
  > is part of the feature set used by the current **Ghana/Accra** models. The original Ibadan
  > models predate it; retrain Ibadan if you want the same input set there.
- **Outputs (targets):** `Clearsky DHI, Clearsky DNI, Clearsky GHI`.
- Learns the "ideal, cloudless" radiation implied by the time of year and
  atmospheric state.

### Stage 2 — Cloudy-sky (actual) forecasting
- **Inputs (features):** all the Stage-1 weather features **plus the predicted
  `Clearsky DHI/DNI/GHI` from Stage 1** **plus `Cloud Type`**.
- **Outputs (targets):** the real `DHI, DNI, GHI`.
- Learns how clouds knock the clearsky radiation down to the true value.

> **Why two stages?** Clearsky radiation is a smooth, almost-deterministic
> function of time and atmosphere, so it is easy to learn accurately. Feeding
> that strong intermediate signal into the second model makes the harder
> cloud-affected prediction much easier than predicting actual radiation
> directly from raw weather.

At **inference time** the two stages are run back-to-back: weather → Stage 1 →
clearsky predictions are concatenated with the weather row → Stage 2 → actual
radiation.

---

## 6. The models

Three model families are trained and compared **for each radiation stage**:

| Model | Library | Architecture summary |
|-------|---------|----------------------|
| **Random Forest (RF)** | scikit-learn | `MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42))` — one forest per target. |
| **CNN** | TensorFlow/Keras | 3× `Conv1D` (64→128→256 filters) with `MaxPooling1D`, `Flatten`, `Dense(128)`, `Dropout(0.5)`, `Dense(3)`. |
| **LSTM** | TensorFlow/Keras | 3× `LSTM(100)` with `Dropout(0.3)` between them, then `Dense(3)`. |

Common training details:
- **Feature scaling:** `StandardScaler` (zero mean, unit variance).
- **Target scaling:** `MinMaxScaler` (0–1 range). Predictions are
  inverse-transformed back to W/m².
- **Train/test split:** 80/20, `random_state=42`.
- **Neural nets:** Adam optimiser, MSE loss, `EarlyStopping` (patience 10) and
  `ReduceLROnPlateau`, up to 40 epochs, batch size 64. CNN/LSTM reshape inputs
  to 3-D `(samples, timesteps, features)`.
- **Metrics computed per target:** MSE, RMSE, MAE, **nRMSE** (RMSE ÷ mean),
  **MASE** (vs. a naïve "same as last step" forecast), and **R²**.

### Scenarios (each gets its own set of models)
The whole two-stage × three-model setup is repeated for three time windows:

| Scenario | Months kept | Rationale |
|----------|-------------|-----------|
| **Annual** | all 12 | one general model |
| **Wet season** | May–October (`5 ≤ Month ≤ 10`) | high cloud variability |
| **Dry season** | Nov–April (`Month ≤ 4 or ≥ 11`) | clearer skies, higher accuracy |

### Saved artefacts (naming convention)
Every trained object is saved under `models/` (the notebook writes to
`../models/`, so create that folder before running). The naming is systematic:

```
{stage}_{scenario}_{model}.{ext}
feature_scaler_{stage}_{scenario}_{model}.pkl
target_scaler_{stage}_{scenario}_{model}.pkl
```
where
- `stage`  ∈ `clr` (clearsky) | `cld` (cloudy/actual)
- `scenario` ∈ `annual` | `wet` | `dry`
- `model` ∈ `rf` | `cnn` | `lstm`
- `ext` = `.pkl` for RF & scalers (joblib), `.keras` for CNN/LSTM.

Examples: `clr_annual_rf.pkl`, `cld_dry_lstm.keras`,
`feature_scaler_cld_wet_rf.pkl`.

> **Note:** the `models/` directory is **not committed** to the repo — it is
> regenerated by running the notebook. This is what a backend would load (§10).

---

## 7. Results & model selection

**Random Forest consistently beat CNN and LSTM** across every scenario and every
radiation component. Reported annual/seasonal nRMSE for the chosen RF model:

| Scenario | DHI nRMSE | DNI nRMSE | GHI nRMSE |
|----------|-----------|-----------|-----------|
| Annual | 0.22 | 0.33 | 0.19 |
| Wet season | 0.27 | 0.50 | 0.27 |
| Dry season | **0.15** | **0.22** | **0.12** |

Takeaways:
- The **dry season** is the easiest to forecast (clearer skies → lower error).
- The **wet season** is hardest, especially **DNI**, because clouds scatter the
  direct beam unpredictably.
- Splitting into seasonal models measurably helps.

**Random Forest** was therefore selected as the production model.

---

## 8. Validation on 2022 (the "Best Model Forecasting" section)

1. The 2022 hold-out (`validation_data.csv`) is loaded — data the models never
   saw during training.
2. The actual radiation columns are stripped out and kept aside as ground truth.
3. The **annual RF** models run the full two-stage pipeline on the 2022 weather:
   clearsky RF → cloudy RF.
4. Predicted vs. actual `DHI/DNI/GHI` are plotted at hourly resolution (full
   year), for sample wet (Jun–Jul) and dry (Jan–Feb) windows, and as
   daily-aggregated totals — to visually confirm the model tracks reality on
   unseen data.

The validated 2022 radiation predictions then become the input to the PV energy
model.

---

## 9. PV energy modelling with PVLIB

The final stage converts predicted radiation into **electricity** for two real
modules, using PVLIB's physical models.

### 9.1 Site & hardware
- **Location:** `pvlib.location.Location(lat=7.4515, lon=3.8898,
  tz='Africa/Lagos', altitude≈280 m, name='CPEEL')`.
- **Modules modelled:**
  - `Trina_Solar_TSM_500DE18M_II` (500 W) — pulled directly from `CEC_Modules.csv`.
  - `Canadian CS3Y-500MS` (500 W) — **not** in the CEC database at the time, so
    its single-diode parameters were reconstructed from the manufacturer
    datasheet using `pvlib.ivtools.sdm.fit_cec_sam`.
- **Inverter:** `Fronius Primo GEN24 3.8` from `CEC_Inverters.csv`.

### 9.2 Physics pipeline
1. **Single-diode / De Soto–CEC model** (`calcparams_cec` + `singlediode`)
   produces the module's **IV and PV curves** under varying irradiance (200–1000
   W/m²) and cell temperature (5–85 °C) — characterising the panel electrically.
2. **`PVSystem`** is configured (`surface_tilt = latitude`, `surface_azimuth =
   180°` i.e. facing the equator/south, SAPM open-rack glass-glass thermal
   parameters).
3. **Transposition:** `get_total_irradiance(..., model='haydavies')` projects the
   horizontal DHI/DNI/GHI onto the tilted panel plane (POA — plane of array),
   using solar position and an albedo of `0.155`.
4. **Cell temperature:** `pvlib.temperature.faiman()` from POA irradiance, air
   temperature, and wind speed.
5. **`ModelChain.run_model_from_poa(data)`** runs the full DC→AC chain.
6. **Outputs:** AC power time series (`modelchain.results.ac`), plotted per-week
   and aggregated to **daily inverter output** with max/average/total kWh
   annotations.

---

## 10. Putting a backend in front of the model

> This section is the requested blueprint for letting **other software talk to
> the trained model** over a network API. Nothing here exists in the repo yet —
> it is a recommended design you can implement.

### 10.1 What the service needs to do

A request carries **weather variables** for one or more timestamps; the service
runs the **two-stage RF pipeline** (and optionally the PVLIB energy step) and
returns predicted radiation (and optionally predicted power).

```
Client (web/mobile/another service)
        │  HTTP POST /forecast  { weather rows }
        ▼
┌───────────────────────────────────────────────┐
│  Backend API (FastAPI)                          │
│   1. validate input                             │
│   2. load cached models + scalers (once)        │
│   3. Stage 1: clearsky RF  → Clearsky DHI/DNI/GHI│
│   4. Stage 2: cloudy RF     → DHI/DNI/GHI        │
│   5. (optional) PVLIB → AC power                 │
│   6. return JSON                                │
└───────────────────────────────────────────────┘
        │  JSON { predictions }
        ▼
Client renders chart / stores result
```

### 10.2 Recommended layout

```
backend/
├── app.py                 # FastAPI app + routes
├── pipeline.py            # load models, run two-stage prediction
├── energy.py              # optional PVLIB wrapper
├── schemas.py             # pydantic request/response models
├── weather.py             # optional OpenWeather fetch + cloud-type mapping
├── models/                # the trained .pkl / .keras artefacts (copied here)
└── requirements.txt
```

### 10.3 The prediction core (`pipeline.py`)

The notebook already contains the exact two-stage inference logic; a backend
just wraps it and **loads the models once at startup** instead of per request.

```python
# pipeline.py
import joblib
import pandas as pd

# choose the scenario set: "annual" | "wet" | "dry"
SCENARIO = "annual"

# NOTE: this list must match the features the loaded models were trained on. The current
# Ghana/Accra models include 'Solar Zenith Angle'; drop it if you point at older Ibadan models.
CLR_FEATURES = ['Month', 'Day', 'Hour', 'Solar Zenith Angle', 'Precipitable Water',
                'Dew Point', 'Relative Humidity', 'Pressure', 'Temperature',
                'Wind Direction', 'Wind Speed']
CLD_FEATURES = CLR_FEATURES + ['Clearsky DHI', 'Clearsky DNI',
                               'Clearsky GHI', 'Cloud Type']

# --- load once (module import time) ---
clr_feat_scaler = joblib.load(f"models/feature_scaler_clr_{SCENARIO}_rf.pkl")
clr_targ_scaler = joblib.load(f"models/target_scaler_clr_{SCENARIO}_rf.pkl")
clr_model       = joblib.load(f"models/clr_{SCENARIO}_rf.pkl")

cld_feat_scaler = joblib.load(f"models/feature_scaler_cld_{SCENARIO}_rf.pkl")
cld_targ_scaler = joblib.load(f"models/target_scaler_cld_{SCENARIO}_rf.pkl")
cld_model       = joblib.load(f"models/cld_{SCENARIO}_rf.pkl")


def forecast(df: pd.DataFrame) -> pd.DataFrame:
    """df must contain CLR_FEATURES + 'Cloud Type' (+ Year/Minute if you want
    timestamps back). Returns df with Clearsky*/DHI/DNI/GHI columns added."""
    # Stage 1 — clearsky
    X1 = clr_feat_scaler.transform(df[CLR_FEATURES])
    clr = clr_targ_scaler.inverse_transform(clr_model.predict(X1))
    df[['Clearsky DHI', 'Clearsky DNI', 'Clearsky GHI']] = clr

    # Stage 2 — cloudy / actual
    X2 = cld_feat_scaler.transform(df[CLD_FEATURES])
    act = cld_targ_scaler.inverse_transform(cld_model.predict(X2))
    df[['DHI', 'DNI', 'GHI']] = act
    return df
```

> **Supplying `Solar Zenith Angle`.** Clients won't generally know it, but it is fully
> determined by site + timestamp, so compute it server-side instead of requiring it in the
> request:
> ```python
> import pvlib, pandas as pd
> def add_zenith(df, lat, lon):
>     idx = pd.to_datetime(df[['Year','Month','Day','Hour','Minute']])
>     sp = pvlib.solarposition.get_solarposition(idx, lat, lon)
>     df['Solar Zenith Angle'] = sp['zenith'].values
>     return df
> ```
> Call `add_zenith(df, lat, lon)` before `forecast(df)`. (If you serve the older Ibadan models
> that were trained without zenith, drop it from `CLR_FEATURES` and skip this step.)

### 10.4 The API (`app.py`)

```python
# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from pipeline import forecast

app = FastAPI(title="Solar Radiation Forecast API")

class WeatherRow(BaseModel):
    Month: int
    Day: int
    Hour: int
    Minute: int = 0
    Year: int = 2024
    Precipitable_Water: float
    Dew_Point: float
    Relative_Humidity: float
    Pressure: float
    Temperature: float
    Wind_Direction: float
    Wind_Speed: float
    Cloud_Type: int

class ForecastRequest(BaseModel):
    rows: list[WeatherRow]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/forecast")
def make_forecast(req: ForecastRequest):
    # pydantic uses underscores; the models expect spaces
    rename = {
        "Precipitable_Water": "Precipitable Water", "Dew_Point": "Dew Point",
        "Relative_Humidity": "Relative Humidity", "Wind_Direction": "Wind Direction",
        "Wind_Speed": "Wind Speed", "Cloud_Type": "Cloud Type",
    }
    df = pd.DataFrame([r.model_dump() for r in req.rows]).rename(columns=rename)
    out = forecast(df)
    cols = ['Year', 'Month', 'Day', 'Hour', 'Minute',
            'Clearsky DHI', 'Clearsky DNI', 'Clearsky GHI', 'DHI', 'DNI', 'GHI']
    return {"predictions": out[cols].round(2).to_dict(orient="records")}
```

Run it:
```bash
uv pip install fastapi uvicorn scikit-learn joblib pandas
uv run uvicorn app:app --host 0.0.0.0 --port 8000
```

Example call:
```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"rows":[{"Month":11,"Day":30,"Hour":12,"Year":2024,
        "Precipitable_Water":4.9,"Dew_Point":21.5,"Relative_Humidity":65,
        "Pressure":1010,"Temperature":31.0,"Wind_Direction":210,
        "Wind_Speed":2.4,"Cloud_Type":1}]}'
```

### 10.5 Optional: live weather (`weather.py`)
The notebook already includes an **OpenWeather** integration that pulls current
and forecast weather for the CPEEL coordinates and maps the weather **icon code
→ `Cloud Type`** (e.g. `01d → 0` clear, `04d → 4` broken clouds, `11d → 9`
thunderstorm). Reuse this to build a `/forecast/live` endpoint that fetches
weather itself instead of requiring the client to supply it. (Requires an
OpenWeather API key; the hourly-forecast endpoint needs a paid plan.)

### 10.6 Optional: energy endpoint (`energy.py`)
Wrap §9's PVLIB chain in a function that accepts the radiation forecast plus a
chosen module/inverter and returns the AC-power series. Expose it as
`POST /energy` so a client can go straight from weather → kWh.

### 10.7 Production notes

> **Note — this section is the original Ibadan-era blueprint.** The current Ghana
> horizon service (`serving/`) uses a per-horizon architecture: **RF+NWP** for
> day-ahead, the **Stage-9 gapped GRU** for weekly (`torch` is now a core dep), and
> a **climatology lookup** for monthly. Every hourly forecast entry also carries
> **P10/P90** bands (from held-out residual quantiles for RF/GRU, and inter-annual
> spread for monthly climatology). See
> [`docs/2026-07-16-inference-api-design.md`](docs/2026-07-16-inference-api-design.md)
> for the current schema + `models/horizon/` layout.

- **Load models once** at startup (module import or FastAPI `lifespan`), never
  per request — RF models can be large.
- **Pin versions** of `scikit-learn`/`numpy`/`torch`: pickles and state_dicts are
  version-sensitive. The committed `uv.lock` pins the whole toolchain; the exact
  training versions are also recorded in `models/horizon/manifest.json`.
- **Pick the scenario** (`annual` / `wet` / `dry`) per request from the month, or
  expose it as a query parameter, to use the more accurate seasonal models.
- **Validate ranges** of inputs (humidity 0–100, sensible pressure, etc.).
- **Containerise** (Docker) and front with a reverse proxy; add auth/rate limits
  if public.
- TensorFlow CNN/LSTM models are heavier; for a lean service ship **only the RF
  artefacts** (the chosen best model) and skip TensorFlow entirely.

---

## 11. Repository structure

```
solar_energy_forecast_nigeria/
├── datasets/
│   ├── solar_weather_data/      # raw NSRDB yearly CSVs 2005–2022
│   ├── merged_data.csv          # all years merged + cleaned
│   ├── training_data.csv        # 2005–2021
│   ├── validation_data.csv      # 2022 hold-out
│   ├── CEC_Modules.csv          # PV panel database (PVLIB)
│   └── CEC_Inverters.csv        # inverter database (PVLIB)
├── notebooks/
│   └── Solar Radiation Prediction.ipynb   # the entire pipeline
├── models/                      # (generated when you run the notebook)
├── README.md                    # original project overview
├── README_TECHNICAL.md          # this file
├── README_EXPLAINED.md          # plain-language version
└── LICENSE.txt                  # CC BY 4.0
```

---

## 12. How to run

1. Clone and create the models folder:
   ```bash
   git clone https://github.com/peterobarotu/Solar_Energy_Forecasting.git
   cd Solar_Energy_Forecasting
   mkdir -p models
   ```
2. Install dependencies:
   ```bash
   uv sync --all-extras          # core + viz + notebooks + deep-learning (tensorflow)
   # or `uv sync` for just the core model/serving stack (no jupyter/figures/tensorflow)
   ```
3. Open and run the notebook top-to-bottom:
   ```bash
   jupyter notebook "notebooks/Solar Radiation Prediction.ipynb"
   ```
   This regenerates every model artefact into `models/`.
4. (Optional) Build the backend from §10 and point it at `models/`.

---

## 13. Technologies

- **Python** — pandas, NumPy
- **Machine learning** — scikit-learn (Random Forest), TensorFlow/Keras (CNN, LSTM)
- **Solar/PV physics** — PVLIB
- **Visualisation** — Matplotlib, Seaborn, Plotly
- **Weather data** — OpenWeather API (live), NSRDB (historical)
- **Serving (suggested)** — FastAPI + Uvicorn, joblib, Docker

---

## 14. Credits

**Author:** Obarotu Peter Urhuerhi — MSc Energy Economics, CPEEL, University of Ibadan.
- LinkedIn: <http://www.linkedin.com/in/obarotu-urhuerhi-0b8899225>
- GitHub: <https://github.com/peterobarotu/>

**Data:** NSRDB / NREL.
**Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0) — see
[`LICENSE.txt`](./LICENSE.txt).
</content>
</invoke>
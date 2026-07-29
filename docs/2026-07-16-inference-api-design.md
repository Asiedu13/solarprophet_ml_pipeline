# Solar Forecast Inference API — consolidated design

*2026-07-16. A design blueprint for serving the Ghana forecasting-horizon models
([day-ahead](2026-07-14-ghana-nwp-dayahead-full.md), [weekly](2026-07-15-ghana-weekly-forecast.md),
[monthly](2026-07-16-ghana-monthly-forecast.md)) behind an HTTP API, so an application backend can consume
forecasts without touching the models, the weather feeds, or the physics. This supersedes the old
two-stage-Ibadan blueprint in `README_TECHNICAL.md` §10 for the horizon models.*

## Design decisions

- **Self-sufficient service.** It fetches its own weather (Open-Meteo) and runs its own physics (pvlib).
  The application backend never imports pvlib, calls Open-Meteo, or reproduces feature engineering.
- **Energy is a core capability**, offered for all three horizons — not just irradiance.
- **Conventions:** irradiance in W/m², power in W, energy in kWh; all timestamps UTC ISO-8601; routes are
  versioned under `/v1`.

## 1. The boundary

```
┌─────────────┐   HTTP/JSON    ┌──────────────────────────────────────────┐
│ Application │ ─────────────▶ │   Inference service (FastAPI)            │
│  backend    │ ◀───────────── │  • fetches Open-Meteo (NWP + satellite)  │
└─────────────┘                │  • pvlib clear-sky / geometry            │
                               │  • RF models (day-ahead, weekly)         │
                               │  • climatology table (monthly)           │
                               │  • pvlib PV→kWh simulation (energy)      │
                               │  loads artifacts ONCE at startup         │
                               └──────────────────────────────────────────┘
                                      ▲ loads (never trains)
                                      │
                        models/horizon/  ◀── offline export step (training side)
```

**Training is fully offline.** A one-off export script fits the deployable models and writes artifacts to
`models/horizon/`. The service only ever *loads* them. Retraining = rerun the export script + restart the
service; the application backend is untouched.

### Why the physics (pvlib) lives in the service, not the backend

There are two transformations in the chain:

```
weather → [ML: irradiance forecast] → [physics: pvlib PV simulation] → energy (kWh)
           GHI / DNI / DHI             panel + inverter + tilt + temperature
```

The first is statistical (the random forests); the second is deterministic physics. But **both are
modelling concerns that we want out of the application backend.** If the backend ran pvlib it would need the
pvlib dependency, the CEC panel/inverter databases, solar-position math and transposition logic — the
separation would leak straight back in. So the service owns pvlib too, exposed as an energy step the caller
opts into. Irradiance is site-universal; energy is system-specific (it needs a panel/inverter/orientation
spec), which is why irradiance and energy are separate endpoints.

## 2. What "prepared for inference" produces (the artifacts)

Run once, and after any retrain: `notebooks/export_inference_artifacts.py`

```
models/horizon/
├── dayahead/
│   ├── GHI_rf.pkl  DNI_rf.pkl  DHI_rf.pkl          # RandomForests, fit on ALL 2025 data
│   ├── GHI_scaler.pkl  DNI_scaler.pkl  DHI_scaler.pkl
│   ├── residuals.json                               # per-target p10/p90 residuals for P10/P90 bands
│   └── features.json                                # exact ordered feature list
├── weekly/
│   └── gru/
│       ├── GHI.pt  DNI.pt  DHI.pt                   # Stage-9 gapped GRU state_dicts, pooled across
│       │                                            # cities + leads (see docs/2026-07-28-stage-9-*.md)
│       ├── GHI_norm.json  DNI_norm.json  DHI_norm.json           # encoder/known/y z-stats + arch config
│       ├── GHI_residuals.json  DNI_residuals.json  DHI_residuals.json   # per-lead p10/p90 residuals
│       └── arch.json                                # {hidden, k_days, known_dim, use_nwp}
├── monthly/
│   ├── climatology.csv        # city, month, GHI, DNI, DHI, + p10/p90 (inter-annual spread)
│   └── kclim.csv              # (city, month, hour) → k-index shape (lag fallback + energy profile)
├── cities.json                # 16 cities → lat, lon, alt
├── systems.json               # named default PV systems (e.g. default_5kw)
└── manifest.json              # sklearn/numpy/torch versions, train windows, architectures per horizon,
                               # per-horizon carried metrics, export date
```

`manifest.json` pins the library versions (pickles + torch state_dicts are version-sensitive), records
the architecture per horizon, and carries the experiment metrics so the service can surface them.
The monthly "model" is not an ML model — it is the per-city, per-month climatological normal, exported as
a lookup table.

**Architecture per horizon:**

| Horizon | Architecture | Source |
|---|---|---|
| day-ahead | RF+NWP (`rf_lag_nwp`) per target | Stage 3 (docs/2026-07-27-stage-3-*.md) |
| weekly | Stage-9 gapped GRU, pooled across cities + leads | Stage 9 (docs/2026-07-28-stage-9-rnn-benchmark.md) |
| monthly | per-`(city, month)` climatology lookup | Stage 5 (docs/2026-07-28-stage-5-*.md) |

## 3. Endpoint catalogue

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/health` | liveness + loaded-artifact versions |
| GET | `/v1/cities` | the 16 cities + coordinates |
| GET | `/v1/systems` | named default PV systems for energy calls |
| GET | `/v1/modules` | search valid CEC module names (`?q=trina`) |
| GET | `/v1/inverters` | search valid CEC inverter names (`?q=fronius`) |
| GET | `/v1/forecast/day-ahead` | irradiance, next day, hourly |
| GET | `/v1/forecast/weekly` | irradiance, next 7 days, hourly + daily means |
| GET | `/v1/forecast/monthly` | irradiance, climatological monthly means |
| POST | `/v1/energy/day-ahead` | day-ahead **kWh** for a PV system |
| POST | `/v1/energy/weekly` | 7-day **kWh** for a PV system |
| POST | `/v1/energy/monthly` | expected **kWh/day** for a calendar month |
| POST | `/v1/predict/{horizon}` | low-level: run a model on supplied feature rows (testing/backfill) |

---

## 4. Every endpoint — request, response, and use

### `GET /v1/health`
**Use:** load balancer / readiness probe; confirms artifacts are loaded and reports the shipped
architecture per horizon.
```json
{ "status": "ok", "artifacts": "2026-07-28",
  "versions": { "sklearn": "1.5.1", "numpy": "2.5.1", "pandas": "3.0.3", "torch": "2.5.1" },
  "architectures": { "dayahead": "rf_lag_nwp", "weekly": "gru_gapped_stage9", "monthly": "climatology" },
  "cities": 16 }
```

### `GET /v1/cities`
**Use:** populate a city dropdown; discover valid `city` values.
```json
{ "cities": [
  { "city": "takoradi",  "lat": 4.89,  "lon": -1.75 },
  { "city": "accra",     "lat": 5.61,  "lon": -0.18 },
  { "city": "bolgatanga","lat": 10.77, "lon": -0.85 }
] }
```

### `GET /v1/systems`
**Use:** discover named PV systems so an energy call can pass `system: "default_5kw"` instead of a full spec.
```json
{ "systems": [
  { "name": "default_5kw", "module": "Trina_TSM_500DE18M", "inverter": "Fronius_Symo_5kW",
    "tilt": 6, "azimuth": 180, "dc_capacity_kw": 5.0 },
  { "name": "default_1kw_rooftop", "dc_capacity_kw": 1.0, "tilt": 6, "azimuth": 180 }
] }
```

### `GET /v1/modules` and `GET /v1/inverters`
**Use:** search the CEC databases for valid `module` / `inverter` names to put in a `system` object (for a
search box, or to validate before an energy call).
**Request:** `?q=trina` (case-insensitive substring; omit `q` to page the full list)
```json
// GET /v1/modules?q=trina
{ "modules": [ "Trina_Solar_TSM_500DE18M", "Trina_Solar_TSM_400DE09" ], "count": 2 }
```

### `GET /v1/forecast/day-ahead`
**Use:** "what will the sun do at this city tomorrow?" The everyday call. Every hourly row also carries
**P10/P90** intervals derived from held-out residual quantiles of the shipped RF.
**Request:** `?city=accra` (optional `&date=2026-07-17`, defaults to tomorrow)
```json
{
  "city": "accra", "lat": 5.61, "horizon": "day-ahead",
  "issued_at": "2026-07-28T09:12:00Z", "target_date": "2026-07-29", "units": "W/m2",
  "hourly": [
    { "time": "2026-07-29T12:00:00Z",
      "GHI": 612.5, "GHI_p10": 528.4, "GHI_p90": 690.1,
      "DNI": 431.2, "DNI_p10": 302.7, "DNI_p90": 555.9,
      "DHI": 188.3, "DHI_p10": 152.4, "DHI_p90": 224.5 }
  ],
  "daily_mean_daytime": { "GHI": 432.0, "DNI": 288.5, "DHI": 165.1 },
  "provenance": {
    "model": "rf_lag_nwp", "bands": "residual quantiles from held-out fold",
    "lag_staleness_hours": 30, "lag_fallback": null
  }
}
```

### `GET /v1/forecast/weekly`
**Use:** a 7-day irradiance outlook from the Stage-9 gapped GRU (one pooled model per target across all
cities and all leads). Each day tagged with its lead; P10/P90 bands widen with lead per the held-out
residual quantiles.
**Request:** `?city=tamale`
```json
{
  "city": "tamale", "lat": 9.41, "horizon": "weekly",
  "issued_at": "2026-07-28T09:12:00Z", "units": "W/m2",
  "days": [
    { "lead_days": 1, "date": "2026-07-29",
      "daily_mean_daytime": { "GHI": 455.2, "DNI": 372.4, "DHI": 158.0 },
      "hourly": [ { "time": "2026-07-29T12:00:00Z",
                    "GHI": 640.1, "GHI_p10": 552.0, "GHI_p90": 720.4,
                    "DNI": 511.3, "DNI_p10": 383.7, "DNI_p90": 635.8,
                    "DHI": 171.2, "DHI_p10": 138.6, "DHI_p90": 205.0 } ],
      "provenance": { "encoder_days": 7, "lag_staleness_hours": 14, "encoder_fallback": null } }
  ],
  "provenance": { "model": "gru_gapped_stage9",
                  "bands": "per-lead residual quantiles from held-out fold",
                  "skill_note": "forecast anomaly skill decays with lead; day 7 ≈ climatology" }
}
```

### `GET /v1/forecast/monthly`
**Use:** "a typical August at this city" — planning-grade seasonal normal. No live weather involved.
**Request:** `?city=kumasi&month=8`
```json
{
  "city": "kumasi", "horizon": "monthly", "month": 8, "units": "W/m2",
  "method": "climatology (per-city, per-month normal, NSRDB 2017–2019)",
  "monthly_mean_daytime": { "GHI": 375.4, "DNI": 214.8, "DHI": 224.0 },
  "uncertainty": { "GHI": { "p10": 351, "p90": 402 }, "DNI": { "p10": 180, "p90": 249 } }
}
```

### `POST /v1/energy/day-ahead`
**Use:** go straight to **kWh** for a specific PV system — the number a plant operator or homeowner wants.
**Request:**
```json
{
  "city": "accra", "date": "2026-07-17",
  "system": "default_5kw"                       // OR a full spec object:
  // "system": { "module": "Trina_TSM_500DE18M", "inverter": "Fronius_Symo_5kW",
  //             "tilt": 6, "azimuth": 180, "strings": 2, "modules_per_string": 10 }
}
```
**Response:**
```json
{
  "city": "accra", "date": "2026-07-17", "system": "default_5kw",
  "units": { "irradiance": "W/m2", "power": "W", "energy": "kWh" },
  "hourly": [
    { "time": "2026-07-17T12:00:00Z", "GHI": 612.5, "DNI": 431.2, "DHI": 188.3, "ac_power_w": 4815 }
  ],
  "daily_energy_kwh": 32.6,
  "provenance": { "irradiance_model": "lag_nwp RF", "energy_model": "pvlib ModelChain",
                  "lag_fallback": null }
}
```

### `POST /v1/energy/weekly`
**Use:** expected generation across the coming week (scheduling / storage planning).
**Request:** `{ "city": "tamale", "system": "default_5kw" }`
**Response:** per-day `energy_kwh` (with the same lead tagging), plus a `week_total_kwh`.

### `POST /v1/energy/monthly`
**Use:** expected **average daily kWh** and a monthly total for a typical calendar month — the sizing /
feasibility number.
**Request:** `{ "city": "kumasi", "month": 8, "system": "default_5kw" }`
**Response:**
```json
{
  "city": "kumasi", "month": 8, "system": "default_5kw",
  "expected_energy_kwh_per_day": 24.1,
  "expected_energy_kwh_month": 747,
  "range_kwh_per_day": { "p10": 21.3, "p90": 26.8 },
  "method": "climatology irradiance → pvlib"
}
```

### The `system` object (used by every `/energy/*` request)

The energy endpoints take a `system` — either the **name** of a preset from `GET /v1/systems`
(e.g. `"default_5kw"`) or an inline object. These are the only keys a caller sends; everything else pvlib
needs is chosen internally by the service and defaulted.

| Key | Type / units | Required? | Allowed values / default |
|---|---|---|---|
| `model` | string | optional | `"cec"` (default) or `"pvwatts"` |
| **Orientation** | | | |
| `surface_tilt` | float, degrees | **required** | 0 (flat) – 90 (vertical) |
| `surface_azimuth` | float, degrees | optional | 0=N, 90=E, **180=S** (default), 270=W |
| `tracking` | bool | optional | `false` (default); `true` = single-axis tracker, service defaults |
| **Hardware — CEC path** (`model:"cec"`) | | | |
| `module` | string | **required (cec)** | a name from `CEC_Modules.csv` (see `GET /v1/modules`) |
| `inverter` | string | **required (cec)** | a name from `CEC_Inverters.csv` (see `GET /v1/inverters`) |
| `modules_per_string` | int | **required (cec)** | ≥ 1 |
| `strings_per_inverter` | int | **required (cec)** | ≥ 1 |
| **Hardware — PVWatts path** (`model:"pvwatts"`) | | | |
| `dc_capacity_kw` | float, kWdc | **required (pvwatts)** | e.g. `5.0` |
| `gamma_pdc` | 1/°C | optional | default `-0.004` (power temp-coefficient) |
| `inverter_efficiency` | fraction | optional | default `0.96` |
| **Environment (optional, defaulted)** | | | |
| `albedo` | float 0–1 | optional | default `0.25` |
| `racking_model` | string | optional | `"open_rack"` (default), `"close_mount"`, `"insulated_back"` |
| `module_type` | string | optional | `"glass_polymer"` (default), `"glass_glass"` |
| `losses_pct` | float, % | optional | default `14` (aggregate DC/AC system losses) |

Boundary notes:

- **Two required-sets by `model`.** CEC needs `module` + `inverter` + both string counts; PVWatts needs
  only `dc_capacity_kw`. The service rejects mixed/missing keys with `invalid_system`.
- **`module` / `inverter` are validated against the CSV registries** (`GET /v1/modules?q=…`,
  `GET /v1/inverters?q=…` return matching names so a UI can search valid values).
- **Kept internal, never in `system`:** `temperature_model_parameters`, transposition / AOI / spectral /
  `dc_model` / `ac_model`, the raw `module_parameters` / `inverter_parameters` dicts, tracker axis
  internals, and the granular per-item loss stack (collapsed into one `losses_pct`). These are pvlib
  implementation detail, not caller decisions.
- **Temperature and wind speed are not here** — they are weather, fetched with the NWP forecast (they feed
  pvlib's cell-temperature model), never part of the fixed system description.

Inline example (CEC) and one-liner (PVWatts):
```jsonc
{ "model": "cec", "module": "Trina_Solar_TSM_500DE18M", "inverter": "Fronius_Symo_5kW",
  "surface_tilt": 6, "surface_azimuth": 180, "modules_per_string": 10, "strings_per_inverter": 2 }

{ "model": "pvwatts", "dc_capacity_kw": 5.0, "surface_tilt": 6, "surface_azimuth": 180 }
```

### `POST /v1/predict/{horizon}` (low-level escape hatch)
**Use:** testing, backfilling historical dates, or if you ever want to supply your own weather. Skips the
fetch; you pass feature rows, the service still computes geometry and runs the model.
```json
// POST /v1/predict/day-ahead
{ "city": "accra",
  "rows": [ { "time": "2026-07-17T12:00:00Z",
    "nwp_shortwave_radiation": 638, "nwp_direct_normal_irradiance": 452,
    "nwp_diffuse_radiation": 186, "nwp_cloud_cover": 22,
    "nwp_temperature_2m": 30.6, "nwp_relative_humidity_2m": 67,
    "recent_actuals": { "GHI": 600, "DNI": 418, "DHI": 181, "at": "2026-07-16T12:00:00Z" } } ] }
```
→ `{ "predictions": [ { "time": "...T12:00:00Z", "GHI": 612.5, "DNI": 431.2, "DHI": 188.3 } ] }`

### Error shape (all endpoints)
```json
{ "error": { "code": "unknown_city", "message": "city 'lagos' not in the 16 Ghana cities",
             "valid_cities_endpoint": "/v1/cities" } }
```
Other codes: `invalid_month`, `unknown_system`, `upstream_unavailable` (Open-Meteo down → 503),
`model_not_loaded`.

---

## 5. The one honest field: `lag_fallback` / `lag_staleness_hours`

Day-ahead and weekly were trained with a lag feature = the **actual satellite irradiance ~24h before** the
target hour. In real time, satellite actuals trail by a day or more, so the freshest lag can be stale or
missing. The service:

- uses the most recent available actual and reports `lag_staleness_hours`, or
- if none is fresh enough, imputes the lag from the monthly climatology (`k_clim × clear-sky`) and sets
  `lag_fallback: "climatology"`.

So every forecast tells you honestly how much genuine recent-history signal it contains. (Monthly and
clear-sky paths are never affected — they use no lags.)

## 6. How the application backend uses it

- **Homepage "today's solar" widget** → `GET /forecast/day-ahead?city=accra`, render the hourly curve.
- **"How much will my 5 kW system make tomorrow?"** → `POST /energy/day-ahead {city, date, system:"default_5kw"}`,
  show `daily_energy_kwh`.
- **Weekly planning view** → `GET /forecast/weekly?city=tamale` (or `/energy/weekly`), 7 bars with fading
  confidence.
- **Feasibility / sizing page ("is solar worth it in Kumasi?")** → `POST /energy/monthly` per month → an
  annual yield profile with P10–P90 bands.
- **City picker** → `GET /cities`; **system picker** → `GET /systems`.

In every case the backend sends a city (and maybe a date/system) and gets JSON back — no weather, no pvlib,
no model files on the backend.

## 7. Suggested package layout

```
serving/
├── app.py            # FastAPI app + routes + lifespan (load artifacts once)
├── inference.py      # load artifacts; predict_dayahead / predict_weekly / predict_monthly
├── features.py       # shared feature builder (pvlib clear-sky, zenith, k-index, lags, NWP alignment)
├── openmeteo.py      # live fetch: satellite actuals + forecast NWP
├── energy.py         # pvlib ModelChain wrapper (irradiance + system → AC power/kWh)
├── registry.py       # cities.json / systems.json / manifest.json loaders
├── systems.py        # resolve + validate a `system` (preset name | inline spec)
└── schemas.py        # pydantic request/response models
```

Dependencies live in the root `pyproject.toml` (core deps include the serving stack) with a committed
`uv.lock` for reproducibility — there is no separate `requirements.txt`.

`features.py` is the shared contract between training and serving: `notebooks/export_inference_artifacts.py`
and the service both build feature vectors through it, so the two can never drift.

## 8. Running it

```bash
uv sync                                                   # env from pyproject.toml + uv.lock
uv run python notebooks/export_inference_artifacts.py     # one-off: write models/horizon/
uv run uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

Production notes: load artifacts once at startup (FastAPI `lifespan`); pin `scikit-learn`/`numpy` to the
training versions recorded in `manifest.json`; validate `city`/`month`/`system` against the registries;
containerise and front with a reverse proxy; add auth/rate-limits if public.

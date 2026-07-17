# Inference service (`serving/`)

HTTP API that serves the Ghana horizon models (day-ahead / weekly / monthly) so an application backend can
consume forecasts without touching models, weather feeds, or pvlib. Full design + every endpoint's
request/response: [`docs/2026-07-16-inference-api-design.md`](../docs/2026-07-16-inference-api-design.md).

## Run

```bash
uv sync                                              # create .venv from pyproject.toml + uv.lock
uv run python notebooks/export_inference_artifacts.py   # one-off: fit + persist artifacts to models/horizon/
uv run uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

The service's dependencies are the project's **core** dependencies in the root `pyproject.toml`, so plain
`uv sync` is all it needs. Interactive docs at `http://localhost:8000/docs` (FastAPI/OpenAPI).

## Endpoints

| Method | Path | What |
|---|---|---|
| GET | `/v1/health`, `/v1/cities`, `/v1/modules`, `/v1/inverters`, `/v1/systems` | discovery / registry |
| GET | `/v1/forecast/{day-ahead,weekly,monthly}` | irradiance (service fetches Open-Meteo) |
| POST | `/v1/energy/{day-ahead,weekly,monthly}` | kWh for a PV `system` (pvlib) |
| POST | `/v1/predict/{day-ahead,weekly}` | low-level: run a model on supplied feature rows (offline) |

## Layout

- `features.py` — shared feature builder (pvlib clear-sky, k-index, lags). Used by BOTH this service and
  `notebooks/export_inference_artifacts.py`, so training and serving can't drift.
- `openmeteo.py` — live NWP forecast + recent satellite actuals; assembles feature frames (with a
  climatology lag-fallback when recent actuals are stale/missing).
- `inference.py` — loads `models/horizon/*` once and predicts.
- `energy.py` — pvlib PVWatts chain (parameterised from the real CEC nameplate) → AC power / kWh.
- `registry.py` / `systems.py` / `schemas.py` — reference-data lookups, `system` validation, request models.

Artifacts live in `models/horizon/` (produced by the export script). Reproducibility is handled by
`uv.lock`; the exact `scikit-learn`/`numpy` versions the artifacts were built with are also recorded in
`models/horizon/manifest.json`.

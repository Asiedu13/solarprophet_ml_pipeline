# Stage 7 — Building the inference layer (2026-07-17)

[← Back to roadmap](session.md) · Prev: [Stage 6 — Inference API design](stage-6-inference-api-design.md) ·
Next: [Stage 8 — uv project management →](stage-8-uv-migration.md)

**Date:** 2026-07-17 · **Author:** Prince Asiedu
**Commit:** `e4c2afa` (feat: built inference api layer)
**Code:** `serving/` package · `notebooks/export_inference_artifacts.py` · Design: `docs/2026-07-16-inference-api-design.md`

---

## Context

Implement the Stage-6 design. The horizon experiments trained models in-memory and kept only metrics, so
the first requirement was an **export step** to persist deployable artifacts; the second was the
**`serving/` FastAPI package**.

## What was built

### Export step — `notebooks/export_inference_artifacts.py`
Refits the deployable arm on **all** data (no hold-out) and writes `models/horizon/`:
- **day-ahead:** 3 RFs (GHI/DNI/DHI, 24 features) + scalers + `features.json`
- **weekly:** `lead1…lead7/`, each 3 RFs (20 features) + scalers + `features.json` (21 models total)
- **monthly:** `climatology.csv` (192 city-month rows) + `kclim.csv` (2,279 city-month-hour rows, for the
  lag-fallback and monthly energy profile)
- **registry:** `cities.json`, `systems.json` (real CEC presets — auto-picked module
  *REC Solar REC740AA Pro XL*, inverter *ABB PVI-5000*, array sized ~1.2:1 DC:AC = 8 modules ≈ 5.9 kW),
  `manifest.json` (versions, train windows, carried metrics)

### `serving/` package (10 modules)
- `features.py` — the **shared** feature builder, imported by *both* export and serving, so train/serve
  can't drift.
- `openmeteo.py` — live NWP forecast + recent satellite actuals; assembles feature frames with the
  climatology lag-fallback.
- `inference.py` (load-once + predict), `energy.py` (pvlib PVWatts chain from real CEC nameplates),
  `registry.py` / `systems.py` / `schemas.py`, `app.py` (all routes + lifespan).

## Verification — end-to-end, with LIVE data

- **Offline:** day-ahead predictions matched actuals within a few W/m² (GHI 406 vs 416, DNI 370 vs 401,
  DHI 147 vs 146); energy clips correctly at the inverter rating.
- **HTTP (running server; all routes under the `/v1` prefix):** `/v1/health`, `/v1/cities`,
  `/v1/modules?q=trina` (1,312 hits), `/v1/inverters`, `/v1/systems`; **`/v1/forecast/day-ahead` &
  `/v1/forecast/weekly` returned real live Open-Meteo forecasts**; `/v1/energy/*` (Tamale day-ahead ≈
  23.9 kWh); `/v1/predict`; and correct error shapes (`404 unknown_city`, `422 invalid_system` with a
  search hint).

## Bugs fixed during the build

- `get_total_irradiance` returns numpy arrays (not a DataFrame) when fed arrays — removed a stray `.values`.
- Resized the `default_5kw` preset from a 3:1 to a realistic ~1.2:1 DC:AC ratio.
- Clamped negative `lag_staleness_hours` (today's actuals can extend past "now").

## Key artifacts

- `serving/**`, `notebooks/export_inference_artifacts.py`, `serving/README.md`, `models/horizon/**`
  (git-ignored — rebuilt via the export script)

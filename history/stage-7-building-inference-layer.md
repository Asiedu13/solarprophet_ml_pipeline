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

> **In plain terms**
> *What:* Turn the Stage 6 blueprint into running code. The catch: the earlier experiments trained models in memory and only kept the scores, so step one was building an "export" that saves deployable models to disk, and step two was the actual FastAPI service.
> *Why:* You can't serve a model you threw away — persisting the trained artifacts is the bridge from research notebooks to a live API.
> *How it shaped the project:* This is where the project stops being a study and becomes a usable product.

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

> **In plain terms**
> *What:* The export refits the deployable models on *all* the data (no hold-out, since it's shipping now) and writes them to disk: 3 day-ahead models, 21 weekly models (7 days × 3 targets), and the monthly climatology tables, plus registry files listing cities and real solar-system presets. The `serving/` package is 10 modules, the key one being a feature builder shared with the export so training and serving can never disagree.
> *Why:* Sharing one feature builder between train and serve is the single most important safeguard — it's how you guarantee the live service computes inputs exactly the way the models were trained on.
> *How it shaped the project:* This shared-`features.py` discipline is later reused as the foundation for the Stage 9 RNN benchmark's data prep.

## Verification — end-to-end, with LIVE data

- **Offline:** day-ahead predictions matched actuals within a few W/m² (GHI 406 vs 416, DNI 370 vs 401,
  DHI 147 vs 146); energy clips correctly at the inverter rating.
- **HTTP (running server; all routes under the `/v1` prefix):** `/v1/health`, `/v1/cities`,
  `/v1/modules?q=trina` (1,312 hits), `/v1/inverters`, `/v1/systems`; **`/v1/forecast/day-ahead` &
  `/v1/forecast/weekly` returned real live Open-Meteo forecasts**; `/v1/energy/*` (Tamale day-ahead ≈
  23.9 kWh); `/v1/predict`; and correct error shapes (`404 unknown_city`, `422 invalid_system` with a
  search hint).

> **In plain terms**
> *What:* The whole thing was proven working against *live* data — offline, day-ahead predictions matched reality within a few W/m², and over HTTP every route returned real results (live forecasts, a Tamale day ≈ 23.9 kWh, correct errors for bad inputs).
> *Why:* Testing with live Open-Meteo data — not a saved fixture — is what proves the service works in the messy real world, not just in a lab.
> *How it shaped the project:* A green end-to-end run is what let the project treat the inference layer as genuinely done rather than a prototype.

## Bugs fixed during the build

- `get_total_irradiance` returns numpy arrays (not a DataFrame) when fed arrays — removed a stray `.values`.
- Resized the `default_5kw` preset from a 3:1 to a realistic ~1.2:1 DC:AC ratio.
- Clamped negative `lag_staleness_hours` (today's actuals can extend past "now").

> **In plain terms**
> *What:* Three real bugs squashed during the build — an irradiance call that returned arrays instead of a table, a default solar system sized unrealistically (3:1 instead of ~1.2:1 panel-to-inverter), and a negative "staleness" value when today's actuals ran past "now."
> *Why:* These are the small, concrete correctness issues that only surface when you actually run the physics on live data end-to-end.
> *How it shaped the project:* Fixing the DC:AC ratio and the clipping made the energy numbers the service returns physically sensible.

## Key artifacts

- `serving/**`, `notebooks/export_inference_artifacts.py`, `serving/README.md`, `models/horizon/**`
  (git-ignored — rebuilt via the export script)

> **In plain terms**
> *What:* The `serving/` package, the export script, the serving README, and the git-ignored `models/horizon/` artifacts (rebuilt on demand via the export).
> *Why:* This is the deployable heart of the project — the code that actually answers forecast requests.
> *How it shaped the project:* Because `models/` is git-ignored, the reproducible path is "run the export," which is exactly what Stage 8's uv migration standardises.

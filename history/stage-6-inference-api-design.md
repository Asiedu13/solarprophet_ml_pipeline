# Stage 6 — Inference API design (2026-07-16)

[← Back to roadmap](session.md) · Prev: [Stage 5 — Monthly climatology](stage-5-monthly-climatology.md) ·
Next: [Stage 7 — Building the inference layer →](stage-7-building-inference-layer.md)

**Date:** 2026-07-16 · **Author:** Prince Asiedu
**Commit:** `10c3bb6` (docs: beginning of inference)
**Doc:** `docs/2026-07-16-inference-api-design.md` · Explainer: `README_EXPLAINED.md`

---

## Context

With three working horizons (day-ahead, weekly, monthly), the goal became **serving** them: let an
application backend consume forecasts over HTTP **without touching models, weather feeds, or pvlib**. This
stage is the design; Stage 7 is the build.

## Key decisions (reached through an extended design dialogue)

- **Boundary — self-sufficient service.** The API fetches its own weather (Open-Meteo) and owns the physics
  (pvlib); the backend stays weather- and physics-free. Chosen over "backend supplies weather rows," which
  would push feature engineering back into the backend.
- **Energy is a core capability.** Because pvlib is a *modelling* concern (same class as the ML), the
  irradiance→kWh step lives in the service, exposed as `/energy/*` — not in the backend. Irradiance is
  site-universal; energy is system-specific, so they're separate endpoints.
- **Endpoints** (all versioned under a **`/v1`** prefix): discovery (`/v1/cities`, `/v1/modules`,
  `/v1/inverters`, `/v1/systems`), `/v1/forecast/{day-ahead,weekly,monthly}`, `/v1/energy/{…}`,
  low-level `/v1/predict/{…}`, plus `/v1/health`.
- **The `system` schema** grounded in pvlib: a `model` discriminator (`cec` | `pvwatts`), orientation
  (tilt **and** azimuth), array scaling, and optional environment keys — with pvlib internals
  (temperature model, transposition, raw parameter dicts) kept server-side. **Temperature & wind are
  weather** (from the NWP fetch), never part of the system spec.
- **CEC naming decision.** Canonical module/inverter names = the **spaced `Name`** from
  `datasets/CEC_Modules.csv` (Path B), *not* pvlib's underscored `retrieve_sam` form — so `/modules` returns
  exactly what `/energy` accepts. The mangling isn't reversible, so the chosen form is treated as an opaque ID.
- **Registry ownership.** `/modules` & `/inverters` are the service's *parameter vocabulary* (tied to the CSV
  pvlib reads), so they stay in the service; a backend that wants speed should **cache/proxy** them, not own
  a second copy. `/systems` presets are the one piece that could reasonably move to the backend as product
  config.

## The honest operational wrinkle

Day-ahead/weekly lag features need **recent satellite actuals**, which trail real time by a day+. So every
forecast carries a `lag_fallback` / `lag_staleness_hours` field — when actuals are too stale, the service
imputes the lag from the monthly climatology (`k_clim × clear-sky`) and says so.

## Also in this stage

- A **first-principles explainer** was added to `README_EXPLAINED.md`: astronomy × atmosphere, the clear-sky
  index `k`, why lead time decides which information helps, skill, cycle vs anomaly, and the day→week→month arc.

## Key artifacts

- `docs/2026-07-16-inference-api-design.md` (the full spec: endpoints + request/response + `system` schema)

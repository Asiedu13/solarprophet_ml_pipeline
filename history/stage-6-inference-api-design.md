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

> **In plain terms**
> *What:* With all three horizons working, the focus shifts from research to *serving* — letting another application ask for a forecast over the web without ever touching models, weather feeds, or the physics library.
> *Why:* Keeping all the modelling, weather-fetching, and physics behind one clean HTTP boundary means the app team never has to understand any of it.
> *How it shaped the project:* This stage is the blueprint; Stage 7 is where it actually gets built.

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

> **In plain terms**
> *What:* The big design calls: the service fetches its own weather and owns the physics (so the backend does neither); turning sunlight into kWh is a core feature with its own `/energy` endpoints; everything sits under a `/v1` prefix; and module/inverter names are the exact spaced names from the CEC data file so what `/modules` returns is exactly what `/energy` accepts.
> *Why:* Drawing the boundary so the backend stays weather- and physics-free is what prevents feature-engineering logic from leaking out and drifting from how the models were trained.
> *How it shaped the project:* Every one of these decisions maps directly onto a module in the Stage 7 `serving/` package.

## The honest operational wrinkle

Day-ahead/weekly lag features need **recent satellite actuals**, which trail real time by a day+. So every
forecast carries a `lag_fallback` / `lag_staleness_hours` field — when actuals are too stale, the service
imputes the lag from the monthly climatology (`k_clim × clear-sky`) and says so.

> **In plain terms**
> *What:* A real-world snag: the lag features need recent satellite "actuals," but those trail real time by a day or more. So when the recent data is too stale, the service fills the gap from the monthly climatology and flags it honestly in the response (`lag_fallback` / `lag_staleness_hours`).
> *Why:* A forecast that silently used missing or stale inputs would mislead; telling the caller "we imputed this" keeps the service trustworthy in production.
> *How it shaped the project:* This fallback ties the monthly climatology (Stage 5) into the day-ahead/weekly serving path — the horizons aren't independent in production.

## Also in this stage

- A **first-principles explainer** was added to `README_EXPLAINED.md`: astronomy × atmosphere, the clear-sky
  index `k`, why lead time decides which information helps, skill, cycle vs anomaly, and the day→week→month arc.

> **In plain terms**
> *What:* A plain-language explainer was added to `README_EXPLAINED.md` covering the whole mental model — astronomy × atmosphere, the clear-sky index, why lead time decides which information helps, and the day→week→month arc.
> *Why:* A serving layer is only useful if the people calling it understand what a forecast at each horizon actually means.
> *How it shaped the project:* It turns the scattered stage findings into one coherent story any newcomer can read first.

## Key artifacts

- `docs/2026-07-16-inference-api-design.md` (the full spec: endpoints + request/response + `system` schema)

> **In plain terms**
> *What:* The full API design spec — every endpoint, request/response shape, and the `system` schema.
> *Why:* It's the contract Stage 7 implements against.
> *How it shaped the project:* This document is the reference the `serving/` build follows line by line.

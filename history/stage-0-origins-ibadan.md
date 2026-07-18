# Stage 0 — Origins: the Ibadan / Nigeria model (2025)

[← Back to roadmap](session.md) · Next: [Stage 1 — Ghana replication →](stage-1-ghana-replication.md)

**Dates:** 2025-02 → 2025-04 · **Authors:** peterobarotu, Obarotu Urhuerhi
**Commits:** `3f0bf73` (Initial Commit) · `e3ae4e1` (notebook) · README/LICENSE edits ·
`5e2fb08` (data/models split + MASE) · `963a154`/`751e968`/`9b89c65` (data-folder tracking cleanup)

---

## Context

The repository began as a **Master's dissertation in Energy Economics (University of Ibadan)**: forecast
solar radiation for a single NSRDB location (Ibadan / CPEEL, ~7.45°N 3.9°E) and convert it to expected PV
electricity. This is the base the entire Ghana effort (Stages 1–8) was forked from.

## What was tried

- **Data:** NSRDB hourly for one site, **2005–2022** (~150k rows) — temperature, humidity, pressure, wind,
  cloud type, and measured GHI/DNI/DHI. Stored in `datasets/solar_weather_data/` (later git-ignored).
- **The two-stage decomposition:**
  1. **Stage 1 — clear-sky:** predict the radiation a cloudless sky would give (easy — driven by date/geometry).
  2. **Stage 2 — cloudy/actual:** feed the clear-sky prediction + cloud info to predict the *real* radiation.
  ("Figure out the ideal, then subtract the clouds.")
- **Three learners compared:** Random Forest, CNN, LSTM.
- **Seasonal models:** separate `annual` / `wet` / `dry` variants.
- **Energy step:** PVLIB with real hardware (Trina & Canadian Solar 500 W modules, Fronius inverter) →
  kWh, accounting for tilt, temperature, and sun angle.

## Results / what was learned

- **Random Forest won** on every comparison and became the selected model; CNN/LSTM (TensorFlow) were kept
  but are optional/heavier.
- The **two-stage clear-sky decomposition** measurably helped accuracy.
- **Dry season** predictions were the most accurate (clear skies are easier than stormy ones).
- MASE was added as an additional error metric; data and trained models were reorganised into folders.

## Why it matters downstream

Everything the Ghana work relies on starts here: the **clear-sky-index framing**, the **PVLIB energy chain**
(reused in `serving/energy.py`), the **RF-first** modelling choice, and the general feature engineering.

## Key artifacts

- Notebooks: `notebooks/Solar Radiation Prediction.ipynb`, `…- Accra.ipynb`
- Persisted models: `models/**/*_rf.pkl`, `*.keras` (the `clr`/`cld` × `annual`/`wet`/`dry` sets)
- Plain-language + technical writeups: `README_EXPLAINED.md`, `README_TECHNICAL.md`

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

> **In plain terms**
> *What:* This whole project didn't begin in Ghana — it started as a University of Ibadan Master's dissertation that forecast solar radiation for a single spot in Nigeria and turned it into expected solar-panel electricity.
> *Why:* You need one proven, working single-site model before you can trust the same recipe on a whole country.
> *How it shaped the project:* This Nigerian model is the seed everything else grew from — every Ghana stage (1–9) reuses its features, its energy maths, and its modelling conventions.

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

> **In plain terms**
> *What:* They gathered 18 years of hourly weather-and-sunlight data for one site and tested three prediction methods (Random Forest, CNN, LSTM), using a two-step trick: first predict the "perfect cloudless-sky" value, then adjust it for the clouds. They also built separate season models and converted predicted sunlight into real panel output with pvlib.
> *Why:* Trying several methods plus the clear-sky trick tells you which approach is genuinely worth keeping instead of guessing.
> *How it shaped the project:* The two-step clear-sky decomposition and "reach for Random Forest first" became fixed habits that every later stage inherited.

## Results / what was learned

- **Random Forest won** on every comparison and became the selected model; CNN/LSTM (TensorFlow) were kept
  but are optional/heavier.
- The **two-stage clear-sky decomposition** measurably helped accuracy.
- **Dry season** predictions were the most accurate (clear skies are easier than stormy ones).
- MASE was added as an additional error metric; data and trained models were reorganised into folders.

> **In plain terms**
> *What:* Random Forest beat both neural nets, the two-step clear-sky trick measurably helped, and dry-season skies were the easiest to predict.
> *Why:* Clear skies vary far less than stormy ones, so they forecast better — and on this kind of neat tabular data a tree model simply handles the patterns better than a heavier deep net.
> *How it shaped the project:* "Random Forest is the workhorse" became the baseline that every newcomer — right up to the RNNs in Stage 9 — had to beat.

## Why it matters downstream

Everything the Ghana work relies on starts here: the **clear-sky-index framing**, the **PVLIB energy chain**
(reused in `serving/energy.py`), the **RF-first** modelling choice, and the general feature engineering.

> **In plain terms**
> *What:* This "Why it matters" section spells out the four things Ghana inherits directly — the clear-sky-index framing, the pvlib energy chain, the Random-Forest-first choice, and the feature engineering.
> *Why:* Reusing a validated foundation let the Ghana effort spend its energy on new problems (many cities, forecasting further ahead) instead of re-solving the basics.
> *How it shaped the project:* The deployed API's `serving/energy.py` still runs the very same pvlib energy chain first designed here.

## Key artifacts

- Notebooks: `notebooks/Solar Radiation Prediction.ipynb`, `…- Accra.ipynb`
- Persisted models: `models/**/*_rf.pkl`, `*.keras` (the `clr`/`cld` × `annual`/`wet`/`dry` sets)
- Plain-language + technical writeups: `README_EXPLAINED.md`, `README_TECHNICAL.md`

> **In plain terms**
> *What:* These are the concrete files this stage left behind — the original notebooks, the saved model files, and the two README explainers.
> *Why:* They're where the Stage 0 work physically lives if you want to inspect or re-run it.
> *How it shaped the project:* The two READMEs are still the project's plain-language and technical entry points today.

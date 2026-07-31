# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Solar irradiance and PV-energy forecasting, in **two eras**:

- **Era 1 (inherited, Nigeria/Ibadan)** — an MSc dissertation model. A two-stage RF pipeline
  (weather → clear-sky → actual DHI/DNI/GHI) with seasonal variants, plus a pvlib energy simulation.
  Lives in `notebooks/Solar Radiation Prediction.ipynb`, root `models/*.pkl|.keras`, and the three
  `README*.md` files. Largely frozen.
- **Era 2 (current work, Ghana)** — a 16-city adaptation across day-ahead / weekly / monthly horizons,
  culminating in the `serving/` FastAPI inference API. **This is where nearly all active work happens.**
  Author: Prince Asiedu.

`history/session.md` is the definitive narrative (Stages 0–9, with per-stage companion files). Read it
before making non-trivial changes — it records not just what exists but *why*, and which conclusions were
later corrected. `README_TECHNICAL.md` explains the Era-1 pipeline in depth; `docs/MODELS.md` explains the
Era-1 `{stage}_{scenario}_{model}` artifact naming.

## Environment & commands

Package management is **uv** (`pyproject.toml` is the single source of truth; `uv.lock` pins 158 packages).
Core deps = everything the models + serving API need. Optional extras: `viz` (figures), `notebooks`
(jupyter), `deep-learning` (tensorflow, Era-1 CNN/LSTM only), `deep-forecasting` (torch/pytorch-forecasting,
Stage-9 RNN benchmark only).

```bash
uv sync                                                  # core env from lockfile
uv sync --extra viz --extra deep-forecasting             # add specific extras
uv run python notebooks/export_inference_artifacts.py    # (re)build serving artifacts -> models/horizon/
uv run uvicorn serving.app:app --host 0.0.0.0 --port 8000   # run the API (docs at /docs)
```

The canonical serving loop is: **`uv sync` → run the export script → run uvicorn.** There is no test
suite; verification in this project has been done by running the export + live API against Open-Meteo.

**This machine:** use the **PowerShell tool**, not the Bash tool — Bash hangs on an interactive shell
profile here. `Get-ChildItem` etc. will hit the 13k-file `.venv`; exclude `\.venv\` and `\.git\`.

## Not in git (regenerate, don't hunt for)

`.gitignore` excludes **`models/`** and **`datasets/`**. Both are needed to run anything but are absent from
a fresh clone. `models/horizon/` is rebuilt by `export_inference_artifacts.py`; the Era-1 `models/` root is
rebuilt by the Era-1 notebooks. Datasets come from the `datasets/*fetch*.py` scripts (NSRDB / Open-Meteo).

## Architecture of the serving layer (`serving/`)

FastAPI app serving three horizons for 16 Ghana cities. The one invariant that governs everything:

> **`serving/features.py` is the single feature builder shared by BOTH training-side export
> (`notebooks/export_inference_artifacts.py`) and serving-side inference (`serving/inference.py`).**
> Clear-sky geometry (pvlib Ineichen), the clear-sky index `k = actual/clearsky`, and per-horizon feature
> column names/order all live here so train and serve cannot drift. Change a feature in one place only.

Data/control flow for a forecast request:

```
app.py (routes) → openmeteo.py (fetch live NWP + recent satellite actuals, assemble feature frame
                                via features.py; climatology lag-fallback when actuals are stale)
               → inference.py (load models/horizon/* once via lru_cache; scale + RF.predict per target;
                               clip >=0, zero out night where cs_ghi<=1)
               → energy.py (pvlib PVWatts chain from real CEC nameplate → AC power / kWh)
```

Supporting modules: `registry.py` (cities/modules/inverters/systems lookups), `systems.py` (`system`
request validation → pvlib spec), `schemas.py` (pydantic request models). Endpoints are all under `/v1`:
discovery (`/cities` `/modules` `/inverters` `/systems`), `/forecast/{day-ahead,weekly,monthly}` (service
fetches weather), `/energy/{…}` (kWh for a PV `system`), low-level `/predict/{…}` (run a model on supplied
rows, offline). Full contract: `docs/2026-07-16-inference-api-design.md`.

The three horizons are deliberately different kinds of model, because lead time decides what information
helps (a core project finding):
- **day-ahead** — one RF per target (GHI/DNI/DHI) fed astronomy + lagged actuals + **+24h NWP forecast**.
  NWP is the key input (Stage 3): it broke the DNI accuracy ceiling.
- **weekly** — 7 **direct per-lead** RFs (lead 1…7), each fed its lead-matched NWP block. Forecast skill
  decays to ~climatology by day 7.
- **monthly** — **no ML model**; a per-city/per-month climatological lookup (`climatology.csv`) plus an
  hourly k-shape (`kclim.csv`) for the energy profile. Climatology is near-optimal at this range.

## Notebooks are scripts

`notebooks/*.py` are runnable experiment/pipeline scripts (not `.ipynb`), one per study
(`nwp_ghana_experiment.py`, `nwp_ghana_weekly_experiment.py`, `monthly_climatology_ceiling_experiment.py`,
the Stage-9 `rnn_*` files, etc.). `*_fetch.py` pull data; `*_experiment.py` train+evaluate and write to
`results/ghana/*.csv`; `*_figures.py` render to `docs/figures/`. Only `.ipynb` files are the two Era-1
notebooks. Per project convention, keep scripts/docs **separate per experiment**, with filenames that name
the experiment.

## Model / artifact naming (two schemes — don't mix)

- **Era-1** (`models/`, `models/accra/`, `models/ghana/`): `{stage}_{scenario}_{model}` where
  stage ∈ `clr|cld`, scenario ∈ `annual|wet|dry`, model ∈ `rf|cnn|lstm`, each with matching
  `feature_scaler_*` / `target_scaler_*`. See `docs/MODELS.md`.
- **Era-2 serving** (`models/horizon/`): `dayahead/` and `weekly/leadN/` each hold `{GHI,DNI,DHI}_rf.pkl`
  + `_scaler.pkl` + `features.json`; `monthly/` holds the two CSV lookups; `manifest.json` records the
  exact sklearn/numpy/pandas versions the pickles were built with (mismatches raise
  `InconsistentVersionWarning` — rebuild artifacts in the current uv env rather than pinning backwards).
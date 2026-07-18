# Project history & roadmap — solar energy forecasting

*A staged narrative of everything tried on this project, from its Nigerian origins through the Ghana
adaptation to the deployed inference API. Git commit hashes are given as anchors; dates are commit dates.*

*Compiled 2026-07-17; the stage docs were committed as `ecee158` (2026-07-18, "history of the workflow of the
project"), then cross-checked against the code, `docs/`, and `results/` on 2026-07-18 (metrics in Stages 1–2
filled in, endpoint `/v1` prefix and a mislocated DNI figure corrected). Current state: branch
`feat/inference-v1`, working tree clean, HEAD = `ecee158`.*

---

## How to read this

The project has **two eras**:
1. **Era 1 — the original Ibadan / Nigeria study** (2025, authors *peterobarotu* & *Obarotu Urhuerhi*):
   a single-site NSRDB model that this repo was forked/inherited from.
2. **Era 2 — the Ghana adaptation** (2026, *Prince Asiedu*): everything from the 16-city replication through
   the day-ahead / weekly / monthly horizon studies to the inference API. This is the bulk of the work.

Each stage below lists **what was tried**, **what was learned**, and the **commits** that carry it.
Every stage has an **expanded companion file** in this folder — linked in the index below.

## Stage index

| # | Stage | Detail file | Date | Commits |
|---|---|---|---|---|
| 0 | Origins: the Ibadan / Nigeria model | [stage-0-origins-ibadan.md](stage-0-origins-ibadan.md) | 2025-02→04 | `3f0bf73`…`5e2fb08` |
| 1 | Ghana replication | [stage-1-ghana-replication.md](stage-1-ghana-replication.md) | 2026-06-30 | `0c7b766`, `93311ec` |
| 2 | Training strategies + day-ahead v1 | [stage-2-training-strategies-dayahead.md](stage-2-training-strategies-dayahead.md) | 2026-07-12 | `fcf0cd8`, `6279ee3` |
| 3 | DNI ceiling & the NWP breakthrough | [stage-3-dni-ceiling-nwp.md](stage-3-dni-ceiling-nwp.md) | 2026-07-14 | `e7cdfb9`, `c40d376` |
| 4 | Weekly horizon: skill-decay study | [stage-4-weekly-decay.md](stage-4-weekly-decay.md) | 2026-07-16 | `407437b`, `f5db795` |
| 5 | Monthly horizon: climatology ceiling | [stage-5-monthly-climatology.md](stage-5-monthly-climatology.md) | 2026-07-16 | `cbb0036` |
| 6 | Inference API design | [stage-6-inference-api-design.md](stage-6-inference-api-design.md) | 2026-07-16 | `10c3bb6` |
| 7 | Building the inference layer | [stage-7-building-inference-layer.md](stage-7-building-inference-layer.md) | 2026-07-17 | `e4c2afa` |
| 8 | Full uv project management | [stage-8-uv-migration.md](stage-8-uv-migration.md) | 2026-07-17 | `e4c2afa` |

---

## Stage 0 — Origins: the Ibadan / Nigeria model (2025)

**Commits:** `3f0bf73` (Initial Commit, 2025-02-21) → `5e2fb08` (data/models split + MASE, 2025-04-17) and
surrounding README/LICENSE/notebook edits.

**What was tried**
- A Master's-dissertation model (Energy Economics, University of Ibadan) predicting solar radiation for a
  single NSRDB location (Ibadan/CPEEL), 2005–2022 hourly.
- A **two-stage** design: Stage 1 predicts *clear-sky* radiation, Stage 2 adds cloud info to predict *actual*
  radiation — the "figure out the ideal, then subtract the clouds" trick.
- Three learners compared: **Random Forest**, CNN, LSTM — **Random Forest won** and became the selected model.
- Separate **seasonal** models (annual / wet / dry); dry season easiest to predict.
- Radiation → electricity via **PVLIB** with real modules (Trina, Canadian Solar) + a Fronius inverter.

**What was learned**
- RF beats the deep nets on this tabular problem; the two-stage clear-sky decomposition helps.
- This is the foundation the Ghana work reuses (feature engineering, PVLIB energy chain, model conventions).

---

## Stage 1 — Ghana replication (2026-06-30)

**Commits:** `0c7b766` (initial GH train replication) · `93311ec` (retrained w/ solar zenith + TensorFlow DL).
Docs: `docs/2026-06-30-accra-ghana-replication.md`, `docs/2026-07-10-accra-improvements.md`, `ACCRA_RUNBOOK.md`.

**What was tried**
- Port the Ibadan pipeline to **Ghana** (starting with Accra), pulling NSRDB for Ghanaian cities.
- Retrain with **Solar Zenith Angle** added as a feature; re-ran the CNN/LSTM path too.
- **Follow-up hardening (2026-07-10):** a day-blocked (leakage-free) train/test split and a **GHI-only**
  clear-sky-index target (applying the index to all three components collapsed DHI R² 0.81 → 0.55).

**What was learned**
- The methodology transfers to Ghana (Accra 2019 hold-out GHI nRMSE **0.195** / R² 0.914 ≈ Ibadan's ~0.19;
  ~704 kWh/year PV); annual beats seasonal; zenith is a useful geometry feature. The 07-10 fixes are
  performance-neutral but methodologically important. Sets up the multi-city push.

---

## Stage 2 — Three training strategies + day-ahead v1 (2026-07-12)

**Commits:** `fcf0cd8` (3-training-strategy) · `f0c3c4f` (training/eval graphs) · `6279ee3` (day-ahead v1).
Docs: `docs/2026-07-12-ghana-solar-forecasting-strategy-assessment.md`,
`docs/2026-07-12-ibadan-model-ghana-generalization.md`.

**What was tried** — three ways to train across the 16 Ghana cities:
1. **Reuse the Ibadan model** directly on Ghana (generalization test).
2. **Pooled national** model, holding out data per city.
3. **Hold out an entire city** (spatial generalization).
- First cut at a **day-ahead** forecast.

**What was learned**
- A pooled national model is the workable base — retraining on Ghana cuts GHI RMSE ~**40%** / DNI ~**31%**
  vs reusing Ibadan, and a **geo-aware** pooled RF generalises even to never-trained cities (leave-one-city-out
  GHI 71.1 / 0.16 / R² 0.94). RF is the practical pick (LSTM only marginally better). Established the 16-city
  evaluation harness and the chronological hold-out.
- Day-ahead v1 has positive skill everywhere (GHI R² 0.77, +0.26 vs persistence) but surfaced the problem
  that dominates the next stage: **DNI plateaued at R² ≈ 0.43** and a targeted recovery sweep moved it < 1% —
  an *information* ceiling, first confirmed by a 3-city NWP proof-of-concept (DNI RMSE −40%).

---

## Stage 3 — The DNI ceiling and the NWP breakthrough (2026-07-14)

**Commits:** `e7cdfb9` (DNI errors fixed by lag + NWP) · `c40d376` (day-ahead improvements, all 16 cities).
Doc: `docs/2026-07-14-ghana-nwp-dayahead-full.md`.

**What was tried**
- Diagnose why **DNI** (the direct beam) plateaued at ~0.40 nRMSE, R² ≈ 0.45 — no target/learner change
  recovered more than ~1%.
- Hypothesis: the missing lever is **NWP forecast weather** (tomorrow's clouds/dust), *not* a better model.
- Added a **+24 h NWP forecast block** (Open-Meteo Previous-Runs `*_previous_day1`) on top of
  astronomy + lagged actuals. Arms: `lag_only`, `lag_nwp`, `raw_nwp`, `smart persistence`.

**What was learned** — the central insight of the project:
- **DNI's weakness was an information ceiling, not a model deficiency.** Adding NWP cut day-ahead DNI RMSE
  ~33% and lifted R² 0.45 → 0.75.
- The benefit **scales with latitude** — biggest in the dusty Harmattan **north** (Tamale DNI R² 0.43 → 0.89),
  exactly as the physics predicted.
- **Caveat later found (Stage 4):** this −33% was a *best-season* (Oct–Dec Harmattan) slice; the honest
  all-season day-1 DNI benefit is ≈ **+9%**.

---

## Stage 4 — Weekly horizon: the skill-decay study (2026-07-16)

**Commits:** `407437b` (7 direct per-lead models) · `f5db795` (docs explanation + figure-label fix).
Doc: `docs/2026-07-15-ghana-weekly-forecast.md`. Scripts: `nwp_ghana_weekly_fetch.py`,
`nwp_ghana_weekly_experiment.py`, `weekly_nwp_perlead_decay_figures.py`.

**What was tried**
- **7 direct per-lead models** (forecast distance 1…7 days), each fed the NWP forecast at its matching lead
  (`*_previous_dayN`) — chosen over recursion (which compounds error and has no fresh weather for days 2–7).
- Report a **skill-vs-horizon decay curve** vs climatology and persistence.

**What was learned**
- The marginal value of the NWP forecast over the astronomy+history floor **decays to ~1–4% by day 7** and
  heads to zero — the **atmosphere's predictability limit** (weather is chaotic past ~10–14 days).
- **North holds forecast value longest** (lat–skill correlation rises with lead).
- **Bugs caught & fixed:** a *spurious flat* climatology curve — the single-year chronological split starved
  the `(city,Month,Hour)` climatology of Nov/Dec (83.6% fell back to an annual-mean scalar). Fixed with an
  **interleaved every-5th-day split** + a `lag_only` attribution arm; the honest headline metric became
  `skill_vs_lagonly`.
- Reconciled the day-ahead −33% down to an all-season ≈ +9% via a `raw_nwp` control.

---

## Stage 5 — Monthly horizon: the climatology ceiling (2026-07-16)

**Commit:** `cbb0036` (monthly prediction v1). Doc: `docs/2026-07-16-ghana-monthly-forecast.md`.
Scripts: `monthly_climatology_ceiling_experiment.py`, `monthly_climatology_ceiling_figures.py`.

**What was tried**
- Recognised that past ~2 weeks there is **no weather signal** — so a monthly forecast is a **climatology
  problem, not a weather problem**. Target: **monthly-mean daytime irradiance** per city.
- **Leave-one-year-out** validation on NSRDB 2017–2019; benchmarks: climatology (the deployable forecaster),
  year-persistence, previous-month-persistence, clear-sky.
- **No ML model was trained** here — the "model" is a per-city, per-month climatological average (a lookup).

**What was learned**
- **Climatology is near-optimal at monthly range**: GHI nRMSE ~7% (R² 0.71), DNI ~21% (R² 0.48), DHI ~12%.
- **Nothing cheap beats it** — year-persistence ties within 3-year noise; last-month is worse. The residual
  inter-annual anomaly needs a real seasonal-forecast system (ECMWF SEAS5), which needs multi-year hindcasts
  to validate → **deferred**.
- **Two honesty notes:** the −0.95 anomaly-correlation was a small-sample LOYO *artifact*, not a finding; and
  the **Harmattan reconciliation** — dust hurts *day-to-day* DNI variance (the day-ahead story) but the
  *monthly mean* DNI actually **peaks** in the dry season, because dry clear skies beat wet cloudy ones.
- Considered a **Temporal Fusion Transformer** — right for a future operational product (native quantiles,
  multi-city joint training), wrong for these diagnostics (too few rows, undercuts attribution). Deferred.

---

## Stage 6 — Inference API design (2026-07-16)

**Commit:** `10c3bb6` (docs: beginning of inference). Doc: `docs/2026-07-16-inference-api-design.md`.

**What was tried / decided** (through an extended design conversation):
- **Boundary:** a self-sufficient inference service that fetches its own weather (Open-Meteo) and owns the
  physics (pvlib), so the application backend stays weather- and physics-free. Energy is a **core** capability.
- **Endpoints** (all under a **`/v1`** prefix): discovery (`/v1/cities`, `/v1/modules`, `/v1/inverters`,
  `/v1/systems`), `/v1/forecast/{day-ahead,weekly,monthly}`, `/v1/energy/{…}`, low-level `/v1/predict/{…}`.
- **The `system` schema:** the full API-facing key list grounded in pvlib (CEC vs PVWatts paths, orientation,
  scaling, environment) — with the deep pvlib internals kept server-side.
- **CEC naming decision:** canonical names = the **spaced** `Name` from `datasets/CEC_Modules.csv` (Path B),
  not pvlib's underscored form — so `/modules` returns exactly what `/energy` accepts.
- **First-principles explainer** added to `README_EXPLAINED.md` (astronomy × atmosphere, clear-sky index k,
  lead-time regimes, skill, cycle vs anomaly, the day→week→month arc).

---

## Stage 7 — Building the inference layer (2026-07-17)

**Commit:** `e4c2afa` (feat: built inference api layer). New: `serving/` package + `export_inference_artifacts.py`.

**What was built**
- **Export step** `notebooks/export_inference_artifacts.py` — refits the deployable models on ALL data and
  persists to `models/horizon/`: 3 day-ahead RFs + 21 weekly RFs (7 leads × 3 targets) with scalers +
  `features.json`; monthly `climatology.csv` + `kclim.csv`; `cities.json`, `systems.json` (real CEC presets,
  array sized ~1.2:1 DC:AC), `manifest.json`.
- **`serving/` FastAPI package** (10 modules): `features.py` (shared with export so train/serve can't drift),
  `openmeteo.py` (live NWP + satellite actuals, climatology lag-fallback), `inference.py`, `energy.py`
  (pvlib PVWatts chain from real CEC nameplates), `registry.py`/`systems.py`/`schemas.py`, `app.py`.

**What was learned / fixed during the build**
- Day-ahead predictions matched actuals within a few W/m²; energy correctly clips at the inverter rating.
- Fixed a `get_total_irradiance` array-vs-DataFrame bug; resized the `default_5kw` preset to a realistic
  DC:AC ratio; clamped negative lag-staleness.
- **Verified end-to-end with LIVE Open-Meteo data** — all endpoints (incl. weekly + energy) returned 200.

---

## Stage 8 — Full uv project management (2026-07-17)

**Commit:** `e4c2afa` (same commit as Stage 7). Files: `pyproject.toml`, `uv.lock`, `.python-version`.

**What was tried**
- First swapped `pip` → `uv pip install` in the docs; then converted to **full uv project management**.
- `pyproject.toml` = single source of truth: **core deps** (models + serving) + optional extras
  (`viz`, `notebooks`, `deep-learning`). `[tool.uv] package = false`. Generated **`uv.lock`** (158 pkgs).
- Repinned `.python-version` 3.9 → 3.13 (numpy 2 needs ≥3.11); deleted both `requirements.txt` files;
  added `.venv/` to `.gitignore`.

**What was learned**
- The fresh lock resolved **sklearn 1.9.0 / numpy 2.5.1** (newer than the 1.7.1 the pickles were built with)
  → `InconsistentVersionWarning`. **Rebuilt the artifacts inside the uv env** so the toolchain and models
  agree. Re-verified the full `uv sync → uv run export → uv run uvicorn` pipeline live.

---

## Cross-cutting principles that emerged

- **Astronomy × atmosphere.** Irradiance = a perfectly-known geometry term × a barely-knowable atmosphere
  term. All difficulty lives in the clear-sky index `k = actual / clear-sky`.
- **Lead time decides which information helps.** Day-ahead = a weather-forecast problem (NWP is gold);
  weekly = weather fading into climate; monthly = pure climate (climatology is near-optimal).
- **Honest attribution over flattering headlines.** Skill-over-a-floor, anomaly correlation, `raw_nwp`
  controls, and disclosed caveats (best-season slices, small-sample artifacts) throughout.
- **Separate training from serving.** One shared feature builder; models persisted as artifacts; the backend
  never touches pvlib, Open-Meteo, or feature code.

## Deferred / the road ahead

- **SEAS5 seasonal forecast** (ECMWF, via Copernicus CDS hindcast) to try to beat the monthly climatology
  ceiling — blocked on multi-year validation data, not on the idea.
- **Second-year (2024) satellite fetch**; **ground-truth pyranometer** validation (Open-Meteo satellite +
  its NWP may share lineage).
- **Probabilistic / economic metrics** (P50–P90 yield, kWh translated to decisions).
- **Temporal Fusion Transformer** as the operational multi-horizon product.
- **Ops hardening:** Docker, auth/rate-limits, sweeping the remaining `python …` reproduce snippets to
  `uv run`.

## Where things live

- **Models & study docs:** `docs/2026-07-14…` (day-ahead), `docs/2026-07-15…` (weekly),
  `docs/2026-07-16-ghana-monthly-forecast.md` (monthly).
- **Inference:** `docs/2026-07-16-inference-api-design.md` (design), `serving/` (the API), `serving/README.md`,
  `notebooks/export_inference_artifacts.py` (artifact export → `models/horizon/`).
- **Plain-language explainer:** `README_EXPLAINED.md`. **Technical:** `README_TECHNICAL.md`.
- **Run:** `uv sync` → `uv run python notebooks/export_inference_artifacts.py` → `uv run uvicorn serving.app:app`.
- Note: `models/` and `datasets` are git-ignored — the reproducible path is `uv sync` + re-running the export.

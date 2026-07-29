# Project history & roadmap — solar energy forecasting

*A staged narrative of everything tried on this project, from its Nigerian origins through the Ghana
adaptation to the deployed inference API. Git commit hashes are given as anchors; dates are commit dates.*

*Compiled 2026-07-17; the stage docs (0–8) were committed as `ecee158` (2026-07-18), then cross-checked
against the code, `docs/`, and `results/` in `880ec6c` (metrics in Stages 1–2 filled in, the `/v1` endpoint
prefix and a mislocated DNI figure corrected). **Stage 9 — the RNN benchmark — was added 2026-07-18→19** and
is still uncommitted in the working tree. Current state: branch `feat/rf-cnn-comparison`.*

---

## How to read this

The project has **two eras**:
1. **Era 1 — the original Ibadan / Nigeria study** (2025, authors *peterobarotu* & *Obarotu Urhuerhi*):
   a single-site NSRDB model that this repo was forked/inherited from.
2. **Era 2 — the Ghana adaptation** (2026, *Prince Asiedu*): everything from the 16-city replication through
   the day-ahead / weekly / monthly horizon studies to the inference API. This is the bulk of the work.

Each stage below lists **what was tried**, **what was learned**, and the **commits** that carry it.
Every stage has an **expanded companion file** in this folder — linked in the index below.

> **In plain terms**
> *What:* The project splits into two eras — an original single-site Nigeria (Ibadan) study it was inherited from, and the much larger Ghana adaptation that is the bulk of the work. Each stage below is logged as what-was-tried / what-was-learned / which-commit, with a fuller companion file.
> *Why:* Naming the two eras up front stops a reader from mistaking inherited Nigerian foundations for new Ghana work.
> *How it shaped the project:* This two-era framing is the mental map for everything that follows.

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
| 9 | RNN benchmark: day-ahead & weekly | [stage-9-rnn-benchmark.md](stage-9-rnn-benchmark.md) | 2026-07-18→19 | *(uncommitted)* |

> **In plain terms**
> *What:* A one-row-per-stage map of the whole journey — from the inherited Nigeria model (0), through the Ghana replication (1) and multi-city training (2), the DNI/NWP breakthrough (3), the weekly and monthly horizon studies (4–5), the API design and build (6–7), the uv migration (8), and the RNN benchmark (9).
> *Why:* It's the fastest way to see the arc — research → serving → tooling → re-examining old assumptions — and jump to any stage's detail.
> *How it shaped the project:* Reading it top to bottom traces how each stage's open question became the next stage's task.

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

> **In plain terms**
> *What:* The inherited starting point — a Nigerian Master's dissertation forecasting solar radiation at one site, where Random Forest beat CNN/LSTM and a two-stage "predict the cloudless sky, then subtract the clouds" trick proved its worth.
> *Why:* You need one validated single-site model before attempting a national system.
> *How it shaped the project:* Its feature engineering, pvlib energy chain, and RF-first default carry through every Ghana stage that follows.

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

> **In plain terms**
> *What:* The Nigeria recipe was pointed at Accra and worked just as well (GHI nRMSE 0.195 ≈ Ibadan's 0.19), with solar zenith added as a feature and two later rigour fixes — an honest day-blocked split and a GHI-only clear-sky-index target.
> *Why:* Matching the original accuracy in a new country is the proof the method genuinely transfers rather than got lucky.
> *How it shaped the project:* This green light justified scaling from one city to all 16, and its honest-split conventions became standard.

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

> **In plain terms**
> *What:* Three ways of training across 16 cities were compared. Retraining on Ghana (rather than reusing Nigeria) was the big win (~40% less GHI error), and adding location features let one pooled model forecast even cities it had never seen. The first day-ahead forecast beat persistence — but DNI stalled at R² ≈ 0.43 and refused to budge.
> *Why:* Holding out a whole city is the hardest fairness test; passing it proves the model learned geography, not memorised places.
> *How it shaped the project:* It settled the pooled geo-aware RF as the national base model, and exposed the DNI wall that Stage 3 exists to break.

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

> **In plain terms**
> *What:* The project's central insight. DNI wasn't stuck because the model was weak — it was stuck because the model couldn't see *tomorrow's* weather. Feeding it a leak-free +24 h forecast cut DNI error ~33% and lifted R² from 0.45 to 0.75, most dramatically in the dusty north (Tamale 0.43 → 0.89).
> *Why:* Holding the model fixed and changing only the inputs is what proves the gain came from information, not a fancier learner.
> *How it shaped the project:* It established the guiding principle — the model is rarely the ceiling, the information is — and reframed every later horizon as "which information helps at this lead time?"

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

> **In plain terms**
> *What:* Seven separate models — one per day ahead — measured how long a weather forecast keeps adding value. The answer: it fades to just 1–4% by day 7 and heads to zero, lasting longest in the north. A broken flat baseline was caught and fixed along the way, which also corrected Stage 3's headline to an honest all-season ≈ +9%.
> *Why:* Weather is chaotic past ~10–14 days, so this decay is the atmosphere's own limit, not a flaw in the method.
> *How it shaped the project:* Proving forecast skill dies within two weeks is exactly what forces the monthly horizon to be treated as a climate problem instead.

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

> **In plain terms**
> *What:* At a month out there's no weather signal left, so the forecast becomes the seasonal *normal*. No ML model was trained — the forecaster is a per-city, per-month average — and nothing cheap beats it (GHI predictable to ~7%, DNI ~21%). Two honesty notes: a scary −0.95 correlation was a small-sample artifact, and the Harmattan puzzle resolves because dust's damage is day-to-day jitter that averages out over a month.
> *Why:* When simple rivals can't beat a plain average, the average genuinely is the ceiling for cheap methods.
> *How it shaped the project:* It made the monthly service the simplest piece of the API, and scoped SEAS5 as a clearly-defined future item rather than a quick tweak.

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

> **In plain terms**
> *What:* The blueprint for serving the three horizons over HTTP. The key call: the service fetches its own weather and owns the physics, so the calling backend stays weather- and physics-free. Turning sunlight into kWh became a core `/energy` capability, everything sits under `/v1`, and module names match the CEC data file exactly so what `/modules` returns is what `/energy` accepts.
> *Why:* Drawing the boundary this way stops feature-engineering logic leaking into the backend where it could drift from how the models were trained.
> *How it shaped the project:* Every decision here maps onto a module in the Stage 7 build — this is the contract that gets implemented.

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

> **In plain terms**
> *What:* The design became running code. Since the experiments had trained models in memory and kept only scores, an export step was built to persist deployable artifacts (3 day-ahead + 21 weekly models + the monthly tables), alongside a 10-module FastAPI package — verified end to end against live Open-Meteo data.
> *Why:* One feature builder shared between export and serving is the crucial safeguard: it guarantees the live service computes inputs exactly the way the models were trained.
> *How it shaped the project:* This is where the work stopped being a study and became a usable product.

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

> **In plain terms**
> *What:* Dependency management moved to `uv`, with `pyproject.toml` as the single source of truth (core deps plus optional extras) and a lockfile pinning all 158 packages. A version mismatch surfaced and was resolved by rebuilding the model artifacts in the new environment rather than pinning backwards.
> *Why:* One source of truth is what makes "clone it and run it" genuinely reproducible instead of "works on my machine."
> *How it shaped the project:* It set the canonical `uv sync → export → serve` recipe, and the optional-extra pattern is exactly how Stage 9 later adds its deep-learning dependencies.

---

## Stage 9 — Testing RNNs at last: the day-ahead & weekly benchmark (2026-07-18→19)

**Commit:** *uncommitted (working tree)*. Docs: `docs/2026-07-18-rnn-per-stage-opportunity-assessment.md`
(plan) · `docs/2026-07-18-rnn-dayahead-benchmark-results.md` (results). Scripts: `rnn_benchmark_common.py`,
`rnn_dayahead_experiment.py`, `rnn_weekly_experiment.py`, `rnn_benchmark_figures.py`.

**What was tried**
- A per-stage assessment surfaced the pivotal fact: every "LSTM"/"CNN" in Stages 0–2 was fed a **single
  timestep**, so the project's "RF beats LSTM" verdict had **never actually tested a real sequence model**.
- Benchmarked genuine windowed models as extra *arms* beside the RF, same panel/split/test rows:
  **day-ahead** GRU / TFT / N-HiTS (a non-recurrent control) in PyTorch Forecasting; **weekly** a hand-rolled
  gapped GRU (a 7-day history window + lead-matched `nwp_*_dayN`), because standard libraries can't express
  the leak-free per-lead NWP without a custom model.

**What was learned**
- **The "LSTM loses" verdict was an artifact** — a properly-windowed model beats the NWP-free RF floor by a
  wide margin (it's a real forecaster). **Day-ahead, though, no deep model beats the deployed RF+NWP on
  GHI/DNI** (R²: GHI RF+NWP 0.939 vs best deep 0.913; DNI 0.693 vs 0.644) — the Stage-3 information ceiling
  holds.
- **Recurrence is not the lever.** The pure GRU is the *weakest* deep model; the *non-recurrent* N-HiTS is the
  strongest and edges the RF on DHI. The modest deep gains come from covariate fusion, not recurrence.
- **The deep dividend is calibrated uncertainty** (TFT/N-HiTS 80% intervals cover ~0.78–0.98) — the fair win,
  a probabilistic one, not point accuracy.
- **Weekly flips — but honestly.** The gapped GRU beats RF+NWP at every lead and the margin *widens* with lead
  (DNI day-7 R² 0.646 vs 0.503). The driver is the **7-day history window** vs the RF's single stale lag —
  so the cheapest real fix is **giving the weekly RF more lags**, not adopting an RNN.
- **Build honesty:** swapped `neuralforecast`→`pytorch-forecasting` (a `ray` Windows-wheel block); validated
  the harness with a fully-trained GRU (GHI R² 0.907) before trusting any run so undertraining couldn't fake a
  loss; per-model `try/except` + incremental saves survived an N-HiTS API quirk mid-run.

> **In plain terms**
> *What:* The reckoning. Every "LSTM"/"CNN" the project ever ran had been fed a *single* timestep, so the old "RF beats LSTM" verdict never actually tested an RNN. Real windowed models were finally benchmarked: day-ahead they beat the no-forecast floor but not the deployed RF+NWP, and the *non-recurrent* N-HiTS outperformed the pure GRU. Weekly, a custom gapped GRU beat RF+NWP at every lead — because it sees a 7-day history window, not because it's recurrent.
> *Why:* A conclusion built on a mis-wired model isn't a conclusion; re-running it honestly is the only way to trust the answer.
> *How it shaped the project:* It closed the project's oldest open question and pointed at the cheapest real win — give the weekly RF more lags — with calibrated uncertainty as the deep models' genuine dividend.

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
- **The model is rarely the ceiling; the information is.** Across DNI (Stage 3), the horizons (4–5), and the
  RNN benchmark (Stage 9), swapping learners — even to transformers — moves point accuracy by ~1 % where the
  covariates are the true limit. Deep nets earn their place for *inputs* (a history window) and *uncertainty*
  (calibrated bands), not for architecture per se.

> **In plain terms**
> *What:* The four ideas that recur across every stage — irradiance is a perfectly-known geometry term times a barely-knowable atmosphere term; lead time decides which information helps (weather → climate as you look further out); honest attribution over flattering headlines; separate training from serving; and the big one, the model is rarely the ceiling, the information is.
> *Why:* These are the reusable lessons — the parts that would still be true on a different country or dataset.
> *How it shaped the project:* They're the principles a reader should carry forward; every stage is really an instance of one or more of them.

## Deferred / the road ahead

- **SEAS5 seasonal forecast** (ECMWF, via Copernicus CDS hindcast) to try to beat the monthly climatology
  ceiling — blocked on multi-year validation data, not on the idea.
- **Second-year (2024) satellite fetch**; **ground-truth pyranometer** validation (Open-Meteo satellite +
  its NWP may share lineage).
- **Give the weekly RF more lags** — the cheapest win from Stage 9: a multi-day history window is signal the
  current single-lag weekly RF discards, and its value grows with lead.
- **Probabilistic yield & economic metrics** (P50–P90, kWh → decisions). Stage 9 showed TFT/N-HiTS give
  *calibrated* day-ahead bands; the open work is a **probabilistic weekly** model and the economic layer.
- **Temporal Fusion Transformer** as the operational multi-horizon product — now benchmarked (Stage 9): it
  doesn't beat RF+NWP on day-ahead *point* accuracy, but it's the natural home for multi-horizon quantiles.
- **Ops hardening:** Docker, auth/rate-limits, sweeping the remaining `python …` reproduce snippets to
  `uv run`.

> **In plain terms**
> *What:* The honest to-do list — chase the monthly ceiling with a real seasonal-forecast system (SEAS5), get a second year of data and ground-truth validation, give the weekly RF more lags (Stage 9's cheap win), add probabilistic yield and economics, promote the TFT to the operational multi-horizon product, and harden ops (Docker, auth, finish the uv sweep).
> *Why:* Separating "blocked on data/validation" items from "cheap wins" tells whoever continues the project where the leverage is.
> *How it shaped the project:* It converts the stage findings into a prioritised roadmap rather than loose ideas.

## Where things live

- **Models & study docs:** `docs/2026-07-14…` (day-ahead), `docs/2026-07-15…` (weekly),
  `docs/2026-07-16-ghana-monthly-forecast.md` (monthly).
- **Inference:** `docs/2026-07-16-inference-api-design.md` (design), `serving/` (the API), `serving/README.md`,
  `notebooks/export_inference_artifacts.py` (artifact export → `models/horizon/`).
- **RNN benchmark (Stage 9):** `docs/2026-07-18-rnn-*` (plan + results), `notebooks/rnn_*` (harness + figures),
  `results/ghana/rnn_dayahead.csv` / `rnn_weekly.csv`, `docs/figures/rnn_*.png`; install `--extra deep-forecasting`.
- **Plain-language explainer:** `README_EXPLAINED.md`. **Technical:** `README_TECHNICAL.md`.
- **Run:** `uv sync` → `uv run python notebooks/export_inference_artifacts.py` → `uv run uvicorn serving.app:app`.
- Note: `models/` and `datasets` are git-ignored — the reproducible path is `uv sync` + re-running the export.

> **In plain terms**
> *What:* A directory to the actual files — study docs by horizon, the inference layer, the RNN benchmark, the two READMEs, and the one-line run recipe (`uv sync` → export → serve).
> *Why:* Because models and datasets are git-ignored, knowing "sync then re-run the export" is the difference between reproducing the project and being stuck.
> *How it shaped the project:* It's the practical on-ramp anyone cloning the repo starts from.

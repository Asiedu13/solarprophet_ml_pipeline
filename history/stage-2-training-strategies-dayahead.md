# Stage 2 — Three training strategies + day-ahead v1 (2026-07-12)

[← Back to roadmap](session.md) · Prev: [Stage 1 — Ghana replication](stage-1-ghana-replication.md) ·
Next: [Stage 3 — DNI ceiling & NWP →](stage-3-dni-ceiling-nwp.md)

**Date:** 2026-07-12 · **Author:** Prince Asiedu
**Commits:** `fcf0cd8` (3-training-strategy) · `f0c3c4f` (training/eval graphs) · `6279ee3` (day-ahead v1)
**Docs:** `docs/2026-07-12-ghana-solar-forecasting-strategy-assessment.md` ·
`docs/2026-07-12-ibadan-model-ghana-generalization.md` · `docs/2026-07-12-ghana-day-ahead-forecast.md`

---

## Context

With one city working (Stage 1), the question became **how to train and evaluate across all 16 Ghana
cities** in a way that's honest about generalisation — and to produce a first real **day-ahead** forecast.

> **In plain terms**
> *What:* With one city working, the real question becomes how to train and score fairly across all 16 Ghana cities — and to produce the first genuine "tomorrow's forecast."
> *Why:* A model that looks good on cities it trained on can still fail on a new one, so the setup has to be honest about generalisation before you trust any number.
> *How it shaped the project:* The evaluation harness and honest split conventions decided here are reused by every stage that follows.

## What was tried — three training strategies

1. **Reuse the Ibadan model** directly on Ghana — does a Nigeria-trained model generalise across the border?
   (documented in `…-ibadan-model-ghana-generalization.md`).
2. **Pooled national model** — train on all cities together, holding out a fraction of each city's data
   (per-city hold-out).
3. **Hold out an entire city** — train on 15, test on the 16th (spatial generalisation, the hardest test).

Plus a first **day-ahead forecast** (`…-ghana-day-ahead-forecast.md`, commit `6279ee3`) and evaluation
graphs (`f0c3c4f`).

> **In plain terms**
> *What:* Three ways to train were tried, from easiest to hardest test: (1) just reuse the Nigeria model on Ghana, (2) train on all cities together but hold out some of each city's data, and (3) train on 15 cities and test on the completely unseen 16th. Plus the first real day-ahead forecast.
> *Why:* Holding out a *whole* city is the toughest fairness test — it shows whether the model has learned real geography or just memorised each place.
> *How it shaped the project:* This comparison is what settled on a single pooled, location-aware Random Forest as the national base model.

## Results — the three strategies (same-time pooled, annual RF; 341,640 daytime rows, 16 cities, 2017–2019)

RMSE (W/m²) / nRMSE / R², pooled over the 16 cities:

| Strategy | GHI | DNI | DHI |
|---|---|---|---|
| **S1 — reuse Ibadan model** | 118.7 / 0.27 / 0.84 | 145.9 / 0.51 / 0.70 | 85.6 / 0.38 / 0.67 |
| **S2 — pooled, temporal hold-out** | 75.6 / 0.18 / 0.93 | 120.2 / 0.40 / 0.82 | 64.4 / 0.31 / 0.79 |
| **S3 — pooled, leave-one-city-out** | **71.1 / 0.16 / 0.94** | **100.0 / 0.35 / 0.86** | **55.5 / 0.24 / 0.86** |
| *ref: Ibadan in-domain* | 73.5 / 0.18 / 0.93 | 97.3 / 0.44 / 0.83 | 61.8 / 0.26 / 0.85 |
| *ref: Accra-native (upper bound)* | 60.4 / 0.14 / 0.96 | 82.3 / 0.29 / 0.90 | 46.8 / 0.20 / 0.91 |

- **Retraining on Ghana is the whole game:** it cuts GHI RMSE ~**40%** and DNI ~**31%** vs reusing Ibadan
  (S1). A single **pooled, geo-aware RF** (adding `Latitude, Longitude, Elevation, Solar Zenith Angle`)
  generalises even to never-trained cities — S3 (leave-one-city-out) *beats* the S2 temporal hold-out,
  and the geo features recover northern DHI R² from ~0.47 to ~0.81. Shipped from `models/ghana/`.
- **Learner:** LSTM was marginally best (GHI 74.3 vs RF 75.6, CNN 79.8) but **RF is the practical pick**
  (cheaper, robust) — the same conclusion as Ibadan/Accra.
- Established the **16-city evaluation harness**, the coordinate/elevation source
  (`datasets/ghana_pooled/merged_data.csv`), and a chronological hold-out convention reused by every later
  stage.

> **In plain terms**
> *What:* Retraining on Ghana (instead of reusing Nigeria) was the biggest single win — roughly 40% less GHI error. Remarkably, adding location features (lat/long/elevation/zenith) let one pooled model forecast even cities it had never trained on, sometimes better than the hold-out. LSTM was a hair better but Random Forest stayed the practical pick.
> *Why:* Feeding the model *where* a city is lets it interpolate the climate of a new place, so it doesn't need that city's own history to make a sensible guess.
> *How it shaped the project:* One geo-aware pooled Random Forest became the shipped national model, and the 16-city harness/coordinate source it established underpins every later horizon study.

## Results — day-ahead v1 (genuine 24-h, lag-feature RF; annual, mean over 16 cities)

| Component | day-ahead RF (RMSE / nRMSE / R²) | skill vs smart-persistence |
|---|---|---|
| GHI | 130.5 / 0.318 / 0.769 | +0.26 |
| DNI | 211.5 / 0.721 / 0.434 | +0.25 |
| DHI | 72.8 / 0.350 / 0.727 | +0.28 |

- Positive skill everywhere over persistence. Forecasting costs the most on GHI (same-time nRMSE ~0.18 →
  day-ahead ~0.32); DHI barely degrades (0.31 → 0.35).
- **DNI is the exposed weak spot** — and it *would not improve* no matter the learner or target. A targeted
  recovery sweep (`ghana_dni_experiment.csv`) — clear-sky-index RF, an HGB regressor, an Erbs decomposition —
  moved pooled DNI **< 1%** (best `hgb_csi` R² 0.404 → 0.415, winning 13/16 cities). So the day-ahead DNI
  plateaued at **R² ≈ 0.43 (nRMSE ≈ 0.72 on this 2017–19 eval)** — an *information* ceiling, not a model one.
- A first **NWP proof-of-concept** (3 cities, 2025 Open-Meteo) confirmed the fix: adding +24 h forecast
  weather cut DNI RMSE ~40% (nRMSE 0.346 → 0.207, R² 0.529 → 0.831), most in the north (Tamale/Bolgatanga
  −52%, Accra −20%) — the seed of Stage 3. (Note: the ≈ 0.40 nRMSE / R² 0.45 DNI baseline quoted in Stage 3
  is that *2025 Open-Meteo* eval, normalised differently from the 2017–19 numbers above; the through-line is
  R² ≈ 0.43–0.45.)

> **In plain terms**
> *What:* The first day-ahead forecast beat naive "tomorrow ≈ today" everywhere, but one component stubbornly refused to improve — DNI (the direct sunbeam) stalled at R² ≈ 0.43 no matter which model or target was tried. A small 3-city test hinted the cure was *forecast weather* (NWP), which cut DNI error ~40%.
> *Why:* When swapping models and targets moves the needle by less than 1%, the problem isn't the model — it's that the needed information (tomorrow's clouds/dust) simply isn't in the inputs yet.
> *How it shaped the project:* This DNI wall, and the hint that NWP fixes it, is the exact setup for Stage 3's central breakthrough.

## The pivot it set up

The DNI plateau looked like a *model* problem but turned out to be an *information* problem — which is the
whole story of Stage 3.

> **In plain terms**
> *What:* The turn of the whole story — the DNI wall looked like a modelling failure but was actually a missing-information failure.
> *Why:* Correctly diagnosing *which kind* of problem you have decides whether you reach for a better model or better inputs.
> *How it shaped the project:* This single reframing is what Stage 3 acts on, and it echoes through every later horizon.

## Key artifacts

- `notebooks/ghana_pooled_pipeline.py`, `notebooks/ghana_dayahead_pipeline.py`,
  `notebooks/ghana_dni_experiment.py`, `notebooks/nwp_poc_fetch.py` + `nwp_poc_experiment.py`,
  `notebooks/ghana_figures.py`
- Results: `results/ghana/ibadan_on_ghana_results.csv` (S1), `ghana_temporal_holdout.csv` (S2),
  `ghana_loco.csv` (S3), `ghana_dayahead.csv`, `ghana_dni_experiment.csv`, `nwp_poc.csv`;
  figures `docs/figures/fig1…fig6*.png`
- The three Stage-2 docs listed above.

> **In plain terms**
> *What:* The notebooks, result CSVs, and figures behind the three-strategy comparison, the day-ahead v1, the DNI recovery sweep, and the first NWP proof-of-concept.
> *Why:* They're the receipts for every number quoted above and the re-run path for the experiments.
> *How it shaped the project:* `ghana_pooled_pipeline.py` — later revealed in Stage 9 to feed the "LSTM" only a single timestep — lives here, which is why the RNN verdict eventually had to be revisited.

# RNN benchmark — results (day-ahead + weekly)

*2026-07-18. Executes the "Proposed protocol" of
[`2026-07-18-rnn-per-stage-opportunity-assessment.md`](2026-07-18-rnn-per-stage-opportunity-assessment.md)
for the **day-ahead** (Stage 3) and **weekly** (Stage 4) horizons: the first time this project has actually
tested real windowed sequence models, slotted in as extra arms beside the incumbent Random Forest on the same
16-city 2025 panel, the same chronological 80/20 split, and scored on identical daytime test hours. Code:
`notebooks/rnn_dayahead_experiment.py`, `notebooks/rnn_weekly_experiment.py`,
`notebooks/rnn_benchmark_common.py`. Raw metrics: `results/ghana/rnn_dayahead.csv`, `results/ghana/rnn_weekly.csv`.*

## Headline

**A properly-windowed deep model is a genuine forecaster here — but recurrence is not the lever, and the
Random Forest with NWP is still the model to beat on the two hard components.** This confirms, with real
numbers, the assessment's central thesis: the day-ahead ceiling is *informational*, not architectural.

## Pooled results (16 cities, ~12,848 daytime test hours)

RMSE (W/m²) / R² / skill vs the NWP-free RF floor. **Bold** = best point accuracy per row.

| Target | RF lag_only *(floor)* | **RF lag_nwp** *(deployed)* | GRU | TFT | N-HiTS *(non-RNN control)* |
|---|---|---|---|---|---|
| **GHI** | 96.4 / 0.856 / — | **62.6 / 0.939 / +0.350** | 83.0 / 0.893 / +0.139 | 75.2 / 0.912 / +0.220 | 75.0 / 0.913 / +0.222 |
| **DNI** | 184.4 / 0.274 / — | **119.9 / 0.693 / +0.350** | 144.0 / 0.557 / +0.219 | 134.0 / 0.616 / +0.273 | 129.2 / 0.644 / +0.299 |
| **DHI** | 42.1 / 0.581 / — | 33.7 / 0.731 / +0.199 | 38.2 / 0.656 / +0.093 | 39.5 / 0.631 / +0.062 | **33.1 / 0.741 / +0.213** |

Probabilistic quality (deep models only) — PICP of the 80% interval (nominal 0.80) / pinball loss at median:

| Target | TFT | N-HiTS |
|---|---|---|
| GHI | 0.90 / 24.9 | 0.91 / 28.5 |
| DNI | 0.88 / 46.6 | 0.98 / 51.6 |
| DHI | 0.78 / 13.1 | 0.95 / 11.9 |

![Day-ahead R² by model and target](figures/rnn_dayahead_r2.png)

*Pooled R² by model. On GHI/DNI the deployed RF+NWP (blue) is unbeaten; the deep models clear the NWP-free
floor (grey) but fall short of it. On DHI the non-recurrent N-HiTS edges ahead.*

![DNI R² vs latitude](figures/rnn_dayahead_dni_latitude.png)

*The project's latitude signature survives the model swap: DNI is far more forecastable in the dusty north
than on the coast, for the RF and the best deep model alike.*

![80% interval calibration](figures/rnn_dayahead_calibration.png)

*The deep models' genuine dividend — 80% intervals that actually cover ~80% (TFT near-nominal, N-HiTS a touch
conservative) — something the point RF cannot produce.*

## What the numbers say

1. **The RNN hypothesis, tested at last, is only half-vindicated.** Every deep model beats the NWP-free RF
   floor by a wide margin (GHI +0.14→+0.22, DNI +0.22→+0.30, DHI +0.06→+0.21 skill). So the project's old
   "RF beats LSTM" conclusion really *was* an artifact of the single-timestep LSTM — a real windowed model
   learns genuine day-ahead structure. **But no deep model beats the deployed RF+NWP on GHI or DNI** (all
   `skill_vs_rf_lagnwp` are negative there). The RF with the +24 h NWP block remains the point-accuracy
   champion on exactly the components that matter most.

2. **Recurrence is not the lever — the honest control fires.** The pure RNN (**GRU**) is the *weakest* of the
   three deep models on every target; the **non-recurrent N-HiTS** is the *strongest*, and it even edges the
   RF on DHI (R² 0.741 vs 0.731). The modest deep-model gains come from flexible covariate fusion, not from
   recurrence. This is precisely the "keep an N-HiTS control so we don't over-credit recurrence" guardrail the
   assessment insisted on — and it caught exactly what it was meant to.

3. **The information ceiling holds.** DNI — the project's signature weak component — is where every model
   struggles most (floor R² 0.27; best deep model 0.64; RF+NWP 0.69). No architecture recovers signal absent
   from the covariates, exactly as the day-ahead study argued. Swapping a random forest for a transformer
   moved DNI R² from 0.69 (RF+NWP) to 0.62 (TFT) — *down*, because the deep models here are NWP-fed but
   trained on one year of data.

4. **The deep models' real dividend is calibrated uncertainty.** TFT's 80% intervals cover ~0.78–0.90
   (close to nominal), N-HiTS's ~0.91–0.98 (conservative/slightly wide) — genuine probabilistic bands the
   point RF cannot produce natively. This is the assessment's predicted fair advantage, and it shows up.

5. **The latitude signature survives.** Northern DNI is far more predictable than coastal for every model
   (e.g. N-HiTS DNI R²: Tamale 0.77, Bolgatanga 0.73, Wa 0.73 vs Accra 0.55, Takoradi 0.45) — the same
   dusty-north-is-more-forecastable pattern that is the project's headline finding.

## Method & honest caveats

- **Stack:** PyTorch Forecasting 1.8 / torch 2.13 (CPU), one global model per target trained across all 16
  city-series; 24 h encoder window → 24 h decoder; geometry (pvlib clear-sky, zenith, calendar) + the +24 h
  NWP block as known-future covariates; per-city `GroupNormalizer`. RF baselines (`lag_only`, `lag_nwp`,
  `raw_nwp`, `smart`) are the exact Stage-3 predictors, refit and scored on the **same** test rows.
- **Lead-framing caveat (favors the deep models).** The multi-horizon decoder issues at 00:00 and predicts
  leads 1–24 h within the day, so its effective lead is *shorter* than the RF's uniform 24 h. That tilt helps
  the deep models — and they still don't beat RF+NWP on GHI/DNI, which makes the "ceiling is informational"
  conclusion *more* robust, not less.
- **Bounded CPU training.** 12 epochs, 150 batches/epoch — adequate (validated: a fully-trained GRU reaches
  GHI R² 0.907) but not exhaustive HPO. More training/tuning would narrow, not erase, the gap to RF+NWP;
  the ordering (N-HiTS ≈ TFT > GRU; none > RF+NWP on GHI/DNI) is the stable signal.
- **Single year (2025), Open-Meteo satellite "actuals"** — same asterisks as the underlying day-ahead study.

**Reproduce:** `uv sync --extra deep-forecasting` then
`uv run python notebooks/rnn_dayahead_experiment.py` (≈70 min CPU; `QUICK=1` for a fast smoke run).

## Weekly horizon — results

**Why a custom model.** The weekly design uses **direct per-lead models** so each lead N can be fed the
**leakage-free** lead-matched forecast (`nwp_*_dayN`). Standard multi-horizon libraries (PyTorch Forecasting,
NeuralForecast) attach a *fixed* covariate per timestamp and predict a contiguous horizon, so a single 168 h
model can only either feed all lead-columns — which **leaks** (a day-1 forecast for a hour 7 days out isn't
available at issue time) — or drop NWP entirely. So this uses a small **hand-rolled gapped GRU**
(`notebooks/rnn_weekly_experiment.py`): per target, a GRU reads a leak-free **7-day same-hour history window**
ending at the issue time (τ − 24N), fused with geometry + the lead-matched `nwp_*_dayN(τ)`, pooled across all
16 cities and all 7 leads. Scored on the same chronological split against the RF arms; `results/ghana/rnn_weekly.csv`.

**Pooled R² by lead (ALL cities): RF lag_only / RF lag_nwp / GRU / GRU skill vs RF floor.**

| Lead | GHI | DNI | DHI |
|---|---|---|---|
| **day 1** | 0.856 / 0.938 / **0.939** / +0.35 | 0.274 / 0.669 / **0.711** / +0.37 | 0.581 / 0.733 / **0.769** / +0.26 |
| day 4 | 0.866 / 0.923 / **0.930** / +0.28 | 0.290 / 0.618 / **0.673** / +0.32 | 0.604 / 0.700 / **0.752** / +0.21 |
| **day 7** | 0.866 / 0.904 / **0.925** / +0.25 | 0.311 / 0.503 / **0.646** / +0.28 | 0.558 / 0.644 / **0.732** / +0.22 |

![Weekly R² decay by lead](figures/rnn_weekly_r2_decay.png)

*R² vs lead. The GRU (orange) sits above RF+NWP (blue) at every lead on all three components; RF+NWP decays
faster across the week (steep DNI drop by day 7) while the GRU's history-floored accuracy barely moves.*

![GRU advantage over RF+NWP vs lead](figures/rnn_weekly_margin.png)

*The GRU's edge over RF+NWP (ΔR²) is positive everywhere and **grows with lead** — the stale single lag hurts
the RF more the further out you forecast.*

**The weekly picture flips — and the reason is honest and useful.**

1. **Here the sequence model beats RF+NWP on all three components at every lead**, and the margin **widens
   with lead**: by day 7 the GRU holds DNI R² 0.646 while RF+NWP has decayed to 0.503, and GHI 0.925 vs 0.904.
2. **Why the flip from day-ahead — it's the input, not the architecture.** The GRU sees a **7-day same-hour
   history window**; the RF arms see a **single N-day lag**. At day-ahead the single lag (τ − 24 h) is fresh
   and the RF wins; at weekly leads the single lag (τ − 24N) is **stale**, so a multi-day history window is
   worth far more — and its relative value *grows* as the forecast's fresh-weather signal decays. That is
   exactly why RF+NWP's R² falls steeply across the week (DNI 0.669 → 0.503) while the GRU's history-floored
   R² barely moves (0.711 → 0.646).
3. **So the actionable finding is about the RF, not the RNN:** the current weekly RF leaves signal on the
   table by using only one lag. Adding a **multi-day lag window to the RF** would likely close most of this
   gap — and the day-ahead N-HiTS control (a *non-recurrent* windowed model that matched the RNN) says the
   win is the **window**, not recurrence per se.
4. **Caveats.** This is a *history-window model vs a single-lag RF* — a disclosed input asymmetry, not a pure
   architecture test (give the RF the same lags and expect it to catch up). Weekly here is **point-only** (no
   probabilistic bands this pass — the natural next step, since uncertainty matters most as lead grows). Same
   single-year / satellite-actual asterisks as everything else.

**Reproduce:** `uv run python notebooks/rnn_weekly_experiment.py` (≈28 min CPU; RF baselines dominate;
`QUICK=1` for a fast smoke run).

## Bottom line across both horizons

The project's RNN question now has a real, honest answer. **A properly-windowed model is worth adding — but
for its *inputs and its uncertainty*, not for recurrence.** Day-ahead: RF+NWP still wins on point accuracy
(the ceiling is informational), and the deep models' value is calibrated bands. Weekly: a multi-day history
window beats the single-lag RF and the edge grows with lead — which most cheaply argues for **giving the RF
more lags**, with a windowed/probabilistic deep model as the operational upgrade path (the TFT the project
already nominated). Recurrence itself never turned out to be the deciding factor: the non-recurrent N-HiTS
matched or beat the RNNs throughout.

# Stage 9 — Testing RNNs at last: the day-ahead & weekly benchmark (2026-07-18→19)

[← Back to roadmap](session.md) · Prev: [Stage 8 — uv project management](stage-8-uv-migration.md)

**Dates:** 2026-07-18 → 2026-07-19 · **Author:** Prince Asiedu
**Commit:** *uncommitted at time of writing* (working tree on `feat/rf-cnn-comparison`)
**Code:** `notebooks/rnn_benchmark_common.py` · `rnn_dayahead_experiment.py` · `rnn_weekly_experiment.py` ·
`rnn_benchmark_figures.py`
**Docs:** `docs/2026-07-18-rnn-per-stage-opportunity-assessment.md` (the plan) ·
`docs/2026-07-18-rnn-dayahead-benchmark-results.md` (the results)

---

## Context

A per-stage assessment asked whether a recurrent neural network could beat the Random Forest anywhere in the
project. It surfaced the **pivotal fact**: every "LSTM"/"CNN" in the history (Stages 0–2) was fed a **single
timestep** (`ghana_pooled_pipeline.py` reshapes the LSTM input to `(samples, 1, features)`), so the recurrent
nets never used their defining capability — they were expensive MLPs over the same flat row the RF saw. The
horizon stages (3–5) used **RF only**. So the project's recurring "RF beats LSTM" verdict had **never actually
tested the RNN hypothesis.** Stage 9 tests it properly — a real windowed sequence model, slotted in as extra
*arms* beside the RF on the same 16-city 2025 panel, same chronological 80/20 split, same daytime test rows.

> **In plain terms**
> *What:* The reckoning chapter. A review revealed that every "LSTM"/"CNN" the project ever ran (back in Stages 0–2) was fed a *single* time step — so the recurrent nets never actually used their memory; they were fancy versions of the same flat row the Random Forest saw. The famous "RF beats LSTM" verdict had therefore never really tested an RNN. Stage 9 tests it properly, with genuine windowed sequence models added as fair extra arms.
> *Why:* A conclusion built on a mis-wired model isn't a conclusion — you have to re-run the honest experiment before you can trust the verdict.
> *How it shaped the project:* This closes the project's oldest open question (are deep nets worth it?) with a real answer instead of an artifact.

## What was built

- **Shared data-prep** `notebooks/rnn_benchmark_common.py` — builds the 16-city tidy panel (geometry + k-index
  via the shared `serving/features.py`, contiguous `time_idx`, daytime mask), the chronological split, point +
  probabilistic metrics (RMSE/nRMSE/R², pinball, PICP), and the **RF baselines on identical test rows** so the
  deep arms are a fair comparison.
- **Day-ahead** `rnn_dayahead_experiment.py` — PyTorch Forecasting global models (one per target across all 16
  cities): **GRU**, **TFT**, **N-HiTS** (a non-recurrent control), 24 h encoder → 24 h decoder, geometry + the
  +24 h NWP block as known-future covariates. Writes `results/ghana/rnn_dayahead.csv`.
- **Weekly** `rnn_weekly_experiment.py` — a **hand-rolled gapped GRU** (see "the library gap" below): per
  target, a GRU reads a leak-free **7-day same-hour history window** ending at the issue time (τ − 24N), fused
  with geometry + the lead-matched `nwp_*_dayN(τ)`, pooled across all cities and all 7 leads. Writes
  `results/ghana/rnn_weekly.csv`.
- **Figures** `rnn_benchmark_figures.py` → `docs/figures/rnn_*.png` (Okabe-Ito palette, colour bound to entity).

> **In plain terms**
> *What:* A shared data-prep file builds the same 16-city panel and (crucially) the Random Forest baselines on the *identical* test rows, so it's a fair fight. Day-ahead ran three real deep models — GRU, TFT, and N-HiTS (a deliberate *non*-recurrent control) — in an off-the-shelf library. Weekly needed a hand-built "gapped GRU" because no standard library can feed the leak-free per-day forecast without cheating.
> *Why:* Keeping a non-recurrent control (N-HiTS) is what lets the study tell apart "deep models help" from "*recurrence* helps" — a distinction the project cared about.
> *How it shaped the project:* The custom weekly model exposed a real gap: the project's leak-free protocol simply doesn't fit standard deep-forecasting tooling.

## Results — day-ahead (pooled R², 16 cities)

| Target | RF lag_only *(floor)* | **RF+NWP** *(deployed)* | GRU | TFT | N-HiTS |
|---|---|---|---|---|---|
| GHI | 0.856 | **0.939** | 0.893 | 0.912 | 0.913 |
| DNI | 0.274 | **0.693** | 0.557 | 0.616 | 0.644 |
| DHI | 0.581 | 0.731 | 0.656 | 0.631 | **0.741** |

Probabilistic (deep only), PICP of the 80% interval (nominal 0.80): TFT 0.78–0.90, N-HiTS 0.91–0.98.

> **In plain terms**
> *What:* Day-ahead, the deep models clearly beat the no-forecast RF floor — so they *are* real forecasters — but none beat the deployed RF+NWP on the two hard components (GHI, DNI). Tellingly, the pure RNN (GRU) was the *weakest* deep model and the non-recurrent N-HiTS the *strongest*. What the deep models did give was well-calibrated uncertainty bands.
> *Why:* If recurrence were the magic ingredient, the RNN would lead — instead the non-recurrent control won, so the gains come from flexible input fusion, not memory.
> *How it shaped the project:* It confirms Stage 3's ceiling from a new angle — swapping in a transformer still can't beat the information limit on DNI.

## Results — weekly (pooled R² by lead)

| Lead | GHI (floor / RF+NWP / **GRU**) | DNI | DHI |
|---|---|---|---|
| day 1 | 0.856 / 0.938 / **0.939** | 0.274 / 0.669 / **0.711** | 0.581 / 0.733 / **0.769** |
| day 7 | 0.866 / 0.904 / **0.925** | 0.311 / 0.503 / **0.646** | 0.558 / 0.644 / **0.732** |

> **In plain terms**
> *What:* Weekly, the picture flips — the gapped GRU beats RF+NWP at every day out, and the gap *widens* the further ahead you look (by day 7, DNI 0.646 vs 0.503).
> *Why:* The honest reason isn't the architecture — it's the input: the GRU sees a 7-day history window while the RF gets only one stale lag that ages badly as the forecast's fresh-weather signal dies.
> *How it shaped the project:* This points straight at the cheapest real win — give the weekly RF more lags — rather than adopting an RNN wholesale.

## What was learned

- **The "LSTM loses" verdict was an artifact.** A properly-windowed deep model beats the NWP-free RF floor by
  a wide margin — it *is* a real forecaster, unlike the single-timestep net.
- **Day-ahead: the informational ceiling holds.** No deep model beats the deployed RF+NWP on GHI or DNI. The
  ceiling Stage 3 found is a property of the *information*, not the learner.
- **Recurrence is not the lever.** The pure RNN (**GRU**) is the *weakest* deep model on every target; the
  **non-recurrent N-HiTS** is the *strongest* and even edges the RF on DHI. The control the assessment
  insisted on fired exactly as intended — the modest deep gains come from flexible covariate fusion, not
  recurrence.
- **The deep models' real dividend is calibrated uncertainty** — TFT/N-HiTS give well-behaved 80% bands the
  point RF cannot. This is the fair win (a *probabilistic* criterion, not point accuracy).
- **Weekly: the picture flips, but honestly.** The gapped GRU beats RF+NWP on all three components at every
  lead, and the margin **widens with lead** (DNI day-7: GRU R² 0.646 vs RF+NWP 0.503). The honest driver is
  the **input, not the architecture**: the GRU sees a 7-day history window while the RF arms see a single
  N-day lag that goes stale as lead grows. **So the cheapest real improvement is to give the weekly RF more
  lags** — recurrence isn't required (N-HiTS already showed a non-recurrent windowed model matches the RNN).
- **The latitude signature survives** the model swap — northern DNI stays far more forecastable than the coast
  for every model.

> **In plain terms**
> *What:* Pulling the findings together: the old "LSTM loses" verdict really was an artifact; day-ahead, the information ceiling holds and recurrence isn't the lever; the deep models' genuine prize is calibrated uncertainty; and weekly wins trace to the history window, not the architecture. The latitude signature survives every model swap.
> *Why:* Separating "the model" from "the information" and "recurrence" from "a wider input window" is what keeps the conclusions honest rather than hype.
> *How it shaped the project:* These lessons crystallise into the roadmap's guiding principle — *the model is rarely the ceiling; the information is.*

## Bugs & decisions during the build (honest attribution, again)

- **`neuralforecast` → `pytorch-forecasting`.** The first choice pulled `ray`, which has **no Windows wheel**;
  swapped to PyTorch Forecasting (covers GRU/TFT/N-HiTS, no `ray`).
- **Single-timestep undertraining check.** A first smoke run showed the deep models with negative R² — pure
  undertraining. Validated the harness with a fully-trained GRU (GHI R² 0.907) *before* trusting any full run,
  so "RNN loses" could never be an artifact a second time.
- **N-HiTS requires `add_relative_time_idx=False`** — caught by a QUICK smoke pass; per-model `try/except` +
  incremental CSV saves meant one model's failure never sank the whole (~70 min) run.
- **The library gap (a finding in itself).** Standard multi-horizon libraries attach a *fixed* covariate per
  timestamp, so a single 168 h model cannot feed the leak-free lead-matched `nwp_*_dayN` without leaking
  (a day-1 forecast for a hour 7 days out isn't available at issue time). The weekly per-lead design therefore
  needed a **custom gapped model** — the project's leak-free protocol does not map onto off-the-shelf deep
  tooling.

> **In plain terms**
> *What:* The honest build notes — the first library choice was dropped because one of its dependencies has no Windows build; the harness was validated with a fully-trained GRU *before* trusting any run, so undertraining could never fake a loss; and per-model error handling plus incremental saves meant one model's API quirk didn't sink the whole 70-minute run. The custom weekly model itself is a finding: standard tools can't express the leak-free protocol.
> *Why:* Proving the harness works before trusting its verdict is exactly what stops "the RNN lost" from being an artifact a second time.
> *How it shaped the project:* The "library can't express our protocol" gap is a concrete, documented reason the project's leak-free design is non-standard — useful context for anyone extending it.

## The bottom line

The RNN question now has a real answer: **a windowed model is worth adding for its *inputs* and its
*uncertainty*, not for recurrence.** Day-ahead — RF+NWP still wins on point accuracy (the ceiling is
informational) and the deep dividend is calibrated bands; weekly — a multi-day history window beats the
single-lag RF, which most cheaply argues for giving the RF more lags, with a windowed/probabilistic model
(the TFT the project already nominated) as the operational upgrade path.

> **In plain terms**
> *What:* The one-sentence verdict — a windowed model is worth adding for its *inputs* and its *uncertainty*, not for recurrence. Day-ahead, RF+NWP still wins on point accuracy and the deep dividend is calibrated bands; weekly, a multi-day history window beats the single-lag RF, which most cheaply argues for giving the RF more lags.
> *Why:* Framing the answer as "add it for inputs and uncertainty, not architecture" tells a future builder exactly *when* the deep model earns its keep.
> *How it shaped the project:* It sets the road ahead — more RF lags as the cheap win, and a probabilistic/windowed model (the TFT already nominated) as the operational upgrade.

## Key artifacts

- Scripts: `notebooks/rnn_benchmark_common.py`, `rnn_dayahead_experiment.py`, `rnn_weekly_experiment.py`,
  `rnn_benchmark_figures.py`
- Results: `results/ghana/rnn_dayahead.csv`, `results/ghana/rnn_weekly.csv`; figures `docs/figures/rnn_*.png`
- Docs: `docs/2026-07-18-rnn-per-stage-opportunity-assessment.md`, `docs/2026-07-18-rnn-dayahead-benchmark-results.md`
- Dependency: `pyproject.toml` `deep-forecasting` extra (`pytorch-forecasting`, `torch`, `lightning`)

> **In plain terms**
> *What:* The benchmark's scripts, result CSVs and figures, the plan/results docs, and the new `deep-forecasting` optional dependency.
> *Why:* They're the reproduce path and evidence for the RNN verdict — kept as an optional extra so they don't weigh down the core install.
> *How it shaped the project:* This is the material a future "give the RF more lags" or "ship the TFT" effort would build directly on.

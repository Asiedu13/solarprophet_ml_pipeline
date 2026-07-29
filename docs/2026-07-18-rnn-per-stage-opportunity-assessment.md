# RNNs for the Ghana solar forecaster — a per-stage opportunity assessment

*2026-07-18. Prince Asiedu. A read-across of the whole project ([`history/session.md`](../history/session.md),
Stages 0–8) asking, stage by stage: **could a recurrent neural network make a better model here, and if so
which existing RNN should we benchmark against?** This is an assessment and a benchmark plan — no models are
trained in it. Numbers quoted are the verified results already in the stage docs.*

---

## TL;DR

1. **The project has never actually tested an RNN.** Every "LSTM" and "CNN" benchmark in the history
   (Stages 0–2) was fed a **single timestep** — the network saw the same flat feature row the Random Forest
   saw, with no window of past hours to recur over. "RF beat LSTM" is therefore *not* evidence against
   recurrent models; the hypothesis is still open.
2. **Stages 3–5 used Random Forest only** — no neural network of any kind touched the day-ahead, weekly, or
   monthly horizons, which are exactly the sequence-forecasting problems where RNNs are designed to help.
3. **Where an RNN can plausibly help:** the **day-ahead** (Stage 3) and **weekly** (Stage 4) horizons, via a
   *sequence-to-sequence* model that ingests a real past-hours window **and** the known-future NWP forecast on
   the decoder. Where it can't: **same-time** regression (Stages 0–2; a tabular problem RF already fits well)
   and **monthly** (Stage 5; a climatology lookup with no weather signal left to model).
4. **Honest expectation:** on *point, short-horizon* accuracy the literature says a well-tuned RNN typically
   **ties** a well-tuned RF/XGBoost — do not expect a landslide. The genuine wins are (a) day-ahead multi-step
   with NWP covariates and (b) **probabilistic** output (P50–P90 bands), which the project has flagged as
   missing and which trees do not give natively. And no architecture recovers the **DNI information ceiling**
   (Stage 3) — that gap is missing forecast signal, not a missing model.
5. **What to benchmark:** a seq2seq LSTM/GRU encoder–decoder, **TFT** (the LSTM+attention model already named
   as the future operational architecture), **DeepAR** (global, probabilistic), and one cheap non-RNN control
   (**N-HiTS**/**TiDE**) so we don't over-invest in recurrence. Run them in **NeuralForecast** / **PyTorch
   Forecasting**, reusing the existing arms-based evaluation harness.

---

## Why this assessment exists — the benchmark that was never run

The single most important fact for this whole question lives in the code, not the docs. In the pooled
training pipeline `notebooks/ghana_pooled_pipeline.py` (and identically in both original notebooks,
`Solar Radiation Prediction.ipynb` and `Solar Radiation Prediction - Accra.ipynb`), the "LSTM" is built and
fed like this:

```python
# notebooks/ghana_pooled_pipeline.py
def _build_deep(kind, n):
    ...
    return Sequential([Input((1, n)),                 # <-- shape (timesteps=1, features=n)
        LSTM(100, return_sequences=True), Dropout(0.3),
        LSTM(100, return_sequences=True), Dropout(0.3),
        LSTM(100), Dropout(0.3), Dense(3)])

def _reshape(kind, X):
    if kind == 'cnn':  return X.reshape((X.shape[0], X.shape[1], 1))
    if kind == 'lstm': return X.reshape((X.shape[0], 1, X.shape[1]))   # <-- one timestep per sample
```

An LSTM with an input length of **one timestep** has nothing to recur over: three stacked `LSTM(100)` layers
collapse to an expensive multilayer perceptron over the *same* engineered feature row the RF receives. The
CNN is no more temporal — its `Conv1D` slides over the **feature axis**, not over time. So the project's
recurring conclusion, "RF ties or beats LSTM/CNN" (Stage 0 selection; Stage 2 pooled: LSTM GHI RMSE 74.3 vs
RF 75.6 vs CNN 79.8 W/m²), was measured on networks that **never used their defining capability**.

A real RNN test feeds the model a **window of consecutive hours** (e.g. the past 24–48 h) as the time axis,
so the recurrence can learn persistence, diurnal shape, and ramp dynamics — and, for the forecast horizons,
consume the **known-future NWP** hour by hour. That test has not been run. Everything below is about where
running it properly is worth the cost.

### What an RNN needs in order to beat the RF here

| Ingredient | Why it matters | Present in this project? |
|---|---|---|
| A **past-hours input window** (real timesteps) | The whole point of recurrence; absent, an RNN ≈ MLP | **Missing so far** — the gap above |
| **Known-future covariates** (NWP on the decoder) | The day-ahead signal the RF already exploits as flat lag/NWP columns; a seq2seq consumes them across the horizon | Available (Open-Meteo NWP, Stage 3) |
| **Global / multi-series training** (16 cities × 3 components) | RNNs are data-hungry; pooling all series is how DeepAR/TFT get enough rows | Natural fit — pooled data already exists |
| **Probabilistic output** (quantiles) | The project's stated gap (P50–P90 yield); trees don't give it natively | Wanted, not yet built (Stages 5–6 roadmap) |

---

## Per-stage assessment

| Stage | Problem type | Can an RNN help? | Best-fit RNN | Honest expected gain |
|---|---|---|---|---|
| 0 — Ibadan origins | single-site, same-time regression | **Marginal** | windowed LSTM/GRU | ~ties RF; not worth it alone |
| 1 — Ghana/Accra replication | single-site, same-time | **Marginal** | windowed GRU | ~ties RF |
| 2 — pooled national + day-ahead v1 | same-time (pooled) **+** first 24 h forecast | **Same-time: low. Day-ahead: yes** | global seq2seq / DeepAR | small on point; real on uncertainty |
| 3 — DNI ceiling & NWP | **day-ahead, NWP-driven** | **Yes — prime target** | seq2seq enc–dec w/ future NWP; TFT | ties-to-small on point (ceiling-bound); wins on calibrated bands |
| 4 — weekly decay | **1–7 day multi-horizon** | **Yes — prime target** | one seq2seq/TFT replacing 7 models | consolidation + quantiles > 7 separate RFs |
| 5 — monthly climatology | seasonal-normal lookup | **No** | — | climatology is near-optimal; nothing to recur on |
| 6 — inference API design | serving contract | N/A (deployment impact) | — | heavier artifacts, GPU-optional, batch latency |
| 7 — building inference layer | serving code | N/A (deployment impact) | — | ONNX/TorchScript export, model size |
| 8 — uv tooling | packaging | N/A | — | add a `torch`/`neuralforecast` extra |

### Stage 0 — Ibadan origins · Stage 1 — Ghana/Accra replication *(same-time, single site)*
These stages predict **this hour's** irradiance from **this hour's** weather (a two-stage clear-sky → actual
decomposition). That is a **tabular regression**, not a sequence-forecast: there is no forecast gap and little
temporal structure to exploit beyond what the clear-sky index and calendar features already encode. RF is a
strong incumbent here, and the solar literature confirms RNNs typically only *tie* trees on point, short-range
tasks. **Verdict: low priority.** The one legitimate experiment is to give a windowed GRU the past 6–24 h of
actuals so it can learn short persistence/ramps the single-row RF cannot — useful mainly as the *first honest
RNN datapoint* that calibrates the rest, not as a product upgrade. Reuse the features already assembled in
`serving/features.py` (`geometry()`, `kindex()`); benchmark **GRU/LSTM (windowed)** in Darts `BlockRNNModel`.

### Stage 2 — pooled national + day-ahead v1
Two sub-problems. The **same-time pooled** model is Stage-0/1's story at national scale — the geo-aware RF is
the right tool (leave-one-city-out GHI 71.1 / 0.16 / R² 0.94), and the LSTM that "nearly matched" it (74.3 vs
75.6) was the single-timestep one, so that near-tie is not real evidence either way. The **day-ahead v1** cut
(lag-feature RF; DNI R² ≈ 0.43, GHI R² 0.77, skill +0.26 over persistence) is the first genuine
sequence-forecast in the project and the first place recurrence has a structural reason to help: a global RNN
trained across all 16 cities can share ramp/persistence dynamics. **Verdict: same-time no; day-ahead yes** —
but treat it as the on-ramp to Stage 3, where the NWP covariates make the case decisive.

### Stage 3 — DNI ceiling & the NWP breakthrough *(prime target)*
This is the strongest structural fit for an RNN, and also where the project's honesty must bite hardest.
Adding +24 h NWP forecast weather lifted pooled **day-ahead DNI R² 0.448 → 0.749** (RMSE 175.3 → 118.1, −33%
on the best-season slice; ≈ +9 % all-season), with GHI → R² 0.952 and DHI → 0.812. The RF consumes the NWP as
flat columns. A **sequence-to-sequence encoder–decoder** is a better structural match: the encoder reads the
recent-actuals window, and the **decoder is fed the hour-by-hour NWP forecast** across the 24 h horizon,
emitting the whole day at once — the setup day-ahead PV studies show beats single-shot regressors. **TFT**
goes further, natively separating static (city, latitude), known-future (NWP, geometry) and observed-past
(lags) inputs and emitting quantile bands.

**But:** Stage 3's central finding is that DNI's weakness is an **information ceiling** — swapping learners
(HGB, clear-sky-index RF, Erbs decomposition) moved DNI < 1 %. **No RNN recovers signal that is not in the
covariates**, and the solar literature is explicit that RNN gains are covariate-dependent. So expect a seq2seq
RNN to **tie-to-slightly-beat** the RF on point DNI, with the real payoff in (a) GHI/DHI where the ceiling is
higher, (b) the **latitude structure** (the dusty north, where NWP helps most, is where a model with more
capacity has the most headroom), and (c) **calibrated uncertainty**. **Benchmark:** seq2seq LSTM/GRU
(PyTorch Forecasting `RecurrentNetwork` / Darts `BlockRNNModel`), **TFT** (NeuralForecast / PyTorch
Forecasting), **DeepAR** (GluonTS / NeuralForecast), plus **N-HiTS or TiDE** as a cheap covariate-aware
control that guards against over-crediting recurrence.

### Stage 4 — weekly decay *(prime target — and the natural consolidation)*
The weekly study trains **7 separate direct per-lead RFs** (one per forecast distance) precisely to avoid
recursion's compounding error. A single **multi-horizon seq2seq or TFT emits all 7 leads at once**, which is
both cleaner and the architecture the weekly doc *itself* nominates: *"a Temporal Fusion Transformer is the
natural architecture… it natively separates static, known-future and observed-past inputs, emits all 7
horizons with calibrated quantile bands in one model."* As lead grows the marginal NWP value decays (DNI skill
+0.088 at day 1 → +0.024 at day 7) and **uncertainty grows** — exactly where DeepAR/TFT quantiles earn their
keep over point RFs. **Verdict: high value — but as the *operational product*, not as a diagnostic.** The
current 7-RF harness is the right *measurement* instrument (every arm attributable to inputs); the RNN is the
right *deliverable*. **Benchmark:** DeepAR and TFT (multi-horizon, probabilistic) as the leads; N-HiTS as the
low-cost long-horizon control; a GRU seq2seq to confirm recurrence adds anything over the MLP-family baselines.

### Stage 5 — monthly climatology *(no)*
Past ~2 weeks the deterministic weather signal is gone; the monthly forecaster is a **per-(city, month)
climatological normal** (a lookup), proven near-optimal (GHI nRMSE ~7 %, DNI ~21 %) with nothing cheap beating
it. There is no sequence to recur over — the residual is an **inter-annual anomaly** that needs an external
seasonal-forecast driver (ECMWF SEAS5), not an RNN over past irradiance. **Verdict: not applicable.** (If a
seasonal driver is ever added, that becomes a *tabular* regression on SEAS5 features, still not an RNN
problem.)

### Stages 6–8 — serving, inference layer, tooling *(deployment implications, not modelling)*
No modelling here, but adopting an RNN has real serving cost the design must price in: `.keras`/`.pt`
artifacts are larger than the RF pickles; inference wants batching and benefits from (optional) GPU; and the
`serving/` contract would need a model-type switch plus quantile fields in the response schema (which pairs
well with the already-planned `lag_fallback`/staleness honesty fields). Practically: export to
**ONNX/TorchScript** for a dependency-light server, and add a `torch`/`neuralforecast` optional extra to
`pyproject.toml` (Stage 8) rather than making it a core dep. The shared feature builder in
`serving/features.py` stays the single source of truth — the RNN's windowing wraps it, it does not replace it.

---

## Candidate RNN architectures to benchmark

| Architecture | One-liner | Fit for this project | Priority |
|---|---|---|---|
| **LSTM / GRU (windowed)** | Gated RNN over a past-hours window; GRU is the lighter 2-gate variant (often ties LSTM on hourly solar, trains faster) | The honest first real RNN test; baseline recurrence | **High** (as baseline) |
| **Seq2seq encoder–decoder** | Encoder compresses the past window; decoder emits the horizon, fed known-future NWP each step | **Best structural fit for day-ahead**; consumes NWP over 24 h, no recursion error | **High** |
| **TFT** (LSTM + attention) | Variable selection + multi-head attention + quantiles over static/known-future/past inputs | The project's own nominated operational architecture; interpretable; probabilistic | **High** |
| **DeepAR** | Autoregressive **probabilistic** RNN trained globally across series | Global 16-city × 3-component training + free P50–P90 intervals | **High** (for uncertainty) |
| **LSTNet** | CNN + GRU + recurrent-skip + AR branch; its original paper benchmarks on solar output | Explicit daily-period modelling; but older, weak known-future support | Low (legacy comparison) |
| **BiLSTM** | Forward+backward LSTM over the past window | Bidirectionality helps only the *past* encoding, doubles cost, no forecast edge | Skip |
| **N-HiTS / TiDE / NBEATSx** *(non-RNN controls)* | MLP-family, covariate-aware, cheap; often match RNNs at long horizons | Keeps the assessment honest — guards against over-investing in recurrence | **Include ≥1** |
| **PatchTST** *(non-RNN)* | Patching transformer, strong long-horizon | Essentially univariate; awkward with NWP covariates (the whole day-ahead point) | Skip for day-ahead |

## Libraries with ready implementations (benchmark, don't hand-roll)

Legend — **FC**: known-future covariates · **Global**: multi-series training · **Prob**: quantile/probabilistic · **MH**: direct multi-horizon.

| Library | Relevant models | FC | Global | Prob | MH | Notes |
|---|---|---|---|---|---|---|
| **NeuralForecast** (Nixtla) | `LSTM`, `GRU`, `RNN`, `DilatedRNN`, `DeepAR`, `TFT`, `NHITS`, `NBEATSx`, `TiDE`, `TSMixerx` | ✓ (`futr_exog_list`) | ✓ (default) | ✓ (`DistributionLoss`/`MQLoss`) | ✓ | Best all-rounder; `Auto*` HPO; sklearn-style API. **Primary stack.** |
| **PyTorch Forecasting** | `RecurrentNetwork` (LSTM/GRU), `DeepAR`, `TemporalFusionTransformer`, `NHiTS`, `TiDE` | ✓ (`time_varying_known_reals`) | ✓ (group ids) | ✓ (`QuantileLoss`) | ✓ | Cleanest known-future abstraction; TFT reference impl. |
| **Darts** | `RNNModel` (recursive, ≈DeepAR), `BlockRNNModel` (enc→FC decode), `TFTModel`, `NHiTSModel`, `TiDEModel` | ✓ (`future_covariates`) | ✓ | ✓ (`likelihood=`) | block/TFT direct | Most ergonomic; good for quick seq2seq baselines. |
| **GluonTS** (Amazon) | `DeepAREstimator`, `TemporalFusionTransformerEstimator`, `LSTNetEstimator` (legacy mx) | ✓ | ✓ | ✓ (native) | direct/recursive | Reference **DeepAR** + the only ready **LSTNet**. |
| **Keras / TensorFlow** | `LSTM`, `GRU`, `Bidirectional`, custom seq2seq | manual | manual | manual | manual | Max flexibility, most hand-rolling — already in repo as the `deep-learning` extra, but contradicts "benchmark not hand-roll." |

*Caveat to verify at build time: the FC column for the RNN-family/TFT/TiDE classes in NeuralForecast reflects
their documented `futr_exog_list`/`EXOGENOUS_FUTR` support; confirm the exact flag per model class in source
before relying on it.*

## What the solar-forecasting literature actually says (so we don't overclaim)

- **RNN vs trees, point/short-horizon hourly GHI:** a **small, dataset-dependent** edge at best — RNNs often
  *tie* well-tuned RF/XGBoost when the trees have good lag features (which ours do). **GRU ≈ LSTM**, GRU
  cheaper. *(Al-Ghamdi et al., Computation 13(3):72, 2025; Díaz-Bedoya et al., IET Smart Grid 2025;
  arXiv:2509.24059.)*
- **Where RNNs win — day-ahead multi-step with NWP:** seq2seq encoder–decoder + weather forecast on the
  decoder beats single-shot regressors. *(Computing 2024, "LSTM-ED for day-ahead solar PV"; Applied Energy
  2024, "LSTM + self-attention with weather forecast data".)* This is precisely the untested setup here.
- **Long horizon:** transformer/attention (incl. TFT) tends to lead, but results are **mixed on small data**
  — some benchmarks find simple MLPs beat transformers when data is limited. *(Alorf, IJER 2025, TFT for
  irradiance; arXiv:2512.23898 finds MLPs beating transformers.)* Our single-year (2025) NWP dataset is a
  small-data regime — a caution against assuming the fanciest model wins.
- **Probabilistic:** DeepAR/TFT are the reference for calibrated intervals that point trees can't produce
  natively. *(Salinas et al., DeepAR, Int. J. Forecasting 2020; Lim et al., TFT, 2021.)*

## Recommendation — a concrete benchmark shortlist

**Day-ahead (Stage 3), highest value:**
1. **Seq2seq LSTM/GRU enc–dec with future NWP on the decoder** — the honest first real RNN test → PyTorch
   Forecasting `RecurrentNetwork` or Darts `BlockRNNModel`.
2. **TFT** — the nominated operational architecture; native input taxonomy + quantiles → NeuralForecast `TFT`
   or PyTorch Forecasting `TemporalFusionTransformer`.
3. **DeepAR (global)** — probabilistic bands across 16 cities × 3 components in one model → GluonTS /
   NeuralForecast.
4. **N-HiTS or TiDE** — cheap covariate-aware **control** → NeuralForecast.

**Weekly (Stage 4):** **DeepAR** and **TFT** (multi-horizon + probabilistic, replacing the 7 separate RFs),
with **N-HiTS** as the long-horizon control and a **GRU seq2seq** to test whether recurrence beats the
MLP-family at this range.

**Minimize integration cost:** run the bulk in **NeuralForecast** (ships LSTM/GRU/DeepAR/TFT/NHITS/TiDE,
global training, future covariates, quantile losses, `Auto*` HPO); use **GluonTS** only for the DeepAR
reference and the optional legacy **LSTNet** comparison.

## Proposed protocol — reuse the existing harness, add RNN arms

Do **not** invent a new evaluation. Slot the RNNs in as additional **arms** beside the RF in the day-ahead and
weekly experiments so every difference stays attributable:

- **Same data/splits:** 2025 Open-Meteo, 16 cities; the **interleaved every-5th-day split** (Stage 4) and the
  `lag_only` / `lag_nwp` / `raw_nwp` / `smart` / `clim` arms; add `seq2seq`, `tft`, `deepar`, `nhits` arms.
- **Same features:** wrap the shared builder `serving/features.py` (`geometry()`, `kindex()`, lag/NWP columns)
  into a windowed tensor — do not re-engineer features, so train/serve parity (Stage 7) is preserved.
- **Same headline metric:** `skill_vs_lagonly = 1 − RMSE(model)/RMSE(lag_only)`, reported **per city** with
  the **latitude** breakdown (the north–south DNI structure is the project's signature result and the fairest
  test of added capacity). Add **quantile calibration** (PICP / pinball loss) for the probabilistic arms —
  that is the metric where RNNs are expected to clearly win.
- **Honest controls:** keep the N-HiTS/TiDE non-RNN arm in every run; if the RNNs only match it, the finding
  is "recurrence didn't pay," which is as valuable as a win and consistent with the information-ceiling thesis.

**Success criteria, stated up front:** an RNN "wins" if it either (a) beats the RF `lag_nwp` arm on point
skill by more than the ~1 % learner-swap noise Stage 3/4 already measured — most plausibly on GHI/DHI or in
the northern DNI band, not pooled DNI — or (b) delivers calibrated P50–P90 bands the RF cannot, which is the
Stage 5–6 roadmap gap. Anything less means the RF stays the deployable model and the ceiling stands.

> **Results are in (day-ahead + weekly)** — see
> [`2026-07-18-rnn-dayahead-benchmark-results.md`](2026-07-18-rnn-dayahead-benchmark-results.md).
> **Day-ahead:** the deep models (GRU/TFT/N-HiTS) beat the NWP-free RF floor but **none beats the deployed
> RF+NWP on GHI/DNI**; the non-recurrent N-HiTS is the strongest (recurrence didn't pay) and edges the RF on
> DHI; the real dividend is calibrated bands — criterion (b), not (a); the informational ceiling stands.
> **Weekly:** a custom gapped GRU (built because the leak-free per-lead NWP structure doesn't map onto
> standard libraries) **beats RF+NWP on all three components at every lead, widening with lead** — but the
> honest driver is its 7-day history window vs the RF's single lag, so the cheapest fix is **giving the RF
> more lags**. Net: a windowed model is worth adding for its inputs and its uncertainty, not for recurrence.

---

## Sources

**Foundational architectures** — LSTNet (Lai et al., SIGIR 2018, arXiv:1703.07015); DeepAR (Salinas et al.,
Int. J. Forecasting 36(3):1181–1191, 2020); TFT (Lim et al., Int. J. Forecasting 37(4):1748–1764, 2021,
arXiv:1912.09363); TiDE (Das et al., 2023, arXiv:2304.08424); N-BEATS (Oreshkin, 2019/2020); N-HiTS (Challu,
2023); PatchTST (Nie, 2023).

**Libraries** — NeuralForecast (github.com/Nixtla/neuralforecast); PyTorch Forecasting
(pytorch-forecasting.readthedocs.io); Darts (unit8co.github.io/darts); GluonTS (ts.gluon.ai, arXiv:1906.05264).

**Solar/PV evidence** — Al-Ghamdi et al., *Computation* 13(3):72 (2025); Díaz-Bedoya et al., *IET Smart Grid*
(2025); "Solar and Wind Power Forecasting: LSTM, Random Forest, XGBoost" (arXiv:2509.24059, 2025); "LSTM-ED
architectures for day-ahead solar PV," *Computing* (2024); "Improved multistep PV prediction: LSTM +
self-attention with weather forecast data," *Applied Energy* (2024); Alorf, "Solar Irradiance Forecasting
Using TFT," *Int. J. Energy Research* (2025); Dong et al., multi-step solar (Tokyo), 2024; "Efficient Deep
Learning for Short-Term Solar Irradiance" (arXiv:2512.23898, 2025); review, *PMC11268202* (2024).

**Repo evidence** — the single-timestep LSTM/CNN: `notebooks/ghana_pooled_pipeline.py` (`_build_deep`,
`_reshape`), `notebooks/Solar Radiation Prediction - Accra.ipynb`, `notebooks/Solar Radiation Prediction.ipynb`.
Horizon experiments are RF-only: `notebooks/nwp_ghana_experiment.py`, `nwp_ghana_weekly_experiment.py`,
`monthly_climatology_ceiling_experiment.py`. Shared feature builder: `serving/features.py`. Stage narrative:
[`history/`](../history/session.md).
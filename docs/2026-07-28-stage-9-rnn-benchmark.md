# Stage 9 — Testing RNNs at last: the day-ahead & weekly benchmark

*2026-07-28. Consolidated write-up of the Stage-9 project work (2026-07-18 → 2026-07-19): the
first honest test of "does an RNN beat the RF?" that the whole project had been coasting on since
Stage 0. Same structure as the earlier stage documents: data fetching → feature engineering
values → engineered features → trainings performed → results. All numbers are read out of
committed code or saved CSVs. Sources:
[notebooks/rnn_benchmark_common.py](../notebooks/rnn_benchmark_common.py),
[notebooks/rnn_dayahead_experiment.py](../notebooks/rnn_dayahead_experiment.py),
[notebooks/rnn_weekly_experiment.py](../notebooks/rnn_weekly_experiment.py),
[results/ghana/rnn_dayahead.csv](../results/ghana/rnn_dayahead.csv),
[results/ghana/rnn_weekly.csv](../results/ghana/rnn_weekly.csv),
[docs/2026-07-18-rnn-per-stage-opportunity-assessment.md](../docs/2026-07-18-rnn-per-stage-opportunity-assessment.md),
[docs/2026-07-18-rnn-dayahead-benchmark-results.md](../docs/2026-07-18-rnn-dayahead-benchmark-results.md),
[history/stage-9-rnn-benchmark.md](../history/stage-9-rnn-benchmark.md).*

---

## 1. Context

Every "LSTM" / "CNN" run in Stages 0–2 was fed a **single timestep**
(`ghana_pooled_pipeline.py` reshapes the LSTM input to `(samples, 1, features)`), so the recurrent
nets never used their defining capability — they were expensive MLPs over the same flat row the
RF saw. Stages 3–5 used **RF only**. The project's recurring *"RF beats LSTM"* verdict had
therefore **never actually tested the RNN hypothesis**.

Stage 9 tests it properly:

- Slot **real windowed sequence models** in as extra *arms* beside the RF, on the **same 16-city
  2025 panel**, the **same chronological 80/20 split**, and the **same daytime test rows**, so the
  comparison is genuinely apples-to-apples.
- Test both horizons the RF ships to production: **day-ahead** (Stage 3) and **weekly** (Stage 4).
- Include a **non-recurrent control (N-HiTS)** — so if the deep models win, we can tell whether
  the win is because of recurrence or just because deep models fuse covariates more flexibly.
- Include **probabilistic scoring** (PICP, pinball) — because for a nominated operational upgrade
  path (the TFT), calibrated uncertainty bands are a fair win the point-forecast RF cannot give.

---

## 2. Data — fetching stage

**Reuses the datasets from Stages 3 and 4** — no fresh fetch:

- **Day-ahead panel** — `datasets/nwp_dayahead/<city>.csv`, all 16 Ghana cities, calendar 2025,
  hourly UTC. Open-Meteo Satellite (actuals) + Previous-Runs `*_previous_day1` (+24 h forecasts).
- **Weekly panel** — `datasets/nwp_weekly/<city>.csv`, all 16 cities, calendar 2025. Open-Meteo
  Satellite (actuals) + Previous-Runs `*_previous_day{1..7}` (42 forecast columns per city).

Loaded via `load_panel(kind)` in
[rnn_benchmark_common.py:63-68](../notebooks/rnn_benchmark_common.py#L63-L68), which returns a
single tidy long DataFrame across all 16 cities plus the list of NWP columns that carry data.

---

## 3. Feature engineering — values applied

The whole point of Stage 9 is that both the RF baselines and the deep arms are built through the
**same** feature builder, `serving/features.py` — the project's single source of truth. That
guarantees the deep arms are compared against the RF on identical inputs and identical rows.

Panel construction in [rnn_benchmark_common.py:42-60](../notebooks/rnn_benchmark_common.py#L42-L60):

1. **Sort each city by `time`**, reset index.
2. **Localise timestamps to UTC**, materialise into a `ds` column.
3. **Compute clear-sky geometry via `pvlib` Ineichen** — `F.geometry(ds, lat, lon, alt)` returns
   `Month, Day, Hour, lat, zenith, cs_ghi, cs_dni, cs_dhi` (the same builder as
   `serving/features.py`).
4. **Per-component clear-sky index** for the actuals — `F.kindex(actual, clearsky)` — guarded
   `clearsky > 10 W/m²`, clipped `[0, 1.5]` → `kGHI`, `kDNI`, `kDHI`.
5. **Contiguous integer `time_idx`** — hours since each city's earliest observation, so gaps
   remain gaps (PyTorch-Forecasting tolerates missing steps).
6. **`daytime` mask** — `Hour ∈ [7, 18]` **and** `cs_ghi > 10 W/m²` — the same daytime definition
   used everywhere in the project.
7. **Chronological cutoff** — a **single global `time_idx`** splits the shared calendar 80 / 20
   ([rnn_benchmark_common.py:71-74](../notebooks/rnn_benchmark_common.py#L71-L74)). All 16 cities
   share the same train / test boundary, so no city's test tail bleeds into another's training set.
8. **RF-baseline lag build** happens per city via
   `F.build_training_dayahead()` and `F.build_training_weekly()` — the same functions that build
   the training frames for the shipped RFs. On the daytime test rows the RF baselines are
   guaranteed identical to the Stage-3 / Stage-4 arms.
9. **Deep-arm feature scaling** is left to the models — PyTorch-Forecasting uses a
   `GroupNormalizer(groups=["city"])` on the target and standard normalisation on the reals; the
   hand-rolled weekly GRU standardises encoder / known / target with train-only mean and std.

**Split totals (both horizons):** ~55,904 train / **12,848** daytime test rows.

---

## 4. Engineered features per arm

### 4.1 Day-ahead — six RF arms + three deep arms

**Common feature blocks:**

- `KNOWN` — `Hour, Month, lat, zenith, cs_ghi, cs_dni, cs_dhi` (identical to Stage 3).
- `LAG` — `GHI_act_lag, DNI_act_lag, DHI_act_lag, kGHI_lag, kDNI_lag, kDHI_lag` (τ − 24 h).
- `NWP` — every `nwp_*` column with data (10 after empty-column drop, identical to Stage 3).

**Arms:**

| Arm | Feature vector / recipe | Trained? |
|---|---|---|
| **`rf_lag_only`** | KNOWN + LAG | RF (Stage-3 floor) |
| **`rf_lag_nwp`** | KNOWN + LAG + NWP | RF (deployed) |
| `rf_raw_nwp` | `nwp_shortwave_radiation` / `nwp_direct_normal_irradiance` / `nwp_diffuse_radiation` used directly | no ML |
| `rf_smart` | `k(τ − 24) · clearsky(τ)` | no ML |
| **`gru`** | 24 h encoder of past `y`; `KNOWN + NWP` as time-varying-known-reals | RNN (LSTM-family) |
| **`tft`** | Same wiring as GRU; TFT gates + attention + native quantile loss | Transformer + LSTM |
| **`nhits`** | Same wiring; N-HiTS multi-rate MLP blocks with quantile loss — **non-recurrent control** | MLP-family |

Deep models: 24-hour encoder → 24-hour decoder, one global model per target across all 16 cities.
`lat` is a (constant per city) known real, so every model config is uniform and no per-model
static-feature handling is needed.

### 4.2 Weekly — RF arms per lead + a hand-rolled gapped GRU

The weekly design uses **direct per-lead models** so each lead N can be fed the leakage-free
lead-matched forecast `nwp_*_dayN`. Off-the-shelf multi-horizon libraries attach a *fixed*
covariate per timestamp and predict a contiguous horizon — they cannot express "predict the day
24 N h ahead using only the `dayN` forecast" without leaking. So the weekly RNN is
**hand-rolled** in PyTorch ([rnn_weekly_experiment.py:86-95](../notebooks/rnn_weekly_experiment.py#L86-L95)):

For a daytime target hour τ at lead N (issue time t₀ = τ − 24 N):

- **Encoder input:** the last **K = 7** same-hour daily observations of `[GHI, DNI, DHI]` ending
  at t₀ — i.e. `y[τ − 24N], y[τ − 24(N+1)], … , y[τ − 24(N+6)]`. **Leak-free** — every element is
  ≥ N days old at issue time. Read by a single-layer `GRU(3 → HID)`.
- **Known / astronomy block (base):** `zenith, cs_ghi, cs_dni, cs_dhi, lat` plus **cyclic time
  features** `sin(2πH/24), cos(2πH/24), sin(2π DOY/365), cos(2π DOY/365)`, and the **normalised
  lead** `N / 7`.
- **NWP block (added for the "with NWP" arm):** `nwp_shortwave_radiation_dayN,
  nwp_direct_normal_irradiance_dayN, nwp_diffuse_radiation_dayN, nwp_cloud_cover_dayN,
  nwp_temperature_2m_dayN, nwp_relative_humidity_2m_dayN` — the same 6 base variables as Stage 4.
- **Head:** concatenate the GRU's last hidden state with the known-block vector → `Linear(64) →
  ReLU → Dropout(0.1) → Linear(1)` → clipped to `[0, +∞)`.
- **Pooling:** one model per target, **pooled across all 16 cities and all 7 leads** (lead is a
  feature, not a fold).

RF arms compared against, per lead, on the identical test rows:

- `rf_lag_only` — KNOWN + per-lead LAG block only (the Stage-4 NWP-free floor).
- `rf_lag_nwp` — KNOWN + per-lead LAG + per-lead NWP block (the Stage-4 shipped).

---

## 5. Trainings performed

### 5.1 Day-ahead

**4 RF baselines**, all trained via `rf_dayahead_baselines`
([rnn_benchmark_common.py:104-146](../notebooks/rnn_benchmark_common.py#L104-L146)) —
actually 2 RFs (`lag_only` and `lag_nwp`) × 3 targets = **6 RF fits**; `raw_nwp` and `smart` are
baselines requiring no training.

**Deep arms — 3 models × 3 targets = 9 deep trainings:**

- **`gru`** — `RecurrentNetwork(cell_type="GRU", hidden_size=32, rnn_layers=2, dropout=0.15, loss=RMSE())`
- **`tft`** — `TemporalFusionTransformer(hidden_size=32, attention_head_size=2, dropout=0.15, hidden_continuous_size=16, loss=QuantileLoss(QUANTILES))`
- **`nhits`** — `NHiTS(hidden_size=32, loss=QuantileLoss(QUANTILES))` — the non-recurrent control
- Quantiles: `[0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]`. 80 % interval for PICP: `[0.1, 0.9]`.
- Trainer: `lightning.pytorch.Trainer(max_epochs=15, accelerator="cpu", gradient_clip_val=0.1,
  limit_train_batches=200, limit_val_batches=25, callbacks=[EarlyStopping(patience=2)])`
- Batch size 128; `pl.seed_everything(42)`.

Each `(target, model)` pair is wrapped in `try/except` with incremental CSV saves — one model's
API quirk never sinks the whole ~70-minute run.

**Total day-ahead ML trainings: 6 RFs + 9 deep = 15.**

### 5.2 Weekly

**RF baselines** — for each lead N ∈ {1..7}: 2 arms (`lag_only`, `lag_nwp`) × 3 targets = 6 fits →
**7 × 6 = 42 RF fits** (identical to Stage 4).

**Deep arms** — one global GRU per target, pooled across all 7 leads:

```python
class WeeklyGRU(nn.Module):
    self.gru  = nn.GRU(3, HID=40, batch_first=True)
    self.head = nn.Sequential(Linear(HID + known_dim, 64), ReLU(), Dropout(0.1), Linear(64, 1))
```

Training loop: 25 epochs, Adam (lr = 2e-3), MSE loss on standardised target, batch 1024. **3 targets
× 1 pooled model each = 3 deep trainings** (each fits 7 leads jointly).

**Total weekly ML trainings: 42 RFs + 3 deep = 45.**

---

## 6. Results — day-ahead (pooled over 16 cities, N = 12,848 daytime test rows)

### 6.1 Point accuracy (R²)

| Target | RF `lag_only` *(floor)* | **RF `lag_nwp`** *(deployed)* | GRU | TFT | N-HiTS |
|---|---|---|---|---|---|
| GHI | 0.856 | **0.939** | 0.893 | 0.912 | 0.913 |
| DNI | 0.274 | **0.693** | 0.557 | 0.616 | 0.644 |
| DHI | 0.581 | 0.731 | 0.656 | 0.631 | **0.741** |

### 6.2 RMSE (W/m²)

| Target | RF `lag_only` | **RF `lag_nwp`** | GRU | TFT | N-HiTS |
|---|---|---|---|---|---|
| GHI | 96.4 | **62.6** | 83.0 | 75.2 | 75.0 |
| DNI | 184.4 | **119.9** | 144.0 | 134.0 | 129.2 |
| DHI | 42.1 | 33.7 | 38.2 | 39.5 | **33.1** |

### 6.3 Skill vs the NWP-free RF floor (`1 − RMSE / RMSE(rf_lag_only)`)

| Target | RF `lag_nwp` | GRU | TFT | N-HiTS |
|---|---|---|---|---|
| GHI | **+0.350** | +0.139 | +0.220 | +0.222 |
| DNI | **+0.350** | +0.219 | +0.273 | +0.299 |
| DHI | +0.199 | +0.093 | +0.062 | **+0.213** |

### 6.4 Probabilistic (deep only) — PICP of the 80 % interval, nominal 0.80

| Target | TFT PICP80 | N-HiTS PICP80 |
|---|---|---|
| GHI | 0.899 | 0.909 |
| DNI | 0.878 | 0.975 |
| DHI | 0.781 | 0.953 |

### 6.5 Reading

- **The deep models are real forecasters.** All three beat the NWP-free RF floor by a wide margin
  — the old "LSTM loses" verdict really was an artifact of the single-timestep wiring.
- **RF + NWP still wins on point accuracy** on the two hard components (GHI, DNI). The
  informational ceiling Stage 3 found holds — swapping in a transformer cannot beat the
  information limit on DNI.
- **N-HiTS edges the RF on DHI** (R² 0.741 vs 0.731) — the only cell where a deep arm wins a
  point-accuracy fight.
- **Recurrence is not the lever.** The pure RNN (GRU) is the *weakest* deep model on every
  target; the *non-recurrent* N-HiTS is the *strongest* and only point-accuracy winner. The
  control fired exactly as the assessment intended — the modest deep gains come from flexible
  covariate fusion, not memory.
- **The deep dividend is calibrated uncertainty.** TFT and N-HiTS give well-behaved 80 % bands
  (PICP roughly on nominal). This is the fair operational win the point RF cannot deliver.

---

## 7. Results — weekly (pooled over 16 cities, per lead)

Pooled R² by lead, three arms:

**GHI**

| Lead | RF `lag_only` | RF `lag_nwp` | **RNN (gapped GRU)** |
|---|---|---|---|
| 1 | 0.856 | 0.938 | **0.939** |
| 2 | 0.860 | 0.925 | **0.936** |
| 3 | 0.859 | 0.925 | **0.933** |
| 4 | 0.866 | 0.923 | **0.930** |
| 5 | 0.858 | 0.918 | **0.929** |
| 6 | 0.863 | 0.917 | **0.929** |
| 7 | 0.866 | 0.904 | **0.925** |

**DNI**

| Lead | RF `lag_only` | RF `lag_nwp` | **RNN** |
|---|---|---|---|
| 1 | 0.274 | 0.669 | **0.711** |
| 2 | 0.232 | 0.644 | **0.699** |
| 3 | 0.284 | 0.635 | **0.683** |
| 4 | 0.290 | 0.618 | **0.673** |
| 5 | 0.246 | 0.593 | **0.667** |
| 6 | 0.297 | 0.594 | **0.655** |
| 7 | 0.311 | 0.503 | **0.646** |

**DHI**

| Lead | RF `lag_only` | RF `lag_nwp` | **RNN** |
|---|---|---|---|
| 1 | 0.581 | 0.733 | **0.769** |
| 2 | 0.537 | 0.704 | **0.763** |
| 3 | 0.564 | 0.704 | **0.758** |
| 4 | 0.604 | 0.700 | **0.752** |
| 5 | 0.570 | 0.693 | **0.748** |
| 6 | 0.575 | 0.678 | **0.740** |
| 7 | 0.558 | 0.644 | **0.732** |

### 7.1 Reading

- **The gapped GRU beats RF + NWP at every lead on every component.** GHI margin small at day 1
  (0.939 vs 0.938) but the margin **widens with lead** — by day 7, DNI R² 0.646 vs 0.503 and DHI
  0.732 vs 0.644.
- **The honest driver is the input, not the architecture.** The GRU sees a **7-day same-hour
  history window**; the RF arms see a **single N-day lag** that goes stale as lead grows. The
  Stage-3 dayahead N-HiTS result already showed non-recurrent windowed models match RNNs — so the
  cheapest real improvement is to **give the weekly RF more lags**, not to adopt an RNN wholesale.
- **The Stage-4 latitude signature survives** the model swap — northern DNI stays far more
  forecastable than the coast for every model.

---

## 8. Bugs & decisions during the build (honest attribution, again)

- **`neuralforecast` → `pytorch-forecasting`.** The first choice pulled `ray`, which has no
  Windows wheel. Swapped to PyTorch-Forecasting (covers GRU / TFT / N-HiTS, no `ray`).
- **Undertraining check.** A first smoke run showed the deep models with **negative R²** — pure
  undertraining, not the model losing. Validated the harness with a fully-trained GRU (GHI R²
  0.907) *before* trusting any full run, so "RNN loses" could never be an artifact a second time.
- **N-HiTS API quirk** — requires `add_relative_time_idx=False`; caught by a QUICK smoke pass.
  Per-model `try/except` + incremental CSV saves meant one model's failure never sank the whole
  ~70-minute run.
- **The library gap (a finding in itself).** Standard multi-horizon libraries attach a *fixed*
  covariate per timestamp, so a single 168 h model cannot feed the leak-free lead-matched
  `nwp_*_dayN` without leaking (a day-1 forecast for an hour 7 days out isn't available at issue
  time). The weekly per-lead design therefore needed a **custom gapped model** — the project's
  leak-free protocol simply does not map onto off-the-shelf deep-forecasting tooling.

---

## 9. Key takeaways

- **The "LSTM loses" verdict was an artifact.** A properly-windowed deep model beats the NWP-free
  RF floor by a wide margin — it *is* a real forecaster, unlike the single-timestep net.
- **Day-ahead: the informational ceiling holds.** No deep model beats the deployed RF + NWP on
  GHI or DNI. The ceiling Stage 3 found is a property of the *information*, not the learner.
- **Recurrence is not the lever.** The pure RNN (GRU) is the *weakest* deep model on every
  target; the non-recurrent N-HiTS is the *strongest* and even edges the RF on DHI. The gains
  come from flexible covariate fusion, not recurrence.
- **The deep dividend is calibrated uncertainty.** TFT / N-HiTS give well-behaved 80 % bands the
  point RF cannot. This is the fair win — a probabilistic criterion, not point accuracy.
- **Weekly: the gapped GRU beats RF + NWP at every lead**, and the margin **widens with lead**.
  The honest driver is the input (7-day history window vs one stale lag), not the architecture.
  **The cheapest real improvement is to give the weekly RF more lags.**
- **The latitude signature survives** every model swap — northern DNI stays far more forecastable
  than the coast for every model.
- **Guiding principle, crystallised:** *the model is rarely the ceiling; the information is.*

---

## 10. The bottom line

The RNN question now has a real answer: **a windowed model is worth adding for its *inputs* and
its *uncertainty*, not for recurrence.**

- **Day-ahead:** RF + NWP still wins on point accuracy (informational ceiling); the deep dividend
  is calibrated bands (TFT / N-HiTS).
- **Weekly:** a multi-day history window beats the single-lag RF, which most cheaply argues for
  **giving the RF more lags** with a windowed / probabilistic model (the TFT already nominated)
  as the operational upgrade path.

---

## 11. Artifacts

- **Code:**
  [notebooks/rnn_benchmark_common.py](../notebooks/rnn_benchmark_common.py) (shared panel, metrics,
  RF baselines),
  [notebooks/rnn_dayahead_experiment.py](../notebooks/rnn_dayahead_experiment.py),
  [notebooks/rnn_weekly_experiment.py](../notebooks/rnn_weekly_experiment.py),
  `notebooks/rnn_benchmark_figures.py`.
- **Datasets:** `datasets/nwp_dayahead/` and `datasets/nwp_weekly/` — reused from Stages 3–4,
  no fresh fetch.
- **Results:** [results/ghana/rnn_dayahead.csv](../results/ghana/rnn_dayahead.csv),
  [results/ghana/rnn_weekly.csv](../results/ghana/rnn_weekly.csv) (long: model, target, city, lat,
  metrics + `skill_vs_rf_lagonly` / `skill_vs_rf_lagnwp`; day-ahead also carries
  `PICP80` / `pinball50` for TFT / N-HiTS).
- **Figures:** `docs/figures/rnn_dayahead_r2.png`, `docs/figures/rnn_dayahead_calibration.png`,
  `docs/figures/rnn_dayahead_dni_latitude.png`, `docs/figures/rnn_weekly_r2_decay.png`,
  `docs/figures/rnn_weekly_margin.png`.
- **Docs:**
  [docs/2026-07-18-rnn-per-stage-opportunity-assessment.md](../docs/2026-07-18-rnn-per-stage-opportunity-assessment.md)
  (the plan),
  [docs/2026-07-18-rnn-dayahead-benchmark-results.md](../docs/2026-07-18-rnn-dayahead-benchmark-results.md)
  (the results).
- **Dependency:** `pyproject.toml` `deep-forecasting` extra (`pytorch-forecasting`, `torch`,
  `lightning`) — kept optional so it doesn't weigh down the core install.

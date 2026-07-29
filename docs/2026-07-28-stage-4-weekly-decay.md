# Stage 4 — Weekly horizon: the skill-decay study

*2026-07-28. Consolidated write-up of the Stage-4 project work (dated 2026-07-16): extending the
Stage-3 +24 h fix to a full **1…7 day** ladder. Same structure as the earlier stage documents:
data fetching → feature engineering values → engineered features → trainings performed → results.
All numbers are read out of committed code or saved CSVs. Sources:
[notebooks/nwp_ghana_weekly_fetch.py](../notebooks/nwp_ghana_weekly_fetch.py),
[notebooks/nwp_ghana_weekly_experiment.py](../notebooks/nwp_ghana_weekly_experiment.py),
[results/ghana/nwp_weekly.csv](../results/ghana/nwp_weekly.csv),
[docs/2026-07-15-ghana-weekly-forecast.md](../docs/2026-07-15-ghana-weekly-forecast.md),
[history/stage-4-weekly-decay.md](../history/stage-4-weekly-decay.md).*

---

## 1. Context

Stage 3 established that day-1 DNI is fixed by giving the RF forecast weather. The follow-up
question: **how far into the future does forecast weather keep adding value?** This is a diagnostic
study of *forecast skill decay* — not a product. The answer decides how to treat the monthly
horizon in Stage 5 (weather problem → climate problem).

Two design choices matter:

- **Direct per-lead models, not recursion.** A recursive setup (predict day 1, feed it back for
  day 2, …) would compound error and, worse, has *no fresh weather* for days 2–7 — re-inflicting
  the day-ahead ceiling. Instead, train **7 separate RFs**, each fed the NWP forecast issued at its
  matching lead (`*_previous_dayN`).
- **Attribute the skill to information, not to the baseline.** The headline metric is
  `skill_vs_lagonly = 1 − RMSE(lag_nwp) / RMSE(lag_only)` — the marginal value of the forecast over
  the astronomy + history floor. This must decay as the forecast anomaly signal dies.

---

## 2. Data — fetching stage

### 2.1 Source & endpoints

Same Open-Meteo endpoints as Stage 3, but the forecast side is fetched at **all 7 leads**:

- **Actuals (targets):** Satellite Radiation API →
  `shortwave_radiation`, `direct_normal_irradiance`, `diffuse_radiation` →
  `GHI_act`, `DNI_act`, `DHI_act`.
- **NWP forecasts:** Previous Runs API, using `*_previous_dayN` for **N = 1…7** — the value
  forecast ~N days before each valid hour. Honest N-day-ahead lead, no leakage.

Six base variables per lead (a leaner block than Stage 3's ten, dropping the emptier fields):

```
shortwave_radiation, direct_normal_irradiance, diffuse_radiation,
cloud_cover, temperature_2m, relative_humidity_2m
```

**6 base variables × 7 leads = 42 forecast columns per city**, renamed `nwp_<var>_day<N>`.

### 2.2 Cities & period

- **Cities:** all 16 Ghana cities, coordinates + elevation read from
  `datasets/ghana_pooled/merged_data.csv` (no hardcoded dict). Same list as Stage 3.
- **Period:** `2025-01-01 → 2025-12-31`, hourly, UTC.

### 2.3 Fetch mechanics

- Quarterly chunking (same as Stage 3), up to **8 retries** with exponential back-off (`min(60,
  5 · 2ⁿ)` seconds; ~10 min total) — enough to survive a network drop mid-fetch. ~7 min/city.
- **Resume-safe:** existing per-city CSVs are skipped, so the run can be restarted without redoing
  finished cities ([nwp_ghana_weekly_fetch.py:101-103](../notebooks/nwp_ghana_weekly_fetch.py#L101-L103)).
- Optional `PR_MODEL` (e.g. `gfs_seamless`) if the default best-match blend leaves far leads
  empty — Stage 4 used the default.
- **Integrity read-out** printed per city per lead: non-null fraction of forecast DNI + its
  correlation with actual DNI — confirms all 7 leads populated and that the forecast weakens with
  lead (a real forecast, not a copy).
- **Output:** `datasets/nwp_weekly/<city>.csv`, actuals + all 42 `nwp_*_day{1..7}` columns.

---

## 3. Feature engineering — values applied

Everything in this section lives in `build_city()` and `interleaved_split()`
([nwp_ghana_weekly_experiment.py:56-82](../notebooks/nwp_ghana_weekly_experiment.py#L56-L82)).

1. **Sort each city by `time`**, reset index.
2. **Localise timestamps to UTC.**
3. **Compute clear-sky geometry from scratch via `pvlib`** (Open-Meteo does not ship these):
   `Location(lat, lon, "UTC", alt).get_clearsky(t, model="ineichen")` → `cs_ghi`, `cs_dni`,
   `cs_dhi`; `.get_solarposition(t)["zenith"]` → `zenith`.
4. **Calendar columns** `Month`, `Day`, `Hour` from the UTC timestamp.
5. **Per-component clear-sky index** `k = actual/clearsky`, guarded (`clearsky > 10 W/m²`), clipped
   to `[0, 1.5]` → `kGHI`, `kDNI`, `kDHI`.
6. **Per-lead lag block.** For each lead `N ∈ {1..7}`, shift each base column by `24·N` rows
   (`.shift(24*N)`), producing one `{base}_lag{N}` per base per lead. Base columns:

   ```
   GHI_act, DNI_act, DHI_act, kGHI, kDNI, kDHI
   ```

   → 6 bases × 7 leads = **42 lag columns per city**.
7. **Daytime filter:** `7 ≤ Hour ≤ 18`.
8. **Per lead**, keep only the `nwp_<var>_day{N}` columns with non-null data, drop rows missing any
   feature or target for that lead.
9. **Interleaved every-5th-day split** — **not** a chronological tail-split:

   ```
   test_mask = (day_of_year % 5 == 0)
   ```

   All 12 months appear in both train and test (~80 % train / ~20 % test). Whole days go to one
   side, so within-day hours never straddle the split; the only leakage is mild day-to-day
   adjacency at block edges (disclosed as a caveat). **Why this split matters:** a single-year
   chronological tail-split leaves Nov/Dec out of training, which starves the
   `(city, Month, Hour)` climatology baseline of most test months, producing a spurious flat decay
   curve — see §7.
10. **Feature scaling:** `StandardScaler` fit on the train split only, per lead.
11. **No target scaling.** Predictions clipped to `[0, +∞)`.

Per-lead split totals: **train ≈ 56,064 · test ≈ 14,016** daytime hours for leads 1–4; slightly
fewer for leads 5–7 (13,824) as more edge rows fall out of the shift window.

---

## 4. Engineered feature vectors per predictor

Six arms per lead. Only two are trained (RFs); the other four are baselines requiring no fit.

### 4.1 Known-in-advance / astronomy block (`KNOWN`)

```
Month, Day, Hour, lat, zenith, cs_ghi, cs_dni, cs_dhi
```

Same as Stage 3; fully determined by site + timestamp, honest to feed for any lead.

### 4.2 Per-lead lag block

For lead `N`:

```
GHI_act_lagN, DNI_act_lagN, DHI_act_lagN, kGHI_lagN, kDNI_lagN, kDHI_lagN
```

The same-hour-N-days-ago reference.

### 4.3 Per-lead NWP forecast block

For lead `N`, every `nwp_<var>_day{N}` column with data — 6 columns:

```
nwp_shortwave_radiation_dayN, nwp_direct_normal_irradiance_dayN,
nwp_diffuse_radiation_dayN,   nwp_cloud_cover_dayN,
nwp_temperature_2m_dayN,      nwp_relative_humidity_2m_dayN
```

### 4.4 The six arms (per lead, per target)

| Arm | Feature vector / recipe | Trained? |
|---|---|---|
| **`lag_nwp`** | KNOWN + lag block(N) + NWP block(N) | RF |
| **`lag_only`** | KNOWN + lag block(N) — the NWP-free floor | RF |
| `raw_nwp` | Open-Meteo's `nwp_<target>_day{N}` used directly | no ML |
| `smart` | Smart persistence `k(τ − 24N) · clearsky(τ)` — decays toward climatology with lead | no ML |
| `clim` | `k_clim(city, Month, Hour) · clearsky(τ)` — seasonal normal, lead-independent (fit on train only) | fit lookup |
| `clear` | `clearsky(τ)` — clear-sky reference, `k = 1` | no ML |

### 4.5 The climatology baseline (`clim`)

Groupby `(city, Month, Hour)` on the **train split only**:

```python
k_clim = train.groupby(["city","Month","Hour"])["k"+target].mean()
```

Look up on test rows; fill missing keys with the global training mean; multiply by
`clearsky(τ)` and clip to `[0, +∞)`.

**Why fit-on-train-only matters** — this is what the original chronological split broke: with
Nov/Dec absent from train, 83.6 % of test rows fell back to a single annual-mean scalar and
`clim` collapsed to a constant. The interleaved split fixes this.

---

## 5. Trainings performed

For each lead `N ∈ {1..7}`:

- **`lag_nwp`** RF × 3 targets = 3 fits
- **`lag_only`** RF × 3 targets = 3 fits
- **`clim`** groupby-mean × 3 targets (not a fit in the ML sense but state-fit-on-train)

**Total ML trainings: 7 leads × 2 arms × 3 targets = 42 Random Forests.**

Every RF is identical:

```python
RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                      random_state=42, n_jobs=-1)
```

with `StandardScaler` fit-on-train-only. Predictions clipped to `[0, +∞)`. `raw_nwp`, `smart`,
`clear` require no training.

**Leakage checks:** every NWP feature at lead N is a `*_previous_dayN` value issued ≥ N days
before τ; every lag at lead N is exactly τ − 24 N h; the interleaved split holds out whole days,
so within-day rows never straddle train/test.

---

## 6. Results

### 6.1 The headline: per-lead decay (pooled over 16 cities)

RMSE (W/m²) · nRMSE · R², with the marginal skill of NWP over `lag_only`:

**DNI** (mean actual ≈ 367 W/m²)

| Lead (days) | `lag_only` nRMSE / R² | `lag_nwp` nRMSE / R² | Skill vs `lag_only` |
|---|---|---|---|
| 1 | 0.438 / 0.522 | **0.400** / **0.602** | **+0.088** |
| 2 | 0.434 / 0.532 | 0.413 / 0.575 | +0.047 |
| 3 | 0.437 / 0.524 | 0.414 / 0.573 | +0.053 |
| 4 | 0.436 / 0.527 | 0.419 / 0.563 | +0.038 |
| 5 | 0.442 / 0.517 | 0.427 / 0.549 | +0.034 |
| 6 | 0.442 / 0.516 | 0.430 / 0.542 | +0.026 |
| 7 | 0.443 / 0.513 | 0.433 / 0.537 | +0.024 |

**GHI** (mean actual ≈ 432 W/m²)

| Lead | `lag_only` nRMSE / R² | `lag_nwp` nRMSE / R² | Skill vs `lag_only` |
|---|---|---|---|
| 1 | 0.236 / 0.855 | **0.215** / **0.880** | **+0.089** |
| 2 | 0.232 / 0.860 | 0.223 / 0.871 | +0.038 |
| 3 | 0.234 / 0.859 | 0.222 / 0.872 | +0.048 |
| 4 | 0.234 / 0.858 | 0.223 / 0.871 | +0.047 |
| 5 | 0.236 / 0.855 | 0.227 / 0.867 | +0.039 |
| 6 | 0.235 / 0.857 | 0.229 / 0.864 | +0.024 |
| 7 | 0.235 / 0.856 | 0.233 / 0.860 | +0.012 |

**DHI** (mean actual ≈ 170 W/m²)

| Lead | `lag_only` nRMSE / R² | `lag_nwp` nRMSE / R² | Skill vs `lag_only` |
|---|---|---|---|
| 1 | 0.248 / 0.791 | **0.236** / **0.810** | **+0.047** |
| 2 | 0.245 / 0.796 | 0.241 / 0.803 | +0.018 |
| 3 | 0.245 / 0.795 | 0.241 / 0.803 | +0.020 |
| 4 | 0.244 / 0.796 | 0.239 / 0.805 | +0.021 |
| 5 | 0.247 / 0.792 | 0.243 / 0.799 | +0.017 |
| 6 | 0.247 / 0.793 | 0.243 / 0.798 | +0.014 |
| 7 | 0.246 / 0.793 | 0.243 / 0.798 | +0.012 |

**Takeaway:** the marginal skill of forecast weather is largest on day 1 (~9 %), falls to ~2–5 %
by mid-week, and heads to 1–2 % by day 7 — the atmosphere's own predictability limit.

### 6.2 Forecast weakens with lead (correlation, not memory)

Forecast-vs-actual **DNI correlation** falls monotonically with lead across cities (day 1
~0.60–0.77 → day 7 ~0.25–0.52). That is the integrity check: it confirms the far-lead forecasts
are a genuinely weakening prediction, not a copy of yesterday. The **anomaly correlation** (with
the shared diurnal / seasonal cycle removed) falls from DNI 0.34 → 0.13 and GHI 0.33 → 0.12 across
day 1 → day 7 — the true decaying signal once the "clock" is factored out.

### 6.3 Latitude scaling — north holds forecast value longest

The Stage-3 north-heavy pattern extends across the week:

- Day-1 latitude–skill correlation ≈ **+0.30**.
- Day-7 latitude–skill correlation ≈ **+0.46**.

The gradient *strengthens* with lead — as skill falls everywhere, it holds out longest in the
north (where the Harmattan-dust signal drives DNI and forecast weather is proportionally more
valuable).

### 6.4 Reconciliation with the Stage-3 headline

Stage 3 reported a DNI RMSE cut of **−33 %** on day 1. Stage 4's all-season interleaved split with
the identical `raw_nwp` control shows that variable's **DNI R² falling 0.66 → 0.44** and the
marginal DNI benefit dropping to **≈ +9 %**. The −33 % was a *best-season slice* — the Stage-3
80/20 chronological tail landed on Oct 20 – Dec 31 (peak Harmattan, the most NWP-skilful window).
Direction, MOS gain, and latitude pattern all still hold; **the honest all-season day-1 DNI
benefit is ~+9 %**.

---

## 7. Bugs caught & pivots (why the interleaved split)

The first run showed a suspiciously flat decay curve — `skill_vs_clim` sitting at +0.31 out to
day 7. Two defects:

1. **Degenerate climatology baseline.** A single-year chronological tail-split left Nov/Dec out of
   training, so the `(city, Month, Hour)` key missed on **83.6 %** of test rows and `k_clim` fell
   back to one annual-mean scalar. Skill numbers *against* a constant baseline are meaningless.
2. **No attribution arm.** Without `lag_only`, there was no way to say whether the "skill" was
   coming from the forecast or from something the model already knew.

Fix — the current setup:

- **Interleaved every-5th-day split** so all 12 months appear in both splits and `clim` is fully
  populated.
- **Added the `lag_only` arm** and made `skill_vs_lagonly` the headline metric.
- Renamed figure labels: "Lag-only (no forecast)" → "Lag-only (astronomy + history)" — both arms
  *are* forecasts of the future; only `lag_nwp` is *given* a weather forecast as input.

These fixes are what make the −33 % → +9 % reconciliation in §6.4 legible.

---

## 8. Deployable weekly forecaster

The 7 per-lead `lag_nwp` RFs from this study are the ones later exported and served by the
inference API (Stage 7). Absolute accuracy per lead is real, modest, and decays across the week —
most on day 1, ~1–4 % by day 7, longest in the north.

---

## 9. Key takeaways

- **Forecast weather keeps adding value across the whole week, but decaying** — most on day 1
  (~+9 %), 2–5 % mid-week, 1–2 % by day 7.
- **Skill decays because the atmosphere is chaotic past ~10–14 days.** No amount of model
  cleverness fixes this — it is an information ceiling of a different kind (the *future*
  information isn't determined yet).
- **The north keeps forecast value longest.** Latitude–skill correlation rises with lead
  (+0.30 → +0.46).
- **The direct per-lead design is what makes the study honest.** Recursion has no fresh weather
  for days 2–7 and would just re-hit the day-ahead ceiling.
- **The interleaved split + `lag_only` attribution + `skill_vs_lagonly` metric are the project's
  honest-attribution defaults.** They are also what caught the Stage-3 season-inflation and
  produced the honest ~+9 % all-season day-1 DNI benefit.
- **Sets up Stage 5.** Skill hits essentially zero within ~2 weeks → a monthly forecast cannot
  rely on weather at all → treat it as a climate problem, not a weather problem.

---

## 10. Considered & deferred

- **Temporal Fusion Transformer** — right for a future operational weekly product (native
  quantiles, static / known-future / observed-past input separation, multi-city joint training),
  wrong for *this* diagnostic (informational ceiling, too few rows, would blur the attribution).
  The RNN benchmark in Stage 9 is where "was the RNN dismissal fair?" is tested head-on.

---

## 11. Artifacts

- **Code:** [nwp_ghana_weekly_fetch.py](../notebooks/nwp_ghana_weekly_fetch.py) (fetch),
  [nwp_ghana_weekly_experiment.py](../notebooks/nwp_ghana_weekly_experiment.py) (train + evaluate),
  `notebooks/weekly_nwp_perlead_decay_figures.py` (decay-curve figures).
- **Datasets:** `datasets/nwp_weekly/<city>.csv` (one per city, ~8760 hourly rows, 42 `nwp_*_day{1..7}`
  columns each).
- **Results:** [results/ghana/nwp_weekly.csv](../results/ghana/nwp_weekly.csv) — per lead × arm ×
  target × city (and pooled `ALL`), with `skill_vs_lagonly`, `skill_vs_clim`, `skill_vs_smart`.
- **Figures:** `docs/figures/weekly_nwp_*.png`.
- **Docs:** [docs/2026-07-15-ghana-weekly-forecast.md](../docs/2026-07-15-ghana-weekly-forecast.md).
- **What ships downstream:** the 7 per-lead `lag_nwp` RFs become `models/horizon/weekly/leadN/*` in
  the served API (Stage 7); the interleaved-split + `skill_vs_lagonly` conventions carry into every
  later horizon study.

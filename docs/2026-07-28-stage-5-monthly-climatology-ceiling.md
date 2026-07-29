# Stage 5 — Monthly horizon: the climatology ceiling

*2026-07-28. Consolidated write-up of the Stage-5 project work (dated 2026-07-16): the third and
final horizon in the day → week → month arc. Same structure as the earlier stage documents:
data fetching → feature engineering values → engineered features → trainings performed → results.
All numbers are read out of committed code or saved CSVs. Sources:
[notebooks/monthly_climatology_ceiling_experiment.py](../notebooks/monthly_climatology_ceiling_experiment.py),
[results/ghana/monthly_climatology.csv](../results/ghana/monthly_climatology.csv),
[docs/2026-07-16-ghana-monthly-forecast.md](../docs/2026-07-16-ghana-monthly-forecast.md),
[history/stage-5-monthly-climatology.md](../history/stage-5-monthly-climatology.md).*

---

## 1. Context

Stage 4 established that deterministic NWP skill decays to ~1–4 % by day 7 and heads to zero — the
atmosphere's own predictability limit. So a **monthly** forecast cannot be "the weekly model,
extended." At a 2–4 week lead there is no *tomorrow's clouds* signal to add. What remains
predictable is the **climate**, not the weather:

- the **seasonal cycle** — the sun's annual march + Ghana's wet/dry/Harmattan rhythm — large,
  smooth, and repeats every year;
- a small **inter-annual anomaly** (this January running a bit brighter or duller than a normal
  January), which only slow drivers (ENSO, sea-surface temperature, monsoon-onset timing) carry
  and which needs a genuine seasonal-forecast system.

**The question flips** from "how much does the forecast help?" (Stage 3–4) to *"how good is the
seasonal normal, and can anything cheap beat it?"* This is the setup Stage 5 measures.

---

## 2. Data — fetching stage

### 2.1 Source & why the switch back to NSRDB

- **Data:** the **Ghana pooled NSRDB dataset already produced in Stage 2**
  (`datasets/ghana_pooled/merged_data.csv`) — hourly, **2017–2019**, all 16 cities.
- **Why not 2025 Open-Meteo (Stages 3–4)?** It is a single year. LOYO (leave-one-year-out)
  validation needs at least two training years. NSRDB's three-year coverage is the right anchor
  for a monthly study.
- **No fetch step in Stage 5** — it reuses the pooled hourly file.

### 2.2 What each row of the source looks like

Standard NSRDB schema, same as Ibadan Stage 0:

```
Year, Month, Day, Hour, Minute,
Solar Zenith Angle, Surface Albedo, Precipitable Water,
Clearsky DHI, Clearsky DNI, Clearsky GHI,
Cloud Type, Dew Point, Relative Humidity, Pressure,
DHI, DNI, Fill Flag, GHI,
Temperature, Wind Direction, Wind Speed,
Latitude, Longitude, Elevation, City
```

### 2.3 City coverage

Cities with **≥ 2 years** can be held out under LOYO (14 of 16); Tamale and Nalerigu have only one
year, so they feed the seasonal-cycle figure but not the LOYO score. Total held-out (city, year,
month) points: **444.**

---

## 3. Feature engineering — values applied

Applied in `build_monthly()` and the LOYO loop
([monthly_climatology_ceiling_experiment.py:74-125](../notebooks/monthly_climatology_ceiling_experiment.py#L74-L125)).

1. **Daytime filter — clear-sky-based, not hour-based.** Keep rows with
   `Clearsky GHI > 10 W/m²` (same `CSK=10` threshold as the weekly experiment). This is
   subtly more general than `7 ≤ Hour ≤ 18` and correctly excludes the seasonally-varying
   twilight edges.
2. **Monthly aggregation.** Group by `(City, Year, Month)`, take the mean of `GHI`, `DNI`, `DHI`,
   `Clearsky GHI`, `Clearsky DNI`, `Clearsky DHI`, `Latitude`. Result: one row per city per year per
   month, ≤ 12 months per city-year — the **monthly-mean daytime irradiance** table.
3. **Build the anomaly reference.** `grand[t] = mean over ALL years` of the target per
   `(city, month)` — this is the anomaly baseline used for the anomaly-correlation metric (not the
   deployable forecast).
4. **Pooled-month fallback** for absent `(city, month)` keys: `pooled_month[t] = mean per Month
   over all cities/years` — used only when a city's LOYO training set misses a specific month
   entirely.
5. **LOYO fold construction.** For each city with ≥ 2 years, for each held-out year, `train =
   sub[year != ty]`; per target, compute `clim = train.groupby("Month").mean()` — the deployable
   forecaster is *fit inside each fold*.

**No scaling, no train/test split beyond LOYO, no lags, no NWP.** This stage's whole point is that
none of that machinery helps at monthly range.

---

## 4. The four benchmarks (no ML)

Scored at every held-out `(city, year, month)` point:

| Model | Formula | What it tests |
|---|---|---|
| **`climatology`** | mean of `(city, month)` over the *other* years (fallback: `pooled_month[t]`) | The deployable forecaster — the seasonal normal. |
| **`year_persistence`** | value at same `(city, month)` one calendar year earlier | Does inter-annual carry work? |
| **`prevmonth_persistence`** | value at `(city, month−1)` (or `(prev year, Dec)` if `month == 1`) | Does last month carry forward? |
| **`clearsky`** | monthly-mean `Clearsky <target>` (astronomy only, no atmosphere) | The pure-geometry ceiling — the gap to actuals *is* the atmosphere's monthly footprint. |

Metrics computed per target per model per scope: **RMSE, MAE, nRMSE, R²**, plus
`anomaly_corr = corr(pred − grand, actual − grand)`, plus
`skill_vs_clim = 1 − RMSE / RMSE(climatology)`.

**Reading key** (from the script's own read-out at
[monthly_climatology_ceiling_experiment.py:162-164](../notebooks/monthly_climatology_ceiling_experiment.py#L162-L164)):
`climatology R²` = seasonal-cycle share of monthly variance (high → the sun dominates);
persistence `skill/clim ≤ 0` and `anom_corr ~ 0` → climatology is near-optimal and the residual
inter-annual anomaly is not capturable from cheap predictors.

---

## 5. Trainings performed

**Zero ML trainings.** The deployable "model" is a per-`(city, month)` mean — a **lookup table** —
recomputed inside every LOYO fold. Training an RF would just re-derive that mean; the study is
designed to establish that nothing cheap beats it, so adding a learner would add complexity
without adding accuracy.

**How many climatologies fit?** Inside the LOYO loop, one `train.groupby("Month").mean()` per
`(city, held-out year, target)`:

- 14 cities × up to 3 held-out years × 3 targets ≈ 116 lookup-table refits (one per fold-target).

These are re-derivations of a mean, not learned models.

---

## 6. Results

Pooled leave-one-year-out over cities with ≥ 2 years, **N = 444** held-out city-month points.
Mean actual monthly irradiance: **GHI ≈ 449, DNI ≈ 296, DHI ≈ 235 W/m²**.

### 6.1 Headline table

| Component | Model | RMSE (W/m²) | nRMSE | R² | skill vs `climatology` | anomaly corr |
|---|---|---|---|---|---|---|
| **GHI** | **`climatology`** | **33.3** | **0.074** | **0.714** | — | −0.95 (see note) |
| | `year_persistence` | 32.6 | 0.074 | 0.718 | +0.02 | −0.31 |
| | `prevmonth_persistence` | 44.3 | 0.099 | 0.489 | −0.33 | +0.12 |
| | `clearsky` | 136.7 | 0.305 | −3.81 | −3.10 | −0.01 |
| **DNI** | **`climatology`** | **60.5** | **0.206** | **0.482** | — | −0.95 (see note) |
| | `year_persistence` | 58.3 | 0.202 | 0.536 | +0.04 | −0.39 |
| | `prevmonth_persistence` | 81.9 | 0.283 | −0.02 | −0.35 | +0.03 |
| | `clearsky` | 260.4 | 0.887 | −8.59 | −3.30 | +0.15 |
| **DHI** | **`climatology`** | **27.5** | **0.117** | **0.221** | — | −0.95 (see note) |
| | `year_persistence` | 28.4 | 0.122 | 0.214 | −0.03 | −0.47 |
| | `prevmonth_persistence` | 34.6 | 0.147 | −0.22 | −0.26 | +0.09 |
| | `clearsky` | 58.4 | 0.248 | −2.51 | −1.12 | +0.49 |

### 6.2 The three things this table says

1. **The seasonal cycle carries the forecast.** Predicting the monthly normal gives **GHI nRMSE
   ~7 %** (R² 0.71), **DNI nRMSE ~21 %** (R² 0.48), **DHI nRMSE ~12 %**. For a lead of weeks that
   is a genuinely good, deployable forecast — with **no weather model at all.** The R² values are
   the *seasonal-cycle share* of monthly variance: the sun explains most of GHI, about half of
   DNI, and less of DHI (diffuse is flatter month-to-month, less variance to explain).

2. **Clear-sky is a ceiling, not a forecast.** Assuming clear skies overshoots massively (DNI
   nRMSE 0.89, R² −8.6). The gap between clear-sky and the actuals is exactly the atmosphere's
   monthly footprint — biggest on DNI, echoing the beam-vs-cloud story from the shorter horizons.

3. **Nothing cheap beats climatology.**
   - `year_persistence` "ties" it (+0.02 GHI, +0.04 DNI) — but that is inside the noise of a
     three-year sample and it is a coin-flip, not signal: on **DHI it *loses*** (−0.03), and its
     anomaly correlation is **negative** (~−0.3 to −0.4). Last year's above/below-normal does not
     predict this year's.
   - `prevmonth_persistence` is firmly worse (skill −0.26 to −0.35): adjacent months differ by
     design under a strong seasonal cycle, so carrying last month forward fights the very signal
     that makes monthly forecasting work.
   - `clearsky` is worse by orders of magnitude on the atmosphere-sensitive components.

### 6.3 The residual — what climatology *cannot* explain

The 1 − R² share of monthly variance not explained by the seasonal cycle:

| Component | Seasonal-cycle share (climatology R²) | Residual inter-annual share |
|---|---|---|
| GHI | 0.71 | ~29 % |
| DNI | 0.48 | ~52 % |
| DHI | 0.22 | ~78 % (small variance to begin with) |

For GHI, ~30 % of monthly variance is a genuine inter-annual anomaly the seasonal normal cannot
capture. For DNI, ~50 %. Beating climatology means forecasting *that* anomaly — a
seasonal-forecasting problem (see §9), not a persistence trick.

---

## 7. Two honesty notes

- **The −0.95 climatology anomaly correlation is a small-sample artifact.** With only 2 training
  years per fold, the leave-one-out mean is *mechanically* anti-correlated with the held-out year
  — pure arithmetic, not a finding. The ceiling claim rests on the absolute-accuracy and
  `skill_vs_clim` columns, which are robust; the anomaly-corr column is reported for
  transparency, not headlined.
- **The Harmattan reconciliation** (a first-principles moment tying Stage 3 and Stage 5 together):
  at **day-ahead** DNI was *hardest* in the north because Harmattan **dust** makes the beam erratic
  day-to-day. Yet at **monthly-mean** scale DNI is *highest* in the dry season — the same Harmattan
  months. No contradiction: **dust's damage lives in day-to-day variability, which averages out
  over a month; on the monthly mean, dry clear skies beat wet cloudy ones.** A first figure draft
  wrongly annotated a "Harmattan dip" on the monthly seasonal cycle and was corrected.

---

## 8. Answering "was a monthly model trained?"

**No.** The deployable monthly forecaster is a per-`(city, month)` climatological normal — a
lookup table — that is exactly what gets exported to `models/horizon/monthly/climatology.csv` and
served by the Stage-7 inference API. Training an RF here would just re-derive that average, and
Stage 5's whole point is that nothing cheap beats it.

---

## 9. Forward path — how you would try to beat the ceiling

The residual inter-annual anomaly is small but not zero, and the only honest way to chase it is a
genuine **seasonal-forecast system**:

- **ECMWF SEAS5** (ensemble seasonal forecast, monthly resolution to 7 months, 51 members,
  includes solar radiation) is the natural candidate — the monthly analog of the NWP previous-runs
  used for day/week. The experiment writes itself: aggregate SEAS5 to monthly means and test, per
  lead-month (1/2/3), whether it beats climatology — a monthly skill-vs-lead curve.
- **Blocker is validation data, not the idea.** Open-Meteo's Seasonal API exposes SEAS5 *going
  forward* but keeps no usable multi-year archive of past seasonal runs. A proper test needs the
  **Copernicus CDS SEAS5 hindcast (1981–2016)** — a separate data pipeline and account. West-African
  seasonal solar skill is known to be modest; the honest expectation is a *few* percentage points
  over climatology at 1-month lead, fading fast beyond it.
- **Translate to the decision.** For planning, restate the climatology forecast as a **monthly
  energy yield with a P50–P90 range** (the inter-annual spread already sits in these figures) —
  more useful to an operator than nRMSE.

Until that hindcast is in hand, the recommendation is unambiguous: **publish the climatological
normal (per city, per month), with its inter-annual spread as the uncertainty band.**

---

## 10. Key takeaways

- **Monthly is a climate problem, not a weather problem.** NWP anomaly skill dies by day ~10–14;
  monthly leads sit past that.
- **Climatology is near-optimal at monthly range** — GHI forecastable to ~7 %, DNI ~21 %, DHI
  ~12 % — with no ML model at all.
- **Nothing cheap beats it.** Year-persistence ties within 3-year noise (and loses on DHI); last
  month is firmly worse; clear-sky overshoots massively. Skill vs climatology is ≤ 0 for every
  cheap alternative on at least one component.
- **The 1 − R² residual (~29 % GHI, ~52 % DNI) is genuine inter-annual anomaly.** It requires a
  real seasonal-forecast system (SEAS5) to touch — a well-defined next step, deferred.
- **No ML training required.** The deployable "model" is a per-`(city, month)` lookup, which is
  exactly what Stage 7 exports and serves.
- **The Harmattan reconciliation** — dust hurts DNI day-to-day but the *monthly mean* is dry-season
  high — is a nice first-principles bridge from Stage 3's day-ahead finding to Stage 5's monthly
  finding.

---

## 11. Honest caveats

- **Three (unevenly covered) years.** LOYO on 2017–2019 gives at most two training years per fold,
  so *anomaly* statistics are weak.
- **Single source (NSRDB).** Satellite-derived, one product, no independent pyranometer ground
  truth — treat absolute values as indicative.
- **No seasonal-forecast arm.** SEAS5 was scoped and deferred (§9).
- **Monthly *mean*, not extremes.** This scores the typical month; tails (a freak-cloudy dry
  month) matter for planning and are not characterised here.

---

## 12. Artifacts

- **Code:** [notebooks/monthly_climatology_ceiling_experiment.py](../notebooks/monthly_climatology_ceiling_experiment.py)
  (LOYO benchmarks), `notebooks/monthly_climatology_ceiling_figures.py` (figures).
- **Input dataset:** `datasets/ghana_pooled/merged_data.csv` (reused from Stage 2 — no fresh
  fetch).
- **Results:** [results/ghana/monthly_climatology.csv](../results/ghana/monthly_climatology.csv) —
  pooled and per-city, all four benchmarks, all three targets, with `skill_vs_clim` and
  `anomaly_corr`.
- **Figures:** `docs/figures/monthly_seasonal_cycle.png`, `docs/figures/monthly_forecast_skill.png`.
- **Docs:** [docs/2026-07-16-ghana-monthly-forecast.md](../docs/2026-07-16-ghana-monthly-forecast.md).
- **What ships downstream:** `results/ghana/monthly_climatology.csv` is the direct source for the
  exported `models/horizon/monthly/climatology.csv` served by Stage 7's `/v1/forecast/monthly`
  endpoint. The `kclim.csv` hourly-shape lookup used by the energy endpoint is derived alongside.

# Monthly solar forecasting for Ghana — the climatology regime and its predictability ceiling

*2026-07-16. Third and final horizon in the series
[day-ahead (24 h)](2026-07-14-ghana-nwp-dayahead-full.md) → [weekly (168 h)](2026-07-15-ghana-weekly-forecast.md)
→ **monthly**. Where the first two asked "how much does forecast weather help?", this one asks the opposite:
"once forecast weather is useless, what is left — and how good is it?"*

## Why monthly is a different problem

The weekly study settled the key fact: the marginal skill of the NWP forecast over the astronomy-plus-history
floor **decays to ~1–4 % by day 7 and is heading to zero**. That is not a quirk of our model — it is the
predictability limit of the atmosphere. Deterministic weather forecasts lose essentially all anomaly skill
past ~10–14 days; a specific cloud on a specific afternoon three weeks out is unknowable.

So a **monthly** forecast cannot be "the weekly model, extended." At a 2–4 week lead there is no *tomorrow's
clouds* signal to add. What remains predictable is not the weather but the **climate**:

- the **seasonal cycle** — the sun's annual march plus Ghana's wet/dry rhythm — which is large, smooth and
  repeats every year, and
- a small **inter-annual anomaly** (this January running a bit brighter or duller than a normal January),
  which only slow drivers — ENSO, sea-surface temperature, monsoon-onset timing — carry, and which needs a
  genuine *seasonal-forecast system* to capture.

This build measures that split honestly: how much of monthly-mean irradiance is the predictable seasonal
cycle, and whether anything cheap beats simply forecasting the seasonal normal.

## Setup

- **Data:** Ghana NSRDB hourly, **2017–2019**, all 16 cities (`datasets/ghana_pooled/merged_data.csv`).
  (The 2025 satellite set behind the day-ahead/weekly builds is a single year and cannot support a
  leave-one-year-out test, so the multi-year NSRDB is the right anchor here.)
- **Target:** **monthly-mean daytime irradiance** (GHI/DNI/DHI, W/m²) per city per calendar month — the unit
  a monthly forecast is scored on, and a direct proxy for deliverable energy. Daytime = `Clearsky GHI > 10`
  W/m² (the same threshold as the weekly experiment). This yields ≤ 12 monthly values per city-year.
- **Validation — leave-one-year-out (LOYO):** for each held-out year, forecast every month from the *other*
  years. Only cities with **≥ 2 years** can be held out (10 cities have all three years, ~4 have two;
  Tamale and Nalerigu have one and feed only the seasonal-cycle picture). 444 held-out city-month points.

Four benchmarks, scored at each held-out (city, year, month):

| Model | What it is |
|---|---|
| **climatology** | Mean of that (city, month) over the *other* years. **The deployable monthly forecaster.** |
| **year_persistence** | The same (city, month) from the previous calendar year — naive inter-annual carry. |
| **prevmonth_persistence** | This year's previous calendar month — does last month carry forward? |
| **clearsky** | Monthly-mean clear-sky (astronomy only, no atmosphere) — the pure-geometry ceiling. |

## What a monthly forecast actually predicts

![Monthly seasonal cycle of irradiance across Ghana](figures/monthly_seasonal_cycle.png)

*Monthly-mean daytime GHI/DNI/DHI, one line per city coloured by latitude, national mean in orange. This is
the signal climatology forecasts.* The seasonal cycle is large and orderly: **GHI** peaks in Feb–Mar and
again Oct–Nov and dips through the Jun–Sep wet season (deep cloud). **DNI** shows the strongest swing —
**highest in the dry season (Nov–Feb)** when skies are clear, and bottoming Jun–Aug when the monsoon clouds
sit overhead.

Note the deliberate correction of a natural intuition: at **monthly-mean** scale the dry season is the DNI
*maximum*, not a Harmattan minimum. Harmattan dust does hurt beam irradiance — but that damage shows up as
**day-to-day variability** (the reason day-ahead DNI was hardest in the north), not in the monthly average,
where clear dry skies still win. The two horizons see the dust differently, and both readings are correct.

## The result: climatology is near-optimal at monthly range

![Monthly forecast skill and the predictability ceiling](figures/monthly_forecast_skill.png)

Pooled leave-one-year-out over the ≥2-year cities. Mean actual monthly irradiance: GHI ≈ 449, DNI ≈ 296,
DHI ≈ 235 W/m².

| Component | Model | RMSE (W/m²) | nRMSE | R² | skill vs clim |
|---|---|---|---|---|---|
| **GHI** | **climatology** | **33.3** | **0.074** | **0.714** | — |
| | year_persistence | 32.6 | 0.074 | 0.718 | +0.02 |
| | prevmonth_persistence | 44.3 | 0.099 | 0.489 | −0.33 |
| | clearsky | 136.7 | 0.305 | −3.81 | −3.10 |
| **DNI** | **climatology** | **60.5** | **0.206** | **0.482** | — |
| | year_persistence | 58.3 | 0.202 | 0.536 | +0.04 |
| | prevmonth_persistence | 81.9 | 0.283 | −0.02 | −0.35 |
| | clearsky | 260.4 | 0.887 | −8.59 | −3.30 |
| **DHI** | **climatology** | **27.5** | **0.117** | **0.221** | — |
| | year_persistence | 28.4 | 0.122 | 0.214 | −0.03 |
| | prevmonth_persistence | 34.6 | 0.147 | −0.22 | −0.26 |
| | clearsky | 58.4 | 0.248 | −2.51 | −1.12 |

Three things fall out, and together they *are* the monthly story:

1. **The seasonal cycle carries the forecast.** Simply predicting the monthly normal gives **GHI nRMSE 7 %**
   (R² 0.71), **DNI nRMSE 21 %** (R² 0.48) and **DHI nRMSE 12 %**. For a lead of weeks, that is a genuinely
   good, deployable forecast — and it needs no weather model at all. The R² values are the *seasonal-cycle
   share* of monthly variance: the sun explains most of GHI, about half of DNI, and less of DHI (diffuse is
   flatter month-to-month, so there is little variance to explain even though its absolute error is small).

2. **Clear-sky is not a forecast — it is a ceiling.** Assuming clear skies overshoots massively (DNI nRMSE
   0.89, R² −8.6). The gap between clear-sky and the actuals *is* the atmosphere's monthly footprint —
   biggest on DNI, exactly the beam-vs-cloud story from the shorter horizons.

3. **Nothing cheap beats climatology.** Year-persistence ties it (+0.02 / +0.04 on GHI/DNI) — but that is
   inside the noise of a **three-year** sample, and it is a coin-flip, not signal: on DHI it *loses* (−0.03),
   and its anomaly correlation is **negative** (roughly −0.3 to −0.4), i.e. last year's above/below-normal
   does not predict this year's. Last-month persistence is firmly worse (skill −0.26 to −0.35): adjacent
   months differ by design under a strong seasonal cycle, so carrying last month forward fights the very
   signal that makes monthly forecasting work.

**Bottom line:** at monthly range the deployable forecaster is the climatological normal, and it is close to
optimal for what is cheaply knowable. The residual — ~30 % of GHI and ~50 % of DNI monthly variance that the
seasonal cycle does *not* explain — is the genuine inter-annual anomaly, and none of the cheap predictors
capture it. Beating climatology means forecasting that anomaly, which is a seasonal-forecasting problem, not
a persistence trick.

## Honest caveats

- **Three (unevenly covered) years.** LOYO on 2017–2019 gives at most two training years per fold, so
  *anomaly* statistics are weak. This is why we do **not** headline the climatology model's anomaly
  correlation: with two training years the leave-one-out mean is *mechanically* anti-correlated with the
  held-out year (≈ −0.95), a small-sample artifact, not a finding. The robust, artifact-free statements are
  the ones above — climatology's absolute accuracy, and the fact that no cheap arm reliably beats it.
- **Single source (NSRDB).** Satellite-derived, one product; no independent ground truth (pyranometer). As
  in the other builds, treat absolute values as indicative.
- **No seasonal-forecast arm.** We did not test whether a real seasonal system beats climatology — see below.
- **Monthly *mean*, not extremes.** This scores the typical month; the tails (a freak-cloudy dry month)
  matter for planning and are not characterised here.

## Reproducing

```bash
python notebooks/monthly_climatology_ceiling_experiment.py   # LOYO benchmarks -> results/ghana/monthly_climatology.csv
python notebooks/monthly_climatology_ceiling_figures.py      # -> docs/figures/monthly_seasonal_cycle.png, monthly_forecast_skill.png
```

No fetch and no retraining of the hourly models — this build reuses the existing pooled NSRDB dataset.

## Forward path — how you would actually try to beat the ceiling

The residual inter-annual anomaly is small but not zero, and the only honest way to chase it is a genuine
**seasonal-forecast system**:

- **ECMWF SEAS5** (ensemble seasonal forecast, monthly resolution to 7 months, 51 members, includes solar
  radiation) is the natural candidate — the monthly analog of the NWP previous-runs we used for day/week.
  The experiment writes itself: aggregate SEAS5 to monthly means and test, per lead-month (1/2/3), whether
  it beats climatology — a monthly skill-vs-lead curve.
- **The blocker is validation data, not the idea.** Open-Meteo's Seasonal API exposes SEAS5 *going forward*
  but keeps no usable multi-year archive of past seasonal runs, so it cannot validate an anomaly claim on
  history. A proper test needs the **Copernicus CDS SEAS5 hindcast** (1981–2016), a separate data pipeline
  and account — a real but well-defined next step. West-African seasonal solar skill is known to be modest,
  so the honest expectation is a *few* points over climatology at 1-month lead, fading fast beyond it.
- **Translate to the decision.** For planning, restate the climatology forecast as a **monthly energy yield
  with a P50–P90 range** (the inter-annual spread already sits in these figures) — more useful to an operator
  than nRMSE.

Until that hindcast is in hand, the recommendation for a monthly Ghana solar forecast is unambiguous:
**publish the climatological normal (per city, per month), with its inter-annual spread as the uncertainty
band.** It is cheap, it is near-optimal, and this study quantifies exactly how good it is.

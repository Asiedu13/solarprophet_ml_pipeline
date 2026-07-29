# Stage 4 — Weekly horizon: the skill-decay study (2026-07-16)

[← Back to roadmap](session.md) · Prev: [Stage 3 — DNI ceiling & NWP](stage-3-dni-ceiling-nwp.md) ·
Next: [Stage 5 — Monthly climatology →](stage-5-monthly-climatology.md)

**Date:** 2026-07-16 · **Author:** Prince Asiedu
**Commits:** `407437b` (7 direct per-lead models) · `f5db795` (docs explanation + figure-label fix)
**Doc:** `docs/2026-07-15-ghana-weekly-forecast.md`
**Scripts:** `nwp_ghana_weekly_fetch.py` · `nwp_ghana_weekly_experiment.py` ·
`weekly_nwp_perlead_decay_figures.py`

---

## Context

Day-ahead (Stage 3) showed NWP fixes DNI at +24 h. The natural question: **how far into the future does
forecast weather keep adding value?** This is a *diagnostic study*, not a product.

> **In plain terms**
> *What:* Day-ahead proved forecast weather rescues DNI at +24 h. The natural follow-up: how many days out does that forecast keep helping before it's worthless?
> *Why:* Knowing where forecast skill dies tells you which horizons are "weather problems" and which have to be handled some other way.
> *How it shaped the project:* The answer (skill fades within ~2 weeks) is exactly what forces the monthly horizon in Stage 5 to be treated as a climate problem, not a weather one.

## What was tried

- **7 direct per-lead models** (forecast distance 1…7 days), each fed the NWP forecast issued at its matching
  lead (`*_previous_dayN`). Chosen over **recursion** (predict day 1, feed it back for day 2…) which compounds
  error and — worse — has *no fresh weather* for days 2–7, re-inflicting the day-ahead ceiling.
- **Six arms** per lead so any difference is attributable to inputs: `lag_nwp`, `lag_only`, `raw_nwp`,
  `smart`, `clim` (climatology `k(city,month,hour)·clear-sky`), `clear`.
- **Headline metric:** `skill_vs_lagonly = 1 − RMSE(lag_nwp)/RMSE(lag_only)` — the marginal value of the
  forecast over the astronomy+history floor, which *must* decay as the forecast anomaly signal dies.

> **In plain terms**
> *What:* Rather than predict day 1 and feed that guess back in for day 2 (which piles error on error), they built 7 separate models — one per day out — each given the real forecast issued for its own day. Six input variants per day keep the comparison honest, and the key score is "how much does the weather forecast add *over* plain astronomy + history?"
> *Why:* Recursion has no fresh weather for days 2–7, so it would just re-hit the day-ahead wall; direct per-lead models each get their own genuine forecast.
> *How it shaped the project:* This direct per-lead design (each lead fed its own leak-free forecast) is exactly the structure the Stage 9 weekly deep model had to reproduce by hand.

## Results

- Forecast-vs-actual **DNI correlation falls monotonically** with lead (day 1 ≈ 0.6–0.77 → day 7 ≈ 0.25–0.52)
  — a genuine weakening forecast, not a copied-forward value.
- **Marginal skill decays to ~1–4% by day 7** and heads to zero — the atmosphere's predictability limit
  (weather is chaotic past ~10–14 days).
- **Anomaly correlation** (raw corr with the shared diurnal/seasonal cycle removed) falls DNI 0.34 → 0.13,
  GHI 0.33 → 0.12 from day 1 → day 7 — the true decaying signal.
- **North holds forecast value longest** — the latitude–skill correlation *rises* with lead (+0.30 day 1 →
  +0.46 day 7).

> **In plain terms**
> *What:* The forecast's extra value shrinks steadily as you look further ahead — down to just 1–4% by day 7 and heading to zero, because weather itself becomes unpredictable past ~10–14 days. The north keeps its forecast value the longest.
> *Why:* This is the atmosphere's own predictability limit, not a flaw in the method — no model can forecast weather that hasn't been determined yet.
> *How it shaped the project:* Seeing skill hit essentially zero by two weeks is the evidence that a monthly forecast can't rely on weather at all.

## Bugs caught & pivots

- **Spurious flat decay curve.** The first run showed `skill_vs_clim` flat at +0.31 out to day 7. Diagnosed
  as two defects: (a) a **degenerate climatology baseline** — a single-year chronological split left Nov/Dec
  out of training, so `k_clim(city,Month,Hour)` missed and **83.6%** of test rows fell back to one
  annual-mean scalar; (b) no `lag_only` arm for attribution. **Fixed** with an **interleaved every-5th-day
  split** (`dayofyear % 5 == 0`, all 12 months in both splits) + the `lag_only` arm + `skill_vs_lagonly`.
- **Reconciled the day-ahead −33%** to an all-season **≈ +9%** using a `raw_nwp` control (identical variable,
  DNI R² 0.66 → 0.44) — proving the inflation was the Oct–Dec *test season*, not the feature block.
- **Figure-label fix:** "Lag-only (no forecast)" → "Lag-only (astronomy + history)" — since both arms *are*
  forecasts; only `lag_nwp` is *given* a weather forecast as input.

> **In plain terms**
> *What:* The first run showed a suspiciously flat curve. Digging in found two bugs: the climatology baseline was broken (a single-year split left Nov/Dec out of training, so most test rows fell back to one flat average), and there was no "history-only" arm to attribute the gain to. Both were fixed with a smarter every-5th-day split and a `lag_only` comparison arm — and the inflated day-ahead −33% was reconciled to an honest all-season ≈ +9%.
> *Why:* A baseline that quietly collapses to a constant makes everything above it look better than it is — catching that keeps the whole skill-decay story honest.
> *How it shaped the project:* The interleaved split and `skill_vs_lagonly` metric became the project's honest-attribution defaults, and this is where Stage 3's headline got its truthful footnote.

## Deployable-model absolute accuracy (lag_nwp, pooled)

Reported per lead in the doc (mean actuals GHI≈432, DNI≈367, DHI≈170 W/m²). Value is real, modest, and
decays across the week — most on day 1, ~1–4% by day 7, longest in the north.

> **In plain terms**
> *What:* The actual deployable weekly forecaster (astronomy + history + forecast) is genuinely useful but modest — the forecast's edge is largest on day 1, fades to 1–4% by day 7, and lasts longest in the north.
> *Why:* Being upfront that the weekly product's value is real-but-small sets honest expectations for anyone building on it.
> *How it shaped the project:* These per-lead weekly Random Forests are the ones later exported and served by the inference API (Stage 7).

## Considered & deferred

- **Temporal Fusion Transformer** — right for a future operational weekly product (native quantiles,
  static/known-future/observed-past input separation, multi-city joint training), wrong for *this* diagnostic
  (informational ceiling, too few rows, undercuts attribution).

> **In plain terms**
> *What:* A Temporal Fusion Transformer (a deep model with built-in uncertainty bands) was considered but set aside — great for a future operational product, wrong for this diagnostic where the ceiling is informational and there's too little data.
> *Why:* Bringing a heavy deep model into a study whose whole point is clean attribution would blur the very thing being measured.
> *How it shaped the project:* This "right tool, wrong moment" deferral is the seed that finally gets tested head-on in Stage 9.

## Key artifacts

- `docs/2026-07-15-ghana-weekly-forecast.md`, `results/ghana/nwp_weekly.csv`,
  `docs/figures/weekly_nwp_*.png`

> **In plain terms**
> *What:* The weekly write-up, its result CSV, and the decay-curve figures.
> *Why:* They hold the per-lead numbers and the visual proof that skill decays with horizon.
> *How it shaped the project:* `nwp_weekly.csv` is the baseline the Stage 9 weekly deep model is scored against.

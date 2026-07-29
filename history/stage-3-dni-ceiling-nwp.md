# Stage 3 — The DNI ceiling and the NWP breakthrough (2026-07-14)

[← Back to roadmap](session.md) · Prev: [Stage 2 — Training strategies](stage-2-training-strategies-dayahead.md) ·
Next: [Stage 4 — Weekly decay →](stage-4-weekly-decay.md)

**Date:** 2026-07-14 · **Author:** Prince Asiedu
**Commits:** `e7cdfb9` (DNI errors fixed by lag + NWP) · `c40d376` (day-ahead improvements, all 16 cities)
**Doc:** `docs/2026-07-14-ghana-nwp-dayahead-full.md` (graduates a 3-city POC to all 16)

---

## Context

This is the **central insight of the whole project.** Day-ahead DNI was stuck at nRMSE ≈ 0.40 / R² ≈ 0.45
and no change of target or learner moved it more than ~1%.

> **In plain terms**
> *What:* This is the pivotal chapter. Day-ahead DNI was stuck at R² ≈ 0.45 and nothing about the model would budge it.
> *Why:* Recognising that a stuck score is an *information* problem, not a *model* problem, is the insight the rest of the project is built around.
> *How it shaped the project:* The fix found here — feed the model tomorrow's forecast weather — reframes every horizon that follows as "which information helps at this lead time?"

## What was tried

- **Diagnosis:** the missing lever is **numerical weather prediction (NWP) forecast weather** — a view of
  *tomorrow's* clouds/dust — not a better regressor.
- Added a **+24 h NWP forecast block** as input (Open-Meteo **Previous-Runs API**, `*_previous_day1` — the
  value forecast ~1 day before each valid hour, so no leakage): forecast GHI/DNI/DHI, cloud cover,
  temperature, humidity, dew point, pressure, wind.
- Four arms, identical RF (`n_estimators=200, min_samples_leaf=5`), so any gap is due to *information*:
  `lag_only` (astronomy + τ−24 h lags), `lag_nwp` (+ the NWP block), `raw_nwp` (Open-Meteo's forecast used
  directly), `smart` (persistence).
- **Data:** calendar 2025, hourly, all 16 cities; ground truth from Open-Meteo **Satellite Radiation API**.
  (2025 not 2017–2019 because the fixed-lead forecast archive only reaches ~mid-2024.)

> **In plain terms**
> *What:* They added a "+24 h weather forecast" block — tomorrow's predicted clouds, dust, temperature, wind, etc. — pulled from Open-Meteo's archive of *past* forecasts (so it only ever sees what would truly have been known a day ahead, no cheating). Four versions were run side by side, all with the identical Random Forest, so any difference is purely about information.
> *Why:* Keeping the model fixed and changing only the inputs is what lets you prove the gain comes from *information*, not from a fancier learner.
> *How it shaped the project:* This leak-free "past forecasts" data source and the four-arm comparison design became the template reused for the weekly study.

## Results

Pooled over 16 cities (13,984 held-out daytime hours):

| Component | lag_only → lag+NWP (RMSE) | nRMSE | R² |
|---|---|---|---|
| **DNI** | 175.3 → **118.1** (−33%) | 0.401 → **0.270** | 0.448 → **0.749** |
| GHI | 87.0 → 59.9 | 0.199 → 0.137 | 0.898 → 0.952 |
| DHI | 38.7 → 31.3 | 0.274 → 0.222 | 0.714 → 0.812 |

- **The improvement scales with latitude** — the two DNI-vs-latitude fits fan apart toward the north
  (slope −0.031 vs −0.012 nRMSE/°lat). South coast gains ~17–25% on DNI RMSE; the far-north Sahel gains
  43–56%. **Tamale** is the extreme: DNI R² **0.43 → 0.89** (−56% RMSE).
- `lag_nwp` beats `raw_nwp` on every component — the ML post-processing (MOS) on top of the forecast adds
  consistent value at national scale.

> **In plain terms**
> *What:* Adding forecast weather cut day-ahead DNI error by about a third and lifted its R² from 0.45 to 0.75 — and the gain was biggest in the dusty north (Tamale's DNI R² jumped 0.43 → 0.89). Letting the model post-process the forecast beat using the raw forecast directly.
> *Why:* The north is exactly where day-to-day dust (Harmattan) makes the beam erratic, so a forecast that "sees" that dust helps most there — precisely as the physics predicts.
> *How it shaped the project:* This north-heavy, latitude-scaling pattern becomes a recurring signature the project checks for in every later stage, including the RNN benchmark.

## What was learned

- **DNI's weakness was an information ceiling, not a model deficiency** — and the information that lifts it is
  *forecast weather*, most of all in the dusty north where the project struggled most.

> **In plain terms**
> *What:* The one-line takeaway — DNI wasn't hard because the model was weak; it was hard because the model lacked a view of tomorrow's weather, most of all in the dusty north.
> *Why:* This reframes "our model is bad at DNI" into "we were missing the right input," which is a fixable, well-understood problem.
> *How it shaped the project:* It becomes the project's headline finding and its guiding principle: *the model is rarely the ceiling; the information is.*

## Honest caveat (found in Stage 4)

- The **−33%** headline is a **best-season slice**: the chronological 80/20 split tested only Oct 20–Dec 31
  (peak Harmattan, most NWP-skilled). On an all-season split the same `raw_nwp` DNI R² falls 0.66 → 0.44 and
  the marginal DNI benefit drops to **≈ +9%**. Direction, MOS gain, and latitude pattern all still hold.

> **In plain terms**
> *What:* An important honesty note added later — the headline "−33%" was measured on the best-weather season (peak Harmattan). Across a full year the true day-1 DNI gain is closer to +9%. The direction, the post-processing win, and the north-south pattern all still hold.
> *Why:* Reporting the flattering slice without the all-season number would overstate the win; disclosing it keeps the claim trustworthy.
> *How it shaped the project:* This reconciliation (done properly in Stage 4) is why the project consistently prefers honest, season-robust metrics over headline figures.

## Key artifacts

- `notebooks/nwp_ghana_fetch.py`, `notebooks/nwp_ghana_experiment.py`, `notebooks/nwp_poc_*.py`
- `docs/2026-07-14-ghana-nwp-dayahead-full.md`

> **In plain terms**
> *What:* The fetch/experiment notebooks and the full day-ahead NWP write-up that graduates the 3-city proof to all 16.
> *Why:* They're the reproduce path and the detailed record behind the breakthrough.
> *How it shaped the project:* The `nwp_ghana_*` scripts are the direct ancestors of the weekly fetch/experiment scripts in Stage 4.

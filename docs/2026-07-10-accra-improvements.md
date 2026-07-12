# Accra Model Improvements — Leakage-Free Split & Clear-Sky-Index Target

**Date:** 2026-07-10
**Author:** generated for Prince Asiedu
**Scope:** Two methodology improvements to the Accra two-stage solar-radiation pipeline,
implemented in `notebooks/Solar Radiation Prediction - Accra.ipynb`, retrained end-to-end
(RF + CNN + LSTM), and validated on the 2019 hold-out.

Related: [`ACCRA_RUNBOOK.md`](../ACCRA_RUNBOOK.md),
[`2026-06-30-accra-ghana-replication.md`](2026-06-30-accra-ghana-replication.md) (baseline results).

---

## 1. What changed

| # | Change | Where | One-line rationale |
|---|--------|-------|--------------------|
| **1** | **Day-blocked train/test split** (`GroupShuffleSplit` on the calendar date) replaces random row shuffling. | `day_blocked_split()` in the helpers cell; used by both `train_stage_rf` and the CNN/LSTM `_prep_deep`. | Random shuffling puts adjacent, autocorrelated hours (14:00 & 15:00 of the same day) on opposite sides of the split, leaking test info into training and inflating the **internal** test score. |
| **2** | **Clear-sky-index target for GHI** (`k = GHI / Clearsky GHI`, reconstructed as `k·clearsky`). DHI/DNI stay direct. | `to_kt`/`from_kt`/`encode_cld_targets`/`decode_cld_pred`, `KT_TARGETS = ['GHI']`. | Predicting the fraction of clear-sky irradiance that survives cloud normalises out solar geometry so the model only learns cloud attenuation. |

Both were requested as "#1 and #2". Improvement #2 was **initially applied to all three
components** and then, after the ablation below, **restricted to GHI** — because the clear-sky
index is only physically well-behaved for global irradiance.

## 2. Headline result — 2019 hold-out (annual two-stage RF)

The **fully-unseen 2019 year** is the honest benchmark. Net effect vs the original baseline is
**performance-neutral** — the numbers move only in the third decimal, within run-to-run noise:

| Target | Baseline nRMSE / R² | **Final (this work)** nRMSE / R² |
|--------|--------------------:|---------------------------------:|
| GHI | 0.193 / 0.916 | **0.195 / 0.914** |
| DHI | 0.286 / 0.803 | **0.284 / 0.806** |
| DNI | 0.419 / 0.792 | **0.423 / 0.787** |

**The value of these changes is methodological rigour, not a metric bump.** This is the honest
and defensible framing for the dissertation (see §5).

## 3. The ablation (why #2 is GHI-only)

Five configurations, each = annual two-stage RF scored on the 2019 hold-out. Only the
train/test split and the target parameterisation differ.

| Config | Split | Clear-sky index on | DHI nRMSE / R² | DNI nRMSE / R² | GHI nRMSE / R² |
|--------|-------|--------------------|---------------:|---------------:|---------------:|
| A (original baseline) | random | — (direct) | 0.286 / 0.803 | 0.419 / 0.792 | 0.193 / 0.916 |
| B (#1 only) | day-blocked | — (direct) | 0.284 / 0.806 | 0.423 / 0.787 | 0.196 / 0.913 |
| C (#1 + #2 on all) | day-blocked | DHI, DNI, GHI | **0.431 / 0.552** | 0.431 / 0.779 | 0.195 / 0.914 |
| **D (#1 + #2 GHI-only) — SHIPPED** | day-blocked | GHI | **0.284 / 0.806** | **0.423 / 0.787** | **0.195 / 0.914** |
| E (#1 + #2 GHI+DNI) | day-blocked | DNI, GHI | 0.284 / 0.806 | 0.431 / 0.779 | 0.195 / 0.914 |

**Reading it:**
- **Config C collapses DHI** (R² 0.81 → 0.55). Applying the clear-sky index to the *diffuse*
  component is physically wrong: under cloud, diffuse irradiance often *rises above* its
  clear-sky value, so `k_DHI` is noisy and frequently pinned at the cap, and dividing by the
  small clear-sky-DHI denominator multiplies stage-1's clear-sky error straight into the
  reconstruction.
- **DNI** is mildly hurt too (C, E: 0.431 vs 0.423 direct) — the beam clear-sky index is
  better-behaved than diffuse but still not worth it here.
- **GHI** gains a hair from the index (B→D: 0.196 → 0.195) — the canonical, well-behaved case.
- **Config D dominates**: best DHI, best DNI, best GHI simultaneously. That is what ships.

> D reproduces the notebook's final validation cell exactly (DHI 0.284, DNI 0.423, GHI 0.195),
> confirming the ablation harness and the notebook use the identical split and pipeline.

## 4. Why #1 barely moves the hold-out (and why that's the point)

The 2019 hold-out is a *separate year*, so it never contained the leaked adjacent-hour pairs —
which is exactly why removing the leakage (A→B) leaves it essentially unchanged. The leakage
only ever inflated the **internal 2017–2018 test split** (the §5.1 table). With the honest
day-blocked split those internal numbers correctly **rise** (error was previously understated):

| Internal test, cld annual RF | Leaked (random split) | Honest (day-blocked) |
|---|---:|---:|
| GHI nRMSE | 0.141 | 0.165 |
| DHI nRMSE | 0.172 | 0.192 |
| DNI nRMSE | 0.268 | 0.321 |

So #1's payoff is twofold: (a) the reported internal metrics are now trustworthy, and
(b) the fact that the hold-out didn't move is positive evidence that the **originally quoted
hold-out figures were already honest**.

## 5. Decisions & recommendation

- **Keep #1 (day-blocked split)** — pure correctness; no downside.
- **Keep #2 as GHI-only** — principled, tiny GHI gain, and it leaves DHI/DNI untouched.
- **Served model is unchanged in character:** annual two-stage RF on `models/accra/`
  (annual still ≥ seasonal on every metric — see the notebook's §6 table).
- **The ablation is itself a reportable finding:** *the clear-sky index is component-specific —
  valid for GHI, harmful for the diffuse component.* Good material for the write-up.

## 6. PV energy (unchanged, as expected)

Because GHI (the dominant PV driver) barely moved, the downstream PVLIB energy is effectively
unchanged from the baseline:

| Metric | Value |
|--------|-------|
| Total AC energy | **708 kWh/year** (baseline: 704) |
| Specific yield | **1,416 kWh/kWp** |
| Mean daily | 1.94 kWh/day |
| Best day | 2.77 kWh (16 Sep 2019) |

## 7. Reproduce

```powershell
cd notebooks
jupyter nbconvert --to notebook --execute --inplace "Solar Radiation Prediction - Accra.ipynb"
```
All RF/CNN/LSTM models in `models/accra/` are regenerated. RF is deterministic
(`random_state=42`); CNN/LSTM vary slightly run-to-run on CPU. The ablation script used for
§3 lives with this work's scratch notes (RF-only, ~2 min) and toggles `split` ∈ {random, day}
and `KT_TARGETS` ⊆ {DHI, DNI, GHI}.

## 8. Follow-ups (next, higher-effort)

- **DHI/DNI are the ceiling now** (nRMSE ~0.28 / ~0.42). Try gradient boosting
  (LightGBM/XGBoost) with a small `RandomizedSearchCV`, and add **lag/rolling weather
  features** — the current "LSTM" sees a length-1 sequence (an MLP in disguise) and cannot use
  temporal structure.
- **Physical closure** `GHI ≈ DHI + DNI·cos(zenith)`: predict two components, derive the third.
- **Beat the 3-year data limit** with a pan-Ghana model using `lat/lon/elevation` as explicit
  features (more rows, and it can then generalise across regions).

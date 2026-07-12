# Do the Ibadan models generalize to Ghana? — Cross-region evaluation

**Date:** 2026-07-12
**Question:** Can the Ibadan (Nigeria) solar-radiation models predict well for Ghana's
cities, or is region-specific retraining (the Accra approach) actually necessary?

## TL;DR

**Partially.** The Ibadan annual Random-Forest models generalize **moderately well for total
irradiance (GHI)** across all 16 Ghana cities tested — mean **R² ≈ 0.84, nRMSE ≈ 0.27** —
which is usable for rough resource estimates. But they carry a **~50% accuracy penalty vs
in-domain**, degrade badly for **DNI (beam irradiance)**, and are weakest for **coastal-south**
and **far-north (Sahel)** cities. For bankable or component-level forecasting, region-specific
retraining is clearly justified: on Accra, a locally-trained model **more than halves** the error.

## Method

Replicated the **exact** two-stage Ibadan pipeline (annual Random Forest — the selected best
model) with no changes to feature engineering:

1. **Stage 1 (`clr`):** weather → `Clearsky DHI/DNI/GHI`
   Features: `Month, Day, Hour, Precipitable Water, Dew Point, Relative Humidity, Pressure,
   Temperature, Wind Direction, Wind Speed`
2. **Stage 2 (`cld`):** weather + **predicted** clearsky + `Cloud Type` → actual `DHI/DNI/GHI`

Evaluation set-up, identical to training-time preprocessing:
- Daytime hours only (`07 ≤ Hour ≤ 18`), `dropna`, and `Fill Flag != 4` (drop rows with
  missing cloud properties) for the actual-irradiance stage.
- Raw NSRDB city files (`datasets/<city>/<year>.csv`, `skiprows=2`), all available years
  concatenated per city.
- The Ibadan feature scaler (StandardScaler) and target scaler (MinMaxScaler) are applied
  exactly as at training; predicted clearsky (not ground-truth) is fed into stage 2, matching
  the notebook's deployment path.

**Metrics:** RMSE (W/m²), `nRMSE = RMSE / mean(actual)` (comparable to the README's Ibadan
figures), and R². All RMSE values below are in **W/m²**.

**Reference points:**
- *In-domain baseline* — Ibadan model on Ibadan's own 2022 validation set (best case).
- *Upper bound* — Accra's native model on Accra (region-specific ceiling). NB: the Accra
  models were retrained with an extra `Solar Zenith Angle` feature, so they use a slightly
  richer input schema than the Ibadan models.

## Headline comparison (annual) — RMSE in W/m²

| Model → data | GHI RMSE | GHI nRMSE | GHI R² | DNI RMSE | DNI R² | DHI RMSE | DHI R² |
|---|---|---|---|---|---|---|---|
| **Ibadan → Ibadan 2022** (in-domain baseline) | **73.5** | **0.182** | **0.932** | 97.3 | 0.831 | 61.8 | 0.845 |
| **Ibadan → Ghana** (16-city average) | 118.7 | 0.272 | 0.838 | 145.9 | 0.702 | 85.6 | 0.665 |
| **Accra-native → Accra** (upper bound) | **60.4** | **0.138** | **0.957** | 82.3 | 0.896 | 46.8 | 0.908 |

- Crossing the border costs ~**0.09** of GHI R² (0.93 → 0.84) and raises GHI RMSE from
  **73.5 → 118.7 W/m²** (+61%).
- On Accra specifically, retraining takes GHI RMSE from **132.9 → 60.4 W/m²** (nRMSE
  0.304 → 0.138) and DNI RMSE from **146.9 → 82.3 W/m²** (R² 0.67 → 0.90) — that gap is the
  price of *not* retraining.

## Per-city results (Ibadan model, sorted S→N by latitude) — RMSE in W/m²

| City | Lat | GHI RMSE | GHI nRMSE | GHI R² | DNI RMSE | DNI R² | DHI RMSE | DHI R² |
|---|---|---|---|---|---|---|---|---|
| Takoradi | 4.9 | 117.7 | 0.277 | 0.830 | 128.0 | 0.765 | 72.8 | 0.767 |
| Cape Coast | 5.1 | 121.4 | 0.275 | 0.827 | 138.7 | 0.719 | 78.2 | 0.740 |
| **Accra** | 5.6 | 132.9 | 0.304 | 0.793 | 146.9 | 0.669 | 78.7 | 0.739 |
| Koforidua | 6.1 | 125.6 | 0.300 | 0.818 | 136.1 | 0.732 | 81.9 | 0.727 |
| Sefwi Wiawso | 6.2 | 106.5 | 0.254 | 0.862 | 122.6 | 0.790 | 73.7 | 0.769 |
| Ho | 6.6 | 130.1 | 0.310 | 0.806 | 135.2 | 0.740 | 80.5 | 0.727 |
| Kumasi | 6.7 | 111.3 | 0.269 | 0.851 | 128.4 | 0.771 | 77.9 | 0.733 |
| Goaso | 6.8 | 106.8 | 0.256 | 0.862 | 128.5 | 0.771 | 77.5 | 0.736 |
| Sunyani | 7.3 | 108.4 | 0.255 | 0.861 | 134.9 | 0.755 | 81.3 | 0.704 |
| Techiman | 7.6 | 108.9 | 0.255 | 0.864 | 136.6 | 0.758 | 83.2 | 0.683 |
| Dambai | 8.1 | 127.2 | 0.298 | 0.814 | 141.3 | 0.690 | 87.2 | 0.704 |
| Damongo | 9.1 | 115.3 | 0.254 | 0.852 | 162.3 | 0.652 | 93.9 | 0.575 |
| Tamale | 9.4 | 120.9 | 0.268 | 0.841 | 167.7 | 0.629 | 96.1 | 0.579 |
| Wa | 10.1 | 113.0 | 0.242 | 0.865 | 174.2 | 0.624 | 100.3 | **0.501** |
| Nalerigu | 10.5 | 127.8 | 0.272 | 0.828 | 175.2 | 0.586 | 102.6 | **0.482** |
| Bolgatanga | 10.8 | 124.9 | 0.264 | 0.835 | 178.3 | 0.580 | 103.6 | **0.472** |

*Ghana-wide mean RMSE: GHI 118.7, DNI 145.9, DHI 85.6 W/m² (vs in-domain 73.5 / 97.3 / 61.8).*

## Two distinct failure modes

1. **Coastal south** (Accra, Ho, Koforidua, Cape Coast) — worst **GHI** (R² 0.79–0.83).
   Maritime/bimodal cloud regimes an inland-Nigeria model never saw; it predicts the *total*
   least well here.
2. **Far north / Sahel** (Wa, Bolgatanga, Nalerigu, Tamale) — GHI stays fine (~0.84) but the
   **DNI/DHI split collapses** (DHI R² ~0.47–0.58). Root cause: the stage-1 clearsky model
   uses only `Month/Day/Hour` (no latitude), so it applies **Ibadan's solar geometry** ~3°
   too far north, skewing the diffuse/direct partition. The clearsky-DHI R² falls to **0.10 at
   Wa** vs **0.80 in-domain**; Harmattan dust aerosols compound the error.

**Summary: GHI ≈ transferable, DNI ≈ not, and the diffuse component fails toward the Sahel.**

## Why clearsky degradation matters

Stage-1 clearsky is near-deterministic solar geometry — in-domain the Ibadan model nails it
(clearsky GHI R² = **0.994**). Across Ghana that drops to ~**0.87** purely because the model
has no location input and extrapolates Ibadan's sun-path. This propagates into stage 2, and is
exactly why adding `Solar Zenith Angle` (as the Accra models do) helps: it gives the network an
explicit geometry signal instead of forcing it to memorize one location's calendar.

## Recommendations

1. **Rough GHI resource maps for Ghana** — the Ibadan model is *acceptable* (R² ~0.84), best
   for the **mid-latitude interior** (Kumasi, Sunyani, Techiman, Goaso, Sefwi Wiawso).
2. **DNI / component-level or bankable work** — do **not** rely on the Ibadan model; retrain
   per region (the Accra pipeline roughly halves the error).
3. **Cheapest single improvement** — add `Solar Zenith Angle` to the feature set (already done
   for Accra) so the clearsky stage stops extrapolating one location's geometry.
4. **If a pan-Ghana model is wanted**, train one on the pooled northern + coastal cities so
   both cloud regimes and a latitude range are represented, rather than transferring Ibadan's.

## Reproducing

The evaluation is a standalone script (kept in the working scratchpad, not committed):
loads `models/{clr,cld}_annual_rf.pkl` + scalers, the raw `datasets/<city>/*.csv`, applies the
two-stage chain above, and writes per-city metrics to CSV. Re-runnable against any city folder
by adding it to `datasets/`.

---

## Follow-up: the pooled Ghana model

Acting on the recommendation above, we built one pooled, location-aware national Ghana model (all 16 cities, `models/ghana/`) and assessed it against reusing these Ibadan models. The full three-strategy comparison — reuse-Ibadan vs pooled temporal hold-out vs pooled leave-one-city-out, with RMSE, nRMSE and R² — lives in its own document: [`docs/2026-07-12-ghana-solar-forecasting-strategy-assessment.md`](./2026-07-12-ghana-solar-forecasting-strategy-assessment.md).

Headline: the pooled model cuts GHI error ~40% and DNI ~31% vs reusing Ibadan, generalizes to cities it never trained on, and eliminates the north–south diffuse-split collapse diagnosed above.

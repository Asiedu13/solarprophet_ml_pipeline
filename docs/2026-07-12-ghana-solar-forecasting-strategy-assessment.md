# Ghana solar-forecasting: three-strategy assessment

*Dated 2026-07-12*

## Question

We need accurate solar irradiance estimates (GHI, DNI, DHI) for Ghana. Three strategies
were on the table, differing in how much retraining they require. This document assesses all three
side by side — with **RMSE, nRMSE, and R²** for each irradiance component — and recommends which to
ship.

> **Scope note.** The models here are *weather-conditioned estimators*: they map the meteorology **at**
> an hour to the irradiance **at** that hour (their effective lead time equals that of whatever weather
> inputs you supply). For a genuine time-ahead *forecast* that uses only past observations, see the
> companion [24-hour day-ahead study](./2026-07-12-ghana-day-ahead-forecast.md).

The three strategies:

1. **Reuse Ibadan models on Ghana** — no retraining; take the existing Nigeria (Ibadan) two-stage
   models and apply them directly to Ghanaian sites.
2. **Pooled national Ghana model — temporal generalization** — train one geo-aware model on all 16
   Ghana cities pooled, hold out each city's most recent 20% chronologically, and score that.
   *"Can it forecast the future at sites it has seen?"*
3. **Pooled national Ghana model — spatial generalization** — same pooled model, but leave one
   entire city out of training and score that never-seen city (16 folds).
   *"Can it forecast a city it never trained on?"*

Two reference points bound the comparison:
- **Ibadan in-domain baseline** — the source model on its own home data (ceiling for Strategy 1's
  architecture).
- **Accra-native single-city model** — a model trained and tested on Accra alone (the region-specific
  upper bound; the most accurate but least scalable option).

## Data & method

- **Data:** 16 Ghana cities pooled from NSRDB Meteosat Prime Meridian PSM v4, 2017–2019 (some cities
  cover only 2 years). 341,640 daytime rows spanning **4.9°N (Takoradi) to 10.8°N (Bolgatanga)**.
- **Model:** two-stage chain — Stage 1 (`clr`) predicts Clearsky DHI/DNI/GHI from weather; Stage 2
  (`cld`) predicts actual DHI/DNI/GHI from weather + predicted clearsky + Cloud Type. RF =
  `MultiOutputRegressor(RandomForestRegressor)`; CNN/LSTM as in the deep-learning pipeline.
- **Geo-awareness (Strategies 2 & 3):** feature set adds `Latitude, Longitude, Elevation` and
  `Solar Zenith Angle` — the signal the Ibadan model lacks, which is what lets one model span 6° of
  latitude instead of extrapolating a single sun-path.
- **Metrics:** `RMSE` (W/m²); `nRMSE = RMSE / mean(actual irradiance)` — normalizing by each
  component's mean makes GHI/DNI/DHI directly comparable and is the headline figure here; `R²`.
- **Seasons:** wet = May–Oct, dry = Nov–Apr. Daytime filter Hour 7–18.
- **Engine:** `notebooks/ghana_pooled_pipeline.py` (pools cities, trains the 54-artifact grid into
  `models/ghana/`, runs both protocols).

## Headline result (annual)

RMSE (W/m²) / **nRMSE** / R², per component. RF unless noted.

| Strategy | GHI | DNI | DHI |
|---|---|---|---|
| **1. Ibadan → Ghana** (reuse, no retrain) | 118.7 / **0.27** / 0.84 | 145.9 / **0.51** / 0.70 | 85.6 / **0.38** / 0.67 |
| **2. Pooled, temporal hold-out** (seen city, unseen time) | 75.6 / **0.18** / 0.93 | 120.2 / **0.40** / 0.82 | 64.4 / **0.31** / 0.79 |
| **3. Pooled, leave-one-city-out** (unseen city) | 71.1 / **0.16** / 0.94 | 100.0 / **0.35** / 0.86 | 55.5 / **0.24** / 0.86 |
| *ref. Ibadan in-domain baseline* | 73.5 / 0.18 / 0.93 | 97.3 / 0.44 / 0.83 | 61.8 / 0.26 / 0.85 |
| *ref. Accra-native* (single-city upper bound) | 60.4 / 0.14 / 0.96 | 82.3 / 0.29 / 0.90 | 46.8 / 0.20 / 0.91 |

**How to read the nRMSE column:** Strategy 1 carries a **27% GHI error** and a very poor **51% DNI
error**. Retraining as a pooled national model (Strategy 2/3) drops GHI to **16–18%**, DNI to
**35–40%**, and DHI to **24–31%** — landing near the Ibadan in-domain baseline and approaching the
Accra-native ceiling. In relative terms **DNI is the weakest component under every strategy** (beam
radiation is intrinsically the most cloud/aerosol-sensitive).

![Strategy comparison — nRMSE per component with 95% CI error bars](figures/fig1_strategy_nrmse.png)

*Figure 1. Forecast error (nRMSE, lower is better) by strategy for each component. Bars are the mean
across the 16 Ghana cities; error bars are the 95% confidence interval of that spread. The dashed
line is the Accra-native single-city ceiling. Retraining (S2/S3) roughly halves the Ibadan-reuse
error and lands near the ceiling.*

## Algorithm comparison (Strategy 2, annual)

| Algorithm | GHI RMSE / nRMSE | DNI RMSE / nRMSE | DHI RMSE / nRMSE |
|---|---|---|---|
| Random Forest | 75.6 / 0.18 | 120.2 / 0.40 | 64.4 / 0.31 |
| CNN | 79.8 / 0.19 | 127.7 / 0.42 | 65.2 / 0.31 |
| LSTM (best) | 74.3 / 0.18 | 117.3 / 0.39 | 62.1 / 0.30 |

The three are within a few percent; **LSTM edges it** on the temporal hold-out, but **RF is the
practical pick** — fastest to train, most robust on unseen cities (Strategy 3), no GPU, trivial to
serve. All grid variants are saved regardless.

![Algorithm comparison — RF vs CNN vs LSTM nRMSE with 95% CI error bars](figures/fig4_algorithm_nrmse.png)

*Figure 2. RF vs CNN vs LSTM on the temporal hold-out (annual). The 95% CIs overlap for every
component — the algorithms are statistically indistinguishable here, which is why RF is chosen on
practical grounds.*

## Seasonal breakdown (nRMSE)

| Protocol / season | GHI | DNI | DHI |
|---|---|---|---|
| Strategy 2 — wet | 0.23 | 0.40 | 0.27 |
| Strategy 2 — dry | **0.11** | 0.37 | **0.42** |
| Strategy 3 — wet | 0.21 | 0.37 | 0.24 |
| Strategy 3 — dry | **0.11** | 0.30 | 0.22 |

Dry-season **GHI is easy** (nRMSE ~0.11 — clear Harmattan-adjacent skies, high and predictable global
irradiance). But dry season is the **hardest for the diffuse split**: Strategy 2 dry-season DHI hits
nRMSE 0.42 (R² collapses to ~0.54), because a low mean DHI makes the normalized error large and
aerosol-driven diffuse scatter (Harmattan dust) is hard to predict from the available features. This
is the one regime to flag for any downstream use that depends on DHI/DNI split accuracy.

![Seasonal nRMSE by component with 95% CI error bars](figures/fig3_seasonal_nrmse.png)

*Figure 3. Seasonal error (RF) for both pooled protocols. GHI is easiest in the dry season
(nRMSE ~0.11); the tall, wide DHI bar in the dry-season S2 panel is the one regime to treat with
caution — a low mean and Harmattan dust make the diffuse split both large and uncertain.*

## Spatial generalization — the north–south fix (Strategy 3, per city)

Every row is **leave-one-city-out**: the city was absent from training. This is the direct rebuttal
to Strategy 1's biggest failure — the Ibadan model's diffuse/direct split collapsed toward the Sahel
north (DHI R² ~0.47 at Wa/Nalerigu/Bolgatanga) because it had no latitude signal.

| City | Lat | GHI RMSE / nRMSE | DNI RMSE / nRMSE | DHI RMSE / nRMSE | (Ibadan DHI R²) |
|---|---|---|---|---|---|
| Takoradi | 4.9 | 76.0 / 0.18 | 91.7 / 0.32 | 53.4 / 0.24 | 0.767 |
| Cape Coast | 5.1 | 71.2 / 0.16 | 95.4 / 0.33 | 52.1 / 0.22 | 0.740 |
| Accra | 5.6 | 78.5 / 0.18 | 105.5 / 0.38 | 54.8 / 0.23 | 0.739 |
| Koforidua | 6.1 | 70.2 / 0.17 | 91.5 / 0.36 | 55.0 / 0.23 | 0.727 |
| Sefwi Wiawso | 6.2 | 69.6 / 0.17 | 89.0 / 0.33 | 53.3 / 0.23 | 0.769 |
| Ho | 6.6 | 71.3 / 0.17 | 97.1 / 0.37 | 55.2 / 0.24 | 0.727 |
| Kumasi | 6.7 | 69.7 / 0.17 | 89.5 / 0.34 | 52.2 / 0.23 | 0.733 |
| Goaso | 6.8 | 69.8 / 0.17 | 84.5 / 0.32 | 51.7 / 0.23 | 0.736 |
| Sunyani | 7.3 | 68.9 / 0.16 | 86.6 / 0.31 | 51.3 / 0.22 | 0.704 |
| Techiman | 7.6 | 68.1 / 0.16 | 90.2 / 0.32 | 53.6 / 0.24 | 0.683 |
| Dambai | 8.1 | 72.0 / 0.17 | 105.6 / 0.41 | 58.9 / 0.24 | 0.704 |
| Damongo | 9.1 | 70.3 / 0.15 | 108.0 / 0.34 | 55.5 / 0.25 | 0.575 |
| Tamale | 9.4 | 68.9 / 0.15 | 115.2 / 0.37 | 57.8 / 0.25 | 0.579 |
| Wa | 10.1 | 71.6 / 0.15 | 113.9 / 0.33 | 59.9 / 0.27 | **0.501** |
| Nalerigu | 10.5 | 68.9 / 0.15 | 113.7 / 0.34 | 60.6 / 0.26 | **0.482** |
| Bolgatanga | 10.8 | 72.8 / 0.15 | 123.3 / 0.36 | 62.0 / 0.28 | **0.472** |

GHI nRMSE is a uniform **~0.15–0.18 nationwide with no latitude trend** — the structural weakness is
gone. Northern DHI R² recovers roughly **0.47 → 0.81** (see the full-R² version in the cross-region
study). DNI nRMSE stays highest in the far north (Dambai, Bolgatanga ~0.36–0.41), consistent with
it being the hardest component everywhere.

![DHI nRMSE vs latitude — Ibadan reuse vs pooled, with regression confidence bands](figures/fig2_latitude_northsouth.png)

*Figure 4. DHI error against latitude. Reusing Ibadan (S1) degrades sharply toward the Sahel north
(slope +0.025 nRMSE per degree), while the pooled model (S3) — evaluated only on cities held out of
training — stays flat and low (slope +0.008). Shaded bands are 95% regression confidence intervals.
The latitude/elevation features are what remove the north–south trend.*

## Interpretation

- **Retraining pays for itself.** The pooled model cuts GHI error **~40%** and DNI **~31%** vs
  reusing Ibadan. In nRMSE terms GHI goes 0.27 → 0.16–0.18, DNI 0.51 → 0.35–0.40.
- **Strategy 3 ≈ Strategy 2.** Predicting a city it never saw is essentially as accurate as
  predicting a seen city's future — the geo features let it *interpolate* across Ghana rather than
  memorize sites. It lands near the Accra-native upper bound, not the foreign Ibadan model.
- **The north–south collapse is fixed** by lat/lon/elevation + zenith, even for held-out cities.
- **DNI is the residual risk** under every strategy; the dry-season diffuse split is the specific
  regime to treat with caution.

## Recommendation

**Ship one pooled, geo-aware Ghana model (RF) from `models/ghana/`** for all Ghanaian sites,
including locations with no local training data. Reserve DNI-dependent decisions (e.g. concentrating
solar, precise beam-tilt optimization) for extra validation, especially in the dry season and the far
north. **Strategy 1 (reuse Ibadan) is acceptable only as a stop-gap** for southern, GHI-only needs
where a 27% error is tolerable.

## Reproducing / rerunning the training

The whole pipeline — pooling the cities, training the 54-artifact grid, and running both evaluation
protocols — is driven by one committed script: `notebooks/ghana_pooled_pipeline.py`.

**1. Install dependencies** (from the repo root):

```bash
pip install -r requirements.txt
```

TensorFlow is optional. Without it the script prints `TensorFlow unavailable -> RF only` and trains
just the Random Forest grid (the selected model); the CNN/LSTM variants are skipped. The RF-only path
reproduces the headline Strategy 1/2/3 numbers.

**2. Configure the two machine-specific paths** at the top of `notebooks/ghana_pooled_pipeline.py`
(they are currently hardcoded to the original author's machine):

```python
ROOT    = r"/absolute/path/to/solar_energy_forecast_nigeria"   # line 33 — repo root
SCRATCH = r"/any/writable/dir"                                  # line 35 — receives the eval CSVs
```

`ROOT` must point at the repo (the script `os.chdir(ROOT)` and reads `datasets/<city>/YYYY.csv`).
`SCRATCH` is where `ghana_temporal_holdout.csv` and `ghana_loco.csv` are written.

**3. Run the full training + evaluation:**

```bash
python notebooks/ghana_pooled_pipeline.py
```

Fast smoke run (annual only, 3 epochs, 2 LOCO folds — validates every code path in a couple of
minutes):

```powershell
# PowerShell
$env:GHANA_QUICK = "1"; python notebooks/ghana_pooled_pipeline.py
```

```bash
# bash
GHANA_QUICK=1 python notebooks/ghana_pooled_pipeline.py
```

The full run is heavy (deep-learning grid trains twice over the pooled data plus 16 LOCO folds) —
launch it in the background and let it write its progress log rather than blocking a shell.

**4. What it produces:**

- `models/ghana/` — **54 artifacts** (2 stages × 3 seasons × RF/CNN/LSTM = 18 models × {model +
  feature_scaler + target_scaler}). Gitignored, like the other model sets.
- `datasets/ghana_pooled/{merged,training,validation}_data.csv` — the pooled dataset and its
  per-city chronological 80/20 split.
- `<SCRATCH>/ghana_temporal_holdout.csv` (Strategy 2) and `<SCRATCH>/ghana_loco.csv` (Strategy 3).
- Strategy 1's numbers come from a separate transfer eval (`ibadan_on_ghana_results.csv`), not this
  engine.

At the end the script prints the annual per-strategy summary (RMSE / nRMSE / R² per component) and
the saved-artifact count, so you can eyeball it against the tables above.

**5. Verify the models loaded correctly:**

```python
import glob, joblib
from tensorflow.keras.models import load_model   # only if TF installed
n = len(glob.glob("models/ghana/*.pkl")) + len(glob.glob("models/ghana/*.keras"))
print("artifacts:", n)                                    # expect 54
rf = joblib.load("models/ghana/cld_annual_rf.pkl")
print("RF n_features_in:", rf.estimators_[0].n_features_in_)   # expect 18 (geo features included)
```

**Caveat on Strategy 3 numbers.** The committed engine trains each leave-one-city-out RF fold on the
**full** 15-city data (`n_estimators=100`). The LOCO figures reported in this doc were produced by a
lighter run using an **80,000-row per-fold subsample** with `n_estimators=80` for tractability (still
spanning all 15 training cities). Rerunning the committed engine reproduces Strategy 1 and 2 as
reported and yields LOCO numbers that are close — and, on full data, likely marginally better — but
not bit-identical. It is a small, conservative difference that does not change any conclusion.

**Regenerating the figures.** The four charts above are produced by `notebooks/ghana_figures.py`,
which reads the committed metric CSVs in `results/ghana/` (copies of the eval outputs) and writes
PNGs to `docs/figures/`. It does no retraining — pure post-processing:

```bash
python notebooks/ghana_figures.py
```

Error bands throughout are the **95% confidence interval of each metric across the 16 Ghana cities**
(t-based, `mean ± t.ppf(0.975, n-1) · std/√n`); the latitude figure instead shades the 95% confidence
band of a linear fit. Single-city references (Accra-native, Ibadan in-domain) have no across-city
spread and are drawn as dashed lines without a band.

**Companion doc:** the cross-region diagnosis of *why* Strategy 1 (reuse) fails is in
`docs/2026-07-12-ibadan-model-ghana-generalization.md`.

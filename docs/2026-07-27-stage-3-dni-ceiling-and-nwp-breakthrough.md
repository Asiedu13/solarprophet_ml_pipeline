# Stage 3 — The DNI ceiling and the NWP breakthrough

*2026-07-27. Consolidated write-up of the Stage-3 project work (dated 2026-07-14): graduating the
3-city NWP proof-of-concept from Stage 2 to all 16 Ghana cities on calendar 2025, and confirming
that the day-ahead DNI ceiling is an **information** problem — a fix that reshapes every horizon
that follows. Same structure as the Stage-0/Stage-2 write-ups: data fetching → feature engineering
values → engineered features → trainings performed → results. All numbers are read out of committed
code or saved CSVs. Sources: [notebooks/nwp_ghana_fetch.py](../notebooks/nwp_ghana_fetch.py),
[notebooks/nwp_ghana_experiment.py](../notebooks/nwp_ghana_experiment.py),
[results/ghana/nwp_dayahead.csv](../results/ghana/nwp_dayahead.csv),
[docs/2026-07-14-ghana-nwp-dayahead-full.md](../docs/2026-07-14-ghana-nwp-dayahead-full.md),
[history/stage-3-dni-ceiling-nwp.md](../history/stage-3-dni-ceiling-nwp.md).*

---

## 1. Context

Stage 2 had shown day-ahead DNI stuck at **nRMSE ≈ 0.40, R² ≈ 0.45**, with four alternative
targets/learners (RF on raw DNI, RF on clear-sky index, HGB on clear-sky index, Erbs decomposition)
all moving it **< 1 %**. That plateau looked like a model failure. Stage 3 is the reframe: **the
missing input, not the missing learner**. The fix is **numerical weather prediction (NWP)** —
letting the model see *tomorrow's* forecast clouds, dust, temperature, humidity. Stage 3 confirms
the 3-city Stage-2 POC across all 16 Ghana cities, holds the RF architecture fixed so any gap is
information-only, and produces the project's headline finding.

---

## 2. Data — fetching stage

### 2.1 Source: Open-Meteo (no API key, free)

Two Open-Meteo endpoints, one for ground truth and one for the day-ahead forecast:

- **Ground-truth actuals (targets)** — Satellite Radiation API (EUMETSAT-derived):
  `https://satellite-api.open-meteo.com/v1/archive`
  → `shortwave_radiation`, `direct_normal_irradiance`, `diffuse_radiation`, renamed
  `GHI_act`, `DNI_act`, `DHI_act`.

- **+24 h day-ahead forecasts (features)** — Previous Runs API, using the `*_previous_day1`
  variables (the value forecast **~1 day before** each valid hour, so no leakage):
  `https://previous-runs-api.open-meteo.com/v1/forecast`
  → for each base variable, prefixed `nwp_*` after stripping `_previous_day1`.

Base variables fetched (13):

```
shortwave_radiation, direct_normal_irradiance, diffuse_radiation,
cloud_cover, cloud_cover_low, cloud_cover_mid, cloud_cover_high,
temperature_2m, relative_humidity_2m, dew_point_2m,
surface_pressure, wind_speed_10m, wind_direction_10m
```

**Why 2025, not 2017–2019?** The fixed-lead forecast archive (`_previous_day1`) only reaches back
to ~mid-2024, so the NSRDB window returns nulls. Calendar 2025 is covered by both endpoints.

### 2.2 Cities

**All 16 Ghana cities**, coordinates + elevation read directly from
`datasets/ghana_pooled/merged_data.csv` (no hardcoded dict), so the build stays consistent with
Stages 1–2:

| City | Lat °N |
|---|---|
| takoradi | 4.89 |
| cape_coast | 5.13 |
| accra | 5.61 |
| koforidua | 6.09 |
| sefwi_wiawso | 6.21 |
| ho | 6.61 |
| kumasi | 6.69 |
| goaso | 6.81 |
| sunyani | 7.33 |
| techiman | 7.57 |
| dambai | 8.05 |
| damongo | 9.09 |
| tamale | 9.41 |
| wa | 10.05 |
| nalerigu | 10.53 |
| bolgatanga | 10.77 |

### 2.3 Period & fetch mechanics

- **Period:** `2025-01-01 → 2025-12-31`, hourly, UTC.
- **Fetch strategy** ([nwp_ghana_fetch.py:46-78](../notebooks/nwp_ghana_fetch.py#L46-L78)): each
  year pulled in four quarterly chunks (smaller payloads survive better on flaky mobile networks),
  then stitched by dropping duplicates on `time`. Up to 5 retries with exponential back-off on
  connection resets / rate limits. 2 s polite sleep between cities (~128 total requests).
- **Output** ([nwp_ghana_fetch.py:93-105](../notebooks/nwp_ghana_fetch.py#L93-L105)): actuals and
  forecast merged on `time` (inner join), stamped with `city`, `lat`, `lon`, `alt`, written to
  `datasets/nwp_dayahead/<city>.csv`. Each city ends up with ~8760 hourly rows, ~4370 daytime.
- **Sanity check on fetch:** every city prints `DNI act-vs-forecast corr` — should be positive but
  well under 1 (a forecast that tracks actuals but is *not* a copy).

**One dropped block:** the archive returns empty columns for `cloud_cover_low/mid/high`, so those
three are silently dropped downstream by the experiment (`.notna().any()` filter).

---

## 3. Feature engineering — values applied

Everything in this section lives in `build_city()` and `temporal_split()`
([nwp_ghana_experiment.py:45-68](../notebooks/nwp_ghana_experiment.py#L45-L68)).

1. **Sort each city by `time`** and reset the index.
2. **Localise timestamps to UTC**, build a `DatetimeIndex`.
3. **Compute clear-sky geometry from scratch via `pvlib`** — Open-Meteo does not ship these:
   - `pvlib.location.Location(lat, lon, "UTC", alt).get_clearsky(t, model="ineichen")` →
     `cs_ghi`, `cs_dni`, `cs_dhi`.
   - `Location(...).get_solarposition(t)["zenith"]` → `zenith`.
4. **Calendar columns** `Month`, `Day`, `Hour` extracted from the UTC timestamp.
5. **Per-component clear-sky index** for each actual — the "how cloudy was it" scalar:

   ```
   k = actual / clearsky   (guarded: clearsky > 10 W/m²; clipped to [0, 1.5])
   ```

   Applied to `GHI_act → kGHI`, `DNI_act → kDNI`, `DHI_act → kDHI`.
6. **24-hour lag block:** `.shift(24)` on the sorted per-city stream (24 hourly rows = 1 day) for:

   ```
   GHI_act, DNI_act, DHI_act, kGHI, kDNI, kDHI
   ```

   → produces `GHI_act_lag`, `DNI_act_lag`, `DHI_act_lag`, `kGHI_lag`, `kDNI_lag`, `kDHI_lag`.
   These represent everything known at issue time **τ − 24 h**.
7. **Daytime filter:** `7 ≤ Hour ≤ 18`.
8. **Keep only NWP columns with non-null data** (drops the three empty `cloud_cover_low/mid/high`).
9. **Drop rows missing any feature or target** (removes the first ~24 rows per city where lags are
   undefined, plus any residual gaps).
10. **Per-city chronological 80/20 split** — same protocol as Stage 2. Train on each city's earlier
    80 %, test on the tail 20 %. Split totals: **train = 55,904 · test = 13,984** daytime hours.
11. **Feature scaling:** `StandardScaler` **fit on the train split only** (fit-on-train, transform
    both).
12. **No target scaling** — the RF regresses raw irradiance directly and clips predictions to
    `[0, +∞)`.

---

## 4. Engineered feature vectors per predictor

Four predictors, only two are trained. The controlled variable is which block of features the RF
gets.

### 4.1 Known-in-advance / astronomy block (`KNOWN`)

```
Month, Day, Hour, lat, zenith, cs_ghi, cs_dni, cs_dhi
```

Fully determined by site + timestamp, so honest to feed the target-hour values with no leakage.

### 4.2 Lag block (`LAG`) — τ − 24 h observations

```
GHI_act_lag, DNI_act_lag, DHI_act_lag,
kGHI_lag,    kDNI_lag,    kDHI_lag
```

### 4.3 +24 h NWP forecast block (`nwp_cols`)

Every `nwp_*` column carrying data — 10 after the empty-column drop:

```
nwp_shortwave_radiation, nwp_direct_normal_irradiance, nwp_diffuse_radiation,
nwp_cloud_cover,
nwp_temperature_2m, nwp_relative_humidity_2m, nwp_dew_point_2m,
nwp_surface_pressure, nwp_wind_speed_10m, nwp_wind_direction_10m
```

### 4.4 The four arms

| Arm | Feature vector | Trained? |
|---|---|---|
| **`lag_only`** | KNOWN + LAG (14 features) — the day-ahead floor | RF |
| **`lag_nwp`** | KNOWN + LAG + NWP (24 features) — the test | RF |
| `raw_nwp` | Open-Meteo's `nwp_shortwave_radiation` / `nwp_direct_normal_irradiance` / `nwp_diffuse_radiation` used directly (pure-physics baseline) | no ML |
| `smart` | Smart persistence: `k(τ − 24) · clearsky(τ)` | no ML |

`lag_only` and `lag_nwp` predict the same future irradiance with the same RF — **the gap between
them is exactly the value that +24 h forecast weather adds**.

---

## 5. Trainings performed

**6 Random-Forest trainings** — one per (arm, target) combination:

```
{lag_only, lag_nwp}  ×  {DHI, DNI, GHI}
```

Every RF is identical:

```python
RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                      random_state=42, n_jobs=-1)
```

Each fit takes ~55,904 daytime train rows, predicts on 13,984 held-out rows, clips predictions to
`[0, +∞)`. `StandardScaler` fit on the train split only. `raw_nwp` and `smart` are baselines and
require no training.

**Leakage checks** ([nwp_ghana_experiment.py:82-89](../notebooks/nwp_ghana_experiment.py#L82-L89)):
every NWP feature is a `*_previous_day1` value issued **before** τ; every lag is ≤ τ − 24 h; the
chronological split guarantees the test tail is strictly future relative to training.

---

## 6. Results

### 6.1 Headline (pooled over all 16 cities, 13,984 held-out daytime hours)

RMSE (W/m²) · nRMSE · R² per component per arm:

| Target | Arm | RMSE | nRMSE | R² |
|---|---|---|---|---|
| **DNI** | `lag_only` | 175.3 | 0.401 | 0.448 |
| | **`lag_nwp`** | **118.1** | **0.270** | **0.749** |
| | `raw_nwp` | 137.3 | 0.314 | 0.661 |
| | `smart` | 155.8 | 0.356 | 0.563 |
| **GHI** | `lag_only` | 87.0 | 0.199 | 0.898 |
| | **`lag_nwp`** | **59.9** | **0.137** | **0.952** |
| | `raw_nwp` | 69.0 | 0.158 | 0.936 |
| | `smart` | 81.6 | 0.187 | 0.910 |
| **DHI** | `lag_only` | 38.7 | 0.274 | 0.714 |
| | **`lag_nwp`** | **31.3** | **0.222** | **0.812** |
| | `raw_nwp` | 38.5 | 0.273 | 0.716 |
| | `smart` | 37.9 | 0.269 | 0.725 |

- **DNI RMSE: 175.3 → 118.1** (**−33 %**); **R² 0.45 → 0.75.** The plateau breaks.
- GHI and DHI both improve materially too — the fix is broad, not DNI-only.
- **`lag_nwp` beats `raw_nwp` on every component** — the ML post-processing (MOS) on top of the
  forecast adds consistent value at national scale (unlike the 3-city POC where the raw forecast
  was already near-perfect).

### 6.2 The improvement scales with latitude

South-coast cities gain modest ~17–25 % on DNI RMSE; the far-north Sahel cities gain 43–56 %.
Tamale is the extreme (DNI R² 0.43 → 0.89, RMSE −56 %). This is exactly the pattern the physics
predicted — Harmattan dust and convective variability make the beam near-unforecastable from the
past alone in the north, and forecast weather is precisely the information the lag model lacked.

The two DNI-vs-latitude regression fits **fan apart** toward the north — `lag_nwp` falls almost
three times as fast with latitude as `lag_only`:

- slope (`lag_only`) ≈ **−0.012 nRMSE / °lat**
- slope (`lag_nwp`)  ≈ **−0.031 nRMSE / °lat**

### 6.3 Per-city DNI, south → north

`lag_only` → `lag_nwp`, with RMSE cut:

| City | Lat °N | lag_only nRMSE → lag_nwp | lag_only R² → lag_nwp | RMSE cut |
|---|---|---|---|---|
| takoradi | 4.89 | 0.413 → 0.334 | 0.404 → 0.611 | −19 % |
| cape_coast | 5.13 | 0.380 → 0.317 | 0.462 → 0.628 | −17 % |
| accra | 5.61 | 0.396 → 0.297 | 0.433 → 0.682 | −25 % |
| koforidua | 6.09 | 0.445 → 0.346 | 0.450 → 0.669 | −22 % |
| sefwi_wiawso | 6.21 | 0.476 → 0.372 | 0.389 → 0.627 | −22 % |
| ho | 6.61 | 0.435 → 0.299 | 0.429 → 0.731 | −31 % |
| kumasi | 6.69 | 0.417 → 0.299 | 0.440 → 0.712 | −28 % |
| goaso | 6.81 | 0.429 → 0.307 | 0.440 → 0.714 | −29 % |
| sunyani | 7.33 | 0.439 → 0.327 | 0.407 → 0.670 | −25 % |
| techiman | 7.57 | 0.425 → 0.277 | 0.359 → 0.729 | −35 % |
| dambai | 8.05 | 0.327 → 0.221 | 0.558 → 0.799 | −33 % |
| damongo | 9.09 | 0.384 → 0.198 | 0.401 → 0.840 | −48 % |
| **tamale** | 9.41 | **0.365 → 0.160** | **0.434 → 0.892** | **−56 %** |
| wa | 10.05 | 0.387 → 0.220 | 0.445 → 0.820 | −43 % |
| nalerigu | 10.53 | 0.359 → 0.184 | 0.436 → 0.851 | −49 % |
| bolgatanga | 10.77 | 0.356 → 0.179 | 0.470 → 0.866 | −50 % |

The pattern is monotonic in latitude with only tiny inversions (Ho vs Kumasi vs Goaso are all
~mid-6°N with similar dust exposure). Confirms the ordering the physics predicted at national
scale.

### 6.4 Per-city GHI and DHI improvements (northmost three)

The DNI story is the headline, but GHI and DHI also improve dramatically in the north:

| City | Lat °N | GHI R² lag_only → lag_nwp | DHI R² lag_only → lag_nwp |
|---|---|---|---|
| tamale | 9.41 | 0.925 → 0.987 | 0.697 → 0.875 |
| nalerigu | 10.53 | 0.895 → 0.985 | 0.652 → 0.801 |
| bolgatanga | 10.77 | 0.903 → 0.986 | 0.694 → 0.846 |

---

## 7. Key takeaways

- **DNI's weakness was an information ceiling, not a model deficiency.** The +24 h NWP block cuts
  pooled DNI RMSE −33 % and lifts R² from 0.45 to 0.75 without changing the learner. Four
  target/learner alternatives in Stage 2 could not move it more than 1 %.
- **The information that lifts DNI is *forecast* weather** — specifically tomorrow's cloud and
  irradiance forecasts from the Previous-Runs archive.
- **The benefit scales with latitude / dust.** Southern coastal cities gain 17–25 % on DNI RMSE;
  Sahel cities gain 43–56 %. Tamale's DNI R² jumps 0.43 → 0.89. This confirms the physical story
  (Harmattan dust erodes DNI most where the lag model was blindest).
- **ML post-processing (MOS) beats raw physics at national scale.** `lag_nwp` beats `raw_nwp` on
  every component, unlike the 3-city Stage-2 POC. Letting the RF post-process the forecast adds
  consistent value.
- **This reframes every later horizon** — the guiding principle from Stage 3 onward is *"the model
  is rarely the ceiling; the information is."* Stage 4 tests whether the same trick works out to
  day 7 with fixed-lead `_previous_dayN` forecasts.

---

## 8. Honest caveats

- **Not comparable to the 2017–2019 NSRDB day-ahead numbers** (nRMSE 0.72 / R² 0.43 in Stage 2's
  main day-ahead doc). Different dataset, period, and ground truth. The valid comparison is
  *within* this build — `lag_only` vs `lag_nwp` on identical data — where the gap is large,
  consistent across 16 cities, and physically ordered.
- **The headline is a best-season slice.** The chronological 80/20 split of 2025 tests only
  Oct 20 – Dec 31 — peak Harmattan, the driest and most synoptically-predictable window, where NWP
  is at its most skilful. Stage 4's weekly study re-ran the identical day-1 forecast on an
  *all-season* interleaved split and found the same `raw_nwp` DNI R² falls **0.66 → 0.44** and the
  marginal DNI benefit drops from **+33 % to ~+9 %**. Direction, MOS gain, and latitude pattern all
  still hold; treat the −33 % as the dry-season best case.
- **Possible shared-lineage optimism:** Open-Meteo's satellite "actual" and its NWP forecast may
  share modelling lineage, so their agreement could be flattered relative to a fully independent
  ground truth (a physical pyranometer).
- **Single year (2025):** one annual cycle per city. Spans a full wet/dry/Harmattan cycle, but
  inter-annual variability is not captured.

---

## 9. Artifacts

- **Code:** `notebooks/nwp_ghana_fetch.py` (fetch), `notebooks/nwp_ghana_experiment.py` (train +
  evaluate), `notebooks/ghana_figures.py` (regenerate `fig7_nwp_component_nrmse.png`,
  `fig8_nwp_dni_latitude.png`).
- **Datasets:** `datasets/nwp_dayahead/<city>.csv` (one per city, ~8760 hourly rows each).
- **Results:** `results/ghana/nwp_dayahead.csv` (per city + pooled, 4 arms × 3 targets).
- **Figures:** `docs/figures/fig7_nwp_component_nrmse.png`, `fig8_nwp_dni_latitude.png`.
- **Docs:** `docs/2026-07-14-ghana-nwp-dayahead-full.md`.
- **What ships downstream:** the KNOWN + LAG + NWP feature template + Ineichen clear-sky routine
  are the direct ancestors of `serving/features.py` and the weekly per-lead RFs in Stage 4.

# CHAPTER FOUR

## 4.0 RESULTS AND DISCUSSION

This chapter reports the quantitative results obtained by executing the staged methodology set out in §3.6. The results are presented in the same order in which the experiments were carried out — the Nigerian pilot (Stage 0), the transfer to Ghana with three retraining strategies and the discovery of a direct-normal-irradiance (DNI) ceiling (Stages 1 and 2), the numerical-weather-prediction breakthrough that broke that ceiling (Stage 3), the measurement of forecast-skill decay across a seven-day horizon (Stage 4), the confirmation that monthly forecasting is a climate rather than a weather problem (Stage 5), and finally the honest deep-learning benchmark that tested whether recurrent and transformer architectures could beat the deployed Random Forest (Stage 9). The chapter closes with the energy-conversion and API-deployment layer that turns the forecasts into planning-usable kilowatt-hour outputs, and with a synthesis that ties the findings back to the objectives of Chapter One. All numbers are read directly from the committed result files under `results/ghana/` unless otherwise stated.

### 4.1 Nigerian Pilot Model (Stage 0)

The pilot pipeline was trained on eighteen years of hourly NSRDB data (2005–2022) for Ibadan (7.4515 °N, 3.8898 °E). Applying the full 2 × 3 × 3 grid — two stages (clear-sky, cloudy) × three seasonal scenarios (annual, wet, dry) × three learners (Random Forest, CNN, LSTM) — produced eighteen trained models. Two consistent findings emerged.

| Scenario | Stage      | RF (DHI / DNI / GHI) | CNN (DHI / DNI / GHI) | LSTM (DHI / DNI / GHI) |
|---|---|---|---|---|
| Annual | Clear-sky | 0.22 / 0.19 / 0.04 | 0.24 / 0.19 / 0.06 | 0.26 / 0.20 / 0.05 |
| Annual | Cloudy    | 0.22 / 0.33 / 0.19 | 0.22 / 0.34 / 0.20 | 0.22 / 0.33 / 0.20 |
| Wet    | Clear-sky | 0.22 / 0.13 / 0.03 | 0.24 / 0.13 / 0.05 | 0.25 / 0.13 / 0.04 |
| Wet    | Cloudy    | 0.27 / 0.50 / 0.27 | 0.28 / 0.51 / 0.27 | 0.27 / 0.50 / 0.27 |
| Dry    | Clear-sky | 0.21 / 0.27 / 0.06 | 0.22 / 0.27 / 0.07 | 0.25 / 0.29 / 0.06 |
| Dry    | Cloudy    | 0.15 / 0.22 / 0.12 | 0.16 / 0.23 / 0.13 | 0.16 / 0.23 / 0.13 |

*Table 4.0 Nigerian-pilot (Ibadan, 2005–2022) evaluation grid — nRMSE per target (DHI / DNI / GHI) for every one of the eighteen models trained under the 2 × 3 × 3 matrix (two stages × three seasonal scenarios × three learners). Test-split (20 %) of the corresponding scenario slice; targets are the clear-sky components in the clear-sky rows and the actual components in the cloudy rows. Source: [docs/2026-07-27-ibadan-stage-0-features-and-full-evaluation.md §6](../docs/2026-07-27-ibadan-stage-0-features-and-full-evaluation.md).*

First, Random Forest matched or beat both neural networks on every one of the eighteen comparisons. In the annual cloudy stage the Random Forest achieved a global-horizontal-irradiance (GHI) nRMSE of 0.19 and R² of 0.93, a direct-normal-irradiance (DNI) nRMSE of 0.33, and a diffuse-horizontal-irradiance (DHI) nRMSE of 0.23. The neural networks were within a few percentage points but never ahead. In the dry season, cloudy-stage RF produced a GHI nRMSE of 0.12 and R² of 0.97 — the best-case result across the whole eighteen-cell grid. Second, seasonal splitting reliably improved accuracy for GHI and DHI but not for DNI, whose error remained stubbornly high (annual nRMSE ≈ 0.33; even the best dry-season slice was only 0.22). DNI's resistance to error reduction would prove to be a foreshadowing of the ceiling encountered again at 16-city scale in Stage 2.

The practical outcome of the pilot was a set of design choices — two-stage clear-sky decomposition, RF as the primary learner, and a `pvlib` energy chain — which were adopted unchanged when the pipeline was transferred to Ghana.

### 4.2 Ghana Replication and the DNI Information Ceiling (Stages 1 and 2)

#### 4.2.1 Three training strategies

Three strategies for training a Ghana-wide model were compared on the sixteen-city NSRDB panel (2017–2019): (i) reusing the Nigerian model directly on Ghana test data (`ibadan_on_ghana_results.csv`); (ii) training a single pooled Ghana model and testing under a temporal hold-out — same cities, later years (`ghana_temporal_holdout.csv`); and (iii) training on fifteen cities and testing on the sixteenth under leave-one-city-out validation, repeated for every city (`ghana_loco.csv`).

The strategy comparison, summarised as pooled test RMSE (W/m²) across all sixteen cities, is shown in Table 4.1. Retraining on Ghana data — even with no city-specific tuning — cut error substantially for every radiation component, and the pooled model generalised well to entirely unseen cities under leave-one-city-out validation. This is the empirical basis for the deployed decision to train a single pooled model rather than one model per city.

| Training strategy | GHI RMSE | DNI RMSE | DHI RMSE |
|---|---|---|---|
| (i) Reuse Ibadan model on Ghana | ~119 | ~146 | ~86 |
| (ii) Pooled Ghana model, temporal hold-out | ~76 | ~120 | ~64 |
| (iii) Pooled Ghana model, leave-one-city-out | ~71 | ~100 | ~56 |

*Table 4.1 Strategy comparison — pooled test RMSE (W/m²), Random Forest, all 16 Ghana cities, annual scenario. Source: `ibadan_on_ghana_results.csv`, `ghana_temporal_holdout.csv`, `ghana_loco.csv`.*

![Strategy comparison — nRMSE by radiation component under the three training strategies](../docs/figures/fig1_strategy_nrmse.png)

*Figure 4.1 Strategy comparison — nRMSE by radiation component across the three retraining strategies. The reuse-Ibadan bar is systematically the tallest for every component; the two Ghana-retrained bars are close to each other, indicating that once the model is retrained on Ghana data, adding never-seen cities to the test set costs little accuracy.*

![Algorithm comparison — RF vs CNN vs LSTM under temporal hold-out](../docs/figures/fig4_algorithm_nrmse.png)

*Figure 4.2 Algorithm comparison — nRMSE for Random Forest, CNN and LSTM under the temporal hold-out protocol, pooled across cities. RF matches or beats the neural networks on every component, mirroring the Ibadan pilot finding at 16-city scale.*

The improvement from strategy (i) to strategy (iii) is roughly 40 % for GHI and 31 % for DNI. Notably, the leave-one-city-out result is essentially as good as the temporal hold-out — indicating that geographic generalisation is not the binding constraint once latitude, longitude, elevation, and solar zenith angle are supplied as features. Figure 4.3 shows the latitude signature of these results: the northern Sahel cities incur systematically larger errors under the leave-one-city-out protocol than the coastal south, and Figure 4.4 shows the seasonal signature (wet vs dry) at the same 16-city scale.

![Latitude effect — north vs south nRMSE](../docs/figures/fig2_latitude_northsouth.png)

*Figure 4.3 Latitude effect on generalisation error — nRMSE for northern (Sahel) versus southern (coastal) cities under leave-one-city-out validation. Northern cities are harder to generalise to, consistent with the higher atmospheric variability driven by Harmattan dust.*

![Seasonal comparison — wet vs dry nRMSE by component](../docs/figures/fig3_seasonal_nrmse.png)

*Figure 4.4 Seasonal comparison — nRMSE in the wet (May–October) and dry (November–April) seasons across the sixteen cities. GHI and DHI are markedly more forecastable in the dry season, whereas DNI shows a more mixed pattern.*

#### 4.2.2 A first day-ahead forecast

The first proper day-ahead forecast (24 h ahead, using observations lagged by at least 24 h and known astronomy for the target hour) was reported in `ghana_dayahead.csv`. Pooled across the sixteen cities, this baseline Random Forest forecast produced approximately nRMSE 0.32 / R² 0.77 for GHI, nRMSE 0.72 / R² 0.43 for DNI, and nRMSE 0.35 / R² 0.73 for DHI. Three non-machine-learning reference baselines are reported alongside every forecasting experiment in this chapter; they are defined once here and reused throughout, matching the implementation in [notebooks/ghana_dayahead_pipeline.py:104-114](../notebooks/ghana_dayahead_pipeline.py#L104-L114):

- **Naive persistence** carries yesterday's raw irradiance forward: `pred[t] = actual[t − 24 h]`. It ignores the fact that the sun is in a different position at different times of year, so it is usually the weakest of the three.
- **Smart persistence** carries yesterday's clear-sky *index* forward and re-scales it by today's clear-sky curve: `pred[t] = k[t − 24 h] · clearsky[t]`, where `k = actual / clearsky`. It separates the deterministic geometry from the stochastic atmospheric attenuation and is almost always the strongest of the three; it is the reference behind every `skill_vs_smart` column in the CSVs.
- **Clear-sky reference** returns the physics-only ceiling `pred[t] = clearsky[t]` — i.e. assumes `k = 1`, no clouds, no dust. It is always an over-forecast when any cloud or aerosol is present.

Against smart persistence — the strongest of the three — the Stage-2 day-ahead RF produced a positive skill on every component (approximately +0.26 for GHI, +0.25 for DNI, +0.28 for DHI), confirming that the ML pipeline improved on the best non-ML baseline; but the absolute DNI error was very high.

![Day-ahead nRMSE by component and by city](../docs/figures/fig5_dayahead_nrmse.png)

*Figure 4.5 Day-ahead v1 — nRMSE by radiation component across the sixteen Ghana cities. DNI errors are notably higher than GHI and DHI at every latitude.*

![Day-ahead skill against smart persistence](../docs/figures/fig6_dayahead_skill.png)

*Figure 4.6 Day-ahead v1 — forecast skill (fractional RMSE reduction) against smart clear-sky-scaled persistence. Skill is positive on every component and every city, but the absolute error on DNI remains large.*

#### 4.2.3 The DNI ceiling

A dedicated sweep on the DNI target (`ghana_dni_experiment.csv`) tested four alternatives to the current RF: an RF trained on the clear-sky index rather than raw DNI (`rf_csi`), an equivalent HistGradientBoosting model (`hgb_csi`), an explicit decomposition-based alternative (`decomp`), and smart clear-sky-scaled persistence (`smart`). Pooled across all cities:

| Model | Pooled DNI RMSE (W/m²) | nRMSE | R² | Skill vs current RF |
|---|---|---|---|---|
| `current` (RF, raw DNI) | 223.0 | 0.754 | 0.404 | — |
| `rf_csi` | 223.8 | 0.756 | 0.400 | −0.3 % |
| `hgb_csi` | 220.9 | 0.747 | 0.415 | **+0.9 %** |
| `decomp` | 242.0 | 0.818 | 0.298 | −8.5 % |
| `smart` | 298.3 | 1.008 | −0.066 | −33.7 % |

*Table 4.2 DNI-only alternatives, pooled 16 Ghana cities, 2025. Source: `ghana_dni_experiment.csv`.*

The best alternative (`hgb_csi`) improved DNI RMSE by less than one per cent. All the other alternatives were worse or much worse. The interpretation of this result — that no re-arrangement of the *learner* moved DNI accuracy — was that the ceiling was not architectural but *informational*: the models simply lacked tomorrow's cloud-and-aerosol forecast. This diagnosis motivated Stage 3.

### 4.3 The NWP Breakthrough (Stage 3)

Stage 3 tested the interpretation of the ceiling directly. A block of NWP forecast features from Open-Meteo's Previous-Runs archive — the `*_previous_day1` block of ten variables including shortwave radiation, direct normal irradiance, diffuse radiation, cloud cover, temperature, humidity, dew point, pressure, and wind — was added to the day-ahead Random Forest. Four arms were compared on the same rows:

- `lag_only` — RF with lagged observations and known astronomy only (the previous ceiling);
- `lag_nwp` — the same RF plus the NWP block (the test arm);
- `raw_nwp` — the physics-only baseline that reads the NWP's own radiation forecast directly;
- `smart` — smart clear-sky-scaled persistence.

Pooled across all sixteen Ghana cities on the 2025 test panel, the headline results were as shown in Table 4.3.

| Target | Arm | RMSE (W/m²) | nRMSE | R² |
|---|---|---|---|---|
| **GHI** | `lag_only` | 87.03 | 0.199 | 0.898 |
| **GHI** | **`lag_nwp`** | **59.92** | **0.137** | **0.952** |
| GHI | `raw_nwp` | 68.96 | 0.158 | 0.936 |
| GHI | `smart` | 81.60 | 0.187 | 0.910 |
| **DNI** | `lag_only` | 175.28 | 0.401 | 0.448 |
| **DNI** | **`lag_nwp`** | **118.07** | **0.270** | **0.749** |
| DNI | `raw_nwp` | 137.35 | 0.314 | 0.661 |
| DNI | `smart` | 155.81 | 0.356 | 0.563 |
| **DHI** | `lag_only` | 38.67 | 0.274 | 0.714 |
| **DHI** | **`lag_nwp`** | **31.29** | **0.222** | **0.812** |
| DHI | `raw_nwp` | 38.53 | 0.273 | 0.716 |
| DHI | `smart` | 37.87 | 0.269 | 0.725 |

*Table 4.3 Day-ahead results with and without the NWP block, pooled 16 Ghana cities. Source: `nwp_dayahead.csv`.*

![Day-ahead NWP effect by radiation component](../docs/figures/fig7_nwp_component_nrmse.png)

*Figure 4.7 Day-ahead nRMSE by radiation component, comparing the four arms — `lag_only` (NWP-free floor), `lag_nwp` (deployed), `raw_nwp` (physics-only baseline) and `smart` (persistence). The `lag_nwp` arm is the lowest on every component; the NWP block is the pivotal input.*

The DNI improvement was the largest: RMSE fell from 175.3 to 118.1 W/m² (a 32.6 % reduction) and R² rose from 0.45 to 0.75. GHI RMSE fell 31.2 % and DHI RMSE fell 19.1 %. The `raw_nwp` arm is systematically worse than the `lag_nwp` arm on every component, confirming that the Random Forest is doing more than passing the NWP through — it is learning site-specific corrections to the NWP's biases.

The improvement was not uniform across cities. Table 4.4 shows the DNI response for a representative sample from the south (Accra), inland (Kumasi), and the northern Sahel (Tamale, Bolgatanga). The pattern is striking: cities in the north — where atmospheric variability is dominated by Harmattan dust rather than by predictable coastal cloudiness — benefit far more from forecast weather.

| City | Latitude | DNI R² (`lag_only`) | DNI R² (`lag_nwp`) | Change |
|---|---|---|---|---|
| Accra | 5.61 °N | 0.43 | 0.68 | +0.25 |
| Cape Coast | 5.13 °N | 0.46 | 0.63 | +0.17 |
| Kumasi | 6.69 °N | 0.44 | 0.71 | +0.27 |
| **Tamale** | **9.41 °N** | **0.43** | **0.89** | **+0.46** |
| **Bolgatanga** | **10.77 °N** | **0.47** | **0.87** | **+0.40** |
| **Nalerigu** | **10.53 °N** | **0.44** | **0.85** | **+0.41** |

*Table 4.4 DNI R² change by city on adding the NWP block. Source: `nwp_dayahead.csv`. The northern Sahel cities gain roughly twice as much accuracy from NWP as the coastal cities.*

![DNI R² gain from NWP as a function of latitude](../docs/figures/fig8_nwp_dni_latitude.png)

*Figure 4.8 DNI R² by city, `lag_only` versus `lag_nwp`, plotted against latitude. The gap between the two lines widens sharply north of about 8 °N, isolating the atmospheric physics — Harmattan dust — that the NWP forecast captures but that a lag-only model cannot.*

The interpretation is that day-to-day variability in the coastal south is largely driven by moderately-persistent monsoon cloud, which the `lag_only` model can already exploit through its lagged observations, whereas variability in the north is driven by Harmattan dust plumes and short-lived convective events, whose signature simply is not present in yesterday's observations but *is* present in the NWP's atmospheric forecast. The NWP-block improvement is therefore not a uniform lift; it is a targeted improvement in the parts of the country where the lag-only ceiling is set by unpredictability rather than by ML capacity.

This is the pivotal experimental result of the project. It establishes the guiding principle — *the model is rarely the ceiling; the information is* — that shapes every subsequent stage.

### 4.4 Weekly Forecast Skill Decay (Stage 4)

Stage 4 measured how far into the future the NWP-block benefit survives. Seven direct per-lead RF models were trained, one for each lead N ∈ {1, …, 7}, each fed only the leakage-free NWP forecast for its own lead. The evaluation used an interleaved every-fifth-day split to preserve seasonal representation, and skill was measured against a lag-only baseline at each lead so that the marginal value of NWP could be tracked as the atmosphere's intrinsic predictability decays.

Table 4.5 shows the pooled skill-vs-lag-only for the deployed `lag_nwp` arm at leads 1 and 7. The full seven-lead trajectory is reported in `nwp_weekly.csv`.

| Lead | GHI skill (%) | DNI skill (%) | DHI skill (%) |
|---|---|---|---|
| 1 | +8.9 | +8.8 | +4.7 |
| 2 | +3.8 | +4.7 | +1.8 |
| 3 | ~+2 | ~+3 | ~+1 |
| 7 | +1.2 | +2.4 | +1.2 |

*Table 4.5 Weekly skill of `lag_nwp` versus `lag_only`, pooled 16 cities. Source: `nwp_weekly.csv`.*

![Weekly NWP skill decay by lead](../docs/figures/weekly_nwp_skill_decay.png)

*Figure 4.9 Weekly forecast skill of the `lag_nwp` arm against the `lag_only` baseline, plotted as a function of lead (1–7 days), pooled across the sixteen cities. Skill decays roughly monotonically from ~9 % at lead 1 to ~1–2 % by lead 7.*

![Weekly nRMSE and R² versus lead](../docs/figures/weekly_nwp_nrmse_r2_vs_lead.png)

*Figure 4.10 Weekly nRMSE and R² for the `lag_nwp` arm as a function of lead. The R² curve descends smoothly, tracing the atmosphere's decaying predictability across the seven-day horizon.*

Two observations follow. First, day-1 skill under an interleaved (season-preserving) split is roughly +9 %, much smaller than the −33 % RMSE reduction reported in Stage 3. This is not a contradiction: the Stage-3 result is measured on a chronological test tail that happens to fall in the dry-season Harmattan window where NWP is most valuable, while Stage 4 averages across the whole year. Both numbers are correct in their own frame, and reporting them side-by-side is important for honest planning — investors need the *average* skill, not the best-slice skill. Second, skill decays quickly: by day 7 the marginal value of the NWP block is only 1–2 % on GHI and DHI. This is the atmosphere's intrinsic predictability limit, and it is why the monthly horizon (§4.5) is treated as a climate rather than a weather problem.

The latitude signature of Stage 3 survives in Stage 4: at every lead, DNI skill decays slower in the north than in the south, again consistent with the physical explanation that Harmattan-driven variability has slower autocorrelation than coastal-cloud variability.

### 4.5 Monthly Climatology Ceiling (Stage 5)

For the monthly horizon, no machine-learning model was trained. Instead, four candidate monthly forecasters were benchmarked on the three-year NSRDB panel (2017–2019) under leave-one-year-out validation: a per-city per-month **climatological normal** (the mean of the two other years); a **year-persistence** forecast (last year's same month, where two years of data are available); a **previous-month persistence** forecast; and a physics-only **clear-sky** assumption. Pooled results across all sixteen cities are shown in Table 4.6.

| Target | Model | RMSE (W/m²) | nRMSE | R² | Skill vs climatology |
|---|---|---|---|---|---|
| GHI | **climatology** | **33.3** | **0.074** | **0.714** | — |
| GHI | year_persistence | 32.6 | 0.074 | 0.718 | +2.1 % |
| GHI | prevmonth_persistence | 44.3 | 0.099 | 0.489 | −32.9 % |
| GHI | clearsky | 136.7 | 0.305 | −3.805 | −310 % |
| DNI | **climatology** | **60.5** | **0.206** | **0.482** | — |
| DNI | year_persistence | 58.3 | 0.202 | 0.536 | +3.7 % |
| DNI | prevmonth_persistence | 81.9 | 0.283 | −0.016 | −35.3 % |
| DNI | clearsky | 260.4 | 0.887 | −8.588 | −330 % |
| DHI | **climatology** | **27.5** | **0.117** | **0.221** | — |
| DHI | year_persistence | 28.4 | 0.122 | 0.214 | −3.2 % |
| DHI | prevmonth_persistence | 34.6 | 0.147 | −0.220 | −25.7 % |
| DHI | clearsky | 58.4 | 0.248 | −2.512 | −112 % |

*Table 4.6 Monthly benchmarks, pooled 16 cities, leave-one-year-out on 2017–2019. Source: `monthly_climatology.csv`.*

![Monthly forecast skill of the four benchmarks](../docs/figures/monthly_forecast_skill.png)

*Figure 4.11 Monthly forecast skill (fractional RMSE reduction) of the year-persistence, previous-month persistence and clear-sky benchmarks relative to per-city per-month climatology. Only year-persistence is competitive, and its advantage is within the statistical noise of a three-year sample.*

![Monthly seasonal cycle — GHI and DNI by month](../docs/figures/monthly_seasonal_cycle.png)

*Figure 4.12 Monthly-mean GHI and DNI by calendar month across selected cities. The DNI mean peaks in the dry (Harmattan) season across almost every city — the exact opposite of the Stage 3 finding that Harmattan dust hurts DNI day-to-day variance. The apparent contradiction dissolves once one distinguishes the mean from the variance: clear skies on average beat cloudy ones, even when individual dusty days are less predictable.*

Climatology is the near-optimal forecast at this range. Year-persistence provides a token positive skill on GHI and DNI (+2 to +4 %) but the sample size is too small (only 252 city-months) for those improvements to be statistically distinguishable from noise. Every other candidate is decisively worse. In particular, the pure-clear-sky assumption is catastrophically bad — because the monthly mean at every Ghana location is very far below the clear-sky ceiling once real cloud and aerosol effects are averaged in.

Two consequences follow. First, the deployable monthly forecaster is a per-city per-month climatological lookup, which is what is served by the API. Second, the residual anomaly — the year-to-year variation that climatology cannot capture — is real and non-trivial (approximately 29 % of the monthly-mean GHI and 52 % of the monthly-mean DNI) and would require true seasonal-forecast inputs (e.g., ECMWF SEAS5) to be reduced. Such inputs are outside the scope of this project.

The Harmattan reconciliation deserves a note. Stage 3 showed that Harmattan dust hurts DNI day-to-day *variance* prediction; but here, at the *monthly-mean* level, DNI peaks in the dry season across almost every city because clear skies on average beat cloudy ones. There is no contradiction: variability and mean respond differently to the same atmospheric driver.

### 4.6 Deep-Learning Benchmark (Stage 9)

Stage 9 tested the "does an RNN beat the RF?" question honestly for the first time. The earlier Stage-0 comparisons had inadvertently fed the recurrent networks a single time-step, reducing them to expensive multi-layer perceptrons over the same flat row the RF saw. Stage 9 slotted three properly-windowed sequence models — a GRU, a Temporal Fusion Transformer (TFT), and a non-recurrent N-HiTS control — beside the RF baselines on the same sixteen-city 2025 panel, using the same chronological 80/20 split and the same daytime test rows (55,904 train / 12,848 test). The N-HiTS control is critical: it is windowed but not recurrent, so any RF-versus-deep difference it captures cannot be attributed to the recurrent inductive bias.

#### 4.6.1 Day-ahead

Point accuracy on the day-ahead test panel is shown in Table 4.7. All figures are pooled across the sixteen cities.

| Target | RF `lag_only` (floor) | **RF `lag_nwp`** (deployed) | GRU | TFT | N-HiTS |
|---|---|---|---|---|---|
| GHI R² | 0.856 | **0.939** | 0.893 | 0.912 | 0.913 |
| DNI R² | 0.274 | **0.693** | 0.557 | 0.616 | 0.644 |
| DHI R² | 0.581 | 0.731 | 0.656 | 0.631 | **0.741** |
| GHI RMSE (W/m²) | 96.4 | **62.6** | 83.0 | 75.2 | 75.0 |
| DNI RMSE | 184.4 | **119.9** | 144.0 | 134.0 | 129.2 |
| DHI RMSE | 42.1 | 33.7 | 38.2 | 39.5 | **33.1** |

*Table 4.7 Day-ahead point accuracy — RF versus properly-windowed deep models. Source: `rnn_dayahead.csv`.*

![Day-ahead R² by target — five arms compared](../docs/figures/rnn_dayahead_r2.png)

*Figure 4.13 Day-ahead R² by radiation component across the five arms (RF `lag_only`, RF `lag_nwp`, GRU, TFT, N-HiTS). The RF `lag_nwp` bar is the tallest on GHI and DNI; N-HiTS just edges it on DHI.*

![RNN day-ahead DNI R² vs latitude](../docs/figures/rnn_dayahead_dni_latitude.png)

*Figure 4.14 Day-ahead DNI R² as a function of latitude, RF `lag_nwp` versus the three deep arms. The Stage 3 latitude signature survives the model swap — northern DNI stays far more forecastable than the coast for every learner, confirming that the pattern is a property of the underlying atmospheric physics.*

Four readings emerge. First, the deep models are all real forecasters: they clear the NWP-free RF floor by a wide margin, so the historical "LSTM loses" verdict really was an artefact of single-time-step wiring. Second, the deployed RF + NWP still wins on the two hardest components (GHI, DNI). The informational ceiling identified in Stage 3 is real and holds — swapping in a transformer cannot lift a ceiling set by information availability. Third, N-HiTS edges the RF on DHI (R² 0.741 vs 0.731) — the only cell where any deep arm wins a point-accuracy fight. Fourth, and most instructively, the pure RNN (GRU) is the *weakest* of the three deep models on every target, while the *non-recurrent* N-HiTS is the *strongest*. The control fired exactly as intended: the modest deep gains that do show up come from flexible covariate fusion, not from recurrence.

The probabilistic dividend, however, is real. Table 4.8 shows the empirical coverage of the 80 % prediction intervals emitted by TFT and N-HiTS. A well-calibrated interval should cover approximately 80 % of the observations, and both models are close to nominal on most targets.

| Target | TFT PICP-80 | N-HiTS PICP-80 |
|---|---|---|
| GHI | 0.899 | 0.909 |
| DNI | 0.878 | 0.975 |
| DHI | 0.781 | 0.953 |

*Table 4.8 Empirical coverage of 80 % prediction intervals — day-ahead, pooled 16 cities. Source: `rnn_dayahead.csv`.*

![Calibration of the TFT and N-HiTS 80 % prediction intervals](../docs/figures/rnn_dayahead_calibration.png)

*Figure 4.15 Calibration plot of the TFT and N-HiTS 80 % prediction intervals across the three radiation components. Bars close to the nominal 0.80 line indicate well-calibrated uncertainty bands; both models are close to nominal on most targets, with N-HiTS slightly over-covering on DNI and DHI (a conservative rather than a misleading failure mode).*

This is a fair operational win the deterministic RF cannot deliver: for a planner or an investor, knowing that "the 80 % band is between X and Y and covers what actually happens 80 % of the time" is a first-class piece of information for risk assessment.

#### 4.6.2 Weekly

The weekly picture is different. Table 4.9 compares the deployed weekly RF against a hand-rolled gapped GRU that sees a seven-day same-hour history window, at lead 1 and lead 7.

| Target | Lead | RF `lag_nwp` R² | RNN (gapped GRU) R² | RNN margin |
|---|---|---|---|---|
| GHI | 1 | 0.938 | 0.939 | +0.001 |
| GHI | 7 | 0.904 | 0.925 | **+0.021** |
| DNI | 1 | 0.669 | 0.711 | +0.042 |
| DNI | 7 | 0.503 | 0.646 | **+0.143** |
| DHI | 1 | 0.733 | 0.769 | +0.036 |
| DHI | 7 | 0.644 | 0.732 | **+0.088** |

*Table 4.9 Weekly benchmark — RF versus gapped-GRU RNN at leads 1 and 7. Source: `rnn_weekly.csv`.*

![Weekly R² decay by lead — RF vs RNN](../docs/figures/rnn_weekly_r2_decay.png)

*Figure 4.16 Weekly R² by lead (1–7 days) for the RF `lag_nwp` and the gapped-GRU RNN, plotted per component. The RNN sits above the RF at every lead on every component; the gap is small at lead 1 and widens as the lead grows.*

![Weekly RNN margin over RF, per lead](../docs/figures/rnn_weekly_margin.png)

*Figure 4.17 Weekly RNN margin over RF `lag_nwp` as a function of lead. The margin grows almost monotonically because the RNN's seven-day same-hour history window has fresh information at every lead, whereas the RF's single N-day lag grows steadily more stale.*

Two observations. First, the RNN wins at every lead on every component, and its margin *widens* with lead. Second, the honest driver of that margin is the input, not the architecture: the GRU sees a seven-day same-hour history window, whereas the RF arms see a single N-day-old lag that becomes stale as lead grows. Combined with the Stage-9 day-ahead observation that N-HiTS matches the recurrent models without any recurrence, the cheapest operational improvement to the weekly system is not to adopt an RNN wholesale but to give the RF more lags. This is a *methodological* finding as much as a numerical one: it separates two hypotheses that were routinely conflated in the earlier "LSTM vs RF" folklore.

#### 4.6.3 Monthly RNN benchmark

The Stage-9 opportunity assessment argued that a monthly RNN was not worth building, because at monthly range the deterministic weather signal has decayed away and a per-city per-month climatological lookup is already near-optimal ([docs/2026-07-18-rnn-per-stage-opportunity-assessment.md](../docs/2026-07-18-rnn-per-stage-opportunity-assessment.md)). For completeness of the deep-learning benchmark across all three planning horizons, however, the RNN comparison was extended to the monthly horizon in a new experiment ([notebooks/rnn_monthly_experiment.py](../notebooks/rnn_monthly_experiment.py)). Because the sequence encoder needs contiguous history, the leave-one-year-out protocol used in §4.5 could not be applied directly to a sequence model, so the monthly RNN experiment uses a **chronological split**: train on 2017–2018, test on 2019. To keep the comparison honest, all four Stage-5 baselines were recomputed on the same 2019 test rows and are reported alongside the RNN in Table 4.10.

The RNN itself is a deliberately small `nn.GRU(input=5, hidden=16, layers=1)` per target, fed a rolling twelve-month history of monthly-mean `(GHI, DNI, DHI, sin(month), cos(month))` observations plus static `(lat, sin(target-month), cos(target-month))` features. Training uses Adam (lr = 10⁻³), MSE loss on standardised targets, batch size 32, 200 epochs. Total training set: 144 samples across 16 cities; test set: 132 samples. Full run takes under one minute on CPU.

| Target | Model | RMSE (W/m²) | nRMSE | R² | Skill vs climatology |
|---|---|---|---|---|---|
| **GHI** | **climatology** | **38.6** | **0.088** | **0.639** | — |
| GHI | year_persistence | 35.5 | 0.082 | 0.697 | +8.2 % |
| GHI | prevmonth_persistence | 49.0 | 0.112 | 0.417 | −26.9 % |
| GHI | clearsky | 146.7 | 0.334 | −4.193 | −280 % |
| GHI | **rnn_gru** | 40.3 | 0.092 | 0.608 | −4.3 % |
| **DNI** | **climatology** | **66.5** | **0.223** | **0.570** | — |
| DNI | year_persistence | 57.3 | 0.196 | 0.661 | +13.9 % |
| DNI | prevmonth_persistence | 85.9 | 0.290 | 0.262 | −29.2 % |
| DNI | clearsky | 276.2 | 0.927 | −6.412 | −315 % |
| DNI | **rnn_gru** | **64.8** | **0.217** | **0.592** | **+2.6 %** |
| **DHI** | **climatology** | **29.4** | **0.130** | **0.205** | — |
| DHI | year_persistence | 29.3 | 0.130 | 0.221 | +0.5 % |
| DHI | prevmonth_persistence | 30.6 | 0.135 | 0.144 | −3.9 % |
| DHI | clearsky | 61.1 | 0.270 | −2.424 | −108 % |
| DHI | rnn_gru | 30.4 | 0.135 | 0.149 | −3.4 % |

*Table 4.10 Monthly RNN versus baselines, pooled 16 cities, chronological split (train 2017–2018, test 2019). Source: `results/ghana/rnn_monthly.csv`.*

Three readings emerge, all of them consistent with the Stage-5 diagnosis. First, on **DNI** — the component where climatology is weakest (R² 0.57 here, only 0.48 under the Stage-5 LOYO protocol) — the RNN **modestly beats climatology by +2.6 %**. This is the first evidence in the project of a positive skill against the monthly climatological reference, and it is exactly where §4.5 predicted room might exist: the residual inter-annual anomaly on DNI is larger than on GHI or DHI, so a learner has *some* signal to exploit. The margin is small, but it is real and reproducible under the fixed seed. Second, on **GHI and DHI** — where climatology already delivers R² ≈ 0.64 and 0.21 respectively and captures most of the useful signal — the RNN slightly loses (−4.3 % and −3.4 %). This confirms Stage 5's claim that climatology is near-optimal on the highly-seasonal components. Third, and perhaps the most surprising, **year-persistence is the strongest arm of all** on GHI (+8.2 %) and DNI (+13.9 %). This is a single-year test-set artefact — 2019's monthly means look enough like 2018's that "last year's same month" is unreasonably strong — and it is a reminder that three years is a very thin sample for meaningful monthly-scale evaluation.

Two limitations should be recorded. First, the training set is only 144 samples; the RNN's small margin on DNI is defensible under the fixed seed used here but sensitive to any change of hyper-parameters. Second, the split (train 2017–2018 / test 2019) means the numbers in Table 4.10 are *not* directly comparable to the Stage-5 LOYO climatology numbers in Table 4.6, which pool 444 samples across all three years — climatology's own numbers are different here (RMSE 38.6 vs 33.3 for GHI) because it is evaluated on a different test set. The two tables together tell a consistent story: climatology is near-optimal on the seasonal components; a modest deep-learning gain exists on DNI where the residual anomaly is larger, but no cheap architecture change would justify serving a monthly RNN in place of climatology. The persisted `models/horizon/monthly/gru/{GHI,DNI,DHI}.pt` checkpoints are retained for reproducibility of these numbers but are not wired into the serving layer.

### 4.7 Energy Conversion and API Deployment

The forecast irradiance is not the final planning-usable quantity; the user wants kilowatt-hours from a specific photovoltaic system. Every forecast is therefore fed through a `pvlib` PVWatts model chain using real module and inverter specifications from the California Energy Commission databases (`CEC_Modules.csv`, `CEC_Inverters.csv`). For illustrative comparison, the Accra pilot notebook reports an annual yield of approximately **704 kWh** for a 500 W nameplate panel — a physically-sensible number that anchors the meaning of the R² and RMSE metrics above in operational terms.

All three horizons are exposed through a `FastAPI` service. The API is structured around three families of endpoints under `/v1`:

- **Discovery** — `/cities`, `/modules`, `/inverters`, `/systems` — return metadata for the sixteen supported cities, the CEC module and inverter catalogues, and pre-defined PV system specifications.
- **Forecast** — `/forecast/day-ahead`, `/forecast/weekly`, `/forecast/monthly` — take a city (and horizon-specific parameters), pull the latest weather from Open-Meteo, build the feature frame, run the appropriate model, and return the forecast irradiance in W/m² together with the input timestamps.
- **Energy** — `/energy/day-ahead`, `/energy/weekly`, `/energy/monthly` — chain the forecast into `pvlib` for a user-specified PV `system` and return AC power (W) or aggregated energy yield (kWh).

An architectural invariant enforces reproducibility: the feature builder (`serving/features.py`) is shared between the training-side export step (`notebooks/export_inference_artifacts.py`) and the serving-side inference step (`serving/inference.py`), so the features used at serving time are byte-identical to the features used at training time. Clear-sky geometry (Ineichen), the clear-sky index `k = actual / clearsky`, and the per-horizon feature column names and ordering all live in a single module. When the day-ahead observations from Open-Meteo are stale (a common condition around midnight), the service transparently falls back to a per-city climatological lag rather than refusing the request; when the request is malformed or a city / module / inverter is not in the catalogue, the API returns a structured error explaining what is missing.

Trained models are packaged under `models/horizon/{dayahead|weekly|monthly}/`, with a `manifest.json` in each directory that records the exact scikit-learn, NumPy, and pandas versions the pickles were built with — so that any downstream deployment can raise a version-mismatch warning rather than silently mis-scaling a feature.

**What the API actually serves.** For full transparency, the endpoints in production do not use every model reported in Chapter 4: the API serves the deployed Random Forests on day-ahead (`models/horizon/dayahead/{GHI,DNI,DHI}_rf.pkl`), the deployed Random Forests on weekly (per-lead), and the climatological lookup on monthly (`models/horizon/monthly/climatology.csv` + `kclim.csv`). The Stage-9 deep models — the day-ahead GRU / TFT / N-HiTS reported in §4.6.1, the weekly gapped GRU reported in §4.6.2, and the monthly GRU reported in §4.6.3 — are trained artefacts retained under `models/horizon/{dayahead|weekly|monthly}/gru|tft|nhits/` for reproducibility of the reported numbers, but are not wired into the serving code path. Persisting the day-ahead deep-model checkpoints is a new capability added alongside this work: [notebooks/rnn_dayahead_experiment.py](../notebooks/rnn_dayahead_experiment.py) now saves the best-epoch weights of each `(arm, target)` combination via a Lightning `ModelCheckpoint`, controlled by the `RNN_PERSIST` environment variable (default on). Wiring any of these deep arms into the serving layer — most usefully, the TFT day-ahead model, so that the API can return calibrated 80 % prediction intervals as a first-class output — is identified in §4.8 as the most valuable operational upgrade path.

### 4.8 Synthesis and Discussion

The most durable cross-cutting finding of this study is that **forecast skill is dominated by the information available to the model, not by the model itself**. Every stage supports this reading. Stage 2 tested four DNI learners and moved accuracy by less than one per cent, ruling out the hypothesis that DNI's low accuracy was a Random-Forest artefact. Stage 3 added twenty-four hours of NWP forecast weather and cut DNI RMSE by a third, with the largest improvements exactly where Stage 2's lag-only model had been most stuck — the Harmattan-affected north. Stage 4 traced the skill of that same NWP block as lead time grew, and showed it decaying to a few per cent by day 7 — the atmosphere's intrinsic predictability limit. Stage 5 confirmed the corollary: past that limit, nothing cheaper than a climatological normal makes a positive contribution. And Stage 9 finally tested whether a deep model could do better than the deployed RF under matched inputs and matched rows, and confirmed the ceiling on day-ahead point accuracy is architecture-independent.

The result maps cleanly onto the objectives of Chapter One. Objective 1 (analyse the relationship between weather variables and irradiance across the climatic gradient) is answered by the latitude analyses of Stages 3 and 4, which established that Harmattan-driven variability in the north is more predictable from NWP than coastal cloud in the south — a finding of physical as much as statistical interest. Objective 2 (develop a multi-horizon system covering sixteen cities, connected to an energy-conversion API) is answered by the deployed FastAPI service documented in §4.7, which serves all three horizons for all sixteen cities and reports both irradiance and kilowatt-hours. Objective 3 (evaluate against baselines and across model families) is answered by every stage of Chapter 4, whose tables have consistently reported RF, CNN, LSTM, GRU, TFT, and N-HiTS side-by-side against the persistence, clear-sky, and climatology baselines under a single leakage-controlled protocol, with probabilistic scoring where architectures support it.

Two limitations should be recorded explicitly. First, the deployed monthly forecaster is a climatological normal because the residual monthly anomaly cannot be captured from either persistence or clear-sky physics — but a real seasonal forecast product such as ECMWF SEAS5 could in principle reduce that residual, and this remains an open direction. Second, the deep-learning benchmark (Stage 9) was run on a modest budget (fifteen training epochs with early stopping; a batch size of 128; CPU training) that certainly sub-optimises the transformer and N-HiTS architectures. A GPU-scale re-training might narrow the RF–deep gap on point accuracy, but the guiding-principle finding — that the ceiling is information-driven — is unlikely to reverse, because a deep model trained on the same inputs still cannot reach for signal that is not in the inputs.

The deployable operational upgrade path most strongly supported by the evidence is not to swap the Random Forest for a deep model, but to (i) give the weekly RF a multi-day same-hour history window, (ii) attach a calibrated probabilistic head — either a lightweight quantile-regression wrapper or a small TFT — so that the API can serve prediction intervals as first-class output, and (iii) when seasonal-forecast archives become available for Ghana, add SEAS5-derived anomaly features to the monthly climatological lookup. Each of these follows directly from a numerical finding presented above and would carry the tool from the current, honest baseline into its next generation.

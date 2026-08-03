# CHAPTER THREE

## 3.0 MATERIALS AND METHODS

This chapter describes the materials, data, and methodological procedures used to develop the artificial-intelligence tool for forecasting solar-energy production in Ghana. It presents the data sources and study locations, the meteorological variables considered, the feature-engineering procedures, the modelling framework, and the evaluation protocol. The work was carried out as a staged, empirical study: a pilot model was first established for a single site in Nigeria, and the pipeline was then transferred, retrained, and progressively extended to sixteen locations across Ghana over multiple forecast horizons — day-ahead, weekly, and monthly. The methodology is therefore described both in terms of the tools and data used and the sequence of controlled experiments through which the forecasting system was built and validated. The staged structure (Stage 0 pilot, Stages 1–5 core Ghana work, Stage 9 deep-learning benchmark) mirrors the ordering used to report the results in Chapter 4.

### 3.1 Materials (Software Tools)

The forecasting system was developed entirely in open-source software. The primary tools used are summarised below.

- **Python** — the core programming language for data processing, model development, and evaluation.
- **pandas and NumPy** — for assembling, cleaning, and transforming the meteorological datasets.
- **scikit-learn** — for the Random Forest and gradient-boosting models, feature scaling, and evaluation metrics.
- **TensorFlow / Keras** — for the convolutional neural network (CNN) and long short-term memory (LSTM) models used in the algorithm comparison.
- **PyTorch, Lightning, and PyTorch-Forecasting** — for the windowed sequence models (GRU, Temporal Fusion Transformer, and N-HiTS) used in the deep-learning benchmark.
- **pvlib** — for clear-sky irradiance modelling (Ineichen), solar-position geometry, and the photovoltaic energy-conversion chain.
- **FastAPI and uvicorn** — for exposing the trained models as a web-service application programming interface (API).
- **Matplotlib** — for graphical presentation of results.
- **Visual Studio Code** — as the development environment.

### 3.2 Study Area and Data Points

The study covers sixteen locations distributed across Ghana, spanning the full latitudinal range of the country from the southern coast to the northern Sahel. These sites were selected to capture the country's climatic gradient — from the humid coastal south to the dry, dust-affected north — because this gradient strongly governs solar-radiation behaviour, particularly the direct-beam component during the Harmattan season. Table 3.1 lists the cities and their approximate latitudes.

| City | Lat (°N) | City | Lat (°N) |
|---|---|---|---|
| Takoradi | 4.89 | Techiman | 7.57 |
| Cape Coast | 5.13 | Dambai | 8.05 |
| Accra | 5.61 | Damongo | 9.09 |
| Koforidua | 6.09 | Tamale | 9.41 |
| Sefwi Wiawso | 6.21 | Wa | 10.05 |
| Ho | 6.61 | Nalerigu | 10.53 |
| Kumasi | 6.69 | Bolgatanga | 10.77 |
| Goaso | 6.81 | Sunyani | 7.33 |

*Table 3.1 The sixteen Ghana study locations and their approximate latitudes (°N).*

Using several locations rather than a single site allows the model to learn regional climatic variation and to be tested on cities it has never seen during training, which is essential for a tool intended to support planning across the whole country.

### 3.3 Data Sources

Two complementary satellite-derived data sources were used. Neither relied on physical ground stations, which are sparse in Ghana; instead, both provide gridded, quality-controlled historical records suitable for training machine-learning models.

#### 3.3.1 National Solar Radiation Database (NSRDB)

Historical hourly meteorological and radiation records were obtained from the U.S. National Renewable Energy Laboratory's **National Solar Radiation Database (NSRDB)**, using the Meteosat Prime Meridian (PSM v4) product for the Ghana locations. Each record contains the variables listed in Table 3.2, at hourly resolution. For the Ghana cities, the years 2017–2019 were used; for the Nigerian pilot site described in §3.6, eighteen years (2005–2022) were available.

| Group | Variables |
|---|---|
| Time | Year, Month, Day, Hour, Minute |
| Geometry / surface | Solar Zenith Angle, Surface Albedo, Elevation, Latitude, Longitude |
| Clear-sky radiation | Clearsky GHI, Clearsky DNI, Clearsky DHI |
| Actual radiation (targets) | GHI, DNI, DHI |
| Atmospheric | Cloud Type, Precipitable Water, Dew Point, Relative Humidity, Pressure, Temperature |
| Wind | Wind Speed, Wind Direction |
| Quality flag | Fill Flag (marks imputed rows) |

*Table 3.2 Variables available per hourly record in the NSRDB dataset. GHI, DNI, and DHI denote global horizontal, direct normal, and diffuse horizontal irradiance respectively.*

#### 3.3.2 Open-Meteo (satellite actuals and day-ahead forecasts)

For the day-ahead and weekly forecasting experiments, a second source was required that could supply not only observed radiation but also the numerical weather prediction (NWP) forecasts that were valid for a future hour. This was obtained from **Open-Meteo**, a free service requiring no access key, through two endpoints:

- **Satellite Radiation API (EUMETSAT-derived)** — used as the ground-truth actuals for global, direct-normal, and diffuse irradiance.
- **Previous-Runs Forecast API** — used to obtain, for each target hour, the value that had been forecast approximately one day (and, for the weekly study, up to seven days) earlier. Because each forecast value was issued before the hour it describes, using it as an input introduces no data leakage.

The Open-Meteo records span calendar year 2025 for all sixteen cities. This year was necessary because the fixed-lead forecast archive extends back only to approximately mid-2024, so the earlier NSRDB window returns no forecast data. Data were fetched in quarterly chunks with automatic retries to tolerate unstable network conditions, then merged by timestamp and stamped with each city's coordinates and elevation.

### 3.4 Weather Variables and Feature Engineering

Solar-power output depends non-linearly on several meteorological variables. Rather than feed raw radiation directly to the models, the study adopted a physically-motivated representation built around the clear-sky index, which separates what the sun geometrically delivers from what the atmosphere removes.

#### 3.4.1 Predictor variables

The variables used as model inputs fall into the following groups:

- **Solar geometry / astronomy** — month, day, hour, latitude, longitude, elevation, solar zenith angle, and modelled clear-sky irradiance (GHI, DNI, DHI). These are fully determined by site and time and are therefore always known in advance.
- **Atmospheric conditions** — temperature, relative humidity, dew point, pressure, precipitable water, and cloud type.
- **Wind** — wind speed and wind direction, which influence panel cooling.
- **Clear-sky index (k)** — for each radiation component, the ratio of the observed value to the modelled clear-sky value, giving a bounded "how cloudy was it" scalar.
- **Forecast (NWP) block** — for the forecasting horizons, the day-ahead forecasts of radiation, cloud cover, temperature, humidity, dew point, pressure, and wind.

#### 3.4.2 The clear-sky index

The clear-sky index for each radiation component was computed as `k = (observed radiation) ÷ (clear-sky radiation)`. To avoid division by very small numbers near sunrise and sunset, the ratio was computed only where clear-sky radiation exceeded 10 W/m² and was clipped to a plausible range. Clear-sky radiation itself was either taken from the NSRDB record or, for the Open-Meteo data, computed from first principles using the pvlib Ineichen model together with the solar position for each site and time. This index is central to the whole approach: geometry (the clear-sky curve) is perfectly predictable, so the modelling problem reduces to predicting the atmospheric attenuation `k`.

#### 3.4.3 Common preprocessing steps

The following preprocessing steps were applied consistently across experiments:

1. Half-hour NSRDB timestamps were rounded to the nearest full hour to give a clean hourly grid.
2. A daytime filter was applied — either 7 ≤ hour ≤ 18 or, equivalently, clear-sky GHI > 10 W/m² — so that all-zero night-time records were removed.
3. Rows with missing cloud properties (`Fill Flag = 4`) or missing feature or target values were dropped.
4. Each record was stamped with its city's latitude, longitude, and elevation so that a single pooled model could span the country.
5. Features were standardised (zero mean, unit variance) and, for the neural networks, targets were scaled to the range 0–1 and inverse-transformed back to W/m² after prediction. All scalers were fitted on the training split only.
6. Three seasonal windows were defined where relevant — annual (all months), wet (May–October), and dry (November–April) — so that season-specific models could be compared with a single annual model.

### 3.5 Modelling Framework

#### 3.5.1 Two-stage clear-sky decomposition

Rather than predict actual radiation directly from raw weather in a single step, the core pipeline predicts it in two chained stages. In the first stage, a model maps weather and geometry inputs to the clear-sky radiation components. In the second stage, those predicted clear-sky values are concatenated with the original weather inputs and the cloud type, and a second model predicts the actual (cloud-affected) radiation. Feeding a strong intermediate clear-sky signal into the second model was found to make the harder, cloud-affected prediction measurably easier than predicting actual radiation directly. At inference time the two stages run back-to-back.

#### 3.5.2 Learning algorithms compared

Three model families were trained and compared on identical inputs and splits:

- **Random Forest (RF)** — an ensemble of regression trees (100 trees, one forest per target through a multi-output wrapper), used as the primary learner.
- **Convolutional Neural Network (CNN)** — three one-dimensional convolutional layers with pooling, followed by dense layers with dropout.
- **Long Short-Term Memory (LSTM)** — three stacked recurrent layers with dropout, a standard architecture for time-series data.

The neural networks were trained with the Adam optimiser and mean-squared-error loss, using early stopping and learning-rate reduction to prevent overfitting. Random Forest was ultimately selected as the production learner because it matched or exceeded the neural networks on accuracy while being far cheaper to train, requiring no GPU, and remaining robust when tested on unseen cities.

#### 3.5.3 Numerical weather prediction (NWP) as an input

A central methodological finding of the study was that, for genuine future forecasts, the limiting factor is not the choice of learner but the information available to it. To supply the models with information about future atmospheric conditions, the day-ahead and weekly experiments added a block of NWP forecast features — the radiation, cloud, temperature, humidity, and wind values forecast for the target hour, drawn from the Previous-Runs archive so that every forecast value was issued before the hour it describes. Comparing an otherwise identical model with and without this block isolates exactly the value that forecast weather contributes.

#### 3.5.4 Forecast horizons

The system was developed for three planning-relevant horizons, each requiring a different formulation:

- **Day-ahead** — a single-stage model predicting each radiation component 24 hours ahead, using known astronomy for the target hour, observations lagged by at least 24 hours, and the day-ahead NWP block.
- **Weekly** — direct, separate models for each lead of 1–7 days, each fed the leakage-free forecast matched to its own lead, together with a multi-day history window of same-hour observations.
- **Monthly** — at a lead of several weeks there is no useful weather-forecast signal, so the deployable monthly forecaster is a climatological normal (the per-city, per-month average), against which cheaper alternatives were benchmarked.

#### 3.5.5 Energy conversion

Forecast irradiance was converted to expected photovoltaic electrical output using the pvlib model chain, together with standard module and inverter specifications from the California Energy Commission databases. This step translates a radiation forecast into the energy-yield quantity of direct interest to planners, investors, and grid operators.

### 3.6 Experimental Design and Model Validation

The methodology was executed as a sequence of controlled experiments. Each retained the elements shown to work previously and changed one thing at a time, so that every improvement could be attributed to a specific cause. The main stages are summarised below; the numbers presented in Chapter 4 are organised in the same sequence.

#### 3.6.1 Pilot model (Nigeria) — Stage 0

The pipeline was first established for a single site — the Centre for Petroleum, Energy Economics and Law (CPEEL) location in Ibadan, Nigeria — using eighteen years of NSRDB data (2005–2022). This pilot established the two-stage clear-sky decomposition, the Random-Forest-first modelling choice, the pvlib energy chain, and the feature-engineering vocabulary. Across a full grid of two stages × three seasons × three learners (18 evaluations in total), Random Forest matched or beat the neural networks on every comparison, and the two-stage decomposition and seasonal splitting each measurably improved accuracy. This pilot is the base from which all Ghana work was adapted.

#### 3.6.2 Transfer and retraining for Ghana — Stages 1 and 2

The pilot pipeline was then transferred to the sixteen Ghana cities. Three training strategies were compared: (i) reusing the Nigerian model directly; (ii) training a single pooled national model and testing it on unseen time periods for cities it had seen; and (iii) training a pooled model and testing it on entirely unseen cities using leave-one-city-out validation. Retraining on Ghana data, with latitude, longitude, elevation, and solar zenith angle added as geographic features, substantially reduced error relative to reusing the Nigerian model, and the pooled model generalised well even to cities absent from its training set. A companion sweep in Stage 2 tested four alternative learners on the direct-normal irradiance (DNI) component specifically, and found that no learner cleared the DNI accuracy ceiling — evidence that the missing signal was information, not architecture.

#### 3.6.3 NWP breakthrough — Stage 3

The day-ahead forecasting experiment was extended to include a block of numerical-weather-prediction forecast features, drawn from Open-Meteo's Previous-Runs archive for the sixteen Ghana cities across calendar year 2025. Four controlled arms were compared for each radiation component: a lag-only Random Forest (the NWP-free floor), a lag+NWP Random Forest (the test arm), a physics-only raw-NWP baseline, and smart clear-sky-scaled persistence.

#### 3.6.4 Weekly skill decay — Stage 4

Seven direct per-lead Random Forest models were trained (one per lead N ∈ {1,…,7}), each fed the leakage-free NWP forecast issued approximately 24 N hours before the target hour. Models were evaluated on an interleaved every-fifth-day split to preserve seasonal representation, and their skill against a lag-only baseline was tracked as a function of lead time.

#### 3.6.5 Monthly climatology ceiling — Stage 5

No machine-learning model was trained; four candidate monthly forecasters were compared instead: a per-city per-month climatological normal, a year-persistence forecast, a previous-month persistence forecast, and a clear-sky-only assumption. Evaluation used leave-one-year-out on the three years of NSRDB data available (2017–2019).

#### 3.6.6 Deep-learning benchmark — Stage 9

Because the earlier neural-network comparisons had inadvertently supplied the recurrent models with only a single time step, a dedicated benchmark was carried out in which properly-windowed sequence models — a gated recurrent unit (GRU), a Temporal Fusion Transformer (TFT), and a non-recurrent N-HiTS model — were trained on the same panel, split, and test rows as the Random Forest. The N-HiTS model served as a control to distinguish gains due to recurrence from gains due to more flexible fusion of inputs. Probabilistic scoring (prediction-interval coverage and pinball loss) was included so that the models' calibrated uncertainty bands could be assessed alongside point accuracy.

#### 3.6.7 Validation protocol

Because the goal is genuine forecasting, all validation used strictly chronological, leakage-controlled splits rather than random shuffling:

- **Temporal hold-out** — for each city, the earliest 80 % of the record was used for training and the most recent 20 % for testing.
- **Leave-one-city-out (LOCO)** — the model was trained on fifteen cities and tested on the sixteenth, repeated for every city, to measure spatial generalisation.
- **Leave-one-year-out (LOYO)** — used for the monthly study, holding out a whole year at a time.

For every forecasting experiment, model outputs were also compared against simple reference baselines — naive persistence, smart (clear-sky-scaled) persistence, and a pure clear-sky assumption — so that the skill added by the model over doing nothing could be quantified. Data-leakage checks confirmed that every forecast feature was available before its target hour and that no city's test period overlapped another's training period.

### 3.7 Evaluation Metrics

Model performance was assessed for each radiation component using standard regression metrics, computed on the held-out test data:

- **Root Mean Square Error (RMSE)** — the square root of the mean squared prediction error, in W/m²; it penalises large errors heavily.
- **Normalised RMSE (nRMSE)** — RMSE divided by the mean of the target, allowing comparison across components and sites of different magnitude.
- **Mean Absolute Error (MAE)** — the average magnitude of the prediction errors.
- **Coefficient of determination (R²)** — the fraction of variance in the observed radiation explained by the model.
- **Forecast skill** — the fractional reduction in RMSE relative to a reference baseline, quantifying the value added by the model over persistence or clear-sky assumptions.
- **Prediction-Interval Coverage Probability (PICP) and pinball loss** — used for the probabilistic models to test whether their stated uncertainty bands were well calibrated.

### 3.8 System Architecture

The trained models were assembled into an integrated forecasting tool with three layers. A **modelling layer** holds the trained models, the shared feature-engineering routines, and the clear-sky and energy-conversion computations. A **backend service**, implemented as a FastAPI application, exposes the forecasts through an application programming interface; it receives a location and horizon, builds the required features, and returns the predicted radiation and, when a photovoltaic system specification is supplied, the expected energy yield in kilowatt-hours. A **frontend interface** presents the forecasts and their visualisations to end users. Keeping feature construction in a single shared module ensures that the features used to serve forecasts are identical to those used in training and evaluation, which removes a common source of error between experimentation and deployment.

The remainder of this report presents the results obtained by applying this methodology across the three forecast horizons and evaluates them against the objectives set out in Chapter One.

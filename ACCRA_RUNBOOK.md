# Accra (Ghana) Replication — Runbook

Step-by-step to reproduce the Ibadan solar-forecast + PV pipeline for **Accra, Ghana**.
Background and design rationale are in
[`based-the-understanding-...` plan] and `README_TECHNICAL.md`. This file is just the
"how to run it" checklist.

**Architecture:** per-region × per-season models. Each region gets its own model set
(geography is never a model feature, so one model can't generalize by lat/lon). Within a
region: annual + wet/dry, Random Forest (CNN/LSTM optional).

**Data:** NSRDB *Meteosat Prime Meridian (PSM v4)* — the only NSRDB product covering Ghana,
and it spans **2017–2019 only**. Train/test on 2017–2018, hold out **2019** for validation.

---

## 0. Prerequisites
- Python 3.11+ with the project deps, managed by [uv](https://docs.astral.sh/uv/). Install once:
  ```powershell
  uv sync --all-extras          # core + viz + notebooks + deep-learning
  ```
  `uv sync` alone gives the core model/serving stack; the `deep-learning` extra (`tensorflow`) is **optional**
  — only the CNN/LSTM models need it; Random Forest, the selected best model, needs nothing extra.

## 1. Get a free NREL API key
Sign up (instant): <https://developer.nrel.gov/signup/>. You'll also use your email — the
NSRDB API requires one.

## 2. Download the Accra data
Run in **your own terminal** so your key stays out of any logs:
```powershell
$env:NREL_API_KEY = "your_key_here"
$env:NREL_EMAIL   = "you@example.com"
python datasets/fetch_nsrdb_ghana.py
```
This writes `datasets/accra/2017.csv`, `2018.csv`, `2019.csv` (hourly, 60-min interval).

Useful flags:
```powershell
python datasets/fetch_nsrdb_ghana.py --years 2018 2019        # subset of years
python datasets/fetch_nsrdb_ghana.py --lat 6.69 --lon -1.62 --out datasets/kumasi
```
If the script reports it got JSON instead of CSV, the API switched that product to async
delivery — use the link it emails you, or the NSRDB Data Viewer
(<https://nsrdb.nrel.gov/data-viewer>), and drop the files into `datasets/accra/`.

## 3. Open the notebook & check CONFIG
Open `notebooks/Solar Radiation Prediction - Accra.ipynb`. The **CONFIG** cell (top) holds
every parameter:

| Key | Default | Notes |
|-----|---------|-------|
| `lat`, `lon`, `elevation` | 5.6037, −0.1870, 61 | Accra city centre |
| `tz` | `Africa/Accra` | Ghana = GMT (no DST) |
| `years` / `validation_year` | 2017–2019 / 2019 | hold-out year |
| `wet_months` | May–Oct | Ibadan's split; Accra is **bimodal**, see §6 |
| `round_half_hour` | `True` | set `False` if the data lands on `:00` not `:30` |

## 4. Run top-to-bottom
Run all cells. Order: merge → **schema-sanity check** → EDA → train/val split →
two-stage RF (annual/wet/dry) → optional CNN/LSTM → 2019 validation + plots →
annual-vs-seasonal check → PVLIB energy model. Models are saved to `models/accra/`.

> **Watch the schema-sanity cell** (right after the merge). It prints any missing columns
> and the `Minute` values present. If it flags missing columns, the Meteosat product differs
> from the Ibadan layout — tell me / adjust the feature lists. If `Minute` is all `0`, set
> `round_half_hour = False` in CONFIG and re-run.

## 5. What you get
- Per-stage × per-season metric tables (MSE, RMSE, MAE, nRMSE, MASE, R²).
- Predicted-vs-actual DHI/DNI/GHI plots for the 2019 hold-out.
- An **annual-vs-seasonal** comparison (with only ~2 training years, the single annual model
  may match or beat the seasonal ones — this tells you which to keep).
- A daily inverter-output (kWh) chart from PVLIB for the Accra site.

## 6. Note on Accra's seasons
Accra has **bimodal** rainfall (major rains ~Apr–Jul, minor ~Sep–Nov), unlike Ibadan's single
wet/dry pattern. The default keeps Ibadan's May–Oct / Nov–Apr split for a faithful first run;
the annual-vs-seasonal check (§5) shows whether it actually helps. To try an Accra-tuned split,
edit `wet_months` in CONFIG and re-run.

## 7. Retarget to another Ghana region
1. `python datasets/fetch_nsrdb_ghana.py --lat <LAT> --lon <LON> --out datasets/<region>`
2. In CONFIG set `city`, `lat`, `lon`, `elevation`, `data_dir='../datasets/<region>'`,
   `model_dir='../models/<region>'`.
3. Run the notebook. Keep regions to similar latitude bands for comparable solar geometry;
   note the north (e.g. Tamale) is unimodal Sahel, not bimodal like the coast.

## Troubleshooting
- **`No matching distribution` / DNS errors during `uv pip install`** — transient network; retry the install.
- **`tensorflow` won't install** — fine; the notebook auto-skips CNN/LSTM and runs RF only.
- **`KeyError` on the PVLIB module/inverter name** — the CEC database key changed; reopen
  `datasets/CEC_Modules.csv` / `CEC_Inverters.csv` and update the name in the PVLIB cell.
</content>

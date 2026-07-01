# Ibadan Model → Ghana Transfer — Does a Nigeria-trained model predict Accra?

**Date:** 2026-07-01
**Author:** generated for Prince Asiedu
**Scope:** Re-run the **original Ibadan** pipeline (`notebooks/Solar Radiation Prediction.ipynb`)
to train the two-stage Random-Forest models on Ibadan data, then apply them **unchanged** to
Ghana (Accra) data to test cross-region generalization.

Related docs: [`README_TECHNICAL.md`](../README_TECHNICAL.md) (Ibadan pipeline),
[`2026-06-30-accra-ghana-replication.md`](./2026-06-30-accra-ghana-replication.md) (the
per-region Accra models this is compared against).

---

## 1. The question

The Accra replication (§2 of the Accra doc) argued that **one model cannot generalize across
regions by lat/lon**, because geography is never a model input — so each region needs its own
model. That argument is about a *single model serving many points via coordinates*. This test
asks a different, sharper question:

> If you take the **Ibadan** model (trained on 17 years of Nigerian data) and feed it **Accra**
> weather, how good are the predictions — and how do they compare to the data-poor Accra-native
> model (2 training years)?

This matters because Ibadan and Accra are both **coastal/tropical West-African** sites with
similar solar geometry and atmospheric physics, and Ibadan has **~8× more training data**.

## 2. Method

- **Ibadan models:** produced by running the original notebook end-to-end. Two-stage RF
  (weather → clearsky → actual DHI/DNI/GHI), **annual** scenario, trained on **2005–2021**
  (2022 held out). Feature set is the original Ibadan one — **no `Solar Zenith Angle`** — which
  is exactly why it drops cleanly onto the Ghana NSRDB columns (same schema).
- **Test data:** each site's held-out validation year — **Ibadan 2022** and **Accra 2019** —
  with identical preprocessing: daylight filter `7 ≤ Hour ≤ 18` + `dropna`. Both yield **4,380
  rows** (12 h × 365 d), so the comparison is clean and equally weighted.
- **Two-stage inference** in every case: stage-1 *predicts* clearsky, which feeds stage-2
  (true error propagation, not oracle clearsky).
- **Three configurations:**
  1. **Ibadan RF → Ibadan 2022** — the model on home turf (baseline ceiling).
  2. **Ibadan RF → Accra 2019** — the transfer test.
  3. **Accra RF → Accra 2019** — the per-region native model (the Accra doc's headline result),
     as the local upper bound. Note the Accra model *does* use `Solar Zenith Angle`.

The Accra-native path was cross-checked to reproduce the Accra doc's numbers exactly
(GHI nRMSE 0.195, DHI 0.279, DNI 0.416) before running the comparison.

## 3. Results

| Config | Target | RMSE (W/m²) | MAE | nRMSE | R² |
|---|---|---|---|---|---|
| **1. Ibadan → Ibadan 2022** (home) | DHI | 61.8 | 43.8 | 0.255 | 0.845 |
| | DNI | 97.3 | 66.7 | 0.442 | 0.831 |
| | GHI | 73.5 | 47.4 | 0.182 | 0.932 |
| **2. Ibadan → Accra 2019** (transfer) | DHI | 62.6 | 47.5 | **0.267** | 0.828 |
| | DNI | 105.6 | 76.8 | **0.390** | 0.819 |
| | GHI | 96.8 | 72.3 | **0.226** | 0.885 |
| **3. Accra → Accra 2019** (native) | DHI | 65.5 | 44.4 | 0.279 | 0.812 |
| | DNI | 112.5 | 80.1 | 0.416 | 0.795 |
| | GHI | 83.4 | 49.0 | 0.195 | 0.914 |

**nRMSE side-by-side (lower is better):**

| Approach | DHI | DNI | GHI |
|---|---|---|---|
| Ibadan → Accra (transfer) | **0.267** | **0.390** | 0.226 |
| Accra → Accra (native) | 0.279 | 0.416 | **0.195** |

## 4. Key finding — the Ibadan model transfers to Ghana surprisingly well

**The Nigeria-trained model predicts Accra about as well as it predicts its own home year, and
on two of three components it beats the local Accra model:**

- **DHI and DNI:** transfer **beats native** (DHI 0.267 vs 0.279; DNI 0.390 vs 0.416) and the R²
  is higher too. The Ibadan model even scores *better* DNI on Accra (0.390) than on its own
  Ibadan 2022 (0.442) — Accra's clearer coastal skies make DNI easier there.
- **GHI:** native wins (0.195 vs 0.226). This is the one component where local calibration —
  and the Accra model's `Solar Zenith Angle` feature — pays off.

**Why transfer can beat native:** Ibadan trains on **17 years vs Accra's 2**. For the diffuse
and direct beam — which are driven by cloud/aerosol behaviour common to the West-African tropics
— that ~8× data advantage outweighs the location mismatch. Two coastal tropical sites are
physically similar enough that a data-rich neighbour generalizes better than a data-starved
local fit.

## 5. Bias correction: removes the offset, but only ~¼ of the GHI gap

Mean prediction bias on Accra 2019 (`mean(pred − actual)`, W/m²):

| Target | Actual mean | Transfer bias | Native bias |
|---|---|---|---|
| DHI | 234.5 | −8.6 | +4.6 |
| DNI | 270.6 | −10.3 | +6.9 |
| **GHI** | 428.2 | **−24.0** | +11.1 |

The transfer model **systematically under-predicts** Accra (GHI −24 W/m², ≈ **5.6 % low**),
because coastal Accra is *sunnier* than more-inland Ibadan. To test whether that offset *explains*
the GHI gap, a **local bias correction was fit on Accra 2017–2018** (the two years you actually
have) and applied to the unseen **2019** hold-out — no leakage. Two variants: a least-squares
scale factor (`GHI × 1.053`) and a linear `a·pred + b` fit.

| GHI on Accra 2019 | RMSE | MAE | nRMSE | R² | bias |
|---|---|---|---|---|---|
| transfer (raw) | 96.8 | 72.3 | 0.226 | 0.885 | **−24.0** |
| transfer + scale | 94.0 | 70.0 | 0.219 | 0.891 | −2.7 |
| transfer + linear | 93.9 | 70.0 | 0.219 | 0.891 | +6.5 |
| native (target) | 83.4 | 49.0 | **0.195** | 0.914 | +11.1 |

**The correction all but eliminates the bias (−24 → −3 W/m²) but recovers only ~¼ of the nRMSE
gap (0.226 → 0.219 vs native 0.195).** So the transfer model's GHI weakness is **mostly
dispersion, not offset** — its hour-to-hour GHI is genuinely noisier at Accra (MAE stays ≈ 70 vs
native's 49), which only local training captures. (The same correction barely moves DHI/DNI,
which were already on par or better than native.)

**Why do it anyway:** an unbiased GHI is worth having even without an accuracy win, because PV
energy scales ~linearly with GHI — the raw −5.6 % bias would drag a PVLIB yield estimate down by
roughly the same amount. **Bias-correct before energy modelling; don't expect it to close the
accuracy gap.**

## 6. Interpretation & recommendation

- This does **not** contradict the "per-region models" design decision — that was about one
  model serving arbitrary coordinates it was never trained on. Here we transfer *between two
  specific, physically-similar sites* and measure it honestly.
- **Practical takeaway — a hybrid strategy is attractive for data-poor regions:** where a region
  has only 2–3 years of NSRDB history (all of Ghana), a model borrowed from a **data-rich,
  climatically-analogous site** (Ibadan) is a strong baseline — competitive on GHI after bias
  correction, and *better* on DHI/DNI out of the box.
- **Best of both:** use the Ibadan (data-rich) model for **DHI/DNI** (better out of the box), and
  for **GHI** apply the local bias correction so energy estimates are unbiased — while recognizing
  the native model is still more accurate on GHI *dispersion*, so where GHI precision matters most
  (e.g. GHI-driven yield), fine-tune or blend the borrowed model with the local Accra years. The
  clean dissertation result: *transfer from a climatically-similar neighbour beats a naïve local
  model on DHI/DNI when local data is scarce, and yields unbiased GHI after a trivial local
  calibration — though local training remains best for GHI accuracy.*

## 7. Caveats

- **Single-site, single-year test.** One transfer pair (Ibadan→Accra), one hold-out year each.
  Worth repeating for Kumasi/Tamale (northern, unimodal Sahel) — transfer should degrade more
  there, since those are less like coastal Ibadan.
- **Annual RF only.** The selected best model; seasonal/other-model transfer not tested here.
- **No `Solar Zenith Angle`** in the Ibadan model. Adding it to a retrained Ibadan model (see the
  Accra doc §5.5) might narrow the GHI gap further, but its effect was marginal even for Accra.
- **Model size.** The regenerated Ibadan RF artefacts are large (`clr_annual_rf` ≈ 1.4 GB,
  `cld_annual_rf` ≈ 0.8 GB) — fully-grown 100-tree forests on ~150k rows. Fine for research; a
  production service would cap `max_depth`/`min_samples_leaf` to shrink them.
- **Security:** the original notebook still contains a hard-coded OpenWeather API key
  (`notebooks/Solar Radiation Prediction.ipynb`, live-weather cell) — regenerate and move it to
  an env var.

## 8. How to reproduce

1. Run the original notebook to (re)train the Ibadan models into `models/`:
   ```powershell
   jupyter nbconvert --to notebook --execute --allow-errors `
     --ExecutePreprocessor.timeout=1200 `
     --output "Solar Radiation Prediction - EXECUTED.ipynb" `
     "notebooks/Solar Radiation Prediction.ipynb"
   ```
2. Ensure the Accra models exist in `models/accra/` (run the Accra notebook — see the Accra doc).
3. Run the transfer test + bias-correction experiment:
   ```powershell
   python scripts/ghana_transfer_test.py
   ```
   It loads `models/clr_annual_rf` + `cld_annual_rf` (and `models/accra/…`), prints the
   three-config benchmark, then fits the local GHI/DHI/DNI bias correction on Accra 2017–2018 and
   evaluates it on 2019. Feature contracts: Ibadan = `[Month, Day, Hour, Precipitable Water,
   Dew Point, Relative Humidity, Pressure, Temperature, Wind Direction, Wind Speed]` (+ clearsky
   triple + `Cloud Type` for stage 2); Accra adds `Solar Zenith Angle`.
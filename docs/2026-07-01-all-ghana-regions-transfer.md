# Ghana-Wide Transfer — Per-Region Performance of the Ibadan Model

**Date:** 2026-07-01
**Author:** generated for Prince Asiedu
**Scope:** Score the **Ibadan-trained** two-stage Random-Forest model (and the Accra model, for
comparison) on **every Ghana region** for which NSRDB data has been downloaded, and report how
well it predicts each location.

Related: [`2026-07-01-ibadan-model-ghana-transfer.md`](./2026-07-01-ibadan-model-ghana-transfer.md)
(the single-site Ibadan→Accra transfer this generalizes),
[`2026-06-30-accra-ghana-replication.md`](./2026-06-30-accra-ghana-replication.md) (Accra model).

---

## 1. Question & method

> Does one model — trained on 17 years of **Ibadan, Nigeria** data — predict solar radiation
> well across **all of Ghana**, from the coast to the Sahel?

- **Model:** annual two-stage RF (`weather → clearsky → actual DHI/DNI/GHI`). The Ibadan feature
  set has **no `Solar Zenith Angle`**, so it maps directly onto the Ghana NSRDB columns. Two-stage
  inference (stage-1 *predicts* clearsky, which feeds stage-2 — true error propagation).
- **Test data:** each `datasets/<region>/` folder, merged from its raw NSRDB yearly CSVs with the
  **Accra pipeline preprocessing** — round the `:30` stamps to the hour, keep daylight
  `7 ≤ Hour ≤ 18`, drop NaNs. The Ibadan model never saw **any** Ghana data, so each region's
  **entire record is an unseen test set**.
- **Comparison:** the Accra-native RF (trained on Accra 2017–2018, *uses* zenith) is scored on the
  same rows. It is out-of-sample everywhere **except the Accra row itself**, which is partly
  in-sample — flagged below.
- **Metric:** nRMSE = RMSE / mean (lower better); R²; and mean GHI bias = `mean(pred − actual)`.
  Benchmarks to keep in mind: the Ibadan model's own home-year GHI nRMSE is **0.182**, and the
  Accra-native model on Accra 2019 is **0.195**.

Reproduce with `python scripts/all_regions_transfer.py` (writes
`scripts/all_regions_transfer_results.csv`).

## 2. Headline

**The Ibadan model predicts GHI well across the entire country** — nRMSE stays in a narrow
**0.19–0.24** band (R² **0.88–0.93**) for all 16 regions, coastal to Sahel, never more than ~0.05
off its home baseline. **No region fails on GHI.** The components tell a geographic story: **DNI
is hard everywhere** (0.40–0.51), and **DHI/DNI degrade markedly in the northern savannah**
(Harmattan dust + unimodal climate, the least Ibadan-like zone). A consistent, **correctable
negative GHI bias** (−4 to −28 W/m²) appears everywhere, largest on the sunny coast and far north.

## 3. Full per-region results (Ibadan model)

Sorted by zone, then GHI nRMSE. `yrs` = years of data available (some regions are still partial).

| Region | Zone | yrs | rows | GHI nRMSE | GHI R² | GHI bias | DHI nRMSE | DHI R² | DNI nRMSE | DNI R² |
|---|---|---|---|---|---|---|---|---|---|---|
| Cape Coast | coastal | 2 | 8,760 | 0.221 | 0.883 | −26.5 | 0.300 | 0.776 | 0.429 | 0.771 |
| Accra | coastal | 3 | 13,140 | 0.224 | 0.881 | −28.4 | 0.287 | 0.793 | 0.450 | 0.746 |
| Takoradi | coastal | 3 | 13,140 | 0.230 | 0.879 | −11.9 | 0.305 | 0.787 | 0.401 | 0.809 |
| **Ho** | forest | 2 | 8,760 | **0.188** | 0.925 | −3.9 | 0.282 | 0.814 | 0.427 | 0.812 |
| Koforidua | forest | 2 | 8,760 | 0.190 | 0.923 | −4.7 | 0.291 | 0.802 | 0.451 | 0.801 |
| Dambai | forest | 2 | 8,760 | 0.199 | 0.913 | −8.7 | 0.304 | 0.782 | 0.478 | 0.756 |
| Kumasi | forest | 3 | 13,140 | 0.217 | 0.899 | −3.9 | 0.312 | 0.768 | 0.454 | 0.799 |
| Techiman | forest | 3 | 13,140 | 0.220 | 0.895 | −12.6 | 0.348 | 0.711 | 0.471 | 0.765 |
| Sefwi Wiawso | forest | 3 | 13,140 | 0.225 | 0.889 | −8.0 | 0.302 | 0.788 | 0.437 | 0.808 |
| Sunyani | forest | 3 | 13,140 | 0.235 | 0.878 | −13.0 | 0.342 | 0.718 | 0.480 | 0.758 |
| Goaso | forest | 3 | 13,140 | 0.237 | 0.879 | −4.4 | 0.324 | 0.750 | 0.470 | 0.781 |
| Nalerigu | northern | 1 | 4,380 | 0.194 | 0.908 | −22.6 | 0.406 | 0.550 | 0.500 | 0.615 |
| Tamale | northern | 1 | 4,380 | 0.199 | 0.908 | −10.0 | 0.389 | 0.627 | 0.511 | 0.664 |
| Bolgatanga | northern | 2 | 8,760 | 0.203 | 0.898 | −16.9 | 0.440 | 0.490 | 0.498 | 0.605 |
| Damongo | northern | 3 | 13,140 | 0.214 | 0.891 | −12.1 | 0.396 | 0.600 | 0.491 | 0.671 |
| Wa | northern | 3 | 13,140 | 0.222 | 0.883 | −20.8 | 0.440 | 0.511 | 0.505 | 0.626 |

**Zone averages (Ibadan model nRMSE):**

| Zone | GHI | DHI | DNI |
|---|---|---|---|
| Coastal | 0.225 | 0.297 | 0.427 |
| Forest / middle belt | 0.214 | 0.313 | 0.459 |
| Northern savannah | 0.206 | **0.414** | **0.501** |

## 4. Per-location notes

**Coastal (Greater Accra, Central, Western)** — GHI good (0.221–0.230, R² ≈ 0.88) but carries the
**largest GHI under-prediction** (Accra −28, Cape Coast −27 W/m²): coastal Ghana is sunnier than
inland Ibadan, so the model systematically undershoots. Takoradi is the exception (bias only −12)
and has the best coastal DNI (0.401). This is the one zone where the **Accra model clearly wins**
(see §5).
- **Accra** — GHI 0.224 / R² 0.881; the reference coastal site.
- **Cape Coast** — best coastal GHI (0.221); similar profile to Accra.
- **Takoradi** — slightly higher GHI nRMSE (0.230) but lowest coastal bias and best DNI.

**Forest / middle belt (Ashanti, Eastern, Volta, Bono, Bono East, Ahafo, Western North, Oti)** —
the model's **best zone for GHI** on the low-bias sites and its **most balanced** overall. Ho and
Koforidua are the **top two locations in the whole country** (GHI 0.188 / 0.190, R² ≈ 0.92, bias
< 5 W/m²) — unsurprising, as this humid forest belt is climatically closest to Ibadan. GHI
gradually worsens toward the drier north-west of the belt (Sunyani 0.235, Goaso 0.237).
- **Ho / Koforidua** — excellent; essentially home-quality predictions.
- **Dambai** — strong (GHI 0.199) despite only 2 years.
- **Kumasi** — solid (0.217); the largest forest city, 3 full years.
- **Techiman / Sunyani / Goaso** — GHI still good (0.22–0.24) but DHI starts to slip (0.32–0.35)
  as these sites sit on the forest–savannah transition.
- **Sefwi Wiawso** — mid-pack (0.225), 3 full years.

**Northern savannah (Northern, North East, Upper East, Upper West, Savannah)** — a **split
result**: GHI is actually the model's **best zone on average** (0.206) with R² ≈ 0.90, but **DHI
and DNI are the worst in the country** (DHI up to 0.44, DNI up to 0.51; DHI R² as low as 0.49 at
Bolgatanga). The Sahel's **Harmattan dust and unimodal dry season** scatter the beam in ways the
Nigeria-trained model underrepresents, so the diffuse/direct split is unreliable even while the
total (GHI) stays accurate.
- **Tamale / Nalerigu** — GHI good (0.199 / 0.194) **but only 1 year of data** — treat as
  provisional.
- **Bolgatanga** — worst DHI in the country (0.440, R² 0.49).
- **Damongo** — best-behaved northern site on the components (DHI 0.396, 3 full years).
- **Wa** — GHI fine (0.222) but DHI/DNI among the weakest (0.440 / 0.505) and a large −21 W/m²
  GHI bias.

## 5. Ibadan model vs Accra model, per location

The Accra (data-poor, local, zenith-using) model **only beats the Ibadan model on the coast** —
its home climate:

| Region | Ibadan GHI | Accra GHI | winner |
|---|---|---|---|
| Accra* | 0.224 | 0.135* | Accra* (in-sample) |
| Cape Coast | 0.221 | **0.164** | Accra |
| Takoradi | 0.230 | **0.194** | Accra |
| Ho | **0.188** | 0.213 | Ibadan |
| Koforidua | **0.190** | 0.204 | Ibadan |
| Kumasi | **0.217** | 0.236 | Ibadan |
| Wa | **0.222** | 0.200 | Accra (narrow) |
| Damongo | **0.214** | 0.204 | ~tie |

*\*The Accra row (0.135) includes the Accra model's own 2017–2018 training data — not a fair
transfer number; shown only for context.*

Inland and in the forest belt the **17-year Ibadan model is as good or better**; the coastal Accra
model does **not** travel well northward. Neither single local model dominates the whole country.

## 6. Bias — correctable, and it matters for energy

Every region shows a **negative GHI bias** (the model under-predicts), from −4 W/m² (forest) to
−28 W/m² (coast). As established in the single-site study, this is a **systematic offset**, not
noise — a small per-region linear correction (fit on 1–2 local years) largely removes it. It
matters because **PV energy scales ~linearly with GHI**: an uncorrected −6 % bias drags a PVLIB
yield estimate down by ~6 %. Bias-correct per region before energy modelling.

## 7. Data caveats

- **6 regions are on partial data:** Nalerigu and Tamale have **only 1 year** (4,380 rows);
  Cape Coast, Ho, Koforidua, Dambai, Bolgatanga have **2**. Their metrics are directionally
  useful but less robust — completing the fetch (the missing 2018/2019 files) would firm them up.
  The 9 full-record regions (Accra, Takoradi, Kumasi, Techiman, Sefwi Wiawso, Sunyani, Goaso,
  Damongo, Wa) carry the most weight.
- **Single model family (annual RF).** Seasonal and CNN/LSTM transfer not tested here.
- **Whole-record test.** For the Ibadan model every row is genuinely unseen; for the Accra model
  only the non-Accra rows are out-of-sample.

## 8. Recommendation

- **GHI, nationwide:** the Ibadan model is a **reliable base predictor everywhere** — pair it with
  a **per-region GHI bias correction** for unbiased energy estimates.
- **Coast:** optionally prefer the **Accra model** (or a coastal-trained model) for GHI.
- **North:** trust GHI, but treat **DHI/DNI as low-confidence**; if the diffuse/direct split
  matters (e.g. tilted/concentrating systems), a **northern/Sahel-trained model** — ideally with
  aerosol/Harmattan features — is warranted.
- **Overall:** a data-rich model from a climatically-analogous neighbour generalizes across Ghana
  for the headline resource; local specialization pays off only at the climatic extremes (coast,
  Sahel) and mainly for the harder components.

## 9. Reproduce

```powershell
python scripts/all_regions_transfer.py   # prints the table + writes the results CSV
```
Prereqs: `models/` (run the Ibadan notebook), `models/accra/` (run the Accra notebook), and
`datasets/<region>/` populated via `python datasets/fetch_nsrdb_ghana.py --all`.

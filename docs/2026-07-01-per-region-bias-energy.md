# Per-Region Bias Correction *Before* Energy Modelling — Does It Actually Help?

**Date:** 2026-07-01
**Author:** generated for Prince Asiedu
**Scope:** Apply a **per-region bias correction** to the Ibadan model's predicted
radiation, run each region's prediction through the project's **PVLIB energy chain**, and
test — honestly, without leakage — whether the corrected energy estimate is closer to the
energy you'd get from the *actual* measured radiation.

Related: [`2026-07-01-all-ghana-regions-transfer.md`](./2026-07-01-all-ghana-regions-transfer.md)
(the per-region radiation accuracy this builds on),
[`2026-07-01-ibadan-model-ghana-transfer.md`](./2026-07-01-ibadan-model-ghana-transfer.md)
(single-site Accra bias correction), [`README_TECHNICAL.md`](../README_TECHNICAL.md) §9 (the
PVLIB pipeline).

---

## 1. The question

The all-regions report ended with: *"bias-correct per region before energy modelling."* This
study puts that advice to the test. The claim rests on a simple intuition — *PV energy scales
~linearly with GHI, so removing the GHI bias should give a better energy estimate.* Is that true
for **this** energy model?

> Fit a per-region bias correction on a region's **earlier** year(s), apply it to a **held-out**
> year, push actual / raw / corrected radiation through the **same PVLIB chain the notebook uses**,
> and compare the annual AC energy against the actual-radiation energy.

## 2. Method (leakage-free)

- **Prediction:** the Ibadan two-stage RF (no `Solar Zenith Angle`), applied to each region.
- **Split:** fit the correction on the region's earlier year(s), **test on the last year**. Two
  1-year regions (Tamale, Nalerigu) can't be split and are excluded — **14 regions** remain.
- **Two corrections**, each fit **per region, per component** (DHI, DNI, GHI) on the calibration
  years only:
  - **offset** — pure bias removal: `pred + mean(actual − pred)`.
  - **linear** — full recalibration: `a·pred + b` (also rescales the slope).
- **Energy:** the notebook's exact chain (§9 of the technical README) — Trina `TSM-500DE18M_II`
  module + Fronius `Primo GEN24 3.8` inverter, `surface_tilt = latitude`, `surface_azimuth = 180`,
  `get_total_irradiance(model='haydavies')`, `albedo = 0.155`, `faiman` cell temperature,
  `ModelChain.run_model_from_poa`, `aoi_model='no_loss'` — but run at **each region's own
  lat/lon/elevation** and Ghana local time (GMT). Energy = Σ AC power over the daylight test year
  (one 500 W module, kWh).
- **Metric:** `energy error % = (E_pred − E_actual) / E_actual`, where `E_actual` is energy from
  the region's **measured** DHI/DNI/GHI through the identical chain. Lower |error| is better.

Reproduce: `python scripts/region_energy_bias.py` (writes `scripts/region_energy_bias_results.csv`).

## 3. Headline — it helps on the coast, and **only** on the coast

| Zone | raw | + offset | + linear |
|---|---|---|---|
| **Coastal** (Accra, Cape Coast, Takoradi) | 3.35 % | **1.17 %** | 1.13 % |
| Forest / middle belt (8 regions) | **1.18 %** | 2.01 % | 1.67 % |
| Northern savannah (Bolgatanga, Damongo, Wa) | **2.10 %** | 2.17 % | 4.25 % |
| **All 14 (mean \|energy error\|)** | **1.84 %** | 1.87 % | 2.10 % |

**Correcting per region does not uniformly improve the energy estimate.** Averaged over the
country it is a **wash for offset (1.84 → 1.87 %) and a regression for linear (→ 2.10 %)**.
Offset beats raw in only **6 / 14** regions, linear in **5 / 14**. The one place correction pays
off decisively is the **coast**, where it cuts energy error ~3× (3.35 → 1.17 %).

## 4. Full per-region results (held-out year, one 500 W module)

`cal GHI bias` = the model's relative GHI bias measured on the calibration year(s).

| Region | Zone | test yr | E_actual (kWh) | raw err | +offset err | +linear err | cal GHI bias |
|---|---|---|---|---|---|---|---|
| Accra | coastal | 2019 | 689.6 | −4.6 % | **+0.4 %** | +0.1 % | −6.8 % |
| Cape Coast | coastal | 2018 | 709.7 | −4.5 % | **+0.0 %** | −0.3 % | −6.6 % |
| Takoradi | coastal | 2019 | 657.2 | **+0.9 %** | +3.1 % | +2.9 % | −3.6 % |
| Dambai | forest | 2018 | 683.7 | −0.6 % | −0.5 % | −0.6 % | −2.3 % |
| Goaso | forest | 2019 | 654.1 | +2.5 % | +2.8 % | **+2.0 %** | −1.6 % |
| Ho | forest | 2019 | 668.8 | +0.8 % | **+0.4 %** | −0.3 % | −1.4 % |
| Koforidua | forest | 2018 | 671.7 | **+0.6 %** | +1.6 % | +1.1 % | −2.1 % |
| Kumasi | forest | 2019 | 647.1 | **+2.7 %** | +3.2 % | +2.9 % | −1.7 % |
| Sefwi Wiawso | forest | 2019 | 655.5 | **+1.2 %** | +2.8 % | +2.8 % | −2.5 % |
| Sunyani | forest | 2019 | 672.4 | **+0.7 %** | +2.7 % | +2.1 % | −3.8 % |
| Techiman | forest | 2019 | 672.3 | **+0.3 %** | +2.2 % | +1.6 % | −3.6 % |
| Bolgatanga | northern | 2019 | 774.0 | −1.7 % | **−1.6 %** | −4.2 % | −3.3 % |
| Damongo | northern | 2019 | 729.2 | **−1.0 %** | −2.0 % | −3.7 % | −2.5 % |
| Wa | northern | 2019 | 767.3 | −3.7 % | **−2.9 %** | −4.9 % | −4.2 % |

Hourly AC RMSE tells the same story: raw **39.7 W**, offset **39.7 W**, linear **39.9 W** — the
corrections don't sharpen the hour-to-hour power, they only shift the annual level.

## 5. Why correction doesn't transfer to energy the way GHI intuition suggests

Two reasons, both important for the dissertation:

1. **This energy model is driven by DNI and DHI, not GHI.** The panel is *tilted*
   (`surface_tilt = latitude`), so `get_total_irradiance` builds the plane-of-array irradiance
   from the **beam (DNI × cos AOI)** and **sky-diffuse (DHI)** terms; **GHI enters only through the
   small ground-reflected term** (albedo = 0.155, a few percent of POA). So *"bias-correct GHI
   before energy modelling"* has almost no lever on this pipeline — what moves energy is DNI/DHI,
   and those are exactly the components the model predicts **least** reliably (northern DNI R² ≈
   0.6, DHI R² ≈ 0.5). Correcting a noisy component from one year to another injects error.
   *A GHI-bias gate is therefore a poor proxy for energy bias:* Sunyani and Techiman carry a −3.6 %
   calibration GHI bias yet only +0.3–0.7 % raw **energy** error — the components compensate in
   transposition, and "correcting" them makes energy worse.

2. **Inland, the raw model is already near-unbiased on energy** (forest 1.2 %, northern 2.1 %).
   There is little bias to remove, so a correction fit on one year and applied to another is
   dominated by **year-to-year variability**, not a stable offset — it adds noise. Only the
   **coast** has a large, *persistent* under-prediction (~−4.5 %, stable across years, because
   coastal Ghana is sunnier than inland Ibadan), and that is precisely where correction wins.

The **linear** variant is worst: by refitting the slope on unreliable DNI/DHI it over-corrects,
nearly doubling northern energy error (2.10 → 4.25 %). **Prefer the additive offset; never the
slope refit here.**

## 6. What actually works — a gated, additive offset

The defensible policy from this experiment:

- **Apply an additive per-region offset _only_ where a region shows a material, temporally-stable
  _energy_ bias on its calibration years — in practice, the coastal sites (Accra, Cape Coast, and
  Takoradi if its offset proves stable).** There it moves annual energy error from ~4.5 % to
  ~0.5 %.
- **Use the raw prediction inland** (forest and north). The model is already within ~1–2 % on
  energy and correction only adds year-to-year noise.
- **Do not use the linear/slope recalibration** for energy — it is the worst option, especially
  in the north.
- Gate on a **stable energy bias**, not on GHI bias (GHI bias mispredicts energy improvement, per
  §5). With only 2–3 years of NSRDB this stability is hard to establish off the coast — another
  reason to correct conservatively.

## 7. Honest bottom line

The earlier advice — *"bias-correct per region before energy modelling"* — is **only half right**
for this PVLIB pipeline. It delivers a clear, ~3× energy-error reduction **on the coast**, where a
large stable offset exists, but is a **net wash-to-negative elsewhere**, because (a) the tilted-panel
energy model is DNI/DHI-driven while the correctable bias is in GHI, and (b) inland the model is
already near-unbiased so correction mostly transfers noise. **Confirmed: not "working better"
everywhere — better only where the bias is real, large, and stable (coastal Ghana), and best done
as a gentle additive offset rather than a slope refit.**

## 8. Caveats

- **14 regions; 1–2 calibration years.** Off the coast especially, a single calibration year is a
  thin basis for judging whether an offset is "stable" — completing the partial fetches would
  strengthen the gate.
- **One system geometry.** Fixed tilt = latitude, azimuth 180°, one module/inverter. A
  **horizontal** or GHI-dominated system (or a simple `GHI × PR` estimate) *would* respond to GHI
  correction — the DNI/DHI dominance in §5 is specific to the tilted PVLIB chain modelled here.
- **Annual RF only**, whole-year daylight energy. Seasonal models / other geometries not tested.

## 9. Reproduce

```powershell
python scripts/region_energy_bias.py   # prints the table + writes the results CSV
```
Prereqs: `models/` (Ibadan RF — run the original notebook), `datasets/<region>/` populated via
`python datasets/fetch_nsrdb_ghana.py --all`, and `datasets/CEC_Modules.csv` /
`datasets/CEC_Inverters.csv`. The script fits the offset/linear corrections on each region's
earlier year(s), tests on the held-out last year, and runs the notebook's PVLIB chain at each
region's own coordinates.

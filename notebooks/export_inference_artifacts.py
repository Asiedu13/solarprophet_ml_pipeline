"""
Export the deployable horizon models to disk for serving (the training->inference bridge).

The horizon experiments (nwp_ghana_experiment.py, nwp_ghana_weekly_experiment.py,
monthly_climatology_ceiling_experiment.py, rnn_weekly_experiment.py) train in-memory and keep only
metrics. This script REFITS the deployable arm on ALL available data (no hold-out — we want the best model
for production, and the held-out metrics are carried into the manifest as the honest accuracy record) and
writes everything the serving package loads, under models/horizon/:

  dayahead/{GHI,DNI,DHI}_rf.pkl + _scaler.pkl + features.json
  dayahead/residuals.json     per-target p10/p90 of (pred - actual) from an internal 80/20 chrono hold-out
                              (used to emit P10/P90 bands on the day-ahead endpoint)
  weekly/gru/{GHI,DNI,DHI}.pt + _norm.json + _residuals.json + arch.json
                              Stage-9 gapped GRU, pooled across cities+leads, retrained on ALL rows
                              (see notebooks/rnn_weekly_experiment.py:export_weekly_gru)
  monthly/climatology.csv     (city, month, GHI/DNI/DHI mean + p10/p90 across years)
  monthly/kclim.csv           (city, month, hour, kGHI/kDNI/kDHI) — lag fallback + monthly energy profile
  cities.json                 (city -> lat/lon/alt)
  systems.json                (named PV presets, using REAL CEC module/inverter names)
  manifest.json               (library versions, train windows, architectures per horizon, carried metrics)

Feature engineering goes through serving/features.py so serving matches training exactly.
Run:  python notebooks/export_inference_artifacts.py
"""
import os, sys, glob, json, shutil, time
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)          # for `from serving import features`
sys.path.insert(0, HERE)          # for `import rnn_weekly_experiment` (notebooks/ is not a package)
from serving import features as F   # shared feature builder

DAYA = os.path.join(ROOT, "datasets", "nwp_dayahead")
WEEK = os.path.join(ROOT, "datasets", "nwp_weekly")
POOL = os.path.join(ROOT, "datasets", "ghana_pooled", "merged_data.csv")
CEC_MOD = os.path.join(ROOT, "datasets", "CEC_Modules.csv")
CEC_INV = os.path.join(ROOT, "datasets", "CEC_Inverters.csv")
RES = os.path.join(ROOT, "results", "ghana")
OUT = os.path.join(ROOT, "models", "horizon")

RF_KW = dict(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1)
CS = {"GHI": "Clearsky GHI", "DNI": "Clearsky DNI", "DHI": "Clearsky DHI"}   # NSRDB clear-sky cols


def fit_and_save(train, feats, target, outdir):
    """Fit StandardScaler + RF on all rows; joblib.dump both. Returns nothing."""
    scaler = StandardScaler().fit(train[feats])
    model = RandomForestRegressor(**RF_KW)
    model.fit(scaler.transform(train[feats]), train[target + "_act"])
    joblib.dump(scaler, os.path.join(outdir, f"{target}_scaler.pkl"))
    joblib.dump(model, os.path.join(outdir, f"{target}_rf.pkl"))


def _dayahead_residuals(day: pd.DataFrame, feats: list[str]) -> dict:
    """Per-target p10/p90 of (pred - actual) from an internal chronological 80/20 hold-out on the day-ahead
    training frame. Used to emit calibrated P10/P90 bands at serve time. Fit on train->predict test — the
    shipped RF (fit on ALL rows) is a different model, but residuals of this size approximate its intervals.
    """
    day = day.sort_values("time").reset_index(drop=True)
    k = int(len(day) * 0.8)
    tr, te = day.iloc[:k], day.iloc[k:]
    out = {}
    for tgt in F.TARGETS:
        s = StandardScaler().fit(tr[feats])
        m = RandomForestRegressor(**RF_KW).fit(s.transform(tr[feats]), tr[tgt + "_act"])
        pred = np.clip(m.predict(s.transform(te[feats])), 0, None)
        r = pred - te[tgt + "_act"].values
        r = r[np.isfinite(r)]
        out[tgt] = {"p10": float(np.quantile(r, 0.10)), "p90": float(np.quantile(r, 0.90)),
                    "n": int(len(r))}
    return out


def export_dayahead():
    t0 = time.time()
    outdir = os.path.join(OUT, "dayahead"); os.makedirs(outdir, exist_ok=True)
    frames = [F.build_training_dayahead(pd.read_csv(fp)) for fp in sorted(glob.glob(os.path.join(DAYA, "*.csv")))]
    full = pd.concat(frames, ignore_index=True)
    # nwp cols = every forecast column that carries data (matches the experiment)
    nwp_cols = [c for c in full.columns if c.startswith("nwp_") and full[c].notna().any()]
    feats = F.feature_names_dayahead(nwp_cols)
    day = full[(full["Hour"] >= 7) & (full["Hour"] <= 18)]
    day = day.dropna(subset=list(set(feats + [t + "_act" for t in F.TARGETS])))
    # 1) residuals from a chronological 80/20 hold-out (honest intervals; separate model from the shipped one)
    residuals = _dayahead_residuals(day, feats)
    json.dump(residuals, open(os.path.join(outdir, "residuals.json"), "w"), indent=2)
    # 2) shipped RFs: refit on ALL rows
    for tgt in F.TARGETS:
        fit_and_save(day, feats, tgt, outdir)
    json.dump({"features": feats, "nwp_cols": nwp_cols, "n_train": int(len(day))},
              open(os.path.join(outdir, "features.json"), "w"), indent=2)
    print(f"  dayahead: {len(day)} rows, {len(feats)} feats -> {outdir}  [{time.time()-t0:.0f}s]", flush=True)


def export_weekly():
    """Weekly = the Stage-9 gapped GRU (pooled across cities and all 7 leads). Delegates to
    notebooks/rnn_weekly_experiment.run(export=True) which:
      - runs the benchmark (writes results/ghana/rnn_weekly.csv),
      - persists shipped GRU state_dicts + norm stats + per-lead residuals to models/horizon/weekly/gru/,
      - removes the deprecated per-lead RF dirs (models/horizon/weekly/leadN/).
    """
    t0 = time.time()
    # deferred so a slim env without torch can still run the other exports (they will error clearly here)
    import rnn_weekly_experiment as WGRU  # noqa: E402  (HERE was added to sys.path at module top)
    WGRU.run(export=True)
    print(f"  weekly (GRU) done  [{time.time()-t0:.0f}s]", flush=True)


def export_monthly():
    """Monthly climatology (city, month) + the (city, month, hour) clear-sky-index table."""
    outdir = os.path.join(OUT, "monthly"); os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(POOL)
    day = df[df[CS["GHI"]] > F.CSK].copy()
    day["k"] = 1.0
    for t in F.TARGETS:
        day["k" + t] = F.kindex(day[t].values, day[CS[t]].values)
    # (city, month) monthly-mean daytime irradiance + inter-annual p10/p90
    mrows = []
    monthly = day.groupby(["City", "Year", "Month"])[F.TARGETS].mean().reset_index()
    for (city, month), g in monthly.groupby(["City", "Month"]):
        rec = {"city": city, "month": int(month)}
        for t in F.TARGETS:
            rec[t] = float(g[t].mean())
            rec[f"{t}_p10"] = float(np.percentile(g[t], 10)) if len(g) > 1 else float(g[t].mean())
            rec[f"{t}_p90"] = float(np.percentile(g[t], 90)) if len(g) > 1 else float(g[t].mean())
        mrows.append(rec)
    pd.DataFrame(mrows).to_csv(os.path.join(outdir, "climatology.csv"), index=False)
    # (city, month, hour) clear-sky index — the diurnal shape, for lag fallback + energy profile
    kc = day.groupby(["City", "Month", "Hour"])[["kGHI", "kDNI", "kDHI"]].mean().reset_index()
    kc = kc.rename(columns={"City": "city", "Month": "month", "Hour": "hour"})
    kc.to_csv(os.path.join(outdir, "kclim.csv"), index=False)
    print(f"  monthly: {len(mrows)} city-month rows, kclim {len(kc)} rows -> {outdir}", flush=True)


def _load_cec_names(path):
    df = pd.read_csv(path)
    return df[~df["Name"].isin(["Units", "[0]"])].dropna(subset=["Name"]).reset_index(drop=True)


def _torch_version() -> str:
    try:
        import torch
        return torch.__version__
    except Exception:
        return "not-installed"


def export_registry():
    """cities.json + systems.json (real CEC names) + manifest.json."""
    # cities from the pooled dataset (same source the fetch used)
    d = pd.read_csv(POOL, usecols=["City", "Latitude", "Longitude", "Elevation"])
    g = d.groupby("City").agg(lat=("Latitude", "first"), lon=("Longitude", "first"),
                              alt=("Elevation", "first")).reset_index()
    cities = [{"city": r.City, "lat": round(float(r.lat), 4), "lon": round(float(r.lon), 4),
               "alt": float(r.alt)} for r in g.itertuples()]
    json.dump({"cities": cities}, open(os.path.join(OUT, "cities.json"), "w"), indent=2)

    # pick real CEC hardware: a large mono module + an inverter near 5 kW
    mods = _load_cec_names(CEC_MOD)
    mods["STC"] = pd.to_numeric(mods["STC"], errors="coerce")
    mono = mods[mods["Technology"].astype(str).str.contains("Mono", na=False)]
    module = (mono if len(mono) else mods).sort_values("STC", ascending=False).iloc[0]
    invs = _load_cec_names(CEC_INV)
    invs["Paco"] = pd.to_numeric(invs["Paco"], errors="coerce")
    inv5 = invs.iloc[(invs["Paco"] - 5000).abs().argsort()].iloc[0]
    # size the array to ~1.2x DC:AC (realistic) rather than a fixed count
    mps = max(1, round(float(inv5["Paco"]) * 1.2 / float(module["STC"])))
    spi = 1
    dc_kw = round(float(module["STC"]) * mps * spi / 1000.0, 3)
    systems = {
        "default_5kw": {"name": "default_5kw", "model": "cec",
                        "module": module["Name"], "inverter": inv5["Name"],
                        "surface_tilt": 6, "surface_azimuth": 180,
                        "modules_per_string": mps, "strings_per_inverter": spi},
        "default_1kw_pvwatts": {"name": "default_1kw_pvwatts", "model": "pvwatts",
                                "dc_capacity_kw": 1.0, "surface_tilt": 6, "surface_azimuth": 180},
    }
    json.dump({"systems": systems}, open(os.path.join(OUT, "systems.json"), "w"), indent=2)

    # manifest: versions + train windows + per-horizon architecture + carried held-out metrics
    manifest = {"exported": time.strftime("%Y-%m-%d"),
                "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__,
                             "pandas": pd.__version__, "torch": _torch_version()},
                "train_windows": {"dayahead": "2025", "weekly": "2025", "monthly": "2017-2019"},
                "architectures": {"dayahead": "rf_lag_nwp", "weekly": "gru_gapped_stage9",
                                  "monthly": "climatology"},
                "default_module": module["Name"], "default_inverter": inv5["Name"],
                "default_5kw_dc_kw": dc_kw, "metrics": {}}
    # per-horizon metrics carried from the held-out results CSVs (best-in-class arm per horizon)
    for name, fn, model in [("dayahead", "nwp_dayahead.csv", "lag_nwp"),
                            ("weekly", "rnn_weekly.csv", "rnn"),
                            ("monthly", "monthly_climatology.csv", "climatology")]:
        fp = os.path.join(RES, fn)
        if os.path.exists(fp):
            r = pd.read_csv(fp)
            key = "city" if "city" in r.columns else "scope"
            sub = r[(r[key] == "ALL") & (r["model"] == model)]
            keep = [c for c in ["lead", "lead_days", "target", "RMSE", "nRMSE", "R2"] if c in sub.columns]
            manifest["metrics"][name] = sub[keep].round(4).to_dict(orient="records")
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    print(f"  registry: {len(cities)} cities; module='{module['Name']}'; inverter='{inv5['Name']}'", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("exporting inference artifacts -> models/horizon/", flush=True)
    export_dayahead()
    export_weekly()
    export_monthly()
    export_registry()
    print(f"DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

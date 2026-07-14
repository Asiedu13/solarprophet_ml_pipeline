"""
DNI-improvement experiment for the 24 h day-ahead Ghana forecast.

DNI (direct beam) is the weakest day-ahead component (nRMSE ~0.72, R2 ~0.43) because it behaves like
a near-switch (a thin cloud on the sun kills the beam) that an RMSE-fit RF smooths away, and because
day-ahead has no view of tomorrow's clouds/aerosol. This script tests, WITH NO NEW DATA, how much of
that gap is recoverable by changing the target and the learner:

  current   RF regressing raw DNI (what ghana_dayahead_pipeline.py ships)
  rf_csi    RF regressing the clear-sky index k = DNI/ClearskyDNI, then DNI = k_hat * ClearskyDNI(tau)
  hgb_csi   HistGradientBoosting on the same clear-sky index (captures DNI's sharp/skewed response)
  decomp    forecast GHI (easier), then derive DNI via the Erbs GHI->DNI separation model
  smart     smart-persistence baseline (reference)

Same features, same per-city chronological 80/20 hold-out as the day-ahead model (reused from
ghana_dayahead_pipeline.py). Writes results/ghana/ghana_dni_experiment.csv and prints a verdict.

Run:  python notebooks/ghana_dni_experiment.py     (GHANA_QUICK=1 for a fast smoke run)
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ghana_dayahead_pipeline as D          # reuse features / split / metrics (also os.chdir(ROOT))

QUICK = os.environ.get("GHANA_QUICK") == "1"
CSK = 10.0                                    # W/m^2 clear-sky-DNI floor for a valid index
CSDNI = "Clearsky DNI"
OUT = "results/ghana/ghana_dni_experiment.csv"
N_EST = 40 if QUICK else 100
CAP = 120000 if QUICK else None

try:
    import pvlib
    HAVE_PVLIB = True
except Exception as e:
    HAVE_PVLIB = False
    print("pvlib unavailable -> skipping Erbs decomposition. Reason:", e, flush=True)


def k_dni(df):
    cs = df[CSDNI].values
    return np.where(cs > CSK, np.clip(df["DNI"].values / np.where(cs > 0, cs, 1), 0, 1.2), 0.0)


def rf(n=N_EST):
    return RandomForestRegressor(n_estimators=n, min_samples_leaf=5, random_state=42, n_jobs=-1)


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pool = pd.read_csv(D.POOL)
    day = D.clean_daytime(D.build_features(pool)).dropna(subset=D.FEATURES + D.TARGETS)
    train, test = D.temporal_split(day, 0.8)
    if CAP and len(train) > CAP:
        train = train.sample(CAP, random_state=42)
    print(f"[{time.time()-t0:5.0f}s] train={len(train)} test={len(test)}", flush=True)

    F = D.FEATURES
    fs = StandardScaler().fit(train[F])
    Xtr, Xte = fs.transform(train[F]), fs.transform(test[F])
    cs_dni_te = test[CSDNI].values

    preds = {}

    # -- current: RF on raw DNI
    m = rf().fit(Xtr, train["DNI"]); preds["current"] = np.clip(m.predict(Xte), 0, None)
    print(f"[{time.time()-t0:5.0f}s] current (RF raw DNI) done", flush=True)

    # -- rf_csi: RF on clear-sky index, reconstruct
    ktr = k_dni(train)
    m = rf().fit(Xtr, ktr); preds["rf_csi"] = np.clip(m.predict(Xte), 0, 1.2) * cs_dni_te
    print(f"[{time.time()-t0:5.0f}s] rf_csi (RF on clear-sky index) done", flush=True)

    # -- hgb_csi: HistGradientBoosting on clear-sky index
    hgb = HistGradientBoostingRegressor(max_iter=100 if QUICK else 500, learning_rate=0.05,
                                        max_leaf_nodes=63, l2_regularization=1.0, random_state=42)
    hgb.fit(Xtr, ktr); preds["hgb_csi"] = np.clip(hgb.predict(Xte), 0, 1.2) * cs_dni_te
    print(f"[{time.time()-t0:5.0f}s] hgb_csi (GBM on clear-sky index) done", flush=True)

    # -- decomp: forecast GHI, derive DNI via Erbs
    if HAVE_PVLIB:
        mg = rf().fit(Xtr, train["GHI"]); ghi_pred = np.clip(mg.predict(Xte), 0, None)
        doy = pd.to_datetime(dict(year=test["Year"], month=test["Month"], day=test["Day"])).dt.dayofyear
        erbs = pvlib.irradiance.erbs(ghi_pred, test["Solar Zenith Angle"].values, doy.values)
        preds["decomp"] = np.nan_to_num(np.clip(np.asarray(erbs["dni"]), 0, None))
        print(f"[{time.time()-t0:5.0f}s] decomp (GHI->DNI Erbs) done", flush=True)

    # -- smart persistence reference
    preds["smart"] = np.clip(test["kDNI_lag"].values * cs_dni_te, 0, None)

    # ---- metrics (overall + per city)
    R = test[["City", "Latitude", "DNI"]].copy()
    for name, p in preds.items():
        R[name] = p
    rows = []
    for city, g in list(R.groupby("City")) + [("ALL", R)]:
        lat = round(g["Latitude"].iloc[0], 2) if city != "ALL" else np.nan
        for name in preds:
            mt = D.metrics(g["DNI"].values, g[name].values)
            rows.append(dict(model=name, city=city, lat=lat, n=mt["n"],
                             RMSE=mt["RMSE"], nRMSE=mt["nRMSE"], R2=mt["R2"]))
    res = pd.DataFrame(rows)
    base = res[(res.city == "ALL")].set_index("model")["RMSE"]
    res["skill_vs_current"] = res.apply(
        lambda r: 1 - r["RMSE"] / base["current"] if r.city == "ALL" else np.nan, axis=1)
    res.to_csv(OUT, index=False)

    # ---- verdict
    a = res[res.city == "ALL"].set_index("model")
    order = [m for m in ["current", "rf_csi", "hgb_csi", "decomp", "smart"] if m in a.index]
    print("\n== DNI day-ahead, overall (test set) ==")
    print(f"{'model':10s} {'RMSE':>7s} {'nRMSE':>7s} {'R2':>7s} {'vs current':>11s}")
    for mname in order:
        r = a.loc[mname]
        tag = "" if mname == "current" else f"{(a.loc['current','RMSE']-r['RMSE'])/a.loc['current','RMSE']*100:+5.1f}% RMSE"
        print(f"{mname:10s} {r['RMSE']:7.1f} {r['nRMSE']:7.3f} {r['R2']:7.3f} {tag:>11s}")
    best = a.drop(index="smart", errors="ignore")["RMSE"].idxmin()
    print(f"\nBest model by DNI RMSE: {best}  "
          f"(RMSE {a.loc[best,'RMSE']:.1f}, nRMSE {a.loc[best,'nRMSE']:.3f}, R2 {a.loc[best,'R2']:.3f})")
    if best == "current":
        print("VERDICT: no method beat the current raw-DNI RF.")
    else:
        imp = (a.loc['current', 'RMSE'] - a.loc[best, 'RMSE']) / a.loc['current', 'RMSE'] * 100
        print(f"VERDICT: '{best}' improves DNI RMSE by {imp:.1f}% and R2 "
              f"{a.loc['current','R2']:.3f} -> {a.loc[best,'R2']:.3f}.")
    print(f"\nwrote {OUT}  |  DONE in {time.time()-t0:.0f}s (QUICK={QUICK})", flush=True)


if __name__ == "__main__":
    main()
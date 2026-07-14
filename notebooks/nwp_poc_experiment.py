"""
NWP proof-of-concept: does +24h forecast weather fix day-ahead DNI?

Trains, on the same per-city chronological 80/20 hold-out, four predictors for 2025 over 3 cities:
  lag_only  RF on geometry/clearsky (pvlib) + lagged actuals (tau-24h)   -- reproduces the day-ahead floor
  lag_nwp   RF on the same features PLUS the +24h NWP forecast block      -- the test
  raw_nwp   Open-Meteo's own forecast irradiance, used directly           -- pure-physics baseline (no ML)
  smart     smart persistence: k(tau-24) * clearsky(tau)                  -- reference

Focus is DNI (the weak component); GHI/DHI reported for context. Writes results/ghana/nwp_poc.csv.

Run:  python notebooks/nwp_poc_experiment.py
"""
import os, glob, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import pvlib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "datasets", "nwp_poc")
OUT = os.path.join(ROOT, "results", "ghana", "nwp_poc.csv")
CSK = 10.0
ALT = {"accra": 61, "tamale": 173, "bolgatanga": 201}
TARGETS = ["DNI", "GHI", "DHI"]
CSCOL = {"GHI": "cs_ghi", "DNI": "cs_dni", "DHI": "cs_dhi"}
RAWNWP = {"GHI": "nwp_shortwave_radiation", "DNI": "nwp_direct_normal_irradiance",
          "DHI": "nwp_diffuse_radiation"}
KNOWN = ["Month", "Day", "Hour", "lat", "zenith", "cs_ghi", "cs_dni", "cs_dhi"]
LAG = ["GHI_act_lag", "DNI_act_lag", "DHI_act_lag", "kGHI_lag", "kDNI_lag", "kDHI_lag"]


def metrics(yt, yp):
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp); yt, yp = yt[m], yp[m]
    rmse = np.sqrt(mean_squared_error(yt, yp)); mean = yt.mean()
    return dict(n=len(yt), RMSE=rmse, nRMSE=rmse / mean if mean else np.nan, R2=r2_score(yt, yp))


def build_city(df, lat, lon, alt):
    df = df.sort_values("time").reset_index(drop=True)
    t = pd.DatetimeIndex(pd.to_datetime(df["time"])).tz_localize("UTC")
    loc = pvlib.location.Location(lat, lon, "UTC", alt)
    cs = loc.get_clearsky(t, model="ineichen")
    sp = loc.get_solarposition(t)
    df["cs_ghi"], df["cs_dni"], df["cs_dhi"] = cs["ghi"].values, cs["dni"].values, cs["dhi"].values
    df["zenith"] = sp["zenith"].values
    df["Month"], df["Day"], df["Hour"] = t.month, t.day, t.hour
    for c in TARGETS:                                   # clear-sky index of the ACTUALS
        csc = df[CSCOL[c]].values
        df["k" + c] = np.where(csc > CSK, np.clip(df[c + "_act"].values / np.where(csc > 0, csc, 1), 0, 1.5), 0.0)
    for b in ["GHI_act", "DNI_act", "DHI_act", "kGHI", "kDNI", "kDHI"]:
        df[b + "_lag"] = df[b].shift(24)                # +24h day-ahead lag (issue time tau-24h)
    return df


def temporal_split(df, frac=0.8):
    tr, te = [], []
    for _, g in df.groupby("city"):
        g = g.sort_values("time")
        k = int(len(g) * frac)
        tr.append(g.iloc[:k]); te.append(g.iloc[k:])
    return pd.concat(tr), pd.concat(te)


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    frames = []
    for fp in sorted(glob.glob(os.path.join(DATA, "*.csv"))):
        city = os.path.splitext(os.path.basename(fp))[0]
        d = pd.read_csv(fp)
        frames.append(build_city(d, d["lat"].iloc[0], d["lon"].iloc[0], ALT.get(city, 100)))
    full = pd.concat(frames, ignore_index=True)

    # keep only forecast columns that actually carry data (cloud_cover_low/mid/high are empty in archive)
    nwp_cols = [c for c in full.columns if c.startswith("nwp_") and full[c].notna().any()]
    feat_lag = KNOWN + LAG
    feat_nwp = KNOWN + LAG + nwp_cols
    day = full[(full["Hour"] >= 7) & (full["Hour"] <= 18)]
    day = day.dropna(subset=list(set(feat_nwp + [t + "_act" for t in TARGETS])))
    train, test = temporal_split(day, 0.8)
    print(f"[{time.time()-t0:4.0f}s] daytime rows train={len(train)} test={len(test)}  "
          f"nwp features={len(nwp_cols)}", flush=True)

    def fit_predict(feats, target):
        fs = StandardScaler().fit(train[feats])
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1)
        m.fit(fs.transform(train[feats]), train[target + "_act"])
        return np.clip(m.predict(fs.transform(test[feats])), 0, None)

    rows = []
    P = {}
    for tgt in TARGETS:
        P[("lag_only", tgt)] = fit_predict(feat_lag, tgt)
        P[("lag_nwp", tgt)] = fit_predict(feat_nwp, tgt)
        P[("raw_nwp", tgt)] = np.clip(test[RAWNWP[tgt]].values, 0, None)
        P[("smart", tgt)] = np.clip(test["k" + tgt + "_lag"].values * test[CSCOL[tgt]].values, 0, None)
        print(f"[{time.time()-t0:4.0f}s] trained {tgt}", flush=True)

    T = test.reset_index(drop=True)
    for scope in ["ALL"] + sorted(T["city"].unique()):
        sel = slice(None) if scope == "ALL" else (T["city"].values == scope)
        for (model, tgt), pred in P.items():
            mt = metrics(T[tgt + "_act"].values[sel] if scope != "ALL" else T[tgt + "_act"].values,
                         pred[sel] if scope != "ALL" else pred)
            rows.append(dict(model=model, target=tgt, city=scope, **mt))
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)

    # ---- verdict (DNI, overall)
    a = res[(res.city == "ALL")].set_index(["model", "target"])
    print("\n== NWP POC results (overall test set) ==")
    for tgt in TARGETS:
        print(f"\n {tgt}:")
        for model in ["lag_only", "lag_nwp", "raw_nwp", "smart"]:
            r = a.loc[(model, tgt)]
            print(f"   {model:9s} RMSE {r['RMSE']:6.1f}  nRMSE {r['nRMSE']:.3f}  R2 {r['R2']:6.3f}")
    lo, ln = a.loc[("lag_only", "DNI")], a.loc[("lag_nwp", "DNI")]
    dr = (lo["RMSE"] - ln["RMSE"]) / lo["RMSE"] * 100
    print(f"\nVERDICT (DNI): lag+NWP vs lag-only -> RMSE {lo['RMSE']:.1f} -> {ln['RMSE']:.1f} "
          f"({dr:+.1f}%), nRMSE {lo['nRMSE']:.3f} -> {ln['nRMSE']:.3f}, R2 {lo['R2']:.3f} -> {ln['R2']:.3f}")
    print(f"(reference: same-time 'perfect weather' DNI ceiling nRMSE ~0.40)")
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}  |  DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

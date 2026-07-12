"""
24-hour DAY-AHEAD Ghana solar forecast (lag-feature model).

Unlike ghana_pooled_pipeline.py (a same-timestamp weather->irradiance regression that needs the
target hour's actual weather), this model forecasts an hour's GHI/DNI/DHI using ONLY information
available >= 24 h earlier, plus the target hour's clear-sky geometry (Solar Zenith Angle +
Clearsky GHI/DNI/DHI), which is known in advance from astronomy. No NWP weather forecasts are used
-- we have only historical NSRDB observations -- so the model forecasts from LAGGED observations and
is benchmarked against persistence baselines.

Single-stage: the two-stage clr->cld chain is dropped because the clear-sky targets at the forecast
time are known analytically (nothing to predict in stage 1).

H is the forecast horizon in hourly steps (default 24). It is kept as a constant so this same script
generalizes to longer horizons later (the deferred weekly experiment).

Outputs:
  models/ghana_dayahead/            RF artifacts (model + scalers)
  results/ghana/ghana_dayahead.csv  per-city metrics for RF + the three baselines

Env:
  GHANA_QUICK=1   fast smoke: 40 trees + 120k-row training cap

Run:  python notebooks/ghana_dayahead_pipeline.py
"""
import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
QUICK = os.environ.get("GHANA_QUICK") == "1"

H = 24                     # forecast horizon (hourly steps) -> 24 h day-ahead
CS_MIN = 1.0               # W/m^2 clear-sky floor for a valid clear-sky index
POOL = "datasets/ghana_pooled/merged_data.csv"
MODEL_DIR = "models/ghana_dayahead"
OUT = "results/ghana/ghana_dayahead.csv"

TARGETS = ["DHI", "DNI", "GHI"]
CS = {"GHI": "Clearsky GHI", "DNI": "Clearsky DNI", "DHI": "Clearsky DHI"}

# known-in-advance features for the TARGET time tau (astronomy / calendar / clear-sky physics)
KNOWN = ["Month", "Day", "Hour", "Latitude", "Longitude", "Elevation",
         "Solar Zenith Angle", "Clearsky GHI", "Clearsky DNI", "Clearsky DHI"]
# observed channels lagged to the issue time (tau - H) and earlier
LAG_BASES = ["GHI", "DNI", "DHI", "Temperature", "Dew Point", "Relative Humidity",
             "Pressure", "Precipitable Water", "Wind Speed", "Wind Direction", "Cloud Type",
             "kGHI", "kDNI", "kDHI"]


# ------------------------------------------------------------------ helpers
def clean_daytime(df):
    """daytime targets only, drop gap-filled (Fill Flag 4), tidy infinities."""
    df = df.loc[(df["Hour"] >= 7) & (df["Hour"] <= 18)].replace([np.inf, -np.inf], np.nan)
    return df.query("`Fill Flag` != 4")


def temporal_split(df, frac=0.8):
    """per-city chronological split: first frac -> train, tail -> holdout (same as Strategy 2)."""
    tr, te = [], []
    for _, g in df.groupby("City"):
        g = g.sort_values(["Year", "Month", "Day", "Hour"]).reset_index(drop=True)
        k = int(len(g) * frac)
        tr.append(g.iloc[:k]); te.append(g.iloc[k:])
    return pd.concat(tr, ignore_index=True), pd.concat(te, ignore_index=True)


def metrics(y_true, y_pred):
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    rmse = np.sqrt(mean_squared_error(yt, yp)); mean = yt.mean()
    return dict(RMSE=rmse, MAE=mean_absolute_error(yt, yp),
                nRMSE=rmse / mean if mean else np.nan, R2=r2_score(yt, yp), n=len(yt))


def build_features(pool):
    """Lags computed on the FULL 24h series per city (so shift(H) is exactly H hours),
    then daytime targets are filtered afterwards."""
    df = pool.sort_values(["City", "Year", "Month", "Day", "Hour"]).reset_index(drop=True)
    # per-component clear-sky index k = actual / clearsky (guarded, clipped)
    for c in TARGETS:
        cs = df[CS[c]]
        df["k" + c] = np.where(cs > CS_MIN, (df[c] / cs).clip(0, 1.5), 0.0)
    g = df.groupby("City")
    for b in LAG_BASES:
        df[b + "_lag"] = g[b].shift(H)                       # value at issue time tau-H
    df["kGHI_lag48"] = g["kGHI"].shift(2 * H)                 # 2 days back (trend)
    df["kGHI_roll"] = g["kGHI"].transform(                    # mean k over [tau-2H .. tau-H]
        lambda s: s.shift(H).rolling(H, min_periods=max(6, H // 4)).mean())
    return df


FEATURES = KNOWN + [b + "_lag" for b in LAG_BASES] + ["kGHI_lag48", "kGHI_roll"]


# ------------------------------------------------------------------ baselines
def baseline_pred(df, kind):
    """Predictions for a persistence/reference baseline, as an (n x 3) array over TARGETS."""
    out = np.empty((len(df), 3))
    for i, c in enumerate(TARGETS):
        if kind == "naive_persistence":            # same hour yesterday, raw irradiance
            out[:, i] = df[c + "_lag"].values
        elif kind == "smart_persistence":          # carry clear-sky index forward
            out[:, i] = (df["k" + c + "_lag"].values * df[CS[c]].values)
        elif kind == "clearsky":                   # clear-sky reference (k = 1)
            out[:, i] = df[CS[c]].values
    return out


# ------------------------------------------------------------------ run
def main():
    t0 = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pool = pd.read_csv(POOL)
    print(f"[{time.time()-t0:5.0f}s] pool rows={len(pool)}  cities={pool['City'].nunique()}", flush=True)

    feat = build_features(pool)
    day = clean_daytime(feat).dropna(subset=FEATURES + TARGETS)
    print(f"[{time.time()-t0:5.0f}s] day-ahead usable rows={len(day)} (features+lags complete)", flush=True)

    train, test = temporal_split(day, 0.8)
    print(f"[{time.time()-t0:5.0f}s] train={len(train)}  test={len(test)}", flush=True)

    # ---- train RF on the training split only
    tr = train
    if QUICK and len(tr) > 120000:
        tr = tr.sample(120000, random_state=42)
    n_est = 40 if QUICK else 100
    fs = StandardScaler().fit(tr[FEATURES]); ts = MinMaxScaler().fit(tr[TARGETS])
    # min_samples_leaf keeps the model to a sane size (fully-grown trees on 136k rows are ~GBs)
    # and curbs overfitting with negligible accuracy cost.
    rf = MultiOutputRegressor(RandomForestRegressor(
        n_estimators=n_est, min_samples_leaf=5, random_state=42, n_jobs=-1))
    rf.fit(fs.transform(tr[FEATURES]), ts.transform(tr[TARGETS]))
    joblib.dump(rf, f"{MODEL_DIR}/dayahead_h{H}_rf.pkl")
    joblib.dump(fs, f"{MODEL_DIR}/feature_scaler_dayahead_h{H}_rf.pkl")
    joblib.dump(ts, f"{MODEL_DIR}/target_scaler_dayahead_h{H}_rf.pkl")
    print(f"[{time.time()-t0:5.0f}s] RF trained ({n_est} trees, {len(tr)} rows) + saved", flush=True)

    # ---- predictions on the held-out tail
    rf_pred = ts.inverse_transform(rf.predict(fs.transform(test[FEATURES])))
    preds = {"rf": rf_pred,
             "smart_persistence": baseline_pred(test, "smart_persistence"),
             "naive_persistence": baseline_pred(test, "naive_persistence"),
             "clearsky": baseline_pred(test, "clearsky")}

    # ---- per-city, per-method, per-target metrics
    rows = []
    for city, gi in test.groupby("City"):
        idx = gi.index
        pos = test.index.get_indexer(idx)
        lat = round(gi["Latitude"].iloc[0], 2)
        for method, P in preds.items():
            for i, c in enumerate(TARGETS):
                m = metrics(gi[c].values, P[pos, i])
                rows.append(dict(method=method, horizon_h=H, city=city, lat=lat,
                                 target=c, n=m["n"], RMSE=m["RMSE"], nRMSE=m["nRMSE"], R2=m["R2"]))
    res = pd.DataFrame(rows)

    # ---- skill score S = 1 - RMSE_method / RMSE_smart_persistence (per city, target)
    sp = (res[res.method == "smart_persistence"]
          .set_index(["city", "target"])["RMSE"].rename("RMSE_sp"))
    res = res.join(sp, on=["city", "target"])
    res["skill_vs_smart"] = 1 - res["RMSE"] / res["RMSE_sp"]
    res = res.drop(columns="RMSE_sp")
    res.to_csv(OUT, index=False)
    print(f"[{time.time()-t0:5.0f}s] wrote {OUT}  ({len(res)} rows)", flush=True)

    # ---- console summary (overall = mean across cities, annual)
    print("\n== 24 h DAY-AHEAD, mean over 16 cities (RMSE / nRMSE / R2 | skill vs smart-persistence) ==")
    for c in TARGETS:
        print(f"  {c}:")
        for method in ["rf", "smart_persistence", "naive_persistence", "clearsky"]:
            d = res[(res.method == method) & (res.target == c)]
            print(f"    {method:18s} RMSE {d.RMSE.mean():6.1f}  nRMSE {d.nRMSE.mean():.3f}  "
                  f"R2 {d.R2.mean():.3f}  skill {d.skill_vs_smart.mean():+.3f}")
    print(f"\nDONE in {time.time()-t0:.0f}s  (QUICK={QUICK}, H={H})", flush=True)


if __name__ == "__main__":
    main()

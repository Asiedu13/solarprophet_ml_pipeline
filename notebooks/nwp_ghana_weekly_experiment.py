"""
Weekly (168h) forecast experiment: how far out does NWP forecast weather keep day-ahead skill?

Trains 7 DIRECT per-lead models (forecast distance = 1..7 days) for all 16 Ghana cities on a pooled
per-city chronological 80/20 hold-out over 2025. For each lead N the model sees:
  * geometry/clear-sky at the target hour tau (pvlib) -- known in advance at every lead
  * the NWP forecast issued ~N days earlier (nwp_<var>_day{N})  -- weakens with lead
  * lagged actuals at tau-24N                                    -- the same-hour-N-days-ago reference

and is compared, at each lead, against these arms:
  lag_only : RF on geometry/clear-sky + lags only (NO forecast) -- the NWP-free floor
  raw_nwp  : Open-Meteo forecast irradiance used directly       -- pure physics, no ML
  smart    : smart persistence  k(tau-24N) * clearsky(tau)      -- decays toward climatology with lead
  clim     : climatology        k_clim(city,month,hour) * clearsky(tau)  -- seasonal normal (lead-indep.)
  clear    : clear-sky          clearsky(tau)  (k = 1)

The HEADLINE is skill of lag+NWP over lag_only -- the marginal value of the forecast at each lead, which
must decay as the forecast anomaly signal dies. (skill_vs_clim is also reported but, once the seasonal
cycle both sides share is accounted for, is a weaker discriminator.) Split is an interleaved every-5th-day
hold-out so all 12 months appear in both train and test; a single-year chronological tail-split starves
the (city,month,hour) climatology baseline of Nov/Dec and produces a spurious flat curve.

Writes results/ghana/nwp_weekly.csv. Run:  python notebooks/nwp_ghana_weekly_experiment.py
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
DATA = os.path.join(ROOT, "datasets", "nwp_weekly")
OUT = os.path.join(ROOT, "results", "ghana", "nwp_weekly.csv")
CSK = 10.0
LEADS = list(range(1, 8))
TARGETS = ["DNI", "GHI", "DHI"]
CSCOL = {"GHI": "cs_ghi", "DNI": "cs_dni", "DHI": "cs_dhi"}
RAWNWP = {"GHI": "shortwave_radiation", "DNI": "direct_normal_irradiance", "DHI": "diffuse_radiation"}
NWP_BASE = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation",
            "cloud_cover", "temperature_2m", "relative_humidity_2m"]
KNOWN = ["Month", "Day", "Hour", "lat", "zenith", "cs_ghi", "cs_dni", "cs_dhi"]
LAG_BASES = ["GHI_act", "DNI_act", "DHI_act", "kGHI", "kDNI", "kDHI"]


def metrics(yt, yp):
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp); yt, yp = yt[m], yp[m]
    rmse = np.sqrt(mean_squared_error(yt, yp)); mean = yt.mean()
    return dict(n=len(yt), RMSE=rmse, MAE=mean_absolute_error(yt, yp),
                nRMSE=rmse / mean if mean else np.nan, R2=r2_score(yt, yp))


def build_city(df, lat, lon, alt):
    df = df.sort_values("time").reset_index(drop=True)
    t = pd.DatetimeIndex(pd.to_datetime(df["time"])).tz_localize("UTC")
    loc = pvlib.location.Location(lat, lon, "UTC", alt)
    cs = loc.get_clearsky(t, model="ineichen")
    sp = loc.get_solarposition(t)
    df["cs_ghi"], df["cs_dni"], df["cs_dhi"] = cs["ghi"].values, cs["dni"].values, cs["dhi"].values
    df["zenith"] = sp["zenith"].values
    df["Month"], df["Day"], df["Hour"] = t.month, t.day, t.hour
    for c in TARGETS:                                     # clear-sky index of the ACTUALS
        csc = df[CSCOL[c]].values
        df["k" + c] = np.where(csc > CSK, np.clip(df[c + "_act"].values / np.where(csc > 0, csc, 1), 0, 1.5), 0.0)
    for n in LEADS:                                       # per-lead day-ahead lags (issue time tau-24N)
        for b in LAG_BASES:
            df[f"{b}_lag{n}"] = df[b].shift(24 * n)
    return df


def interleaved_split(df):
    """Hold out every 5th calendar day (~20%) per city. A chronological tail-split on a single year
    leaves the test months (Nov/Dec) absent from train, which starves the (city,Month,Hour) climatology
    baseline. Interleaving by day-of-year keeps all 12 months in BOTH splits so k_clim is fully populated.
    Whole days go to one side, so within-day hours never straddle the split; the only leakage is mild
    day-to-day adjacency at block edges (disclosed as a caveat for this diagnostic study)."""
    doy = pd.DatetimeIndex(pd.to_datetime(df["time"])).dayofyear
    test_mask = (doy % 5 == 0)
    return df[~test_mask], df[test_mask]


def climatology_pred(train, test, target):
    """k_clim by (city, Month, Hour) fit on TRAIN only -> applied to test; * clearsky(tau)."""
    key = ["city", "Month", "Hour"]
    kc = train.groupby(key)["k" + target].mean().rename("k_clim").reset_index()
    glob = train["k" + target].mean()
    m = test[key].merge(kc, on=key, how="left")["k_clim"].fillna(glob).values
    return np.clip(m * test[CSCOL[target]].values, 0, None)


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    frames = []
    for fp in sorted(glob.glob(os.path.join(DATA, "*.csv"))):
        d = pd.read_csv(fp)
        frames.append(build_city(d, d["lat"].iloc[0], d["lon"].iloc[0], d["alt"].iloc[0]))
    full = pd.concat(frames, ignore_index=True)
    full = full[(full["Hour"] >= 7) & (full["Hour"] <= 18)]
    print(f"[{time.time()-t0:4.0f}s] loaded {len(frames)} cities  daytime rows={len(full)}", flush=True)

    def fit_predict(train, test, feats, target):
        fs = StandardScaler().fit(train[feats])
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1)
        m.fit(fs.transform(train[feats]), train[target + "_act"])
        return np.clip(m.predict(fs.transform(test[feats])), 0, None)

    rows = []
    for n in LEADS:
        nwp_cols = [f"nwp_{v}_day{n}" for v in NWP_BASE]
        nwp_cols = [c for c in nwp_cols if c in full.columns and full[c].notna().any()]
        lag_cols = [f"{b}_lag{n}" for b in LAG_BASES]
        feats = KNOWN + lag_cols + nwp_cols               # lag + NWP forecast block
        lag_feats = KNOWN + lag_cols                       # lag_only: geometry/clearsky + lags, no NWP
        need = list(set(feats + [t + "_act" for t in TARGETS]))
        day = full.dropna(subset=need)
        if len(day) == 0:
            print(f"[{time.time()-t0:4.0f}s] lead {n}: no usable rows (nwp cols={len(nwp_cols)}) -- skip",
                  flush=True); continue
        train, test = interleaved_split(day)

        P = {}
        for tgt in TARGETS:
            P[("lag_nwp", tgt)] = fit_predict(train, test, feats, tgt)
            P[("lag_only", tgt)] = fit_predict(train, test, lag_feats, tgt)   # NWP-free floor
            rawcol = f"nwp_{RAWNWP[tgt]}_day{n}"                              # forecast used directly
            P[("raw_nwp", tgt)] = np.clip(test[rawcol].values, 0, None)
            P[("smart", tgt)] = np.clip(test[f"k{tgt}_lag{n}"].values * test[CSCOL[tgt]].values, 0, None)
            P[("clim", tgt)] = climatology_pred(train, test, tgt)
            P[("clear", tgt)] = np.clip(test[CSCOL[tgt]].values, 0, None)
        T = test.reset_index(drop=True)
        lat_of = T.groupby("city")["lat"].first()
        for scope in ["ALL"] + sorted(T["city"].unique()):
            sel = np.ones(len(T), bool) if scope == "ALL" else (T["city"].values == scope)
            lat = np.nan if scope == "ALL" else round(float(lat_of[scope]), 2)
            for (model, tgt), pred in P.items():
                mt = metrics(T[tgt + "_act"].values[sel], pred[sel])
                rows.append(dict(lead_days=n, model=model, target=tgt, city=scope, lat=lat, **mt))
        print(f"[{time.time()-t0:4.0f}s] lead {n}: nwp cols={len(nwp_cols)}  "
              f"train={len(train)} test={len(test)}  done", flush=True)

    res = pd.DataFrame(rows)
    # skill of each model vs three references (per lead, city, target).
    # skill_vs_lagonly is the HEADLINE: the marginal value of the NWP forecast over the NWP-free floor,
    # which -- unlike skill_vs_clim -- must decay as the forecast anomaly signal dies with lead.
    for base, name in [("lag_only", "skill_vs_lagonly"), ("clim", "skill_vs_clim"),
                       ("smart", "skill_vs_smart")]:
        b = (res[res.model == base].set_index(["lead_days", "city", "target"])["RMSE"].rename("b"))
        res = res.join(b, on=["lead_days", "city", "target"])
        res[name] = 1 - res["RMSE"] / res["b"]
        res = res.drop(columns="b")
    res.to_csv(OUT, index=False)

    # ---- decay read-out (overall = pooled city='ALL')
    a = res[res.city == "ALL"]
    print("\n== WEEKLY decay: marginal value of NWP forecast (lag+NWP over lag_only), pooled 16 cities ==")
    for tgt in TARGETS:
        print(f"\n {tgt}  (lead : lag_only nRMSE -> lag+NWP nRMSE   skill/lag_only  R2   skill/clim):")
        for n in LEADS:
            r = a[(a.lead_days == n) & (a.model == "lag_nwp") & (a.target == tgt)]
            lo = a[(a.lead_days == n) & (a.model == "lag_only") & (a.target == tgt)]
            if len(r) and len(lo):
                r, lo = r.iloc[0], lo.iloc[0]
                print(f"   d{n}:  {lo.nRMSE:.3f} -> {r.nRMSE:.3f}   "
                      f"skill/lag_only {r.skill_vs_lagonly:+.3f}  R2 {r.R2:6.3f}  "
                      f"skill/clim {r.skill_vs_clim:+.3f}")
        # useful horizon: last lead where the NWP forecast still adds value over the lag-only floor
        beats = [n for n in LEADS
                 if len(a[(a.lead_days == n) & (a.model == "lag_nwp") & (a.target == tgt)]) and
                 a[(a.lead_days == n) & (a.model == "lag_nwp") & (a.target == tgt)].iloc[0].skill_vs_lagonly > 0]
        print(f"   -> useful horizon (NWP adds value over lag-only > 0): out to day {max(beats) if beats else 0}")
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}  |  DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

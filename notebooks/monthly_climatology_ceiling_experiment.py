"""
Monthly solar forecast for Ghana: the CLIMATOLOGY regime and its predictability ceiling.

Motivation (from the weekly study, docs/2026-07-15-ghana-weekly-forecast.md): the marginal skill of
forecast weather decays to ~1-4% by day 7 and heads to zero -- deterministic NWP has essentially no
anomaly skill past ~10-14 days. So a MONTHLY forecast is not an extended-weather problem. At a 2-4 week
lead there is no "tomorrow's clouds" signal; what stays predictable is the SEASONAL CYCLE (the sun's
annual march + the wet/dry/Harmattan climatology), plus a small inter-annual anomaly that only slow
drivers (ENSO, monsoon onset) carry. This script quantifies exactly that split.

Target: monthly-mean DAYTIME irradiance (GHI/DNI/DHI, W/m2) per (city, year, month) -- the unit a monthly
forecast is scored on, and a direct proxy for deliverable energy. Daytime = Clearsky GHI > 10 W/m2
(mirrors CSK=10 in the weekly experiment).

Design: LEAVE-ONE-YEAR-OUT over Ghana NSRDB 2017-2019 (datasets/ghana_pooled/merged_data.csv). For each
held-out year we forecast every month from the OTHER years and score four benchmarks:
  climatology            -- mean of that (city, month) over the other years. THE DEPLOYABLE FORECASTER.
  year_persistence       -- same (city, month) from the previous calendar year (naive inter-annual carry).
  prevmonth_persistence  -- this year's previous calendar month (does last month carry?).
  clearsky               -- monthly-mean clear-sky (astronomy only, no atmosphere): the geometry ceiling.

The headline numbers:
  * climatology R2  = the SEASONAL-CYCLE share of monthly-mean variance (expected high -- the sun dominates)
  * skill_vs_clim of the other arms = does anything cheap BEAT climatology? (expected ~0 or negative)
  * anomaly correlation = corr(model anomaly, actual anomaly) where anomaly = value - grand(city,month) mean.
    THE CEILING NUMBER: if persistence's anomaly-corr ~ 0, climatology is near-optimal for monthly and the
    residual inter-annual signal is not capturable from cheap predictors (you'd need a seasonal-forecast
    system -- SEAS5 -- validated over many years; deferred, see the doc's forward path).

Caveats (disclosed in the doc): only 3 (unevenly-covered) years -> anomaly statistics are weak; NSRDB
single-source; cities with <2 years cannot be held out (they still feed the seasonal-cycle figure).

Writes results/ghana/monthly_climatology.csv.  Run:  python notebooks/monthly_climatology_ceiling_experiment.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "datasets", "ghana_pooled", "merged_data.csv")
OUT = os.path.join(ROOT, "results", "ghana", "monthly_climatology.csv")
CSK = 10.0                                  # daytime threshold on clear-sky GHI (W/m2)
TARGETS = ["GHI", "DNI", "DHI"]
CS = {"GHI": "Clearsky GHI", "DNI": "Clearsky DNI", "DHI": "Clearsky DHI"}


def metrics(yt, yp):
    """RMSE/MAE/nRMSE/R2 on finite pairs (same shape as the weekly experiment's helper)."""
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if len(yt) < 2:
        return dict(n=len(yt), RMSE=np.nan, MAE=np.nan, nRMSE=np.nan, R2=np.nan)
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mean = yt.mean()
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return dict(n=len(yt), RMSE=rmse, MAE=float(np.mean(np.abs(err))),
                nRMSE=rmse / mean if mean else np.nan,
                R2=(1 - ss_res / ss_tot) if ss_tot else np.nan)


def anomaly_corr(pred_anom, act_anom):
    a, b = np.asarray(pred_anom, float), np.asarray(act_anom, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def build_monthly(df):
    """Hourly NSRDB -> monthly-mean daytime table: one row per (city, year, month)."""
    day = df[df[CS["GHI"]] > CSK].copy()
    agg = {t: "mean" for t in TARGETS}
    agg.update({CS[t]: "mean" for t in TARGETS})
    agg["Latitude"] = "first"
    M = (day.groupby(["City", "Year", "Month"]).agg(agg).reset_index()
         .rename(columns={"City": "city", "Year": "year", "Month": "month", "Latitude": "lat"}))
    return M


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df = pd.read_csv(SRC)
    M = build_monthly(df)
    print(f"loaded {len(df):,} hourly rows -> {len(M)} city-year-month cells "
          f"({M.city.nunique()} cities, years {sorted(M.year.unique())})", flush=True)

    # fast lookups
    val = {t: {(r.city, r.year, r.month): getattr(r, t) for r in M.itertuples()} for t in TARGETS}
    csval = {t: {(r.city, r.year, r.month): r[CS[t]] for _, r in M.iterrows()} for t in TARGETS}
    years_of = M.groupby("city")["year"].apply(lambda s: sorted(s.unique())).to_dict()
    lat_of = M.groupby("city")["lat"].first().to_dict()
    # grand (city, month) climatological mean over ALL years -> anomaly reference
    grand = {t: M.groupby(["city", "month"])[t].mean().to_dict() for t in TARGETS}
    # pooled month mean over all cities/years -> climatology fallback for absent (city, month)
    pooled_month = {t: M.groupby("month")[t].mean().to_dict() for t in TARGETS}

    # ---- leave-one-year-out predictions -------------------------------------------------
    recs = []   # (city, lat, year, month, target, model, pred, actual)
    for city, yrs in years_of.items():
        if len(yrs) < 2:                     # need >=1 train year to hold one out
            continue
        sub = M[M.city == city]
        for ty in yrs:
            train = sub[sub.year != ty]
            for t in TARGETS:
                clim = train.groupby("month")[t].mean().to_dict()
                for mo in sub[sub.year == ty]["month"].unique():
                    actual = val[t][(city, ty, mo)]
                    prev_mo, prev_yr = (12, ty - 1) if mo == 1 else (mo - 1, ty)
                    preds = {
                        "climatology": clim.get(mo, pooled_month[t].get(mo, np.nan)),
                        "year_persistence": val[t].get((city, ty - 1, mo), np.nan),
                        "prevmonth_persistence": val[t].get((city, prev_yr, prev_mo), np.nan),
                        "clearsky": csval[t].get((city, ty, mo), np.nan),
                    }
                    for model, p in preds.items():
                        recs.append((city, lat_of[city], ty, mo, t, model, p, actual))
    P = pd.DataFrame(recs, columns=["city", "lat", "year", "month", "target", "model", "pred", "actual"])
    P["g"] = [grand[t].get((c, mo), np.nan) for c, mo, t in zip(P.city, P.month, P.target)]
    P["anom_pred"] = P["pred"] - P["g"]
    P["anom_act"] = P["actual"] - P["g"]

    # ---- score pooled ('ALL') and per city ---------------------------------------------
    rows = []
    for scope in ["ALL"] + sorted(P.city.unique()):
        sel = P if scope == "ALL" else P[P.city == scope]
        lat = np.nan if scope == "ALL" else round(float(lat_of[scope]), 2)
        for t in TARGETS:
            st = sel[sel.target == t]
            for model in ["climatology", "year_persistence", "prevmonth_persistence", "clearsky"]:
                sm = st[st.model == model]
                mt = metrics(sm["actual"], sm["pred"])
                mt["anomaly_corr"] = anomaly_corr(sm["anom_pred"], sm["anom_act"])
                rows.append(dict(scope=scope, city=scope, lat=lat, target=t, model=model, **mt))
    res = pd.DataFrame(rows)

    # skill vs climatology (per scope, target): 1 - RMSE/RMSE_clim
    base = (res[res.model == "climatology"].set_index(["scope", "target"])["RMSE"].rename("b"))
    res = res.join(base, on=["scope", "target"])
    res["skill_vs_clim"] = 1 - res["RMSE"] / res["b"]
    res = res.drop(columns="b")
    res.to_csv(OUT, index=False)

    # ---- read-out (pooled) --------------------------------------------------------------
    a = res[res.scope == "ALL"]
    print("\n== MONTHLY forecast, pooled over cities with >=2 years (leave-one-year-out) ==")
    print(f"   mean actual monthly irradiance (W/m2): "
          + "  ".join(f"{t}={M[t].mean():.0f}" for t in TARGETS))
    for t in TARGETS:
        print(f"\n {t}:")
        print(f"   {'model':<22} {'RMSE':>7} {'nRMSE':>7} {'R2':>7} {'skill/clim':>11} {'anom_corr':>10}")
        for model in ["climatology", "year_persistence", "prevmonth_persistence", "clearsky"]:
            r = a[(a.target == t) & (a.model == model)].iloc[0]
            print(f"   {model:<22} {r.RMSE:>7.1f} {r.nRMSE:>7.3f} {r.R2:>7.3f} "
                  f"{r.skill_vs_clim:>+11.3f} {r.anomaly_corr:>10.3f}")
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}")
    print("Reading: climatology R2 = seasonal-cycle share (high => sun dominates). "
          "persistence skill/clim <=0 and anom_corr ~0 => climatology is near-optimal; "
          "the residual inter-annual anomaly is not capturable from cheap predictors.")


if __name__ == "__main__":
    main()

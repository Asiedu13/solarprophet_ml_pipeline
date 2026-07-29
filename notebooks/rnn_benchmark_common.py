"""
Shared data-prep, metrics, and RF baselines for the RNN benchmark
(docs/2026-07-18-rnn-per-stage-opportunity-assessment.md, "Proposed protocol").

The RNN experiments (rnn_dayahead_experiment.py, rnn_weekly_experiment.py) slot deep sequence models in as
extra *arms* beside the existing Random-Forest arms, on the SAME data and SAME chronological split, reusing
the project's single source of truth for features (`serving/features.py`). Nothing here imports torch, so it
loads regardless of whether the `deep-forecasting` extra is installed.

What it provides:
  * load_panel(kind)          -> one tidy long DataFrame (all 16 cities) with geometry (pvlib), k-index,
                                 a contiguous integer `time_idx`, a `daytime` mask, and the NWP columns.
  * chrono_cutoff(full, frac) -> the integer time_idx that splits train (<=cut) from test (>cut).
  * metrics / pinball / picp  -> point + probabilistic scoring (mirrors the experiments' metrics()).
  * rf_dayahead_baselines(...) -> RF lag_only/lag_nwp/raw_nwp/smart predictions on the SAME test rows, so the
                                 deep arms are compared apples-to-apples against the incumbent.

Run standalone (`python notebooks/rnn_benchmark_common.py`) to print a sanity read-out of the panel.
"""
from __future__ import annotations
import os, sys, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from serving import features as F   # geometry(), kindex(), constants — the shared feature builder

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATA_DIRS = {"dayahead": os.path.join(ROOT, "datasets", "nwp_dayahead"),
             "weekly":   os.path.join(ROOT, "datasets", "nwp_weekly")}
DAY_LO, DAY_HI = 7, 18                      # daytime hour window used by every experiment
RF_KW = dict(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1)


# ---------------------------------------------------------------- panel construction
def _city_frame(fp: str, kind: str) -> pd.DataFrame:
    """One city CSV -> geometry + k-index + contiguous time_idx + daytime mask (mirrors build_city)."""
    d = pd.read_csv(fp)
    city = os.path.splitext(os.path.basename(fp))[0]
    lat, lon, alt = float(d["lat"].iloc[0]), float(d["lon"].iloc[0]), float(d["alt"].iloc[0])
    d = d.sort_values("time").reset_index(drop=True)
    ds = pd.DatetimeIndex(pd.to_datetime(d["time"]))
    if ds.tz is not None:
        ds = ds.tz_convert("UTC").tz_localize(None)
    d["ds"] = ds
    g = F.geometry(d["ds"], lat, lon, alt)                          # Month,Day,Hour,lat,zenith,cs_ghi/dni/dhi
    d = pd.concat([d.drop(columns=[c for c in g.columns if c in d.columns]), g], axis=1)
    for c in F.TARGETS:                                            # clear-sky index of the ACTUALS
        d["k" + c] = F.kindex(d[c + "_act"].values, d[F.CSCOL[c]].values)
    d["city"] = city
    # contiguous hourly index (gaps -> gaps in time_idx; PyTorch Forecasting tolerates missing steps)
    d["time_idx"] = ((d["ds"] - d["ds"].min()) / pd.Timedelta(hours=1)).round().astype(int)
    d["daytime"] = (d["Hour"] >= DAY_LO) & (d["Hour"] <= DAY_HI) & (d["cs_ghi"] > F.CSK)
    return d


def load_panel(kind: str = "dayahead") -> tuple[pd.DataFrame, list[str]]:
    """All-city tidy panel + the list of NWP columns that actually carry data in this dataset."""
    frames = [_city_frame(fp, kind) for fp in sorted(glob.glob(os.path.join(DATA_DIRS[kind], "*.csv")))]
    full = pd.concat(frames, ignore_index=True)
    nwp_cols = [c for c in full.columns if c.startswith("nwp_") and full[c].notna().any()]
    return full, nwp_cols


def chrono_cutoff(full: pd.DataFrame, frac: float = 0.8) -> int:
    """Global time_idx splitting the first `frac` of the (shared) calendar into train, the rest into test."""
    lo, hi = int(full["time_idx"].min()), int(full["time_idx"].max())
    return int(lo + frac * (hi - lo))


# ---------------------------------------------------------------- metrics
def metrics(yt, yp) -> dict:
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp); yt, yp = yt[m], yp[m]
    if len(yt) == 0:
        return dict(n=0, RMSE=np.nan, MAE=np.nan, nRMSE=np.nan, R2=np.nan)
    rmse = float(np.sqrt(mean_squared_error(yt, yp))); mean = yt.mean()
    return dict(n=int(len(yt)), RMSE=rmse, MAE=float(mean_absolute_error(yt, yp)),
                nRMSE=float(rmse / mean) if mean else np.nan, R2=float(r2_score(yt, yp)))


def pinball(yt, yp, q: float) -> float:
    """Quantile (pinball) loss at level q — the point-forecast analogue for the probabilistic arms."""
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp); yt, yp = yt[m], yp[m]
    e = yt - yp
    return float(np.mean(np.maximum(q * e, (q - 1) * e))) if len(yt) else np.nan


def picp(yt, lo, hi) -> float:
    """Prediction-Interval Coverage Probability: fraction of actuals inside [lo, hi] (target = nominal)."""
    yt, lo, hi = np.asarray(yt, float), np.asarray(lo, float), np.asarray(hi, float)
    m = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((yt[m] >= lo[m]) & (yt[m] <= hi[m]))) if m.any() else np.nan


# ---------------------------------------------------------------- RF baselines (same split, same rows)
def rf_dayahead_baselines(full: pd.DataFrame, nwp_cols: list[str], cutoff: int) -> pd.DataFrame:
    """Fit the incumbent RF arms on train (time_idx<=cutoff) and predict the daytime test rows.

    Returns a long frame [city, ds, time_idx, target, arm, y_true, y_pred] for arms
    lag_only / lag_nwp / raw_nwp / smart — the exact Stage-3 predictors, so the deep arms in
    rnn_dayahead_experiment.py are scored on identical (city, ds) points.
    """
    # rebuild the day-ahead lag columns per city via the shared builder, then re-attach panel bookkeeping
    parts = []
    for city, g in full.groupby("city"):
        b = F.build_training_dayahead(g.copy())                    # adds *_lag (shift 24) + geometry/k
        b["city"], b["time_idx"], b["daytime"] = city, g["time_idx"].values, g["daytime"].values
        parts.append(b)
    lagged = pd.concat(parts, ignore_index=True)

    feat_lag = F.feature_names_dayahead([])                         # KNOWN + lags
    feat_nwp = F.feature_names_dayahead(nwp_cols)                   # KNOWN + lags + NWP block
    need = list(set(feat_nwp + [t + "_act" for t in F.TARGETS]))
    lagged = lagged.dropna(subset=need)
    tr = lagged[lagged["time_idx"] <= cutoff]
    te = lagged[(lagged["time_idx"] > cutoff) & (lagged["daytime"])]

    def fit_predict(feats, target):
        fs = StandardScaler().fit(tr[feats])
        m = RandomForestRegressor(**RF_KW).fit(fs.transform(tr[feats]), tr[target + "_act"])
        return np.clip(m.predict(fs.transform(te[feats])), 0, None)

    out = []
    base = te[["city", "ds", "time_idx"]].reset_index(drop=True)
    for tgt in F.TARGETS:
        preds = {
            "lag_only": fit_predict(feat_lag, tgt),
            "lag_nwp":  fit_predict(feat_nwp, tgt),
            "raw_nwp":  np.clip(te[f"nwp_{F.RAWNWP[tgt]}"].values, 0, None) if f"nwp_{F.RAWNWP[tgt]}" in te else np.full(len(te), np.nan),
            "smart":    np.clip(te[f"k{tgt}_lag"].values * te[F.CSCOL[tgt]].values, 0, None),
        }
        for arm, yp in preds.items():
            r = base.copy()
            r["target"], r["arm"] = tgt, arm
            r["y_true"] = te[tgt + "_act"].values
            r["y_pred"] = yp
            out.append(r)
    return pd.concat(out, ignore_index=True)


def rf_weekly_baselines(full: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Per-lead RF arms (lag_only / lag_nwp) for the weekly horizon, on the SAME chronological split.

    Mirrors nwp_ghana_weekly_experiment.py but restricted to the two RF arms the RNN is compared against,
    fit on train (time_idx<=cutoff) and predicted on the daytime test rows. Returns a long frame
    [city, time_idx, lead, target, arm, y_true, y_pred].
    """
    parts = []
    for city, g in full.groupby("city"):
        b = F.build_training_weekly(g.copy())                  # adds per-lead *_lag{N} + geometry/k
        b["city"], b["time_idx"], b["daytime"] = city, g["time_idx"].values, g["daytime"].values
        parts.append(b)
    lagged = pd.concat(parts, ignore_index=True)
    out = []
    for n in F.LEADS:
        nwp_cols = [c for c in F.nwp_columns_weekly(n) if c in lagged.columns and lagged[c].notna().any()]
        feat_lag = F.feature_names_weekly(n, [])
        feat_nwp = F.feature_names_weekly(n, nwp_cols)
        need = list(set(feat_nwp + [t + "_act" for t in F.TARGETS]))
        d = lagged.dropna(subset=need)
        tr = d[d.time_idx <= cutoff]
        te = d[(d.time_idx > cutoff) & (d.daytime)]
        base = te[["city", "time_idx"]].reset_index(drop=True)
        for tgt in F.TARGETS:
            def fit_predict(feats):
                fs = StandardScaler().fit(tr[feats])
                m = RandomForestRegressor(**RF_KW).fit(fs.transform(tr[feats]), tr[tgt + "_act"])
                return np.clip(m.predict(fs.transform(te[feats])), 0, None)
            for arm, yp in {"lag_only": fit_predict(feat_lag), "lag_nwp": fit_predict(feat_nwp)}.items():
                r = base.copy()
                r["lead"], r["target"], r["arm"] = n, tgt, arm
                r["y_true"], r["y_pred"] = te[tgt + "_act"].values, yp
                out.append(r)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- standalone sanity read-out
if __name__ == "__main__":
    for kind in ("dayahead", "weekly"):
        full, nwp = load_panel(kind)
        cut = chrono_cutoff(full)
        day = full[full["daytime"]]
        print(f"[{kind}] cities={full['city'].nunique()}  rows={len(full)}  daytime={len(day)}  "
              f"nwp_cols={len(nwp)}  cutoff_time_idx={cut}  "
              f"train_days~{cut//24}  test_days~{(full['time_idx'].max()-cut)//24}")
        print(f"         nwp: {nwp}")

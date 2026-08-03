"""
Monthly RNN benchmark — the last-horizon completion of the Stage-9 deep-learning benchmark.

Context. Stage 5 (notebooks/monthly_climatology_ceiling_experiment.py) established that at monthly range
the per-(city, month) climatology is near-optimal and that no cheap alternative beats it, and the
project's opportunity assessment (docs/2026-07-18-rnn-per-stage-opportunity-assessment.md) explicitly
argued against building a monthly RNN on the grounds that "there is no sequence to recur over" past
~2 weeks. This script tests that assertion honestly for the thesis: it trains a small per-target GRU
on the same Ghana NSRDB 2017-2019 monthly panel and reports whether the RNN improves on climatology.

Design constraints. With only 36 months per city (16 cities x 3 years) the RNN has to be small and the
split has to give the sequence encoder contiguous history. We therefore diverge from Stage 5's LOYO
protocol -- which chops the year into non-contiguous folds a sequence model cannot exploit -- and use a
CHRONOLOGICAL split: train on 2017-2018, test on 2019. To keep the comparison honest, all four baselines
(climatology, year_persistence, prevmonth_persistence, clearsky) are re-computed on the SAME 2019 test
rows so that the RNN and the baselines are scored on identical samples. The Stage 5 numbers remain the
canonical monthly deployment reference; this script's numbers answer a different question ("does an RNN
beat climatology on a same-test-row comparison?").

Sample construction. For each (city, target-month) in the test period we form:
  encoder    = the 12 preceding monthly-mean [GHI, DNI, DHI, sin(month), cos(month)] observations
               (streaming: encoder for 2019-02 uses 2018-02..2019-01 actuals, which are observable at
               issue time -- no leakage into the target month)
  static     = [lat, sin(target_month), cos(target_month)]
  target     = the actual monthly-mean [GHI | DNI | DHI] at the target month

Model. One `nn.GRU(input=5, hidden=16, layers=1)` per target feeding a
`Linear(16 + 3, 16) -> ReLU -> Dropout(0.1) -> Linear(16, 1)` head. Standardised inputs and targets
with train-only statistics. Adam(lr=1e-3), MSE loss, 200 epochs, batch 32, seed 42.

Writes results/ghana/rnn_monthly.csv (columns match monthly_climatology.csv:
`scope, city, lat, target, model, n, RMSE, MAE, nRMSE, R2, anomaly_corr, skill_vs_clim`).

`--export` mode: after the benchmark run, retrain each per-target GRU on all rows (train + test) and
persist to `models/horizon/monthly/gru/` alongside per-target norm stats + residual quantiles + arch
config, mirroring the layout already used for the weekly GRU (models/horizon/weekly/gru/). Not wired
into serving.

Run:  uv run python notebooks/rnn_monthly_experiment.py
      uv run python notebooks/rnn_monthly_experiment.py --export
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# Reuse the Stage-5 helpers verbatim so the baseline math is identical.
import monthly_climatology_ceiling_experiment as MC  # noqa: E402
build_monthly = MC.build_monthly
metrics = MC.metrics
anomaly_corr = MC.anomaly_corr
CS = MC.CS
TARGETS = MC.TARGETS

SRC = os.path.join(ROOT, "datasets", "ghana_pooled", "merged_data.csv")
OUT = os.path.join(ROOT, "results", "ghana", "rnn_monthly.csv")
GRU_OUT = os.path.join(ROOT, "models", "horizon", "monthly", "gru")

K_MONTHS = 12                     # encoder length (must be <= min months per city; 36 available)
HID = 16                          # tiny hidden size for tiny dataset
EPOCHS = int(os.environ.get("RNN_EPOCHS", 200))
BATCH = 32
TRAIN_YEARS = [2017, 2018]        # chronological split
TEST_YEARS = [2019]
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------- sample construction
def month_cyc(mo: int) -> tuple[float, float]:
    """Cyclic encoding of calendar month (1-12)."""
    a = 2 * np.pi * (mo - 1) / 12.0
    return float(np.sin(a)), float(np.cos(a))


def build_samples(M: pd.DataFrame) -> dict:
    """(encoder [n,K,5], static [n,3], y [n,3], meta) over all (city, target-month) rows where a full
    K_MONTHS streaming history exists ending at target_month - 1."""
    M = M.sort_values(["city", "year", "month"]).reset_index(drop=True)
    E, ST, Y, CITY, LAT, YR, MO = ([] for _ in range(7))
    for city, g in M.groupby("city"):
        g = g.sort_values(["year", "month"]).reset_index(drop=True)
        if len(g) < K_MONTHS + 1:
            continue
        vals = g[TARGETS].values.astype(np.float32)                         # [T, 3]
        mo_arr = g["month"].values.astype(int)
        mo_sin = np.sin(2 * np.pi * (mo_arr - 1) / 12.0).astype(np.float32)
        mo_cos = np.cos(2 * np.pi * (mo_arr - 1) / 12.0).astype(np.float32)
        lat = float(g["lat"].iloc[0])
        for i in range(K_MONTHS, len(g)):
            enc = np.concatenate([vals[i - K_MONTHS:i],
                                  mo_sin[i - K_MONTHS:i, None],
                                  mo_cos[i - K_MONTHS:i, None]], axis=1)   # [K, 5]
            s_sin, s_cos = month_cyc(int(mo_arr[i]))
            static = np.array([lat, s_sin, s_cos], dtype=np.float32)
            E.append(enc); ST.append(static); Y.append(vals[i])
            CITY.append(city); LAT.append(lat); YR.append(int(g["year"].iloc[i]))
            MO.append(int(mo_arr[i]))
    return dict(enc=np.stack(E), static=np.stack(ST), y=np.stack(Y),
                city=np.array(CITY), lat=np.array(LAT, dtype=np.float32),
                year=np.array(YR, dtype=int), month=np.array(MO, dtype=int))


# ---------------------------------------------------------------- model
class MonthlyGRU(nn.Module):
    """Small per-target sequence model: GRU encoder + linear head over the static features."""
    def __init__(self, static_dim: int = 3, hid: int = HID):
        super().__init__()
        self.gru = nn.GRU(5, hid, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hid + static_dim, hid), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hid, 1),
        )

    def forward(self, enc: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(enc)                             # h: [1, batch, hid]
        h = h.squeeze(0)                                 # [batch, hid]
        return self.head(torch.cat([h, static], dim=1)).squeeze(-1)


def _fit(enc_tr: np.ndarray, st_tr: np.ndarray, y_tr: np.ndarray, ti: int,
         epochs: int = EPOCHS) -> tuple[nn.Module, dict]:
    """Fit MonthlyGRU on train samples for target index `ti`, using in-training-set z-standardisation."""
    enc_flat = enc_tr.reshape(-1, enc_tr.shape[-1])
    em, es = enc_flat.mean(0), enc_flat.std(0)
    es = np.where(es < 1e-6, 1.0, es)
    sm, ss = st_tr.mean(0), st_tr.std(0)
    ss = np.where(ss < 1e-6, 1.0, ss)
    ym = float(y_tr[:, ti].mean())
    ysd = float(max(y_tr[:, ti].std(), 1e-6))

    Xe = torch.tensor(((enc_tr - em) / es).astype(np.float32))
    Xs = torch.tensor(((st_tr - sm) / ss).astype(np.float32))
    yv = torch.tensor(((y_tr[:, ti] - ym) / ysd).astype(np.float32))

    net = MonthlyGRU(static_dim=Xs.shape[1], hid=HID)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    nb = int(np.ceil(len(Xe) / BATCH))
    for _ in range(epochs):
        perm = torch.randperm(len(Xe))
        net.train()
        for b in range(nb):
            j = perm[b * BATCH:(b + 1) * BATCH]
            opt.zero_grad()
            loss = loss_fn(net(Xe[j], Xs[j]), yv[j])
            loss.backward()
            opt.step()
    stats = dict(enc_mean=em.tolist(), enc_std=es.tolist(),
                 static_mean=sm.tolist(), static_std=ss.tolist(),
                 y_mean=ym, y_std=ysd, hidden=int(HID), k_months=int(K_MONTHS),
                 static_dim=int(Xs.shape[1]))
    return net, stats


def _predict(net: nn.Module, stats: dict, enc: np.ndarray, static: np.ndarray) -> np.ndarray:
    em = np.asarray(stats["enc_mean"], np.float32)
    es = np.asarray(stats["enc_std"], np.float32)
    sm = np.asarray(stats["static_mean"], np.float32)
    ss = np.asarray(stats["static_std"], np.float32)
    Xe = torch.tensor(((enc - em) / es).astype(np.float32))
    Xs = torch.tensor(((static - sm) / ss).astype(np.float32))
    net.eval()
    with torch.no_grad():
        return np.clip(net(Xe, Xs).numpy() * stats["y_std"] + stats["y_mean"], 0, None)


# ---------------------------------------------------------------- baseline predictions on same test rows
def baseline_predictions(M: pd.DataFrame, test_rows: dict) -> dict[str, np.ndarray]:
    """For every test (city, year, month, target), compute the four Stage-5 baselines using ONLY the
    training-period rows (2017-2018) as the reference. Returns a dict of {model_name: [n_test, 3] preds}
    aligned to `test_rows` order."""
    train_M = M[M["year"].isin(TRAIN_YEARS)]
    # per (city, month) climatology across the two training years
    clim = {t: train_M.groupby(["city", "month"])[t].mean().to_dict() for t in TARGETS}
    # pooled month fallback
    pooled_month = {t: train_M.groupby("month")[t].mean().to_dict() for t in TARGETS}
    # per (city, year, month) value lookup — for year_persistence and prevmonth_persistence
    val = {t: {(r.city, int(r.year), int(r.month)): getattr(r, t) for r in M.itertuples()} for t in TARGETS}
    csval = {t: {(r.city, int(r.year), int(r.month)): r[CS[t]] for _, r in M.iterrows()} for t in TARGETS}

    n = len(test_rows["city"])
    out = {k: np.full((n, 3), np.nan, dtype=np.float32)
           for k in ("climatology", "year_persistence", "prevmonth_persistence", "clearsky")}
    for i in range(n):
        city = test_rows["city"][i]
        ty = int(test_rows["year"][i])
        mo = int(test_rows["month"][i])
        prev_mo, prev_yr = (12, ty - 1) if mo == 1 else (mo - 1, ty)
        for ti, t in enumerate(TARGETS):
            out["climatology"][i, ti] = clim[t].get((city, mo), pooled_month[t].get(mo, np.nan))
            out["year_persistence"][i, ti] = val[t].get((city, ty - 1, mo), np.nan)
            out["prevmonth_persistence"][i, ti] = val[t].get((city, prev_yr, prev_mo), np.nan)
            out["clearsky"][i, ti] = csval[t].get((city, ty, mo), np.nan)
    return out


# ---------------------------------------------------------------- scoring
def score_rows(city_arr: np.ndarray, lat_arr: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
               grand: dict, model_name: str) -> list[dict]:
    """Emit (scope, city, lat, target, model, metrics + anomaly_corr) rows. `grand` = {target: {(city, month): grand_mean}}."""
    rows = []
    scopes = ["ALL"] + sorted(np.unique(city_arr).tolist())
    for scope in scopes:
        sel = np.ones(len(city_arr), bool) if scope == "ALL" else (city_arr == scope)
        lat = float("nan") if scope == "ALL" else round(float(lat_arr[sel][0]), 2)
        for ti, t in enumerate(TARGETS):
            yt = y_true[sel, ti]
            yp = y_pred[sel, ti]
            mt = metrics(yt, yp)
            # anomaly correlation vs the grand (city, month) climatological mean
            # (grand is precomputed over ALL years, matching Stage 5)
            # For scope="ALL", concatenate anomalies across all cities.
            rows.append(dict(scope=scope, city=scope, lat=lat, target=t, model=model_name, **mt,
                             anomaly_corr=float("nan")))  # placeholder; filled below
    return rows


def _anomaly_corrs(city_arr: np.ndarray, month_arr: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
                  grand: dict) -> dict:
    """Compute anomaly correlations per (scope, target). Returns {(scope, target): corr}."""
    result = {}
    scopes = ["ALL"] + sorted(np.unique(city_arr).tolist())
    for scope in scopes:
        sel = np.ones(len(city_arr), bool) if scope == "ALL" else (city_arr == scope)
        for ti, t in enumerate(TARGETS):
            g = np.array([grand[t].get((c, int(m)), np.nan)
                          for c, m in zip(city_arr[sel], month_arr[sel])])
            ap = y_pred[sel, ti] - g
            aa = y_true[sel, ti] - g
            result[(scope, t)] = anomaly_corr(ap, aa)
    return result


# ---------------------------------------------------------------- artifact persistence
def export_gru(S: dict, models: dict, benchmark_preds: dict[str, np.ndarray],
               benchmark_true: np.ndarray) -> None:
    """Retrain each per-target GRU on ALL rows (train + test) and persist alongside residual quantiles."""
    os.makedirs(GRU_OUT, exist_ok=True)
    common_arch = None
    for ti, tgt in enumerate(TARGETS):
        r = benchmark_preds[tgt] - benchmark_true[:, ti]
        residuals = {"p10": float(np.quantile(r, 0.10)),
                     "p50": float(np.quantile(r, 0.50)),
                     "p90": float(np.quantile(r, 0.90))}
        net, stats = _fit(S["enc"], S["static"], S["y"], ti, epochs=EPOCHS)
        torch.save(net.state_dict(), os.path.join(GRU_OUT, f"{tgt}.pt"))
        with open(os.path.join(GRU_OUT, f"{tgt}_norm.json"), "w") as f:
            json.dump(stats, f, indent=2)
        with open(os.path.join(GRU_OUT, f"{tgt}_residuals.json"), "w") as f:
            json.dump(residuals, f, indent=2)
        if common_arch is None:
            common_arch = {"hidden": int(stats["hidden"]), "k_months": int(stats["k_months"]),
                           "static_dim": int(stats["static_dim"]),
                           "train_years": TRAIN_YEARS, "test_years": TEST_YEARS,
                           "seed": SEED, "epochs": EPOCHS, "batch": BATCH}
    with open(os.path.join(GRU_OUT, "arch.json"), "w") as f:
        json.dump(common_arch, f, indent=2)


# ---------------------------------------------------------------- entry point
def run(export: bool = False) -> None:
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df = pd.read_csv(SRC)
    M = build_monthly(df)
    print(f"[{time.time()-t0:4.0f}s] loaded {len(df):,} hourly rows -> {len(M)} monthly cells "
          f"({M.city.nunique()} cities, years {sorted(M.year.unique())})", flush=True)

    S = build_samples(M)
    tr = np.isin(S["year"], TRAIN_YEARS)
    te = np.isin(S["year"], TEST_YEARS)
    print(f"[{time.time()-t0:4.0f}s] samples: total={len(S['year'])}  train={tr.sum()}  test={te.sum()}",
          flush=True)
    if te.sum() == 0:
        raise SystemExit("No test-year samples — check that TEST_YEARS is present in the monthly panel.")

    # ---- train one GRU per target on training rows, predict test rows
    rnn_pred = np.full((te.sum(), 3), np.nan, dtype=np.float32)
    models: dict[str, tuple[nn.Module, dict]] = {}
    for ti, tgt in enumerate(TARGETS):
        tm = time.time()
        net, stats = _fit(S["enc"][tr], S["static"][tr], S["y"][tr], ti)
        models[tgt] = (net, stats)
        rnn_pred[:, ti] = _predict(net, stats, S["enc"][te], S["static"][te])
        print(f"[{time.time()-t0:4.0f}s]   {tgt} GRU trained+scored in {time.time()-tm:4.0f}s", flush=True)

    # ---- baselines on the same test rows
    test_rows = {k: S[k][te] for k in ("city", "lat", "year", "month")}
    base_preds = baseline_predictions(M, test_rows)
    print(f"[{time.time()-t0:4.0f}s] baselines computed for {te.sum()} test rows", flush=True)

    # ---- score everything on identical test rows
    grand = {t: M.groupby(["city", "month"])[t].mean().to_dict() for t in TARGETS}
    y_true = S["y"][te]
    all_rows = []
    for model_name, preds in [("climatology", base_preds["climatology"]),
                              ("year_persistence", base_preds["year_persistence"]),
                              ("prevmonth_persistence", base_preds["prevmonth_persistence"]),
                              ("clearsky", base_preds["clearsky"]),
                              ("rnn_gru", rnn_pred)]:
        rows = score_rows(test_rows["city"], test_rows["lat"], y_true, preds, grand, model_name)
        # fill anomaly_corr
        ac = _anomaly_corrs(test_rows["city"], test_rows["month"], y_true, preds, grand)
        for r in rows:
            r["anomaly_corr"] = ac.get((r["scope"], r["target"]), float("nan"))
        all_rows += rows
    res = pd.DataFrame(all_rows)

    # skill_vs_clim per (scope, target)
    base = (res[res.model == "climatology"].set_index(["scope", "target"])["RMSE"].rename("b"))
    res = res.join(base, on=["scope", "target"])
    res["skill_vs_clim"] = 1 - res["RMSE"] / res["b"]
    res = res.drop(columns="b")
    # column order matches monthly_climatology.csv
    res = res[["scope", "city", "lat", "target", "model", "n",
               "RMSE", "MAE", "nRMSE", "R2", "anomaly_corr", "skill_vs_clim"]]
    res.to_csv(OUT, index=False)

    # ---- read-out (pooled)
    a = res[res.scope == "ALL"]
    print("\n== MONTHLY RNN vs baselines, pooled over 16 cities, chronological split "
          f"(train {TRAIN_YEARS}, test {TEST_YEARS}) ==")
    for t in TARGETS:
        print(f"\n {t}:")
        print(f"   {'model':<22} {'RMSE':>7} {'nRMSE':>7} {'R2':>7} {'skill/clim':>11} {'anom_corr':>10}")
        for model_name in ["climatology", "year_persistence", "prevmonth_persistence", "clearsky", "rnn_gru"]:
            r = a[(a.target == t) & (a.model == model_name)].iloc[0]
            print(f"   {model_name:<22} {r.RMSE:>7.1f} {r.nRMSE:>7.3f} {r.R2:>7.3f} "
                  f"{r.skill_vs_clim:>+11.3f} {r.anomaly_corr:>10.3f}")
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}")

    if export:
        tm = time.time()
        export_gru(S, models, {t: rnn_pred[:, i] for i, t in enumerate(TARGETS)}, y_true)
        print(f"\n[{time.time()-t0:4.0f}s] exported MonthlyGRU artifacts to {os.path.relpath(GRU_OUT, ROOT)} "
              f"(retrain on all rows: {time.time()-tm:4.0f}s)", flush=True)

    print(f"\nDONE in {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true",
                    help="After the benchmark, persist the retrained-on-all-rows GRU state + norm stats + "
                         "residual quantiles to models/horizon/monthly/gru/ (not wired into serving)")
    args = ap.parse_args()
    run(export=args.export)


if __name__ == "__main__":
    main()

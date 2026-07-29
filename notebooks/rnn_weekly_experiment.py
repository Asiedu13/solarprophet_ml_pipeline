"""
Weekly RNN benchmark (Stage 4) — a custom gapped per-lead sequence model vs the incumbent Random Forest.

Why custom (not PyTorch-Forecasting): the weekly design uses DIRECT per-lead models so each lead N can be fed
the leakage-free lead-matched forecast nwp_*_dayN. Off-the-shelf multi-horizon libraries attach a fixed
covariate per timestamp and predict a contiguous horizon, so they cannot express "predict the day 24N h ahead
using only the dayN forecast" without leaking. This script hand-rolls the faithful design:

  For a daytime target hour tau at lead N (issue time t0 = tau - 24N):
    encoder  = a leak-free window of the last K_DAYS same-hour daily observations ending at t0
               [GHI,DNI,DHI] at tau-24N, tau-24(N+1), ... — recent history as a sequence (a GRU reads it)
    known    = geometry/clear-sky at tau (astronomy) + lat + lead N + the +24N h forecast nwp_*_dayN(tau)
    target   = actual irradiance at tau

One small GRU+MLP per target, pooled across all 16 cities and all 7 leads (lead is a feature). Compared, on
the SAME chronological split and SAME test rows, against the RF arms (rf_lag_only floor / rf_lag_nwp) from
rnn_benchmark_common.rf_weekly_baselines. Headline = skill vs the RF NWP-free floor, reported by lead so the
decay across the week is visible.

The model class WeeklyGRU is defined in `serving/models.py` and imported here so training and serving use
the exact same graph.

Writes results/ghana/rnn_weekly.csv.  QUICK=1 -> smoke config.

`--export` mode: after the benchmark run, compute per-(target, lead) residual p10/p90 from held-out test
predictions, then retrain each per-target GRU on ALL rows (no hold-out) and persist to
`models/horizon/weekly/gru/` — state_dict, encoder/known/target normalisation stats, residual quantiles,
and arch config — for the serving-side inference layer.

Run:  uv run python notebooks/rnn_weekly_experiment.py                (benchmark only)
      uv run python notebooks/rnn_weekly_experiment.py --export       (benchmark + persist artifacts)
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import rnn_benchmark_common as C
from serving import features as F
from serving.models import WeeklyGRU, WEEKLY_HID, WEEKLY_K_DAYS

import torch
import torch.nn as nn

QUICK = os.environ.get("QUICK", "") not in ("", "0", "false")
OUT = os.path.join(ROOT, "results", "ghana", "rnn_weekly.csv")
GRU_OUT = os.path.join(ROOT, "models", "horizon", "weekly", "gru")
K_DAYS = WEEKLY_K_DAYS                                # encoder length: last 7 same-hour daily observations
EPOCHS = int(os.environ.get("RNN_EPOCHS", 3 if QUICK else 25))
BATCH = 1024
HID = 24 if QUICK else WEEKLY_HID
torch.manual_seed(42); np.random.seed(42)
torch.set_num_threads(max(1, (os.cpu_count() or 4)))


# ---------------------------------------------------------------- sample construction (vectorised)
def build_samples(full: pd.DataFrame, leads: list[int]) -> dict:
    """Leak-free (encoder, known_base, nwp, y[3], tau, lead, city, lat) arrays over cities/leads/daytime."""
    E, KB, NW, Y, TAU, LEAD, CITY, LAT = ([] for _ in range(8))
    base_cols = ["zenith", "cs_ghi", "cs_dni", "cs_dhi", "lat"]
    for city, g in full.groupby("city"):
        g = g.sort_values("time_idx").reset_index(drop=True)
        tmax = int(g["time_idx"].max())
        g = g.set_index("time_idx").reindex(range(tmax + 1))            # contiguous hourly grid
        act = g[[t + "_act" for t in F.TARGETS]].values.astype(np.float32)      # [T,3]
        base = g[base_cols].values.astype(np.float32)                          # [T,5]
        hour = g["Hour"].values.astype(np.float32)
        doy = pd.to_datetime(g["ds"]).dt.dayofyear.values.astype(np.float32)
        tfeat = np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                          np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)], axis=1)  # [T,4]
        knownbase = np.concatenate([base, tfeat], axis=1)                       # [T,9]
        lat = float(np.nanmax(g["lat"].values))
        daytime = g["daytime"].fillna(False).values.astype(bool)
        tau_all = np.where(daytime)[0]
        for n in leads:
            valid = tau_all[tau_all - 24 * (n + K_DAYS - 1) >= 0]
            if len(valid) == 0:
                continue
            enc = np.stack([act[valid - 24 * (n + j)] for j in range(K_DAYS)], axis=1)   # [m,K,3]
            nwp = g[[f"nwp_{v}_day{n}" for v in F.NWP_BASE]].values.astype(np.float32)[valid]  # [m,6]
            kb = np.concatenate([knownbase[valid], np.full((len(valid), 1), n / 7.0, np.float32)], axis=1)
            y = act[valid]                                                       # [m,3]
            ok = np.isfinite(enc).all((1, 2)) & np.isfinite(kb).all(1) & np.isfinite(nwp).all(1) \
                & np.isfinite(y).all(1)
            E.append(enc[ok]); KB.append(kb[ok]); NW.append(nwp[ok]); Y.append(y[ok])
            TAU.append(valid[ok]); LEAD.append(np.full(ok.sum(), n)); CITY.append(np.array([city] * ok.sum()))
            LAT.append(np.full(ok.sum(), lat, np.float32))
    return dict(enc=np.concatenate(E), kb=np.concatenate(KB), nwp=np.concatenate(NW), y=np.concatenate(Y),
                tau=np.concatenate(TAU), lead=np.concatenate(LEAD), city=np.concatenate(CITY),
                lat=np.concatenate(LAT))


# ---------------------------------------------------------------- model plumbing
def zstats(a):     # per-column mean/std (std floored)
    return a.mean(0), np.where(a.std(0) < 1e-6, 1.0, a.std(0))


def _fit(S: dict, mask: np.ndarray, ti: int, use_nwp: bool, epochs: int = EPOCHS) -> tuple[nn.Module, dict]:
    """Fit a WeeklyGRU on samples[mask] for target index `ti`. Returns (net, stats).

    `stats` bundles everything needed to standardise inputs and de-standardise the output at inference:
      enc_mean/std      (3,)  per-channel encoder z-stats fit on train
      known_mean/std    (D,)  known-block z-stats fit on train (D = kb_dim + optional nwp_dim)
      y_mean/y_std      float target z-stats fit on train
      use_nwp           bool  whether known includes the NWP block (mirrors serving-side wiring)
      hidden            int   GRU hidden size (kept alongside so the loader knows how to reinstantiate)
      k_days            int   encoder length (same reason)
    """
    enc_flat = S["enc"][mask].reshape(-1, 3)
    enc_mean, enc_std = enc_flat.mean(0), enc_flat.std(0)
    enc_std = np.where(enc_std < 1e-6, 1.0, enc_std)
    known = S["kb"][mask] if not use_nwp else np.concatenate([S["kb"][mask], S["nwp"][mask]], 1)
    km, ks = zstats(known)
    ym = float(S["y"][mask, ti].mean())
    ysd = float(max(S["y"][mask, ti].std(), 1e-6))

    Xe = torch.tensor(((S["enc"][mask] - enc_mean) / enc_std).astype(np.float32))
    Xk = torch.tensor(((known - km) / ks).astype(np.float32))
    yv = torch.tensor(((S["y"][mask, ti] - ym) / ysd).astype(np.float32))
    net = WeeklyGRU(Xk.shape[1], hid=HID)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    lossf = nn.MSELoss()
    nb = int(np.ceil(len(Xe) / BATCH))
    for _ in range(epochs):
        perm = torch.randperm(len(Xe))
        net.train()
        for b in range(nb):
            j = perm[b * BATCH:(b + 1) * BATCH]
            opt.zero_grad()
            loss = lossf(net(Xe[j], Xk[j]), yv[j])
            loss.backward(); opt.step()
    stats = dict(enc_mean=enc_mean.tolist(), enc_std=enc_std.tolist(),
                 known_mean=km.tolist(), known_std=ks.tolist(),
                 y_mean=ym, y_std=ysd, use_nwp=bool(use_nwp),
                 hidden=int(HID), k_days=int(K_DAYS), known_dim=int(Xk.shape[1]))
    return net, stats


def _predict(net: nn.Module, stats: dict, S: dict, mask: np.ndarray) -> np.ndarray:
    """Standardise samples[mask] with `stats`, forward through `net`, de-standardise, clip >= 0."""
    enc_m = np.asarray(stats["enc_mean"], np.float32)
    enc_s = np.asarray(stats["enc_std"], np.float32)
    km = np.asarray(stats["known_mean"], np.float32)
    ks = np.asarray(stats["known_std"], np.float32)
    use_nwp = bool(stats.get("use_nwp", True))
    known = S["kb"][mask] if not use_nwp else np.concatenate([S["kb"][mask], S["nwp"][mask]], 1)
    Ee = torch.tensor(((S["enc"][mask] - enc_m) / enc_s).astype(np.float32))
    Ke = torch.tensor(((known - km) / ks).astype(np.float32))
    net.eval()
    preds = []
    with torch.no_grad():
        for b in range(int(np.ceil(len(Ee) / 4096))):
            preds.append(net(Ee[b * 4096:(b + 1) * 4096], Ke[b * 4096:(b + 1) * 4096]).numpy())
    return np.clip(np.concatenate(preds) * stats["y_std"] + stats["y_mean"], 0, None)


def train_target(S: dict, tr: np.ndarray, te: np.ndarray, ti: int, use_nwp: bool) -> np.ndarray:
    """Backward-compatible wrapper for the benchmark path: fit on `tr`, predict `te`."""
    net, stats = _fit(S, tr, ti, use_nwp)
    return _predict(net, stats, S, te)


# ---------------------------------------------------------------- scoring
def score(df: pd.DataFrame, model: str) -> list[dict]:
    rows = []
    for (lead, tgt), grp in df.groupby(["lead", "target"]):
        lat_of = grp.groupby("city")["lat"].first()
        for scope in ["ALL"] + sorted(grp["city"].unique()):
            s = grp if scope == "ALL" else grp[grp.city == scope]
            m = C.metrics(s["y_true"], s["y_pred"])
            rows.append(dict(model=model, target=tgt, lead=int(lead), city=scope,
                             lat=np.nan if scope == "ALL" else round(float(lat_of[scope]), 2), **m))
    return rows


# ---------------------------------------------------------------- artifact persistence
def export_weekly_gru(S: dict, tr: np.ndarray, te: np.ndarray, benchmark_preds: dict[str, np.ndarray]) -> None:
    """Persist the deployable WeeklyGRU artifacts for the serving layer.

    Layout under `models/horizon/weekly/gru/`:
      {target}.pt              state_dict of a WeeklyGRU fit on ALL rows (train + test)
      {target}_norm.json       enc/known/y z-stats fit on ALL rows
      {target}_residuals.json  per-lead p10/p90 residuals from the held-out fold (honest bands)
      arch.json                {hidden, k_days, known_dim, use_nwp}

    Residual bands come from the benchmark hold-out (train->predict test); the shipped state_dict
    is a fresh fit on ALL data so serving gets the best model. This mirrors the existing RF export.
    """
    os.makedirs(GRU_OUT, exist_ok=True)
    all_mask = np.ones(len(S["tau"]), bool)
    common_arch = None
    for ti, tgt in enumerate(F.TARGETS):
        # per-lead residuals from the held-out test predictions
        te_pred = benchmark_preds[tgt]                                    # (n_te,) in W/m^2
        te_true = S["y"][te, ti]
        te_lead = S["lead"][te]
        residuals = {}
        for lead in sorted(set(te_lead.tolist())):
            sel = te_lead == lead
            r = (te_pred[sel] - te_true[sel])                             # signed: pred - actual
            residuals[str(int(lead))] = {"p10": float(np.quantile(r, 0.10)),
                                         "p90": float(np.quantile(r, 0.90))}

        # retrain on ALL rows -> the shipped model
        net, stats = _fit(S, all_mask, ti, use_nwp=True)
        torch.save(net.state_dict(), os.path.join(GRU_OUT, f"{tgt}.pt"))
        with open(os.path.join(GRU_OUT, f"{tgt}_norm.json"), "w") as f:
            json.dump(stats, f, indent=2)
        with open(os.path.join(GRU_OUT, f"{tgt}_residuals.json"), "w") as f:
            json.dump(residuals, f, indent=2)
        if common_arch is None:
            common_arch = {"hidden": int(stats["hidden"]), "k_days": int(stats["k_days"]),
                           "known_dim": int(stats["known_dim"]), "use_nwp": bool(stats["use_nwp"])}
    with open(os.path.join(GRU_OUT, "arch.json"), "w") as f:
        json.dump(common_arch, f, indent=2)


def _remove_legacy_weekly_rf() -> None:
    """Delete the deprecated per-lead RF weekly artifacts (models/horizon/weekly/lead1..lead7/)."""
    import shutil
    for n in F.LEADS:
        d = os.path.join(ROOT, "models", "horizon", "weekly", f"lead{n}")
        if os.path.isdir(d):
            shutil.rmtree(d)


# ---------------------------------------------------------------- entry point
def run(export: bool = False) -> None:
    """Benchmark run (writes results/ghana/rnn_weekly.csv); when `export` is true also persist the
    shipped GRU artifacts under models/horizon/weekly/gru/ and delete the legacy weekly/leadN/ dirs.

    Exposed as a callable so notebooks/export_inference_artifacts.py can invoke without a subprocess.
    """
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    full, nwp_cols = C.load_panel("weekly")
    C.CUTOFF = C.chrono_cutoff(full)
    leads = [1, 7] if QUICK else list(range(1, 8))
    if QUICK:
        full = full[full.city.isin(sorted(full.city.unique())[:4])]
    print(f"[{time.time()-t0:4.0f}s] QUICK={QUICK} cities={full.city.nunique()} cutoff={C.CUTOFF} "
          f"leads={leads}  export={export}", flush=True)

    rf = C.rf_weekly_baselines(full, C.CUTOFF)
    rf = rf[rf.lead.isin(leads)].copy()
    rf["lat"] = rf["city"].map(full.groupby("city")["lat"].first().to_dict())
    print(f"[{time.time()-t0:4.0f}s] RF weekly baselines done", flush=True)

    S = build_samples(full, leads)
    tr = S["tau"] <= C.CUTOFF
    te = S["tau"] > C.CUTOFF
    print(f"[{time.time()-t0:4.0f}s] samples train={tr.sum()} test={te.sum()}", flush=True)

    all_rows = []
    for arm in ["lag_only", "lag_nwp"]:
        all_rows += score(rf[rf.arm == arm], f"rf_{arm}")

    benchmark_preds: dict[str, np.ndarray] = {}
    for ti, tgt in enumerate(F.TARGETS):
        tm = time.time()
        pred = train_target(S, tr, te, ti, use_nwp=True)
        benchmark_preds[tgt] = pred
        d = pd.DataFrame(dict(city=S["city"][te], lead=S["lead"][te], lat=S["lat"][te],
                              target=tgt, y_true=S["y"][te, ti], y_pred=pred))
        all_rows += score(d, "rnn")
        print(f"[{time.time()-t0:4.0f}s]   {tgt} rnn trained+scored in {time.time()-tm:4.0f}s", flush=True)
        pd.DataFrame(all_rows).to_csv(OUT, index=False)     # incremental

    res = pd.DataFrame(all_rows)
    for base, name in [("rf_lag_only", "skill_vs_rf_lagonly"), ("rf_lag_nwp", "skill_vs_rf_lagnwp")]:
        b = res[res.model == base].set_index(["target", "lead", "city"])["RMSE"].rename("b")
        res = res.join(b, on=["target", "lead", "city"])
        res[name] = 1 - res["RMSE"] / res["b"]
        res = res.drop(columns="b")
    res.to_csv(OUT, index=False)

    a = res[res.city == "ALL"]
    print("\n== Weekly decay: R2 and skill vs RF floor, pooled (ALL) ==")
    for tgt in F.TARGETS:
        print(f"\n {tgt} (lead: rf_lagonly R2 | rf_lagnwp R2 | rnn R2 | rnn skill/floor):")
        for n in leads:
            def g(m):
                r = a[(a.target == tgt) & (a.lead == n) & (a.model == m)]
                return r.iloc[0] if len(r) else None
            lo, ln, rn = g("rf_lag_only"), g("rf_lag_nwp"), g("rnn")
            if rn is not None:
                print(f"   d{n}: {lo.R2:6.3f} | {ln.R2:6.3f} | {rn.R2:6.3f} | "
                      f"{rn.skill_vs_rf_lagonly:+.3f}")

    if export:
        tm = time.time()
        export_weekly_gru(S, tr, te, benchmark_preds)
        _remove_legacy_weekly_rf()
        print(f"\n[{time.time()-t0:4.0f}s] exported WeeklyGRU artifacts to {os.path.relpath(GRU_OUT, ROOT)} "
              f"(retrain on all rows: {time.time()-tm:4.0f}s); removed legacy weekly/leadN/*", flush=True)

    print(f"\nwrote {os.path.relpath(OUT, ROOT)}  |  DONE in {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true",
                    help="After the benchmark, persist the shipped GRU + norm stats + residuals to models/horizon/weekly/gru/")
    args = ap.parse_args()
    run(export=args.export)


if __name__ == "__main__":
    main()

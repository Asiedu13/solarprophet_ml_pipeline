"""
Day-ahead RNN benchmark (Stage 3) — real sequence models vs the incumbent Random Forest.

Implements the "Proposed protocol" of docs/2026-07-18-rnn-per-stage-opportunity-assessment.md for the
day-ahead horizon: slot deep sequence models in as extra ARMS beside the RF, on the SAME 16-city panel and
the SAME chronological 80/20 split, and score them on identical daytime test hours.

Arms (deep, PyTorch-Forecasting, global model trained across all 16 cities, per target GHI/DNI/DHI):
  lstm    RecurrentNetwork (LSTM) — the first honest windowed-recurrence test (the repo's old LSTM saw 1 step)
  gru     RecurrentNetwork (GRU)  — lighter recurrent baseline
  tft     TemporalFusionTransformer — LSTM+attention, native quantiles (the project's nominated architecture)
  deepar  DeepAR — autoregressive probabilistic RNN, global across cities
  nhits   NHiTS — non-RNN MLP control (guards against over-crediting recurrence)
Baselines (from rnn_benchmark_common.rf_dayahead_baselines, SAME test rows):
  rf_lag_only  the NWP-free floor (headline denominator)   rf_lag_nwp  the deployed RF   raw_nwp / smart

Deep models forecast a full 24 h day from a 48 h encoder window, consuming geometry + the +24 h NWP block as
known-future covariates. NOTE (disclosed): a multi-horizon decoder issues at 00:00 and predicts leads 1..24 h
within the day, so its effective lead is shorter than the RF's uniform 24 h — read head-to-head point wins
with that caveat; the sequence models' fair edges are probabilistic bands (pinball/PICP) and consolidation.

Writes results/ghana/rnn_dayahead.csv  (long: model, target, city, lat, metrics, + skill vs rf_lag_only/nwp).
QUICK=1 -> smoke config (few cities/epochs) to validate the pipeline fast.

Run:  uv run python notebooks/rnn_dayahead_experiment.py        (full)
      $env:QUICK=1; uv run python notebooks/rnn_dayahead_experiment.py   (smoke)
"""
from __future__ import annotations
import json, os, shutil, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import rnn_benchmark_common as C

import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import (TimeSeriesDataSet, TemporalFusionTransformer, DeepAR, RecurrentNetwork, NHiTS)
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss, NormalDistributionLoss, RMSE

QUICK = os.environ.get("QUICK", "") not in ("", "0", "false")
OUT = os.path.join(ROOT, "results", "ghana", "rnn_dayahead.csv")
CKPT_ROOT = os.path.join(ROOT, "models", "horizon", "dayahead")
# When true, save best-epoch weights of every (arm, target) deep model into
# models/horizon/dayahead/{arm}/{target}.ckpt for reproducibility (not wired into serving).
PERSIST = os.environ.get("RNN_PERSIST", "1") not in ("", "0", "false")
ENC, PRED = 24, 24                                    # 24 h encoder window -> 24 h day-ahead decoder
QUANTILES = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]   # PyTorch-Forecasting QuantileLoss default
Q_LO, Q_HI = 0.1, 0.9                                 # 80% interval for PICP
EPOCHS = int(os.environ.get("RNN_EPOCHS", 2 if QUICK else 15))
LIMIT_TRAIN = int(os.environ.get("RNN_LIMIT", 10 if QUICK else 200))   # cap batches/epoch -> bounded CPU cost
LIMIT_VAL = 5 if QUICK else 25
BATCH = 128
torch.set_num_threads(max(1, (os.cpu_count() or 4)))
pl.seed_everything(42, workers=True)


def base_known() -> list[str]:
    return ["lat", "Hour", "Month", "zenith", "cs_ghi", "cs_dni", "cs_dhi"]


def make_training(df: pd.DataFrame, target: str, known: list[str]) -> tuple[TimeSeriesDataSet, pd.DataFrame]:
    """Build the training TimeSeriesDataSet on the train split (time_idx<=cutoff); return it + the full df
    (with a `y` column) for later prediction. lat is a (constant) known real, so every model config is uniform
    and no per-model static-feature handling is needed."""
    d = df.copy()
    d["y"] = d[target + "_act"].astype(float)
    d = d.dropna(subset=["y"] + known).reset_index(drop=True)
    train_df = d[d.time_idx <= C.CUTOFF]
    training = TimeSeriesDataSet(
        train_df, time_idx="time_idx", target="y", group_ids=["city"],
        max_encoder_length=ENC, min_encoder_length=ENC,
        max_prediction_length=PRED, min_prediction_length=PRED,
        time_varying_known_reals=known, time_varying_unknown_reals=["y"],
        target_normalizer=GroupNormalizer(groups=["city"]),
        add_relative_time_idx=False, add_target_scales=True, allow_missing_timesteps=True)
    return training, d


def build_model(kind: str, training: TimeSeriesDataSet):
    hs = 16 if QUICK else 32
    if kind == "lstm":
        return RecurrentNetwork.from_dataset(training, cell_type="LSTM", hidden_size=hs, rnn_layers=2,
                                             dropout=0.15, loss=RMSE())
    if kind == "gru":
        return RecurrentNetwork.from_dataset(training, cell_type="GRU", hidden_size=hs, rnn_layers=2,
                                             dropout=0.15, loss=RMSE())
    if kind == "tft":
        return TemporalFusionTransformer.from_dataset(
            training, hidden_size=hs, attention_head_size=2, dropout=0.15,
            hidden_continuous_size=max(8, hs // 2), loss=QuantileLoss(QUANTILES))
    if kind == "deepar":
        return DeepAR.from_dataset(training, hidden_size=hs, rnn_layers=2, dropout=0.15,
                                   loss=NormalDistributionLoss())
    if kind == "nhits":
        return NHiTS.from_dataset(training, hidden_size=hs, loss=QuantileLoss(QUANTILES))
    raise ValueError(kind)


def train_model(model, training, full_df, kind: str = None, target: str = None):
    """Fit the deep model. When PERSIST is on and (kind, target) are supplied, save the best-epoch weights to
    models/horizon/dayahead/{kind}/{target}.ckpt via a Lightning ModelCheckpoint callback."""
    val_cut = C.CUTOFF - PRED * (3 if QUICK else 30)      # last stretch of train for early stopping
    tdl = training.to_dataloader(train=True, batch_size=BATCH, num_workers=0)
    val = TimeSeriesDataSet.from_dataset(training, full_df[full_df.time_idx <= C.CUTOFF],
                                         min_prediction_idx=val_cut, stop_randomization=True)
    vdl = val.to_dataloader(train=False, batch_size=BATCH, num_workers=0)
    callbacks = [EarlyStopping(monitor="val_loss", patience=2, mode="min")]
    persist_here = PERSIST and kind is not None and target is not None
    ckpt_cb = None
    if persist_here:
        ckpt_dir = os.path.join(CKPT_ROOT, kind)
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_cb = ModelCheckpoint(dirpath=ckpt_dir, filename=f"{target}",
                                  save_top_k=1, monitor="val_loss", mode="min")
        callbacks.append(ckpt_cb)
    trainer = pl.Trainer(max_epochs=EPOCHS, accelerator="cpu", enable_progress_bar=False, logger=False,
                         enable_checkpointing=persist_here, gradient_clip_val=0.1,
                         limit_train_batches=LIMIT_TRAIN, limit_val_batches=LIMIT_VAL,
                         callbacks=callbacks)
    trainer.fit(model, tdl, vdl)
    # Ensure the persisted file lands exactly at {kind}/{target}.ckpt regardless of Lightning's naming.
    if persist_here and ckpt_cb is not None and ckpt_cb.best_model_path:
        want = os.path.join(CKPT_ROOT, kind, f"{target}.ckpt")
        if os.path.abspath(ckpt_cb.best_model_path) != os.path.abspath(want):
            shutil.copy2(ckpt_cb.best_model_path, want)
    return model


def _hour_of(time_idx: np.ndarray) -> np.ndarray:
    return time_idx % 24                                  # series start at 00:00 UTC -> hour == time_idx % 24


def predict_daily(model, training, full_df, quant: bool):
    """One forecast per (city, test-day) issued at 00:00; expand the 24-step decoder to (city, time_idx).
    Returns a long df [city, time_idx, y_pred] (+ q_lo/q_hi/q50 if quant)."""
    pred_df = full_df[full_df.time_idx > C.CUTOFF - ENC]
    pds = TimeSeriesDataSet.from_dataset(training, pred_df, stop_randomization=True)
    dl = pds.to_dataloader(train=False, batch_size=512, num_workers=0)
    tk = dict(accelerator="cpu", logger=False, enable_progress_bar=False)
    # single "raw" pass yields the full quantile tensor for QuantileLoss models (and a 1-wide tensor for
    # point-loss models like the LSTM/GRU RMSE head); the median column is the point forecast.
    raw = model.predict(dl, mode="raw", return_index=True, trainer_kwargs=tk)
    out = raw.output
    pr = out["prediction"] if isinstance(out, dict) else getattr(out, "prediction")
    pr = np.asarray(pr).astype(float)
    if pr.ndim == 2:                                       # [n, PRED] -> [n, PRED, 1]
        pr = pr[..., None]
    idx = raw.index.reset_index(drop=True)
    start = idx["time_idx"].values
    keep = _hour_of(start) == 0                            # decoder starts at midnight -> a full calendar day
    has_q = quant and pr.shape[-1] == len(QUANTILES)
    med = QUANTILES.index(0.5) if has_q else 0
    rows = []
    for i in np.where(keep)[0]:
        city, t0 = idx["city"].iloc[i], int(start[i])
        for s in range(pr.shape[1]):
            r = dict(city=city, time_idx=t0 + s, y_pred=max(0.0, pr[i, s, med]))
            if has_q:
                qv = pr[i, s]
                r["q_lo"] = max(0.0, float(np.interp(Q_LO, QUANTILES, qv)))
                r["q_hi"] = max(0.0, float(np.interp(Q_HI, QUANTILES, qv)))
                r["q50"] = max(0.0, float(np.interp(0.5, QUANTILES, qv)))
            rows.append(r)
    return pd.DataFrame(rows)


def score(long_pred: pd.DataFrame, truth: pd.DataFrame, model: str, target: str) -> list[dict]:
    """long_pred[city,time_idx,y_pred(,q_*)] joined to daytime truth -> per-city + ALL metric rows."""
    j = long_pred.merge(truth, on=["city", "time_idx"], how="inner")
    j = j[j["daytime"]]
    rows = []
    lat_of = j.groupby("city")["lat"].first()
    for scope in ["ALL"] + sorted(j["city"].unique()):
        s = j if scope == "ALL" else j[j.city == scope]
        m = C.metrics(s["y_true"], s["y_pred"])
        rec = dict(model=model, target=target, city=scope,
                   lat=np.nan if scope == "ALL" else round(float(lat_of[scope]), 2), **m)
        if "q_lo" in s:
            rec["pinball50"] = C.pinball(s["y_true"], s["q50"], 0.5)
            rec["PICP80"] = C.picp(s["y_true"], s["q_lo"], s["q_hi"])
        rows.append(rec)
    return rows


def finalize(rows: list[dict]) -> pd.DataFrame:
    """Attach skill vs the RF NWP-free floor (headline) and vs the deployed RF lag_nwp; return the frame."""
    res = pd.DataFrame(rows)
    for base, name in [("rf_lag_only", "skill_vs_rf_lagonly"), ("rf_lag_nwp", "skill_vs_rf_lagnwp")]:
        b = res[res.model == base].set_index(["target", "city"])["RMSE"].rename("b")
        res = res.join(b, on=["target", "city"])
        res[name] = 1 - res["RMSE"] / res["b"]
        res = res.drop(columns="b")
    return res


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    full, nwp_cols = C.load_panel("dayahead")
    C.CUTOFF = C.chrono_cutoff(full)
    if QUICK:
        cities = sorted(full.city.unique())[:3]
        full = full[full.city.isin(cities)]
        targets, models = ["GHI"], ["gru", "tft", "nhits"]
    else:
        targets = os.environ.get("RNN_TARGETS", "GHI,DNI,DHI").split(",")
        models = os.environ.get("RNN_MODELS", "gru,tft,nhits").split(",")
    known = base_known() + nwp_cols                       # geometry + the +24h NWP block (lag_nwp equivalent)
    print(f"[{time.time()-t0:4.0f}s] QUICK={QUICK}  cities={full.city.nunique()}  cutoff={C.CUTOFF}  "
          f"known={len(known)}  targets={targets}  models={models}", flush=True)

    # --- RF incumbent arms on the identical test rows
    rf = C.rf_dayahead_baselines(full, nwp_cols, C.CUTOFF)
    print(f"[{time.time()-t0:4.0f}s] RF baselines done ({rf.arm.nunique()} arms)", flush=True)
    all_rows = []
    for tgt in targets:
        truth = full[full.time_idx > C.CUTOFF][["city", "time_idx", "daytime", "lat"]].copy()
        truth["y_true"] = full[full.time_idx > C.CUTOFF][tgt + "_act"].values
        rf_t = rf[rf.target == tgt]
        for arm in ["lag_only", "lag_nwp", "raw_nwp", "smart"]:
            a = rf_t[rf_t.arm == arm].rename(columns={"y_pred": "y_pred"})[["city", "time_idx", "y_pred"]]
            all_rows += score(a, truth, f"rf_{arm}", tgt)

        # --- deep arms (each isolated: one model failing never kills the run or the saved results)
        training, dfd = make_training(full, tgt, known)
        for kind in models:
            tm = time.time()
            try:
                model = build_model(kind, training)
                model = train_model(model, training, dfd, kind=kind, target=tgt)
                long_pred = predict_daily(model, training, dfd, quant=kind in ("tft", "deepar", "nhits"))
                all_rows += score(long_pred, truth, kind, tgt)
                print(f"[{time.time()-t0:4.0f}s]   {tgt} {kind:6s} trained+scored in {time.time()-tm:4.0f}s "
                      f"(pred rows={len(long_pred)})", flush=True)
            except Exception as e:
                import traceback
                print(f"[{time.time()-t0:4.0f}s]   {tgt} {kind:6s} FAILED after {time.time()-tm:4.0f}s: "
                      f"{type(e).__name__}: {e}", flush=True)
                traceback.print_exc()
        finalize(all_rows).to_csv(OUT, index=False)     # incremental save after every target
        print(f"[{time.time()-t0:4.0f}s] saved partial results through {tgt}", flush=True)

    res = finalize(all_rows)

    # read-out (pooled ALL)
    a = res[res.city == "ALL"].set_index(["model", "target"])
    print("\n== Day-ahead pooled (ALL cities) — RMSE / R2 / skill vs RF lag_only ==")
    order = ["rf_lag_only", "rf_lag_nwp", "raw_nwp", "smart"] + models
    for tgt in targets:
        print(f"\n {tgt}:")
        for m in order:
            if (m, tgt) in a.index:
                r = a.loc[(m, tgt)]
                extra = ""
                if "PICP80" in r and pd.notna(r.get("PICP80")):
                    extra = f"  PICP80 {r['PICP80']:.2f}  pinball50 {r['pinball50']:.1f}"
                print(f"   {m:12s} RMSE {r['RMSE']:6.1f}  R2 {r['R2']:6.3f}  "
                      f"skill/floor {r['skill_vs_rf_lagonly']:+.3f}{extra}")
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}  |  DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""Load the exported artifacts once and run predictions from an assembled feature frame.

Per-horizon architecture (Stage-9 verdict):
  * day-ahead : RF+NWP per target (unchanged; best point accuracy on GHI/DNI, ties on DHI)
  * weekly    : Stage-9 gapped GRU, one pooled model per target across all 16 cities and all 7 leads
  * monthly   : per-(city, month) climatology lookup (near-optimal by Stage-5)

Every horizon also emits P10/P90 uncertainty bands: RF and GRU use the persisted per-target
(and per-lead, for weekly) residual quantiles from a held-out fold; monthly uses the inter-annual
p10/p90 already carried in climatology.csv.
"""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
from fastapi import HTTPException

from . import features as F
from .models import WeeklyGRU

ART = Path(__file__).resolve().parents[1] / "models" / "horizon"
TARGETS = F.TARGETS


# ---------------------------------------------------------------- artifact loading (all cached once)
def _require(p: Path):
    if not p.exists():
        raise HTTPException(503, {"code": "model_not_loaded",
                                  "message": f"artifact missing: {p.name} — run export_inference_artifacts.py"})
    return p


@lru_cache(maxsize=1)
def load_dayahead() -> dict:
    """Day-ahead RF bundle: per-target model + scaler + shared feature list + residual bands."""
    d = ART / "dayahead"
    meta = json.loads(_require(d / "features.json").read_text())
    residuals = json.loads(_require(d / "residuals.json").read_text())
    return {
        "features": meta["features"],
        "models": {t: joblib.load(_require(d / f"{t}_rf.pkl")) for t in TARGETS},
        "scalers": {t: joblib.load(_require(d / f"{t}_scaler.pkl")) for t in TARGETS},
        "residuals": residuals,     # {"GHI": {"p10": ..., "p90": ..., "n": ...}, ...}
    }


@lru_cache(maxsize=1)
def load_weekly_gru() -> dict:
    """Weekly GRU bundle: per-target state_dict + norm stats + per-lead residual bands + arch config.

    Reconstructs each `WeeklyGRU(known_dim=stats['known_dim'], hid=stats['hidden'])` and loads its
    persisted weights. Sets `.eval()` — no dropout at inference. Torch runs on CPU (single-thread OK for
    ~24 samples/request).
    """
    d = ART / "weekly" / "gru"
    arch = json.loads(_require(d / "arch.json").read_text())
    nets: dict[str, WeeklyGRU] = {}
    stats: dict[str, dict] = {}
    residuals: dict[str, dict] = {}
    for t in TARGETS:
        stats[t] = json.loads(_require(d / f"{t}_norm.json").read_text())
        residuals[t] = json.loads(_require(d / f"{t}_residuals.json").read_text())
        net = WeeklyGRU(int(stats[t]["known_dim"]), hid=int(stats[t]["hidden"]))
        state = torch.load(_require(d / f"{t}.pt"), map_location="cpu")
        net.load_state_dict(state)
        net.eval()
        nets[t] = net
    return {"arch": arch, "nets": nets, "stats": stats, "residuals": residuals}


@lru_cache(maxsize=1)
def monthly_clim() -> pd.DataFrame:
    return pd.read_csv(_require(ART / "monthly" / "climatology.csv"))


@lru_cache(maxsize=1)
def kclim() -> pd.DataFrame:
    return pd.read_csv(_require(ART / "monthly" / "kclim.csv"))


# ---------------------------------------------------------------- day-ahead: RF + residual bands
def predict_dayahead(feature_df: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Apply scaler+RF per target and add residual bands. Returns {target: {point, p10, p90}}, each array
    aligned to feature_df.index; night (cs_ghi<=1) zeroed for point and bands alike."""
    art = load_dayahead()
    feats = art["features"]
    missing = [c for c in feats if c not in feature_df.columns]
    if missing:
        raise HTTPException(422, {"code": "missing_features", "message": f"missing feature columns: {missing}"})
    X = feature_df[feats]
    night = feature_df["cs_ghi"].values <= 1.0 if "cs_ghi" in feature_df else np.zeros(len(feature_df), bool)
    out: dict[str, dict[str, np.ndarray]] = {}
    for t in TARGETS:
        point = np.clip(art["models"][t].predict(art["scalers"][t].transform(X)), 0, None)
        r = art["residuals"].get(t, {})
        p10 = np.clip(point - float(r.get("p90", 0.0)), 0, None)     # subtract UPPER residual to get lower band
        p90 = np.clip(point - float(r.get("p10", 0.0)), 0, None)     # subtract LOWER (often negative) => higher
        point[night] = 0.0; p10[night] = 0.0; p90[night] = 0.0
        out[t] = {"point": point, "p10": p10, "p90": p90}
    return out


# ---------------------------------------------------------------- weekly: GRU + per-lead residual bands
def predict_weekly_gru(bundle: dict) -> dict[str, dict[str, np.ndarray]]:
    """Forward-pass the WeeklyGRU on the assembled `bundle` from openmeteo.assemble_weekly_gru.

    `bundle` has keys `feat` (geometry frame with night mask), `enc` shape (N, K, 3), `known` shape (N, D),
    and `times`. Returns {target: {point, p10, p90}} arrays of length N; night zeroed.
    """
    art = load_weekly_gru()
    enc = bundle["enc"]
    known = bundle["known"]
    feat = bundle["feat"]
    # every request forecasts one lead, so pick the residual quantiles for it. All rows share the same lead
    # under the current live path; if you ever mix leads in one request, this needs to become row-wise.
    # We recover lead from the known-block's normalised value: known[:, 9] == lead/7 * ks[9] + km[9] pre-standardisation.
    lead = int(round(float(bundle.get("lead", 0)))) or None
    if lead is None:
        raise HTTPException(500, {"code": "internal", "message": "assemble_weekly_gru must attach 'lead'"})
    night = feat["cs_ghi"].values <= 1.0 if "cs_ghi" in feat else np.zeros(len(feat), bool)
    out: dict[str, dict[str, np.ndarray]] = {}
    for t in TARGETS:
        s = art["stats"][t]
        enc_m = np.asarray(s["enc_mean"], np.float32)
        enc_s = np.asarray(s["enc_std"], np.float32)
        km = np.asarray(s["known_mean"], np.float32)
        ks = np.asarray(s["known_std"], np.float32)
        Xe = torch.tensor((enc - enc_m) / enc_s, dtype=torch.float32)
        Xk = torch.tensor((known - km) / ks, dtype=torch.float32)
        with torch.no_grad():
            yhat = art["nets"][t](Xe, Xk).numpy()
        point = np.clip(yhat * float(s["y_std"]) + float(s["y_mean"]), 0, None)
        r = art["residuals"][t].get(str(lead), {"p10": 0.0, "p90": 0.0})
        p10 = np.clip(point - float(r["p90"]), 0, None)
        p90 = np.clip(point - float(r["p10"]), 0, None)
        point[night] = 0.0; p10[night] = 0.0; p90[night] = 0.0
        out[t] = {"point": point, "p10": p10, "p90": p90}
    return out


# ---------------------------------------------------------------- monthly: climatology lookup + inter-annual bands
def monthly_lookup(city: str, month: int) -> dict:
    df = monthly_clim()
    row = df[(df.city == city) & (df.month == month)]
    if not len(row):
        raise HTTPException(404, {"code": "no_climatology", "message": f"no climatology for {city} month {month}"})
    r = row.iloc[0]
    return {t: {"mean": round(float(r[t]), 1),
                "p10": round(float(r.get(f"{t}_p10", r[t])), 1),
                "p90": round(float(r.get(f"{t}_p90", r[t])), 1)} for t in TARGETS}


def kclim_frame(city: str, month: int) -> pd.DataFrame:
    """(hour -> kGHI/kDNI/kDHI) for a city+month; falls back to the pooled all-city shape if absent."""
    df = kclim()
    sub = df[(df.city == city) & (df.month == month)]
    if not len(sub):
        sub = df[df.month == month].groupby("hour")[["kGHI", "kDNI", "kDHI"]].mean().reset_index()
    return sub.set_index("hour")[["kGHI", "kDNI", "kDHI"]]

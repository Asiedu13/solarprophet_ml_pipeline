"""Load the exported artifacts once and run predictions from an assembled feature frame."""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from fastapi import HTTPException

from . import features as F

ART = Path(__file__).resolve().parents[1] / "models" / "horizon"
TARGETS = F.TARGETS


def _require(p: Path):
    if not p.exists():
        raise HTTPException(503, {"code": "model_not_loaded",
                                  "message": f"artifact missing: {p.name} — run export_inference_artifacts.py"})
    return p


@lru_cache(maxsize=16)
def _load_set(subdir: str) -> dict:
    """Load {features, models{tgt}, scalers{tgt}} for a dayahead / weekly-leadN artifact directory."""
    d = ART / subdir
    meta = json.loads(_require(d / "features.json").read_text())
    models = {t: joblib.load(_require(d / f"{t}_rf.pkl")) for t in TARGETS}
    scalers = {t: joblib.load(_require(d / f"{t}_scaler.pkl")) for t in TARGETS}
    return {"features": meta["features"], "models": models, "scalers": scalers}


def load_dayahead() -> dict:
    return _load_set("dayahead")


def load_weekly(lead: int) -> dict:
    if lead not in F.LEADS:
        raise HTTPException(422, {"code": "invalid_lead", "message": "lead must be 1..7"})
    return _load_set(f"weekly/lead{lead}")


@lru_cache(maxsize=1)
def monthly_clim() -> pd.DataFrame:
    return pd.read_csv(_require(ART / "monthly" / "climatology.csv"))


@lru_cache(maxsize=1)
def kclim() -> pd.DataFrame:
    return pd.read_csv(_require(ART / "monthly" / "kclim.csv"))


def predict(feature_df: pd.DataFrame, artifact: dict) -> dict[str, np.ndarray]:
    """Apply scaler+RF per target on the given feature frame; clip >=0 and zero out night (cs_ghi<=1)."""
    feats = artifact["features"]
    missing = [c for c in feats if c not in feature_df.columns]
    if missing:
        raise HTTPException(422, {"code": "missing_features", "message": f"missing feature columns: {missing}"})
    X = feature_df[feats]
    night = feature_df["cs_ghi"].values <= 1.0 if "cs_ghi" in feature_df else np.zeros(len(feature_df), bool)
    out = {}
    for t in TARGETS:
        pred = np.clip(artifact["models"][t].predict(artifact["scalers"][t].transform(X)), 0, None)
        pred[night] = 0.0
        out[t] = pred
    return out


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

"""
Shared feature builder for the horizon models — the single source of truth used by BOTH the training-side
export (`notebooks/export_inference_artifacts.py`) and the serving-side inference (`serving/inference.py`).

It centralises the three things that must match exactly between train and serve:
  1. geometry  — pvlib Ineichen clear-sky (cs_ghi/dni/dhi) + solar zenith + calendar (Month/Day/Hour),
  2. the clear-sky index k of the actuals (kGHI/kDNI/kDHI),
  3. the feature-column names and ordering per horizon / lead.

Training reproduces the experiment lag columns by shifting a continuous hourly series (`build_training_*`);
serving assembles the same columns for future target hours from separately-fetched recent actuals
(`lag_columns_*` + the caller/openmeteo path). Because both select+order columns through `feature_names_*`
and compute geometry through `geometry()`, the two paths are guaranteed consistent.

Mirrors the logic in notebooks/nwp_ghana_experiment.py and notebooks/nwp_ghana_weekly_experiment.py.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pvlib

# ------------------------------------------------------------------ constants (identical to experiments)
CSK = 10.0                                        # daytime threshold on clear-sky GHI (W/m2)
TARGETS = ["GHI", "DNI", "DHI"]
CSCOL = {"GHI": "cs_ghi", "DNI": "cs_dni", "DHI": "cs_dhi"}
KNOWN = ["Month", "Day", "Hour", "lat", "zenith", "cs_ghi", "cs_dni", "cs_dhi"]
LAG_BASES = ["GHI_act", "DNI_act", "DHI_act", "kGHI", "kDNI", "kDHI"]
# NWP forecast block. Day-ahead uses the bare names; weekly uses per-lead <name>_day{N}.
NWP_BASE = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation",
            "cloud_cover", "temperature_2m", "relative_humidity_2m"]
RAWNWP = {"GHI": "shortwave_radiation", "DNI": "direct_normal_irradiance", "DHI": "diffuse_radiation"}
LEADS = list(range(1, 8))


# ------------------------------------------------------------------ geometry / k-index
def geometry(times, lat: float, lon: float, alt: float) -> pd.DataFrame:
    """Clear-sky (Ineichen) + zenith + calendar for a UTC time index. `times` -> tz-naive or aware datetimes.

    Returns a DataFrame indexed 0..n-1 with columns: Month, Day, Hour, lat, zenith, cs_ghi, cs_dni, cs_dhi.
    """
    t = pd.DatetimeIndex(pd.to_datetime(times))
    if t.tz is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    loc = pvlib.location.Location(lat, lon, "UTC", alt)
    cs = loc.get_clearsky(t, model="ineichen")
    sp = loc.get_solarposition(t)
    return pd.DataFrame({
        "Month": t.month, "Day": t.day, "Hour": t.hour, "lat": lat,
        "zenith": sp["zenith"].values,
        "cs_ghi": cs["ghi"].values, "cs_dni": cs["dni"].values, "cs_dhi": cs["dhi"].values,
    })


def kindex(actual, cs) -> np.ndarray:
    """Clear-sky index of the actuals, clipped to [0, 1.5]; 0 where the sun is down (cs<=CSK)."""
    actual = np.asarray(actual, float)
    cs = np.asarray(cs, float)
    safe = np.where(cs > 0, cs, 1.0)
    return np.where(cs > CSK, np.clip(actual / safe, 0, 1.5), 0.0)


# ------------------------------------------------------------------ feature-name helpers (ordering)
def lag_columns_dayahead() -> list[str]:
    return [f"{b}_lag" for b in LAG_BASES]


def lag_columns_weekly(lead: int) -> list[str]:
    return [f"{b}_lag{lead}" for b in LAG_BASES]


def nwp_columns_dayahead(available: list[str] | None = None) -> list[str]:
    cols = [f"nwp_{v}" for v in NWP_BASE]
    return [c for c in cols if available is None or c in available]


def nwp_columns_weekly(lead: int, available: list[str] | None = None) -> list[str]:
    cols = [f"nwp_{v}_day{lead}" for v in NWP_BASE]
    return [c for c in cols if available is None or c in available]


def feature_names_dayahead(nwp_cols: list[str]) -> list[str]:
    return KNOWN + lag_columns_dayahead() + nwp_cols


def feature_names_weekly(lead: int, nwp_cols: list[str]) -> list[str]:
    return KNOWN + lag_columns_weekly(lead) + nwp_cols


# ------------------------------------------------------------------ TRAINING frame builders (export side)
def build_training_dayahead(df: pd.DataFrame) -> pd.DataFrame:
    """From a raw datasets/nwp_dayahead/<city>.csv frame -> geometry + k + 24h lags (mirrors build_city)."""
    df = df.sort_values("time").reset_index(drop=True)
    g = geometry(df["time"], df["lat"].iloc[0], df["lon"].iloc[0], df["alt"].iloc[0])
    df = pd.concat([df.drop(columns=[c for c in g.columns if c in df.columns]), g], axis=1)
    for c in TARGETS:
        df["k" + c] = kindex(df[c + "_act"].values, df[CSCOL[c]].values)
    for b in LAG_BASES:
        df[f"{b}_lag"] = df[b].shift(24)
    return df


def build_training_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """From a raw datasets/nwp_weekly/<city>.csv frame -> geometry + k + per-lead 24*N lags."""
    df = df.sort_values("time").reset_index(drop=True)
    g = geometry(df["time"], df["lat"].iloc[0], df["lon"].iloc[0], df["alt"].iloc[0])
    df = pd.concat([df.drop(columns=[c for c in g.columns if c in df.columns]), g], axis=1)
    for c in TARGETS:
        df["k" + c] = kindex(df[c + "_act"].values, df[CSCOL[c]].values)
    for n in LEADS:
        for b in LAG_BASES:
            df[f"{b}_lag{n}"] = df[b].shift(24 * n)
    return df


# ------------------------------------------------------------------ WEEKLY GRU feature builders (serving)
# The Stage-9 gapped GRU (models/horizon/weekly/gru/, trained by notebooks/rnn_weekly_experiment.py) reads
# TWO blocks per (city, target hour tau, lead N):
#   * an ENCODER of shape [K, 3] — the last K=7 same-hour daily observations of [GHI, DNI, DHI], starting
#     at issue time (tau - 24N) and stepping back 24h at each step; and
#   * a KNOWN vector fusing astronomy at tau, cyclic time, lead/K, and the +24N h NWP forecast.
# Both mirror rnn_weekly_experiment.build_samples exactly.
def build_weekly_encoder(recent_at_lag_times: pd.DataFrame, k: int) -> np.ndarray:
    """Same-hour daily encoder [K, 3] for one target time. `recent_at_lag_times` must be K rows keyed 0..K-1
    with columns GHI_act, DNI_act, DHI_act ordered j=0 (closest, tau-24N) -> j=K-1 (furthest, tau-24(N+K-1))."""
    arr = recent_at_lag_times[[t + "_act" for t in TARGETS]].to_numpy(dtype=np.float32)
    if arr.shape != (k, 3):
        raise ValueError(f"encoder shape {arr.shape} != (K={k}, 3)")
    return arr


def build_weekly_known(geometry_row: pd.Series, lat: float, lead: int, doy: int,
                       nwp_row: pd.Series | None) -> np.ndarray:
    """Row-form known vector for one target hour. Matches the exact ordering used at training:
       [zenith, cs_ghi, cs_dni, cs_dhi, lat, sin(2piH/24), cos(2piH/24), sin(2piDOY/365), cos(2piDOY/365),
        lead/7, nwp_shortwave, nwp_dni, nwp_dhi, nwp_cloud, nwp_temp, nwp_rh]
    The trailing 6 NWP entries are appended only when the shipped GRU was trained with use_nwp=True
    (which is the case for the Stage-9 model). Pass `nwp_row=None` to omit them (kb-only variant)."""
    hour = float(geometry_row["Hour"])
    base = np.array([float(geometry_row["zenith"]), float(geometry_row["cs_ghi"]),
                     float(geometry_row["cs_dni"]), float(geometry_row["cs_dhi"]),
                     float(lat),
                     np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                     np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365),
                     float(lead) / 7.0], dtype=np.float32)
    if nwp_row is None:
        return base
    nwp = np.array([float(nwp_row.get(v, np.nan)) for v in NWP_BASE], dtype=np.float32)
    return np.concatenate([base, nwp])

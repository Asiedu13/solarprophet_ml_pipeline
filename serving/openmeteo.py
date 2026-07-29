"""
Live weather for the forecast endpoints: fetch Open-Meteo (NWP forecast + recent satellite actuals) and
assemble the exact feature frames the models expect. Same endpoints/variables as notebooks/nwp_ghana_fetch.py.

The caller never sees any of this — it hands the service a city and gets a forecast back.
"""
from __future__ import annotations
import datetime as dt
import numpy as np
import pandas as pd
import requests
from fastapi import HTTPException

from . import features as F
from . import inference as I

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SAT_URL = "https://satellite-api.open-meteo.com/v1/archive"

# every NWP var any horizon might use (superset of day-ahead + weekly blocks)
FORECAST_VARS = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation",
                 "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
                 "temperature_2m", "relative_humidity_2m", "dew_point_2m",
                 "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
SAT_VARS = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation"]
LAG_KMAP = {"GHI_act": "kGHI", "DNI_act": "kDNI", "DHI_act": "kDHI",
            "kGHI": "kGHI", "kDNI": "kDNI", "kDHI": "kDHI"}
KCOL = {"kGHI": "cs_ghi", "kDNI": "cs_dni", "kDHI": "cs_dhi"}


def _get(url, params):
    try:
        r = requests.get(url, params=params, timeout=60)
    except requests.exceptions.RequestException as e:
        raise HTTPException(503, {"code": "upstream_unavailable", "message": f"open-meteo: {e}"})
    if r.status_code != 200:
        raise HTTPException(503, {"code": "upstream_unavailable", "message": f"open-meteo HTTP {r.status_code}"})
    return pd.DataFrame(r.json()["hourly"]).assign(time=lambda d: pd.to_datetime(d["time"]))


def fetch_forecast(lat: float, lon: float, days: int = 8) -> pd.DataFrame:
    return _get(FORECAST_URL, dict(latitude=lat, longitude=lon, hourly=",".join(FORECAST_VARS),
                                   forecast_days=days, timezone="UTC"))


def fetch_recent_actuals(lat: float, lon: float, alt: float, past_days: int = 15) -> pd.DataFrame:
    """Recent satellite actuals + their clear-sky index, for the lag features. Empty frame if none.

    Default `past_days` is 15 to cover the weekly GRU's worst-case encoder window (lead N=7 with K=7 same-hour
    daily observations reaches back 13 days; +2 days buffer for satellite staleness). Day-ahead only needs
    24 h and monthly none, but a single fetch shared across horizons is simpler than horizon-specific ranges.
    """
    end = dt.date.today()
    start = end - dt.timedelta(days=past_days)
    df = _get(SAT_URL, dict(latitude=lat, longitude=lon, hourly=",".join(SAT_VARS),
                            start_date=start.isoformat(), end_date=end.isoformat(), timezone="UTC"))
    df = df.rename(columns={"shortwave_radiation": "GHI_act", "direct_normal_irradiance": "DNI_act",
                            "diffuse_radiation": "DHI_act"})
    df = df.dropna(subset=["GHI_act"])
    if len(df):
        g = F.geometry(df["time"], lat, lon, alt)
        for t in F.TARGETS:
            df["k" + t] = F.kindex(df[t + "_act"].values, g[F.CSCOL[t]].values)
    return df


def _assemble(times, city_meta, month, nwp_df, nwp_cols, lag_offset_h, lag_names, recent):
    """Build one feature frame: geometry + nwp columns + lag columns (with climatology fallback)."""
    lat, lon, alt = city_meta["lat"], city_meta["lon"], city_meta["alt"]
    times = pd.DatetimeIndex(pd.to_datetime(times))
    feat = F.geometry(times, lat, lon, alt)

    nwp_at = nwp_df.set_index("time")
    for col in nwp_cols:                                   # col = "nwp_<var>" or "nwp_<var>_day{n}"
        var = col[len("nwp_"):]
        if var.rsplit("_day", 1)[-1].isdigit():
            var = var.rsplit("_day", 1)[0]
        feat[col] = nwp_at[var].reindex(times).values if var in nwp_at else np.nan

    # lag features at time (tau - offset); fall back to climatology k-shape when the actual is missing
    lag_times = times - pd.Timedelta(hours=lag_offset_h)
    cs_lag = F.geometry(lag_times, lat, lon, alt)
    kc = I.kclim_frame(city_meta["city"], month)
    rk = recent.set_index("time") if recent is not None and len(recent) else None
    fallback_used = False
    for base, col in zip(F.LAG_BASES, lag_names):
        kname = LAG_KMAP[base]
        primary = rk[base].reindex(lag_times).values if (rk is not None and base in rk) else np.full(len(times), np.nan)
        k_fb = kc[kname].reindex(lag_times.hour).values
        fb = k_fb if base.startswith("k") else k_fb * cs_lag[KCOL[kname]].values
        miss = ~np.isfinite(primary)
        if miss.any():
            fallback_used = True
            primary = np.where(miss, fb, primary)
        feat[col] = np.clip(primary, 0, 1.5 if base.startswith("k") else None)

    staleness = None
    if rk is not None:
        hrs = (pd.Timestamp.utcnow().tz_localize(None) - rk.index.max()).total_seconds() / 3600
        staleness = round(max(0.0, hrs), 1)
    return feat, {"lag_fallback": "climatology" if fallback_used else None, "lag_staleness_hours": staleness}


def assemble_dayahead(city_meta, target_date: dt.date, nwp_df, recent):
    art = I.load_dayahead()
    nwp_cols = [c for c in art["features"] if c.startswith("nwp_")]
    times = pd.date_range(f"{target_date}T00:00", f"{target_date}T23:00", freq="1h")
    feat, prov = _assemble(times, city_meta, target_date.month, nwp_df, nwp_cols, 24, F.lag_columns_dayahead(), recent)
    feat["time"] = times
    return feat, prov


def assemble_weekly_gru(city_meta, lead: int, target_date: dt.date, nwp_df, recent):
    """Assemble the WeeklyGRU input tensors + geometry frame for the 24 hourly slots of `target_date` at
    lead N. Returns (bundle, provenance) where bundle is:

      times   : pandas DatetimeIndex, length 24
      feat    : DataFrame(times) with geometry + nwp_<var> columns (for the energy path + night mask)
      enc     : ndarray shape (24, K, 3) — same-hour daily history [GHI_act, DNI_act, DHI_act], ordered
                 j=0 (closest, tau-24N) -> j=K-1 (furthest, tau-24(N+K-1))
      known   : ndarray shape (24, D) — [zenith, cs_ghi, cs_dni, cs_dhi, lat, sinH, cosH, sinDOY, cosDOY,
                                          lead/7, nwp_shortwave, nwp_dni, nwp_dhi, nwp_cloud, nwp_temp, nwp_rh]

    Encoder rows missing from `recent` (stale satellite tail, cache gap) fall back to the (city, month, hour)
    climatology k-shape * clear-sky at the lag time — the same fallback the day-ahead lag builder uses.
    """
    from .models import WEEKLY_K_DAYS as K
    lat, lon, alt = city_meta["lat"], city_meta["lon"], city_meta["alt"]
    times = pd.date_range(f"{target_date}T00:00", f"{target_date}T23:00", freq="1h")
    feat = F.geometry(times, lat, lon, alt)

    # NWP block at the target hour: bare-name columns from the current forecast API (there is only one
    # canonical forecast to serve, unlike training where Previous-Runs supplied a distinct `_dayN` variant).
    nwp_at = nwp_df.set_index("time")
    for v in F.NWP_BASE:
        feat[f"nwp_{v}"] = nwp_at[v].reindex(times).values if v in nwp_at else np.nan

    # Encoder [24, K, 3] — pull K same-hour daily actuals per target hour, then climatology-fill any gaps.
    enc = np.full((len(times), K, 3), np.nan, dtype=np.float32)
    rk = recent.set_index("time") if (recent is not None and len(recent)) else None
    lag_times_flat = pd.DatetimeIndex(
        [tau - pd.Timedelta(hours=24 * (lead + j)) for tau in times for j in range(K)])
    if rk is not None:
        act = rk.reindex(lag_times_flat)[["GHI_act", "DNI_act", "DHI_act"]].to_numpy(dtype=np.float32)
        enc = act.reshape(len(times), K, 3)

    if np.isnan(enc).any():
        # climatology fallback: k(city,month,hour) * clear-sky(lat,lon,alt) at each lag time
        kc = I.kclim_frame(city_meta["city"], target_date.month)
        cs_lag = F.geometry(lag_times_flat, lat, lon, alt)
        cs_ghi = cs_lag["cs_ghi"].to_numpy(dtype=np.float32).reshape(len(times), K)
        cs_dni = cs_lag["cs_dni"].to_numpy(dtype=np.float32).reshape(len(times), K)
        cs_dhi = cs_lag["cs_dhi"].to_numpy(dtype=np.float32).reshape(len(times), K)
        k_h = kc.reindex(lag_times_flat.hour).fillna(0.0)
        kghi = k_h["kGHI"].to_numpy(dtype=np.float32).reshape(len(times), K)
        kdni = k_h["kDNI"].to_numpy(dtype=np.float32).reshape(len(times), K)
        kdhi = k_h["kDHI"].to_numpy(dtype=np.float32).reshape(len(times), K)
        fb = np.stack([kghi * cs_ghi, kdni * cs_dni, kdhi * cs_dhi], axis=-1)
        miss = ~np.isfinite(enc)
        enc = np.where(miss, fb, enc)
    enc = np.clip(np.nan_to_num(enc, nan=0.0), 0, None)

    # Known [24, D] via the shared row-form builder.
    doys = times.dayofyear.to_numpy()
    D = 10 + len(F.NWP_BASE)
    known = np.zeros((len(times), D), dtype=np.float32)
    for i in range(len(times)):
        nwp_row = feat.iloc[i][[f"nwp_{v}" for v in F.NWP_BASE]].rename(
            lambda c: c[len("nwp_"):])
        known[i] = F.build_weekly_known(feat.iloc[i], lat, lead, int(doys[i]), nwp_row)
    # NaN-safe: any missing NWP variable (shouldn't happen with fetch_forecast but be defensive)
    known = np.nan_to_num(known, nan=0.0)

    staleness = None
    if rk is not None and len(rk):
        hrs = (pd.Timestamp.utcnow().tz_localize(None) - rk.index.max()).total_seconds() / 3600
        staleness = round(max(0.0, hrs), 1)
    feat = feat.copy()
    feat["time"] = times
    return ({"times": times, "feat": feat, "enc": enc, "known": known, "lead": int(lead)},
            {"encoder_days": int(K), "lag_staleness_hours": staleness,
             "encoder_fallback": "climatology" if rk is None or np.isnan(enc).any() else None})


def assemble_supplied_dayahead(city_meta, rows: list[dict]):
    """Build the day-ahead RF feature frame from CALLER-SUPPLIED rows. Each row: `time`, `nwp_<var>` values,
    and optional `recent_actuals` {GHI,DNI,DHI} placed at (time - 24h) for the lag features. Reuses the exact
    same `_assemble` as the live path so /predict and /forecast produce identical features."""
    df = pd.DataFrame(rows)
    if "time" not in df:
        raise HTTPException(422, {"code": "missing_time", "message": "each row needs a 'time'"})
    times = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    nwp_cols = [c for c in I.load_dayahead()["features"] if c.startswith("nwp_")]

    nwp_df = pd.DataFrame({"time": times})
    for col in [c for c in df.columns if c.startswith("nwp_")]:
        var = col[len("nwp_"):].rsplit("_day", 1)[0]
        nwp_df[var] = df[col].values

    recent = None
    if "recent_actuals" in df and df["recent_actuals"].notna().any():
        ra = pd.json_normalize(df["recent_actuals"])
        lag_times = times - pd.Timedelta(hours=24)
        g = F.geometry(lag_times, city_meta["lat"], city_meta["lon"], city_meta["alt"])
        recent = pd.DataFrame({"time": lag_times})
        for t in F.TARGETS:
            recent[t + "_act"] = pd.to_numeric(ra.get(t), errors="coerce").values
            recent["k" + t] = F.kindex(recent[t + "_act"].values, g[F.CSCOL[t]].values)

    feat, prov = _assemble(times, city_meta, int(times[0].month), nwp_df, nwp_cols, 24,
                           F.lag_columns_dayahead(), recent)
    feat["time"] = times
    return feat, prov


def assemble_supplied_weekly_gru(city_meta, rows: list[dict], lead: int):
    """Build the WeeklyGRU input bundle from CALLER-SUPPLIED rows (offline /predict/weekly).

    Each row must include:
      time                    ISO target hour tau
      nwp_<var>               the 6 forecast variables at tau (bare names, e.g. nwp_shortwave_radiation)
      encoder                 list of K=7 [GHI, DNI, DHI] arrays, j=0 = tau-24N (closest), j=6 = tau-24(N+6)

    Returns the same bundle shape as openmeteo.assemble_weekly_gru so inference.predict_weekly_gru is reused.
    """
    from .models import WEEKLY_K_DAYS as K
    if not (1 <= lead <= 7):
        raise HTTPException(422, {"code": "invalid_lead", "message": "weekly predict needs lead 1..7"})
    df = pd.DataFrame(rows)
    if "time" not in df:
        raise HTTPException(422, {"code": "missing_time", "message": "each row needs a 'time'"})
    if "encoder" not in df:
        raise HTTPException(422, {"code": "missing_encoder",
                                  "message": f"each weekly-predict row needs 'encoder': K={K} rows of [GHI,DNI,DHI]"})
    times = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    lat, lon, alt = city_meta["lat"], city_meta["lon"], city_meta["alt"]
    feat = F.geometry(times, lat, lon, alt)
    for v in F.NWP_BASE:
        col = f"nwp_{v}"
        feat[col] = pd.to_numeric(df[col], errors="coerce").values if col in df else np.nan

    enc = np.array([np.asarray(r, dtype=np.float32) for r in df["encoder"].tolist()])
    if enc.ndim != 3 or enc.shape[1:] != (K, 3):
        raise HTTPException(422, {"code": "bad_encoder_shape",
                                  "message": f"each 'encoder' must be shape [{K}, 3]; got {enc.shape[1:]}"})
    enc = np.clip(np.nan_to_num(enc, nan=0.0), 0, None)

    doys = times.dayofyear.to_numpy()
    D = 10 + len(F.NWP_BASE)
    known = np.zeros((len(times), D), dtype=np.float32)
    for i in range(len(times)):
        nwp_row = feat.iloc[i][[f"nwp_{v}" for v in F.NWP_BASE]].rename(
            lambda c: c[len("nwp_"):])
        known[i] = F.build_weekly_known(feat.iloc[i], lat, lead, int(doys[i]), nwp_row)
    known = np.nan_to_num(known, nan=0.0)

    feat = feat.copy()
    feat["time"] = times
    return ({"times": times, "feat": feat, "enc": enc, "known": known, "lead": int(lead)},
            {"source": "supplied"})

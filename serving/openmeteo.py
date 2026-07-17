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


def fetch_recent_actuals(lat: float, lon: float, alt: float, past_days: int = 10) -> pd.DataFrame:
    """Recent satellite actuals + their clear-sky index, for the lag features. Empty frame if none."""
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


def assemble_weekly_lead(city_meta, lead: int, target_date: dt.date, nwp_df, recent):
    art = I.load_weekly(lead)
    nwp_cols = [c for c in art["features"] if c.startswith("nwp_")]
    times = pd.date_range(f"{target_date}T00:00", f"{target_date}T23:00", freq="1h")
    feat, prov = _assemble(times, city_meta, target_date.month, nwp_df, nwp_cols,
                           24 * lead, F.lag_columns_weekly(lead), recent)
    feat["time"] = times
    return feat, prov


def assemble_supplied(city_meta, rows: list[dict], lead: int | None):
    """Build a feature frame from CALLER-SUPPLIED rows (the /predict path). Each row: a `time`, the
    `nwp_<var>` values, and optional `recent_actuals` {GHI,DNI,DHI} for the lag features. Reuses the exact
    same `_assemble` as the live path, so /predict and /forecast produce identical features."""
    df = pd.DataFrame(rows)
    if "time" not in df:
        raise HTTPException(422, {"code": "missing_time", "message": "each row needs a 'time'"})
    times = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    lead = lead or 0
    offset = 24 * lead if lead else 24
    lag_names = F.lag_columns_weekly(lead) if lead else F.lag_columns_dayahead()
    nwp_cols = ([c for c in I.load_weekly(lead)["features"] if c.startswith("nwp_")] if lead
                else [c for c in I.load_dayahead()["features"] if c.startswith("nwp_")])

    # nwp_df keyed by time, columns = bare var names (strip 'nwp_' and any '_day{n}')
    nwp_df = pd.DataFrame({"time": times})
    for col in [c for c in df.columns if c.startswith("nwp_")]:
        var = col[len("nwp_"):].rsplit("_day", 1)[0]
        nwp_df[var] = df[col].values

    # recent actuals placed at (time - offset); compute their k via geometry
    recent = None
    if "recent_actuals" in df and df["recent_actuals"].notna().any():
        ra = pd.json_normalize(df["recent_actuals"])
        lag_times = times - pd.Timedelta(hours=offset)
        g = F.geometry(lag_times, city_meta["lat"], city_meta["lon"], city_meta["alt"])
        recent = pd.DataFrame({"time": lag_times})
        for t in F.TARGETS:
            recent[t + "_act"] = pd.to_numeric(ra.get(t), errors="coerce").values
            recent["k" + t] = F.kindex(recent[t + "_act"].values, g[F.CSCOL[t]].values)

    feat, prov = _assemble(times, city_meta, int(times[0].month), nwp_df, nwp_cols, offset, lag_names, recent)
    feat["time"] = times
    return feat, prov

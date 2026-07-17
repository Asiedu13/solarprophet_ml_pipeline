"""
FastAPI inference service for the Ghana horizon models. See docs/2026-07-16-inference-api-design.md.

Run:  uvicorn serving.app:app --host 0.0.0.0 --port 8000
Artifacts (models/horizon/) are produced by notebooks/export_inference_artifacts.py.
"""
from __future__ import annotations
import datetime as dt
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from . import registry, inference as I, openmeteo as OM, energy as E, features as F
from .systems import resolve_system
from .schemas import (EnergyDayAheadRequest, EnergyWeeklyRequest, EnergyMonthlyRequest, PredictRequest)

TARGETS = F.TARGETS


@asynccontextmanager
async def lifespan(app: FastAPI):
    # warm the cheap caches so the first request isn't slow; model artifacts load lazily on first use
    try:
        registry.cities(); registry.module_names(); registry.inverter_names(); registry.systems()
    except Exception:
        pass
    yield


app = FastAPI(title="Ghana Solar Forecast Inference API", version="1.0", lifespan=lifespan)


@app.exception_handler(HTTPException)
async def _http_exc(request, exc: HTTPException):
    detail = exc.detail
    body = detail if isinstance(detail, dict) else {"code": "error", "message": str(detail)}
    return JSONResponse(status_code=exc.status_code, content={"error": body})


# --------------------------------------------------------------------- helpers
def get_city(city: str) -> dict:
    c = registry.cities().get(city)
    if not c:
        raise HTTPException(404, {"code": "unknown_city", "message": f"'{city}' not in the 16 Ghana cities",
                                  "valid_cities_endpoint": "/v1/cities"})
    return c


def _daytime_hourly(times, preds) -> list[dict]:
    rows = []
    for i, t in enumerate(times):
        if preds["GHI"][i] > 0 or preds["DNI"][i] > 0:
            rows.append({"time": pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ"),
                         **{k: round(float(preds[k][i]), 1) for k in TARGETS}})
    return rows


def _daytime_mean(preds, feat) -> dict:
    day = feat["cs_ghi"].values > 1.0
    return {k: round(float(np.nanmean(preds[k][day])), 1) if day.any() else 0.0 for k in TARGETS}


def _weather_from_feat(feat: pd.DataFrame, lead: int | None):
    suf = f"_day{lead}" if lead else ""
    temp = feat.get(f"nwp_temperature_2m{suf}")
    wind = feat.get(f"nwp_wind_speed_10m{suf}")
    return (temp.values if temp is not None else None), (wind.values if wind is not None else None)


def _predict_dayahead(city_meta, target_date, nwp_df, recent):
    feat, prov = OM.assemble_dayahead(city_meta, target_date, nwp_df, recent)
    return feat, I.predict(feat, I.load_dayahead()), prov


def _predict_weekly(city_meta, lead, target_date, nwp_df, recent):
    feat, prov = OM.assemble_weekly_lead(city_meta, lead, target_date, nwp_df, recent)
    return feat, I.predict(feat, I.load_weekly(lead)), prov


# --------------------------------------------------------------------- discovery / pure
@app.get("/v1/health")
def health():
    m = registry.manifest()
    return {"status": "ok", "artifacts": m.get("exported"), "versions": m.get("versions", {}),
            "cities": len(registry.cities())}


@app.get("/v1/cities")
def cities():
    return {"cities": list(registry.cities().values())}


@app.get("/v1/modules")
def modules(q: str | None = Query(None), limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    page, total = registry.search(registry.module_names(), q, limit, offset)
    return {"modules": page, "count": len(page), "total": total}


@app.get("/v1/inverters")
def inverters(q: str | None = Query(None), limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    page, total = registry.search(registry.inverter_names(), q, limit, offset)
    return {"inverters": page, "count": len(page), "total": total}


@app.get("/v1/systems")
def systems():
    return {"systems": list(registry.systems().values())}


# --------------------------------------------------------------------- forecasts (irradiance)
@app.get("/v1/forecast/day-ahead")
def forecast_dayahead(city: str, date: str | None = None):
    cm = get_city(city)
    target = dt.date.fromisoformat(date) if date else dt.date.today() + dt.timedelta(days=1)
    nwp = OM.fetch_forecast(cm["lat"], cm["lon"])
    recent = OM.fetch_recent_actuals(cm["lat"], cm["lon"], cm["alt"])
    feat, preds, prov = _predict_dayahead(cm, target, nwp, recent)
    return {"city": city, "lat": cm["lat"], "horizon": "day-ahead",
            "issued_at": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target_date": target.isoformat(), "units": "W/m2",
            "hourly": _daytime_hourly(feat["time"], preds), "daily_mean_daytime": _daytime_mean(preds, feat),
            "provenance": {"model": "lag_nwp RF", **prov}}


@app.get("/v1/forecast/weekly")
def forecast_weekly(city: str):
    cm = get_city(city)
    nwp = OM.fetch_forecast(cm["lat"], cm["lon"])
    recent = OM.fetch_recent_actuals(cm["lat"], cm["lon"], cm["alt"])
    today = dt.date.today()
    days = []
    for lead in F.LEADS:
        target = today + dt.timedelta(days=lead)
        feat, preds, prov = _predict_weekly(cm, lead, target, nwp, recent)
        days.append({"lead_days": lead, "date": target.isoformat(),
                     "daily_mean_daytime": _daytime_mean(preds, feat),
                     "hourly": _daytime_hourly(feat["time"], preds)})
    return {"city": city, "lat": cm["lat"], "horizon": "weekly",
            "issued_at": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "units": "W/m2", "days": days,
            "provenance": {"models": "7 per-lead lag_nwp RFs",
                           "skill_note": "forecast anomaly skill decays with lead; day 7 ≈ climatology"}}


@app.get("/v1/forecast/monthly")
def forecast_monthly(city: str, month: int = Query(ge=1, le=12)):
    cm = get_city(city)
    vals = I.monthly_lookup(city, month)
    return {"city": city, "horizon": "monthly", "month": month, "units": "W/m2",
            "method": "climatology (per-city, per-month normal, NSRDB 2017-2019)",
            "monthly_mean_daytime": {k: vals[k]["mean"] for k in TARGETS},
            "uncertainty": {k: {"p10": vals[k]["p10"], "p90": vals[k]["p90"]} for k in TARGETS}}


# --------------------------------------------------------------------- energy (kWh)
def _energy_day(cm, target_date, nwp, recent, spec, lead=None):
    if lead:
        feat, preds, prov = _predict_weekly(cm, lead, target_date, nwp, recent)
    else:
        feat, preds, prov = _predict_dayahead(cm, target_date, nwp, recent)
    temp, wind = _weather_from_feat(feat, lead)
    ac = E.ac_power(feat["time"], preds["GHI"], preds["DNI"], preds["DHI"], temp, wind,
                    cm["lat"], cm["lon"], cm["alt"], spec)
    hourly = [{"time": pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ"),
               **{k: round(float(preds[k][i]), 1) for k in TARGETS}, "ac_power_w": round(float(ac[i]), 1)}
              for i, t in enumerate(feat["time"]) if ac[i] > 0]
    return hourly, E.daily_kwh(ac), prov


@app.post("/v1/energy/day-ahead")
def energy_dayahead(req: EnergyDayAheadRequest):
    cm = get_city(req.city)
    spec = resolve_system(req.system)
    target = dt.date.fromisoformat(req.date) if req.date else dt.date.today() + dt.timedelta(days=1)
    nwp = OM.fetch_forecast(cm["lat"], cm["lon"])
    recent = OM.fetch_recent_actuals(cm["lat"], cm["lon"], cm["alt"])
    hourly, kwh, prov = _energy_day(cm, target, nwp, recent, spec)
    return {"city": req.city, "date": target.isoformat(), "system": spec.get("name", "inline"),
            "units": {"irradiance": "W/m2", "power": "W", "energy": "kWh"},
            "hourly": hourly, "daily_energy_kwh": kwh,
            "provenance": {"irradiance_model": "lag_nwp RF", "energy_model": "pvlib PVWatts chain", **prov}}


@app.post("/v1/energy/weekly")
def energy_weekly(req: EnergyWeeklyRequest):
    cm = get_city(req.city)
    spec = resolve_system(req.system)
    nwp = OM.fetch_forecast(cm["lat"], cm["lon"])
    recent = OM.fetch_recent_actuals(cm["lat"], cm["lon"], cm["alt"])
    today = dt.date.today()
    days, total = [], 0.0
    for lead in F.LEADS:
        target = today + dt.timedelta(days=lead)
        _, kwh, _ = _energy_day(cm, target, nwp, recent, spec, lead=lead)
        days.append({"lead_days": lead, "date": target.isoformat(), "energy_kwh": kwh})
        total += kwh
    return {"city": req.city, "system": spec.get("name", "inline"),
            "days": days, "week_total_kwh": round(total, 2)}


@app.post("/v1/energy/monthly")
def energy_monthly(req: EnergyMonthlyRequest):
    cm = get_city(req.city)
    spec = resolve_system(req.system)
    # representative average day for the month from the (city, month, hour) climatological k-shape
    kc = I.kclim_frame(req.city, req.month)
    rep = dt.date(2025, req.month, 15)
    times = pd.date_range(f"{rep}T00:00", f"{rep}T23:00", freq="1h")
    g = F.geometry(times, cm["lat"], cm["lon"], cm["alt"])
    k = kc.reindex(times.hour).fillna(0.0)
    ghi = k["kGHI"].values * g["cs_ghi"].values
    dni = k["kDNI"].values * g["cs_dni"].values
    dhi = k["kDHI"].values * g["cs_dhi"].values
    ac = E.ac_power(times, ghi, dni, dhi, np.full(len(times), 28.0), None,
                    cm["lat"], cm["lon"], cm["alt"], spec)
    kwh = E.daily_kwh(ac)
    vals = I.monthly_lookup(req.city, req.month)
    scale = kwh / (vals["GHI"]["mean"] or 1)
    return {"city": req.city, "month": req.month, "system": spec.get("name", "inline"),
            "expected_energy_kwh_per_day": kwh,
            "expected_energy_kwh_month": round(kwh * 30, 1),
            "range_kwh_per_day": {"p10": round(vals["GHI"]["p10"] * scale, 2),
                                  "p90": round(vals["GHI"]["p90"] * scale, 2)},
            "method": "climatology irradiance -> pvlib (representative average day, nominal 28C)"}


# --------------------------------------------------------------------- low-level predict (offline)
@app.post("/v1/predict/{horizon}")
def predict(horizon: str, req: PredictRequest):
    cm = get_city(req.city)
    if horizon == "day-ahead":
        feat, _ = OM.assemble_supplied(cm, req.rows, lead=None)
        preds = I.predict(feat, I.load_dayahead())
    elif horizon == "weekly":
        if not req.lead:
            raise HTTPException(422, {"code": "missing_lead", "message": "weekly predict needs 'lead' 1..7"})
        feat, _ = OM.assemble_supplied(cm, req.rows, lead=req.lead)
        preds = I.predict(feat, I.load_weekly(req.lead))
    else:
        raise HTTPException(422, {"code": "bad_horizon", "message": "horizon must be day-ahead or weekly"})
    out = [{"time": pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **{k: round(float(preds[k][i]), 1) for k in TARGETS}} for i, t in enumerate(feat["time"])]
    return {"city": req.city, "predictions": out}

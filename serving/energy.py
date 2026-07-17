"""
Irradiance -> AC power (kWh) via pvlib. The physics step, kept inside the service (not the backend).

Uses a PVWatts-style chain (transposition -> cell temperature -> PVWatts DC -> inverter clipping) that is
robust and industry-standard, parameterised from the REAL named hardware: for a CEC system the module's
nameplate `STC` and temperature coefficient `gamma_r` and the inverter's AC rating `Paco` are read from the
repo CSVs (the same names /v1/modules and /v1/inverters serve); for a PVWatts system the caller's
`dc_capacity_kw` drives it directly.

Air temperature and wind speed come from the NWP forecast (passed in), never from the system spec.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import pvlib

DATA = Path(__file__).resolve().parents[1] / "datasets"
DEFAULT_WIND = 1.0          # m/s, used when a horizon has no wind forecast (weekly block lacks wind)


@lru_cache(maxsize=1)
def _cec_modules() -> pd.DataFrame:
    df = pd.read_csv(DATA / "CEC_Modules.csv")
    return df[~df["Name"].isin(["Units", "[0]"])].set_index("Name")


@lru_cache(maxsize=1)
def _cec_inverters() -> pd.DataFrame:
    df = pd.read_csv(DATA / "CEC_Inverters.csv")
    return df[~df["Name"].isin(["Units", "[0]"])].set_index("Name")


def _plant_params(spec: dict) -> dict:
    """Resolve a validated system spec to {pdc0 (W), gamma_pdc (1/C), ac_rating (W), eta}."""
    eta = float(spec.get("inverter_efficiency", 0.96))
    if spec.get("model", "cec") == "cec":
        mod = _cec_modules().loc[spec["module"]]
        inv = _cec_inverters().loc[spec["inverter"]]
        n = int(spec.get("modules_per_string", 1)) * int(spec.get("strings_per_inverter", 1))
        pdc0 = float(mod["STC"]) * n
        gamma_pdc = float(mod["gamma_r"]) / 100.0                 # %/C -> 1/C
        ac_rating = float(inv["Paco"])
    else:
        pdc0 = float(spec["dc_capacity_kw"]) * 1000.0
        gamma_pdc = float(spec.get("gamma_pdc", -0.004))
        ac_rating = pdc0 * eta
    return dict(pdc0=pdc0, gamma_pdc=gamma_pdc, ac_rating=ac_rating, eta=eta)


def ac_power(times, ghi, dni, dhi, temp_air, wind, lat, lon, alt, spec: dict) -> np.ndarray:
    """Hourly AC power (W) for the given irradiance + weather at one site under one system spec."""
    idx = pd.DatetimeIndex(pd.to_datetime(times))
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    ghi, dni, dhi = np.asarray(ghi, float), np.asarray(dni, float), np.asarray(dhi, float)
    temp_air = np.asarray(temp_air, float)
    wind = np.full(len(idx), DEFAULT_WIND) if wind is None else np.nan_to_num(np.asarray(wind, float), nan=DEFAULT_WIND)
    temp_air = np.nan_to_num(temp_air, nan=25.0)

    sp = pvlib.solarposition.get_solarposition(idx, lat, lon, altitude=alt)
    total = pvlib.irradiance.get_total_irradiance(
        surface_tilt=spec.get("surface_tilt", 6), surface_azimuth=spec.get("surface_azimuth", 180),
        solar_zenith=sp["apparent_zenith"].values, solar_azimuth=sp["azimuth"].values,
        dni=dni, ghi=ghi, dhi=dhi, albedo=spec.get("albedo", 0.25))
    poa = np.nan_to_num(np.asarray(total["poa_global"], float), nan=0.0)

    p = _plant_params(spec)
    temp_cell = pvlib.temperature.faiman(poa, temp_air, wind)
    dc = pvlib.pvsystem.pvwatts_dc(poa, temp_cell, p["pdc0"], p["gamma_pdc"])
    dc = np.clip(dc, 0, None) * (1 - float(spec.get("losses_pct", 14.0)) / 100.0)
    ac = pvlib.inverter.pvwatts(dc, pdc0=p["ac_rating"] / p["eta"], eta_inv_nom=p["eta"])
    return np.clip(np.nan_to_num(ac, nan=0.0), 0, p["ac_rating"])


def daily_kwh(ac_w: np.ndarray) -> float:
    """Hourly AC power (W) -> energy for the day (kWh). Hourly steps => Wh == W per step."""
    return round(float(np.nansum(ac_w)) / 1000.0, 2)

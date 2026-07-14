"""
NWP proof-of-concept: fetch data (Open-Meteo, free / no key).

For 3 Ghana cities (south / mid / far-north) over calendar 2025 pull:
  * ground-truth actual irradiance  -> Open-Meteo Satellite Radiation API (EUMETSAT-derived)
  * +24h day-ahead NWP forecast     -> Open-Meteo Previous Runs API (`*_previous_day1` variables:
                                       the value forecast ~1 day earlier for the same timestamp)

Why 2025 (not 2023): the fixed-lead forecast archive (`_previous_day1`) only reaches back to ~mid-2024,
so 2023 returns nulls. 2025 is fully covered by BOTH the forecast and satellite endpoints (verified).

Writes datasets/nwp_poc/<city>.csv with actual + forecast columns aligned on UTC hour.

Run:  python notebooks/nwp_poc_fetch.py
"""
import os, time
import requests
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "datasets", "nwp_poc")
os.makedirs(OUT_DIR, exist_ok=True)

START, END = "2025-01-01", "2025-12-31"

CITIES = {                       # name : (lat, lon)
    "accra":       (5.61, -0.18),
    "tamale":      (9.41, -0.85),
    "bolgatanga":  (10.79, -0.72),
}

# actual irradiance (targets)
SAT_URL = "https://satellite-api.open-meteo.com/v1/archive"
SAT_VARS = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation"]

# +24h forecast (features). `_previous_day1` = forecast issued ~1 day before the valid time.
PR_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
PR_BASE = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation",
           "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
           "temperature_2m", "relative_humidity_2m", "dew_point_2m",
           "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
PR_VARS = [v + "_previous_day1" for v in PR_BASE]


CHUNKS = [("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30"),
          ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31")]


def _get_chunk(url, lat, lon, hourly, d1, d2):
    params = dict(latitude=lat, longitude=lon, hourly=",".join(hourly),
                  start_date=d1, end_date=d2, timezone="UTC")
    last = None
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return pd.DataFrame(r.json()["hourly"])
            last = f"HTTP {r.status_code}"
        except requests.exceptions.RequestException as e:      # incl. ConnectionReset
            last = str(e)
        time.sleep(3 * (attempt + 1))                           # back off on reset / rate limit
    raise RuntimeError(f"failed {url} {d1}..{d2}: {last}")


def get_hourly(url, lat, lon, hourly):
    """Fetch the year in quarterly chunks (smaller payloads survive better) and stitch."""
    parts = [_get_chunk(url, lat, lon, hourly, d1, d2) for d1, d2 in CHUNKS]
    return pd.concat(parts, ignore_index=True).drop_duplicates("time")


def main():
    for city, (lat, lon) in CITIES.items():
        t0 = time.time()
        act = get_hourly(SAT_URL, lat, lon, SAT_VARS).rename(columns={
            "shortwave_radiation": "GHI_act",
            "direct_normal_irradiance": "DNI_act",
            "diffuse_radiation": "DHI_act"})
        fc = get_hourly(PR_URL, lat, lon, PR_VARS)
        fc = fc.rename(columns={v: "nwp_" + v.replace("_previous_day1", "") for v in PR_VARS})

        df = act.merge(fc, on="time", how="inner")
        df.insert(1, "city", city)
        df.insert(2, "lat", lat)
        df.insert(3, "lon", lon)
        df["time"] = pd.to_datetime(df["time"])

        # quick integrity read-out
        day = df[(df["time"].dt.hour >= 7) & (df["time"].dt.hour <= 18)]
        both = day.dropna(subset=["DNI_act", "nwp_direct_normal_irradiance"])
        corr = both["DNI_act"].corr(both["nwp_direct_normal_irradiance"]) if len(both) else float("nan")
        out = os.path.join(OUT_DIR, f"{city}.csv")
        df.to_csv(out, index=False)
        print(f"{city:11s} rows={len(df):5d}  daytime={len(day):5d}  "
              f"DNI act-vs-forecast corr={corr:.3f}  -> {os.path.relpath(out, ROOT)}  "
              f"[{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()

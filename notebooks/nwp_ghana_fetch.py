"""
Full 16-city NWP day-ahead fetch (Open-Meteo, free / no key).

Graduates nwp_poc_fetch.py (3 cities) to ALL 16 Ghana cities. City coordinates + elevation are read
straight from the pooled dataset (datasets/ghana_pooled/merged_data.csv) so they stay consistent with
the rest of the project -- no hardcoded dict.

For each city over calendar 2025 pull:
  * ground-truth actual irradiance  -> Satellite Radiation API (EUMETSAT-derived)
  * +24h day-ahead NWP forecast     -> Previous Runs API (`*_previous_day1`: the value forecast ~1 day
                                       earlier for the same timestamp -> honest day-ahead, no leakage)

Why 2025 (not 2017-2019): the fixed-lead forecast archive (`_previous_day1`) only reaches ~mid-2024,
so the NSRDB window returns nulls. 2025 is fully covered by BOTH endpoints (verified in the POC).

Writes datasets/nwp_dayahead/<city>.csv with actual + forecast columns aligned on UTC hour, plus
city/lat/lon/alt so the experiment reads geometry inputs straight from the file.

Run:  python notebooks/nwp_ghana_fetch.py
"""
import os, time
import requests
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
POOL = os.path.join(ROOT, "datasets", "ghana_pooled", "merged_data.csv")
OUT_DIR = os.path.join(ROOT, "datasets", "nwp_dayahead")
os.makedirs(OUT_DIR, exist_ok=True)

START, END = "2025-01-01", "2025-12-31"
SLEEP_BETWEEN_CITIES = 2.0        # polite pause between cities (~128 requests total)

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


def load_cities():
    """One row per city (name, lat, lon, elevation) from the pooled dataset, sorted south->north."""
    d = pd.read_csv(POOL, usecols=["City", "Latitude", "Longitude", "Elevation"])
    g = (d.groupby("City")
           .agg(lat=("Latitude", "first"), lon=("Longitude", "first"), alt=("Elevation", "first"))
           .sort_values("lat").reset_index())
    return list(g.itertuples(index=False, name=None))   # (city, lat, lon, alt)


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
    cities = load_cities()
    print(f"fetching {len(cities)} cities  {START}..{END}", flush=True)
    for city, lat, lon, alt in cities:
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
        df.insert(4, "alt", alt)
        df["time"] = pd.to_datetime(df["time"])

        # quick integrity read-out: forecast should track actuals but not be a copy
        day = df[(df["time"].dt.hour >= 7) & (df["time"].dt.hour <= 18)]
        both = day.dropna(subset=["DNI_act", "nwp_direct_normal_irradiance"])
        corr = both["DNI_act"].corr(both["nwp_direct_normal_irradiance"]) if len(both) else float("nan")
        out = os.path.join(OUT_DIR, f"{city}.csv")
        df.to_csv(out, index=False)
        print(f"{city:13s} lat={lat:5.2f} rows={len(df):5d}  daytime={len(day):5d}  "
              f"DNI act-vs-forecast corr={corr:.3f}  -> {os.path.relpath(out, ROOT)}  "
              f"[{time.time()-t0:.0f}s]", flush=True)
        time.sleep(SLEEP_BETWEEN_CITIES)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

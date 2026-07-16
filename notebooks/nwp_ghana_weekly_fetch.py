"""
Weekly (168h) forecast fetch: multi-lead NWP for all 16 Ghana cities (Open-Meteo, free / no key).

Extends nwp_ghana_fetch.py from a single +24h forecast to the full 1..7 day lead ladder. For each city
over calendar 2025 pull:
  * ground-truth actual irradiance -> Satellite Radiation API (GHI/DNI/DHI)
  * NWP forecast at leads 1..7 days -> Previous Runs API (`*_previous_dayN`: the value forecast ~N days
                                      before the valid hour -> honest N-day-ahead lead, no leakage)

Per-lead forecast block: shortwave/DNI/diffuse radiation, cloud_cover, temperature_2m,
relative_humidity_2m (6 base x 7 leads). Columns are renamed nwp_<var>_day<N>.

The integrity read-out prints, per lead, the non-null fraction and the DNI forecast-vs-actual correlation
so we can confirm all 7 leads are populated and that the forecast weakens with lead (a real forecast, not
a copy). If the default best-match blend leaves far leads empty, set PR_MODEL (e.g. "gfs_seamless").

Writes datasets/nwp_weekly/<city>.csv. Run:  python notebooks/nwp_ghana_weekly_fetch.py
"""
import os, time
import requests
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
POOL = os.path.join(ROOT, "datasets", "ghana_pooled", "merged_data.csv")
OUT_DIR = os.path.join(ROOT, "datasets", "nwp_weekly")
os.makedirs(OUT_DIR, exist_ok=True)

START, END = "2025-01-01", "2025-12-31"
SLEEP_BETWEEN_CITIES = 2.0
LEADS = list(range(1, 8))                      # 1..7 day leads
PR_MODEL = ""                                  # "" = best-match blend; else e.g. "gfs_seamless"

SAT_URL = "https://satellite-api.open-meteo.com/v1/archive"
SAT_VARS = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation"]

PR_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
PR_BASE = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation",
           "cloud_cover", "temperature_2m", "relative_humidity_2m"]
PR_VARS = [f"{v}_previous_day{n}" for n in LEADS for v in PR_BASE]

CHUNKS = [("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30"),
          ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31")]


def load_cities():
    """One row per city (name, lat, lon, elevation) from the pooled dataset, sorted south->north."""
    d = pd.read_csv(POOL, usecols=["City", "Latitude", "Longitude", "Elevation"])
    g = (d.groupby("City")
           .agg(lat=("Latitude", "first"), lon=("Longitude", "first"), alt=("Elevation", "first"))
           .sort_values("lat").reset_index())
    return list(g.itertuples(index=False, name=None))


def _get_chunk(url, lat, lon, hourly, d1, d2, model=""):
    params = dict(latitude=lat, longitude=lon, hourly=",".join(hourly),
                  start_date=d1, end_date=d2, timezone="UTC")
    if model:
        params["models"] = model
    last = None
    for attempt in range(8):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 200:
                return pd.DataFrame(r.json()["hourly"])
            last = f"HTTP {r.status_code}"
        except requests.exceptions.RequestException as e:      # incl. ConnectionReset, DNS failure
            last = str(e)
        time.sleep(min(60, 5 * 2 ** attempt))                  # ~10 min total: rides out a network drop
    raise RuntimeError(f"failed {url} {d1}..{d2}: {last}")


def get_hourly(url, lat, lon, hourly, model=""):
    """Fetch the year in quarterly chunks (smaller payloads survive better) and stitch."""
    parts = [_get_chunk(url, lat, lon, hourly, d1, d2, model) for d1, d2 in CHUNKS]
    return pd.concat(parts, ignore_index=True).drop_duplicates("time")


def integrity(df):
    """Per-lead: non-null fraction of forecast DNI + its correlation with actual DNI (daytime)."""
    day = df[(df["time"].dt.hour >= 7) & (df["time"].dt.hour <= 18)]
    out = []
    for n in LEADS:
        col = f"nwp_direct_normal_irradiance_day{n}"
        if col not in day:
            out.append(f"d{n}:absent"); continue
        frac = day[col].notna().mean()
        both = day.dropna(subset=["DNI_act", col])
        corr = both["DNI_act"].corr(both[col]) if len(both) else float("nan")
        out.append(f"d{n}:{frac:.0%}/r{corr:.2f}")
    return "  ".join(out)


def main():
    cities = load_cities()
    print(f"fetching {len(cities)} cities  {START}..{END}  leads={LEADS}  "
          f"model={PR_MODEL or 'best_match'}", flush=True)
    for city, lat, lon, alt in cities:
        t0 = time.time()
        out = os.path.join(OUT_DIR, f"{city}.csv")
        if os.path.exists(out):                                # resume: a run costs ~7 min/city
            print(f"{city:13s} already fetched -- skip", flush=True)
            continue
        act = get_hourly(SAT_URL, lat, lon, SAT_VARS).rename(columns={
            "shortwave_radiation": "GHI_act",
            "direct_normal_irradiance": "DNI_act",
            "diffuse_radiation": "DHI_act"})
        fc = get_hourly(PR_URL, lat, lon, PR_VARS, PR_MODEL)
        fc = fc.rename(columns={v: "nwp_" + v.replace("_previous_day", "_day") for v in PR_VARS})

        df = act.merge(fc, on="time", how="inner")
        df.insert(1, "city", city)
        df.insert(2, "lat", lat)
        df.insert(3, "lon", lon)
        df.insert(4, "alt", alt)
        df["time"] = pd.to_datetime(df["time"])

        df.to_csv(out, index=False)
        print(f"{city:13s} lat={lat:5.2f} rows={len(df):5d}  {integrity(df)}  "
              f"[{time.time()-t0:.0f}s]", flush=True)
        time.sleep(SLEEP_BETWEEN_CITIES)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

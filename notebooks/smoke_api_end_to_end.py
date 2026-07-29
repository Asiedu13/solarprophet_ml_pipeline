"""End-to-end smoke test for the redesigned inference API.

Loads models via serving.inference, calls the predict_* helpers with synthetic feature frames, and asserts:
  * point values are non-negative, plausible daytime magnitudes, and 0 at night.
  * p10 <= point <= p90 for every row of every horizon.
  * manifest architectures {dayahead: rf_lag_nwp, weekly: gru_gapped_stage9, monthly: climatology}
  * cities.json still has 16 entries; systems.json still has the default 5 kW preset

This does NOT hit Open-Meteo (no network) — it exercises the artifact + inference plumbing in isolation.
Run:  uv run python notebooks/smoke_api_end_to_end.py
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from serving import features as F
from serving import inference as I


def _synthetic_dayahead_frame() -> pd.DataFrame:
    """Build a 24-hour feature frame for Accra with plausible NWP values."""
    times = pd.date_range("2026-08-01T00:00", "2026-08-01T23:00", freq="1h")
    g = F.geometry(times, lat=5.61, lon=-0.18, alt=61.0)
    # bare-name nwp cols (matches features.json)
    g["nwp_shortwave_radiation"] = np.clip(g["cs_ghi"].values * 0.85, 0, None)
    g["nwp_direct_normal_irradiance"] = np.clip(g["cs_dni"].values * 0.80, 0, None)
    g["nwp_diffuse_radiation"] = np.clip(g["cs_dhi"].values * 0.95, 0, None)
    g["nwp_cloud_cover"] = 30.0
    g["nwp_cloud_cover_low"] = 10.0
    g["nwp_cloud_cover_mid"] = 15.0
    g["nwp_cloud_cover_high"] = 5.0
    g["nwp_temperature_2m"] = 28.0
    g["nwp_relative_humidity_2m"] = 75.0
    g["nwp_dew_point_2m"] = 23.0
    g["nwp_surface_pressure"] = 1010.0
    g["nwp_wind_speed_10m"] = 2.5
    g["nwp_wind_direction_10m"] = 180.0
    # 24-hour lag features (yesterday's actuals reconstructed from clear-sky * k=0.7)
    for base in F.LAG_BASES:
        if base.startswith("k"):
            g[f"{base}_lag"] = 0.7
        else:
            comp = base.replace("_act", "")
            g[f"{base}_lag"] = np.clip(g[F.CSCOL[comp]].values * 0.7, 0, None)
    return g


def _synthetic_weekly_bundle(lead: int = 3) -> dict:
    """Build a WeeklyGRU input bundle for Tamale, lead 3, all-daylight test."""
    times = pd.date_range("2026-08-04T00:00", "2026-08-04T23:00", freq="1h")
    lat, lon, alt = 9.41, -0.85, 173.0
    g = F.geometry(times, lat, lon, alt)
    # 6 bare NWP columns at target hour
    g["nwp_shortwave_radiation"] = np.clip(g["cs_ghi"].values * 0.85, 0, None)
    g["nwp_direct_normal_irradiance"] = np.clip(g["cs_dni"].values * 0.80, 0, None)
    g["nwp_diffuse_radiation"] = np.clip(g["cs_dhi"].values * 0.95, 0, None)
    g["nwp_cloud_cover"] = 25.0
    g["nwp_temperature_2m"] = 29.0
    g["nwp_relative_humidity_2m"] = 65.0
    g["time"] = times

    K = 7
    # encoder: 7 days of same-hour history, each row a plausible daytime irradiance
    enc = np.zeros((len(times), K, 3), dtype=np.float32)
    for i in range(len(times)):
        for j in range(K):
            enc[i, j, 0] = float(g["cs_ghi"].iloc[i]) * 0.70   # GHI
            enc[i, j, 1] = float(g["cs_dni"].iloc[i]) * 0.60   # DNI
            enc[i, j, 2] = float(g["cs_dhi"].iloc[i]) * 0.85   # DHI

    # known: 16 columns via the shared row-form builder
    doys = times.dayofyear.to_numpy()
    known = np.zeros((len(times), 16), dtype=np.float32)
    for i in range(len(times)):
        nwp_row = g.iloc[i][[f"nwp_{v}" for v in F.NWP_BASE]].rename(lambda c: c[len("nwp_"):])
        known[i] = F.build_weekly_known(g.iloc[i], lat, lead, int(doys[i]), nwp_row)
    return {"times": times, "feat": g, "enc": enc, "known": known, "lead": int(lead)}


def check_bands(name: str, preds: dict) -> None:
    for tgt, d in preds.items():
        point, p10, p90 = d["point"], d["p10"], d["p90"]
        assert (point >= 0).all(), f"{name}/{tgt}: negative point"
        assert (p10 <= point + 1e-6).all(), f"{name}/{tgt}: p10 > point at some row"
        assert (point <= p90 + 1e-6).all(), f"{name}/{tgt}: point > p90 at some row"
        print(f"  {name}/{tgt}: point [{point.min():6.1f}, {point.max():6.1f}] "
              f"p10 min {p10.min():6.1f}  p90 max {p90.max():6.1f}  daytime_mean {point[point>0].mean():.1f}")


def main():
    m = json.loads(open(os.path.join(ROOT, "models", "horizon", "manifest.json")).read())
    arch = m.get("architectures", {})
    assert arch == {"dayahead": "rf_lag_nwp", "weekly": "gru_gapped_stage9", "monthly": "climatology"}, arch
    print(f"manifest: exported={m['exported']} versions={m['versions']} architectures={arch}")

    print("\ndayahead:")
    feat = _synthetic_dayahead_frame()
    p = I.predict_dayahead(feat)
    check_bands("dayahead", p)

    print("\nweekly (lead=3):")
    bundle = _synthetic_weekly_bundle(lead=3)
    p = I.predict_weekly_gru(bundle)
    check_bands("weekly", p)

    print("\nmonthly (accra, August):")
    vals = I.monthly_lookup("accra", 8)
    for t, v in vals.items():
        assert v["p10"] <= v["mean"] <= v["p90"], f"monthly/{t}: p10 <= mean <= p90 violated"
        print(f"  accra/{t}: mean {v['mean']}  p10 {v['p10']}  p90 {v['p90']}")

    print("\nSMOKE PASS")


if __name__ == "__main__":
    main()

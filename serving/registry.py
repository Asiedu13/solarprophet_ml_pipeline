"""
Reference-data registry: the cheap, pure lookups behind /cities, /modules, /inverters, /systems.

Just reads static files (the two CEC CSVs and the exported cities/systems JSON) once and caches them.
No models, no network, no pvlib. These back the discovery endpoints and the /energy validation.
"""
import json
from functools import lru_cache
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
ARTIFACTS = ROOT / "models" / "horizon"

_SKIP = {"Units", "[0]"}          # the two metadata rows under the CEC CSV header


def _sam_names(csv_path: Path) -> list[str]:
    df = pd.read_csv(csv_path, usecols=["Name"])
    names = df.loc[~df["Name"].isin(_SKIP), "Name"].dropna().astype(str)
    return sorted(names.tolist())


@lru_cache(maxsize=1)
def module_names() -> list[str]:
    return _sam_names(DATA / "CEC_Modules.csv")       # canonical = spaced Name, e.g. "Trina Solar TSM-165DA01"


@lru_cache(maxsize=1)
def inverter_names() -> list[str]:
    return _sam_names(DATA / "CEC_Inverters.csv")


@lru_cache(maxsize=1)
def cities() -> dict[str, dict]:
    data = json.loads((ARTIFACTS / "cities.json").read_text())
    return {c["city"]: c for c in data["cities"]}


@lru_cache(maxsize=1)
def systems() -> dict[str, dict]:
    return json.loads((ARTIFACTS / "systems.json").read_text())["systems"]


@lru_cache(maxsize=1)
def manifest() -> dict:
    fp = ARTIFACTS / "manifest.json"
    return json.loads(fp.read_text()) if fp.exists() else {}


def search(names: list[str], q: str | None, limit: int, offset: int):
    if q:
        ql = q.lower()
        names = [n for n in names if ql in n.lower()]
    return names[offset: offset + limit], len(names)

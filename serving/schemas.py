"""Pydantic request/response models. Mirrors the `system` schema in docs/2026-07-16-inference-api-design.md."""
from __future__ import annotations
from typing import Any, Optional, Union
from pydantic import BaseModel, Field


class System(BaseModel):
    """Inline PV-system spec (the alternative to a preset name). Only the API-facing keys."""
    model: str = "cec"                                  # "cec" | "pvwatts"
    # orientation
    surface_tilt: float = 6.0
    surface_azimuth: float = 180.0
    tracking: bool = False
    # CEC path
    module: Optional[str] = None
    inverter: Optional[str] = None
    modules_per_string: int = 1
    strings_per_inverter: int = 1
    # PVWatts path
    dc_capacity_kw: Optional[float] = None
    gamma_pdc: float = -0.004
    inverter_efficiency: float = 0.96
    # environment (optional, defaulted)
    albedo: float = 0.25
    racking_model: str = "open_rack"
    module_type: str = "glass_polymer"
    losses_pct: float = 14.0


SystemRef = Union[str, System]                          # preset name OR inline spec


class EnergyDayAheadRequest(BaseModel):
    city: str
    date: Optional[str] = None                          # ISO date; defaults to tomorrow
    system: SystemRef = "default_5kw"


class EnergyWeeklyRequest(BaseModel):
    city: str
    system: SystemRef = "default_5kw"


class EnergyMonthlyRequest(BaseModel):
    city: str
    month: int = Field(ge=1, le=12)
    system: SystemRef = "default_5kw"


class PredictRequest(BaseModel):
    """Low-level: supply feature rows, skip the live fetch. Payload varies by horizon:

    day-ahead — each row: {time, nwp_<var>..., recent_actuals: {GHI, DNI, DHI}}. `lead` unused.
    weekly    — each row: {time, nwp_<var>..., encoder: [[GHI, DNI, DHI], ... (K=7 rows)]}. `lead` required
                (1..7); `encoder[j]` is the same-hour actual j+lead days before the target hour.

    See docs/2026-07-16-inference-api-design.md for the schema of `nwp_<var>` (bare names, e.g.
    nwp_shortwave_radiation, nwp_temperature_2m, ...).
    """
    city: str
    lead: Optional[int] = None
    rows: list[dict[str, Any]]

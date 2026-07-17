"""Resolve + validate a `system` (preset name or inline spec) before it reaches pvlib."""
from fastapi import HTTPException
from . import registry
from .schemas import System


def resolve_system(system) -> dict:
    """Accept a preset NAME (str), a `System` model, or a plain dict; return a validated spec dict.
    Fails fast with 422 on an unknown preset or a CEC name not in the database (so we never blow up
    deep inside pvlib)."""
    if isinstance(system, str):
        presets = registry.systems()
        if system not in presets:
            raise HTTPException(422, {"code": "unknown_system", "message": f"'{system}' not in /v1/systems",
                                      "valid": list(presets)})
        spec = dict(presets[system])
    elif isinstance(system, System):
        spec = system.model_dump()
    else:
        spec = dict(system)

    if spec.get("model", "cec") == "cec":
        for key, valid in (("module", registry.module_names()), ("inverter", registry.inverter_names())):
            name = spec.get(key)
            if not name:
                raise HTTPException(422, {"code": "invalid_system",
                                          "message": f"cec system requires '{key}'"})
            if name not in set(valid):
                raise HTTPException(422, {"code": "invalid_system",
                                          "message": f"{key} '{name}' not in CEC database",
                                          "hint": f"search GET /v1/{key}s?q="})
    elif spec.get("model") == "pvwatts":
        if not spec.get("dc_capacity_kw"):
            raise HTTPException(422, {"code": "invalid_system",
                                      "message": "pvwatts system requires 'dc_capacity_kw'"})
    return spec

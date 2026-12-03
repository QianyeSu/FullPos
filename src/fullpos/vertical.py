"""PEP 562 lazy public facade for ``fullpos.vertical``."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "SUPPORTED_VERTICAL_TARGETS": ("._vertical.common", "SUPPORTED_VERTICAL_TARGETS"),
    "cap_saturation_humidity": ("._vertical.diagnostics_phase4", "cap_saturation_humidity"),
    "ctvtot": ("._vertical.diagnostics_phase4", "ctvtot"),
    "diagnose_cape_cin": ("._vertical.diagnostics_phase4", "diagnose_cape_cin"),
    "diagnose_geopotential": ("._vertical.diagnostics", "diagnose_geopotential"),
    "diagnose_msl": ("._vertical.diagnostics", "diagnose_msl"),
    "diagnose_potential_vorticity": ("._vertical.diagnostics", "diagnose_potential_vorticity"),
    "diagnose_relative_humidity": ("._vertical.diagnostics", "diagnose_relative_humidity"),
    "diagnose_seapre": ("._vertical.diagnostics_phase4", "diagnose_seapre"),
    "diagnose_srh": ("._vertical.diagnostics_phase4", "diagnose_srh"),
    "diagnose_tropopause": ("._vertical.diagnostics_phase4", "diagnose_tropopause"),
    "diagnose_vertical_velocity": ("._vertical.diagnostics_phase4", "diagnose_vertical_velocity"),
    "diagnose_wet_bulb_potential_temperature": (
        "._vertical.diagnostics_phase4",
        "diagnose_wet_bulb_potential_temperature",
    ),
    "gpept": ("._vertical.diagnostics_phase4", "gpept"),
    "gpiet": ("._vertical.diagnostics_phase4", "gpiet"),
    "pp2dint": ("._vertical.diagnostics_phase4", "pp2dint"),
    "pressure_pp2dint": ("._vertical.diagnostics_phase4", "pressure_pp2dint"),
    "vertical_capabilities": ("._vertical.api", "vertical_capabilities"),
    "vertical_interpolate": ("._vertical.api", "vertical_interpolate"),
}

__all__ = sorted(_OBJECT_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __package__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

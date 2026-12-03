"""PEP 562 lazy internal subpackage for ``fullpos._vertical``."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "PotentialVorticityDiagnostic": (".diagnostics", "PotentialVorticityDiagnostic"),
    "SUPPORTED_VERTICAL_TARGETS": (".common", "SUPPORTED_VERTICAL_TARGETS"),
    "cap_saturation_humidity": (".diagnostics_phase4", "cap_saturation_humidity"),
    "ctvtot": (".diagnostics_phase4", "ctvtot"),
    "diagnose_cape_cin": (".diagnostics_phase4", "diagnose_cape_cin"),
    "diagnose_geopotential": (".diagnostics", "diagnose_geopotential"),
    "diagnose_msl": (".diagnostics", "diagnose_msl"),
    "diagnose_potential_vorticity": (".diagnostics", "diagnose_potential_vorticity"),
    "diagnose_relative_humidity": (".diagnostics", "diagnose_relative_humidity"),
    "diagnose_seapre": (".diagnostics_phase4", "diagnose_seapre"),
    "diagnose_srh": (".diagnostics_phase4", "diagnose_srh"),
    "diagnose_tropopause": (".diagnostics_phase4", "diagnose_tropopause"),
    "diagnose_vertical_velocity": (".diagnostics_phase4", "diagnose_vertical_velocity"),
    "diagnose_wet_bulb_potential_temperature": (
        ".diagnostics_phase4",
        "diagnose_wet_bulb_potential_temperature",
    ),
    "dispatch_vertical_interpolate": (".pos", "dispatch_vertical_interpolate"),
    "get_vertical_target_plan": (".pos", "get_vertical_target_plan"),
    "gpept": (".diagnostics_phase4", "gpept"),
    "gpiet": (".diagnostics_phase4", "gpiet"),
    "iter_vertical_target_plans": (".pos", "iter_vertical_target_plans"),
    "pp2dint": (".diagnostics_phase4", "pp2dint"),
    "pressure_pp2dint": (".diagnostics_phase4", "pressure_pp2dint"),
    "vertical_capabilities": (".api", "vertical_capabilities"),
    "vertical_interpolate": (".api", "vertical_interpolate"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "api",
        "common",
        "diagnostics",
        "diagnostics_phase4",
        "eta",
        "height",
        "model_level",
        "pos",
        "potential_temperature",
        "potential_vorticity",
        "pressure",
        "temperature",
        "validation",
    }
)

__all__ = sorted(_OBJECT_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __name__), attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))

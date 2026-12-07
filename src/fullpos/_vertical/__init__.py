"""PEP 562 lazy internal subpackage for ``fullpos._vertical``."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "PotentialVorticityDiagnostic": (".diagnostics", "PotentialVorticityDiagnostic"),
    "SUPPORTED_VERTICAL_TARGETS": (".common", "SUPPORTED_VERTICAL_TARGETS"),
    "apache_pressure_interpolate": (".remap_927", "apache_pressure_interpolate"),
    "cap_saturation_humidity": (".thermodynamics", "cap_saturation_humidity"),
    "column_integral": (".column_integral", "column_integral"),
    "ctvtot": (".thermodynamics", "ctvtot"),
    "diagnose_cape_cin": (".thermodynamics", "diagnose_cape_cin"),
    "diagnose_cloud_base": (".weather", "diagnose_cloud_base"),
    "diagnose_column_energy": (".column_integral", "diagnose_column_energy"),
    "diagnose_freezing_level": (".weather", "diagnose_freezing_level"),
    "diagnose_geopotential": (".diagnostics", "diagnose_geopotential"),
    "diagnose_ivt": (".column_integral", "diagnose_ivt"),
    "diagnose_msl": (".diagnostics", "diagnose_msl"),
    "diagnose_potential_vorticity": (".diagnostics", "diagnose_potential_vorticity"),
    "diagnose_precipitation_type": (".weather", "diagnose_precipitation_type"),
    "diagnose_relative_humidity": (".diagnostics", "diagnose_relative_humidity"),
    "diagnose_seapre": (".thermodynamics", "diagnose_seapre"),
    "diagnose_srh": (".thermodynamics", "diagnose_srh"),
    "diagnose_tcwv": (".column_integral", "diagnose_tcwv"),
    "diagnose_tropopause": (".thermodynamics", "diagnose_tropopause"),
    "diagnose_vertical_velocity": (".thermodynamics", "diagnose_vertical_velocity"),
    "diagnose_wet_bulb_potential_temperature": (
        ".thermodynamics",
        "diagnose_wet_bulb_potential_temperature",
    ),
    "diagnose_wind_gust": (".weather", "diagnose_wind_gust"),
    "dispatch_vertical_interpolate": (".pos", "dispatch_vertical_interpolate"),
    "get_vertical_target_plan": (".pos", "get_vertical_target_plan"),
    "gpept": (".thermodynamics", "gpept"),
    "gpiet": (".thermodynamics", "gpiet"),
    "interpolate_3d_points": (".sl3d", "interpolate_3d_points"),
    "iter_vertical_target_plans": (".pos", "iter_vertical_target_plans"),
    "pressure_half_levels_from_centers": (".conservative", "pressure_half_levels_from_centers"),
    "pressure_pp2dint": (".thermodynamics", "pressure_pp2dint"),
    "remap_model_levels_3d": (".remap_927", "remap_model_levels_3d"),
    "sample_trajectories": (".sl3d", "sample_trajectories"),
    "vertical_capabilities": (".api", "vertical_capabilities"),
    "vertical_conservative_remap": (".conservative", "vertical_conservative_remap"),
    "vertical_interpolate": (".api", "vertical_interpolate"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "api",
        "column_integral",
        "common",
        "conservative",
        "diagnostics",
        "eta",
        "height",
        "model_level",
        "pos",
        "potential_temperature",
        "potential_vorticity",
        "pressure",
        "remap_927",
        "sl3d",
        "temperature",
        "thermodynamics",
        "validation",
        "weather",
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

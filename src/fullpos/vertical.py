"""PEP 562 lazy public facade for ``fullpos.vertical``."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "SUPPORTED_VERTICAL_TARGETS": ("._vertical.common", "SUPPORTED_VERTICAL_TARGETS"),
    "apache_pressure_interpolate": ("._vertical.remap_927", "apache_pressure_interpolate"),
    "cap_saturation_humidity": ("._vertical.thermodynamics", "cap_saturation_humidity"),
    "column_integral": ("._vertical.column_integral", "column_integral"),
    "ctvtot": ("._vertical.thermodynamics", "ctvtot"),
    "diagnose_cape_cin": ("._vertical.thermodynamics", "diagnose_cape_cin"),
    "diagnose_cloud_base": ("._vertical.weather", "diagnose_cloud_base"),
    "diagnose_column_energy": ("._vertical.column_integral", "diagnose_column_energy"),
    "diagnose_freezing_level": ("._vertical.weather", "diagnose_freezing_level"),
    "diagnose_geopotential": ("._vertical.diagnostics", "diagnose_geopotential"),
    "diagnose_ivt": ("._vertical.column_integral", "diagnose_ivt"),
    "diagnose_msl": ("._vertical.diagnostics", "diagnose_msl"),
    "diagnose_potential_vorticity": ("._vertical.diagnostics", "diagnose_potential_vorticity"),
    "diagnose_precipitation_type": ("._vertical.weather", "diagnose_precipitation_type"),
    "diagnose_relative_humidity": ("._vertical.diagnostics", "diagnose_relative_humidity"),
    "diagnose_seapre": ("._vertical.thermodynamics", "diagnose_seapre"),
    "diagnose_srh": ("._vertical.thermodynamics", "diagnose_srh"),
    "diagnose_tcwv": ("._vertical.column_integral", "diagnose_tcwv"),
    "diagnose_tropopause": ("._vertical.thermodynamics", "diagnose_tropopause"),
    "diagnose_vertical_velocity": ("._vertical.thermodynamics", "diagnose_vertical_velocity"),
    "diagnose_wet_bulb_potential_temperature": (
        "._vertical.thermodynamics",
        "diagnose_wet_bulb_potential_temperature",
    ),
    "diagnose_wind_gust": ("._vertical.weather", "diagnose_wind_gust"),
    "gpept": ("._vertical.thermodynamics", "gpept"),
    "gpiet": ("._vertical.thermodynamics", "gpiet"),
    "interpolate_3d_points": ("._vertical.sl3d", "interpolate_3d_points"),
    "ocean_potential_density": (".ocean", "ocean_potential_density"),
    "ocean_vertical_interpolate": (".ocean", "ocean_vertical_interpolate"),
    "pressure_half_levels_from_centers": ("._vertical.conservative", "pressure_half_levels_from_centers"),
    "pressure_pp2dint": ("._vertical.thermodynamics", "pressure_pp2dint"),
    "remap_model_levels_3d": ("._vertical.remap_927", "remap_model_levels_3d"),
    "sample_trajectories": ("._vertical.sl3d", "sample_trajectories"),
    "vertical_capabilities": ("._vertical.api", "vertical_capabilities"),
    "vertical_conservative_remap": ("._vertical.conservative", "vertical_conservative_remap"),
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

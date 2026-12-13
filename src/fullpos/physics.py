"""PEP 562 lazy public facade for ``fullpos.physics``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "MoistThermoConstants": ("._physics", "MoistThermoConstants"),
    "PblConstants": ("._physics", "PblConstants"),
    "SurfaceLayerConstants": ("._physics", "SurfaceLayerConstants"),
    "ThermodynamicConstants": ("._vertical.constants", "ThermodynamicConstants"),
    "clip_supersaturation": ("._physics", "clip_supersaturation"),
    "diagnose_cat_ellrod": ("._physics", "diagnose_cat_ellrod"),
    "diagnose_convective_velocity_scale": ("._physics", "diagnose_convective_velocity_scale"),
    "diagnose_cuadjtq": ("._physics", "diagnose_cuadjtq"),
    "diagnose_eis": ("._physics", "diagnose_eis"),
    "diagnose_inversion_strength": ("._physics", "diagnose_inversion_strength"),
    "diagnose_layer_richardson": ("._physics", "diagnose_layer_richardson"),
    "diagnose_lcl": ("._physics", "diagnose_lcl"),
    "diagnose_monin_obukhov_from_fluxes": (
        "._physics",
        "diagnose_monin_obukhov_from_fluxes",
    ),
    "diagnose_monin_obukhov_from_profile": (
        "._physics",
        "diagnose_monin_obukhov_from_profile",
    ),
    "diagnose_ocean_skin_temperature": (
        "._physics",
        "diagnose_ocean_skin_temperature",
    ),
    "diagnose_pbl_height": ("._physics", "diagnose_pbl_height"),
    "diagnose_refractivity_ducting": ("._physics", "diagnose_refractivity_ducting"),
    "diagnose_satur": ("._physics", "diagnose_satur"),
    "diagnose_screen_level": ("._physics", "diagnose_screen_level"),
    "diagnose_sea_roughness": ("._physics", "diagnose_sea_roughness"),
    "diagnose_tofd": ("._physics", "diagnose_tofd"),
    "diagnose_turbulence_edr": ("._physics", "diagnose_turbulence_edr"),
    "diagnose_wet_bulb_temperature": (
        "._physics",
        "diagnose_wet_bulb_temperature",
    ),
    "physics_capabilities": ("._physics", "physics_capabilities"),
    "run_column_streamed": ("._physics", "run_column_streamed"),
    "run_pointwise_slabbed": ("._physics", "run_pointwise_slabbed"),
}

__all__ = sorted(_OBJECT_EXPORTS)

if TYPE_CHECKING:
    from ._physics import (
        MoistThermoConstants as MoistThermoConstants,
        PblConstants as PblConstants,
        SurfaceLayerConstants as SurfaceLayerConstants,
        clip_supersaturation as clip_supersaturation,
        diagnose_cat_ellrod as diagnose_cat_ellrod,
        diagnose_convective_velocity_scale as diagnose_convective_velocity_scale,
        diagnose_cuadjtq as diagnose_cuadjtq,
        diagnose_eis as diagnose_eis,
        diagnose_inversion_strength as diagnose_inversion_strength,
        diagnose_layer_richardson as diagnose_layer_richardson,
        diagnose_lcl as diagnose_lcl,
        diagnose_monin_obukhov_from_fluxes as diagnose_monin_obukhov_from_fluxes,
        diagnose_monin_obukhov_from_profile as diagnose_monin_obukhov_from_profile,
        diagnose_ocean_skin_temperature as diagnose_ocean_skin_temperature,
        diagnose_pbl_height as diagnose_pbl_height,
        diagnose_refractivity_ducting as diagnose_refractivity_ducting,
        diagnose_satur as diagnose_satur,
        diagnose_screen_level as diagnose_screen_level,
        diagnose_sea_roughness as diagnose_sea_roughness,
        diagnose_tofd as diagnose_tofd,
        diagnose_turbulence_edr as diagnose_turbulence_edr,
        diagnose_wet_bulb_temperature as diagnose_wet_bulb_temperature,
        physics_capabilities as physics_capabilities,
        run_column_streamed as run_column_streamed,
        run_pointwise_slabbed as run_pointwise_slabbed,
    )
    from ._vertical.constants import (
        ThermodynamicConstants as ThermodynamicConstants,
    )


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

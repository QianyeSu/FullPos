"""PEP 562 lazy public facade for ``fullpos.physics``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "AERO_SPECIES_NAMES": ("._physics", "AERO_SPECIES_NAMES"),
    "AerosolConstants": ("._physics", "AerosolConstants"),
    "CLOUD_OVERLAP_SCHEMES": ("._physics", "CLOUD_OVERLAP_SCHEMES"),
    "CamsHygroscopicExtinction": ("._physics", "CamsHygroscopicExtinction"),
    "CloudFogConstants": ("._physics", "CloudFogConstants"),
    "DECORR_LAT_MODES": ("._physics", "DECORR_LAT_MODES"),
    "MoistThermoConstants": ("._physics", "MoistThermoConstants"),
    "NUM_AERO_SPECIES": ("._physics", "NUM_AERO_SPECIES"),
    "NUM_RH_BINS": ("._physics", "NUM_RH_BINS"),
    "PRECIP_TYPE_CODES": ("._physics", "PRECIP_TYPE_CODES"),
    "PblConstants": ("._physics", "PblConstants"),
    "RRHTAB": ("._physics", "RRHTAB"),
    "RSSDENS_RHTAB": ("._physics", "RSSDENS_RHTAB"),
    "RSSGROWTH_RHTAB": ("._physics", "RSSGROWTH_RHTAB"),
    "SEA_FOG_REGIME_CODES": ("._physics", "SEA_FOG_REGIME_CODES"),
    "SEA_SALT_SCHEMES": ("._physics", "SEA_SALT_SCHEMES"),
    "SurfaceLayerConstants": ("._physics", "SurfaceLayerConstants"),
    "ThermodynamicConstants": ("._vertical.constants", "ThermodynamicConstants"),
    "VISIBILITY_ALGORITHMS": ("._physics", "VISIBILITY_ALGORITHMS"),
    "VISIBILITY_REGIME_CODES": ("._physics", "VISIBILITY_REGIME_CODES"),
    "VisibilityThresholds": ("._physics", "VisibilityThresholds"),
    "clip_supersaturation": ("._physics", "clip_supersaturation"),
    "diagnose_aerosol_lidar_532nm": ("._physics", "diagnose_aerosol_lidar_532nm"),
    "diagnose_aerosol_optics_550nm": ("._physics", "diagnose_aerosol_optics_550nm"),
    "diagnose_cat_ellrod": ("._physics", "diagnose_cat_ellrod"),
    "diagnose_cloud_base_and_levels": ("._physics", "diagnose_cloud_base_and_levels"),
    "diagnose_cloud_cover": ("._physics", "diagnose_cloud_cover"),
    "diagnose_convective_velocity_scale": ("._physics", "diagnose_convective_velocity_scale"),
    "diagnose_cuadjtq": ("._physics", "diagnose_cuadjtq"),
    "diagnose_dust_emission_potential": ("._physics", "diagnose_dust_emission_potential"),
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
    "diagnose_precip_type": ("._physics", "diagnose_precip_type"),
    "diagnose_refractivity_ducting": ("._physics", "diagnose_refractivity_ducting"),
    "diagnose_satur": ("._physics", "diagnose_satur"),
    "diagnose_screen_level": ("._physics", "diagnose_screen_level"),
    "diagnose_sea_fog": ("._physics", "diagnose_sea_fog"),
    "diagnose_sea_roughness": ("._physics", "diagnose_sea_roughness"),
    "diagnose_sea_salt_emission": ("._physics", "diagnose_sea_salt_emission"),
    "diagnose_tofd": ("._physics", "diagnose_tofd"),
    "diagnose_turbulence_edr": ("._physics", "diagnose_turbulence_edr"),
    "diagnose_visibility": ("._physics", "diagnose_visibility"),
    "diagnose_visibility_with_aerosol_model": (
        "._physics",
        "diagnose_visibility_with_aerosol_model",
    ),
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
        AERO_SPECIES_NAMES as AERO_SPECIES_NAMES,
        CLOUD_OVERLAP_SCHEMES as CLOUD_OVERLAP_SCHEMES,
        DECORR_LAT_MODES as DECORR_LAT_MODES,
        NUM_AERO_SPECIES as NUM_AERO_SPECIES,
        NUM_RH_BINS as NUM_RH_BINS,
        PRECIP_TYPE_CODES as PRECIP_TYPE_CODES,
        RRHTAB as RRHTAB,
        RSSDENS_RHTAB as RSSDENS_RHTAB,
        RSSGROWTH_RHTAB as RSSGROWTH_RHTAB,
        SEA_FOG_REGIME_CODES as SEA_FOG_REGIME_CODES,
        SEA_SALT_SCHEMES as SEA_SALT_SCHEMES,
        VISIBILITY_ALGORITHMS as VISIBILITY_ALGORITHMS,
        VISIBILITY_REGIME_CODES as VISIBILITY_REGIME_CODES,
        AerosolConstants as AerosolConstants,
        CamsHygroscopicExtinction as CamsHygroscopicExtinction,
        CloudFogConstants as CloudFogConstants,
        MoistThermoConstants as MoistThermoConstants,
        PblConstants as PblConstants,
        SurfaceLayerConstants as SurfaceLayerConstants,
        VisibilityThresholds as VisibilityThresholds,
        clip_supersaturation as clip_supersaturation,
        diagnose_aerosol_lidar_532nm as diagnose_aerosol_lidar_532nm,
        diagnose_aerosol_optics_550nm as diagnose_aerosol_optics_550nm,
        diagnose_cat_ellrod as diagnose_cat_ellrod,
        diagnose_cloud_base_and_levels as diagnose_cloud_base_and_levels,
        diagnose_cloud_cover as diagnose_cloud_cover,
        diagnose_convective_velocity_scale as diagnose_convective_velocity_scale,
        diagnose_cuadjtq as diagnose_cuadjtq,
        diagnose_dust_emission_potential as diagnose_dust_emission_potential,
        diagnose_eis as diagnose_eis,
        diagnose_inversion_strength as diagnose_inversion_strength,
        diagnose_layer_richardson as diagnose_layer_richardson,
        diagnose_lcl as diagnose_lcl,
        diagnose_monin_obukhov_from_fluxes as diagnose_monin_obukhov_from_fluxes,
        diagnose_monin_obukhov_from_profile as diagnose_monin_obukhov_from_profile,
        diagnose_ocean_skin_temperature as diagnose_ocean_skin_temperature,
        diagnose_pbl_height as diagnose_pbl_height,
        diagnose_precip_type as diagnose_precip_type,
        diagnose_refractivity_ducting as diagnose_refractivity_ducting,
        diagnose_satur as diagnose_satur,
        diagnose_screen_level as diagnose_screen_level,
        diagnose_sea_fog as diagnose_sea_fog,
        diagnose_sea_roughness as diagnose_sea_roughness,
        diagnose_sea_salt_emission as diagnose_sea_salt_emission,
        diagnose_tofd as diagnose_tofd,
        diagnose_turbulence_edr as diagnose_turbulence_edr,
        diagnose_visibility as diagnose_visibility,
        diagnose_visibility_with_aerosol_model as diagnose_visibility_with_aerosol_model,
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

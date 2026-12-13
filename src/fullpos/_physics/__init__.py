"""PEP 562 lazy internal subpackage for ``fullpos._physics``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "AERO_SPECIES_NAMES": (".aerosol", "AERO_SPECIES_NAMES"),
    "AerosolConstants": (".aerosol", "AerosolConstants"),
    "CLOUD_OVERLAP_SCHEMES": (".clouds_fog", "CLOUD_OVERLAP_SCHEMES"),
    "CamsHygroscopicExtinction": (".aerosol", "CamsHygroscopicExtinction"),
    "CloudFogConstants": (".clouds_fog", "CloudFogConstants"),
    "DECORR_LAT_MODES": (".clouds_fog", "DECORR_LAT_MODES"),
    "MoistThermoConstants": (".moist_thermo", "MoistThermoConstants"),
    "NUM_AERO_SPECIES": (".aerosol", "NUM_AERO_SPECIES"),
    "NUM_RH_BINS": (".aerosol", "NUM_RH_BINS"),
    "PRECIP_TYPE_CODES": (".clouds_fog", "PRECIP_TYPE_CODES"),
    "PblConstants": (".pbl", "PblConstants"),
    "RRHTAB": (".aerosol", "RRHTAB"),
    "RSSDENS_RHTAB": (".aerosol", "RSSDENS_RHTAB"),
    "RSSGROWTH_RHTAB": (".aerosol", "RSSGROWTH_RHTAB"),
    "SEA_FOG_REGIME_CODES": (".clouds_fog", "SEA_FOG_REGIME_CODES"),
    "SEA_SALT_SCHEMES": (".aerosol", "SEA_SALT_SCHEMES"),
    "SurfaceLayerConstants": (".surface_layer", "SurfaceLayerConstants"),
    "ThermodynamicConstants": (".._vertical.constants", "ThermodynamicConstants"),
    "VISIBILITY_ALGORITHMS": (".clouds_fog", "VISIBILITY_ALGORITHMS"),
    "VISIBILITY_REGIME_CODES": (".clouds_fog", "VISIBILITY_REGIME_CODES"),
    "VisibilityThresholds": (".clouds_fog", "VisibilityThresholds"),
    "clip_supersaturation": (".moist_thermo", "clip_supersaturation"),
    "diagnose_aerosol_lidar_532nm": (".aerosol", "diagnose_aerosol_lidar_532nm"),
    "diagnose_aerosol_optics_550nm": (".aerosol", "diagnose_aerosol_optics_550nm"),
    "diagnose_cat_ellrod": (".pbl", "diagnose_cat_ellrod"),
    "diagnose_cloud_base_and_levels": (".clouds_fog", "diagnose_cloud_base_and_levels"),
    "diagnose_cloud_cover": (".clouds_fog", "diagnose_cloud_cover"),
    "diagnose_convective_velocity_scale": (".pbl", "diagnose_convective_velocity_scale"),
    "diagnose_cuadjtq": (".moist_thermo", "diagnose_cuadjtq"),
    "diagnose_dust_emission_potential": (".aerosol", "diagnose_dust_emission_potential"),
    "diagnose_eis": (".pbl", "diagnose_eis"),
    "diagnose_inversion_strength": (".pbl", "diagnose_inversion_strength"),
    "diagnose_layer_richardson": (".pbl", "diagnose_layer_richardson"),
    "diagnose_lcl": (".moist_thermo", "diagnose_lcl"),
    "diagnose_monin_obukhov_from_fluxes": (
        ".surface_layer",
        "diagnose_monin_obukhov_from_fluxes",
    ),
    "diagnose_monin_obukhov_from_profile": (
        ".surface_layer",
        "diagnose_monin_obukhov_from_profile",
    ),
    "diagnose_ocean_skin_temperature": (
        ".surface_layer",
        "diagnose_ocean_skin_temperature",
    ),
    "diagnose_pbl_height": (".pbl", "diagnose_pbl_height"),
    "diagnose_precip_type": (".clouds_fog", "diagnose_precip_type"),
    "diagnose_refractivity_ducting": (".pbl", "diagnose_refractivity_ducting"),
    "diagnose_satur": (".moist_thermo", "diagnose_satur"),
    "diagnose_screen_level": (".surface_layer", "diagnose_screen_level"),
    "diagnose_sea_fog": (".clouds_fog", "diagnose_sea_fog"),
    "diagnose_sea_roughness": (".surface_layer", "diagnose_sea_roughness"),
    "diagnose_sea_salt_emission": (".aerosol", "diagnose_sea_salt_emission"),
    "diagnose_tofd": (".pbl", "diagnose_tofd"),
    "diagnose_turbulence_edr": (".pbl", "diagnose_turbulence_edr"),
    "diagnose_visibility": (".clouds_fog", "diagnose_visibility"),
    "diagnose_visibility_with_aerosol_model": (
        ".clouds_fog",
        "diagnose_visibility_with_aerosol_model",
    ),
    "diagnose_wet_bulb_temperature": (
        ".moist_thermo",
        "diagnose_wet_bulb_temperature",
    ),
    "physics_capabilities": ("._dispatch", "physics_capabilities"),
    "preserve_coords": ("._dispatch", "preserve_coords"),
    "run_column_streamed": ("._dispatch", "run_column_streamed"),
    "run_pointwise_slabbed": ("._dispatch", "run_pointwise_slabbed"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {"_dispatch", "aerosol", "clouds_fog", "moist_thermo", "pbl", "surface_layer"}
)

__all__ = sorted(_OBJECT_EXPORTS)

if TYPE_CHECKING:
    from .._vertical.constants import (
        ThermodynamicConstants as ThermodynamicConstants,
    )
    from ._dispatch import (
        physics_capabilities as physics_capabilities,
        preserve_coords as preserve_coords,
        run_column_streamed as run_column_streamed,
        run_pointwise_slabbed as run_pointwise_slabbed,
    )
    from .aerosol import (
        AERO_SPECIES_NAMES as AERO_SPECIES_NAMES,
        NUM_AERO_SPECIES as NUM_AERO_SPECIES,
        NUM_RH_BINS as NUM_RH_BINS,
        RRHTAB as RRHTAB,
        RSSDENS_RHTAB as RSSDENS_RHTAB,
        RSSGROWTH_RHTAB as RSSGROWTH_RHTAB,
        SEA_SALT_SCHEMES as SEA_SALT_SCHEMES,
        AerosolConstants as AerosolConstants,
        CamsHygroscopicExtinction as CamsHygroscopicExtinction,
        diagnose_aerosol_lidar_532nm as diagnose_aerosol_lidar_532nm,
        diagnose_aerosol_optics_550nm as diagnose_aerosol_optics_550nm,
        diagnose_dust_emission_potential as diagnose_dust_emission_potential,
        diagnose_sea_salt_emission as diagnose_sea_salt_emission,
    )
    from .clouds_fog import (
        CLOUD_OVERLAP_SCHEMES as CLOUD_OVERLAP_SCHEMES,
        DECORR_LAT_MODES as DECORR_LAT_MODES,
        PRECIP_TYPE_CODES as PRECIP_TYPE_CODES,
        SEA_FOG_REGIME_CODES as SEA_FOG_REGIME_CODES,
        VISIBILITY_ALGORITHMS as VISIBILITY_ALGORITHMS,
        VISIBILITY_REGIME_CODES as VISIBILITY_REGIME_CODES,
        CloudFogConstants as CloudFogConstants,
        VisibilityThresholds as VisibilityThresholds,
        diagnose_cloud_base_and_levels as diagnose_cloud_base_and_levels,
        diagnose_cloud_cover as diagnose_cloud_cover,
        diagnose_precip_type as diagnose_precip_type,
        diagnose_sea_fog as diagnose_sea_fog,
        diagnose_visibility as diagnose_visibility,
        diagnose_visibility_with_aerosol_model as diagnose_visibility_with_aerosol_model,
    )
    from .moist_thermo import (
        MoistThermoConstants as MoistThermoConstants,
        clip_supersaturation as clip_supersaturation,
        diagnose_cuadjtq as diagnose_cuadjtq,
        diagnose_lcl as diagnose_lcl,
        diagnose_satur as diagnose_satur,
        diagnose_wet_bulb_temperature as diagnose_wet_bulb_temperature,
    )
    from .pbl import (
        PblConstants as PblConstants,
        diagnose_cat_ellrod as diagnose_cat_ellrod,
        diagnose_convective_velocity_scale as diagnose_convective_velocity_scale,
        diagnose_eis as diagnose_eis,
        diagnose_inversion_strength as diagnose_inversion_strength,
        diagnose_layer_richardson as diagnose_layer_richardson,
        diagnose_pbl_height as diagnose_pbl_height,
        diagnose_refractivity_ducting as diagnose_refractivity_ducting,
        diagnose_tofd as diagnose_tofd,
        diagnose_turbulence_edr as diagnose_turbulence_edr,
    )
    from .surface_layer import (
        SurfaceLayerConstants as SurfaceLayerConstants,
        diagnose_monin_obukhov_from_fluxes as diagnose_monin_obukhov_from_fluxes,
        diagnose_monin_obukhov_from_profile as diagnose_monin_obukhov_from_profile,
        diagnose_ocean_skin_temperature as diagnose_ocean_skin_temperature,
        diagnose_screen_level as diagnose_screen_level,
        diagnose_sea_roughness as diagnose_sea_roughness,
    )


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

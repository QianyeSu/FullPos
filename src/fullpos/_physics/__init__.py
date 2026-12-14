"""PEP 562 lazy internal subpackage for ``fullpos._physics``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "AERO_SPECIES_NAMES": (".aerosol", "AERO_SPECIES_NAMES"),
    "AerosolConstants": (".aerosol", "AerosolConstants"),
    "CLOUD_OVERLAP_SCHEMES": (".clouds_fog", "CLOUD_OVERLAP_SCHEMES"),
    "CONVECTION_TYPE_CODES": (".convection", "CONVECTION_TYPE_CODES"),
    "CamsHygroscopicExtinction": (".aerosol", "CamsHygroscopicExtinction"),
    "CdncActivationConstants": (".radiation_microphysics", "CdncActivationConstants"),
    "CdncActivationConstantsLike": (".radiation_microphysics", "CdncActivationConstantsLike"),
    "CloudFogConstants": (".clouds_fog", "CloudFogConstants"),
    "ConvectionConstants": (".convection", "ConvectionConstants"),
    "ConvectionDiagConfig": (".convection", "ConvectionDiagConfig"),
    "DECORR_LAT_MODES": (".clouds_fog", "DECORR_LAT_MODES"),
    "DUST_EMISSION_SCHEMES": (".aerosol", "DUST_EMISSION_SCHEMES"),
    "EddyDiffusivityConstants": (".eddy_diffusivity", "EddyDiffusivityConstants"),
    "EddyDiffusivityConstantsLike": (".eddy_diffusivity", "EddyDiffusivityConstantsLike"),
    "GravityWaveConfig": (".gravity_wave", "GravityWaveConfig"),
    "GravityWaveConstants": (".gravity_wave", "GravityWaveConstants"),
    "GwdLevels": (".gravity_wave", "GwdLevels"),
    "HybridDynamicsConstants": (".._vertical.hybrid_dynamics", "HybridDynamicsConstants"),
    "ICE_EFFECTIVE_RADIUS_SCHEMES": (".radiation_microphysics", "ICE_EFFECTIVE_RADIUS_SCHEMES"),
    "IceEffectiveRadiusConstants": (".radiation_microphysics", "IceEffectiveRadiusConstants"),
    "IceEffectiveRadiusConstantsLike": (".radiation_microphysics", "IceEffectiveRadiusConstantsLike"),
    "IcingConstants": (".clouds_fog", "IcingConstants"),
    "IcingConstantsLike": (".clouds_fog", "IcingConstantsLike"),
    "LIGHTNING_MODES": (".convection", "LIGHTNING_MODES"),
    "LINOX_PROFILE_MODES": (".convection", "LINOX_PROFILE_MODES"),
    "LIQUID_EFFECTIVE_RADIUS_SCHEMES": (".radiation_microphysics", "LIQUID_EFFECTIVE_RADIUS_SCHEMES"),
    "LiquidEffectiveRadiusConstants": (".radiation_microphysics", "LiquidEffectiveRadiusConstants"),
    "LiquidEffectiveRadiusConstantsLike": (".radiation_microphysics", "LiquidEffectiveRadiusConstantsLike"),
    "LowLevelEdrConfig": (".eddy_diffusivity", "LowLevelEdrConfig"),
    "LowLevelEdrConfigLike": (".eddy_diffusivity", "LowLevelEdrConfigLike"),
    "MoistThermoConstants": (".moist_thermo", "MoistThermoConstants"),
    "NO_LEVEL_U32": (".convection", "NO_LEVEL_U32"),
    "NUM_AERO_SPECIES": (".aerosol", "NUM_AERO_SPECIES"),
    "NUM_RH_BINS": (".aerosol", "NUM_RH_BINS"),
    "NjktLevels": (".convection", "NjktLevels"),
    "PBL_TYPE_CODES": (".convection", "PBL_TYPE_CODES"),
    "PRECIP_TYPE_CODES": (".clouds_fog", "PRECIP_TYPE_CODES"),
    "PblConstants": (".pbl", "PblConstants"),
    "RRHTAB": (".aerosol", "RRHTAB"),
    "RSSDENS_RHTAB": (".aerosol", "RSSDENS_RHTAB"),
    "RSSGROWTH_RHTAB": (".aerosol", "RSSGROWTH_RHTAB"),
    "SEA_FOG_REGIME_CODES": (".clouds_fog", "SEA_FOG_REGIME_CODES"),
    "SEA_SALT_SCHEMES": (".aerosol", "SEA_SALT_SCHEMES"),
    "SPECTRAL_BINS_OPERATIONAL": (".gravity_wave", "SPECTRAL_BINS_OPERATIONAL"),
    "SPECTRAL_BINS_SIMPLIFIED": (".gravity_wave", "SPECTRAL_BINS_SIMPLIFIED"),
    "SolarZenithConstants": (".radiation_microphysics", "SolarZenithConstants"),
    "SolarZenithConstantsLike": (".radiation_microphysics", "SolarZenithConstantsLike"),
    "StreamingColumnTracerAccumulator": (
        ".._vertical.hybrid_dynamics",
        "StreamingColumnTracerAccumulator",
    ),
    "SurfaceLayerConstants": (".surface_layer", "SurfaceLayerConstants"),
    "TEGEN_AEROSOL_TYPES": (".radiation_microphysics", "TEGEN_AEROSOL_TYPES"),
    "ThermodynamicConstants": (".._vertical.constants", "ThermodynamicConstants"),
    "VISIBILITY_ALGORITHMS": (".clouds_fog", "VISIBILITY_ALGORITHMS"),
    "VISIBILITY_REGIME_CODES": (".clouds_fog", "VISIBILITY_REGIME_CODES"),
    "VisibilityThresholds": (".clouds_fog", "VisibilityThresholds"),
    "cell_area_km2": (".convection", "cell_area_km2"),
    "clip_supersaturation": (".moist_thermo", "clip_supersaturation"),
    "compute_gwd_levels_from_pressure": (".gravity_wave", "compute_gwd_levels_from_pressure"),
    "compute_njkt_from_pressure": (".convection", "compute_njkt_from_pressure"),
    "diagnose_aerosol_lidar_532nm": (".aerosol", "diagnose_aerosol_lidar_532nm"),
    "diagnose_aerosol_optics_550nm": (".aerosol", "diagnose_aerosol_optics_550nm"),
    "diagnose_cape_cin": (".convection", "diagnose_cape_cin"),
    "diagnose_cat_ellrod": (".pbl", "diagnose_cat_ellrod"),
    "diagnose_cdnc_activation": (".radiation_microphysics", "diagnose_cdnc_activation"),
    "diagnose_cdnc_activation_climatology": (".radiation_microphysics", "diagnose_cdnc_activation_climatology"),
    "diagnose_cloud_base_and_levels": (".clouds_fog", "diagnose_cloud_base_and_levels"),
    "diagnose_cloud_cover": (".clouds_fog", "diagnose_cloud_cover"),
    "diagnose_convective_ascent": (".convection", "diagnose_convective_ascent"),
    "diagnose_convective_base": (".convection", "diagnose_convective_base"),
    "diagnose_convective_cloud_diag": (".convection", "diagnose_convective_cloud_diag"),
    "diagnose_convective_downdraft": (".convection", "diagnose_convective_downdraft"),
    "diagnose_convective_env_init": (".convection", "diagnose_convective_env_init"),
    "diagnose_convective_lfs": (".convection", "diagnose_convective_lfs"),
    "diagnose_convective_velocity_scale": (".pbl", "diagnose_convective_velocity_scale"),
    "diagnose_cos_sza": (".radiation_microphysics", "diagnose_cos_sza"),
    "diagnose_cuadjtq": (".moist_thermo", "diagnose_cuadjtq"),
    "diagnose_dust_emission_potential": (".aerosol", "diagnose_dust_emission_potential"),
    "diagnose_eddy_diffusivity": (".eddy_diffusivity", "diagnose_eddy_diffusivity"),
    "diagnose_edmf_pbl": (".convection", "diagnose_edmf_pbl"),
    "diagnose_eis": (".pbl", "diagnose_eis"),
    "diagnose_geopotential_gradient": (
        ".._vertical.hybrid_dynamics",
        "diagnose_geopotential_gradient",
    ),
    "diagnose_gpcty": (".._vertical.hybrid_dynamics", "diagnose_gpcty"),
    "diagnose_gpgrgeo": (".._vertical.hybrid_dynamics", "diagnose_gpgrgeo"),
    "diagnose_gpgrp": (".._vertical.hybrid_dynamics", "diagnose_gpgrp"),
    "diagnose_gpgrxyb": (".._vertical.hybrid_dynamics", "diagnose_gpgrxyb"),
    "diagnose_gphpre_extended": (".._vertical.hybrid_dynamics", "diagnose_gphpre_extended"),
    "diagnose_gppwc": (".._vertical.hybrid_dynamics", "diagnose_gppwc"),
    "diagnose_gptco3": (".._vertical.hybrid_dynamics", "diagnose_gptco3"),
    "diagnose_ice_effective_radius": (".radiation_microphysics", "diagnose_ice_effective_radius"),
    "diagnose_icing": (".clouds_fog", "diagnose_icing"),
    "diagnose_inversion_strength": (".pbl", "diagnose_inversion_strength"),
    "diagnose_layer_richardson": (".pbl", "diagnose_layer_richardson"),
    "diagnose_lcl": (".moist_thermo", "diagnose_lcl"),
    "diagnose_lightning": (".convection", "diagnose_lightning"),
    "diagnose_lightning_and_nox": (".convection", "diagnose_lightning_and_nox"),
    "diagnose_lightning_nox": (".convection", "diagnose_lightning_nox"),
    "diagnose_liquid_effective_radius": (".radiation_microphysics", "diagnose_liquid_effective_radius"),
    "diagnose_low_level_edr": (".eddy_diffusivity", "diagnose_low_level_edr"),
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
    "diagnose_pressure_gradient_force": (
        ".._vertical.hybrid_dynamics",
        "diagnose_pressure_gradient_force",
    ),
    "diagnose_refractivity_ducting": (".pbl", "diagnose_refractivity_ducting"),
    "diagnose_satur": (".moist_thermo", "diagnose_satur"),
    "diagnose_screen_level": (".surface_layer", "diagnose_screen_level"),
    "diagnose_sea_fog": (".clouds_fog", "diagnose_sea_fog"),
    "diagnose_sea_roughness": (".surface_layer", "diagnose_sea_roughness"),
    "diagnose_sea_salt_emission": (".aerosol", "diagnose_sea_salt_emission"),
    "diagnose_simplified_updraft": (".convection", "diagnose_simplified_updraft"),
    "diagnose_spectral_gwd": (".gravity_wave", "diagnose_spectral_gwd"),
    "diagnose_spectral_gwd_simplified": (
        ".gravity_wave",
        "diagnose_spectral_gwd_simplified",
    ),
    "diagnose_sso_drag": (".gravity_wave", "diagnose_sso_drag"),
    "diagnose_sso_profile": (".gravity_wave", "diagnose_sso_profile"),
    "diagnose_sso_setup": (".gravity_wave", "diagnose_sso_setup"),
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
    {
        "_dispatch",
        "aerosol",
        "clouds_fog",
        "convection",
        "eddy_diffusivity",
        "gravity_wave",
        "moist_thermo",
        "pbl",
        "radiation_microphysics",
        "surface_layer",
    }
)

__all__ = sorted(_OBJECT_EXPORTS)

if TYPE_CHECKING:
    from .._vertical.constants import (
        ThermodynamicConstants as ThermodynamicConstants,
    )
    from .._vertical.hybrid_dynamics import (
        HybridDynamicsConstants as HybridDynamicsConstants,
        StreamingColumnTracerAccumulator as StreamingColumnTracerAccumulator,
        diagnose_geopotential_gradient as diagnose_geopotential_gradient,
        diagnose_gpcty as diagnose_gpcty,
        diagnose_gpgrgeo as diagnose_gpgrgeo,
        diagnose_gpgrp as diagnose_gpgrp,
        diagnose_gpgrxyb as diagnose_gpgrxyb,
        diagnose_gphpre_extended as diagnose_gphpre_extended,
        diagnose_gppwc as diagnose_gppwc,
        diagnose_gptco3 as diagnose_gptco3,
        diagnose_pressure_gradient_force as diagnose_pressure_gradient_force,
    )
    from ._dispatch import (
        physics_capabilities as physics_capabilities,
        preserve_coords as preserve_coords,
        run_column_streamed as run_column_streamed,
        run_pointwise_slabbed as run_pointwise_slabbed,
    )
    from .aerosol import (
        AERO_SPECIES_NAMES as AERO_SPECIES_NAMES,
        DUST_EMISSION_SCHEMES as DUST_EMISSION_SCHEMES,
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
        IcingConstants as IcingConstants,
        IcingConstantsLike as IcingConstantsLike,
        VisibilityThresholds as VisibilityThresholds,
        diagnose_cloud_base_and_levels as diagnose_cloud_base_and_levels,
        diagnose_cloud_cover as diagnose_cloud_cover,
        diagnose_icing as diagnose_icing,
        diagnose_precip_type as diagnose_precip_type,
        diagnose_sea_fog as diagnose_sea_fog,
        diagnose_visibility as diagnose_visibility,
        diagnose_visibility_with_aerosol_model as diagnose_visibility_with_aerosol_model,
    )
    from .eddy_diffusivity import (
        EddyDiffusivityConstants as EddyDiffusivityConstants,
        EddyDiffusivityConstantsLike as EddyDiffusivityConstantsLike,
        LowLevelEdrConfig as LowLevelEdrConfig,
        LowLevelEdrConfigLike as LowLevelEdrConfigLike,
        diagnose_eddy_diffusivity as diagnose_eddy_diffusivity,
        diagnose_low_level_edr as diagnose_low_level_edr,
    )
    from .convection import (
        CONVECTION_TYPE_CODES as CONVECTION_TYPE_CODES,
        LIGHTNING_MODES as LIGHTNING_MODES,
        LINOX_PROFILE_MODES as LINOX_PROFILE_MODES,
        NO_LEVEL_U32 as NO_LEVEL_U32,
        PBL_TYPE_CODES as PBL_TYPE_CODES,
        ConvectionConstants as ConvectionConstants,
        ConvectionDiagConfig as ConvectionDiagConfig,
        NjktLevels as NjktLevels,
        cell_area_km2 as cell_area_km2,
        compute_njkt_from_pressure as compute_njkt_from_pressure,
        diagnose_cape_cin as diagnose_cape_cin,
        diagnose_convective_ascent as diagnose_convective_ascent,
        diagnose_convective_base as diagnose_convective_base,
        diagnose_convective_cloud_diag as diagnose_convective_cloud_diag,
        diagnose_convective_downdraft as diagnose_convective_downdraft,
        diagnose_convective_env_init as diagnose_convective_env_init,
        diagnose_convective_lfs as diagnose_convective_lfs,
        diagnose_edmf_pbl as diagnose_edmf_pbl,
        diagnose_lightning as diagnose_lightning,
        diagnose_lightning_and_nox as diagnose_lightning_and_nox,
        diagnose_lightning_nox as diagnose_lightning_nox,
        diagnose_simplified_updraft as diagnose_simplified_updraft,
    )
    from .gravity_wave import (
        SPECTRAL_BINS_OPERATIONAL as SPECTRAL_BINS_OPERATIONAL,
        SPECTRAL_BINS_SIMPLIFIED as SPECTRAL_BINS_SIMPLIFIED,
        GravityWaveConfig as GravityWaveConfig,
        GravityWaveConstants as GravityWaveConstants,
        GwdLevels as GwdLevels,
        compute_gwd_levels_from_pressure as compute_gwd_levels_from_pressure,
        diagnose_spectral_gwd as diagnose_spectral_gwd,
        diagnose_spectral_gwd_simplified as diagnose_spectral_gwd_simplified,
        diagnose_sso_drag as diagnose_sso_drag,
        diagnose_sso_profile as diagnose_sso_profile,
        diagnose_sso_setup as diagnose_sso_setup,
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
    from .radiation_microphysics import (
        ICE_EFFECTIVE_RADIUS_SCHEMES as ICE_EFFECTIVE_RADIUS_SCHEMES,
        LIQUID_EFFECTIVE_RADIUS_SCHEMES as LIQUID_EFFECTIVE_RADIUS_SCHEMES,
        TEGEN_AEROSOL_TYPES as TEGEN_AEROSOL_TYPES,
        CdncActivationConstants as CdncActivationConstants,
        CdncActivationConstantsLike as CdncActivationConstantsLike,
        IceEffectiveRadiusConstants as IceEffectiveRadiusConstants,
        IceEffectiveRadiusConstantsLike as IceEffectiveRadiusConstantsLike,
        LiquidEffectiveRadiusConstants as LiquidEffectiveRadiusConstants,
        LiquidEffectiveRadiusConstantsLike as LiquidEffectiveRadiusConstantsLike,
        SolarZenithConstants as SolarZenithConstants,
        SolarZenithConstantsLike as SolarZenithConstantsLike,
        diagnose_cdnc_activation as diagnose_cdnc_activation,
        diagnose_cdnc_activation_climatology as diagnose_cdnc_activation_climatology,
        diagnose_cos_sza as diagnose_cos_sza,
        diagnose_ice_effective_radius as diagnose_ice_effective_radius,
        diagnose_liquid_effective_radius as diagnose_liquid_effective_radius,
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

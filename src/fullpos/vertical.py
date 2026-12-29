"""PEP 562 lazy public facade for ``fullpos.vertical``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "AdaptiveVerticalChunker": ("._vertical.streaming", "AdaptiveVerticalChunker"),
    "ApacheConfig": ("._vertical.config", "ApacheConfig"),
    "ApacheConfigLike": ("._vertical.config", "ApacheConfigLike"),
    "BunkersConfig": ("._vertical.config", "BunkersConfig"),
    "BunkersConfigLike": ("._vertical.config", "BunkersConfigLike"),
    "CapeBounds": ("._vertical.config", "CapeBounds"),
    "CapeConfig": ("._vertical.config", "CapeConfig"),
    "CapeConfigLike": ("._vertical.config", "CapeConfigLike"),
    "ChunkSeamState": ("._vertical.streaming", "ChunkSeamState"),
    "HybridDynamicsConstants": ("._vertical.hybrid_dynamics", "HybridDynamicsConstants"),
    "HydrostaticStreamState": ("._vertical.streaming", "HydrostaticStreamState"),
    "PpExtrapConfig": ("._vertical.config", "PpExtrapConfig"),
    "PpExtrapConfigLike": ("._vertical.config", "PpExtrapConfigLike"),
    "PpThpwConfig": ("._vertical.config", "PpThpwConfig"),
    "PpThpwConfigLike": ("._vertical.config", "PpThpwConfigLike"),
    "PtypeThresholds": ("._vertical.config", "PtypeThresholds"),
    "RemapModelLevelsOptions": ("._vertical.config", "RemapModelLevelsOptions"),
    "RemapModelLevelsOptionsLike": ("._vertical.config", "RemapModelLevelsOptionsLike"),
    "SUPPORTED_VERTICAL_TARGETS": ("._vertical.common", "SUPPORTED_VERTICAL_TARGETS"),
    "SemiLagrangian3DOptions": ("._vertical.config", "SemiLagrangian3DOptions"),
    "SemiLagrangian3DOptionsLike": ("._vertical.config", "SemiLagrangian3DOptionsLike"),
    "StreamingBudgetAccumulator": ("._vertical.streaming", "StreamingBudgetAccumulator"),
    "StreamingCapeCinAccumulator": ("._vertical.streaming", "StreamingCapeCinAccumulator"),
    "StreamingCloudBaseAccumulator": ("._vertical.streaming", "StreamingCloudBaseAccumulator"),
    "StreamingColumnCumsumAccumulator": (
        "._vertical.column_cumsum",
        "StreamingColumnCumsumAccumulator",
    ),
    "StreamingColumnIntegralAccumulator": ("._vertical.streaming", "StreamingColumnIntegralAccumulator"),
    "StreamingColumnTracerAccumulator": (
        "._vertical.hybrid_dynamics",
        "StreamingColumnTracerAccumulator",
    ),
    "StreamingConservativeRemapAccumulator": ("._vertical.streaming", "StreamingConservativeRemapAccumulator"),
    "StreamingFreezingLevelAccumulator": ("._vertical.streaming", "StreamingFreezingLevelAccumulator"),
    "StreamingMassStreamfunctionAccumulator": (
        "._vertical.mass_streamfunction",
        "StreamingMassStreamfunctionAccumulator",
    ),
    "StreamingMemoryEstimate": ("._vertical.streaming", "StreamingMemoryEstimate"),
    "StreamingOceanVerticalAccumulator": ("._vertical.streaming", "StreamingOceanVerticalAccumulator"),
    "StreamingPrecipitationTypeAccumulator": ("._vertical.streaming", "StreamingPrecipitationTypeAccumulator"),
    "StreamingSrhAccumulator": ("._vertical.streaming", "StreamingSrhAccumulator"),
    "StreamingTropopauseAccumulator": ("._vertical.streaming", "StreamingTropopauseAccumulator"),
    "StreamingVerticalInterpAccumulator": ("._vertical.streaming", "StreamingVerticalInterpAccumulator"),
    "StreamingVerticalVelocityAccumulator": (
        "._vertical.vertical_velocity",
        "StreamingVerticalVelocityAccumulator",
    ),
    "StreamingWindGustAccumulator": ("._vertical.streaming", "StreamingWindGustAccumulator"),
    "ThermodynamicConstants": ("._vertical.constants", "ThermodynamicConstants"),
    "TropopauseConfig": ("._vertical.config", "TropopauseConfig"),
    "VfeConfig": ("._vertical.vfe", "VfeConfig"),
    "VfeConfigLike": ("._vertical.vfe", "VfeConfigLike"),
    "WindGustConfig": ("._vertical.config", "WindGustConfig"),
    "WindGustConfigLike": ("._vertical.config", "WindGustConfigLike"),
    "WindGustInputs": ("._vertical.config", "WindGustInputs"),
    "WindGustInputsLike": ("._vertical.config", "WindGustInputsLike"),
    "adjust_vertical_chunk_levels": ("._vertical.streaming", "adjust_vertical_chunk_levels"),
    "apache_pressure_interpolate": ("._vertical.remap_927", "apache_pressure_interpolate"),
    "apply_qm_limiter": ("._vertical.sl3d", "apply_qm_limiter"),
    "cap_saturation_humidity": ("._vertical.thermodynamics", "cap_saturation_humidity"),
    "column_cumsum": ("._vertical.column_cumsum", "column_cumsum"),
    "column_integral": ("._vertical.column_integral", "column_integral"),
    "coerce_vfe_config": ("._vertical.vfe", "coerce_vfe_config"),
    "convert_virtual_temperature": ("._vertical.thermodynamics", "convert_virtual_temperature"),
    "diagnose_cape_cin": ("._vertical.thermodynamics", "diagnose_cape_cin"),
    "diagnose_cloud_base": ("._vertical.weather", "diagnose_cloud_base"),
    "diagnose_column_energy": ("._vertical.column_integral", "diagnose_column_energy"),
    "diagnose_continuity_vertical_velocity": (
        "._vertical.hybrid_dynamics",
        "diagnose_continuity_vertical_velocity",
    ),
    "diagnose_cumulative_column_tracer_mass": (
        "._vertical.hybrid_dynamics",
        "diagnose_cumulative_column_tracer_mass",
    ),
    "diagnose_equivalent_potential_temperature": (
        "._vertical.thermodynamics",
        "diagnose_equivalent_potential_temperature",
    ),
    "diagnose_freezing_level": ("._vertical.weather", "diagnose_freezing_level"),
    "diagnose_geopotential": ("._vertical.diagnostics", "diagnose_geopotential"),
    "diagnose_geopotential_gradient": (
        "._vertical.hybrid_dynamics",
        "diagnose_geopotential_gradient",
    ),
    "diagnose_hybrid_geopotential_gradient": (
        "._vertical.hybrid_dynamics",
        "diagnose_hybrid_geopotential_gradient",
    ),
    "diagnose_hybrid_level_pressures": (
        "._vertical.hybrid_dynamics",
        "diagnose_hybrid_level_pressures",
    ),
    "diagnose_hybrid_pressure_gradient_factors": (
        "._vertical.hybrid_dynamics",
        "diagnose_hybrid_pressure_gradient_factors",
    ),
    "diagnose_hybrid_pressure_gradient_force": (
        "._vertical.hybrid_dynamics",
        "diagnose_hybrid_pressure_gradient_force",
    ),
    "diagnose_isobaric_equivalent_temperature": (
        "._vertical.thermodynamics",
        "diagnose_isobaric_equivalent_temperature",
    ),
    "diagnose_ivt": ("._vertical.column_integral", "diagnose_ivt"),
    "diagnose_msl": ("._vertical.diagnostics", "diagnose_msl"),
    "diagnose_potential_vorticity": ("._vertical.diagnostics", "diagnose_potential_vorticity"),
    "diagnose_precipitation_type": ("._vertical.weather", "diagnose_precipitation_type"),
    "diagnose_pressure_gradient_force": (
        "._vertical.hybrid_dynamics",
        "diagnose_pressure_gradient_force",
    ),
    "diagnose_relative_humidity": ("._vertical.diagnostics", "diagnose_relative_humidity"),
    "diagnose_srh": ("._vertical.thermodynamics", "diagnose_srh"),
    "diagnose_tcwv": ("._vertical.column_integral", "diagnose_tcwv"),
    "diagnose_total_column_tracer_mass": (
        "._vertical.hybrid_dynamics",
        "diagnose_total_column_tracer_mass",
    ),
    "diagnose_tropopause": ("._vertical.thermodynamics", "diagnose_tropopause"),
    "diagnose_vertical_velocity": ("._vertical.thermodynamics", "diagnose_vertical_velocity"),
    "diagnose_wet_bulb_potential_temperature": (
        "._vertical.thermodynamics",
        "diagnose_wet_bulb_potential_temperature",
    ),
    "diagnose_wind_gust": ("._vertical.weather", "diagnose_wind_gust"),
    "finalize_budget": ("._vertical.streaming", "finalize_budget"),
    "find_standard_pressure_level": ("._vertical.thermodynamics", "find_standard_pressure_level"),
    "interpolate_3d_points": ("._vertical.sl3d", "interpolate_3d_points"),
    "interpolate_pressure_2d": ("._vertical.thermodynamics", "interpolate_pressure_2d"),
    "mass_streamfunction": ("._vertical.mass_streamfunction", "mass_streamfunction"),
    "ocean_potential_density": (".ocean", "ocean_potential_density"),
    "ocean_vertical_interpolate": (".ocean", "ocean_vertical_interpolate"),
    "plan_vertical_chunk_levels": ("._vertical.streaming", "plan_vertical_chunk_levels"),
    "pressure_half_levels_from_centers": ("._vertical.conservative", "pressure_half_levels_from_centers"),
    "remap_model_levels_3d": ("._vertical.remap_927", "remap_model_levels_3d"),
    "sample_trajectories": ("._vertical.sl3d", "sample_trajectories"),
    "vertical_capabilities": ("._vertical.api", "vertical_capabilities"),
    "vertical_conservative_remap": ("._vertical.conservative", "vertical_conservative_remap"),
    "vertical_finite_element_derivative": ("._vertical.vfe", "vertical_finite_element_derivative"),
    "vertical_finite_element_integral": ("._vertical.vfe", "vertical_finite_element_integral"),
    "vertical_interpolate": ("._vertical.api", "vertical_interpolate"),
    "vertical_velocity": ("._vertical.vertical_velocity", "vertical_velocity"),
}

_LEGACY_ALIASES: dict[str, tuple[str, str]] = {
    "ctvtot": ("._vertical.thermodynamics", "ctvtot"),
    "diagnose_gpcty": ("._vertical.hybrid_dynamics", "diagnose_gpcty"),
    "diagnose_gpgrgeo": ("._vertical.hybrid_dynamics", "diagnose_gpgrgeo"),
    "diagnose_gpgrp": ("._vertical.hybrid_dynamics", "diagnose_gpgrp"),
    "diagnose_gpgrxyb": ("._vertical.hybrid_dynamics", "diagnose_gpgrxyb"),
    "diagnose_gphpre_extended": ("._vertical.hybrid_dynamics", "diagnose_gphpre_extended"),
    "diagnose_gppwc": ("._vertical.hybrid_dynamics", "diagnose_gppwc"),
    "diagnose_gptco3": ("._vertical.hybrid_dynamics", "diagnose_gptco3"),
    "diagnose_seapre": ("._vertical.thermodynamics", "diagnose_seapre"),
    "gpept": ("._vertical.thermodynamics", "gpept"),
    "gpiet": ("._vertical.thermodynamics", "gpiet"),
    "pressure_pp2dint": ("._vertical.thermodynamics", "pressure_pp2dint"),
    "verderfe": ("._vertical.vfe", "verderfe"),
    "verints": ("._vertical.vfe", "verints"),
}
_LEGACY_CACHE: dict[str, Any] = {}

__all__ = sorted(_OBJECT_EXPORTS)

if TYPE_CHECKING:
    from ._vertical.api import (
        vertical_capabilities as vertical_capabilities,
        vertical_interpolate as vertical_interpolate,
    )
    from ._vertical.column_cumsum import (
        StreamingColumnCumsumAccumulator as StreamingColumnCumsumAccumulator,
        column_cumsum as column_cumsum,
    )
    from ._vertical.column_integral import (
        column_integral as column_integral,
        diagnose_column_energy as diagnose_column_energy,
        diagnose_ivt as diagnose_ivt,
        diagnose_tcwv as diagnose_tcwv,
    )
    from ._vertical.mass_streamfunction import (
        StreamingMassStreamfunctionAccumulator as StreamingMassStreamfunctionAccumulator,
        mass_streamfunction as mass_streamfunction,
    )
    from ._vertical.vertical_velocity import (
        StreamingVerticalVelocityAccumulator as StreamingVerticalVelocityAccumulator,
        vertical_velocity as vertical_velocity,
    )
    from ._vertical.vfe import (
        VfeConfig as VfeConfig,
        VfeConfigLike as VfeConfigLike,
        coerce_vfe_config as coerce_vfe_config,
        vertical_finite_element_derivative as vertical_finite_element_derivative,
        vertical_finite_element_integral as vertical_finite_element_integral,
    )
    from ._vertical.common import (
        SUPPORTED_VERTICAL_TARGETS as SUPPORTED_VERTICAL_TARGETS,
    )
    from ._vertical.config import (
        ApacheConfig as ApacheConfig,
        ApacheConfigLike as ApacheConfigLike,
        BunkersConfig as BunkersConfig,
        BunkersConfigLike as BunkersConfigLike,
        CapeBounds as CapeBounds,
        CapeConfig as CapeConfig,
        CapeConfigLike as CapeConfigLike,
        PpExtrapConfig as PpExtrapConfig,
        PpExtrapConfigLike as PpExtrapConfigLike,
        PpThpwConfig as PpThpwConfig,
        PpThpwConfigLike as PpThpwConfigLike,
        PtypeThresholds as PtypeThresholds,
        RemapModelLevelsOptions as RemapModelLevelsOptions,
        RemapModelLevelsOptionsLike as RemapModelLevelsOptionsLike,
        SemiLagrangian3DOptions as SemiLagrangian3DOptions,
        SemiLagrangian3DOptionsLike as SemiLagrangian3DOptionsLike,
        TropopauseConfig as TropopauseConfig,
        WindGustConfig as WindGustConfig,
        WindGustConfigLike as WindGustConfigLike,
        WindGustInputs as WindGustInputs,
        WindGustInputsLike as WindGustInputsLike,
    )
    from ._vertical.constants import (
        ThermodynamicConstants as ThermodynamicConstants,
    )
    from ._vertical.conservative import (
        pressure_half_levels_from_centers as pressure_half_levels_from_centers,
        vertical_conservative_remap as vertical_conservative_remap,
    )
    from ._vertical.diagnostics import (
        diagnose_geopotential as diagnose_geopotential,
        diagnose_msl as diagnose_msl,
        diagnose_potential_vorticity as diagnose_potential_vorticity,
        diagnose_relative_humidity as diagnose_relative_humidity,
    )
    from ._vertical.hybrid_dynamics import (
        HybridDynamicsConstants as HybridDynamicsConstants,
        StreamingColumnTracerAccumulator as StreamingColumnTracerAccumulator,
        diagnose_continuity_vertical_velocity as diagnose_continuity_vertical_velocity,
        diagnose_cumulative_column_tracer_mass as diagnose_cumulative_column_tracer_mass,
        diagnose_geopotential_gradient as diagnose_geopotential_gradient,
        diagnose_hybrid_geopotential_gradient as diagnose_hybrid_geopotential_gradient,
        diagnose_hybrid_level_pressures as diagnose_hybrid_level_pressures,
        diagnose_hybrid_pressure_gradient_factors as diagnose_hybrid_pressure_gradient_factors,
        diagnose_hybrid_pressure_gradient_force as diagnose_hybrid_pressure_gradient_force,
        diagnose_pressure_gradient_force as diagnose_pressure_gradient_force,
        diagnose_total_column_tracer_mass as diagnose_total_column_tracer_mass,
    )
    from ._vertical.remap_927 import (
        apache_pressure_interpolate as apache_pressure_interpolate,
        remap_model_levels_3d as remap_model_levels_3d,
    )
    from ._vertical.sl3d import (
        apply_qm_limiter as apply_qm_limiter,
        interpolate_3d_points as interpolate_3d_points,
        sample_trajectories as sample_trajectories,
    )
    from ._vertical.streaming import (
        AdaptiveVerticalChunker as AdaptiveVerticalChunker,
        ChunkSeamState as ChunkSeamState,
        HydrostaticStreamState as HydrostaticStreamState,
        StreamingBudgetAccumulator as StreamingBudgetAccumulator,
        StreamingCapeCinAccumulator as StreamingCapeCinAccumulator,
        StreamingCloudBaseAccumulator as StreamingCloudBaseAccumulator,
        StreamingColumnIntegralAccumulator as StreamingColumnIntegralAccumulator,
        StreamingConservativeRemapAccumulator as StreamingConservativeRemapAccumulator,
        StreamingFreezingLevelAccumulator as StreamingFreezingLevelAccumulator,
        StreamingMemoryEstimate as StreamingMemoryEstimate,
        StreamingOceanVerticalAccumulator as StreamingOceanVerticalAccumulator,
        StreamingPrecipitationTypeAccumulator as StreamingPrecipitationTypeAccumulator,
        StreamingSrhAccumulator as StreamingSrhAccumulator,
        StreamingTropopauseAccumulator as StreamingTropopauseAccumulator,
        StreamingVerticalInterpAccumulator as StreamingVerticalInterpAccumulator,
        StreamingWindGustAccumulator as StreamingWindGustAccumulator,
        adjust_vertical_chunk_levels as adjust_vertical_chunk_levels,
        finalize_budget as finalize_budget,
        plan_vertical_chunk_levels as plan_vertical_chunk_levels,
    )
    from ._vertical.thermodynamics import (
        cap_saturation_humidity as cap_saturation_humidity,
        convert_virtual_temperature as convert_virtual_temperature,
        diagnose_cape_cin as diagnose_cape_cin,
        diagnose_equivalent_potential_temperature as diagnose_equivalent_potential_temperature,
        diagnose_isobaric_equivalent_temperature as diagnose_isobaric_equivalent_temperature,
        diagnose_srh as diagnose_srh,
        diagnose_tropopause as diagnose_tropopause,
        diagnose_vertical_velocity as diagnose_vertical_velocity,
        diagnose_wet_bulb_potential_temperature as diagnose_wet_bulb_potential_temperature,
        find_standard_pressure_level as find_standard_pressure_level,
        interpolate_pressure_2d as interpolate_pressure_2d,
    )
    from ._vertical.weather import (
        diagnose_cloud_base as diagnose_cloud_base,
        diagnose_freezing_level as diagnose_freezing_level,
        diagnose_precipitation_type as diagnose_precipitation_type,
        diagnose_wind_gust as diagnose_wind_gust,
    )
    from .ocean import (
        ocean_potential_density as ocean_potential_density,
        ocean_vertical_interpolate as ocean_vertical_interpolate,
    )


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __package__), attr_name)
        globals()[name] = value
        return value
    legacy_target = _LEGACY_ALIASES.get(name)
    if legacy_target is not None:
        if name not in _LEGACY_CACHE:
            mod_rel, attr_name = legacy_target
            _LEGACY_CACHE[name] = getattr(import_module(mod_rel, __package__), attr_name)
        return _LEGACY_CACHE[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

"""PEP 562 lazy internal subpackage for ``fullpos._vertical``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "AdaptiveVerticalChunker": (".streaming", "AdaptiveVerticalChunker"),
    "ApacheConfig": (".config", "ApacheConfig"),
    "ApacheConfigLike": (".config", "ApacheConfigLike"),
    "BunkersConfig": (".config", "BunkersConfig"),
    "BunkersConfigLike": (".config", "BunkersConfigLike"),
    "CapeBounds": (".config", "CapeBounds"),
    "CapeConfig": (".config", "CapeConfig"),
    "CapeConfigLike": (".config", "CapeConfigLike"),
    "ChunkSeamState": (".streaming", "ChunkSeamState"),
    "HybridDynamicsConstants": (".hybrid_dynamics", "HybridDynamicsConstants"),
    "HydrostaticStreamState": (".streaming", "HydrostaticStreamState"),
    "PotentialVorticityDiagnostic": (".diagnostics", "PotentialVorticityDiagnostic"),
    "PpExtrapConfig": (".config", "PpExtrapConfig"),
    "PpExtrapConfigLike": (".config", "PpExtrapConfigLike"),
    "PpThpwConfig": (".config", "PpThpwConfig"),
    "PpThpwConfigLike": (".config", "PpThpwConfigLike"),
    "PtypeThresholds": (".config", "PtypeThresholds"),
    "RemapModelLevelsOptions": (".config", "RemapModelLevelsOptions"),
    "RemapModelLevelsOptionsLike": (".config", "RemapModelLevelsOptionsLike"),
    "SUPPORTED_VERTICAL_TARGETS": (".common", "SUPPORTED_VERTICAL_TARGETS"),
    "SemiLagrangian3DOptions": (".config", "SemiLagrangian3DOptions"),
    "SemiLagrangian3DOptionsLike": (".config", "SemiLagrangian3DOptionsLike"),
    "StreamingBudgetAccumulator": (".streaming", "StreamingBudgetAccumulator"),
    "StreamingCapeCinAccumulator": (".streaming", "StreamingCapeCinAccumulator"),
    "StreamingCloudBaseAccumulator": (".streaming", "StreamingCloudBaseAccumulator"),
    "StreamingColumnCumsumAccumulator": (
        ".column_cumsum",
        "StreamingColumnCumsumAccumulator",
    ),
    "StreamingColumnIntegralAccumulator": (".streaming", "StreamingColumnIntegralAccumulator"),
    "StreamingColumnTracerAccumulator": (
        ".hybrid_dynamics",
        "StreamingColumnTracerAccumulator",
    ),
    "StreamingConservativeRemapAccumulator": (".streaming", "StreamingConservativeRemapAccumulator"),
    "StreamingFreezingLevelAccumulator": (".streaming", "StreamingFreezingLevelAccumulator"),
    "StreamingMassStreamfunctionAccumulator": (
        ".mass_streamfunction",
        "StreamingMassStreamfunctionAccumulator",
    ),
    "StreamingMemoryEstimate": (".streaming", "StreamingMemoryEstimate"),
    "StreamingOceanVerticalAccumulator": (".streaming", "StreamingOceanVerticalAccumulator"),
    "StreamingPrecipitationTypeAccumulator": (".streaming", "StreamingPrecipitationTypeAccumulator"),
    "StreamingSrhAccumulator": (".streaming", "StreamingSrhAccumulator"),
    "StreamingTropopauseAccumulator": (".streaming", "StreamingTropopauseAccumulator"),
    "StreamingVerticalInterpAccumulator": (".streaming", "StreamingVerticalInterpAccumulator"),
    "StreamingVerticalVelocityAccumulator": (
        ".vertical_velocity",
        "StreamingVerticalVelocityAccumulator",
    ),
    "StreamingWindGustAccumulator": (".streaming", "StreamingWindGustAccumulator"),
    "ThermodynamicConstants": (".constants", "ThermodynamicConstants"),
    "TropopauseConfig": (".config", "TropopauseConfig"),
    "VfeConfig": (".vfe", "VfeConfig"),
    "VfeConfigLike": (".vfe", "VfeConfigLike"),
    "WindGustConfig": (".config", "WindGustConfig"),
    "WindGustConfigLike": (".config", "WindGustConfigLike"),
    "WindGustInputs": (".config", "WindGustInputs"),
    "WindGustInputsLike": (".config", "WindGustInputsLike"),
    "adjust_vertical_chunk_levels": (".streaming", "adjust_vertical_chunk_levels"),
    "apache_pressure_interpolate": (".remap_927", "apache_pressure_interpolate"),
    "apply_qm_limiter": (".sl3d", "apply_qm_limiter"),
    "cap_saturation_humidity": (".thermodynamics", "cap_saturation_humidity"),
    "column_cumsum": (".column_cumsum", "column_cumsum"),
    "column_integral": (".column_integral", "column_integral"),
    "coerce_vfe_config": (".vfe", "coerce_vfe_config"),
    "convert_virtual_temperature": (".thermodynamics", "convert_virtual_temperature"),
    "diagnose_cape_cin": (".thermodynamics", "diagnose_cape_cin"),
    "diagnose_cloud_base": (".weather", "diagnose_cloud_base"),
    "diagnose_column_energy": (".column_integral", "diagnose_column_energy"),
    "diagnose_continuity_vertical_velocity": (
        ".hybrid_dynamics",
        "diagnose_continuity_vertical_velocity",
    ),
    "diagnose_cumulative_column_tracer_mass": (
        ".hybrid_dynamics",
        "diagnose_cumulative_column_tracer_mass",
    ),
    "diagnose_equivalent_potential_temperature": (
        ".thermodynamics",
        "diagnose_equivalent_potential_temperature",
    ),
    "diagnose_freezing_level": (".weather", "diagnose_freezing_level"),
    "diagnose_geopotential": (".diagnostics", "diagnose_geopotential"),
    "diagnose_geopotential_gradient": (
        ".hybrid_dynamics",
        "diagnose_geopotential_gradient",
    ),
    "diagnose_hybrid_geopotential_gradient": (
        ".hybrid_dynamics",
        "diagnose_hybrid_geopotential_gradient",
    ),
    "diagnose_hybrid_level_pressures": (
        ".hybrid_dynamics",
        "diagnose_hybrid_level_pressures",
    ),
    "diagnose_hybrid_pressure_gradient_factors": (
        ".hybrid_dynamics",
        "diagnose_hybrid_pressure_gradient_factors",
    ),
    "diagnose_hybrid_pressure_gradient_force": (
        ".hybrid_dynamics",
        "diagnose_hybrid_pressure_gradient_force",
    ),
    "diagnose_isobaric_equivalent_temperature": (
        ".thermodynamics",
        "diagnose_isobaric_equivalent_temperature",
    ),
    "diagnose_ivt": (".column_integral", "diagnose_ivt"),
    "diagnose_msl": (".diagnostics", "diagnose_msl"),
    "diagnose_potential_vorticity": (".diagnostics", "diagnose_potential_vorticity"),
    "diagnose_precipitation_type": (".weather", "diagnose_precipitation_type"),
    "diagnose_pressure_gradient_force": (
        ".hybrid_dynamics",
        "diagnose_pressure_gradient_force",
    ),
    "diagnose_relative_humidity": (".diagnostics", "diagnose_relative_humidity"),
    "diagnose_srh": (".thermodynamics", "diagnose_srh"),
    "diagnose_tcwv": (".column_integral", "diagnose_tcwv"),
    "diagnose_total_column_tracer_mass": (
        ".hybrid_dynamics",
        "diagnose_total_column_tracer_mass",
    ),
    "diagnose_tropopause": (".thermodynamics", "diagnose_tropopause"),
    "diagnose_vertical_velocity": (".thermodynamics", "diagnose_vertical_velocity"),
    "diagnose_wet_bulb_potential_temperature": (
        ".thermodynamics",
        "diagnose_wet_bulb_potential_temperature",
    ),
    "diagnose_wind_gust": (".weather", "diagnose_wind_gust"),
    "dispatch_vertical_interpolate": (".pos", "dispatch_vertical_interpolate"),
    "finalize_budget": (".streaming", "finalize_budget"),
    "find_standard_pressure_level": (".thermodynamics", "find_standard_pressure_level"),
    "get_vertical_target_plan": (".pos", "get_vertical_target_plan"),
    "interpolate_3d_points": (".sl3d", "interpolate_3d_points"),
    "interpolate_pressure_2d": (".thermodynamics", "interpolate_pressure_2d"),
    "iter_vertical_target_plans": (".pos", "iter_vertical_target_plans"),
    "mass_streamfunction": (".mass_streamfunction", "mass_streamfunction"),
    "plan_vertical_chunk_levels": (".streaming", "plan_vertical_chunk_levels"),
    "pressure_half_levels_from_centers": (".conservative", "pressure_half_levels_from_centers"),
    "remap_model_levels_3d": (".remap_927", "remap_model_levels_3d"),
    "sample_trajectories": (".sl3d", "sample_trajectories"),
    "vertical_capabilities": (".api", "vertical_capabilities"),
    "vertical_conservative_remap": (".conservative", "vertical_conservative_remap"),
    "vertical_finite_element_derivative": (".vfe", "vertical_finite_element_derivative"),
    "vertical_finite_element_integral": (".vfe", "vertical_finite_element_integral"),
    "vertical_interpolate": (".api", "vertical_interpolate"),
    "vertical_velocity": (".vertical_velocity", "vertical_velocity"),
}

_LEGACY_ALIASES: dict[str, tuple[str, str]] = {
    "ctvtot": (".thermodynamics", "ctvtot"),
    "diagnose_gpcty": (".hybrid_dynamics", "diagnose_gpcty"),
    "diagnose_gpgrgeo": (".hybrid_dynamics", "diagnose_gpgrgeo"),
    "diagnose_gpgrp": (".hybrid_dynamics", "diagnose_gpgrp"),
    "diagnose_gpgrxyb": (".hybrid_dynamics", "diagnose_gpgrxyb"),
    "diagnose_gphpre_extended": (".hybrid_dynamics", "diagnose_gphpre_extended"),
    "diagnose_gppwc": (".hybrid_dynamics", "diagnose_gppwc"),
    "diagnose_gptco3": (".hybrid_dynamics", "diagnose_gptco3"),
    "diagnose_seapre": (".thermodynamics", "diagnose_seapre"),
    "gpept": (".thermodynamics", "gpept"),
    "gpiet": (".thermodynamics", "gpiet"),
    "pressure_pp2dint": (".thermodynamics", "pressure_pp2dint"),
    "verderfe": (".vfe", "verderfe"),
    "verints": (".vfe", "verints"),
}
_LEGACY_CACHE: dict[str, Any] = {}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "api",
        "column_cumsum",
        "column_integral",
        "common",
        "config",
        "conservative",
        "constants",
        "diagnostics",
        "eta",
        "height",
        "hybrid_dynamics",
        "mass_streamfunction",
        "model_level",
        "pos",
        "potential_temperature",
        "potential_vorticity",
        "pressure",
        "remap_927",
        "sl3d",
        "streaming",
        "temperature",
        "thermodynamics",
        "validation",
        "vertical_velocity",
        "vfe",
        "weather",
    }
)

__all__ = sorted(_OBJECT_EXPORTS)

if TYPE_CHECKING:
    from . import (
        api as api,
        column_cumsum as column_cumsum_mod,
        common as common,
        config as config,
        conservative as conservative,
        constants as constants,
        diagnostics as diagnostics,
        eta as eta,
        height as height,
        hybrid_dynamics as hybrid_dynamics,
        mass_streamfunction as mass_streamfunction_mod,
        model_level as model_level,
        pos as pos,
        potential_temperature as potential_temperature,
        potential_vorticity as potential_vorticity,
        pressure as pressure,
        remap_927 as remap_927,
        sl3d as sl3d,
        streaming as streaming,
        temperature as temperature,
        thermodynamics as thermodynamics,
        validation as validation,
        vertical_velocity as vertical_velocity_mod,
        vfe as vfe_mod,
        weather as weather,
    )
    from .api import (
        vertical_capabilities as vertical_capabilities,
        vertical_interpolate as vertical_interpolate,
    )
    from .column_cumsum import (
        StreamingColumnCumsumAccumulator as StreamingColumnCumsumAccumulator,
        column_cumsum as column_cumsum,
    )
    from .column_integral import (
        column_integral as column_integral,
        diagnose_column_energy as diagnose_column_energy,
        diagnose_ivt as diagnose_ivt,
        diagnose_tcwv as diagnose_tcwv,
    )
    from .mass_streamfunction import (
        StreamingMassStreamfunctionAccumulator as StreamingMassStreamfunctionAccumulator,
        mass_streamfunction as mass_streamfunction,
    )
    from .vertical_velocity import (
        StreamingVerticalVelocityAccumulator as StreamingVerticalVelocityAccumulator,
        vertical_velocity as vertical_velocity,
    )
    from .vfe import (
        VfeConfig as VfeConfig,
        VfeConfigLike as VfeConfigLike,
        coerce_vfe_config as coerce_vfe_config,
        vertical_finite_element_derivative as vertical_finite_element_derivative,
        vertical_finite_element_integral as vertical_finite_element_integral,
    )
    from .common import (
        SUPPORTED_VERTICAL_TARGETS as SUPPORTED_VERTICAL_TARGETS,
    )
    from .config import (
        ApacheConfig as ApacheConfig,
        ApacheConfigLike as ApacheConfigLike,
        CapeBounds as CapeBounds,
        CapeConfig as CapeConfig,
        CapeConfigLike as CapeConfigLike,
        BunkersConfig as BunkersConfig,
        BunkersConfigLike as BunkersConfigLike,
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
    from .constants import (
        ThermodynamicConstants as ThermodynamicConstants,
    )
    from .conservative import (
        pressure_half_levels_from_centers as pressure_half_levels_from_centers,
        vertical_conservative_remap as vertical_conservative_remap,
    )
    from .diagnostics import (
        PotentialVorticityDiagnostic as PotentialVorticityDiagnostic,
        diagnose_geopotential as diagnose_geopotential,
        diagnose_msl as diagnose_msl,
        diagnose_potential_vorticity as diagnose_potential_vorticity,
        diagnose_relative_humidity as diagnose_relative_humidity,
    )
    from .hybrid_dynamics import (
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
    from .pos import (
        dispatch_vertical_interpolate as dispatch_vertical_interpolate,
        get_vertical_target_plan as get_vertical_target_plan,
        iter_vertical_target_plans as iter_vertical_target_plans,
    )
    from .remap_927 import (
        apache_pressure_interpolate as apache_pressure_interpolate,
        remap_model_levels_3d as remap_model_levels_3d,
    )
    from .sl3d import (
        apply_qm_limiter as apply_qm_limiter,
        interpolate_3d_points as interpolate_3d_points,
        sample_trajectories as sample_trajectories,
    )
    from .streaming import (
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
    from .thermodynamics import (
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
    from .weather import (
        diagnose_cloud_base as diagnose_cloud_base,
        diagnose_freezing_level as diagnose_freezing_level,
        diagnose_precipitation_type as diagnose_precipitation_type,
        diagnose_wind_gust as diagnose_wind_gust,
    )


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __name__), attr_name)
        globals()[name] = value
        return value
    legacy_target = _LEGACY_ALIASES.get(name)
    if legacy_target is not None:
        if name not in _LEGACY_CACHE:
            mod_rel, attr_name = legacy_target
            _LEGACY_CACHE[name] = getattr(import_module(mod_rel, __name__), attr_name)
        return _LEGACY_CACHE[name]
    if name in _LAZY_SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))

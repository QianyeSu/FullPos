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
    "SUPPORTED_VERTICAL_TARGETS": (".common", "SUPPORTED_VERTICAL_TARGETS"),
    "StreamingBudgetAccumulator": (".streaming", "StreamingBudgetAccumulator"),
    "StreamingCapeCinAccumulator": (".streaming", "StreamingCapeCinAccumulator"),
    "StreamingCloudBaseAccumulator": (".streaming", "StreamingCloudBaseAccumulator"),
    "StreamingColumnCumsumAccumulator": (
        ".column_cumsum",
        "StreamingColumnCumsumAccumulator",
    ),
    "StreamingColumnIntegralAccumulator": (
        ".streaming",
        "StreamingColumnIntegralAccumulator",
    ),
    "StreamingColumnTracerAccumulator": (
        ".hybrid_dynamics",
        "StreamingColumnTracerAccumulator",
    ),
    "StreamingConservativeRemapAccumulator": (
        ".streaming",
        "StreamingConservativeRemapAccumulator",
    ),
    "StreamingFreezingLevelAccumulator": (
        ".streaming",
        "StreamingFreezingLevelAccumulator",
    ),
    "StreamingMassStreamfunctionAccumulator": (
        ".mass_streamfunction",
        "StreamingMassStreamfunctionAccumulator",
    ),
    "StreamingMemoryEstimate": (".streaming", "StreamingMemoryEstimate"),
    "StreamingOceanVerticalAccumulator": (
        ".streaming",
        "StreamingOceanVerticalAccumulator",
    ),
    "StreamingPrecipitationTypeAccumulator": (
        ".streaming",
        "StreamingPrecipitationTypeAccumulator",
    ),
    "StreamingSrhAccumulator": (".streaming", "StreamingSrhAccumulator"),
    "StreamingTropopauseAccumulator": (".streaming", "StreamingTropopauseAccumulator"),
    "StreamingVerticalInterpAccumulator": (
        ".streaming",
        "StreamingVerticalInterpAccumulator",
    ),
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
    "adjust_vertical_chunk_levels": (".streaming", "adjust_vertical_chunk_levels"),
    "apache_pressure_interpolate": (".remap_927", "apache_pressure_interpolate"),
    "apply_qm_limiter": (".sl3d", "apply_qm_limiter"),
    "cap_saturation_humidity": (".thermodynamics", "cap_saturation_humidity"),
    "column_cumsum": (".column_cumsum", "column_cumsum"),
    "column_integral": (".column_integral", "column_integral"),
    "coerce_vfe_config": (".vfe", "coerce_vfe_config"),
    "ctvtot": (".thermodynamics", "ctvtot"),
    "diagnose_cape_cin": (".thermodynamics", "diagnose_cape_cin"),
    "diagnose_cloud_base": (".weather", "diagnose_cloud_base"),
    "diagnose_column_energy": (".column_integral", "diagnose_column_energy"),
    "diagnose_freezing_level": (".weather", "diagnose_freezing_level"),
    "diagnose_geopotential": (".diagnostics", "diagnose_geopotential"),
    "diagnose_geopotential_gradient": (
        ".hybrid_dynamics",
        "diagnose_geopotential_gradient",
    ),
    "diagnose_gpcty": (".hybrid_dynamics", "diagnose_gpcty"),
    "diagnose_gpgrgeo": (".hybrid_dynamics", "diagnose_gpgrgeo"),
    "diagnose_gpgrp": (".hybrid_dynamics", "diagnose_gpgrp"),
    "diagnose_gpgrxyb": (".hybrid_dynamics", "diagnose_gpgrxyb"),
    "diagnose_gphpre_extended": (".hybrid_dynamics", "diagnose_gphpre_extended"),
    "diagnose_gppwc": (".hybrid_dynamics", "diagnose_gppwc"),
    "diagnose_gptco3": (".hybrid_dynamics", "diagnose_gptco3"),
    "diagnose_ivt": (".column_integral", "diagnose_ivt"),
    "diagnose_msl": (".diagnostics", "diagnose_msl"),
    "diagnose_potential_vorticity": (".diagnostics", "diagnose_potential_vorticity"),
    "diagnose_precipitation_type": (".weather", "diagnose_precipitation_type"),
    "diagnose_pressure_gradient_force": (
        ".hybrid_dynamics",
        "diagnose_pressure_gradient_force",
    ),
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
    "finalize_budget": (".streaming", "finalize_budget"),
    "get_vertical_target_plan": (".pos", "get_vertical_target_plan"),
    "gpept": (".thermodynamics", "gpept"),
    "gpiet": (".thermodynamics", "gpiet"),
    "interpolate_3d_points": (".sl3d", "interpolate_3d_points"),
    "iter_vertical_target_plans": (".pos", "iter_vertical_target_plans"),
    "mass_streamfunction": (".mass_streamfunction", "mass_streamfunction"),
    "plan_vertical_chunk_levels": (".streaming", "plan_vertical_chunk_levels"),
    "pressure_half_levels_from_centers": (
        ".conservative",
        "pressure_half_levels_from_centers",
    ),
    "pressure_pp2dint": (".thermodynamics", "pressure_pp2dint"),
    "remap_model_levels_3d": (".remap_927", "remap_model_levels_3d"),
    "sample_trajectories": (".sl3d", "sample_trajectories"),
    "vertical_capabilities": (".api", "vertical_capabilities"),
    "vertical_conservative_remap": (".conservative", "vertical_conservative_remap"),
    "vertical_interpolate": (".api", "vertical_interpolate"),
    "vertical_velocity": (".vertical_velocity", "vertical_velocity"),
    "verderfe": (".vfe", "verderfe"),
    "verints": (".vfe", "verints"),
}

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
    )
    from . import (
        common as common,
    )
    from . import (
        config as config,
    )
    from . import (
        conservative as conservative,
    )
    from . import (
        constants as constants,
    )
    from . import (
        diagnostics as diagnostics,
    )
    from . import (
        eta as eta,
    )
    from . import (
        height as height,
    )
    from . import (
        hybrid_dynamics as hybrid_dynamics,
    )
    from . import (
        model_level as model_level,
    )
    from . import (
        pos as pos,
    )
    from . import (
        potential_temperature as potential_temperature,
    )
    from . import (
        potential_vorticity as potential_vorticity,
    )
    from . import (
        pressure as pressure,
    )
    from . import (
        remap_927 as remap_927,
    )
    from . import (
        sl3d as sl3d,
    )
    from . import (
        streaming as streaming,
    )
    from . import (
        temperature as temperature,
    )
    from . import (
        thermodynamics as thermodynamics,
    )
    from . import (
        validation as validation,
    )
    from . import (
        weather as weather,
    )
    from .api import (
        vertical_capabilities as vertical_capabilities,
    )
    from .api import (
        vertical_interpolate as vertical_interpolate,
    )
    from .column_cumsum import (
        StreamingColumnCumsumAccumulator as StreamingColumnCumsumAccumulator,
    )
    from .column_cumsum import (
        column_cumsum as column_cumsum,
    )
    from .column_integral import (
        column_integral as column_integral,
    )
    from .column_integral import (
        diagnose_column_energy as diagnose_column_energy,
    )
    from .column_integral import (
        diagnose_ivt as diagnose_ivt,
    )
    from .column_integral import (
        diagnose_tcwv as diagnose_tcwv,
    )
    from .common import (
        SUPPORTED_VERTICAL_TARGETS as SUPPORTED_VERTICAL_TARGETS,
    )
    from .config import (
        ApacheConfig as ApacheConfig,
    )
    from .config import (
        ApacheConfigLike as ApacheConfigLike,
    )
    from .config import (
        BunkersConfig as BunkersConfig,
    )
    from .config import (
        BunkersConfigLike as BunkersConfigLike,
    )
    from .config import (
        CapeBounds as CapeBounds,
    )
    from .config import (
        CapeConfig as CapeConfig,
    )
    from .config import (
        CapeConfigLike as CapeConfigLike,
    )
    from .config import (
        PpExtrapConfig as PpExtrapConfig,
    )
    from .config import (
        PpExtrapConfigLike as PpExtrapConfigLike,
    )
    from .config import (
        PpThpwConfig as PpThpwConfig,
    )
    from .config import (
        PpThpwConfigLike as PpThpwConfigLike,
    )
    from .config import (
        PtypeThresholds as PtypeThresholds,
    )
    from .config import (
        TropopauseConfig as TropopauseConfig,
    )
    from .config import (
        WindGustConfig as WindGustConfig,
    )
    from .config import (
        WindGustConfigLike as WindGustConfigLike,
    )
    from .conservative import (
        pressure_half_levels_from_centers as pressure_half_levels_from_centers,
    )
    from .conservative import (
        vertical_conservative_remap as vertical_conservative_remap,
    )
    from .constants import (
        ThermodynamicConstants as ThermodynamicConstants,
    )
    from .diagnostics import (
        PotentialVorticityDiagnostic as PotentialVorticityDiagnostic,
    )
    from .diagnostics import (
        diagnose_geopotential as diagnose_geopotential,
    )
    from .diagnostics import (
        diagnose_msl as diagnose_msl,
    )
    from .diagnostics import (
        diagnose_potential_vorticity as diagnose_potential_vorticity,
    )
    from .diagnostics import (
        diagnose_relative_humidity as diagnose_relative_humidity,
    )
    from .hybrid_dynamics import (
        HybridDynamicsConstants as HybridDynamicsConstants,
    )
    from .hybrid_dynamics import (
        StreamingColumnTracerAccumulator as StreamingColumnTracerAccumulator,
    )
    from .hybrid_dynamics import (
        diagnose_geopotential_gradient as diagnose_geopotential_gradient,
    )
    from .hybrid_dynamics import (
        diagnose_gpcty as diagnose_gpcty,
    )
    from .hybrid_dynamics import (
        diagnose_gpgrgeo as diagnose_gpgrgeo,
    )
    from .hybrid_dynamics import (
        diagnose_gpgrp as diagnose_gpgrp,
    )
    from .hybrid_dynamics import (
        diagnose_gpgrxyb as diagnose_gpgrxyb,
    )
    from .hybrid_dynamics import (
        diagnose_gphpre_extended as diagnose_gphpre_extended,
    )
    from .hybrid_dynamics import (
        diagnose_gppwc as diagnose_gppwc,
    )
    from .hybrid_dynamics import (
        diagnose_gptco3 as diagnose_gptco3,
    )
    from .hybrid_dynamics import (
        diagnose_pressure_gradient_force as diagnose_pressure_gradient_force,
    )
    from .mass_streamfunction import (
        StreamingMassStreamfunctionAccumulator as StreamingMassStreamfunctionAccumulator,
    )
    from .mass_streamfunction import (
        mass_streamfunction as mass_streamfunction,
    )
    from .pos import (
        dispatch_vertical_interpolate as dispatch_vertical_interpolate,
    )
    from .pos import (
        get_vertical_target_plan as get_vertical_target_plan,
    )
    from .pos import (
        iter_vertical_target_plans as iter_vertical_target_plans,
    )
    from .remap_927 import (
        apache_pressure_interpolate as apache_pressure_interpolate,
    )
    from .remap_927 import (
        remap_model_levels_3d as remap_model_levels_3d,
    )
    from .sl3d import (
        apply_qm_limiter as apply_qm_limiter,
    )
    from .sl3d import (
        interpolate_3d_points as interpolate_3d_points,
    )
    from .sl3d import (
        sample_trajectories as sample_trajectories,
    )
    from .streaming import (
        AdaptiveVerticalChunker as AdaptiveVerticalChunker,
    )
    from .streaming import (
        ChunkSeamState as ChunkSeamState,
    )
    from .streaming import (
        HydrostaticStreamState as HydrostaticStreamState,
    )
    from .streaming import (
        StreamingBudgetAccumulator as StreamingBudgetAccumulator,
    )
    from .streaming import (
        StreamingCapeCinAccumulator as StreamingCapeCinAccumulator,
    )
    from .streaming import (
        StreamingCloudBaseAccumulator as StreamingCloudBaseAccumulator,
    )
    from .streaming import (
        StreamingColumnIntegralAccumulator as StreamingColumnIntegralAccumulator,
    )
    from .streaming import (
        StreamingConservativeRemapAccumulator as StreamingConservativeRemapAccumulator,
    )
    from .streaming import (
        StreamingFreezingLevelAccumulator as StreamingFreezingLevelAccumulator,
    )
    from .streaming import (
        StreamingMemoryEstimate as StreamingMemoryEstimate,
    )
    from .streaming import (
        StreamingOceanVerticalAccumulator as StreamingOceanVerticalAccumulator,
    )
    from .streaming import (
        StreamingPrecipitationTypeAccumulator as StreamingPrecipitationTypeAccumulator,
    )
    from .streaming import (
        StreamingSrhAccumulator as StreamingSrhAccumulator,
    )
    from .streaming import (
        StreamingTropopauseAccumulator as StreamingTropopauseAccumulator,
    )
    from .streaming import (
        StreamingVerticalInterpAccumulator as StreamingVerticalInterpAccumulator,
    )
    from .streaming import (
        StreamingWindGustAccumulator as StreamingWindGustAccumulator,
    )
    from .streaming import (
        adjust_vertical_chunk_levels as adjust_vertical_chunk_levels,
    )
    from .streaming import (
        finalize_budget as finalize_budget,
    )
    from .streaming import (
        plan_vertical_chunk_levels as plan_vertical_chunk_levels,
    )
    from .thermodynamics import (
        cap_saturation_humidity as cap_saturation_humidity,
    )
    from .thermodynamics import (
        ctvtot as ctvtot,
    )
    from .thermodynamics import (
        diagnose_cape_cin as diagnose_cape_cin,
    )
    from .thermodynamics import (
        diagnose_seapre as diagnose_seapre,
    )
    from .thermodynamics import (
        diagnose_srh as diagnose_srh,
    )
    from .thermodynamics import (
        diagnose_tropopause as diagnose_tropopause,
    )
    from .thermodynamics import (
        diagnose_vertical_velocity as diagnose_vertical_velocity,
    )
    from .thermodynamics import (
        diagnose_wet_bulb_potential_temperature as diagnose_wet_bulb_potential_temperature,
    )
    from .thermodynamics import (
        gpept as gpept,
    )
    from .thermodynamics import (
        gpiet as gpiet,
    )
    from .thermodynamics import (
        pressure_pp2dint as pressure_pp2dint,
    )
    from .vertical_velocity import (
        StreamingVerticalVelocityAccumulator as StreamingVerticalVelocityAccumulator,
    )
    from .vertical_velocity import (
        vertical_velocity as vertical_velocity,
    )
    from .vfe import (
        VfeConfig as VfeConfig,
    )
    from .vfe import (
        VfeConfigLike as VfeConfigLike,
    )
    from .vfe import (
        coerce_vfe_config as coerce_vfe_config,
    )
    from .vfe import (
        verderfe as verderfe,
    )
    from .vfe import (
        verints as verints,
    )
    from .weather import (
        diagnose_cloud_base as diagnose_cloud_base,
    )
    from .weather import (
        diagnose_freezing_level as diagnose_freezing_level,
    )
    from .weather import (
        diagnose_precipitation_type as diagnose_precipitation_type,
    )
    from .weather import (
        diagnose_wind_gust as diagnose_wind_gust,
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

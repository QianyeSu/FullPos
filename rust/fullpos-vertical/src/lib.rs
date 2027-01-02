//! Pure-Rust ECMWF OpenIFS CY49R1 FULLPOS vertical interpolation and diagnostics crate.
//!
//! Covers CY49R1 updates including `PPLTW` single-precision-safe `ZSECUR = EPSILON * 1000`,
//! moist-air potential temperature (`theta`), and `CDCONF='M'` model-level identity:
//! - [`hydrostatic`]: `GPHPRE`, `GPGEO`, `GPRCP`, `GPTET`, `GPPVO`.
//! - [`pp_chain`]: `PPINIT`, `PPFLEV`, `PPINTP`, `PPITPQ`, `PPSTA`, `PPQ`, `PPUV`, `PPT`,
//!   `PPT_OLD`, `PP2DINT`, `PPGEOP`, `PPPMER`, `ISRCHFLT`.
//! - [`targets`]: `PPLETA`, `PPLTETA`, `PPLTP`, `PPLTW`, `FPPS`, `FPVIEW`, `model_level` (`CDCONF='M'`).
//! - [`mod@apache`]: `APACHE` coupled `(T, U, V, Q)` interpolation and `LESCALE` PBL scaling.

#![forbid(unsafe_code)]

pub mod apache;
pub(crate) mod col_buf;
pub mod column_cumsum;
pub mod column_integral;
pub mod conservative_remap;
pub mod constants;
pub mod diagnostics;
pub(crate) mod fast_math;
pub mod hybrid_dynamics;
pub mod hydrostatic;
pub mod mass_streamfunction;
pub mod pp_chain;
pub mod targets;
pub mod vertical_velocity;
pub mod vfe;

pub use constants::ThermodynamicConstants;

pub use apache::{
    apache, apache_pressure_interpolate, apache_pressure_interpolate_slices,
    apache_pressure_interpolate_with_constants, apache_remap_927, apache_remap_927_strided,
    apache_remap_927_strided_with_constants, apache_remap_927_with_constants,
    apache_with_constants, fpps_terrain_ps_strided, fpps_terrain_ps_strided_with_constants,
    lescale, Apache927Result, ApacheConfig, ApacheResult, ApacheTarget,
};
pub use column_cumsum::{
    column_cumsum, column_cumsum_strided, column_cumsum_strided_with_constants,
    column_cumsum_with_constants, ColumnCumsumConfig, CumsumDirection, LevelLocation,
    StreamingColumnCumsumState,
};
pub use column_integral::ZeroAllocFloat;
pub use column_integral::{
    column_integral, column_integral_strided, column_integral_strided_with_constants,
    column_integral_with_constants, diagnose_column_energy, diagnose_column_energy_strided,
    diagnose_column_energy_strided_with_constants, diagnose_column_energy_with_constants,
    diagnose_ivt, diagnose_ivt_strided, diagnose_ivt_strided_with_constants,
    diagnose_ivt_with_constants, diagnose_tcwv, diagnose_tcwv_strided,
    diagnose_tcwv_strided_with_constants, diagnose_tcwv_with_constants, BoundSpec,
    ColumnEnergyResult, ColumnIntegralConfig, VerticalCoord,
};
pub use conservative_remap::{
    conservative_remap_hybrid_to_hybrid, conservative_remap_hybrid_to_hybrid_strided,
    conservative_remap_hybrid_to_pressures, conservative_remap_hybrid_to_pressures_strided,
    conservative_remap_pressures, conservative_remap_pressures_strided,
    conservative_remap_pressures_to_hybrid, conservative_remap_pressures_to_hybrid_strided,
    ConservativeRemapConfig, ConservativeRemapMethod, OutOfBoundsPolicy,
};
pub use diagnostics::{
    cap_saturation_humidity, cap_saturation_humidity_hybrid,
    cap_saturation_humidity_hybrid_with_constants, cap_saturation_humidity_with_constants,
    column_pressure_ppvvel, column_pressure_ppvvel_slices, convert_vertical_velocity,
    convert_vertical_velocity_hybrid, convert_vertical_velocity_hybrid_with_constants,
    convert_vertical_velocity_with_constants, ctvtot, ctvtot_point, ctvtot_point_with_constants,
    ctvtot_with_constants, diagnose_srh_geopotential, diagnose_srh_geopotential_with_bunkers,
    diagnose_srh_geopotential_with_constants, diagnose_srh_geopotential_with_options,
    diagnose_srh_hybrid, diagnose_srh_hybrid_with_bunkers, diagnose_srh_hybrid_with_constants,
    diagnose_srh_hybrid_with_options, diagnose_tropopause_hybrid,
    diagnose_tropopause_hybrid_with_config, diagnose_tropopause_hybrid_with_constants,
    diagnose_tropopause_pressure, diagnose_tropopause_pressure_with_config,
    diagnose_tropopause_pressure_with_constants, fodlew, fodlew_with_constants, fodqs,
    fodqs_with_constants, foew, foew_with_constants, folh, folh_with_constants, foqs,
    foqs_with_constants, fpcica, fpcica_hybrid, fpcica_hybrid_with_config_and_bounds,
    fpcica_hybrid_with_constants, fpcica_with_config_and_bounds, fpcica_with_constants, fpcincape,
    fpcincape_with_config_and_bounds, fpcincape_with_constants, fpsaturcap_point,
    fpsaturcap_point_with_constants, fpsrh, fpsrh_with_constants, fpstrmm, fpstrmm_with_constants,
    gpept, gpept_hybrid, gpept_hybrid_with_constants, gpept_point, gpept_point_with_constants,
    gpept_with_constants, gpiet, gpiet_hybrid, gpiet_hybrid_with_constants, gpiet_point,
    gpiet_point_with_constants, gpiet_with_constants, ln_foew_from_lnt,
    ln_foew_from_lnt_with_constants, ppthpw, ppthpw_hybrid, ppthpw_hybrid_with_config,
    ppthpw_hybrid_with_constants, ppthpw_point, ppthpw_point_with_config,
    ppthpw_point_with_constants, ppthpw_with_config, ppthpw_with_constants, pressure_ppvvel,
    seapre, seapre_batch, seapre_hybrid, troplev, troplev_col, troplev_with_constants,
    BunkersConfig, CapeBounds, CapeCinResult, CapeConfig, PpThpwConfig, SrhResult, StormMotionMode,
    TropopauseConfig, TropopauseResult,
};
pub use hybrid_dynamics::{
    diagnose_geopotential_gradient_batch, diagnose_pressure_gradient_force_batch, gpcty,
    gpcty_batch_with_constants, gpcty_col, gpgrgeo, gpgrgeo_batch_with_constants, gpgrgeo_col,
    gpgrp, gpgrp_batch_with_constants, gpgrp_col, gpgrxyb, gpgrxyb_batch_with_constants,
    gpgrxyb_col, gphpre_extended, gphpre_extended_col, gphpre_extended_with_constants,
    gppwc_delp_col, gppwc_hybrid, gppwc_hybrid_batch_with_constants, gppwc_presh,
    gppwc_presh_batch_with_constants, gppwc_presh_col, gptco3_delp,
    gptco3_delp_batch_with_constants, gptco3_delp_col, gptco3_hybrid,
    gptco3_hybrid_batch_with_constants, DiagnosedPressureGradientForce, GeopotentialGradientResult,
    GpctyResult, GpgrxybResult, GphpreExtended, HybridDynamicsConstants,
    PressureGradientForceResult, StreamingColumnTracerAccumulator,
};
pub use hydrostatic::{
    diagnose_potential_vorticity, diagnose_potential_vorticity_with_constants, foealfa,
    foealfa_with_constants, gpgeo, gphpre, gphpre_with_laprxpk, gppvo, gppvo_with_constants,
    gppvo_with_gradients, gppvo_with_gradients_and_constants, gprcp, gprcp_kappa,
    gprcp_kappa_with_constants, gprcp_with_constants, gprh, gprh_hybrid,
    gprh_hybrid_with_constants, gprh_with_constants, gptet, gptet_with_constants,
    saturation_vapor_pressure, saturation_vapor_pressure_with_constants, GeopotentialProfile,
    HalfFullPressures, MoistThermoProfile, PotentialVorticityDiagnostics,
};
pub use pp_chain::{
    column_pressure_pp2dint, column_pressure_pp2dint_slices, column_pressure_ppgeop,
    column_pressure_ppgeop_with_config, column_pressure_ppgeop_with_config_slices,
    column_pressure_ppgeop_with_constants, column_pressure_ppq, column_pressure_ppq_slices,
    column_pressure_ppt, column_pressure_ppt_with_config, column_pressure_ppt_with_config_slices,
    column_pressure_ppt_with_constants, column_pressure_ppuv, column_pressure_ppuv_slices,
    ctstar_point, ctstar_point_with_constants, diagnose_msl, diagnose_msl_with_config,
    diagnose_msl_with_constants, hybrid_pressure_ppq, hybrid_pressure_ppt,
    hybrid_pressure_ppt_with_config, hybrid_pressure_ppt_with_constants, hybrid_pressure_ppuv,
    isrchflt, pp2dint, ppflev, ppgeop, ppinit, ppintp, ppitpq, pppmer, pppmer_batch,
    pppmer_batch_with_config, pppmer_batch_with_constants, ppq, ppsta, ppsta_full,
    ppsta_full_with_constants, ppsta_with_constants, ppt, ppt_old, ppt_with_constants, ppuv,
    pressure_pp2dint, pressure_ppgeop, pressure_ppgeop_with_config, pressure_ppgeop_with_constants,
    pressure_ppq, pressure_ppt, pressure_ppt_with_config, pressure_ppt_with_constants,
    pressure_ppuv, PpExtrapConfig, PpInitState, PpLevelBrackets,
};
pub use targets::{
    eta_pressures, fpps, fpps_raw, fpps_raw_with_constants, fpps_with_config, fpps_with_constants,
    fpview, fpview_weights, height_above_orography_pressures,
    height_above_orography_pressures_with_config, height_above_orography_pressures_with_constants,
    height_above_sea_pressures, height_above_sea_pressures_with_config,
    height_above_sea_pressures_with_constants, is_identity_hybrid_grid, model_level,
    potential_vorticity_pressures, ppleta, pplteta, pplteta_with_constants, ppltp, ppltp_full,
    ppltw, ppltw_with_config, ppltw_with_constants, temperature_pressures,
    temperature_pressures_with_config, temperature_pressures_with_constants, theta_pressures,
    theta_pressures_with_constants,
};

pub mod ocean;
pub mod sl3d;
pub mod stream_state;
pub mod streaming_budget;
pub mod streaming_column;
pub mod streaming_remap;
pub mod streaming_weather;
pub use ocean::{
    ocean_conservative_remap_depth, ocean_conservative_remap_depth_strided,
    ocean_potential_density, ocean_potential_density_point, ocean_potential_density_typed,
    ocean_sigma_to_depth_strided, ocean_vertical_interp_depth, ocean_vertical_interp_depth_strided,
    ocean_vertical_interp_isopycnal, ocean_vertical_interp_isopycnal_strided,
    ocean_vertical_interp_sigma_strided, IsopycnalInversionMode, OceanDepthMethod, OceanEos,
    OceanExtrapolateMode, StridedLayout, SurfaceLayout,
};

pub mod weather;
pub use mass_streamfunction::{
    mass_streamfunction_hybrid, mass_streamfunction_pressure_1d, BelowSurfacePolicy, MsfAxis,
    MsfHorizontalMap, StreamingMassStreamfunctionState, DEFAULT_EARTH_RADIUS,
};
pub use sl3d::{
    apply_qm_limiter, compute_vetah_ratios, sl3d_interpolate_hybrid,
    sl3d_interpolate_hybrid_into_with_options, sl3d_interpolate_hybrid_many,
    sl3d_interpolate_hybrid_many_into_with_options, sl3d_interpolate_hybrid_many_with_conservation,
    sl3d_interpolate_hybrid_many_with_options, sl3d_interpolate_hybrid_with_conservation,
    sl3d_interpolate_hybrid_with_options, sl3d_interpolate_pressure,
    sl3d_interpolate_pressure_into_with_options, sl3d_interpolate_pressure_many,
    sl3d_interpolate_pressure_many_into_with_options,
    sl3d_interpolate_pressure_many_with_conservation, sl3d_interpolate_pressure_many_with_options,
    sl3d_interpolate_pressure_with_conservation, sl3d_interpolate_pressure_with_options,
    Sl3dApplyOptions, Sl3dBounds, Sl3dComadWeights, Sl3dHorizontalGrid, Sl3dMethod, Sl3dPlan,
    Sl3dStencil,
};
pub use stream_state::{
    ChunkSeamState, FloatSliceIn, HydrostaticStreamState, MergeableAccumulator, StreamDirection,
    StreamingAccumulator, StreamingMemoryEstimate, STREAM_TILE_COLS,
};
pub use streaming_budget::{
    finalize_budget, BudgetConfig, BudgetFormulation, BudgetMomentResult, FinalizedBudgetResult,
    StreamingBudgetAccumulator,
};
pub use streaming_column::{
    StreamingColumnIntegralAccumulator, StreamingColumnIntegralMode, StreamingColumnIntegralOutput,
};
pub use streaming_remap::{
    OceanStreamMode, StreamingConservativeRemapAccumulator, StreamingOceanVerticalAccumulator,
    StreamingVerticalInterpAccumulator, VerticalStreamInterpMode,
};
pub use streaming_weather::{
    PtypeOptions, StreamingCapeCinAccumulator, StreamingCloudBaseAccumulator,
    StreamingFreezingLevelAccumulator, StreamingPrecipitationTypeAccumulator,
    StreamingSrhAccumulator, StreamingTropopauseAccumulator, StreamingWindGustAccumulator,
    TropopauseOptions, WindGustOptions,
};
pub use vertical_velocity::{
    vertical_velocity_strided, vertical_velocity_strided_fused, FusedUGradLnps,
    StreamingVerticalVelocityState, VerticalVelocityConfig, VerticalVelocityOutput,
};
pub use vfe::{
    verderfe_batch, verderfe_col_f64, verderfe_f32, verderfe_f64, verints_batch, verints_col_f64,
    verints_f32, verints_f64, VerderfeScratch, VfeConfig, VfeSlice, VfeSliceMut,
};
pub use weather::{
    diagnose_cloud_base_hybrid, diagnose_cloud_base_hybrid_with_constants,
    diagnose_cloud_base_pressure, diagnose_cloud_base_pressure_with_constants,
    diagnose_freezing_level_hybrid, diagnose_freezing_level_hybrid_with_constants,
    diagnose_freezing_level_pressure, diagnose_freezing_level_pressure_with_constants,
    diagnose_precipitation_type_hybrid, diagnose_precipitation_type_hybrid_with_constants,
    diagnose_precipitation_type_hybrid_with_thresholds, diagnose_precipitation_type_pressure,
    diagnose_precipitation_type_pressure_with_constants,
    diagnose_precipitation_type_pressure_with_thresholds, diagnose_wind_gust,
    diagnose_wind_gust_with_config, diagnose_wind_gust_with_constants,
    diagnose_wind_gust_with_options, CloudBaseResult, FreezingCrossingMode, FreezingLevelResult,
    PtypeThresholds, SubfreezingMode, WindGustConfig,
};

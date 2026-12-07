//! Pure-Rust ECMWF OpenIFS CY49R1 FULLPOS vertical interpolation and diagnostics crate.
//!
//! Covers CY49R1 updates including `PPLTW` single-precision-safe `ZSECUR = EPSILON * 1000`,
//! moist-air potential temperature (`theta`), and `CDCONF='M'` model-level identity:
//! - [`hydrostatic`]: `GPHPRE`, `GPGEO`, `GPRCP`, `GPTET`, `GPPVO`.
//! - [`pp_chain`]: `PPINIT`, `PPFLEV`, `PPINTP`, `PPITPQ`, `PPSTA`, `PPQ`, `PPUV`, `PPT`,
//!   `PPT_OLD`, `PP2DINT`, `PPGEOP`, `PPPMER`, `ISRCHFLT`.
//! - [`targets`]: `PPLETA`, `PPLTETA`, `PPLTP`, `PPLTW`, `FPPS`, `FPVIEW`, `model_level` (`CDCONF='M'`).
//! - [`apache`]: `APACHE` coupled `(T, U, V, Q)` interpolation and `LESCALE` PBL scaling.

pub mod apache;
pub mod column_integral;
pub mod conservative_remap;
pub mod diagnostics;
pub(crate) mod fast_math;
pub mod hydrostatic;
pub mod pp_chain;
pub mod targets;

pub use apache::{
    apache, apache_pressure_interpolate, apache_remap_927, apache_remap_927_strided,
    fpps_terrain_ps_strided, lescale, Apache927Result, ApacheConfig, ApacheResult, ApacheTarget,
};
pub use column_integral::ZeroAllocFloat;
pub use column_integral::{
    column_integral, column_integral_strided, diagnose_column_energy,
    diagnose_column_energy_strided, diagnose_ivt, diagnose_ivt_strided, diagnose_tcwv,
    diagnose_tcwv_strided, BoundSpec, ColumnEnergyResult, ColumnIntegralConfig, VerticalCoord,
};
pub use conservative_remap::{
    conservative_remap_hybrid_to_hybrid, conservative_remap_hybrid_to_hybrid_strided,
    conservative_remap_hybrid_to_pressures, conservative_remap_hybrid_to_pressures_strided,
    conservative_remap_pressures, conservative_remap_pressures_strided,
    conservative_remap_pressures_to_hybrid, conservative_remap_pressures_to_hybrid_strided,
    ConservativeRemapConfig, ConservativeRemapMethod, OutOfBoundsPolicy,
};
pub use diagnostics::{
    cap_saturation_humidity, cap_saturation_humidity_hybrid, column_pressure_ppvvel,
    convert_vertical_velocity, convert_vertical_velocity_hybrid, ctvtot, ctvtot_point,
    diagnose_srh_geopotential, diagnose_srh_hybrid, diagnose_tropopause_hybrid,
    diagnose_tropopause_pressure, fodlew, fodqs, foew, folh, foqs, fpcica, fpcica_hybrid,
    fpcincape, fpsaturcap_point, fpsrh, fpstrmm, gpept, gpept_hybrid, gpept_point, gpiet,
    gpiet_hybrid, gpiet_point, ln_foew_from_lnt, ppthpw, ppthpw_hybrid, ppthpw_point,
    pressure_ppvvel, seapre, seapre_batch, seapre_hybrid, troplev, troplev_col, CapeCinResult,
    CapeConfig, SrhResult, StormMotionMode, TropopauseResult,
};
pub use hydrostatic::{
    diagnose_potential_vorticity, foealfa, gpgeo, gphpre, gphpre_with_laprxpk, gppvo,
    gppvo_with_gradients, gprcp, gprcp_kappa, gprh, gprh_hybrid, gptet, saturation_vapor_pressure,
    GeopotentialProfile, HalfFullPressures, MoistThermoProfile, PotentialVorticityDiagnostics,
};
pub use pp_chain::{
    column_pressure_pp2dint, column_pressure_ppgeop, column_pressure_ppq, column_pressure_ppt,
    column_pressure_ppuv, ctstar_point, diagnose_msl, hybrid_pressure_ppq, hybrid_pressure_ppt,
    hybrid_pressure_ppuv, isrchflt, pp2dint, ppflev, ppgeop, ppinit, ppintp, ppitpq, pppmer,
    pppmer_batch, ppq, ppsta, ppsta_full, ppt, ppt_old, ppuv, pressure_pp2dint, pressure_ppgeop,
    pressure_ppq, pressure_ppt, pressure_ppuv, PpInitState, PpLevelBrackets,
};
pub use targets::{
    eta_pressures, fpps, fpps_raw, fpview, fpview_weights, height_above_orography_pressures,
    height_above_sea_pressures, is_identity_hybrid_grid, model_level,
    potential_vorticity_pressures, ppleta, pplteta, ppltp, ppltp_full, ppltw,
    temperature_pressures, theta_pressures,
};

pub mod ocean;
pub mod sl3d;
pub use ocean::{
    ocean_conservative_remap_depth, ocean_conservative_remap_depth_strided,
    ocean_potential_density, ocean_potential_density_point, ocean_potential_density_typed,
    ocean_sigma_to_depth_strided, ocean_vertical_interp_depth, ocean_vertical_interp_depth_strided,
    ocean_vertical_interp_isopycnal, ocean_vertical_interp_isopycnal_strided,
    ocean_vertical_interp_sigma_strided, IsopycnalInversionMode, OceanDepthMethod, OceanEos,
    OceanExtrapolateMode, StridedLayout, SurfaceLayout,
};

pub mod weather;
pub use sl3d::{
    sl3d_interpolate_hybrid, sl3d_interpolate_hybrid_many, sl3d_interpolate_pressure,
    sl3d_interpolate_pressure_many, Sl3dBounds, Sl3dHorizontalGrid, Sl3dMethod, Sl3dPlan,
    Sl3dStencil,
};
pub use weather::{
    diagnose_cloud_base_hybrid, diagnose_cloud_base_pressure, diagnose_freezing_level_hybrid,
    diagnose_freezing_level_pressure, diagnose_precipitation_type_hybrid,
    diagnose_precipitation_type_pressure, diagnose_wind_gust, CloudBaseResult,
    FreezingCrossingMode, FreezingLevelResult, SubfreezingMode,
};

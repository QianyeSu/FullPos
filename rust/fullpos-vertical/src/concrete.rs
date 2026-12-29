//! Non-generic `f32` and `f64` entry points for `fullpos-vertical` kernels.
//!
//! Each entry point is compiled inside `fullpos-vertical`'s `opt-level = 3` codegen units
//! with `#[inline(never)]` so size-optimized downstream consumers (including `fullpos-py`
//! compiled at `opt-level = "z"`) invoke pre-compiled SIMD loops without monomorphizing
//! generic kernels under `minsize`.

use fullpos_core::Result;

use crate::apache::{
    apache_pressure_interpolate, apache_pressure_interpolate_with_constants, apache_remap_927,
    apache_remap_927_strided, apache_remap_927_strided_with_constants, fpps_terrain_ps_strided,
    fpps_terrain_ps_strided_with_constants, Apache927Result, ApacheConfig, ApacheResult,
    ApacheTarget,
};
use crate::column_cumsum::{
    column_cumsum_strided_with_constants, ColumnCumsumConfig, StreamingColumnCumsumState,
};
use crate::column_integral::{
    column_integral_strided_with_constants, diagnose_column_energy_strided_with_constants,
    diagnose_ivt_strided_with_constants, diagnose_tcwv_strided_with_constants, BoundSpec,
    ColumnEnergyResult, ColumnIntegralConfig, VerticalCoord,
};
use crate::conservative_remap::{
    conservative_remap_hybrid_to_hybrid_strided, conservative_remap_hybrid_to_pressures_strided,
    conservative_remap_pressures_strided, conservative_remap_pressures_to_hybrid_strided,
    ConservativeRemapConfig,
};
use crate::constants::ThermodynamicConstants;
use crate::diagnostics::{
    cap_saturation_humidity, cap_saturation_humidity_hybrid,
    cap_saturation_humidity_hybrid_with_constants, cap_saturation_humidity_with_constants,
    column_pressure_ppvvel, convert_vertical_velocity, convert_vertical_velocity_hybrid,
    convert_vertical_velocity_hybrid_with_constants, convert_vertical_velocity_with_constants,
    ctvtot, ctvtot_with_constants, diagnose_srh_geopotential_with_bunkers,
    diagnose_srh_hybrid_with_bunkers, diagnose_tropopause_hybrid_with_config,
    diagnose_tropopause_pressure, diagnose_tropopause_pressure_with_config,
    fpcica_hybrid_with_config_and_bounds, fpcica_with_config_and_bounds, fpcincape,
    fpcincape_with_config_and_bounds, fpstrmm, gpept, gpept_hybrid, gpept_hybrid_with_constants,
    gpept_with_constants, gpiet, gpiet_hybrid, gpiet_hybrid_with_constants, gpiet_with_constants,
    ppthpw_hybrid_with_config, ppthpw_with_config, pressure_ppvvel, BunkersConfig, CapeBounds,
    CapeCinResult, CapeConfig, PpThpwConfig, SrhResult, StormMotionMode, TropopauseConfig,
    TropopauseResult,
};
use crate::hybrid_dynamics::{
    diagnose_geopotential_gradient_batch, diagnose_pressure_gradient_force_batch, gpcty,
    gpcty_batch_with_constants, gpgrgeo, gpgrgeo_batch_with_constants, gpgrp,
    gpgrp_batch_with_constants, gpgrxyb, gpgrxyb_batch_with_constants,
    gppwc_hybrid_batch_with_constants, gppwc_presh_batch_with_constants,
    gptco3_delp_batch_with_constants, gptco3_hybrid_batch_with_constants,
    DiagnosedPressureGradientForce, GeopotentialGradientResult, GpctyResult, GpgrxybResult,
    HybridDynamicsConstants, PressureGradientForceResult, StreamingColumnTracerAccumulator,
};
use crate::hydrostatic::{
    diagnose_potential_vorticity, diagnose_potential_vorticity_with_constants, gprcp_kappa,
    gprcp_kappa_with_constants, gprh, gprh_hybrid, gprh_hybrid_with_constants, gprh_with_constants,
    PotentialVorticityDiagnostics,
};
use crate::mass_streamfunction::{
    mass_streamfunction_hybrid, mass_streamfunction_pressure_1d, BelowSurfacePolicy,
    MsfHorizontalMap, StreamingMassStreamfunctionState,
};
use crate::ocean::{
    ocean_conservative_remap_depth, ocean_conservative_remap_depth_strided,
    ocean_potential_density_typed, ocean_sigma_to_depth_strided, ocean_vertical_interp_depth,
    ocean_vertical_interp_depth_strided, ocean_vertical_interp_isopycnal,
    ocean_vertical_interp_isopycnal_strided, ocean_vertical_interp_sigma_strided,
    IsopycnalInversionMode, OceanDepthMethod, OceanEos, OceanExtrapolateMode, StridedLayout,
    SurfaceLayout,
};
use crate::pp_chain::{
    column_pressure_pp2dint, column_pressure_ppgeop, column_pressure_ppgeop_with_config,
    column_pressure_ppq, column_pressure_ppt, column_pressure_ppt_with_config,
    column_pressure_ppuv, diagnose_msl_with_config, hybrid_pressure_ppq, hybrid_pressure_ppt,
    hybrid_pressure_ppt_with_config, hybrid_pressure_ppuv, pressure_pp2dint, pressure_ppgeop,
    pressure_ppgeop_with_config, pressure_ppq, pressure_ppt, pressure_ppt_with_config,
    pressure_ppuv, PpExtrapConfig,
};
use crate::sl3d::{
    apply_qm_limiter, sl3d_interpolate_hybrid, sl3d_interpolate_hybrid_into_with_options,
    sl3d_interpolate_hybrid_many, sl3d_interpolate_hybrid_many_into_with_options,
    sl3d_interpolate_hybrid_many_with_options, sl3d_interpolate_hybrid_with_options,
    sl3d_interpolate_pressure, sl3d_interpolate_pressure_into_with_options,
    sl3d_interpolate_pressure_many, sl3d_interpolate_pressure_many_into_with_options,
    sl3d_interpolate_pressure_many_with_options, sl3d_interpolate_pressure_with_options,
    Sl3dApplyOptions, Sl3dBounds, Sl3dComadWeights, Sl3dHorizontalGrid, Sl3dMethod, Sl3dPlan,
    Sl3dStencil,
};
use crate::stream_state::{HydrostaticStreamState, StreamDirection};
use crate::streaming_budget::StreamingBudgetAccumulator;
use crate::streaming_column::{StreamingColumnIntegralAccumulator, StreamingColumnIntegralMode};
use crate::streaming_remap::{
    OceanStreamMode, StreamingConservativeRemapAccumulator, StreamingOceanVerticalAccumulator,
    StreamingVerticalInterpAccumulator, VerticalStreamInterpMode,
};
use crate::streaming_weather::{
    StreamingCapeCinAccumulator, StreamingCloudBaseAccumulator, StreamingFreezingLevelAccumulator,
    StreamingPrecipitationTypeAccumulator, StreamingSrhAccumulator, StreamingTropopauseAccumulator,
    StreamingWindGustAccumulator,
};
use crate::vertical_velocity::{
    vertical_velocity_strided, vertical_velocity_strided_fused, FusedUGradLnps,
    StreamingVerticalVelocityState, VerticalVelocityConfig,
};
use crate::weather::{
    diagnose_cloud_base_hybrid, diagnose_cloud_base_hybrid_with_constants,
    diagnose_cloud_base_pressure, diagnose_cloud_base_pressure_with_constants,
    diagnose_freezing_level_hybrid, diagnose_freezing_level_hybrid_with_constants,
    diagnose_freezing_level_pressure, diagnose_freezing_level_pressure_with_constants,
    diagnose_precipitation_type_hybrid_with_thresholds,
    diagnose_precipitation_type_pressure_with_thresholds, diagnose_wind_gust,
    diagnose_wind_gust_with_config, CloudBaseResult, FreezingCrossingMode, FreezingLevelResult,
    PtypeThresholds, SubfreezingMode, WindGustConfig,
};

/// Concrete float slice for non-generic mixed-precision `fullpos-vertical` entry points.
#[derive(Clone, Copy)]
pub enum FloatSliceAny<'a> {
    /// Single-precision `f32` slice.
    F32(&'a [f32]),
    /// Double-precision `f64` slice.
    F64(&'a [f64]),
}

/// Concrete vertical coordinate for non-generic mixed-precision `fullpos-vertical` entry points.
#[derive(Clone, Copy)]
pub enum VerticalCoordAny<'a> {
    /// Coordinate carrying `f32` pressure arrays.
    F32(VerticalCoord<'a, f32>),
    /// Coordinate carrying `f64` pressure arrays.
    F64(VerticalCoord<'a, f64>),
}

macro_rules! define_vertical_free_a {
    ($T:ty, $doc:literal, $f0:ident, $f1:ident, $f2:ident, $f3:ident, $f4:ident, $f5:ident, $f6:ident, $f7:ident, $f8:ident, $f9:ident, $f10:ident, $f11:ident, $f12:ident, $f13:ident, $f14:ident, $f15:ident, $f16:ident, $f17:ident, $f18:ident, $f19:ident, $f20:ident, $f21:ident, $f22:ident, $f23:ident, $f24:ident, $f25:ident, $f26:ident, $f27:ident, $f28:ident, $f29:ident, $f30:ident, $f31:ident, $f32:ident, $f33:ident, $f34:ident, $f35:ident, $f36:ident, $f37:ident, $f38:ident, $f39:ident, $f40:ident, $f41:ident, $f42:ident, $f43:ident, $f44:ident, $f45:ident, $f46:ident, $f47:ident, $f48:ident, $f49:ident, $f50:ident, $f51:ident, $f52:ident, $f53:ident, $f54:ident, $f55:ident, $f56:ident, $f57:ident) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpps_terrain_ps_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f0(t: &[$T], q: Option<&[$T]>, n_outer: usize, nlev: usize, n_inner: usize, ak: &[f64], bk: &[f64], ps: &[f64], source_orography: &[f64], target_orography: &[f64]) -> Result<Vec<f64>> {
            fpps_terrain_ps_strided::<$T>(t, q, n_outer, nlev, n_inner, ak, bk, ps, source_orography, target_orography)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpps_terrain_ps_strided_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f1(t: &[$T], q: Option<&[$T]>, n_outer: usize, nlev: usize, n_inner: usize, ak: &[f64], bk: &[f64], ps: &[f64], source_orography: &[f64], target_orography: &[f64], constants: &ThermodynamicConstants) -> Result<Vec<f64>> {
            fpps_terrain_ps_strided_with_constants::<$T>(t, q, n_outer, nlev, n_inner, ak, bk, ps, source_orography, target_orography, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apache_remap_927_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f2(n_outer: usize, nlev: usize, n_inner: usize, nout: usize, t: &[$T], u: Option<&[$T]>, v: Option<&[$T]>, q: Option<&[$T]>, tracers: &[&[$T]], ak: &[f64], bk: &[f64], ps: &[f64], target: ApacheTarget<'_>, target_ps: Option<&[f64]>, source_orography: Option<&[f64]>, target_orography: Option<&[f64]>, pts1: Option<&[f64]>, pts2: Option<&[f64]>, config: ApacheConfig) -> Result<Apache927Result<$T>> {
            apache_remap_927_strided::<$T>(n_outer, nlev, n_inner, nout, t, u, v, q, tracers, ak, bk, ps, target, target_ps, source_orography, target_orography, pts1, pts2, config)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apache_remap_927_strided_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f3(n_outer: usize, nlev: usize, n_inner: usize, nout: usize, t: &[$T], u: Option<&[$T]>, v: Option<&[$T]>, q: Option<&[$T]>, tracers: &[&[$T]], ak: &[f64], bk: &[f64], ps: &[f64], target: ApacheTarget<'_>, target_ps: Option<&[f64]>, source_orography: Option<&[f64]>, target_orography: Option<&[f64]>, pts1: Option<&[f64]>, pts2: Option<&[f64]>, config: ApacheConfig, constants: &ThermodynamicConstants) -> Result<Apache927Result<$T>> {
            apache_remap_927_strided_with_constants::<$T>(n_outer, nlev, n_inner, nout, t, u, v, q, tracers, ak, bk, ps, target, target_ps, source_orography, target_orography, pts1, pts2, config, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apache_remap_927`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f4(ncol: usize, nlev: usize, nout: usize, t: &[$T], u: Option<&[$T]>, v: Option<&[$T]>, q: Option<&[$T]>, tracers: &[&[$T]], ak: &[f64], bk: &[f64], ps: &[f64], target: ApacheTarget<'_>, target_ps: Option<&[f64]>, source_orography: Option<&[f64]>, target_orography: Option<&[f64]>, pts1: Option<&[f64]>, pts2: Option<&[f64]>, config: ApacheConfig) -> Result<Apache927Result<$T>> {
            apache_remap_927::<$T>(ncol, nlev, nout, t, u, v, q, tracers, ak, bk, ps, target, target_ps, source_orography, target_orography, pts1, pts2, config)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apache_pressure_interpolate`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f5(ncol: usize, nlev: usize, nout: usize, t: &[$T], u: &[$T], v: &[$T], q: &[$T], ak: &[f64], bk: &[f64], ps: &[f64], targets: &[f64], target_ps: Option<&[f64]>, enable_lescale: bool) -> Result<ApacheResult<$T>> {
            apache_pressure_interpolate::<$T>(ncol, nlev, nout, t, u, v, q, ak, bk, ps, targets, target_ps, enable_lescale)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apache_pressure_interpolate_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f6(ncol: usize, nlev: usize, nout: usize, t: &[$T], u: &[$T], v: &[$T], q: &[$T], ak: &[f64], bk: &[f64], ps: &[f64], targets: &[f64], target_ps: Option<&[f64]>, enable_lescale: bool, constants: &ThermodynamicConstants) -> Result<ApacheResult<$T>> {
            apache_pressure_interpolate_with_constants::<$T>(ncol, nlev, nout, t, u, v, q, ak, bk, ps, targets, target_ps, enable_lescale, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`conservative_remap_hybrid_to_hybrid_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f7(values: &[$T], n_outer: usize, nlev: usize, n_inner: usize, ak_src: &[f64], bk_src: &[f64], ps_src: &[f64], ak_tgt: &[f64], bk_tgt: &[f64], ps_tgt: Option<&[f64]>, config: ConservativeRemapConfig) -> Result<Vec<$T>> {
            conservative_remap_hybrid_to_hybrid_strided::<$T>(values, n_outer, nlev, n_inner, ak_src, bk_src, ps_src, ak_tgt, bk_tgt, ps_tgt, config)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_tropopause_hybrid_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f8(temperature: &[$T], specific_humidity: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], orography_geopotential: Option<&[f64]>, mode: u8, constants: Option<&ThermodynamicConstants>, config: &TropopauseConfig) -> Result<TropopauseResult<$T>> {
            diagnose_tropopause_hybrid_with_config::<$T>(temperature, specific_humidity, ncol, nlev, ak, bk, ps, orography_geopotential, mode, constants, config)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_tropopause_pressure`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f9(temperature: &[$T], specific_humidity: Option<&[$T]>, pressure: &[f64], geopotential: Option<&[f64]>, ncol: usize, nlev: usize, pressure_is_1d: bool, mode: u8) -> Result<TropopauseResult<$T>> {
            diagnose_tropopause_pressure::<$T>(temperature, specific_humidity, pressure, geopotential, ncol, nlev, pressure_is_1d, mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_tropopause_pressure_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f10(temperature: &[$T], specific_humidity: Option<&[$T]>, pressure: &[f64], geopotential: Option<&[f64]>, ncol: usize, nlev: usize, pressure_is_1d: bool, mode: u8, constants: Option<&ThermodynamicConstants>, config: &TropopauseConfig) -> Result<TropopauseResult<$T>> {
            diagnose_tropopause_pressure_with_config::<$T>(temperature, specific_humidity, pressure, geopotential, ncol, nlev, pressure_is_1d, mode, constants, config)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`pressure_ppvvel`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f11(vvel: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], levels: &[f64], omega_over_p: bool) -> Result<Vec<$T>> {
            pressure_ppvvel::<$T>(vvel, ncol, nlev, ak, bk, ps, levels, omega_over_p)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_pressure_ppvvel`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f12(vvel: &[$T], ncol: usize, nlev: usize, nout: usize, ak: &[f64], bk: &[f64], ps: &[f64], targets: &[f64], omega_over_p: bool) -> Result<Vec<$T>> {
            column_pressure_ppvvel::<$T>(vvel, ncol, nlev, nout, ak, bk, ps, targets, omega_over_p)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`convert_vertical_velocity`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f13(vvel: &[$T], temperature: &[$T], specific_humidity: Option<&[$T]>, pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool, to_geometric_w: bool) -> Result<Vec<$T>> {
            convert_vertical_velocity::<$T>(vvel, temperature, specific_humidity, pressure, ncol, nlev, pressure_is_1d, to_geometric_w)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`convert_vertical_velocity_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f14(vvel: &[$T], temperature: &[$T], specific_humidity: Option<&[$T]>, pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool, to_geometric_w: bool, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            convert_vertical_velocity_with_constants::<$T>(vvel, temperature, specific_humidity, pressure, ncol, nlev, pressure_is_1d, to_geometric_w, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`convert_vertical_velocity_hybrid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f15(vvel: &[$T], temperature: &[$T], specific_humidity: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], to_geometric_w: bool) -> Result<Vec<$T>> {
            convert_vertical_velocity_hybrid::<$T>(vvel, temperature, specific_humidity, ncol, nlev, ak, bk, ps, to_geometric_w)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`convert_vertical_velocity_hybrid_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f16(vvel: &[$T], temperature: &[$T], specific_humidity: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], to_geometric_w: bool, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            convert_vertical_velocity_hybrid_with_constants::<$T>(vvel, temperature, specific_humidity, ncol, nlev, ak, bk, ps, to_geometric_w, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ppthpw_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f17(temperature: &[$T], qv: &[$T], ql: Option<&[$T]>, qi: Option<&[$T]>, pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool, lneige: bool, nbiter: usize, config: &PpThpwConfig, constants: Option<&ThermodynamicConstants>) -> Result<Vec<$T>> {
            ppthpw_with_config::<$T>(temperature, qv, ql, qi, pressure, ncol, nlev, pressure_is_1d, lneige, nbiter, config, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ppthpw_hybrid_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f18(temperature: &[$T], qv: &[$T], ql: Option<&[$T]>, qi: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], lneige: bool, nbiter: usize, config: &PpThpwConfig, constants: Option<&ThermodynamicConstants>) -> Result<Vec<$T>> {
            ppthpw_hybrid_with_config::<$T>(temperature, qv, ql, qi, ncol, nlev, ak, bk, ps, lneige, nbiter, config, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpcincape`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f19(temperature: &[$T], qv: &[$T], pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool, klevst: i32, cfg: &CapeConfig) -> Result<CapeCinResult<$T>> {
            fpcincape::<$T>(temperature, qv, pressure, ncol, nlev, pressure_is_1d, klevst, cfg)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpcincape_with_config_and_bounds`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f20(temperature: &[$T], qv: &[$T], pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool, klevst: i32, cfg: &CapeConfig, constants: Option<&ThermodynamicConstants>, bounds: &CapeBounds) -> Result<CapeCinResult<$T>> {
            fpcincape_with_config_and_bounds::<$T>(temperature, qv, pressure, ncol, nlev, pressure_is_1d, klevst, cfg, constants, bounds)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpcica_with_config_and_bounds`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f21(temperature: &[$T], qv: &[$T], pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool, cls: Option<(&[f64], &[f64], &[f64])>, cfg: &CapeConfig, constants: Option<&ThermodynamicConstants>, bounds: &CapeBounds) -> Result<CapeCinResult<$T>> {
            fpcica_with_config_and_bounds::<$T>(temperature, qv, pressure, ncol, nlev, pressure_is_1d, cls, cfg, constants, bounds)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpcica_hybrid_with_config_and_bounds`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f22(temperature: &[$T], qv: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], cls: Option<(&[f64], &[f64], &[f64])>, cfg: &CapeConfig, constants: Option<&ThermodynamicConstants>, bounds: &CapeBounds) -> Result<CapeCinResult<$T>> {
            fpcica_hybrid_with_config_and_bounds::<$T>(temperature, qv, ncol, nlev, ak, bk, ps, cls, cfg, constants, bounds)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpstrmm`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f23(u: &[$T], v: &[$T], delp_neg: &[f64], presf: &[f64], orog: &[f64], geop_full: &[f64], ncol: usize, nlev: usize, rstrmmh: f64) -> Result<(Vec<$T>, Vec<$T>)> {
            fpstrmm::<$T>(u, v, delp_neg, presf, orog, geop_full, ncol, nlev, rstrmmh)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_srh_hybrid_with_bunkers`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f24(u: &[$T], v: &[$T], temperature: &[$T], specific_humidity: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], orog: &[f64], top_height_m: f64, mode: StormMotionMode, explicit_storm_u: Option<&[f64]>, explicit_storm_v: Option<&[f64]>, constants: Option<&ThermodynamicConstants>, bunkers: &BunkersConfig) -> Result<SrhResult<$T>> {
            diagnose_srh_hybrid_with_bunkers::<$T>(u, v, temperature, specific_humidity, ncol, nlev, ak, bk, ps, orog, top_height_m, mode, explicit_storm_u, explicit_storm_v, constants, bunkers)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_srh_geopotential_with_bunkers`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f25(u: &[$T], v: &[$T], geop_full: &[f64], orog: &[f64], presf: Option<&[f64]>, delp_neg: Option<&[f64]>, ncol: usize, nlev: usize, top_height_m: f64, mode: StormMotionMode, explicit_storm_u: Option<&[f64]>, explicit_storm_v: Option<&[f64]>, constants: Option<&ThermodynamicConstants>, bunkers: &BunkersConfig) -> Result<SrhResult<$T>> {
            diagnose_srh_geopotential_with_bunkers::<$T>(u, v, geop_full, orog, presf, delp_neg, ncol, nlev, top_height_m, mode, explicit_storm_u, explicit_storm_v, constants, bunkers)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cap_saturation_humidity`].")]
        #[inline(never)]
        pub fn $f26(temperature: &[$T], specific_humidity: &[$T], pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool) -> Result<Vec<$T>> {
            cap_saturation_humidity::<$T>(temperature, specific_humidity, pressure, ncol, nlev, pressure_is_1d)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cap_saturation_humidity_with_constants`].")]
        #[inline(never)]
        pub fn $f27(temperature: &[$T], specific_humidity: &[$T], pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            cap_saturation_humidity_with_constants::<$T>(temperature, specific_humidity, pressure, ncol, nlev, pressure_is_1d, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cap_saturation_humidity_hybrid`].")]
        #[inline(never)]
        pub fn $f28(temperature: &[$T], specific_humidity: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64]) -> Result<Vec<$T>> {
            cap_saturation_humidity_hybrid::<$T>(temperature, specific_humidity, ncol, nlev, ak, bk, ps)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cap_saturation_humidity_hybrid_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f29(temperature: &[$T], specific_humidity: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            cap_saturation_humidity_hybrid_with_constants::<$T>(temperature, specific_humidity, ncol, nlev, ak, bk, ps, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpept`].")]
        #[inline(never)]
        pub fn $f30(temperature: &[$T], pressure: &[f64], theta: Option<&[$T]>, ncol: usize, nlev: usize, pressure_is_1d: bool, lneige: bool) -> Result<Vec<$T>> {
            gpept::<$T>(temperature, pressure, theta, ncol, nlev, pressure_is_1d, lneige)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpept_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f31(temperature: &[$T], pressure: &[f64], theta: Option<&[$T]>, ncol: usize, nlev: usize, pressure_is_1d: bool, lneige: bool, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gpept_with_constants::<$T>(temperature, pressure, theta, ncol, nlev, pressure_is_1d, lneige, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpept_hybrid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f32(temperature: &[$T], theta: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], lneige: bool) -> Result<Vec<$T>> {
            gpept_hybrid::<$T>(temperature, theta, ncol, nlev, ak, bk, ps, lneige)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpept_hybrid_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f33(temperature: &[$T], theta: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], lneige: bool, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gpept_hybrid_with_constants::<$T>(temperature, theta, ncol, nlev, ak, bk, ps, lneige, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpiet`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f34(temperature: &[$T], specific_humidity: &[$T], pressure: &[f64], cp: Option<&[$T]>, ncol: usize, nlev: usize, pressure_is_1d: bool, lneige: bool) -> Result<Vec<$T>> {
            gpiet::<$T>(temperature, specific_humidity, pressure, cp, ncol, nlev, pressure_is_1d, lneige)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpiet_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f35(temperature: &[$T], specific_humidity: &[$T], pressure: &[f64], cp: Option<&[$T]>, ncol: usize, nlev: usize, pressure_is_1d: bool, lneige: bool, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gpiet_with_constants::<$T>(temperature, specific_humidity, pressure, cp, ncol, nlev, pressure_is_1d, lneige, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpiet_hybrid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f36(temperature: &[$T], specific_humidity: &[$T], cp: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], lneige: bool) -> Result<Vec<$T>> {
            gpiet_hybrid::<$T>(temperature, specific_humidity, cp, ncol, nlev, ak, bk, ps, lneige)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpiet_hybrid_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f37(temperature: &[$T], specific_humidity: &[$T], cp: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], lneige: bool, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gpiet_hybrid_with_constants::<$T>(temperature, specific_humidity, cp, ncol, nlev, ak, bk, ps, lneige, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ctvtot`].")]
        #[inline(never)]
        pub fn $f38(temperature: &[$T], specific_humidity: &[$T], to_virtual: bool) -> Result<Vec<$T>> {
            ctvtot::<$T>(temperature, specific_humidity, to_virtual)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ctvtot_with_constants`].")]
        #[inline(never)]
        pub fn $f39(temperature: &[$T], specific_humidity: &[$T], to_virtual: bool, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            ctvtot_with_constants::<$T>(temperature, specific_humidity, to_virtual, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpgrxyb_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f40(ak: &[f64], bk: &[f64], ps: &[f64], prel: &[$T], prem: &[$T], hd_constants: &HybridDynamicsConstants) -> Result<GpgrxybResult<$T>> {
            gpgrxyb_batch_with_constants::<$T>(ak, bk, ps, prel, prem, hd_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpgrxyb`].")]
        #[inline(never)]
        pub fn $f41(ak: &[f64], bk: &[f64], ps: &[f64], prel: &[$T], prem: &[$T]) -> Result<GpgrxybResult<$T>> {
            gpgrxyb::<$T>(ak, bk, ps, prel, prem)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpgrgeo_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f42(ncol: usize, nlev: usize, rt: &[$T], rtl: &[$T], rtm: &[$T], lnpr: &[$T], alph: &[$T], lnprl_der: &[$T], lnprm_der: &[$T], alphl_der: &[$T], alphm_der: &[$T], orogl: &[$T], orogm: &[$T]) -> Result<GeopotentialGradientResult<$T>> {
            gpgrgeo_batch_with_constants::<$T>(ncol, nlev, rt, rtl, rtm, lnpr, alph, lnprl_der, lnprm_der, alphl_der, alphm_der, orogl, orogm)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpgrgeo`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f43(ncol: usize, nlev: usize, rt: &[$T], rtl: &[$T], rtm: &[$T], lnpr: &[$T], alph: &[$T], lnprl_der: &[$T], lnprm_der: &[$T], alphl_der: &[$T], alphm_der: &[$T], orogl: &[$T], orogm: &[$T]) -> Result<GeopotentialGradientResult<$T>> {
            gpgrgeo::<$T>(ncol, nlev, rt, rtl, rtm, lnpr, alph, lnprl_der, lnprm_der, alphl_der, alphm_der, orogl, orogm)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpgrp_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f44(ncol: usize, nlev: usize, rt: &[$T], rtl: &[$T], rtm: &[$T], alph: &[$T], alphpll_der: &[$T], alphplm_der: &[$T], phihl: &[$T], phihm: &[$T]) -> Result<PressureGradientForceResult<$T>> {
            gpgrp_batch_with_constants::<$T>(ncol, nlev, rt, rtl, rtm, alph, alphpll_der, alphplm_der, phihl, phihm)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpgrp`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f45(ncol: usize, nlev: usize, rt: &[$T], rtl: &[$T], rtm: &[$T], alph: &[$T], alphpll_der: &[$T], alphplm_der: &[$T], phihl: &[$T], phihm: &[$T]) -> Result<PressureGradientForceResult<$T>> {
            gpgrp::<$T>(ncol, nlev, rt, rtl, rtm, alph, alphpll_der, alphplm_der, phihl, phihm)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_geopotential_gradient_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f46(ak: &[f64], bk: &[f64], ps: &[f64], prel: &[$T], prem: &[$T], t: &[$T], tl: &[$T], tm: &[$T], orogl: &[$T], orogm: &[$T], q: Option<&[$T]>, ql: Option<&[$T]>, qm: Option<&[$T]>, constants: &ThermodynamicConstants, hd_constants: &HybridDynamicsConstants) -> Result<GeopotentialGradientResult<$T>> {
            diagnose_geopotential_gradient_batch::<$T>(ak, bk, ps, prel, prem, t, tl, tm, orogl, orogm, q, ql, qm, constants, hd_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_pressure_gradient_force_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f47(ak: &[f64], bk: &[f64], ps: &[f64], prel: &[$T], prem: &[$T], t: &[$T], tl: &[$T], tm: &[$T], orogl: &[$T], orogm: &[$T], q: Option<&[$T]>, ql: Option<&[$T]>, qm: Option<&[$T]>, constants: &ThermodynamicConstants, hd_constants: &HybridDynamicsConstants) -> Result<DiagnosedPressureGradientForce<$T>> {
            diagnose_pressure_gradient_force_batch::<$T>(ak, bk, ps, prel, prem, t, tl, tm, orogl, orogm, q, ql, qm, constants, hd_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpcty_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f48(ak: &[f64], bk: &[f64], ps: &[f64], u: &[$T], v: &[$T], div: &[$T], prel: &[$T], prem: &[$T], pevt: Option<&[$T]>, dphycty: Option<&[$T]>, ldrubc: bool, hd_constants: &HybridDynamicsConstants) -> Result<GpctyResult<$T>> {
            gpcty_batch_with_constants::<$T>(ak, bk, ps, u, v, div, prel, prem, pevt, dphycty, ldrubc, hd_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gpcty`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f49(ak: &[f64], bk: &[f64], ps: &[f64], u: &[$T], v: &[$T], div: &[$T], prel: &[$T], prem: &[$T], pevt: Option<&[$T]>, dphycty: Option<&[$T]>, ldrubc: bool) -> Result<GpctyResult<$T>> {
            gpcty::<$T>(ak, bk, ps, u, v, div, prel, prem, pevt, dphycty, ldrubc)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gppwc_presh_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f50(q: &[$T], presh: &[$T], ncol: usize, nlev: usize, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gppwc_presh_batch_with_constants::<$T>(q, presh, ncol, nlev, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gppwc_hybrid_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f51(ak: &[f64], bk: &[f64], ps: &[f64], q: &[$T], constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gppwc_hybrid_batch_with_constants::<$T>(ak, bk, ps, q, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gptco3_delp_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f52(o3: &[$T], delp: &[$T], ncol: usize, nlev: usize, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gptco3_delp_batch_with_constants::<$T>(o3, delp, ncol, nlev, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gptco3_hybrid_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f53(ak: &[f64], bk: &[f64], ps: &[f64], o3: &[$T], constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gptco3_hybrid_batch_with_constants::<$T>(ak, bk, ps, o3, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gprcp_kappa`].")]
        #[inline(never)]
        pub fn $f54(q: &[$T], ncol: usize, nlev: usize) -> Result<Vec<$T>> {
            gprcp_kappa::<$T>(q, ncol, nlev)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gprcp_kappa_with_constants`].")]
        #[inline(never)]
        pub fn $f55(q: &[$T], ncol: usize, nlev: usize, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gprcp_kappa_with_constants::<$T>(q, ncol, nlev, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_potential_vorticity`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f56(ncol: usize, nlev: usize, u: &[$T], v: &[$T], temperature: &[$T], vorticity: &[$T], tm: &[$T], tl: &[$T], spm: &[$T], spl: &[$T], kappa: &[$T], ak: &[f64], bk: &[f64], ps: &[f64], coriolis: &[f64]) -> Result<PotentialVorticityDiagnostics<$T>> {
            diagnose_potential_vorticity::<$T>(ncol, nlev, u, v, temperature, vorticity, tm, tl, spm, spl, kappa, ak, bk, ps, coriolis)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_potential_vorticity_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f57(ncol: usize, nlev: usize, u: &[$T], v: &[$T], temperature: &[$T], vorticity: &[$T], tm: &[$T], tl: &[$T], spm: &[$T], spl: &[$T], kappa: &[$T], ak: &[f64], bk: &[f64], ps: &[f64], coriolis: &[f64], constants: &ThermodynamicConstants) -> Result<PotentialVorticityDiagnostics<$T>> {
            diagnose_potential_vorticity_with_constants::<$T>(ncol, nlev, u, v, temperature, vorticity, tm, tl, spm, spl, kappa, ak, bk, ps, coriolis, constants)
        }

    };
}

define_vertical_free_a!(
    f32,
    "f32",
    fpps_terrain_ps_strided_f32,
    fpps_terrain_ps_strided_with_constants_f32,
    apache_remap_927_strided_f32,
    apache_remap_927_strided_with_constants_f32,
    apache_remap_927_f32,
    apache_pressure_interpolate_f32,
    apache_pressure_interpolate_with_constants_f32,
    conservative_remap_hybrid_to_hybrid_strided_f32,
    diagnose_tropopause_hybrid_with_config_f32,
    diagnose_tropopause_pressure_f32,
    diagnose_tropopause_pressure_with_config_f32,
    pressure_ppvvel_f32,
    column_pressure_ppvvel_f32,
    convert_vertical_velocity_f32,
    convert_vertical_velocity_with_constants_f32,
    convert_vertical_velocity_hybrid_f32,
    convert_vertical_velocity_hybrid_with_constants_f32,
    ppthpw_with_config_f32,
    ppthpw_hybrid_with_config_f32,
    fpcincape_f32,
    fpcincape_with_config_and_bounds_f32,
    fpcica_with_config_and_bounds_f32,
    fpcica_hybrid_with_config_and_bounds_f32,
    fpstrmm_f32,
    diagnose_srh_hybrid_with_bunkers_f32,
    diagnose_srh_geopotential_with_bunkers_f32,
    cap_saturation_humidity_f32,
    cap_saturation_humidity_with_constants_f32,
    cap_saturation_humidity_hybrid_f32,
    cap_saturation_humidity_hybrid_with_constants_f32,
    gpept_f32,
    gpept_with_constants_f32,
    gpept_hybrid_f32,
    gpept_hybrid_with_constants_f32,
    gpiet_f32,
    gpiet_with_constants_f32,
    gpiet_hybrid_f32,
    gpiet_hybrid_with_constants_f32,
    ctvtot_f32,
    ctvtot_with_constants_f32,
    gpgrxyb_batch_with_constants_f32,
    gpgrxyb_f32,
    gpgrgeo_batch_with_constants_f32,
    gpgrgeo_f32,
    gpgrp_batch_with_constants_f32,
    gpgrp_f32,
    diagnose_geopotential_gradient_batch_f32,
    diagnose_pressure_gradient_force_batch_f32,
    gpcty_batch_with_constants_f32,
    gpcty_f32,
    gppwc_presh_batch_with_constants_f32,
    gppwc_hybrid_batch_with_constants_f32,
    gptco3_delp_batch_with_constants_f32,
    gptco3_hybrid_batch_with_constants_f32,
    gprcp_kappa_f32,
    gprcp_kappa_with_constants_f32,
    diagnose_potential_vorticity_f32,
    diagnose_potential_vorticity_with_constants_f32
);
define_vertical_free_a!(
    f64,
    "f64",
    fpps_terrain_ps_strided_f64,
    fpps_terrain_ps_strided_with_constants_f64,
    apache_remap_927_strided_f64,
    apache_remap_927_strided_with_constants_f64,
    apache_remap_927_f64,
    apache_pressure_interpolate_f64,
    apache_pressure_interpolate_with_constants_f64,
    conservative_remap_hybrid_to_hybrid_strided_f64,
    diagnose_tropopause_hybrid_with_config_f64,
    diagnose_tropopause_pressure_f64,
    diagnose_tropopause_pressure_with_config_f64,
    pressure_ppvvel_f64,
    column_pressure_ppvvel_f64,
    convert_vertical_velocity_f64,
    convert_vertical_velocity_with_constants_f64,
    convert_vertical_velocity_hybrid_f64,
    convert_vertical_velocity_hybrid_with_constants_f64,
    ppthpw_with_config_f64,
    ppthpw_hybrid_with_config_f64,
    fpcincape_f64,
    fpcincape_with_config_and_bounds_f64,
    fpcica_with_config_and_bounds_f64,
    fpcica_hybrid_with_config_and_bounds_f64,
    fpstrmm_f64,
    diagnose_srh_hybrid_with_bunkers_f64,
    diagnose_srh_geopotential_with_bunkers_f64,
    cap_saturation_humidity_f64,
    cap_saturation_humidity_with_constants_f64,
    cap_saturation_humidity_hybrid_f64,
    cap_saturation_humidity_hybrid_with_constants_f64,
    gpept_f64,
    gpept_with_constants_f64,
    gpept_hybrid_f64,
    gpept_hybrid_with_constants_f64,
    gpiet_f64,
    gpiet_with_constants_f64,
    gpiet_hybrid_f64,
    gpiet_hybrid_with_constants_f64,
    ctvtot_f64,
    ctvtot_with_constants_f64,
    gpgrxyb_batch_with_constants_f64,
    gpgrxyb_f64,
    gpgrgeo_batch_with_constants_f64,
    gpgrgeo_f64,
    gpgrp_batch_with_constants_f64,
    gpgrp_f64,
    diagnose_geopotential_gradient_batch_f64,
    diagnose_pressure_gradient_force_batch_f64,
    gpcty_batch_with_constants_f64,
    gpcty_f64,
    gppwc_presh_batch_with_constants_f64,
    gppwc_hybrid_batch_with_constants_f64,
    gptco3_delp_batch_with_constants_f64,
    gptco3_hybrid_batch_with_constants_f64,
    gprcp_kappa_f64,
    gprcp_kappa_with_constants_f64,
    diagnose_potential_vorticity_f64,
    diagnose_potential_vorticity_with_constants_f64
);

macro_rules! define_vertical_free_b {
    ($T:ty, $doc:literal, $f0:ident, $f1:ident, $f2:ident, $f3:ident, $f4:ident, $f5:ident, $f6:ident, $f7:ident, $f8:ident, $f9:ident, $f10:ident, $f11:ident, $f12:ident, $f13:ident, $f14:ident, $f15:ident, $f16:ident, $f17:ident, $f18:ident, $f19:ident, $f20:ident, $f21:ident, $f22:ident, $f23:ident, $f24:ident, $f25:ident, $f26:ident, $f27:ident, $f28:ident, $f29:ident, $f30:ident, $f31:ident, $f32:ident, $f33:ident, $f34:ident, $f35:ident, $f36:ident, $f37:ident, $f38:ident, $f39:ident, $f40:ident, $f41:ident, $f42:ident, $f43:ident, $f44:ident, $f45:ident, $f46:ident, $f47:ident, $f48:ident, $f49:ident, $f50:ident, $f51:ident, $f52:ident, $f53:ident, $f54:ident, $f55:ident, $f56:ident, $f57:ident) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gprh`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f0(temperature: &[$T], specific_humidity: &[$T], pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool, water_only: bool, clip: bool, rh_min: f64, rh_max: f64) -> Result<Vec<$T>> {
            gprh::<$T>(temperature, specific_humidity, pressure, ncol, nlev, pressure_is_1d, water_only, clip, rh_min, rh_max)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gprh_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f1(temperature: &[$T], specific_humidity: &[$T], pressure: &[f64], ncol: usize, nlev: usize, pressure_is_1d: bool, water_only: bool, clip: bool, rh_min: f64, rh_max: f64, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gprh_with_constants::<$T>(temperature, specific_humidity, pressure, ncol, nlev, pressure_is_1d, water_only, clip, rh_min, rh_max, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gprh_hybrid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f2(temperature: &[$T], specific_humidity: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], water_only: bool, clip: bool, rh_min: f64, rh_max: f64) -> Result<Vec<$T>> {
            gprh_hybrid::<$T>(temperature, specific_humidity, ncol, nlev, ak, bk, ps, water_only, clip, rh_min, rh_max)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`gprh_hybrid_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f3(temperature: &[$T], specific_humidity: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], water_only: bool, clip: bool, rh_min: f64, rh_max: f64, constants: &ThermodynamicConstants) -> Result<Vec<$T>> {
            gprh_hybrid_with_constants::<$T>(temperature, specific_humidity, ncol, nlev, ak, bk, ps, water_only, clip, rh_min, rh_max, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`mass_streamfunction_hybrid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f4(wind: &[$T], n_outer: usize, nlev: usize, hmap: &MsfHorizontalMap, ak: &[f64], bk: &[f64], ps: &[f64], target_pressures_pa: &[f64], below_surface: BelowSurfacePolicy, skipna: bool, barotropic_wind: Option<&[f64]>, constants: &ThermodynamicConstants) -> Result<Vec<f64>> {
            mass_streamfunction_hybrid::<$T>(wind, n_outer, nlev, hmap, ak, bk, ps, target_pressures_pa, below_surface, skipna, barotropic_wind, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ocean_potential_density_typed`].")]
        #[inline(never)]
        pub fn $f5(temperature: &[$T], salinity: &[$T], pressure_dbar: Option<&[$T]>, p_ref_dbar: f64, eos: OceanEos, anomaly: bool) -> Result<Vec<$T>> {
            ocean_potential_density_typed::<$T>(temperature, salinity, pressure_dbar, p_ref_dbar, eos, anomaly)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ocean_vertical_interp_depth_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f6(values: &[$T], n_outer: usize, nlev: usize, n_inner: usize, src_z: StridedLayout<'_, $T>, dst_z: StridedLayout<'_, $T>, nout: usize, method: OceanDepthMethod, extrapolate: OceanExtrapolateMode, bottom_depth: Option<SurfaceLayout<'_, $T>>, positive_down: Option<bool>) -> Result<Vec<$T>> {
            ocean_vertical_interp_depth_strided::<$T>(values, n_outer, nlev, n_inner, src_z, dst_z, nout, method, extrapolate, bottom_depth, positive_down)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ocean_vertical_interp_depth`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f7(values: &[$T], ncol: usize, nlev: usize, src_z: StridedLayout<'_, $T>, dst_z: StridedLayout<'_, $T>, nout: usize, method: OceanDepthMethod, extrapolate: OceanExtrapolateMode, bottom_depth: Option<&[$T]>) -> Result<Vec<$T>> {
            ocean_vertical_interp_depth::<$T>(values, ncol, nlev, src_z, dst_z, nout, method, extrapolate, bottom_depth)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ocean_conservative_remap_depth_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f8(values: &[$T], n_outer: usize, nlev: usize, n_inner: usize, src_edges: StridedLayout<'_, $T>, dst_edges: StridedLayout<'_, $T>, nout: usize, bottom_depth: Option<SurfaceLayout<'_, $T>>, positive_down: Option<bool>) -> Result<Vec<$T>> {
            ocean_conservative_remap_depth_strided::<$T>(values, n_outer, nlev, n_inner, src_edges, dst_edges, nout, bottom_depth, positive_down)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ocean_conservative_remap_depth`].")]
        #[inline(never)]
        pub fn $f9(values: &[$T], ncol: usize, nlev: usize, src_edges: StridedLayout<'_, $T>, dst_edges: StridedLayout<'_, $T>, nout: usize, bottom_depth: Option<&[$T]>) -> Result<Vec<$T>> {
            ocean_conservative_remap_depth::<$T>(values, ncol, nlev, src_edges, dst_edges, nout, bottom_depth)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ocean_sigma_to_depth_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f10(s_levels: &[$T], bathymetry: SurfaceLayout<'_, $T>, ssh: Option<SurfaceLayout<'_, $T>>, n_outer: usize, n_inner: usize, cs: Option<&[$T]>, hc: f64, vtransform: u8, positive_down: bool) -> Result<Vec<$T>> {
            ocean_sigma_to_depth_strided::<$T>(s_levels, bathymetry, ssh, n_outer, n_inner, cs, hc, vtransform, positive_down)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ocean_vertical_interp_sigma_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f11(values: &[$T], n_outer: usize, nlev: usize, n_inner: usize, src_z: StridedLayout<'_, $T>, s_levels: &[$T], bathymetry: SurfaceLayout<'_, $T>, ssh: Option<SurfaceLayout<'_, $T>>, cs: Option<&[$T]>, hc: f64, vtransform: u8, method: OceanDepthMethod, conservative: bool, extrapolate: OceanExtrapolateMode, positive_down: Option<bool>) -> Result<Vec<$T>> {
            ocean_vertical_interp_sigma_strided::<$T>(values, n_outer, nlev, n_inner, src_z, s_levels, bathymetry, ssh, cs, hc, vtransform, method, conservative, extrapolate, positive_down)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ocean_vertical_interp_isopycnal_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f12(values: StridedLayout<'_, $T>, density: StridedLayout<'_, $T>, n_outer: usize, nlev: usize, n_inner: usize, target_sigma: StridedLayout<'_, $T>, nout: usize, method: OceanDepthMethod, inversion_mode: IsopycnalInversionMode, extrapolate: OceanExtrapolateMode) -> Result<Vec<$T>> {
            ocean_vertical_interp_isopycnal_strided::<$T>(values, density, n_outer, nlev, n_inner, target_sigma, nout, method, inversion_mode, extrapolate)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`ocean_vertical_interp_isopycnal`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f13(values: StridedLayout<'_, $T>, density: &[$T], ncol: usize, nlev: usize, target_sigma: &[$T], method: OceanDepthMethod, inversion_mode: IsopycnalInversionMode, extrapolate: OceanExtrapolateMode) -> Result<Vec<$T>> {
            ocean_vertical_interp_isopycnal::<$T>(values, density, ncol, nlev, target_sigma, method, inversion_mode, extrapolate)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`pressure_pp2dint`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f14(values: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], levels: &[f64], log_pressure: bool) -> Result<Vec<$T>> {
            pressure_pp2dint::<$T>(values, ncol, nlev, ak, bk, ps, levels, log_pressure)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_pressure_pp2dint`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f15(values: &[$T], ncol: usize, nlev: usize, nout: usize, ak: &[f64], bk: &[f64], ps: &[f64], targets: &[f64], log_pressure: bool) -> Result<Vec<$T>> {
            column_pressure_pp2dint::<$T>(values, ncol, nlev, nout, ak, bk, ps, targets, log_pressure)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`pressure_ppq`].")]
        #[inline(never)]
        pub fn $f16(values: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], levels: &[f64]) -> Result<Vec<$T>> {
            pressure_ppq::<$T>(values, ncol, nlev, ak, bk, ps, levels)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`pressure_ppt`].")]
        #[inline(never)]
        pub fn $f17(values: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], levels: &[f64]) -> Result<Vec<$T>> {
            pressure_ppt::<$T>(values, ncol, nlev, ak, bk, ps, levels)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`pressure_ppt_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f18(values: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], levels: &[f64], constants: Option<&ThermodynamicConstants>, extrap: &PpExtrapConfig) -> Result<Vec<$T>> {
            pressure_ppt_with_config::<$T>(values, ncol, nlev, ak, bk, ps, levels, constants, extrap)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`pressure_ppuv`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f19(u: &[$T], v: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], levels: &[f64]) -> Result<(Vec<$T>, Vec<$T>)> {
            pressure_ppuv::<$T>(u, v, ncol, nlev, ak, bk, ps, levels)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_pressure_ppq`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f20(values: &[$T], ncol: usize, nlev: usize, nout: usize, ak: &[f64], bk: &[f64], ps: &[f64], targets: &[f64]) -> Result<Vec<$T>> {
            column_pressure_ppq::<$T>(values, ncol, nlev, nout, ak, bk, ps, targets)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_pressure_ppt`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f21(values: &[$T], ncol: usize, nlev: usize, nout: usize, ak: &[f64], bk: &[f64], ps: &[f64], targets: &[f64]) -> Result<Vec<$T>> {
            column_pressure_ppt::<$T>(values, ncol, nlev, nout, ak, bk, ps, targets)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_pressure_ppt_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f22(values: &[$T], ncol: usize, nlev: usize, nout: usize, ak: &[f64], bk: &[f64], ps: &[f64], targets: &[f64], constants: Option<&ThermodynamicConstants>, extrap: &PpExtrapConfig) -> Result<Vec<$T>> {
            column_pressure_ppt_with_config::<$T>(values, ncol, nlev, nout, ak, bk, ps, targets, constants, extrap)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_pressure_ppuv`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f23(u: &[$T], v: &[$T], ncol: usize, nlev: usize, nout: usize, ak: &[f64], bk: &[f64], ps: &[f64], targets: &[f64]) -> Result<(Vec<$T>, Vec<$T>)> {
            column_pressure_ppuv::<$T>(u, v, ncol, nlev, nout, ak, bk, ps, targets)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`hybrid_pressure_ppq`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f24(values: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], target_ak: &[f64], target_bk: &[f64]) -> Result<Vec<$T>> {
            hybrid_pressure_ppq::<$T>(values, ncol, nlev, ak, bk, ps, target_ak, target_bk)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`hybrid_pressure_ppt`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f25(values: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], target_ak: &[f64], target_bk: &[f64]) -> Result<Vec<$T>> {
            hybrid_pressure_ppt::<$T>(values, ncol, nlev, ak, bk, ps, target_ak, target_bk)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`hybrid_pressure_ppt_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f26(values: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], target_ak: &[f64], target_bk: &[f64], constants: Option<&ThermodynamicConstants>, extrap: &PpExtrapConfig) -> Result<Vec<$T>> {
            hybrid_pressure_ppt_with_config::<$T>(values, ncol, nlev, ak, bk, ps, target_ak, target_bk, constants, extrap)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`hybrid_pressure_ppuv`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f27(u: &[$T], v: &[$T], ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], target_ak: &[f64], target_bk: &[f64]) -> Result<(Vec<$T>, Vec<$T>)> {
            hybrid_pressure_ppuv::<$T>(u, v, ncol, nlev, ak, bk, ps, target_ak, target_bk)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`pressure_ppgeop`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f28(temperature: &[$T], specific_humidity: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], orography_geopotential: &[f64], levels: &[f64], return_height: bool) -> Result<Vec<$T>> {
            pressure_ppgeop::<$T>(temperature, specific_humidity, ncol, nlev, ak, bk, ps, orography_geopotential, levels, return_height)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`pressure_ppgeop_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f29(temperature: &[$T], specific_humidity: Option<&[$T]>, ncol: usize, nlev: usize, ak: &[f64], bk: &[f64], ps: &[f64], orography_geopotential: &[f64], levels: &[f64], return_height: bool, constants: Option<&ThermodynamicConstants>, extrap: &PpExtrapConfig) -> Result<Vec<$T>> {
            pressure_ppgeop_with_config::<$T>(temperature, specific_humidity, ncol, nlev, ak, bk, ps, orography_geopotential, levels, return_height, constants, extrap)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_pressure_ppgeop`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f30(temperature: &[$T], specific_humidity: Option<&[$T]>, ncol: usize, nlev: usize, nout: usize, ak: &[f64], bk: &[f64], ps: &[f64], orography_geopotential: &[f64], targets: &[f64], return_height: bool) -> Result<Vec<$T>> {
            column_pressure_ppgeop::<$T>(temperature, specific_humidity, ncol, nlev, nout, ak, bk, ps, orography_geopotential, targets, return_height)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_pressure_ppgeop_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f31(temperature: &[$T], specific_humidity: Option<&[$T]>, ncol: usize, nlev: usize, nout: usize, ak: &[f64], bk: &[f64], ps: &[f64], orography_geopotential: &[f64], targets: &[f64], return_height: bool, constants: Option<&ThermodynamicConstants>, extrap: &PpExtrapConfig) -> Result<Vec<$T>> {
            column_pressure_ppgeop_with_config::<$T>(temperature, specific_humidity, ncol, nlev, nout, ak, bk, ps, orography_geopotential, targets, return_height, constants, extrap)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_msl_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f32(ps: &[$T], orography_geopotential: &[$T], t_star: &[$T], t0: Option<&[$T]>, bottom_level_pressure: Option<&[f64]>, qnh: bool, constants: Option<&ThermodynamicConstants>, extrap: &PpExtrapConfig) -> Result<Vec<$T>> {
            diagnose_msl_with_config::<$T>(ps, orography_geopotential, t_star, t0, bottom_level_pressure, qnh, constants, extrap)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_qm_limiter`].")]
        #[inline(never)]
        pub fn $f33(pxf: &[$T], zmin: &[$T], zmax: &[$T], vetah: Option<&[f64]>, nlev: usize, ncol: usize, conserve_vertical: bool) -> Result<Vec<$T>> {
            apply_qm_limiter::<$T>(pxf, zmin, zmax, vetah, nlev, ncol, conserve_vertical)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_pressure`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f34(data: &[$T], nbatch: usize, grid: &Sl3dHorizontalGrid, levels: &[f64], target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds) -> Result<Vec<$T>> {
            sl3d_interpolate_pressure::<$T>(data, nbatch, grid, levels, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_pressure_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f35(data: &[$T], nbatch: usize, grid: &Sl3dHorizontalGrid, levels: &[f64], target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds, comad: Sl3dComadWeights<'_>, opts: Sl3dApplyOptions<'_>) -> Result<Vec<$T>> {
            sl3d_interpolate_pressure_with_options::<$T>(data, nbatch, grid, levels, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds, comad, opts)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_pressure_into_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f36(data: &[$T], nbatch: usize, grid: &Sl3dHorizontalGrid, levels: &[f64], target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds, comad: Sl3dComadWeights<'_>, opts: Sl3dApplyOptions<'_>, out: &mut [$T]) -> Result<()> {
            sl3d_interpolate_pressure_into_with_options::<$T>(data, nbatch, grid, levels, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds, comad, opts, out)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_pressure_many`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f37(fields: &[&[$T]], grid: &Sl3dHorizontalGrid, levels: &[f64], target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds) -> Result<Vec<Vec<$T>>> {
            sl3d_interpolate_pressure_many::<$T>(fields, grid, levels, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_pressure_many_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f38(fields: &[&[$T]], grid: &Sl3dHorizontalGrid, levels: &[f64], target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds, comad: Sl3dComadWeights<'_>, opts: Sl3dApplyOptions<'_>) -> Result<Vec<Vec<$T>>> {
            sl3d_interpolate_pressure_many_with_options::<$T>(fields, grid, levels, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds, comad, opts)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_pressure_many_into_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f39(fields: &[&[$T]], grid: &Sl3dHorizontalGrid, levels: &[f64], target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds, comad: Sl3dComadWeights<'_>, opts: Sl3dApplyOptions<'_>, out_slices: &mut [&mut [$T]]) -> Result<()> {
            sl3d_interpolate_pressure_many_into_with_options::<$T>(fields, grid, levels, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds, comad, opts, out_slices)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_hybrid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f40(data: &[$T], nbatch: usize, nlev: usize, grid: &Sl3dHorizontalGrid, ak: &[f64], bk: &[f64], sp: &[$T], sp_shared: bool, target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds) -> Result<Vec<$T>> {
            sl3d_interpolate_hybrid::<$T>(data, nbatch, nlev, grid, ak, bk, sp, sp_shared, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_hybrid_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f41(data: &[$T], nbatch: usize, nlev: usize, grid: &Sl3dHorizontalGrid, ak: &[f64], bk: &[f64], sp: &[$T], sp_shared: bool, target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds, comad: Sl3dComadWeights<'_>, opts: Sl3dApplyOptions<'_>) -> Result<Vec<$T>> {
            sl3d_interpolate_hybrid_with_options::<$T>(data, nbatch, nlev, grid, ak, bk, sp, sp_shared, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds, comad, opts)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_hybrid_into_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f42(data: &[$T], nbatch: usize, nlev: usize, grid: &Sl3dHorizontalGrid, ak: &[f64], bk: &[f64], sp: &[$T], sp_shared: bool, target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds, comad: Sl3dComadWeights<'_>, opts: Sl3dApplyOptions<'_>, out: &mut [$T]) -> Result<()> {
            sl3d_interpolate_hybrid_into_with_options::<$T>(data, nbatch, nlev, grid, ak, bk, sp, sp_shared, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds, comad, opts, out)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_hybrid_many`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f43(fields: &[&[$T]], nlev: usize, grid: &Sl3dHorizontalGrid, ak: &[f64], bk: &[f64], sp: &[$T], target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds) -> Result<Vec<Vec<$T>>> {
            sl3d_interpolate_hybrid_many::<$T>(fields, nlev, grid, ak, bk, sp, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_hybrid_many_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f44(fields: &[&[$T]], nlev: usize, grid: &Sl3dHorizontalGrid, ak: &[f64], bk: &[f64], sp: &[$T], target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds, comad: Sl3dComadWeights<'_>, opts: Sl3dApplyOptions<'_>) -> Result<Vec<Vec<$T>>> {
            sl3d_interpolate_hybrid_many_with_options::<$T>(fields, nlev, grid, ak, bk, sp, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds, comad, opts)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sl3d_interpolate_hybrid_many_into_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f45(fields: &[&[$T]], nlev: usize, grid: &Sl3dHorizontalGrid, ak: &[f64], bk: &[f64], sp: &[$T], target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64], method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds, comad: Sl3dComadWeights<'_>, opts: Sl3dApplyOptions<'_>, out_slices: &mut [&mut [$T]]) -> Result<()> {
            sl3d_interpolate_hybrid_many_into_with_options::<$T>(fields, nlev, grid, ak, bk, sp, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds, comad, opts, out_slices)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_freezing_level_hybrid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f46(temperature: StridedLayout<'_, $T>, specific_humidity: Option<StridedLayout<'_, $T>>, ak: &[f64], bk: &[f64], surface_pressure: SurfaceLayout<'_, $T>, z_sfc: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, target_temp: f64, crossing_mode: FreezingCrossingMode, subfreezing_mode: SubfreezingMode) -> Result<FreezingLevelResult<$T>> {
            diagnose_freezing_level_hybrid::<$T>(temperature, specific_humidity, ak, bk, surface_pressure, z_sfc, n_outer, nlev, n_inner, target_temp, crossing_mode, subfreezing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_freezing_level_hybrid_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f47(temperature: StridedLayout<'_, $T>, specific_humidity: Option<StridedLayout<'_, $T>>, ak: &[f64], bk: &[f64], surface_pressure: SurfaceLayout<'_, $T>, z_sfc: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, target_temp: f64, crossing_mode: FreezingCrossingMode, subfreezing_mode: SubfreezingMode, constants: &ThermodynamicConstants) -> Result<FreezingLevelResult<$T>> {
            diagnose_freezing_level_hybrid_with_constants::<$T>(temperature, specific_humidity, ak, bk, surface_pressure, z_sfc, n_outer, nlev, n_inner, target_temp, crossing_mode, subfreezing_mode, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_freezing_level_pressure`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f48(temperature: StridedLayout<'_, $T>, pressure: StridedLayout<'_, $T>, geopotential_height: Option<StridedLayout<'_, $T>>, specific_humidity: Option<StridedLayout<'_, $T>>, z_sfc: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, target_temp: f64, crossing_mode: FreezingCrossingMode, subfreezing_mode: SubfreezingMode) -> Result<FreezingLevelResult<$T>> {
            diagnose_freezing_level_pressure::<$T>(temperature, pressure, geopotential_height, specific_humidity, z_sfc, n_outer, nlev, n_inner, target_temp, crossing_mode, subfreezing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_freezing_level_pressure_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f49(temperature: StridedLayout<'_, $T>, pressure: StridedLayout<'_, $T>, geopotential_height: Option<StridedLayout<'_, $T>>, specific_humidity: Option<StridedLayout<'_, $T>>, z_sfc: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, target_temp: f64, crossing_mode: FreezingCrossingMode, subfreezing_mode: SubfreezingMode, constants: &ThermodynamicConstants) -> Result<FreezingLevelResult<$T>> {
            diagnose_freezing_level_pressure_with_constants::<$T>(temperature, pressure, geopotential_height, specific_humidity, z_sfc, n_outer, nlev, n_inner, target_temp, crossing_mode, subfreezing_mode, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_wind_gust`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f50(u10: &[$T], v10: Option<&[$T]>, u_star: Option<&[$T]>, roughness_length: Option<&[$T]>, obukhov_length: Option<&[$T]>, t2m: Option<&[$T]>, t_skin: Option<&[$T]>, u850: Option<&[$T]>, v850: Option<&[$T]>, u950: Option<&[$T]>, v950: Option<&[$T]>, convective_precip: Option<&[$T]>, c_ugn: f64, c_conv: f64, pbl_height: f64, default_roughness: f64, conv_precip_threshold: f64, conv_precip_scale: f64) -> Result<Vec<$T>> {
            diagnose_wind_gust::<$T>(u10, v10, u_star, roughness_length, obukhov_length, t2m, t_skin, u850, v850, u950, v950, convective_precip, c_ugn, c_conv, pbl_height, default_roughness, conv_precip_threshold, conv_precip_scale)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_wind_gust_with_config`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f51(u10: &[$T], v10: Option<&[$T]>, u_star: Option<&[$T]>, roughness_length: Option<&[$T]>, obukhov_length: Option<&[$T]>, t2m: Option<&[$T]>, t_skin: Option<&[$T]>, u850: Option<&[$T]>, v850: Option<&[$T]>, u950: Option<&[$T]>, v950: Option<&[$T]>, convective_precip: Option<&[$T]>, config: &WindGustConfig, constants: Option<&ThermodynamicConstants>) -> Result<Vec<$T>> {
            diagnose_wind_gust_with_config::<$T>(u10, v10, u_star, roughness_length, obukhov_length, t2m, t_skin, u850, v850, u950, v950, convective_precip, config, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_precipitation_type_hybrid_with_thresholds`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f52(temperature: StridedLayout<'_, $T>, specific_humidity: Option<StridedLayout<'_, $T>>, ak: &[f64], bk: &[f64], surface_pressure: SurfaceLayout<'_, $T>, t_sfc: Option<SurfaceLayout<'_, $T>>, precip: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, use_wet_bulb: bool, precip_threshold: f64, constants: Option<&ThermodynamicConstants>, thresholds: &PtypeThresholds) -> Result<Vec<i32>> {
            diagnose_precipitation_type_hybrid_with_thresholds::<$T>(temperature, specific_humidity, ak, bk, surface_pressure, t_sfc, precip, n_outer, nlev, n_inner, use_wet_bulb, precip_threshold, constants, thresholds)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_precipitation_type_pressure_with_thresholds`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f53(temperature: StridedLayout<'_, $T>, pressure: StridedLayout<'_, $T>, specific_humidity: Option<StridedLayout<'_, $T>>, t_sfc: Option<SurfaceLayout<'_, $T>>, precip: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, use_wet_bulb: bool, precip_threshold: f64, constants: Option<&ThermodynamicConstants>, thresholds: &PtypeThresholds) -> Result<Vec<i32>> {
            diagnose_precipitation_type_pressure_with_thresholds::<$T>(temperature, pressure, specific_humidity, t_sfc, precip, n_outer, nlev, n_inner, use_wet_bulb, precip_threshold, constants, thresholds)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cloud_base_hybrid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f54(cloud_cover: StridedLayout<'_, $T>, ak: &[f64], bk: &[f64], surface_pressure: SurfaceLayout<'_, $T>, temperature: Option<StridedLayout<'_, $T>>, specific_humidity: Option<StridedLayout<'_, $T>>, z_sfc: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, base_threshold: f64, ceiling_threshold: f64, lcl_fallback: bool, interpolate: bool) -> Result<CloudBaseResult<$T>> {
            diagnose_cloud_base_hybrid::<$T>(cloud_cover, ak, bk, surface_pressure, temperature, specific_humidity, z_sfc, n_outer, nlev, n_inner, base_threshold, ceiling_threshold, lcl_fallback, interpolate)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cloud_base_hybrid_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f55(cloud_cover: StridedLayout<'_, $T>, ak: &[f64], bk: &[f64], surface_pressure: SurfaceLayout<'_, $T>, temperature: Option<StridedLayout<'_, $T>>, specific_humidity: Option<StridedLayout<'_, $T>>, z_sfc: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, base_threshold: f64, ceiling_threshold: f64, lcl_fallback: bool, interpolate: bool, constants: &ThermodynamicConstants) -> Result<CloudBaseResult<$T>> {
            diagnose_cloud_base_hybrid_with_constants::<$T>(cloud_cover, ak, bk, surface_pressure, temperature, specific_humidity, z_sfc, n_outer, nlev, n_inner, base_threshold, ceiling_threshold, lcl_fallback, interpolate, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cloud_base_pressure`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f56(cloud_cover: StridedLayout<'_, $T>, pressure: Option<StridedLayout<'_, $T>>, height: Option<StridedLayout<'_, $T>>, temperature: Option<StridedLayout<'_, $T>>, specific_humidity: Option<StridedLayout<'_, $T>>, z_sfc: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, base_threshold: f64, ceiling_threshold: f64, lcl_fallback: bool, interpolate: bool) -> Result<CloudBaseResult<$T>> {
            diagnose_cloud_base_pressure::<$T>(cloud_cover, pressure, height, temperature, specific_humidity, z_sfc, n_outer, nlev, n_inner, base_threshold, ceiling_threshold, lcl_fallback, interpolate)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cloud_base_pressure_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f57(cloud_cover: StridedLayout<'_, $T>, pressure: Option<StridedLayout<'_, $T>>, height: Option<StridedLayout<'_, $T>>, temperature: Option<StridedLayout<'_, $T>>, specific_humidity: Option<StridedLayout<'_, $T>>, z_sfc: Option<SurfaceLayout<'_, $T>>, n_outer: usize, nlev: usize, n_inner: usize, base_threshold: f64, ceiling_threshold: f64, lcl_fallback: bool, interpolate: bool, constants: &ThermodynamicConstants) -> Result<CloudBaseResult<$T>> {
            diagnose_cloud_base_pressure_with_constants::<$T>(cloud_cover, pressure, height, temperature, specific_humidity, z_sfc, n_outer, nlev, n_inner, base_threshold, ceiling_threshold, lcl_fallback, interpolate, constants)
        }

    };
}

define_vertical_free_b!(
    f32,
    "f32",
    gprh_f32,
    gprh_with_constants_f32,
    gprh_hybrid_f32,
    gprh_hybrid_with_constants_f32,
    mass_streamfunction_hybrid_f32,
    ocean_potential_density_typed_f32,
    ocean_vertical_interp_depth_strided_f32,
    ocean_vertical_interp_depth_f32,
    ocean_conservative_remap_depth_strided_f32,
    ocean_conservative_remap_depth_f32,
    ocean_sigma_to_depth_strided_f32,
    ocean_vertical_interp_sigma_strided_f32,
    ocean_vertical_interp_isopycnal_strided_f32,
    ocean_vertical_interp_isopycnal_f32,
    pressure_pp2dint_f32,
    column_pressure_pp2dint_f32,
    pressure_ppq_f32,
    pressure_ppt_f32,
    pressure_ppt_with_config_f32,
    pressure_ppuv_f32,
    column_pressure_ppq_f32,
    column_pressure_ppt_f32,
    column_pressure_ppt_with_config_f32,
    column_pressure_ppuv_f32,
    hybrid_pressure_ppq_f32,
    hybrid_pressure_ppt_f32,
    hybrid_pressure_ppt_with_config_f32,
    hybrid_pressure_ppuv_f32,
    pressure_ppgeop_f32,
    pressure_ppgeop_with_config_f32,
    column_pressure_ppgeop_f32,
    column_pressure_ppgeop_with_config_f32,
    diagnose_msl_with_config_f32,
    apply_qm_limiter_f32,
    sl3d_interpolate_pressure_f32,
    sl3d_interpolate_pressure_with_options_f32,
    sl3d_interpolate_pressure_into_with_options_f32,
    sl3d_interpolate_pressure_many_f32,
    sl3d_interpolate_pressure_many_with_options_f32,
    sl3d_interpolate_pressure_many_into_with_options_f32,
    sl3d_interpolate_hybrid_f32,
    sl3d_interpolate_hybrid_with_options_f32,
    sl3d_interpolate_hybrid_into_with_options_f32,
    sl3d_interpolate_hybrid_many_f32,
    sl3d_interpolate_hybrid_many_with_options_f32,
    sl3d_interpolate_hybrid_many_into_with_options_f32,
    diagnose_freezing_level_hybrid_f32,
    diagnose_freezing_level_hybrid_with_constants_f32,
    diagnose_freezing_level_pressure_f32,
    diagnose_freezing_level_pressure_with_constants_f32,
    diagnose_wind_gust_f32,
    diagnose_wind_gust_with_config_f32,
    diagnose_precipitation_type_hybrid_with_thresholds_f32,
    diagnose_precipitation_type_pressure_with_thresholds_f32,
    diagnose_cloud_base_hybrid_f32,
    diagnose_cloud_base_hybrid_with_constants_f32,
    diagnose_cloud_base_pressure_f32,
    diagnose_cloud_base_pressure_with_constants_f32
);
define_vertical_free_b!(
    f64,
    "f64",
    gprh_f64,
    gprh_with_constants_f64,
    gprh_hybrid_f64,
    gprh_hybrid_with_constants_f64,
    mass_streamfunction_hybrid_f64,
    ocean_potential_density_typed_f64,
    ocean_vertical_interp_depth_strided_f64,
    ocean_vertical_interp_depth_f64,
    ocean_conservative_remap_depth_strided_f64,
    ocean_conservative_remap_depth_f64,
    ocean_sigma_to_depth_strided_f64,
    ocean_vertical_interp_sigma_strided_f64,
    ocean_vertical_interp_isopycnal_strided_f64,
    ocean_vertical_interp_isopycnal_f64,
    pressure_pp2dint_f64,
    column_pressure_pp2dint_f64,
    pressure_ppq_f64,
    pressure_ppt_f64,
    pressure_ppt_with_config_f64,
    pressure_ppuv_f64,
    column_pressure_ppq_f64,
    column_pressure_ppt_f64,
    column_pressure_ppt_with_config_f64,
    column_pressure_ppuv_f64,
    hybrid_pressure_ppq_f64,
    hybrid_pressure_ppt_f64,
    hybrid_pressure_ppt_with_config_f64,
    hybrid_pressure_ppuv_f64,
    pressure_ppgeop_f64,
    pressure_ppgeop_with_config_f64,
    column_pressure_ppgeop_f64,
    column_pressure_ppgeop_with_config_f64,
    diagnose_msl_with_config_f64,
    apply_qm_limiter_f64,
    sl3d_interpolate_pressure_f64,
    sl3d_interpolate_pressure_with_options_f64,
    sl3d_interpolate_pressure_into_with_options_f64,
    sl3d_interpolate_pressure_many_f64,
    sl3d_interpolate_pressure_many_with_options_f64,
    sl3d_interpolate_pressure_many_into_with_options_f64,
    sl3d_interpolate_hybrid_f64,
    sl3d_interpolate_hybrid_with_options_f64,
    sl3d_interpolate_hybrid_into_with_options_f64,
    sl3d_interpolate_hybrid_many_f64,
    sl3d_interpolate_hybrid_many_with_options_f64,
    sl3d_interpolate_hybrid_many_into_with_options_f64,
    diagnose_freezing_level_hybrid_f64,
    diagnose_freezing_level_hybrid_with_constants_f64,
    diagnose_freezing_level_pressure_f64,
    diagnose_freezing_level_pressure_with_constants_f64,
    diagnose_wind_gust_f64,
    diagnose_wind_gust_with_config_f64,
    diagnose_precipitation_type_hybrid_with_thresholds_f64,
    diagnose_precipitation_type_pressure_with_thresholds_f64,
    diagnose_cloud_base_hybrid_f64,
    diagnose_cloud_base_hybrid_with_constants_f64,
    diagnose_cloud_base_pressure_f64,
    diagnose_cloud_base_pressure_with_constants_f64
);

macro_rules! define_vertical_multi_free {
    ($T:ty, $doc:literal,
        $cumsum:ident, $colint:ident, $tcwv:ident, $ivt:ident, $colen:ident,
        $cremap_p:ident, $cremap_hp:ident, $cremap_ph:ident,
        $msf_p1d:ident, $vvel:ident, $vvel_fused:ident
    ) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_cumsum_strided_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $cumsum(
            values: &[$T], n_outer: usize, nlev: usize, n_inner: usize,
            coord: VerticalCoordAny<'_>, p_top: BoundSpec<'_>, p_bottom: BoundSpec<'_>,
            config: ColumnCumsumConfig, constants: &ThermodynamicConstants,
        ) -> Result<Vec<$T>> {
            match coord {
                VerticalCoordAny::F32(c) => column_cumsum_strided_with_constants::<$T, f32>(values, n_outer, nlev, n_inner, c, p_top, p_bottom, config, constants),
                VerticalCoordAny::F64(c) => column_cumsum_strided_with_constants::<$T, f64>(values, n_outer, nlev, n_inner, c, p_top, p_bottom, config, constants),
            }
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`column_integral_strided_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $colint(
            values: &[$T], n_outer: usize, nlev: usize, n_inner: usize,
            coord: VerticalCoordAny<'_>, p_top: BoundSpec<'_>, p_bottom: BoundSpec<'_>,
            config: ColumnIntegralConfig, constants: &ThermodynamicConstants,
        ) -> Result<Vec<$T>> {
            match coord {
                VerticalCoordAny::F32(c) => column_integral_strided_with_constants::<$T, f32>(values, n_outer, nlev, n_inner, c, p_top, p_bottom, config, constants),
                VerticalCoordAny::F64(c) => column_integral_strided_with_constants::<$T, f64>(values, n_outer, nlev, n_inner, c, p_top, p_bottom, config, constants),
            }
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_tcwv_strided_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $tcwv(
            q: &[$T], n_outer: usize, nlev: usize, n_inner: usize,
            coord: VerticalCoordAny<'_>, p_top: BoundSpec<'_>, p_bottom: BoundSpec<'_>,
            skipna: bool, constants: &ThermodynamicConstants,
        ) -> Result<Vec<$T>> {
            match coord {
                VerticalCoordAny::F32(c) => diagnose_tcwv_strided_with_constants::<$T, f32>(q, n_outer, nlev, n_inner, c, p_top, p_bottom, skipna, constants),
                VerticalCoordAny::F64(c) => diagnose_tcwv_strided_with_constants::<$T, f64>(q, n_outer, nlev, n_inner, c, p_top, p_bottom, skipna, constants),
            }
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_ivt_strided_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $ivt(
            q: &[$T], u: &[$T], v: &[$T], n_outer: usize, nlev: usize, n_inner: usize,
            coord: VerticalCoordAny<'_>, p_top: BoundSpec<'_>, p_bottom: BoundSpec<'_>,
            skipna: bool, constants: &ThermodynamicConstants,
        ) -> Result<(Vec<$T>, Vec<$T>, Vec<$T>)> {
            match coord {
                VerticalCoordAny::F32(c) => diagnose_ivt_strided_with_constants::<$T, f32>(q, u, v, n_outer, nlev, n_inner, c, p_top, p_bottom, skipna, constants),
                VerticalCoordAny::F64(c) => diagnose_ivt_strided_with_constants::<$T, f64>(q, u, v, n_outer, nlev, n_inner, c, p_top, p_bottom, skipna, constants),
            }
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_column_energy_strided_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $colen(
            t: &[$T], q: Option<&[$T]>, phi: Option<&[$T]>, u: Option<&[$T]>, v: Option<&[$T]>,
            orog: BoundSpec<'_>, n_outer: usize, nlev: usize, n_inner: usize,
            coord: VerticalCoordAny<'_>, p_top: BoundSpec<'_>, p_bottom: BoundSpec<'_>,
            skipna: bool, constants: &ThermodynamicConstants,
        ) -> Result<ColumnEnergyResult<$T>> {
            match coord {
                VerticalCoordAny::F32(c) => diagnose_column_energy_strided_with_constants::<$T, f32>(t, q, phi, u, v, orog, n_outer, nlev, n_inner, c, p_top, p_bottom, skipna, constants),
                VerticalCoordAny::F64(c) => diagnose_column_energy_strided_with_constants::<$T, f64>(t, q, phi, u, v, orog, n_outer, nlev, n_inner, c, p_top, p_bottom, skipna, constants),
            }
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`conservative_remap_pressures_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $cremap_p(
            values: &[$T], n_outer: usize, nlev: usize, n_inner: usize,
            p_half_src: FloatSliceAny<'_>, src_is_1d: bool, p_half_tgt: FloatSliceAny<'_>, nout: usize, tgt_is_1d: bool,
            config: ConservativeRemapConfig,
        ) -> Result<Vec<$T>> {
            match (p_half_src, p_half_tgt) {
                (FloatSliceAny::F32(s), FloatSliceAny::F32(t)) => conservative_remap_pressures_strided::<$T, f32>(values, n_outer, nlev, n_inner, s, src_is_1d, t, nout, tgt_is_1d, config),
                (FloatSliceAny::F64(s), FloatSliceAny::F64(t)) => conservative_remap_pressures_strided::<$T, f64>(values, n_outer, nlev, n_inner, s, src_is_1d, t, nout, tgt_is_1d, config),
                _ => Err(fullpos_core::FullposError::InvalidArgument(
                    "p_half_src and p_half_tgt must have matching float precision".to_owned(),
                )),
            }
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`conservative_remap_hybrid_to_pressures_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $cremap_hp(
            values: &[$T], n_outer: usize, nlev: usize, n_inner: usize,
            ak_src: &[f64], bk_src: &[f64], ps_src: &[f64],
            p_half_tgt: FloatSliceAny<'_>, nout: usize, tgt_is_1d: bool,
            config: ConservativeRemapConfig,
        ) -> Result<Vec<$T>> {
            match p_half_tgt {
                FloatSliceAny::F32(t) => conservative_remap_hybrid_to_pressures_strided::<$T, f32>(values, n_outer, nlev, n_inner, ak_src, bk_src, ps_src, t, nout, tgt_is_1d, config),
                FloatSliceAny::F64(t) => conservative_remap_hybrid_to_pressures_strided::<$T, f64>(values, n_outer, nlev, n_inner, ak_src, bk_src, ps_src, t, nout, tgt_is_1d, config),
            }
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`conservative_remap_pressures_to_hybrid_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $cremap_ph(
            values: &[$T], n_outer: usize, nlev: usize, n_inner: usize,
            p_half_src: FloatSliceAny<'_>, src_is_1d: bool,
            ak_tgt: &[f64], bk_tgt: &[f64], ps_tgt: &[f64],
            config: ConservativeRemapConfig,
        ) -> Result<Vec<$T>> {
            match p_half_src {
                FloatSliceAny::F32(s) => conservative_remap_pressures_to_hybrid_strided::<$T, f32>(values, n_outer, nlev, n_inner, s, src_is_1d, ak_tgt, bk_tgt, ps_tgt, config),
                FloatSliceAny::F64(s) => conservative_remap_pressures_to_hybrid_strided::<$T, f64>(values, n_outer, nlev, n_inner, s, src_is_1d, ak_tgt, bk_tgt, ps_tgt, config),
            }
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`mass_streamfunction_pressure_1d`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $msf_p1d(
            wind: &[$T], n_outer: usize, nlev: usize, hmap: &MsfHorizontalMap,
            pressures: &[f64], is_full: bool, ps: Option<&[f64]>,
            target_pressures_pa: Option<&[f64]>, below_surface: BelowSurfacePolicy,
            skipna: bool, barotropic_wind: Option<&[f64]>, constants: &ThermodynamicConstants,
        ) -> Result<Vec<f64>> {
            mass_streamfunction_pressure_1d::<$T, f64>(wind, n_outer, nlev, hmap, pressures, is_full, ps, target_pressures_pa, below_surface, skipna, barotropic_wind, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`vertical_velocity_strided`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $vvel(
            div: &[$T], u_grad_lnps: Option<&[$T]>, dlnps_dt: Option<&[f64]>,
            temperature: Option<&[$T]>, specific_humidity: Option<&[$T]>,
            n_outer: usize, nlev: usize, n_inner: usize,
            coord: VerticalCoordAny<'_>, config: VerticalVelocityConfig,
            constants: &ThermodynamicConstants,
        ) -> Result<Vec<$T>> {
            match coord {
                VerticalCoordAny::F32(c) => vertical_velocity_strided::<$T, f32>(div, u_grad_lnps, dlnps_dt, temperature, specific_humidity, n_outer, nlev, n_inner, c, config, constants),
                VerticalCoordAny::F64(c) => vertical_velocity_strided::<$T, f64>(div, u_grad_lnps, dlnps_dt, temperature, specific_humidity, n_outer, nlev, n_inner, c, config, constants),
            }
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`vertical_velocity_strided_fused`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $vvel_fused(
            div: &[$T], fused: FusedUGradLnps<'_, $T>, dlnps_dt: Option<&[f64]>,
            temperature: Option<&[$T]>, specific_humidity: Option<&[$T]>,
            n_outer: usize, nlev: usize, n_inner: usize,
            coord: VerticalCoordAny<'_>, config: VerticalVelocityConfig,
            constants: &ThermodynamicConstants,
        ) -> Result<Vec<$T>> {
            match coord {
                VerticalCoordAny::F32(c) => vertical_velocity_strided_fused::<$T, f32>(div, fused, dlnps_dt, temperature, specific_humidity, n_outer, nlev, n_inner, c, config, constants),
                VerticalCoordAny::F64(c) => vertical_velocity_strided_fused::<$T, f64>(div, fused, dlnps_dt, temperature, specific_humidity, n_outer, nlev, n_inner, c, config, constants),
            }
        }
    };
}

define_vertical_multi_free!(
    f32,
    "f32",
    column_cumsum_strided_with_constants_f32,
    column_integral_strided_with_constants_f32,
    diagnose_tcwv_strided_with_constants_f32,
    diagnose_ivt_strided_with_constants_f32,
    diagnose_column_energy_strided_with_constants_f32,
    conservative_remap_pressures_strided_f32,
    conservative_remap_hybrid_to_pressures_strided_f32,
    conservative_remap_pressures_to_hybrid_strided_f32,
    mass_streamfunction_pressure_1d_f32,
    vertical_velocity_strided_f32,
    vertical_velocity_strided_fused_f32
);

define_vertical_multi_free!(
    f64,
    "f64",
    column_cumsum_strided_with_constants_f64,
    column_integral_strided_with_constants_f64,
    diagnose_tcwv_strided_with_constants_f64,
    diagnose_ivt_strided_with_constants_f64,
    diagnose_column_energy_strided_with_constants_f64,
    conservative_remap_pressures_strided_f64,
    conservative_remap_hybrid_to_pressures_strided_f64,
    conservative_remap_pressures_to_hybrid_strided_f64,
    mass_streamfunction_pressure_1d_f64,
    vertical_velocity_strided_f64,
    vertical_velocity_strided_fused_f64
);

macro_rules! impl_vertical_plans_and_streaming_concrete {
    ($T:ty, $doc:literal,
        $from_hyb:ident, $from_hyb_c:ident, $apply_opts:ident, $apply_into:ident,
        $upd:ident, $upd_fused:ident, $fin_c:ident,
        $upd_hyb:ident, $upd_delp:ident, $upd_hyb_pw:ident, $upd_delp_pw:ident,
        $adv_hyb:ident, $adv_p:ident,
        $upd_sc:ident, $upd_ivt:ident, $upd_en:ident,
        $upd_b_hyb:ident, $upd_b_p:ident,
        $upd_hum:ident
    ) => {
        impl Sl3dPlan {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`Sl3dPlan::from_hybrid`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $from_hyb(
                grid: &Sl3dHorizontalGrid, ak: &[f64], bk: &[f64], sp: &[$T], nlev: usize,
                target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64],
                method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds,
            ) -> Result<Self> {
                Self::from_hybrid::<$T>(grid, ak, bk, sp, nlev, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`Sl3dPlan::from_hybrid_with_comad`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $from_hyb_c(
                grid: &Sl3dHorizontalGrid, ak: &[f64], bk: &[f64], sp: &[$T], nlev: usize,
                target_lats_rad: &[f64], target_lons_rad: &[f64], target_levels: &[f64],
                method: Sl3dMethod, stencil: Sl3dStencil, log_p: bool, bounds: Sl3dBounds,
                comad: Sl3dComadWeights<'_>,
            ) -> Result<Self> {
                Self::from_hybrid_with_comad::<$T>(grid, ak, bk, sp, nlev, target_lats_rad, target_lons_rad, target_levels, method, stencil, log_p, bounds, comad)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`Sl3dPlan::apply_batch_with_options`].")]
            #[inline(never)]
            pub fn $apply_opts(&self, data: &[$T], nbatch: usize, opts: Sl3dApplyOptions<'_>) -> Result<Vec<$T>> {
                self.apply_batch_with_options::<$T>(data, nbatch, opts)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`Sl3dPlan::apply_batch_into_with_options`].")]
            #[inline(never)]
            pub fn $apply_into(&self, data: &[$T], nbatch: usize, out: &mut [$T], opts: Sl3dApplyOptions<'_>) -> Result<()> {
                self.apply_batch_into_with_options::<$T>(data, nbatch, out, opts)
            }
        }

        impl StreamingColumnCumsumState {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingColumnCumsumState::update_chunk`].")]
            #[inline(never)]
            pub fn $upd(&mut self, values_chunk: &[$T], chunk_levels: usize, k_start: Option<usize>, k_stop: Option<usize>) -> Result<Vec<$T>> {
                self.update_chunk::<$T>(values_chunk, chunk_levels, k_start, k_stop)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingColumnCumsumState::finalize_with_consume`].")]
            #[inline(never)]
            pub fn $fin_c(&mut self, consume: bool) -> Result<Vec<$T>> {
                self.finalize_with_consume::<$T>(consume)
            }
        }

        impl StreamingMassStreamfunctionState {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingMassStreamfunctionState::update_chunk`].")]
            #[inline(never)]
            pub fn $upd(&mut self, wind_chunk: &[$T], chunk_levels: usize, k_start: Option<usize>, k_stop: Option<usize>) -> Result<()> {
                self.update_chunk::<$T>(wind_chunk, chunk_levels, k_start, k_stop)
            }
        }

        impl StreamingVerticalVelocityState {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingVerticalVelocityState::update_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd(&mut self, div_chunk: &[$T], u_grad_lnps_chunk: Option<&[$T]>, temperature_chunk: Option<&[$T]>, specific_humidity_chunk: Option<&[$T]>, chunk_levels: usize, k_start: Option<usize>, k_stop: Option<usize>) -> Result<Vec<$T>> {
                self.update_chunk::<$T>(div_chunk, u_grad_lnps_chunk, temperature_chunk, specific_humidity_chunk, chunk_levels, k_start, k_stop)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingVerticalVelocityState::update_chunk_fused`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd_fused(&mut self, div_chunk: &[$T], fused: FusedUGradLnps<'_, $T>, temperature_chunk: Option<&[$T]>, specific_humidity_chunk: Option<&[$T]>, chunk_levels: usize, k_start: Option<usize>, k_stop: Option<usize>) -> Result<Vec<$T>> {
                self.update_chunk_fused::<$T>(div_chunk, fused, temperature_chunk, specific_humidity_chunk, chunk_levels, k_start, k_stop)
            }
        }

        impl StreamingColumnTracerAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingColumnTracerAccumulator::update_hybrid_chunk`].")]
            #[inline(never)]
            pub fn $upd_hyb(&mut self, k_start: usize, k_stop: usize, tracer_chunk: &[$T]) -> Result<()> {
                self.update_hybrid_chunk::<$T>(k_start, k_stop, tracer_chunk)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingColumnTracerAccumulator::update_delp_chunk`].")]
            #[inline(never)]
            pub fn $upd_delp(&mut self, k_start: usize, k_stop: usize, tracer_chunk: &[$T], delp_chunk: &[$T]) -> Result<()> {
                self.update_delp_chunk::<$T>(k_start, k_stop, tracer_chunk, delp_chunk)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingColumnTracerAccumulator::update_hybrid_chunk_pwch`].")]
            #[inline(never)]
            pub fn $upd_hyb_pw(&mut self, k_start: usize, k_stop: usize, tracer_chunk: &[$T]) -> Result<Vec<$T>> {
                self.update_hybrid_chunk_pwch::<$T>(k_start, k_stop, tracer_chunk)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingColumnTracerAccumulator::update_delp_chunk_pwch`].")]
            #[inline(never)]
            pub fn $upd_delp_pw(&mut self, k_start: usize, k_stop: usize, tracer_chunk: &[$T], delp_chunk: &[$T]) -> Result<Vec<$T>> {
                self.update_delp_chunk_pwch::<$T>(k_start, k_stop, tracer_chunk, delp_chunk)
            }
        }

        impl HydrostaticStreamState {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`HydrostaticStreamState::advance_hybrid_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $adv_hyb(&mut self, k_start: usize, k_stop: usize, t_chunk: &[$T], q_chunk: Option<&[$T]>, n_outer: usize, n_inner: usize, phi_full_out: Option<&mut [f64]>) -> Result<()> {
                self.advance_hybrid_chunk::<$T>(k_start, k_stop, t_chunk, q_chunk, n_outer, n_inner, phi_full_out)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`HydrostaticStreamState::advance_pressure_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $adv_p(&mut self, k_start: usize, k_stop: usize, t_chunk: &[$T], q_chunk: Option<&[$T]>, p_half_chunk: FloatSliceAny<'_>, p_is_1d: bool, n_outer: usize, n_inner: usize, phi_full_out: Option<&mut [f64]>) -> Result<()> {
                match p_half_chunk {
                    FloatSliceAny::F32(p) => self.advance_pressure_chunk::<$T, f32>(k_start, k_stop, t_chunk, q_chunk, p, p_is_1d, n_outer, n_inner, phi_full_out),
                    FloatSliceAny::F64(p) => self.advance_pressure_chunk::<$T, f64>(k_start, k_stop, t_chunk, q_chunk, p, p_is_1d, n_outer, n_inner, phi_full_out),
                }
            }
        }

        impl StreamingColumnIntegralAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingColumnIntegralAccumulator::update_scalar_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd_sc(&mut self, k_start: usize, k_stop: usize, values_chunk: &[$T], p_chunk: Option<FloatSliceAny<'_>>, p_is_1d: bool, n_outer: usize, n_inner: usize) -> Result<()> {
                match p_chunk {
                    None => self.update_scalar_chunk::<$T, f64>(k_start, k_stop, values_chunk, None, p_is_1d, n_outer, n_inner),
                    Some(FloatSliceAny::F32(p)) => self.update_scalar_chunk::<$T, f32>(k_start, k_stop, values_chunk, Some(p), p_is_1d, n_outer, n_inner),
                    Some(FloatSliceAny::F64(p)) => self.update_scalar_chunk::<$T, f64>(k_start, k_stop, values_chunk, Some(p), p_is_1d, n_outer, n_inner),
                }
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingColumnIntegralAccumulator::update_ivt_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd_ivt(&mut self, k_start: usize, k_stop: usize, q_chunk: &[$T], u_chunk: &[$T], v_chunk: &[$T], p_chunk: Option<FloatSliceAny<'_>>, p_is_1d: bool, n_outer: usize, n_inner: usize) -> Result<()> {
                match p_chunk {
                    None => self.update_ivt_chunk::<$T, f64>(k_start, k_stop, q_chunk, u_chunk, v_chunk, None, p_is_1d, n_outer, n_inner),
                    Some(FloatSliceAny::F32(p)) => self.update_ivt_chunk::<$T, f32>(k_start, k_stop, q_chunk, u_chunk, v_chunk, Some(p), p_is_1d, n_outer, n_inner),
                    Some(FloatSliceAny::F64(p)) => self.update_ivt_chunk::<$T, f64>(k_start, k_stop, q_chunk, u_chunk, v_chunk, Some(p), p_is_1d, n_outer, n_inner),
                }
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingColumnIntegralAccumulator::update_energy_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd_en(&mut self, k_start: usize, k_stop: usize, t_chunk: &[$T], q_chunk: Option<&[$T]>, phi_chunk: Option<FloatSliceAny<'_>>, u_chunk: Option<&[$T]>, v_chunk: Option<&[$T]>, p_chunk: Option<FloatSliceAny<'_>>, p_is_1d: bool, n_outer: usize, n_inner: usize) -> Result<()> {
                match (phi_chunk, p_chunk) {
                    (None, None) => self.update_energy_chunk::<$T, f64, f64>(k_start, k_stop, t_chunk, q_chunk, None, u_chunk, v_chunk, None, p_is_1d, n_outer, n_inner),
                    (None, Some(FloatSliceAny::F32(p))) => self.update_energy_chunk::<$T, f64, f32>(k_start, k_stop, t_chunk, q_chunk, None, u_chunk, v_chunk, Some(p), p_is_1d, n_outer, n_inner),
                    (None, Some(FloatSliceAny::F64(p))) => self.update_energy_chunk::<$T, f64, f64>(k_start, k_stop, t_chunk, q_chunk, None, u_chunk, v_chunk, Some(p), p_is_1d, n_outer, n_inner),
                    (Some(FloatSliceAny::F32(phi)), None) => self.update_energy_chunk::<$T, f32, f64>(k_start, k_stop, t_chunk, q_chunk, Some(phi), u_chunk, v_chunk, None, p_is_1d, n_outer, n_inner),
                    (Some(FloatSliceAny::F32(phi)), Some(FloatSliceAny::F32(p))) => self.update_energy_chunk::<$T, f32, f32>(k_start, k_stop, t_chunk, q_chunk, Some(phi), u_chunk, v_chunk, Some(p), p_is_1d, n_outer, n_inner),
                    (Some(FloatSliceAny::F32(phi)), Some(FloatSliceAny::F64(p))) => self.update_energy_chunk::<$T, f32, f64>(k_start, k_stop, t_chunk, q_chunk, Some(phi), u_chunk, v_chunk, Some(p), p_is_1d, n_outer, n_inner),
                    (Some(FloatSliceAny::F64(phi)), None) => self.update_energy_chunk::<$T, f64, f64>(k_start, k_stop, t_chunk, q_chunk, Some(phi), u_chunk, v_chunk, None, p_is_1d, n_outer, n_inner),
                    (Some(FloatSliceAny::F64(phi)), Some(FloatSliceAny::F32(p))) => self.update_energy_chunk::<$T, f64, f32>(k_start, k_stop, t_chunk, q_chunk, Some(phi), u_chunk, v_chunk, Some(p), p_is_1d, n_outer, n_inner),
                    (Some(FloatSliceAny::F64(phi)), Some(FloatSliceAny::F64(p))) => self.update_energy_chunk::<$T, f64, f64>(k_start, k_stop, t_chunk, q_chunk, Some(phi), u_chunk, v_chunk, Some(p), p_is_1d, n_outer, n_inner),
                }
            }
        }

        impl StreamingBudgetAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingBudgetAccumulator::update_hybrid_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd_b_hyb(&mut self, k_start: usize, k_stop: usize, u_chunk: &[$T], v_chunk: &[$T], q_chunk: &[$T], t_chunk: &[$T], phi_chunk: Option<FloatSliceAny<'_>>, n_outer: usize, n_inner: usize) -> Result<()> {
                match phi_chunk {
                    None => self.update_hybrid_chunk::<$T, f64>(k_start, k_stop, u_chunk, v_chunk, q_chunk, t_chunk, None, n_outer, n_inner),
                    Some(FloatSliceAny::F32(phi)) => self.update_hybrid_chunk::<$T, f32>(k_start, k_stop, u_chunk, v_chunk, q_chunk, t_chunk, Some(phi), n_outer, n_inner),
                    Some(FloatSliceAny::F64(phi)) => self.update_hybrid_chunk::<$T, f64>(k_start, k_stop, u_chunk, v_chunk, q_chunk, t_chunk, Some(phi), n_outer, n_inner),
                }
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingBudgetAccumulator::update_pressure_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd_b_p(&mut self, k_start: usize, k_stop: usize, u_chunk: &[$T], v_chunk: &[$T], q_chunk: &[$T], t_chunk: &[$T], p_half_chunk: FloatSliceAny<'_>, p_is_1d: bool, phi_chunk: Option<FloatSliceAny<'_>>, n_outer: usize, n_inner: usize) -> Result<()> {
                match (p_half_chunk, phi_chunk) {
                    (FloatSliceAny::F32(p), None) => self.update_pressure_chunk::<$T, f32, f64>(k_start, k_stop, u_chunk, v_chunk, q_chunk, t_chunk, p, p_is_1d, None, n_outer, n_inner),
                    (FloatSliceAny::F32(p), Some(FloatSliceAny::F32(phi))) => self.update_pressure_chunk::<$T, f32, f32>(k_start, k_stop, u_chunk, v_chunk, q_chunk, t_chunk, p, p_is_1d, Some(phi), n_outer, n_inner),
                    (FloatSliceAny::F32(p), Some(FloatSliceAny::F64(phi))) => self.update_pressure_chunk::<$T, f32, f64>(k_start, k_stop, u_chunk, v_chunk, q_chunk, t_chunk, p, p_is_1d, Some(phi), n_outer, n_inner),
                    (FloatSliceAny::F64(p), None) => self.update_pressure_chunk::<$T, f64, f64>(k_start, k_stop, u_chunk, v_chunk, q_chunk, t_chunk, p, p_is_1d, None, n_outer, n_inner),
                    (FloatSliceAny::F64(p), Some(FloatSliceAny::F32(phi))) => self.update_pressure_chunk::<$T, f64, f32>(k_start, k_stop, u_chunk, v_chunk, q_chunk, t_chunk, p, p_is_1d, Some(phi), n_outer, n_inner),
                    (FloatSliceAny::F64(p), Some(FloatSliceAny::F64(phi))) => self.update_pressure_chunk::<$T, f64, f64>(k_start, k_stop, u_chunk, v_chunk, q_chunk, t_chunk, p, p_is_1d, Some(phi), n_outer, n_inner),
                }
            }
        }

        impl StreamingConservativeRemapAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingConservativeRemapAccumulator::update_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, q_chunk: &[$T], src_p_half_chunk: Option<FloatSliceAny<'_>>, p_is_1d: bool, n_outer: usize, n_inner: usize) -> Result<()> {
                match src_p_half_chunk {
                    None => self.update_chunk::<$T, f64>(k_start, k_stop, q_chunk, None, p_is_1d, n_outer, n_inner),
                    Some(FloatSliceAny::F32(p)) => self.update_chunk::<$T, f32>(k_start, k_stop, q_chunk, Some(p), p_is_1d, n_outer, n_inner),
                    Some(FloatSliceAny::F64(p)) => self.update_chunk::<$T, f64>(k_start, k_stop, q_chunk, Some(p), p_is_1d, n_outer, n_inner),
                }
            }
        }

        impl StreamingVerticalInterpAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingVerticalInterpAccumulator::update_chunk`].")]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, f0_chunk: &[$T], f1_chunk: Option<&[$T]>, n_outer: usize, n_inner: usize) -> Result<()> {
                self.update_chunk::<$T>(k_start, k_stop, f0_chunk, f1_chunk, n_outer, n_inner)
            }
        }

        impl StreamingOceanVerticalAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingOceanVerticalAccumulator::update_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, values_chunk: &[$T], coord_chunk: FloatSliceAny<'_>, coord_is_1d: bool, temp_chunk: Option<&[$T]>, sal_chunk: Option<&[$T]>, n_outer: usize, n_inner: usize) -> Result<()> {
                match coord_chunk {
                    FloatSliceAny::F32(c) => self.update_chunk::<$T, f32>(k_start, k_stop, values_chunk, c, coord_is_1d, temp_chunk, sal_chunk, n_outer, n_inner),
                    FloatSliceAny::F64(c) => self.update_chunk::<$T, f64>(k_start, k_stop, values_chunk, c, coord_is_1d, temp_chunk, sal_chunk, n_outer, n_inner),
                }
            }
        }

        impl StreamingFreezingLevelAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingFreezingLevelAccumulator::update_chunk`].")]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, t_chunk: &[$T], q_chunk: Option<&[$T]>, n_outer: usize, n_inner: usize) -> Result<bool> {
                self.update_chunk::<$T>(k_start, k_stop, t_chunk, q_chunk, n_outer, n_inner)
            }
        }

        impl StreamingCloudBaseAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingCloudBaseAccumulator::update_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, cc_chunk: &[$T], t_chunk: &[$T], q_chunk: Option<&[$T]>, n_outer: usize, n_inner: usize) -> Result<bool> {
                self.update_chunk::<$T>(k_start, k_stop, cc_chunk, t_chunk, q_chunk, n_outer, n_inner)
            }
        }

        impl StreamingSrhAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingSrhAccumulator::update_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, u_chunk: &[$T], v_chunk: &[$T], t_chunk: &[$T], q_chunk: Option<&[$T]>, n_outer: usize, n_inner: usize) -> Result<bool> {
                self.update_chunk::<$T>(k_start, k_stop, u_chunk, v_chunk, t_chunk, q_chunk, n_outer, n_inner)
            }
        }

        impl StreamingWindGustAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingWindGustAccumulator::update_chunk`].")]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, u_chunk: &[$T], v_chunk: &[$T], n_outer: usize, n_inner: usize) -> Result<bool> {
                self.update_chunk::<$T>(k_start, k_stop, u_chunk, v_chunk, n_outer, n_inner)
            }
        }

        impl StreamingPrecipitationTypeAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingPrecipitationTypeAccumulator::update_chunk`].")]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, t_chunk: &[$T], precip_rate: Option<&[f64]>, n_outer: usize, n_inner: usize) -> Result<bool> {
                self.update_chunk::<$T>(k_start, k_stop, t_chunk, precip_rate, n_outer, n_inner)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingPrecipitationTypeAccumulator::update_chunk_with_humidity`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $upd_hum(&mut self, k_start: usize, k_stop: usize, t_chunk: &[$T], q_chunk: Option<&[$T]>, precip_rate: Option<&[f64]>, n_outer: usize, n_inner: usize) -> Result<bool> {
                self.update_chunk_with_humidity::<$T>(k_start, k_stop, t_chunk, q_chunk, precip_rate, n_outer, n_inner)
            }
        }

        impl StreamingCapeCinAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingCapeCinAccumulator::update_chunk`].")]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, t_chunk: &[$T], q_chunk: &[$T], n_outer: usize, n_inner: usize) -> Result<bool> {
                self.update_chunk::<$T>(k_start, k_stop, t_chunk, q_chunk, n_outer, n_inner)
            }
        }

        impl StreamingTropopauseAccumulator {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingTropopauseAccumulator::update_chunk`].")]
            #[inline(never)]
            pub fn $upd(&mut self, k_start: usize, k_stop: usize, t_chunk: &[$T], n_outer: usize, n_inner: usize) -> Result<bool> {
                self.update_chunk::<$T>(k_start, k_stop, t_chunk, n_outer, n_inner)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingTropopauseAccumulator::update_chunk_with_humidity`].")]
            #[inline(never)]
            pub fn $upd_hum(&mut self, k_start: usize, k_stop: usize, t_chunk: &[$T], q_chunk: Option<&[$T]>, n_outer: usize, n_inner: usize) -> Result<bool> {
                self.update_chunk_with_humidity::<$T>(k_start, k_stop, t_chunk, q_chunk, n_outer, n_inner)
            }
        }
    };
}

impl_vertical_plans_and_streaming_concrete!(
    f32,
    "f32",
    from_hybrid_f32,
    from_hybrid_with_comad_f32,
    apply_batch_with_options_f32,
    apply_batch_into_with_options_f32,
    update_chunk_f32,
    update_chunk_fused_f32,
    finalize_with_consume_f32,
    update_hybrid_chunk_f32,
    update_delp_chunk_f32,
    update_hybrid_chunk_pwch_f32,
    update_delp_chunk_pwch_f32,
    advance_hybrid_chunk_f32,
    advance_pressure_chunk_f32,
    update_scalar_chunk_f32,
    update_ivt_chunk_f32,
    update_energy_chunk_f32,
    update_hybrid_chunk_f32,
    update_pressure_chunk_f32,
    update_chunk_with_humidity_f32
);

impl_vertical_plans_and_streaming_concrete!(
    f64,
    "f64",
    from_hybrid_f64,
    from_hybrid_with_comad_f64,
    apply_batch_with_options_f64,
    apply_batch_into_with_options_f64,
    update_chunk_f64,
    update_chunk_fused_f64,
    finalize_with_consume_f64,
    update_hybrid_chunk_f64,
    update_delp_chunk_f64,
    update_hybrid_chunk_pwch_f64,
    update_delp_chunk_pwch_f64,
    advance_hybrid_chunk_f64,
    advance_pressure_chunk_f64,
    update_scalar_chunk_f64,
    update_ivt_chunk_f64,
    update_energy_chunk_f64,
    update_hybrid_chunk_f64,
    update_pressure_chunk_f64,
    update_chunk_with_humidity_f64
);

/// Non-generic `f64` constructor wrappers for streaming states that accept generic pressure slices.
impl StreamingColumnCumsumState {
    /// Non-generic `f64` entry point for [`StreamingColumnCumsumState::new_pressure_1d`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_pressure_1d_f64(
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        pressures: &[f64],
        is_full: bool,
        ps: Option<&[f64]>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        config: ColumnCumsumConfig,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        Self::new_pressure_1d::<f64>(
            n_outer, nlev, n_inner, pressures, is_full, ps, p_top, p_bottom, config, constants,
        )
    }
}

impl StreamingMassStreamfunctionState {
    /// Non-generic `f64` entry point for [`StreamingMassStreamfunctionState::new_pressure_1d`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_pressure_1d_f64(
        n_outer: usize,
        nlev: usize,
        hmap: MsfHorizontalMap,
        pressures: &[f64],
        is_full: bool,
        ps: Option<&[f64]>,
        target_pressures_pa: &[f64],
        direction: StreamDirection,
        below_surface: BelowSurfacePolicy,
        skipna: bool,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        Self::new_pressure_1d::<f64>(
            n_outer,
            nlev,
            hmap,
            pressures,
            is_full,
            ps,
            target_pressures_pa,
            direction,
            below_surface,
            skipna,
            constants,
        )
    }
}

impl StreamingVerticalVelocityState {
    /// Non-generic `f64` entry point for [`StreamingVerticalVelocityState::new_pressure_1d`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_pressure_1d_f64(
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        pressures: &[f64],
        is_full: bool,
        ps: Option<&[f64]>,
        config: VerticalVelocityConfig,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        Self::new_pressure_1d::<f64>(
            n_outer, nlev, n_inner, pressures, is_full, ps, config, constants,
        )
    }
}

impl StreamingColumnIntegralAccumulator {
    /// Non-generic `f64` entry point for [`StreamingColumnIntegralAccumulator::new_half_pressure_1d`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_half_pressure_1d_f64(
        mode: StreamingColumnIntegralMode,
        ncol: usize,
        p_half_1d: &[f64],
        ps: Option<&[f64]>,
        phis: Option<&[f64]>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_half_pressure_1d::<f64>(
            mode,
            ncol,
            p_half_1d,
            ps,
            phis,
            p_top,
            p_bottom,
            constants,
            input_itemsize,
        )
    }

    /// Non-generic `f64` entry point for [`StreamingColumnIntegralAccumulator::new_full_pressure_1d`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_full_pressure_1d_f64(
        mode: StreamingColumnIntegralMode,
        ncol: usize,
        p_full_1d: &[f64],
        ps: Option<&[f64]>,
        phis: Option<&[f64]>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_full_pressure_1d::<f64>(
            mode,
            ncol,
            p_full_1d,
            ps,
            phis,
            p_top,
            p_bottom,
            constants,
            input_itemsize,
        )
    }
}

impl StreamingConservativeRemapAccumulator {
    /// Non-generic `f64` entry point for [`StreamingConservativeRemapAccumulator::new_hybrid_to_pressures`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_hybrid_to_pressures_f64(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        tgt_p_half: &[f64],
        tgt_is_1d: bool,
        nout: usize,
        config: ConservativeRemapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_hybrid_to_pressures::<f64>(
            ak,
            bk,
            ps,
            tgt_p_half,
            tgt_is_1d,
            nout,
            config,
            input_itemsize,
        )
    }

    /// Non-generic `f64` entry point for [`StreamingConservativeRemapAccumulator::new_pressures`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_pressures_f64(
        ncol: usize,
        nlev: usize,
        src_p_half_1d: Option<&[f64]>,
        tgt_p_half: &[f64],
        tgt_is_1d: bool,
        nout: usize,
        config: ConservativeRemapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_pressures::<f64>(
            ncol,
            nlev,
            src_p_half_1d,
            tgt_p_half,
            tgt_is_1d,
            nout,
            config,
            input_itemsize,
        )
    }

    /// Non-generic `f64` entry point for [`StreamingConservativeRemapAccumulator::new_pressures_to_hybrid`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_pressures_to_hybrid_f64(
        ncol: usize,
        nlev: usize,
        src_p_half_1d: Option<&[f64]>,
        tgt_ak: &[f64],
        tgt_bk: &[f64],
        tgt_ps: &[f64],
        config: ConservativeRemapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_pressures_to_hybrid::<f64>(
            ncol,
            nlev,
            src_p_half_1d,
            tgt_ak,
            tgt_bk,
            tgt_ps,
            config,
            input_itemsize,
        )
    }
}

impl StreamingVerticalInterpAccumulator {
    /// Non-generic `f64` entry point for [`StreamingVerticalInterpAccumulator::new_hybrid_with_extrap`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_hybrid_with_extrap_f64(
        mode: VerticalStreamInterpMode,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orog: Option<&[f64]>,
        target_pressures: &[f64],
        target_is_1d: bool,
        nout: usize,
        constants: ThermodynamicConstants,
        extrap: PpExtrapConfig,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new_hybrid_with_extrap::<f64>(
            mode,
            ak,
            bk,
            ps,
            orog,
            target_pressures,
            target_is_1d,
            nout,
            constants,
            extrap,
            input_itemsize,
        )
    }
}

impl StreamingOceanVerticalAccumulator {
    /// Non-generic `f64` entry point for [`StreamingOceanVerticalAccumulator::new`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn new_f64(
        mode: OceanStreamMode,
        ncol: usize,
        nlev: usize,
        dst_coords: &[f64],
        dst_is_1d: bool,
        nout: usize,
        bottom_depth: Option<&[f64]>,
        positive_down: bool,
        input_itemsize: usize,
    ) -> Result<Self> {
        Self::new::<f64>(
            mode,
            ncol,
            nlev,
            dst_coords,
            dst_is_1d,
            nout,
            bottom_depth,
            positive_down,
            input_itemsize,
        )
    }
}

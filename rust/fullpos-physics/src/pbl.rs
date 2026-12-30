//! Planetary boundary layer (PBL) structure, inversion strength, turbulence EDR,
//! refractivity ducting, and turbulent orographic form drag diagnostics following
//! ECMWF OpenIFS CY49R1.
//!
//! Implements:
//! - `vdfdpbl.F90`: bulk Richardson PBL height (`diagnose_pbl_height*`, `StreamingPblHeightAccumulator`)
//! - `vdfeis.F90`: Wood & Bretherton (2006) Estimated Inversion Strength and marine BL inversion
//!   (`diagnose_eis*`, `diagnose_inversion_strength*`, `StreamingInversionAccumulator`)
//! - `vdfhghtn.F90`: layer-to-layer Richardson number (`diagnose_layer_richardson*`) and
//!   convective velocity scale `w_*` (`diagnose_convective_velocity_scale*`)
//! - `diag_turb.F90`: Sharman & Pearson (2017) operational EDR and Ellrod-1 / 3D frontogenesis
//!   turbulence diagnostics (`diagnose_turbulence_edr*`, `diagnose_cat_ellrod*`)
//! - `ductdia.F90`: Lopez (2008) / Turton (1988) atmospheric refractivity and radar ducting
//!   (`diagnose_refractivity_ducting*`, `StreamingDuctingAccumulator`)
//! - `vdftofdc.F90`: Beljaars et al. (2004) turbulent orographic form drag (`diagnose_tofd*`)

use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::streaming::{
    ensure_not_consumed, reset_vec_with, should_parallelize, take_or_clone_vec, StreamDirection,
    StreamingAccumulator, StreamingMemoryEstimate, STREAM_TILE_COLS,
};
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, CustomThermo, DefaultThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use fullpos_core::{
    clamp_max_nan, clamp_min_nan, clamp_nan, min_nan, split_col_tiles, split_float_col_tiles,
    split_opt_col_tiles, ColTileMut, FloatColTileMut, FloatSliceMut, FloatSliceRef, FullposError,
    FullposFloat, Result,
};

fn split_opt_float_col_tiles(
    slice: Option<FloatSliceMut<'_>>,
    nlev: usize,
    ncol: usize,
    tile_cols: usize,
) -> Result<Vec<Option<FloatColTileMut<'_>>>> {
    match slice {
        Some(s) => Ok(split_float_col_tiles(s, nlev, ncol, tile_cols)?
            .into_iter()
            .map(Some)
            .collect()),
        None => Ok((0..ncol.div_ceil(tile_cols)).map(|_| None).collect()),
    }
}
use rayon::prelude::*;

use crate::execution::{
    adaptive_tile_plan, validate_and_update_bottom_up_chunks, validate_top_down_field,
    BottomUpOrderField, VerticalOrder,
};
use crate::moist_thermo::{resolve_liquid_tetens, satur_qsat_with_moist_opt, MoistThermoConstants};

/// Gravity scaling factor for non-small-planet OpenIFS CY49R1 (`YOMDYNCORE::RPLRG`).
pub const RPLRG: f64 = 1.0;

// CY49R1 `diag_turb.F90:228-229` writes `**0.3333` as a default REAL (`f32`) literal without `_JPRB`,
// whereas `diag_turb.F90:387` writes `**0.33333_JPRB` in double precision.
const DIAG_TURB_DISS_EXP: f64 = 0.3333_f32 as f64;
const DIAG_TURB_CGWD_EXP: f64 = 0.33333_f64;

/// Precomputed compile-time TOFD scaling factor `ZFACT2` for CY49R1 `VDFTOFDC` defaults.
pub const DEFAULT_TOFD_ZFACT2: f64 = 2.167_441_167_492_185_6e-7_f64;

/// Precomputed compile-time `ZEA` lognormal mapping prefactors for CY49R1 `DIAG_TURB` (TCo1279).
pub const DEFAULT_EDR_ZEA: [f64; 5] = [
    57.335_588_888_965_16_f64,
    36.905_119_164_548_92_f64,
    0.493_631_865_591_272_3_f64,
    0.347_258_877_559_869_95_f64,
    0.667_113_749_275_453_9_f64,
];

/// Precomputed compile-time `ZB` lognormal mapping exponents for CY49R1 `DIAG_TURB` (TCo1279).
pub const DEFAULT_EDR_ZB: [f64; 5] = [
    0.429_929_969_380_396_4_f64,
    0.379_162_593_384_714_36_f64,
    0.321_730_129_145_530_9_f64,
    0.630_964_694_855_303_4_f64,
    0.656_728_876_071_904_3_f64,
];

// ---------------------------------------------------------------------------
// PBL height configuration and validated CY49R1 PBL constants
// ---------------------------------------------------------------------------

/// Configuration for bulk-Richardson / parcel-excess PBL height diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PblHeightConfig {
    /// Critical bulk Richardson number `Ri_c` \[1\] (default `0.25`).
    pub ri_crit: f64,
    /// Unstable convective surface parcel virtual potential temperature excess \[K\] (default `0.5`).
    pub parcel_excess_k: f64,
}

impl Default for PblHeightConfig {
    #[inline]
    fn default() -> Self {
        Self {
            ri_crit: 0.25,
            parcel_excess_k: 0.5,
        }
    }
}

impl PblHeightConfig {
    /// Validate that `ri_crit` is finite and positive and `parcel_excess_k` is finite and
    /// non-negative.
    #[inline]
    pub fn validate(&self) -> Result<()> {
        if !self.ri_crit.is_finite() || self.ri_crit <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "PblHeightConfig.ri_crit must be finite and positive, got {}",
                self.ri_crit
            )));
        }
        if !self.parcel_excess_k.is_finite() || self.parcel_excess_k < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "PblHeightConfig.parcel_excess_k must be finite and non-negative, got {}",
                self.parcel_excess_k
            )));
        }
        Ok(())
    }

    /// Convert this configuration into a full [`PblConstants`] overriding `ri_crit`.
    ///
    /// Note: This is a legacy infallible conversion kept for backwards compatibility; prefer
    /// [`Self::try_to_pbl_constants`] to validate `ri_crit`/`parcel_excess_k` and match the
    /// Python `diagnose_pbl_height` validation contract.
    #[inline]
    pub fn to_pbl_constants(&self) -> PblConstants {
        PblConstants {
            ri_crit: self.ri_crit,
            ..PblConstants::default()
        }
    }

    /// Validate this configuration and convert it into a [`PblConstants`] overriding `ri_crit`.
    ///
    /// Rejects non-default `parcel_excess_k` (`!= 0.5`), matching Python `diagnose_pbl_height`.
    #[inline]
    pub fn try_to_pbl_constants(&self) -> Result<PblConstants> {
        self.validate()?;
        if self.parcel_excess_k != 0.5 {
            return Err(FullposError::InvalidArgument(
                "PblHeightConfig.parcel_excess_k is not used by VDFDPBL (diagnose_pbl_height); \
                 use diagnose_edmf_pbl with ConvectionConstants(vdf_parcel_excess_k=...) instead"
                    .to_string(),
            ));
        }
        Ok(self.to_pbl_constants())
    }
}

/// Validated, immutable runtime constants for CY49R1 PBL structure, EIS, TOFD,
/// refractivity ducting, and turbulence EDR diagnostics.
///
/// Defaults match ECMWF OpenIFS CY49R1 (`VDFDPBL`, `VDFEIS`, `VDFTOFDC`, `DUCTDIA`,
/// and `DIAG_TURB` TCo1279 operational configuration).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PblConstants {
    // --- VDFDPBL / PBL (5) ---
    /// Critical bulk Richardson number `ZRICRI` \[1\] (`VDFDPBL`, default `0.25`).
    pub ri_crit: f64,
    /// Fallback boundary-layer height `ZPARZI * RPLRG` \[m\] (`VDFDPBL`, default `1000.0`).
    pub default_blh_m: f64,
    /// Surface virtual static energy security offset `ZEPS` [J kg-1] (`VDFDPBL`, default `1.0e-10`).
    pub sv_eps: f64,
    /// Minimum squared wind speed / shear security constant `REPDU2` [m2 s-2] (`0.01`).
    pub repdu2: f64,
    /// Layer Richardson overshoot cap `ZRICRI` \[1\] (`VDFHGHTN`, default `50.0`, reserved for EDMF/`CUBASEN` integration).
    pub pbl_ri_cap: f64,
    /// Small-planet gravity scaling factor `RPLRG` \[1\] (`YOMDYNCORE::RPLRG`, default `1.0`).
    pub rplrg: f64,

    // --- VDFEIS / Marine BL Inversion (8) ---
    /// Stratocumulus Estimated Inversion Strength threshold `REISTHSC` \[K\] (`5.0`).
    pub eis_sc_threshold_k: f64,
    /// Espy lifting condensation level coefficient [m K-1] (`VDFEIS`, default `125.0`).
    pub eis_espy_coeff: f64,
    /// Minimum near-surface specific humidity clamp [kg kg-1] (`VDFEIS`, default `1.0e-4`).
    pub eis_q_min: f64,
    /// Espy saturation vapor pressure reference `380.04` \[Pa\] (`VDFEIS`, default `380.04`).
    pub eis_e0_pa: f64,
    /// Reference pressure for potential temperature \[Pa\] (`VDFEIS`, default `1.0e5`).
    pub eis_p_ref_pa: f64,
    /// Upper pressure level target for LTS/EIS (`NJKT6`) \[Pa\] (`70_000.0`).
    pub eis_p_upper_pa: f64,
    /// Mid-tropospheric pressure level target for moist lapse rate (`NJKT4`) \[Pa\] (`85_000.0`).
    pub eis_p_mid_pa: f64,
    /// Maximum altitude ceiling for marine BL temperature inversion search \[m\] (default `3000.0`).
    pub inversion_search_max_z_m: f64,

    // --- VDFTOFDC (13) ---
    /// TOFD amplitude multiplier `RTOFDALPHA` \[1\] (`24.0`).
    pub tofd_alpha: f64,
    /// TOFD beta factor `ZTOFDBETA` \[1\] (`1.0`).
    pub tofd_beta: f64,
    /// TOFD drag coefficient `ZTOFDCMD` \[1\] (`0.005`).
    pub tofd_cmd: f64,
    /// TOFD correlation factor `ZTOFDCORR` \[1\] (`0.6`).
    pub tofd_corr: f64,
    /// TOFD reference wavenumber `k_1` [m-1] (`0.003`).
    pub tofd_k1: f64,
    /// TOFD spectral intercept `I_h` \[1\] (`0.00102`).
    pub tofd_ih: f64,
    /// TOFD filter wavenumber `k_flt` [m-1] (`0.00035`).
    pub tofd_kflt: f64,
    /// TOFD spectral exponent `n_1` \[1\] (`-1.9`).
    pub tofd_n1: f64,
    /// TOFD spectral exponent `n_2` \[1\] (`-2.8`).
    pub tofd_n2: f64,
    /// TOFD vertical profile coefficient `I_c` \[1\] (`2.109`).
    pub tofd_ic: f64,
    /// TOFD vertical decay scale `ZTOFDIZ * RPLRG` \[m\] (`1500.0`).
    pub tofd_iz_m: f64,
    /// TOFD height power exponent `ZTOFDIN` \[1\] (`-1.2`).
    pub tofd_in: f64,
    /// TOFD maximum active altitude `ZMAX * RPLRG` \[m\] (`5000.0`).
    pub tofd_zmax_m: f64,
    /// Precomputed `VDFTOFDC` scaling factor `ZFACT2`.
    pub tofd_zfact2: f64,

    // --- DUCTDIA (5) ---
    /// Dry refractivity pressure-temperature coefficient [K hPa-1 / scaled] (`0.776`).
    pub duct_c1: f64,
    /// Moist refractivity vapor coefficient [K^2 hPa-1 / scaled] (`3730.0`).
    pub duct_c2: f64,
    /// Earth curvature critical gradient `0.157` [m-1] (`DUCTDIA`).
    pub duct_earth_curvature: f64,
    /// Maximum height for trapping layer base detection \[m\] (`2500.0`).
    pub duct_zmax_m: f64,
    /// Missing-value sentinel for duct heights and gradients (`-1.0`).
    pub duct_missing_value: f64,

    // --- DIAG_TURB (21) ---
    /// Lognormal EDR mapping intercept `ZC1` (`-2.572`).
    pub edr_c1: f64,
    /// Lognormal EDR mapping slope `ZC2` (`0.5087`).
    pub edr_c2: f64,
    /// Convective GWD TKE-to-EDR constant `ZC_EPS` (`1.0`).
    pub edr_c_eps: f64,
    /// Turbulent dissipation cube-root exponent (`diag_turb.F90:228-229`, `0.3333_f32 as f64`).
    pub diag_turb_diss_exp: f64,
    /// Convective GWD TKE cube-root exponent (`diag_turb.F90:387`, `0.33333`).
    pub diag_turb_cgwd_exp: f64,
    /// Operational turbulent dissipation CAT scaling factor (`0.66`).
    pub edr_cat_scale: f64,
    /// Ellrod-1 CAT scaling factor (`0.86`).
    pub edr_ellrod_scale: f64,
    /// Ellrod-1 lognormal expected value (`-15.4`).
    pub edr_ev_ellrod: f64,
    /// Ellrod-1 lognormal variance parameter `ZSD(1)` (`1.40`).
    pub edr_sd_ellrod: f64,
    /// 3D frontogenesis lognormal expected value (`-16.3`).
    pub edr_ev_f3d: f64,
    /// 3D frontogenesis lognormal variance parameter `ZSD(2)` (`1.80`).
    pub edr_sd_f3d: f64,
    /// Mountain wave turbulence lognormal expected value (`-5.80`).
    pub edr_ev_mwt: f64,
    /// Mountain wave turbulence lognormal variance parameter `ZSD(3)` (`2.50`).
    pub edr_sd_mwt: f64,
    /// Convective GWD lognormal expected value (`-2.4`).
    pub edr_ev_gwd: f64,
    /// Convective GWD lognormal variance parameter `ZSD(4)` (`0.65`).
    pub edr_sd_gwd: f64,
    /// Turbulent dissipation lognormal expected value (`-3.3`).
    pub edr_ev_turb: f64,
    /// Turbulent dissipation lognormal variance parameter `ZSD(5)` (`0.6`).
    pub edr_sd_turb: f64,
    /// Maximum capping orography height for MWT scaling \[m\] (`2750.0`).
    pub edr_orog_max_m: f64,
    /// Minimum subgrid orography standard deviation for MWT activation \[m\] (`10.0`).
    pub edr_orog_std_min_m: f64,
    /// 5-element `ZEA` lognormal mapping prefactors for `DIAG_TURB`.
    pub edr_zea: [f64; 5],
    /// 5-element `ZB` lognormal mapping exponents for `DIAG_TURB`.
    pub edr_zb: [f64; 5],
}

const DEFAULT_PBL_CONSTANTS: PblConstants = PblConstants {
    ri_crit: 0.25,
    default_blh_m: 1000.0,
    sv_eps: 1.0e-10,
    repdu2: 0.01,
    pbl_ri_cap: 50.0,
    rplrg: RPLRG,
    eis_sc_threshold_k: 5.0,
    eis_espy_coeff: 125.0,
    eis_q_min: 1.0e-4,
    eis_e0_pa: 380.04,
    eis_p_ref_pa: 1.0e5,
    eis_p_upper_pa: 70_000.0,
    eis_p_mid_pa: 85_000.0,
    inversion_search_max_z_m: 3000.0,
    tofd_alpha: 24.0,
    tofd_beta: 1.0,
    tofd_cmd: 0.005,
    tofd_corr: 0.6,
    tofd_k1: 0.003,
    tofd_ih: 0.00102,
    tofd_kflt: 0.00035,
    tofd_n1: -1.9,
    tofd_n2: -2.8,
    tofd_ic: 2.109,
    tofd_iz_m: 1500.0,
    tofd_in: -1.2,
    tofd_zmax_m: 5000.0,
    tofd_zfact2: DEFAULT_TOFD_ZFACT2,
    duct_c1: 0.776,
    duct_c2: 3730.0,
    duct_earth_curvature: 0.157,
    duct_zmax_m: 2500.0,
    duct_missing_value: -1.0,
    edr_c1: -2.572,
    edr_c2: 0.5087,
    edr_c_eps: 1.0,
    diag_turb_diss_exp: DIAG_TURB_DISS_EXP,
    diag_turb_cgwd_exp: DIAG_TURB_CGWD_EXP,
    edr_cat_scale: 0.66,
    edr_ellrod_scale: 0.86,
    edr_ev_ellrod: -15.4,
    edr_sd_ellrod: 1.40,
    edr_ev_f3d: -16.3,
    edr_sd_f3d: 1.80,
    edr_ev_mwt: -5.80,
    edr_sd_mwt: 2.50,
    edr_ev_gwd: -2.4,
    edr_sd_gwd: 0.65,
    edr_ev_turb: -3.3,
    edr_sd_turb: 0.6,
    edr_orog_max_m: 2750.0,
    edr_orog_std_min_m: 10.0,
    edr_zea: DEFAULT_EDR_ZEA,
    edr_zb: DEFAULT_EDR_ZB,
};

impl Default for PblConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_PBL_CONSTANTS
    }
}

impl PblConstants {
    /// Validate that all 47 fields are finite and satisfy physical positivity/bound invariants.
    pub fn validate(&self) -> Result<()> {
        macro_rules! check_fields {
            (pos: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() || self.$f <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "PblConstants.{} must be finite and positive, got {}",
                        stringify!($f),
                        self.$f
                    )));
                })+
            };
            (nonneg: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() || self.$f < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "PblConstants.{} must be finite and non-negative, got {}",
                        stringify!($f),
                        self.$f
                    )));
                })+
            };
            (fin: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() {
                    return Err(FullposError::InvalidArgument(format!(
                        "PblConstants.{} must be finite, got {}",
                        stringify!($f),
                        self.$f
                    )));
                })+
            };
        }
        check_fields!(
            pos: ri_crit, default_blh_m, repdu2, pbl_ri_cap, rplrg, eis_espy_coeff, eis_q_min,
            eis_e0_pa, eis_p_ref_pa, eis_p_upper_pa, eis_p_mid_pa, inversion_search_max_z_m,
            tofd_k1, tofd_ih, tofd_kflt, tofd_iz_m, tofd_zmax_m,
            duct_earth_curvature, duct_zmax_m, edr_c2, diag_turb_diss_exp, diag_turb_cgwd_exp,
            edr_sd_ellrod, edr_sd_f3d, edr_sd_mwt, edr_sd_gwd, edr_sd_turb
        );
        check_fields!(
            nonneg: sv_eps, tofd_alpha, tofd_beta, tofd_cmd, tofd_corr, tofd_ic, tofd_zfact2,
            duct_c1, duct_c2, edr_c_eps, edr_cat_scale, edr_ellrod_scale,
            edr_orog_max_m, edr_orog_std_min_m
        );
        check_fields!(
            fin: eis_sc_threshold_k, tofd_n1, tofd_n2, tofd_in, duct_missing_value,
            edr_c1, edr_ev_ellrod, edr_ev_f3d, edr_ev_mwt, edr_ev_gwd, edr_ev_turb
        );
        for (i, &val) in self.edr_zea.iter().enumerate() {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PblConstants.edr_zea[{i}] must be finite and positive, got {val}"
                )));
            }
        }
        for (i, &val) in self.edr_zb.iter().enumerate() {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PblConstants.edr_zb[{i}] must be finite and positive, got {val}"
                )));
            }
        }
        Ok(())
    }

    /// Return `true` when every field equals the CY49R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_PBL_CONSTANTS
    }
}

// ---------------------------------------------------------------------------
// Zero-overhead PblConstSource monomorphization (`DefaultPbl` vs `CustomPbl`)
// ---------------------------------------------------------------------------

/// Precomputed constants derived from a validated [`PblConstants`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedPblConstants {
    /// Underlying validated scalar constants.
    pub p: PblConstants,
    /// Precomputed `VDFTOFDC` scaling factor `ZFACT2`.
    pub tofd_zfact2: f64,
    /// Precomputed `DIAG_TURB` lognormal prefactors `ZEA(1..5)`.
    pub edr_zea: [f64; 5],
    /// Precomputed `DIAG_TURB` lognormal exponents `ZB(1..5)`.
    pub edr_zb: [f64; 5],
}

impl ResolvedPblConstants {
    /// Validate `p` and precompute TOFD and EDR mapping coefficients.
    pub fn new(p: PblConstants) -> Result<Self> {
        p.validate()?;
        let tofd_zfact2 = if p.tofd_zfact2 != DEFAULT_TOFD_ZFACT2 {
            p.tofd_zfact2
        } else if p.tofd_alpha != DEFAULT_PBL_CONSTANTS.tofd_alpha
            || p.tofd_beta != DEFAULT_PBL_CONSTANTS.tofd_beta
            || p.tofd_cmd != DEFAULT_PBL_CONSTANTS.tofd_cmd
            || p.tofd_corr != DEFAULT_PBL_CONSTANTS.tofd_corr
            || p.tofd_k1 != DEFAULT_PBL_CONSTANTS.tofd_k1
            || p.tofd_ih != DEFAULT_PBL_CONSTANTS.tofd_ih
            || p.tofd_kflt != DEFAULT_PBL_CONSTANTS.tofd_kflt
            || p.tofd_n1 != DEFAULT_PBL_CONSTANTS.tofd_n1
            || p.tofd_n2 != DEFAULT_PBL_CONSTANTS.tofd_n2
            || p.tofd_ic != DEFAULT_PBL_CONSTANTS.tofd_ic
        {
            let zfact1 =
                p.tofd_k1.powf(p.tofd_n1 - p.tofd_n2) / (p.tofd_ih * p.tofd_kflt.powf(p.tofd_n1));
            p.tofd_alpha * p.tofd_beta * p.tofd_cmd * p.tofd_corr * p.tofd_ic * zfact1
        } else {
            DEFAULT_TOFD_ZFACT2
        };
        if !tofd_zfact2.is_finite() || tofd_zfact2 < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "PblConstants derived tofd_zfact2 must be finite and non-negative, got {tofd_zfact2}"
            )));
        }

        let ev = [
            p.edr_ev_ellrod,
            p.edr_ev_f3d,
            p.edr_ev_mwt,
            p.edr_ev_gwd,
            p.edr_ev_turb,
        ];
        let sd = [
            p.edr_sd_ellrod,
            p.edr_sd_f3d,
            p.edr_sd_mwt,
            p.edr_sd_gwd,
            p.edr_sd_turb,
        ];
        let def_ev = [
            DEFAULT_PBL_CONSTANTS.edr_ev_ellrod,
            DEFAULT_PBL_CONSTANTS.edr_ev_f3d,
            DEFAULT_PBL_CONSTANTS.edr_ev_mwt,
            DEFAULT_PBL_CONSTANTS.edr_ev_gwd,
            DEFAULT_PBL_CONSTANTS.edr_ev_turb,
        ];
        let def_sd = [
            DEFAULT_PBL_CONSTANTS.edr_sd_ellrod,
            DEFAULT_PBL_CONSTANTS.edr_sd_f3d,
            DEFAULT_PBL_CONSTANTS.edr_sd_mwt,
            DEFAULT_PBL_CONSTANTS.edr_sd_gwd,
            DEFAULT_PBL_CONSTANTS.edr_sd_turb,
        ];
        let mut edr_zb = [0.0_f64; 5];
        let mut edr_zea = [0.0_f64; 5];
        for i in 0..5 {
            let base_b_changed = p.edr_c2 != DEFAULT_PBL_CONSTANTS.edr_c2 || sd[i] != def_sd[i];
            let b_derived = if base_b_changed {
                p.edr_c2 / sd[i].sqrt()
            } else {
                DEFAULT_EDR_ZB[i]
            };
            let zb_changed = p.edr_zb[i] != DEFAULT_EDR_ZB[i];
            edr_zb[i] = if zb_changed { p.edr_zb[i] } else { b_derived };
            edr_zea[i] = if p.edr_zea[i] != DEFAULT_EDR_ZEA[i] {
                p.edr_zea[i]
            } else if zb_changed
                || base_b_changed
                || p.edr_c1 != DEFAULT_PBL_CONSTANTS.edr_c1
                || ev[i] != def_ev[i]
            {
                let a = p.edr_c1 - edr_zb[i] * ev[i];
                a.exp()
            } else {
                DEFAULT_EDR_ZEA[i]
            };
            if !edr_zea[i].is_finite() || edr_zea[i] <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PblConstants derived edr_zea[{i}] must be finite and positive, got {}",
                    edr_zea[i]
                )));
            }
            if !edr_zb[i].is_finite() || edr_zb[i] <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PblConstants derived edr_zb[{i}] must be finite and positive, got {}",
                    edr_zb[i]
                )));
            }
        }
        Ok(Self {
            p,
            tofd_zfact2,
            edr_zea,
            edr_zb,
        })
    }
}

/// Zero-sized compile-time default provider for CY49R1 [`PblConstants`].
#[derive(Debug, Clone, Copy)]
pub struct DefaultPbl;

/// Runtime custom constant provider wrapping [`ResolvedPblConstants`].
#[derive(Debug, Clone, Copy)]
pub struct CustomPbl(pub ResolvedPblConstants);

macro_rules! define_pbl_const_source {
    ($($f:ident),+ $(,)?) => {
        /// Zero-overhead constant provider trait for CY49R1 PBL diagnostics.
        pub trait PblConstSource: Copy + Sync {
            $(fn $f(self) -> f64;)+
            fn tofd_zfact2(self) -> f64;
            fn edr_zea(self) -> [f64; 5];
            fn edr_zb(self) -> [f64; 5];
        }
        impl PblConstSource for DefaultPbl {
            $(
                #[inline(always)]
                fn $f(self) -> f64 { DEFAULT_PBL_CONSTANTS.$f }
            )+
            #[inline(always)]
            fn tofd_zfact2(self) -> f64 { DEFAULT_TOFD_ZFACT2 }
            #[inline(always)]
            fn edr_zea(self) -> [f64; 5] { DEFAULT_EDR_ZEA }
            #[inline(always)]
            fn edr_zb(self) -> [f64; 5] { DEFAULT_EDR_ZB }
        }
        impl PblConstSource for CustomPbl {
            $(
                #[inline(always)]
                fn $f(self) -> f64 { self.0.p.$f }
            )+
            #[inline(always)]
            fn tofd_zfact2(self) -> f64 { self.0.tofd_zfact2 }
            #[inline(always)]
            fn edr_zea(self) -> [f64; 5] { self.0.edr_zea }
            #[inline(always)]
            fn edr_zb(self) -> [f64; 5] { self.0.edr_zb }
        }
    };
}

define_pbl_const_source!(
    ri_crit,
    default_blh_m,
    sv_eps,
    repdu2,
    pbl_ri_cap,
    eis_sc_threshold_k,
    eis_espy_coeff,
    eis_q_min,
    eis_e0_pa,
    eis_p_ref_pa,
    eis_p_upper_pa,
    eis_p_mid_pa,
    inversion_search_max_z_m,
    tofd_iz_m,
    tofd_in,
    tofd_zmax_m,
    duct_c1,
    duct_c2,
    duct_earth_curvature,
    duct_zmax_m,
    duct_missing_value,
    edr_c_eps,
    diag_turb_diss_exp,
    diag_turb_cgwd_exp,
    edr_cat_scale,
    edr_ellrod_scale,
    edr_orog_max_m,
    edr_orog_std_min_m,
    rplrg
);

/// Return `true` when kernels can take the compile-time [`DefaultPbl`] fast path.
#[inline]
pub fn use_default_pbl(constants: Option<&PblConstants>) -> bool {
    match constants {
        Some(c) => c.is_default(),
        None => true,
    }
}

/// Resolve optional [`PblConstants`] into a validated [`CustomPbl`].
#[inline]
pub fn resolve_custom_pbl(constants: Option<&PblConstants>) -> Result<CustomPbl> {
    let p = constants.copied().unwrap_or_default();
    Ok(CustomPbl(ResolvedPblConstants::new(p)?))
}

// ---------------------------------------------------------------------------
// Internal validation and tiling dispatch helpers
// ---------------------------------------------------------------------------

#[inline]
fn check_len<T>(name: &str, slice: &[T], expected: usize) -> Result<()> {
    if slice.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected}"),
            format!("{name} length {}", slice.len()),
        ));
    }
    Ok(())
}

#[inline]
fn check_lens<T>(pairs: &[(&str, &[T])], expected: usize) -> Result<()> {
    for &(name, s) in pairs {
        check_len(name, s, expected)?;
    }
    Ok(())
}

#[inline]
fn check_opt_lens<T>(pairs: &[(&str, Option<&[T]>)], expected: usize) -> Result<()> {
    for &(name, opt) in pairs {
        if let Some(s) = opt {
            check_len(name, s, expected)?;
        }
    }
    Ok(())
}

#[inline]
fn check_positive_nlev(caller: &str, nlev: usize) -> Result<()> {
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires nlev >= 1, got 0"
        )));
    }
    Ok(())
}

#[inline]
fn check_chunk_slices<T>(
    caller: &str,
    nlev: usize,
    ncol: usize,
    k_start: usize,
    k_stop: usize,
    expected_k_stop: usize,
    slices: &[(&str, &[T])],
) -> Result<usize> {
    if k_start >= k_stop || k_stop > nlev {
        return Err(FullposError::InvalidArgument(format!(
            "{caller}: invalid chunk range [{k_start}, {k_stop}) for nlev={nlev}"
        )));
    }
    if k_stop != expected_k_stop {
        return Err(FullposError::InvalidArgument(format!(
            "{caller}: bottom-up streaming requires k_stop={expected_k_stop}, got {k_stop}"
        )));
    }
    let chunk_levels = k_stop - k_start;
    let expected_len = chunk_levels
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument(format!("{caller}: chunk size overflow")))?;
    check_lens(slices, expected_len)?;
    Ok(chunk_levels)
}

#[inline(always)]
fn is_finite_fp(x: f64) -> bool {
    x.abs() < f64::INFINITY
}

#[inline(always)]
fn pow_pos_fast(x: f64, exp: f64) -> f64 {
    if x > 0.0 {
        fast_exp_f64(exp * fast_ln_f64(x))
    } else if x.is_nan() || exp.is_nan() {
        f64::NAN
    } else {
        0.0
    }
}

trait PblDispatch {
    fn run<C: ThermoConstSource, P: PblConstSource>(self, tc: C, pc: P) -> Result<()>;
}

fn dispatch_pbl<K: PblDispatch>(
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
    kernel: K,
) -> Result<()> {
    if use_default_thermo(constants) && use_default_pbl(pbl_constants) {
        kernel.run(DefaultThermo, DefaultPbl)
    } else {
        let tc = resolve_custom_thermo(constants)?;
        let pc = resolve_custom_pbl(pbl_constants)?;
        kernel.run(tc, pc)
    }
}

#[derive(Debug, Clone)]
struct ConstState {
    is_default: bool,
    custom_tc: CustomThermo,
    custom_pc: CustomPbl,
}

impl ConstState {
    fn new(
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<Self> {
        let is_default = use_default_thermo(constants) && use_default_pbl(pbl_constants);
        let custom_tc = resolve_custom_thermo(constants)?;
        let custom_pc = resolve_custom_pbl(pbl_constants)?;
        Ok(Self {
            is_default,
            custom_tc,
            custom_pc,
        })
    }
}

#[derive(Debug, Clone)]
struct BottomUpTracker {
    nlev: usize,
    ncol: usize,
    expected_k_stop: usize,
    done: Vec<u8>,
    done_count: usize,
    consumed: bool,
}

impl BottomUpTracker {
    fn new(caller: &str, nlev: usize, ncol: usize) -> Result<Self> {
        check_positive_nlev(caller, nlev)?;
        Ok(Self {
            nlev,
            ncol,
            expected_k_stop: nlev,
            done: vec![0_u8; ncol],
            done_count: 0,
            consumed: false,
        })
    }

    fn reset(&mut self) {
        self.expected_k_stop = self.nlev;
        reset_vec_with(&mut self.done, self.ncol, 0);
        self.done_count = 0;
        self.consumed = false;
    }

    fn all_done(&self) -> bool {
        self.ncol == 0 || self.done_count >= self.ncol
    }

    fn estimate_bytes(
        &self,
        chunk_levels: usize,
        extra_state_bytes: u64,
        n_input_arrays: u64,
        item_bytes: u64,
    ) -> Result<StreamingMemoryEstimate> {
        let state_bytes = extra_state_bytes.saturating_add(self.done.len() as u64);
        let per_level_input_bytes = (self.ncol as u64)
            .saturating_mul(n_input_arrays)
            .saturating_mul(item_bytes);
        let tile_scratch_bytes =
            (fullpos_core::active_rayon_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 32;
        StreamingMemoryEstimate::new(
            self.ncol,
            self.nlev,
            chunk_levels,
            state_bytes,
            per_level_input_bytes,
            tile_scratch_bytes,
        )
    }
}

// ---------------------------------------------------------------------------
// 1. Bulk Richardson PBL height (`vdfdpbl.F90`)
// ---------------------------------------------------------------------------

/// Batch output for CY49R1 `VDFDPBL` PBL height and optional `w_*` diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PblHeightBatch<T> {
    /// Planetary boundary-layer height `PDHPBL` \[m\].
    pub blh: Vec<T>,
    /// Optional convective velocity scale `w_*` [m s-1] when surface fluxes are provided.
    pub w_star: Option<Vec<T>>,
}

#[inline(always)]
fn eval_w_star_from_flux(
    khfl: f64,
    kqfl: f64,
    t_bot: f64,
    q_bot: f64,
    blh: f64,
    g: f64,
    retv: f64,
) -> f64 {
    let khvfl = khfl + retv * t_bot * kqfl;
    let tv_bot = t_bot * (1.0 + retv * q_bot);
    if !khvfl.is_finite() || !tv_bot.is_finite() || !blh.is_finite() {
        f64::NAN
    } else if khvfl < 0.0 && tv_bot > 0.0 && blh > 0.0 {
        clamp_min_nan((-g / tv_bot) * khvfl * blh, 0.0).cbrt()
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PblColState {
    zsvbotp: f64,
    geom_bot: f64,
    prev_geom: f64,
    ri_prev: f64,
}

/// Bottom-up `O(ncol)` streaming accumulator for CY49R1 `VDFDPBL` bulk-Richardson PBL height.
#[derive(Debug, Clone)]
pub struct StreamingPblHeightAccumulator<T: FullposFloat> {
    tracker: BottomUpTracker,
    consts: ConstState,
    cols: Vec<PblColState>,
    last_finite_geom: Vec<f64>,
    blh: Vec<T>,
    khfl: Option<Vec<f64>>,
    kqfl: Option<Vec<f64>>,
    buoyancy_flux: Option<Vec<f64>>,
    w_star: Option<Vec<T>>,
}

impl<T: FullposFloat> StreamingPblHeightAccumulator<T> {
    /// Create a new [`StreamDirection::BottomUp`] PBL height accumulator.
    pub fn new(
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<Self> {
        let tracker = BottomUpTracker::new("StreamingPblHeightAccumulator", nlev, ncol)?;
        let consts = ConstState::new(constants, pbl_constants)?;
        let default_blh = T::from_f64(consts.custom_pc.default_blh_m() / consts.custom_pc.rplrg());
        Ok(Self {
            tracker,
            consts,
            cols: vec![PblColState::default(); ncol],
            last_finite_geom: vec![f64::NAN; ncol],
            blh: vec![default_blh; ncol],
            khfl: None,
            kqfl: None,
            buoyancy_flux: None,
            w_star: None,
        })
    }

    /// Return the vertical ingestion direction (`StreamDirection::BottomUp`).
    #[inline]
    pub const fn direction(&self) -> StreamDirection {
        StreamDirection::BottomUp
    }

    /// Attach surface kinematic heat (`khfl`) and moisture (`kqfl`) fluxes for `w_*` diagnosis.
    pub fn with_surface_fluxes(mut self, khfl: &[T], kqfl: &[T]) -> Result<Self> {
        self.set_surface_fluxes(khfl, kqfl)?;
        Ok(self)
    }

    /// Update attached surface kinematic heat (`khfl`) and moisture (`kqfl`) fluxes.
    pub fn set_surface_fluxes(&mut self, khfl: &[T], kqfl: &[T]) -> Result<()> {
        ensure_not_consumed(self.tracker.consumed)?;
        if self.tracker.expected_k_stop != self.tracker.nlev {
            return Err(FullposError::InvalidArgument(
                "StreamingPblHeightAccumulator::set_surface_fluxes must be called before feeding chunks or after reset()".to_string(),
            ));
        }
        let ncol = self.tracker.ncol;
        check_len("khfl", khfl, ncol)?;
        check_len("kqfl", kqfl, ncol)?;
        self.khfl = Some(khfl.iter().map(|v| v.to_f64()).collect());
        self.kqfl = Some(kqfl.iter().map(|v| v.to_f64()).collect());
        self.buoyancy_flux = Some(vec![0.0; ncol]);
        self.w_star = Some(vec![T::ZERO; ncol]);
        Ok(())
    }

    /// Ingest a vertical chunk `[k_start, k_stop)` in bottom-up order.
    ///
    /// Returns `Ok(true)` once every column has exceeded `ri_crit` (allowing early exit).
    #[allow(clippy::too_many_arguments)]
    pub fn feed_chunk(
        &mut self,
        u: &[T],
        v: &[T],
        t: &[T],
        q: &[T],
        geom: &[T],
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.tracker.consumed)?;
        let chunk_levels = check_chunk_slices(
            "StreamingPblHeightAccumulator::feed_chunk",
            self.tracker.nlev,
            self.tracker.ncol,
            k_start,
            k_stop,
            self.tracker.expected_k_stop,
            &[("u", u), ("v", v), ("t", t), ("q", q), ("geom", geom)],
        )?;
        let _ = validate_and_update_bottom_up_chunks(
            "StreamingPblHeightAccumulator::feed_chunk",
            k_start,
            chunk_levels,
            self.tracker.ncol,
            &mut [BottomUpOrderField {
                name: "geom",
                slice: T::as_float_slice(geom),
                last_finite: &mut self.last_finite_geom,
                order: VerticalOrder::Geopotential,
            }],
        )?;
        self.tracker.expected_k_stop = k_start;
        if self.tracker.all_done() {
            return Ok(true);
        }
        if self.consts.is_default {
            self.feed_chunk_typed(
                u,
                v,
                t,
                q,
                geom,
                k_start,
                chunk_levels,
                DefaultThermo,
                DefaultPbl,
            );
        } else {
            let tc = self.consts.custom_tc;
            let pc = self.consts.custom_pc;
            self.feed_chunk_typed(u, v, t, q, geom, k_start, chunk_levels, tc, pc);
        }
        Ok(self.tracker.all_done())
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_chunk_typed<C: ThermoConstSource, P: PblConstSource>(
        &mut self,
        u: &[T],
        v: &[T],
        t: &[T],
        q: &[T],
        geom: &[T],
        k_start: usize,
        chunk_levels: usize,
        tc: C,
        pc: P,
    ) {
        let ncol = self.tracker.ncol;
        let nlev = self.tracker.nlev;
        let cpd = tc.cp_dry();
        let retv = tc.retv();
        let g = tc.g();
        let ri_crit = pc.ri_crit();
        let sv_eps = pc.sv_eps();
        let repdu2 = pc.repdu2();
        let fallback_blh = pc.default_blh_m() / pc.rplrg();

        struct BlhTile<'a, T> {
            start: usize,
            cols: &'a mut [PblColState],
            blh: &'a mut [T],
            done: &'a mut [u8],
            bflux: Option<&'a mut [f64]>,
            w_star: Option<&'a mut [T]>,
        }

        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels));
        let ntiles = ncol.div_ceil(tile_cols);
        let khfl_slice = self.khfl.as_deref();
        let kqfl_slice = self.kqfl.as_deref();
        let mut i_cols = self.cols.chunks_mut(tile_cols);
        let mut i_blh = self.blh.chunks_mut(tile_cols);
        let mut i_done = self.tracker.done.chunks_mut(tile_cols);
        let mut i_bf = self
            .buoyancy_flux
            .as_deref_mut()
            .map(|s| s.chunks_mut(tile_cols));
        let mut i_ws = self.w_star.as_deref_mut().map(|s| s.chunks_mut(tile_cols));
        let mut tiles = Vec::with_capacity(ntiles);
        for tile_idx in 0..ntiles {
            let (Some(cols), Some(blh), Some(done)) = (i_cols.next(), i_blh.next(), i_done.next())
            else {
                break;
            };
            tiles.push(BlhTile {
                start: tile_idx * tile_cols,
                cols,
                blh,
                done,
                bflux: i_bf.as_mut().and_then(Iterator::next),
                w_star: i_ws.as_mut().and_then(Iterator::next),
            });
        }

        let run_tile = |mut tile: BlhTile<'_, T>| {
            let width = tile.cols.len();
            for lk in (0..chunk_levels).rev() {
                let k_glob = k_start + lk;
                let row_off = lk * ncol + tile.start;
                for lj in 0..width {
                    if k_glob != nlev - 1 && tile.done[lj] != 0 {
                        continue;
                    }
                    let j = tile.start + lj;
                    let idx = row_off + lj;
                    let t_k = t[idx].to_f64();
                    let q_k = q[idx].to_f64();
                    let geom_k = geom[idx].to_f64();
                    let c = &mut tile.cols[lj];
                    if k_glob == nlev - 1 {
                        let zsvbot = cpd * t_k * (1.0 + retv * q_k) + geom_k;
                        c.zsvbotp = zsvbot + sv_eps;
                        c.geom_bot = geom_k;
                        c.prev_geom = geom_k;
                        c.ri_prev = 0.0;
                        if !is_finite_fp(zsvbot)
                            || !is_finite_fp(t_k)
                            || !is_finite_fp(q_k)
                            || !is_finite_fp(geom_k)
                        {
                            tile.blh[lj] = T::from_f64(f64::NAN);
                            if let (Some(bf_slice), Some(ws_slice)) =
                                (tile.bflux.as_deref_mut(), tile.w_star.as_deref_mut())
                            {
                                bf_slice[lj] = f64::NAN;
                                ws_slice[lj] = T::from_f64(f64::NAN);
                            }
                            tile.done[lj] = 1;
                            continue;
                        }
                        tile.blh[lj] = T::from_f64(fallback_blh);
                        if let (Some(bf_slice), Some(ws_slice)) =
                            (tile.bflux.as_deref_mut(), tile.w_star.as_deref_mut())
                        {
                            let kh = khfl_slice.map_or(0.0, |s| s[j]);
                            let kq = kqfl_slice.map_or(0.0, |s| s[j]);
                            let khvfl = kh + retv * t_k * kq;
                            let tv_bot = t_k * (1.0 + retv * q_k);
                            let bf = if !khvfl.is_finite() || !tv_bot.is_finite() {
                                f64::NAN
                            } else if khvfl < 0.0 && tv_bot > 0.0 {
                                (-g / tv_bot) * khvfl
                            } else {
                                0.0
                            };
                            bf_slice[lj] = bf;
                            let w0 = if !bf.is_finite() || !fallback_blh.is_finite() {
                                f64::NAN
                            } else if bf > 0.0 && fallback_blh > 0.0 {
                                (bf * fallback_blh).cbrt()
                            } else {
                                0.0
                            };
                            ws_slice[lj] = T::from_f64(w0);
                        }
                        if nlev == 1 {
                            tile.done[lj] = 1;
                        }
                        continue;
                    }
                    let u_k = u[idx].to_f64();
                    let v_k = v[idx].to_f64();
                    let zsv = cpd * t_k * (1.0 + retv * q_k) + geom_k;
                    let zdud2 = clamp_min_nan(u_k * u_k + v_k * v_k, repdu2);
                    let zdroro = (zsv - c.zsvbotp) / (zsv - geom_k);
                    let zrilev = (geom_k - c.geom_bot) * zdroro / zdud2;
                    if !is_finite_fp(zrilev) || !is_finite_fp(zdud2) || !is_finite_fp(geom_k) {
                        tile.blh[lj] = T::from_f64(f64::NAN);
                        if let Some(bf_slice) = tile.bflux.as_deref_mut() {
                            bf_slice[lj] = f64::NAN;
                        }
                        if let Some(ws_slice) = tile.w_star.as_deref_mut() {
                            ws_slice[lj] = T::from_f64(f64::NAN);
                        }
                        tile.done[lj] = 1;
                        continue;
                    }
                    if zrilev > ri_crit {
                        let h = ((zrilev - ri_crit) * c.prev_geom + (ri_crit - c.ri_prev) * geom_k)
                            / ((zrilev - c.ri_prev) * g);
                        tile.blh[lj] = T::from_f64(h);
                        if let (Some(bf_slice), Some(ws_slice)) =
                            (tile.bflux.as_deref(), tile.w_star.as_deref_mut())
                        {
                            let bf = bf_slice[lj];
                            let w = if !bf.is_finite() || !h.is_finite() {
                                f64::NAN
                            } else if bf > 0.0 && h > 0.0 {
                                (bf * h).cbrt()
                            } else {
                                0.0
                            };
                            ws_slice[lj] = T::from_f64(w);
                        }
                        tile.done[lj] = 1;
                    } else {
                        c.ri_prev = zrilev;
                    }
                    c.prev_geom = geom_k;
                }
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
        self.tracker.done_count = self.tracker.done.iter().filter(|&&d| d != 0).count();
    }
}

impl<T: FullposFloat> StreamingAccumulator for StreamingPblHeightAccumulator<T> {
    type Output = PblHeightBatch<T>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let extra = (self.cols.len() as u64) * (core::mem::size_of::<PblColState>() as u64)
            + (self.last_finite_geom.len() as u64) * 8
            + (self.blh.len() as u64) * (core::mem::size_of::<T>() as u64)
            + self.khfl.as_ref().map_or(0, |v| v.len() as u64 * 8)
            + self.kqfl.as_ref().map_or(0, |v| v.len() as u64 * 8)
            + self
                .buoyancy_flux
                .as_ref()
                .map_or(0, |v| v.len() as u64 * 8)
            + self
                .w_star
                .as_ref()
                .map_or(0, |v| v.len() as u64 * (core::mem::size_of::<T>() as u64));
        self.tracker
            .estimate_bytes(chunk_levels, extra, 5, core::mem::size_of::<T>() as u64)
    }

    fn reset(&mut self) {
        let ncol = self.tracker.ncol;
        self.tracker.reset();
        reset_vec_with(&mut self.cols, ncol, PblColState::default());
        reset_vec_with(&mut self.last_finite_geom, ncol, f64::NAN);
        let default_blh =
            T::from_f64(self.consts.custom_pc.default_blh_m() / self.consts.custom_pc.rplrg());
        reset_vec_with(&mut self.blh, ncol, default_blh);
        if let Some(bf) = self.buoyancy_flux.as_mut() {
            reset_vec_with(bf, ncol, 0.0);
        }
        if let Some(ws) = self.w_star.as_mut() {
            reset_vec_with(ws, ncol, T::ZERO);
        }
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.tracker.consumed)?;
        Ok(PblHeightBatch {
            blh: self.blh.clone(),
            w_star: self.w_star.clone(),
        })
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.tracker.consumed)?;
        if !consume {
            return self.finalize();
        }
        self.tracker.consumed = true;
        Ok(PblHeightBatch {
            blh: take_or_clone_vec(&mut self.blh, true),
            w_star: self.w_star.as_mut().map(|ws| take_or_clone_vec(ws, true)),
        })
    }
}

/// Diagnose CY49R1 `VDFDPBL` bulk-Richardson PBL height and optional convective velocity scale
/// `w_*` over a 3D `(nlev, ncol)` column batch, with optional [`PblConstants`] overrides.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_pbl_height_batch_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    khfl: Option<&[T]>,
    kqfl: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<PblHeightBatch<T>> {
    if khfl.is_some() != kqfl.is_some() {
        return Err(FullposError::InvalidArgument(
            "khfl and kqfl must both be Some or both be None".to_string(),
        ));
    }
    let mut acc = StreamingPblHeightAccumulator::new(nlev, ncol, constants, pbl_constants)?;
    if let (Some(kh), Some(kq)) = (khfl, kqfl) {
        acc.set_surface_fluxes(kh, kq)?;
    }
    acc.feed_chunk(u, v, t, q, geom, 0, nlev)?;
    acc.finalize_with_consume(true)
}

/// Diagnose CY49R1 `VDFDPBL` bulk-Richardson PBL height and optional `w_*` using default
/// [`PblConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_pbl_height_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    khfl: Option<&[T]>,
    kqfl: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<PblHeightBatch<T>> {
    diagnose_pbl_height_batch_with_constants(
        u, v, t, q, geom, nlev, ncol, khfl, kqfl, constants, None,
    )
}

// ---------------------------------------------------------------------------
// 2. Estimated Inversion Strength (`vdfeis.F90`) & marine BL inversion
// ---------------------------------------------------------------------------

/// Batch output for 2D CY49R1 `VDFEIS` Estimated Inversion Strength diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EisBatch<T> {
    /// Wood & Bretherton (2006) Estimated Inversion Strength `EIS` \[K\].
    pub eis: Vec<T>,
    /// Lower Tropospheric Stability `LTS = \theta_{700} - \theta_{sfc}` \[K\].
    pub lts: Vec<T>,
    /// Lifting condensation level height `LCL` \[m\] (input or Espy estimate).
    pub lcl_m: Vec<T>,
    /// Moist adiabatic potential-temperature lapse rate `\gamma_m` at mid-level (`850 hPa`) [K m-1].
    pub gamma_m_850: Vec<T>,
    /// Stratocumulus regime mask (`eis > eis_sc_threshold_k`).
    pub is_stratocumulus: Vec<bool>,
}

/// Batch output for 3D CY49R1 `VDFEIS` + marine boundary-layer inversion structure diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InversionStrengthBatch<T> {
    /// Wood & Bretherton (2006) Estimated Inversion Strength `EIS` \[K\].
    pub eis: Vec<T>,
    /// Lower Tropospheric Stability `LTS` \[K\].
    pub lts: Vec<T>,
    /// Lifting condensation level height `LCL` \[m\].
    pub lcl_m: Vec<T>,
    /// Moist adiabatic lapse rate `\gamma_m` at mid-level [K m-1].
    pub gamma_m_850: Vec<T>,
    /// Stratocumulus regime mask (`eis > eis_sc_threshold_k`).
    pub is_stratocumulus: Vec<bool>,
    /// Base height of strongest temperature inversion within lowest 3000 m \[m\] (`NaN` if none).
    pub inversion_base_m: Vec<T>,
    /// Top height of strongest temperature inversion within lowest 3000 m \[m\] (`NaN` if none).
    pub inversion_top_m: Vec<T>,
    /// Temperature jump across strongest inversion within lowest 3000 m \[K\] (`0.0` if none).
    pub inversion_strength_k: Vec<T>,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_eis_point<C: ThermoConstSource, P: PblConstSource>(
    t_sfc: f64,
    q_sfc: f64,
    p_sfc: f64,
    t_upper: f64,
    p_upper: f64,
    geom_upper: f64,
    p_mid: f64,
    lcl_opt: Option<f64>,
    tc: C,
    pc: P,
    mc_opt: Option<&MoistThermoConstants>,
) -> (f64, f64, f64, f64, bool) {
    if !t_sfc.is_finite()
        || !q_sfc.is_finite()
        || !p_sfc.is_finite()
        || !t_upper.is_finite()
        || !p_upper.is_finite()
        || !geom_upper.is_finite()
        || !p_mid.is_finite()
        || t_sfc <= 0.0
        || t_upper <= 0.0
        || p_sfc <= 0.0
        || p_upper <= 0.0
        || p_mid <= 0.0
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, false);
    }

    let (r3les, r4les) = resolve_liquid_tetens(tc, mc_opt);
    let lcl_m = match lcl_opt {
        Some(v) => v,
        None => {
            let za = fast_ln_f64(clamp_min_nan(q_sfc, pc.eis_q_min()) * p_sfc / pc.eis_e0_pa());
            let denom = za - r3les;
            if denom.abs() < 1.0e-12 {
                return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, false);
            }
            let td = (r4les * za - r3les * tc.t_ref()) / denom;
            pc.eis_espy_coeff() * (t_sfc - td)
        }
    };
    if !lcl_m.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, false);
    }

    let rkappa = tc.rkappa();
    let p_ref = pc.eis_p_ref_pa();
    let lts = t_upper * fast_exp_f64(rkappa * fast_ln_f64(p_ref / p_upper))
        - t_sfc * fast_exp_f64(rkappa * fast_ln_f64(p_ref / p_sfc));

    let t_bar = 0.5 * (t_sfc + t_upper);
    let qs_850 = satur_qsat_with_moist_opt(t_bar, p_mid, tc, mc_opt);

    let g = tc.g();
    let cp_d = tc.cp_dry();
    let lv = tc.lv();
    let rd = tc.rd();
    let rv = tc.rv();
    let num = 1.0 + lv * qs_850 / (rd * t_bar);
    let den = 1.0 + (lv * lv) * qs_850 / (cp_d * rv * t_bar * t_bar);
    let gamma_m_850 = (g / cp_d) * (1.0 - num / den);

    let eis = lts - gamma_m_850 * (geom_upper / g - lcl_m);
    let is_sc = eis > pc.eis_sc_threshold_k();
    (eis, lts, lcl_m, gamma_m_850, is_sc)
}

struct EisBatchKernel<'a> {
    t_sfc: FloatSliceRef<'a>,
    q_sfc: FloatSliceRef<'a>,
    p_sfc: FloatSliceRef<'a>,
    t_upper: FloatSliceRef<'a>,
    p_upper: FloatSliceRef<'a>,
    geom_upper: FloatSliceRef<'a>,
    p_mid: FloatSliceRef<'a>,
    lcl: Option<FloatSliceRef<'a>>,
    mc_opt: Option<&'a MoistThermoConstants>,
    eis: FloatSliceMut<'a>,
    lts: FloatSliceMut<'a>,
    lcl_m: FloatSliceMut<'a>,
    gamma_m_850: FloatSliceMut<'a>,
    is_sc: &'a mut [bool],
}

impl PblDispatch for EisBatchKernel<'_> {
    #[inline(never)]
    fn run<C: ThermoConstSource, P: PblConstSource>(self, tc: C, pc: P) -> Result<()> {
        struct EisTile<'a> {
            start: usize,
            eis: FloatSliceMut<'a>,
            lts: FloatSliceMut<'a>,
            lcl_m: FloatSliceMut<'a>,
            gamma_m_850: FloatSliceMut<'a>,
            is_sc: &'a mut [bool],
        }
        let ncol = self.t_sfc.len();
        let ntiles = ncol.div_ceil(STREAM_TILE_COLS);
        let mut i_eis = self.eis.split_chunks_mut(STREAM_TILE_COLS).into_iter();
        let mut i_lts = self.lts.split_chunks_mut(STREAM_TILE_COLS).into_iter();
        let mut i_lcl = self.lcl_m.split_chunks_mut(STREAM_TILE_COLS).into_iter();
        let mut i_gm = self
            .gamma_m_850
            .split_chunks_mut(STREAM_TILE_COLS)
            .into_iter();
        let mut i_sc = self.is_sc.chunks_mut(STREAM_TILE_COLS);
        let mut tiles = Vec::with_capacity(ntiles);
        for tile_idx in 0..ntiles {
            let (Some(eis), Some(lts), Some(lcl_m), Some(gamma_m_850), Some(is_sc)) = (
                i_eis.next(),
                i_lts.next(),
                i_lcl.next(),
                i_gm.next(),
                i_sc.next(),
            ) else {
                break;
            };
            tiles.push(EisTile {
                start: tile_idx * STREAM_TILE_COLS,
                eis,
                lts,
                lcl_m,
                gamma_m_850,
                is_sc,
            });
        }
        let t_sfc = self.t_sfc;
        let q_sfc = self.q_sfc;
        let p_sfc = self.p_sfc;
        let t_upper = self.t_upper;
        let p_upper = self.p_upper;
        let geom_upper = self.geom_upper;
        let p_mid = self.p_mid;
        let lcl = self.lcl;
        let mc_opt = self.mc_opt;
        let run_tile = |mut tile: EisTile<'_>| {
            for lj in 0..tile.eis.len() {
                let j = tile.start + lj;
                let lcl_opt = lcl.map(|s| s.get_f64(j));
                let (eis, lts, lcl_v, gm, sc) = eval_eis_point(
                    t_sfc.get_f64(j),
                    q_sfc.get_f64(j),
                    p_sfc.get_f64(j),
                    t_upper.get_f64(j),
                    p_upper.get_f64(j),
                    geom_upper.get_f64(j),
                    p_mid.get_f64(j),
                    lcl_opt,
                    tc,
                    pc,
                    mc_opt,
                );
                tile.eis.set_f64(lj, eis);
                tile.lts.set_f64(lj, lts);
                tile.lcl_m.set_f64(lj, lcl_v);
                tile.gamma_m_850.set_f64(lj, gm);
                tile.is_sc[lj] = sc;
            }
        };
        if should_parallelize(ncol) {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
        Ok(())
    }
}

/// Diagnose 2D CY49R1 `VDFEIS` Wood & Bretherton (2006) Estimated Inversion Strength (`EIS`),
/// `LTS`, `LCL`, moist lapse rate `\gamma_m(850)`, and stratocumulus mask.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eis_batch_with_constants<T: FullposFloat>(
    t_sfc: &[T],
    q_sfc: &[T],
    p_sfc: &[T],
    t_upper: &[T],
    p_upper: &[T],
    geom_upper: &[T],
    p_mid: &[T],
    lcl: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<EisBatch<T>> {
    if let Some(mc) = moist_constants {
        mc.validate()?;
    }
    let ncol = t_sfc.len();
    check_lens(
        &[
            ("q_sfc", q_sfc),
            ("p_sfc", p_sfc),
            ("t_upper", t_upper),
            ("p_upper", p_upper),
            ("geom_upper", geom_upper),
            ("p_mid", p_mid),
        ],
        ncol,
    )?;
    check_opt_lens(&[("lcl", lcl)], ncol)?;
    let mut eis = vec![T::ZERO; ncol];
    let mut lts = vec![T::ZERO; ncol];
    let mut lcl_m = vec![T::ZERO; ncol];
    let mut gamma_m_850 = vec![T::ZERO; ncol];
    let mut is_stratocumulus = vec![false; ncol];
    let mc_opt = moist_constants.filter(|m| !m.is_default());

    let kernel = EisBatchKernel {
        t_sfc: T::as_float_slice(t_sfc),
        q_sfc: T::as_float_slice(q_sfc),
        p_sfc: T::as_float_slice(p_sfc),
        t_upper: T::as_float_slice(t_upper),
        p_upper: T::as_float_slice(p_upper),
        geom_upper: T::as_float_slice(geom_upper),
        p_mid: T::as_float_slice(p_mid),
        lcl: lcl.map(T::as_float_slice),
        mc_opt,
        eis: T::as_float_slice_mut(&mut eis),
        lts: T::as_float_slice_mut(&mut lts),
        lcl_m: T::as_float_slice_mut(&mut lcl_m),
        gamma_m_850: T::as_float_slice_mut(&mut gamma_m_850),
        is_sc: &mut is_stratocumulus,
    };
    dispatch_pbl(constants, pbl_constants, kernel)?;
    Ok(EisBatch {
        eis,
        lts,
        lcl_m,
        gamma_m_850,
        is_stratocumulus,
    })
}

/// Diagnose 2D CY49R1 `VDFEIS` Estimated Inversion Strength using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eis_batch<T: FullposFloat>(
    t_sfc: &[T],
    q_sfc: &[T],
    p_sfc: &[T],
    t_upper: &[T],
    p_upper: &[T],
    geom_upper: &[T],
    p_mid: &[T],
    lcl: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<EisBatch<T>> {
    diagnose_eis_batch_with_constants(
        t_sfc, q_sfc, p_sfc, t_upper, p_upper, geom_upper, p_mid, lcl, constants, None, None,
    )
}

#[derive(Debug, Clone, Copy, Default)]
struct InvColState {
    t_sfc: f64,
    q_sfc: f64,
    p_sfc: f64,
    t_upper: f64,
    p_upper: f64,
    geom_upper: f64,
    best_upper_diff: f64,
    p_mid: f64,
    best_mid_diff: f64,
    prev_t: f64,
    prev_z: f64,
    cur_inv_base_z: f64,
    cur_inv_base_t: f64,
    best_inv_base_z: f64,
    best_inv_top_z: f64,
    best_inv_strength: f64,
    cur_inv_active: u8,
    inv_nan: u8,
}

impl InvColState {
    fn init() -> Self {
        Self {
            t_sfc: f64::NAN,
            q_sfc: f64::NAN,
            p_sfc: f64::NAN,
            t_upper: f64::NAN,
            p_upper: f64::NAN,
            geom_upper: f64::NAN,
            best_upper_diff: f64::INFINITY,
            p_mid: f64::NAN,
            best_mid_diff: f64::INFINITY,
            prev_t: f64::NAN,
            prev_z: f64::NAN,
            cur_inv_base_z: f64::NAN,
            cur_inv_base_t: f64::NAN,
            best_inv_base_z: f64::NAN,
            best_inv_top_z: f64::NAN,
            best_inv_strength: 0.0,
            cur_inv_active: 0,
            inv_nan: 0,
        }
    }
}

/// Bottom-up `O(ncol)` streaming accumulator for 3D CY49R1 `VDFEIS` + marine BL inversion.
#[derive(Debug, Clone)]
pub struct StreamingInversionAccumulator<T: FullposFloat> {
    tracker: BottomUpTracker,
    consts: ConstState,
    moist_constants: Option<MoistThermoConstants>,
    k_upper: Option<usize>,
    k_mid: Option<usize>,
    lcl: Option<Vec<f64>>,
    cols: Vec<InvColState>,
    last_finite_geom: Vec<f64>,
    last_finite_p: Vec<f64>,
    _marker: core::marker::PhantomData<T>,
}

impl<T: FullposFloat> StreamingInversionAccumulator<T> {
    /// Create a new [`StreamDirection::BottomUp`] 3D EIS and marine BL inversion accumulator.
    pub fn new(
        nlev: usize,
        ncol: usize,
        k_upper: Option<usize>,
        k_mid: Option<usize>,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<Self> {
        let tracker = BottomUpTracker::new("StreamingInversionAccumulator", nlev, ncol)?;
        if let Some(ku) = k_upper {
            if ku >= nlev {
                return Err(FullposError::InvalidArgument(format!(
                    "k_upper={ku} must be < nlev={nlev}"
                )));
            }
        }
        if let Some(km) = k_mid {
            if km >= nlev {
                return Err(FullposError::InvalidArgument(format!(
                    "k_mid={km} must be < nlev={nlev}"
                )));
            }
        }
        if let Some(mc) = moist_constants {
            mc.validate()?;
        }
        let consts = ConstState::new(constants, pbl_constants)?;
        Ok(Self {
            tracker,
            consts,
            moist_constants: moist_constants.copied().filter(|m| !m.is_default()),
            k_upper,
            k_mid,
            lcl: None,
            cols: vec![InvColState::init(); ncol],
            last_finite_geom: vec![f64::NAN; ncol],
            last_finite_p: vec![f64::NAN; ncol],
            _marker: core::marker::PhantomData,
        })
    }

    /// Return the vertical ingestion direction (`StreamDirection::BottomUp`).
    #[inline]
    pub const fn direction(&self) -> StreamDirection {
        StreamDirection::BottomUp
    }

    /// Supply precomputed lifting condensation level heights `lcl` \[m\] (`LDCLCOMP = .FALSE.`).
    pub fn with_lcl(mut self, lcl: &[T]) -> Result<Self> {
        self.set_lcl(lcl)?;
        Ok(self)
    }

    /// Set or replace precomputed lifting condensation level heights `lcl` \[m\].
    pub fn set_lcl(&mut self, lcl: &[T]) -> Result<()> {
        check_len("lcl", lcl, self.tracker.ncol)?;
        self.lcl = Some(lcl.iter().map(|v| v.to_f64()).collect());
        Ok(())
    }

    /// Ingest a vertical chunk `[k_start, k_stop)` in bottom-up order.
    pub fn feed_chunk(
        &mut self,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.tracker.consumed)?;
        let chunk_levels = check_chunk_slices(
            "StreamingInversionAccumulator::feed_chunk",
            self.tracker.nlev,
            self.tracker.ncol,
            k_start,
            k_stop,
            self.tracker.expected_k_stop,
            &[("t", t), ("q", q), ("p", p), ("geom", geom)],
        )?;
        let has_invalid_p = validate_and_update_bottom_up_chunks(
            "StreamingInversionAccumulator::feed_chunk",
            k_start,
            chunk_levels,
            self.tracker.ncol,
            &mut [
                BottomUpOrderField {
                    name: "geom",
                    slice: T::as_float_slice(geom),
                    last_finite: &mut self.last_finite_geom,
                    order: VerticalOrder::Geopotential,
                },
                BottomUpOrderField {
                    name: "p",
                    slice: T::as_float_slice(p),
                    last_finite: &mut self.last_finite_p,
                    order: VerticalOrder::Pressure,
                },
            ],
        )?;
        self.tracker.expected_k_stop = k_start;
        let (inv_g, p_upper_target, p_mid_target, inv_max_z) = if self.consts.is_default {
            (
                1.0 / DefaultThermo.g(),
                DefaultPbl.eis_p_upper_pa(),
                DefaultPbl.eis_p_mid_pa(),
                DefaultPbl.inversion_search_max_z_m(),
            )
        } else {
            (
                1.0 / self.consts.custom_tc.g(),
                self.consts.custom_pc.eis_p_upper_pa(),
                self.consts.custom_pc.eis_p_mid_pa(),
                self.consts.custom_pc.inversion_search_max_z_m(),
            )
        };
        if has_invalid_p {
            self.feed_chunk_inner::<true>(
                t,
                q,
                p,
                geom,
                k_start,
                chunk_levels,
                inv_g,
                p_upper_target,
                p_mid_target,
                inv_max_z,
            );
        } else {
            self.feed_chunk_inner::<false>(
                t,
                q,
                p,
                geom,
                k_start,
                chunk_levels,
                inv_g,
                p_upper_target,
                p_mid_target,
                inv_max_z,
            );
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_chunk_inner<const CHECK_INVALID_P: bool>(
        &mut self,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        k_start: usize,
        chunk_levels: usize,
        inv_g: f64,
        p_upper_target: f64,
        p_mid_target: f64,
        inv_max_z: f64,
    ) {
        let ncol = self.tracker.ncol;
        let nlev = self.tracker.nlev;
        let k_upper_opt = self.k_upper;
        let k_mid_opt = self.k_mid;
        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels));

        let run_tile = |(tile_idx, cols_tile): (usize, &mut [InvColState])| {
            let start = tile_idx * tile_cols;
            for lk in (0..chunk_levels).rev() {
                let k_glob = k_start + lk;
                let row_off = lk * ncol + start;
                for (lj, c) in cols_tile.iter_mut().enumerate() {
                    let idx = row_off + lj;
                    let tk = t[idx].to_f64();
                    let qk = q[idx].to_f64();
                    let pk = p[idx].to_f64();
                    let gk = geom[idx].to_f64();
                    let zk = gk * inv_g;

                    if k_glob == nlev - 1 {
                        c.t_sfc = tk;
                        c.q_sfc = qk;
                        c.p_sfc = pk;
                    }
                    let p_invalid = CHECK_INVALID_P && (!pk.is_finite() || pk <= 0.0);
                    match k_upper_opt {
                        Some(ku) => {
                            if k_glob == ku {
                                c.t_upper = tk;
                                c.p_upper = pk;
                                c.geom_upper = gk;
                            }
                        }
                        None => {
                            if CHECK_INVALID_P && p_invalid {
                                if c.best_upper_diff >= 0.0 {
                                    c.best_upper_diff = -1.0;
                                    c.t_upper = f64::NAN;
                                    c.p_upper = f64::NAN;
                                    c.geom_upper = f64::NAN;
                                }
                            } else {
                                let d = (pk - p_upper_target).abs();
                                if d < c.best_upper_diff {
                                    c.best_upper_diff = d;
                                    c.t_upper = tk;
                                    c.p_upper = pk;
                                    c.geom_upper = gk;
                                }
                            }
                        }
                    }
                    match k_mid_opt {
                        Some(km) => {
                            if k_glob == km {
                                c.p_mid = pk;
                            }
                        }
                        None => {
                            if CHECK_INVALID_P && p_invalid {
                                if c.best_mid_diff >= 0.0 {
                                    c.best_mid_diff = -1.0;
                                    c.p_mid = f64::NAN;
                                }
                            } else {
                                let d = (pk - p_mid_target).abs();
                                if d < c.best_mid_diff {
                                    c.best_mid_diff = d;
                                    c.p_mid = pk;
                                }
                            }
                        }
                    }
                    if CHECK_INVALID_P && p_invalid {
                        c.p_sfc = f64::NAN;
                        c.inv_nan = 1;
                    }

                    let mut next_prev_z = zk;
                    if zk <= inv_max_z {
                        if !(zk > f64::NEG_INFINITY && is_finite_fp(tk)) {
                            c.inv_nan = 1;
                        }
                        if c.inv_nan == 0 {
                            if k_glob < nlev - 1 {
                                if tk > c.prev_t {
                                    if c.cur_inv_active == 0 {
                                        c.cur_inv_active = 1;
                                        c.cur_inv_base_z = c.prev_z;
                                        c.cur_inv_base_t = c.prev_t;
                                    }
                                } else if c.cur_inv_active != 0 {
                                    let strength = c.prev_t - c.cur_inv_base_t;
                                    if strength > c.best_inv_strength {
                                        c.best_inv_strength = strength;
                                        c.best_inv_base_z = c.cur_inv_base_z;
                                        c.best_inv_top_z = c.prev_z;
                                    }
                                    c.cur_inv_active = 0;
                                }
                            }
                            if k_glob == 0 && c.cur_inv_active != 0 {
                                let strength = tk - c.cur_inv_base_t;
                                if strength > c.best_inv_strength {
                                    c.best_inv_strength = strength;
                                    c.best_inv_base_z = c.cur_inv_base_z;
                                    c.best_inv_top_z = zk;
                                }
                                c.cur_inv_active = 0;
                            }
                        }
                    } else if !(zk < f64::INFINITY) {
                        if k_glob == nlev - 1 || !(c.prev_z > inv_max_z) {
                            c.inv_nan = 1;
                        }
                        next_prev_z = c.prev_z;
                    } else if c.inv_nan == 0 && c.cur_inv_active != 0 {
                        let strength = c.prev_t - c.cur_inv_base_t;
                        if strength > c.best_inv_strength {
                            c.best_inv_strength = strength;
                            c.best_inv_base_z = c.cur_inv_base_z;
                            c.best_inv_top_z = c.prev_z;
                        }
                        c.cur_inv_active = 0;
                    }
                    c.prev_t = tk;
                    c.prev_z = next_prev_z;
                }
            }
        };
        if par {
            self.cols
                .par_chunks_mut(tile_cols)
                .enumerate()
                .for_each(run_tile);
        } else {
            self.cols
                .chunks_mut(tile_cols)
                .enumerate()
                .for_each(run_tile);
        }
    }

    fn finalize_typed<C: ThermoConstSource, P: PblConstSource>(
        &self,
        tc: C,
        pc: P,
    ) -> InversionStrengthBatch<T> {
        struct InvFinTile<'a, T> {
            start: usize,
            eis: &'a mut [T],
            lts: &'a mut [T],
            lcl_m: &'a mut [T],
            gamma_m_850: &'a mut [T],
            is_sc: &'a mut [bool],
            inv_base: &'a mut [T],
            inv_top: &'a mut [T],
            inv_str: &'a mut [T],
        }
        let ncol = self.tracker.ncol;
        let mut eis = vec![T::ZERO; ncol];
        let mut lts = vec![T::ZERO; ncol];
        let mut lcl_m = vec![T::ZERO; ncol];
        let mut gamma_m_850 = vec![T::ZERO; ncol];
        let mut is_stratocumulus = vec![false; ncol];
        let mut inversion_base_m = vec![T::ZERO; ncol];
        let mut inversion_top_m = vec![T::ZERO; ncol];
        let mut inversion_strength_k = vec![T::ZERO; ncol];

        let ntiles = ncol.div_ceil(STREAM_TILE_COLS);
        let mut i_eis = eis.chunks_mut(STREAM_TILE_COLS);
        let mut i_lts = lts.chunks_mut(STREAM_TILE_COLS);
        let mut i_lcl = lcl_m.chunks_mut(STREAM_TILE_COLS);
        let mut i_gm = gamma_m_850.chunks_mut(STREAM_TILE_COLS);
        let mut i_sc = is_stratocumulus.chunks_mut(STREAM_TILE_COLS);
        let mut i_ib = inversion_base_m.chunks_mut(STREAM_TILE_COLS);
        let mut i_it = inversion_top_m.chunks_mut(STREAM_TILE_COLS);
        let mut i_is = inversion_strength_k.chunks_mut(STREAM_TILE_COLS);
        let mut tiles = Vec::with_capacity(ntiles);
        for tile_idx in 0..ntiles {
            let (
                Some(eis_t),
                Some(lts_t),
                Some(lcl_t),
                Some(gm_t),
                Some(sc_t),
                Some(ib_t),
                Some(it_t),
                Some(is_t),
            ) = (
                i_eis.next(),
                i_lts.next(),
                i_lcl.next(),
                i_gm.next(),
                i_sc.next(),
                i_ib.next(),
                i_it.next(),
                i_is.next(),
            )
            else {
                break;
            };
            tiles.push(InvFinTile {
                start: tile_idx * STREAM_TILE_COLS,
                eis: eis_t,
                lts: lts_t,
                lcl_m: lcl_t,
                gamma_m_850: gm_t,
                is_sc: sc_t,
                inv_base: ib_t,
                inv_top: it_t,
                inv_str: is_t,
            });
        }
        let mc_opt = self.moist_constants.as_ref();
        let run_tile = |tile: InvFinTile<'_, T>| {
            for lj in 0..tile.eis.len() {
                let j = tile.start + lj;
                let c = &self.cols[j];
                let lcl_opt = self.lcl.as_ref().map(|v| v[j]);
                let (e, l, lc, gm, sc) = eval_eis_point(
                    c.t_sfc,
                    c.q_sfc,
                    c.p_sfc,
                    c.t_upper,
                    c.p_upper,
                    c.geom_upper,
                    c.p_mid,
                    lcl_opt,
                    tc,
                    pc,
                    mc_opt,
                );
                let (best_bz, best_tz, best_str) = if c.inv_nan != 0 {
                    (f64::NAN, f64::NAN, f64::NAN)
                } else {
                    let mut best_str = c.best_inv_strength;
                    let mut best_bz = c.best_inv_base_z;
                    let mut best_tz = c.best_inv_top_z;
                    if c.cur_inv_active != 0 {
                        let s = c.prev_t - c.cur_inv_base_t;
                        if s > best_str {
                            best_str = s;
                            best_bz = c.cur_inv_base_z;
                            best_tz = c.prev_z;
                        }
                    }
                    (best_bz, best_tz, best_str)
                };
                tile.eis[lj] = T::from_f64(e);
                tile.lts[lj] = T::from_f64(l);
                tile.lcl_m[lj] = T::from_f64(lc);
                tile.gamma_m_850[lj] = T::from_f64(gm);
                tile.is_sc[lj] = sc;
                tile.inv_base[lj] = T::from_f64(best_bz);
                tile.inv_top[lj] = T::from_f64(best_tz);
                tile.inv_str[lj] = T::from_f64(best_str);
            }
        };
        if should_parallelize(ncol) {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }

        InversionStrengthBatch {
            eis,
            lts,
            lcl_m,
            gamma_m_850,
            is_stratocumulus,
            inversion_base_m,
            inversion_top_m,
            inversion_strength_k,
        }
    }
}

impl<T: FullposFloat> StreamingAccumulator for StreamingInversionAccumulator<T> {
    type Output = InversionStrengthBatch<T>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let extra = (self.cols.len() as u64) * (core::mem::size_of::<InvColState>() as u64)
            + (self.last_finite_geom.len() as u64) * 8
            + (self.last_finite_p.len() as u64) * 8
            + self.lcl.as_ref().map_or(0, |v| v.len() as u64 * 8);
        self.tracker
            .estimate_bytes(chunk_levels, extra, 4, core::mem::size_of::<T>() as u64)
    }

    fn reset(&mut self) {
        let ncol = self.tracker.ncol;
        self.tracker.reset();
        reset_vec_with(&mut self.cols, ncol, InvColState::init());
        reset_vec_with(&mut self.last_finite_geom, ncol, f64::NAN);
        reset_vec_with(&mut self.last_finite_p, ncol, f64::NAN);
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.tracker.consumed)?;
        if self.consts.is_default {
            Ok(self.finalize_typed(DefaultThermo, DefaultPbl))
        } else {
            Ok(self.finalize_typed(self.consts.custom_tc, self.consts.custom_pc))
        }
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.tracker.consumed)?;
        let out = self.finalize()?;
        if consume {
            self.tracker.consumed = true;
            self.cols = Vec::new();
        }
        Ok(out)
    }
}

/// Diagnose 3D CY49R1 `VDFEIS` + marine boundary-layer inversion structure over `(nlev, ncol)`
/// columns, with optional [`PblConstants`] and [`MoistThermoConstants`] overrides.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_inversion_strength_batch_with_constants<T: FullposFloat>(
    t: &[T],
    q: &[T],
    p: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    k_upper: Option<usize>,
    k_mid: Option<usize>,
    lcl: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<InversionStrengthBatch<T>> {
    let mut acc = StreamingInversionAccumulator::new(
        nlev,
        ncol,
        k_upper,
        k_mid,
        constants,
        moist_constants,
        pbl_constants,
    )?;
    if let Some(l) = lcl {
        acc.set_lcl(l)?;
    }
    acc.feed_chunk(t, q, p, geom, 0, nlev)?;
    acc.finalize_with_consume(true)
}

/// Diagnose 3D CY49R1 `VDFEIS` + marine boundary-layer inversion structure using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_inversion_strength_batch<T: FullposFloat>(
    t: &[T],
    q: &[T],
    p: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    k_upper: Option<usize>,
    k_mid: Option<usize>,
    lcl: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<InversionStrengthBatch<T>> {
    diagnose_inversion_strength_batch_with_constants(
        t, q, p, geom, nlev, ncol, k_upper, k_mid, lcl, constants, None, None,
    )
}

// ---------------------------------------------------------------------------
// 3. Layer Richardson number & convective velocity scale (`vdfhghtn.F90`)
// ---------------------------------------------------------------------------

/// Batch output for convective buoyancy flux `khvfl` and Deardorff velocity scale `w_*`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConvectiveVelocityScaleBatch<T> {
    /// Kinematic virtual heat flux `PKHVFL = khfl + RETV * T_bot * kqfl` [K m s-1].
    pub khvfl: Vec<T>,
    /// Convective velocity scale `w_*` [m s-1] (`0.0` when `khvfl >= 0`).
    pub w_star: Vec<T>,
}

/// Compute pointwise CY49R1 `VDFHGHTN` kinematic virtual heat flux `khvfl` and convective
/// velocity scale `w_*` (ECMWF downward-positive flux sign: convective when `khvfl < 0`).
#[inline]
pub fn convective_velocity_scale_point(
    khfl: f64,
    kqfl: f64,
    t_bot: f64,
    q_bot: f64,
    blh: f64,
    constants: Option<&ThermodynamicConstants>,
) -> (f64, f64) {
    let (g, retv) = match constants {
        Some(c) => (c.g, c.retv),
        None => (DefaultThermo.g(), DefaultThermo.retv()),
    };
    let khvfl = khfl + retv * t_bot * kqfl;
    let w_star = eval_w_star_from_flux(khfl, kqfl, t_bot, q_bot, blh, g, retv);
    (khvfl, w_star)
}

struct ConvVelKernel<'a, T: FullposFloat> {
    khfl: &'a [T],
    kqfl: &'a [T],
    t_bot: &'a [T],
    q_bot: &'a [T],
    blh: &'a [T],
    khvfl_out: &'a mut [T],
    w_star_out: &'a mut [T],
}

impl<T: FullposFloat> PblDispatch for ConvVelKernel<'_, T> {
    fn run<C: ThermoConstSource, P: PblConstSource>(self, tc: C, _pc: P) -> Result<()> {
        let ncol = self.khfl.len();
        let g = tc.g();
        let retv = tc.retv();
        let khfl = self.khfl;
        let kqfl = self.kqfl;
        let t_bot = self.t_bot;
        let q_bot = self.q_bot;
        let blh = self.blh;
        let run_tile = |(tile_idx, (khv_tile, ws_tile)): (usize, (&mut [T], &mut [T]))| {
            let start = tile_idx * STREAM_TILE_COLS;
            for (lj, (khv_dst, ws_dst)) in khv_tile.iter_mut().zip(ws_tile.iter_mut()).enumerate() {
                let j = start + lj;
                let kh = khfl[j].to_f64();
                let kq = kqfl[j].to_f64();
                let tb = t_bot[j].to_f64();
                let qb = q_bot[j].to_f64();
                let h = blh[j].to_f64();
                let khv = kh + retv * tb * kq;
                let ws = eval_w_star_from_flux(kh, kq, tb, qb, h, g, retv);
                *khv_dst = T::from_f64(khv);
                *ws_dst = T::from_f64(ws);
            }
        };
        if should_parallelize(ncol) {
            self.khvfl_out
                .par_chunks_mut(STREAM_TILE_COLS)
                .zip(self.w_star_out.par_chunks_mut(STREAM_TILE_COLS))
                .enumerate()
                .for_each(run_tile);
        } else {
            self.khvfl_out
                .chunks_mut(STREAM_TILE_COLS)
                .zip(self.w_star_out.chunks_mut(STREAM_TILE_COLS))
                .enumerate()
                .for_each(run_tile);
        }
        Ok(())
    }
}

/// Diagnose CY49R1 `VDFHGHTN` kinematic virtual heat flux `khvfl` and convective velocity
/// scale `w_*` over a column batch, with optional [`PblConstants`] validation.
pub fn diagnose_convective_velocity_scale_batch_with_constants<T: FullposFloat>(
    khfl: &[T],
    kqfl: &[T],
    t_bot: &[T],
    q_bot: &[T],
    blh: &[T],
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<ConvectiveVelocityScaleBatch<T>> {
    let ncol = khfl.len();
    check_len("kqfl", kqfl, ncol)?;
    check_len("t_bot", t_bot, ncol)?;
    check_len("q_bot", q_bot, ncol)?;
    check_len("blh", blh, ncol)?;
    let mut khvfl_out = vec![T::ZERO; ncol];
    let mut w_star_out = vec![T::ZERO; ncol];
    let kernel = ConvVelKernel {
        khfl,
        kqfl,
        t_bot,
        q_bot,
        blh,
        khvfl_out: &mut khvfl_out,
        w_star_out: &mut w_star_out,
    };
    dispatch_pbl(constants, pbl_constants, kernel)?;
    Ok(ConvectiveVelocityScaleBatch {
        khvfl: khvfl_out,
        w_star: w_star_out,
    })
}

/// Diagnose CY49R1 `VDFHGHTN` `khvfl` and `w_*` using default [`PblConstants`].
pub fn diagnose_convective_velocity_scale_batch<T: FullposFloat>(
    khfl: &[T],
    kqfl: &[T],
    t_bot: &[T],
    q_bot: &[T],
    blh: &[T],
    constants: Option<&ThermodynamicConstants>,
) -> Result<ConvectiveVelocityScaleBatch<T>> {
    diagnose_convective_velocity_scale_batch_with_constants(
        khfl, kqfl, t_bot, q_bot, blh, constants, None,
    )
}

struct LayerRiKernel<'a, T: FullposFloat> {
    u: &'a [T],
    v: &'a [T],
    t: &'a [T],
    q: &'a [T],
    geom: &'a [T],
    nlev: usize,
    ncol: usize,
    pri: &'a mut [T],
}

impl<T: FullposFloat> PblDispatch for LayerRiKernel<'_, T> {
    fn run<C: ThermoConstSource, P: PblConstSource>(self, tc: C, pc: P) -> Result<()> {
        if self.nlev <= 1 || self.ncol == 0 {
            return Ok(());
        }
        let nlev = self.nlev;
        let ncol = self.ncol;
        let retv = tc.retv();
        let repdu2 = pc.repdu2();
        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
        let tiles = split_col_tiles(self.pri, nlev, ncol, tile_cols)?;
        let u = self.u;
        let v = self.v;
        let t = self.t;
        let q = self.q;
        let geom = self.geom;
        let run_tile = |mut tile: ColTileMut<'_, T>| {
            let start = tile.col_start();
            let width = tile.width();
            for k in 0..(nlev - 1) {
                let row0 = k * ncol + start;
                let row1 = (k + 1) * ncol + start;
                let dst = tile.level_mut(k);
                for lj in 0..width {
                    let i0 = row0 + lj;
                    let i1 = row1 + lj;
                    let g0 = geom[i0].to_f64();
                    let g1 = geom[i1].to_f64();
                    let q0 = q[i0].to_f64();
                    let q1 = q[i1].to_f64();
                    let t0 = t[i0].to_f64();
                    let t1 = t[i1].to_f64();
                    let cptgz0 = g0 + t0 * tc.cp_moist(q0);
                    let cptgz1 = g1 + t1 * tc.cp_moist(q1);
                    let dz = g0 - g1;
                    let du = u[i0].to_f64() - u[i1].to_f64();
                    let dv = v[i0].to_f64() - v[i1].to_f64();
                    let zdu2 = clamp_min_nan(du * du + dv * dv, repdu2);
                    let zdroro =
                        2.0 * (cptgz0 - cptgz1) / (cptgz0 + cptgz1 - g0 - g1) + retv * (q0 - q1);
                    dst[lj] = T::from_f64(dz * zdroro / zdu2);
                }
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
        Ok(())
    }
}

/// Diagnose CY49R1 `VDFHGHTN` layer-to-layer Richardson number `PRI` across `(nlev, ncol)`
/// (`k = 0..nlev-1`; lowest level `k = nlev - 1` is `0.0`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_layer_richardson_batch_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<Vec<T>> {
    check_positive_nlev("diagnose_layer_richardson_batch_with_constants", nlev)?;
    let n_total = nlev * ncol;
    check_lens(
        &[("u", u), ("v", v), ("t", t), ("q", q), ("geom", geom)],
        n_total,
    )?;
    validate_top_down_field(
        "diagnose_layer_richardson_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;
    let mut pri = vec![T::ZERO; n_total];
    let kernel = LayerRiKernel {
        u,
        v,
        t,
        q,
        geom,
        nlev,
        ncol,
        pri: &mut pri,
    };
    dispatch_pbl(constants, pbl_constants, kernel)?;
    Ok(pri)
}

/// Diagnose CY49R1 `VDFHGHTN` layer-to-layer Richardson number `PRI` using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_layer_richardson_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    diagnose_layer_richardson_batch_with_constants(u, v, t, q, geom, nlev, ncol, constants, None)
}

// ---------------------------------------------------------------------------
// 4. Turbulence EDR & Ellrod-1 / F3D (`diag_turb.F90`)
// ---------------------------------------------------------------------------

/// Optional non-orographic / convective GWD inputs (`LEGWWMS = .TRUE.`) for [`diagnose_turbulence_edr_batch_with_constants`].
#[derive(Debug, Clone, Copy)]
pub struct ConvectiveGwdInput<'a, T> {
    /// Convection type per column (`KTYPE`, convective GWD activates where `k_type == 1`).
    pub k_type: &'a [i32],
    /// 0-based maximum level index for gravity-wave enhancement (`JK <= KLAUNCH`).
    pub k_launch: usize,
    /// 0-based top level index of convective heating integral (`NJKT1 - 1`).
    pub k_heat_top: usize,
    /// 0-based bottom level index of convective heating integral (`NJKT5 - 1`).
    pub k_heat_bot: usize,
    /// Convective temperature tendency `PTEND_T` [K s-1], shape `(nlev, ncol)`.
    pub tend_t: &'a [T],
    /// Half-level pressure `PAPH` \[Pa\], shape `(nlev + 1, ncol)`.
    pub paph: &'a [T],
}

/// Batch output for CY49R1 `DIAG_TURB` operational clear-air & mountain-wave turbulence EDR.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TurbulenceEdrBatch<T> {
    /// Clear-air turbulence Eddy Dissipation Rate `EDR_CAT` [(m2 s-3)^(1/3)], shape `(nlev, ncol)`.
    pub edr_cat: Vec<T>,
    /// Mountain-wave / convective GWD Eddy Dissipation Rate `EDR_MWT` [(m2 s-3)^(1/3)], shape `(nlev, ncol)`.
    pub edr_mwt: Vec<T>,
}

/// Batch output for CY49R1 `DIAG_TURB` Ellrod-1 and optional 3D frontogenesis diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CatEllrodBatch<T> {
    /// Vertical wind shear `|dV/dz|` [s-1], shape `(nlev, ncol)`.
    pub shear: Vec<T>,
    /// Total horizontal deformation [s-1], shape `(nlev, ncol)`.
    pub deformation: Vec<T>,
    /// Ellrod-1 turbulence index `shear * deformation` [s-2], shape `(nlev, ncol)`.
    pub ellrod1: Vec<T>,
    /// Ellrod-1 mapped and Ri-scaled CAT EDR [(m2 s-3)^(1/3)], shape `(nlev, ncol)`.
    pub edr_ellrod: Vec<T>,
    /// Optional 3D frontogenesis function `|F3D|` [K m-1 s-1], shape `(nlev, ncol)`.
    pub f3d: Option<Vec<T>>,
    /// Optional 3D frontogenesis mountain-wave EDR [(m2 s-3)^(1/3)], shape `(nlev, ncol)`.
    pub edr_mwt: Option<Vec<T>>,
}

#[derive(Clone, Copy)]
struct ConvectiveGwdInputRef<'a> {
    k_type: &'a [i32],
    k_launch: usize,
    k_heat_top: usize,
    k_heat_bot: usize,
    tend_t: FloatSliceRef<'a>,
    paph: FloatSliceRef<'a>,
}

struct TurbEdrKernel<'a> {
    u: FloatSliceRef<'a>,
    v: FloatSliceRef<'a>,
    tend_udif: FloatSliceRef<'a>,
    tend_vdif: FloatSliceRef<'a>,
    tenogw_u: FloatSliceRef<'a>,
    tenogw_v: FloatSliceRef<'a>,
    disscu: FloatSliceRef<'a>,
    k_top: usize,
    nlev: usize,
    ncol: usize,
    gwd: Option<ConvectiveGwdInputRef<'a>>,
    edr_cat: FloatSliceMut<'a>,
    edr_mwt: FloatSliceMut<'a>,
}

impl PblDispatch for TurbEdrKernel<'_> {
    #[inline(never)]
    fn run<C: ThermoConstSource, P: PblConstSource>(self, tc: C, pc: P) -> Result<()> {
        if self.ncol == 0 {
            return Ok(());
        }
        let ncol = self.ncol;
        let nlev = self.nlev;
        let zea = pc.edr_zea();
        let zb = pc.edr_zb();
        let cat_scale = pc.edr_cat_scale();
        let c_eps = pc.edr_c_eps();
        let diss_exp = pc.diag_turb_diss_exp();
        let cgwd_exp = pc.diag_turb_cgwd_exp();
        let cp_over_g = tc.cp_dry() / tc.g();
        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
        let tiles: Vec<(FloatColTileMut<'_>, FloatColTileMut<'_>)> =
            split_float_col_tiles(self.edr_cat, nlev, ncol, tile_cols)?
                .into_iter()
                .zip(split_float_col_tiles(self.edr_mwt, nlev, ncol, tile_cols)?)
                .collect();

        let u = self.u;
        let v = self.v;
        let tend_udif = self.tend_udif;
        let tend_vdif = self.tend_vdif;
        let tenogw_u = self.tenogw_u;
        let tenogw_v = self.tenogw_v;
        let disscu = self.disscu;
        let k_top = self.k_top;
        let gwd_opt = self.gwd;

        let run_tile =
            |(mut cat_tile, mut mwt_tile): (FloatColTileMut<'_>, FloatColTileMut<'_>)| {
                let start = cat_tile.col_start();
                let tile_w = cat_tile.width();
                let mut zheat = [0.0_f64; STREAM_TILE_COLS];
                if let Some(gwd) = gwd_opt {
                    for k in (gwd.k_heat_top..=gwd.k_heat_bot).rev() {
                        let row = k * ncol;
                        let row1 = (k + 1) * ncol;
                        for (lj, heat_val) in zheat[..tile_w].iter_mut().enumerate() {
                            let j = start + lj;
                            if gwd.k_type[j] == 1 {
                                let dp = gwd.paph.get_f64(row1 + j) - gwd.paph.get_f64(row + j);
                                *heat_val += gwd.tend_t.get_f64(row + j) * dp * cp_over_g;
                            }
                        }
                    }
                }

                for k in (k_top..nlev).rev() {
                    let row = k * ncol;
                    for (lj, &heat_val) in zheat[..tile_w].iter().enumerate() {
                        let idx = row + start + lj;
                        let uk = u.get_f64(idx);
                        let vk = v.get_f64(idx);
                        let tud = tend_udif.get_f64(idx);
                        let tvd = tend_vdif.get_f64(idx);
                        let ugw = tenogw_u.get_f64(idx);
                        let vgw = tenogw_v.get_f64(idx);
                        let dcu = disscu.get_f64(idx);
                        let wind_gwd_bad = !uk.is_finite()
                            || !vk.is_finite()
                            || !ugw.is_finite()
                            || !vgw.is_finite();
                        let t_diff = (uk * tud + vk * tvd).abs();
                        let t_gw = (uk * ugw + vk * vgw).abs();
                        let ztdiss =
                            pow_pos_fast(t_diff, diss_exp) + pow_pos_fast(t_gw, diss_exp) + dcu;
                        let mapped = zea[4] * pow_pos_fast(ztdiss, zb[4]);
                        let mut cat = if wind_gwd_bad
                            || !tud.is_finite()
                            || !tvd.is_finite()
                            || !dcu.is_finite()
                        {
                            f64::NAN
                        } else {
                            cat_scale * clamp_max_nan(mapped, 1.0)
                        };
                        let mut mwt = if wind_gwd_bad { f64::NAN } else { 0.0_f64 };

                        if let Some(gwd) = gwd_opt {
                            // Upstream `diag_turb.F90:383-387`: activate for ZHEAT > 2.0, cap ZTKE at 1e5.
                            if k < nlev - 1 && k <= gwd.k_launch {
                                if !heat_val.is_finite() {
                                    cat = f64::NAN;
                                    mwt = f64::NAN;
                                } else if heat_val > 2.0 {
                                    let ztke = clamp_max_nan(
                                        (ugw * uk + vgw * vk).abs()
                                            * clamp_min_nan(heat_val - 1.0, 0.0),
                                        1.0e5,
                                    );
                                    let zcgwd = zea[3]
                                        * pow_pos_fast(pow_pos_fast(c_eps * ztke, cgwd_exp), zb[3]);
                                    cat = clamp_max_nan(cat + zcgwd, 1.0);
                                    mwt = clamp_max_nan(mwt + zcgwd, 1.0);
                                }
                            }
                        }

                        cat_tile.set_local_f64(k, lj, cat);
                        mwt_tile.set_local_f64(k, lj, mwt);
                    }
                }
            };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
        Ok(())
    }
}

/// Diagnose CY49R1 `DIAG_TURB` operational turbulence Eddy Dissipation Rate (`edr_cat`, `edr_mwt`)
/// over levels `k_top..nlev`, with optional `LEGWWMS` convective GWD enhancement.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_turbulence_edr_batch_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    tend_udif: &[T],
    tend_vdif: &[T],
    tenogw_u: &[T],
    tenogw_v: &[T],
    disscu: &[T],
    nlev: usize,
    ncol: usize,
    k_top: usize,
    gwd: Option<&ConvectiveGwdInput<'_, T>>,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<TurbulenceEdrBatch<T>> {
    check_positive_nlev("diagnose_turbulence_edr_batch_with_constants", nlev)?;
    if k_top >= nlev {
        return Err(FullposError::InvalidArgument(format!(
            "k_top={k_top} must be < nlev={nlev}"
        )));
    }
    let n_total = nlev * ncol;
    check_lens(
        &[
            ("u", u),
            ("v", v),
            ("tend_udif", tend_udif),
            ("tend_vdif", tend_vdif),
            ("tenogw_u", tenogw_u),
            ("tenogw_v", tenogw_v),
            ("disscu", disscu),
        ],
        n_total,
    )?;
    if let Some(g) = gwd {
        if g.k_launch >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "k_launch={} must be < nlev={nlev}",
                g.k_launch
            )));
        }
        if g.k_heat_top > g.k_heat_bot || g.k_heat_bot >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "invalid convective heating range [{}..={}] for nlev={nlev}",
                g.k_heat_top, g.k_heat_bot
            )));
        }
        check_len("k_type", g.k_type, ncol)?;
        check_len("tend_t", g.tend_t, n_total)?;
        check_len("paph", g.paph, (nlev + 1) * ncol)?;
        validate_top_down_field(
            "diagnose_turbulence_edr_batch_with_constants",
            "paph",
            g.paph,
            nlev + 1,
            ncol,
            VerticalOrder::HalfLevelPressure,
        )?;
    }
    let mut edr_cat = vec![T::ZERO; n_total];
    let mut edr_mwt = vec![T::ZERO; n_total];
    let gwd_ref = gwd.map(|g| ConvectiveGwdInputRef {
        k_type: g.k_type,
        k_launch: g.k_launch,
        k_heat_top: g.k_heat_top,
        k_heat_bot: g.k_heat_bot,
        tend_t: T::as_float_slice(g.tend_t),
        paph: T::as_float_slice(g.paph),
    });
    let kernel = TurbEdrKernel {
        u: T::as_float_slice(u),
        v: T::as_float_slice(v),
        tend_udif: T::as_float_slice(tend_udif),
        tend_vdif: T::as_float_slice(tend_vdif),
        tenogw_u: T::as_float_slice(tenogw_u),
        tenogw_v: T::as_float_slice(tenogw_v),
        disscu: T::as_float_slice(disscu),
        k_top,
        nlev,
        ncol,
        gwd: gwd_ref,
        edr_cat: T::as_float_slice_mut(&mut edr_cat),
        edr_mwt: T::as_float_slice_mut(&mut edr_mwt),
    };
    dispatch_pbl(constants, pbl_constants, kernel)?;
    Ok(TurbulenceEdrBatch { edr_cat, edr_mwt })
}

/// Diagnose CY49R1 `DIAG_TURB` operational turbulence EDR using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_turbulence_edr_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    tend_udif: &[T],
    tend_vdif: &[T],
    tenogw_u: &[T],
    tenogw_v: &[T],
    disscu: &[T],
    nlev: usize,
    ncol: usize,
    k_top: usize,
    gwd: Option<&ConvectiveGwdInput<'_, T>>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<TurbulenceEdrBatch<T>> {
    diagnose_turbulence_edr_batch_with_constants(
        u, v, tend_udif, tend_vdif, tenogw_u, tenogw_v, disscu, nlev, ncol, k_top, gwd, constants,
        None,
    )
}

struct CatEllrodKernel<'a> {
    u: FloatSliceRef<'a>,
    v: FloatSliceRef<'a>,
    t: FloatSliceRef<'a>,
    p: FloatSliceRef<'a>,
    geom: FloatSliceRef<'a>,
    dudx: FloatSliceRef<'a>,
    dvdx: FloatSliceRef<'a>,
    vor: FloatSliceRef<'a>,
    div: FloatSliceRef<'a>,
    ri: Option<FloatSliceRef<'a>>,
    dtdx: Option<FloatSliceRef<'a>>,
    dtdy: Option<FloatSliceRef<'a>>,
    orog: Option<FloatSliceRef<'a>>,
    orog_std: Option<FloatSliceRef<'a>>,
    uv_low: Option<FloatSliceRef<'a>>,
    nlev: usize,
    ncol: usize,
    k_top: usize,
    shear: FloatSliceMut<'a>,
    deformation: FloatSliceMut<'a>,
    ellrod1: FloatSliceMut<'a>,
    edr_ellrod: FloatSliceMut<'a>,
    f3d: Option<FloatSliceMut<'a>>,
    edr_mwt: Option<FloatSliceMut<'a>>,
}

impl PblDispatch for CatEllrodKernel<'_> {
    #[inline(never)]
    fn run<C: ThermoConstSource, P: PblConstSource>(self, tc: C, pc: P) -> Result<()> {
        struct EllrodTile<'a> {
            shear: FloatColTileMut<'a>,
            deformation: FloatColTileMut<'a>,
            ellrod1: FloatColTileMut<'a>,
            edr_ellrod: FloatColTileMut<'a>,
            f3d: Option<FloatColTileMut<'a>>,
            edr_mwt: Option<FloatColTileMut<'a>>,
        }

        if self.ncol == 0 || self.nlev < 2 {
            return Ok(());
        }
        let nlev = self.nlev;
        let ncol = self.ncol;
        let k_start = self.k_top.max(1);
        if k_start >= nlev {
            return Ok(());
        }
        let g = tc.g();
        let rkappa = tc.rkappa();
        let p_ref = pc.eis_p_ref_pa();
        let zea = pc.edr_zea();
        let zb = pc.edr_zb();
        let ellrod_scale = pc.edr_ellrod_scale();
        let orog_max = pc.edr_orog_max_m();
        let orog_std_min = pc.edr_orog_std_min_m();

        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
        let tiles: Vec<EllrodTile<'_>> = split_float_col_tiles(self.shear, nlev, ncol, tile_cols)?
            .into_iter()
            .zip(split_float_col_tiles(
                self.deformation,
                nlev,
                ncol,
                tile_cols,
            )?)
            .zip(split_float_col_tiles(self.ellrod1, nlev, ncol, tile_cols)?)
            .zip(split_float_col_tiles(
                self.edr_ellrod,
                nlev,
                ncol,
                tile_cols,
            )?)
            .zip(split_opt_float_col_tiles(self.f3d, nlev, ncol, tile_cols)?)
            .zip(split_opt_float_col_tiles(
                self.edr_mwt,
                nlev,
                ncol,
                tile_cols,
            )?)
            .map(
                |(((((shear, deformation), ellrod1), edr_ellrod), f3d), edr_mwt)| EllrodTile {
                    shear,
                    deformation,
                    ellrod1,
                    edr_ellrod,
                    f3d,
                    edr_mwt,
                },
            )
            .collect();

        let u = self.u;
        let v = self.v;
        let t = self.t;
        let p = self.p;
        let geom = self.geom;
        let dudx = self.dudx;
        let dvdx = self.dvdx;
        let vor = self.vor;
        let div = self.div;
        let ri = self.ri;
        let dtdx_opt = self.dtdx;
        let dtdy_opt = self.dtdy;
        let orog_opt = self.orog;
        let orog_std_opt = self.orog_std;
        let uv_low_opt = self.uv_low;

        let run_tile = |mut tile: EllrodTile<'_>| {
            let start = tile.shear.col_start();
            let tile_w = tile.shear.width();
            let mut theta_prev = [0.0_f64; STREAM_TILE_COLS];
            let mut zsmw = [0.0_f64; STREAM_TILE_COLS];
            let ik_init = k_start - 1;
            let init_row = ik_init * ncol;
            for lj in 0..tile_w {
                let j = start + lj;
                let idx = init_row + j;
                let pk = p.get_f64(idx);
                let exn = if !pk.is_finite() || pk <= 0.0 {
                    f64::NAN
                } else {
                    pow_pos_fast(p_ref / pk, rkappa)
                };
                theta_prev[lj] = t.get_f64(idx) * exn;
                if let (Some(orog), Some(ostd), Some(uvl)) = (orog_opt, orog_std_opt, uv_low_opt) {
                    let ost = ostd.get_f64(j);
                    if !ost.is_finite() {
                        zsmw[lj] = f64::NAN;
                    } else if ost >= orog_std_min {
                        zsmw[lj] = clamp_min_nan(uvl.get_f64(j), 0.0)
                            * clamp_nan(orog.get_f64(j), 0.0, orog_max);
                    }
                }
            }

            for k in k_start..nlev {
                let ik = k - 1;
                let row_ik = ik * ncol;
                let row = k * ncol;
                for lj in 0..tile_w {
                    let j = start + lj;
                    let idx = row + j;
                    let idx_ik = row_ik + j;
                    let zdz = g / (geom.get_f64(idx_ik) - geom.get_f64(idx));
                    let dudz = (u.get_f64(idx_ik) - u.get_f64(idx)) * zdz;
                    let dvdz = (v.get_f64(idx_ik) - v.get_f64(idx)) * zdz;

                    let dudx_v = dudx.get_f64(idx);
                    let dvdx_v = dvdx.get_f64(idx);
                    let vor_v = vor.get_f64(idx);
                    let div_v = div.get_f64(idx);
                    let dudy = dvdx_v - vor_v;
                    let dvdy = div_v - dudx_v;

                    let shr = (dudz * dudz + dvdz * dvdz).sqrt();
                    let def = ((dvdx_v + dudy) * (dvdx_v + dudy)
                        + (dudx_v - dvdy) * (dudx_v - dvdy))
                        .sqrt();
                    let el1 = shr * def;
                    let zel1 = zea[0] * pow_pos_fast(el1, zb[0]);
                    let ri_damp = match ri {
                        // Upstream `diag_turb.F90:288`: Ri floor 1e-6 and 0.5/Ri damping cap.
                        Some(r) => clamp_max_nan(0.5 / clamp_min_nan(r.get_f64(idx), 1.0e-6), 1.0),
                        None => 1.0,
                    };
                    let edr_el = clamp_max_nan(ellrod_scale * zel1 * ri_damp, 1.0);

                    let pk = p.get_f64(idx);
                    let exn = if !pk.is_finite() || pk <= 0.0 {
                        f64::NAN
                    } else {
                        pow_pos_fast(p_ref / pk, rkappa)
                    };
                    let theta_cur = t.get_f64(idx) * exn;
                    let dthetadz = (theta_prev[lj] - theta_cur) * zdz;
                    theta_prev[lj] = theta_cur;

                    tile.shear.set_local_f64(k, lj, shr);
                    tile.deformation.set_local_f64(k, lj, def);
                    tile.ellrod1.set_local_f64(k, lj, el1);
                    tile.edr_ellrod.set_local_f64(k, lj, edr_el);
                    if let (Some(tx_s), Some(ty_s), Some(f3_tile), Some(mw_tile)) =
                        (dtdx_opt, dtdy_opt, tile.f3d.as_mut(), tile.edr_mwt.as_mut())
                    {
                        let dtdx_v = tx_s.get_f64(idx) * exn;
                        let dtdy_v = ty_s.get_f64(idx) * exn;
                        let dwdz = -div_v;
                        let del_th =
                            (dtdx_v * dtdx_v + dtdy_v * dtdy_v + dthetadz * dthetadz).sqrt();
                        let f3d_abs = if del_th < 1.0e-12 {
                            // A vanishing potential-temperature gradient zeroes the numerator
                            // only when every wind derivative is finite.
                            let derivs = [dudx_v, dudy, dvdx_v, dvdy, dudz, dvdz, dwdz];
                            if derivs.iter().any(|&d| !is_finite_fp(d)) {
                                f64::NAN
                            } else {
                                0.0
                            }
                        } else {
                            let num = -dtdx_v * (dtdx_v * dudx_v + dtdy_v * dvdx_v)
                                - dtdy_v * (dtdx_v * dudy + dtdy_v * dvdy)
                                - dthetadz * (dtdx_v * dudz + dtdy_v * dvdz + dthetadz * dwdz);
                            (num / del_th).abs()
                        };
                        let mwt =
                            clamp_max_nan(zea[2] * pow_pos_fast(f3d_abs * zsmw[lj], zb[2]), 1.0);
                        f3_tile.set_local_f64(k, lj, f3d_abs);
                        mw_tile.set_local_f64(k, lj, mwt);
                    }
                }
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
        Ok(())
    }
}

/// Diagnose CY49R1 `DIAG_TURB` Ellrod-1 clear-air turbulence and optional 3D frontogenesis
/// mountain-wave turbulence over `(nlev, ncol)` columns.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cat_ellrod_batch_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    p: &[T],
    geom: &[T],
    dudx: &[T],
    dvdx: &[T],
    vor: &[T],
    div: &[T],
    nlev: usize,
    ncol: usize,
    k_top: usize,
    ri: Option<&[T]>,
    dtdx: Option<&[T]>,
    dtdy: Option<&[T]>,
    orog: Option<&[T]>,
    orog_std: Option<&[T]>,
    uv_low: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<CatEllrodBatch<T>> {
    check_positive_nlev("diagnose_cat_ellrod_batch_with_constants", nlev)?;
    if k_top >= nlev {
        return Err(FullposError::InvalidArgument(format!(
            "k_top={k_top} must be < nlev={nlev}"
        )));
    }
    if dtdx.is_some() != dtdy.is_some() {
        return Err(FullposError::InvalidArgument(
            "dtdx and dtdy must both be Some or both be None".to_string(),
        ));
    }
    let n_orog_some = usize::from(orog.is_some())
        + usize::from(orog_std.is_some())
        + usize::from(uv_low.is_some());
    if n_orog_some != 0 && n_orog_some != 3 {
        return Err(FullposError::InvalidArgument(
            "orog, orog_std, and uv_low must all be Some or all be None".to_string(),
        ));
    }
    let n_total = nlev * ncol;
    check_lens(
        &[
            ("u", u),
            ("v", v),
            ("t", t),
            ("p", p),
            ("geom", geom),
            ("dudx", dudx),
            ("dvdx", dvdx),
            ("vor", vor),
            ("div", div),
        ],
        n_total,
    )?;
    check_opt_lens(&[("ri", ri), ("dtdx", dtdx), ("dtdy", dtdy)], n_total)?;
    check_opt_lens(
        &[("orog", orog), ("orog_std", orog_std), ("uv_low", uv_low)],
        ncol,
    )?;
    validate_top_down_field(
        "diagnose_cat_ellrod_batch_with_constants",
        "p",
        p,
        nlev,
        ncol,
        VerticalOrder::Pressure,
    )?;
    validate_top_down_field(
        "diagnose_cat_ellrod_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    let mut shear = vec![T::ZERO; n_total];
    let mut deformation = vec![T::ZERO; n_total];
    let mut ellrod1 = vec![T::ZERO; n_total];
    let mut edr_ellrod = vec![T::ZERO; n_total];
    let has_f3d = dtdx.is_some();
    let mut f3d = has_f3d.then(|| vec![T::ZERO; n_total]);
    let mut edr_mwt = has_f3d.then(|| vec![T::ZERO; n_total]);

    let kernel = CatEllrodKernel {
        u: T::as_float_slice(u),
        v: T::as_float_slice(v),
        t: T::as_float_slice(t),
        p: T::as_float_slice(p),
        geom: T::as_float_slice(geom),
        dudx: T::as_float_slice(dudx),
        dvdx: T::as_float_slice(dvdx),
        vor: T::as_float_slice(vor),
        div: T::as_float_slice(div),
        ri: ri.map(T::as_float_slice),
        dtdx: dtdx.map(T::as_float_slice),
        dtdy: dtdy.map(T::as_float_slice),
        orog: orog.map(T::as_float_slice),
        orog_std: orog_std.map(T::as_float_slice),
        uv_low: uv_low.map(T::as_float_slice),
        nlev,
        ncol,
        k_top,
        shear: T::as_float_slice_mut(&mut shear),
        deformation: T::as_float_slice_mut(&mut deformation),
        ellrod1: T::as_float_slice_mut(&mut ellrod1),
        edr_ellrod: T::as_float_slice_mut(&mut edr_ellrod),
        f3d: f3d.as_deref_mut().map(T::as_float_slice_mut),
        edr_mwt: edr_mwt.as_deref_mut().map(T::as_float_slice_mut),
    };
    dispatch_pbl(constants, pbl_constants, kernel)?;
    Ok(CatEllrodBatch {
        shear,
        deformation,
        ellrod1,
        edr_ellrod,
        f3d,
        edr_mwt,
    })
}

/// Diagnose CY49R1 `DIAG_TURB` Ellrod-1 and optional 3D frontogenesis diagnostics using default
/// constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cat_ellrod_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    p: &[T],
    geom: &[T],
    dudx: &[T],
    dvdx: &[T],
    vor: &[T],
    div: &[T],
    nlev: usize,
    ncol: usize,
    k_top: usize,
    ri: Option<&[T]>,
    dtdx: Option<&[T]>,
    dtdy: Option<&[T]>,
    orog: Option<&[T]>,
    orog_std: Option<&[T]>,
    uv_low: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<CatEllrodBatch<T>> {
    diagnose_cat_ellrod_batch_with_constants(
        u, v, t, p, geom, dudx, dvdx, vor, div, nlev, ncol, k_top, ri, dtdx, dtdy, orog, orog_std,
        uv_low, constants, None,
    )
}

// ---------------------------------------------------------------------------
// 5. Atmospheric refractivity & radar ducting (`ductdia.F90`)
// ---------------------------------------------------------------------------

/// Batch output for CY49R1 `DUCTDIA` atmospheric refractivity and radar ducting diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DuctingBatch<T> {
    /// Minimum `-dN/dz` inside trapping layer [m-1] (`PDNDZ_MIN`, missing sentinel if no duct).
    pub dndz_min: Vec<T>,
    /// Mean `-dN/dz` across trapping layer [m-1] (`PDNDZ_AVG`, missing sentinel if no duct).
    pub dndz_avg: Vec<T>,
    /// Duct base height `PZDCBOT` \[m\] (`missing sentinel` if no duct).
    pub duct_base_height: Vec<T>,
    /// Trapping layer base height `PZTLBOT` \[m\] (`0.0` if `ITLBOT == KLEV`, missing sentinel if no duct).
    pub trapping_base_height: Vec<T>,
    /// Trapping layer top height `PZTLTOP` \[m\] (`missing sentinel` if no duct).
    pub trapping_top_height: Vec<T>,
    /// Optional 3D atmospheric refractivity `N` [N-units], shape `(nlev, ncol)`.
    pub refractivity: Option<Vec<T>>,
}

#[derive(Debug, Clone, Copy)]
struct DuctColState {
    tl_bot: f64,
    tl_top: f64,
    n_old: f64,
    z_old: f64,
    n_tl_bot: f64,
    n_tl_top: f64,
    dndz_min: f64,
    zm_min: f64,
    zm_surf: f64,
    rev_itl_bot: usize,
    ll_duct: u8,
    has_tl_top: u8,
    nan_corrupted: u8,
}

impl DuctColState {
    fn init(miss: f64) -> Self {
        Self {
            tl_bot: miss,
            tl_top: miss,
            n_old: 0.0,
            z_old: 0.0,
            n_tl_bot: 0.0,
            n_tl_top: 0.0,
            dndz_min: 1.0e12,
            zm_min: 1.0e12,
            zm_surf: -9999.0,
            rev_itl_bot: 0,
            ll_duct: 0,
            has_tl_top: 0,
            nan_corrupted: 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn feed_ducting_chunk_ref<const CHECK_INVALID_P: bool>(
    tracker: &mut BottomUpTracker,
    cols: &mut [DuctColState],
    low_z_flat: &mut Vec<f64>,
    low_m_flat: &mut Vec<f64>,
    n_low_rows: &mut usize,
    low_rows_active: &mut bool,
    t: FloatSliceRef<'_>,
    q: FloatSliceRef<'_>,
    p: FloatSliceRef<'_>,
    geom: FloatSliceRef<'_>,
    k_start: usize,
    chunk_levels: usize,
    refr_out: Option<FloatSliceMut<'_>>,
    inv_g: f64,
    retv: f64,
    c1: f64,
    c2: f64,
    curv: f64,
    zmax: f64,
) -> Result<()> {
    let ncol = tracker.ncol;
    let nlev = tracker.nlev;
    if ncol == 0 {
        return Ok(());
    }
    let need_refr = refr_out.is_some();

    struct DuctTile<'a> {
        start: usize,
        cols: &'a mut [DuctColState],
        done: &'a mut [u8],
        refr: Option<FloatColTileMut<'a>>,
        low_z: Option<ColTileMut<'a, f64>>,
        low_m: Option<ColTileMut<'a, f64>>,
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels));
    let ntiles = ncol.div_ceil(tile_cols);
    let (needed_rows, low_z_slice, low_m_slice) = if *low_rows_active {
        let needed_rows = nlev - k_start;
        let needed_elems = needed_rows * ncol;
        if low_z_flat.len() < needed_elems {
            low_z_flat.resize(needed_elems, 0.0);
            low_m_flat.resize(needed_elems, 0.0);
        }
        *n_low_rows = (*n_low_rows).max(needed_rows);
        (
            needed_rows,
            Some(&mut low_z_flat[..needed_elems]),
            Some(&mut low_m_flat[..needed_elems]),
        )
    } else {
        (0, None, None)
    };

    let mut i_cols = cols.chunks_mut(tile_cols);
    let mut i_done = tracker.done.chunks_mut(tile_cols);
    let mut i_refr =
        split_opt_float_col_tiles(refr_out, chunk_levels, ncol, tile_cols)?.into_iter();
    let mut i_lz = split_opt_col_tiles(low_z_slice, needed_rows, ncol, tile_cols)?.into_iter();
    let mut i_lm = split_opt_col_tiles(low_m_slice, needed_rows, ncol, tile_cols)?.into_iter();
    let mut tiles = Vec::with_capacity(ntiles);
    for tile_idx in 0..ntiles {
        let (Some(cols), Some(done), Some(refr), Some(low_z), Some(low_m)) = (
            i_cols.next(),
            i_done.next(),
            i_refr.next(),
            i_lz.next(),
            i_lm.next(),
        ) else {
            break;
        };
        tiles.push(DuctTile {
            start: tile_idx * tile_cols,
            cols,
            done,
            refr,
            low_z,
            low_m,
        });
    }

    let newly_done = AtomicUsize::new(0);
    let any_below_zmax_top = AtomicBool::new(false);

    let run_tile = |mut tile: DuctTile<'_>| {
        let width = tile.cols.len();
        let mut tile_done = 0usize;
        let mut tile_below_zmax = false;
        for lj in 0..width {
            let j = tile.start + lj;
            let mut col_done = tile.done[lj] != 0;
            if !need_refr && col_done {
                continue;
            }
            let c = &mut tile.cols[lj];
            for lk in (0..chunk_levels).rev() {
                let k_glob = k_start + lk;
                let rev_k = (nlev - 1) - k_glob;
                let idx = lk * ncol + j;
                let tk = t.get_f64(idx);
                let qk = q.get_f64(idx);
                let pk = p.get_f64(idx);
                let zk = geom.get_f64(idx) * inv_g;
                let invalid_sample = if CHECK_INVALID_P {
                    !(pk > 0.0 && pk < f64::INFINITY)
                        || !(tk > 0.0 && tk < f64::INFINITY)
                        || !is_finite_fp(qk)
                } else {
                    !(tk > 0.0 && tk < f64::INFINITY)
                };
                let zn = if invalid_sample {
                    f64::NAN
                } else {
                    let ze = qk * pk * (retv + 1.0) / (1.0 + retv * qk);
                    c1 * pk / tk + c2 * ze / (tk * tk)
                };
                if let Some(rp) = tile.refr.as_mut() {
                    let zn_out = if is_finite_fp(zn) { zn } else { f64::NAN };
                    rp.set_local_f64(lk, lj, zn_out);
                }
                if col_done {
                    continue;
                }
                let zm = zn + curv * zk;
                if let (Some(lzp), Some(lmp)) = (tile.low_z.as_mut(), tile.low_m.as_mut()) {
                    lzp.set_local(rev_k, lj, zk);
                    lmp.set_local(rev_k, lj, zm);
                }
                if k_glob == nlev - 1 {
                    if !is_finite_fp(zm) {
                        c.nan_corrupted = 1;
                        col_done = true;
                        tile.done[lj] = 1;
                        tile_done += 1;
                        continue;
                    }
                    c.zm_surf = zm;
                    c.n_old = zn;
                    c.z_old = zk;
                } else if zk > zmax && zk < f64::INFINITY && c.ll_duct == 0 {
                    c.n_old = zn;
                    c.z_old = zk;
                    continue;
                } else {
                    let zdndz = (zn - c.n_old) / (zk - c.z_old);
                    if !is_finite_fp(zm) || !is_finite_fp(zdndz) {
                        c.nan_corrupted = 1;
                        col_done = true;
                        tile.done[lj] = 1;
                        tile_done += 1;
                        continue;
                    }
                    if zk <= zmax && zdndz <= -curv && c.ll_duct == 0 {
                        c.tl_bot = if k_glob + 1 == nlev - 1 { 0.0 } else { c.z_old };
                        c.n_tl_bot = c.n_old;
                        c.rev_itl_bot = rev_k - 1;
                        c.ll_duct = 1;
                    }
                    if zdndz > -curv && c.ll_duct != 0 && c.has_tl_top == 0 {
                        c.tl_top = c.z_old;
                        c.n_tl_top = c.n_old;
                        c.has_tl_top = 1;
                        col_done = true;
                        tile.done[lj] = 1;
                        tile_done += 1;
                    }
                    if c.ll_duct != 0 && c.tl_bot >= 0.0 && c.has_tl_top == 0 {
                        c.dndz_min = min_nan(c.dndz_min, zdndz);
                        c.zm_min = min_nan(c.zm_min, zm);
                        if k_glob == 0 {
                            c.tl_top = zk;
                            c.n_tl_top = zn;
                            c.has_tl_top = 1;
                            col_done = true;
                            tile.done[lj] = 1;
                            tile_done += 1;
                        }
                    }
                    c.n_old = zn;
                    c.z_old = zk;
                }
                if lk == 0 && !col_done && c.ll_duct == 0 && (zk <= zmax || !is_finite_fp(zk)) {
                    tile_below_zmax = true;
                }
            }
        }
        if tile_done > 0 {
            newly_done.fetch_add(tile_done, Ordering::Relaxed);
        }
        if tile_below_zmax {
            any_below_zmax_top.store(true, Ordering::Relaxed);
        }
    };
    if par {
        tiles.into_par_iter().for_each(run_tile);
    } else {
        tiles.into_iter().for_each(run_tile);
    }
    tracker.done_count += newly_done.load(Ordering::Relaxed);
    if *low_rows_active && !any_below_zmax_top.load(Ordering::Relaxed) {
        *low_rows_active = false;
    }
    Ok(())
}

/// Bottom-up `O(ncol)` + compact low-level `(z, M)` accumulator for CY49R1 `DUCTDIA`.
#[derive(Debug, Clone)]
pub struct StreamingDuctingAccumulator<T: FullposFloat> {
    tracker: BottomUpTracker,
    consts: ConstState,
    cols: Vec<DuctColState>,
    last_finite_geom: Vec<f64>,
    last_finite_p: Vec<f64>,
    low_z_flat: Vec<f64>,
    low_m_flat: Vec<f64>,
    n_low_rows: usize,
    low_rows_active: bool,
    _marker: core::marker::PhantomData<T>,
}

impl<T: FullposFloat> StreamingDuctingAccumulator<T> {
    /// Create a new [`StreamDirection::BottomUp`] refractivity ducting accumulator.
    pub fn new(
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<Self> {
        let tracker = BottomUpTracker::new("StreamingDuctingAccumulator", nlev, ncol)?;
        let consts = ConstState::new(constants, pbl_constants)?;
        let miss = consts.custom_pc.duct_missing_value();
        Ok(Self {
            tracker,
            consts,
            cols: vec![DuctColState::init(miss); ncol],
            last_finite_geom: vec![f64::NAN; ncol],
            last_finite_p: vec![f64::NAN; ncol],
            low_z_flat: Vec::new(),
            low_m_flat: Vec::new(),
            n_low_rows: 0,
            low_rows_active: true,
            _marker: core::marker::PhantomData,
        })
    }

    /// Return the vertical ingestion direction (`StreamDirection::BottomUp`).
    #[inline]
    pub const fn direction(&self) -> StreamDirection {
        StreamDirection::BottomUp
    }

    /// Ingest a vertical chunk `[k_start, k_stop)` in bottom-up order.
    pub fn feed_chunk(
        &mut self,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        self.feed_chunk_internal(t, q, p, geom, k_start, k_stop, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_chunk_internal(
        &mut self,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        k_start: usize,
        k_stop: usize,
        refr_out: Option<&mut [T]>,
    ) -> Result<bool> {
        ensure_not_consumed(self.tracker.consumed)?;
        let chunk_levels = check_chunk_slices(
            "StreamingDuctingAccumulator::feed_chunk",
            self.tracker.nlev,
            self.tracker.ncol,
            k_start,
            k_stop,
            self.tracker.expected_k_stop,
            &[("t", t), ("q", q), ("p", p), ("geom", geom)],
        )?;
        if let Some(ref r) = refr_out {
            check_len("refractivity", r, chunk_levels * self.tracker.ncol)?;
        }
        let has_invalid_p = validate_and_update_bottom_up_chunks(
            "StreamingDuctingAccumulator::feed_chunk",
            k_start,
            chunk_levels,
            self.tracker.ncol,
            &mut [
                BottomUpOrderField {
                    name: "geom",
                    slice: T::as_float_slice(geom),
                    last_finite: &mut self.last_finite_geom,
                    order: VerticalOrder::Geopotential,
                },
                BottomUpOrderField {
                    name: "p",
                    slice: T::as_float_slice(p),
                    last_finite: &mut self.last_finite_p,
                    order: VerticalOrder::Pressure,
                },
            ],
        )?;
        self.tracker.expected_k_stop = k_start;
        if refr_out.is_none() && self.tracker.all_done() {
            return Ok(true);
        }
        let (inv_g, retv, c1, c2, curv, zmax) = if self.consts.is_default {
            (
                1.0 / DefaultThermo.g(),
                DefaultThermo.retv(),
                DefaultPbl.duct_c1(),
                DefaultPbl.duct_c2(),
                DefaultPbl.duct_earth_curvature(),
                DefaultPbl.duct_zmax_m(),
            )
        } else {
            (
                1.0 / self.consts.custom_tc.g(),
                self.consts.custom_tc.retv(),
                self.consts.custom_pc.duct_c1(),
                self.consts.custom_pc.duct_c2(),
                self.consts.custom_pc.duct_earth_curvature(),
                self.consts.custom_pc.duct_zmax_m(),
            )
        };
        if has_invalid_p {
            feed_ducting_chunk_ref::<true>(
                &mut self.tracker,
                &mut self.cols,
                &mut self.low_z_flat,
                &mut self.low_m_flat,
                &mut self.n_low_rows,
                &mut self.low_rows_active,
                T::as_float_slice(t),
                T::as_float_slice(q),
                T::as_float_slice(p),
                T::as_float_slice(geom),
                k_start,
                chunk_levels,
                refr_out.map(T::as_float_slice_mut),
                inv_g,
                retv,
                c1,
                c2,
                curv,
                zmax,
            )?;
        } else {
            feed_ducting_chunk_ref::<false>(
                &mut self.tracker,
                &mut self.cols,
                &mut self.low_z_flat,
                &mut self.low_m_flat,
                &mut self.n_low_rows,
                &mut self.low_rows_active,
                T::as_float_slice(t),
                T::as_float_slice(q),
                T::as_float_slice(p),
                T::as_float_slice(geom),
                k_start,
                chunk_levels,
                refr_out.map(T::as_float_slice_mut),
                inv_g,
                retv,
                c1,
                c2,
                curv,
                zmax,
            )?;
        }
        Ok(self.tracker.all_done())
    }

    fn finalize_with_refr(&self, refractivity: Option<Vec<T>>) -> Result<DuctingBatch<T>> {
        ensure_not_consumed(self.tracker.consumed)?;
        if self.tracker.expected_k_stop > 0 && !self.tracker.all_done() {
            return Err(FullposError::InvalidArgument(format!(
                "StreamingDuctingAccumulator::finalize called before full column ingestion ({} level(s) remaining and not all columns completed)",
                self.tracker.expected_k_stop
            )));
        }
        let ncol = self.tracker.ncol;
        let miss = if self.consts.is_default {
            DefaultPbl.duct_missing_value()
        } else {
            self.consts.custom_pc.duct_missing_value()
        };
        let mut dndz_min = vec![T::from_f64(miss); ncol];
        let mut dndz_avg = vec![T::from_f64(miss); ncol];
        let mut duct_base_height = vec![T::from_f64(miss); ncol];
        let mut trapping_base_height = vec![T::from_f64(miss); ncol];
        let mut trapping_top_height = vec![T::from_f64(miss); ncol];

        struct DuctFinTile<'a, T> {
            start: usize,
            dmin: &'a mut [T],
            davg: &'a mut [T],
            dc: &'a mut [T],
            tlb: &'a mut [T],
            tlt: &'a mut [T],
        }
        let ntiles = ncol.div_ceil(STREAM_TILE_COLS);
        let mut i_dmin = dndz_min.chunks_mut(STREAM_TILE_COLS);
        let mut i_davg = dndz_avg.chunks_mut(STREAM_TILE_COLS);
        let mut i_dc = duct_base_height.chunks_mut(STREAM_TILE_COLS);
        let mut i_tlb = trapping_base_height.chunks_mut(STREAM_TILE_COLS);
        let mut i_tlt = trapping_top_height.chunks_mut(STREAM_TILE_COLS);
        let mut tiles = Vec::with_capacity(ntiles);
        for tile_idx in 0..ntiles {
            let (Some(dmin), Some(davg), Some(dc), Some(tlb), Some(tlt)) = (
                i_dmin.next(),
                i_davg.next(),
                i_dc.next(),
                i_tlb.next(),
                i_tlt.next(),
            ) else {
                break;
            };
            tiles.push(DuctFinTile {
                start: tile_idx * STREAM_TILE_COLS,
                dmin,
                davg,
                dc,
                tlb,
                tlt,
            });
        }

        let run_tile = |tile: DuctFinTile<'_, T>| {
            for lj in 0..tile.dmin.len() {
                let j = tile.start + lj;
                let c = &self.cols[j];
                if c.nan_corrupted != 0 {
                    let nan_t = T::from_f64(f64::NAN);
                    tile.dmin[lj] = nan_t;
                    tile.davg[lj] = nan_t;
                    tile.dc[lj] = nan_t;
                    tile.tlb[lj] = nan_t;
                    tile.tlt[lj] = nan_t;
                    continue;
                }
                if c.ll_duct == 0 {
                    continue;
                }
                let mut dc_bot = 0.0_f64;
                if c.zm_surf < c.zm_min {
                    let rev_stop = c.rev_itl_bot.min(self.n_low_rows.saturating_sub(1));
                    for rev_k in 1..=rev_stop {
                        let m_hi = self.low_m_flat[rev_k * ncol + j];
                        let m_lo = self.low_m_flat[(rev_k - 1) * ncol + j];
                        if m_hi > c.zm_min && m_lo <= c.zm_min {
                            let z_hi = self.low_z_flat[rev_k * ncol + j];
                            let z_lo = self.low_z_flat[(rev_k - 1) * ncol + j];
                            dc_bot = clamp_min_nan(
                                z_lo + (z_hi - z_lo) * (c.zm_min - m_lo) / (m_hi - m_lo),
                                0.0,
                            );
                            break;
                        }
                    }
                }
                let dz_tl = c.tl_top - c.tl_bot;
                let avg = if dz_tl.abs() > 0.0 {
                    -(c.n_tl_top - c.n_tl_bot) / dz_tl
                } else {
                    -c.dndz_min
                };
                tile.dmin[lj] = T::from_f64(-c.dndz_min);
                tile.davg[lj] = T::from_f64(avg);
                tile.dc[lj] = T::from_f64(dc_bot);
                tile.tlb[lj] = T::from_f64(c.tl_bot);
                tile.tlt[lj] = T::from_f64(c.tl_top);
            }
        };
        if should_parallelize(ncol) {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }

        Ok(DuctingBatch {
            dndz_min,
            dndz_avg,
            duct_base_height,
            trapping_base_height,
            trapping_top_height,
            refractivity,
        })
    }
}

impl<T: FullposFloat> StreamingAccumulator for StreamingDuctingAccumulator<T> {
    type Output = DuctingBatch<T>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let low_bytes = (self.n_low_rows as u64) * (self.tracker.ncol as u64) * 16;
        let extra = (self.cols.len() as u64) * (core::mem::size_of::<DuctColState>() as u64)
            + (self.last_finite_geom.len() as u64) * 8
            + (self.last_finite_p.len() as u64) * 8
            + low_bytes;
        self.tracker
            .estimate_bytes(chunk_levels, extra, 4, core::mem::size_of::<T>() as u64)
    }

    fn reset(&mut self) {
        let ncol = self.tracker.ncol;
        let miss = if self.consts.is_default {
            DefaultPbl.duct_missing_value()
        } else {
            self.consts.custom_pc.duct_missing_value()
        };
        self.tracker.reset();
        reset_vec_with(&mut self.cols, ncol, DuctColState::init(miss));
        reset_vec_with(&mut self.last_finite_geom, ncol, f64::NAN);
        reset_vec_with(&mut self.last_finite_p, ncol, f64::NAN);
        self.n_low_rows = 0;
        self.low_rows_active = true;
    }

    fn finalize(&self) -> Result<Self::Output> {
        self.finalize_with_refr(None)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        let out = self.finalize()?;
        if consume {
            self.tracker.consumed = true;
            self.cols = Vec::new();
            self.low_z_flat = Vec::new();
            self.low_m_flat = Vec::new();
        }
        Ok(out)
    }
}

/// Diagnose CY49R1 `DUCTDIA` atmospheric refractivity and radar ducting over `(nlev, ncol)`
/// columns, with optional 3D `refractivity` output (`return_refractivity`) and [`PblConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_refractivity_ducting_batch_with_constants<T: FullposFloat>(
    t: &[T],
    q: &[T],
    p: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    return_refractivity: bool,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<DuctingBatch<T>> {
    let mut acc = StreamingDuctingAccumulator::new(nlev, ncol, constants, pbl_constants)?;
    let mut refr = return_refractivity.then(|| vec![T::ZERO; nlev * ncol]);
    acc.feed_chunk_internal(t, q, p, geom, 0, nlev, refr.as_deref_mut())?;
    acc.finalize_with_refr(refr)
}

/// Diagnose CY49R1 `DUCTDIA` atmospheric refractivity and radar ducting using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_refractivity_ducting_batch<T: FullposFloat>(
    t: &[T],
    q: &[T],
    p: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    return_refractivity: bool,
    constants: Option<&ThermodynamicConstants>,
) -> Result<DuctingBatch<T>> {
    diagnose_refractivity_ducting_batch_with_constants(
        t,
        q,
        p,
        geom,
        nlev,
        ncol,
        return_refractivity,
        constants,
        None,
    )
}

// ---------------------------------------------------------------------------
// 6. Turbulent Orographic Form Drag (`vdftofdc.F90`)
// ---------------------------------------------------------------------------

struct TofdKernel<'a, T: FullposFloat> {
    u: &'a [T],
    v: &'a [T],
    geom: &'a [T],
    sigflt: &'a [T],
    nlev: usize,
    ncol: usize,
    out: &'a mut [T],
}

impl<T: FullposFloat> PblDispatch for TofdKernel<'_, T> {
    fn run<C: ThermoConstSource, P: PblConstSource>(self, tc: C, pc: P) -> Result<()> {
        let ncol = self.ncol;
        if ncol == 0 {
            return Ok(());
        }
        let nlev = self.nlev;
        let inv_g = 1.0 / tc.g();
        let repdu2 = pc.repdu2();
        let rplrg = pc.rplrg();
        let zmax = pc.tofd_zmax_m() / rplrg;
        let ziz = pc.tofd_iz_m() / rplrg;
        let zin = pc.tofd_in();
        let zfact2 = pc.tofd_zfact2();

        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
        let tiles = split_col_tiles(self.out, nlev, ncol, tile_cols)?;
        let u = self.u;
        let v = self.v;
        let geom = self.geom;
        let sigflt = self.sigflt;
        let run_tile = |mut tile: ColTileMut<'_, T>| {
            let start = tile.col_start();
            let width = tile.width();
            for k in 0..nlev {
                let row = k * ncol + start;
                let dst = tile.level_mut(k);
                for lj in 0..width {
                    let j = start + lj;
                    let idx = row + lj;
                    let zz = geom[idx].to_f64() * inv_g;
                    let val = if !zz.is_finite() {
                        f64::NAN
                    } else if zz > 0.0 && zz <= zmax {
                        let s = sigflt[j].to_f64();
                        let zcoef = zfact2 * s * s;
                        let uk = u[idx].to_f64();
                        let vk = v[idx].to_f64();
                        let uabs = clamp_min_nan(uk * uk + vk * vk, repdu2).sqrt();
                        let ratio = zz / ziz;
                        let exp_term = fast_exp_f64(-(ratio * ratio.sqrt()));
                        let pow_term = fast_exp_f64(zin * fast_ln_f64(zz));
                        zcoef * uabs * exp_term * pow_term
                    } else {
                        0.0
                    };
                    dst[lj] = T::from_f64(val);
                }
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
        Ok(())
    }
}

/// Diagnose CY49R1 `VDFTOFDC` turbulent orographic form drag diagonal coefficients `PTOFDC`
/// [s-1] over `(nlev, ncol)` columns with 2D `sigflt[ncol]` broadcast.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tofd_batch_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geom: &[T],
    sigflt: &[T],
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<Vec<T>> {
    check_positive_nlev("diagnose_tofd_batch_with_constants", nlev)?;
    let n_total = nlev * ncol;
    check_lens(&[("u", u), ("v", v), ("geom", geom)], n_total)?;
    check_len("sigflt", sigflt, ncol)?;
    let mut out = vec![T::ZERO; n_total];
    let kernel = TofdKernel {
        u,
        v,
        geom,
        sigflt,
        nlev,
        ncol,
        out: &mut out,
    };
    dispatch_pbl(constants, pbl_constants, kernel)?;
    Ok(out)
}

/// Diagnose CY49R1 `VDFTOFDC` turbulent orographic form drag coefficients using default constants.
pub fn diagnose_tofd_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geom: &[T],
    sigflt: &[T],
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    diagnose_tofd_batch_with_constants(u, v, geom, sigflt, nlev, ncol, constants, None)
}

#[cfg(test)]
#[path = "pbl_tests.rs"]
mod tests;

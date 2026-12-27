//! Surface-layer Monin-Obukhov similarity, roughness lengths, screen-level diagnostics,
//! and ocean skin temperature parameterizations following ECMWF OpenIFS CY49R1.
//!
//! Implements:
//! - `fcsvdfs.h`, `suvexcs_mod.F90`, and `suvexc_mod.F90` stability functions and `RITBL`
//! - `fcz0.h` and `vupdz0_mod.F90` sea/sea-ice roughness lengths and flux-based MO scaling
//! - `vexcs_mod.F90` iterative profile-based surface exchange coefficients
//! - `sppcfl_mod.F90` 2 m temperature/humidity/dewpoint and 10 m wind/neutral-wind diagnostics
//! - `voskin_mod.F90` Formulation C ocean cool-skin and warm-layer skin temperature

use core::f64::consts::{FRAC_PI_2, PI};
use std::sync::OnceLock;

use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, DefaultThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use fullpos_core::{
    clamp_max_nan, clamp_min_nan, clamp_nan, max_nan, min_nan, FullposError, FullposFloat, Result,
};
use rayon::prelude::*;

use crate::execution::adaptive_tile_plan;
use crate::moist_thermo::{resolve_liquid_r2es, resolve_liquid_tetens, MoistThermoConstants};

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 `suvexc_mod.F90` & `suvexcs_mod.F90` constants
// ---------------------------------------------------------------------------

/// Von Karman constant (`YOS_EXC::RKAP`).
pub const RKAP: f64 = 0.4;
/// Charnock constant (`YOS_EXC::RCHAR`).
pub const RCHAR: f64 = 0.018;
/// Minimum squared wind speed security constant `[m2 s-2]` (`YOS_EXC::REPDU2`).
pub const REPDU2: f64 = 0.01;
/// Minimum friction velocity security constant `[m s-1]` (`YOS_EXC::REPUST`).
pub const REPUST: f64 = 1.0e-4;
/// Kinematic viscosity of dry air `[m2 s-1]` (`YOS_EXC::RNU`).
pub const RNU: f64 = 1.5e-5;
/// Smooth-flow momentum roughness coefficient `0.11 * RNU` `[m2 s-1]` (`YOS_EXC::RNUM`).
pub const RNUM: f64 = 0.11 * RNU;
/// Smooth-flow heat roughness coefficient `0.40 * RNU` `[m2 s-1]` (`YOS_EXC::RNUH`).
pub const RNUH: f64 = 0.40 * RNU;
/// Smooth-flow moisture roughness coefficient `0.62 * RNU` `[m2 s-1]` (`YOS_EXC::RNUQ`).
pub const RNUQ: f64 = 0.62 * RNU;
/// Default PBL depth for convective `w_*` gustiness `[m]` (`YOS_EXC::RPARZI`).
pub const RPARZI: f64 = 1000.0;
/// Dyer-Hicks unstable stability parameter (`YOS_EXCS::RCDHALF`).
pub const RCDHALF: f64 = 16.0;
/// `PI / 2` used in unstable momentum profile correction (`YOS_EXCS::RCDHPI2`).
pub const RCDHPI2: f64 = FRAC_PI_2;
/// Holtslag-De Bruin stable parameter `a` (`YOS_EXCS::RCHBA`).
pub const RCHBA: f64 = 1.0;
/// Holtslag-De Bruin stable parameter `b` (`YOS_EXCS::RCHBB`).
pub const RCHBB: f64 = 2.0 / 3.0;
/// Holtslag-De Bruin stable parameter `c` (`YOS_EXCS::RCHBC`).
pub const RCHBC: f64 = 5.0;
/// Holtslag-De Bruin stable parameter `d` (`YOS_EXCS::RCHBD`).
pub const RCHBD: f64 = 0.35;
/// Holtslag-De Bruin stable parameter `(2/3) * a` (`YOS_EXCS::RCHB23A`).
pub const RCHB23A: f64 = (2.0 / 3.0) * RCHBA;
/// Holtslag-De Bruin stable ratio `c / d` (`YOS_EXCS::RCHBCD`).
pub const RCHBCD: f64 = RCHBC / RCHBD;
/// Holtslag-De Bruin stable product `b * c / d` (`YOS_EXCS::RCHBBCD`).
pub const RCHBBCD: f64 = RCHBB * RCHBC / RCHBD;
/// Maximum stable `z / L` boundary-layer height limiter (`YOS_EXCS::RCHBHDL`).
pub const RCHBHDL: f64 = 5.0;
/// Hogstrom stable momentum gradient coefficient (`YOS_EXCS::RCHETA`).
pub const RCHETA: f64 = 5.0;
/// Ellison-Turner stable heat gradient coefficient (`YOS_EXCS::RCHETB`).
pub const RCHETB: f64 = 4.0;
/// Default sea-ice roughness length `[m]` (`YOS_EXC::RZ0ICE`).
pub const RZ0ICE: f64 = 0.001;

const DEFAULT_RNUM_COEFF: f64 = 0.11;
const DEFAULT_RNUH_COEFF: f64 = 0.40;
const DEFAULT_RNUQ_COEFF: f64 = 0.62;
const DEFAULT_Z0HQ_MIN: f64 = 1.0e-7;
const DEFAULT_ZCDFC: f64 = 2.0e-3;
const DEFAULT_KNMI_ZSCALE: f64 = 0.3;
const DEFAULT_KNMI_ZLIMVAL: f64 = 0.75;
const DEFAULT_OCEAN_RHO_W: f64 = 1025.0;
const DEFAULT_OCEAN_RHO_A: f64 = 1.2;
const DEFAULT_OCEAN_CP_W: f64 = 4190.0;
const DEFAULT_OCEAN_KW: f64 = 0.6;
const DEFAULT_OCEAN_CSA: f64 = 6.0;
const DEFAULT_OCEAN_CRA: f64 = 0.23;
const DEFAULT_OCEAN_DZC: f64 = 3.0;
const DEFAULT_OCEAN_NU_PROFILE: f64 = 0.3;
const DEFAULT_LOUIS_B: f64 = 5.0;
const DEFAULT_LOUIS_C: f64 = 5.0;
const DEFAULT_LOUIS_D: f64 = 5.0;
const DEFAULT_AZ0ICE: f64 = 6.05e-3;
const DEFAULT_BZ0ICE: f64 = 17.0;
const DEFAULT_CZ0ICE: f64 = 0.93e-3;
// CY49R1 `voskin_mod.F90` declares `ZT0=273.16`, `ZCRA=.23`, and `ZNUW` polynomial
// coefficients as default REAL (`f32`) literals widened into `JPRB` (`f64`).
const DEFAULT_OCEAN_T0_K: f64 = 273.16_f32 as f64;
const DEFAULT_OCEAN_NUW_C0: f64 = 1.7588e-6_f32 as f64;
const DEFAULT_OCEAN_NUW_C1: f64 = 5.1029e-8_f32 as f64;
const DEFAULT_OCEAN_NUW_C2: f64 = 6.4864e-10_f32 as f64;
const DEFAULT_OCEAN_ZEPS: f64 = 1.0e-8;
const DEFAULT_OCEAN_ALPHA_MIN: f64 = 1.0e-5;
const DEFAULT_OCEAN_ALPHA_COEFF: f64 = 2.1e-5;
const DEFAULT_OCEAN_ALPHA_EXP: f64 = 0.79;
const DEFAULT_OCEAN_ALPHA_OFFSET_K: f64 = 3.2;

const DEFAULT_ZROADRW: f64 = DEFAULT_OCEAN_RHO_A / DEFAULT_OCEAN_RHO_W;
const DEFAULT_ZROC: f64 = DEFAULT_OCEAN_RHO_W * DEFAULT_OCEAN_CP_W;
/// Exact `f64` value of `1.0 - 0.28 * exp(-71.5 * 3.0) - 0.27 * exp(-2.8 * 3.0) - 0.45 * exp(-0.07 * 3.0)`.
const DEFAULT_OCEAN_ZFI: f64 = 0.635_176_375_135_887_5_f64;
/// Exact `f64` value of `sqrt(1.2 / 1025.0)`.
const SQRT_DEFAULT_ZROADRW: f64 = 0.034_215_956_910_732_065_f64;
const DEFAULT_OCEAN_CRA_F32: f64 = 0.23_f32 as f64;
const DEFAULT_ZCSAH: f64 =
    (DEFAULT_OCEAN_CSA * DEFAULT_OCEAN_CSA * DEFAULT_OCEAN_CSA * DEFAULT_OCEAN_CSA)
        * (DEFAULT_OCEAN_CRA_F32 * DEFAULT_OCEAN_CRA_F32 * DEFAULT_OCEAN_CRA_F32);
const DEFAULT_ZCON3_NO_G: f64 = DEFAULT_OCEAN_DZC * RKAP / (DEFAULT_ZROADRW * SQRT_DEFAULT_ZROADRW);
const DEFAULT_ZCON4: f64 =
    (DEFAULT_OCEAN_NU_PROFILE + 1.0) * RKAP * SQRT_DEFAULT_ZROADRW / DEFAULT_OCEAN_DZC;
const DEFAULT_ZCON5: f64 =
    (DEFAULT_OCEAN_NU_PROFILE + 1.0) / (DEFAULT_OCEAN_NU_PROFILE * DEFAULT_OCEAN_DZC);

const RITBL_LEN: usize = 101;
const RIMAX: f64 = 10.0;
const DRITBL: f64 = RIMAX / (RITBL_LEN - 1) as f64;

static RITBL: OnceLock<[f64; RITBL_LEN]> = OnceLock::new();

// ---------------------------------------------------------------------------
// Runtime-overridable surface-layer constants (`SurfaceLayerConstants`)
// ---------------------------------------------------------------------------

/// Validated runtime overrides for ECMWF OpenIFS CY49R1 surface-layer, roughness,
/// screen-level, and ocean-skin constants.
///
/// Defaults match CY49R1 `YOS_EXC`, `YOS_EXCS`, `SPPCFL`, and `VOSKIN` bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceLayerConstants {
    /// Von Karman constant (`YOS_EXC::RKAP`, default `0.4`).
    pub kappa: f64,
    /// Charnock constant (`YOS_EXC::RCHAR`, default `0.018`).
    pub charnock: f64,
    /// Minimum squared wind speed `[m2 s-2]` (`YOS_EXC::REPDU2`, default `0.01`).
    pub repdu2: f64,
    /// Minimum friction velocity `[m s-1]` (`YOS_EXC::REPUST`, default `1e-4`).
    pub repust: f64,
    /// Kinematic viscosity of air `[m2 s-1]` (`YOS_EXC::RNU`, default `1.5e-5`).
    pub rnu: f64,
    /// Momentum smooth-flow viscosity multiplier (`0.11`).
    pub rnum_coeff: f64,
    /// Heat smooth-flow viscosity multiplier (`0.40`).
    pub rnuh_coeff: f64,
    /// Moisture smooth-flow viscosity multiplier (`0.62`).
    pub rnuq_coeff: f64,
    /// Boundary-layer depth `z_i` for `w_*` gustiness `[m]` (`YOS_EXC::RPARZI`, default `1000.0`).
    pub pbl_height_m: f64,
    /// Dyer-Hicks unstable stability parameter (`YOS_EXCS::RCDHALF`, default `16.0`).
    pub rcdhalf: f64,
    /// Holtslag-De Bruin stable parameter `a` (`YOS_EXCS::RCHBA`, default `1.0`).
    pub rchba: f64,
    /// Holtslag-De Bruin stable parameter `b` (`YOS_EXCS::RCHBB`, default `2/3`).
    pub rchbb: f64,
    /// Holtslag-De Bruin stable parameter `c` (`YOS_EXCS::RCHBC`, default `5.0`).
    pub rchbc: f64,
    /// Holtslag-De Bruin stable parameter `d` (`YOS_EXCS::RCHBD`, default `0.35`).
    pub rchbd: f64,
    /// Maximum stable `z / L` boundary-layer limiter (`YOS_EXCS::RCHBHDL`, default `5.0`).
    pub rchbhdl: f64,
    /// Hogstrom stable momentum gradient parameter (`YOS_EXCS::RCHETA`, default `5.0`).
    pub rcheta: f64,
    /// Ellison-Turner stable heat gradient parameter (`YOS_EXCS::RCHETB`, default `4.0`).
    pub rchetb: f64,
    /// Sea-ice roughness length `[m]` (`YOS_EXC::RZ0ICE`, default `0.001`).
    pub rz0ice: f64,
    /// Minimum sea-state heat/moisture roughness floor `[m]` (`fcz0.h::Z0HQMIN`, default `1e-7`).
    pub z0hq_min: f64,
    /// Gustiness conversion coefficient `ZCDFC` in `VUPDZ0` (`2e-3`).
    pub zcdfc: f64,
    /// KNMI stable 2 m limiter scale (`SPPCFL::ZSCALE`, default `0.3`).
    pub knmi_zscale: f64,
    /// KNMI stable 2 m asymptotic limit (`SPPCFL::ZLIMVAL`, default `0.75`).
    pub knmi_zlimval: f64,
    /// Sea-water reference density `[kg m-3]` (`VOSKIN::ZROW`, default `1025.0`).
    pub ocean_rho_w: f64,
    /// Air reference density `[kg m-3]` (`VOSKIN::ZROA`, default `1.2`).
    pub ocean_rho_a: f64,
    /// Sea-water specific heat capacity `[J kg-1 K-1]` (`VOSKIN::ZCPW`, default `4190.0`).
    pub ocean_cp_w: f64,
    /// Sea-water thermal conductivity `[W m-1 K-1]` (`VOSKIN::ZKW`, default `0.6`).
    pub ocean_kw: f64,
    /// Fairall Saunders constant (`VOSKIN::ZCSA`, default `6.0`).
    pub ocean_csa: f64,
    /// Fairall Rayleigh-Nusselt constant (`VOSKIN::ZCRA`, default `0.23`).
    pub ocean_cra: f64,
    /// Zeng warm-layer depth scale `[m]` (`VOSKIN::ZDZC`, default `3.0`).
    pub ocean_dzc: f64,
    /// Zeng warm-layer profile exponent `\nu` (`VOSKIN::ZAN`, default `0.3`).
    pub ocean_nu_profile: f64,
    /// Louis (1979) / Geleyn (1988) `ACHMT` stability constant `b` (`5.0`).
    pub louis_b: f64,
    /// Louis (1979) / Geleyn (1988) `ACHMT` stability constant `c` (`5.0`).
    pub louis_c: f64,
    /// Louis (1979) / Geleyn (1988) `ACHMT` stability constant `d` (`5.0`).
    pub louis_d: f64,
    /// Sea-ice fractional roughness Gaussian amplitude `AZ0ICE` \[m\] (`fcz0.h::PZ0ICE`, `6.05e-3`).
    pub az0ice: f64,
    /// Sea-ice fractional roughness Gaussian exponent `BZ0ICE` \[1\] (`fcz0.h::PZ0ICE`, `17.0`).
    pub bz0ice: f64,
    /// Open-water lead roughness weight `CZ0ICE` \[m\] (`fcz0.h::PZ0ICE`, `0.93e-3`).
    pub cz0ice: f64,
    /// Cool-skin reference freezing temperature `ZT0` \[K\] (`273.16_f32 as f64`).
    pub ocean_t0_k: f64,
    /// Seawater kinematic viscosity polynomial constant term `ZNUW_C0` [m2 s-1] (`1.7588e-6_f32 as f64`).
    pub ocean_nuw_c0: f64,
    /// Seawater kinematic viscosity polynomial linear term `ZNUW_C1` [m2 s-1 K-1] (`5.1029e-8_f32 as f64`).
    pub ocean_nuw_c1: f64,
    /// Seawater kinematic viscosity polynomial quadratic term `ZNUW_C2` [m2 s-1 K-2] (`6.4864e-10_f32 as f64`).
    pub ocean_nuw_c2: f64,
    /// Stokes-drift squared speed security floor `ZEPS` [m2 s-2] (`1.0e-8`).
    pub ocean_zeps: f64,
    /// Minimum seawater thermal expansion coefficient floor [K-1] (`1.0e-5`).
    pub ocean_alpha_min: f64,
    /// Seawater thermal expansion coefficient prefactor [K-1] (`2.1e-5`).
    pub ocean_alpha_coeff: f64,
    /// Seawater thermal expansion power-law exponent \[1\] (`0.79`).
    pub ocean_alpha_exp: f64,
    /// Seawater thermal expansion temperature offset above `ZT0` \[K\] (`3.2`).
    pub ocean_alpha_offset_k: f64,
}

const DEFAULT_SURFACE_CONSTANTS: SurfaceLayerConstants = SurfaceLayerConstants {
    kappa: RKAP,
    charnock: RCHAR,
    repdu2: REPDU2,
    repust: REPUST,
    rnu: RNU,
    rnum_coeff: DEFAULT_RNUM_COEFF,
    rnuh_coeff: DEFAULT_RNUH_COEFF,
    rnuq_coeff: DEFAULT_RNUQ_COEFF,
    pbl_height_m: RPARZI,
    rcdhalf: RCDHALF,
    rchba: RCHBA,
    rchbb: RCHBB,
    rchbc: RCHBC,
    rchbd: RCHBD,
    rchbhdl: RCHBHDL,
    rcheta: RCHETA,
    rchetb: RCHETB,
    rz0ice: RZ0ICE,
    z0hq_min: DEFAULT_Z0HQ_MIN,
    zcdfc: DEFAULT_ZCDFC,
    knmi_zscale: DEFAULT_KNMI_ZSCALE,
    knmi_zlimval: DEFAULT_KNMI_ZLIMVAL,
    ocean_rho_w: DEFAULT_OCEAN_RHO_W,
    ocean_rho_a: DEFAULT_OCEAN_RHO_A,
    ocean_cp_w: DEFAULT_OCEAN_CP_W,
    ocean_kw: DEFAULT_OCEAN_KW,
    ocean_csa: DEFAULT_OCEAN_CSA,
    ocean_cra: DEFAULT_OCEAN_CRA,
    ocean_dzc: DEFAULT_OCEAN_DZC,
    ocean_nu_profile: DEFAULT_OCEAN_NU_PROFILE,
    louis_b: DEFAULT_LOUIS_B,
    louis_c: DEFAULT_LOUIS_C,
    louis_d: DEFAULT_LOUIS_D,
    az0ice: DEFAULT_AZ0ICE,
    bz0ice: DEFAULT_BZ0ICE,
    cz0ice: DEFAULT_CZ0ICE,
    ocean_t0_k: DEFAULT_OCEAN_T0_K,
    ocean_nuw_c0: DEFAULT_OCEAN_NUW_C0,
    ocean_nuw_c1: DEFAULT_OCEAN_NUW_C1,
    ocean_nuw_c2: DEFAULT_OCEAN_NUW_C2,
    ocean_zeps: DEFAULT_OCEAN_ZEPS,
    ocean_alpha_min: DEFAULT_OCEAN_ALPHA_MIN,
    ocean_alpha_coeff: DEFAULT_OCEAN_ALPHA_COEFF,
    ocean_alpha_exp: DEFAULT_OCEAN_ALPHA_EXP,
    ocean_alpha_offset_k: DEFAULT_OCEAN_ALPHA_OFFSET_K,
};

impl Default for SurfaceLayerConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_SURFACE_CONSTANTS
    }
}

impl SurfaceLayerConstants {
    /// Validate that all fields are finite and satisfy physical positivity/bound invariants.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("kappa", self.kappa),
            ("repdu2", self.repdu2),
            ("repust", self.repust),
            ("rnu", self.rnu),
            ("rnum_coeff", self.rnum_coeff),
            ("rnuh_coeff", self.rnuh_coeff),
            ("rnuq_coeff", self.rnuq_coeff),
            ("rcdhalf", self.rcdhalf),
            ("rchbd", self.rchbd),
            ("rchbhdl", self.rchbhdl),
            ("rz0ice", self.rz0ice),
            ("z0hq_min", self.z0hq_min),
            ("ocean_rho_w", self.ocean_rho_w),
            ("ocean_rho_a", self.ocean_rho_a),
            ("ocean_cp_w", self.ocean_cp_w),
            ("ocean_kw", self.ocean_kw),
            ("ocean_csa", self.ocean_csa),
            ("ocean_cra", self.ocean_cra),
            ("ocean_dzc", self.ocean_dzc),
            ("ocean_nu_profile", self.ocean_nu_profile),
            ("ocean_t0_k", self.ocean_t0_k),
            ("ocean_nuw_c0", self.ocean_nuw_c0),
            ("ocean_zeps", self.ocean_zeps),
            ("ocean_alpha_min", self.ocean_alpha_min),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "SurfaceLayerConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("charnock", self.charnock),
            ("pbl_height_m", self.pbl_height_m),
            ("rchba", self.rchba),
            ("rchbb", self.rchbb),
            ("rchbc", self.rchbc),
            ("rcheta", self.rcheta),
            ("rchetb", self.rchetb),
            ("zcdfc", self.zcdfc),
            ("knmi_zscale", self.knmi_zscale),
            ("louis_b", self.louis_b),
            ("louis_c", self.louis_c),
            ("louis_d", self.louis_d),
            ("az0ice", self.az0ice),
            ("bz0ice", self.bz0ice),
            ("cz0ice", self.cz0ice),
            ("ocean_nuw_c1", self.ocean_nuw_c1),
            ("ocean_nuw_c2", self.ocean_nuw_c2),
            ("ocean_alpha_coeff", self.ocean_alpha_coeff),
            ("ocean_alpha_exp", self.ocean_alpha_exp),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "SurfaceLayerConstants.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        if !self.ocean_alpha_offset_k.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "SurfaceLayerConstants.ocean_alpha_offset_k must be finite, got {}",
                self.ocean_alpha_offset_k
            )));
        }
        if !self.knmi_zlimval.is_finite() || !(0.0..=1.0).contains(&self.knmi_zlimval) {
            return Err(FullposError::InvalidArgument(format!(
                "SurfaceLayerConstants.knmi_zlimval must be in [0.0, 1.0], got {}",
                self.knmi_zlimval
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the CY49R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_SURFACE_CONSTANTS
    }
}

// ---------------------------------------------------------------------------
// Zero-overhead SurfaceConstSource monomorphization (`DefaultSurface` vs `CustomSurface`)
// ---------------------------------------------------------------------------

trait SurfaceConstSource: Copy + Sync {
    fn kappa(self) -> f64;
    fn kappa_sq(self) -> f64;
    fn charnock(self) -> f64;
    fn repdu2(self) -> f64;
    fn repust(self) -> f64;
    fn rnum(self) -> f64;
    fn rnuh(self) -> f64;
    fn rnuq(self) -> f64;
    fn pbl_height_m(self) -> f64;
    fn rcdhalf(self) -> f64;
    fn rchba(self) -> f64;
    fn rchbb(self) -> f64;
    fn rchbd(self) -> f64;
    fn rchb23a(self) -> f64;
    fn rchbcd(self) -> f64;
    fn rchbbcd(self) -> f64;
    fn rchbhdl(self) -> f64;
    fn rcheta(self) -> f64;
    fn rchetb(self) -> f64;
    fn z0hq_min(self) -> f64;
    fn zcdfc(self) -> f64;
    fn knmi_zscale(self) -> f64;
    fn knmi_zlimval(self) -> f64;
    fn ocean_rho_a(self) -> f64;
    fn ocean_kw(self) -> f64;
    fn ocean_csa(self) -> f64;
    fn ocean_dzc(self) -> f64;
    fn ocean_nu_profile(self) -> f64;
    fn zroadrw(self) -> f64;
    fn zroc(self) -> f64;
    fn zfi(self) -> f64;
    fn zcsah(self) -> f64;
    fn zcon3_no_g(self) -> f64;
    fn zcon4(self) -> f64;
    fn zcon5(self) -> f64;
    fn ocean_t0_k(self) -> f64;
    fn ocean_nuw_c0(self) -> f64;
    fn ocean_nuw_c1(self) -> f64;
    fn ocean_nuw_c2(self) -> f64;
    fn ocean_zeps(self) -> f64;
    fn ocean_alpha_min(self) -> f64;
    fn ocean_alpha_coeff(self) -> f64;
    fn ocean_alpha_exp(self) -> f64;
    fn ocean_alpha_offset_k(self) -> f64;
}

macro_rules! impl_surface_getters {
    ($ty:ty, $self:ident => { $($name:ident => $expr:expr),+ $(,)? }) => {
        impl SurfaceConstSource for $ty {
            $(
                #[inline(always)]
                fn $name($self) -> f64 {
                    $expr
                }
            )+
        }
    };
}

#[derive(Debug, Clone, Copy)]
struct DefaultSurface;

impl_surface_getters!(DefaultSurface, self => {
    kappa => RKAP,
    kappa_sq => RKAP * RKAP,
    charnock => RCHAR,
    repdu2 => REPDU2,
    repust => REPUST,
    rnum => RNUM,
    rnuh => RNUH,
    rnuq => RNUQ,
    pbl_height_m => RPARZI,
    rcdhalf => RCDHALF,
    rchba => RCHBA,
    rchbb => RCHBB,
    rchbd => RCHBD,
    rchb23a => RCHB23A,
    rchbcd => RCHBCD,
    rchbbcd => RCHBBCD,
    rchbhdl => RCHBHDL,
    rcheta => RCHETA,
    rchetb => RCHETB,
    z0hq_min => DEFAULT_Z0HQ_MIN,
    zcdfc => DEFAULT_ZCDFC,
    knmi_zscale => DEFAULT_KNMI_ZSCALE,
    knmi_zlimval => DEFAULT_KNMI_ZLIMVAL,
    ocean_rho_a => DEFAULT_OCEAN_RHO_A,
    ocean_kw => DEFAULT_OCEAN_KW,
    ocean_csa => DEFAULT_OCEAN_CSA,
    ocean_dzc => DEFAULT_OCEAN_DZC,
    ocean_nu_profile => DEFAULT_OCEAN_NU_PROFILE,
    zroadrw => DEFAULT_ZROADRW,
    zroc => DEFAULT_ZROC,
    zfi => DEFAULT_OCEAN_ZFI,
    zcsah => DEFAULT_ZCSAH,
    zcon3_no_g => DEFAULT_ZCON3_NO_G,
    zcon4 => DEFAULT_ZCON4,
    zcon5 => DEFAULT_ZCON5,
    ocean_t0_k => DEFAULT_OCEAN_T0_K,
    ocean_nuw_c0 => DEFAULT_OCEAN_NUW_C0,
    ocean_nuw_c1 => DEFAULT_OCEAN_NUW_C1,
    ocean_nuw_c2 => DEFAULT_OCEAN_NUW_C2,
    ocean_zeps => DEFAULT_OCEAN_ZEPS,
    ocean_alpha_min => DEFAULT_OCEAN_ALPHA_MIN,
    ocean_alpha_coeff => DEFAULT_OCEAN_ALPHA_COEFF,
    ocean_alpha_exp => DEFAULT_OCEAN_ALPHA_EXP,
    ocean_alpha_offset_k => DEFAULT_OCEAN_ALPHA_OFFSET_K,
});

#[derive(Debug, Clone, Copy)]
struct CustomSurface {
    s: SurfaceLayerConstants,
    kappa_sq: f64,
    rnum: f64,
    rnuh: f64,
    rnuq: f64,
    rchb23a: f64,
    rchbcd: f64,
    rchbbcd: f64,
    zroadrw: f64,
    zroc: f64,
    zfi: f64,
    zcsah: f64,
    zcon3_no_g: f64,
    zcon4: f64,
    zcon5: f64,
}

impl CustomSurface {
    fn new(s: SurfaceLayerConstants) -> Result<Self> {
        s.validate()?;
        let rchbcd = s.rchbc / s.rchbd;
        let zroadrw = s.ocean_rho_a / s.ocean_rho_w;
        let sqrt_zroadrw = zroadrw.sqrt();
        let zdzc = s.ocean_dzc;
        let zan = s.ocean_nu_profile;
        let zfi = if zdzc == DEFAULT_OCEAN_DZC {
            DEFAULT_OCEAN_ZFI
        } else {
            1.0 - 0.28 * (-71.5 * zdzc).exp()
                - 0.27 * (-2.8 * zdzc).exp()
                - 0.45 * (-0.07 * zdzc).exp()
        };
        let zcsa = s.ocean_csa;
        // CY49R1 `voskin_mod.F90` declares `ZCRA=.23` as a default REAL (`f32`) literal.
        let zcra = if s.ocean_cra == DEFAULT_OCEAN_CRA {
            DEFAULT_OCEAN_CRA_F32
        } else {
            s.ocean_cra
        };
        Ok(Self {
            s,
            kappa_sq: s.kappa * s.kappa,
            rnum: s.rnu * s.rnum_coeff,
            rnuh: s.rnu * s.rnuh_coeff,
            rnuq: s.rnu * s.rnuq_coeff,
            rchb23a: (2.0 / 3.0) * s.rchba,
            rchbcd,
            rchbbcd: s.rchbb * rchbcd,
            zroadrw,
            zroc: s.ocean_rho_w * s.ocean_cp_w,
            zfi,
            zcsah: (zcsa * zcsa * zcsa * zcsa) * (zcra * zcra * zcra),
            zcon3_no_g: zdzc * s.kappa / (zroadrw * sqrt_zroadrw),
            zcon4: (zan + 1.0) * s.kappa * sqrt_zroadrw / zdzc,
            zcon5: (zan + 1.0) / (zan * zdzc),
        })
    }
}

impl_surface_getters!(CustomSurface, self => {
    kappa => self.s.kappa,
    kappa_sq => self.kappa_sq,
    charnock => self.s.charnock,
    repdu2 => self.s.repdu2,
    repust => self.s.repust,
    rnum => self.rnum,
    rnuh => self.rnuh,
    rnuq => self.rnuq,
    pbl_height_m => self.s.pbl_height_m,
    rcdhalf => self.s.rcdhalf,
    rchba => self.s.rchba,
    rchbb => self.s.rchbb,
    rchbd => self.s.rchbd,
    rchb23a => self.rchb23a,
    rchbcd => self.rchbcd,
    rchbbcd => self.rchbbcd,
    rchbhdl => self.s.rchbhdl,
    rcheta => self.s.rcheta,
    rchetb => self.s.rchetb,
    z0hq_min => self.s.z0hq_min,
    zcdfc => self.s.zcdfc,
    knmi_zscale => self.s.knmi_zscale,
    knmi_zlimval => self.s.knmi_zlimval,
    ocean_rho_a => self.s.ocean_rho_a,
    ocean_kw => self.s.ocean_kw,
    ocean_csa => self.s.ocean_csa,
    ocean_dzc => self.s.ocean_dzc,
    ocean_nu_profile => self.s.ocean_nu_profile,
    zroadrw => self.zroadrw,
    zroc => self.zroc,
    zfi => self.zfi,
    zcsah => self.zcsah,
    zcon3_no_g => self.zcon3_no_g,
    zcon4 => self.zcon4,
    zcon5 => self.zcon5,
    ocean_t0_k => self.s.ocean_t0_k,
    ocean_nuw_c0 => self.s.ocean_nuw_c0,
    ocean_nuw_c1 => self.s.ocean_nuw_c1,
    ocean_nuw_c2 => self.s.ocean_nuw_c2,
    ocean_zeps => self.s.ocean_zeps,
    ocean_alpha_min => self.s.ocean_alpha_min,
    ocean_alpha_coeff => self.s.ocean_alpha_coeff,
    ocean_alpha_exp => self.s.ocean_alpha_exp,
    ocean_alpha_offset_k => self.s.ocean_alpha_offset_k,
});

#[inline]
fn use_default_surface(surface_constants: Option<&SurfaceLayerConstants>) -> bool {
    match surface_constants {
        Some(sc) => sc.is_default(),
        None => true,
    }
}

#[inline]
fn resolve_custom_surface(
    surface_constants: Option<&SurfaceLayerConstants>,
) -> Result<CustomSurface> {
    let sc = surface_constants.copied().unwrap_or_default();
    CustomSurface::new(sc)
}

macro_rules! dispatch_point_surface {
    ($constants:expr, $surface_constants:expr, |$tc:ident, $sc:ident| $body:expr) => {{
        if use_default_thermo($constants) && use_default_surface($surface_constants) {
            let $tc = DefaultThermo;
            let $sc = DefaultSurface;
            $body
        } else {
            let tc_val = resolve_custom_thermo($constants)
                .expect("ThermodynamicConstants must be finite and positive");
            let sc_val = resolve_custom_surface($surface_constants)
                .expect("SurfaceLayerConstants must be finite and valid");
            let $tc = tc_val;
            let $sc = sc_val;
            $body
        }
    }};
}

// ---------------------------------------------------------------------------
// Public surface-layer configuration & state types
// ---------------------------------------------------------------------------

/// Sign convention for turbulent surface fluxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FluxSignConvention {
    /// ECMWF IFS convention: downward fluxes into the surface are positive.
    #[default]
    EcmwfDownward,
    /// Atmospheric convention: upward fluxes from surface to atmosphere are positive.
    UpwardPositive,
}

impl FluxSignConvention {
    /// Multiplicative factor converting an ECMWF downward flux into this convention.
    #[inline]
    pub const fn from_ecmwf_sign(self) -> f64 {
        match self {
            Self::EcmwfDownward => 1.0,
            Self::UpwardPositive => -1.0,
        }
    }
}

/// Monin-Obukhov surface-layer exchange and stability state.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MoninObukhovState {
    /// Friction velocity `u_*` [m s-1].
    pub u_star: f64,
    /// Convective velocity scale `w_*` [m s-1].
    pub w_star: f64,
    /// Obukhov length `L` \[m\].
    pub obukhov_length: f64,
    /// Momentum drag coefficient `C_D` \[1\].
    pub cd: f64,
    /// Heat exchange coefficient `C_H` \[1\].
    pub ch: f64,
    /// Moisture exchange coefficient `C_Q` \[1\].
    pub cq: f64,
    /// Integrated momentum stability function `\Psi_m` \[1\].
    pub psi_m: f64,
    /// Integrated heat/moisture stability function `\Psi_h` \[1\].
    pub psi_h: f64,
    /// Momentum roughness length `z_{0m}` \[m\].
    pub z0m: f64,
    /// Thermal roughness length `z_{0h}` \[m\].
    pub z0h: f64,
}

// ---------------------------------------------------------------------------
// Stability functions (`fcsvdfs.h`) & `RITBL` (`suvexcs_mod.F90`)
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn phi_m_stable_raw(zeta: f64, rcheta: f64) -> f64 {
    1.0 + rcheta * zeta
}

#[inline(always)]
pub(crate) fn phi_h_stable_raw(zeta: f64, rchetb: f64) -> f64 {
    let t = 1.0 + rchetb * zeta;
    t * t
}

#[inline(always)]
pub(crate) fn phi_m_unstable_raw(zeta: f64, rcdhalf: f64) -> f64 {
    1.0 / (1.0 - rcdhalf * zeta).sqrt().sqrt()
}

#[inline(always)]
pub(crate) fn phi_h_unstable_raw(zeta: f64, rcdhalf: f64) -> f64 {
    1.0 / (1.0 - rcdhalf * zeta).sqrt()
}

#[inline(always)]
fn psi_m_unstable_with_rcdhalf(zeta: f64, rcdhalf: f64) -> f64 {
    let z = clamp_max_nan(zeta, 0.0);
    let sq = (1.0 - rcdhalf * z).sqrt();
    let x = sq.sqrt();
    let one_plus_x = 1.0 + x;
    fast_ln_f64(one_plus_x * one_plus_x * (1.0 + sq) * 0.125) - 2.0 * x.atan() + RCDHPI2
}

#[inline(always)]
fn psi_h_unstable_with_rcdhalf(zeta: f64, rcdhalf: f64) -> f64 {
    let z = clamp_max_nan(zeta, 0.0);
    let sq = (1.0 - rcdhalf * z).sqrt();
    2.0 * fast_ln_f64((1.0 + sq) * 0.5)
}

#[inline(always)]
fn psi_m_stable_with_sc<S: SurfaceConstSource>(zeta: f64, sc: S) -> f64 {
    let z = clamp_min_nan(zeta, 0.0);
    -sc.rchbb() * (z - sc.rchbcd()) * fast_exp_f64(-sc.rchbd() * z) - sc.rchba() * z - sc.rchbbcd()
}

#[inline(always)]
fn psi_h_stable_with_sc<S: SurfaceConstSource>(zeta: f64, sc: S) -> f64 {
    let z = clamp_min_nan(zeta, 0.0);
    let t = 1.0 + sc.rchb23a() * z;
    -sc.rchbb() * (z - sc.rchbcd()) * fast_exp_f64(-sc.rchbd() * z) - t * t.sqrt() - sc.rchbbcd()
        + 1.0
}

#[inline(always)]
fn psi_m_with_sc<S: SurfaceConstSource>(zeta: f64, sc: S) -> f64 {
    if zeta > 0.0 {
        psi_m_stable_with_sc(zeta, sc)
    } else {
        psi_m_unstable_with_rcdhalf(zeta, sc.rcdhalf())
    }
}

#[inline(always)]
fn psi_h_with_sc<S: SurfaceConstSource>(zeta: f64, sc: S) -> f64 {
    if zeta > 0.0 {
        psi_h_stable_with_sc(zeta, sc)
    } else {
        psi_h_unstable_with_rcdhalf(zeta, sc.rcdhalf())
    }
}

/// Unstable integrated momentum stability function `PSIMU(zeta)` (`fcsvdfs.h`), clamping `zeta <= 0`.
#[inline]
pub fn psi_m_unstable(zeta: f64) -> f64 {
    psi_m_unstable_with_rcdhalf(zeta, RCDHALF)
}

/// Unstable integrated heat/moisture stability function `PSIHU(zeta)` (`fcsvdfs.h`), clamping `zeta <= 0`.
#[inline]
pub fn psi_h_unstable(zeta: f64) -> f64 {
    psi_h_unstable_with_rcdhalf(zeta, RCDHALF)
}

/// Stable integrated momentum stability function `PSIMS(zeta)` (`fcsvdfs.h`).
#[inline]
pub fn psi_m_stable(zeta: f64) -> f64 {
    psi_m_stable_with_sc(zeta, DefaultSurface)
}

/// Stable integrated heat/moisture stability function `PSIHS(zeta)` (`fcsvdfs.h`).
#[inline]
pub fn psi_h_stable(zeta: f64) -> f64 {
    psi_h_stable_with_sc(zeta, DefaultSurface)
}

/// Integrated momentum stability function `\Psi_m(zeta)` (`fcsvdfs.h`).
#[inline]
pub fn psi_m(zeta: f64) -> f64 {
    psi_m_with_sc(zeta, DefaultSurface)
}

/// Integrated heat/moisture stability function `\Psi_h(zeta)` (`fcsvdfs.h`).
#[inline]
pub fn psi_h(zeta: f64) -> f64 {
    psi_h_with_sc(zeta, DefaultSurface)
}

/// Gradient momentum stability function `\Phi_m(zeta)` (`fcsvdfs.h`).
#[inline]
pub fn phi_m(zeta: f64) -> f64 {
    if zeta > 0.0 {
        phi_m_stable_raw(zeta, RCHETA)
    } else {
        1.0 / (1.0 - RCDHALF * zeta).sqrt().sqrt()
    }
}

#[inline(always)]
fn phi_h_with_rcdhalf(zeta: f64, rcdhalf: f64, rchetb: f64) -> f64 {
    if zeta > 0.0 {
        phi_h_stable_raw(zeta, rchetb)
    } else {
        1.0 / (1.0 - rcdhalf * zeta).sqrt()
    }
}

/// Gradient heat/moisture stability function `\Phi_h(zeta)` (`fcsvdfs.h`).
#[inline]
pub fn phi_h(zeta: f64) -> f64 {
    phi_h_with_rcdhalf(zeta, RCDHALF, RCHETB)
}

#[inline]
fn newton_step_ri_zeta(zrib: f64, zeta: f64, rcheta: f64, rchetb: f64) -> f64 {
    let zeps = (zeta + 1.0) * 0.001;
    let zetap = zeta + zeps;
    let zetam = zeta - zeps;
    let pm_p = phi_m_stable_raw(zetap, rcheta);
    let pm_m = phi_m_stable_raw(zetam, rcheta);
    let zfxp = zrib - zetap * phi_h_stable_raw(zetap, rchetb) / (pm_p * pm_p);
    let zfxm = zrib - zetam * phi_h_stable_raw(zetam, rchetb) / (pm_m * pm_m);
    let denom = zfxp - zfxm;
    if denom.abs() > 1.0e-30 {
        zeta - zeps * (zfxp + zfxm) / denom
    } else {
        zeta
    }
}

fn build_ritbl() -> [f64; RITBL_LEN] {
    let mut table = [0.0_f64; RITBL_LEN];
    for jjp in 1..RITBL_LEN {
        let zrib = (jjp as f64) * DRITBL;
        let mut zeta = table[jjp - 1];
        let itmax = if zrib < 0.5 { 5 } else { 3 };
        for _ in 0..itmax {
            zeta = newton_step_ri_zeta(zrib, zeta, RCHETA, RCHETB);
        }
        table[jjp] = zeta;
    }
    table
}

#[inline]
fn ritbl() -> &'static [f64; RITBL_LEN] {
    RITBL.get_or_init(build_ritbl)
}

/// Interpolate stable `zeta = z / L` from bulk Richardson number `rib` using the 101-entry
/// CY49R1 `SUVEXCS` Newton table (`RIMAX = 10.0`, `DRITBL = 0.1`).
#[inline]
pub fn ritbl_zeta_from_ri(rib: f64) -> f64 {
    if rib.is_nan() {
        return f64::NAN;
    }
    if rib <= 0.0 {
        return 0.0;
    }
    let table = ritbl();
    if rib >= RIMAX {
        return table[RITBL_LEN - 1];
    }
    let idx = (rib / DRITBL).floor() as usize;
    if idx >= RITBL_LEN - 1 {
        return table[RITBL_LEN - 1];
    }
    let x2 = ((idx + 1) as f64) * DRITBL;
    let za = (x2 - rib) / DRITBL;
    let zb = 1.0 - za;
    za * table[idx] + zb * table[idx + 1]
}

#[inline]
fn ritbl_zeta_from_ri_with_sc(rib: f64, rcheta: f64, rchetb: f64) -> f64 {
    if rcheta == RCHETA && rchetb == RCHETB {
        return ritbl_zeta_from_ri(rib);
    }
    if rib.is_nan() {
        return f64::NAN;
    }
    if rib <= 0.0 {
        return 0.0;
    }
    let zrib = clamp_max_nan(rib, RIMAX);
    let mut zeta = zrib;
    for _ in 0..10 {
        zeta = clamp_min_nan(newton_step_ri_zeta(zrib, zeta, rcheta, rchetb), 0.0);
    }
    zeta
}

// ---------------------------------------------------------------------------
// Internal shared batch-tiling & validation helpers
// ---------------------------------------------------------------------------

macro_rules! dispatch_surface {
    ($constants:expr, $surface_constants:expr, |$tc:ident, $sc:ident| $body:expr) => {{
        if use_default_thermo($constants) && use_default_surface($surface_constants) {
            let $tc = DefaultThermo;
            let $sc = DefaultSurface;
            $body
        } else {
            let $tc = resolve_custom_thermo($constants)?;
            let $sc = resolve_custom_surface($surface_constants)?;
            $body
        }
    }};
}

#[inline]
fn validate_slice_len<T>(name: &str, slice: &[T], expected: usize) -> Result<()> {
    if slice.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected}"),
            format!("{name} length {}", slice.len()),
        ));
    }
    Ok(())
}

#[inline]
fn validate_opt_slice_len<T>(name: &str, slice: Option<&[T]>, expected: usize) -> Result<()> {
    if let Some(s) = slice {
        validate_slice_len(name, s, expected)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Sea and sea-ice roughness (`fcz0.h` + `vupdz0_mod.F90`)
// ---------------------------------------------------------------------------

#[inline(always)]
fn pznsea_scalar(z0_hq: f64, z0_nu: f64, z0hq_min: f64) -> f64 {
    let half_z0_nu = 0.5 * z0_nu;
    let base = -(z0_hq + half_z0_nu);
    let disc = (z0_hq * z0_hq + 0.25 * z0_nu * z0_nu).sqrt();
    let zp = base + disc;
    let zp_abs = zp.abs();
    if zp_abs == 0.0 {
        return max_nan(z0_nu, z0hq_min);
    }
    let zm = base - disc;
    let denom = zp - zm;
    let log_prod =
        ((z0_hq + zp) * fast_ln_f64(zp_abs) - (z0_hq + zm) * fast_ln_f64(zm.abs())) / denom;
    max_nan(fast_exp_f64(log_prod), z0hq_min)
}

#[inline(always)]
fn sea_roughness_with_g<S: SurfaceConstSource>(
    u_star: f64,
    charnock: Option<f64>,
    sea_state_heat: bool,
    charnock_hq: Option<f64>,
    g: f64,
    sc: S,
) -> (f64, f64, f64) {
    let eff_charnock = charnock.unwrap_or_else(|| sc.charnock());
    let u_eff = clamp_min_nan(u_star, sc.repust());
    let u_inv = 1.0 / u_eff;
    let u_star2 = u_eff * u_eff;
    let z0m = sc.rnum() * u_inv + (eff_charnock / g) * u_star2;
    let z0h_nu = sc.rnuh() * u_inv;
    let z0q_nu = sc.rnuq() * u_inv;
    if sea_state_heat {
        let eff_charnock_hq = charnock_hq.unwrap_or_else(|| sc.charnock());
        let z0whq = (eff_charnock_hq / g) * u_star2;
        let z0hq_min = sc.z0hq_min();
        (
            z0m,
            pznsea_scalar(z0whq, z0h_nu, z0hq_min),
            pznsea_scalar(z0whq, z0q_nu, z0hq_min),
        )
    } else {
        (z0m, z0h_nu, z0q_nu)
    }
}

/// Compute open-ocean roughness lengths `(z0m, z0h, z0q)` \[m\] following CY49R1 `VUPDZ0` (`JTILE=1`)
/// and `fcz0.h`, with optional [`SurfaceLayerConstants`] overrides.
#[inline]
pub fn sea_roughness_point_with_surface_constants(
    u_star: f64,
    charnock: Option<f64>,
    sea_state_heat: bool,
    charnock_hq: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> (f64, f64, f64) {
    dispatch_point_surface!(constants, surface_constants, |tc, sc| {
        sea_roughness_with_g(u_star, charnock, sea_state_heat, charnock_hq, tc.g(), sc)
    })
}

/// Compute open-ocean roughness lengths `(z0m, z0h, z0q)` \[m\] following CY49R1 `VUPDZ0` (`JTILE=1`)
/// and `fcz0.h`.
#[inline]
pub fn sea_roughness_point(
    u_star: f64,
    charnock: Option<f64>,
    sea_state_heat: bool,
    charnock_hq: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
) -> (f64, f64, f64) {
    sea_roughness_point_with_surface_constants(
        u_star,
        charnock,
        sea_state_heat,
        charnock_hq,
        constants,
        None,
    )
}

#[cold]
#[inline(never)]
fn invalid_scalar_err(name: &str, requirement: &str, val: f64) -> FullposError {
    FullposError::InvalidArgument(format!("{name} must be {requirement}, got {val}"))
}

#[inline]
fn validate_opt_nonneg_scalar(name: &str, val: Option<f64>) -> Result<()> {
    if let Some(v) = val {
        if !v.is_finite() || v < 0.0 {
            return Err(invalid_scalar_err(name, "finite and non-negative", v));
        }
    }
    Ok(())
}

#[inline]
fn validate_pos_scalar(name: &str, val: f64) -> Result<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(invalid_scalar_err(name, "finite and positive", val));
    }
    Ok(())
}

#[inline]
fn validate_opt_finite_scalar(name: &str, val: Option<f64>) -> Result<()> {
    if let Some(v) = val {
        if !v.is_finite() {
            return Err(invalid_scalar_err(name, "finite", v));
        }
    }
    Ok(())
}

/// Batch open-ocean roughness lengths `(z0m, z0h, z0q)` \[m\] using cache-resident Rayon tiles,
/// with optional [`SurfaceLayerConstants`] overrides.
pub fn sea_roughness_batch_with_surface_constants<T: FullposFloat>(
    u_star: &[T],
    charnock: Option<f64>,
    sea_state_heat: bool,
    charnock_hq: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    validate_opt_nonneg_scalar("charnock", charnock)?;
    if sea_state_heat {
        validate_opt_nonneg_scalar("charnock_hq", charnock_hq)?;
    } else {
        validate_opt_finite_scalar("charnock_hq", charnock_hq)?;
    }
    let n = u_star.len();
    let mut z0m = vec![T::ZERO; n];
    let mut z0h = vec![T::ZERO; n];
    let mut z0q = vec![T::ZERO; n];

    dispatch_surface!(constants, surface_constants, |thermo, sc| {
        if n == 0 {
            return Ok((z0m, z0h, z0q));
        }
        let g = thermo.g();
        let (par, tile_cols) = adaptive_tile_plan(n, n);
        let run_tile =
            |(tile_idx, ((m_tile, h_tile), q_tile)): (usize, ((&mut [T], &mut [T]), &mut [T]))| {
                let start = tile_idx * tile_cols;
                for lj in 0..m_tile.len() {
                    let (m, h, q) = sea_roughness_with_g(
                        u_star[start + lj].to_f64(),
                        charnock,
                        sea_state_heat,
                        charnock_hq,
                        g,
                        sc,
                    );
                    m_tile[lj] = T::from_f64(m);
                    h_tile[lj] = T::from_f64(h);
                    q_tile[lj] = T::from_f64(q);
                }
            };
        if par {
            z0m.par_chunks_mut(tile_cols)
                .zip(z0h.par_chunks_mut(tile_cols))
                .zip(z0q.par_chunks_mut(tile_cols))
                .enumerate()
                .for_each(run_tile);
        } else {
            z0m.chunks_mut(tile_cols)
                .zip(z0h.chunks_mut(tile_cols))
                .zip(z0q.chunks_mut(tile_cols))
                .enumerate()
                .for_each(run_tile);
        }
        Ok((z0m, z0h, z0q))
    })
}

/// Batch open-ocean roughness lengths `(z0m, z0h, z0q)` \[m\] using cache-resident Rayon tiles.
pub fn sea_roughness_batch<T: FullposFloat>(
    u_star: &[T],
    charnock: Option<f64>,
    sea_state_heat: bool,
    charnock_hq: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    sea_roughness_batch_with_surface_constants(
        u_star,
        charnock,
        sea_state_heat,
        charnock_hq,
        constants,
        None,
    )
}

/// Compute sea-ice aerodynamic roughness length `z0m` \[m\] (`fcz0.h::PZ0ICE`)
/// with optional [`SurfaceLayerConstants`] overrides.
#[inline]
pub fn sea_ice_roughness_point_with_constants(
    sea_ice_frac: f64,
    z0_min: f64,
    sc: Option<&SurfaceLayerConstants>,
) -> Result<f64> {
    let (az0ice, bz0ice, cz0ice) = if let Some(c) = sc {
        c.validate()?;
        (c.az0ice, c.bz0ice, c.cz0ice)
    } else {
        (DEFAULT_AZ0ICE, DEFAULT_BZ0ICE, DEFAULT_CZ0ICE)
    };
    let dx = sea_ice_frac - 0.5;
    Ok(max_nan(
        z0_min,
        (1.0 - sea_ice_frac) * cz0ice + az0ice * fast_exp_f64(-bz0ice * dx * dx),
    ))
}

/// Compute sea-ice aerodynamic roughness length `z0m` \[m\] (`fcz0.h::PZ0ICE`).
#[inline]
pub fn sea_ice_roughness_point(sea_ice_frac: f64, z0_min: f64) -> f64 {
    let dx = sea_ice_frac - 0.5;
    max_nan(
        z0_min,
        (1.0 - sea_ice_frac) * DEFAULT_CZ0ICE
            + DEFAULT_AZ0ICE * fast_exp_f64(-DEFAULT_BZ0ICE * dx * dx),
    )
}

// ---------------------------------------------------------------------------
// Monin-Obukhov from fluxes (`vupdz0_mod.F90` Step 4)
// ---------------------------------------------------------------------------

/// Configuration for flux-based Monin-Obukhov similarity diagnosis (`VUPDZ0` Step 4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoninObukhovFluxConfig {
    /// Sign convention of input `sshf` and `slhf` fluxes.
    pub flux_sign: FluxSignConvention,
    /// Accumulation period `[s]` dividing integrated fluxes (`1.0` for instantaneous).
    pub accum_seconds: f64,
    /// Optional boundary-layer depth override `z_i` `[m]` for convective `w_*` (`None` uses [`SurfaceLayerConstants::pbl_height_m`]).
    pub pbl_height_m: Option<f64>,
    /// Whether to include `w_*` convective gustiness (`2e-3 * w_*^2`) in `u_*^2`.
    pub include_wstar_gustiness: bool,
    /// Optional Charnock parameter override for open-ocean `z0m` (`None` uses [`SurfaceLayerConstants::charnock`]).
    pub charnock: Option<f64>,
}

impl Default for MoninObukhovFluxConfig {
    #[inline]
    fn default() -> Self {
        Self {
            flux_sign: FluxSignConvention::EcmwfDownward,
            accum_seconds: 1.0,
            pbl_height_m: None,
            include_wstar_gustiness: true,
            charnock: None,
        }
    }
}

/// Pointwise flux-based Monin-Obukhov state (`VUPDZ0` Step 4).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MoninObukhovFluxResult {
    /// Friction velocity `u_*` [m s-1].
    pub u_star: f64,
    /// Convective velocity scale `w_*` [m s-1].
    pub w_star: f64,
    /// Surface buoyancy flux `B` [m2 s-3].
    pub buoyancy_flux: f64,
    /// Obukhov length `L` \[m\].
    pub obukhov_length: f64,
    /// Dimensionless stability parameter `z_m / L` \[1\].
    pub zeta: f64,
    /// Surface air density `\rho` [kg m-3].
    pub rho: f64,
    /// Momentum roughness length `z_{0m}` \[m\].
    pub z0m: f64,
    /// Heat roughness length `z_{0h}` \[m\].
    pub z0h: f64,
    /// Moisture roughness length `z_{0q}` \[m\].
    pub z0q: f64,
}

/// Batch flux-based Monin-Obukhov outputs (`VUPDZ0` Step 4).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MoninObukhovFluxBatch<T> {
    /// Friction velocity `u_*` [m s-1].
    pub u_star: Vec<T>,
    /// Convective velocity scale `w_*` [m s-1].
    pub w_star: Vec<T>,
    /// Surface buoyancy flux `B` [m2 s-3].
    pub buoyancy_flux: Vec<T>,
    /// Obukhov length `L` \[m\].
    pub obukhov_length: Vec<T>,
    /// Dimensionless stability parameter `z_m / L` \[1\].
    pub zeta: Vec<T>,
    /// Surface air density `\rho` [kg m-3].
    pub rho: Vec<T>,
    /// Momentum roughness length `z_{0m}` \[m\].
    pub z0m: Vec<T>,
    /// Heat roughness length `z_{0h}` \[m\].
    pub z0h: Vec<T>,
    /// Moisture roughness length `z_{0q}` \[m\].
    pub z0q: Vec<T>,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn monin_obukhov_from_fluxes_with_thermo<C: ThermoConstSource, S: SurfaceConstSource>(
    sshf: f64,
    slhf: f64,
    ewss: f64,
    nsss: f64,
    t_ref: f64,
    q_ref: f64,
    ps: f64,
    z_m: f64,
    cfg: &MoninObukhovFluxConfig,
    thermo: C,
    sc: S,
) -> MoninObukhovFluxResult {
    let g = thermo.g();
    let rho = ps / (t_ref * thermo.r_moist(q_ref));
    let inv_acc = 1.0 / cfg.accum_seconds;
    let sign = cfg.flux_sign.from_ecmwf_sign();
    let sshf_ecmwf = sshf * sign * inv_acc;
    let slhf_ecmwf = slhf * sign * inv_acc;
    let tau = (ewss * inv_acc).hypot(nsss * inv_acc);

    let zrowq = slhf_ecmwf / thermo.lv();
    let zrowt = sshf_ecmwf / thermo.cp_dry();
    let buoyancy_flux = g * (-thermo.ctv_retv_exact() * zrowq - zrowt / t_ref) / rho;

    let pbl_h = cfg.pbl_height_m.unwrap_or_else(|| sc.pbl_height_m());
    let (w_star, w_star2) = if buoyancy_flux.is_nan() || pbl_h.is_nan() {
        (f64::NAN, f64::NAN)
    } else if buoyancy_flux > 0.0 && pbl_h > 0.0 {
        let c = (buoyancy_flux * pbl_h).cbrt();
        (c, c * c)
    } else {
        (0.0, 0.0)
    };

    let mut ust2 = tau / rho;
    if cfg.include_wstar_gustiness && (buoyancy_flux > 0.0 || w_star2.is_nan()) {
        ust2 += sc.zcdfc() * w_star2;
    }
    let u_star = clamp_min_nan(ust2.sqrt(), sc.repust());
    let ust3 = u_star * u_star * u_star;
    let kappa = sc.kappa();
    let zeta = -z_m * kappa * buoyancy_flux / ust3;
    let obukhov_length = if !ust3.is_finite() || !buoyancy_flux.is_finite() {
        f64::NAN
    } else if buoyancy_flux == 0.0 {
        f64::INFINITY
    } else {
        -ust3 / (kappa * buoyancy_flux)
    };
    let (z0m, z0h, z0q) = sea_roughness_with_g(u_star, cfg.charnock, false, cfg.charnock, g, sc);

    MoninObukhovFluxResult {
        u_star,
        w_star,
        buoyancy_flux,
        obukhov_length,
        zeta,
        rho,
        z0m,
        z0h,
        z0q,
    }
}

/// Diagnose surface-layer Monin-Obukhov state and open-ocean roughness lengths from turbulent fluxes
/// (`VUPDZ0` Step 4), with optional [`SurfaceLayerConstants`] overrides.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn monin_obukhov_from_fluxes_point_with_surface_constants(
    sshf: f64,
    slhf: f64,
    ewss: f64,
    nsss: f64,
    t_ref: f64,
    q_ref: f64,
    ps: f64,
    z_m: f64,
    cfg: &MoninObukhovFluxConfig,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> MoninObukhovFluxResult {
    dispatch_point_surface!(constants, surface_constants, |tc, sc| {
        monin_obukhov_from_fluxes_with_thermo(
            sshf, slhf, ewss, nsss, t_ref, q_ref, ps, z_m, cfg, tc, sc,
        )
    })
}

/// Diagnose surface-layer Monin-Obukhov state and open-ocean roughness lengths from turbulent fluxes
/// (`VUPDZ0` Step 4).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn monin_obukhov_from_fluxes_point(
    sshf: f64,
    slhf: f64,
    ewss: f64,
    nsss: f64,
    t_ref: f64,
    q_ref: f64,
    ps: f64,
    z_m: f64,
    cfg: &MoninObukhovFluxConfig,
    constants: Option<&ThermodynamicConstants>,
) -> MoninObukhovFluxResult {
    monin_obukhov_from_fluxes_point_with_surface_constants(
        sshf, slhf, ewss, nsss, t_ref, q_ref, ps, z_m, cfg, constants, None,
    )
}

/// Batch diagnosis of Monin-Obukhov state and open-ocean roughness lengths from turbulent fluxes
/// (`VUPDZ0` Step 4), with optional [`SurfaceLayerConstants`] overrides.
#[allow(clippy::too_many_arguments)]
pub fn monin_obukhov_from_fluxes_batch_with_surface_constants<T: FullposFloat>(
    sshf: &[T],
    slhf: &[T],
    ewss: &[T],
    nsss: &[T],
    t_ref: &[T],
    q_ref: &[T],
    ps: &[T],
    z_m: &[T],
    cfg: &MoninObukhovFluxConfig,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> Result<MoninObukhovFluxBatch<T>> {
    validate_pos_scalar("accum_seconds", cfg.accum_seconds)?;
    validate_opt_nonneg_scalar("pbl_height_m", cfg.pbl_height_m)?;
    validate_opt_nonneg_scalar("charnock", cfg.charnock)?;
    let n = sshf.len();
    validate_slice_len("slhf", slhf, n)?;
    validate_slice_len("ewss", ewss, n)?;
    validate_slice_len("nsss", nsss, n)?;
    validate_slice_len("t_ref", t_ref, n)?;
    validate_slice_len("q_ref", q_ref, n)?;
    validate_slice_len("ps", ps, n)?;
    validate_slice_len("z_m", z_m, n)?;

    let mut u_star = vec![T::ZERO; n];
    let mut w_star = vec![T::ZERO; n];
    let mut buoyancy_flux = vec![T::ZERO; n];
    let mut obukhov_length = vec![T::ZERO; n];
    let mut zeta = vec![T::ZERO; n];
    let mut rho = vec![T::ZERO; n];
    let mut z0m = vec![T::ZERO; n];
    let mut z0h = vec![T::ZERO; n];
    let mut z0q = vec![T::ZERO; n];

    struct FluxTile<'a, T> {
        start: usize,
        u_star: &'a mut [T],
        w_star: &'a mut [T],
        buoyancy_flux: &'a mut [T],
        obukhov_length: &'a mut [T],
        zeta: &'a mut [T],
        rho: &'a mut [T],
        z0m: &'a mut [T],
        z0h: &'a mut [T],
        z0q: &'a mut [T],
    }

    dispatch_surface!(constants, surface_constants, |thermo, sc| {
        if n == 0 {
            return Ok(MoninObukhovFluxBatch {
                u_star,
                w_star,
                buoyancy_flux,
                obukhov_length,
                zeta,
                rho,
                z0m,
                z0h,
                z0q,
            });
        }
        let (par, tile_cols) = adaptive_tile_plan(n, n);
        let mut it_u_star = u_star.chunks_mut(tile_cols);
        let mut it_w_star = w_star.chunks_mut(tile_cols);
        let mut it_buoy = buoyancy_flux.chunks_mut(tile_cols);
        let mut it_ob = obukhov_length.chunks_mut(tile_cols);
        let mut it_zeta = zeta.chunks_mut(tile_cols);
        let mut it_rho = rho.chunks_mut(tile_cols);
        let mut it_z0m = z0m.chunks_mut(tile_cols);
        let mut it_z0h = z0h.chunks_mut(tile_cols);
        let mut it_z0q = z0q.chunks_mut(tile_cols);

        let mut tiles = Vec::with_capacity(n.div_ceil(tile_cols));
        let mut start = 0usize;
        while let (
            Some(u_star),
            Some(w_star),
            Some(buoyancy_flux),
            Some(obukhov_length),
            Some(zeta),
            Some(rho),
            Some(z0m),
            Some(z0h),
            Some(z0q),
        ) = (
            it_u_star.next(),
            it_w_star.next(),
            it_buoy.next(),
            it_ob.next(),
            it_zeta.next(),
            it_rho.next(),
            it_z0m.next(),
            it_z0h.next(),
            it_z0q.next(),
        ) {
            let w = u_star.len();
            tiles.push(FluxTile {
                start,
                u_star,
                w_star,
                buoyancy_flux,
                obukhov_length,
                zeta,
                rho,
                z0m,
                z0h,
                z0q,
            });
            start += w;
        }

        let cfg_val = *cfg;
        let run_tile = |tile: FluxTile<'_, T>| {
            for lj in 0..tile.u_star.len() {
                let i = tile.start + lj;
                let res = monin_obukhov_from_fluxes_with_thermo(
                    sshf[i].to_f64(),
                    slhf[i].to_f64(),
                    ewss[i].to_f64(),
                    nsss[i].to_f64(),
                    t_ref[i].to_f64(),
                    q_ref[i].to_f64(),
                    ps[i].to_f64(),
                    z_m[i].to_f64(),
                    &cfg_val,
                    thermo,
                    sc,
                );
                tile.u_star[lj] = T::from_f64(res.u_star);
                tile.w_star[lj] = T::from_f64(res.w_star);
                tile.buoyancy_flux[lj] = T::from_f64(res.buoyancy_flux);
                tile.obukhov_length[lj] = T::from_f64(res.obukhov_length);
                tile.zeta[lj] = T::from_f64(res.zeta);
                tile.rho[lj] = T::from_f64(res.rho);
                tile.z0m[lj] = T::from_f64(res.z0m);
                tile.z0h[lj] = T::from_f64(res.z0h);
                tile.z0q[lj] = T::from_f64(res.z0q);
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }

        Ok(MoninObukhovFluxBatch {
            u_star,
            w_star,
            buoyancy_flux,
            obukhov_length,
            zeta,
            rho,
            z0m,
            z0h,
            z0q,
        })
    })
}

/// Batch diagnosis of Monin-Obukhov state and open-ocean roughness lengths from turbulent fluxes
/// (`VUPDZ0` Step 4).
#[allow(clippy::too_many_arguments)]
pub fn monin_obukhov_from_fluxes_batch<T: FullposFloat>(
    sshf: &[T],
    slhf: &[T],
    ewss: &[T],
    nsss: &[T],
    t_ref: &[T],
    q_ref: &[T],
    ps: &[T],
    z_m: &[T],
    cfg: &MoninObukhovFluxConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<MoninObukhovFluxBatch<T>> {
    monin_obukhov_from_fluxes_batch_with_surface_constants(
        sshf, slhf, ewss, nsss, t_ref, q_ref, ps, z_m, cfg, constants, None,
    )
}

// ---------------------------------------------------------------------------
// Monin-Obukhov from profile (`vexcs_mod.F90` exact)
// ---------------------------------------------------------------------------

/// Configuration for iterative profile-based Monin-Obukhov solver (`VEXCS`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoninObukhovProfileConfig {
    /// Number of secant iterations after initial guess and back-substitution (`3`).
    pub kitt: usize,
    /// Optional boundary-layer depth override `z_i` `[m]` for convective `w_*` (`None` uses [`SurfaceLayerConstants::pbl_height_m`]).
    pub pbl_height_m: Option<f64>,
}

impl Default for MoninObukhovProfileConfig {
    #[inline]
    fn default() -> Self {
        Self {
            kitt: 3,
            pbl_height_m: None,
        }
    }
}

/// Pointwise profile-based Monin-Obukhov and exchange-coefficient state (`VEXCS`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MoninObukhovProfileResult {
    /// Friction velocity `u_*` [m s-1].
    pub u_star: f64,
    /// Convective velocity scale `w_*` [m s-1].
    pub w_star: f64,
    /// Obukhov length `L` \[m\].
    pub obukhov_length: f64,
    /// Dimensionless stability parameter `z_{nlev} / L` \[1\].
    pub zeta: f64,
    /// Momentum drag coefficient `C_D` \[1\].
    pub cd: f64,
    /// Heat exchange coefficient `C_H` \[1\].
    pub ch: f64,
    /// Moisture exchange coefficient `C_Q` \[1\].
    pub cq: f64,
    /// Scaled momentum transfer coefficient `\rho C_D U` [kg m-2 s-1].
    pub cfm: f64,
    /// Scaled heat transfer coefficient `\rho C_H U` [kg m-2 s-1].
    pub cfh: f64,
    /// Scaled moisture transfer coefficient `\rho C_Q U` [kg m-2 s-1].
    pub cfq: f64,
    /// Kinematic heat transfer coefficient `C_H U` [m s-1].
    pub kh: f64,
    /// Kinematic tracer transfer coefficient `C_C U` [m s-1].
    pub kc: f64,
    /// Integrated momentum stability function `\Psi_m` at effective height \[1\].
    pub psi_m: f64,
    /// Integrated heat stability function `\Psi_h` at effective height \[1\].
    pub psi_h: f64,
}

impl MoninObukhovProfileResult {
    /// Fully undefined state returned for out-of-domain inputs.
    const NAN: Self = Self {
        u_star: f64::NAN,
        w_star: f64::NAN,
        obukhov_length: f64::NAN,
        zeta: f64::NAN,
        cd: f64::NAN,
        ch: f64::NAN,
        cq: f64::NAN,
        cfm: f64::NAN,
        cfh: f64::NAN,
        cfq: f64::NAN,
        kh: f64::NAN,
        kc: f64::NAN,
        psi_m: f64::NAN,
        psi_h: f64::NAN,
    };
}

/// Batch profile-based Monin-Obukhov and exchange-coefficient outputs (`VEXCS`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MoninObukhovProfileBatch<T> {
    /// Friction velocity `u_*` [m s-1].
    pub u_star: Vec<T>,
    /// Convective velocity scale `w_*` [m s-1].
    pub w_star: Vec<T>,
    /// Obukhov length `L` \[m\].
    pub obukhov_length: Vec<T>,
    /// Dimensionless stability parameter `z_{nlev} / L` \[1\].
    pub zeta: Vec<T>,
    /// Momentum drag coefficient `C_D` \[1\].
    pub cd: Vec<T>,
    /// Heat exchange coefficient `C_H` \[1\].
    pub ch: Vec<T>,
    /// Moisture exchange coefficient `C_Q` \[1\].
    pub cq: Vec<T>,
    /// Scaled momentum transfer coefficient `\rho C_D U` [kg m-2 s-1].
    pub cfm: Vec<T>,
    /// Scaled heat transfer coefficient `\rho C_H U` [kg m-2 s-1].
    pub cfh: Vec<T>,
    /// Scaled moisture transfer coefficient `\rho C_Q U` [kg m-2 s-1].
    pub cfq: Vec<T>,
    /// Kinematic heat transfer coefficient `C_H U` [m s-1].
    pub kh: Vec<T>,
    /// Kinematic tracer transfer coefficient `C_C U` [m s-1].
    pub kc: Vec<T>,
    /// Integrated momentum stability function `\Psi_m` at effective height \[1\].
    pub psi_m: Vec<T>,
    /// Integrated heat stability function `\Psi_h` at effective height \[1\].
    pub psi_h: Vec<T>,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn vexcs_with_thermo<C: ThermoConstSource, S: SurfaceConstSource>(
    u: f64,
    v: f64,
    t: f64,
    q: f64,
    ps: f64,
    geomlev: f64,
    cptgzlev: f64,
    cpts: f64,
    qsam: f64,
    z0m: f64,
    z0h: f64,
    z0q: f64,
    buom: f64,
    ucurr: f64,
    vcurr: f64,
    init_zdl: Option<f64>,
    cfg: &MoninObukhovProfileConfig,
    thermo: C,
    sc: S,
) -> MoninObukhovProfileResult {
    // Non-positive pressure, temperature or roughness lengths make the log-profile solve
    // undefined; return an all-`NaN` state instead of a partially finite one. Non-finite
    // pressure or temperature likewise poisons the density-weighted outputs.
    if !ps.is_finite()
        || !t.is_finite()
        || ps <= 0.0
        || t <= 0.0
        || z0m <= 0.0
        || z0h <= 0.0
        || z0q <= 0.0
    {
        return MoninObukhovProfileResult::NAN;
    }
    let zcon3 = sc.kappa_sq();
    let g = thermo.g();
    let retv = thermo.ctv_retv_exact();
    let rvtmp2 = thermo.cp_vapor() / thermo.cp_dry() - 1.0;
    let zcon1 = rvtmp2 - retv;

    let pbl_h = cfg.pbl_height_m.unwrap_or_else(|| sc.pbl_height_m());
    let zwst2 = if buom.is_nan() || pbl_h.is_nan() {
        f64::NAN
    } else if buom <= 0.0 || pbl_h <= 0.0 {
        0.0
    } else {
        let c = (buom * pbl_h).cbrt();
        c * c
    };
    let w_star = zwst2.sqrt();

    let du = u - ucurr;
    let dv = v - vcurr;
    let zdu2 = clamp_min_nan(du * du + dv * dv + zwst2, sc.repdu2());
    let zdroro = 2.0 * (cptgzlev - cpts) / (cptgzlev + cpts - geomlev)
        - zcon1 * (q - clamp_max_nan(qsam, 0.1));
    let zricls = geomlev * zdroro / zdu2;

    let mut znlev = geomlev / g + z0m;
    let znlev_orig = znlev;
    let mut z1dz0m = znlev / z0m;
    let mut z1dz0h = znlev / z0h;
    let mut z1dz0q = znlev / z0q;
    let z1dz1d = z1dz0m / (z1dz0m - 1.0);
    let mut zxlnm = fast_ln_f64(z1dz0m);
    let mut zxlnh = fast_ln_f64(z1dz0h);
    let mut zxlnq = fast_ln_f64(z1dz0q);

    let z1dz0md_init = 1.0 / z1dz0m;
    let z1dz0hd_init = 1.0 / z1dz0h;

    let mut zeta2 = match init_zdl {
        Some(zdl) => zdl,
        None => {
            let zeta1 = if zricls > 0.0 {
                ritbl_zeta_from_ri_with_sc(zricls * zxlnm / zxlnh, sc.rcheta(), sc.rchetb())
            } else {
                zricls * zxlnm / zxlnh
            };
            zeta1 * zxlnm * z1dz1d
        }
    };

    // Back-substitution
    let zprh = zxlnh - psi_h_with_sc(zeta2, sc) + psi_h_with_sc(zeta2 * z1dz0hd_init, sc);
    let zprm = zxlnm - psi_m_with_sc(zeta2, sc) + psi_m_with_sc(zeta2 * z1dz0md_init, sc);
    let zhu = (zprm * zprm) * z1dz1d / zprh;
    let mut zeta3 = zricls * zhu;
    let mut zf2 = zricls - zeta2 / zhu;

    // Secant iterations
    for _ in 0..cfg.kitt {
        let zprh = zxlnh - psi_h_with_sc(zeta3, sc) + psi_h_with_sc(zeta3 * z1dz0hd_init, sc);
        let zprm = zxlnm - psi_m_with_sc(zeta3, sc) + psi_m_with_sc(zeta3 * z1dz0md_init, sc);
        let zf3 = zricls - zeta3 * zprh / (z1dz1d * zprm * zprm);
        let mut zeta = if (zf3 - zf2).abs() > 1.0e-25 {
            zeta2 - zf2 * (zeta3 - zeta2) / (zf3 - zf2)
        } else {
            zeta3
        };
        if zeta * zeta3 < 0.0 {
            zeta = zeta3 * 0.5;
        }
        zeta2 = zeta3;
        zf2 = zf3;
        zeta3 = zeta;
    }

    let zeta_out = zeta3;
    let obukhov_length = if zeta_out == 0.0 {
        f64::INFINITY
    } else {
        znlev_orig / zeta_out
    };

    let rchbhdl = sc.rchbhdl();
    if zeta3 > rchbhdl {
        let zl = znlev / zeta3;
        znlev = rchbhdl * zl + max_nan(z0m, z0q);
        zeta3 = znlev / zl;
        z1dz0m = znlev / z0m;
        z1dz0h = znlev / z0h;
        z1dz0q = znlev / z0q;
        zxlnm = fast_ln_f64(z1dz0m);
        zxlnh = fast_ln_f64(z1dz0h);
        zxlnq = fast_ln_f64(z1dz0q);
    }

    let z1dz0md = 1.0 / z1dz0m;
    let z1dz0hd = 1.0 / z1dz0h;
    let z1dz0qd = 1.0 / z1dz0q;

    let zprm1 = psi_m_with_sc(zeta3, sc);
    let zprm0 = psi_m_with_sc(zeta3 * z1dz0md, sc);
    let zprh1 = psi_h_with_sc(zeta3, sc);
    let zprh0 = psi_h_with_sc(zeta3 * z1dz0hd, sc);
    let zprq0 = psi_h_with_sc(zeta3 * z1dz0qd, sc);
    let zprc0 = psi_h_with_sc(zeta3 * z1dz0md, sc);

    let zprm = zxlnm - zprm1 + zprm0;
    let zprh = zxlnh - zprh1 + zprh0;
    let zprq = zxlnq - zprh1 + zprq0;
    let zprc = zxlnm - zprh1 + zprc0;

    let rho = ps / (t * thermo.r_moist(q));
    let zuabs = zdu2.sqrt();
    let cd = zcon3 / (zprm * zprm);
    let ch = zcon3 / (zprm * zprh);
    let cq = zcon3 / (zprm * zprq);
    let cfm = zuabs * rho * cd;
    let cfh = zuabs * rho * ch;
    let cfq = zuabs * rho * cq;
    let kh = cfh / rho;
    let kc = zuabs * zcon3 / (zprm * zprc);
    let u_star = cd.sqrt() * zuabs;

    MoninObukhovProfileResult {
        u_star,
        w_star,
        obukhov_length,
        zeta: zeta_out,
        cd,
        ch,
        cq,
        cfm,
        cfh,
        cfq,
        kh,
        kc,
        psi_m: zprm1,
        psi_h: zprh1,
    }
}

/// Solve profile-based Monin-Obukhov stability and surface exchange coefficients following CY49R1
/// `VEXCS`, with optional [`SurfaceLayerConstants`] overrides.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn vexcs_point_with_surface_constants(
    u: f64,
    v: f64,
    t: f64,
    q: f64,
    ps: f64,
    geomlev: f64,
    cptgzlev: f64,
    cpts: f64,
    qsam: f64,
    z0m: f64,
    z0h: f64,
    z0q: f64,
    buom: f64,
    ucurr: f64,
    vcurr: f64,
    init_zdl: Option<f64>,
    cfg: &MoninObukhovProfileConfig,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> MoninObukhovProfileResult {
    dispatch_point_surface!(constants, surface_constants, |tc, sc| {
        vexcs_with_thermo(
            u, v, t, q, ps, geomlev, cptgzlev, cpts, qsam, z0m, z0h, z0q, buom, ucurr, vcurr,
            init_zdl, cfg, tc, sc,
        )
    })
}

/// Solve profile-based Monin-Obukhov stability and surface exchange coefficients following CY49R1
/// `VEXCS`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn vexcs_point(
    u: f64,
    v: f64,
    t: f64,
    q: f64,
    ps: f64,
    geomlev: f64,
    cptgzlev: f64,
    cpts: f64,
    qsam: f64,
    z0m: f64,
    z0h: f64,
    z0q: f64,
    buom: f64,
    ucurr: f64,
    vcurr: f64,
    init_zdl: Option<f64>,
    cfg: &MoninObukhovProfileConfig,
    constants: Option<&ThermodynamicConstants>,
) -> MoninObukhovProfileResult {
    vexcs_point_with_surface_constants(
        u, v, t, q, ps, geomlev, cptgzlev, cpts, qsam, z0m, z0h, z0q, buom, ucurr, vcurr, init_zdl,
        cfg, constants, None,
    )
}

/// Batch solver for profile-based Monin-Obukhov stability and surface exchange coefficients
/// (`VEXCS`), with optional [`SurfaceLayerConstants`] overrides.
#[allow(clippy::too_many_arguments)]
pub fn monin_obukhov_from_profile_batch_with_surface_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    ps: &[T],
    geomlev: &[T],
    cptgzlev: &[T],
    cpts: &[T],
    qsam: &[T],
    z0m: &[T],
    z0h: &[T],
    z0q: &[T],
    buom: &[T],
    ucurr: Option<&[T]>,
    vcurr: Option<&[T]>,
    init_zdl: Option<&[T]>,
    cfg: &MoninObukhovProfileConfig,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> Result<MoninObukhovProfileBatch<T>> {
    validate_opt_nonneg_scalar("pbl_height_m", cfg.pbl_height_m)?;
    let n = u.len();
    validate_slice_len("v", v, n)?;
    validate_slice_len("t", t, n)?;
    validate_slice_len("q", q, n)?;
    validate_slice_len("ps", ps, n)?;
    validate_slice_len("geomlev", geomlev, n)?;
    validate_slice_len("cptgzlev", cptgzlev, n)?;
    validate_slice_len("cpts", cpts, n)?;
    validate_slice_len("qsam", qsam, n)?;
    validate_slice_len("z0m", z0m, n)?;
    validate_slice_len("z0h", z0h, n)?;
    validate_slice_len("z0q", z0q, n)?;
    validate_slice_len("buom", buom, n)?;
    validate_opt_slice_len("ucurr", ucurr, n)?;
    validate_opt_slice_len("vcurr", vcurr, n)?;
    validate_opt_slice_len("init_zdl", init_zdl, n)?;

    let mut u_star = vec![T::ZERO; n];
    let mut w_star = vec![T::ZERO; n];
    let mut obukhov_length = vec![T::ZERO; n];
    let mut zeta = vec![T::ZERO; n];
    let mut cd = vec![T::ZERO; n];
    let mut ch = vec![T::ZERO; n];
    let mut cq = vec![T::ZERO; n];
    let mut cfm = vec![T::ZERO; n];
    let mut cfh = vec![T::ZERO; n];
    let mut cfq = vec![T::ZERO; n];
    let mut kh = vec![T::ZERO; n];
    let mut kc = vec![T::ZERO; n];
    let mut psi_m_out = vec![T::ZERO; n];
    let mut psi_h_out = vec![T::ZERO; n];

    struct ProfileTile<'a, T> {
        start: usize,
        u_star: &'a mut [T],
        w_star: &'a mut [T],
        obukhov_length: &'a mut [T],
        zeta: &'a mut [T],
        cd: &'a mut [T],
        ch: &'a mut [T],
        cq: &'a mut [T],
        cfm: &'a mut [T],
        cfh: &'a mut [T],
        cfq: &'a mut [T],
        kh: &'a mut [T],
        kc: &'a mut [T],
        psi_m: &'a mut [T],
        psi_h: &'a mut [T],
    }

    dispatch_surface!(constants, surface_constants, |thermo, sc| {
        if n == 0 {
            return Ok(MoninObukhovProfileBatch {
                u_star,
                w_star,
                obukhov_length,
                zeta,
                cd,
                ch,
                cq,
                cfm,
                cfh,
                cfq,
                kh,
                kc,
                psi_m: psi_m_out,
                psi_h: psi_h_out,
            });
        }
        let (par, tile_cols) = adaptive_tile_plan(n, n);
        let mut it_u_star = u_star.chunks_mut(tile_cols);
        let mut it_w_star = w_star.chunks_mut(tile_cols);
        let mut it_ob = obukhov_length.chunks_mut(tile_cols);
        let mut it_zeta = zeta.chunks_mut(tile_cols);
        let mut it_cd = cd.chunks_mut(tile_cols);
        let mut it_ch = ch.chunks_mut(tile_cols);
        let mut it_cq = cq.chunks_mut(tile_cols);
        let mut it_cfm = cfm.chunks_mut(tile_cols);
        let mut it_cfh = cfh.chunks_mut(tile_cols);
        let mut it_cfq = cfq.chunks_mut(tile_cols);
        let mut it_kh = kh.chunks_mut(tile_cols);
        let mut it_kc = kc.chunks_mut(tile_cols);
        let mut it_psi_m = psi_m_out.chunks_mut(tile_cols);
        let mut it_psi_h = psi_h_out.chunks_mut(tile_cols);

        let mut tiles = Vec::with_capacity(n.div_ceil(tile_cols));
        let mut start = 0usize;
        while let (
            Some(u_star),
            Some(w_star),
            Some(obukhov_length),
            Some(zeta),
            Some(cd),
            Some(ch),
            Some(cq),
            Some(cfm),
            Some(cfh),
            Some(cfq),
            Some(kh),
            Some(kc),
            Some(psi_m),
            Some(psi_h),
        ) = (
            it_u_star.next(),
            it_w_star.next(),
            it_ob.next(),
            it_zeta.next(),
            it_cd.next(),
            it_ch.next(),
            it_cq.next(),
            it_cfm.next(),
            it_cfh.next(),
            it_cfq.next(),
            it_kh.next(),
            it_kc.next(),
            it_psi_m.next(),
            it_psi_h.next(),
        ) {
            let w = u_star.len();
            tiles.push(ProfileTile {
                start,
                u_star,
                w_star,
                obukhov_length,
                zeta,
                cd,
                ch,
                cq,
                cfm,
                cfh,
                cfq,
                kh,
                kc,
                psi_m,
                psi_h,
            });
            start += w;
        }

        let cfg_val = *cfg;
        let run_tile = |tile: ProfileTile<'_, T>| {
            for lj in 0..tile.u_star.len() {
                let i = tile.start + lj;
                let uc = ucurr.map_or(0.0, |s| s[i].to_f64());
                let vc = vcurr.map_or(0.0, |s| s[i].to_f64());
                let zdl = init_zdl.map(|s| s[i].to_f64());
                let res = vexcs_with_thermo(
                    u[i].to_f64(),
                    v[i].to_f64(),
                    t[i].to_f64(),
                    q[i].to_f64(),
                    ps[i].to_f64(),
                    geomlev[i].to_f64(),
                    cptgzlev[i].to_f64(),
                    cpts[i].to_f64(),
                    qsam[i].to_f64(),
                    z0m[i].to_f64(),
                    z0h[i].to_f64(),
                    z0q[i].to_f64(),
                    buom[i].to_f64(),
                    uc,
                    vc,
                    zdl,
                    &cfg_val,
                    thermo,
                    sc,
                );
                tile.u_star[lj] = T::from_f64(res.u_star);
                tile.w_star[lj] = T::from_f64(res.w_star);
                tile.obukhov_length[lj] = T::from_f64(res.obukhov_length);
                tile.zeta[lj] = T::from_f64(res.zeta);
                tile.cd[lj] = T::from_f64(res.cd);
                tile.ch[lj] = T::from_f64(res.ch);
                tile.cq[lj] = T::from_f64(res.cq);
                tile.cfm[lj] = T::from_f64(res.cfm);
                tile.cfh[lj] = T::from_f64(res.cfh);
                tile.cfq[lj] = T::from_f64(res.cfq);
                tile.kh[lj] = T::from_f64(res.kh);
                tile.kc[lj] = T::from_f64(res.kc);
                tile.psi_m[lj] = T::from_f64(res.psi_m);
                tile.psi_h[lj] = T::from_f64(res.psi_h);
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }

        Ok(MoninObukhovProfileBatch {
            u_star,
            w_star,
            obukhov_length,
            zeta,
            cd,
            ch,
            cq,
            cfm,
            cfh,
            cfq,
            kh,
            kc,
            psi_m: psi_m_out,
            psi_h: psi_h_out,
        })
    })
}

/// Batch solver for profile-based Monin-Obukhov stability and surface exchange coefficients
/// (`VEXCS`).
#[allow(clippy::too_many_arguments)]
pub fn monin_obukhov_from_profile_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    ps: &[T],
    geomlev: &[T],
    cptgzlev: &[T],
    cpts: &[T],
    qsam: &[T],
    z0m: &[T],
    z0h: &[T],
    z0q: &[T],
    buom: &[T],
    ucurr: Option<&[T]>,
    vcurr: Option<&[T]>,
    init_zdl: Option<&[T]>,
    cfg: &MoninObukhovProfileConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<MoninObukhovProfileBatch<T>> {
    monin_obukhov_from_profile_batch_with_surface_constants(
        u, v, t, q, ps, geomlev, cptgzlev, cpts, qsam, z0m, z0h, z0q, buom, ucurr, vcurr, init_zdl,
        cfg, constants, None,
    )
}

// ---------------------------------------------------------------------------
// Screen-level 2m/10m diagnostics (`sppcfl_mod.F90` exact CY49R1)
// ---------------------------------------------------------------------------

/// Pointwise screen-level (2 m and 10 m) meteorological diagnostics (`SPPCFL`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScreenLevelState {
    /// 10 m zonal wind `u_{10}` [m s-1].
    pub u10: f64,
    /// 10 m meridional wind `v_{10}` [m s-1].
    pub v10: f64,
    /// 10 m neutral zonal wind `u_{10n}` [m s-1].
    pub u10n: f64,
    /// 10 m neutral meridional wind `v_{10n}` [m s-1].
    pub v10n: f64,
    /// Friction velocity `u_*` [m s-1].
    pub u_star: f64,
    /// 2 m air temperature `T_{2m}` \[K\].
    pub t2m: f64,
    /// 2 m dew-point temperature `T_{d2m}` \[K\].
    pub d2m: f64,
    /// 2 m specific humidity `q_{2m}` [kg kg-1].
    pub q2m: f64,
}

/// Batch screen-level (2 m and 10 m) meteorological diagnostics (`SPPCFL`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScreenLevelBatch<T> {
    /// 10 m zonal wind `u_{10}` [m s-1].
    pub u10: Vec<T>,
    /// 10 m meridional wind `v_{10}` [m s-1].
    pub v10: Vec<T>,
    /// 10 m neutral zonal wind `u_{10n}` [m s-1].
    pub u10n: Vec<T>,
    /// 10 m neutral meridional wind `v_{10n}` [m s-1].
    pub v10n: Vec<T>,
    /// Friction velocity `u_*` [m s-1].
    pub u_star: Vec<T>,
    /// 2 m air temperature `T_{2m}` \[K\].
    pub t2m: Vec<T>,
    /// 2 m dew-point temperature `T_{d2m}` \[K\].
    pub d2m: Vec<T>,
    /// 2 m specific humidity `q_{2m}` [kg kg-1].
    pub q2m: Vec<T>,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sppcfl_with_thermo<C: ThermoConstSource, S: SurfaceConstSource>(
    u: f64,
    v: f64,
    q: f64,
    geomlev: f64,
    cpts: f64,
    cptgzlev: f64,
    ps: f64,
    z0m: f64,
    zdl_wind: f64,
    z0ms: f64,
    z0h: f64,
    z0q: f64,
    zdl: f64,
    qsa: f64,
    pblend: f64,
    fblend: f64,
    ucurr: f64,
    vcurr: f64,
    lwind: bool,
    r2es: f64,
    r3les: f64,
    r4les: f64,
    thermo: C,
    sc: S,
) -> ScreenLevelState {
    const Z10M: f64 = 10.0;
    const Z2M: f64 = 2.0;

    let zepsilon = 100.0 * f64::EPSILON;
    let g = thermo.g();
    let rd = thermo.rd();
    let cp_dry = thermo.cp_dry();
    let retv = thermo.ctv_retv_exact();
    let rvtmp2 = thermo.cp_vapor() / cp_dry - 1.0;
    let zhtq = Z2M * g;

    let z_geom = geomlev / g;
    let mut znlev = z_geom + z0m;
    let mut zdl_w = clamp_min_nan(zdl_wind.abs(), zepsilon).copysign(zdl_wind);
    let zl = znlev / zdl_w;
    let rchbhdl = sc.rchbhdl();
    if zdl_w > rchbhdl {
        znlev = rchbhdl * zl + z0m;
        zdl_w = znlev * zdl_w / (z_geom + z0m);
    }

    let znlev_s = z_geom + z0ms;
    let zdl_s = clamp_min_nan(zdl.abs(), zepsilon).copysign(zdl);
    let z2mp = Z2M + z0ms;
    let z10mp = Z10M + z0m;
    let zwind = pblend + z0m;

    let eval_psi_h = |arg: f64| {
        if zdl > 0.0 {
            psi_h_with_sc(arg, sc)
        } else {
            psi_h_with_sc(clamp_max_nan(arg, 0.0), sc)
        }
    };
    let zprh2 = eval_psi_h(zdl_s * z2mp / znlev_s);
    let zprh1 = eval_psi_h(zdl_s);
    let zprh0 = eval_psi_h(zdl_s * z0h / znlev_s);
    let zprq0 = eval_psi_h(zdl_s * z0q / znlev_s);

    let (u10, v10, u10n, v10n, u_star) = if lwind {
        let eval_psi_m = |arg: f64| {
            if zdl_wind > 0.0 {
                psi_m_with_sc(arg, sc)
            } else {
                psi_m_with_sc(clamp_max_nan(arg, 0.0), sc)
            }
        };
        let zprm2 = eval_psi_m(zdl_w * zwind / znlev);
        let zprm10 = eval_psi_m(zdl_w * z10mp / znlev);
        let zprm0 = eval_psi_m(zdl_w * z0m / znlev);

        let denom = fast_ln_f64(zwind / z0m) - zprm2 + zprm0;
        let ln_z10mp_z0m = fast_ln_f64(z10mp / z0m);
        let z10dnl = (ln_z10mp_z0m - zprm10 + zprm0) / denom;
        let du = u - ucurr;
        let dv = v - vcurr;
        let zf1 = clamp_min_nan((du * du + dv * dv).sqrt(), 0.1);
        let u10 = du * z10dnl * fblend / zf1 + ucurr;
        let v10 = dv * z10dnl * fblend / zf1 + vcurr;

        let z10dnn = ln_z10mp_z0m / denom;
        let u10n = du * z10dnn * fblend / zf1;
        let v10n = dv * z10dnn * fblend / zf1;

        let u_star = fblend * sc.kappa() / denom;
        (u10, v10, u10n, v10n, u_star)
    } else {
        (0.001, 0.001, 0.001, 0.001, 0.001)
    };

    let zzqm1 = clamp_min_nan(q, zepsilon);
    let zlimfunc = 2.0 * (sc.knmi_zscale() * clamp_min_nan(zdl, 0.0)).atan() / PI;
    let knmi_zlimval = sc.knmi_zlimval();

    let zfrac_tempgrad_raw =
        (fast_ln_f64(z2mp / z0h) - zprh2 + zprh0) / (fast_ln_f64(znlev_s / z0h) - zprh1 + zprh0);
    let zfrac_tempgrad = clamp_max_nan(
        zfrac_tempgrad_raw * (1.0 - zlimfunc) + knmi_zlimval * zlimfunc,
        1.0,
    );
    let zcpt2m = cpts + (cptgzlev - cpts) * zfrac_tempgrad;

    let zfrac_moistgrad_raw =
        (fast_ln_f64(z2mp / z0q) - zprh2 + zprq0) / (fast_ln_f64(znlev_s / z0q) - zprh1 + zprq0);
    let zfrac_moistgrad = clamp_max_nan(
        zfrac_moistgrad_raw * (1.0 - zlimfunc) + knmi_zlimval * zlimfunc,
        1.0,
    );
    let q2m = qsa + (zzqm1 - qsa) * zfrac_moistgrad;

    let t2m = (zcpt2m - g * Z2M) / (cp_dry * (1.0 + rvtmp2 * zzqm1));

    let zaph2m = ps * (1.0 - zhtq / (rd * t2m * (1.0 + retv * zzqm1)));
    let q2m_eff = clamp_min_nan(q2m, zepsilon);
    let zfrac = fast_ln_f64(zaph2m * q2m_eff / (r2es * (1.0 + retv * q2m_eff))) / r3les;
    let d2m = min_nan((thermo.t_ref() - zfrac * r4les) / (1.0 - zfrac), t2m);

    ScreenLevelState {
        u10,
        v10,
        u10n,
        v10n,
        u_star,
        t2m,
        d2m,
        q2m,
    }
}

/// Diagnose screen-level 10 m winds and 2 m temperature, humidity, and dew-point temperature
/// following CY49R1 `SPPCFL` (including KNMI stable temperature/moisture limiting), with
/// optional [`SurfaceLayerConstants`] and [`MoistThermoConstants`] overrides.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sppcfl_point_with_surface_constants(
    u: f64,
    v: f64,
    q: f64,
    geomlev: f64,
    cpts: f64,
    cptgzlev: f64,
    ps: f64,
    z0m: f64,
    zdl_wind: f64,
    z0ms: f64,
    z0h: f64,
    z0q: f64,
    zdl: f64,
    qsa: f64,
    pblend: f64,
    fblend: f64,
    ucurr: f64,
    vcurr: f64,
    lwind: bool,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> ScreenLevelState {
    #[expect(
        clippy::expect_used,
        reason = "infallible point API contract matches constants/surface_constants validation in dispatch_point_surface!"
    )]
    if let Some(m) = moist_constants {
        m.validate()
            .expect("MoistThermoConstants must be finite and valid");
    }
    dispatch_point_surface!(constants, surface_constants, |tc, sc| {
        let (r3les, r4les) = resolve_liquid_tetens(tc, moist_constants);
        let r2es = resolve_liquid_r2es(tc, moist_constants);
        sppcfl_with_thermo(
            u, v, q, geomlev, cpts, cptgzlev, ps, z0m, zdl_wind, z0ms, z0h, z0q, zdl, qsa, pblend,
            fblend, ucurr, vcurr, lwind, r2es, r3les, r4les, tc, sc,
        )
    })
}

/// Diagnose screen-level 10 m winds and 2 m temperature, humidity, and dew-point temperature
/// following CY49R1 `SPPCFL` (including KNMI stable temperature/moisture limiting).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sppcfl_point(
    u: f64,
    v: f64,
    q: f64,
    geomlev: f64,
    cpts: f64,
    cptgzlev: f64,
    ps: f64,
    z0m: f64,
    zdl_wind: f64,
    z0ms: f64,
    z0h: f64,
    z0q: f64,
    zdl: f64,
    qsa: f64,
    pblend: f64,
    fblend: f64,
    ucurr: f64,
    vcurr: f64,
    lwind: bool,
    constants: Option<&ThermodynamicConstants>,
) -> ScreenLevelState {
    sppcfl_point_with_surface_constants(
        u, v, q, geomlev, cpts, cptgzlev, ps, z0m, zdl_wind, z0ms, z0h, z0q, zdl, qsa, pblend,
        fblend, ucurr, vcurr, lwind, constants, None, None,
    )
}

/// Batch diagnosis of 10 m winds and 2 m temperature, humidity, and dew-point temperature
/// (`SPPCFL`), with optional `pblend`/`fblend` defaults and optional [`SurfaceLayerConstants`] /
/// [`MoistThermoConstants`] overrides.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_screen_level_batch_with_surface_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    q: &[T],
    geomlev: &[T],
    cpts: &[T],
    cptgzlev: &[T],
    ps: &[T],
    z0m: &[T],
    zdl_wind: &[T],
    z0ms: &[T],
    z0h: &[T],
    z0q: &[T],
    zdl: &[T],
    qsa: &[T],
    pblend: Option<&[T]>,
    fblend: Option<&[T]>,
    ucurr: Option<&[T]>,
    vcurr: Option<&[T]>,
    lwind: bool,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<ScreenLevelBatch<T>> {
    if let Some(m) = moist_constants {
        m.validate()?;
    }
    let n = u.len();
    validate_slice_len("v", v, n)?;
    validate_slice_len("q", q, n)?;
    validate_slice_len("geomlev", geomlev, n)?;
    validate_slice_len("cpts", cpts, n)?;
    validate_slice_len("cptgzlev", cptgzlev, n)?;
    validate_slice_len("ps", ps, n)?;
    validate_slice_len("z0m", z0m, n)?;
    validate_slice_len("zdl_wind", zdl_wind, n)?;
    validate_slice_len("z0ms", z0ms, n)?;
    validate_slice_len("z0h", z0h, n)?;
    validate_slice_len("z0q", z0q, n)?;
    validate_slice_len("zdl", zdl, n)?;
    validate_slice_len("qsa", qsa, n)?;
    validate_opt_slice_len("pblend", pblend, n)?;
    validate_opt_slice_len("fblend", fblend, n)?;
    validate_opt_slice_len("ucurr", ucurr, n)?;
    validate_opt_slice_len("vcurr", vcurr, n)?;

    let mut u10 = vec![T::ZERO; n];
    let mut v10 = vec![T::ZERO; n];
    let mut u10n = vec![T::ZERO; n];
    let mut v10n = vec![T::ZERO; n];
    let mut u_star = vec![T::ZERO; n];
    let mut t2m = vec![T::ZERO; n];
    let mut d2m = vec![T::ZERO; n];
    let mut q2m = vec![T::ZERO; n];

    struct ScreenTile<'a, T> {
        start: usize,
        u10: &'a mut [T],
        v10: &'a mut [T],
        u10n: &'a mut [T],
        v10n: &'a mut [T],
        u_star: &'a mut [T],
        t2m: &'a mut [T],
        d2m: &'a mut [T],
        q2m: &'a mut [T],
    }

    let moist_opt = moist_constants.copied();
    dispatch_surface!(constants, surface_constants, |thermo, sc| {
        if n == 0 {
            return Ok(ScreenLevelBatch {
                u10,
                v10,
                u10n,
                v10n,
                u_star,
                t2m,
                d2m,
                q2m,
            });
        }
        let g = thermo.g();
        let (r3les, r4les) = resolve_liquid_tetens(thermo, moist_opt.as_ref());
        let r2es = resolve_liquid_r2es(thermo, moist_opt.as_ref());
        let (par, tile_cols) = adaptive_tile_plan(n, n);

        let mut it_u10 = u10.chunks_mut(tile_cols);
        let mut it_v10 = v10.chunks_mut(tile_cols);
        let mut it_u10n = u10n.chunks_mut(tile_cols);
        let mut it_v10n = v10n.chunks_mut(tile_cols);
        let mut it_u_star = u_star.chunks_mut(tile_cols);
        let mut it_t2m = t2m.chunks_mut(tile_cols);
        let mut it_d2m = d2m.chunks_mut(tile_cols);
        let mut it_q2m = q2m.chunks_mut(tile_cols);

        let mut tiles = Vec::with_capacity(n.div_ceil(tile_cols));
        let mut start = 0usize;
        while let (
            Some(u10),
            Some(v10),
            Some(u10n),
            Some(v10n),
            Some(u_star),
            Some(t2m),
            Some(d2m),
            Some(q2m),
        ) = (
            it_u10.next(),
            it_v10.next(),
            it_u10n.next(),
            it_v10n.next(),
            it_u_star.next(),
            it_t2m.next(),
            it_d2m.next(),
            it_q2m.next(),
        ) {
            let w = u10.len();
            tiles.push(ScreenTile {
                start,
                u10,
                v10,
                u10n,
                v10n,
                u_star,
                t2m,
                d2m,
                q2m,
            });
            start += w;
        }

        let run_tile = |tile: ScreenTile<'_, T>| {
            for lj in 0..tile.u10.len() {
                let i = tile.start + lj;
                let u_i = u[i].to_f64();
                let v_i = v[i].to_f64();
                let geom_i = geomlev[i].to_f64();
                let uc = ucurr.map_or(0.0, |s| s[i].to_f64());
                let vc = vcurr.map_or(0.0, |s| s[i].to_f64());
                let pb = pblend.map_or_else(|| geom_i / g, |s| s[i].to_f64());
                let fb = fblend.map_or_else(
                    || clamp_min_nan((u_i - uc).hypot(v_i - vc), 0.1),
                    |s| s[i].to_f64(),
                );
                let res = sppcfl_with_thermo(
                    u_i,
                    v_i,
                    q[i].to_f64(),
                    geom_i,
                    cpts[i].to_f64(),
                    cptgzlev[i].to_f64(),
                    ps[i].to_f64(),
                    z0m[i].to_f64(),
                    zdl_wind[i].to_f64(),
                    z0ms[i].to_f64(),
                    z0h[i].to_f64(),
                    z0q[i].to_f64(),
                    zdl[i].to_f64(),
                    qsa[i].to_f64(),
                    pb,
                    fb,
                    uc,
                    vc,
                    lwind,
                    r2es,
                    r3les,
                    r4les,
                    thermo,
                    sc,
                );
                tile.u10[lj] = T::from_f64(res.u10);
                tile.v10[lj] = T::from_f64(res.v10);
                tile.u10n[lj] = T::from_f64(res.u10n);
                tile.v10n[lj] = T::from_f64(res.v10n);
                tile.u_star[lj] = T::from_f64(res.u_star);
                tile.t2m[lj] = T::from_f64(res.t2m);
                tile.d2m[lj] = T::from_f64(res.d2m);
                tile.q2m[lj] = T::from_f64(res.q2m);
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }

        Ok(ScreenLevelBatch {
            u10,
            v10,
            u10n,
            v10n,
            u_star,
            t2m,
            d2m,
            q2m,
        })
    })
}

/// Batch diagnosis of 10 m winds and 2 m temperature, humidity, and dew-point temperature
/// (`SPPCFL`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_screen_level_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    q: &[T],
    geomlev: &[T],
    cpts: &[T],
    cptgzlev: &[T],
    ps: &[T],
    z0m: &[T],
    zdl_wind: &[T],
    z0ms: &[T],
    z0h: &[T],
    z0q: &[T],
    zdl: &[T],
    qsa: &[T],
    pblend: &[T],
    fblend: &[T],
    ucurr: Option<&[T]>,
    vcurr: Option<&[T]>,
    lwind: bool,
    constants: Option<&ThermodynamicConstants>,
) -> Result<ScreenLevelBatch<T>> {
    diagnose_screen_level_batch_with_surface_constants(
        u,
        v,
        q,
        geomlev,
        cpts,
        cptgzlev,
        ps,
        z0m,
        zdl_wind,
        z0ms,
        z0h,
        z0q,
        zdl,
        qsa,
        Some(pblend),
        Some(fblend),
        ucurr,
        vcurr,
        lwind,
        constants,
        None,
        None,
    )
}

// ---------------------------------------------------------------------------
// Ocean cool-skin & warm-layer SST (`voskin_mod.F90` Formulation C exact)
// ---------------------------------------------------------------------------

/// Configuration for CY49R1 `VOSKIN` ocean cool-skin and warm-layer skin temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OceanSkinConfig {
    /// Physics timestep `PTMST` `[s]`.
    pub dt_seconds: f64,
    /// Enable Fairall et al. (1996) cool-skin parameterization (`LEOCCO`).
    pub cool_skin: bool,
    /// Enable Zeng/Takaya Formulation C warm-layer parameterization (`LEOCWA`).
    pub warm_layer: bool,
    /// Enable Grant & Belcher (2009) Langmuir circulation enhancement (`LEOCLA`).
    pub langmuir: bool,
}

impl Default for OceanSkinConfig {
    #[inline]
    fn default() -> Self {
        Self {
            dt_seconds: 900.0,
            cool_skin: true,
            warm_layer: true,
            langmuir: true,
        }
    }
}

/// Pointwise ocean skin temperature diagnostic state (`VOSKIN`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OceanSkinState {
    /// Updated sea-surface skin temperature `T_{skin}` \[K\].
    pub t_skin: f64,
    /// Cool-skin temperature offset `\Delta T_{cool}` \[K\].
    pub delta_cool: f64,
    /// Warm-layer temperature offset `\Delta T_{warm}` \[K\].
    pub delta_warm: f64,
    /// Air-side friction velocity `u_{*,air}` [m s-1].
    pub u_star_air: f64,
}

/// Batch ocean skin temperature diagnostic outputs (`VOSKIN`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OceanSkinBatch<T> {
    /// Updated sea-surface skin temperature `T_{skin}` \[K\].
    pub t_skin: Vec<T>,
    /// Cool-skin temperature offset `\Delta T_{cool}` \[K\].
    pub delta_cool: Vec<T>,
    /// Warm-layer temperature offset `\Delta T_{warm}` \[K\].
    pub delta_warm: Vec<T>,
    /// Air-side friction velocity `u_{*,air}` [m s-1].
    pub u_star_air: Vec<T>,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn voskin_with_thermo<C: ThermoConstSource, S: SurfaceConstSource>(
    ssr: f64,
    slr: f64,
    sshf: f64,
    slhf: f64,
    ewss: f64,
    nsss: f64,
    u: f64,
    v: f64,
    t_skin_prev: f64,
    sst: f64,
    u_stokes: f64,
    v_stokes: f64,
    cfg: &OceanSkinConfig,
    thermo: C,
    sc: S,
) -> OceanSkinState {
    let zroa = sc.ocean_rho_a();
    let zkw = sc.ocean_kw();
    let zroadrw = sc.zroadrw();
    let zcsa = sc.ocean_csa();
    let zroc = sc.zroc();
    let zdzc = sc.ocean_dzc();
    let zan = sc.ocean_nu_profile();
    let zt0 = sc.ocean_t0_k();

    let zg = thermo.g();

    let zrowq = slhf / thermo.lv();
    let zrowt = sshf / thermo.cp_dry();
    let zbuo = zg * (-thermo.ctv_retv_exact() * zrowq - zrowt / t_skin_prev) / zroa;
    let pbl_h = sc.pbl_height_m();
    let zwst2 = if zbuo < 0.0 || pbl_h <= 0.0 {
        0.0
    } else {
        let c = (zbuo * pbl_h).cbrt();
        c * c
    };
    let zdu2 = clamp_min_nan(u * u + v * v, sc.repdu2());
    let zust2 = (ewss.hypot(nsss) / zroa) * ((zdu2 + zwst2) / zdu2);
    let u_star_air = clamp_min_nan(zust2.sqrt(), sc.repust());

    if !cfg.cool_skin && !cfg.warm_layer {
        return OceanSkinState {
            t_skin: sst,
            delta_cool: 0.0,
            delta_warm: 0.0,
            u_star_air,
        };
    }

    let alpha_min = sc.ocean_alpha_min();
    let zalpha_base = clamp_min_nan(sst - zt0 + sc.ocean_alpha_offset_k(), 0.0);
    let zalpha = if zalpha_base > 0.0 {
        max_nan(
            alpha_min,
            sc.ocean_alpha_coeff() * fast_exp_f64(sc.ocean_alpha_exp() * fast_ln_f64(zalpha_base)),
        )
    } else if zalpha_base.is_nan() {
        f64::NAN
    } else {
        alpha_min
    };

    let delta_cool = if cfg.cool_skin {
        let dt_sst = sst - zt0;
        let znuw =
            sc.ocean_nuw_c0() - sc.ocean_nuw_c1() * dt_sst + sc.ocean_nuw_c2() * dt_sst * dt_sst;
        let zcon2 = sc.zcsah() * zg * zroc * (znuw * znuw * znuw) / (zkw * zkw);
        let zustw2 = zroadrw * u_star_air * u_star_air;
        let zq = clamp_min_nan(-slr - sshf - slhf, 1.0);
        let zratio = zq * zalpha * zcon2 / (zustw2 * zustw2);
        let zratio_sqrt = zratio.sqrt();
        let zlamb = zcsa / (1.0 + zratio_sqrt * zratio_sqrt.sqrt()).cbrt();
        let zdelta = zlamb * znuw / zustw2.sqrt();
        let zfc = clamp_min_nan(
            0.065 + 11.0 * zdelta - (6.6e-5 / zdelta) * (1.0 - fast_exp_f64(-zdelta / 8.0e-4)),
            0.01,
        );
        let zq2 = clamp_min_nan(-zfc * ssr + zq, 1.0);
        -zdelta * zq2 / zkw
    } else {
        0.0
    };

    let delta_warm = if cfg.warm_layer {
        let zfi = sc.zfi();
        let zcon3 = sc.zcon3_no_g() * zg;
        let zcon4 = sc.zcon4();
        let zcon5 = sc.zcon5();

        let zdsst = t_skin_prev - sst - delta_cool;
        let zsrd = (ssr * zfi + slr + sshf + slhf) / zroc;
        let zdl_raw = if zdsst > 0.0 && zsrd < 0.0 {
            u_star_air * u_star_air * zroadrw * (zdsst / (5.0 * zdzc * zg * zalpha / zan)).sqrt()
        } else {
            zsrd
        };
        let zdl = zcon3 * zalpha * zdl_raw / (u_star_air * u_star_air * u_star_air);

        let (zphi, zscale) = if zdl > 0.0 {
            let zdl2 = zdl * zdl;
            let zphi = 1.0 + (5.0 * zdl + 4.0 * zdl2) / (1.0 + 3.0 * zdl + 0.25 * zdl2);
            let zscale = if cfg.langmuir {
                let stokes2 =
                    clamp_min_nan(u_stokes * u_stokes + v_stokes * v_stokes, sc.ocean_zeps());
                let ratio = zroadrw * u_star_air * u_star_air / stokes2;
                if ratio.is_nan() {
                    f64::NAN
                } else if ratio >= 1.0 {
                    1.0
                } else if (0.0..=1.0e-6).contains(&ratio) {
                    10.0
                } else {
                    clamp_nan(1.0 / ratio.sqrt().cbrt(), 1.0, 10.0)
                }
            } else {
                1.0
            };
            (zphi, zscale)
        } else {
            (phi_h_with_rcdhalf(zdl, sc.rcdhalf(), sc.rchetb()), 1.0)
        };

        let zz = 1.0 + zcon4 * cfg.dt_seconds * u_star_air * zscale / zphi;
        clamp_min_nan((zdsst + zcon5 * zsrd * cfg.dt_seconds) / zz, 0.0)
    } else {
        0.0
    };

    OceanSkinState {
        t_skin: sst + delta_warm + delta_cool,
        delta_cool,
        delta_warm,
        u_star_air,
    }
}

/// Diagnose ocean cool-skin and warm-layer skin temperature following CY49R1 `VOSKIN`
/// (Formulation C), with optional [`SurfaceLayerConstants`] overrides.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn voskin_point_with_surface_constants(
    ssr: f64,
    slr: f64,
    sshf: f64,
    slhf: f64,
    ewss: f64,
    nsss: f64,
    u: f64,
    v: f64,
    t_skin_prev: f64,
    sst: f64,
    u_stokes: f64,
    v_stokes: f64,
    cfg: &OceanSkinConfig,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> OceanSkinState {
    dispatch_point_surface!(constants, surface_constants, |tc, sc| {
        voskin_with_thermo(
            ssr,
            slr,
            sshf,
            slhf,
            ewss,
            nsss,
            u,
            v,
            t_skin_prev,
            sst,
            u_stokes,
            v_stokes,
            cfg,
            tc,
            sc,
        )
    })
}

/// Diagnose ocean cool-skin and warm-layer skin temperature following CY49R1 `VOSKIN`
/// (Formulation C).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn voskin_point(
    ssr: f64,
    slr: f64,
    sshf: f64,
    slhf: f64,
    ewss: f64,
    nsss: f64,
    u: f64,
    v: f64,
    t_skin_prev: f64,
    sst: f64,
    u_stokes: f64,
    v_stokes: f64,
    cfg: &OceanSkinConfig,
    constants: Option<&ThermodynamicConstants>,
) -> OceanSkinState {
    voskin_point_with_surface_constants(
        ssr,
        slr,
        sshf,
        slhf,
        ewss,
        nsss,
        u,
        v,
        t_skin_prev,
        sst,
        u_stokes,
        v_stokes,
        cfg,
        constants,
        None,
    )
}

/// Batch ocean cool-skin and warm-layer skin temperature diagnosis (`VOSKIN` Formulation C),
/// with optional [`SurfaceLayerConstants`] overrides.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ocean_skin_batch_with_surface_constants<T: FullposFloat>(
    ssr: &[T],
    slr: &[T],
    sshf: &[T],
    slhf: &[T],
    ewss: &[T],
    nsss: &[T],
    u: &[T],
    v: &[T],
    t_skin_prev: &[T],
    sst: &[T],
    u_stokes: Option<&[T]>,
    v_stokes: Option<&[T]>,
    cfg: &OceanSkinConfig,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> Result<OceanSkinBatch<T>> {
    if !cfg.dt_seconds.is_finite() || cfg.dt_seconds < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "dt_seconds must be finite and non-negative, got {}",
            cfg.dt_seconds
        )));
    }
    let n = ssr.len();
    validate_slice_len("slr", slr, n)?;
    validate_slice_len("sshf", sshf, n)?;
    validate_slice_len("slhf", slhf, n)?;
    validate_slice_len("ewss", ewss, n)?;
    validate_slice_len("nsss", nsss, n)?;
    validate_slice_len("u", u, n)?;
    validate_slice_len("v", v, n)?;
    validate_slice_len("t_skin_prev", t_skin_prev, n)?;
    validate_slice_len("sst", sst, n)?;
    validate_opt_slice_len("u_stokes", u_stokes, n)?;
    validate_opt_slice_len("v_stokes", v_stokes, n)?;

    let mut t_skin = vec![T::ZERO; n];
    let mut delta_cool = vec![T::ZERO; n];
    let mut delta_warm = vec![T::ZERO; n];
    let mut u_star_air = vec![T::ZERO; n];

    struct OceanSkinTile<'a, T> {
        start: usize,
        t_skin: &'a mut [T],
        delta_cool: &'a mut [T],
        delta_warm: &'a mut [T],
        u_star_air: &'a mut [T],
    }

    dispatch_surface!(constants, surface_constants, |thermo, sc| {
        if n == 0 {
            return Ok(OceanSkinBatch {
                t_skin,
                delta_cool,
                delta_warm,
                u_star_air,
            });
        }
        let (par, tile_cols) = adaptive_tile_plan(n, n);
        let mut it_ts = t_skin.chunks_mut(tile_cols);
        let mut it_dc = delta_cool.chunks_mut(tile_cols);
        let mut it_dw = delta_warm.chunks_mut(tile_cols);
        let mut it_us = u_star_air.chunks_mut(tile_cols);

        let mut tiles = Vec::with_capacity(n.div_ceil(tile_cols));
        let mut start = 0usize;
        while let (Some(t_skin), Some(delta_cool), Some(delta_warm), Some(u_star_air)) =
            (it_ts.next(), it_dc.next(), it_dw.next(), it_us.next())
        {
            let w = t_skin.len();
            tiles.push(OceanSkinTile {
                start,
                t_skin,
                delta_cool,
                delta_warm,
                u_star_air,
            });
            start += w;
        }

        let cfg_val = *cfg;
        let run_tile = |tile: OceanSkinTile<'_, T>| {
            for lj in 0..tile.t_skin.len() {
                let i = tile.start + lj;
                let us = u_stokes.map_or(0.0, |s| s[i].to_f64());
                let vs = v_stokes.map_or(0.0, |s| s[i].to_f64());
                let res = voskin_with_thermo(
                    ssr[i].to_f64(),
                    slr[i].to_f64(),
                    sshf[i].to_f64(),
                    slhf[i].to_f64(),
                    ewss[i].to_f64(),
                    nsss[i].to_f64(),
                    u[i].to_f64(),
                    v[i].to_f64(),
                    t_skin_prev[i].to_f64(),
                    sst[i].to_f64(),
                    us,
                    vs,
                    &cfg_val,
                    thermo,
                    sc,
                );
                tile.t_skin[lj] = T::from_f64(res.t_skin);
                tile.delta_cool[lj] = T::from_f64(res.delta_cool);
                tile.delta_warm[lj] = T::from_f64(res.delta_warm);
                tile.u_star_air[lj] = T::from_f64(res.u_star_air);
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }

        Ok(OceanSkinBatch {
            t_skin,
            delta_cool,
            delta_warm,
            u_star_air,
        })
    })
}

/// Batch ocean cool-skin and warm-layer skin temperature diagnosis (`VOSKIN` Formulation C).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ocean_skin_batch<T: FullposFloat>(
    ssr: &[T],
    slr: &[T],
    sshf: &[T],
    slhf: &[T],
    ewss: &[T],
    nsss: &[T],
    u: &[T],
    v: &[T],
    t_skin_prev: &[T],
    sst: &[T],
    u_stokes: Option<&[T]>,
    v_stokes: Option<&[T]>,
    cfg: &OceanSkinConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<OceanSkinBatch<T>> {
    diagnose_ocean_skin_batch_with_surface_constants(
        ssr,
        slr,
        sshf,
        slhf,
        ewss,
        nsss,
        u,
        v,
        t_skin_prev,
        sst,
        u_stokes,
        v_stokes,
        cfg,
        constants,
        None,
    )
}

#[cfg(test)]
#[path = "surface_layer_tests.rs"]
mod tests;

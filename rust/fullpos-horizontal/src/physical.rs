//! OpenIFS CY49R1 physical orography-difference corrections, physical bounds clipping,
//! and standalone screen-level 2 m / 10 m Monin–Obukhov surface diagnostics.
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/fullpos/fpcorphy.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpcliphy.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpcordyn.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fphor12.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpps.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpsaturcap.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpachmt.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpmodprec.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/pppmer.F90`
//! - OpenIFS CY50R1 (`19586bc`) `pos.F90`, `fpcordyn.F90`, `fpcorphy.F90`, `gppsimrx.F90`, `gpprs0d.F90`

use fullpos_core::constants::{
    ES_TRIPLE_POINT, R3IES, R3LES, R4IES, R4LES, RD, RDTDZ1, RG, RTICE_OFFSET, RTSUR, RTT, RV,
};
use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::thermo::saturation_vapor_pressure_tetens;
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, DefaultThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::conservative_fct::{FloatSliceIn, OwnedFloatVec};
use crate::plan::should_parallelize;
use crate::suhow::{clamp_nan_preserving, SourceRowGrid};
use crate::vector::ZeroAllocFloat;

pub use fullpos_core::thermo::{foealfa, saturation_vapor_pressure};

/// Default ECMWF land-sea mask threshold (`YOMCLI::SMASK = 0.5`).
pub const DEFAULT_SMASK: f64 = 0.5;
/// Von Kármán constant used in ECMWF/Météo-France `ACHMT` surface-layer similarity.
const VKARMN: f64 = 0.4;
/// Louis (1979) / Geleyn (1988) `ACHMT` stability constants (`EDB`, `EDC`, `EDD`).
const LOUIS_B: f64 = 5.0;
const LOUIS_C: f64 = 5.0;
const LOUIS_D: f64 = 5.0;

/// Validated runtime surface-layer and Tetens saturation constants for horizontal
/// surface post-processing (`correct_surface_orography`, `diagnose_surface_achmt`).
///
/// Defaults match ECMWF OpenIFS CY49R1 `ACHMT` and `YOETHF` bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizontalSurfaceConstants {
    /// Von Kármán constant (`VKARMN`, default `0.4`).
    pub von_karman: f64,
    /// Louis (1979) / Geleyn (1988) `ACHMT` stability parameter `b` (`5.0`).
    pub louis_b: f64,
    /// Louis (1979) / Geleyn (1988) `ACHMT` stability parameter `c` (`5.0`).
    pub louis_c: f64,
    /// Louis (1979) / Geleyn (1988) `ACHMT` stability parameter `d` (`5.0`).
    pub louis_d: f64,
    /// Triple-point saturation vapor pressure \[Pa\] (`611.21`).
    pub es_triple_point: f64,
    /// Tetens numerator coefficient over liquid water (`17.502`).
    pub r3les: f64,
    /// Tetens temperature offset over liquid water \[K\] (`32.19`).
    pub r4les: f64,
    /// Tetens numerator coefficient over ice (`22.587`).
    pub r3ies: f64,
    /// Tetens temperature offset over ice \[K\] (`-0.7`).
    pub r4ies: f64,
    /// Cloud mixed-phase temperature span `RTWAT - RTICE` \[K\] (`23.0`).
    pub rtice_offset: f64,
}

const DEFAULT_HORIZONTAL_SURFACE_CONSTANTS: HorizontalSurfaceConstants =
    HorizontalSurfaceConstants {
        von_karman: VKARMN,
        louis_b: LOUIS_B,
        louis_c: LOUIS_C,
        louis_d: LOUIS_D,
        es_triple_point: ES_TRIPLE_POINT,
        r3les: R3LES,
        r4les: R4LES,
        r3ies: R3IES,
        r4ies: R4IES,
        rtice_offset: RTICE_OFFSET,
    };

impl Default for HorizontalSurfaceConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_HORIZONTAL_SURFACE_CONSTANTS
    }
}

impl HorizontalSurfaceConstants {
    /// Validate that all fields are finite and satisfy physical positivity/bound invariants.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("von_karman", self.von_karman),
            ("es_triple_point", self.es_triple_point),
            ("r3les", self.r3les),
            ("r3ies", self.r3ies),
            ("rtice_offset", self.rtice_offset),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "HorizontalSurfaceConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("louis_b", self.louis_b),
            ("louis_c", self.louis_c),
            ("louis_d", self.louis_d),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "HorizontalSurfaceConstants.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        for (name, val) in [("r4les", self.r4les), ("r4ies", self.r4ies)] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "HorizontalSurfaceConstants.{name} must be finite, got {val}"
                )));
            }
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY49R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_HORIZONTAL_SURFACE_CONSTANTS
    }
}

#[inline]
fn use_default_horizontal_surface(sc: Option<&HorizontalSurfaceConstants>) -> bool {
    match sc {
        Some(c) => c.is_default(),
        None => true,
    }
}

#[derive(Debug, Clone, Copy)]
struct ResolvedHorizontalEnv {
    g: f64,
    rd: f64,
    cp_dry: f64,
    retv: f64,
    t_ref: f64,
    von_karman: f64,
    louis_b: f64,
    louis_c: f64,
    louis_d: f64,
    es_triple_point: f64,
    r3les: f64,
    r4les: f64,
    r3ies: f64,
    r4ies: f64,
    rtice_offset: f64,
    inv_rtice_span: f64,
}

impl ResolvedHorizontalEnv {
    #[inline]
    fn default_env() -> Self {
        Self {
            g: DefaultThermo.g(),
            rd: DefaultThermo.rd(),
            cp_dry: DefaultThermo.cp_dry(),
            retv: DefaultThermo.retv(),
            t_ref: DefaultThermo.t_ref(),
            von_karman: VKARMN,
            louis_b: LOUIS_B,
            louis_c: LOUIS_C,
            louis_d: LOUIS_D,
            es_triple_point: ES_TRIPLE_POINT,
            r3les: R3LES,
            r4les: R4LES,
            r3ies: R3IES,
            r4ies: R4IES,
            rtice_offset: RTICE_OFFSET,
            inv_rtice_span: 1.0 / RTICE_OFFSET,
        }
    }

    fn resolve(
        constants: Option<&ThermodynamicConstants>,
        surface_constants: Option<&HorizontalSurfaceConstants>,
    ) -> Result<Self> {
        if use_default_thermo(constants) && use_default_horizontal_surface(surface_constants) {
            return Ok(Self::default_env());
        }
        let tc = resolve_custom_thermo(constants)?;
        let sc = surface_constants.copied().unwrap_or_default();
        sc.validate()?;
        let use_tc = surface_constants.is_none();
        let es_triple_point = if use_tc || sc.es_triple_point == ES_TRIPLE_POINT {
            tc.es_triple_point()
        } else {
            sc.es_triple_point
        };
        let r3les = if use_tc || sc.r3les == R3LES {
            tc.r3les()
        } else {
            sc.r3les
        };
        let r4les = if use_tc || sc.r4les == R4LES {
            tc.r4les()
        } else {
            sc.r4les
        };
        let r3ies = if use_tc || sc.r3ies == R3IES {
            tc.r3ies()
        } else {
            sc.r3ies
        };
        let r4ies = if use_tc || sc.r4ies == R4IES {
            tc.r4ies()
        } else {
            sc.r4ies
        };
        let rtice_offset = if use_tc || sc.rtice_offset == RTICE_OFFSET {
            tc.rtice_offset()
        } else {
            sc.rtice_offset
        };
        Ok(Self {
            g: tc.g(),
            rd: tc.rd(),
            cp_dry: tc.cp_dry(),
            retv: tc.retv(),
            t_ref: tc.t_ref(),
            von_karman: sc.von_karman,
            louis_b: sc.louis_b,
            louis_c: sc.louis_c,
            louis_d: sc.louis_d,
            es_triple_point,
            r3les,
            r4les,
            r3ies,
            r4ies,
            rtice_offset,
            inv_rtice_span: 1.0 / rtice_offset,
        })
    }
}

/// Clamp `x` from below at `lo` while strictly propagating non-finite values (`NaN`, `±inf`).
#[inline(always)]
fn max_nan(x: f64, lo: f64) -> f64 {
    if !x.is_finite() || !lo.is_finite() {
        f64::NAN
    } else if x < lo {
        lo
    } else {
        x
    }
}

/// Clamp `x` from above at `hi` while strictly propagating non-finite values (`NaN`, `±inf`).
#[inline(always)]
fn min_nan(x: f64, hi: f64) -> f64 {
    if !x.is_finite() || !hi.is_finite() {
        f64::NAN
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(always)]
fn eval_es(temperature: f64, water_only: bool, env: &ResolvedHorizontalEnv) -> f64 {
    saturation_vapor_pressure_tetens(
        temperature,
        env.t_ref,
        env.es_triple_point,
        water_only,
        env.r3les,
        env.r4les,
        env.r3ies,
        env.r4ies,
        env.rtice_offset,
        env.inv_rtice_span,
    )
}

#[inline(always)]
fn saturation_specific_humidity_impl(
    temperature: f64,
    pressure: f64,
    water_only: bool,
    env: &ResolvedHorizontalEnv,
) -> f64 {
    if !temperature.is_finite() || !pressure.is_finite() {
        return f64::NAN;
    }
    if pressure <= 0.0 {
        return 0.0;
    }
    let retv = env.retv;
    let es = eval_es(temperature, water_only, env);
    let zqs = min_nan(es / ((retv + 1.0) * pressure), 0.5);
    zqs / (1.0 - retv * zqs)
}

/// ECMWF `FPSATURCAP` saturation specific humidity `q_sat(T, P)` [kg kg-1] (`fpsaturcap.F90:95-97`).
#[inline]
pub fn saturation_specific_humidity(temperature: f64, pressure: f64, water_only: bool) -> f64 {
    saturation_specific_humidity_impl(
        temperature,
        pressure,
        water_only,
        &ResolvedHorizontalEnv::default_env(),
    )
}

/// ECMWF `FPSATURCAP` saturation specific humidity with optional thermodynamic and surface constants.
#[inline]
pub fn saturation_specific_humidity_with_constants(
    temperature: f64,
    pressure: f64,
    water_only: bool,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&HorizontalSurfaceConstants>,
) -> Result<f64> {
    let env = ResolvedHorizontalEnv::resolve(constants, surface_constants)?;
    Ok(saturation_specific_humidity_impl(
        temperature,
        pressure,
        water_only,
        &env,
    ))
}

#[inline(always)]
fn relative_humidity_from_q_impl(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    water_only: bool,
    env: &ResolvedHorizontalEnv,
) -> f64 {
    if !temperature.is_finite() || !specific_humidity.is_finite() || !pressure.is_finite() {
        return f64::NAN;
    }
    let es = eval_es(temperature, water_only, env);
    if !es.is_finite() {
        return f64::NAN;
    }
    if es <= 0.0 {
        return 0.0;
    }
    let retv = env.retv;
    (pressure * specific_humidity * (retv + 1.0)) / ((1.0 + retv * specific_humidity) * es)
}

/// Exact OpenIFS CY49R1 `GPRH` fractional relative humidity from `(T, q, P)`.
#[inline]
pub fn relative_humidity_from_q(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    water_only: bool,
) -> f64 {
    relative_humidity_from_q_impl(
        temperature,
        specific_humidity,
        pressure,
        water_only,
        &ResolvedHorizontalEnv::default_env(),
    )
}

/// Exact OpenIFS CY49R1 `GPRH` fractional relative humidity with optional constants.
#[inline]
pub fn relative_humidity_from_q_with_constants(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    water_only: bool,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&HorizontalSurfaceConstants>,
) -> Result<f64> {
    let env = ResolvedHorizontalEnv::resolve(constants, surface_constants)?;
    Ok(relative_humidity_from_q_impl(
        temperature,
        specific_humidity,
        pressure,
        water_only,
        &env,
    ))
}

#[inline(always)]
fn specific_humidity_from_rh_impl(
    temperature: f64,
    relative_humidity: f64,
    pressure: f64,
    water_only: bool,
    env: &ResolvedHorizontalEnv,
) -> f64 {
    if !temperature.is_finite() || !relative_humidity.is_finite() || !pressure.is_finite() {
        return f64::NAN;
    }
    if pressure <= 0.0 || relative_humidity <= 0.0 {
        return 0.0;
    }
    let retv = env.retv;
    let es = eval_es(temperature, water_only, env);
    let ratio = min_nan((relative_humidity * es) / ((retv + 1.0) * pressure), 0.5);
    max_nan(ratio / (1.0 - retv * ratio), 0.0)
}

/// Exact inverse of `GPRH`: specific humidity `q` [kg kg-1] from fractional `rh`, `(T, P)`.
#[inline]
pub fn specific_humidity_from_rh(
    temperature: f64,
    relative_humidity: f64,
    pressure: f64,
    water_only: bool,
) -> f64 {
    specific_humidity_from_rh_impl(
        temperature,
        relative_humidity,
        pressure,
        water_only,
        &ResolvedHorizontalEnv::default_env(),
    )
}

/// Exact inverse of `GPRH` with optional thermodynamic and surface constants.
#[inline]
pub fn specific_humidity_from_rh_with_constants(
    temperature: f64,
    relative_humidity: f64,
    pressure: f64,
    water_only: bool,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&HorizontalSurfaceConstants>,
) -> Result<f64> {
    let env = ResolvedHorizontalEnv::resolve(constants, surface_constants)?;
    Ok(specific_humidity_from_rh_impl(
        temperature,
        relative_humidity,
        pressure,
        water_only,
        &env,
    ))
}

// ---------------------------------------------------------------------------
// 1. Physical Orography-Difference Corrections (FPCORPHY / FPPS / FPSATURCAP)
// ---------------------------------------------------------------------------

/// Configuration for [`correct_surface_orography`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrographyCorrectionOptions {
    /// Tropospheric temperature lapse rate `dT/dz` [K m-1] (default: `YOMSTA::RDTDZ1 = -0.0065`).
    pub lapse_rate: f64,
    /// When `true` (default, matching OpenIFS `SFIS`/`GFIS`), `source_orography` and
    /// `target_orography` are surface geopotentials [m2 s-2] (`delta_z = delta_phi / RG`).
    /// When `false`, they are geometric elevations \[m\].
    pub orography_is_geopotential: bool,
    /// Use WMO liquid-water-only saturation curve (`FOEEWMO`) instead of mixed water/ice (`FOEEWM`).
    pub water_only: bool,
    /// Clamp adjusted `rh2m` to `[0, 1]` (or `[0, 100]` if `rh_percent`) and cap `q2m` at `q_sat`.
    pub clip_humidity: bool,
    /// When `true`, `rh2m` is expressed in percent `[0, 100]` rather than fraction `[0, 1]`.
    pub rh_percent: bool,
}

impl Default for OrographyCorrectionOptions {
    fn default() -> Self {
        Self {
            lapse_rate: RDTDZ1,
            orography_is_geopotential: true,
            water_only: false,
            clip_humidity: true,
            rh_percent: false,
        }
    }
}

/// Output buffers produced by [`correct_surface_orography`].
#[derive(Debug, Clone)]
pub struct OrographyCorrectionOutput<T: FullposFloat> {
    /// Hydrostatically adjusted surface pressure \[Pa\], present if `sp` was supplied.
    pub sp: Option<Vec<T>>,
    /// Lapse-rate adjusted 2 m temperature \[K\], present if `t2m` was supplied.
    pub t2m: Option<Vec<T>>,
    /// Lapse-rate adjusted skin/surface temperature \[K\], present if `ts` was supplied.
    pub ts: Option<Vec<T>>,
    /// RH-preserving, saturation-capped 2 m specific humidity [kg kg-1], present if `q2m` was supplied.
    pub q2m: Option<Vec<T>>,
    /// Preserved/clipped 2 m relative humidity, present if `rh2m` was supplied.
    pub rh2m: Option<Vec<T>>,
}

/// Compute single-point hydrostatic pressure adjustment from `z_src` to `z_tgt` (`delta_z = z_tgt - z_src`)
/// under constant tropospheric lapse rate `gamma = dT/dz` (`RDTDZ1 = -0.0065 K/m`).
///
/// Exact polytropic integral of `dp/p = -g / (Rd * (T_ref + gamma * zeta)) d(zeta)`:
/// - Returns exact `sp` bit-for-bit when `delta_z == 0.0`.
/// - Satisfies exact composition (`dz1 + dz2`) and exact invertibility (`+dz` then `-dz`).
/// - Matches OpenIFS `PPPMER`/`FPPS` Taylor series through `O((gamma * dz / T_ref)^3)`.
#[inline]
fn adjust_pressure_hydrostatic(
    sp: f64,
    t_ref: f64,
    delta_z: f64,
    lapse_rate: f64,
    g: f64,
    rd: f64,
) -> f64 {
    if !sp.is_finite() || !t_ref.is_finite() || !delta_z.is_finite() || !lapse_rate.is_finite() {
        return f64::NAN;
    }
    if delta_z == 0.0 || sp <= 0.0 {
        return sp;
    }
    let t0 = max_nan(t_ref, 100.0);
    let t_new = max_nan(t0 + lapse_rate * delta_z, 1.0);
    if lapse_rate.abs() > 1.0e-12 {
        let ratio_m1 = (t_new - t0) / t0;
        let exponent = -g / (rd * lapse_rate);
        sp * (exponent * ratio_m1.ln_1p()).exp()
    } else {
        sp * (-g * delta_z / (rd * t0)).exp()
    }
}

/// Apply OpenIFS CY49R1 surface/screen-level orography-difference corrections (`fpcorphy` +
/// `fpps`/`pppmer` + `fpsaturcap`) to any combination of `(sp, t2m, ts, q2m, rh2m)`
/// with optional thermodynamic and surface constants.
#[allow(clippy::too_many_arguments)]
pub fn correct_surface_orography_with_constants<T: FullposFloat>(
    source_orography: &[T],
    target_orography: &[T],
    sp: Option<&[T]>,
    t2m: Option<&[T]>,
    ts: Option<&[T]>,
    q2m: Option<&[T]>,
    rh2m: Option<&[T]>,
    options: OrographyCorrectionOptions,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&HorizontalSurfaceConstants>,
) -> Result<OrographyCorrectionOutput<T>> {
    let env = ResolvedHorizontalEnv::resolve(constants, surface_constants)?;
    correct_surface_orography_impl(
        source_orography,
        target_orography,
        sp,
        t2m,
        ts,
        q2m,
        rh2m,
        options,
        &env,
    )
}

/// Apply OpenIFS CY49R1 surface/screen-level orography-difference corrections (`fpcorphy` +
/// `fpps`/`pppmer` + `fpsaturcap`) to any combination of `(sp, t2m, ts, q2m, rh2m)`.
///
/// Guarantees:
/// - Exact bit-for-bit identity at every point where `target_orography == source_orography`.
/// - Exact `t2m_adj = t2m + lapse_rate * delta_z` and `ts_adj = ts + lapse_rate * delta_z`
///   (`fpcorphy.F90:764-880, 1069`), clamped `>= 0 K`.
/// - Exact hydrostatic `sp` adjustment under constant lapse rate `lapse_rate`.
/// - `q2m` adjustment preserving relative humidity at `(t2m_adj, sp_adj)` under `FOEEWM`
///   saturation cap (`fpsaturcap.F90:95-99`).
#[allow(clippy::too_many_arguments)]
pub fn correct_surface_orography<T: FullposFloat>(
    source_orography: &[T],
    target_orography: &[T],
    sp: Option<&[T]>,
    t2m: Option<&[T]>,
    ts: Option<&[T]>,
    q2m: Option<&[T]>,
    rh2m: Option<&[T]>,
    options: OrographyCorrectionOptions,
) -> Result<OrographyCorrectionOutput<T>> {
    let env = ResolvedHorizontalEnv::default_env();
    correct_surface_orography_impl(
        source_orography,
        target_orography,
        sp,
        t2m,
        ts,
        q2m,
        rh2m,
        options,
        &env,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn eval_orography_point(
    o_src: f64,
    o_tgt: f64,
    sp_in: f64,
    has_sp: bool,
    t2m_in: f64,
    has_t2m: bool,
    ts_in: f64,
    has_ts: bool,
    q2m_in: f64,
    has_q2m: bool,
    rh2m_in: f64,
    has_rh2m: bool,
    options: OrographyCorrectionOptions,
    inv_scale: f64,
    rh_scale: f64,
    env: &ResolvedHorizontalEnv,
) -> (f64, f64, f64, f64, f64) {
    let g = env.g;
    let rd = env.rd;
    let gamma = options.lapse_rate;

    let rh2m_adj = if has_rh2m && rh2m_in.is_finite() {
        if options.clip_humidity {
            rh2m_in.clamp(0.0, rh_scale)
        } else {
            rh2m_in
        }
    } else {
        f64::NAN
    };

    if !o_src.is_finite() || !o_tgt.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, rh2m_adj);
    }

    let diff = o_tgt - o_src;
    // Exact identity when target and source orographies coincide (delta_z == 0).
    if diff == 0.0 {
        return (sp_in, t2m_in, ts_in, q2m_in, rh2m_in);
    }

    let dz = diff * inv_scale;
    let dt = gamma * dz;

    let t_ref = if has_t2m {
        t2m_in
    } else if has_ts {
        ts_in
    } else {
        RTSUR
    };

    let sp_adj = if has_sp {
        adjust_pressure_hydrostatic(sp_in, t_ref, dz, gamma, g, rd)
    } else {
        adjust_pressure_hydrostatic(101_325.0, t_ref, dz, gamma, g, rd)
    };
    let t2m_adj = if has_t2m {
        max_nan(t2m_in + dt, 0.0)
    } else {
        f64::NAN
    };
    let ts_adj = if has_ts {
        max_nan(ts_in + dt, 0.0)
    } else {
        f64::NAN
    };

    let q2m_adj = if has_q2m {
        if !q2m_in.is_finite() {
            f64::NAN
        } else {
            let t_old = t_ref;
            let t_new = if has_t2m {
                t2m_adj
            } else if has_ts {
                ts_adj
            } else {
                max_nan(t_old + dt, 1.0)
            };
            let rh_raw = if has_rh2m {
                rh2m_in / rh_scale
            } else {
                relative_humidity_from_q_impl(t_old, q2m_in, sp_in, options.water_only, env)
            };
            let rh_frac = if options.clip_humidity {
                clamp_nan_preserving(rh_raw, 0.0, 1.0)
            } else {
                max_nan(rh_raw, 0.0)
            };
            let q_new =
                specific_humidity_from_rh_impl(t_new, rh_frac, sp_adj, options.water_only, env);
            if options.clip_humidity {
                let q_sat =
                    saturation_specific_humidity_impl(t_new, sp_adj, options.water_only, env);
                clamp_nan_preserving(q_new, 0.0, q_sat)
            } else {
                max_nan(q_new, 0.0)
            }
        }
    } else {
        f64::NAN
    };

    (sp_adj, t2m_adj, ts_adj, q2m_adj, rh2m_adj)
}

#[allow(clippy::too_many_arguments)]
fn correct_surface_orography_impl<T: FullposFloat>(
    source_orography: &[T],
    target_orography: &[T],
    sp: Option<&[T]>,
    t2m: Option<&[T]>,
    ts: Option<&[T]>,
    q2m: Option<&[T]>,
    rh2m: Option<&[T]>,
    options: OrographyCorrectionOptions,
    env: &ResolvedHorizontalEnv,
) -> Result<OrographyCorrectionOutput<T>> {
    let n = source_orography.len();
    if target_orography.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("target_orography length {n}"),
            format!("{}", target_orography.len()),
        ));
    }
    for (name, slice) in [
        ("sp", sp),
        ("t2m", t2m),
        ("ts", ts),
        ("q2m", q2m),
        ("rh2m", rh2m),
    ] {
        if let Some(s) = slice {
            if s.len() != n {
                return Err(FullposError::dim_mismatch(
                    format!("{name} length {n}"),
                    format!("{}", s.len()),
                ));
            }
        }
    }
    if !options.lapse_rate.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "lapse_rate must be finite, got {}",
            options.lapse_rate
        )));
    }

    let inv_scale = if options.orography_is_geopotential {
        1.0 / env.g
    } else {
        1.0
    };
    let rh_scale = if options.rh_percent { 100.0 } else { 1.0 };

    let mut sp_out = sp.map(|_| vec![T::ZERO; n]);
    let mut t2m_out = t2m.map(|_| vec![T::ZERO; n]);
    let mut ts_out = ts.map(|_| vec![T::ZERO; n]);
    let mut q2m_out = q2m.map(|_| vec![T::ZERO; n]);
    let mut rh2m_out = rh2m.map(|_| vec![T::ZERO; n]);

    let compute_point = |i: usize| -> (f64, f64, f64, f64, f64) {
        eval_orography_point(
            source_orography[i].to_f64(),
            target_orography[i].to_f64(),
            sp.map_or(101_325.0, |s| s[i].to_f64()),
            sp.is_some(),
            t2m.map_or(f64::NAN, |s| s[i].to_f64()),
            t2m.is_some(),
            ts.map_or(f64::NAN, |s| s[i].to_f64()),
            ts.is_some(),
            q2m.map_or(f64::NAN, |s| s[i].to_f64()),
            q2m.is_some(),
            rh2m.map_or(f64::NAN, |s| s[i].to_f64()),
            rh2m.is_some(),
            options,
            inv_scale,
            rh_scale,
            env,
        )
    };

    const CHUNK: usize = 4_096;
    if should_parallelize(n) {
        // Compute in parallel chunks without intermediate Vec<(f64;5)> allocation.
        let sp_tiles = fullpos_core::split_opt_col_tiles(sp_out.as_deref_mut(), 1, n, CHUNK)?;
        let t2m_tiles = fullpos_core::split_opt_col_tiles(t2m_out.as_deref_mut(), 1, n, CHUNK)?;
        let ts_tiles = fullpos_core::split_opt_col_tiles(ts_out.as_deref_mut(), 1, n, CHUNK)?;
        let q2m_tiles = fullpos_core::split_opt_col_tiles(q2m_out.as_deref_mut(), 1, n, CHUNK)?;
        let rh2m_tiles = fullpos_core::split_opt_col_tiles(rh2m_out.as_deref_mut(), 1, n, CHUNK)?;

        sp_tiles
            .into_par_iter()
            .zip(t2m_tiles)
            .zip(ts_tiles)
            .zip(q2m_tiles)
            .zip(rh2m_tiles)
            .enumerate()
            .for_each(
                |(c, ((((mut sp_t, mut t2m_t), mut ts_t), mut q2m_t), mut rh2m_t))| {
                    let start = c * CHUNK;
                    let tile_len = (n - start).min(CHUNK);
                    let mut sp_s = sp_t.as_mut().map(|t| t.level_mut(0));
                    let mut t2m_s = t2m_t.as_mut().map(|t| t.level_mut(0));
                    let mut ts_s = ts_t.as_mut().map(|t| t.level_mut(0));
                    let mut q2m_s = q2m_t.as_mut().map(|t| t.level_mut(0));
                    let mut rh2m_s = rh2m_t.as_mut().map(|t| t.level_mut(0));
                    for lj in 0..tile_len {
                        let (v_sp, v_t2m, v_ts, v_q2m, v_rh2m) = compute_point(start + lj);
                        if let Some(ref mut s) = sp_s {
                            s[lj] = T::from_f64(v_sp);
                        }
                        if let Some(ref mut s) = t2m_s {
                            s[lj] = T::from_f64(v_t2m);
                        }
                        if let Some(ref mut s) = ts_s {
                            s[lj] = T::from_f64(v_ts);
                        }
                        if let Some(ref mut s) = q2m_s {
                            s[lj] = T::from_f64(v_q2m);
                        }
                        if let Some(ref mut s) = rh2m_s {
                            s[lj] = T::from_f64(v_rh2m);
                        }
                    }
                },
            );
    } else {
        for i in 0..n {
            let (v_sp, v_t2m, v_ts, v_q2m, v_rh2m) = compute_point(i);
            if let Some(out) = sp_out.as_mut() {
                out[i] = T::from_f64(v_sp);
            }
            if let Some(out) = t2m_out.as_mut() {
                out[i] = T::from_f64(v_t2m);
            }
            if let Some(out) = ts_out.as_mut() {
                out[i] = T::from_f64(v_ts);
            }
            if let Some(out) = q2m_out.as_mut() {
                out[i] = T::from_f64(v_q2m);
            }
            if let Some(out) = rh2m_out.as_mut() {
                out[i] = T::from_f64(v_rh2m);
            }
        }
    }

    Ok(OrographyCorrectionOutput {
        sp: sp_out,
        t2m: t2m_out,
        ts: ts_out,
        q2m: q2m_out,
        rh2m: rh2m_out,
    })
}

// ---------------------------------------------------------------------------
// 2. Physical Bounds Clipping (FPHOR12 / FPCORDYN / FPCORPHY / FPCLIPHY)
// ---------------------------------------------------------------------------

/// Authentic OpenIFS `FPHOR12` correction mode (`KORR = 1..7`, `fphor12.F90:120-155`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fphor12Mode {
    /// `KORR = 1`: `lsm * max(pmin, val) + (1 - lsm) * psea` (skin reservoir, snow depth without T crit, LAI).
    LandMinSeaFixed = 1,
    /// `KORR = 2`: `pscal * max(0, val) * lsm * max(0, sign(1, ptt - psea))` (snow cover with critical `T_s`).
    SnowTempThreshold = 2,
    /// `KORR = 3`: `pscal * (lsm * clamp(val, pmin, pmax) + (1 - lsm) * psea)` (soil moisture, veg, snow albedo).
    LandBoundsSeaFixed = 3,
    /// `KORR = 4`: `max(pmin, val)` (positive fields: `q`, `o3`, precip, `tke`, `cape`, `T`).
    LowerBound = 4,
    /// `KORR = 5`: `max(0, sign(1, val - ptt))` (binary land-sea mask `0.0` or `1.0` at threshold `ptt`).
    BinaryMask = 5,
    /// `KORR = 6`: `clamp(val, pmin, pmax)` (normed fields: `rh`, cloud fraction, albedo, sea ice).
    Bounds = 6,
    /// `KORR = 7`: `pscal * max(0, val) * lsm` (non-negative land-only field zeroed over sea).
    LandPositiveZeroSea = 7,
}

impl Fphor12Mode {
    /// Parse an integer `KORR` (`1..=7`).
    pub fn from_korr(korr: i32) -> Result<Self> {
        match korr {
            1 => Ok(Self::LandMinSeaFixed),
            2 => Ok(Self::SnowTempThreshold),
            3 => Ok(Self::LandBoundsSeaFixed),
            4 => Ok(Self::LowerBound),
            5 => Ok(Self::BinaryMask),
            6 => Ok(Self::Bounds),
            7 => Ok(Self::LandPositiveZeroSea),
            _ => Err(FullposError::InvalidArgument(format!(
                "FPHOR12 KORR must be in 1..=7, got {korr}"
            ))),
        }
    }
}

/// Fortran `SIGN(1.0_JPRB, x)` semantics: `+1.0` when `x >= 0.0`, `-1.0` when `x < 0.0`,
/// propagating `NaN` when `x` is `NaN`.
#[inline]
fn fortran_sign_one(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[inline(always)]
fn max_nan_allow_inf(x: f64, lo: f64) -> f64 {
    if x.is_nan() || lo.is_nan() {
        f64::NAN
    } else if x < lo {
        lo
    } else {
        x
    }
}

#[inline(always)]
fn clamp_nan_allow_inf(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() || lo.is_nan() || hi.is_nan() || lo > hi {
        f64::NAN
    } else if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Exact OpenIFS CY49R1 `FPHOR12` elementwise corrector (`fphor12.F90:120-155`).
///
/// Any optional array (`lsm`, `psea`, `pmin`, `pmax`, `pscal`, `ptt`) falls back to its
/// corresponding scalar default when `None`.
#[allow(clippy::too_many_arguments)]
pub fn fphor12_clip<T: FullposFloat>(
    values: &[T],
    mode: Fphor12Mode,
    lsm: Option<&[T]>,
    psea: Option<&[T]>,
    pmin: Option<&[T]>,
    pmax: Option<&[T]>,
    pscal: Option<&[T]>,
    ptt: Option<&[T]>,
    default_lsm: f64,
    default_sea: f64,
    default_min: f64,
    default_max: f64,
    default_scale: f64,
    default_threshold: f64,
) -> Result<Vec<T>> {
    let n = values.len();
    for (name, slice) in [
        ("lsm", lsm),
        ("psea", psea),
        ("pmin", pmin),
        ("pmax", pmax),
        ("pscal", pscal),
        ("ptt", ptt),
    ] {
        if let Some(s) = slice {
            if s.len() != n {
                return Err(FullposError::dim_mismatch(
                    format!("{name} length {n}"),
                    format!("{}", s.len()),
                ));
            }
        }
    }

    let apply_at = |i: usize| -> T {
        let v = values[i].to_f64();
        if !v.is_finite() {
            return values[i];
        }
        let l = lsm.map_or(default_lsm, |s| s[i].to_f64());
        let sea = psea.map_or(default_sea, |s| s[i].to_f64());
        let mn = pmin.map_or(default_min, |s| s[i].to_f64());
        let mx = pmax.map_or(default_max, |s| s[i].to_f64());
        let sc = pscal.map_or(default_scale, |s| s[i].to_f64());
        let tt = ptt.map_or(default_threshold, |s| s[i].to_f64());

        let out = match mode {
            Fphor12Mode::LandMinSeaFixed => l * max_nan_allow_inf(v, mn) + (1.0 - l) * sea,
            Fphor12Mode::SnowTempThreshold => {
                sc * max_nan_allow_inf(v, 0.0)
                    * l
                    * max_nan_allow_inf(fortran_sign_one(tt - sea), 0.0)
            }
            Fphor12Mode::LandBoundsSeaFixed => {
                let c = clamp_nan_allow_inf(v, mn, mx);
                sc * (l * c + (1.0 - l) * sea)
            }
            Fphor12Mode::LowerBound => max_nan_allow_inf(v, mn),
            Fphor12Mode::BinaryMask => max_nan_allow_inf(fortran_sign_one(v - tt), 0.0),
            Fphor12Mode::Bounds => clamp_nan_allow_inf(v, mn, mx),
            Fphor12Mode::LandPositiveZeroSea => sc * max_nan_allow_inf(v, 0.0) * l,
        };
        T::from_f64(out)
    };

    let mut out = vec![T::ZERO; n];
    if should_parallelize(n) {
        out.par_iter_mut().enumerate().for_each(|(i, dst)| {
            *dst = apply_at(i);
        });
    } else {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = apply_at(i);
        }
    }
    Ok(out)
}

/// Named physical field presets matching OpenIFS CY49R1 `FPCORDYN` & `FPCORPHY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysicalFieldKind {
    /// Specific humidity, ozone, hydrometeors, precip, CAPE, PBLH (`>= 0`).
    NonNegative,
    /// TKE / EDR (`>= 1e-6`, `fpcordyn.F90:198-204`).
    Tke,
    /// Relative humidity in fraction `[0, 1]`.
    RelativeHumidity,
    /// Relative humidity in percent `[0, 100]` or icing index `[0, 100]`.
    RelativeHumidityPercent,
    /// Cloud fraction / sea-ice concentration / vegetation cover fraction `[0, 1]`.
    UnitFraction,
    /// Land-sea mask binary projection (`0` or `1` at `0.5`).
    LandSeaMask,
    /// Snow depth/cover (`>= 0`, zero over sea when `lsm` given, zero when `ts > RTT` if `ts` given).
    Snow,
    /// Surface albedo (`[0.05, 0.85]` by default).
    Albedo,
    /// ECMWF snow albedo (`[0.50, 0.85]` over land, `0.06` over sea when `lsm` given).
    SnowAlbedo,
    /// Soil moisture / soil wetness index (`[0, 1]` over land, `1.0` over sea when `lsm` given).
    SoilMoisture,
    /// Vegetation fraction (`[0, 1]` over land, `0.0` over sea when `lsm` given).
    Vegetation,
    /// Leaf area index (`>= 0` over land, `0.0` over sea when `lsm` given).
    Lai,
    /// Absolute temperature \[K\] (`>= 0`).
    Temperature,
    /// Custom user-specified bounds / sea consistency.
    Custom,
}

impl PhysicalFieldKind {
    /// Parse a canonical ECMWF/CF/GRIB field kind name.
    pub fn parse(name: &str) -> Result<Self> {
        let lower = name.trim().to_ascii_lowercase().replace('-', "_");
        match lower.as_str() {
            "q"
            | "q2m"
            | "specific_humidity"
            | "o3"
            | "o3mx"
            | "clwc"
            | "ciwc"
            | "crwc"
            | "cswc"
            | "rain"
            | "precip"
            | "tp"
            | "cp"
            | "lsp"
            | "cape"
            | "cin"
            | "pblh"
            | "pblh_mf"
            | "mf_pbl_height"
            | "xclph"
            | "xclphmf"
            | "xvein"
            | "ventilation_index"
            | "xvmaxth"
            | "vmax_thermal"
            | "thermal_vertical_velocity"
            | "srex"
            | "sim_ref_max"
            | "simr_max"
            | "sre"
            | "simr"
            | "sim_ref"
            | "simulated_reflectivity"
            | "z0"
            | "z0m"
            | "z0h"
            | "non_negative"
            | "positive" => Ok(Self::NonNegative),
            "tke" | "edr" => Ok(Self::Tke),
            "rh" | "rh2m" | "hu" | "relative_humidity" => Ok(Self::RelativeHumidity),
            "rh_percent" | "hu100" | "icing" => Ok(Self::RelativeHumidityPercent),
            "cloud_fraction" | "clf" | "cc" | "tcc" | "lcc" | "mcc" | "hcc" | "ci" | "siconc"
            | "sea_ice" | "cvh" | "cvl" | "lan" | "unit_fraction" | "fraction" => {
                Ok(Self::UnitFraction)
            }
            "lsm" | "land_sea_mask" => Ok(Self::LandSeaMask),
            "snow" | "sd" | "sdsl" | "snow_depth" | "snow_cover" => Ok(Self::Snow),
            "albedo" | "al" | "fal" => Ok(Self::Albedo),
            "snow_albedo" | "asn" => Ok(Self::SnowAlbedo),
            "soil_moisture" | "swvl" | "swvl1" | "swvl2" | "swvl3" | "swvl4" | "cssw" | "cdsw"
            | "ssw" | "dsw" | "swi" => Ok(Self::SoilMoisture),
            "veg" | "vegetation" => Ok(Self::Vegetation),
            "lai" | "lai_hv" | "lai_lv" => Ok(Self::Lai),
            "t" | "t2m" | "ts" | "skt" | "sst" | "temperature" => Ok(Self::Temperature),
            "custom" => Ok(Self::Custom),
            _ => Err(FullposError::InvalidArgument(format!(
                "unsupported physical field kind '{name}'"
            ))),
        }
    }
}

/// Options for [`clip_physical_field`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ClipFieldOptions<'a, T: FullposFloat> {
    /// Optional land-sea mask (`1 = land`, `0 = sea`).
    pub lsm: Option<&'a [T]>,
    /// Optional surface temperature \[K\] for critical snow melting (`LCRITSNOWTEMP`, `ts > RTT`).
    pub surface_temperature: Option<&'a [T]>,
    /// Optional explicit lower bound override.
    pub min_val: Option<f64>,
    /// Optional explicit upper bound override.
    pub max_val: Option<f64>,
    /// Optional explicit value assigned over sea (`lsm == 0`).
    pub sea_val: Option<f64>,
    /// Optional threshold override (default `0.5` for `LandSeaMask`, `RTT = 273.16` for `Snow`).
    pub threshold: Option<f64>,
}

/// Apply authentic OpenIFS CY49R1 physical bounds & land/sea consistency clipping
/// (`fpcordyn.F90` + `fpcorphy.F90` + `fphor12.F90`).
pub fn clip_physical_field<T: FullposFloat>(
    values: &[T],
    kind: PhysicalFieldKind,
    options: ClipFieldOptions<'_, T>,
) -> Result<Vec<T>> {
    match kind {
        PhysicalFieldKind::NonNegative => fphor12_clip(
            values,
            Fphor12Mode::LowerBound,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.0),
            f64::INFINITY,
            1.0,
            0.0,
        ),
        PhysicalFieldKind::Tke => fphor12_clip(
            values,
            Fphor12Mode::LowerBound,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(1.0e-6),
            f64::INFINITY,
            1.0,
            0.0,
        ),
        PhysicalFieldKind::RelativeHumidity | PhysicalFieldKind::UnitFraction => fphor12_clip(
            values,
            Fphor12Mode::Bounds,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.0),
            options.max_val.unwrap_or(1.0),
            1.0,
            0.0,
        ),
        PhysicalFieldKind::RelativeHumidityPercent => fphor12_clip(
            values,
            Fphor12Mode::Bounds,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.0),
            options.max_val.unwrap_or(100.0),
            1.0,
            0.0,
        ),
        PhysicalFieldKind::LandSeaMask => fphor12_clip(
            values,
            Fphor12Mode::BinaryMask,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            options.threshold.unwrap_or(DEFAULT_SMASK),
        ),
        PhysicalFieldKind::Snow => {
            if let Some(lsm) = options.lsm {
                if let Some(ts) = options.surface_temperature {
                    if options.sea_val.is_some() || options.min_val.is_some() {
                        return Err(FullposError::InvalidArgument(
                            "clip_physical_field('snow') with surface_temperature (FPHOR12 KORR=2) does not support sea_val or min_val"
                                .to_string(),
                        ));
                    }
                    fphor12_clip(
                        values,
                        Fphor12Mode::SnowTempThreshold,
                        Some(lsm),
                        Some(ts),
                        None,
                        None,
                        None,
                        None,
                        1.0,
                        0.0,
                        0.0,
                        f64::INFINITY,
                        1.0,
                        options.threshold.unwrap_or(RTT),
                    )
                } else {
                    fphor12_clip(
                        values,
                        Fphor12Mode::LandMinSeaFixed,
                        Some(lsm),
                        None,
                        None,
                        None,
                        None,
                        None,
                        1.0,
                        options.sea_val.unwrap_or(0.0),
                        options.min_val.unwrap_or(0.0),
                        f64::INFINITY,
                        1.0,
                        0.0,
                    )
                }
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::LowerBound,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    options.min_val.unwrap_or(0.0),
                    f64::INFINITY,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::Albedo => fphor12_clip(
            values,
            Fphor12Mode::Bounds,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.05),
            options.max_val.unwrap_or(0.85),
            1.0,
            0.0,
        ),
        PhysicalFieldKind::SnowAlbedo => {
            let mn = options.min_val.unwrap_or(0.50);
            let mx = options.max_val.unwrap_or(0.85);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandBoundsSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(0.06),
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::Bounds,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::SoilMoisture => {
            let mn = options.min_val.unwrap_or(0.0);
            let mx = options.max_val.unwrap_or(1.0);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandBoundsSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(1.0),
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::Bounds,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::Vegetation => {
            let mn = options.min_val.unwrap_or(0.0);
            let mx = options.max_val.unwrap_or(1.0);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandBoundsSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(0.0),
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::Bounds,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::Lai => {
            let mn = options.min_val.unwrap_or(0.0);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandMinSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(0.0),
                    mn,
                    f64::INFINITY,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::LowerBound,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    f64::INFINITY,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::Temperature => fphor12_clip(
            values,
            Fphor12Mode::LowerBound,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.0),
            f64::INFINITY,
            1.0,
            0.0,
        ),
        PhysicalFieldKind::Custom => {
            let mn = options.min_val.unwrap_or(f64::NEG_INFINITY);
            let mx = options.max_val.unwrap_or(f64::INFINITY);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandBoundsSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(0.0),
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::Bounds,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Standalone Screen-Level 2 m / 10 m Monin–Obukhov Diagnostic (FPACHMT)
// ---------------------------------------------------------------------------

/// Options for [`diagnose_surface_achmt`] (`fpachmt.F90` / Geleyn 1988 / Louis 1979).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AchmtOptions {
    /// Height AGL of temperature/humidity screen level \[m\] (`YOMPHY2::HTCLS`, default `2.0`).
    pub screen_height_t: f64,
    /// Height AGL of anemometer wind level \[m\] (`YOMPHY2::HVCLS`, default `10.0`).
    pub screen_height_u: f64,
    /// Default height AGL of the lowest model full level \[m\] when `z_low` array is omitted (default `10.0`).
    pub default_z_low: f64,
    /// Default surface pressure \[Pa\] when `p_surf` array is omitted (default `101325.0`).
    pub default_p_surf: f64,
    /// Use WMO water-only saturation for `rh2m` (default `false`: mixed water/ice `FOEEWM`).
    pub water_only: bool,
}

impl Default for AchmtOptions {
    fn default() -> Self {
        Self {
            screen_height_t: 2.0,
            screen_height_u: 10.0,
            default_z_low: 10.0,
            default_p_surf: 101_325.0,
            water_only: false,
        }
    }
}

/// Output fields diagnosed by [`diagnose_surface_achmt`] (`fpachmt.F90:147-159`).
#[derive(Debug, Clone)]
pub struct AchmtDiagnostics<T: FullposFloat> {
    /// 2 m temperature `PTCLS` \[K\].
    pub t2m: Vec<T>,
    /// 2 m specific humidity `PQCLS` [kg kg-1].
    pub q2m: Vec<T>,
    /// 2 m relative humidity `PRHCLS` in `[0, 1]`.
    pub rh2m: Vec<T>,
    /// 10 m zonal wind `PUCLS` [m s-1].
    pub u10m: Vec<T>,
    /// 10 m meridional wind `PVCLS` [m s-1].
    pub v10m: Vec<T>,
    /// 10 m wind speed `PFCLS = sqrt(u10m^2 + v10m^2)` [m s-1].
    pub wind_speed_10m: Vec<T>,
}

/// Geleyn (1988) analytical PBL interpolation weight `w in [0, 1]` from surface (`0`) to `z_low` (`1`).
#[inline]
fn geleyn_pbl_weight(z_target: f64, z_low: f64, z0: f64, bn: f64, b_stab: f64, ri: f64) -> f64 {
    if z_target <= 0.0 {
        return 0.0;
    }
    let ratio = z_target / z_low;
    let b_eff = max_nan(b_stab, 1.0e-12);
    let w = if ri >= 0.0 {
        // Stable / neutral boundary layer: logarithmic + linear Monin–Obukhov correction
        ((1.0 + z_target / z0).ln() + ratio * (b_eff - bn)) / b_eff
    } else {
        // Unstable boundary layer (Geleyn 1988 eq. 14): smooth match to neutral at Ri -> 0-
        let term1 = (1.0 + ratio * (bn.exp() - 1.0)).ln();
        let exp_diff = (bn - b_eff).exp();
        let inner = max_nan(1.0 + ratio * (exp_diff - 1.0), 1.0e-12);
        (term1 - inner.ln()) / b_eff
    };
    if z_target <= z_low {
        clamp_nan_preserving(w, 0.0, 1.0)
    } else {
        max_nan(w, 0.0)
    }
}

/// Diagnose screen-level 2 m temperature/humidity (`t2m`, `q2m`, `rh2m`) and 10 m winds
/// (`u10m`, `v10m`, `wind_speed_10m`) from lowest-model-level `(t, q, u, v)` and surface
/// `(ts, qs, z0m, z0h)` using the OpenIFS/ARPEGE Louis (1979) + Geleyn (1988) `ACHMT`
/// Monin–Obukhov surface-layer similarity scheme (`fpachmt.F90`), with optional
/// [`ThermodynamicConstants`] and [`HorizontalSurfaceConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_achmt_with_constants<T: FullposFloat>(
    t_low: &[T],
    q_low: &[T],
    u_low: &[T],
    v_low: &[T],
    ts: &[T],
    qs: &[T],
    z0m: &[T],
    z0h: &[T],
    z_low: Option<&[T]>,
    p_surf: Option<&[T]>,
    options: AchmtOptions,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&HorizontalSurfaceConstants>,
) -> Result<AchmtDiagnostics<T>> {
    let env = ResolvedHorizontalEnv::resolve(constants, surface_constants)?;
    diagnose_surface_achmt_impl(
        t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low, p_surf, options, &env,
    )
}

/// Diagnose screen-level 2 m temperature/humidity (`t2m`, `q2m`, `rh2m`) and 10 m winds
/// (`u10m`, `v10m`, `wind_speed_10m`) from lowest-model-level `(t, q, u, v)` and surface
/// `(ts, qs, z0m, z0h)` using the OpenIFS/ARPEGE Louis (1979) + Geleyn (1988) `ACHMT`
/// Monin–Obukhov surface-layer similarity scheme (`fpachmt.F90`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_achmt<T: FullposFloat>(
    t_low: &[T],
    q_low: &[T],
    u_low: &[T],
    v_low: &[T],
    ts: &[T],
    qs: &[T],
    z0m: &[T],
    z0h: &[T],
    z_low: Option<&[T]>,
    p_surf: Option<&[T]>,
    options: AchmtOptions,
) -> Result<AchmtDiagnostics<T>> {
    let env = ResolvedHorizontalEnv::default_env();
    diagnose_surface_achmt_impl(
        t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low, p_surf, options, &env,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn eval_achmt_point(
    tl: f64,
    ql_raw: f64,
    ul: f64,
    vl: f64,
    tsurf: f64,
    qsurf_raw: f64,
    zm_raw: f64,
    zh_raw: f64,
    zl_raw: f64,
    ps_raw: f64,
    z_t: f64,
    z_u: f64,
    water_only: bool,
    env: &ResolvedHorizontalEnv,
) -> (f64, f64, f64, f64, f64, f64) {
    if !(tl.is_finite()
        && ql_raw.is_finite()
        && ul.is_finite()
        && vl.is_finite()
        && tsurf.is_finite()
        && qsurf_raw.is_finite()
        && zm_raw.is_finite()
        && zh_raw.is_finite()
        && zl_raw.is_finite()
        && ps_raw.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let cpd = env.cp_dry;
    let retv = env.retv;
    let g = env.g;
    let rd = env.rd;
    let vk = env.von_karman;
    let louis_b = env.louis_b;
    let louis_c = env.louis_c;
    let louis_d = env.louis_d;

    let ql = ql_raw.max(0.0);
    let qsurf = qsurf_raw.max(0.0);
    let zm = zm_raw.max(1.0e-5);
    let zh = zh_raw.max(1.0e-6);
    let zl = zl_raw.max(2.0 * zm);
    let ps = ps_raw.max(100.0);

    // Virtual dry static energies at lowest full level and surface
    let sv_low = cpd * tl * (1.0 + retv * ql) + g * zl;
    let sv_surf = cpd * tsurf * (1.0 + retv * qsurf);
    let u2 = (ul * ul + vl * vl).max(1.0e-4);
    let ri = (g * zl * 2.0 * (sv_low - sv_surf)) / ((sv_low + sv_surf).max(1.0) * u2);

    // Neutral drag / heat exchange coefficients (Louis 1979 / ACHMT)
    let bnm = (1.0 + zl / zm).ln();
    let bnh = (1.0 + zl / zh).ln();
    let cdn = (vk / bnm) * (vk / bnm);
    let chn = (vk * vk) / (bnm * bnh);

    let (fm, fh) = if ri >= 0.0 {
        let root = (1.0 + louis_d * ri).sqrt();
        let fm = 1.0 / (1.0 + 2.0 * louis_b * ri / root);
        let fh = 1.0 / (1.0 + 3.0 * louis_b * ri * root);
        (fm, fh)
    } else {
        let neg_ri = -ri;
        let fm = 1.0
            - (2.0 * louis_b * ri)
                / (1.0 + 3.0 * louis_b * louis_c * cdn * (neg_ri * (1.0 + zl / zm)).sqrt());
        let fh = 1.0
            - (3.0 * louis_b * ri)
                / (1.0 + 3.0 * louis_b * louis_c * chn * (neg_ri * (1.0 + zl / zh)).sqrt());
        (fm, fh)
    };

    let cd = (cdn * fm).max(1.0e-12);
    let ch = (chn * fh).max(1.0e-12);
    let sqrt_cd = cd.sqrt();
    let bm = vk / sqrt_cd;
    let bh = (vk * sqrt_cd) / ch;

    let wu = geleyn_pbl_weight(z_u, zl, zm, bnm, bm, ri);
    let wt = geleyn_pbl_weight(z_t, zl, zh, bnh, bh, ri);

    // Dry static energy interpolation -> T2m
    let t2m = max_nan(
        tsurf + wt * (tl - tsurf + (g / cpd) * zl) - (g / cpd) * z_t,
        1.0,
    );
    let p2m = ps * (-g * z_t / (rd * t2m)).exp();
    let q_sat_2m = saturation_specific_humidity_impl(t2m, p2m, water_only, env);
    let q2m = clamp_nan_preserving(qsurf + wt * (ql - qsurf), 0.0, q_sat_2m);
    let rh2m = clamp_nan_preserving(
        relative_humidity_from_q_impl(t2m, q2m, p2m, water_only, env),
        0.0,
        1.0,
    );

    let u10m = wu * ul;
    let v10m = wu * vl;
    let ff10m = u10m.hypot(v10m);

    (t2m, q2m, rh2m, u10m, v10m, ff10m)
}

#[allow(clippy::too_many_arguments)]
fn diagnose_surface_achmt_impl<T: FullposFloat>(
    t_low: &[T],
    q_low: &[T],
    u_low: &[T],
    v_low: &[T],
    ts: &[T],
    qs: &[T],
    z0m: &[T],
    z0h: &[T],
    z_low: Option<&[T]>,
    p_surf: Option<&[T]>,
    options: AchmtOptions,
    env: &ResolvedHorizontalEnv,
) -> Result<AchmtDiagnostics<T>> {
    let n = t_low.len();
    for (name, slice) in [
        ("q_low", q_low),
        ("u_low", u_low),
        ("v_low", v_low),
        ("ts", ts),
        ("qs", qs),
        ("z0m", z0m),
        ("z0h", z0h),
    ] {
        if slice.len() != n {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {n}"),
                format!("{}", slice.len()),
            ));
        }
    }
    if let Some(zl) = z_low {
        if zl.len() != n {
            return Err(FullposError::dim_mismatch(
                format!("z_low length {n}"),
                format!("{}", zl.len()),
            ));
        }
    }
    if let Some(ps) = p_surf {
        if ps.len() != n {
            return Err(FullposError::dim_mismatch(
                format!("p_surf length {n}"),
                format!("{}", ps.len()),
            ));
        }
    }
    if !options.screen_height_t.is_finite()
        || !options.screen_height_u.is_finite()
        || options.screen_height_t < 0.0
        || options.screen_height_u < 0.0
    {
        return Err(FullposError::InvalidArgument(
            "screen heights must be finite and non-negative".to_string(),
        ));
    }
    if !options.default_z_low.is_finite() || options.default_z_low <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "default_z_low must be finite and positive, got {}",
            options.default_z_low
        )));
    }
    if !options.default_p_surf.is_finite() || options.default_p_surf <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "default_p_surf must be finite and positive, got {}",
            options.default_p_surf
        )));
    }

    let z_t = options.screen_height_t;
    let z_u = options.screen_height_u;

    let compute_point = |i: usize| -> (f64, f64, f64, f64, f64, f64) {
        eval_achmt_point(
            t_low[i].to_f64(),
            q_low[i].to_f64(),
            u_low[i].to_f64(),
            v_low[i].to_f64(),
            ts[i].to_f64(),
            qs[i].to_f64(),
            z0m[i].to_f64(),
            z0h[i].to_f64(),
            z_low.map_or(options.default_z_low, |s| s[i].to_f64()),
            p_surf.map_or(options.default_p_surf, |s| s[i].to_f64()),
            z_t,
            z_u,
            options.water_only,
            env,
        )
    };

    let mut t2m = vec![T::ZERO; n];
    let mut q2m = vec![T::ZERO; n];
    let mut rh2m = vec![T::ZERO; n];
    let mut u10m = vec![T::ZERO; n];
    let mut v10m = vec![T::ZERO; n];
    let mut wind_speed_10m = vec![T::ZERO; n];

    const CHUNK: usize = 4_096;
    if should_parallelize(n) {
        t2m.par_chunks_mut(CHUNK)
            .zip(q2m.par_chunks_mut(CHUNK))
            .zip(rh2m.par_chunks_mut(CHUNK))
            .zip(u10m.par_chunks_mut(CHUNK))
            .zip(v10m.par_chunks_mut(CHUNK))
            .zip(wind_speed_10m.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(c, (((((t_c, q_c), rh_c), u_c), v_c), ff_c))| {
                let start = c * CHUNK;
                for lj in 0..t_c.len() {
                    let (vt, vq, vrh, vu, vv, vff) = compute_point(start + lj);
                    t_c[lj] = T::from_f64(vt);
                    q_c[lj] = T::from_f64(vq);
                    rh_c[lj] = T::from_f64(vrh);
                    u_c[lj] = T::from_f64(vu);
                    v_c[lj] = T::from_f64(vv);
                    ff_c[lj] = T::from_f64(vff);
                }
            });
    } else {
        for i in 0..n {
            let (vt, vq, vrh, vu, vv, vff) = compute_point(i);
            t2m[i] = T::from_f64(vt);
            q2m[i] = T::from_f64(vq);
            rh2m[i] = T::from_f64(vrh);
            u10m[i] = T::from_f64(vu);
            v10m[i] = T::from_f64(vv);
            wind_speed_10m[i] = T::from_f64(vff);
        }
    }

    Ok(AchmtDiagnostics {
        t2m,
        q2m,
        rh2m,
        u10m,
        v10m,
        wind_speed_10m,
    })
}

/// Evaluate one adjacent latitude row neighbor in verbatim CY49R1 `FPMODPREC` (`fpmodprec.F90:169-199,284-285`).
#[inline]
fn fpmodprec_adj_neighbor<T: FullposFloat>(
    adj: &[T],
    n_adj: usize,
    c: usize,
    same_n: bool,
    zratio: f64,
) -> f64 {
    if same_n {
        adj[c].to_f64()
    } else {
        let zlon = (c as f64) * zratio + 1.0;
        let ilo = zlon as usize;
        let zw = 1.0 - (zlon - (ilo as f64));
        let idx_w = ilo.saturating_sub(1) % n_adj;
        let idx_e = if idx_w + 1 < n_adj { idx_w + 1 } else { 0 };
        (1.0 - zw) * adj[idx_e].to_f64() + zw * adj[idx_w].to_f64()
    }
}

/// Stream one latitude ring of CY49R1 `FPMODPREC` (`fpmodprec.F90:243-290`) directly from
/// caller row slices into `out_row` with zero extra full-field buffers.
#[inline]
fn fpmodprec_eval_row<T: FullposFloat>(
    src: &[T],
    grid: &SourceRowGrid,
    r: usize,
    out_row: &mut [T],
) {
    let nlat = grid.nlat;
    let r0 = r.saturating_sub(1);
    let r2 = (r + 1).min(nlat - 1);

    let n0 = grid.nloen[r0];
    let n1 = grid.nloen[r];
    let n2 = grid.nloen[r2];

    let row0 = &src[grid.row_offsets[r0]..grid.row_offsets[r0] + n0];
    let row1 = &src[grid.row_offsets[r]..grid.row_offsets[r] + n1];
    let row2 = &src[grid.row_offsets[r2]..grid.row_offsets[r2] + n2];

    debug_assert_eq!(out_row.len(), n1);
    if n1 == 0 {
        return;
    }

    let same_n0 = n0 == n1;
    let same_n2 = n2 == n1;

    if same_n0 && same_n2 {
        if n1 == 1 {
            let zval0 = row1[0].to_f64();
            if zval0 > 0.0 || zval0.is_nan() {
                out_row[0] = row1[0];
            } else {
                let zvalx = row0[0].to_f64().max(row2[0].to_f64()).max(zval0);
                out_row[0] = T::from_f64(0.0 - zvalx);
            }
            return;
        }

        // Peel west boundary `c = 0`
        {
            let zval0 = row1[0].to_f64();
            if zval0 > 0.0 || zval0.is_nan() {
                out_row[0] = row1[0];
            } else {
                let zvalx = row0[0]
                    .to_f64()
                    .max(row2[0].to_f64())
                    .max(row1[n1 - 1].to_f64())
                    .max(row1[1].to_f64());
                out_row[0] = T::from_f64(0.0 - zvalx);
            }
        }

        // Branch-free interior `1..n1 - 1` (zero periodic modulo)
        for c in 1..n1 - 1 {
            let zval0 = row1[c].to_f64();
            if zval0 > 0.0 || zval0.is_nan() {
                out_row[c] = row1[c];
            } else {
                let zvalx = row0[c]
                    .to_f64()
                    .max(row2[c].to_f64())
                    .max(row1[c - 1].to_f64())
                    .max(row1[c + 1].to_f64());
                out_row[c] = T::from_f64(0.0 - zvalx);
            }
        }

        // Peel east boundary `c = n1 - 1`
        {
            let last = n1 - 1;
            let zval0 = row1[last].to_f64();
            if zval0 > 0.0 || zval0.is_nan() {
                out_row[last] = row1[last];
            } else {
                let zvalx = row0[last]
                    .to_f64()
                    .max(row2[last].to_f64())
                    .max(row1[last - 1].to_f64())
                    .max(row1[0].to_f64());
                out_row[last] = T::from_f64(0.0 - zvalx);
            }
        }
        return;
    }

    let zratio_top = (n0 as f64) / (n1 as f64);
    let zratio_bot = (n2 as f64) / (n1 as f64);

    for (c, out_val) in out_row.iter_mut().enumerate() {
        let zval0 = row1[c].to_f64();
        if zval0 > 0.0 || zval0.is_nan() {
            *out_val = row1[c];
            continue;
        }
        let w_idx = if c == 0 { n1 - 1 } else { c - 1 };
        let e_idx = if c + 1 < n1 { c + 1 } else { 0 };
        let zvalw = row1[w_idx].to_f64();
        let zvale = row1[e_idx].to_f64();
        let zvaln = fpmodprec_adj_neighbor(row0, n0, c, same_n0, zratio_top);
        let zvals = fpmodprec_adj_neighbor(row2, n2, c, same_n2, zratio_bot);
        let zvalx = zvaln.max(zvals).max(zvalw).max(zvale);
        *out_val = T::from_f64(0.0 - zvalx);
    }
}

fn fpmodprec_field_into<T: FullposFloat>(
    src: &[T],
    grid: &SourceRowGrid,
    out: &mut [T],
    parallelize_rows: bool,
) {
    debug_assert_eq!(src.len(), grid.npoints);
    debug_assert_eq!(out.len(), grid.npoints);
    if grid.npoints == 0 {
        return;
    }
    if parallelize_rows && should_parallelize(grid.npoints) && grid.nlat > 1 {
        if grid.is_regular {
            let nlon = grid.nloen[0];
            out.par_chunks_exact_mut(nlon)
                .enumerate()
                .for_each(|(r, out_row)| fpmodprec_eval_row(src, grid, r, out_row));
        } else {
            let mut row_slices: Vec<&mut [T]> = Vec::with_capacity(grid.nlat);
            let mut rem = out;
            for &n in &grid.nloen {
                let (head, tail) = rem.split_at_mut(n);
                row_slices.push(head);
                rem = tail;
            }
            row_slices
                .into_par_iter()
                .enumerate()
                .for_each(|(r, out_row)| fpmodprec_eval_row(src, grid, r, out_row));
        }
    } else {
        for r in 0..grid.nlat {
            let off = grid.row_offsets[r];
            let n = grid.nloen[r];
            fpmodprec_eval_row(src, grid, r, &mut out[off..off + n]);
        }
    }
}

/// Modify a precipitation field prior to horizontal interpolation matching OpenIFS CY49R1
/// `FPMODPREC` (`extern/fullpos/upstream/arpifs/fullpos/fpmodprec.F90:135-295`).
///
/// For each grid point:
/// - `Z0 = MAX(0.0, -SIGN(1.0, -ZVAL0))` (`1.0` strictly when `ZVAL0 > 0.0`, else `0.0` including `0.0`).
/// - Outputs `ZVAL0` when `ZVAL0 > 0.0`, else `-MAX(ZVALN, ZVALS, ZVALW, ZVALE)`, where `ZVALN` and
///   `ZVALS` are linearly interpolated on adjacent rows when `NLOEN` differs on reduced Gaussian grids.
///
/// Streams row-by-row with zero extra full-field buffers and native `f32`/`f64` support.
pub fn modify_precipitation_field<T: FullposFloat>(
    values: &[T],
    grid: &SourceRowGrid,
) -> Result<Vec<T>> {
    grid.validate_field_len(values.len())?;
    let mut out = vec![T::ZERO; grid.npoints];
    fpmodprec_field_into(values, grid, &mut out, true);
    Ok(out)
}

/// Batched field-major `(nfields, grid.npoints)` variant of [`modify_precipitation_field`]
/// parallelizing across fields via Rayon with zero intermediate full-field halo allocations.
pub fn modify_precipitation_field_batch<T: FullposFloat>(
    values: &[T],
    grid: &SourceRowGrid,
    nfields: usize,
) -> Result<Vec<T>> {
    if nfields == 0 {
        return Err(FullposError::InvalidArgument(
            "nfields must be positive".to_string(),
        ));
    }
    let expected = grid.npoints.checked_mul(nfields).ok_or_else(|| {
        FullposError::InvalidArgument("precipitation batch size overflows usize".to_string())
    })?;
    if values.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!(
                "{expected} elements ({nfields} fields x {} points)",
                grid.npoints
            ),
            format!("{} elements", values.len()),
        ));
    }
    let mut out = vec![T::ZERO; expected];
    if grid.npoints == 0 {
        return Ok(out);
    }
    let n_threads = fullpos_core::active_rayon_threads();
    if nfields > 1 && should_parallelize(expected) {
        let par_rows = nfields < n_threads;
        out.par_chunks_exact_mut(grid.npoints)
            .zip(values.par_chunks_exact(grid.npoints))
            .for_each(|(out_f, src_f)| fpmodprec_field_into(src_f, grid, out_f, par_rows));
    } else {
        for (out_f, src_f) in out
            .chunks_exact_mut(grid.npoints)
            .zip(values.chunks_exact(grid.npoints))
        {
            fpmodprec_field_into(src_f, grid, out_f, nfields == 1);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 5. OpenIFS CY50R1 Simulated Radar Reflectivity (GPPRS0D) & Max (GPPSIMRX)
// ---------------------------------------------------------------------------

/// Configuration for [`diagnose_sim_ref_max`] matching OpenIFS CY50R1
/// `GPPSIMRX` (`pos.F90` / `gppsimrx.F90`) and `FPCORDYN` `SREX` positivity clamping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimRefMaxOptions {
    /// Upper height bound above surface orography `[m]` (`YOMFPC::RHSIMRX`, default `3000.0`).
    pub max_height_m: f64,
    /// Gravitational acceleration `[m s-2]` (`YOMCST::RG`, default `9.80665`).
    pub gravity: f64,
    /// When `true` (default), `geopotential` is in `[m2 s-2]` (`PGEO`); when `false`, geometric height `[m]`.
    pub geopotential_is_geopotential: bool,
    /// When `true` (default), `orography` is surface geopotential `[m2 s-2]` (`POROG`); when `false`, elevation `[m]`.
    pub orography_is_geopotential: bool,
    /// Apply `FPCORDYN` positivity clamping (`SREX >= min_val`, `ICOR = 4`) to the output (default `true`).
    pub clip_non_negative: bool,
    /// Lower clamp bound when `clip_non_negative` is `true` (default `0.0`).
    pub min_val: f64,
}

impl Default for SimRefMaxOptions {
    fn default() -> Self {
        Self {
            max_height_m: 3000.0,
            gravity: RG,
            geopotential_is_geopotential: true,
            orography_is_geopotential: true,
            clip_non_negative: true,
            min_val: 0.0,
        }
    }
}

impl SimRefMaxOptions {
    /// Validate all numerical parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.max_height_m.is_finite() || self.max_height_m < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "max_height_m must be finite and non-negative, got {}",
                self.max_height_m
            )));
        }
        if !self.gravity.is_finite() || self.gravity <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "gravity must be finite and positive, got {}",
                self.gravity
            )));
        }
        if !self.min_val.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "min_val must be finite, got {}",
                self.min_val
            )));
        }
        Ok(())
    }
}

/// Single non-generic `f64` column kernel for OpenIFS CY50R1 `GPPSIMRX` + `FPCORDYN` `SREX`.
#[inline]
fn gppsimrx_col_f64(simr: &[f64], geo: &[f64], orog: f64, opts: &SimRefMaxOptions) -> f64 {
    let nlev = simr.len();
    debug_assert_eq!(geo.len(), nlev);
    if nlev == 0 || !orog.is_finite() {
        return f64::NAN;
    }
    for k in 0..nlev {
        if !simr[k].is_finite() || !geo[k].is_finite() {
            return f64::NAN;
        }
    }

    let g = opts.gravity;
    let geo_scale = if opts.geopotential_is_geopotential {
        1.0
    } else {
        g
    };
    let orog_geo = if opts.orography_is_geopotential {
        orog
    } else {
        orog * g
    };
    let z_lim = orog_geo + g * opts.max_height_m;
    let ascending = nlev > 1 && geo[0] < geo[nlev - 1];
    let idx = |step: usize| if ascending { step } else { nlev - 1 - step };

    let mut max_val = simr[idx(0)];
    let mut ilev_step = 0_usize;
    for step in 1..nlev {
        let k = idx(step);
        if geo[k] * geo_scale <= z_lim {
            max_val = max_val.max(simr[k]);
            ilev_step = step;
        }
    }
    if ilev_step + 1 < nlev {
        let k_lo = idx(ilev_step);
        let k_hi = idx(ilev_step + 1);
        let g_lo = geo[k_lo] * geo_scale;
        let g_hi = geo[k_hi] * geo_scale;
        let zd = g_hi - g_lo;
        if g_lo <= z_lim && z_lim < g_hi && zd.abs() > 0.0 {
            let zd1 = z_lim - g_lo;
            let zd2 = g_hi - z_lim;
            let interp = simr[k_lo] * (zd2 / zd) + simr[k_hi] * (zd1 / zd);
            max_val = max_val.max(interp);
        }
    }

    if opts.clip_non_negative {
        max_val.max(opts.min_val)
    } else {
        max_val
    }
}

#[inline]
fn resolve_orog_col(orog: Option<FloatSliceIn<'_>>, col: usize) -> f64 {
    match orog {
        None => 0.0,
        Some(s) => s.get_f64(col % s.len()),
    }
}

/// Non-generic `f64` inner strided/batch runner for [`diagnose_sim_ref_max`].
pub(crate) fn diagnose_sim_ref_max_slices(
    reflectivity: FloatSliceIn<'_>,
    geopotential: FloatSliceIn<'_>,
    orography: Option<FloatSliceIn<'_>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    out_f32: bool,
    opts: SimRefMaxOptions,
) -> Result<OwnedFloatVec> {
    opts.validate()?;
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "reflectivity vertical dimension nlev must be positive".to_string(),
        ));
    }
    let expected = n_outer
        .checked_mul(nlev)
        .and_then(|v| v.checked_mul(n_inner))
        .ok_or_else(|| FullposError::InvalidArgument("input shape overflows usize".to_string()))?;
    if reflectivity.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{expected} elements ({n_outer} x {nlev} x {n_inner})"),
            format!("{} elements", reflectivity.len()),
        ));
    }
    if geopotential.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("geopotential length {expected}"),
            format!("{}", geopotential.len()),
        ));
    }
    let ncol = n_outer * n_inner;
    if let Some(orog_s) = orography {
        let len = orog_s.len();
        let valid =
            (ncol == 0 && len == 0) || len == 1 || len == ncol || (len > 0 && ncol % len == 0);
        if !valid {
            return Err(FullposError::dim_mismatch(
                format!("orography length {ncol}, {n_inner}, or 1"),
                format!("{len}"),
            ));
        }
    }

    let mut out = OwnedFloatVec::zeroed(!out_f32, ncol);
    if ncol > 0 {
        match &mut out {
            OwnedFloatVec::F32(buf) => run_sim_ref_max_typed(
                buf,
                reflectivity,
                geopotential,
                orography,
                n_outer,
                nlev,
                n_inner,
                expected,
                &opts,
            ),
            OwnedFloatVec::F64(buf) => run_sim_ref_max_typed(
                buf,
                reflectivity,
                geopotential,
                orography,
                n_outer,
                nlev,
                n_inner,
                expected,
                &opts,
            ),
        }
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_sim_ref_max_typed<O: ZeroAllocFloat>(
    out: &mut [O],
    reflectivity: FloatSliceIn<'_>,
    geopotential: FloatSliceIn<'_>,
    orography: Option<FloatSliceIn<'_>>,
    _n_outer: usize,
    nlev: usize,
    n_inner: usize,
    expected: usize,
    opts: &SimRefMaxOptions,
) {
    if n_inner == 1 && reflectivity.is_f64() && geopotential.is_f64() {
        let simr_s = match reflectivity {
            FloatSliceIn::F64(s) => s,
            FloatSliceIn::F32(_) => unreachable!(),
        };
        let geo_s = match geopotential {
            FloatSliceIn::F64(s) => s,
            FloatSliceIn::F32(_) => unreachable!(),
        };
        let eval_direct = |col: usize| -> O {
            let off = col * nlev;
            let o = resolve_orog_col(orography, col);
            O::from_f64(gppsimrx_col_f64(
                &simr_s[off..off + nlev],
                &geo_s[off..off + nlev],
                o,
                opts,
            ))
        };
        if should_parallelize(expected) {
            out.par_chunks_mut(64)
                .enumerate()
                .for_each(|(cidx, chunk)| {
                    let c0 = cidx * 64;
                    for (local, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_direct(c0 + local);
                    }
                });
        } else {
            for (col, dst) in out.iter_mut().enumerate() {
                *dst = eval_direct(col);
            }
        }
    } else {
        let plane = nlev * n_inner;
        let tile_cols = fullpos_core::runtime_config::strided_tile_cols().max(1);
        let eval_tile =
            |c0: usize, chunk: &mut [O], simr_tile: &mut [f64], geo_tile: &mut [f64]| {
                let tile_len = chunk.len();
                let mut pos = 0_usize;
                while pos < tile_len {
                    let col0 = c0 + pos;
                    let outer = col0 / n_inner;
                    let inner0 = col0 % n_inner;
                    let run = (n_inner - inner0).min(tile_len - pos);
                    let base = outer * plane + inner0;
                    for k in 0..nlev {
                        let row = base + k * n_inner;
                        for off in 0..run {
                            let local = pos + off;
                            simr_tile[local * nlev + k] = reflectivity.get_f64(row + off);
                            geo_tile[local * nlev + k] = geopotential.get_f64(row + off);
                        }
                    }
                    pos += run;
                }
                for (local, dst) in chunk.iter_mut().enumerate() {
                    let off = local * nlev;
                    let o = resolve_orog_col(orography, c0 + local);
                    *dst = O::from_f64(gppsimrx_col_f64(
                        &simr_tile[off..off + nlev],
                        &geo_tile[off..off + nlev],
                        o,
                        opts,
                    ));
                }
            };
        if should_parallelize(expected) {
            out.par_chunks_mut(tile_cols).enumerate().for_each_init(
                || {
                    (
                        vec![0.0_f64; tile_cols * nlev],
                        vec![0.0_f64; tile_cols * nlev],
                    )
                },
                |(simr_tile, geo_tile), (tidx, chunk)| {
                    eval_tile(tidx * tile_cols, chunk, simr_tile, geo_tile);
                },
            );
        } else {
            let mut simr_tile = vec![0.0_f64; tile_cols * nlev];
            let mut geo_tile = vec![0.0_f64; tile_cols * nlev];
            for (tidx, chunk) in out.chunks_mut(tile_cols).enumerate() {
                eval_tile(tidx * tile_cols, chunk, &mut simr_tile, &mut geo_tile);
            }
        }
    }
}

/// Compute column-wise simulated maximum radar reflectivity below height `max_height_m` above
/// surface orography (`OpenIFS CY50R1 GPPSIMRX` + `FPCORDYN` `SREX` positivity clamping).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sim_ref_max<T: ZeroAllocFloat>(
    reflectivity: &[T],
    geopotential: &[T],
    orography: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    options: SimRefMaxOptions,
) -> Result<Vec<T>> {
    let out_f32 = T::as_f32_slice(reflectivity).is_some();
    let res = diagnose_sim_ref_max_slices(
        FloatSliceIn::from_slice(reflectivity),
        FloatSliceIn::from_slice(geopotential),
        orography.map(FloatSliceIn::from_slice),
        n_outer,
        nlev,
        n_inner,
        out_f32,
        options,
    )?;
    Ok(res.into_typed::<T>())
}

/// Configurable microphysical and conversion constants for OpenIFS CY50R1 `GPPRS0D`
/// density-corrected simulated radar reflectivity (`pos.F90` / `gpprs0d.F90` / `yomclmicst.F90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimReflectivityConfig {
    /// Dry-air specific gas constant `[J kg-1 K-1]` (`YOMCST::RD`).
    pub rd: f64,
    /// Water-vapor specific gas constant `[J kg-1 K-1]` (`YOMCST::RV`).
    pub rv: f64,
    /// Triple-point temperature `[K]` (`YOMCST::RTT`).
    pub rtt: f64,
    /// Liquid-water density `[kg m-3]` (`ZRHOLW`, default `1000.0`).
    pub rho_liq: f64,
    /// Ice dielectric factor ratio `|K_i|^2 / |K_w|^2` (`ZEQICE`, default `0.224`).
    pub eq_ice: f64,
    /// Liquid-water mass fraction of melting graupel (`ZFRAC_WATER`, default `0.14`).
    pub graupel_water_frac: f64,
    /// Fixed pristine ice crystal number concentration `[m-3]` (default `800.0`).
    pub ice_conc_fixed: f64,
    /// Rain intercept parameter `C_r` (`RXCCR`, default `8.0e6`).
    pub rain_c0: f64,
    /// Rain concentration slope exponent `x_r` (`ZXR`, default `-1.0`).
    pub rain_exp_x: f64,
    /// Rain mass-diameter exponent `b_r` (`RXBR`, default `3.0`).
    pub rain_b: f64,
    /// Rain generalized-gamma shape `alpha_r` (`RXALPHAR`, default `1.0`).
    pub rain_alpha: f64,
    /// Rain generalized-gamma `nu_r` (`RXNUR`, default `1.0`).
    pub rain_nu: f64,
    /// Ice mass-diameter prefactor `a_i` (`RXAI`, default `0.82`).
    pub ice_a: f64,
    /// Ice mass-diameter exponent `b_i` (`RXBI`, default `2.5`).
    pub ice_b: f64,
    /// Ice generalized-gamma shape `alpha_i` (`RXALPHAI`, default `3.0`).
    pub ice_alpha: f64,
    /// Ice generalized-gamma `nu_i` (`RXNUI`, default `3.0`).
    pub ice_nu: f64,
    /// Snow mass-diameter prefactor `a_s` (`RXAS`, default `0.02`).
    pub snow_a: f64,
    /// Snow mass-diameter exponent `b_s` (`RXBS`, default `1.9`).
    pub snow_b: f64,
    /// Snow intercept parameter `C_s` (`RXCCS`, default `5.0`).
    pub snow_c0: f64,
    /// Snow concentration slope exponent `x_s` (`RXCXS`, default `1.0`).
    pub snow_cx: f64,
    /// Snow generalized-gamma shape `alpha_s` (`RXALPHAS`, default `1.0`).
    pub snow_alpha: f64,
    /// Snow generalized-gamma `nu_s` (`RXNUS`, default `1.0`).
    pub snow_nu: f64,
    /// Graupel mass-diameter prefactor `a_g` (`RXAG`, default `19.6`).
    pub graupel_a: f64,
    /// Graupel mass-diameter exponent `b_g` (`RXBG`, default `2.8`).
    pub graupel_b: f64,
    /// Graupel intercept parameter `C_g` (`RXCCG`, default `5.0e5`).
    pub graupel_c0: f64,
    /// Graupel concentration slope exponent `x_g` (`RXCXG`, default `-0.5`).
    pub graupel_cx: f64,
    /// Graupel generalized-gamma shape `alpha_g` (`RXALPHAG`, default `1.0`).
    pub graupel_alpha: f64,
    /// Graupel generalized-gamma `nu_g` (`RXNUG`, default `1.0`).
    pub graupel_nu: f64,
    /// Minimum rain density mixing mass `[kg m-3]` (`RXRTMIN(3)`, default `1.0e-10`).
    pub q_min_rain: f64,
    /// Minimum ice density mixing mass `[kg m-3]` (`RXRTMIN(4)`, default `1.0e-10`).
    pub q_min_ice: f64,
    /// Minimum snow density mixing mass `[kg m-3]` (`RXRTMIN(5)`, default `1.0e-15`).
    pub q_min_snow: f64,
    /// Minimum graupel density mixing mass `[kg m-3]` (`RXRTMIN(6)`, default `1.0e-15`).
    pub q_min_graupel: f64,
    /// Slope overflow guard `ZTRESH` (default `1.0e120`).
    pub lambda_thresh: f64,
    /// Z-to-rain-rate prefactor (`0.005` in `(0.005 * 1e18 * ZREFL)^0.625`).
    pub mmh_scale: f64,
    /// Z-to-rain-rate exponent (`0.625`).
    pub mmh_exp: f64,
    /// Floor for reflectivity factor `[m6 m-3]` before `10 * log10` (`1.0e-18` -> `0.0 dBZ`).
    pub dbz_floor_refl: f64,
    /// Unit conversion factor from `m6 m-3` to `mm6 m-3` (`1.0e18`).
    pub ze_scale_mm6: f64,
}

impl Default for SimReflectivityConfig {
    fn default() -> Self {
        Self {
            rd: RD,
            rv: RV,
            rtt: RTT,
            rho_liq: 1000.0,
            eq_ice: 0.224,
            graupel_water_frac: 0.14,
            ice_conc_fixed: 800.0,
            rain_c0: 8.0e6,
            rain_exp_x: -1.0,
            rain_b: 3.0,
            rain_alpha: 1.0,
            rain_nu: 1.0,
            ice_a: 0.82,
            ice_b: 2.5,
            ice_alpha: 3.0,
            ice_nu: 3.0,
            snow_a: 0.02,
            snow_b: 1.9,
            snow_c0: 5.0,
            snow_cx: 1.0,
            snow_alpha: 1.0,
            snow_nu: 1.0,
            graupel_a: 19.6,
            graupel_b: 2.8,
            graupel_c0: 5.0e5,
            graupel_cx: -0.5,
            graupel_alpha: 1.0,
            graupel_nu: 1.0,
            q_min_rain: 1.0e-10,
            q_min_ice: 1.0e-10,
            q_min_snow: 1.0e-15,
            q_min_graupel: 1.0e-15,
            lambda_thresh: 1.0e120,
            mmh_scale: 0.005,
            mmh_exp: 0.625,
            dbz_floor_refl: 1.0e-18,
            ze_scale_mm6: 1.0e18,
        }
    }
}

impl SimReflectivityConfig {
    /// Validate all physical and microphysical constants.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("rd", self.rd),
            ("rv", self.rv),
            ("rtt", self.rtt),
            ("rho_liq", self.rho_liq),
            ("ice_conc_fixed", self.ice_conc_fixed),
            ("rain_c0", self.rain_c0),
            ("rain_b", self.rain_b),
            ("rain_alpha", self.rain_alpha),
            ("rain_nu", self.rain_nu),
            ("ice_a", self.ice_a),
            ("ice_b", self.ice_b),
            ("ice_alpha", self.ice_alpha),
            ("ice_nu", self.ice_nu),
            ("snow_a", self.snow_a),
            ("snow_b", self.snow_b),
            ("snow_c0", self.snow_c0),
            ("snow_alpha", self.snow_alpha),
            ("snow_nu", self.snow_nu),
            ("graupel_a", self.graupel_a),
            ("graupel_b", self.graupel_b),
            ("graupel_c0", self.graupel_c0),
            ("graupel_alpha", self.graupel_alpha),
            ("graupel_nu", self.graupel_nu),
            ("lambda_thresh", self.lambda_thresh),
            ("mmh_scale", self.mmh_scale),
            ("mmh_exp", self.mmh_exp),
            ("dbz_floor_refl", self.dbz_floor_refl),
            ("ze_scale_mm6", self.ze_scale_mm6),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "SimReflectivityConfig.{name} must be finite and positive, got {v}"
                )));
            }
        }
        for (name, v) in [
            ("eq_ice", self.eq_ice),
            ("q_min_rain", self.q_min_rain),
            ("q_min_ice", self.q_min_ice),
            ("q_min_snow", self.q_min_snow),
            ("q_min_graupel", self.q_min_graupel),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "SimReflectivityConfig.{name} must be finite and non-negative, got {v}"
                )));
            }
        }
        for (name, v) in [
            ("rain_exp_x", self.rain_exp_x),
            ("snow_cx", self.snow_cx),
            ("graupel_cx", self.graupel_cx),
        ] {
            if !v.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "SimReflectivityConfig.{name} must be finite, got {v}"
                )));
            }
        }
        if !self.graupel_water_frac.is_finite()
            || self.graupel_water_frac < 0.0
            || self.graupel_water_frac > 1.0
        {
            return Err(FullposError::InvalidArgument(format!(
                "SimReflectivityConfig.graupel_water_frac must be in [0, 1], got {}",
                self.graupel_water_frac
            )));
        }
        if (self.rain_exp_x - self.rain_b).abs() <= 1.0e-12 {
            return Err(FullposError::InvalidArgument(
                "rain_exp_x must differ from rain_b".to_string(),
            ));
        }
        if (self.snow_cx - self.snow_b).abs() <= 1.0e-12 {
            return Err(FullposError::InvalidArgument(
                "snow_cx must differ from snow_b".to_string(),
            ));
        }
        if (self.graupel_cx - self.graupel_b).abs() <= 1.0e-12 {
            return Err(FullposError::InvalidArgument(
                "graupel_cx must differ from graupel_b".to_string(),
            ));
        }
        Ok(())
    }
}

fn gamma_f64(z: f64) -> f64 {
    const G: f64 = 7.0;
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return std::f64::consts::PI / ((std::f64::consts::PI * z).sin() * gamma_f64(1.0 - z));
    }
    let zm1 = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + G + 0.5;
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(zm1 + 0.5) * (-t).exp() * x
}

#[inline]
fn momg_f64(alpha: f64, nu: f64, p: f64) -> f64 {
    gamma_f64(nu + p / alpha) / gamma_f64(nu)
}

struct PreparedSimRefl {
    cfg: SimReflectivityConfig,
    rxlbexr: f64,
    ln_rxlbr: f64,
    rain_z_exp: f64,
    rain_coeff: f64,
    rxlbexi: f64,
    ln_rxlbi: f64,
    inv_ice_conc: f64,
    ice_z_exp: f64,
    ice_coeff: f64,
    rxlbexs: f64,
    ln_rxlbs: f64,
    snow_z_exp: f64,
    snow_coeff: f64,
    rxlbexg: f64,
    ln_rxlbg: f64,
    graupel_z_exp: f64,
    graupel_coeff_ice: f64,
    graupel_coeff_wat: f64,
    ln_lambda_thresh: f64,
    mmh_ze_scale: f64,
    floor_dbz: f64,
    dbz_ln_scale: f64,
}

impl PreparedSimRefl {
    fn new(cfg: SimReflectivityConfig) -> Result<Self> {
        cfg.validate()?;
        let pi = std::f64::consts::PI;
        let rxar = (pi / 6.0) * cfg.rho_liq;
        let rxlbexr = 1.0 / (cfg.rain_exp_x - cfg.rain_b);
        let rxlbr =
            (rxar * cfg.rain_c0 * momg_f64(cfg.rain_alpha, cfg.rain_nu, cfg.rain_b)).powf(-rxlbexr);
        let momg_r6 = momg_f64(cfg.rain_alpha, cfg.rain_nu, 6.0);

        let rxlbexi = 1.0 / (-cfg.ice_b);
        let rxlbi = (cfg.ice_a * momg_f64(cfg.ice_alpha, cfg.ice_nu, cfg.ice_b)).powf(-rxlbexi);
        let zdmelt_i = ((6.0 * cfg.ice_a) / (pi * cfg.rho_liq)).powi(2);
        let zexp_i = 2.0 * cfg.ice_b;
        let momg_i = momg_f64(cfg.ice_alpha, cfg.ice_nu, zexp_i);

        let rxlbexs = 1.0 / (cfg.snow_cx - cfg.snow_b);
        let rxlbs = (cfg.snow_a * cfg.snow_c0 * momg_f64(cfg.snow_alpha, cfg.snow_nu, cfg.snow_b))
            .powf(-rxlbexs);
        let zdmelt_s = ((6.0 * cfg.snow_a) / (pi * cfg.rho_liq)).powi(2);
        let zexp_s = 2.0 * cfg.snow_b;
        let momg_s = momg_f64(cfg.snow_alpha, cfg.snow_nu, zexp_s);

        let rxlbexg = 1.0 / (cfg.graupel_cx - cfg.graupel_b);
        let rxlbg = (cfg.graupel_a
            * cfg.graupel_c0
            * momg_f64(cfg.graupel_alpha, cfg.graupel_nu, cfg.graupel_b))
        .powf(-rxlbexg);
        let zdmelt_g = ((6.0 * cfg.graupel_a) / (pi * cfg.rho_liq)).powi(2);
        let zeqwat = 1.0 / ((1.0 - cfg.graupel_water_frac) * 0.92 + cfg.graupel_water_frac).powi(2);
        let zexp_g = 2.0 * cfg.graupel_b;
        let momg_g = momg_f64(cfg.graupel_alpha, cfg.graupel_nu, zexp_g);

        Ok(Self {
            rxlbexr,
            ln_rxlbr: rxlbr.ln(),
            rain_z_exp: cfg.rain_exp_x - 6.0,
            rain_coeff: cfg.rain_c0 * momg_r6,
            rxlbexi,
            ln_rxlbi: rxlbi.ln(),
            inv_ice_conc: 1.0 / cfg.ice_conc_fixed,
            ice_z_exp: -zexp_i,
            ice_coeff: cfg.eq_ice * zdmelt_i * cfg.ice_conc_fixed * momg_i,
            rxlbexs,
            ln_rxlbs: rxlbs.ln(),
            snow_z_exp: cfg.snow_cx - zexp_s,
            snow_coeff: cfg.eq_ice * zdmelt_s * cfg.snow_c0 * momg_s,
            rxlbexg,
            ln_rxlbg: rxlbg.ln(),
            graupel_z_exp: cfg.graupel_cx - zexp_g,
            graupel_coeff_ice: zdmelt_g * cfg.eq_ice * cfg.graupel_c0 * momg_g,
            graupel_coeff_wat: zdmelt_g * zeqwat * cfg.graupel_c0 * momg_g,
            ln_lambda_thresh: cfg.lambda_thresh.ln(),
            mmh_ze_scale: cfg.mmh_scale * cfg.ze_scale_mm6,
            floor_dbz: 10.0 * (cfg.ze_scale_mm6 * cfg.dbz_floor_refl).log10(),
            dbz_ln_scale: 10.0 / core::f64::consts::LN_10,
            cfg,
        })
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_point(
        &self,
        t: f64,
        p: f64,
        q: f64,
        ql: f64,
        qr: f64,
        qi: f64,
        qs: f64,
        qg: f64,
        r_moist_opt: Option<f64>,
        compute_mmh: bool,
        compute_dbz: bool,
    ) -> (f64, f64) {
        let c = &self.cfg;
        if !(t.is_finite()
            && p.is_finite()
            && q.is_finite()
            && ql.is_finite()
            && qr.is_finite()
            && qi.is_finite()
            && qs.is_finite()
            && qg.is_finite())
        {
            return (f64::NAN, f64::NAN);
        }
        let r_moist = match r_moist_opt {
            Some(rm) => {
                if !rm.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                rm
            }
            None => c.rd + (c.rv - c.rd) * q - c.rd * (ql + qr + qi + qs + qg),
        };
        if t <= 0.0 || p < 0.0 || r_moist <= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        // Zero/non-positive hydrometeors guarantee zrefl == 0 because q_min_* >= 0 and rho >= 0.
        if qr <= 0.0 && qi <= 0.0 && qs <= 0.0 && qg <= 0.0 {
            return (0.0, self.floor_dbz);
        }

        let rho = p / (r_moist * t);
        let zrclr = qr * rho;
        let zrcli = qi * rho;
        let zrcls = qs * rho;
        let zrclg = qg * rho;

        let mut zrefl = 0.0_f64;
        if zrclr > c.q_min_rain {
            let ln_zlbda = self.ln_rxlbr + self.rxlbexr * fast_ln_f64(zrclr);
            if ln_zlbda < self.ln_lambda_thresh {
                zrefl += self.rain_coeff * fast_exp_f64(self.rain_z_exp * ln_zlbda);
            }
        }
        if zrcli > c.q_min_ice {
            let ln_zlbda = self.ln_rxlbi + self.rxlbexi * fast_ln_f64(zrcli * self.inv_ice_conc);
            if ln_zlbda < self.ln_lambda_thresh {
                zrefl += self.ice_coeff * fast_exp_f64(self.ice_z_exp * ln_zlbda);
            }
        }
        if zrcls > c.q_min_snow {
            let ln_zlbda = self.ln_rxlbs + self.rxlbexs * fast_ln_f64(zrcls);
            if ln_zlbda < self.ln_lambda_thresh {
                zrefl += self.snow_coeff * fast_exp_f64(self.snow_z_exp * ln_zlbda);
            }
        }
        if zrclg > c.q_min_graupel {
            let ln_zlbda = self.ln_rxlbg + self.rxlbexg * fast_ln_f64(zrclg);
            if ln_zlbda < self.ln_lambda_thresh {
                let coeff = if t >= c.rtt {
                    self.graupel_coeff_wat
                } else {
                    self.graupel_coeff_ice
                };
                zrefl += coeff * fast_exp_f64(self.graupel_z_exp * ln_zlbda);
            }
        }

        if zrefl <= 0.0 {
            return (0.0, self.floor_dbz);
        }
        let mmh = if compute_mmh {
            fast_exp_f64(c.mmh_exp * fast_ln_f64(self.mmh_ze_scale * zrefl))
        } else {
            0.0
        };
        let dbz = if compute_dbz {
            if zrefl <= c.dbz_floor_refl {
                self.floor_dbz
            } else {
                self.dbz_ln_scale * fast_ln_f64(c.ze_scale_mm6 * zrefl)
            }
        } else {
            0.0
        };
        (mmh, dbz)
    }
}

fn validate_sim_refl_lengths(
    n: usize,
    pressure_len: usize,
    opt_lens: [(&str, Option<usize>); 7],
) -> Result<()> {
    if pressure_len != n {
        return Err(FullposError::dim_mismatch(
            format!("pressure length {n}"),
            format!("{pressure_len}"),
        ));
    }
    for (name, opt_len) in opt_lens {
        if let Some(len) = opt_len {
            if len != n {
                return Err(FullposError::dim_mismatch(
                    format!("{name} length {n}"),
                    format!("{len}"),
                ));
            }
        }
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_sim_refl_chunk<T: ZeroAllocFloat>(
    prep: &PreparedSimRefl,
    t: &[T],
    p: &[T],
    q: Option<&[T]>,
    ql: Option<&[T]>,
    qr: Option<&[T]>,
    qi: Option<&[T]>,
    qs: Option<&[T]>,
    qg: Option<&[T]>,
    rm: Option<&[T]>,
    base: usize,
    mut mmh_out: Option<&mut [T]>,
    mut dbz_out: Option<&mut [T]>,
    compute_mmh: bool,
    compute_dbz: bool,
) {
    let len = mmh_out
        .as_ref()
        .map_or_else(|| dbz_out.as_ref().map_or(0, |d| d.len()), |m| m.len());
    let t_c = &t[base..base + len];
    let p_c = &p[base..base + len];
    let q_c = q.map(|s| &s[base..base + len]);
    let ql_c = ql.map(|s| &s[base..base + len]);
    let qr_c = qr.map(|s| &s[base..base + len]);
    let qi_c = qi.map(|s| &s[base..base + len]);
    let qs_c = qs.map(|s| &s[base..base + len]);
    let qg_c = qg.map(|s| &s[base..base + len]);
    let rm_c = rm.map(|s| &s[base..base + len]);
    for i in 0..len {
        let (m, d) = prep.eval_point(
            t_c[i].to_f64(),
            p_c[i].to_f64(),
            q_c.map_or(0.0, |s| s[i].to_f64()),
            ql_c.map_or(0.0, |s| s[i].to_f64()),
            qr_c.map_or(0.0, |s| s[i].to_f64()),
            qi_c.map_or(0.0, |s| s[i].to_f64()),
            qs_c.map_or(0.0, |s| s[i].to_f64()),
            qg_c.map_or(0.0, |s| s[i].to_f64()),
            rm_c.map(|s| s[i].to_f64()),
            compute_mmh,
            compute_dbz,
        );
        if let Some(ref mut mc) = mmh_out {
            mc[i] = T::from_f64(m);
        }
        if let Some(ref mut dc) = dbz_out {
            dc[i] = T::from_f64(d);
        }
    }
}

/// Compute OpenIFS CY50R1 `GPPRS0D` density-corrected simulated radar reflectivities
/// in `mm/h` and/or `dBZ`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_simulated_reflectivity<T: ZeroAllocFloat>(
    temperature: &[T],
    pressure: &[T],
    specific_humidity: Option<&[T]>,
    cloud_liquid: Option<&[T]>,
    rain: Option<&[T]>,
    cloud_ice: Option<&[T]>,
    snow: Option<&[T]>,
    graupel: Option<&[T]>,
    r_moist: Option<&[T]>,
    compute_mmh: bool,
    compute_dbz: bool,
    config: SimReflectivityConfig,
) -> Result<(Option<Vec<T>>, Option<Vec<T>>)> {
    const CHUNK: usize = 16_384;
    let n = temperature.len();
    validate_sim_refl_lengths(
        n,
        pressure.len(),
        [
            ("specific_humidity", specific_humidity.map(<[T]>::len)),
            ("cloud_liquid", cloud_liquid.map(<[T]>::len)),
            ("rain", rain.map(<[T]>::len)),
            ("cloud_ice", cloud_ice.map(<[T]>::len)),
            ("snow", snow.map(<[T]>::len)),
            ("graupel", graupel.map(<[T]>::len)),
            ("r_moist", r_moist.map(<[T]>::len)),
        ],
    )?;
    let prep = PreparedSimRefl::new(config)?;
    let mut mmh_out = compute_mmh.then(|| vec![T::zero(); n]);
    let mut dbz_out = compute_dbz.then(|| vec![T::zero(); n]);
    if should_parallelize(n) {
        match (mmh_out.as_deref_mut(), dbz_out.as_deref_mut()) {
            (Some(m_vec), Some(d_vec)) => {
                m_vec
                    .par_chunks_mut(CHUNK)
                    .zip(d_vec.par_chunks_mut(CHUNK))
                    .enumerate()
                    .for_each(|(c, (mc, dc))| {
                        eval_sim_refl_chunk(
                            &prep,
                            temperature,
                            pressure,
                            specific_humidity,
                            cloud_liquid,
                            rain,
                            cloud_ice,
                            snow,
                            graupel,
                            r_moist,
                            c * CHUNK,
                            Some(mc),
                            Some(dc),
                            true,
                            true,
                        );
                    });
            }
            (Some(m_vec), None) => {
                m_vec.par_chunks_mut(CHUNK).enumerate().for_each(|(c, mc)| {
                    eval_sim_refl_chunk(
                        &prep,
                        temperature,
                        pressure,
                        specific_humidity,
                        cloud_liquid,
                        rain,
                        cloud_ice,
                        snow,
                        graupel,
                        r_moist,
                        c * CHUNK,
                        Some(mc),
                        None,
                        true,
                        false,
                    );
                });
            }
            (None, Some(d_vec)) => {
                d_vec.par_chunks_mut(CHUNK).enumerate().for_each(|(c, dc)| {
                    eval_sim_refl_chunk(
                        &prep,
                        temperature,
                        pressure,
                        specific_humidity,
                        cloud_liquid,
                        rain,
                        cloud_ice,
                        snow,
                        graupel,
                        r_moist,
                        c * CHUNK,
                        None,
                        Some(dc),
                        false,
                        true,
                    );
                });
            }
            (None, None) => {}
        }
    } else if compute_mmh || compute_dbz {
        eval_sim_refl_chunk(
            &prep,
            temperature,
            pressure,
            specific_humidity,
            cloud_liquid,
            rain,
            cloud_ice,
            snow,
            graupel,
            r_moist,
            0,
            mmh_out.as_deref_mut(),
            dbz_out.as_deref_mut(),
            compute_mmh,
            compute_dbz,
        );
    }
    Ok((mmh_out, dbz_out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermo_helpers_propagate_nan_and_preserve_finite_parity() {
        let nan = f64::NAN;
        assert!(foealfa(nan).is_nan());
        assert!(saturation_vapor_pressure(nan, false).is_nan());
        assert!(saturation_vapor_pressure(nan, true).is_nan());

        assert!(saturation_specific_humidity(nan, 101_325.0, false).is_nan());
        assert!(saturation_specific_humidity(288.0, nan, true).is_nan());
        assert_eq!(saturation_specific_humidity(288.0, 0.0, false), 0.0);

        assert!(relative_humidity_from_q(nan, 0.008, 101_325.0, false).is_nan());
        assert!(relative_humidity_from_q(288.0, nan, 101_325.0, false).is_nan());
        assert!(relative_humidity_from_q(288.0, 0.008, nan, true).is_nan());

        assert!(specific_humidity_from_rh(nan, 0.5, 101_325.0, false).is_nan());
        assert!(specific_humidity_from_rh(288.0, nan, 101_325.0, false).is_nan());
        assert!(specific_humidity_from_rh(288.0, 0.5, nan, false).is_nan());
        assert_eq!(specific_humidity_from_rh(288.0, 0.0, 101_325.0, false), 0.0);

        // Finite OpenIFS fcttre/GPRH round-trip check
        let es_w = saturation_vapor_pressure(288.15, true);
        let es_w_ref = 611.21 * (17.502 * (288.15 - RTT) / (288.15 - 32.19)).exp();
        let es_m = saturation_vapor_pressure(260.0, false);
        assert!((es_w - es_w_ref).abs() < 1.0e-11 * es_w_ref);
        assert!(es_m < saturation_vapor_pressure(260.0, true));
        let q = specific_humidity_from_rh(288.15, 0.65, 101_325.0, false);
        let rh = relative_humidity_from_q(288.15, q, 101_325.0, false);
        assert!((rh - 0.65).abs() < 1.0e-13);
    }

    #[test]
    fn correct_surface_orography_propagates_non_finite_inputs() {
        let nan = f64::NAN;
        for clip_humidity in [true, false] {
            let opts = OrographyCorrectionOptions {
                clip_humidity,
                ..Default::default()
            };
            let res = correct_surface_orography(
                &[nan, 0.0, 0.0, 0.0, 0.0, 0.0],
                &[1000.0, nan, 1000.0, 1000.0, 1000.0, 1000.0],
                Some(&[101_325.0, 101_325.0, nan, 101_325.0, 101_325.0, 101_325.0]),
                Some(&[288.15, 288.15, 288.15, nan, 288.15, 288.15]),
                Some(&[290.0, 290.0, 290.0, 290.0, nan, 290.0]),
                Some(&[0.008; 6]),
                None,
                opts,
            )
            .unwrap();
            let sp = res.sp.unwrap();
            let t2m = res.t2m.unwrap();
            let ts = res.ts.unwrap();
            let q2m = res.q2m.unwrap();
            for idx in [0, 1] {
                assert!(sp[idx].is_nan());
                assert!(t2m[idx].is_nan());
                assert!(ts[idx].is_nan());
                assert!(q2m[idx].is_nan());
            }
            // Non-finite sp (idx=2) and non-finite t2m (idx=3) propagate NaN to q2m
            assert!(sp[2].is_nan() && q2m[2].is_nan());
            assert!(t2m[3].is_nan() && sp[3].is_nan() && q2m[3].is_nan());
            // Non-finite ts alone does not corrupt independent t2m/sp/q2m when t2m is finite
            assert!(ts[4].is_nan() && t2m[4].is_finite() && q2m[4].is_finite());
            // All-finite point (idx=5)
            assert!(sp[5].is_finite() && q2m[5].is_finite());

            // Non-finite ts with t2m=None propagates NaN to sp and q2m; non-finite rh2m propagates NaN to q2m
            let res_ts_rh = correct_surface_orography(
                &[0.0, 0.0],
                &[1000.0, 1000.0],
                Some(&[101_325.0, 101_325.0]),
                None,
                Some(&[nan, 290.0]),
                Some(&[0.008, 0.008]),
                Some(&[0.6, nan]),
                opts,
            )
            .unwrap();
            assert!(res_ts_rh.sp.as_ref().unwrap()[0].is_nan());
            assert!(res_ts_rh.q2m.as_ref().unwrap()[0].is_nan());
            assert!(res_ts_rh.rh2m.as_ref().unwrap()[1].is_nan());
            assert!(res_ts_rh.q2m.as_ref().unwrap()[1].is_nan());
        }
    }

    #[test]
    fn diagnose_surface_achmt_propagates_all_ten_non_finite_inputs() {
        let base = [
            288.0, 0.006, 5.0, 2.0, 290.0, 0.01, 0.01, 0.001, 10.0, 101_325.0,
        ];
        for bad_col in 0..10 {
            let mut inputs = [[0.0_f64; 1]; 10];
            for k in 0..10 {
                inputs[k][0] = if k == bad_col { f64::NAN } else { base[k] };
            }
            let out = diagnose_surface_achmt(
                &inputs[0],
                &inputs[1],
                &inputs[2],
                &inputs[3],
                &inputs[4],
                &inputs[5],
                &inputs[6],
                &inputs[7],
                Some(&inputs[8]),
                Some(&inputs[9]),
                AchmtOptions::default(),
            )
            .unwrap();
            assert!(out.t2m[0].is_nan(), "bad_col={bad_col}");
            assert!(out.q2m[0].is_nan(), "bad_col={bad_col}");
            assert!(out.rh2m[0].is_nan(), "bad_col={bad_col}");
            assert!(out.u10m[0].is_nan(), "bad_col={bad_col}");
            assert!(out.v10m[0].is_nan(), "bad_col={bad_col}");
            assert!(out.wind_speed_10m[0].is_nan(), "bad_col={bad_col}");
        }
    }

    #[test]
    fn snow_clip_honors_sea_val_min_val_and_fphor12_propagates_nan() {
        let vals = [0.2_f64, 0.2, -0.5];
        let lsm = [1.0_f64, 0.0, 1.0];
        let out = clip_physical_field(
            &vals,
            PhysicalFieldKind::Snow,
            ClipFieldOptions {
                lsm: Some(&lsm),
                sea_val: Some(5.0),
                min_val: Some(1.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert!((out[0] - 1.0).abs() < 1e-14);
        assert!((out[1] - 5.0).abs() < 1e-14);
        assert!((out[2] - 1.0).abs() < 1e-14);

        // With surface_temperature (KORR=2), sea_val/min_val are explicitly rejected
        let ts = [270.0_f64; 3];
        assert!(clip_physical_field(
            &vals,
            PhysicalFieldKind::Snow,
            ClipFieldOptions {
                lsm: Some(&lsm),
                surface_temperature: Some(&ts),
                sea_val: Some(5.0),
                ..Default::default()
            },
        )
        .is_err());

        // NaN in lsm, psea (ts), or ptt must propagate as NaN rather than collapsing via sign()
        let snow_nan_ts = clip_physical_field(
            &[0.5_f64, 0.5, 0.5],
            PhysicalFieldKind::Snow,
            ClipFieldOptions {
                lsm: Some(&[f64::NAN, 1.0, 1.0]),
                surface_temperature: Some(&[265.0, f64::NAN, 265.0]),
                threshold: Some(273.16),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(snow_nan_ts[0].is_nan());
        assert!(snow_nan_ts[1].is_nan());
        assert!((snow_nan_ts[2] - 0.5).abs() < 1e-14);

        let fphor_nan_ptt = fphor12_clip(
            &[0.5_f64, 0.5],
            Fphor12Mode::SnowTempThreshold,
            Some(&[1.0, 1.0]),
            Some(&[265.0, 265.0]),
            None,
            None,
            None,
            Some(&[f64::NAN, 273.16]),
            1.0,
            0.0,
            0.0,
            f64::INFINITY,
            1.0,
            RTT,
        )
        .unwrap();
        assert!(fphor_nan_ptt[0].is_nan());
        assert!((fphor_nan_ptt[1] - 0.5).abs() < 1e-14);
    }
}

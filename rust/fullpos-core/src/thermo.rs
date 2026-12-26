//! Scalar ECMWF OpenIFS CY49R1 moist thermodynamic primitives (`fcttre.func.h` & `fcttrm.func.h`).
//!
//! Shared foundation across `fullpos-vertical` and `fullpos-physics` with zero code duplication.

use crate::constants::RTT;
pub use crate::constants::{ES_TRIPLE_POINT, R3IES, R3LES, R4IES, R4LES, RTICE_OFFSET};
use crate::fast_math::{fast_exp_f64, fast_exp_f64x4, fast_ln_f64, fast_ln_f64x4};
use crate::thermo_constants::{
    default_custom_thermo, CustomThermo, DefaultThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::Result;

const RTWAT: f64 = RTT;
const RTICE: f64 = RTT - RTICE_OFFSET;
const RTWAT_RTICE_R: f64 = 1.0 / (RTWAT - RTICE);

/// Clamp `x` from below at `lo` while strictly propagating `NaN` (unlike `f64::max`).
#[inline(always)]
pub fn clamp_min_nan(x: f64, lo: f64) -> f64 {
    if x <= lo {
        lo
    } else {
        x
    }
}

/// Clamp `x` from above at `hi` while strictly propagating `NaN` (unlike `f64::min`).
#[inline(always)]
pub fn clamp_max_nan(x: f64, hi: f64) -> f64 {
    if x >= hi {
        hi
    } else {
        x
    }
}

/// Clamp `x` to `[lo, hi]` while strictly propagating `NaN` (unlike `f64::clamp`).
#[inline(always)]
pub fn clamp_nan(x: f64, lo: f64, hi: f64) -> f64 {
    if lo.is_nan() || hi.is_nan() {
        return f64::NAN;
    }
    clamp_max_nan(clamp_min_nan(x, lo), hi)
}

/// Return the minimum of `a` and `b` while strictly propagating `NaN` if either operand is `NaN`.
#[inline(always)]
pub fn min_nan(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else if a >= b {
        b
    } else {
        f64::NAN
    }
}

/// Return the maximum of `a` and `b` while strictly propagating `NaN` if either operand is `NaN`.
#[inline(always)]
pub fn max_nan(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else if a <= b {
        b
    } else {
        f64::NAN
    }
}

/// Compute ECMWF liquid-phase fraction `FOEALFA(T)` for arbitrary `rtwat`, `rtice_offset`,
/// and precomputed `inv_span = 1.0 / rtice_offset`.
#[inline(always)]
pub fn foealfa_with_span(temperature: f64, rtwat: f64, rtice_offset: f64, inv_span: f64) -> f64 {
    let rtice = rtwat - rtice_offset;
    let clamped = clamp_nan(temperature, rtice, rtwat);
    let x = (clamped - rtice) * inv_span;
    clamp_max_nan(x * x, 1.0)
}

#[inline(always)]
fn foealfa_fraction(temperature: f64, rtwat: f64, inv_span: f64) -> f64 {
    foealfa_with_span(temperature, rtwat, RTICE_OFFSET, inv_span)
}

/// Compute ECMWF liquid-phase fraction `FOEALFA(T)` parameterized by triple-point `rtwat`.
#[inline]
pub fn foealfa_with_tref(temperature: f64, rtwat: f64) -> f64 {
    foealfa_fraction(temperature, rtwat, RTWAT_RTICE_R)
}

/// ECMWF liquid-phase fraction `FOEALFA(T)` (`fcttre.func.h`, `RTWAT = RTT`, `RTICE = RTT - 23 K`).
#[inline]
pub fn foealfa(temperature: f64) -> f64 {
    foealfa_with_tref(temperature, RTT)
}

/// ECMWF liquid-phase fraction `FOEALFA(T)` with custom [`ThermodynamicConstants`].
#[inline]
pub fn foealfa_with_constants(temperature: f64, constants: &ThermodynamicConstants) -> f64 {
    if constants.rtice_offset == RTICE_OFFSET {
        foealfa_with_tref(temperature, constants.t_ref)
    } else {
        foealfa_with_span(
            temperature,
            constants.t_ref,
            constants.rtice_offset,
            1.0 / constants.rtice_offset,
        )
    }
}

/// ECMWF mixed water/ice (`water_only = false`) or liquid-only (`water_only = true`)
/// saturation vapor pressure kernel (`FOEEWM` / `e_s`) with configurable Tetens coefficients.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn saturation_vapor_pressure_tetens(
    temperature: f64,
    t_ref: f64,
    scale: f64,
    water_only: bool,
    r3les: f64,
    r4les: f64,
    r3ies: f64,
    r4ies: f64,
    rtice_offset: f64,
    inv_rtice_span: f64,
) -> f64 {
    if water_only {
        let t = clamp_min_nan(temperature, r4les + 1.0);
        return scale * fast_exp_f64(r3les * (t - t_ref) / (t - r4les));
    }
    let t = clamp_min_nan(temperature, max_nan(r4les, r4ies) + 1.0);
    let alpha = foealfa_with_span(t, t_ref, rtice_offset, inv_rtice_span);
    if alpha >= 1.0 {
        scale * fast_exp_f64(r3les * (t - t_ref) / (t - r4les))
    } else if alpha <= 0.0 {
        scale * fast_exp_f64(r3ies * (t - t_ref) / (t - r4ies))
    } else if alpha.is_nan() {
        f64::NAN
    } else {
        let ew = fast_exp_f64(r3les * (t - t_ref) / (t - r4les));
        let ei = fast_exp_f64(r3ies * (t - t_ref) / (t - r4ies));
        scale * (alpha * ew + (1.0 - alpha) * ei)
    }
}

/// ECMWF mixed water/ice (`water_only = false`) or liquid-only (`water_only = true`)
/// saturation vapor pressure kernel (`FOEEWM` / `e_s`) parameterized by `t_ref` and pre-factor `scale`.
#[inline(always)]
pub fn saturation_vapor_pressure_scaled(
    temperature: f64,
    t_ref: f64,
    scale: f64,
    water_only: bool,
) -> f64 {
    saturation_vapor_pressure_tetens(
        temperature,
        t_ref,
        scale,
        water_only,
        R3LES,
        R4LES,
        R3IES,
        R4IES,
        RTICE_OFFSET,
        1.0 / RTICE_OFFSET,
    )
}

/// ECMWF saturation vapor pressure `e_s(T)` \[Pa\] (`(RETV + 1) * FOEEWM(T)` / `FOEEWMO(T)`).
///
/// - `water_only = false`: mixed water/ice phase (`FOEEWM`, default in OpenIFS `GPRH`).
/// - `water_only = true`: WMO liquid-water-only (`FOEEWMO`, `LDWMORH = .TRUE.`).
#[inline]
pub fn saturation_vapor_pressure(temperature: f64, water_only: bool) -> f64 {
    saturation_vapor_pressure_scaled(temperature, RTT, ES_TRIPLE_POINT, water_only)
}

/// ECMWF saturation vapor pressure `e_s(T)` \[Pa\] with custom [`ThermodynamicConstants`].
#[inline]
pub fn saturation_vapor_pressure_with_constants(
    temperature: f64,
    water_only: bool,
    constants: &ThermodynamicConstants,
) -> f64 {
    saturation_vapor_pressure_tetens(
        temperature,
        constants.t_ref,
        constants.es_triple_point,
        water_only,
        constants.r3les,
        constants.r4les,
        constants.r3ies,
        constants.r4ies,
        constants.rtice_offset,
        1.0 / constants.rtice_offset,
    )
}

/// Latent heat of vaporisation (`delta = 0`) or sublimation (`delta = 1`) at temperature `t` [J kg-1]
/// (`fcttrm.func.h::FOLH`).
///
/// Uses `lv + (cp_vapor - c_liquid) * (t - t_ref) + delta * (RLMLT + (c_liquid - RCS) * (t - t_ref))`
/// with `c_liquid` (`RCW` by default) coupled across `streaming_budget` and `constants`.
#[inline]
pub fn folh(t: f64, delta: f64) -> f64 {
    DefaultThermo.folh(t, delta)
}

/// Latent heat of vaporisation/sublimation with custom [`ThermodynamicConstants`].
#[inline]
pub fn folh_with_constants(t: f64, delta: f64, constants: &ThermodynamicConstants) -> Result<f64> {
    Ok(constants.into_custom()?.folh(t, delta))
}

/// Natural logarithm of saturation vapour pressure `ln(FOEW(t, delta))` given precomputed
/// `ln_t = t.max(1.0).ln()` (`fcttrm.func.h::FOEW`), eliminating redundant `ln(exp(x))`.
#[inline]
pub fn ln_foew_from_lnt(t: f64, ln_t: f64, delta: f64) -> f64 {
    let thermo = default_custom_thermo();
    ln_foew_from_lnt_with_tc(t, ln_t, delta, &thermo)
}

/// Natural logarithm of saturation vapour pressure with custom [`ThermodynamicConstants`].
#[inline]
pub fn ln_foew_from_lnt_with_constants(
    t: f64,
    ln_t: f64,
    delta: f64,
    constants: &ThermodynamicConstants,
) -> Result<f64> {
    let thermo = constants.into_custom()?;
    Ok(ln_foew_from_lnt_with_tc(t, ln_t, delta, &thermo))
}

#[inline(always)]
fn ln_foew_safe(t_safe: f64, ln_t: f64, delta: f64, thermo: &CustomThermo) -> f64 {
    (thermo.ralpw() + delta * thermo.ralpd())
        - (thermo.rbetw() + delta * thermo.rbetd()) / t_safe
        - (thermo.rgamw() + delta * thermo.rgamd()) * ln_t
}

#[inline(always)]
pub fn ln_foew_from_lnt_with_tc(t: f64, ln_t: f64, delta: f64, thermo: &CustomThermo) -> f64 {
    let t_safe = clamp_min_nan(t, 1.0);
    ln_foew_safe(t_safe, ln_t, delta, thermo)
}

/// Saturation vapour pressure over liquid water (`delta = 0`) or ice (`delta = 1`) \[Pa\]
/// (`fcttrm.func.h::FOEW`).
#[inline]
pub fn foew(t: f64, delta: f64) -> f64 {
    let thermo = default_custom_thermo();
    foew_with_tc(t, delta, &thermo)
}

/// Saturation vapour pressure `FOEW(t, delta)` with custom [`ThermodynamicConstants`].
#[inline]
pub fn foew_with_constants(t: f64, delta: f64, constants: &ThermodynamicConstants) -> Result<f64> {
    let thermo = constants.into_custom()?;
    Ok(foew_with_tc(t, delta, &thermo))
}

#[inline(always)]
pub fn foew_with_tc(t: f64, delta: f64, thermo: &CustomThermo) -> f64 {
    let t_safe = clamp_min_nan(t, 1.0);
    ln_foew_safe(t_safe, t_safe.ln(), delta, thermo).exp()
}

/// Inlineable `<= 2 ULP` `FOEW(t, delta)` using [`fast_ln_f64`] and [`fast_exp_f64`] (zero `libm` calls).
#[inline(always)]
pub fn fast_foew_f64_with_tc(t: f64, delta: f64, thermo: &CustomThermo) -> f64 {
    let t_safe = clamp_min_nan(t, 1.0);
    let ln_t = fast_ln_f64(t_safe);
    fast_exp_f64(ln_foew_safe(t_safe, ln_t, delta, thermo))
}

/// Inlineable `<= 2 ULP` `FOEW(t, delta)` using default CY49R1 `YOMCST` constants.
#[inline(always)]
pub fn fast_foew_f64(t: f64, delta: f64) -> f64 {
    let thermo = default_custom_thermo();
    fast_foew_f64_with_tc(t, delta, &thermo)
}

/// 4-lane lockstep `FOEW([f64; 4], [f64; 4])` for SIMD-vectorizable `FPCINCAPE` parcel ascent.
#[inline(always)]
pub fn fast_foew_f64x4_with_tc(t: [f64; 4], delta: [f64; 4], thermo: &CustomThermo) -> [f64; 4] {
    let mut t_safe = [0.0_f64; 4];
    for i in 0..4 {
        t_safe[i] = clamp_min_nan(t[i], 1.0);
    }
    let ln_t = fast_ln_f64x4(t_safe);
    let mut arg = [0.0_f64; 4];
    for i in 0..4 {
        arg[i] = ln_foew_safe(t_safe[i], ln_t[i], delta[i], thermo);
    }
    fast_exp_f64x4(arg)
}

#[inline(always)]
fn foew_arg_and_dlew<C: ThermoConstSource>(
    t_safe: f64,
    ln_t: f64,
    delta: f64,
    thermo: C,
) -> (f64, f64) {
    let inv_t = 1.0 / t_safe;
    let b = thermo.rbetw() + delta * thermo.rbetd();
    let g = thermo.rgamw() + delta * thermo.rgamd();
    let b_inv_t = b * inv_t;
    let arg = (thermo.ralpw() + delta * thermo.ralpd()) - b_inv_t - g * ln_t;
    let dlew = (b_inv_t - g) * inv_t;
    (arg, dlew)
}

/// Fused inline `FOEW(t, delta)` and `FODLEW(t, delta)` using fast `ln`/`exp` (`<= 2 ULP`).
#[inline(always)]
pub fn fast_foew_and_fodlew_f64_with_tc<C: ThermoConstSource>(
    t: f64,
    delta: f64,
    thermo: C,
) -> (f64, f64) {
    let t_safe = clamp_min_nan(t, 1.0);
    let ln_t = fast_ln_f64(t_safe);
    let (arg, dlew) = foew_arg_and_dlew(t_safe, ln_t, delta, thermo);
    (fast_exp_f64(arg), dlew)
}

/// Fused 4-lane lockstep `(FOEW, FODLEW)` for the saturated moist-ascent Newton loop:
/// halves divisions from 8 to 4 per iteration and keeps all 4 lanes branchless.
#[inline(always)]
pub fn fast_foew_and_fodlew_f64x4_with_tc(
    t: [f64; 4],
    delta: [f64; 4],
    thermo: &CustomThermo,
) -> ([f64; 4], [f64; 4]) {
    let mut t_safe = [0.0_f64; 4];
    for i in 0..4 {
        t_safe[i] = clamp_min_nan(t[i], 1.0);
    }
    let ln_t = fast_ln_f64x4(t_safe);
    let mut arg = [0.0_f64; 4];
    let mut dlew = [0.0_f64; 4];
    for i in 0..4 {
        let (a, d) = foew_arg_and_dlew(t_safe[i], ln_t[i], delta[i], *thermo);
        arg[i] = a;
        dlew[i] = d;
    }
    (fast_exp_f64x4(arg), dlew)
}

/// Derivative `d(ln FOEW) / dT` [K-1] (`fcttrm.func.h::FODLEW`).
#[inline]
pub fn fodlew(t: f64, delta: f64) -> f64 {
    let thermo = default_custom_thermo();
    fodlew_with_tc(t, delta, &thermo)
}

/// Derivative `d(ln FOEW) / dT` with custom [`ThermodynamicConstants`].
#[inline]
pub fn fodlew_with_constants(
    t: f64,
    delta: f64,
    constants: &ThermodynamicConstants,
) -> Result<f64> {
    let thermo = constants.into_custom()?;
    Ok(fodlew_with_tc(t, delta, &thermo))
}

#[inline(always)]
pub fn fodlew_with_tc(t: f64, delta: f64, thermo: &CustomThermo) -> f64 {
    let t_safe = clamp_min_nan(t, 1.0);
    ((thermo.rbetw() + delta * thermo.rbetd()) - (thermo.rgamw() + delta * thermo.rgamd()) * t_safe)
        / (t_safe * t_safe)
}

/// Saturation specific humidity from `pesp = es / p` (`fcttrm.func.h::FOQS`).
#[inline(always)]
pub fn foqs_with_tc<C: ThermoConstSource>(pesp: f64, thermo: C) -> f64 {
    pesp / (1.0 + thermo.retv() * clamp_min_nan(1.0 - pesp, 0.0))
}

/// Saturation specific humidity from `pesp = es / p` (`fcttrm.func.h::FOQS`).
#[inline]
pub fn foqs(pesp: f64) -> f64 {
    foqs_with_tc(pesp, DefaultThermo)
}

/// Saturation specific humidity `FOQS(pesp)` with custom [`ThermodynamicConstants`].
#[inline]
pub fn foqs_with_constants(pesp: f64, constants: &ThermodynamicConstants) -> Result<f64> {
    Ok(foqs_with_tc(pesp, constants.into_custom()?))
}

/// Derivative `d(FOQS) / dT` given `pqs = foqs(pesp)`, `pesp = es / p`, `pdlew = fodlew(t, delta)`
/// (`fcttrm.func.h::FODQS`).
#[inline]
pub fn fodqs(pqs: f64, pesp: f64, pdlew: f64) -> f64 {
    let thermo = default_custom_thermo();
    fodqs_with_tc(pqs, pesp, pdlew, &thermo)
}

/// Derivative `d(FOQS) / dT` with custom [`ThermodynamicConstants`].
#[inline]
pub fn fodqs_with_constants(
    pqs: f64,
    pesp: f64,
    pdlew: f64,
    constants: &ThermodynamicConstants,
) -> Result<f64> {
    let thermo = constants.into_custom()?;
    Ok(fodqs_with_tc(pqs, pesp, pdlew, &thermo))
}

#[inline(always)]
pub fn fodqs_with_tc(pqs: f64, pesp: f64, pdlew: f64, thermo: &CustomThermo) -> f64 {
    if pesp < 1.0 {
        pqs * (1.0 + thermo.retv() * pqs) * pdlew
    } else {
        pqs * pdlew
    }
}

/// Evaluate the OpenIFS `TROPLEV` stability criterion on a 3-level centered stencil `(0=upper, 1=mid, 2=lower)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn eval_troplev_stability_hit(
    p0: f64,
    p1: f64,
    p2: f64,
    t0: f64,
    t1: f64,
    t2: f64,
    stab_coeff: f64,
    rkappa: f64,
) -> bool {
    let dp = p2 - p0;
    let zstab = if dp != 0.0 && t1 != 0.0 {
        p1 * (t2 - t0) / (t1 * dp) + t1 * stab_coeff
    } else {
        0.0
    };
    zstab > rkappa
}

#[cold]
#[inline(never)]
fn first_nonfinite_trop_level(jlev: usize, p: [f64; 3], t: [f64; 3]) -> usize {
    if !p[0].is_finite() || !t[0].is_finite() {
        jlev
    } else if !p[1].is_finite() || !t[1].is_finite() {
        jlev + 1
    } else {
        jlev + 2
    }
}

/// Evaluate the OpenIFS `TROPLEV` (`KTROPTYPE = 1`) stability tropopause search (`troplev.F90:86-102`).
///
/// Returns `Ok(kltrop)` (`1..=nlev`) when valid, or `Err(nan_1idx)` (`1..=nlev`) if a non-finite
/// temperature or pressure is encountered in the search band before a tropopause is found.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn troplev_stability_col_checked(
    pt: &[f64],
    presf: &[f64],
    rd: f64,
    rg: f64,
    rkappa: f64,
    n2_threshold: f64,
    p_min_pa: f64,
    p_max_pa: f64,
) -> core::result::Result<usize, usize> {
    let nlev = pt.len();
    debug_assert!(nlev >= 3 && presf.len() >= nlev);
    if nlev < 3 || presf.len() < nlev {
        return Ok(nlev.min(presf.len()));
    }
    let ilevm2 = nlev - 2;
    let stab_coeff = rd * n2_threshold / (rg * rg);
    for jlev in 1..=ilevm2 {
        let k = jlev - 1;
        let pk = presf[k];
        if (p_min_pa..=p_max_pa).contains(&pk) {
            let p1 = presf[k + 1];
            let p2 = presf[k + 2];
            let t0 = pt[k];
            let t1 = pt[k + 1];
            let t2 = pt[k + 2];
            if !(pk.is_finite()
                & p1.is_finite()
                & p2.is_finite()
                & t0.is_finite()
                & t1.is_finite()
                & t2.is_finite())
            {
                return Err(first_nonfinite_trop_level(jlev, [pk, p1, p2], [t0, t1, t2]));
            }
            if eval_troplev_stability_hit(pk, p1, p2, t0, t1, t2, stab_coeff, rkappa) {
                return Ok(jlev);
            }
        } else if !pk.is_finite() {
            return Err(jlev);
        } else if pk > p_max_pa {
            return Ok((jlev - 1).max(1));
        }
    }
    Ok(ilevm2)
}

/// Single-column OpenIFS `TROPLEV` (`KTROPTYPE = 1`) stability tropopause search (`troplev.F90:86-102`).
///
/// Returns the 1-based Fortran level index `KLTROP` (`1..=nlev`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn troplev_stability_col(
    pt: &[f64],
    presf: &[f64],
    rd: f64,
    rg: f64,
    rkappa: f64,
    n2_threshold: f64,
    p_min_pa: f64,
    p_max_pa: f64,
) -> usize {
    troplev_stability_col_checked(pt, presf, rd, rg, rkappa, n2_threshold, p_min_pa, p_max_pa)
        .unwrap_or_else(|nan_1idx| nan_1idx)
}

/// Turbulent 10 m wind-gust boost `spd10 + ust * c_ugn * f_stab(zeta)` (`SPPGUST` / `FPGUST`)
/// parameterized by convective stability ratio `stab_ratio = rugna / rugnb`.
#[inline(always)]
pub fn wind_gust_turbulent_term_with_ratio(
    spd10: f64,
    ust: f64,
    zeta: f64,
    c_ugn: f64,
    stab_ratio: f64,
) -> f64 {
    let f_stab = if zeta.is_nan() {
        f64::NAN
    } else if zeta < 0.0 {
        (1.0 - stab_ratio * zeta).cbrt()
    } else {
        1.0
    };
    spd10 + ust * c_ugn * f_stab
}

/// Turbulent 10 m wind-gust boost (`SPPGUST` / `FPGUST`) using default `RUGNA / RUGNB = 0.5 / 12.0`.
#[inline(always)]
pub fn wind_gust_turbulent_term(spd10: f64, ust: f64, zeta: f64, c_ugn: f64) -> f64 {
    wind_gust_turbulent_term_with_ratio(
        spd10,
        ust,
        zeta,
        c_ugn,
        crate::constants::DEFAULT_GUST_STAB_RATIO,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: f64, expected: f64, label: &str) {
        let tol = 1.0e-12 + 1.0e-11 * expected.abs();
        assert!(
            (got - expected).abs() <= tol,
            "{label}: got={got:.17e}, expected={expected:.17e}, diff={:.3e} > tol={tol:.3e}",
            (got - expected).abs()
        );
    }

    #[test]
    fn test_thermo_nan_propagation() {
        let tc = default_custom_thermo();
        let nan = f64::NAN;

        assert!(foealfa(nan).is_nan());
        assert!(foealfa_with_tref(nan, RTT).is_nan());
        assert!(foealfa_with_tref(260.0, nan).is_nan());
        assert!(foealfa_with_span(nan, RTT, 23.0, 1.0 / 23.0).is_nan());

        assert_eq!(clamp_nan(2.5, 0.0, 5.0), 2.5);
        assert_eq!(clamp_nan(-1.0, 0.0, 5.0), 0.0);
        assert_eq!(clamp_nan(9.0, 0.0, 5.0), 5.0);
        assert!(clamp_nan(nan, 0.0, 5.0).is_nan());
        assert!(clamp_nan(2.5, nan, 5.0).is_nan());
        assert!(clamp_nan(2.5, 0.0, nan).is_nan());
        assert_eq!(min_nan(1.0, 2.0), 1.0);
        assert!(min_nan(nan, 2.0).is_nan());
        assert!(min_nan(1.0, nan).is_nan());
        assert_eq!(max_nan(1.0, 2.0), 2.0);
        assert!(max_nan(nan, 2.0).is_nan());
        assert!(max_nan(1.0, nan).is_nan());

        assert!(saturation_vapor_pressure(nan, false).is_nan());
        assert!(saturation_vapor_pressure(nan, true).is_nan());
        assert!(saturation_vapor_pressure_scaled(nan, RTT, ES_TRIPLE_POINT, false).is_nan());
        assert!(saturation_vapor_pressure_scaled(nan, RTT, ES_TRIPLE_POINT, true).is_nan());
        assert!(saturation_vapor_pressure_scaled(280.0, nan, ES_TRIPLE_POINT, false).is_nan());
        assert!(saturation_vapor_pressure_scaled(280.0, RTT, nan, true).is_nan());

        assert!(ln_foew_from_lnt(nan, 5.0, 0.0).is_nan());
        assert!(ln_foew_from_lnt_with_tc(nan, 5.0, 1.0, &tc).is_nan());
        assert!(ln_foew_from_lnt_with_tc(280.0, nan, 0.0, &tc).is_nan());
        assert!(ln_foew_from_lnt_with_tc(280.0, 5.6, nan, &tc).is_nan());

        assert!(foew(nan, 0.0).is_nan());
        assert!(foew(nan, 1.0).is_nan());
        assert!(foew_with_tc(nan, 0.0, &tc).is_nan());
        assert!(foew_with_tc(280.0, nan, &tc).is_nan());

        assert!(fast_foew_f64(nan, 0.0).is_nan());
        assert!(fast_foew_f64_with_tc(nan, 1.0, &tc).is_nan());
        assert!(fast_foew_f64_with_tc(280.0, nan, &tc).is_nan());

        assert!(fodlew(nan, 0.0).is_nan());
        assert!(fodlew_with_tc(nan, 1.0, &tc).is_nan());
        assert!(fodlew_with_tc(280.0, nan, &tc).is_nan());

        let (ew_s, dlew_s) = fast_foew_and_fodlew_f64_with_tc(nan, 0.0, tc);
        assert!(ew_s.is_nan() && dlew_s.is_nan());
        let (ew_sd, dlew_sd) = fast_foew_and_fodlew_f64_with_tc(280.0, nan, tc);
        assert!(ew_sd.is_nan() && dlew_sd.is_nan());

        assert!(foqs(nan).is_nan());
        assert!(foqs_with_tc(nan, tc).is_nan());

        let t4 = [nan, 1.0, 5.0, 288.15];
        let d4 = [0.0, 1.0, 1.0, 0.0];
        let ew4 = fast_foew_f64x4_with_tc(t4, d4, &tc);
        assert!(ew4[0].is_nan());
        assert_eq!(ew4[1], 0.0);
        assert_eq!(ew4[2], 0.0);
        assert_close(ew4[3], foew_with_tc(288.15, 0.0, &tc), "ew4[3]");

        let (ew4_f, dlew4_f) = fast_foew_and_fodlew_f64x4_with_tc(t4, d4, &tc);
        assert!(ew4_f[0].is_nan() && dlew4_f[0].is_nan());
        assert_eq!(ew4_f[1], 0.0);
        assert_eq!(ew4_f[2], 0.0);
        assert_close(ew4_f[3], foew_with_tc(288.15, 0.0, &tc), "ew4_f[3]");
        assert_close(dlew4_f[3], fodlew_with_tc(288.15, 0.0, &tc), "dlew4_f[3]");
    }

    #[test]
    fn test_thermo_openifs_cy49r1_finite_parity() {
        let tc = default_custom_thermo();

        let temps: [f64; 13] = [
            1.0, 5.0, 33.19, 180.0, 220.0, 250.16, 255.0, 263.16, 273.15, 273.16, 288.15, 310.0,
            340.0,
        ];
        for &t in &temps {
            let x = ((t.clamp(RTT - 23.0, RTT) - (RTT - 23.0)) / 23.0).min(1.0);
            let expected_alpha = (x * x).min(1.0);
            assert_close(foealfa(t), expected_alpha, &format!("foealfa({t})"));

            let t_es = t.max(R4LES + 1.0);
            let ew_ref = ES_TRIPLE_POINT * (R3LES * (t_es - RTT) / (t_es - R4LES)).exp();
            let ei_ref = ES_TRIPLE_POINT * (R3IES * (t_es - RTT) / (t_es - R4IES)).exp();
            let es_mixed_ref = expected_alpha * ew_ref + (1.0 - expected_alpha) * ei_ref;
            assert_close(
                saturation_vapor_pressure(t, true),
                ew_ref,
                &format!("es_water({t})"),
            );
            assert_close(
                saturation_vapor_pressure(t, false),
                es_mixed_ref,
                &format!("es_mixed({t})"),
            );

            for delta in [0.0, 1.0] {
                let ref_foew = foew_with_tc(t, delta, &tc);
                let ref_fodlew = fodlew_with_tc(t, delta, &tc);
                assert_close(
                    fast_foew_f64_with_tc(t, delta, &tc),
                    ref_foew,
                    &format!("fast_foew({t}, {delta})"),
                );
                let (ew_pair, dlew_pair) = fast_foew_and_fodlew_f64_with_tc(t, delta, tc);
                assert_close(ew_pair, ref_foew, &format!("fused_ew({t}, {delta})"));
                assert_close(dlew_pair, ref_fodlew, &format!("fused_dlew({t}, {delta})"));
            }
        }

        // 4-lane parity against scalar
        let t4 = [210.0, 255.0, 273.16, 305.0];
        let d4 = [1.0, 1.0, 0.0, 0.0];
        let ew4 = fast_foew_f64x4_with_tc(t4, d4, &tc);
        let (ew4_f, dlew4_f) = fast_foew_and_fodlew_f64x4_with_tc(t4, d4, &tc);
        for i in 0..4 {
            assert_close(ew4[i], foew_with_tc(t4[i], d4[i], &tc), "x4 ew");
            assert_close(ew4_f[i], foew_with_tc(t4[i], d4[i], &tc), "x4 fused ew");
            assert_close(
                dlew4_f[i],
                fodlew_with_tc(t4[i], d4[i], &tc),
                "x4 fused dlew",
            );
        }
    }

    #[test]
    fn test_tetens_and_triple_point_constants_sensitivity() {
        let def = ThermodynamicConstants::default();
        assert_close(
            saturation_vapor_pressure_with_constants(288.15, true, &def),
            saturation_vapor_pressure(288.15, true),
            "default liquid es",
        );
        assert_close(
            saturation_vapor_pressure_with_constants(255.0, false, &def),
            saturation_vapor_pressure(255.0, false),
            "default mixed es",
        );

        let es_alt = ThermodynamicConstants {
            es_triple_point: 620.0,
            ..def
        };
        assert_ne!(
            saturation_vapor_pressure_with_constants(288.15, true, &es_alt),
            saturation_vapor_pressure(288.15, true)
        );

        let liq_r3 = ThermodynamicConstants { r3les: 18.0, ..def };
        let liq_r4 = ThermodynamicConstants { r4les: 30.0, ..def };
        assert_ne!(
            saturation_vapor_pressure_with_constants(288.15, true, &liq_r3),
            saturation_vapor_pressure(288.15, true)
        );
        assert_ne!(
            saturation_vapor_pressure_with_constants(288.15, true, &liq_r4),
            saturation_vapor_pressure(288.15, true)
        );

        let ice_r3 = ThermodynamicConstants { r3ies: 23.0, ..def };
        let ice_r4 = ThermodynamicConstants { r4ies: -2.0, ..def };
        assert_ne!(
            saturation_vapor_pressure_with_constants(230.0, false, &ice_r3),
            saturation_vapor_pressure(230.0, false)
        );
        assert_ne!(
            saturation_vapor_pressure_with_constants(230.0, false, &ice_r4),
            saturation_vapor_pressure(230.0, false)
        );

        let mix_off = ThermodynamicConstants {
            rtice_offset: 15.0,
            ..def
        };
        assert_ne!(foealfa_with_constants(260.0, &mix_off), foealfa(260.0));
        assert_ne!(
            saturation_vapor_pressure_with_constants(260.0, false, &mix_off),
            saturation_vapor_pressure(260.0, false)
        );
    }

    #[test]
    fn test_water_only_saturation_vapor_pressure_invariant_to_r4ies() {
        let def = ThermodynamicConstants::default();
        let base = ThermodynamicConstants { r4les: 10.0, ..def };
        let high_r4ies = ThermodynamicConstants {
            r4les: 10.0,
            r4ies: 40.0,
            ..def
        };
        assert_eq!(
            saturation_vapor_pressure_with_constants(20.0, true, &base),
            saturation_vapor_pressure_with_constants(20.0, true, &high_r4ies)
        );
    }

    #[test]
    fn test_troplev_stability_col_nan_handling() {
        use crate::constants::{RD, RG, RKAPPA};
        let pres = [
            2_000.0, 5_000.0, 10_000.0, 20_000.0, 35_000.0, 55_000.0, 75_000.0, 95_000.0,
        ];
        let mut pt_nan_p = [220.0, 215.0, 210.0, 225.0, 245.0, 265.0, 280.0, 290.0];
        let mut pres_nan = pres;
        pres_nan[2] = f64::NAN;
        assert_eq!(
            troplev_stability_col_checked(
                &pt_nan_p, &pres_nan, RD, RG, RKAPPA, 2.5e-4, 7_000.0, 50_000.0,
            ),
            Err(3)
        );
        assert_eq!(
            troplev_stability_col(&pt_nan_p, &pres_nan, RD, RG, RKAPPA, 2.5e-4, 7_000.0, 50_000.0,),
            3
        );

        pt_nan_p[3] = f64::NAN;
        assert_eq!(
            troplev_stability_col_checked(
                &pt_nan_p, &pres, RD, RG, RKAPPA, 2.5e-4, 7_000.0, 50_000.0,
            ),
            Err(4)
        );
    }
}

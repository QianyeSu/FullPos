//! Scalar ECMWF OpenIFS CY49R1 moist thermodynamic primitives (`fcttre.func.h` & `fcttrm.func.h`).
//!
//! Shared foundation across `fullpos-vertical` and `fullpos-physics` with zero code duplication.

use crate::constants::RTT;
use crate::fast_math::{fast_exp_f64, fast_exp_f64x4, fast_ln_f64, fast_ln_f64x4};
use crate::thermo_constants::{
    default_custom_thermo, CustomThermo, DefaultThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::Result;

/// Authentic ECMWF OpenIFS CY49R1 `YOETHF` saturation-vapor-pressure triple-point constant (`suethf.F90`).
///
/// Note `(RETV + 1.0) * R2ES == (RV / RD) * (611.21 * RD / RV) == 611.21 Pa`.
pub const ES_TRIPLE_POINT: f64 = 611.21;
const RTWAT: f64 = RTT;
const RTICE: f64 = RTT - 23.0;
const RTWAT_RTICE_R: f64 = 1.0 / (RTWAT - RTICE);

/// Compute ECMWF liquid-phase fraction `FOEALFA(T)` parameterized by triple-point `rtwat`.
#[inline]
pub fn foealfa_with_tref(temperature: f64, rtwat: f64) -> f64 {
    let rtice = rtwat - 23.0;
    let x = (temperature.clamp(rtice, rtwat) - rtice) * RTWAT_RTICE_R;
    (x * x).min(1.0)
}

/// ECMWF liquid-phase fraction `FOEALFA(T)` (`fcttre.func.h`, `RTWAT = RTT`, `RTICE = RTT - 23 K`).
#[inline]
pub fn foealfa(temperature: f64) -> f64 {
    foealfa_with_tref(temperature, RTT)
}

/// ECMWF liquid-phase fraction `FOEALFA(T)` with custom [`ThermodynamicConstants`].
#[inline]
pub fn foealfa_with_constants(temperature: f64, constants: &ThermodynamicConstants) -> f64 {
    foealfa_with_tref(temperature, constants.t_ref)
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
    const R3LES: f64 = 17.502;
    const R4LES: f64 = 32.19;
    const R3IES: f64 = 22.587;
    const R4IES: f64 = -0.7;
    let t = temperature.max(R4LES + 1.0);
    if water_only {
        return scale * fast_exp_f64(R3LES * (t - t_ref) / (t - R4LES));
    }
    let rtice = t_ref - 23.0;
    let x = (t.clamp(rtice, t_ref) - rtice) * (1.0 / 23.0);
    let alpha = (x * x).min(1.0);
    if alpha >= 1.0 {
        scale * fast_exp_f64(R3LES * (t - t_ref) / (t - R4LES))
    } else if alpha <= 0.0 {
        scale * fast_exp_f64(R3IES * (t - t_ref) / (t - R4IES))
    } else {
        let ew = fast_exp_f64(R3LES * (t - t_ref) / (t - R4LES));
        let ei = fast_exp_f64(R3IES * (t - t_ref) / (t - R4IES));
        scale * (alpha * ew + (1.0 - alpha) * ei)
    }
}

/// ECMWF saturation vapor pressure `e_s(T)` [Pa] (`(RETV + 1) * FOEEWM(T)` / `FOEEWMO(T)`).
///
/// - `water_only = false`: mixed water/ice phase (`FOEEWM`, default in OpenIFS `GPRH`).
/// - `water_only = true`: WMO liquid-water-only (`FOEEWMO`, `LDWMORH = .TRUE.`).
#[inline]
pub fn saturation_vapor_pressure(temperature: f64, water_only: bool) -> f64 {
    saturation_vapor_pressure_scaled(temperature, RTT, ES_TRIPLE_POINT, water_only)
}

/// ECMWF saturation vapor pressure `e_s(T)` [Pa] with custom [`ThermodynamicConstants`].
#[inline]
pub fn saturation_vapor_pressure_with_constants(
    temperature: f64,
    water_only: bool,
    constants: &ThermodynamicConstants,
) -> f64 {
    saturation_vapor_pressure_scaled(temperature, constants.t_ref, ES_TRIPLE_POINT, water_only)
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
pub fn ln_foew_from_lnt_with_tc(t: f64, ln_t: f64, delta: f64, thermo: &CustomThermo) -> f64 {
    let t_safe = t.max(1.0);
    (thermo.ralpw() + delta * thermo.ralpd())
        - (thermo.rbetw() + delta * thermo.rbetd()) / t_safe
        - (thermo.rgamw() + delta * thermo.rgamd()) * ln_t
}

/// Saturation vapour pressure over liquid water (`delta = 0`) or ice (`delta = 1`) [Pa]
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
    let t_safe = t.max(1.0);
    ln_foew_from_lnt_with_tc(t_safe, t_safe.ln(), delta, thermo).exp()
}

/// Inlineable `<= 2 ULP` `FOEW(t, delta)` using [`fast_ln_f64`] and [`fast_exp_f64`] (zero `libm` calls).
#[inline(always)]
pub fn fast_foew_f64_with_tc(t: f64, delta: f64, thermo: &CustomThermo) -> f64 {
    let t_safe = t.max(1.0);
    let ln_t = fast_ln_f64(t_safe);
    fast_exp_f64(ln_foew_from_lnt_with_tc(t_safe, ln_t, delta, thermo))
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
        t_safe[i] = t[i].max(1.0);
    }
    let ln_t = fast_ln_f64x4(t_safe);
    let mut arg = [0.0_f64; 4];
    for i in 0..4 {
        let d = delta[i];
        arg[i] = (thermo.ralpw() + d * thermo.ralpd())
            - (thermo.rbetw() + d * thermo.rbetd()) / t_safe[i]
            - (thermo.rgamw() + d * thermo.rgamd()) * ln_t[i];
    }
    fast_exp_f64x4(arg)
}

/// Fused inline `FOEW(t, delta)` and `FODLEW(t, delta)` using fast `ln`/`exp` (`<= 2 ULP`).
#[inline(always)]
pub fn fast_foew_and_fodlew_f64_with_tc<C: ThermoConstSource>(
    t: f64,
    delta: f64,
    thermo: C,
) -> (f64, f64) {
    let t_safe = t.max(1.0);
    let inv_t = 1.0 / t_safe;
    let ln_t = fast_ln_f64(t_safe);
    let b = thermo.rbetw() + delta * thermo.rbetd();
    let g = thermo.rgamw() + delta * thermo.rgamd();
    let b_inv_t = b * inv_t;
    let ew = fast_exp_f64((thermo.ralpw() + delta * thermo.ralpd()) - b_inv_t - g * ln_t);
    let dlew = (b_inv_t - g) * inv_t;
    (ew, dlew)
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
        t_safe[i] = t[i].max(1.0);
    }
    let ln_t = fast_ln_f64x4(t_safe);
    let mut arg = [0.0_f64; 4];
    let mut dlew = [0.0_f64; 4];
    for i in 0..4 {
        let d = delta[i];
        let inv_t = 1.0 / t_safe[i];
        let b = thermo.rbetw() + d * thermo.rbetd();
        let g = thermo.rgamw() + d * thermo.rgamd();
        let b_inv_t = b * inv_t;
        arg[i] = (thermo.ralpw() + d * thermo.ralpd()) - b_inv_t - g * ln_t[i];
        dlew[i] = (b_inv_t - g) * inv_t;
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
    let t_safe = t.max(1.0);
    ((thermo.rbetw() + delta * thermo.rbetd()) - (thermo.rgamw() + delta * thermo.rgamd()) * t_safe)
        / (t_safe * t_safe)
}

/// Saturation specific humidity from `pesp = es / p` (`fcttrm.func.h::FOQS`).
#[inline(always)]
pub fn foqs_with_tc<C: ThermoConstSource>(pesp: f64, thermo: C) -> f64 {
    pesp / (1.0 + thermo.retv() * (1.0 - pesp).max(0.0))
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
    let nlev = pt.len();
    debug_assert!(nlev >= 3 && presf.len() >= nlev);
    if nlev < 3 || presf.len() < nlev {
        return nlev.min(presf.len());
    }
    let ilevm2 = nlev - 2;
    let mut kltrop = ilevm2;
    let stab_coeff = rd * n2_threshold / (rg * rg);
    for jlev in 1..=ilevm2 {
        let k = jlev - 1;
        let pk = presf[k];
        if (p_min_pa..=p_max_pa).contains(&pk) {
            if kltrop == ilevm2
                && eval_troplev_stability_hit(
                    presf[k],
                    presf[k + 1],
                    presf[k + 2],
                    pt[k],
                    pt[k + 1],
                    pt[k + 2],
                    stab_coeff,
                    rkappa,
                )
            {
                kltrop = jlev;
            }
        } else if pk > p_max_pa && kltrop == ilevm2 {
            kltrop = jlev - 1;
        }
    }
    kltrop
}

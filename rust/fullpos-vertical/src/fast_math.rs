//! Pure safe-Rust, inlineable, SIMD-friendly `<= 1 ULP` `exp` and `ln` kernels for `f64`
//! (scalar and 4-lane `[f64; 4]` lockstep arrays).
//!
//! Designed to eliminate external `libm` PLT calls inside tight atmospheric thermodynamic loops
//! (`FPCINCAPE`, `FPCICA`, `PPTHPW`, `GPEPT`, `FPSATURCAP`) while preserving full IEEE-754 `f64`
//! accuracy (`<= 1 ULP` across the entire atmospheric and normal floating-point range).

use crate::constants::ThermoConstSource;

const INV_LN2: f64 = core::f64::consts::LOG2_E;
/// Exact top 33 bits of `ln(2)` (`0x3fe62e42fee00000`) so `k * LN2_HI` is exact for `|k| <= 1023`.
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
/// Remaining low bits of `ln(2)` (`ln(2) - LN2_HI`).
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
/// Magic constant `1.5 * 2^52` for branchless IEEE-754 round-to-nearest-even without calling `libm::round`.
const ROUND_SHIFT: f64 = 6_755_399_441_055_744.0;
const SQRT_2: f64 = core::f64::consts::SQRT_2;

// Exact reciprocal factorials 1/n! for degree-13 Taylor polynomial of exp(r) on |r| <= ln(2)/2.
// Truncation error at |r| = 0.346574 is |r|^14 / 14! = 3.8e-18 (< 0.02 ULP).
const C2: f64 = 0.5;
const C3: f64 = 1.0 / 6.0;
const C4: f64 = 1.0 / 24.0;
const C5: f64 = 1.0 / 120.0;
const C6: f64 = 1.0 / 720.0;
const C7: f64 = 1.0 / 5_040.0;
const C8: f64 = 1.0 / 40_320.0;
const C9: f64 = 1.0 / 362_880.0;
const C10: f64 = 1.0 / 3_628_800.0;
const C11: f64 = 1.0 / 39_916_800.0;
const C12: f64 = 1.0 / 479_001_600.0;
const C13: f64 = 1.0 / 6_227_020_800.0;

// Exact odd reciprocals 2/(2k+1) for ln(m) = 2*s + s*w*(L1 + w*(L2 + ...)) where s = (m-1)/(m+1),
// w = s*s, m in [sqrt(2)/2, sqrt(2)], |s| <= 0.171573.
// Truncation error at |s| = 0.171573 is 2*|s|^21 / 21 = 7.9e-18 (< 0.04 ULP).
const L1: f64 = 2.0 / 3.0;
const L2: f64 = 2.0 / 5.0;
const L3: f64 = 2.0 / 7.0;
const L4: f64 = 2.0 / 9.0;
const L5: f64 = 2.0 / 11.0;
const L6: f64 = 2.0 / 13.0;
const L7: f64 = 2.0 / 15.0;
const L8: f64 = 2.0 / 17.0;
const L9: f64 = 2.0 / 19.0;

/// Core branchless `exp(x)` valid for `|x| <= 700.0` (exact to `<= 1 ULP`).
#[inline(always)]
fn fast_exp_core(x: f64) -> f64 {
    let t = x * INV_LN2 + ROUND_SHIFT;
    let k = t - ROUND_SHIFT;

    // Cody-Waite range reduction: r in [-ln(2)/2, ln(2)/2]
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let r2 = r * r;

    // Estrin / Horner hybrid evaluation (exposes ILP for FMA pipelines while preserving <= 0.6 ULP)
    let p_hi = C12 + r * C13;
    let p_10 = C10 + r * C11;
    let p_8 = C8 + r * C9;
    let p_6 = C6 + r * C7;
    let p_4 = C4 + r * C5;
    let p_2 = C2 + r * C3;

    let q = (((((p_hi * r2 + p_10) * r2 + p_8) * r2 + p_6) * r2 + p_4) * r2 + p_2) * r2 + r + 1.0;

    // ROUND_SHIFT.to_bits() == 0x4338_0000_0000_0000 has all-zero low 12 bits, so adding 1023
    // and shifting left 52 bits directly constructs 2^k with zero 64-bit subtract/register pressure.
    let scale = f64::from_bits(t.to_bits().wrapping_add(1023) << 52);
    q * scale
}

/// Inlineable pure-Rust `exp(x)` accurate to `<= 1 ULP` across normal floating-point inputs,
/// with cold fallback to `f64::exp` for subnormal/overflow/NaN extremes (`|x| > 700.0`).
#[inline(always)]
pub(crate) fn fast_exp_f64(x: f64) -> f64 {
    if x.abs() <= 700.0 {
        fast_exp_core(x)
    } else {
        x.exp()
    }
}

/// Core branchless `ln(x)` valid for positive normal `f64` (`1e-300 <= x <= 1e300`, exact to `<= 1 ULP`).
#[inline(always)]
fn fast_ln_core(x: f64) -> f64 {
    let bits = x.to_bits();
    // Use `i32` exponent (range [-1022, 1024]) so x86-64 AVX2 emits a single vector `vcvtdq2pd`
    // (`i32 -> f64`) instead of scalarizing 4 `i64 -> f64` conversions.
    let e0 = ((bits >> 52) as i32) - 1023;
    let m0 = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let adjust = m0 > SQRT_2;
    let m = if adjust { m0 * 0.5 } else { m0 };
    let e = e0 + i32::from(adjust);

    // Exact Sterbenz identity (fdlibm e_log): f = m - 1 is exact for m in [sqrt(2)/2, sqrt(2)],
    // and 2*s = f - 0.5*f^2 + s*(0.5*f^2), eliminating the 1-bit loss of (m + 1.0) near m = 1!
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let w = s * s;
    let w2 = w * w;
    let hfsq = 0.5 * f * f;

    // Estrin-2 hybrid polynomial evaluation (exposes ILP for FMA pipelines while preserving <= 1 ULP)
    let p8 = L8 + w * L9;
    let p6 = L6 + w * L7;
    let p4 = L4 + w * L5;
    let p2 = L2 + w * L3;
    let poly = (((p8 * w2 + p6) * w2 + p4) * w2 + p2) * w + L1;

    let r = s * (hfsq + w * poly);
    let e_f = f64::from(e);
    let ln_m = f - (hfsq - r);
    (e_f * LN2_LO + ln_m) + e_f * LN2_HI
}

/// Inlineable pure-Rust `ln(x)` accurate to `<= 1 ULP` across normal positive inputs,
/// with cold fallback to `f64::ln` for subnormal/non-positive/NaN inputs.
#[inline(always)]
pub(crate) fn fast_ln_f64(x: f64) -> f64 {
    if (1.0e-300..=1.0e300).contains(&x) {
        fast_ln_core(x)
    } else {
        x.ln()
    }
}

/// 4-lane lockstep `exp([f64; 4])` for atmospheric inputs (`|x[i]| <= 700.0`), structured so LLVM
/// auto-vectorizes across all 4 lanes (AVX2 256-bit / NEON 2×128-bit) with zero `libm` calls.
#[inline(always)]
pub(crate) fn fast_exp_f64x4(x: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0_f64; 4];
    for i in 0..4 {
        out[i] = fast_exp_core(x[i]);
    }
    out
}

/// 4-lane lockstep `ln([f64; 4])` for positive normal atmospheric inputs (`1e-300 <= x[i] <= 1e300`),
/// structured for LLVM 4-lane SIMD vectorization with zero `libm` calls.
#[inline(always)]
pub(crate) fn fast_ln_f64x4(x: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0_f64; 4];
    for i in 0..4 {
        out[i] = fast_ln_core(x[i]);
    }
    out
}

/// Fused inline `FOEW(t, delta)` and `FODLEW(t, delta)` using fast `ln`/`exp` (`<= 2 ULP`).
#[inline(always)]
pub(crate) fn fast_foew_and_fodlew_f64_with_tc<C: ThermoConstSource>(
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

/// Saturation specific humidity from `pesp = es / p` (`fcttrm.func.h::FOQS`).
#[inline(always)]
pub(crate) fn foqs_with_tc<C: ThermoConstSource>(pesp: f64, thermo: C) -> f64 {
    pesp / (1.0 + thermo.retv() * (1.0 - pesp).max(0.0))
}

/// ECMWF mixed water/ice (`water_only = false`) or liquid-only (`water_only = true`)
/// saturation vapor pressure kernel (`FOEEWM` / `e_s`) parameterized by `t_ref` and pre-factor `scale`.
#[inline(always)]
pub(crate) fn saturation_vapor_pressure_scaled(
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

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_diff(a: f64, b: f64) -> u64 {
        if a == b {
            return 0;
        }
        assert!(
            a.is_finite() && b.is_finite() && a.is_sign_positive() == b.is_sign_positive(),
            "non-finite or sign mismatch: a={a:.17e}, b={b:.17e}"
        );
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn test_fast_exp_f64_max_1_ulp_exhaustive() {
        let mut max_ulp = 0_u64;

        // Dense atmospheric range [-45.0, 20.0] (50,000 samples)
        let n_atm = 50_000;
        for i in 0..=n_atm {
            let x = -45.0 + 65.0 * (i as f64) / (n_atm as f64);
            let got = fast_exp_f64(x);
            let expected = x.exp();
            let u = ulp_diff(got, expected);
            if u > max_ulp {
                max_ulp = u;
            }
            assert!(
                u <= 1,
                "fast_exp_f64({x:.17e}) ulp={u} > 1: got={got:.17e}, exp={expected:.17e}"
            );
        }

        // Broad range [-700.0, 700.0] (50,000 samples)
        let n_wide = 50_000;
        for i in 0..=n_wide {
            let x = -700.0 + 1400.0 * (i as f64) / (n_wide as f64);
            let got = fast_exp_f64(x);
            let expected = x.exp();
            let u = ulp_diff(got, expected);
            if u > max_ulp {
                max_ulp = u;
            }
            assert!(
                u <= 1,
                "fast_exp_f64 wide ({x:.17e}) ulp={u} > 1: got={got:.17e}, exp={expected:.17e}"
            );
        }

        // Verify 4-lane lockstep matches scalar bit-for-bit
        let xs = [-25.3, -0.34657359, 0.0, 12.7];
        let v4 = fast_exp_f64x4(xs);
        for i in 0..4 {
            assert_eq!(v4[i], fast_exp_f64(xs[i]));
        }

        // Extreme fallback sanity
        assert_eq!(fast_exp_f64(-800.0), (-800.0_f64).exp());
        assert_eq!(fast_exp_f64(800.0), (800.0_f64).exp());
        assert!(max_ulp <= 1);
    }

    #[test]
    fn test_fast_ln_f64_max_1_ulp_exhaustive() {
        let mut max_ulp = 0_u64;

        // Dense temperature range [100 K, 400 K] (50,000 samples)
        let n_t = 50_000;
        for i in 0..=n_t {
            let x = 100.0 + 300.0 * (i as f64) / (n_t as f64);
            let got = fast_ln_f64(x);
            let expected = x.ln();
            let u = ulp_diff(got, expected);
            if u > max_ulp {
                max_ulp = u;
            }
            assert!(
                u <= 1,
                "fast_ln_f64 temp ({x:.17e}) ulp={u} > 1: got={got:.17e}, exp={expected:.17e}"
            );
        }

        // Dense pressure range [1 Pa, 1.5e5 Pa] log-spaced (50,000 samples)
        let n_p = 50_000;
        let ln_max = 1.5e5_f64.ln();
        for i in 0..=n_p {
            let x = (ln_max * (i as f64) / (n_p as f64)).exp();
            let got = fast_ln_f64(x);
            let expected = x.ln();
            let u = ulp_diff(got, expected);
            if u > max_ulp {
                max_ulp = u;
            }
            assert!(
                u <= 1,
                "fast_ln_f64 pres ({x:.17e}) ulp={u} > 1: got={got:.17e}, exp={expected:.17e}"
            );
        }

        // Near 1.0 and SQRT_2 boundary checks + wide range [1e-290, 1e290]
        let specials = [
            0.5,
            f64::from_bits(core::f64::consts::FRAC_1_SQRT_2.to_bits() - 1),
            core::f64::consts::FRAC_1_SQRT_2,
            0.999_999_999_999,
            1.0,
            1.000_000_000_001,
            SQRT_2 - 1e-15,
            SQRT_2,
            SQRT_2 + 1e-15,
            273.16,
            100_000.0,
            1e-290,
            1e290,
        ];
        for &x in &specials {
            let got = fast_ln_f64(x);
            let expected = x.ln();
            let u = ulp_diff(got, expected);
            assert!(
                u <= 1,
                "fast_ln_f64 special ({x:.17e}) ulp={u} > 1: got={got:.17e}, exp={expected:.17e}"
            );
        }

        // Verify 4-lane lockstep matches scalar bit-for-bit
        let xs = [150.0, 273.16, 302.5, 101_325.0];
        let v4 = fast_ln_f64x4(xs);
        for i in 0..4 {
            assert_eq!(v4[i], fast_ln_f64(xs[i]));
        }
        assert!(max_ulp <= 1);
    }
}

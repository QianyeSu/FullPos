//! OpenIFS / ALADIN / HARMONIE-AROME bi-periodic Limited-Area Model (LAM)
//! extension zone (`E-zone`, `FPGELZ0` / `EBI_GRID` / `EBOYD`).
//!
//! Embeds non-periodic regional fields defined on the physical `C+I` (Central +
//! Intermediate) domain `(ny_ci, nx_ci)` into a smoothly bi-periodic `C+I+E`
//! domain `(ny_ext, nx_ext)` suitable for 2D Bi-Fourier spectral transforms
//! ([`crate::lam::LamSpectralPlan`]) without boundary Gibbs wrap-around ringing,
//! and provides the exact inverse crop (`C+I+E -> C+I`).
//!
//! ## Supported Extension Methods
//! - [`EzoneMethod::Boyd`] (`"boyd"`): Classic Boyd (2005) / Termonia et al. (2012)
//!   infinitely-smooth (`C^inf`) error-function windowing
//!   `W(t) = 0.5 * erfc(-L * (2t - 1) / sqrt(4 t (1 - t)))` blending 2nd-order
//!   one-sided tangent continuations from opposite `C+I` boundaries.
//! - [`EzoneMethod::BoydTanh`] (`"boyd_tanh"`): Boyd (2005) `C^inf` hyperbolic-tangent
//!   windowing `W(t) = 0.5 * (1 + tanh(L * (2t - 1) / sqrt(4 t (1 - t))))`.
//! - [`EzoneMethod::Spline`] (`"spline"` / `"hermite"` / `"fpgelz0"`): Authentic
//!   OpenIFS/ALADIN `FPGELZ0` / `ETIBIHIE` `C^1`-smooth cubic Hermite spline matching
//!   boundary values and normal derivatives at both `C+I` edges.
//! - [`EzoneMethod::Cosine`] (`"cosine"` / `"davies"`): Davies (1976) cosine-bell
//!   (`sin^2(pi*t/2)` / `cos^2(pi*t/2)`) `C^1`-smooth periodic blending matching
//!   boundary values and normal derivatives at both `C+I` edges.
//!
//! ## Guarantees & Performance
//! - **Exact `C+I` preservation**: interior `C+I` cells `[0..ny_ci, 0..nx_ci]` are
//!   copied bit-for-bit (`max_abs == 0.0`).
//! - **Exact constant preservation**: constant fields (including large physical offsets
//!   such as surface pressure `101325 Pa` or geopotential `55000 m^2/s^2`) are preserved
//!   bit-for-bit across the entire E-zone (`max_abs == 0.0`) via cancellation-free
//!   difference-form evaluation.
//! - **Zero-scratch SIMD-friendly 2-pass separable execution**: Pass 1 extends rows
//!   along `X` with 3 FMAs per E-zone sample; Pass 2 extends rows along `Y` as a
//!   contiguous stride-1 row-AXPY across the 6 cached boundary rows (zero transpose,
//!   zero intermediate allocations, Rayon-parallel across fields and/or rows).

use core::f64::consts::PI;

use fullpos_core::{FullposError, FullposFloat, Result, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

/// Default Boyd (2005) / Termonia et al. (2012) dimensionless window width parameter `L`.
pub const DEFAULT_BOYD_SCALE: f64 = 2.0;

/// Operational OpenIFS / ALADIN / HARMONIE minimum automatic E-zone width in grid points.
pub const DEFAULT_MIN_EZONE_WIDTH: usize = 11;

/// Pure-Rust IEEE-754 double-precision complementary error function `erfc(x)`.
///
/// Uses Cody's (1969) rational Chebyshev approximations (matching libm `erfc` to
/// `< 3e-16` relative error across the entire real line with zero external crates).
#[inline]
pub(crate) fn erfc_f64(x: f64) -> f64 {
    const A: [f64; 5] = [
        3.161_123_743_870_565_6e00,
        1.138_641_541_510_501_6e02,
        3.774_852_376_853_020_2e02,
        3.209_377_589_138_469_5e03,
        1.857_777_061_846_031_5e-1,
    ];
    const B: [f64; 4] = [
        2.360_129_095_234_412_1e01,
        2.440_246_379_344_441_7e02,
        1.282_616_526_077_372_3e03,
        2.844_236_833_439_170_6e03,
    ];
    const C: [f64; 9] = [
        5.641_884_969_886_700_9e-1,
        8.883_149_794_388_375_9e00,
        6.611_919_063_714_163_0e01,
        2.986_351_381_974_001_3e02,
        8.819_522_212_417_690_9e02,
        1.712_047_612_634_070_6e03,
        2.051_078_377_826_071_5e03,
        1.230_339_354_797_997_3e03,
        2.153_115_354_744_038_5e-8,
    ];
    const D: [f64; 8] = [
        1.574_492_611_070_983_5e01,
        1.176_939_508_913_125_0e02,
        5.371_811_018_620_098_6e02,
        1.621_389_574_566_690_2e03,
        3.290_799_235_733_459_6e03,
        4.362_619_090_143_247_2e03,
        3.439_367_674_143_721_6e03,
        1.230_339_354_803_749_4e03,
    ];
    const P: [f64; 6] = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_227_7e-2,
        6.587_491_615_298_378_0e-4,
        1.631_538_713_730_209_8e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822_4e00,
        1.872_952_849_923_460_5e00,
        5.279_051_029_514_284_1e-1,
        6.051_834_131_244_131_9e-2,
        2.335_204_976_268_691_9e-3,
    ];
    const SQRPI: f64 = 5.641_895_835_477_562_869_5e-1;

    if x.is_nan() {
        return x;
    }
    if x < 0.0_f64 {
        return 2.0_f64 - erfc_f64(-x);
    }
    if x == 0.0_f64 {
        return 1.0_f64;
    }
    if x < 0.46875_f64 {
        let ysq = x * x;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        1.0_f64 - erf_val
    } else if x < 4.0_f64 {
        let mut xnum = C[8] * x;
        let mut xden = x;
        for i in 0..7 {
            xnum = (xnum + C[i]) * x;
            xden = (xden + D[i]) * x;
        }
        let res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (x * 16.0_f64).trunc() / 16.0_f64;
        let dl = (x - ysq) * (x + ysq);
        (-ysq * ysq).exp() * (-dl).exp() * res
    } else if x < 26.543_f64 {
        let ysq = 1.0_f64 / (x * x);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let res = (SQRPI - ysq * (xnum + P[4]) / (xden + Q[4])) / x;
        let ysq_e = (x * 16.0_f64).trunc() / 16.0_f64;
        let dl = (x - ysq_e) * (x + ysq_e);
        (-ysq_e * ysq_e).exp() * (-dl).exp() * res
    } else {
        0.0_f64
    }
}

/// Return `true` if `n >= 1` is a 5-smooth FFT-friendly integer (`2^a * 3^b * 5^c`).
#[inline]
pub fn is_fft_smooth(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }
    while n.is_multiple_of(2) {
        n /= 2;
    }
    while n.is_multiple_of(3) {
        n /= 3;
    }
    while n.is_multiple_of(5) {
        n /= 5;
    }
    n == 1
}

/// Return the smallest even 5-smooth (`2^a * 3^b * 5^c`, `a >= 1`) integer `>= n`
/// (returning `n` directly when `n <= 1`).
///
/// Even 5-smooth dimensions maximize throughput in both `realfft` (zonal `X` real-to-complex
/// FFT) and `rustfft` (meridional `Y` complex FFT) and match OpenIFS/ALADIN LAM conventions.
pub fn next_fft_smooth(n: usize) -> usize {
    if n <= 1 {
        return n;
    }
    let half_min = n.div_ceil(2);
    let mut best = usize::MAX;
    let mut p5 = 1_usize;
    loop {
        let mut p35 = p5;
        loop {
            let mut v = p35;
            while v < half_min {
                match v.checked_mul(2) {
                    Some(next) => v = next,
                    None => {
                        v = usize::MAX;
                        break;
                    }
                }
            }
            if v < best {
                best = v;
            }
            if p35 >= half_min {
                break;
            }
            match p35.checked_mul(3) {
                Some(next) => p35 = next,
                None => break,
            }
        }
        if p5 >= half_min {
            break;
        }
        match p5.checked_mul(5) {
            Some(next) => p5 = next,
            None => break,
        }
    }
    best.saturating_mul(2)
}

/// Choose an automatic FFT-friendly `C+I+E` total dimension for a `C+I` axis of length `n_ci`.
///
/// Adds at least `min_e` points (defaulting to `max(11, ceil(0.10 * n_ci))`, matching
/// operational ALADIN/HARMONIE E-zone sizing) and rounds up to the next even `2^a 3^b 5^c`
/// FFT-friendly dimension via [`next_fft_smooth`].
#[inline]
pub fn auto_ezone_total_dim(n_ci: usize, min_e: Option<usize>) -> usize {
    let e_min = min_e.unwrap_or_else(|| n_ci.div_ceil(10).max(DEFAULT_MIN_EZONE_WIDTH));
    next_fft_smooth(n_ci.saturating_add(e_min))
}

/// Evaluate `0.5 * (1 + erf(z))` using `erfc_f64` without catastrophic cancellation.
#[inline]
fn erf_window_f64(z: f64) -> f64 {
    if z <= 0.0_f64 {
        0.5_f64 * erfc_f64(-z)
    } else {
        1.0_f64 - 0.5_f64 * erfc_f64(z)
    }
}

/// Evaluate the `ESEAM` inner mixing weight at step `dist` (`1..=e_width`) for mixing zone
/// size `mixing_width` and scale `mix_scale`.
#[inline]
fn seam_mixing_weight(
    dist: usize,
    e_width: usize,
    mixing_width: Option<usize>,
    mix_scale: f64,
) -> f64 {
    let eff_mix = mixing_width.map_or(e_width, |w| w.min(e_width));
    let t = (dist as f64) / ((eff_mix + 1) as f64);
    if t < 1.0_f64 {
        let z = mix_scale * (1.0_f64 - 2.0_f64 * t) / (4.0_f64 * t * (1.0_f64 - t)).sqrt();
        erf_window_f64(z)
    } else {
        0.0_f64
    }
}

/// Fold reflection distance `d >= 1` into `[0, n_ci - 1]`. Matches `1 + d` / `n_ci - 1 - d`
/// verbatim when `d < n_ci`, and reflects smoothly across the opposite boundary when `d >= n_ci`.
#[inline]
fn seam_mirror_offset(d: usize, n_ci: usize) -> usize {
    if n_ci <= 1 {
        return 0;
    }
    if d < n_ci {
        return d;
    }
    let period = 2 * (n_ci - 1);
    let rem = d % period;
    if rem < n_ci {
        rem
    } else {
        period - rem
    }
}

/// Bi-periodic LAM extension-zone (`E-zone`) blending method.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EzoneMethod {
    /// Boyd (2005) infinitely-smooth (`C^inf`) error-function windowing blending
    /// tangent continuations from opposite `C+I` edges (`scale` default `2.0`).
    Boyd {
        /// Dimensionless Boyd width parameter `L > 0`.
        scale: f64,
    },
    /// Boyd (2005) infinitely-smooth (`C^inf`) hyperbolic-tangent windowing blending
    /// tangent continuations from opposite `C+I` edges (`scale` default `2.0`).
    BoydTanh {
        /// Dimensionless Boyd width parameter `L > 0`.
        scale: f64,
    },
    /// OpenIFS / ALADIN `FPGELZ0` / `ETIBIHIE` `C^1`-smooth cubic Hermite spline matching
    /// boundary values and normal derivatives at both `C+I` edges.
    Spline,
    /// Davies (1976) / cosine-bell (`sin^2(pi*t/2)` / `cos^2(pi*t/2)`) `C^1`-smooth
    /// periodic blending matching boundary values and normal derivatives at both `C+I` edges.
    Cosine,
    /// `ecTrans` `ESEAM` (Symmetric Extension And Mixing): blends antisymmetric and
    /// symmetric reflections of interior `C+I` values via an inner `erf` mixing window
    /// (`mixing_width`, `mix_scale`) and an outer Boyd `erf` window (`boyd_scale`).
    Seam {
        /// Mixing zone width (`KDSEAM`; `None` uses the full axis E-zone width).
        mixing_width: Option<usize>,
        /// Inner antisymmetric/symmetric mixing scale `L_mix > 0` (`PLSEAM(1)`).
        mix_scale: f64,
        /// Outer Boyd blending scale `L_boyd > 0` (`PLSEAM(2)`).
        boyd_scale: f64,
    },
}

impl Default for EzoneMethod {
    #[inline]
    fn default() -> Self {
        Self::Boyd {
            scale: DEFAULT_BOYD_SCALE,
        }
    }
}

impl EzoneMethod {
    /// Parse a case-insensitive method string and optional `boyd_scale`.
    pub fn parse(name: &str, boyd_scale: Option<f64>) -> Result<Self> {
        Self::parse_with_seam(name, boyd_scale, None, None)
    }

    /// Parse a case-insensitive method string with optional Boyd and SEAM parameters.
    pub fn parse_with_seam(
        name: &str,
        boyd_scale: Option<f64>,
        mixing_width: Option<usize>,
        mix_scale: Option<f64>,
    ) -> Result<Self> {
        if let Some(s) = boyd_scale {
            if !s.is_finite() || s <= 0.0_f64 {
                return Err(FullposError::InvalidArgument(format!(
                    "boyd_scale must be finite and > 0, got {s}"
                )));
            }
        }
        if let Some(s) = mix_scale {
            if !s.is_finite() || s <= 0.0_f64 {
                return Err(FullposError::InvalidArgument(format!(
                    "seam_mix_scale must be finite and > 0, got {s}"
                )));
            }
        }
        let scale = boyd_scale.unwrap_or(DEFAULT_BOYD_SCALE);
        let m_scale = mix_scale.unwrap_or(scale);
        let norm = name.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "boyd" | "boyd_erf" | "erf" => Ok(Self::Boyd { scale }),
            "boyd_tanh" | "tanh" => Ok(Self::BoydTanh { scale }),
            "spline" | "hermite" | "cubic_hermite" | "cubic" | "fpgelz0" => Ok(Self::Spline),
            "cosine" | "davies" | "cos" | "davies_cosine" => Ok(Self::Cosine),
            "seam" | "eseam" => Ok(Self::Seam {
                mixing_width,
                mix_scale: m_scale,
                boyd_scale: scale,
            }),
            _ => Err(FullposError::InvalidArgument(format!(
                "unknown LAM E-zone method {name:?}; expected 'boyd', 'boyd_tanh', 'spline', 'cosine', 'davies', or 'seam'"
            ))),
        }
    }

    /// Return the canonical lowercase identifier for this method.
    #[inline]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Boyd { .. } => "boyd",
            Self::BoydTanh { .. } => "boyd_tanh",
            Self::Spline => "spline",
            Self::Cosine => "cosine",
            Self::Seam { .. } => "seam",
        }
    }

    /// Validate parameters on a directly constructed [`EzoneMethod`].
    #[inline]
    pub fn validate(self) -> Result<()> {
        match self {
            Self::Boyd { scale } | Self::BoydTanh { scale } => {
                if !scale.is_finite() || scale <= 0.0_f64 {
                    return Err(FullposError::InvalidArgument(format!(
                        "boyd_scale must be finite and > 0, got {scale}"
                    )));
                }
                Ok(())
            }
            Self::Seam {
                mix_scale,
                boyd_scale,
                ..
            } => {
                if !mix_scale.is_finite() || mix_scale <= 0.0_f64 {
                    return Err(FullposError::InvalidArgument(format!(
                        "seam_mix_scale must be finite and > 0, got {mix_scale}"
                    )));
                }
                if !boyd_scale.is_finite() || boyd_scale <= 0.0_f64 {
                    return Err(FullposError::InvalidArgument(format!(
                        "boyd_scale must be finite and > 0, got {boyd_scale}"
                    )));
                }
                Ok(())
            }
            Self::Spline | Self::Cosine => Ok(()),
        }
    }
}

/// Geometry descriptor for a bi-periodic LAM `C+I -> C+I+E` extension plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LamEzoneGeometry {
    /// Physical `C+I` meridional dimension (`>= 1`).
    pub ny_ci: usize,
    /// Physical `C+I` zonal dimension (`>= 1`).
    pub nx_ci: usize,
    /// Extended `C+I+E` meridional dimension (`ny_ci + ey`).
    pub ny_ext: usize,
    /// Extended `C+I+E` zonal dimension (`nx_ci + ex`).
    pub nx_ext: usize,
    /// Meridional E-zone width (`ny_ext - ny_ci`).
    pub ey: usize,
    /// Zonal E-zone width (`nx_ext - nx_ci`).
    pub ex: usize,
    /// Blending method used to populate the E-zone.
    pub method: EzoneMethod,
}

/// Precomputed 1D E-zone blending weights for a single axis.
///
/// For tangent-based methods (`Boyd`, `BoydTanh`, `Spline`, `Cosine`), `iw_r`/`iw_l` are empty
/// and each E-zone index `k in 0..e_width` evaluates:
/// `E(k) = r0 + b0[k] * (l0 - r0) + a1[k] * m_r + b1[k] * m_l`.
/// For `Seam`, `iw_r`/`iw_l` hold precomputed interior reflection indices and each `k` evaluates:
/// `E(k) = r0 + b0[k] * (l0 - r0) + a1[k] * (y[iw_r[k]] - r0) + b1[k] * (y[iw_l[k]] - l0)`.
/// Writing the convex blend as `r0 + b0 * (l0 - r0)` guarantees exact `0.0` error on constant
/// fields regardless of DC magnitude.
#[derive(Debug, Clone)]
struct EzoneAxisCoeffs {
    b0: Vec<f64>,
    a1: Vec<f64>,
    b1: Vec<f64>,
    iw_r: Vec<usize>,
    iw_l: Vec<usize>,
}

impl EzoneAxisCoeffs {
    fn build(e_width: usize, n_ci: usize, method: EzoneMethod) -> Self {
        if e_width == 0 {
            return Self {
                b0: Vec::new(),
                a1: Vec::new(),
                b1: Vec::new(),
                iw_r: Vec::new(),
                iw_l: Vec::new(),
            };
        }
        let mut b0 = Vec::with_capacity(e_width);
        let mut a1 = Vec::with_capacity(e_width);
        let mut b1 = Vec::with_capacity(e_width);
        let is_seam = matches!(method, EzoneMethod::Seam { .. });
        let mut iw_r = Vec::with_capacity(if is_seam { e_width } else { 0 });
        let mut iw_l = Vec::with_capacity(if is_seam { e_width } else { 0 });

        let span = (e_width + 1) as f64;
        for k in 0..e_width {
            let t = ((k + 1) as f64) / span;
            let om_t = 1.0_f64 - t;
            match method {
                EzoneMethod::Boyd { scale } => {
                    let u = 2.0_f64 * t - 1.0_f64;
                    let z = scale * u / (4.0_f64 * t * om_t).sqrt();
                    let w = erf_window_f64(z);
                    let om_w = 1.0_f64 - w;
                    b0.push(w);
                    a1.push(om_w * span * t);
                    b1.push(-w * span * om_t);
                }
                EzoneMethod::BoydTanh { scale } => {
                    let u = 2.0_f64 * t - 1.0_f64;
                    let z = scale * u / (4.0_f64 * t * om_t).sqrt();
                    // Evaluate symmetrically without cancellation near z -> -inf:
                    // 0.5 * (1 + tanh(z)) = 1 / (1 + exp(-2z)).
                    let w = if z >= 0.0_f64 {
                        let e = (-2.0_f64 * z).exp();
                        1.0_f64 / (1.0_f64 + e)
                    } else {
                        let e = (2.0_f64 * z).exp();
                        e / (1.0_f64 + e)
                    };
                    let om_w = 1.0_f64 - w;
                    b0.push(w);
                    a1.push(om_w * span * t);
                    b1.push(-w * span * om_t);
                }
                EzoneMethod::Spline => {
                    // Canonical cubic Hermite basis on t in [0, 1]:
                    // h00(t) = 1 - h01(t), h01(t) = t^2 * (3 - 2t),
                    // h10(t) = t * (1 - t)^2, h11(t) = -t^2 * (1 - t).
                    let h01 = t * t * (3.0_f64 - 2.0_f64 * t);
                    let h10 = t * om_t * om_t;
                    let h11 = -t * t * om_t;
                    b0.push(h01);
                    a1.push(span * h10);
                    b1.push(span * h11);
                }
                EzoneMethod::Cosine => {
                    // Davies (1976) cosine-bell: w(t) = sin^2(pi*t/2) = 0.5 * (1 - cos(pi*t)).
                    let s = (0.5_f64 * PI * t).sin();
                    let w = s * s;
                    let om_w = 1.0_f64 - w;
                    b0.push(w);
                    a1.push(om_w * span * t);
                    b1.push(-w * span * om_t);
                }
                EzoneMethod::Seam {
                    mixing_width,
                    mix_scale,
                    boyd_scale,
                } => {
                    let d_r = k + 1;
                    let d_l = e_width - k;
                    let u = 2.0_f64 * t - 1.0_f64;
                    let z_boyd = boyd_scale * u / (4.0_f64 * t * om_t).sqrt();
                    let w_l = erf_window_f64(z_boyd);
                    let w_r = 1.0_f64 - w_l;
                    let mix_r = seam_mixing_weight(d_r, e_width, mixing_width, mix_scale);
                    let mix_l = seam_mixing_weight(d_l, e_width, mixing_width, mix_scale);
                    b0.push(w_l);
                    a1.push(w_r * (1.0_f64 - 2.0_f64 * mix_r));
                    b1.push(w_l * (1.0_f64 - 2.0_f64 * mix_l));
                    iw_r.push((n_ci - 1) - seam_mirror_offset(d_r, n_ci));
                    iw_l.push(seam_mirror_offset(d_l, n_ci));
                }
            }
        }

        Self {
            b0,
            a1,
            b1,
            iw_r,
            iw_l,
        }
    }
}

/// Reusable Pure-Rust bi-periodic LAM E-zone extension & crop plan.
#[derive(Debug, Clone)]
pub struct LamEzonePlan {
    /// Validated `C+I` and `C+I+E` dimensions and blending method.
    pub geometry: LamEzoneGeometry,
    wx: EzoneAxisCoeffs,
    wy: EzoneAxisCoeffs,
}

impl LamEzonePlan {
    /// Build a [`LamEzonePlan`] for physical `C+I` domain `(ny_ci, nx_ci)` and explicit
    /// E-zone widths `(ey, ex)`, precomputing 1D difference-form blending tables along `X` and `Y`.
    pub fn new(
        ny_ci: usize,
        nx_ci: usize,
        ey: usize,
        ex: usize,
        method: EzoneMethod,
    ) -> Result<Self> {
        if ny_ci == 0 || nx_ci == 0 {
            return Err(FullposError::InvalidGrid(format!(
                "LAM C+I domain dimensions must be positive, got ny_ci={ny_ci}, nx_ci={nx_ci}"
            )));
        }
        method.validate()?;
        let ny_ext = ny_ci.checked_add(ey).ok_or_else(|| {
            FullposError::InvalidGrid(format!("LAM ny_ext overflow for ny_ci={ny_ci}, ey={ey}"))
        })?;
        let nx_ext = nx_ci.checked_add(ex).ok_or_else(|| {
            FullposError::InvalidGrid(format!("LAM nx_ext overflow for nx_ci={nx_ci}, ex={ex}"))
        })?;
        ny_ext.checked_mul(nx_ext).ok_or_else(|| {
            FullposError::InvalidGrid(format!(
                "LAM extended grid size overflow for ny_ext={ny_ext}, nx_ext={nx_ext}"
            ))
        })?;

        let wx = EzoneAxisCoeffs::build(ex, nx_ci, method);
        let wy = EzoneAxisCoeffs::build(ey, ny_ci, method);
        Ok(Self {
            geometry: LamEzoneGeometry {
                ny_ci,
                nx_ci,
                ny_ext,
                nx_ext,
                ey,
                ex,
                method,
            },
            wx,
            wy,
        })
    }

    /// Build a [`LamEzonePlan`] targeting explicit `C+I+E` total dimensions
    /// `(ny_ext >= ny_ci, nx_ext >= nx_ci)`.
    pub fn for_target_shape(
        ny_ci: usize,
        nx_ci: usize,
        ny_ext: usize,
        nx_ext: usize,
        method: EzoneMethod,
    ) -> Result<Self> {
        if ny_ext < ny_ci || nx_ext < nx_ci {
            return Err(FullposError::InvalidArgument(format!(
                "LAM target_shape ({ny_ext}, {nx_ext}) must be >= C+I shape ({ny_ci}, {nx_ci})"
            )));
        }
        Self::new(ny_ci, nx_ci, ny_ext - ny_ci, nx_ext - nx_ci, method)
    }

    /// Build a [`LamEzonePlan`] sizing `(ny_ext, nx_ext)` automatically via
    /// [`auto_ezone_total_dim`] (at least `max(11, ceil(0.10 * n_ci))` E-zone points rounded
    /// up to an even `2^a 3^b 5^c` FFT-smooth dimension).
    pub fn auto(ny_ci: usize, nx_ci: usize, method: EzoneMethod) -> Result<Self> {
        if ny_ci == 0 || nx_ci == 0 {
            return Err(FullposError::InvalidGrid(format!(
                "LAM C+I domain dimensions must be positive, got ny_ci={ny_ci}, nx_ci={nx_ci}"
            )));
        }
        let ny_ext = auto_ezone_total_dim(ny_ci, None);
        let nx_ext = auto_ezone_total_dim(nx_ci, None);
        Self::new(ny_ci, nx_ci, ny_ext - ny_ci, nx_ext - nx_ci, method)
    }

    /// Extend a single 2D field `(ny_ci, nx_ci)` into `out_field` `(ny_ext, nx_ext)` in-place.
    fn extend_one_field<T: FullposFloat>(
        &self,
        in_field: &[T],
        out_field: &mut [T],
        par_rows: bool,
    ) {
        #[inline(never)]
        fn run_x_blocks_dyn<T: FullposFloat>(
            ci_rows: &mut [T],
            ny: usize,
            nx_ext: usize,
            par_rows: bool,
            f: &(dyn Fn(usize, &mut [T]) + Sync),
        ) {
            if par_rows && ny * nx_ext >= PAR_WORK_THRESHOLD {
                let n_threads = fullpos_core::active_rayon_threads().max(1);
                let rows_per_chunk = (ny / (n_threads * 2)).clamp(8, 64);
                let chunk_elems = rows_per_chunk * nx_ext;
                ci_rows
                    .par_chunks_mut(chunk_elems)
                    .enumerate()
                    .for_each(|(c_idx, block)| {
                        f(c_idx * rows_per_chunk, block);
                    });
            } else {
                f(0, ci_rows);
            }
        }

        #[inline]
        fn run_x_blocks<T: FullposFloat, F: Fn(usize, &mut [T]) + Sync>(
            ci_rows: &mut [T],
            ny: usize,
            nx_ext: usize,
            par_rows: bool,
            f: F,
        ) {
            run_x_blocks_dyn(ci_rows, ny, nx_ext, par_rows, &f);
        }

        #[inline(never)]
        fn run_y_rows_dyn<T: FullposFloat>(
            ext_rows: &mut [T],
            ey: usize,
            nx_ext: usize,
            par_rows: bool,
            f: &(dyn Fn(usize, &mut [T]) + Sync),
        ) {
            if par_rows && ey * nx_ext >= PAR_WORK_THRESHOLD {
                ext_rows
                    .par_chunks_exact_mut(nx_ext)
                    .enumerate()
                    .for_each(|(k, dst_row)| f(k, dst_row));
            } else {
                for (k, dst_row) in ext_rows.chunks_exact_mut(nx_ext).enumerate() {
                    f(k, dst_row);
                }
            }
        }

        #[inline]
        fn run_y_rows<T: FullposFloat, F: Fn(usize, &mut [T]) + Sync>(
            ext_rows: &mut [T],
            ey: usize,
            nx_ext: usize,
            par_rows: bool,
            f: F,
        ) {
            run_y_rows_dyn(ext_rows, ey, nx_ext, par_rows, &f);
        }

        let g = self.geometry;
        let ny = g.ny_ci;
        let nx = g.nx_ci;
        let ny_ext = g.ny_ext;
        let nx_ext = g.nx_ext;
        let ex = g.ex;
        let ey = g.ey;

        if ex == 0 && ey == 0 {
            out_field.copy_from_slice(in_field);
            return;
        }

        let (ci_rows, ext_rows) = out_field.split_at_mut(ny * nx_ext);
        let wx = &self.wx;

        // Pass 1: Copy C+I rows bit-for-bit and extend each row along X into [nx..nx_ext].
        // Hoist `ex == 0`, `is_seam_x`, and `nx` regime checks outside the row loop.
        if ex == 0 {
            run_x_blocks(ci_rows, ny, nx_ext, par_rows, |j_start, dst_block| {
                let src_block = &in_field[j_start * nx..j_start * nx + dst_block.len()];
                dst_block.copy_from_slice(src_block);
            });
        } else if !wx.iw_r.is_empty() {
            let b0 = &wx.b0[..ex];
            let a1 = &wx.a1[..ex];
            let b1 = &wx.b1[..ex];
            let iw_r = &wx.iw_r[..ex];
            let iw_l = &wx.iw_l[..ex];
            run_x_blocks(ci_rows, ny, nx_ext, par_rows, |j_start, dst_block| {
                let nrows = dst_block.len() / nx_ext;
                let src_block = &in_field[j_start * nx..(j_start + nrows) * nx];
                for (src_row, dst_row) in src_block
                    .chunks_exact(nx)
                    .zip(dst_block.chunks_exact_mut(nx_ext))
                {
                    dst_row[..nx].copy_from_slice(src_row);
                    let r0 = src_row[nx - 1].to_f64();
                    let l0 = src_row[0].to_f64();
                    let diff = l0 - r0;
                    let ext_slice = &mut dst_row[nx..];
                    for k in 0..ex {
                        let fr = src_row[iw_r[k]].to_f64();
                        let fl = src_row[iw_l[k]].to_f64();
                        let v = r0 + b0[k] * diff + a1[k] * (fr - r0) + b1[k] * (fl - l0);
                        ext_slice[k] = T::from_f64(v);
                    }
                }
            });
        } else if nx >= 3 {
            let b0 = &wx.b0[..ex];
            let a1 = &wx.a1[..ex];
            let b1 = &wx.b1[..ex];
            run_x_blocks(ci_rows, ny, nx_ext, par_rows, |j_start, dst_block| {
                let nrows = dst_block.len() / nx_ext;
                let src_block = &in_field[j_start * nx..(j_start + nrows) * nx];
                for (src_row, dst_row) in src_block
                    .chunks_exact(nx)
                    .zip(dst_block.chunks_exact_mut(nx_ext))
                {
                    dst_row[..nx].copy_from_slice(src_row);
                    let r0 = src_row[nx - 1].to_f64();
                    let r1 = src_row[nx - 2].to_f64();
                    let r2 = src_row[nx - 3].to_f64();
                    let l0 = src_row[0].to_f64();
                    let l1 = src_row[1].to_f64();
                    let l2 = src_row[2].to_f64();
                    let diff = l0 - r0;
                    let m_r = 1.5_f64 * (r0 - r1) - 0.5_f64 * (r1 - r2);
                    let m_l = 1.5_f64 * (l1 - l0) - 0.5_f64 * (l2 - l1);
                    let ext_slice = &mut dst_row[nx..];
                    for k in 0..ex {
                        let v = r0 + b0[k] * diff + a1[k] * m_r + b1[k] * m_l;
                        ext_slice[k] = T::from_f64(v);
                    }
                }
            });
        } else if nx == 2 {
            let b0 = &wx.b0[..ex];
            let a1 = &wx.a1[..ex];
            let b1 = &wx.b1[..ex];
            run_x_blocks(ci_rows, ny, nx_ext, par_rows, |j_start, dst_block| {
                let nrows = dst_block.len() / nx_ext;
                let src_block = &in_field[j_start * nx..(j_start + nrows) * nx];
                for (src_row, dst_row) in src_block
                    .chunks_exact(nx)
                    .zip(dst_block.chunks_exact_mut(nx_ext))
                {
                    dst_row[..nx].copy_from_slice(src_row);
                    let r0 = src_row[1].to_f64();
                    let l0 = src_row[0].to_f64();
                    let diff = l0 - r0;
                    let s = r0 - l0;
                    let ext_slice = &mut dst_row[nx..];
                    for k in 0..ex {
                        let v = r0 + b0[k] * diff + a1[k] * s + b1[k] * s;
                        ext_slice[k] = T::from_f64(v);
                    }
                }
            });
        } else {
            run_x_blocks(ci_rows, ny, nx_ext, par_rows, |j_start, dst_block| {
                let nrows = dst_block.len() / nx_ext;
                let src_block = &in_field[j_start * nx..(j_start + nrows) * nx];
                for (src_row, dst_row) in src_block
                    .chunks_exact(nx)
                    .zip(dst_block.chunks_exact_mut(nx_ext))
                {
                    dst_row.fill(src_row[0]);
                }
            });
        }

        // Pass 2: Extend all `nx_ext` columns along Y via stride-1 contiguous row-AXPY
        // over the cached boundary rows of `ci_rows` (including the corner [ny..ny_ext, nx..nx_ext]).
        if ey == 0 {
            return;
        }
        debug_assert_eq!(ext_rows.len(), ey * nx_ext);
        let wy = &self.wy;
        if !wy.iw_r.is_empty() {
            let row_r0 = &ci_rows[(ny - 1) * nx_ext..ny * nx_ext];
            let row_l0 = &ci_rows[0..nx_ext];
            run_y_rows(ext_rows, ey, nx_ext, par_rows, |k, dst_row| {
                let b0 = wy.b0[k];
                let a1 = wy.a1[k];
                let b1 = wy.b1[k];
                let row_ir = &ci_rows[wy.iw_r[k] * nx_ext..(wy.iw_r[k] + 1) * nx_ext];
                let row_il = &ci_rows[wy.iw_l[k] * nx_ext..(wy.iw_l[k] + 1) * nx_ext];
                for i in 0..nx_ext {
                    let r0 = row_r0[i].to_f64();
                    let l0 = row_l0[i].to_f64();
                    let fr = row_ir[i].to_f64();
                    let fl = row_il[i].to_f64();
                    dst_row[i] = T::from_f64(r0 + b0 * (l0 - r0) + a1 * (fr - r0) + b1 * (fl - l0));
                }
            });
        } else if ny >= 3 {
            let row_r0 = &ci_rows[(ny - 1) * nx_ext..ny * nx_ext];
            let row_r1 = &ci_rows[(ny - 2) * nx_ext..(ny - 1) * nx_ext];
            let row_r2 = &ci_rows[(ny - 3) * nx_ext..(ny - 2) * nx_ext];
            let row_l0 = &ci_rows[0..nx_ext];
            let row_l1 = &ci_rows[nx_ext..2 * nx_ext];
            let row_l2 = &ci_rows[2 * nx_ext..3 * nx_ext];
            run_y_rows(ext_rows, ey, nx_ext, par_rows, |k, dst_row| {
                let b0 = wy.b0[k];
                let a1 = wy.a1[k];
                let b1 = wy.b1[k];
                for i in 0..nx_ext {
                    let r0 = row_r0[i].to_f64();
                    let r1 = row_r1[i].to_f64();
                    let r2 = row_r2[i].to_f64();
                    let l0 = row_l0[i].to_f64();
                    let l1 = row_l1[i].to_f64();
                    let l2 = row_l2[i].to_f64();
                    let m_r = 1.5_f64 * (r0 - r1) - 0.5_f64 * (r1 - r2);
                    let m_l = 1.5_f64 * (l1 - l0) - 0.5_f64 * (l2 - l1);
                    dst_row[i] = T::from_f64(r0 + b0 * (l0 - r0) + a1 * m_r + b1 * m_l);
                }
            });
        } else if ny == 2 {
            let row_l0 = &ci_rows[0..nx_ext];
            let row_r0 = &ci_rows[nx_ext..2 * nx_ext];
            run_y_rows(ext_rows, ey, nx_ext, par_rows, |k, dst_row| {
                let b0 = wy.b0[k];
                let a1_plus_b1 = wy.a1[k] + wy.b1[k];
                for i in 0..nx_ext {
                    let r0 = row_r0[i].to_f64();
                    let l0 = row_l0[i].to_f64();
                    let s = r0 - l0;
                    dst_row[i] = T::from_f64(r0 - b0 * s + a1_plus_b1 * s);
                }
            });
        } else {
            let row_0 = &ci_rows[0..nx_ext];
            run_y_rows(ext_rows, ey, nx_ext, par_rows, |_, dst_row| {
                dst_row.copy_from_slice(row_0);
            });
        }
        let _ = ny_ext;
    }

    /// Extend `nfields` C-contiguous 2D fields `(nfields, ny_ci, nx_ci)` into pre-allocated
    /// `out` `(nfields, ny_ext, nx_ext)` in a 2-pass separable sweep (X-row pass then
    /// stride-1 Y-row AXPY) with zero intermediate scratch allocations.
    ///
    /// Interior `C+I` cells and constant fields are preserved bit-for-bit.
    pub fn extend_into<T: FullposFloat>(
        &self,
        input: &[T],
        nfields: usize,
        out: &mut [T],
    ) -> Result<()> {
        let g = self.geometry;
        let in_stride = g.ny_ci * g.nx_ci;
        let out_stride = g.ny_ext * g.nx_ext;
        let expected_in = nfields.checked_mul(in_stride).ok_or_else(|| {
            FullposError::InvalidArgument("LAM E-zone input batch size overflow".to_string())
        })?;
        let expected_out = nfields.checked_mul(out_stride).ok_or_else(|| {
            FullposError::InvalidArgument("LAM E-zone output batch size overflow".to_string())
        })?;
        if input.len() != expected_in {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{expected_in} input elements ({nfields} x {} x {})",
                    g.ny_ci, g.nx_ci
                ),
                format!("{} elements", input.len()),
            ));
        }
        if out.len() != expected_out {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{expected_out} output elements ({nfields} x {} x {})",
                    g.ny_ext, g.nx_ext
                ),
                format!("{} elements", out.len()),
            ));
        }
        if nfields == 0 {
            return Ok(());
        }

        let n_threads = fullpos_core::active_rayon_threads();
        let par_outer = nfields >= 2 && expected_out >= PAR_WORK_THRESHOLD && n_threads > 1;
        let par_inner = n_threads > 1
            && out_stride >= PAR_WORK_THRESHOLD
            && (!par_outer || (nfields < n_threads && out_stride >= 131_072));

        if par_outer {
            out.par_chunks_exact_mut(out_stride)
                .enumerate()
                .for_each(|(f, out_field)| {
                    let in_field = &input[f * in_stride..(f + 1) * in_stride];
                    self.extend_one_field(in_field, out_field, par_inner);
                });
        } else {
            for f in 0..nfields {
                let in_field = &input[f * in_stride..(f + 1) * in_stride];
                let out_field = &mut out[f * out_stride..(f + 1) * out_stride];
                self.extend_one_field(in_field, out_field, par_inner);
            }
        }
        Ok(())
    }

    /// Allocating wrapper around [`Self::extend_into`] returning `(nfields, ny_ext, nx_ext)`.
    pub fn extend<T: FullposFloat>(&self, input: &[T], nfields: usize) -> Result<Vec<T>> {
        let out_len = nfields
            .checked_mul(self.geometry.ny_ext * self.geometry.nx_ext)
            .ok_or_else(|| {
                FullposError::InvalidArgument("LAM E-zone output size overflow".to_string())
            })?;
        let mut out = vec![T::ZERO; out_len];
        self.extend_into(input, nfields, &mut out)?;
        Ok(out)
    }

    /// Crop `nfields` extended `C+I+E` fields `(nfields, ny_ext, nx_ext)` back to `C+I`
    /// `(nfields, ny_ci, nx_ci)` at `(0, 0)` into `out` via [`lam_crop_ci_domain_into`].
    pub fn crop_into<T: FullposFloat>(
        &self,
        extended: &[T],
        nfields: usize,
        out: &mut [T],
    ) -> Result<()> {
        let g = self.geometry;
        lam_crop_ci_domain_into(
            extended, nfields, g.ny_ext, g.nx_ext, g.ny_ci, g.nx_ci, 0, 0, out,
        )
    }

    /// Allocating wrapper around [`Self::crop_into`] returning `(nfields, ny_ci, nx_ci)`.
    pub fn crop<T: FullposFloat>(&self, extended: &[T], nfields: usize) -> Result<Vec<T>> {
        let g = self.geometry;
        lam_crop_ci_domain(
            extended, nfields, g.ny_ext, g.nx_ext, g.ny_ci, g.nx_ci, 0, 0,
        )
    }
}

/// Convenience wrapper constructing [`LamEzonePlan::new`] and calling
/// [`LamEzonePlan::extend_into`].
#[allow(clippy::too_many_arguments)]
pub fn lam_extend_ezone_into<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    ny_ci: usize,
    nx_ci: usize,
    ey: usize,
    ex: usize,
    method: EzoneMethod,
    out: &mut [T],
) -> Result<()> {
    let plan = LamEzonePlan::new(ny_ci, nx_ci, ey, ex, method)?;
    plan.extend_into(values, nfields, out)
}

/// Convenience wrapper constructing [`LamEzonePlan::new`] and calling
/// [`LamEzonePlan::extend`].
pub fn lam_extend_ezone<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    ny_ci: usize,
    nx_ci: usize,
    ey: usize,
    ex: usize,
    method: EzoneMethod,
) -> Result<Vec<T>> {
    let plan = LamEzonePlan::new(ny_ci, nx_ci, ey, ex, method)?;
    plan.extend(values, nfields)
}

/// Crop `nfields` row-major `C+I+E` fields `(nfields, ny_ext, nx_ext)` back to the physical
/// `C+I` subdomain `(nfields, ny_ci, nx_ci)` starting at `(offset_y, offset_x)` into `out`.
///
/// Uses a single contiguous slice copy per field when `nx_ci == nx_ext` and `offset_x == 0`,
/// and Rayon row-chunked copies otherwise.
#[allow(clippy::too_many_arguments)]
pub fn lam_crop_ci_domain_into<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    ny_ext: usize,
    nx_ext: usize,
    ny_ci: usize,
    nx_ci: usize,
    offset_y: usize,
    offset_x: usize,
    out: &mut [T],
) -> Result<()> {
    if ny_ext == 0 || nx_ext == 0 {
        return Err(FullposError::InvalidGrid(format!(
            "LAM extended domain dimensions must be positive, got ny_ext={ny_ext}, nx_ext={nx_ext}"
        )));
    }
    if ny_ci == 0 || nx_ci == 0 {
        return Err(FullposError::InvalidGrid(format!(
            "LAM C+I domain dimensions must be positive, got ny_ci={ny_ci}, nx_ci={nx_ci}"
        )));
    }
    let y_end = offset_y.checked_add(ny_ci).ok_or_else(|| {
        FullposError::InvalidArgument("LAM crop offset_y + ny_ci overflow".to_string())
    })?;
    let x_end = offset_x.checked_add(nx_ci).ok_or_else(|| {
        FullposError::InvalidArgument("LAM crop offset_x + nx_ci overflow".to_string())
    })?;
    if y_end > ny_ext || x_end > nx_ext {
        return Err(FullposError::InvalidArgument(format!(
            "LAM crop window [{offset_y}..{y_end}, {offset_x}..{x_end}] exceeds extended shape ({ny_ext}, {nx_ext})"
        )));
    }

    let in_stride = ny_ext
        .checked_mul(nx_ext)
        .ok_or_else(|| FullposError::InvalidGrid("LAM extended grid size overflow".to_string()))?;
    let out_stride = ny_ci
        .checked_mul(nx_ci)
        .ok_or_else(|| FullposError::InvalidGrid("LAM C+I grid size overflow".to_string()))?;
    let expected_in = nfields.checked_mul(in_stride).ok_or_else(|| {
        FullposError::InvalidArgument("LAM crop input batch size overflow".to_string())
    })?;
    let expected_out = nfields.checked_mul(out_stride).ok_or_else(|| {
        FullposError::InvalidArgument("LAM crop output batch size overflow".to_string())
    })?;
    if values.len() != expected_in {
        return Err(FullposError::dim_mismatch(
            format!("{expected_in} input elements ({nfields} x {ny_ext} x {nx_ext})"),
            format!("{} elements", values.len()),
        ));
    }
    if out.len() != expected_out {
        return Err(FullposError::dim_mismatch(
            format!("{expected_out} output elements ({nfields} x {ny_ci} x {nx_ci})"),
            format!("{} elements", out.len()),
        ));
    }
    if nfields == 0 {
        return Ok(());
    }

    let crop_one = |src: &[T], dst: &mut [T], par_rows: bool| {
        if nx_ci == nx_ext && offset_x == 0 {
            let start = offset_y * nx_ext;
            dst.copy_from_slice(&src[start..start + out_stride]);
            return;
        }
        if par_rows && out_stride >= PAR_WORK_THRESHOLD {
            let n_threads = fullpos_core::active_rayon_threads().max(1);
            let rows_per_chunk = (ny_ci / (n_threads * 2)).clamp(8, 64);
            let chunk_elems = rows_per_chunk * nx_ci;
            dst.par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each(|(c_idx, block)| {
                    let j0 = c_idx * rows_per_chunk;
                    let nrows = block.len() / nx_ci;
                    for r in 0..nrows {
                        let src_row_start = (offset_y + j0 + r) * nx_ext + offset_x;
                        block[r * nx_ci..(r + 1) * nx_ci]
                            .copy_from_slice(&src[src_row_start..src_row_start + nx_ci]);
                    }
                });
        } else {
            for j in 0..ny_ci {
                let src_row_start = (offset_y + j) * nx_ext + offset_x;
                dst[j * nx_ci..(j + 1) * nx_ci]
                    .copy_from_slice(&src[src_row_start..src_row_start + nx_ci]);
            }
        }
    };

    let n_threads = fullpos_core::active_rayon_threads();
    let par_outer = nfields >= 2 && expected_out >= PAR_WORK_THRESHOLD && n_threads > 1;
    let par_inner = n_threads > 1
        && out_stride >= PAR_WORK_THRESHOLD
        && (!par_outer || (nfields < n_threads && out_stride >= 131_072));

    if par_outer {
        out.par_chunks_exact_mut(out_stride)
            .enumerate()
            .for_each(|(f, dst)| {
                let src = &values[f * in_stride..(f + 1) * in_stride];
                crop_one(src, dst, par_inner);
            });
    } else {
        for f in 0..nfields {
            let src = &values[f * in_stride..(f + 1) * in_stride];
            let dst = &mut out[f * out_stride..(f + 1) * out_stride];
            crop_one(src, dst, par_inner);
        }
    }
    Ok(())
}

/// Allocating wrapper around [`lam_crop_ci_domain_into`].
#[allow(clippy::too_many_arguments)]
pub fn lam_crop_ci_domain<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    ny_ext: usize,
    nx_ext: usize,
    ny_ci: usize,
    nx_ci: usize,
    offset_y: usize,
    offset_x: usize,
) -> Result<Vec<T>> {
    let out_len = nfields
        .checked_mul(
            ny_ci
                .checked_mul(nx_ci)
                .ok_or_else(|| FullposError::InvalidGrid("LAM C+I size overflow".to_string()))?,
        )
        .ok_or_else(|| {
            FullposError::InvalidArgument("LAM crop output size overflow".to_string())
        })?;
    let mut out = vec![T::ZERO; out_len];
    lam_crop_ci_domain_into(
        values, nfields, ny_ext, nx_ext, ny_ci, nx_ci, offset_y, offset_x, &mut out,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lam::{LamFilterKind, LamSpectralPlan};

    #[test]
    fn erfc_f64_matches_high_precision_reference() {
        // High-precision reference values from IEEE/MPFR erfc(x)
        let refs: [(f64, f64); 11] = [
            (0.0, 1.0),
            (0.25, 7.236_736_098_317_631e-1),
            (0.46875, 5.073_865_267_820_621e-1),
            (0.5, 4.795_001_221_869_535e-1),
            (1.0, 1.572_992_070_502_851_6e-1),
            (2.0, 4.677_734_981_047_264_5e-3),
            (3.99, 1.673_921_136_452_080_7e-8),
            (4.0, 1.541_725_790_028_002e-8),
            (6.0, 2.151_973_671_249_891_3e-17),
            (10.0, 2.088_487_583_762_544_6e-45),
            (-1.0, 1.842_700_792_949_714_8),
        ];
        for (x, expected) in refs {
            let got = erfc_f64(x);
            let rel = (got - expected).abs() / expected.abs();
            assert!(
                rel < 1.0e-14,
                "erfc({x}) = {got:.17e}, expected {expected:.17e}, rel={rel:.3e}"
            );
        }
        assert_eq!(erfc_f64(30.0), 0.0);
        assert!(erfc_f64(f64::NAN).is_nan());
    }

    #[test]
    fn fft_smooth_numbers_are_exact_and_minimal() {
        assert!(!is_fft_smooth(0));
        assert!(is_fft_smooth(1));
        assert!(is_fft_smooth(2));
        assert!(is_fft_smooth(80));
        assert!(!is_fft_smooth(7));
        assert!(!is_fft_smooth(14));
        assert_eq!(next_fft_smooth(0), 0);
        assert_eq!(next_fft_smooth(1), 1);
        assert_eq!(next_fft_smooth(2), 2);
        assert_eq!(next_fft_smooth(75), 80);
        assert_eq!(next_fft_smooth(564), 576);
        assert_eq!(next_fft_smooth(1127), 1152);

        for n in 2..=1024 {
            let m = next_fft_smooth(n);
            assert!(
                m >= n && m.is_multiple_of(2) && is_fft_smooth(m),
                "bad next_fft_smooth({n})={m}"
            );
            // Verify minimality: no even 5-smooth number exists in [n, m).
            for cand in n..m {
                assert!(
                    !(cand.is_multiple_of(2) && is_fft_smooth(cand)),
                    "next_fft_smooth({n})={m} skipped smaller even smooth {cand}"
                );
            }
        }
    }

    #[test]
    fn exact_ci_preservation_constant_preservation_and_crop_roundtrip() {
        let ny = 24;
        let nx = 32;
        let nfields = 3;
        let mut inp64 = vec![0.0_f64; nfields * ny * nx];
        for f in 0..nfields {
            for j in 0..ny {
                for i in 0..nx {
                    inp64[f * ny * nx + j * nx + i] =
                        101_325.0 + (f as f64 + 1.0) * (0.4 * i as f64 - 0.25 * j as f64);
                }
            }
        }
        let inp32: Vec<f32> = inp64.iter().map(|&v| v as f32).collect();

        let methods = [
            EzoneMethod::Boyd { scale: 2.0 },
            EzoneMethod::BoydTanh { scale: 2.0 },
            EzoneMethod::Spline,
            EzoneMethod::Cosine,
            EzoneMethod::Seam {
                mixing_width: Some(8),
                mix_scale: 2.0,
                boyd_scale: 2.0,
            },
        ];
        for method in methods {
            let plan = LamEzonePlan::auto(ny, nx, method).unwrap();
            assert!(is_fft_smooth(plan.geometry.ny_ext));
            assert!(is_fft_smooth(plan.geometry.nx_ext));

            // f64 exact C+I preservation and round-trip
            let ext64 = plan.extend(&inp64, nfields).unwrap();
            let cropped64 = plan.crop(&ext64, nfields).unwrap();
            assert_eq!(cropped64, inp64, "C+I f64 mismatch for {method:?}");

            // f32 exact C+I preservation and round-trip
            let ext32 = plan.extend(&inp32, nfields).unwrap();
            let cropped32 = plan.crop(&ext32, nfields).unwrap();
            assert_eq!(cropped32, inp32, "C+I f32 mismatch for {method:?}");

            // Bit-exact constant preservation even with huge DC offset (101325.0 Pa)
            let const64 = vec![101_325.125_f64; ny * nx];
            let ext_c64 = plan.extend(&const64, 1).unwrap();
            assert!(
                ext_c64.iter().all(|&v| v == 101_325.125_f64),
                "constant f64 drift for {method:?}"
            );
            let const32 = vec![101_325.25_f32; ny * nx];
            let ext_c32 = plan.extend(&const32, 1).unwrap();
            assert!(
                ext_c32.iter().all(|&v| v == 101_325.25_f32),
                "constant f32 drift for {method:?}"
            );
        }
    }

    #[test]
    fn periodic_c0_c1_seam_smoothness_and_gibbs_suppression() {
        let ny = 48;
        let nx = 64;
        let dx = 2500.0;
        let dy = 2500.0;

        // Smooth non-periodic 2D atmospheric front + meridional/zonal ramp
        let mut field = vec![0.0_f64; ny * nx];
        let mut true_df_dx = vec![0.0_f64; ny * nx];
        let mut true_df_dy = vec![0.0_f64; ny * nx];
        for j in 0..ny {
            let y = j as f64;
            for i in 0..nx {
                let x = i as f64;
                let tx = (x - 32.0) / 10.0;
                let ty = (y - 24.0) / 8.0;
                field[j * nx + i] =
                    2.0 * (x / nx as f64) - 1.5 * (y / ny as f64) + tx.tanh() * (0.5 * ty).cos();
                let sech2 = 1.0 / (tx.cosh() * tx.cosh());
                true_df_dx[j * nx + i] = (2.0 / nx as f64 + (sech2 / 10.0) * (0.5 * ty).cos()) / dx;
                true_df_dy[j * nx + i] =
                    (-1.5 / ny as f64 - tx.tanh() * (0.5 * ty).sin() * (0.5 / 8.0)) / dy;
            }
        }

        // Baseline: naive unextended Bi-Fourier filter & derivatives
        let naive_plan = LamSpectralPlan::build(nx, ny, dx, dy, nx * 3 / 8, ny * 3 / 8).unwrap();
        let mut naive_filt = vec![0.0_f64; ny * nx];
        naive_plan
            .filter_grid_into(
                &field,
                1,
                &LamFilterKind::EllipticTruncation,
                &mut naive_filt,
            )
            .unwrap();
        let mut naive_dx = vec![0.0_f64; ny * nx];
        let mut naive_dy = vec![0.0_f64; ny * nx];
        naive_plan
            .derivatives_grid_into(&field, 1, &mut naive_dx, &mut naive_dy)
            .unwrap();
        let naive_filt_err = field
            .iter()
            .zip(&naive_filt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let naive_dx_err = true_df_dx
            .iter()
            .zip(&naive_dx)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        for method in [
            EzoneMethod::Boyd { scale: 2.0 },
            EzoneMethod::BoydTanh { scale: 2.0 },
            EzoneMethod::Spline,
            EzoneMethod::Cosine,
            EzoneMethod::Seam {
                mixing_width: Some(12),
                mix_scale: 2.0,
                boyd_scale: 2.0,
            },
        ] {
            let ez = LamEzonePlan::new(ny, nx, 16, 16, method).unwrap();
            let g = ez.geometry;
            let ext = ez.extend(&field, 1).unwrap();

            // Check C^1 continuity across both X seams (right edge nx-1 -> nx, wrap nx_ext-1 -> 0)
            for j in 0..g.ny_ext {
                let row = &ext[j * g.nx_ext..(j + 1) * g.nx_ext];
                let d_in_r = row[nx - 1] - row[nx - 2];
                let d_seam_r = row[nx] - row[nx - 1];
                assert!(
                    (d_seam_r - d_in_r).abs() < 0.05,
                    "{method:?} right X seam slope jump at row {j}: in={d_in_r}, seam={d_seam_r}"
                );
                let d_in_l = row[1] - row[0];
                let d_seam_l = row[0] - row[g.nx_ext - 1];
                assert!(
                    (d_seam_l - d_in_l).abs() < 0.05,
                    "{method:?} left X wrap slope jump at row {j}: in={d_in_l}, seam={d_seam_l}"
                );
            }

            // Chained E-zone -> Bi-Fourier filter & derivatives -> crop C+I
            let spec_plan = LamSpectralPlan::build(
                g.nx_ext,
                g.ny_ext,
                dx,
                dy,
                g.nx_ext * 3 / 8,
                g.ny_ext * 3 / 8,
            )
            .unwrap();
            let mut ext_filt = vec![0.0_f64; g.ny_ext * g.nx_ext];
            spec_plan
                .filter_grid_into(&ext, 1, &LamFilterKind::EllipticTruncation, &mut ext_filt)
                .unwrap();
            let filt_ci = ez.crop(&ext_filt, 1).unwrap();
            let ez_filt_err = field
                .iter()
                .zip(&filt_ci)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);

            let mut ext_dx = vec![0.0_f64; g.ny_ext * g.nx_ext];
            let mut ext_dy = vec![0.0_f64; g.ny_ext * g.nx_ext];
            spec_plan
                .derivatives_grid_into(&ext, 1, &mut ext_dx, &mut ext_dy)
                .unwrap();
            let dx_ci = ez.crop(&ext_dx, 1).unwrap();
            let ez_dx_err = true_df_dx
                .iter()
                .zip(&dx_ci)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);

            assert!(
                ez_filt_err < naive_filt_err / 100.0,
                "{method:?} filter Gibbs reduction insufficient: ez={ez_filt_err:.3e} vs naive={naive_filt_err:.3e}"
            );
            assert!(
                ez_dx_err < naive_dx_err / 50.0,
                "{method:?} derivative Gibbs reduction insufficient: ez={ez_dx_err:.3e} vs naive={naive_dx_err:.3e}"
            );
        }
    }

    #[test]
    fn edge_dimensions_offsets_and_validation() {
        // Tiny domains 1x1, 2x2, 3x3 and single-axis / zero E-zone across default & SEAM
        for (ny, nx, ey, ex) in [
            (1, 1, 4, 4),
            (2, 2, 6, 8),
            (3, 3, 5, 7),
            (8, 10, 0, 6),
            (8, 10, 6, 0),
            (8, 10, 0, 0),
        ] {
            let inp: Vec<f64> = (0..(ny * nx)).map(|k| 10.0 + 0.5 * k as f64).collect();
            for method in [
                EzoneMethod::default(),
                EzoneMethod::Seam {
                    mixing_width: Some(4),
                    mix_scale: 2.0,
                    boyd_scale: 2.0,
                },
            ] {
                let ext = lam_extend_ezone(&inp, 1, ny, nx, ey, ex, method).unwrap();
                assert_eq!(ext.len(), (ny + ey) * (nx + ex));
                let cropped = lam_crop_ci_domain(&ext, 1, ny + ey, nx + ex, ny, nx, 0, 0).unwrap();
                assert_eq!(cropped, inp);
            }
        }

        // Non-zero crop offset
        let full: Vec<f64> = (0..48).map(|k| k as f64).collect();
        let sub = lam_crop_ci_domain(&full, 1, 6, 8, 3, 4, 2, 3).unwrap();
        assert_eq!(sub.len(), 12);
        assert_eq!(sub[0], (2 * 8 + 3) as f64);
        assert_eq!(sub[11], (4 * 8 + 6) as f64);

        // Empty batch
        let empty: Vec<f64> = Vec::new();
        let ext_empty = lam_extend_ezone(&empty, 0, 8, 8, 4, 4, EzoneMethod::Spline).unwrap();
        assert!(ext_empty.is_empty());

        // Error cases
        assert!(LamEzonePlan::new(0, 8, 4, 4, EzoneMethod::Spline).is_err());
        assert!(LamEzonePlan::for_target_shape(16, 16, 12, 20, EzoneMethod::Spline).is_err());
        assert!(EzoneMethod::parse("unknown_method", None).is_err());
        assert!(EzoneMethod::parse("boyd", Some(-1.0)).is_err());
        assert!(EzoneMethod::parse_with_seam("seam", Some(2.0), Some(4), Some(0.0)).is_err());
        assert!(EzoneMethod::parse_with_seam("seam", Some(f64::NAN), None, None).is_err());
        assert!(lam_crop_ci_domain(&full, 1, 6, 8, 5, 4, 2, 0).is_err());
    }

    #[test]
    fn seam_extension_matches_eseam_formula_and_handles_mixing_bounds() {
        // Direct 1D comparison against upstream ESEAM mixing + Boyd erf formula
        let nx = 24_usize;
        let ex = 10_usize;
        let k_seam = 6_usize;
        let l_mix = 1.8_f64;
        let l_boyd = 2.2_f64;
        let row: Vec<f64> = (0..nx)
            .map(|i| 285.0 + 3.5 * ((i as f64) * 0.23).sin() + 0.4 * (i as f64))
            .collect();
        let method = EzoneMethod::Seam {
            mixing_width: Some(k_seam),
            mix_scale: l_mix,
            boyd_scale: l_boyd,
        };
        let ext = lam_extend_ezone(&row, 1, 1, nx, 0, ex, method).unwrap();
        assert_eq!(&ext[..nx], &row[..]);

        let erf_win = |x: f64| -> f64 {
            if x <= 0.0 {
                0.5 * erfc_f64(-x)
            } else {
                1.0 - 0.5 * erfc_f64(x)
            }
        };
        let mix_w = |d: usize| -> f64 {
            let zx = (d as f64) / ((ex.min(k_seam) + 1) as f64);
            if zx < 1.0 {
                erf_win(l_mix * (1.0 - 2.0 * zx) / (4.0 * zx * (1.0 - zx)).sqrt())
            } else {
                0.0
            }
        };
        let boyd_w = |d: usize| -> f64 {
            let zx = (d as f64) / ((ex + 1) as f64);
            erf_win(l_boyd * (1.0 - 2.0 * zx) / (4.0 * zx * (1.0 - zx)).sqrt())
        };
        for k in 0..ex {
            let d_left = ex - k;
            let d_right = k + 1;
            let sym_l = row[d_left];
            let asym_l = 2.0 * row[0] - row[d_left];
            let sym_r = row[nx - 1 - d_right];
            let asym_r = 2.0 * row[nx - 1] - row[nx - 1 - d_right];
            let expected = (asym_l * mix_w(d_left) + sym_l * (1.0 - mix_w(d_left)))
                * boyd_w(d_left)
                + (asym_r * mix_w(d_right) + sym_r * (1.0 - mix_w(d_right))) * boyd_w(d_right);
            assert!(
                (ext[nx + k] - expected).abs() < 1.0e-12,
                "k={k}: got={}, expected={expected}",
                ext[nx + k]
            );
        }

        // k_seam == 0 reduces strictly to pure symmetric reflection weighted by Boyd envelope
        let pure_sym = EzoneMethod::Seam {
            mixing_width: Some(0),
            mix_scale: 2.0,
            boyd_scale: l_boyd,
        };
        let ext_sym = lam_extend_ezone(&row, 1, 1, nx, 0, ex, pure_sym).unwrap();
        for k in 0..ex {
            let d_left = ex - k;
            let d_right = k + 1;
            let expected = row[d_left] * boyd_w(d_left) + row[nx - 1 - d_right] * boyd_w(d_right);
            assert!((ext_sym[nx + k] - expected).abs() < 1.0e-12);
        }

        // f32 finite & C+I bit-exactness with 2D corner extension
        let f32_2d: Vec<f32> = (0..12 * 16)
            .map(|k| 1000.0_f32 + 0.1_f32 * k as f32)
            .collect();
        let ext32 = lam_extend_ezone(
            &f32_2d,
            1,
            12,
            16,
            8,
            8,
            EzoneMethod::parse("seam", Some(2.0)).unwrap(),
        )
        .unwrap();
        assert!(ext32.iter().all(|v| v.is_finite()));
        let back32 = lam_crop_ci_domain(&ext32, 1, 20, 24, 12, 16, 0, 0).unwrap();
        assert_eq!(back32, f32_2d);
    }
}

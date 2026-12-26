//! Pure-Rust ocean vertical coordinate interpolation and seawater density kernels
//! for ERA6 / coupled ocean-atmosphere reanalysis readiness (`NEMO`/`ORCA`, `ORAS5`,
//! `GLORYS`, `ROMS`, `MOM6`, `CMIP6`).
//!
//! All kernels execute column-tiled (`VERTICAL_TILE_COLS = 256`) with Rayon parallelism,
//! zero full-grid scratch allocations, native `f32`/`f64` support, and strict seafloor
//! bathymetry / `NaN` masking:
//! - **Potential density diagnostics** ([`ocean_potential_density`],
//!   [`ocean_potential_density_typed`]): TEOS-10 75-term rational polynomial
//!   (Roquet et al. 2015), UNESCO 1983 EOS-80 (Fofonoff & Millard 1983), and
//!   Jackett & McDougall (1995) potential-temperature EOS-80.
//! - **Depth (`z` / `z*`) ↔ terrain-following (`sigma` / `s`) interpolation**
//!   ([`ocean_vertical_interp_depth`], [`ocean_vertical_interp_depth_strided`],
//!   [`ocean_vertical_interp_sigma_strided`]): piecewise linear and shape-preserving
//!   Fritsch–Carlson monotone cubic Hermite (PCHIP).
//! - **Conservative layer-thickness remapping**
//!   ([`ocean_conservative_remap_depth`], [`ocean_conservative_remap_depth_strided`]):
//!   exact overlap-weighted remapping over cell interfaces `[z_{k-1/2}, z_{k+1/2}]`
//!   preserving partial bottom cells (`e3t`) and column heat/salt content to `< 1e-13`.
//! - **Isopycnal (`sigma_theta` / `sigma_0`, `sigma_2`, `sigma_4`) interpolation**
//!   ([`ocean_vertical_interp_isopycnal`], [`ocean_vertical_interp_isopycnal_strided`]):
//!   remaps ocean tracers and depth `z` onto potential-density surfaces with configurable
//!   mixed-layer inversion handling (`FirstCrossing`, `DeepestCrossing`, `MonotoneEnvelope`),
//!   surface outcropping, seafloor incropping, and bathymetry masking.

use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::pp_chain::should_parallelize;

/// Seawater equation of state for [`ocean_potential_density`] / [`ocean_potential_density_typed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OceanEos {
    /// TEOS-10 75-term specific-volume polynomial (Roquet et al. 2015) taking
    /// `(SA [g/kg], CT [deg C], p [dbar])`.
    Teos10,
    /// UNESCO 1983 EOS-80 (Fofonoff & Millard 1983 / Millero & Poisson 1981) taking
    /// `(S [psu], T [deg C], p [dbar])`.
    Eos80,
    /// Jackett & McDougall (1995) EOS-80 formulated in surface-referenced potential
    /// temperature taking `(S [psu], theta_0 [deg C], p_ref [dbar])`.
    JackettMcDougall95,
}

/// Interpolation kernel along ocean vertical columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OceanDepthMethod {
    /// Piecewise linear interpolation.
    Linear,
    /// Shape-preserving monotone cubic Hermite (Fritsch–Carlson PCHIP) interpolation.
    Pchip,
}

/// Extrapolation behavior outside the wet ocean column `[z_top, z_bottom]` or
/// density range `[sigma_min, sigma_max]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OceanExtrapolateMode {
    /// Return `NaN` outside the valid ocean column (outcrops, incrops, below seafloor).
    Nan,
    /// Clamp to the nearest valid wet boundary value (still strictly `NaN` below an
    /// explicit `bottom_depth` seafloor mask).
    Clamp,
}

/// Handling of non-monotonic mixed-layer density inversions during isopycnal interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsopycnalInversionMode {
    /// Select the first (shallowest) crossing from the sea surface downward.
    FirstCrossing,
    /// Select the deepest (last) crossing approaching from the seafloor upward.
    DeepestCrossing,
    /// Construct a statically stabilized non-decreasing cumulative-maximum density
    /// envelope (`sigma_env[k] = max_{j <= k} sigma[j]`) from the surface downward.
    MonotoneEnvelope,
}

/// Zero-copy coordinate / field layout for strided `(n_outer, nlev, n_inner)` execution.
#[derive(Debug, Clone, Copy)]
pub enum StridedLayout<'a, T> {
    /// Shared 1D level profile `(nlev,)` broadcast across all columns without copying.
    Uniform1D(&'a [T]),
    /// Time-invariant spatial field `(nlev, n_inner)` shared across `n_outer`.
    Spatial2D(&'a [T]),
    /// Full `(n_outer, nlev, n_inner)` C-contiguous field.
    Full3D(&'a [T]),
}

/// Zero-copy 2D horizontal surface layout (`bathymetry`, `ssh`) for `(n_outer, n_inner)`.
#[derive(Debug, Clone, Copy)]
pub enum SurfaceLayout<'a, T> {
    /// Time-invariant `(n_inner,)` field shared across `n_outer`.
    Spatial1D(&'a [T]),
    /// Full `(n_outer, n_inner)` field.
    Full2D(&'a [T]),
}

impl<'a, T: FullposFloat> SurfaceLayout<'a, T> {
    pub(crate) fn validate(&self, n_outer: usize, n_inner: usize, name: &str) -> Result<()> {
        let expected = match self {
            Self::Spatial1D(_) => n_inner,
            Self::Full2D(_) => n_outer * n_inner,
        };
        let actual = match self {
            Self::Spatial1D(s) | Self::Full2D(s) => s.len(),
        };
        if actual != expected {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {expected}"),
                actual.to_string(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn get_f64(&self, outer: usize, col: usize, n_inner: usize) -> f64 {
        match self {
            Self::Spatial1D(s) => s[col].to_f64(),
            Self::Full2D(s) => s[outer * n_inner + col].to_f64(),
        }
    }
}

impl<'a, T: FullposFloat> StridedLayout<'a, T> {
    pub(crate) fn validate(
        &self,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        name: &str,
    ) -> Result<()> {
        let expected = match self {
            Self::Uniform1D(_) => nlev,
            Self::Spatial2D(_) => nlev * n_inner,
            Self::Full3D(_) => n_outer * nlev * n_inner,
        };
        let actual = match self {
            Self::Uniform1D(s) | Self::Spatial2D(s) | Self::Full3D(s) => s.len(),
        };
        if actual != expected {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {expected}"),
                actual.to_string(),
            ));
        }
        Ok(())
    }

    /// Gather a tile of `tile_len` columns starting at `col_start` into column-major
    /// per-column buffers `dst[local_j * nlev + k]`, leaving `Uniform1D` untouched.
    #[inline]
    pub(crate) fn gather_tile(
        &self,
        outer: usize,
        col_start: usize,
        tile_len: usize,
        nlev: usize,
        n_inner: usize,
        dst: &mut [f64],
    ) {
        match *self {
            Self::Uniform1D(_) => {}
            Self::Spatial2D(s) => {
                if n_inner == 1 {
                    for k in 0..nlev {
                        dst[k] = s[k].to_f64();
                    }
                } else {
                    for k in 0..nlev {
                        let row = &s[k * n_inner + col_start..k * n_inner + col_start + tile_len];
                        for (lj, &val) in row.iter().enumerate() {
                            dst[lj * nlev + k] = val.to_f64();
                        }
                    }
                }
            }
            Self::Full3D(s) => {
                if n_inner == 1 {
                    let base = outer * nlev;
                    for (k, &val) in s[base..base + nlev].iter().enumerate() {
                        dst[k] = val.to_f64();
                    }
                } else {
                    let outer_base = outer * nlev * n_inner;
                    for k in 0..nlev {
                        let row_start = outer_base + k * n_inner + col_start;
                        let row = &s[row_start..row_start + tile_len];
                        for (lj, &val) in row.iter().enumerate() {
                            dst[lj * nlev + k] = val.to_f64();
                        }
                    }
                }
            }
        }
    }
}

/// Split a `(n_outer, nout, n_inner)` output buffer into disjoint `(outer, ColTileMut)` tasks.
fn collect_strided_col_tiles<'a, T>(
    out: &'a mut [T],
    n_outer: usize,
    nout: usize,
    n_inner: usize,
    tile_cols: usize,
) -> Result<Vec<(usize, fullpos_core::ColTileMut<'a, T>)>> {
    if tile_cols == 0 {
        return Err(FullposError::InvalidArgument(
            "tile_cols must be > 0".to_string(),
        ));
    }
    let slab_len = nout.checked_mul(n_inner).ok_or_else(|| {
        FullposError::InvalidArgument(format!(
            "nout ({nout}) * n_inner ({n_inner}) overflows usize"
        ))
    })?;
    let expected = n_outer.checked_mul(slab_len).ok_or_else(|| {
        FullposError::InvalidArgument(format!(
            "n_outer ({n_outer}) * slab_len ({slab_len}) overflows usize"
        ))
    })?;
    if out.len() != expected {
        return Err(FullposError::DimensionMismatch {
            expected: format!("{expected} ({n_outer} x {nout} x {n_inner})"),
            actual: out.len().to_string(),
        });
    }
    if n_outer == 0 || slab_len == 0 {
        return Ok(Vec::new());
    }
    let n_tiles_inner = n_inner.div_ceil(tile_cols);
    let cap = n_outer.checked_mul(n_tiles_inner).ok_or_else(|| {
        FullposError::InvalidArgument(format!(
            "n_outer ({n_outer}) * n_tiles_inner ({n_tiles_inner}) overflows usize"
        ))
    })?;
    let mut tasks = Vec::with_capacity(cap);
    for (outer, slab) in out.chunks_exact_mut(slab_len).enumerate() {
        for tile in fullpos_core::split_col_tiles(slab, nout, n_inner, tile_cols)? {
            tasks.push((outer, tile));
        }
    }
    Ok(tasks)
}

/// Scatter column-major `out_tile` (`tile.width() * nout`) into level-major `ColTileMut`.
#[inline]
fn scatter_tile_out<T: FullposFloat>(
    tile: &mut fullpos_core::ColTileMut<'_, T>,
    out_tile: &[f64],
    nout: usize,
) {
    for m in 0..nout {
        let row = tile.level_mut(m);
        for (lj, dst) in row.iter_mut().enumerate() {
            *dst = T::from_f64(out_tile[lj * nout + m]);
        }
    }
}

// ============================================================================
// 1. Equations of State: TEOS-10 (Roquet et al. 2015), EOS-80 (UNESCO 1983),
//    and Jackett & McDougall (1995)
// ============================================================================

/// Evaluate TEOS-10 75-term specific volume `v(SA, CT, p)` [m^3 kg^-1] (Roquet et al. 2015).
///
/// Matches the official TEOS-10 GSW-C `gsw_specvol(sa, ct, p)` bit-for-bit.
#[inline]
pub(crate) fn teos10_specvol_point(sa: f64, ct: f64, p_dbar: f64) -> f64 {
    const GSW_SFAC: f64 = 0.0248826675584615;
    const OFFSET: f64 = 5.971840214030754e-1;

    const V000: f64 = 1.0769995862e-3;
    const V001: f64 = -6.0799143809e-5;
    const V002: f64 = 9.9856169219e-6;
    const V003: f64 = -1.1309361437e-6;
    const V004: f64 = 1.0531153080e-7;
    const V005: f64 = -1.2647261286e-8;
    const V006: f64 = 1.9613503930e-9;

    const V010: f64 = -3.1038981976e-4;
    const V011: f64 = 2.4262468747e-5;
    const V012: f64 = -5.8484432984e-7;
    const V013: f64 = 3.6310188515e-7;
    const V014: f64 = -1.1147125423e-7;

    const V020: f64 = 6.6928067038e-4;
    const V021: f64 = -3.4792460974e-5;
    const V022: f64 = -4.8122251597e-6;
    const V023: f64 = 1.6746303780e-8;

    const V030: f64 = -8.5047933937e-4;
    const V031: f64 = 3.7470777305e-5;
    const V032: f64 = 4.9263106998e-6;

    const V040: f64 = 5.8086069943e-4;
    const V041: f64 = -1.7322218612e-5;
    const V042: f64 = -1.7811974727e-6;

    const V050: f64 = -2.1092370507e-4;
    const V051: f64 = 3.0927427253e-6;
    const V060: f64 = 3.1932457305e-5;

    const V100: f64 = -1.5649734675e-5;
    const V101: f64 = 1.8505765429e-5;
    const V102: f64 = -1.1736386731e-6;
    const V103: f64 = -3.6527006553e-7;
    const V104: f64 = 3.1454099902e-7;

    const V110: f64 = 3.5009599764e-5;
    const V111: f64 = -9.5677088156e-6;
    const V112: f64 = -5.5699154557e-6;
    const V113: f64 = -2.7295696237e-7;

    const V120: f64 = -4.3592678561e-5;
    const V121: f64 = 1.1100834765e-5;
    const V122: f64 = 5.4620748834e-6;

    const V130: f64 = 3.4532461828e-5;
    const V131: f64 = -9.8447117844e-6;
    const V132: f64 = -1.3544185627e-6;

    const V140: f64 = -1.1959409788e-5;
    const V141: f64 = 2.5909225260e-6;
    const V150: f64 = 1.3864594581e-6;

    const V200: f64 = 2.7762106484e-5;
    const V201: f64 = -1.1716606853e-5;
    const V202: f64 = 2.1305028740e-6;
    const V203: f64 = 2.8695905159e-7;

    const V210: f64 = -3.7435842344e-5;
    const V211: f64 = -2.3678308361e-7;
    const V212: f64 = 3.9137387080e-7;

    const V220: f64 = 3.5907822760e-5;
    const V221: f64 = 2.9283346295e-6;
    const V222: f64 = -6.5731104067e-7;

    const V230: f64 = -1.8698584187e-5;
    const V231: f64 = -4.8826139200e-7;
    const V240: f64 = 3.8595339244e-6;

    const V300: f64 = -1.6521159259e-5;
    const V301: f64 = 7.9279656173e-6;
    const V302: f64 = -4.6132540037e-7;

    const V310: f64 = 2.4141479483e-5;
    const V311: f64 = -3.4558773655e-6;
    const V312: f64 = 7.7618888092e-9;

    const V320: f64 = -1.4353633048e-5;
    const V321: f64 = 3.1655306078e-7;
    const V330: f64 = 2.2863324556e-6;

    const V400: f64 = 6.9111322702e-6;
    const V401: f64 = -3.4102187482e-6;
    const V402: f64 = -6.3352916514e-8;

    const V410: f64 = -8.7595873154e-6;
    const V411: f64 = 1.2956717783e-6;
    const V420: f64 = 4.3703680598e-6;

    const V500: f64 = -8.0539615540e-7;
    const V501: f64 = 5.0736766814e-7;
    const V510: f64 = -3.3052758900e-7;
    const V600: f64 = 2.0543094268e-7;

    let xs_arg = GSW_SFAC * sa + OFFSET;
    if xs_arg <= 0.0 {
        return f64::NAN;
    }
    let xs = xs_arg.sqrt();
    let ys = ct * 0.025;
    let z = p_dbar * 1.0e-4;

    let p0 = V000
        + xs * (V010 + xs * (V020 + xs * (V030 + xs * (V040 + xs * (V050 + V060 * xs)))))
        + ys * (V100
            + xs * (V110 + xs * (V120 + xs * (V130 + xs * (V140 + V150 * xs))))
            + ys * (V200
                + xs * (V210 + xs * (V220 + xs * (V230 + V240 * xs)))
                + ys * (V300
                    + xs * (V310 + xs * (V320 + V330 * xs))
                    + ys * (V400
                        + xs * (V410 + V420 * xs)
                        + ys * (V500 + V510 * xs + V600 * ys)))));

    if z == 0.0 {
        return p0;
    }

    p0 + z
        * (V001
            + xs * (V011 + xs * (V021 + xs * (V031 + xs * (V041 + V051 * xs))))
            + ys * (V101
                + xs * (V111 + xs * (V121 + xs * (V131 + V141 * xs)))
                + ys * (V201
                    + xs * (V211 + xs * (V221 + V231 * xs))
                    + ys * (V301 + xs * (V311 + V321 * xs) + ys * (V401 + V411 * xs + V501 * ys))))
            + z * (V002
                + xs * (V012 + xs * (V022 + xs * (V032 + V042 * xs)))
                + ys * (V102
                    + xs * (V112 + xs * (V122 + V132 * xs))
                    + ys * (V202 + xs * (V212 + V222 * xs) + ys * (V302 + V312 * xs + V402 * ys)))
                + z * (V003
                    + xs * (V013 + V023 * xs)
                    + ys * (V103 + V113 * xs + V203 * ys)
                    + z * (V004 + V014 * xs + V104 * ys + z * (V005 + V006 * z)))))
}

/// Evaluate 1-atmosphere EOS-80 density `rho(S, T, 0)` [kg m^-3] (Millero & Poisson 1981 /
/// UNESCO 1983 Technical Paper No. 44).
#[inline]
fn eos80_rho_1atm(s: f64, sr: f64, t: f64) -> f64 {
    let rho_w = 999.842594
        + t * (6.793952e-2
            + t * (-9.095290e-3 + t * (1.001685e-4 + t * (-1.120083e-6 + t * 6.536332e-9))));
    let b = 8.24493e-1 + t * (-4.0899e-3 + t * (7.6438e-5 + t * (-8.2467e-7 + t * 5.3875e-9)));
    let c = -5.72466e-3 + t * (1.0227e-4 - t * 1.6546e-6);
    const D: f64 = 4.8314e-4;
    rho_w + s * (b + sr * c + D * s)
}

/// Evaluate UNESCO 1983 EOS-80 seawater density `rho(S, T, p)` [kg m^-3].
#[inline]
fn eos80_unesco83_rho_point(s: f64, t: f64, p_dbar: f64) -> f64 {
    if s < -1.0e-6 {
        return f64::NAN;
    }
    let s_safe = s.max(0.0);
    let sr = s_safe.sqrt();
    let rho0 = eos80_rho_1atm(s_safe, sr, t);
    if p_dbar == 0.0 {
        return rho0;
    }
    let p = p_dbar * 0.1; // dbar -> bar
    let kw = 19652.21 + t * (148.4206 + t * (-2.327105 + t * (1.360477e-2 - t * 5.155288e-5)));
    let aw = 3.239908 + t * (1.43713e-3 + t * (1.16092e-4 - t * 5.77905e-7));
    let bw = 8.50935e-5 + t * (-6.12293e-6 + t * 5.2787e-8);

    let k0 = kw
        + s_safe
            * (54.6746
                + t * (-0.603459 + t * (1.09987e-2 - t * 6.1670e-5))
                + sr * (7.944e-2 + t * (1.6483e-2 - t * 5.3009e-4)));
    let a = aw + s_safe * (2.2838e-3 + t * (-1.0981e-5 - t * 1.6078e-6) + sr * 1.91075e-4);
    let b = bw + s_safe * (-9.9348e-7 + t * (2.0816e-8 + t * 9.1697e-10));

    let k = k0 + p * (a + p * b);
    let denom = 1.0 - p / k;
    if denom <= 0.0 || !denom.is_finite() {
        f64::NAN
    } else {
        rho0 / denom
    }
}

/// Evaluate Jackett & McDougall (1995) potential-temperature EOS-80 density
/// `rho(S, theta_0, p_ref)` [kg m^-3].
#[inline]
fn eos80_jm95_rho_point(s: f64, theta: f64, p_dbar: f64) -> f64 {
    if s < -1.0e-6 {
        return f64::NAN;
    }
    let s_safe = s.max(0.0);
    let sr = s_safe.sqrt();
    let rho0 = eos80_rho_1atm(s_safe, sr, theta);
    if p_dbar == 0.0 {
        return rho0;
    }
    let p = p_dbar * 0.1; // dbar -> bar
    let kw = 19659.33
        + theta * (144.4304 + theta * (-1.706103 + theta * (9.648704e-3 - theta * 4.190253e-5)));
    let k0 = kw
        + s_safe
            * (52.84855
                + theta * (-0.3101089 + theta * (6.283263e-3 - theta * 5.084188e-5))
                + sr * (0.3886640 + theta * (9.085835e-3 - theta * 4.619924e-4)));
    let a = 3.186519
        + theta * (2.212276e-2 + theta * (-2.984642e-4 + theta * 1.956415e-6))
        + s_safe * (6.704388e-3 + theta * (-1.847318e-4 + theta * 2.059331e-7) + sr * 1.480266e-4);
    let b = 2.102898e-4
        + theta * (-1.202016e-5 + theta * 1.394680e-7)
        + s_safe * (-2.040237e-6 + theta * (6.128773e-8 + theta * 6.207323e-10));

    let k = k0 + p * (a + p * b);
    let denom = 1.0 - p / k;
    if denom <= 0.0 || !denom.is_finite() {
        f64::NAN
    } else {
        rho0 / denom
    }
}

/// Evaluate seawater density `rho` (when `anomaly == false`) or potential density anomaly
/// `sigma = rho - 1000` (when `anomaly == true`) [kg m^-3] at a single point.
#[inline]
pub fn ocean_potential_density_point(
    temperature: f64,
    salinity: f64,
    pressure_dbar: f64,
    eos: OceanEos,
    anomaly: bool,
) -> f64 {
    if !temperature.is_finite() || !salinity.is_finite() || !pressure_dbar.is_finite() {
        return f64::NAN;
    }
    let rho = match eos {
        OceanEos::Teos10 => {
            if salinity < -1.0e-6 {
                return f64::NAN;
            }
            let v = teos10_specvol_point(salinity.max(0.0), temperature, pressure_dbar);
            if v > 0.0 && v.is_finite() {
                1.0 / v
            } else {
                f64::NAN
            }
        }
        OceanEos::Eos80 => eos80_unesco83_rho_point(salinity, temperature, pressure_dbar),
        OceanEos::JackettMcDougall95 => eos80_jm95_rho_point(salinity, temperature, pressure_dbar),
    };
    if anomaly {
        rho - 1000.0
    } else {
        rho
    }
}

/// Compute ocean seawater density `rho` or potential density anomaly `sigma = rho - 1000`
/// [kg m^-3] in native `f32`/`f64` with zero full-grid scratch allocations.
pub fn ocean_potential_density_typed<T: FullposFloat>(
    temperature: &[T],
    salinity: &[T],
    pressure_dbar: Option<&[T]>,
    p_ref_dbar: f64,
    eos: OceanEos,
    anomaly: bool,
) -> Result<Vec<T>> {
    let n = temperature.len();
    if salinity.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("salinity length {n}"),
            salinity.len().to_string(),
        ));
    }
    if let Some(p) = pressure_dbar {
        if p.len() != n {
            return Err(FullposError::dim_mismatch(
                format!("pressure length {n}"),
                p.len().to_string(),
            ));
        }
    } else if !p_ref_dbar.is_finite() || p_ref_dbar < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "p_ref_dbar must be finite and >= 0, got {p_ref_dbar}"
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut out = vec![T::ZERO; n];
    const CHUNK: usize = 4096;

    let run_chunk = |start: usize, dst: &mut [T]| {
        let len = dst.len();
        let t_sl = &temperature[start..start + len];
        let s_sl = &salinity[start..start + len];
        if let Some(p_all) = pressure_dbar {
            let p_sl = &p_all[start..start + len];
            for i in 0..len {
                let val = ocean_potential_density_point(
                    t_sl[i].to_f64(),
                    s_sl[i].to_f64(),
                    p_sl[i].to_f64(),
                    eos,
                    anomaly,
                );
                dst[i] = T::from_f64(val);
            }
        } else {
            for i in 0..len {
                let val = ocean_potential_density_point(
                    t_sl[i].to_f64(),
                    s_sl[i].to_f64(),
                    p_ref_dbar,
                    eos,
                    anomaly,
                );
                dst[i] = T::from_f64(val);
            }
        }
    };

    if should_parallelize(n) {
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(ci, chunk)| run_chunk(ci * CHUNK, chunk));
    } else {
        run_chunk(0, &mut out);
    }

    Ok(out)
}

/// Double-precision wrapper around [`ocean_potential_density_typed`] (`kg m-3` or anomaly).
///
/// Supports `OceanEos::Teos10` (`(SA, CT, p)`), `OceanEos::Eos80` (`(S, T, p)`), and
/// `OceanEos::JackettMcDougall95` (`(S, theta_0, p_ref)`).
pub fn ocean_potential_density(
    temperature: &[f64],
    salinity: &[f64],
    pressure_dbar: Option<&[f64]>,
    p_ref_dbar: f64,
    eos: OceanEos,
    anomaly: bool,
) -> Result<Vec<f64>> {
    ocean_potential_density_typed(
        temperature,
        salinity,
        pressure_dbar,
        p_ref_dbar,
        eos,
        anomaly,
    )
}

// ============================================================================
// 2. Shared Monotone Cubic Hermite (Fritsch-Carlson PCHIP) & Linear Primitives
// ============================================================================

/// Non-centered three-point shape-preserving endpoint derivative (Fritsch-Carlson / Moler).
#[inline(always)]
pub(crate) fn pchip_edge_slope(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    if m0 == 0.0 {
        return 0.0;
    }
    let mut d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if d.signum() != m0.signum() {
        d = 0.0;
    } else if m0.signum() != m1.signum() && d.abs() > 3.0 * m0.abs() {
        d = 3.0 * m0;
    }
    d
}

/// Interior weighted harmonic-mean slope for Fritsch–Carlson monotone PCHIP.
#[inline(always)]
pub(crate) fn pchip_interior_slope(h_prev: f64, h_curr: f64, m_prev: f64, m_curr: f64) -> f64 {
    if m_prev == 0.0 || m_curr == 0.0 || (m_prev > 0.0) != (m_curr > 0.0) {
        0.0
    } else {
        let w1 = 2.0 * h_curr + h_prev;
        let w2 = h_curr + 2.0 * h_prev;
        (w1 + w2) / (w1 / m_prev + w2 / m_curr)
    }
}

/// Compute Fritsch–Carlson (1980) / Fritsch–Butland (1984) monotone PCHIP derivatives
/// on strictly increasing knots `x[0..n]` with values `y[0..n]`.
#[inline]
fn compute_pchip_derivatives(x: &[f64], y: &[f64], d: &mut [f64]) {
    let n = x.len();
    debug_assert_eq!(n, y.len());
    debug_assert!(d.len() >= n);
    if n == 0 {
        return;
    }
    if n == 1 {
        d[0] = 0.0;
        return;
    }
    if n == 2 {
        let slope = (y[1] - y[0]) / (x[1] - x[0]);
        d[0] = slope;
        d[1] = slope;
        return;
    }

    let mut h_prev = x[1] - x[0];
    let mut m_prev = (y[1] - y[0]) / h_prev;
    let h1 = x[2] - x[1];
    let m1 = (y[2] - y[1]) / h1;
    d[0] = pchip_edge_slope(h_prev, h1, m_prev, m1);

    for i in 1..(n - 1) {
        let h_curr = x[i + 1] - x[i];
        let m_curr = (y[i + 1] - y[i]) / h_curr;
        d[i] = pchip_interior_slope(h_prev, h_curr, m_prev, m_curr);
        h_prev = h_curr;
        m_prev = m_curr;
    }

    let h_last = x[n - 1] - x[n - 2];
    let m_last = (y[n - 1] - y[n - 2]) / h_last;
    let h_pen = x[n - 2] - x[n - 3];
    let m_pen = (y[n - 2] - y[n - 3]) / h_pen;
    d[n - 1] = pchip_edge_slope(h_last, h_pen, m_last, m_pen);
}

/// Evaluate cubic Hermite polynomial on `[x0, x1]` at `xq`.
#[inline(always)]
pub(crate) fn eval_hermite(x0: f64, x1: f64, y0: f64, y1: f64, d0: f64, d1: f64, xq: f64) -> f64 {
    let h = x1 - x0;
    let t = (xq - x0) / h;
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    let h00 = (1.0 + 2.0 * t) * u2;
    let h10 = t * u2;
    let h01 = t2 * (3.0 - 2.0 * t);
    let h11 = t2 * (t - 1.0);
    h00 * y0 + h10 * (h * d0) + h01 * y1 + h11 * (h * d1)
}

/// Evaluate linear or PCHIP interpolation on a single strictly increasing wet run
/// `(x[0..n], y[0..n])` with precomputed PCHIP derivatives `d[0..n]` (when `method == Pchip`),
/// using a sliding bracket cursor for `O(n + nout)` complexity on monotonic targets.
#[inline]
fn eval_monotone_run(
    x: &[f64],
    y: &[f64],
    d: &[f64],
    xq: f64,
    method: OceanDepthMethod,
    cursor: &mut usize,
) -> f64 {
    let n = x.len();
    debug_assert!(n >= 2);
    if xq == x[0] {
        *cursor = 0;
        return y[0];
    }
    if xq == x[n - 1] {
        *cursor = n - 2;
        return y[n - 1];
    }

    let mut i = (*cursor).min(n - 2);
    if !(x[i] <= xq && xq <= x[i + 1]) {
        if xq > x[i + 1] {
            while i + 1 < n - 1 && x[i + 1] < xq {
                i += 1;
            }
            if !(x[i] <= xq && xq <= x[i + 1]) {
                let p = x.partition_point(|&v| v <= xq);
                i = p.saturating_sub(1).min(n - 2);
            }
        } else {
            let p = x.partition_point(|&v| v <= xq);
            i = p.saturating_sub(1).min(n - 2);
        }
        *cursor = i;
    }

    if xq == x[i] {
        return y[i];
    }
    if xq == x[i + 1] {
        return y[i + 1];
    }
    match method {
        OceanDepthMethod::Linear => {
            let t = (xq - x[i]) / (x[i + 1] - x[i]);
            (1.0 - t) * y[i] + t * y[i + 1]
        }
        OceanDepthMethod::Pchip => eval_hermite(x[i], x[i + 1], y[i], y[i + 1], d[i], d[i + 1], xq),
    }
}

/// Validate a 1D uniform coordinate slice is finite and strictly monotonic, returning
/// `sign = +1.0` if ascending or `-1.0` if descending.
fn validate_uniform_monotonic_1d<T: FullposFloat>(z: &[T], name: &str) -> Result<f64> {
    if z.is_empty() {
        return Err(FullposError::InvalidArgument(format!(
            "{name} must be non-empty"
        )));
    }
    let z0 = z[0].to_f64();
    if !z0.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "{name}[0] must be finite, got {z0}"
        )));
    }
    if z.len() == 1 {
        return Ok(1.0);
    }
    let z1 = z[1].to_f64();
    if !z1.is_finite() || z1 == z0 {
        return Err(FullposError::InvalidArgument(format!(
            "{name} must be finite and strictly monotonic (got {z0}, {z1})"
        )));
    }
    let sign = if z1 > z0 { 1.0 } else { -1.0 };
    let mut prev = sign * z1;
    for (k, &zk) in z.iter().enumerate().skip(2) {
        let cur_raw = zk.to_f64();
        if !cur_raw.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "{name}[{k}] must be finite, got {cur_raw}"
            )));
        }
        let cur = sign * cur_raw;
        if cur <= prev {
            return Err(FullposError::InvalidArgument(format!(
                "{name} must be strictly monotonic at index {k}"
            )));
        }
        prev = cur;
    }
    Ok(sign)
}

// ============================================================================
// 3. Depth (z / z*) <-> Terrain-Following (sigma / s) Column Interpolation
// ============================================================================

/// Reusable per-thread scratch workspace for depth and isopycnal column kernels.
struct DepthColScratch {
    /// Wet source coordinates transformed to strictly increasing order (`sign * z`).
    sx: Vec<f64>,
    /// Wet source values aligned with `sx`.
    vy: Vec<f64>,
    /// PCHIP derivatives aligned with `sx`.
    dy: Vec<f64>,
    /// Contiguous wet run boundaries `(start_in_sx, end_in_sx)`.
    runs: Vec<(usize, usize)>,
}

impl DepthColScratch {
    fn new(nlev: usize) -> Self {
        Self {
            sx: Vec::with_capacity(nlev),
            vy: Vec::with_capacity(nlev),
            dy: vec![0.0; nlev],
            runs: Vec::with_capacity(4),
        }
    }
}

/// Check whether `h` represents a land/dry bathymetry mask (`NaN`, `0.0`, or `< 0.0` on
/// positive-downward grids).
#[inline(always)]
pub(crate) fn is_land_bathymetry(h: f64, positive_down: bool) -> bool {
    !h.is_finite() || h == 0.0 || (positive_down && h < 0.0)
}

/// Check whether `z_val` lies strictly below the seafloor `bottom_depth` (accounting for
/// coordinate sign: positive-downward `z > H` or positive-upward `z < -|H|`, with 4-ULP guard).
#[inline]
pub(crate) fn is_below_seafloor(z_val: f64, bottom_depth: f64, positive_down: bool) -> bool {
    if positive_down {
        let tol = 4.0 * f64::EPSILON * bottom_depth.abs();
        z_val > bottom_depth + tol
    } else {
        // Accept both positive depth H (> 0 -> seafloor at -H) and negative elevation (-H)
        let floor_z = if bottom_depth > 0.0 {
            -bottom_depth
        } else {
            bottom_depth
        };
        let tol = 4.0 * f64::EPSILON * floor_z.abs();
        z_val < floor_z - tol
    }
}

/// Core per-column depth interpolation routine (Linear or PCHIP) with strict bathymetry
/// and interior-gap `NaN` masking.
#[allow(clippy::too_many_arguments)]
fn interp_depth_column(
    src_z: &[f64],
    src_v: &[f64],
    dst_z: &[f64],
    out: &mut [f64],
    method: OceanDepthMethod,
    extrapolate: OceanExtrapolateMode,
    known_sign: Option<f64>,
    bottom_depth: Option<f64>,
    positive_down: bool,
    scratch: &mut DepthColScratch,
) -> Result<()> {
    let nlev = src_z.len();
    let nout = dst_z.len();

    if let Some(h) = bottom_depth {
        if is_land_bathymetry(h, positive_down) {
            out.fill(f64::NAN);
            return Ok(());
        }
    }

    // Pass 1: find column sign (if not pre-known from 1D src_z) and collect contiguous wet runs.
    scratch.sx.clear();
    scratch.vy.clear();
    scratch.runs.clear();

    let mut sign = known_sign.unwrap_or(0.0);
    if sign == 0.0 {
        let mut first_wet_z: Option<f64> = None;
        for k in 0..nlev {
            let zk = src_z[k];
            let vk = src_v[k];
            if !zk.is_finite() || !vk.is_finite() {
                continue;
            }
            if let Some(h) = bottom_depth {
                if is_below_seafloor(zk, h, positive_down) {
                    continue;
                }
            }
            if let Some(z0) = first_wet_z {
                if zk != z0 {
                    sign = if zk > z0 { 1.0 } else { -1.0 };
                    break;
                }
            } else {
                first_wet_z = Some(zk);
            }
        }
        if sign == 0.0 {
            sign = 1.0;
        }
    }

    let mut in_run = false;
    let mut run_start = 0usize;
    let mut prev_sx = f64::NEG_INFINITY;

    for k in 0..nlev {
        let zk = src_z[k];
        let vk = src_v[k];
        let wet = zk.is_finite()
            && vk.is_finite()
            && bottom_depth
                .map(|h| !is_below_seafloor(zk, h, positive_down))
                .unwrap_or(true);
        if wet {
            let sx_k = sign * zk;
            if !scratch.sx.is_empty() && sx_k <= prev_sx {
                return Err(FullposError::InvalidArgument(format!(
                    "ocean depth coordinate must be strictly monotonic across wet levels (got {zk} after {})",
                    sign * prev_sx
                )));
            }
            if !in_run {
                run_start = scratch.sx.len();
                in_run = true;
            }
            scratch.sx.push(sx_k);
            scratch.vy.push(vk);
            prev_sx = sx_k;
        } else if in_run {
            scratch.runs.push((run_start, scratch.sx.len()));
            in_run = false;
        }
    }
    if in_run {
        scratch.runs.push((run_start, scratch.sx.len()));
    }

    let n_wet = scratch.sx.len();
    if n_wet == 0 {
        out.fill(f64::NAN);
        return Ok(());
    }

    if n_wet == 1 {
        let sx0 = scratch.sx[0];
        let v0 = scratch.vy[0];
        let tol = 1.0e-12 * sx0.abs().max(1.0);
        for m in 0..nout {
            let zt = dst_z[m];
            if !zt.is_finite()
                || bottom_depth
                    .map(|h| is_below_seafloor(zt, h, positive_down))
                    .unwrap_or(false)
            {
                out[m] = f64::NAN;
            } else if (sign * zt - sx0).abs() <= tol || extrapolate == OceanExtrapolateMode::Clamp {
                out[m] = v0;
            } else {
                out[m] = f64::NAN;
            }
        }
        return Ok(());
    }

    if method == OceanDepthMethod::Pchip {
        if scratch.dy.len() < n_wet {
            scratch.dy.resize(n_wet, 0.0);
        }
        for &(r0, r1) in &scratch.runs {
            compute_pchip_derivatives(
                &scratch.sx[r0..r1],
                &scratch.vy[r0..r1],
                &mut scratch.dy[r0..r1],
            );
        }
    }

    let sx_first = scratch.sx[0];
    let sx_last = scratch.sx[n_wet - 1];
    let v_first = scratch.vy[0];
    let v_last = scratch.vy[n_wet - 1];

    // Fast path: single contiguous wet ocean column (99.9% of real ocean columns).
    if scratch.runs.len() == 1 {
        let mut cursor = 0usize;
        for m in 0..nout {
            let zt = dst_z[m];
            if !zt.is_finite()
                || bottom_depth
                    .map(|h| is_below_seafloor(zt, h, positive_down))
                    .unwrap_or(false)
            {
                out[m] = f64::NAN;
                continue;
            }
            let szt = sign * zt;
            if szt < sx_first {
                out[m] = match extrapolate {
                    OceanExtrapolateMode::Nan => f64::NAN,
                    OceanExtrapolateMode::Clamp => v_first,
                };
            } else if szt > sx_last {
                out[m] = match extrapolate {
                    OceanExtrapolateMode::Nan => f64::NAN,
                    OceanExtrapolateMode::Clamp => v_last,
                };
            } else {
                out[m] = eval_monotone_run(
                    &scratch.sx,
                    &scratch.vy,
                    &scratch.dy,
                    szt,
                    method,
                    &mut cursor,
                );
            }
        }
        return Ok(());
    }

    // General path: multiple wet runs separated by interior masked (`NaN`) levels.
    // Never bridge across a masked gap.
    for m in 0..nout {
        let zt = dst_z[m];
        if !zt.is_finite()
            || bottom_depth
                .map(|h| is_below_seafloor(zt, h, positive_down))
                .unwrap_or(false)
        {
            out[m] = f64::NAN;
            continue;
        }
        let szt = sign * zt;
        if szt < sx_first {
            out[m] = match extrapolate {
                OceanExtrapolateMode::Nan => f64::NAN,
                OceanExtrapolateMode::Clamp => v_first,
            };
            continue;
        }
        if szt > sx_last {
            out[m] = match extrapolate {
                OceanExtrapolateMode::Nan => f64::NAN,
                OceanExtrapolateMode::Clamp => v_last,
            };
            continue;
        }
        let mut val = f64::NAN;
        for &(r0, r1) in &scratch.runs {
            let rx = &scratch.sx[r0..r1];
            let ry = &scratch.vy[r0..r1];
            let rd = &scratch.dy[r0..r1];
            if szt < rx[0] {
                break;
            }
            if szt <= rx[rx.len() - 1] {
                if rx.len() == 1 {
                    let tol = 1.0e-12 * rx[0].abs().max(1.0);
                    if (szt - rx[0]).abs() <= tol {
                        val = ry[0];
                    }
                } else {
                    let mut cursor = 0usize;
                    val = eval_monotone_run(rx, ry, rd, szt, method, &mut cursor);
                }
                break;
            }
        }
        out[m] = val;
    }

    Ok(())
}

/// Infer whether depth coordinates are positive-downward (`true`) or positive-upward (`false`).
fn infer_positive_down<T: FullposFloat>(src_z: StridedLayout<'_, T>) -> bool {
    let slice = match src_z {
        StridedLayout::Uniform1D(s) | StridedLayout::Spatial2D(s) | StridedLayout::Full3D(s) => s,
    };
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let step = (slice.len() / 2048).max(1);
    for &v in slice.iter().step_by(step) {
        let x = v.to_f64();
        if x.is_finite() {
            min_v = min_v.min(x);
            max_v = max_v.max(x);
        }
    }
    if (!min_v.is_finite() || !max_v.is_finite()) && step > 1 {
        for &v in slice.iter() {
            let x = v.to_f64();
            if x.is_finite() {
                min_v = min_v.min(x);
                max_v = max_v.max(x);
            }
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        return true;
    }
    // Positive-upward elevation grids have predominantly negative values (`-H .. zeta`).
    !(min_v < 0.0 && (max_v <= 0.0 || max_v.abs() < min_v.abs()))
}

/// Strided `(n_outer, nlev, n_inner)` ocean depth interpolation (`Linear` or `PCHIP`)
/// with zero full-grid transpose copies and column-tiled Rayon parallelism.
#[allow(clippy::too_many_arguments)]
pub fn ocean_vertical_interp_depth_strided<T: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    src_z: StridedLayout<'_, T>,
    dst_z: StridedLayout<'_, T>,
    nout: usize,
    method: OceanDepthMethod,
    extrapolate: OceanExtrapolateMode,
    bottom_depth: Option<SurfaceLayout<'_, T>>,
    positive_down: Option<bool>,
) -> Result<Vec<T>> {
    if n_outer == 0 || nlev == 0 || n_inner == 0 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "ocean_vertical_interp_depth requires non-zero dimensions, got ({n_outer}, {nlev}, {n_inner}) -> nout={nout}"
        )));
    }
    let expected_vals = n_outer * nlev * n_inner;
    if values.len() != expected_vals {
        return Err(FullposError::dim_mismatch(
            format!("values length {expected_vals}"),
            values.len().to_string(),
        ));
    }
    src_z.validate(n_outer, nlev, n_inner, "src_z")?;
    dst_z.validate(n_outer, nout, n_inner, "dst_z")?;
    if let Some(ref b) = bottom_depth {
        b.validate(n_outer, n_inner, "bottom_depth")?;
    }

    let known_sign = match src_z {
        StridedLayout::Uniform1D(s) => Some(validate_uniform_monotonic_1d(s, "src_z")?),
        _ => None,
    };
    let pos_down = positive_down.unwrap_or_else(|| infer_positive_down(src_z));

    let uniform_src_z: Vec<f64> = match src_z {
        StridedLayout::Uniform1D(s) => s.iter().map(|v| v.to_f64()).collect(),
        _ => Vec::new(),
    };
    let uniform_dst_z: Vec<f64> = match dst_z {
        StridedLayout::Uniform1D(s) => s.iter().map(|v| v.to_f64()).collect(),
        _ => Vec::new(),
    };

    let mut out = vec![T::ZERO; n_outer * nout * n_inner];

    // Fast path: level-last contiguous columns `(ncol = n_outer, nlev)` with `n_inner == 1`.
    if n_inner == 1 {
        let ncol = n_outer;
        let run_tile = |col_start: usize, out_chunk: &mut [T]| -> Result<()> {
            let tile_cols = out_chunk.len() / nout;
            let mut scratch = DepthColScratch::new(nlev);
            let mut src_v_col = vec![0.0_f64; nlev];
            let mut src_z_col = if uniform_src_z.is_empty() {
                vec![0.0_f64; nlev]
            } else {
                Vec::new()
            };
            let mut dst_z_col = if uniform_dst_z.is_empty() {
                vec![0.0_f64; nout]
            } else {
                Vec::new()
            };
            let mut out_col = vec![0.0_f64; nout];

            for lj in 0..tile_cols {
                let j = col_start + lj;
                let v_row = &values[j * nlev..(j + 1) * nlev];
                for k in 0..nlev {
                    src_v_col[k] = v_row[k].to_f64();
                }
                let sz_slice: &[f64] = match src_z {
                    StridedLayout::Uniform1D(_) => &uniform_src_z,
                    StridedLayout::Spatial2D(s) => {
                        for k in 0..nlev {
                            src_z_col[k] = s[k].to_f64();
                        }
                        &src_z_col
                    }
                    StridedLayout::Full3D(s) => {
                        let row = &s[j * nlev..(j + 1) * nlev];
                        for k in 0..nlev {
                            src_z_col[k] = row[k].to_f64();
                        }
                        &src_z_col
                    }
                };
                let dz_slice: &[f64] = match dst_z {
                    StridedLayout::Uniform1D(_) => &uniform_dst_z,
                    StridedLayout::Spatial2D(s) => {
                        for m in 0..nout {
                            dst_z_col[m] = s[m].to_f64();
                        }
                        &dst_z_col
                    }
                    StridedLayout::Full3D(s) => {
                        let row = &s[j * nout..(j + 1) * nout];
                        for m in 0..nout {
                            dst_z_col[m] = row[m].to_f64();
                        }
                        &dst_z_col
                    }
                };
                let b_h = bottom_depth.map(|b| b.get_f64(j, 0, 1));
                interp_depth_column(
                    sz_slice,
                    &src_v_col,
                    dz_slice,
                    &mut out_col,
                    method,
                    extrapolate,
                    known_sign,
                    b_h,
                    pos_down,
                    &mut scratch,
                )?;
                let dst_row = &mut out_chunk[lj * nout..(lj + 1) * nout];
                for m in 0..nout {
                    dst_row[m] = T::from_f64(out_col[m]);
                }
            }
            Ok(())
        };

        if should_parallelize(ncol * nlev.max(nout)) {
            let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
            out.par_chunks_mut(vertical_tile * nout)
                .enumerate()
                .try_for_each(|(ti, chunk)| run_tile(ti * vertical_tile, chunk))?;
        } else {
            run_tile(0, &mut out)?;
        }
        return Ok(out);
    }

    // General strided path: `(n_outer, nlev, n_inner)` with L1/L2 column-tile gather/scatter.
    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
    let tasks = collect_strided_col_tiles(&mut out, n_outer, nout, n_inner, vertical_tile)?;

    struct TileBufs {
        val_tile: Vec<f64>,
        sz_tile: Vec<f64>,
        dz_tile: Vec<f64>,
        out_tile: Vec<f64>,
        scratch: DepthColScratch,
    }

    let make_bufs = || TileBufs {
        val_tile: vec![0.0; vertical_tile * nlev],
        sz_tile: if uniform_src_z.is_empty() {
            vec![0.0; vertical_tile * nlev]
        } else {
            Vec::new()
        },
        dz_tile: if uniform_dst_z.is_empty() {
            vec![0.0; vertical_tile * nout]
        } else {
            Vec::new()
        },
        out_tile: vec![0.0; vertical_tile * nout],
        scratch: DepthColScratch::new(nlev),
    };

    let run_strided_tile = |bufs: &mut TileBufs,
                            (outer, mut tile): (usize, fullpos_core::ColTileMut<'_, T>)|
     -> Result<()> {
        let col_start = tile.col_start();
        let tile_len = tile.width();

        StridedLayout::Full3D(values).gather_tile(
            outer,
            col_start,
            tile_len,
            nlev,
            n_inner,
            &mut bufs.val_tile,
        );
        if uniform_src_z.is_empty() {
            src_z.gather_tile(outer, col_start, tile_len, nlev, n_inner, &mut bufs.sz_tile);
        }
        if uniform_dst_z.is_empty() {
            dst_z.gather_tile(outer, col_start, tile_len, nout, n_inner, &mut bufs.dz_tile);
        }

        for lj in 0..tile_len {
            let v_col = &bufs.val_tile[lj * nlev..(lj + 1) * nlev];
            let sz_col = if uniform_src_z.is_empty() {
                &bufs.sz_tile[lj * nlev..(lj + 1) * nlev]
            } else {
                &uniform_src_z
            };
            let dz_col = if uniform_dst_z.is_empty() {
                &bufs.dz_tile[lj * nout..(lj + 1) * nout]
            } else {
                &uniform_dst_z
            };
            let o_col = &mut bufs.out_tile[lj * nout..(lj + 1) * nout];
            let b_h = bottom_depth.map(|b| b.get_f64(outer, col_start + lj, n_inner));
            interp_depth_column(
                sz_col,
                v_col,
                dz_col,
                o_col,
                method,
                extrapolate,
                known_sign,
                b_h,
                pos_down,
                &mut bufs.scratch,
            )?;
        }

        scatter_tile_out(&mut tile, &bufs.out_tile, nout);
        Ok(())
    };

    if should_parallelize(n_outer * n_inner * nlev.max(nout)) {
        tasks
            .into_par_iter()
            .try_for_each_init(make_bufs, run_strided_tile)?;
    } else {
        let mut bufs = make_bufs();
        for task in tasks {
            run_strided_tile(&mut bufs, task)?;
        }
    }

    Ok(out)
}

/// Convenience 2D `(ncol, nlev)` ocean depth interpolation kernel (`f32`/`f64`).
///
/// Dispatches `OceanDepthMethod::Linear` or Fritsch–Carlson monotone `Pchip` with strict
/// `NaN` masking below `bottom_depth`; see [`ocean_vertical_interp_depth_strided`].
#[allow(clippy::too_many_arguments)]
pub fn ocean_vertical_interp_depth<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    src_z: StridedLayout<'_, T>,
    dst_z: StridedLayout<'_, T>,
    nout: usize,
    method: OceanDepthMethod,
    extrapolate: OceanExtrapolateMode,
    bottom_depth: Option<&[T]>,
) -> Result<Vec<T>> {
    ocean_vertical_interp_depth_strided(
        values,
        ncol,
        nlev,
        1,
        src_z,
        dst_z,
        nout,
        method,
        extrapolate,
        bottom_depth.map(SurfaceLayout::Full2D),
        None,
    )
}

// ============================================================================
// 4. Conservative Layer-Thickness Remapping over [z_{k-1/2}, z_{k+1/2}]
// ============================================================================

/// Core per-column conservative layer-thickness remapping kernel (`O(nlev + nout)` two-pointer sweep).
///
/// Handles arbitrary ascending or descending source/target interfaces, partial bottom cells (`e3t`),
/// zero-thickness collapsed layers, and seafloor `NaN` masks while conserving wet column integral
/// `sum_m out_m * dz_wet_m == sum_k v_k * dz_k` to machine precision (`< 1e-14`).
fn conservative_remap_column(
    src_edges: &[f64],
    src_v: &[f64],
    dst_edges: &[f64],
    out: &mut [f64],
    bottom_depth: Option<f64>,
    positive_down: bool,
    src_a: &mut Vec<f64>,
    src_b: &mut Vec<f64>,
    src_val: &mut Vec<f64>,
) -> Result<()> {
    let nlev = src_v.len();
    let nout = out.len();

    if let Some(h) = bottom_depth {
        if is_land_bathymetry(h, positive_down) {
            out.fill(f64::NAN);
            return Ok(());
        }
    }

    // Determine source edge ordering (ascending vs descending) across finite wet cells.
    let mut src_asc = true;
    for k in 0..nlev {
        let e0 = src_edges[k];
        let e1 = src_edges[k + 1];
        if e0.is_finite() && e1.is_finite() && e0 != e1 {
            src_asc = e1 > e0;
            break;
        }
    }

    // Collect valid wet source cells in ascending interval order `[a_k, b_k]` (`a_k < b_k`).
    src_a.clear();
    src_b.clear();
    src_val.clear();

    let clip_floor = bottom_depth.map(|h| {
        if positive_down {
            (f64::NEG_INFINITY, h)
        } else {
            let floor_z = if h > 0.0 { -h } else { h };
            (floor_z, f64::INFINITY)
        }
    });

    let mut prev_b = f64::NEG_INFINITY;
    for step in 0..nlev {
        let k = if src_asc { step } else { nlev - 1 - step };
        let vk = src_v[k];
        if !vk.is_finite() {
            continue;
        }
        let e0 = src_edges[k];
        let e1 = src_edges[k + 1];
        if !e0.is_finite() || !e1.is_finite() {
            continue;
        }
        let (mut a, mut b) = if src_asc { (e0, e1) } else { (e1, e0) };
        if b < a {
            return Err(FullposError::InvalidArgument(format!(
                "source cell edges must be monotonic across wet levels (cell {k}: [{e0}, {e1}])"
            )));
        }
        if a < prev_b - 1.0e-12 * prev_b.abs().max(1.0) {
            return Err(FullposError::InvalidArgument(format!(
                "overlapping or non-monotonic source cell edges near cell {k}"
            )));
        }
        if let Some((lo, hi)) = clip_floor {
            a = a.max(lo);
            b = b.min(hi);
        }
        if b > a {
            src_a.push(a);
            src_b.push(b);
            src_val.push(vk);
            prev_b = b;
        }
    }

    if src_a.is_empty() {
        out.fill(f64::NAN);
        return Ok(());
    }

    // Determine target edge ordering (ascending vs descending).
    let mut dst_asc = true;
    for m in 0..nout {
        let e0 = dst_edges[m];
        let e1 = dst_edges[m + 1];
        if e0.is_finite() && e1.is_finite() && e0 != e1 {
            dst_asc = e1 > e0;
            break;
        }
    }

    let n_src = src_a.len();
    let mut k_start = 0usize;
    let mut prev_d = f64::NEG_INFINITY;

    for step in 0..nout {
        let m = if dst_asc { step } else { nout - 1 - step };
        let e0 = dst_edges[m];
        let e1 = dst_edges[m + 1];
        if !e0.is_finite() || !e1.is_finite() {
            out[m] = f64::NAN;
            continue;
        }
        let (mut c, mut d) = if dst_asc { (e0, e1) } else { (e1, e0) };
        if d < c {
            return Err(FullposError::InvalidArgument(format!(
                "target cell edges must be monotonic (cell {m}: [{e0}, {e1}])"
            )));
        }
        if c < prev_d - 1.0e-12 * prev_d.abs().max(1.0) {
            return Err(FullposError::InvalidArgument(format!(
                "overlapping or non-monotonic target cell edges near cell {m}"
            )));
        }
        prev_d = d;
        if let Some((lo, hi)) = clip_floor {
            c = c.max(lo);
            d = d.min(hi);
        }
        if d <= c {
            out[m] = f64::NAN;
            continue;
        }

        while k_start < n_src && src_b[k_start] <= c {
            k_start += 1;
        }
        let mut k = k_start;
        let mut den = 0.0_f64;
        let mut num_delta = 0.0_f64;
        let mut v_ref = 0.0_f64;
        let mut has_ref = false;

        while k < n_src && src_a[k] < d {
            let ov = src_b[k].min(d) - src_a[k].max(c);
            if ov > 0.0 {
                let vk = src_val[k];
                if !has_ref {
                    v_ref = vk;
                    has_ref = true;
                }
                num_delta += (vk - v_ref) * ov;
                den += ov;
            }
            k += 1;
        }

        out[m] = if den > 0.0 {
            v_ref + num_delta / den
        } else {
            f64::NAN
        };
    }

    Ok(())
}

/// Strided `(n_outer, nlev, n_inner)` conservative layer-thickness remapping kernel
/// (`src_edges` has `nlev + 1` interfaces, `dst_edges` has `nout + 1` interfaces).
#[allow(clippy::too_many_arguments)]
pub fn ocean_conservative_remap_depth_strided<T: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    src_edges: StridedLayout<'_, T>,
    dst_edges: StridedLayout<'_, T>,
    nout: usize,
    bottom_depth: Option<SurfaceLayout<'_, T>>,
    positive_down: Option<bool>,
) -> Result<Vec<T>> {
    if n_outer == 0 || nlev == 0 || n_inner == 0 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "ocean_conservative_remap_depth requires non-zero dimensions, got ({n_outer}, {nlev}, {n_inner}) -> nout={nout}"
        )));
    }
    let expected_vals = n_outer * nlev * n_inner;
    if values.len() != expected_vals {
        return Err(FullposError::dim_mismatch(
            format!("values length {expected_vals}"),
            values.len().to_string(),
        ));
    }
    src_edges.validate(n_outer, nlev + 1, n_inner, "src_edges")?;
    dst_edges.validate(n_outer, nout + 1, n_inner, "dst_edges")?;
    if let Some(ref b) = bottom_depth {
        b.validate(n_outer, n_inner, "bottom_depth")?;
    }

    let pos_down = positive_down.unwrap_or_else(|| infer_positive_down(src_edges));
    let uniform_src_e: Vec<f64> = match src_edges {
        StridedLayout::Uniform1D(s) => s.iter().map(|v| v.to_f64()).collect(),
        _ => Vec::new(),
    };
    let uniform_dst_e: Vec<f64> = match dst_edges {
        StridedLayout::Uniform1D(s) => s.iter().map(|v| v.to_f64()).collect(),
        _ => Vec::new(),
    };

    let mut out = vec![T::ZERO; n_outer * nout * n_inner];

    if n_inner == 1 {
        let ncol = n_outer;
        let run_tile = |col_start: usize, out_chunk: &mut [T]| -> Result<()> {
            let tile_cols = out_chunk.len() / nout;
            let mut src_v_col = vec![0.0_f64; nlev];
            let mut src_e_col = if uniform_src_e.is_empty() {
                vec![0.0_f64; nlev + 1]
            } else {
                Vec::new()
            };
            let mut dst_e_col = if uniform_dst_e.is_empty() {
                vec![0.0_f64; nout + 1]
            } else {
                Vec::new()
            };
            let mut out_col = vec![0.0_f64; nout];
            let mut src_a = Vec::with_capacity(nlev);
            let mut src_b = Vec::with_capacity(nlev);
            let mut src_val = Vec::with_capacity(nlev);

            for lj in 0..tile_cols {
                let j = col_start + lj;
                let v_row = &values[j * nlev..(j + 1) * nlev];
                for k in 0..nlev {
                    src_v_col[k] = v_row[k].to_f64();
                }
                let se: &[f64] = match src_edges {
                    StridedLayout::Uniform1D(_) => &uniform_src_e,
                    StridedLayout::Spatial2D(s) => {
                        for k in 0..=nlev {
                            src_e_col[k] = s[k].to_f64();
                        }
                        &src_e_col
                    }
                    StridedLayout::Full3D(s) => {
                        let row = &s[j * (nlev + 1)..(j + 1) * (nlev + 1)];
                        for k in 0..=nlev {
                            src_e_col[k] = row[k].to_f64();
                        }
                        &src_e_col
                    }
                };
                let de: &[f64] = match dst_edges {
                    StridedLayout::Uniform1D(_) => &uniform_dst_e,
                    StridedLayout::Spatial2D(s) => {
                        for m in 0..=nout {
                            dst_e_col[m] = s[m].to_f64();
                        }
                        &dst_e_col
                    }
                    StridedLayout::Full3D(s) => {
                        let row = &s[j * (nout + 1)..(j + 1) * (nout + 1)];
                        for m in 0..=nout {
                            dst_e_col[m] = row[m].to_f64();
                        }
                        &dst_e_col
                    }
                };
                let b_h = bottom_depth.map(|b| b.get_f64(j, 0, 1));
                conservative_remap_column(
                    se,
                    &src_v_col,
                    de,
                    &mut out_col,
                    b_h,
                    pos_down,
                    &mut src_a,
                    &mut src_b,
                    &mut src_val,
                )?;
                let dst_row = &mut out_chunk[lj * nout..(lj + 1) * nout];
                for m in 0..nout {
                    dst_row[m] = T::from_f64(out_col[m]);
                }
            }
            Ok(())
        };

        if should_parallelize(ncol * nlev.max(nout)) {
            let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
            out.par_chunks_mut(vertical_tile * nout)
                .enumerate()
                .try_for_each(|(ti, chunk)| run_tile(ti * vertical_tile, chunk))?;
        } else {
            run_tile(0, &mut out)?;
        }
        return Ok(out);
    }

    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
    let tasks = collect_strided_col_tiles(&mut out, n_outer, nout, n_inner, vertical_tile)?;

    struct ConsBufs {
        val_tile: Vec<f64>,
        se_tile: Vec<f64>,
        de_tile: Vec<f64>,
        out_tile: Vec<f64>,
        src_a: Vec<f64>,
        src_b: Vec<f64>,
        src_val: Vec<f64>,
    }

    let make_bufs = || ConsBufs {
        val_tile: vec![0.0; vertical_tile * nlev],
        se_tile: if uniform_src_e.is_empty() {
            vec![0.0; vertical_tile * (nlev + 1)]
        } else {
            Vec::new()
        },
        de_tile: if uniform_dst_e.is_empty() {
            vec![0.0; vertical_tile * (nout + 1)]
        } else {
            Vec::new()
        },
        out_tile: vec![0.0; vertical_tile * nout],
        src_a: Vec::with_capacity(nlev),
        src_b: Vec::with_capacity(nlev),
        src_val: Vec::with_capacity(nlev),
    };

    let run_tile = |bufs: &mut ConsBufs,
                    (outer, mut tile): (usize, fullpos_core::ColTileMut<'_, T>)|
     -> Result<()> {
        let col_start = tile.col_start();
        let tile_len = tile.width();

        StridedLayout::Full3D(values).gather_tile(
            outer,
            col_start,
            tile_len,
            nlev,
            n_inner,
            &mut bufs.val_tile,
        );
        if uniform_src_e.is_empty() {
            src_edges.gather_tile(
                outer,
                col_start,
                tile_len,
                nlev + 1,
                n_inner,
                &mut bufs.se_tile,
            );
        }
        if uniform_dst_e.is_empty() {
            dst_edges.gather_tile(
                outer,
                col_start,
                tile_len,
                nout + 1,
                n_inner,
                &mut bufs.de_tile,
            );
        }

        for lj in 0..tile_len {
            let v_col = &bufs.val_tile[lj * nlev..(lj + 1) * nlev];
            let se = if uniform_src_e.is_empty() {
                &bufs.se_tile[lj * (nlev + 1)..(lj + 1) * (nlev + 1)]
            } else {
                &uniform_src_e
            };
            let de = if uniform_dst_e.is_empty() {
                &bufs.de_tile[lj * (nout + 1)..(lj + 1) * (nout + 1)]
            } else {
                &uniform_dst_e
            };
            let o_col = &mut bufs.out_tile[lj * nout..(lj + 1) * nout];
            let b_h = bottom_depth.map(|b| b.get_f64(outer, col_start + lj, n_inner));
            conservative_remap_column(
                se,
                v_col,
                de,
                o_col,
                b_h,
                pos_down,
                &mut bufs.src_a,
                &mut bufs.src_b,
                &mut bufs.src_val,
            )?;
        }

        scatter_tile_out(&mut tile, &bufs.out_tile, nout);
        Ok(())
    };

    if should_parallelize(n_outer * n_inner * nlev.max(nout)) {
        tasks
            .into_par_iter()
            .try_for_each_init(make_bufs, run_tile)?;
    } else {
        let mut bufs = make_bufs();
        for task in tasks {
            run_tile(&mut bufs, task)?;
        }
    }

    Ok(out)
}

/// Convenience 2D `(ncol, nlev)` conservative ocean thickness remapping kernel (`f32`/`f64`).
///
/// Integrates over cell interfaces `src_edges` -> `dst_edges`, preserving partial bottom
/// cells (`e3t`) and column heat/salt content to `< 1e-13`.
pub fn ocean_conservative_remap_depth<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    src_edges: StridedLayout<'_, T>,
    dst_edges: StridedLayout<'_, T>,
    nout: usize,
    bottom_depth: Option<&[T]>,
) -> Result<Vec<T>> {
    ocean_conservative_remap_depth_strided(
        values,
        ncol,
        nlev,
        1,
        src_edges,
        dst_edges,
        nout,
        bottom_depth.map(SurfaceLayout::Full2D),
        None,
    )
}

// ============================================================================
// 5. Terrain-Following (ROMS / NEMO sigma / s-coordinate) On-the-Fly Support
// ============================================================================

/// Compute physical depth column `z_col[0..ns]` from dimensionless terrain-following
/// `s_levels` (`[-1, 0]` or `[0, 1]`), bathymetry `h` (> 0), optional free-surface height
/// `zeta`, stretching curve `cs`, critical depth `hc`, and ROMS `vtransform` (`1` or `2`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_sigma_depth_col(
    s_up: &[f64],
    c_up: Option<&[f64]>,
    h: f64,
    zeta: f64,
    hc: f64,
    vtransform: u8,
    positive_down: bool,
    dst: &mut [f64],
) {
    let ns = s_up.len();
    if !h.is_finite() || h <= 0.0 || !zeta.is_finite() {
        dst[..ns].fill(f64::NAN);
        return;
    }
    let sign = if positive_down { -1.0 } else { 1.0 };
    match c_up {
        None => {
            let depth_total = zeta + h;
            for k in 0..ns {
                let mut z_up = zeta + depth_total * s_up[k];
                if s_up[k] <= -1.0 {
                    z_up = z_up.max(-h);
                }
                dst[k] = sign * z_up;
            }
        }
        Some(cs) => {
            if vtransform == 1 {
                let inv_h = 1.0 / h;
                for k in 0..ns {
                    let z0 = hc * s_up[k] + (h - hc) * cs[k];
                    let mut z_up = z0 + zeta * (1.0 + z0 * inv_h);
                    if s_up[k] <= -1.0 && cs[k] <= -1.0 {
                        z_up = z_up.max(-h);
                    }
                    dst[k] = sign * z_up;
                }
            } else {
                let inv_hc_h = 1.0 / (hc + h);
                let depth_total = zeta + h;
                for k in 0..ns {
                    let s_stretch = (hc * s_up[k] + h * cs[k]) * inv_hc_h;
                    let mut z_up = zeta + depth_total * s_stretch;
                    if s_up[k] <= -1.0 && cs[k] <= -1.0 {
                        z_up = z_up.max(-h);
                    }
                    dst[k] = sign * z_up;
                }
            }
        }
    }
}

/// Normalize user `s_levels` (`[-1, 0]` or `[0, 1]`) and optional `cs` into ROMS-standard
/// `s_up in [-1, 0]` (0 at surface, -1 at seafloor).
fn normalize_sigma_levels<T: FullposFloat>(
    s_levels: &[T],
    cs: Option<&[T]>,
    hc: f64,
    vtransform: u8,
) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
    if s_levels.is_empty() {
        return Err(FullposError::InvalidArgument(
            "s_levels must be non-empty".to_string(),
        ));
    }
    if vtransform != 1 && vtransform != 2 {
        return Err(FullposError::InvalidArgument(format!(
            "vtransform must be 1 or 2, got {vtransform}"
        )));
    }
    if !hc.is_finite() || hc < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "hc must be finite and >= 0, got {hc}"
        )));
    }

    let mut min_s = f64::INFINITY;
    let mut max_s = f64::NEG_INFINITY;
    let mut raw_s = Vec::with_capacity(s_levels.len());
    for (k, &sv) in s_levels.iter().enumerate() {
        let x = sv.to_f64();
        if !x.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "s_levels[{k}] must be finite, got {x}"
            )));
        }
        min_s = min_s.min(x);
        max_s = max_s.max(x);
        raw_s.push(x);
    }
    let unit_down = min_s >= -1.0e-12 && max_s <= 1.0 + 1.0e-12 && max_s > 0.0;
    let unit_up = min_s >= -1.0 - 1.0e-12 && max_s <= 1.0e-12;
    if !unit_down && !unit_up {
        return Err(FullposError::InvalidArgument(format!(
            "s_levels must lie in [0, 1] or [-1, 0], got range [{min_s}, {max_s}]"
        )));
    }

    let s_up: Vec<f64> = if unit_down {
        raw_s.iter().map(|&x| -x).collect()
    } else {
        raw_s
    };

    let c_up = if let Some(cs_slice) = cs {
        if cs_slice.len() != s_levels.len() {
            return Err(FullposError::dim_mismatch(
                format!("cs length {}", s_levels.len()),
                cs_slice.len().to_string(),
            ));
        }
        let mut out_c = Vec::with_capacity(cs_slice.len());
        for (k, &cv) in cs_slice.iter().enumerate() {
            let x = cv.to_f64();
            if !x.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "cs[{k}] must be finite, got {x}"
                )));
            }
            out_c.push(if unit_down { -x.abs() } else { x });
        }
        Some(out_c)
    } else {
        None
    };

    Ok((s_up, c_up))
}

/// Convert terrain-following `s_levels` + `bathymetry` (+ optional `ssh`, `cs`, `hc`) to
/// physical depth `(n_outer, ns, n_inner)` in native `f32`/`f64`.
#[allow(clippy::too_many_arguments)]
pub fn ocean_sigma_to_depth_strided<T: FullposFloat>(
    s_levels: &[T],
    bathymetry: SurfaceLayout<'_, T>,
    ssh: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    n_inner: usize,
    cs: Option<&[T]>,
    hc: f64,
    vtransform: u8,
    positive_down: bool,
) -> Result<Vec<T>> {
    if n_outer == 0 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "ocean_sigma_to_depth requires non-zero shape, got ({n_outer}, {n_inner})"
        )));
    }
    bathymetry.validate(n_outer, n_inner, "bathymetry")?;
    if let Some(ref z) = ssh {
        z.validate(n_outer, n_inner, "ssh")?;
    }
    let (s_up, c_up) = normalize_sigma_levels(s_levels, cs, hc, vtransform)?;
    let ns = s_up.len();
    let mut out = vec![T::ZERO; n_outer * ns * n_inner];

    if n_inner == 1 {
        let run_tile = |col_start: usize, out_chunk: &mut [T]| {
            let tile_cols = out_chunk.len() / ns;
            let mut z_col = vec![0.0_f64; ns];
            for lj in 0..tile_cols {
                let o = col_start + lj;
                let h = bathymetry.get_f64(o, 0, 1);
                let zeta = ssh.map(|z| z.get_f64(o, 0, 1)).unwrap_or(0.0);
                fill_sigma_depth_col(
                    &s_up,
                    c_up.as_deref(),
                    h,
                    zeta,
                    hc,
                    vtransform,
                    positive_down,
                    &mut z_col,
                );
                let dst = &mut out_chunk[lj * ns..(lj + 1) * ns];
                for k in 0..ns {
                    dst[k] = T::from_f64(z_col[k]);
                }
            }
        };
        if should_parallelize(n_outer * ns) {
            let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
            out.par_chunks_mut(vertical_tile * ns)
                .enumerate()
                .for_each(|(ti, chunk)| run_tile(ti * vertical_tile, chunk));
        } else {
            run_tile(0, &mut out);
        }
        return Ok(out);
    }

    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
    let tasks = collect_strided_col_tiles(&mut out, n_outer, ns, n_inner, vertical_tile)?;

    let run_tile =
        |z_tile: &mut Vec<f64>, (outer, mut tile): (usize, fullpos_core::ColTileMut<'_, T>)| {
            let col_start = tile.col_start();
            let tile_len = tile.width();
            for lj in 0..tile_len {
                let h = bathymetry.get_f64(outer, col_start + lj, n_inner);
                let zeta = ssh
                    .map(|z| z.get_f64(outer, col_start + lj, n_inner))
                    .unwrap_or(0.0);
                fill_sigma_depth_col(
                    &s_up,
                    c_up.as_deref(),
                    h,
                    zeta,
                    hc,
                    vtransform,
                    positive_down,
                    &mut z_tile[lj * ns..(lj + 1) * ns],
                );
            }
            scatter_tile_out(&mut tile, z_tile, ns);
        };

    if should_parallelize(n_outer * n_inner * ns) {
        tasks
            .into_par_iter()
            .for_each_init(|| vec![0.0_f64; vertical_tile * ns], run_tile);
    } else {
        let mut z_tile = vec![0.0_f64; vertical_tile * ns];
        for task in tasks {
            run_tile(&mut z_tile, task);
        }
    }

    Ok(out)
}

/// On-the-fly terrain-following (`sigma` / `s`) vertical interpolation (`Linear`, `Pchip`, or
/// `conservative` when `conservative == true` and `src_z` / `s_levels` hold cell interfaces)
/// with ZERO intermediate full-grid `dst_z` allocation.
#[allow(clippy::too_many_arguments)]
pub fn ocean_vertical_interp_sigma_strided<T: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    src_z: StridedLayout<'_, T>,
    s_levels: &[T],
    bathymetry: SurfaceLayout<'_, T>,
    ssh: Option<SurfaceLayout<'_, T>>,
    cs: Option<&[T]>,
    hc: f64,
    vtransform: u8,
    method: OceanDepthMethod,
    conservative: bool,
    extrapolate: OceanExtrapolateMode,
    positive_down: Option<bool>,
) -> Result<Vec<T>> {
    if n_outer == 0 || nlev == 0 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "ocean_vertical_interp_sigma requires non-zero shape, got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    let expected_vals = n_outer * nlev * n_inner;
    if values.len() != expected_vals {
        return Err(FullposError::dim_mismatch(
            format!("values length {expected_vals}"),
            values.len().to_string(),
        ));
    }
    let src_z_len = if conservative { nlev + 1 } else { nlev };
    src_z.validate(n_outer, src_z_len, n_inner, "src_z")?;
    bathymetry.validate(n_outer, n_inner, "bathymetry")?;
    if let Some(ref z) = ssh {
        z.validate(n_outer, n_inner, "ssh")?;
    }

    let (s_up, c_up) = normalize_sigma_levels(s_levels, cs, hc, vtransform)?;
    let nout = if conservative {
        if s_up.len() < 2 {
            return Err(FullposError::InvalidArgument(
                "conservative sigma remapping requires at least 2 sigma interfaces".to_string(),
            ));
        }
        s_up.len() - 1
    } else {
        s_up.len()
    };
    let ns = s_up.len();

    let known_sign = if !conservative {
        match src_z {
            StridedLayout::Uniform1D(s) => Some(validate_uniform_monotonic_1d(s, "src_z")?),
            _ => None,
        }
    } else {
        None
    };
    let pos_down = positive_down.unwrap_or_else(|| infer_positive_down(src_z));

    let uniform_src_z: Vec<f64> = match src_z {
        StridedLayout::Uniform1D(s) => s.iter().map(|v| v.to_f64()).collect(),
        _ => Vec::new(),
    };

    let mut out = vec![T::ZERO; n_outer * nout * n_inner];

    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();

    struct SigmaBufs {
        val_tile: Vec<f64>,
        sz_tile: Vec<f64>,
        dz_col: Vec<f64>,
        out_tile: Vec<f64>,
        depth_scratch: DepthColScratch,
        src_a: Vec<f64>,
        src_b: Vec<f64>,
        src_val: Vec<f64>,
    }

    let make_bufs = || SigmaBufs {
        val_tile: vec![0.0; vertical_tile * nlev],
        sz_tile: if uniform_src_z.is_empty() {
            vec![0.0; vertical_tile * src_z_len]
        } else {
            Vec::new()
        },
        dz_col: vec![0.0; ns],
        out_tile: vec![0.0; vertical_tile * nout],
        depth_scratch: DepthColScratch::new(nlev),
        src_a: Vec::with_capacity(nlev),
        src_b: Vec::with_capacity(nlev),
        src_val: Vec::with_capacity(nlev),
    };

    if n_inner == 1 {
        let run_inner1_tile =
            |bufs: &mut SigmaBufs, (ti, out_chunk): (usize, &mut [T])| -> Result<()> {
                let col_start = ti * vertical_tile;
                let tile_len = out_chunk.len() / nout;
                for lj in 0..tile_len {
                    let j = col_start + lj;
                    let v_row = &values[j * nlev..(j + 1) * nlev];
                    let v_dst = &mut bufs.val_tile[lj * nlev..(lj + 1) * nlev];
                    for k in 0..nlev {
                        v_dst[k] = v_row[k].to_f64();
                    }
                    let sz_col: &[f64] = match src_z {
                        StridedLayout::Uniform1D(_) => &uniform_src_z,
                        StridedLayout::Spatial2D(s) => {
                            let dst = &mut bufs.sz_tile[lj * src_z_len..(lj + 1) * src_z_len];
                            for k in 0..src_z_len {
                                dst[k] = s[k].to_f64();
                            }
                            dst
                        }
                        StridedLayout::Full3D(s) => {
                            let row = &s[j * src_z_len..(j + 1) * src_z_len];
                            let dst = &mut bufs.sz_tile[lj * src_z_len..(lj + 1) * src_z_len];
                            for k in 0..src_z_len {
                                dst[k] = row[k].to_f64();
                            }
                            dst
                        }
                    };
                    let h = bathymetry.get_f64(j, 0, 1);
                    let zeta = ssh.map(|z| z.get_f64(j, 0, 1)).unwrap_or(0.0);
                    fill_sigma_depth_col(
                        &s_up,
                        c_up.as_deref(),
                        h,
                        zeta,
                        hc,
                        vtransform,
                        pos_down,
                        &mut bufs.dz_col,
                    );
                    let o_col = &mut bufs.out_tile[lj * nout..(lj + 1) * nout];
                    if conservative {
                        conservative_remap_column(
                            sz_col,
                            v_dst,
                            &bufs.dz_col,
                            o_col,
                            Some(h),
                            pos_down,
                            &mut bufs.src_a,
                            &mut bufs.src_b,
                            &mut bufs.src_val,
                        )?;
                    } else {
                        interp_depth_column(
                            sz_col,
                            v_dst,
                            &bufs.dz_col,
                            o_col,
                            method,
                            extrapolate,
                            known_sign,
                            Some(h),
                            pos_down,
                            &mut bufs.depth_scratch,
                        )?;
                    }
                    let dst_row = &mut out_chunk[lj * nout..(lj + 1) * nout];
                    for m in 0..nout {
                        dst_row[m] = T::from_f64(o_col[m]);
                    }
                }
                Ok(())
            };

        if should_parallelize(n_outer * n_inner * nlev.max(nout)) {
            out.par_chunks_mut(vertical_tile * nout)
                .enumerate()
                .try_for_each_init(make_bufs, run_inner1_tile)?;
        } else {
            let mut bufs = make_bufs();
            for chunk in out.chunks_mut(vertical_tile * nout).enumerate() {
                run_inner1_tile(&mut bufs, chunk)?;
            }
        }
        return Ok(out);
    }

    let tasks = collect_strided_col_tiles(&mut out, n_outer, nout, n_inner, vertical_tile)?;

    let run_tile = |bufs: &mut SigmaBufs,
                    (outer, mut tile): (usize, fullpos_core::ColTileMut<'_, T>)|
     -> Result<()> {
        let col_start = tile.col_start();
        let tile_len = tile.width();

        StridedLayout::Full3D(values).gather_tile(
            outer,
            col_start,
            tile_len,
            nlev,
            n_inner,
            &mut bufs.val_tile,
        );
        if uniform_src_z.is_empty() {
            src_z.gather_tile(
                outer,
                col_start,
                tile_len,
                src_z_len,
                n_inner,
                &mut bufs.sz_tile,
            );
        }

        for lj in 0..tile_len {
            let v_col = &bufs.val_tile[lj * nlev..(lj + 1) * nlev];
            let sz_col = if uniform_src_z.is_empty() {
                &bufs.sz_tile[lj * src_z_len..(lj + 1) * src_z_len]
            } else {
                &uniform_src_z
            };
            let h = bathymetry.get_f64(outer, col_start + lj, n_inner);
            let zeta = ssh
                .map(|z| z.get_f64(outer, col_start + lj, n_inner))
                .unwrap_or(0.0);
            fill_sigma_depth_col(
                &s_up,
                c_up.as_deref(),
                h,
                zeta,
                hc,
                vtransform,
                pos_down,
                &mut bufs.dz_col,
            );
            let o_col = &mut bufs.out_tile[lj * nout..(lj + 1) * nout];
            if conservative {
                conservative_remap_column(
                    sz_col,
                    v_col,
                    &bufs.dz_col,
                    o_col,
                    Some(h),
                    pos_down,
                    &mut bufs.src_a,
                    &mut bufs.src_b,
                    &mut bufs.src_val,
                )?;
            } else {
                interp_depth_column(
                    sz_col,
                    v_col,
                    &bufs.dz_col,
                    o_col,
                    method,
                    extrapolate,
                    known_sign,
                    Some(h),
                    pos_down,
                    &mut bufs.depth_scratch,
                )?;
            }
        }

        scatter_tile_out(&mut tile, &bufs.out_tile, nout);
        Ok(())
    };

    if should_parallelize(n_outer * n_inner * nlev.max(nout)) {
        tasks
            .into_par_iter()
            .try_for_each_init(make_bufs, run_tile)?;
    } else {
        let mut bufs = make_bufs();
        for task in tasks {
            run_tile(&mut bufs, task)?;
        }
    }

    Ok(out)
}

// ============================================================================
// 6. Isopycnal (sigma_theta / sigma_0, sigma_2) Vertical Coordinate Remapping
// ============================================================================

/// Reusable per-thread scratch buffers for isopycnal interpolation.
struct IsopycnalScratch {
    /// Wet density values in column order.
    s_wet: Vec<f64>,
    /// Wet tracer/depth values aligned with `s_wet`.
    v_wet: Vec<f64>,
    /// Contiguous wet runs `(start, end)` inside `s_wet` / `v_wet`.
    runs: Vec<(usize, usize)>,
    /// Strictly increasing envelope / local monotonic sub-run coordinates.
    mono_s: Vec<f64>,
    /// Values aligned with `mono_s`.
    mono_v: Vec<f64>,
    /// PCHIP derivatives aligned with `mono_s`.
    mono_d: Vec<f64>,
    /// Contiguous envelope runs `(start, end)` inside `mono_s` / `mono_v`.
    env_runs: Vec<(usize, usize)>,
}

impl IsopycnalScratch {
    fn new(nlev: usize) -> Self {
        Self {
            s_wet: Vec::with_capacity(nlev),
            v_wet: Vec::with_capacity(nlev),
            runs: Vec::with_capacity(4),
            mono_s: Vec::with_capacity(nlev),
            mono_v: Vec::with_capacity(nlev),
            mono_d: vec![0.0; nlev],
            env_runs: Vec::with_capacity(4),
        }
    }
}

/// Evaluate linear or maximal-monotonic-subrun PCHIP across bracket `(k, k + 1)` inside
/// a contiguous wet run `(rx, ry)`.
fn eval_crossing_bracket(
    rx: &[f64],
    ry: &[f64],
    k: usize,
    st: f64,
    method: OceanDepthMethod,
    mono_s: &mut Vec<f64>,
    mono_v: &mut Vec<f64>,
    mono_d: &mut Vec<f64>,
) -> f64 {
    let s0 = rx[k];
    let s1 = rx[k + 1];
    if st == s0 {
        return ry[k];
    }
    if st == s1 {
        return ry[k + 1];
    }
    if s1 == s0 {
        return ry[k];
    }
    if method == OceanDepthMethod::Linear {
        let t = (st - s0) / (s1 - s0);
        return (1.0 - t) * ry[k] + t * ry[k + 1];
    }

    // Expand maximal strictly-monotonic sub-run containing `(k, k + 1)` with same direction.
    let dir = if s1 > s0 { 1.0 } else { -1.0 };
    let mut lo = k;
    while lo > 0 && dir * (rx[lo] - rx[lo - 1]) > 0.0 {
        lo -= 1;
    }
    let mut hi = k + 1;
    while hi + 1 < rx.len() && dir * (rx[hi + 1] - rx[hi]) > 0.0 {
        hi += 1;
    }
    let sub_len = hi - lo + 1;
    if sub_len == 2 {
        let t = (st - s0) / (s1 - s0);
        return (1.0 - t) * ry[k] + t * ry[k + 1];
    }

    mono_s.clear();
    mono_v.clear();
    if dir > 0.0 {
        for idx in lo..=hi {
            mono_s.push(rx[idx]);
            mono_v.push(ry[idx]);
        }
    } else {
        // Negate coordinate so `mono_s` is strictly increasing for PCHIP.
        for idx in lo..=hi {
            mono_s.push(-rx[idx]);
            mono_v.push(ry[idx]);
        }
    }
    if mono_d.len() < sub_len {
        mono_d.resize(sub_len, 0.0);
    }
    compute_pchip_derivatives(mono_s, mono_v, &mut mono_d[..sub_len]);
    let local_k = k - lo;
    let sq = dir * st;
    eval_hermite(
        mono_s[local_k],
        mono_s[local_k + 1],
        mono_v[local_k],
        mono_v[local_k + 1],
        mono_d[local_k],
        mono_d[local_k + 1],
        sq,
    )
}

/// Core per-column isopycnal interpolation routine supporting `FirstCrossing`,
/// `DeepestCrossing`, and `MonotoneEnvelope` with strict outcrop/incrop and seafloor masking.
#[allow(clippy::too_many_arguments)]
fn interp_isopycnal_column(
    density: &[f64],
    values: &[f64],
    target_sigma: &[f64],
    out: &mut [f64],
    method: OceanDepthMethod,
    inversion_mode: IsopycnalInversionMode,
    extrapolate: OceanExtrapolateMode,
    scratch: &mut IsopycnalScratch,
) {
    let nlev = density.len();
    let nout = target_sigma.len();

    scratch.s_wet.clear();
    scratch.v_wet.clear();
    scratch.runs.clear();

    let mut in_run = false;
    let mut run_start = 0usize;
    let mut strictly_inc = true;
    let mut prev_s = f64::NEG_INFINITY;
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    let mut v_at_min = f64::NAN;
    let mut v_at_max = f64::NAN;

    for k in 0..nlev {
        let sk = density[k];
        let vk = values[k];
        if sk.is_finite() && vk.is_finite() {
            if !in_run {
                run_start = scratch.s_wet.len();
                in_run = true;
            }
            if !scratch.s_wet.is_empty() && sk <= prev_s {
                strictly_inc = false;
            }
            if sk < s_min {
                s_min = sk;
                v_at_min = vk;
            }
            if sk > s_max {
                s_max = sk;
                v_at_max = vk;
            }
            scratch.s_wet.push(sk);
            scratch.v_wet.push(vk);
            prev_s = sk;
        } else if in_run {
            scratch.runs.push((run_start, scratch.s_wet.len()));
            in_run = false;
        }
    }
    if in_run {
        scratch.runs.push((run_start, scratch.s_wet.len()));
    }

    let n_wet = scratch.s_wet.len();
    if n_wet == 0 {
        out.fill(f64::NAN);
        return;
    }

    if n_wet == 1 {
        let s0 = scratch.s_wet[0];
        let v0 = scratch.v_wet[0];
        let tol = 1.0e-12 * s0.abs().max(1.0);
        for m in 0..nout {
            let st = target_sigma[m];
            if !st.is_finite() {
                out[m] = f64::NAN;
            } else if (st - s0).abs() <= tol || extrapolate == OceanExtrapolateMode::Clamp {
                out[m] = v0;
            } else {
                out[m] = f64::NAN;
            }
        }
        return;
    }

    // Fast path: single contiguous wet column that is already strictly stably stratified.
    // All 3 inversion modes are mathematically identical here!
    if scratch.runs.len() == 1 && strictly_inc {
        if method == OceanDepthMethod::Pchip {
            if scratch.mono_d.len() < n_wet {
                scratch.mono_d.resize(n_wet, 0.0);
            }
            compute_pchip_derivatives(&scratch.s_wet, &scratch.v_wet, &mut scratch.mono_d[..n_wet]);
        }
        let s_top = scratch.s_wet[0];
        let s_bot = scratch.s_wet[n_wet - 1];
        let v_top = scratch.v_wet[0];
        let v_bot = scratch.v_wet[n_wet - 1];
        let mut cursor = 0usize;
        for m in 0..nout {
            let st = target_sigma[m];
            if !st.is_finite() {
                out[m] = f64::NAN;
            } else if st < s_top {
                out[m] = match extrapolate {
                    OceanExtrapolateMode::Nan => f64::NAN,
                    OceanExtrapolateMode::Clamp => v_top,
                };
            } else if st > s_bot {
                out[m] = match extrapolate {
                    OceanExtrapolateMode::Nan => f64::NAN,
                    OceanExtrapolateMode::Clamp => v_bot,
                };
            } else {
                out[m] = eval_monotone_run(
                    &scratch.s_wet,
                    &scratch.v_wet,
                    &scratch.mono_d,
                    st,
                    method,
                    &mut cursor,
                );
            }
        }
        return;
    }

    match inversion_mode {
        IsopycnalInversionMode::MonotoneEnvelope => {
            // Build strictly increasing cumulative-maximum envelope per wet column from surface downward.
            // Note: interior masked gaps split envelope runs so we never bridge across missing levels.
            scratch.mono_s.clear();
            scratch.mono_v.clear();
            scratch.env_runs.clear();
            let mut running_max = f64::NEG_INFINITY;

            for &(r0, r1) in &scratch.runs {
                let er0 = scratch.mono_s.len();
                for idx in r0..r1 {
                    let sk = scratch.s_wet[idx];
                    if sk > running_max {
                        running_max = sk;
                        scratch.mono_s.push(sk);
                        scratch.mono_v.push(scratch.v_wet[idx]);
                    }
                }
                let er1 = scratch.mono_s.len();
                if er1 > er0 {
                    scratch.env_runs.push((er0, er1));
                }
            }

            let ne = scratch.mono_s.len();
            if ne == 0 {
                out.fill(f64::NAN);
                return;
            }
            if ne == 1 {
                let s0 = scratch.mono_s[0];
                let v0 = scratch.mono_v[0];
                let tol = 1.0e-12 * s0.abs().max(1.0);
                for m in 0..nout {
                    let st = target_sigma[m];
                    if !st.is_finite() {
                        out[m] = f64::NAN;
                    } else if (st - s0).abs() <= tol || extrapolate == OceanExtrapolateMode::Clamp {
                        out[m] = v0;
                    } else {
                        out[m] = f64::NAN;
                    }
                }
                return;
            }

            if method == OceanDepthMethod::Pchip {
                if scratch.mono_d.len() < ne {
                    scratch.mono_d.resize(ne, 0.0);
                }
                for &(er0, er1) in &scratch.env_runs {
                    compute_pchip_derivatives(
                        &scratch.mono_s[er0..er1],
                        &scratch.mono_v[er0..er1],
                        &mut scratch.mono_d[er0..er1],
                    );
                }
            }

            let e_first = scratch.mono_s[0];
            let e_last = scratch.mono_s[ne - 1];
            let ev_first = scratch.mono_v[0];
            let ev_last = scratch.mono_v[ne - 1];

            if scratch.env_runs.len() == 1 {
                let mut cursor = 0usize;
                for m in 0..nout {
                    let st = target_sigma[m];
                    if !st.is_finite() {
                        out[m] = f64::NAN;
                    } else if st < e_first {
                        out[m] = match extrapolate {
                            OceanExtrapolateMode::Nan => f64::NAN,
                            OceanExtrapolateMode::Clamp => ev_first,
                        };
                    } else if st > e_last {
                        out[m] = match extrapolate {
                            OceanExtrapolateMode::Nan => f64::NAN,
                            OceanExtrapolateMode::Clamp => ev_last,
                        };
                    } else {
                        out[m] = eval_monotone_run(
                            &scratch.mono_s,
                            &scratch.mono_v,
                            &scratch.mono_d,
                            st,
                            method,
                            &mut cursor,
                        );
                    }
                }
            } else {
                for m in 0..nout {
                    let st = target_sigma[m];
                    if !st.is_finite() {
                        out[m] = f64::NAN;
                    } else if st < e_first {
                        out[m] = match extrapolate {
                            OceanExtrapolateMode::Nan => f64::NAN,
                            OceanExtrapolateMode::Clamp => ev_first,
                        };
                    } else if st > e_last {
                        out[m] = match extrapolate {
                            OceanExtrapolateMode::Nan => f64::NAN,
                            OceanExtrapolateMode::Clamp => ev_last,
                        };
                    } else {
                        let mut val = f64::NAN;
                        for &(er0, er1) in &scratch.env_runs {
                            let rx = &scratch.mono_s[er0..er1];
                            let ry = &scratch.mono_v[er0..er1];
                            let rd = &scratch.mono_d[er0..er1];
                            if st < rx[0] {
                                break;
                            }
                            if st <= rx[rx.len() - 1] {
                                if rx.len() == 1 {
                                    let tol = 1.0e-12 * rx[0].abs().max(1.0);
                                    if (st - rx[0]).abs() <= tol {
                                        val = ry[0];
                                    }
                                } else {
                                    let mut cursor = 0usize;
                                    val = eval_monotone_run(rx, ry, rd, st, method, &mut cursor);
                                }
                                break;
                            }
                        }
                        out[m] = val;
                    }
                }
            }
        }
        IsopycnalInversionMode::FirstCrossing => {
            for m in 0..nout {
                let st = target_sigma[m];
                if !st.is_finite() {
                    out[m] = f64::NAN;
                    continue;
                }
                if st < s_min {
                    out[m] = match extrapolate {
                        OceanExtrapolateMode::Nan => f64::NAN,
                        OceanExtrapolateMode::Clamp => v_at_min,
                    };
                    continue;
                }
                if st > s_max {
                    out[m] = match extrapolate {
                        OceanExtrapolateMode::Nan => f64::NAN,
                        OceanExtrapolateMode::Clamp => v_at_max,
                    };
                    continue;
                }
                let mut found = f64::NAN;
                'search_first: for &(r0, r1) in &scratch.runs {
                    let rx = &scratch.s_wet[r0..r1];
                    let ry = &scratch.v_wet[r0..r1];
                    if rx.len() == 1 {
                        if rx[0] == st {
                            found = ry[0];
                            break 'search_first;
                        }
                        continue;
                    }
                    for k in 0..(rx.len() - 1) {
                        let s0 = rx[k];
                        let s1 = rx[k + 1];
                        if s0 == st {
                            found = ry[k];
                            break 'search_first;
                        }
                        if (s0 < st && st <= s1) || (s0 > st && st >= s1) {
                            found = eval_crossing_bracket(
                                rx,
                                ry,
                                k,
                                st,
                                method,
                                &mut scratch.mono_s,
                                &mut scratch.mono_v,
                                &mut scratch.mono_d,
                            );
                            break 'search_first;
                        }
                    }
                }
                out[m] = found;
            }
        }
        IsopycnalInversionMode::DeepestCrossing => {
            for m in 0..nout {
                let st = target_sigma[m];
                if !st.is_finite() {
                    out[m] = f64::NAN;
                    continue;
                }
                if st < s_min {
                    out[m] = match extrapolate {
                        OceanExtrapolateMode::Nan => f64::NAN,
                        OceanExtrapolateMode::Clamp => v_at_min,
                    };
                    continue;
                }
                if st > s_max {
                    out[m] = match extrapolate {
                        OceanExtrapolateMode::Nan => f64::NAN,
                        OceanExtrapolateMode::Clamp => v_at_max,
                    };
                    continue;
                }
                let mut found = f64::NAN;
                'search_deep: for &(r0, r1) in scratch.runs.iter().rev() {
                    let rx = &scratch.s_wet[r0..r1];
                    let ry = &scratch.v_wet[r0..r1];
                    if rx.len() == 1 {
                        if rx[0] == st {
                            found = ry[0];
                            break 'search_deep;
                        }
                        continue;
                    }
                    for k in (0..(rx.len() - 1)).rev() {
                        let s0 = rx[k];
                        let s1 = rx[k + 1];
                        if s1 == st {
                            found = ry[k + 1];
                            break 'search_deep;
                        }
                        if (s0 <= st && st < s1) || (s0 >= st && st > s1) {
                            found = eval_crossing_bracket(
                                rx,
                                ry,
                                k,
                                st,
                                method,
                                &mut scratch.mono_s,
                                &mut scratch.mono_v,
                                &mut scratch.mono_d,
                            );
                            break 'search_deep;
                        }
                    }
                }
                out[m] = found;
            }
        }
    }
}

/// Strided `(n_outer, nlev, n_inner)` isopycnal vertical interpolation kernel with
/// zero-copy `Uniform1D` support for remapping 1D depth `z` directly onto target isopycnals.
#[allow(clippy::too_many_arguments)]
pub fn ocean_vertical_interp_isopycnal_strided<T: FullposFloat>(
    values: StridedLayout<'_, T>,
    density: StridedLayout<'_, T>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_sigma: StridedLayout<'_, T>,
    nout: usize,
    method: OceanDepthMethod,
    inversion_mode: IsopycnalInversionMode,
    extrapolate: OceanExtrapolateMode,
) -> Result<Vec<T>> {
    if n_outer == 0 || nlev == 0 || n_inner == 0 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "ocean_vertical_interp_isopycnal requires non-zero dimensions, got ({n_outer}, {nlev}, {n_inner}) -> nout={nout}"
        )));
    }
    values.validate(n_outer, nlev, n_inner, "values")?;
    density.validate(n_outer, nlev, n_inner, "density")?;
    target_sigma.validate(n_outer, nout, n_inner, "target_sigma")?;

    let uniform_val: Vec<f64> = match values {
        StridedLayout::Uniform1D(s) => s.iter().map(|v| v.to_f64()).collect(),
        _ => Vec::new(),
    };
    let uniform_den: Vec<f64> = match density {
        StridedLayout::Uniform1D(s) => s.iter().map(|v| v.to_f64()).collect(),
        _ => Vec::new(),
    };
    let uniform_sig: Vec<f64> = match target_sigma {
        StridedLayout::Uniform1D(s) => s.iter().map(|v| v.to_f64()).collect(),
        _ => Vec::new(),
    };

    let mut out = vec![T::ZERO; n_outer * nout * n_inner];

    if n_inner == 1 {
        let ncol = n_outer;
        let run_tile = |col_start: usize, out_chunk: &mut [T]| {
            let tile_cols = out_chunk.len() / nout;
            let mut scratch = IsopycnalScratch::new(nlev);
            let mut v_col = if uniform_val.is_empty() {
                vec![0.0_f64; nlev]
            } else {
                Vec::new()
            };
            let mut d_col = if uniform_den.is_empty() {
                vec![0.0_f64; nlev]
            } else {
                Vec::new()
            };
            let mut ts_col = if uniform_sig.is_empty() {
                vec![0.0_f64; nout]
            } else {
                Vec::new()
            };
            let mut out_col = vec![0.0_f64; nout];

            for lj in 0..tile_cols {
                let j = col_start + lj;
                let vs: &[f64] = match values {
                    StridedLayout::Uniform1D(_) => &uniform_val,
                    StridedLayout::Spatial2D(s) => {
                        for k in 0..nlev {
                            v_col[k] = s[k].to_f64();
                        }
                        &v_col
                    }
                    StridedLayout::Full3D(s) => {
                        let row = &s[j * nlev..(j + 1) * nlev];
                        for k in 0..nlev {
                            v_col[k] = row[k].to_f64();
                        }
                        &v_col
                    }
                };
                let ds: &[f64] = match density {
                    StridedLayout::Uniform1D(_) => &uniform_den,
                    StridedLayout::Spatial2D(s) => {
                        for k in 0..nlev {
                            d_col[k] = s[k].to_f64();
                        }
                        &d_col
                    }
                    StridedLayout::Full3D(s) => {
                        let row = &s[j * nlev..(j + 1) * nlev];
                        for k in 0..nlev {
                            d_col[k] = row[k].to_f64();
                        }
                        &d_col
                    }
                };
                let ts: &[f64] = match target_sigma {
                    StridedLayout::Uniform1D(_) => &uniform_sig,
                    StridedLayout::Spatial2D(s) => {
                        for m in 0..nout {
                            ts_col[m] = s[m].to_f64();
                        }
                        &ts_col
                    }
                    StridedLayout::Full3D(s) => {
                        let row = &s[j * nout..(j + 1) * nout];
                        for m in 0..nout {
                            ts_col[m] = row[m].to_f64();
                        }
                        &ts_col
                    }
                };
                interp_isopycnal_column(
                    ds,
                    vs,
                    ts,
                    &mut out_col,
                    method,
                    inversion_mode,
                    extrapolate,
                    &mut scratch,
                );
                let dst_row = &mut out_chunk[lj * nout..(lj + 1) * nout];
                for m in 0..nout {
                    dst_row[m] = T::from_f64(out_col[m]);
                }
            }
        };

        if should_parallelize(ncol * nlev.max(nout)) {
            let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
            out.par_chunks_mut(vertical_tile * nout)
                .enumerate()
                .for_each(|(ti, chunk)| run_tile(ti * vertical_tile, chunk));
        } else {
            run_tile(0, &mut out);
        }
        return Ok(out);
    }

    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
    let tasks = collect_strided_col_tiles(&mut out, n_outer, nout, n_inner, vertical_tile)?;

    struct IsoBufs {
        val_tile: Vec<f64>,
        den_tile: Vec<f64>,
        sig_tile: Vec<f64>,
        out_tile: Vec<f64>,
        scratch: IsopycnalScratch,
    }

    let make_bufs = || IsoBufs {
        val_tile: if uniform_val.is_empty() {
            vec![0.0; vertical_tile * nlev]
        } else {
            Vec::new()
        },
        den_tile: if uniform_den.is_empty() {
            vec![0.0; vertical_tile * nlev]
        } else {
            Vec::new()
        },
        sig_tile: if uniform_sig.is_empty() {
            vec![0.0; vertical_tile * nout]
        } else {
            Vec::new()
        },
        out_tile: vec![0.0; vertical_tile * nout],
        scratch: IsopycnalScratch::new(nlev),
    };

    let run_tile =
        |bufs: &mut IsoBufs, (outer, mut tile): (usize, fullpos_core::ColTileMut<'_, T>)| {
            let col_start = tile.col_start();
            let tile_len = tile.width();

            if uniform_val.is_empty() {
                values.gather_tile(
                    outer,
                    col_start,
                    tile_len,
                    nlev,
                    n_inner,
                    &mut bufs.val_tile,
                );
            }
            if uniform_den.is_empty() {
                density.gather_tile(
                    outer,
                    col_start,
                    tile_len,
                    nlev,
                    n_inner,
                    &mut bufs.den_tile,
                );
            }
            if uniform_sig.is_empty() {
                target_sigma.gather_tile(
                    outer,
                    col_start,
                    tile_len,
                    nout,
                    n_inner,
                    &mut bufs.sig_tile,
                );
            }

            for lj in 0..tile_len {
                let v_col = if uniform_val.is_empty() {
                    &bufs.val_tile[lj * nlev..(lj + 1) * nlev]
                } else {
                    &uniform_val
                };
                let d_col = if uniform_den.is_empty() {
                    &bufs.den_tile[lj * nlev..(lj + 1) * nlev]
                } else {
                    &uniform_den
                };
                let s_col = if uniform_sig.is_empty() {
                    &bufs.sig_tile[lj * nout..(lj + 1) * nout]
                } else {
                    &uniform_sig
                };
                let o_col = &mut bufs.out_tile[lj * nout..(lj + 1) * nout];
                interp_isopycnal_column(
                    d_col,
                    v_col,
                    s_col,
                    o_col,
                    method,
                    inversion_mode,
                    extrapolate,
                    &mut bufs.scratch,
                );
            }

            scatter_tile_out(&mut tile, &bufs.out_tile, nout);
        };

    if should_parallelize(n_outer * n_inner * nlev.max(nout)) {
        tasks.into_par_iter().for_each_init(make_bufs, run_tile);
    } else {
        let mut bufs = make_bufs();
        for task in tasks {
            run_tile(&mut bufs, task);
        }
    }

    Ok(out)
}

/// Convenience 2D `(ncol, nlev)` isopycnal interpolation kernel (`f32`/`f64`).
///
/// Remaps fields onto `target_sigma` potential-density surfaces while resolving mixed-layer
/// inversions via `IsopycnalInversionMode` (`FirstCrossing`, `DeepestCrossing`, `MonotoneEnvelope`).
#[allow(clippy::too_many_arguments)]
pub fn ocean_vertical_interp_isopycnal<T: FullposFloat>(
    values: StridedLayout<'_, T>,
    density: &[T],
    ncol: usize,
    nlev: usize,
    target_sigma: &[T],
    method: OceanDepthMethod,
    inversion_mode: IsopycnalInversionMode,
    extrapolate: OceanExtrapolateMode,
) -> Result<Vec<T>> {
    ocean_vertical_interp_isopycnal_strided(
        values,
        StridedLayout::Full3D(density),
        ncol,
        nlev,
        1,
        StridedLayout::Uniform1D(target_sigma),
        target_sigma.len(),
        method,
        inversion_mode,
        extrapolate,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teos10_matches_gsw_official_check_values() {
        let sa = [34.468236430490606_f64, 34.498127066969268];
        let ct = [27.996436412058213_f64, 27.993857176639086];
        let p = [0.0_f64, 10.0];

        let rho = ocean_potential_density(&ct, &sa, Some(&p), 0.0, OceanEos::Teos10, false)
            .expect("teos10 rho");
        assert!((rho[0] - 1021.8863044505447).abs() < 1.0e-12);
        assert!((rho[1] - 1021.9512476508967).abs() < 1.0e-12);

        let sig0 = ocean_potential_density(&ct, &sa, None, 0.0, OceanEos::Teos10, true)
            .expect("teos10 sigma0");
        let sig2 = ocean_potential_density(&ct, &sa, None, 2000.0, OceanEos::Teos10, true)
            .expect("teos10 sigma2");
        let sig4 = ocean_potential_density(&ct, &sa, None, 4000.0, OceanEos::Teos10, true)
            .expect("teos10 sigma4");
        assert!((sig0[1] - 21.909103047698864).abs() < 1.0e-12);
        assert!((sig2[1] - 30.155652097266284).abs() < 1.0e-12);
        assert!((sig4[1] - 38.052751612251996).abs() < 1.0e-12);
    }

    #[test]
    fn eos80_and_jm95_match_published_check_values() {
        let rho_u0 = ocean_potential_density_point(25.0, 35.0, 0.0, OceanEos::Eos80, false);
        let rho_u10k = ocean_potential_density_point(25.0, 35.0, 10000.0, OceanEos::Eos80, false);
        let rho_pure = ocean_potential_density_point(0.0, 0.0, 0.0, OceanEos::Eos80, false);
        assert!((rho_u0 - 1023.34305848).abs() < 1.0e-7);
        assert!((rho_u10k - 1062.53817176).abs() < 1.0e-7);
        assert!((rho_pure - 999.842594).abs() < 1.0e-9);

        let rho_jm =
            ocean_potential_density_point(3.0, 35.5, 3000.0, OceanEos::JackettMcDougall95, false);
        assert!((rho_jm - 1041.83267).abs() < 1.0e-5);
    }

    #[test]
    fn depth_pchip_monotonicity_and_bathymetry_masking() {
        let src_z = [0.0_f64, 10.0, 30.0, 60.0, 100.0, 200.0, 500.0];
        // Step-like thermocline with seafloor NaN below 100 m (no bleeding from bottom!)
        let vals = [20.0_f64, 20.0, 19.5, 10.0, 8.0, f64::NAN, f64::NAN];
        let dst_z = [0.0_f64, 5.0, 20.0, 45.0, 80.0, 100.0, 150.0, 300.0];

        let out = ocean_vertical_interp_depth(
            &vals,
            1,
            src_z.len(),
            StridedLayout::Uniform1D(&src_z),
            StridedLayout::Uniform1D(&dst_z),
            dst_z.len(),
            OceanDepthMethod::Pchip,
            OceanExtrapolateMode::Nan,
            None,
        )
        .expect("depth pchip");

        assert!((out[0] - 20.0).abs() < 1.0e-14);
        assert!((out[1] - 20.0).abs() < 1.0e-14); // no overshoot on flat mixed layer
        assert!(out[2] <= 20.0 && out[2] >= 19.5);
        assert!(out[3] <= 19.5 && out[3] >= 10.0);
        assert!(out[4] <= 10.0 && out[4] >= 8.0);
        assert!((out[5] - 8.0).abs() < 1.0e-14);
        assert!(out[6].is_nan());
        assert!(out[7].is_nan());
    }

    #[test]
    fn conservative_thickness_remapping_conserves_heat_content() {
        // Partial bottom cell `e3t` ending at 85 m, followed by masked seafloor cells
        let src_edges = [0.0_f64, 10.0, 30.0, 60.0, 85.0, 120.0, 200.0];
        let vals = [24.0_f64, 21.5, 15.0, 11.25, f64::NAN, f64::NAN];
        let dst_edges = [0.0_f64, 15.0, 40.0, 70.0, 85.0, 150.0];

        let out = ocean_conservative_remap_depth(
            &vals,
            1,
            vals.len(),
            StridedLayout::Uniform1D(&src_edges),
            StridedLayout::Uniform1D(&dst_edges),
            dst_edges.len() - 1,
            None,
        )
        .expect("conservative remap");

        assert!(out[4].is_nan()); // completely below seafloor
        let src_int: f64 = (0..4)
            .map(|k| vals[k] * (src_edges[k + 1] - src_edges[k]))
            .sum();
        let dst_int: f64 = (0..4)
            .map(|m| out[m] * (dst_edges[m + 1] - dst_edges[m]))
            .sum();
        assert!((src_int - dst_int).abs() / src_int.abs() < 1.0e-14);
    }

    #[test]
    fn isopycnal_inversion_modes_and_outcrop_incrop() {
        // Column with mixed-layer density inversion: 25.2 -> 25.0 -> 25.1 -> 25.6 -> 26.2 -> NaN
        let rho = [25.2_f64, 25.0, 25.1, 25.6, 26.2, f64::NAN];
        let z = [0.0_f64, 10.0, 20.0, 50.0, 100.0, 200.0];
        let targets = [24.5_f64, 25.1, 25.4, 26.5];

        let first = ocean_vertical_interp_isopycnal(
            StridedLayout::Uniform1D(&z),
            &rho,
            1,
            rho.len(),
            &targets,
            OceanDepthMethod::Linear,
            IsopycnalInversionMode::FirstCrossing,
            OceanExtrapolateMode::Nan,
        )
        .expect("first crossing");
        let deep = ocean_vertical_interp_isopycnal(
            StridedLayout::Uniform1D(&z),
            &rho,
            1,
            rho.len(),
            &targets,
            OceanDepthMethod::Linear,
            IsopycnalInversionMode::DeepestCrossing,
            OceanExtrapolateMode::Nan,
        )
        .expect("deepest crossing");
        let env = ocean_vertical_interp_isopycnal(
            StridedLayout::Uniform1D(&z),
            &rho,
            1,
            rho.len(),
            &targets,
            OceanDepthMethod::Linear,
            IsopycnalInversionMode::MonotoneEnvelope,
            OceanExtrapolateMode::Nan,
        )
        .expect("monotone envelope");

        // 24.5 outcropped, 26.5 incropped across all modes
        assert!(first[0].is_nan() && deep[0].is_nan() && env[0].is_nan());
        assert!(first[3].is_nan() && deep[3].is_nan() && env[3].is_nan());

        // 25.1: first crosses between z=0 (25.2) and z=10 (25.0) => z=5;
        // deepest hits z=20 (25.1); envelope sees surface 25.2 > 25.1 => outcropped (NaN)
        assert!((first[1] - 5.0).abs() < 1.0e-12);
        assert!((deep[1] - 20.0).abs() < 1.0e-12);
        assert!(env[1].is_nan());

        // 25.4: envelope interpolates (25.2, z=0) -> (25.6, z=50) => z=25;
        // first/deep interpolate (25.1, z=20) -> (25.6, z=50) => z=38
        assert!((first[2] - 38.0).abs() < 1.0e-12);
        assert!((deep[2] - 38.0).abs() < 1.0e-12);
        assert!((env[2] - 25.0).abs() < 1.0e-12);
    }

    #[test]
    fn strided_matches_contiguous_column_layout() {
        let nlev = 5;
        let ncol = 6;
        let src_z = [0.0_f64, 10.0, 25.0, 60.0, 120.0];
        let dst_z = [5.0_f64, 20.0, 50.0, 100.0];
        // Build `(ncol, nlev)` and transposed `(nlev, ncol)`
        let mut col_major = vec![0.0_f64; ncol * nlev];
        let mut lev_major = vec![0.0_f64; nlev * ncol];
        for j in 0..ncol {
            for k in 0..nlev {
                let v = if j == 2 && k >= 3 {
                    f64::NAN
                } else {
                    20.0 - 0.1 * src_z[k] + 0.5 * (j as f64)
                };
                col_major[j * nlev + k] = v;
                lev_major[k * ncol + j] = v;
            }
        }
        let a = ocean_vertical_interp_depth(
            &col_major,
            ncol,
            nlev,
            StridedLayout::Uniform1D(&src_z),
            StridedLayout::Uniform1D(&dst_z),
            dst_z.len(),
            OceanDepthMethod::Pchip,
            OceanExtrapolateMode::Nan,
            None,
        )
        .expect("col_major");
        let b = ocean_vertical_interp_depth_strided(
            &lev_major,
            1,
            nlev,
            ncol,
            StridedLayout::Uniform1D(&src_z),
            StridedLayout::Uniform1D(&dst_z),
            dst_z.len(),
            OceanDepthMethod::Pchip,
            OceanExtrapolateMode::Nan,
            None,
            Some(true),
        )
        .expect("lev_major");
        for j in 0..ncol {
            for m in 0..dst_z.len() {
                let va = a[j * dst_z.len() + m];
                let vb = b[m * ncol + j];
                if va.is_nan() {
                    assert!(vb.is_nan());
                } else {
                    assert!((va - vb).abs() < 1.0e-14);
                }
            }
        }
    }

    #[test]
    fn collect_strided_col_tiles_zero_and_mismatch_guards() {
        let mut empty: Vec<f64> = Vec::new();
        assert!(collect_strided_col_tiles(&mut empty, 2, 0, 3, 4)
            .expect("nout == 0")
            .is_empty());
        assert!(collect_strided_col_tiles(&mut empty, 2, 3, 0, 4)
            .expect("n_inner == 0")
            .is_empty());
        assert!(collect_strided_col_tiles(&mut empty, 0, 3, 4, 4)
            .expect("n_outer == 0")
            .is_empty());

        let mut buf = vec![0.0_f64; 12];
        assert!(matches!(
            collect_strided_col_tiles(&mut buf, 1, 3, 4, 0),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            collect_strided_col_tiles(&mut buf, 2, 3, 4, 2),
            Err(FullposError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            collect_strided_col_tiles(&mut empty, usize::MAX, 2, 2, 2),
            Err(FullposError::InvalidArgument(_))
        ));
    }

    #[test]
    fn infer_positive_down_handles_shallow_negative_upward_depths() {
        let shallow_up = [-0.2_f64, -0.5, -0.8];
        assert!(!infer_positive_down(StridedLayout::Uniform1D(&shallow_up)));
        let shallow_up_rev = [-0.8_f64, -0.5, -0.2];
        assert!(!infer_positive_down(StridedLayout::Uniform1D(
            &shallow_up_rev
        )));
        let shallow_up_with_ssh = [-0.8_f64, -0.3, 0.1];
        assert!(!infer_positive_down(StridedLayout::Uniform1D(
            &shallow_up_with_ssh
        )));
        let single_neg = [-0.5_f64];
        assert!(!infer_positive_down(StridedLayout::Uniform1D(&single_neg)));

        let shallow_down = [0.0_f64, 0.3, 0.8];
        assert!(infer_positive_down(StridedLayout::Uniform1D(&shallow_down)));
        let down_with_small_neg_surface = [-0.1_f64, 5.0, 50.0];
        assert!(infer_positive_down(StridedLayout::Uniform1D(
            &down_with_small_neg_surface
        )));

        // Bathymetry masking must engage on shallow negative-upward grids with positive=None.
        let vals = [10.0_f64, 20.0, 30.0];
        let dst = [-0.35_f64, -0.75];
        let bottom = [0.6_f64];
        let out = ocean_vertical_interp_depth(
            &vals,
            1,
            3,
            StridedLayout::Uniform1D(&shallow_up),
            StridedLayout::Uniform1D(&dst),
            2,
            OceanDepthMethod::Linear,
            OceanExtrapolateMode::Nan,
            Some(&bottom),
        )
        .expect("shallow negative-upward depth interp");
        assert!((out[0] - 15.0).abs() < 1.0e-12);
        assert!(out[1].is_nan());
    }
}

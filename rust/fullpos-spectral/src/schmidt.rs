//! Full tilted and stretched Schmidt conformal spherical harmonic transforms
//! (`RSTRET` / `RLOCEN` / `RMUCEN`, ARPEGE / OpenIFS variable-resolution geometry).
//!
//! Implements:
//! - Exact conformal Schmidt coordinate mapping `(lon', mu') <-> (lon, lat)` with tilted
//!   stretching pole `(lon_p, lat_p)` (`FLOCEN` / `RMUCEN`) and stretching factor `c >= 1.0`.
//! - Exact conformal Jacobian map factor `M` and local compass rotation `(cos_alpha, sin_alpha)`
//!   for vector winds `(u, v) <-> (u', v')`.
//! - Spectral fit & synthesis on tilted/stretched Gaussian grids reusing `SpectralPlan`.
//! - Exact multi-tier scalar & vector spectral regridding between arbitrary `(grid, c, pole)`
//!   configurations using:
//!   - Tier 0: zero-overhead fast path when `(c1, pole1) == (c2, pole2)`.
//!   - Tier 1: fast 1D ring Legendre + `FTINV` when `pole1 == pole2`.
//!   - Tier 2: exact `SO(3)` Masters–Richards-Dinger Wigner-`D` spectral rotation + 1D ring
//!     Legendre + `FTINV` when `c1 == 1.0` (`O(T^3 + N_lat T^2)`).
//!   - Tier 3: exact 1D per-wavenumber Schmidt de-stretching (`T -> T_geo`) + `SO(3)` Wigner-`D`
//!     rotation + 1D ring Legendre + `FTINV` when `T_geo <= 800`, with blocked Rayon-parallel
//!     3-term Legendre point evaluation (`m = 1` L'Hopital polar limit) fallback for extreme `T_geo`.

use core::f64::consts::{PI, TAU};
use std::sync::{Arc, OnceLock};

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use fullpos_core::constants::RA;
use fullpos_core::streaming::{
    balanced_chunk_size, par_chunks_mut, par_chunks_mut_2, par_chunks_mut_3, par_for_each_vec,
    try_par_chunks_mut_with_scratch, try_par_for_each_vec_with_scratch,
};
use fullpos_core::{
    clamp_min_nan, clamp_nan, nspec2_for_truncation, FloatSliceMut, FloatSliceRef, FullposError,
    FullposFloat, GaussianGridSpec, Result,
};
use num_complex::Complex64;

use crate::engine::{global_spectral_cache, map_wavenumbers_balanced, should_parallelize};
use crate::fft::RingFftTable;
use crate::filter::{
    is_unit_stretch, resolve_stretched_dims, schmidt_map_factor_sq, schmidt_stretched_mu,
};
use crate::gauss::{sugaw, GaussianQuadrature};
use crate::geometry::vdtuv_m_tables;
use crate::helmholtz::{stretched_map_factor_per_lat, MapFactor};
use crate::legendre::{eval_legendre_on_mus, eval_legendre_split_nh};
use crate::workspace::SpectralWorkspace;

/// Number of target points evaluated per SIMD-friendly tile in Tier-3 direct evaluation.
const POINT_TILE: usize = 16;

/// Maximum fields evaluated per pass in Tier-3 direct evaluation to keep accumulators in L1.
const MAX_POINT_FIELDS: usize = 8;

/// Maximum fields per chunk in ring-based spectral regridding.
const RING_FIELD_CHUNK: usize = 16;

/// Maximum fields per outer batch in the Tier-3 de-stretch + Wigner-`D` path to bound peak working memory.
const TIER3_FIELD_CHUNK: usize = 32;

/// Maximum fields per GEMM sub-block inside `wigner_rotate_spectral_blocks` (64 columns) so
/// `g_mat` and `h_mat` stay cache-friendly while `d_sub` is computed once per degree `ell`.
const WIGNER_FIELD_BLOCK: usize = 32;

#[inline]
fn choose_ring_field_chunk(
    nfld: usize,
    nlat: usize,
    trunc: usize,
    max_cap: usize,
    factor: usize,
) -> usize {
    let per_field = nlat
        .max(1)
        .saturating_mul(trunc + 1)
        .saturating_mul(core::mem::size_of::<Complex64>())
        .saturating_mul(factor.max(1));
    let max_by_mem =
        (fullpos_core::runtime_config::fourier_scratch_bytes() / per_field.max(1)).max(1);
    let cap = fullpos_core::runtime_config::max_fields_per_chunk()
        .max(1)
        .min(max_cap.max(1));
    nfld.min(max_by_mem.min(cap)).max(1)
}

#[inline]
fn choose_schmidt_field_chunk(
    nfld: usize,
    plan: &crate::SpectralPlan,
    max_cap: usize,
    factor: usize,
) -> usize {
    plan.choose_field_chunk(nfld, factor)
        .min(max_cap.max(1))
        .max(1)
}

#[inline]
fn choose_wigner_field_batch(nfld: usize, nspec2: usize, factor: usize) -> usize {
    let per_field = nspec2
        .max(1)
        .saturating_mul(core::mem::size_of::<f64>())
        .saturating_mul(factor.max(1));
    let max_by_mem =
        (fullpos_core::runtime_config::fourier_scratch_bytes() / per_field.max(1)).max(1);
    let cap = fullpos_core::runtime_config::max_fields_per_chunk().max(1);
    nfld.min(max_by_mem.min(cap)).max(1)
}

#[inline]
fn point_tile_plan(npts: usize) -> (usize, usize, usize, usize) {
    let configured_tile = fullpos_core::runtime_config::schmidt_point_tile().max(1);
    let strip_cap = configured_tile.min(POINT_TILE);
    let task_tile = configured_tile.min(npts.max(1));
    let strips_per_task = task_tile.div_ceil(strip_cap);
    let n_tasks = npts.div_ceil(task_tile);
    (strip_cap, task_tile, strips_per_task, n_tasks)
}

/// Wind reference frame for vector spectral regridding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindFrame {
    /// True physical geographic East/North components `(u, v)`.
    Geographic,
    /// Physical wind components aligned with the local computational `(lambda', phi')` basis.
    Computational,
}

impl WindFrame {
    /// Parse a case-insensitive wind frame string (`"geographic"` or `"computational"`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "geographic" | "geo" => Ok(Self::Geographic),
            "computational" | "comp" | "schmidt" | "tilted" => Ok(Self::Computational),
            other => Err(FullposError::InvalidArgument(format!(
                "unknown wind frame {other:?}; expected 'geographic' or 'computational'"
            ))),
        }
    }
}

/// Schmidt conformal stretching and tilted-pole configuration (`RSTRET`, `FLOCEN`/`RLOCEN`, `RMUCEN`).
///
/// Standard unstretched/untilted global sphere corresponds to `rstret = 1.0`, `lon_p_deg = 0.0`,
/// `lat_p_deg = 90.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchmidtParams {
    /// Conformal stretching factor `c = RSTRET >= 1.0`.
    pub rstret: f64,
    /// Geographic longitude of the stretching (focus) pole in degrees.
    pub lon_p_deg: f64,
    /// Geographic latitude of the stretching (focus) pole in degrees (`[-90, 90]`).
    pub lat_p_deg: f64,
}

impl SchmidtParams {
    /// Validate and construct [`SchmidtParams`].
    pub fn new(rstret: f64, lon_p_deg: f64, lat_p_deg: f64) -> Result<Self> {
        if !rstret.is_finite() || rstret < 1.0_f64 {
            return Err(FullposError::InvalidArgument(format!(
                "rstret must be finite and >= 1.0, got {rstret}"
            )));
        }
        if !lon_p_deg.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "lon_p must be finite, got {lon_p_deg}"
            )));
        }
        if !lat_p_deg.is_finite() || !(-90.0_f64..=90.0_f64).contains(&lat_p_deg) {
            return Err(FullposError::InvalidArgument(format!(
                "lat_p must be finite and in [-90, 90], got {lat_p_deg}"
            )));
        }
        Ok(Self {
            rstret,
            lon_p_deg,
            lat_p_deg,
        })
    }

    /// Standard unstretched/untilted configuration (`rstret = 1.0, lon_p = 0.0, lat_p = 90.0`).
    #[inline]
    pub fn standard() -> Self {
        Self {
            rstret: 1.0_f64,
            lon_p_deg: 0.0_f64,
            lat_p_deg: 90.0_f64,
        }
    }

    /// Return `true` when `rstret == 1.0` within unit-stretch tolerance.
    #[inline]
    pub fn is_unstretched(&self) -> bool {
        is_unit_stretch(self.rstret)
    }

    /// Return `true` when the focus pole sits at the geographic North Pole (`lat_p == 90°`).
    #[inline]
    pub fn is_north_pole(&self) -> bool {
        (90.0_f64 - self.lat_p_deg).abs() <= fullpos_core::runtime_config::schmidt_pole_tol_deg()
    }

    /// Return `true` when the mapping is the exact geographic identity (`c=1, lat_p=90°, lon_p=0°`).
    #[inline]
    pub fn is_identity(&self) -> bool {
        let pole_tol_deg = fullpos_core::runtime_config::schmidt_pole_tol_deg();
        self.is_unstretched()
            && self.is_north_pole()
            && wrap_angle_deg_signed(self.lon_p_deg).abs() <= pole_tol_deg
    }

    /// Return `true` when `self` and `other` share the same tilted coordinate frame (`R_1 == R_2`).
    #[inline]
    pub fn same_pole(&self, other: &Self) -> bool {
        let pole_tol_deg = fullpos_core::runtime_config::schmidt_pole_tol_deg();
        if self.is_north_pole() && other.is_north_pole() {
            return wrap_angle_deg_signed(self.lon_p_deg - other.lon_p_deg).abs() <= pole_tol_deg;
        }
        (self.lat_p_deg - other.lat_p_deg).abs() <= pole_tol_deg
            && wrap_angle_deg_signed(self.lon_p_deg - other.lon_p_deg).abs() <= pole_tol_deg
    }

    /// Return `true` when both pole orientation and stretching factor match.
    #[inline]
    pub fn same_config(&self, other: &Self) -> bool {
        (self.rstret - other.rstret).abs() <= 100.0_f64 * f64::EPSILON && self.same_pole(other)
    }

    /// Return `(sin(lat_p), cos(lat_p), lon_p_rad)` with exact polar values at `±90°`.
    #[inline]
    fn pole_trig(&self) -> (f64, f64, f64) {
        let pole_tol_deg = fullpos_core::runtime_config::schmidt_pole_tol_deg();
        let lon_p_rad = self.lon_p_deg.to_radians();
        if (90.0_f64 - self.lat_p_deg).abs() <= pole_tol_deg {
            (1.0_f64, 0.0_f64, lon_p_rad)
        } else if (self.lat_p_deg + 90.0_f64).abs() <= pole_tol_deg {
            (-1.0_f64, 0.0_f64, lon_p_rad)
        } else {
            let (s, c) = self.lat_p_deg.to_radians().sin_cos();
            (s, c, lon_p_rad)
        }
    }

    /// 3x3 orthogonal matrix `R` (`det = +1`) mapping 3D geographic unit vectors to tilted frame.
    pub fn rot_geo_to_tilt(&self) -> [[f64; 3]; 3] {
        let (sin_p, cos_p, lon_p_rad) = self.pole_trig();
        let (sin_l, cos_l) = lon_p_rad.sin_cos();
        [
            [sin_p * cos_l, sin_p * sin_l, -cos_p],
            [-sin_l, cos_l, 0.0_f64],
            [cos_p * cos_l, cos_p * sin_l, sin_p],
        ]
    }
}

#[inline]
fn wrap_angle_deg_signed(deg: f64) -> f64 {
    let mut d = deg.rem_euclid(360.0_f64);
    if d > 180.0_f64 {
        d -= 360.0_f64;
    }
    d
}

#[inline]
fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
fn mat3_transpose(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

#[inline]
fn mat3_vec(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Un-stretch computational latitude sine `mu_comp` to tilted latitude sine `mu_tilt`
/// and return `(mu_tilt, cos_tilt)` free of polar cancellation.
#[inline]
pub fn schmidt_unstretch_mu_and_cos(mu_comp: f64, rstret: f64) -> (f64, f64) {
    let mu_c = clamp_nan(mu_comp, -1.0_f64, 1.0_f64);
    if is_unit_stretch(rstret) {
        let cos_t = clamp_min_nan(1.0_f64 - mu_c * mu_c, 0.0_f64).sqrt();
        return (mu_c, cos_t);
    }
    let c2 = rstret * rstret;
    let one_p = clamp_min_nan(1.0_f64 + mu_c, 0.0_f64);
    let one_m = clamp_min_nan(1.0_f64 - mu_c, 0.0_f64);
    let denom = c2 * one_p + one_m;
    let mu_tilt = clamp_nan((c2 * one_p - one_m) / denom, -1.0_f64, 1.0_f64);
    let cos_tilt = (2.0_f64 * rstret * (one_p * one_m).sqrt()) / denom;
    (mu_tilt, clamp_nan(cos_tilt, 0.0_f64, 1.0_f64))
}

/// Computational-sphere Schmidt conformal map factor `M(mu') = 0.5 * (c*(1+mu') + (1-mu')/c)`.
#[inline]
pub fn schmidt_map_factor_at_mu_comp(mu_comp: f64, rstret: f64) -> f64 {
    if is_unit_stretch(rstret) {
        return if mu_comp.is_nan() { f64::NAN } else { 1.0_f64 };
    }
    let mu_c = clamp_nan(mu_comp, -1.0_f64, 1.0_f64);
    let one_p = clamp_min_nan(1.0_f64 + mu_c, 0.0_f64);
    let one_m = clamp_min_nan(1.0_f64 - mu_c, 0.0_f64);
    0.5_f64 * (rstret * one_p + one_m / rstret)
}

/// Result of a single-point Schmidt conformal coordinate & compass-rotation evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchmidtPoint {
    /// Output longitude in radians `[0, 2*pi)`.
    pub lon_rad: f64,
    /// Output latitude in radians `[-pi/2, pi/2]`.
    pub lat_rad: f64,
    /// Output latitude sine `sin(lat_rad)`.
    pub mu: f64,
    /// Conformal Jacobian map factor `M >= 1/c` at this point.
    pub map_factor: f64,
    /// Cosine of local compass rotation angle `alpha` (`geo -> comp`).
    pub cos_alpha: f64,
    /// Sine of local compass rotation angle `alpha` (`geo -> comp`).
    pub sin_alpha: f64,
}

/// Map computational `(lon_comp_rad, mu_comp)` -> geographic `(lon_geo_rad, lat_geo_rad, mu_geo, M, cos_alpha, sin_alpha)`
/// via pole-safe Schmidt unstretching and inverse `SO(3)` pole rotation, returning [`SchmidtPoint`].
#[inline]
pub fn schmidt_to_geographic_point(
    lon_comp_rad: f64,
    mu_comp: f64,
    params: &SchmidtParams,
) -> SchmidtPoint {
    let map_factor = schmidt_map_factor_at_mu_comp(mu_comp, params.rstret);
    let (mu_tilt, cos_tilt) = schmidt_unstretch_mu_and_cos(mu_comp, params.rstret);
    let (sin_p, cos_p, lon_p_rad) = params.pole_trig();

    if cos_p == 0.0_f64 {
        // Pole at +/-90°: +90° shifts longitude; -90° reverses longitude and adds pi (matching rot_geo_to_tilt).
        let mu_geo = (sin_p * mu_tilt).clamp(-1.0_f64, 1.0_f64);
        let lat_geo_rad = mu_geo.atan2(cos_tilt);
        let lon_geo_rad = if sin_p > 0.0_f64 {
            (lon_comp_rad + lon_p_rad).rem_euclid(TAU)
        } else {
            (lon_p_rad + PI - lon_comp_rad).rem_euclid(TAU)
        };
        return SchmidtPoint {
            lon_rad: lon_geo_rad,
            lat_rad: lat_geo_rad,
            mu: mu_geo,
            map_factor,
            cos_alpha: sin_p,
            sin_alpha: 0.0_f64,
        };
    }

    let pole_cos_tol = fullpos_core::runtime_config::schmidt_pole_cos_tol();
    let (sin_lc, cos_lc) = lon_comp_rad.sin_cos();
    let x1 = sin_p * cos_tilt * cos_lc + cos_p * mu_tilt;
    let y1 = cos_tilt * sin_lc;
    let mu_geo = (sin_p * mu_tilt - cos_p * cos_tilt * cos_lc).clamp(-1.0_f64, 1.0_f64);
    let cos_geo = x1.hypot(y1);
    let lat_geo_rad = mu_geo.atan2(cos_geo);
    let lon_geo_rad = if cos_geo > pole_cos_tol {
        (lon_p_rad + y1.atan2(x1)).rem_euclid(TAU)
    } else {
        lon_p_rad.rem_euclid(TAU)
    };

    let a = sin_p * cos_tilt + cos_p * mu_tilt * cos_lc;
    let b = cos_p * sin_lc;
    let norm = a.hypot(b);
    let (cos_alpha, sin_alpha) = if norm > pole_cos_tol {
        (a / norm, b / norm)
    } else {
        (1.0_f64, 0.0_f64)
    };

    SchmidtPoint {
        lon_rad: lon_geo_rad,
        lat_rad: lat_geo_rad,
        mu: mu_geo,
        map_factor,
        cos_alpha,
        sin_alpha,
    }
}

/// Map geographic `(lon_geo_rad, lat_geo_rad)` -> computational `(lon_comp_rad, lat_comp_rad, mu_comp, M, cos_alpha, sin_alpha)`
/// via forward `SO(3)` pole rotation and conformal stretching, returning [`SchmidtPoint`].
#[inline]
pub fn geographic_to_schmidt_point(
    lon_geo_rad: f64,
    lat_geo_rad: f64,
    params: &SchmidtParams,
) -> SchmidtPoint {
    let (mu_geo, cos_geo_raw) = lat_geo_rad.sin_cos();
    let cos_geo = clamp_min_nan(cos_geo_raw, 0.0_f64);
    let (sin_p, cos_p, lon_p_rad) = params.pole_trig();

    let (lon_comp_rad, mu_tilt, cos_tilt, cos_alpha, sin_alpha) = if cos_p == 0.0_f64 {
        let mu_t = clamp_nan(sin_p * mu_geo, -1.0_f64, 1.0_f64);
        let lon_c = if sin_p > 0.0_f64 {
            (lon_geo_rad - lon_p_rad).rem_euclid(TAU)
        } else {
            (lon_p_rad + PI - lon_geo_rad).rem_euclid(TAU)
        };
        (lon_c, mu_t, cos_geo, sin_p, 0.0_f64)
    } else {
        let pole_cos_tol = fullpos_core::runtime_config::schmidt_pole_cos_tol();
        let dlon = lon_geo_rad - lon_p_rad;
        let (sin_dl, cos_dl) = dlon.sin_cos();
        let xt = sin_p * cos_geo * cos_dl - cos_p * mu_geo;
        let yt = cos_geo * sin_dl;
        let cos_t = xt.hypot(yt);
        let mu_t = clamp_nan(cos_p * cos_geo * cos_dl + sin_p * mu_geo, -1.0_f64, 1.0_f64);
        let lon_c = if cos_t > pole_cos_tol {
            yt.atan2(xt).rem_euclid(TAU)
        } else {
            0.0_f64
        };

        let a = sin_p * cos_geo - cos_p * mu_geo * cos_dl;
        let b = cos_p * sin_dl;
        let norm = a.hypot(b);
        let (ca, sa) = if norm > pole_cos_tol {
            (a / norm, b / norm)
        } else {
            (1.0_f64, 0.0_f64)
        };
        (lon_c, mu_t, cos_t, ca, sa)
    };

    let (mu_comp, cos_comp, map_factor) = if params.is_unstretched() {
        (
            mu_tilt,
            cos_tilt,
            if mu_tilt.is_nan() { f64::NAN } else { 1.0_f64 },
        )
    } else {
        let c = params.rstret;
        let c2 = c * c;
        let one_p = clamp_min_nan(1.0_f64 + mu_tilt, 0.0_f64);
        let one_m = clamp_min_nan(1.0_f64 - mu_tilt, 0.0_f64);
        let denom = one_p + c2 * one_m;
        let mu_c = clamp_nan((one_p - c2 * one_m) / denom, -1.0_f64, 1.0_f64);
        let cos_c = (2.0_f64 * c * cos_tilt) / denom;
        let mf = (2.0_f64 * c) / denom;
        (mu_c, cos_c, mf)
    };
    let lat_comp_rad = mu_comp.atan2(cos_comp);

    SchmidtPoint {
        lon_rad: lon_comp_rad,
        lat_rad: lat_comp_rad,
        mu: mu_comp,
        map_factor,
        cos_alpha,
        sin_alpha,
    }
}

/// Evaluate conformal map factor `M` at geographic point `(lon_geo_rad, lat_geo_rad)`.
#[inline]
pub fn schmidt_map_factor_at_geo_point(
    lon_geo_rad: f64,
    lat_geo_rad: f64,
    params: &SchmidtParams,
) -> f64 {
    if params.is_unstretched() {
        return if lon_geo_rad.is_nan() || lat_geo_rad.is_nan() {
            f64::NAN
        } else {
            1.0_f64
        };
    }
    let (mu_geo, cos_geo_raw) = lat_geo_rad.sin_cos();
    let cos_geo = clamp_min_nan(cos_geo_raw, 0.0_f64);
    let (sin_p, cos_p, lon_p_rad) = params.pole_trig();
    let mu_tilt = if cos_p == 0.0_f64 {
        clamp_nan(sin_p * mu_geo, -1.0_f64, 1.0_f64)
    } else {
        let cos_dl = (lon_geo_rad - lon_p_rad).cos();
        clamp_nan(cos_p * cos_geo * cos_dl + sin_p * mu_geo, -1.0_f64, 1.0_f64)
    };
    schmidt_map_factor_sq(mu_tilt, params.rstret).sqrt()
}

fn validate_lon_lat_deg(lon_deg: &[f64], lat_deg: &[f64], kind: &str) -> Result<()> {
    if lat_deg.len() != lon_deg.len() {
        return Err(FullposError::dim_mismatch(
            format!("{kind} latitude length {}", lon_deg.len()),
            format!("{}", lat_deg.len()),
        ));
    }
    for (idx, (&lon, &lat)) in lon_deg.iter().zip(lat_deg.iter()).enumerate() {
        if !lon.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "{kind} longitude[{idx}] must be finite, got {lon}"
            )));
        }
        if !lat.is_finite() || !(-90.0_f64..=90.0_f64).contains(&lat) {
            return Err(FullposError::InvalidArgument(format!(
                "{kind} latitude[{idx}] must be finite and in [-90, 90], got {lat}"
            )));
        }
    }
    Ok(())
}

/// Vectorized coordinate transformation result returned by [`schmidt_to_geographic`] and
/// [`geographic_to_schmidt`], with longitudes/latitudes in degrees and compass rotation
/// `(cos_alpha, sin_alpha)` mapping geographic -> computational winds.
#[derive(Debug, Clone)]
pub struct SchmidtCoordsOutput {
    pub lon_deg: Vec<f64>,
    pub lat_deg: Vec<f64>,
    pub map_factor: Vec<f64>,
    pub cos_alpha: Vec<f64>,
    pub sin_alpha: Vec<f64>,
}

/// Transform computational `(lon_comp_deg, lat_comp_deg)` arrays in degrees to geographic
/// coordinates, conformal map factor `M`, and local wind compass rotation.
pub fn schmidt_to_geographic(
    lon_comp_deg: &[f64],
    lat_comp_deg: &[f64],
    params: &SchmidtParams,
) -> Result<SchmidtCoordsOutput> {
    validate_lon_lat_deg(lon_comp_deg, lat_comp_deg, "computational")?;
    let n = lon_comp_deg.len();
    let mut lon_deg = vec![0.0_f64; n];
    let mut lat_deg = vec![0.0_f64; n];
    let mut map_factor = vec![0.0_f64; n];
    let mut cos_alpha = vec![0.0_f64; n];
    let mut sin_alpha = vec![0.0_f64; n];

    type CoordZipItem<'a> = (
        ((&'a f64, &'a f64), (&'a mut f64, &'a mut f64)),
        ((&'a mut f64, &'a mut f64), &'a mut f64),
    );
    let work = |(((&lc, &phic), (lg, latg)), ((mf, ca), sa)): CoordZipItem<'_>| {
        let pt = schmidt_to_geographic_point(lc.to_radians(), phic.to_radians().sin(), params);
        *lg = pt.lon_rad.to_degrees();
        *latg = pt.lat_rad.to_degrees();
        *mf = pt.map_factor;
        *ca = pt.cos_alpha;
        *sa = pt.sin_alpha;
    };

    if should_parallelize(n) {
        let chunk = balanced_chunk_size(n, 512, 4_096);
        let jobs: Vec<_> = lon_deg
            .chunks_mut(chunk)
            .zip(lat_deg.chunks_mut(chunk))
            .zip(map_factor.chunks_mut(chunk))
            .zip(cos_alpha.chunks_mut(chunk))
            .zip(sin_alpha.chunks_mut(chunk))
            .enumerate()
            .map(|(c, ((((lg, latg), mf), ca), sa))| (c * chunk, lg, latg, mf, ca, sa))
            .collect();
        par_for_each_vec(jobs, true, |(start, lg, latg, mf, ca, sa)| {
            let len = lg.len();
            lon_comp_deg[start..start + len]
                .iter()
                .zip(lat_comp_deg[start..start + len].iter())
                .zip(lg.iter_mut().zip(latg.iter_mut()))
                .zip(mf.iter_mut().zip(ca.iter_mut()).zip(sa.iter_mut()))
                .for_each(work);
        });
    } else {
        lon_comp_deg
            .iter()
            .zip(lat_comp_deg.iter())
            .zip(lon_deg.iter_mut().zip(lat_deg.iter_mut()))
            .zip(
                map_factor
                    .iter_mut()
                    .zip(cos_alpha.iter_mut())
                    .zip(sin_alpha.iter_mut()),
            )
            .for_each(work);
    }

    Ok(SchmidtCoordsOutput {
        lon_deg,
        lat_deg,
        map_factor,
        cos_alpha,
        sin_alpha,
    })
}

/// Transform geographic `(lon_geo_deg, lat_geo_deg)` arrays in degrees to computational
/// Schmidt coordinates, conformal map factor `M`, and local wind compass rotation.
pub fn geographic_to_schmidt(
    lon_geo_deg: &[f64],
    lat_geo_deg: &[f64],
    params: &SchmidtParams,
) -> Result<SchmidtCoordsOutput> {
    validate_lon_lat_deg(lon_geo_deg, lat_geo_deg, "geographic")?;
    let n = lon_geo_deg.len();
    let mut lon_deg = vec![0.0_f64; n];
    let mut lat_deg = vec![0.0_f64; n];
    let mut map_factor = vec![0.0_f64; n];
    let mut cos_alpha = vec![0.0_f64; n];
    let mut sin_alpha = vec![0.0_f64; n];

    type CoordZipItem<'a> = (
        ((&'a f64, &'a f64), (&'a mut f64, &'a mut f64)),
        ((&'a mut f64, &'a mut f64), &'a mut f64),
    );
    let work = |(((&lg, &latg), (lc, latc)), ((mf, ca), sa)): CoordZipItem<'_>| {
        let pt = geographic_to_schmidt_point(lg.to_radians(), latg.to_radians(), params);
        *lc = pt.lon_rad.to_degrees();
        *latc = pt.lat_rad.to_degrees();
        *mf = pt.map_factor;
        *ca = pt.cos_alpha;
        *sa = pt.sin_alpha;
    };

    if should_parallelize(n) {
        let chunk = balanced_chunk_size(n, 512, 4_096);
        let jobs: Vec<_> = lon_deg
            .chunks_mut(chunk)
            .zip(lat_deg.chunks_mut(chunk))
            .zip(map_factor.chunks_mut(chunk))
            .zip(cos_alpha.chunks_mut(chunk))
            .zip(sin_alpha.chunks_mut(chunk))
            .enumerate()
            .map(|(c, ((((lc, latc), mf), ca), sa))| (c * chunk, lc, latc, mf, ca, sa))
            .collect();
        par_for_each_vec(jobs, true, |(start, lc, latc, mf, ca, sa)| {
            let len = lc.len();
            lon_geo_deg[start..start + len]
                .iter()
                .zip(lat_geo_deg[start..start + len].iter())
                .zip(lc.iter_mut().zip(latc.iter_mut()))
                .zip(mf.iter_mut().zip(ca.iter_mut()).zip(sa.iter_mut()))
                .for_each(work);
        });
    } else {
        lon_geo_deg
            .iter()
            .zip(lat_geo_deg.iter())
            .zip(lon_deg.iter_mut().zip(lat_deg.iter_mut()))
            .zip(
                map_factor
                    .iter_mut()
                    .zip(cos_alpha.iter_mut())
                    .zip(sin_alpha.iter_mut()),
            )
            .for_each(work);
    }

    Ok(SchmidtCoordsOutput {
        lon_deg,
        lat_deg,
        map_factor,
        cos_alpha,
        sin_alpha,
    })
}

/// Complete computational Gaussian and mapped geographic coordinates for every grid point,
/// returned by [`schmidt_grid_coordinates`] and [`schmidt_grid_coordinates_with_quad`].
#[derive(Debug, Clone)]
pub struct SchmidtGridCoordinates {
    pub lon_geo_deg: Vec<f64>,
    pub lat_geo_deg: Vec<f64>,
    pub lon_comp_deg: Vec<f64>,
    pub lat_comp_deg: Vec<f64>,
    pub map_factor: Vec<f64>,
    pub cos_alpha: Vec<f64>,
    pub sin_alpha: Vec<f64>,
}

/// Compute geographic coordinates, computational Gaussian coordinates, Jacobian map factor `M`,
/// and local compass rotation `(cos_alpha, sin_alpha)` for every point on `grid`.
pub fn schmidt_grid_coordinates(
    grid: &GaussianGridSpec,
    params: &SchmidtParams,
) -> Result<SchmidtGridCoordinates> {
    let quad = sugaw(grid.nlat)?;
    schmidt_grid_coordinates_with_quad(grid, &quad, params)
}

/// Construct [`SchmidtGridCoordinates`] reusing an existing [`GaussianQuadrature`].
pub fn schmidt_grid_coordinates_with_quad(
    grid: &GaussianGridSpec,
    quad: &GaussianQuadrature,
    params: &SchmidtParams,
) -> Result<SchmidtGridCoordinates> {
    if quad.nlat != grid.nlat {
        return Err(FullposError::dim_mismatch(
            format!("{} latitudes", grid.nlat),
            format!("{} latitudes", quad.nlat),
        ));
    }
    let npoints = grid.npoints;
    let mut lon_geo_deg = vec![0.0_f64; npoints];
    let mut lat_geo_deg = vec![0.0_f64; npoints];
    let mut lon_comp_deg = vec![0.0_f64; npoints];
    let mut lat_comp_deg = vec![0.0_f64; npoints];
    let mut map_factor = vec![0.0_f64; npoints];
    let mut cos_alpha = vec![0.0_f64; npoints];
    let mut sin_alpha = vec![0.0_f64; npoints];

    let use_par = should_parallelize(npoints);
    #[allow(clippy::too_many_arguments)]
    let process_ring = |jgl: usize,
                        lg_row: &mut [f64],
                        latg_row: &mut [f64],
                        lc_row: &mut [f64],
                        latc_row: &mut [f64],
                        mf_row: &mut [f64],
                        ca_row: &mut [f64],
                        sa_row: &mut [f64]| {
        let mu_c = quad.mu[jgl];
        let lat_c_deg = quad.latitudes_deg[jgl];
        let nlon = grid.nloen[jgl];
        let dlon_rad = TAU / (nlon as f64);
        let dlon_deg = 360.0_f64 / (nlon as f64);
        for i in 0..nlon {
            let lon_c_rad = (i as f64) * dlon_rad;
            let pt = schmidt_to_geographic_point(lon_c_rad, mu_c, params);
            lg_row[i] = pt.lon_rad.to_degrees();
            latg_row[i] = pt.lat_rad.to_degrees();
            lc_row[i] = (i as f64) * dlon_deg;
            latc_row[i] = lat_c_deg;
            mf_row[i] = pt.map_factor;
            ca_row[i] = pt.cos_alpha;
            sa_row[i] = pt.sin_alpha;
        }
    };

    if use_par && grid.is_regular {
        let nlon = grid.nloen[0];
        let rings: Vec<_> = lon_geo_deg
            .chunks_mut(nlon)
            .zip(lat_geo_deg.chunks_mut(nlon))
            .zip(lon_comp_deg.chunks_mut(nlon))
            .zip(lat_comp_deg.chunks_mut(nlon))
            .zip(map_factor.chunks_mut(nlon))
            .zip(cos_alpha.chunks_mut(nlon))
            .zip(sin_alpha.chunks_mut(nlon))
            .enumerate()
            .map(|(jgl, ((((((lg, latg), lc), latc), mf), ca), sa))| {
                (jgl, lg, latg, lc, latc, mf, ca, sa)
            })
            .collect();
        par_for_each_vec(rings, true, |(jgl, lg, latg, lc, latc, mf, ca, sa)| {
            process_ring(jgl, lg, latg, lc, latc, mf, ca, sa);
        });
    } else if use_par {
        let mut r_lg = lon_geo_deg.as_mut_slice();
        let mut r_latg = lat_geo_deg.as_mut_slice();
        let mut r_lc = lon_comp_deg.as_mut_slice();
        let mut r_latc = lat_comp_deg.as_mut_slice();
        let mut r_mf = map_factor.as_mut_slice();
        let mut r_ca = cos_alpha.as_mut_slice();
        let mut r_sa = sin_alpha.as_mut_slice();
        let mut rings = Vec::with_capacity(grid.nlat);
        for (jgl, &nlon) in grid.nloen.iter().enumerate() {
            let (lg, n_lg) = r_lg.split_at_mut(nlon);
            let (latg, n_latg) = r_latg.split_at_mut(nlon);
            let (lc, n_lc) = r_lc.split_at_mut(nlon);
            let (latc, n_latc) = r_latc.split_at_mut(nlon);
            let (mf, n_mf) = r_mf.split_at_mut(nlon);
            let (ca, n_ca) = r_ca.split_at_mut(nlon);
            let (sa, n_sa) = r_sa.split_at_mut(nlon);
            r_lg = n_lg;
            r_latg = n_latg;
            r_lc = n_lc;
            r_latc = n_latc;
            r_mf = n_mf;
            r_ca = n_ca;
            r_sa = n_sa;
            rings.push((jgl, lg, latg, lc, latc, mf, ca, sa));
        }
        par_for_each_vec(rings, true, |(jgl, lg, latg, lc, latc, mf, ca, sa)| {
            process_ring(jgl, lg, latg, lc, latc, mf, ca, sa);
        });
    } else {
        let mut off = 0_usize;
        for (jgl, &nlon) in grid.nloen.iter().enumerate() {
            let end = off + nlon;
            process_ring(
                jgl,
                &mut lon_geo_deg[off..end],
                &mut lat_geo_deg[off..end],
                &mut lon_comp_deg[off..end],
                &mut lat_comp_deg[off..end],
                &mut map_factor[off..end],
                &mut cos_alpha[off..end],
                &mut sin_alpha[off..end],
            );
            off = end;
        }
    }

    Ok(SchmidtGridCoordinates {
        lon_geo_deg,
        lat_geo_deg,
        lon_comp_deg,
        lat_comp_deg,
        map_factor,
        cos_alpha,
        sin_alpha,
    })
}

struct SchmidtRotationFactors {
    cos_alpha: Vec<f64>,
    sin_alpha: Vec<f64>,
    map_factor: Option<Vec<f64>>,
}

/// Fast lightweight builder returning only `(cos_alpha, sin_alpha)` (and optional `map_factor`)
/// on a Gaussian grid without computing/allocating 2D geographic/computational coordinate arrays.
fn schmidt_grid_rotation_factors_with_quad(
    grid: &GaussianGridSpec,
    quad: &GaussianQuadrature,
    params: &SchmidtParams,
    with_map_factor: bool,
) -> Result<SchmidtRotationFactors> {
    if quad.nlat != grid.nlat {
        return Err(FullposError::dim_mismatch(
            format!("quadrature nlat {}", grid.nlat),
            format!("{}", quad.nlat),
        ));
    }
    let npoints = grid.npoints;
    let mut cos_alpha = vec![0.0_f64; npoints];
    let mut sin_alpha = vec![0.0_f64; npoints];
    let mut map_factor = if with_map_factor {
        Some(vec![0.0_f64; npoints])
    } else {
        None
    };

    let (sin_p, cos_p, _) = params.pole_trig();
    let process_ring =
        |jgl: usize, ca_row: &mut [f64], sa_row: &mut [f64], mf_row: Option<&mut [f64]>| {
            let mu_c = quad.mu[jgl];
            if let Some(mf) = mf_row {
                mf.fill(schmidt_map_factor_at_mu_comp(mu_c, params.rstret));
            }
            if cos_p == 0.0_f64 {
                ca_row.fill(sin_p);
                sa_row.fill(0.0_f64);
                return;
            }
            let pole_cos_tol = fullpos_core::runtime_config::schmidt_pole_cos_tol();
            let (mu_t, cos_t) = schmidt_unstretch_mu_and_cos(mu_c, params.rstret);
            let s_ct = sin_p * cos_t;
            let c_mt = cos_p * mu_t;
            let nlon = ca_row.len();
            let dlon_rad = TAU / (nlon as f64);
            for i in 0..nlon {
                let (sin_lc, cos_lc) = ((i as f64) * dlon_rad).sin_cos();
                let a = s_ct + c_mt * cos_lc;
                let b = cos_p * sin_lc;
                let norm = a.hypot(b);
                if norm > pole_cos_tol {
                    ca_row[i] = a / norm;
                    sa_row[i] = b / norm;
                } else {
                    ca_row[i] = 1.0_f64;
                    sa_row[i] = 0.0_f64;
                }
            }
        };

    let use_par = should_parallelize(npoints);
    if use_par && grid.is_regular {
        let nlon = grid.nloen[0];
        if let Some(mf_vec) = map_factor.as_mut() {
            par_chunks_mut_3(
                &mut cos_alpha,
                &mut sin_alpha,
                mf_vec,
                nlon,
                true,
                |start, ca, sa, mf| process_ring(start / nlon, ca, sa, Some(mf)),
            );
        } else {
            par_chunks_mut_2(
                &mut cos_alpha,
                &mut sin_alpha,
                nlon,
                true,
                |start, ca, sa| process_ring(start / nlon, ca, sa, None),
            );
        }
    } else if use_par {
        let mut r_ca = cos_alpha.as_mut_slice();
        let mut r_sa = sin_alpha.as_mut_slice();
        let mut r_mf = map_factor.as_deref_mut().unwrap_or(&mut []);
        let mut rings = Vec::with_capacity(grid.nlat);
        for (jgl, &nlon) in grid.nloen.iter().enumerate() {
            let (ca, n_ca) = r_ca.split_at_mut(nlon);
            let (sa, n_sa) = r_sa.split_at_mut(nlon);
            r_ca = n_ca;
            r_sa = n_sa;
            let mf = if with_map_factor {
                let (m, n_m) = r_mf.split_at_mut(nlon);
                r_mf = n_m;
                Some(m)
            } else {
                None
            };
            rings.push((jgl, ca, sa, mf));
        }
        par_for_each_vec(rings, true, |(jgl, ca, sa, mf)| {
            process_ring(jgl, ca, sa, mf);
        });
    } else {
        let mut off = 0_usize;
        for (jgl, &nlon) in grid.nloen.iter().enumerate() {
            let end = off + nlon;
            let mf = map_factor.as_deref_mut().map(|m| &mut m[off..end]);
            process_ring(jgl, &mut cos_alpha[off..end], &mut sin_alpha[off..end], mf);
            off = end;
        }
    }

    Ok(SchmidtRotationFactors {
        cos_alpha,
        sin_alpha,
        map_factor,
    })
}

/// Evaluate the conformal map factor `M` at arbitrary geographic coordinates `(lon_geo_deg, lat_geo_deg)`.
pub fn schmidt_map_factor_geo(
    lon_geo_deg: &[f64],
    lat_geo_deg: &[f64],
    params: &SchmidtParams,
) -> Result<Vec<f64>> {
    validate_lon_lat_deg(lon_geo_deg, lat_geo_deg, "geographic")?;
    let n = lon_geo_deg.len();
    if params.is_unstretched() {
        return Ok(vec![1.0_f64; n]);
    }
    let mut out = vec![0.0_f64; n];
    let chunk = balanced_chunk_size(n, 512, 4_096);
    par_chunks_mut(&mut out, chunk, should_parallelize(n), |start, dst| {
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = schmidt_map_factor_at_geo_point(
                lon_geo_deg[start + i].to_radians(),
                lat_geo_deg[start + i].to_radians(),
                params,
            );
        }
    });
    Ok(out)
}

/// Compute per-latitude computational Schmidt map factor `M(mu')` (identical to
/// `stretched_map_factor_per_lat` since `M` on the computational sphere depends only on `mu'` and `c`).
pub fn schmidt_map_factor_per_lat(
    quad: &GaussianQuadrature,
    params: &SchmidtParams,
) -> Result<Vec<f64>> {
    stretched_map_factor_per_lat(quad, params.rstret)
}

/// Rotate horizontal wind pair `(u, v)` (`nfld` fields of length `npts`) between geographic
/// `(u, v)` and computational `(u', v')` bases using precomputed `(cos_alpha, sin_alpha)`.
///
/// - `inverse = false`: `u' = cos*u + sin*v`, `v' = -sin*u + cos*v` (divided by `map_factor`
///   when `scale_by_map_factor = true`).
/// - `inverse = true`: `u = cos*u' - sin*v'`, `v = sin*u' + cos*v'` (multiplied by
///   `map_factor` before rotation when `scale_by_map_factor = true`).
#[allow(clippy::too_many_arguments)]
pub fn schmidt_rotate_winds_into<T: FullposFloat, U: FullposFloat>(
    u: &[T],
    v: &[T],
    nfld: usize,
    cos_alpha: &[f64],
    sin_alpha: &[f64],
    map_factor: Option<&[f64]>,
    inverse: bool,
    scale_by_map_factor: bool,
    out_u: &mut [U],
    out_v: &mut [U],
) -> Result<()> {
    let npts = cos_alpha.len();
    if sin_alpha.len() != npts {
        return Err(FullposError::dim_mismatch(
            format!("sin_alpha length {npts}"),
            format!("{}", sin_alpha.len()),
        ));
    }
    if cos_alpha.iter().any(|&v| !v.is_finite()) {
        return Err(FullposError::InvalidArgument(
            "cos_alpha must contain finite values".to_string(),
        ));
    }
    if sin_alpha.iter().any(|&v| !v.is_finite()) {
        return Err(FullposError::InvalidArgument(
            "sin_alpha must contain finite values".to_string(),
        ));
    }
    if let Some(mf) = map_factor {
        if mf.len() != npts {
            return Err(FullposError::dim_mismatch(
                format!("map_factor length {npts}"),
                format!("{}", mf.len()),
            ));
        }
        if mf.iter().any(|&v| !v.is_finite() || v <= 0.0_f64) {
            return Err(FullposError::InvalidArgument(
                "map_factor must contain strictly positive finite values".to_string(),
            ));
        }
    } else if scale_by_map_factor {
        return Err(FullposError::InvalidArgument(
            "map_factor must be provided when scale_by_map_factor is true".to_string(),
        ));
    }
    let total = nfld
        .checked_mul(npts)
        .ok_or_else(|| FullposError::InvalidArgument("wind buffer size overflow".to_string()))?;
    if u.len() != total || v.len() != total || out_u.len() != total || out_v.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} wind values ({nfld} x {npts})"),
            format!(
                "u={}, v={}, out_u={}, out_v={}",
                u.len(),
                v.len(),
                out_u.len(),
                out_v.len()
            ),
        ));
    }
    if total == 0 {
        return Ok(());
    }

    let sgn = if inverse { -1.0_f64 } else { 1.0_f64 };
    type WindZipItem<'a, T, U> = ((&'a [T], &'a [T]), (&'a mut [U], &'a mut [U]));
    let rotate_field = |((u_in, v_in), (u_dst, v_dst)): WindZipItem<'_, T, U>| {
        if let (true, Some(mf)) = (scale_by_map_factor, map_factor) {
            if inverse {
                for i in 0..npts {
                    let g = mf[i];
                    let ui = u_in[i].to_f64() * g;
                    let vi = v_in[i].to_f64() * g;
                    let c = cos_alpha[i];
                    let s = sgn * sin_alpha[i];
                    u_dst[i] = U::from_f64(ui * c + vi * s);
                    v_dst[i] = U::from_f64(-ui * s + vi * c);
                }
            } else {
                for i in 0..npts {
                    let inv_g = 1.0_f64 / mf[i];
                    let ui = u_in[i].to_f64();
                    let vi = v_in[i].to_f64();
                    let c = cos_alpha[i];
                    let s = sgn * sin_alpha[i];
                    u_dst[i] = U::from_f64((ui * c + vi * s) * inv_g);
                    v_dst[i] = U::from_f64((-ui * s + vi * c) * inv_g);
                }
            }
        } else {
            for i in 0..npts {
                let ui = u_in[i].to_f64();
                let vi = v_in[i].to_f64();
                let c = cos_alpha[i];
                let s = sgn * sin_alpha[i];
                u_dst[i] = U::from_f64(ui * c + vi * s);
                v_dst[i] = U::from_f64(-ui * s + vi * c);
            }
        }
    };

    if should_parallelize(total) && nfld > 1 {
        par_chunks_mut_2(out_u, out_v, npts, true, |start, u_dst, v_dst| {
            rotate_field((
                (&u[start..start + npts], &v[start..start + npts]),
                (u_dst, v_dst),
            ));
        });
    } else if should_parallelize(total) && nfld == 1 {
        let chunk = balanced_chunk_size(npts, 512, 4_096);
        let mf_opt = if scale_by_map_factor {
            map_factor
        } else {
            None
        };
        par_chunks_mut_2(out_u, out_v, chunk, true, |off, u_dst, v_dst| {
            let end = off + u_dst.len();
            let u_in = &u[off..end];
            let v_in = &v[off..end];
            let ca = &cos_alpha[off..end];
            let sa = &sin_alpha[off..end];
            if let Some(mf) = mf_opt {
                let m = &mf[off..end];
                if inverse {
                    for i in 0..u_dst.len() {
                        let g = m[i];
                        let ui = u_in[i].to_f64() * g;
                        let vi = v_in[i].to_f64() * g;
                        let c = ca[i];
                        let s = sgn * sa[i];
                        u_dst[i] = U::from_f64(ui * c + vi * s);
                        v_dst[i] = U::from_f64(-ui * s + vi * c);
                    }
                } else {
                    for i in 0..u_dst.len() {
                        let inv_g = 1.0_f64 / m[i];
                        let ui = u_in[i].to_f64();
                        let vi = v_in[i].to_f64();
                        let c = ca[i];
                        let s = sgn * sa[i];
                        u_dst[i] = U::from_f64((ui * c + vi * s) * inv_g);
                        v_dst[i] = U::from_f64((-ui * s + vi * c) * inv_g);
                    }
                }
            } else {
                for i in 0..u_dst.len() {
                    let ui = u_in[i].to_f64();
                    let vi = v_in[i].to_f64();
                    let c = ca[i];
                    let s = sgn * sa[i];
                    u_dst[i] = U::from_f64(ui * c + vi * s);
                    v_dst[i] = U::from_f64(-ui * s + vi * c);
                }
            }
        });
    } else {
        u.chunks_exact(npts)
            .zip(v.chunks_exact(npts))
            .zip(
                out_u
                    .chunks_exact_mut(npts)
                    .zip(out_v.chunks_exact_mut(npts)),
            )
            .for_each(rotate_field);
    }

    Ok(())
}

/// Rotate horizontal winds `(u, v)` `(nfld, grid.npoints)` on Gaussian grid `grid` between
/// geographic and computational frames according to `params`, with a zero-overhead copy fast
/// path when `params` is unstretched and untilted. Delegates to [`schmidt_rotate_winds_into`].
#[allow(clippy::too_many_arguments)]
pub fn schmidt_rotate_winds_grid_into<T: FullposFloat>(
    u: &[T],
    v: &[T],
    nfld: usize,
    grid: &GaussianGridSpec,
    params: &SchmidtParams,
    inverse: bool,
    scale_by_map_factor: bool,
    out_u: &mut [T],
    out_v: &mut [T],
) -> Result<()> {
    let npoints = grid.npoints;
    let total = nfld
        .checked_mul(npoints)
        .ok_or_else(|| FullposError::InvalidArgument("wind buffer size overflow".to_string()))?;
    if u.len() != total || v.len() != total || out_u.len() != total || out_v.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} wind values ({nfld} x {npoints})"),
            format!(
                "u={}, v={}, out_u={}, out_v={}",
                u.len(),
                v.len(),
                out_u.len(),
                out_v.len()
            ),
        ));
    }
    if total == 0 {
        return Ok(());
    }
    // Zero-overhead fast path when unstretched and untilted pole.
    if params.is_north_pole()
        && (!scale_by_map_factor || params.is_unstretched())
        && (90.0_f64 - params.lat_p_deg).abs()
            <= fullpos_core::runtime_config::schmidt_pole_tol_deg()
    {
        out_u.copy_from_slice(u);
        out_v.copy_from_slice(v);
        return Ok(());
    }
    let quad = sugaw(grid.nlat)?;
    let rot = schmidt_grid_rotation_factors_with_quad(grid, &quad, params, scale_by_map_factor)?;
    schmidt_rotate_winds_into(
        u,
        v,
        nfld,
        &rot.cos_alpha,
        &rot.sin_alpha,
        rot.map_factor.as_deref(),
        inverse,
        scale_by_map_factor,
        out_u,
        out_v,
    )
}

/// Apply per-latitude `gm_lat[jgl]^power` scaling to `nfld` packed Gaussian fields in `buf`.
fn apply_per_lat_power<T: FullposFloat>(
    buf: &mut [T],
    nfld: usize,
    grid: &GaussianGridSpec,
    gm_lat: &[f64],
    power: i8,
) {
    if power == 0 || nfld == 0 {
        return;
    }
    let npoints = grid.npoints;
    let p_i32 = power as i32;
    let factors: Vec<f64> = gm_lat.iter().map(|&g| g.powi(p_i32)).collect();
    let scale_field = |field: &mut [T]| {
        let mut off = 0_usize;
        for (jgl, &nlon) in grid.nloen.iter().enumerate() {
            let fac = factors[jgl];
            for v in &mut field[off..off + nlon] {
                *v = T::from_f64(v.to_f64() * fac);
            }
            off += nlon;
        }
    };
    par_chunks_mut(
        buf,
        npoints,
        should_parallelize(nfld.saturating_mul(npoints)) && nfld > 1,
        |_start, field| scale_field(field),
    );
}

/// Spectral fit of scalar field(s) `(nfld, npoints)` on a Schmidt computational Gaussian grid
/// to ECTRANS spectral coefficients `(nfld, nspec2)`.
///
/// When `map_factor_power == 0` (or `rstret == 1.0`), delegates directly to
/// [`crate::engine::SpectralPlan::fit_into`] with zero overhead. When `map_factor_power != 0`,
/// divides grid values by `M(mu')^map_factor_power` in bounded chunks before fitting.
pub fn schmidt_spectral_fit_into<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    grid: &GaussianGridSpec,
    trunc: usize,
    params: &SchmidtParams,
    map_factor_power: i8,
    out: &mut [T],
) -> Result<()> {
    let plan = global_spectral_cache().get_or_build(grid.clone(), trunc)?;
    if map_factor_power == 0 || params.is_unstretched() {
        return plan.fit_into(values, nfld, out);
    }
    let npoints = grid.npoints;
    let nspec2 = plan.geometry.nspec2;
    if values.len() != nfld * npoints {
        return Err(FullposError::dim_mismatch(
            format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
            format!("{} grid points", values.len()),
        ));
    }
    if out.len() != nfld * nspec2 {
        return Err(FullposError::dim_mismatch(
            format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
            format!("{} spectral values", out.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }
    let gm_lat = schmidt_map_factor_per_lat(&plan.quadrature, params)?;
    let chunk_cap = plan.choose_field_chunk(nfld, 1);
    let mut scaled = vec![T::ZERO; chunk_cap * npoints];
    let mut ws = SpectralWorkspace::new();
    let mut f0 = 0_usize;
    while f0 < nfld {
        let f1 = (f0 + chunk_cap).min(nfld);
        let cnt = f1 - f0;
        let work = &mut scaled[..cnt * npoints];
        work.copy_from_slice(&values[f0 * npoints..f1 * npoints]);
        apply_per_lat_power(work, cnt, grid, &gm_lat, -map_factor_power);
        plan.fit_into_with_workspace(
            T::as_float_slice(work),
            cnt,
            T::as_float_slice_mut(&mut out[f0 * nspec2..f1 * nspec2]),
            &mut ws,
        )?;
        f0 = f1;
    }
    Ok(())
}

/// Spectral synthesis of scalar coefficients `(nfld, nspec2)` onto a Schmidt computational
/// Gaussian grid `(nfld, npoints)`.
///
/// When `map_factor_power == 0` (or `rstret == 1.0`), delegates directly to
/// [`crate::engine::SpectralPlan::synthesis_into`] with zero overhead. When
/// `map_factor_power != 0`, multiplies synthesized grid values by `M(mu')^map_factor_power`.
pub fn schmidt_spectral_synthesis_into<T: FullposFloat>(
    coeffs: &[T],
    nfld: usize,
    grid: &GaussianGridSpec,
    trunc: usize,
    params: &SchmidtParams,
    map_factor_power: i8,
    out: &mut [T],
) -> Result<()> {
    let plan = global_spectral_cache().get_or_build(grid.clone(), trunc)?;
    if map_factor_power == 0 || params.is_unstretched() {
        return plan.synthesis_into(coeffs, nfld, out);
    }
    let npoints = grid.npoints;
    let nspec2 = plan.geometry.nspec2;
    if coeffs.len() != nfld * nspec2 {
        return Err(FullposError::dim_mismatch(
            format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
            format!("{} spectral values", coeffs.len()),
        ));
    }
    if out.len() != nfld * npoints {
        return Err(FullposError::dim_mismatch(
            format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
            format!("{} grid points", out.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }
    let gm_lat = schmidt_map_factor_per_lat(&plan.quadrature, params)?;
    let chunk_cap = plan.choose_field_chunk(nfld, 1);
    let mut ws = SpectralWorkspace::new();
    let mut f0 = 0_usize;
    while f0 < nfld {
        let f1 = (f0 + chunk_cap).min(nfld);
        let cnt = f1 - f0;
        let out_chunk = &mut out[f0 * npoints..f1 * npoints];
        plan.synthesis_into_with_workspace(
            T::as_float_slice(&coeffs[f0 * nspec2..f1 * nspec2]),
            cnt,
            T::as_float_slice_mut(out_chunk),
            &mut ws,
        )?;
        apply_per_lat_power(out_chunk, cnt, grid, &gm_lat, map_factor_power);
        f0 = f1;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Risbo (1996) Wigner-D SO(3) Spectral Coefficient Rotation
// ---------------------------------------------------------------------------

/// Decompose a 3D rotation matrix `Q in SO(3)` into ZYZ Euler angles `(alpha, beta, gamma)`
/// satisfying `Q = R_z(alpha) * R_y(beta) * R_z(gamma)`.
pub(crate) fn zyz_euler_from_mat(q: &[[f64; 3]; 3]) -> (f64, f64, f64) {
    let cos_b = q[2][2].clamp(-1.0_f64, 1.0_f64);
    let sin_b = q[0][2].hypot(q[1][2]);
    if sin_b > 1.0e-13 {
        let beta = sin_b.atan2(cos_b);
        let alpha = q[1][2].atan2(q[0][2]);
        let gamma = q[2][1].atan2(-q[2][0]);
        (alpha, beta, gamma)
    } else if cos_b >= 0.0_f64 {
        let alpha = q[1][0].atan2(q[0][0]);
        (alpha, 0.0_f64, 0.0_f64)
    } else {
        let alpha = (-q[1][0]).atan2(-q[0][0]);
        (alpha, PI, 0.0_f64)
    }
}

/// Rotate `nfld` real spherical-harmonic fields `(nfld, nspec2)` under `r_2 = Q * r_1`
/// using the exact Masters & Richards-Dinger (1998) two-sided inward tridiagonal
/// Wigner-`d` recurrence (parallelized across degree `ell` with Rayon).
///
/// Unconditionally stable to `< 1e-12` for high truncation (`T = 159`, `T = 639`, ...).
pub(crate) fn wigner_rotate_spectral(
    coeffs: &[f64],
    nfld: usize,
    trunc: usize,
    q: &[[f64; 3]; 3],
    out: &mut [f64],
) -> Result<()> {
    let mut out_blocks = [out];
    wigner_rotate_spectral_blocks(&[coeffs], nfld, trunc, q, &mut out_blocks)
}

/// Rotate `blocks.len()` spectral field blocks (each `(nfld, nspec2)`) simultaneously under
/// `r_2 = Q * r_1` while computing each Wigner-`d` matrix `d^(ell)` **only once** per degree `ell`.
pub(crate) fn wigner_rotate_spectral_blocks(
    blocks: &[&[f64]],
    nfld: usize,
    trunc: usize,
    q: &[[f64; 3]; 3],
    out_blocks: &mut [&mut [f64]],
) -> Result<()> {
    let nspec2 = nspec2_for_truncation(trunc)?;
    let nblocks = blocks.len();
    if out_blocks.len() != nblocks {
        return Err(FullposError::dim_mismatch(
            format!("{nblocks} output spectral blocks"),
            format!("{} output spectral blocks", out_blocks.len()),
        ));
    }
    for (b, &blk) in blocks.iter().enumerate() {
        if blk.len() != nfld * nspec2 || out_blocks[b].len() != nfld * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
                format!("in={}, out={}", blk.len(), out_blocks[b].len()),
            ));
        }
    }
    if nfld == 0 || nblocks == 0 {
        return Ok(());
    }

    let total_f = nblocks * nfld;
    let (alpha, beta, gamma) = zyz_euler_from_mat(q);

    let mut m_offsets = Vec::with_capacity(trunc + 1);
    let mut off = 0_usize;
    for m in 0..=trunc {
        m_offsets.push(off);
        off += 2 * (trunc + 1 - m);
    }

    // Fast path for pure azimuthal rotation (`beta == 0`, `R_z(alpha + gamma)`).
    if beta <= 1.0e-14 {
        let phi = alpha + gamma;
        for (b, &blk) in blocks.iter().enumerate() {
            let out_blk = &mut out_blocks[b];
            for f in 0..nfld {
                let src_f = &blk[f * nspec2..(f + 1) * nspec2];
                let dst_f = &mut out_blk[f * nspec2..(f + 1) * nspec2];
                for n in 0..=trunc {
                    dst_f[2 * n] = src_f[2 * n];
                    dst_f[2 * n + 1] = 0.0_f64;
                }
                for (m, &m_off) in m_offsets.iter().enumerate().skip(1) {
                    let (sin_m, cos_m) = ((m as f64) * phi).sin_cos();
                    for n in m..=trunc {
                        let idx = m_off + 2 * (n - m);
                        let ar = src_f[idx];
                        let ai = src_f[idx + 1];
                        dst_f[idx] = ar * cos_m + ai * sin_m;
                        dst_f[idx + 1] = ai * cos_m - ar * sin_m;
                    }
                }
            }
        }
        return Ok(());
    }

    // Fast path for `beta == pi`: d^(ell)_{m', m}(pi) = (-1)^(ell + m) * delta_{m', -m}.
    if (PI - beta).abs() <= 1.0e-14 {
        for (b, &blk) in blocks.iter().enumerate() {
            let out_blk = &mut out_blocks[b];
            for f in 0..nfld {
                let src_f = &blk[f * nspec2..(f + 1) * nspec2];
                let dst_f = &mut out_blk[f * nspec2..(f + 1) * nspec2];
                for ell in 0..=trunc {
                    let s0 = if ell.is_multiple_of(2) {
                        1.0_f64
                    } else {
                        -1.0_f64
                    };
                    dst_f[2 * ell] = s0 * src_f[2 * ell];
                    dst_f[2 * ell + 1] = 0.0_f64;
                    let sign = s0;
                    for (m, &m_off) in m_offsets.iter().enumerate().take(ell + 1).skip(1) {
                        let idx = m_off + 2 * (ell - m);
                        // (-1)^m * (-1)^(ell+m) = (-1)^ell; (ar - i*ai) * e^{-i*m*(alpha - gamma)}
                        let ar = src_f[idx];
                        let ai = src_f[idx + 1];
                        let (sin_p, cos_p) = ((m as f64) * (alpha - gamma)).sin_cos();
                        dst_f[idx] = sign * (ar * cos_p - ai * sin_p);
                        dst_f[idx + 1] = sign * (-ai * cos_p - ar * sin_p);
                    }
                }
            }
        }
        return Ok(());
    }

    let (sin_b, cos_b) = beta.sin_cos();
    let cos_b_nonneg = cos_b >= 0.0_f64;
    let two_sin_half_sq = if cos_b_nonneg {
        let s = (0.5_f64 * beta).sin();
        2.0_f64 * s * s
    } else {
        let s = (0.5_f64 * sin_b.atan2(-cos_b)).sin();
        2.0_f64 * s * s
    };
    let mp_sign = if cos_b_nonneg { 1.0_f64 } else { -1.0_f64 };
    let signed_two_s2 = if cos_b_nonneg {
        -two_sin_half_sq
    } else {
        two_sin_half_sq
    };
    let diag_term = |mp_f: f64, mf: f64| -> f64 { (mp_sign * mp_f - mf) + mp_f * signed_two_s2 };

    // Precompute e^{-i m gamma} and e^{-i m alpha} for m = 0..=trunc.
    let exp_neg_gamma: Vec<(f64, f64)> = (0..=trunc)
        .map(|m| {
            let (sg, cg) = ((m as f64) * gamma).sin_cos();
            (cg, -sg)
        })
        .collect();
    let exp_neg_alpha: Vec<(f64, f64)> = (0..=trunc)
        .map(|m| {
            let (sa, ca) = ((m as f64) * alpha).sin_cos();
            (ca, -sa)
        })
        .collect();

    // ell = 0 is rotationally invariant.
    for (b, &blk) in blocks.iter().enumerate() {
        let out_blk = &mut out_blocks[b];
        for f in 0..nfld {
            out_blk[f * nspec2] = blk[f * nspec2];
            out_blk[f * nspec2 + 1] = 0.0_f64;
        }
    }

    if trunc == 0 {
        return Ok(());
    }

    // Compute per-degree rotated spectral coefficients with balanced low/high degree pairing
    // and per-worker reusable scratch across `ell = 1..=trunc`.
    let use_par = should_parallelize(trunc * trunc * trunc);

    #[derive(Default)]
    struct WignerEllScratch {
        c_off: Vec<f64>,
        inv_c_off: Vec<f64>,
        d_sub: Vec<f64>,
        col_r: Vec<f64>,
        col_l: Vec<f64>,
        g_mat: Vec<f64>,
        h_mat: Vec<f64>,
    }

    let per_ell: Vec<Vec<f64>> = map_wavenumbers_balanced::<WignerEllScratch, Vec<f64>, _>(
        trunc - 1,
        use_par,
        |scratch, idx| {
            let ell = idx + 1;
            let dim = 2 * ell + 1;
            let rows_out = ell + 1;
            let ell_f = ell as f64;

            // c_off[k] = sin_b * sqrt((2*ell - k)*(k + 1)), and inv_c_off[k] = 1.0 / c_off[k].
            scratch.c_off.resize(dim, 0.0_f64);
            scratch.inv_c_off.resize(dim, 0.0_f64);
            let c_off = &mut scratch.c_off[..dim];
            let inv_c_off = &mut scratch.inv_c_off[..dim];
            for k in 0..(dim - 1) {
                let a = (2 * ell - k) as f64;
                let b = (k + 1) as f64;
                let c_val = sin_b * (a * b).sqrt();
                c_off[k] = c_val;
                inv_c_off[k] = 1.0_f64 / c_val;
            }

            scratch.d_sub.resize(rows_out * dim, 0.0_f64);
            scratch.col_r.resize(dim, 0.0_f64);
            scratch.col_l.resize(dim, 0.0_f64);
            let d_sub = &mut scratch.d_sub[..rows_out * dim];
            let col_r = &mut scratch.col_r[..dim];
            let col_l = &mut scratch.col_l[..dim];

            for m in 0..=ell {
                let mf = m as f64;
                let raw_center = (ell_f + mf * cos_b).round() as isize;
                let center = raw_center.clamp(1, (dim as isize) - 2) as usize;
                let left_stop = center + 1;
                let right_stop = center - 1;

                let init_sign = if (ell - m).is_multiple_of(2) {
                    1.0_f64
                } else {
                    -1.0_f64
                };
                col_r[dim - 1] = init_sign * 1.0e-150;
                col_r[dim - 2] =
                    -2.0_f64 * diag_term(ell_f, mf) * col_r[dim - 1] * inv_c_off[dim - 2];
                for k in (right_stop + 1..=dim - 2).rev() {
                    let mp_f = (k as f64) - ell_f;
                    let v_next = -(2.0_f64 * diag_term(mp_f, mf) * col_r[k]
                        + c_off[k] * col_r[k + 1])
                        * inv_c_off[k - 1];
                    col_r[k - 1] = v_next;
                    if v_next.abs() > 1.0e100 {
                        for slot in &mut col_r[k - 1..dim] {
                            *slot *= 1.0e-150;
                        }
                    }
                }

                col_l[0] = 1.0e-150;
                col_l[1] = -2.0_f64 * diag_term(-ell_f, mf) * col_l[0] * inv_c_off[0];
                for k in 1..left_stop {
                    let mp_f = (k as f64) - ell_f;
                    let w_next = -(2.0_f64 * diag_term(mp_f, mf) * col_l[k]
                        + c_off[k - 1] * col_l[k - 1])
                        * inv_c_off[k];
                    col_l[k + 1] = w_next;
                    if w_next.abs() > 1.0e100 {
                        for slot in &mut col_l[0..=k + 1] {
                            *slot *= 1.0e-150;
                        }
                    }
                }

                let p0 = center;
                let p1 = center + 1;
                let pivot =
                    if col_r[p0].abs() * col_l[p0].abs() >= col_r[p1].abs() * col_l[p1].abs() {
                        p0
                    } else {
                        p1
                    };
                let ratio = col_r[pivot] / col_l[pivot];
                for k in 0..pivot {
                    col_r[k] = col_l[k] * ratio;
                }

                let norm_sq: f64 = col_r.iter().map(|&x| x * x).sum();
                let inv_norm = 1.0_f64 / norm_sq.sqrt();
                for slot in col_r.iter_mut() {
                    *slot *= inv_norm;
                }

                let dst_pos = &mut d_sub[(ell + m) * rows_out..(ell + m + 1) * rows_out];
                dst_pos.copy_from_slice(&col_r[ell..dim]);
                if m > 0 {
                    let dst_neg = &mut d_sub[(ell - m) * rows_out..(ell - m + 1) * rows_out];
                    for (mp, slot) in dst_neg.iter_mut().enumerate() {
                        let sgn = if (mp + m).is_multiple_of(2) {
                            1.0_f64
                        } else {
                            -1.0_f64
                        };
                        *slot = sgn * col_r[ell - mp];
                    }
                }
            }

            // Stream `g_mat` and `h_mat` in bounded field sub-blocks while `d_sub` stays resident.
            let d_ref = faer::MatRef::from_column_major_slice(d_sub, rows_out, dim);
            let mut ell_out = vec![0.0_f64; rows_out * 2 * total_f];
            let mut gf0 = 0_usize;
            while gf0 < total_f {
                let gf1 = (gf0 + WIGNER_FIELD_BLOCK).min(total_f);
                let blk_f = gf1 - gf0;
                let cols = 2 * blk_f;
                scratch.g_mat.resize(dim * cols, 0.0_f64);
                scratch.h_mat.resize(rows_out * cols, 0.0_f64);
                let g_buf = &mut scratch.g_mat[..dim * cols];
                let h_buf = &mut scratch.h_mat[..rows_out * cols];

                for gf_loc in 0..blk_f {
                    let gf = gf0 + gf_loc;
                    let b_idx = gf / nfld;
                    let f = gf % nfld;
                    let src_f = &blocks[b_idx][f * nspec2..(f + 1) * nspec2];
                    let col_r_off = (2 * gf_loc) * dim;
                    let col_i_off = (2 * gf_loc + 1) * dim;
                    g_buf[col_r_off + ell] = src_f[2 * ell];
                    g_buf[col_i_off + ell] = 0.0_f64;
                    for m in 1..=ell {
                        let idx_m = m_offsets[m] + 2 * (ell - m);
                        let ar = src_f[idx_m];
                        let ai = src_f[idx_m + 1];
                        let (cg, sg_neg) = exp_neg_gamma[m];
                        let sign = if m % 2 == 1 { -1.0_f64 } else { 1.0_f64 };
                        let cp_r = sign * ar;
                        let cp_i = sign * ai;
                        g_buf[col_r_off + ell + m] = cp_r * cg - cp_i * sg_neg;
                        g_buf[col_i_off + ell + m] = cp_r * sg_neg + cp_i * cg;
                        g_buf[col_r_off + ell - m] = ar * cg - ai * sg_neg;
                        g_buf[col_i_off + ell - m] = -ar * sg_neg - ai * cg;
                    }
                }

                let g_ref = faer::MatRef::from_column_major_slice(g_buf, dim, cols);
                let mut h_mut = faer::MatMut::from_column_major_slice_mut(h_buf, rows_out, cols);
                matmul(
                    h_mut.as_mut(),
                    Accum::Replace,
                    d_ref,
                    g_ref,
                    1.0_f64,
                    Par::Seq,
                );

                for gf_loc in 0..blk_f {
                    let gf = gf0 + gf_loc;
                    let base = gf * rows_out * 2;
                    let h_r_off = (2 * gf_loc) * rows_out;
                    let h_i_off = (2 * gf_loc + 1) * rows_out;
                    ell_out[base] = h_buf[h_r_off];
                    ell_out[base + 1] = 0.0_f64;
                    for mp in 1..=ell {
                        let hr = h_buf[h_r_off + mp];
                        let hi = h_buf[h_i_off + mp];
                        let (ca, sa_neg) = exp_neg_alpha[mp];
                        let sign = if mp % 2 == 1 { -1.0_f64 } else { 1.0_f64 };
                        ell_out[base + 2 * mp] = sign * (hr * ca - hi * sa_neg);
                        ell_out[base + 2 * mp + 1] = sign * (hr * sa_neg + hi * ca);
                    }
                }
                gf0 = gf1;
            }
            ell_out
        },
    );

    for (idx_e, ell_out) in per_ell.iter().enumerate() {
        let ell = idx_e + 1;
        let rows_out = ell + 1;
        for (b_idx, out_blk) in out_blocks.iter_mut().enumerate() {
            for f in 0..nfld {
                let gf = b_idx * nfld + f;
                let src_base = gf * rows_out * 2;
                let dst_f = &mut out_blk[f * nspec2..(f + 1) * nspec2];
                dst_f[2 * ell] = ell_out[src_base];
                dst_f[2 * ell + 1] = 0.0_f64;
                for (mp, &m_off) in m_offsets.iter().enumerate().take(ell + 1).skip(1) {
                    let idx = m_off + 2 * (ell - mp);
                    dst_f[idx] = ell_out[src_base + 2 * mp];
                    dst_f[idx + 1] = ell_out[src_base + 2 * mp + 1];
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Fast 1D Per-Wavenumber De-stretching & VDTUV Helpers (Tier 3 Optimization)
// ---------------------------------------------------------------------------

/// Precomputed per-wavenumber Legendre tables and quadrature weights for exact 1D Schmidt
/// de-stretching from truncation `trunc` (stretching `rstret`) onto an unstretched sphere at `t_geo`.
pub(crate) struct SchmidtDestretchPlan {
    trunc: usize,
    t_geo: usize,
    ndgl: usize,
    ndgnh: usize,
    nspec2_src: usize,
    nspec2_geo: usize,
    m_offsets_src: Vec<usize>,
    m_offsets_geo: Vec<usize>,
    row_scale: Vec<f64>,
    p_src: Vec<Mat<f64>>,
    p_sym: Vec<Mat<f64>>,
    p_asym: Vec<Mat<f64>>,
}

impl SchmidtDestretchPlan {
    fn build(
        trunc: usize,
        rstret: f64,
        t_geo: usize,
        ndgl: usize,
        scale_m1_sq: bool,
    ) -> Result<Self> {
        let quad_geo = sugaw(ndgl)?;
        let ndgnh = ndgl / 2;
        let mut mus_comp = Vec::with_capacity(ndgl);
        let mut row_scale = Vec::with_capacity(ndgl);
        for (&mu_geo, &w) in quad_geo.mu.iter().zip(&quad_geo.weights) {
            mus_comp.push(schmidt_stretched_mu(mu_geo, rstret));
            row_scale.push(if scale_m1_sq {
                w * schmidt_map_factor_sq(mu_geo, rstret)
            } else {
                w
            });
        }
        let p_src = eval_legendre_on_mus(&mus_comp, trunc, trunc);
        let (p_sym, p_asym) = eval_legendre_split_nh(&quad_geo.mu[..ndgnh], trunc, t_geo);

        let nspec2_src = nspec2_for_truncation(trunc)?;
        let nspec2_geo = nspec2_for_truncation(t_geo)?;
        let mut m_offsets_src = Vec::with_capacity(trunc + 1);
        let mut m_offsets_geo = Vec::with_capacity(trunc + 1);
        let mut off_s = 0_usize;
        let mut off_g = 0_usize;
        for m in 0..=trunc {
            m_offsets_src.push(off_s);
            m_offsets_geo.push(off_g);
            off_s += 2 * (trunc + 1 - m);
            off_g += 2 * (t_geo + 1 - m);
        }

        Ok(Self {
            trunc,
            t_geo,
            ndgl,
            ndgnh,
            nspec2_src,
            nspec2_geo,
            m_offsets_src,
            m_offsets_geo,
            row_scale,
            p_src,
            p_sym,
            p_asym,
        })
    }

    fn estimated_bytes(&self) -> usize {
        use crate::{mat_bytes, vec_bytes};
        let mats_bytes: usize = self
            .p_src
            .iter()
            .chain(self.p_sym.iter())
            .chain(self.p_asym.iter())
            .map(mat_bytes)
            .sum();
        core::mem::size_of::<Self>()
            + vec_bytes(&self.m_offsets_src)
            + vec_bytes(&self.m_offsets_geo)
            + vec_bytes(&self.row_scale)
            + vec_bytes(&self.p_src)
            + vec_bytes(&self.p_sym)
            + vec_bytes(&self.p_asym)
            + mats_bytes
    }

    /// Project `blocks` of `(nfld_chunk, nspec2_src)` coefficients into pre-zeroed `out_blocks`
    /// of `(nfld_chunk, nspec2_geo)` unstretched spherical harmonics (modes with `m > trunc` remain zero).
    fn apply_into(&self, blocks: &[&[f64]], nfld_chunk: usize, out_blocks: &mut [&mut [f64]]) {
        let nblocks = blocks.len();
        let total_f = nblocks * nfld_chunk;
        if total_f == 0 {
            return;
        }

        let use_par = should_parallelize(
            total_f
                .saturating_mul(self.ndgl)
                .saturating_mul(self.t_geo + 1),
        );

        // Per-m scratch: (b_src, f_lat, f_sym, f_asym, a_sym, a_asym)
        type Scratch = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

        let proj_by_m: Vec<(Vec<f64>, Vec<f64>)> =
            map_wavenumbers_balanced::<Scratch, (Vec<f64>, Vec<f64>), _>(
                self.trunc,
                use_par,
                |(b_src, f_lat, f_sym, f_asym, a_sym, a_asym), m| {
                    let ncols_src = self.trunc + 1 - m;
                    let n_sym = (self.t_geo - m) / 2 + 1;
                    let n_asym = (self.t_geo - m).div_ceil(2);
                    let kifc = if m == 0 { total_f } else { 2 * total_f };

                    b_src.resize(ncols_src * kifc, 0.0_f64);
                    f_lat.resize(self.ndgl * kifc, 0.0_f64);
                    f_sym.resize(self.ndgnh * kifc, 0.0_f64);
                    f_asym.resize(self.ndgnh * kifc, 0.0_f64);

                    let m_off_s = self.m_offsets_src[m];
                    if m == 0 {
                        for (b_idx, blk) in blocks.iter().enumerate() {
                            for f_loc in 0..nfld_chunk {
                                let gf = b_idx * nfld_chunk + f_loc;
                                let src = &blk[f_loc * self.nspec2_src + m_off_s..];
                                let col = &mut b_src[gf * ncols_src..(gf + 1) * ncols_src];
                                for k in 0..ncols_src {
                                    col[k] = src[2 * k];
                                }
                            }
                        }
                    } else {
                        for (b_idx, blk) in blocks.iter().enumerate() {
                            for f_loc in 0..nfld_chunk {
                                let gf = b_idx * nfld_chunk + f_loc;
                                let src = &blk[f_loc * self.nspec2_src + m_off_s..];
                                let col0 = (2 * gf) * ncols_src;
                                let col1 = (2 * gf + 1) * ncols_src;
                                for k in 0..ncols_src {
                                    b_src[col0 + k] = src[2 * k];
                                    b_src[col1 + k] = src[2 * k + 1];
                                }
                            }
                        }
                    }

                    let b_ref = faer::MatRef::from_column_major_slice(
                        &b_src[..ncols_src * kifc],
                        ncols_src,
                        kifc,
                    );
                    let mut f_mut = faer::MatMut::from_column_major_slice_mut(
                        &mut f_lat[..self.ndgl * kifc],
                        self.ndgl,
                        kifc,
                    );
                    matmul(
                        f_mut.as_mut(),
                        Accum::Replace,
                        self.p_src[m].as_ref(),
                        b_ref,
                        1.0_f64,
                        Par::Seq,
                    );

                    // Weight by quadrature (and optional M1^2) and fold N/S hemispheres.
                    for col in 0..kifc {
                        let f_col = &f_lat[col * self.ndgl..(col + 1) * self.ndgl];
                        let fs_col = &mut f_sym[col * self.ndgnh..(col + 1) * self.ndgnh];
                        let fa_col = &mut f_asym[col * self.ndgnh..(col + 1) * self.ndgnh];
                        for j in 0..self.ndgnh {
                            let j_s = self.ndgl - 1 - j;
                            let v_nh = self.row_scale[j] * f_col[j];
                            let v_sh = self.row_scale[j_s] * f_col[j_s];
                            fs_col[j] = v_nh + v_sh;
                            fa_col[j] = v_nh - v_sh;
                        }
                    }

                    a_sym.resize(n_sym * kifc, 0.0_f64);
                    let fs_ref = faer::MatRef::from_column_major_slice(
                        &f_sym[..self.ndgnh * kifc],
                        self.ndgnh,
                        kifc,
                    );
                    let mut as_mut = faer::MatMut::from_column_major_slice_mut(
                        &mut a_sym[..n_sym * kifc],
                        n_sym,
                        kifc,
                    );
                    matmul(
                        as_mut.as_mut(),
                        Accum::Replace,
                        self.p_sym[m].transpose(),
                        fs_ref,
                        1.0_f64,
                        Par::Seq,
                    );

                    let mut out_asym = Vec::new();
                    if n_asym > 0 {
                        a_asym.resize(n_asym * kifc, 0.0_f64);
                        let fa_ref = faer::MatRef::from_column_major_slice(
                            &f_asym[..self.ndgnh * kifc],
                            self.ndgnh,
                            kifc,
                        );
                        let mut aa_mut = faer::MatMut::from_column_major_slice_mut(
                            &mut a_asym[..n_asym * kifc],
                            n_asym,
                            kifc,
                        );
                        matmul(
                            aa_mut.as_mut(),
                            Accum::Replace,
                            self.p_asym[m].transpose(),
                            fa_ref,
                            1.0_f64,
                            Par::Seq,
                        );
                        out_asym.extend_from_slice(&a_asym[..n_asym * kifc]);
                    }

                    (a_sym[..n_sym * kifc].to_vec(), out_asym)
                },
            );

        for (m, (as_buf, aa_buf)) in proj_by_m.iter().enumerate() {
            let n_sym = (self.t_geo - m) / 2 + 1;
            let n_asym = (self.t_geo - m).div_ceil(2);
            let m_off_g = self.m_offsets_geo[m];
            if m == 0 {
                for (b_idx, out_blk) in out_blocks.iter_mut().enumerate() {
                    for f_loc in 0..nfld_chunk {
                        let gf = b_idx * nfld_chunk + f_loc;
                        let dst = &mut out_blk[f_loc * self.nspec2_geo + m_off_g..];
                        let s_col = &as_buf[gf * n_sym..(gf + 1) * n_sym];
                        for (idx, &v) in s_col.iter().enumerate() {
                            dst[4 * idx] = v;
                        }
                        if n_asym > 0 {
                            let a_col = &aa_buf[gf * n_asym..(gf + 1) * n_asym];
                            for (idx, &v) in a_col.iter().enumerate() {
                                dst[2 * (2 * idx + 1)] = v;
                            }
                        }
                    }
                }
            } else {
                for (b_idx, out_blk) in out_blocks.iter_mut().enumerate() {
                    for f_loc in 0..nfld_chunk {
                        let gf = b_idx * nfld_chunk + f_loc;
                        let dst = &mut out_blk[f_loc * self.nspec2_geo + m_off_g..];
                        let sr = &as_buf[(2 * gf) * n_sym..(2 * gf + 1) * n_sym];
                        let si = &as_buf[(2 * gf + 1) * n_sym..(2 * gf + 2) * n_sym];
                        for idx in 0..n_sym {
                            dst[4 * idx] = sr[idx];
                            dst[4 * idx + 1] = si[idx];
                        }
                        if n_asym > 0 {
                            let ar = &aa_buf[(2 * gf) * n_asym..(2 * gf + 1) * n_asym];
                            let ai = &aa_buf[(2 * gf + 1) * n_asym..(2 * gf + 2) * n_asym];
                            for idx in 0..n_asym {
                                let base = 2 * (2 * idx + 1);
                                dst[base] = ar[idx];
                                dst[base + 1] = ai[idx];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Convert spectral `(vor, div)` at truncation `trunc` into extended `(u_spec, v_spec)` up to `trunc + 1`.
fn build_vdtuv_specs(
    vor: &[f64],
    div: &[f64],
    nfld: usize,
    trunc: usize,
) -> (Vec<f64>, Vec<f64>, usize) {
    let nspec2 = (trunc + 1) * (trunc + 2);
    let nspec2_ext = (trunc + 1) * (trunc + 4);
    let max_deg = trunc + 1;
    let ra2 = RA * RA;
    let mut rlapin = vec![0.0_f64; trunc + 3];
    for (n, slot) in rlapin.iter_mut().enumerate().skip(1) {
        let nf = n as f64;
        *slot = -ra2 / (nf * (nf + 1.0_f64));
    }
    let mut m_offsets_local = Vec::with_capacity(trunc + 1);
    let mut m_offsets_ext = Vec::with_capacity(trunc + 1);
    let mut reps_off = 0_usize;
    let mut repsnm_offsets = Vec::with_capacity(trunc + 1);
    let mut off = 0_usize;
    let mut off_ext = 0_usize;
    for m in 0..=trunc {
        m_offsets_local.push(off);
        m_offsets_ext.push(off_ext);
        repsnm_offsets.push(reps_off);
        off += 2 * (trunc + 1 - m);
        off_ext += 2 * (trunc + 2 - m);
        reps_off += trunc + 3 - m;
    }
    let mut repsnm = Vec::with_capacity(reps_off);
    for m in 0..=trunc {
        let m2 = (m as f64) * (m as f64);
        for n in m..=(trunc + 2) {
            if n == m {
                repsnm.push(0.0_f64);
            } else {
                let n2 = (n as f64) * (n as f64);
                repsnm.push(((n2 - m2) / (4.0_f64 * n2 - 1.0_f64)).sqrt());
            }
        }
    }
    let mut u_sp = vec![0.0_f64; nfld * nspec2_ext];
    let mut v_sp = vec![0.0_f64; nfld * nspec2_ext];
    let compute_field = |(f, (u_f, v_f)): (usize, (&mut [f64], &mut [f64]))| {
        for m in 0..=trunc {
            let m_off = m_offsets_local[m];
            let ext_off = m_offsets_ext[m];
            let in_len = 2 * (trunc + 1 - m);
            let ext_len = 2 * (trunc + 2 - m);
            let r_off = repsnm_offsets[m];
            let r_len = trunc + 3 - m;
            vdtuv_m_tables(
                trunc,
                &rlapin,
                &repsnm[r_off..r_off + r_len],
                m,
                &vor[f * nspec2 + m_off..f * nspec2 + m_off + in_len],
                &div[f * nspec2 + m_off..f * nspec2 + m_off + in_len],
                &mut u_f[ext_off..ext_off + ext_len],
                &mut v_f[ext_off..ext_off + ext_len],
                max_deg,
            );
        }
    };
    par_chunks_mut_2(
        &mut u_sp,
        &mut v_sp,
        nspec2_ext,
        should_parallelize(nfld.saturating_mul(nspec2_ext)) && nfld > 1,
        |start, u_dst, v_dst| compute_field((start / nspec2_ext, (u_dst, v_dst))),
    );
    (u_sp, v_sp, max_deg)
}

// ---------------------------------------------------------------------------
// Fast 1D-Ring Legendre + FFT Evaluation (Tier 1, Tier 2 & Tier 3)
// ---------------------------------------------------------------------------

/// Reusable ring Legendre table exploiting N/S symmetry (`eval_legendre_split_nh`) when
/// `mus_eval` is equatorially symmetric (halving both memory and setup/DGEMM FLOPs).
pub(crate) enum RingLegendreCache {
    Full(Vec<Mat<f64>>),
    SymmetricNh {
        ndgnh: usize,
        sym: Vec<Mat<f64>>,
        asym: Vec<Mat<f64>>,
    },
}

impl RingLegendreCache {
    fn build(trunc: usize, max_deg: usize, mus_eval: &[f64]) -> Self {
        let nlat = mus_eval.len();
        if nlat > 0 && nlat.is_multiple_of(2) {
            let ndgnh = nlat / 2;
            let is_sym = (0..ndgnh).all(|j| {
                mus_eval[j] >= 0.0_f64 && (mus_eval[j] + mus_eval[nlat - 1 - j]).abs() <= 1.0e-13
            });
            if is_sym {
                let (sym, asym) = eval_legendre_split_nh(&mus_eval[..ndgnh], trunc, max_deg);
                return Self::SymmetricNh { ndgnh, sym, asym };
            }
        }
        Self::Full(eval_legendre_on_mus(mus_eval, trunc, max_deg))
    }

    fn estimated_bytes(&self) -> usize {
        use crate::{mat_bytes, vec_bytes};
        let inner = match self {
            Self::Full(blocks) => vec_bytes(blocks) + blocks.iter().map(mat_bytes).sum::<usize>(),
            Self::SymmetricNh { sym, asym, .. } => {
                vec_bytes(sym)
                    + vec_bytes(asym)
                    + sym.iter().chain(asym.iter()).map(mat_bytes).sum::<usize>()
            }
        };
        core::mem::size_of::<Self>() + inner
    }
}

#[derive(PartialEq, Eq)]
pub(crate) enum SchmidtCacheKey {
    Destretch {
        trunc: usize,
        rstret_bits: u64,
        t_geo: usize,
        ndgl: usize,
        scale_m1_sq: bool,
    },
    RingLeg {
        trunc: usize,
        max_deg: usize,
        mus_hash: u64,
        mus_bits: Vec<u64>,
    },
}

pub(crate) enum SchmidtCacheValue {
    Destretch(Arc<SchmidtDestretchPlan>),
    RingLeg(Arc<RingLegendreCache>),
}

static GLOBAL_SCHMIDT_CACHE: OnceLock<crate::ByteLruCache<SchmidtCacheKey, SchmidtCacheValue>> =
    OnceLock::new();

#[inline]
fn schmidt_cache() -> &'static crate::ByteLruCache<SchmidtCacheKey, SchmidtCacheValue> {
    GLOBAL_SCHMIDT_CACHE.get_or_init(|| {
        crate::ByteLruCache::new(
            fullpos_core::runtime_config::spectral_plan_cache_size(),
            fullpos_core::runtime_config::spectral_cache_max_bytes(),
        )
    })
}

#[inline]
pub(crate) fn try_global_schmidt_cache(
) -> Option<&'static crate::ByteLruCache<SchmidtCacheKey, SchmidtCacheValue>> {
    GLOBAL_SCHMIDT_CACHE.get()
}

fn get_or_build_destretch(
    trunc: usize,
    rstret: f64,
    t_geo: usize,
    ndgl: usize,
    scale_m1_sq: bool,
) -> Result<Arc<SchmidtDestretchPlan>> {
    let rstret_bits = if rstret == 0.0 {
        0.0_f64.to_bits()
    } else {
        rstret.to_bits()
    };
    let key = SchmidtCacheKey::Destretch {
        trunc,
        rstret_bits,
        t_geo,
        ndgl,
        scale_m1_sq,
    };
    let cache = schmidt_cache();
    if let Some(val) = cache.get_by(|k| k == &key) {
        if let SchmidtCacheValue::Destretch(plan) = &*val {
            return Ok(Arc::clone(plan));
        }
    }
    let plan = Arc::new(SchmidtDestretchPlan::build(
        trunc,
        rstret,
        t_geo,
        ndgl,
        scale_m1_sq,
    )?);
    let bytes = plan.estimated_bytes();
    let val = Arc::new(SchmidtCacheValue::Destretch(Arc::clone(&plan)));
    let stored = cache.insert_or_get(key, val, bytes, |a, b| a == b);
    match &*stored {
        SchmidtCacheValue::Destretch(p) => Ok(Arc::clone(p)),
        SchmidtCacheValue::RingLeg(_) => Ok(plan),
    }
}

fn get_or_build_ring_legendre(
    trunc: usize,
    max_deg: usize,
    mus_eval: &[f64],
) -> Arc<RingLegendreCache> {
    let mut mus_hash = 0x517c_c1b7_2722_0a95_u64 ^ ((mus_eval.len() as u64) << 16);
    let mut mus_bits = Vec::with_capacity(mus_eval.len());
    for &mu in mus_eval {
        let b = if mu == 0.0 {
            0.0_f64.to_bits()
        } else {
            mu.to_bits()
        };
        mus_hash = mus_hash.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b;
        mus_bits.push(b);
    }
    let key = SchmidtCacheKey::RingLeg {
        trunc,
        max_deg,
        mus_hash,
        mus_bits,
    };
    let cache = schmidt_cache();
    if let Some(val) = cache.get_by(|k| k == &key) {
        if let SchmidtCacheValue::RingLeg(leg) = &*val {
            return Arc::clone(leg);
        }
    }
    let leg = Arc::new(RingLegendreCache::build(trunc, max_deg, mus_eval));
    let bytes = leg.estimated_bytes();
    let val = Arc::new(SchmidtCacheValue::RingLeg(Arc::clone(&leg)));
    let stored = cache.insert_or_get(key, val, bytes, |a, b| a == b);
    match &*stored {
        SchmidtCacheValue::RingLeg(l) => Arc::clone(l),
        SchmidtCacheValue::Destretch(_) => leg,
    }
}

/// Evaluate spectral expansion `(nfld, stride_spec)` (packed `m = 0..=trunc`, `n = m..=max_deg`)
/// onto `tgt_grid` using precomputed `leg_cache` and `tgt_fft`, with optional per-ring `ring_scale`.
#[allow(clippy::too_many_arguments)]
fn eval_spectral_at_rings_with_cache<T: FullposFloat>(
    coeffs: &[f64],
    nfld: usize,
    trunc: usize,
    max_deg: usize,
    tgt_grid: &GaussianGridSpec,
    tgt_fft: &RingFftTable,
    leg_cache: &RingLegendreCache,
    ring_scale: Option<&[f64]>,
    out: &mut [T],
) -> Result<()> {
    let nlat = tgt_grid.nlat;
    let npoints = tgt_grid.npoints;
    if let Some(rs) = ring_scale {
        if rs.len() != nlat {
            return Err(FullposError::dim_mismatch(
                format!("{nlat} ring scales"),
                format!("{} ring scales", rs.len()),
            ));
        }
    }
    let mut m_offsets = Vec::with_capacity(trunc + 1);
    let mut stride_spec = 0_usize;
    for m in 0..=trunc {
        m_offsets.push(stride_spec);
        stride_spec += 2 * (max_deg + 1 - m);
    }
    if coeffs.len() != nfld * stride_spec || out.len() != nfld * npoints {
        return Err(FullposError::dim_mismatch(
            format!(
                "coeffs={} ({nfld} x {stride_spec}), out={} ({nfld} x {npoints})",
                nfld * stride_spec,
                nfld * npoints
            ),
            format!("coeffs={}, out={}", coeffs.len(), out.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }

    let use_par = should_parallelize(nfld.saturating_mul(npoints));
    let chunk_cap = choose_ring_field_chunk(nfld, nlat, trunc, RING_FIELD_CHUNK, 1);
    let mut f0 = 0_usize;
    while f0 < nfld {
        let f1 = (f0 + chunk_cap).min(nfld);
        let cnt = f1 - f0;

        // Per-m DGEMM: fourier_by_m[m] has length `cnt * nlat` (`Complex64`).
        // Scratch: (b_buf, b_asym_buf, c_buf, c_asym_buf)
        type EvalScratch = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
        let fourier_by_m: Vec<Vec<Complex64>> = map_wavenumbers_balanced::<
            EvalScratch,
            Vec<Complex64>,
            _,
        >(
            trunc,
            use_par,
            |(b_buf, ba_buf, c_buf, ca_buf), m| {
                let kifc = if m == 0 { cnt } else { 2 * cnt };
                let m_off = m_offsets[m];
                let mut fm = vec![Complex64::new(0.0_f64, 0.0_f64); cnt * nlat];

                match leg_cache {
                    RingLegendreCache::Full(leg_blocks) => {
                        let nrows = nlat;
                        let ncols_p = max_deg + 1 - m;
                        b_buf.resize(ncols_p * kifc, 0.0_f64);
                        c_buf.resize(nrows * kifc, 0.0_f64);
                        if m == 0 {
                            for f_loc in 0..cnt {
                                let src = &coeffs[(f0 + f_loc) * stride_spec + m_off..];
                                for k in 0..ncols_p {
                                    b_buf[f_loc * ncols_p + k] = src[2 * k];
                                }
                            }
                        } else {
                            for f_loc in 0..cnt {
                                let src = &coeffs[(f0 + f_loc) * stride_spec + m_off..];
                                let col0 = 2 * f_loc * ncols_p;
                                let col1 = (2 * f_loc + 1) * ncols_p;
                                for k in 0..ncols_p {
                                    b_buf[col0 + k] = src[2 * k];
                                    b_buf[col1 + k] = src[2 * k + 1];
                                }
                            }
                        }
                        let b_ref = faer::MatRef::from_column_major_slice(
                            &b_buf[..ncols_p * kifc],
                            ncols_p,
                            kifc,
                        );
                        let mut c_mut = faer::MatMut::from_column_major_slice_mut(
                            &mut c_buf[..nrows * kifc],
                            nrows,
                            kifc,
                        );
                        matmul(
                            c_mut.as_mut(),
                            Accum::Replace,
                            leg_blocks[m].as_ref(),
                            b_ref,
                            1.0_f64,
                            Par::Seq,
                        );
                        if m == 0 {
                            for f_loc in 0..cnt {
                                let c_col = &c_buf[f_loc * nrows..(f_loc + 1) * nrows];
                                let dst = &mut fm[f_loc * nlat..(f_loc + 1) * nlat];
                                for j in 0..nlat {
                                    dst[j] = Complex64::new(c_col[j], 0.0_f64);
                                }
                            }
                        } else {
                            for f_loc in 0..cnt {
                                let cr = &c_buf[(2 * f_loc) * nrows..(2 * f_loc + 1) * nrows];
                                let ci = &c_buf[(2 * f_loc + 1) * nrows..(2 * f_loc + 2) * nrows];
                                let dst = &mut fm[f_loc * nlat..(f_loc + 1) * nlat];
                                for j in 0..nlat {
                                    dst[j] = Complex64::new(cr[j], ci[j]);
                                }
                            }
                        }
                    }
                    RingLegendreCache::SymmetricNh { ndgnh, sym, asym } => {
                        let ndgnh = *ndgnh;
                        let n_sym = (max_deg - m) / 2 + 1;
                        let n_asym = (max_deg - m).div_ceil(2);
                        b_buf.resize(n_sym * kifc, 0.0_f64);
                        ba_buf.resize(n_asym * kifc, 0.0_f64);
                        c_buf.resize(ndgnh * kifc, 0.0_f64);
                        ca_buf.resize(ndgnh * kifc, 0.0_f64);

                        if m == 0 {
                            for f_loc in 0..cnt {
                                let src = &coeffs[(f0 + f_loc) * stride_spec + m_off..];
                                let s_col = &mut b_buf[f_loc * n_sym..(f_loc + 1) * n_sym];
                                for (idx, dst) in s_col.iter_mut().enumerate() {
                                    *dst = src[4 * idx];
                                }
                                let a_col = &mut ba_buf[f_loc * n_asym..(f_loc + 1) * n_asym];
                                for (idx, dst) in a_col.iter_mut().enumerate() {
                                    *dst = src[2 * (2 * idx + 1)];
                                }
                            }
                        } else {
                            for f_loc in 0..cnt {
                                let src = &coeffs[(f0 + f_loc) * stride_spec + m_off..];
                                let (sr, si) = b_buf[(2 * f_loc) * n_sym..(2 * f_loc + 2) * n_sym]
                                    .split_at_mut(n_sym);
                                for idx in 0..n_sym {
                                    sr[idx] = src[4 * idx];
                                    si[idx] = src[4 * idx + 1];
                                }
                                let (ar, ai) = ba_buf
                                    [(2 * f_loc) * n_asym..(2 * f_loc + 2) * n_asym]
                                    .split_at_mut(n_asym);
                                for idx in 0..n_asym {
                                    let base = 2 * (2 * idx + 1);
                                    ar[idx] = src[base];
                                    ai[idx] = src[base + 1];
                                }
                            }
                        }

                        let bs_ref = faer::MatRef::from_column_major_slice(
                            &b_buf[..n_sym * kifc],
                            n_sym,
                            kifc,
                        );
                        let mut cs_mut = faer::MatMut::from_column_major_slice_mut(
                            &mut c_buf[..ndgnh * kifc],
                            ndgnh,
                            kifc,
                        );
                        matmul(
                            cs_mut.as_mut(),
                            Accum::Replace,
                            sym[m].as_ref(),
                            bs_ref,
                            1.0_f64,
                            Par::Seq,
                        );
                        if n_asym > 0 {
                            let ba_ref = faer::MatRef::from_column_major_slice(
                                &ba_buf[..n_asym * kifc],
                                n_asym,
                                kifc,
                            );
                            let mut ca_mut = faer::MatMut::from_column_major_slice_mut(
                                &mut ca_buf[..ndgnh * kifc],
                                ndgnh,
                                kifc,
                            );
                            matmul(
                                ca_mut.as_mut(),
                                Accum::Replace,
                                asym[m].as_ref(),
                                ba_ref,
                                1.0_f64,
                                Par::Seq,
                            );
                        } else {
                            ca_buf[..ndgnh * kifc].fill(0.0_f64);
                        }

                        if m == 0 {
                            for f_loc in 0..cnt {
                                let sc = &c_buf[f_loc * ndgnh..(f_loc + 1) * ndgnh];
                                let ac = &ca_buf[f_loc * ndgnh..(f_loc + 1) * ndgnh];
                                let dst = &mut fm[f_loc * nlat..(f_loc + 1) * nlat];
                                for j in 0..ndgnh {
                                    dst[j] = Complex64::new(sc[j] + ac[j], 0.0_f64);
                                    dst[nlat - 1 - j] = Complex64::new(sc[j] - ac[j], 0.0_f64);
                                }
                            }
                        } else {
                            for f_loc in 0..cnt {
                                let sr = &c_buf[(2 * f_loc) * ndgnh..(2 * f_loc + 1) * ndgnh];
                                let si = &c_buf[(2 * f_loc + 1) * ndgnh..(2 * f_loc + 2) * ndgnh];
                                let ar = &ca_buf[(2 * f_loc) * ndgnh..(2 * f_loc + 1) * ndgnh];
                                let ai = &ca_buf[(2 * f_loc + 1) * ndgnh..(2 * f_loc + 2) * ndgnh];
                                let dst = &mut fm[f_loc * nlat..(f_loc + 1) * nlat];
                                for j in 0..ndgnh {
                                    dst[j] = Complex64::new(sr[j] + ar[j], si[j] + ai[j]);
                                    dst[nlat - 1 - j] =
                                        Complex64::new(sr[j] - ar[j], si[j] - ai[j]);
                                }
                            }
                        }
                    }
                }

                fm
            },
        );

        // Inverse FFT per (field, ring) with exact modulo-`nloen` aliasing fold.
        let out_chunk = &mut out[f0 * npoints..f1 * npoints];
        let run_fft_ring = |f_loc: usize,
                            jgl: usize,
                            ring_out: &mut [T],
                            scratch: &mut (Vec<Complex64>, Vec<Complex64>, Vec<f64>)|
         -> Result<()> {
            let nloen = tgt_grid.nloen[jgl];
            let spec_len = nloen / 2 + 1;
            let (spec_buf, fft_scratch, ring_f64) = scratch;
            if spec_buf.len() < spec_len {
                spec_buf.resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
            }
            spec_buf[..spec_len].fill(Complex64::new(0.0_f64, 0.0_f64));
            if ring_f64.len() < nloen {
                ring_f64.resize(nloen, 0.0_f64);
            }

            let scale = ring_scale.map_or(1.0_f64, |rs| rs[jgl]);
            {
                let v = fourier_by_m[0][f_loc * nlat + jgl];
                spec_buf[0] = Complex64::new(v.re * scale, 0.0_f64);
            }
            for (m, fm_m) in fourier_by_m.iter().enumerate().skip(1) {
                let v = fm_m[f_loc * nlat + jgl] * scale;
                let k = m % nloen;
                if k == 0 {
                    spec_buf[0].re += 2.0_f64 * v.re;
                } else if nloen.is_multiple_of(2) && k == nloen / 2 {
                    spec_buf[k].re += 2.0_f64 * v.re;
                } else if k < spec_len {
                    spec_buf[k] += v;
                } else {
                    spec_buf[nloen - k] += v.conj();
                }
            }

            tgt_fft.inverse_ring_from_spec_lat(
                jgl,
                spec_buf,
                fft_scratch,
                &mut ring_f64[..nloen],
            )?;
            for (dst, &src) in ring_out.iter_mut().zip(&ring_f64[..nloen]) {
                *dst = T::from_f64(src);
            }
            Ok(())
        };

        if use_par && tgt_grid.is_regular {
            let nlon = tgt_grid.nloen[0];
            try_par_chunks_mut_with_scratch(
                out_chunk,
                nlon,
                true,
                || (Vec::new(), Vec::new(), Vec::new()),
                |start, ring_out, scratch| {
                    let global_ring = start / nlon;
                    let f_loc = global_ring / nlat;
                    let jgl = global_ring % nlat;
                    run_fft_ring(f_loc, jgl, ring_out, scratch)
                },
            )?;
        } else if use_par {
            let mut ring_jobs = Vec::with_capacity(cnt * nlat);
            let mut rem = out_chunk;
            for f_loc in 0..cnt {
                for (jgl, &nlon) in tgt_grid.nloen.iter().enumerate() {
                    let (ring_out, rest) = rem.split_at_mut(nlon);
                    rem = rest;
                    ring_jobs.push((f_loc, jgl, ring_out));
                }
            }
            try_par_for_each_vec_with_scratch(
                ring_jobs,
                true,
                || (Vec::new(), Vec::new(), Vec::new()),
                |(f_loc, jgl, ring_out), scratch| run_fft_ring(f_loc, jgl, ring_out, scratch),
            )?;
        } else {
            let mut scratch = (Vec::new(), Vec::new(), Vec::new());
            for f_loc in 0..cnt {
                let mut off = f_loc * npoints;
                for (jgl, &nlon) in tgt_grid.nloen.iter().enumerate() {
                    run_fft_ring(f_loc, jgl, &mut out_chunk[off..off + nlon], &mut scratch)?;
                    off += nlon;
                }
            }
        }

        f0 = f1;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Blocked Direct Pointwise Evaluation (Tier 3: c1 > 1.0 && pole1 != pole2)
// ---------------------------------------------------------------------------

/// Precomputed 3-term Legendre recurrence coefficients for degree `n = m..=max_deg`.
struct RecurrenceTables {
    /// `sector_fac[m] = sqrt((2m + 1) / (2m))` for `m >= 1`.
    sector_fac: Vec<f64>,
    /// `a_nm` (`1 / eps_{n}^m`) and `b_nm` (`eps_{n-1}^m / eps_n^m`) packed per `m` for `n = m+2..=max_deg`.
    ab_by_m: Vec<Vec<(f64, f64)>>,
}

impl RecurrenceTables {
    fn build(trunc: usize, max_deg: usize) -> Self {
        let mut sector_fac = vec![0.0_f64; trunc + 1];
        for (m, slot) in sector_fac.iter_mut().enumerate().skip(1) {
            let mf = m as f64;
            *slot = ((2.0_f64 * mf + 1.0_f64) / (2.0_f64 * mf)).sqrt();
        }
        let mut ab_by_m = Vec::with_capacity(trunc + 1);
        for m in 0..=trunc {
            let mf = m as f64;
            let m2 = mf * mf;
            let eps = |n: usize| -> f64 {
                if n <= m {
                    0.0_f64
                } else {
                    let nf = n as f64;
                    let n2 = nf * nf;
                    ((n2 - m2) / (4.0_f64 * n2 - 1.0_f64)).sqrt()
                }
            };
            let mut pairs = Vec::with_capacity(max_deg.saturating_sub(m + 1));
            for n in (m + 2)..=max_deg {
                let e_n = eps(n);
                let e_nm1 = eps(n - 1);
                pairs.push((1.0_f64 / e_n, e_nm1 / e_n));
            }
            ab_by_m.push(pairs);
        }
        Self {
            sector_fac,
            ab_by_m,
        }
    }
}

/// Dynamic exponent-scaling radix `2^256` and exact inverse powers for X-number Legendre
/// evaluation (Holmes & Featherstone 2002), preventing IEEE-754 underflow of `P_m^m` at
/// high truncation and high latitudes.
const X_SCALE_UP: f64 = f64::from_bits((1023_u64 + 256) << 52);
const X_SCALE_DN: f64 = f64::from_bits((1023_u64 - 256) << 52);
const X_SCALE_DN_2: f64 = f64::from_bits((1023_u64 - 512) << 52);
const X_SCALE_DN_3: f64 = f64::from_bits((1023_u64 - 768) << 52);

#[inline]
fn x_norm(val: &mut f64, exp: &mut i32) {
    let a = val.abs();
    if a == 0.0_f64 || !a.is_finite() {
        return;
    }
    if a < X_SCALE_DN {
        while val.abs() < X_SCALE_DN {
            *val *= X_SCALE_UP;
            *exp -= 1;
        }
    } else if a >= X_SCALE_UP {
        while val.abs() >= X_SCALE_UP {
            *val *= X_SCALE_DN;
            *exp += 1;
        }
    }
}

#[inline]
fn x_recur_step(c1: f64, x1: f64, e1: i32, c2: f64, x2: f64, e2: i32) -> (f64, i32) {
    let t1 = c1 * x1;
    let t2 = c2 * x2;
    if t1 == 0.0_f64 {
        let mut v = t2;
        let mut e = e2;
        x_norm(&mut v, &mut e);
        return (v, e);
    }
    if t2 == 0.0_f64 {
        let mut v = t1;
        let mut e = e1;
        x_norm(&mut v, &mut e);
        return (v, e);
    }
    let de = e1 - e2;
    let (mut v, mut e) = if de == 0 {
        (t1 + t2, e1)
    } else if de > 0 {
        let s2 = match de {
            1 => t2 * X_SCALE_DN,
            2 => t2 * X_SCALE_DN_2,
            3 => t2 * X_SCALE_DN_3,
            _ => 0.0_f64,
        };
        (t1 + s2, e1)
    } else {
        let s1 = match -de {
            1 => t1 * X_SCALE_DN,
            2 => t1 * X_SCALE_DN_2,
            3 => t1 * X_SCALE_DN_3,
            _ => 0.0_f64,
        };
        (s1 + t2, e2)
    };
    x_norm(&mut v, &mut e);
    (v, e)
}

#[inline]
fn x_to_f64(mut x: f64, mut e: i32) -> f64 {
    if e == 0 || x == 0.0_f64 {
        return x;
    }
    if e <= -6 && x.abs() < X_SCALE_UP {
        return 0.0_f64;
    }
    while e < 0 {
        x *= X_SCALE_DN;
        e += 1;
        if x == 0.0_f64 {
            return 0.0_f64;
        }
    }
    while e > 0 {
        x *= X_SCALE_UP;
        e -= 1;
        if !x.is_finite() {
            return x;
        }
    }
    x
}

trait PointLegendreAccum {
    fn accum_m0(&mut self, n: usize, b_len: usize, p_val: &[f64; POINT_TILE]);
    fn reset_m(&mut self, b_len: usize);
    fn accum_m(&mut self, m: usize, n: usize, b_len: usize, p_val: &[f64; POINT_TILE]);
    fn finalize_m(&mut self, b_len: usize, cosm: &[f64; POINT_TILE], sinm: &[f64; POINT_TILE]);
}

/// Evaluate sectorial & upward-`n` associated Legendre recurrence across a strip of up to
/// `POINT_TILE` points, automatically switching to X-number (`2^256`) exponent scaling whenever
/// any point in the strip underflows `2^-256` without tile-dependent early truncation.
#[allow(clippy::too_many_arguments)]
fn eval_legendre_strip<A: PointLegendreAccum>(
    tbl: &RecurrenceTables,
    trunc: usize,
    max_deg: usize,
    lon_rad: &[f64],
    mu_pts: &[f64],
    p_start: usize,
    b_len: usize,
    acc: &mut A,
) -> (
    [f64; POINT_TILE],
    [f64; POINT_TILE],
    [f64; POINT_TILE],
    [f64; POINT_TILE],
) {
    let mut mu = [0.0_f64; POINT_TILE];
    let mut sin_th = [0.0_f64; POINT_TILE];
    let mut cos1 = [1.0_f64; POINT_TILE];
    let mut sin1 = [0.0_f64; POINT_TILE];
    let mut cosm = [1.0_f64; POINT_TILE];
    let mut sinm = [0.0_f64; POINT_TILE];
    let mut pmm = [1.0_f64; POINT_TILE];
    let mut pmm_exp = [0_i32; POINT_TILE];

    for i in 0..b_len {
        let m_val = mu_pts[p_start + i].clamp(-1.0_f64, 1.0_f64);
        mu[i] = m_val;
        sin_th[i] = (1.0_f64 - m_val * m_val).max(0.0_f64).sqrt();
        let (sl, cl) = lon_rad[p_start + i].sin_cos();
        sin1[i] = sl;
        cos1[i] = cl;
    }

    // m = 0 (P_0^0 = 1 and |P_n^0| <= sqrt(2n+1), never requires exponent scaling)
    {
        let mut p_prev = [1.0_f64; POINT_TILE];
        acc.accum_m0(0, b_len, &p_prev);
        if max_deg >= 1 {
            let s3 = 3.0_f64.sqrt();
            let mut p_curr = [0.0_f64; POINT_TILE];
            for i in 0..b_len {
                p_curr[i] = s3 * mu[i];
            }
            acc.accum_m0(1, b_len, &p_curr);
            for (idx_n, &(a_nm, b_nm)) in tbl.ab_by_m[0].iter().enumerate() {
                let mut p_next = [0.0_f64; POINT_TILE];
                for i in 0..b_len {
                    p_next[i] = a_nm * mu[i] * p_curr[i] - b_nm * p_prev[i];
                }
                acc.accum_m0(idx_n + 2, b_len, &p_next);
                p_prev = p_curr;
                p_curr = p_next;
            }
        }
    }

    // m >= 1
    for m in 1..=trunc {
        let s_fac = tbl.sector_fac[m];
        let mut all_zero = true;
        let mut any_scaled = false;
        for i in 0..b_len {
            pmm[i] *= s_fac * sin_th[i];
            if pmm[i] != 0.0_f64 {
                all_zero = false;
                if pmm_exp[i] != 0 || pmm[i].abs() < X_SCALE_DN || pmm[i].abs() >= X_SCALE_UP {
                    x_norm(&mut pmm[i], &mut pmm_exp[i]);
                    if pmm_exp[i] != 0 {
                        any_scaled = true;
                    }
                }
            }
        }
        if all_zero {
            break;
        }
        if m % 32 == 1 {
            let mf = m as f64;
            for i in 0..b_len {
                let (sm, cm) = (mf * lon_rad[p_start + i]).sin_cos();
                sinm[i] = sm;
                cosm[i] = cm;
            }
        } else {
            for i in 0..b_len {
                let c_new = cosm[i] * cos1[i] - sinm[i] * sin1[i];
                let s_new = sinm[i] * cos1[i] + cosm[i] * sin1[i];
                cosm[i] = c_new;
                sinm[i] = s_new;
            }
        }

        acc.reset_m(b_len);
        if !any_scaled {
            acc.accum_m(m, m, b_len, &pmm);
            if m < max_deg {
                let fac_mp1 = ((2 * m + 3) as f64).sqrt();
                let mut p_prev = pmm;
                let mut p_curr = [0.0_f64; POINT_TILE];
                for i in 0..b_len {
                    p_curr[i] = fac_mp1 * mu[i] * p_prev[i];
                }
                acc.accum_m(m, m + 1, b_len, &p_curr);
                for (idx_n, &(a_nm, b_nm)) in tbl.ab_by_m[m].iter().enumerate() {
                    let mut p_next = [0.0_f64; POINT_TILE];
                    for i in 0..b_len {
                        p_next[i] = a_nm * mu[i] * p_curr[i] - b_nm * p_prev[i];
                    }
                    acc.accum_m(m, m + idx_n + 2, b_len, &p_next);
                    p_prev = p_curr;
                    p_curr = p_next;
                }
            }
        } else {
            let mut p_eff = [0.0_f64; POINT_TILE];
            let mut any_eff = false;
            for i in 0..b_len {
                let v = x_to_f64(pmm[i], pmm_exp[i]);
                p_eff[i] = v;
                if v != 0.0_f64 {
                    any_eff = true;
                }
            }
            if any_eff {
                acc.accum_m(m, m, b_len, &p_eff);
            }
            if m < max_deg {
                let fac_mp1 = ((2 * m + 3) as f64).sqrt();
                let mut p_prev = pmm;
                let mut e_prev = pmm_exp;
                let mut p_curr = [0.0_f64; POINT_TILE];
                let mut e_curr = [0_i32; POINT_TILE];
                let mut any_eff = false;
                for i in 0..b_len {
                    p_curr[i] = fac_mp1 * mu[i] * p_prev[i];
                    e_curr[i] = e_prev[i];
                    x_norm(&mut p_curr[i], &mut e_curr[i]);
                    let v = x_to_f64(p_curr[i], e_curr[i]);
                    p_eff[i] = v;
                    if v != 0.0_f64 {
                        any_eff = true;
                    }
                }
                if any_eff {
                    acc.accum_m(m, m + 1, b_len, &p_eff);
                }
                for (idx_n, &(a_nm, b_nm)) in tbl.ab_by_m[m].iter().enumerate() {
                    let mut p_next = [0.0_f64; POINT_TILE];
                    let mut e_next = [0_i32; POINT_TILE];
                    let mut any_eff = false;
                    for i in 0..b_len {
                        let (vn, en) = x_recur_step(
                            a_nm * mu[i],
                            p_curr[i],
                            e_curr[i],
                            -b_nm,
                            p_prev[i],
                            e_prev[i],
                        );
                        p_next[i] = vn;
                        e_next[i] = en;
                        let v = x_to_f64(vn, en);
                        p_eff[i] = v;
                        if v != 0.0_f64 {
                            any_eff = true;
                        }
                    }
                    if any_eff {
                        acc.accum_m(m, m + idx_n + 2, b_len, &p_eff);
                    }
                    p_prev = p_curr;
                    e_prev = e_curr;
                    p_curr = p_next;
                    e_curr = e_next;
                }
            }
        }
        acc.finalize_m(b_len, &cosm, &sinm);
    }

    (mu, sin_th, cos1, sin1)
}

struct ScalarPointAccum<'a> {
    coeffs: &'a [f64],
    m_offsets: &'a [usize],
    f0: usize,
    cnt: usize,
    nspec2: usize,
    out_tile: &'a mut [f64; MAX_POINT_FIELDS * POINT_TILE],
    sum_re: [[f64; POINT_TILE]; MAX_POINT_FIELDS],
    sum_im: [[f64; POINT_TILE]; MAX_POINT_FIELDS],
}

impl PointLegendreAccum for ScalarPointAccum<'_> {
    #[inline]
    fn accum_m0(&mut self, n: usize, b_len: usize, p_val: &[f64; POINT_TILE]) {
        let spec_idx = 2 * n;
        for f_loc in 0..self.cnt {
            let c = self.coeffs[(self.f0 + f_loc) * self.nspec2 + spec_idx];
            let dst = &mut self.out_tile[f_loc * POINT_TILE..f_loc * POINT_TILE + b_len];
            for i in 0..b_len {
                dst[i] += c * p_val[i];
            }
        }
    }

    #[inline]
    fn reset_m(&mut self, b_len: usize) {
        for f_loc in 0..self.cnt {
            self.sum_re[f_loc][..b_len].fill(0.0_f64);
            self.sum_im[f_loc][..b_len].fill(0.0_f64);
        }
    }

    #[inline]
    fn accum_m(&mut self, m: usize, n: usize, b_len: usize, p_val: &[f64; POINT_TILE]) {
        let spec_off = self.m_offsets[m] + 2 * (n - m);
        for f_loc in 0..self.cnt {
            let base = (self.f0 + f_loc) * self.nspec2 + spec_off;
            let cr = self.coeffs[base];
            let ci = self.coeffs[base + 1];
            let re = &mut self.sum_re[f_loc][..b_len];
            let im = &mut self.sum_im[f_loc][..b_len];
            for i in 0..b_len {
                re[i] += cr * p_val[i];
                im[i] += ci * p_val[i];
            }
        }
    }

    #[inline]
    fn finalize_m(&mut self, b_len: usize, cosm: &[f64; POINT_TILE], sinm: &[f64; POINT_TILE]) {
        for f_loc in 0..self.cnt {
            let dst = &mut self.out_tile[f_loc * POINT_TILE..f_loc * POINT_TILE + b_len];
            let re = &self.sum_re[f_loc][..b_len];
            let im = &self.sum_im[f_loc][..b_len];
            for i in 0..b_len {
                dst[i] += 2.0_f64 * (re[i] * cosm[i] - im[i] * sinm[i]);
            }
        }
    }
}

struct VordivPointAccum<'a> {
    u_spec: &'a [f64],
    v_spec: &'a [f64],
    m_offsets_ext: &'a [usize],
    f0: usize,
    cnt: usize,
    nspec2_ext: usize,
    u_cos: [[f64; POINT_TILE]; MAX_POINT_FIELDS],
    v_cos: [[f64; POINT_TILE]; MAX_POINT_FIELDS],
    u_re: [[f64; POINT_TILE]; MAX_POINT_FIELDS],
    u_im: [[f64; POINT_TILE]; MAX_POINT_FIELDS],
    v_re: [[f64; POINT_TILE]; MAX_POINT_FIELDS],
    v_im: [[f64; POINT_TILE]; MAX_POINT_FIELDS],
}

impl PointLegendreAccum for VordivPointAccum<'_> {
    #[inline]
    fn accum_m0(&mut self, n: usize, b_len: usize, p_val: &[f64; POINT_TILE]) {
        let spec_idx = 2 * n;
        for f_loc in 0..self.cnt {
            let base = (self.f0 + f_loc) * self.nspec2_ext + spec_idx;
            let un = self.u_spec[base];
            let vn = self.v_spec[base];
            let uc = &mut self.u_cos[f_loc][..b_len];
            let vc = &mut self.v_cos[f_loc][..b_len];
            for i in 0..b_len {
                uc[i] += un * p_val[i];
                vc[i] += vn * p_val[i];
            }
        }
    }

    #[inline]
    fn reset_m(&mut self, b_len: usize) {
        for f_loc in 0..self.cnt {
            self.u_re[f_loc][..b_len].fill(0.0_f64);
            self.u_im[f_loc][..b_len].fill(0.0_f64);
            self.v_re[f_loc][..b_len].fill(0.0_f64);
            self.v_im[f_loc][..b_len].fill(0.0_f64);
        }
    }

    #[inline]
    fn accum_m(&mut self, m: usize, n: usize, b_len: usize, p_val: &[f64; POINT_TILE]) {
        let spec_off = self.m_offsets_ext[m] + 2 * (n - m);
        for f_loc in 0..self.cnt {
            let base = (self.f0 + f_loc) * self.nspec2_ext + spec_off;
            let ur = self.u_spec[base];
            let ui = self.u_spec[base + 1];
            let vr = self.v_spec[base];
            let vi = self.v_spec[base + 1];
            let ure = &mut self.u_re[f_loc][..b_len];
            let uim = &mut self.u_im[f_loc][..b_len];
            let vre = &mut self.v_re[f_loc][..b_len];
            let vim = &mut self.v_im[f_loc][..b_len];
            for i in 0..b_len {
                ure[i] += ur * p_val[i];
                uim[i] += ui * p_val[i];
                vre[i] += vr * p_val[i];
                vim[i] += vi * p_val[i];
            }
        }
    }

    #[inline]
    fn finalize_m(&mut self, b_len: usize, cosm: &[f64; POINT_TILE], sinm: &[f64; POINT_TILE]) {
        for f_loc in 0..self.cnt {
            let uc = &mut self.u_cos[f_loc][..b_len];
            let vc = &mut self.v_cos[f_loc][..b_len];
            let ure = &self.u_re[f_loc][..b_len];
            let uim = &self.u_im[f_loc][..b_len];
            let vre = &self.v_re[f_loc][..b_len];
            let vim = &self.v_im[f_loc][..b_len];
            for i in 0..b_len {
                uc[i] += 2.0_f64 * (ure[i] * cosm[i] - uim[i] * sinm[i]);
                vc[i] += 2.0_f64 * (vre[i] * cosm[i] - vim[i] * sinm[i]);
            }
        }
    }
}

/// Evaluate scalar spherical harmonics `(nfld, nspec2)` at arbitrary target coordinates
/// `(lon_rad[0..npts], mu[0..npts])` using blocked 16-point 3-term Legendre recurrence.
fn eval_scalar_at_points_into<T: FullposFloat>(
    coeffs: &[f64],
    nfld: usize,
    trunc: usize,
    lon_rad: &[f64],
    mu_pts: &[f64],
    out: &mut [T],
) -> Result<()> {
    let npts = lon_rad.len();
    let nspec2 = nspec2_for_truncation(trunc)?;
    if mu_pts.len() != npts || coeffs.len() != nfld * nspec2 || out.len() != nfld * npts {
        return Err(FullposError::dim_mismatch(
            format!("npts={npts}, nfld={nfld}, nspec2={nspec2}"),
            format!(
                "mu={}, coeffs={}, out={}",
                mu_pts.len(),
                coeffs.len(),
                out.len()
            ),
        ));
    }
    if nfld == 0 || npts == 0 {
        return Ok(());
    }

    let tbl = RecurrenceTables::build(trunc, trunc);
    let mut m_offsets = Vec::with_capacity(trunc + 1);
    let mut off = 0_usize;
    for m in 0..=trunc {
        m_offsets.push(off);
        off += 2 * (trunc + 1 - m);
    }

    let (strip_cap, task_tile, strips_per_task, n_tasks) = point_tile_plan(npts);
    let use_par = should_parallelize(nfld.saturating_mul(npts));
    let mut task_out = vec![[0.0_f64; MAX_POINT_FIELDS * POINT_TILE]; n_tasks * strips_per_task];

    let mut f0 = 0_usize;
    while f0 < nfld {
        let f1 = (f0 + MAX_POINT_FIELDS).min(nfld);
        let cnt = f1 - f0;

        let eval_strip =
            |p_start: usize, b_len: usize, out_tile: &mut [f64; MAX_POINT_FIELDS * POINT_TILE]| {
                out_tile.fill(0.0_f64);
                let mut acc = ScalarPointAccum {
                    coeffs,
                    m_offsets: &m_offsets,
                    f0,
                    cnt,
                    nspec2,
                    out_tile,
                    sum_re: [[0.0_f64; POINT_TILE]; MAX_POINT_FIELDS],
                    sum_im: [[0.0_f64; POINT_TILE]; MAX_POINT_FIELDS],
                };
                let _ = eval_legendre_strip(
                    &tbl, trunc, trunc, lon_rad, mu_pts, p_start, b_len, &mut acc,
                );
            };

        let eval_task =
            |(task_idx, task_chunk): (usize, &mut [[f64; MAX_POINT_FIELDS * POINT_TILE]])| {
                let t_start = task_idx * task_tile;
                let t_end = (t_start + task_tile).min(npts);
                let mut p_start = t_start;
                let mut sub_idx = 0_usize;
                while p_start < t_end {
                    let b_len = (p_start + strip_cap).min(t_end) - p_start;
                    eval_strip(p_start, b_len, &mut task_chunk[sub_idx]);
                    p_start += b_len;
                    sub_idx += 1;
                }
            };

        par_chunks_mut(&mut task_out, strips_per_task, use_par, |start, chunk| {
            eval_task((start / strips_per_task, chunk));
        });

        for (task_idx, task_chunk) in task_out.chunks_exact(strips_per_task).enumerate() {
            let t_start = task_idx * task_tile;
            let t_end = (t_start + task_tile).min(npts);
            let mut p_start = t_start;
            let mut sub_idx = 0_usize;
            while p_start < t_end {
                let b_len = (p_start + strip_cap).min(t_end) - p_start;
                let tile = &task_chunk[sub_idx];
                for f_loc in 0..cnt {
                    let dst = &mut out
                        [(f0 + f_loc) * npts + p_start..(f0 + f_loc) * npts + p_start + b_len];
                    for i in 0..b_len {
                        dst[i] = T::from_f64(tile[f_loc * POINT_TILE + i]);
                    }
                }
                p_start += b_len;
                sub_idx += 1;
            }
        }

        f0 = f1;
    }

    Ok(())
}

/// Evaluate extended `(u_spec, v_spec)` (`max_deg = trunc + 1`, from `vdtuv_m_tables`) at arbitrary
/// target points `(lon_1_rad, mu_1)` on sphere-1, multiply by `M_1(mu_1) / (RA * cos(phi_1))`
/// (using exact `m = 1` L'Hopital polar limit when `cos(phi_1) < 1e-11`), and project the 3D wind
/// vector cleanly into target frame (`tgt_frame` on `tgt_params`).
#[allow(clippy::too_many_arguments)]
fn eval_vordiv_at_points_into<T: FullposFloat>(
    vor_coeffs: &[f64],
    div_coeffs: &[f64],
    nfld: usize,
    trunc: usize,
    src_params: &SchmidtParams,
    lon1_rad: &[f64],
    mu1_pts: &[f64],
    lon_geo_rad: &[f64],
    lat_geo_rad: &[f64],
    tgt_params: &SchmidtParams,
    tgt_frame: WindFrame,
    out_u: &mut [T],
    out_v: &mut [T],
) -> Result<()> {
    let npts = lon1_rad.len();
    let nspec2 = nspec2_for_truncation(trunc)?;
    let nspec2_ext = (trunc + 1) * (trunc + 4);
    let max_deg = trunc + 1;

    if mu1_pts.len() != npts
        || lon_geo_rad.len() != npts
        || lat_geo_rad.len() != npts
        || vor_coeffs.len() != nfld * nspec2
        || div_coeffs.len() != nfld * nspec2
        || out_u.len() != nfld * npts
        || out_v.len() != nfld * npts
    {
        return Err(FullposError::dim_mismatch(
            format!("npts={npts}, nfld={nfld}, nspec2={nspec2}"),
            format!(
                "mu1={}, vor={}, div={}, out_u={}, out_v={}",
                mu1_pts.len(),
                vor_coeffs.len(),
                div_coeffs.len(),
                out_u.len(),
                out_v.len()
            ),
        ));
    }
    if nfld == 0 || npts == 0 {
        return Ok(());
    }

    // Build extended spectral U, V tables via `vdtuv_m_tables` once.
    let ra2 = RA * RA;
    let mut rlapin = vec![0.0_f64; trunc + 3];
    for (n, slot) in rlapin.iter_mut().enumerate().skip(1) {
        let nf = n as f64;
        *slot = -ra2 / (nf * (nf + 1.0_f64));
    }
    let mut m_offsets = Vec::with_capacity(trunc + 1);
    let mut m_offsets_ext = Vec::with_capacity(trunc + 1);
    let mut repsnm_offsets = Vec::with_capacity(trunc + 1);
    let mut off = 0_usize;
    let mut off_ext = 0_usize;
    let mut reps_off = 0_usize;
    for m in 0..=trunc {
        m_offsets.push(off);
        m_offsets_ext.push(off_ext);
        repsnm_offsets.push(reps_off);
        off += 2 * (trunc + 1 - m);
        off_ext += 2 * (trunc + 2 - m);
        reps_off += trunc + 3 - m;
    }
    let mut repsnm = Vec::with_capacity(reps_off);
    for m in 0..=trunc {
        let m2 = (m as f64) * (m as f64);
        for n in m..=(trunc + 2) {
            if n == m {
                repsnm.push(0.0_f64);
            } else {
                let n2 = (n as f64) * (n as f64);
                repsnm.push(((n2 - m2) / (4.0_f64 * n2 - 1.0_f64)).sqrt());
            }
        }
    }

    let mut u_spec = vec![0.0_f64; nfld * nspec2_ext];
    let mut v_spec = vec![0.0_f64; nfld * nspec2_ext];
    for f in 0..nfld {
        for m in 0..=trunc {
            let m_off = m_offsets[m];
            let ext_off = m_offsets_ext[m];
            let in_len = 2 * (trunc + 1 - m);
            let ext_len = 2 * (trunc + 2 - m);
            let r_off = repsnm_offsets[m];
            let r_len = trunc + 3 - m;
            vdtuv_m_tables(
                trunc,
                &rlapin,
                &repsnm[r_off..r_off + r_len],
                m,
                &vor_coeffs[f * nspec2 + m_off..f * nspec2 + m_off + in_len],
                &div_coeffs[f * nspec2 + m_off..f * nspec2 + m_off + in_len],
                &mut u_spec[f * nspec2_ext + ext_off..f * nspec2_ext + ext_off + ext_len],
                &mut v_spec[f * nspec2_ext + ext_off..f * nspec2_ext + ext_off + ext_len],
                max_deg,
            );
        }
    }

    let tbl = RecurrenceTables::build(trunc, max_deg);
    let r1_t = mat3_transpose(&src_params.rot_geo_to_tilt());
    let r2 = tgt_params.rot_geo_to_tilt();
    let inv_ra = 1.0_f64 / RA;

    // Precompute exact m=1 polar limit factor `0.5 * sqrt(n*(n+1)*(2n+1))` for `n = 1..=max_deg`.
    let pole_m1_fac: Vec<f64> = (1..=max_deg)
        .map(|n| {
            let nf = n as f64;
            0.5_f64 * (nf * (nf + 1.0_f64) * (2.0_f64 * nf + 1.0_f64)).sqrt()
        })
        .collect();

    let (strip_cap, task_tile, strips_per_task, n_tasks) = point_tile_plan(npts);
    let pole_cos_tol = fullpos_core::runtime_config::schmidt_pole_cos_tol();
    let use_par = should_parallelize(nfld.saturating_mul(npts));
    let mut task_out = vec![
        (
            [0.0_f64; MAX_POINT_FIELDS * POINT_TILE],
            [0.0_f64; MAX_POINT_FIELDS * POINT_TILE]
        );
        n_tasks * strips_per_task
    ];

    let mut f0 = 0_usize;
    while f0 < nfld {
        let f1 = (f0 + MAX_POINT_FIELDS).min(nfld);
        let cnt = f1 - f0;

        let eval_strip =
            |p_start: usize,
             b_len: usize,
             out_u_tile: &mut [f64; MAX_POINT_FIELDS * POINT_TILE],
             out_v_tile: &mut [f64; MAX_POINT_FIELDS * POINT_TILE]| {
                let mut acc = VordivPointAccum {
                    u_spec: &u_spec,
                    v_spec: &v_spec,
                    m_offsets_ext: &m_offsets_ext,
                    f0,
                    cnt,
                    nspec2_ext,
                    u_cos: [[0.0_f64; POINT_TILE]; MAX_POINT_FIELDS],
                    v_cos: [[0.0_f64; POINT_TILE]; MAX_POINT_FIELDS],
                    u_re: [[0.0_f64; POINT_TILE]; MAX_POINT_FIELDS],
                    u_im: [[0.0_f64; POINT_TILE]; MAX_POINT_FIELDS],
                    v_re: [[0.0_f64; POINT_TILE]; MAX_POINT_FIELDS],
                    v_im: [[0.0_f64; POINT_TILE]; MAX_POINT_FIELDS],
                };
                let (mu, sin_th, cos1, sin1) = eval_legendre_strip(
                    &tbl, trunc, max_deg, lon1_rad, mu1_pts, p_start, b_len, &mut acc,
                );
                let u_cos = &acc.u_cos;
                let v_cos = &acc.v_cos;

                // Convert `(U_cos, V_cos)` -> sphere-1 physical `(u'_1, v'_1)` -> 3D geographic -> `tgt_frame`!
                for i in 0..b_len {
                    let p_idx = p_start + i;
                    let mu_1 = mu[i];
                    let gm_1 = schmidt_map_factor_at_mu_comp(mu_1, src_params.rstret);
                    let (mu_t1, cos_t1) = schmidt_unstretch_mu_and_cos(mu_1, src_params.rstret);
                    let sin_l1 = sin1[i];
                    let cos_l1 = cos1[i];

                    // Sphere-1 tilted basis vectors in tilted-1 3D space:
                    let e_lam1_t = [-sin_l1, cos_l1, 0.0_f64];
                    let e_phi1_t = [-mu_t1 * cos_l1, -mu_t1 * sin_l1, cos_t1];
                    let e_lam1_geo = mat3_vec(&r1_t, e_lam1_t);
                    let e_phi1_geo = mat3_vec(&r1_t, e_phi1_t);

                    // Target East/North unit vectors in geographic 3D space:
                    let lg = lon_geo_rad[p_idx];
                    let phig = lat_geo_rad[p_idx];
                    let (slg, clg) = lg.sin_cos();
                    let (sphig, cphig) = phig.sin_cos();
                    let (e_lam_tgt, e_phi_tgt) = match tgt_frame {
                        WindFrame::Geographic => {
                            ([-slg, clg, 0.0_f64], [-sphig * clg, -sphig * slg, cphig])
                        }
                        WindFrame::Computational => {
                            let r_geo = [cphig * clg, cphig * slg, sphig];
                            let r_t2 = mat3_vec(&r2, r_geo);
                            let norm = r_t2[0].hypot(r_t2[1]);
                            if norm > pole_cos_tol {
                                let inv = 1.0_f64 / norm;
                                let cl2 = r_t2[0] * inv;
                                let sl2 = r_t2[1] * inv;
                                let r2_t = mat3_transpose(&r2);
                                let el2 = mat3_vec(&r2_t, [-sl2, cl2, 0.0_f64]);
                                let ep2 = mat3_vec(&r2_t, [-r_t2[2] * cl2, -r_t2[2] * sl2, norm]);
                                (el2, ep2)
                            } else {
                                ([-slg, clg, 0.0_f64], [-sphig * clg, -sphig * slg, cphig])
                            }
                        }
                    };

                    let cos1_th = sin_th[i];
                    if cos1_th > 1.0e-11 {
                        let scale = gm_1 * inv_ra / cos1_th;
                        for f_loc in 0..cnt {
                            let u1 = u_cos[f_loc][i] * scale;
                            let v1 = v_cos[f_loc][i] * scale;
                            let vx = u1 * e_lam1_geo[0] + v1 * e_phi1_geo[0];
                            let vy = u1 * e_lam1_geo[1] + v1 * e_phi1_geo[1];
                            let vz = u1 * e_lam1_geo[2] + v1 * e_phi1_geo[2];
                            out_u_tile[f_loc * POINT_TILE + i] =
                                vx * e_lam_tgt[0] + vy * e_lam_tgt[1] + vz * e_lam_tgt[2];
                            out_v_tile[f_loc * POINT_TILE + i] =
                                vx * e_phi_tgt[0] + vy * e_phi_tgt[1] + vz * e_phi_tgt[2];
                        }
                    } else if trunc >= 1 {
                        // Exact m = 1 L'Hopital polar limit when target point sits at sphere-1 pole.
                        let sign_pow_base = if mu_1 < 0.0_f64 { -1.0_f64 } else { 1.0_f64 };
                        let ext_off1 = m_offsets_ext[1];
                        for f_loc in 0..cnt {
                            let mut ur_sum = 0.0_f64;
                            let mut ui_sum = 0.0_f64;
                            let mut vr_sum = 0.0_f64;
                            let mut vi_sum = 0.0_f64;
                            let mut sgn = 1.0_f64;
                            for (idx_n, &pfac) in pole_m1_fac.iter().enumerate() {
                                let base = (f0 + f_loc) * nspec2_ext + ext_off1 + 2 * idx_n;
                                let w = pfac * sgn;
                                ur_sum += u_spec[base] * w;
                                ui_sum += u_spec[base + 1] * w;
                                vr_sum += v_spec[base] * w;
                                vi_sum += v_spec[base + 1] * w;
                                sgn *= sign_pow_base;
                            }
                            let u1 =
                                2.0_f64 * gm_1 * inv_ra * (ur_sum * cos1[i] - ui_sum * sin1[i]);
                            let v1 =
                                2.0_f64 * gm_1 * inv_ra * (vr_sum * cos1[i] - vi_sum * sin1[i]);
                            let vx = u1 * e_lam1_geo[0] + v1 * e_phi1_geo[0];
                            let vy = u1 * e_lam1_geo[1] + v1 * e_phi1_geo[1];
                            let vz = u1 * e_lam1_geo[2] + v1 * e_phi1_geo[2];
                            out_u_tile[f_loc * POINT_TILE + i] =
                                vx * e_lam_tgt[0] + vy * e_lam_tgt[1] + vz * e_lam_tgt[2];
                            out_v_tile[f_loc * POINT_TILE + i] =
                                vx * e_phi_tgt[0] + vy * e_phi_tgt[1] + vz * e_phi_tgt[2];
                        }
                    } else {
                        for f_loc in 0..cnt {
                            out_u_tile[f_loc * POINT_TILE + i] = 0.0_f64;
                            out_v_tile[f_loc * POINT_TILE + i] = 0.0_f64;
                        }
                    }
                }
            };

        type VordivTilePair = (
            [f64; MAX_POINT_FIELDS * POINT_TILE],
            [f64; MAX_POINT_FIELDS * POINT_TILE],
        );
        let eval_task = |(task_idx, task_chunk): (usize, &mut [VordivTilePair])| {
            let t_start = task_idx * task_tile;
            let t_end = (t_start + task_tile).min(npts);
            let mut p_start = t_start;
            let mut sub_idx = 0_usize;
            while p_start < t_end {
                let b_len = (p_start + strip_cap).min(t_end) - p_start;
                let (tu, tv) = &mut task_chunk[sub_idx];
                eval_strip(p_start, b_len, tu, tv);
                p_start += b_len;
                sub_idx += 1;
            }
        };

        par_chunks_mut(&mut task_out, strips_per_task, use_par, |start, chunk| {
            eval_task((start / strips_per_task, chunk));
        });

        for (task_idx, task_chunk) in task_out.chunks_exact(strips_per_task).enumerate() {
            let t_start = task_idx * task_tile;
            let t_end = (t_start + task_tile).min(npts);
            let mut p_start = t_start;
            let mut sub_idx = 0_usize;
            while p_start < t_end {
                let b_len = (p_start + strip_cap).min(t_end) - p_start;
                let (tu, tv) = &task_chunk[sub_idx];
                for f_loc in 0..cnt {
                    let du = &mut out_u
                        [(f0 + f_loc) * npts + p_start..(f0 + f_loc) * npts + p_start + b_len];
                    let dv = &mut out_v
                        [(f0 + f_loc) * npts + p_start..(f0 + f_loc) * npts + p_start + b_len];
                    for i in 0..b_len {
                        du[i] = T::from_f64(tu[f_loc * POINT_TILE + i]);
                        dv[i] = T::from_f64(tv[f_loc * POINT_TILE + i]);
                    }
                }
                p_start += b_len;
                sub_idx += 1;
            }
        }

        f0 = f1;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// High-Level Scalar & Vector Schmidt Spectral Regridding
// ---------------------------------------------------------------------------

/// Return `&[f64]` without copying when `T` is `f64`.
#[inline]
fn slice_as_f64<T: FullposFloat>(s: &[T]) -> Option<&[f64]> {
    match T::as_float_slice(s) {
        fullpos_core::FloatSliceRef::F64(f) => Some(f),
        fullpos_core::FloatSliceRef::F32(_) => None,
    }
}

/// Fit `cnt` source grid fields into `spec_src` (`cnt * nspec2`) in `f64`, reusing `src_f64`
/// for non-`f64` inputs and `ws` across chunks.
fn fit_source_chunk_f64<T: FullposFloat>(
    src_plan: &crate::SpectralPlan,
    values_chunk: &[T],
    cnt: usize,
    npts_src: usize,
    src_f64: &mut Vec<f64>,
    spec_src: &mut [f64],
    ws: &mut SpectralWorkspace,
) -> Result<()> {
    if let Some(vals_f64) = slice_as_f64(values_chunk) {
        src_plan.fit_into_with_workspace(
            FloatSliceRef::F64(vals_f64),
            cnt,
            FloatSliceMut::F64(spec_src),
            ws,
        )
    } else {
        let len = cnt * npts_src;
        if src_f64.len() < len {
            src_f64.resize(len, 0.0_f64);
        }
        for (dst, &s) in src_f64[..len].iter_mut().zip(values_chunk) {
            *dst = s.to_f64();
        }
        src_plan.fit_into_with_workspace(
            FloatSliceRef::F64(&src_f64[..len]),
            cnt,
            FloatSliceMut::F64(spec_src),
            ws,
        )
    }
}

/// Fit `cnt` source wind pairs `(u_chunk, v_chunk)` into `(vor1, div1)` (`cnt * nspec2`)
/// in `f64`, applying source rotation/sign flip and map-factor scaling in bounded scratch.
#[allow(clippy::too_many_arguments)]
fn fit_vordiv_chunk<T: FullposFloat>(
    src_plan: &crate::SpectralPlan,
    u_chunk: &[T],
    v_chunk: &[T],
    cnt: usize,
    npts_src: usize,
    gm1_mf: MapFactor<'_>,
    src_frame: WindFrame,
    lat_p_deg: f64,
    src_rot: Option<&SchmidtRotationFactors>,
    u1_buf: &mut Vec<f64>,
    v1_buf: &mut Vec<f64>,
    vor1: &mut [f64],
    div1: &mut [f64],
) -> Result<()> {
    let need_negate =
        src_rot.is_none() && src_frame == WindFrame::Geographic && lat_p_deg < 0.0_f64;
    if src_rot.is_none() && !need_negate {
        if let (Some(u_f64), Some(v_f64)) = (slice_as_f64(u_chunk), slice_as_f64(v_chunk)) {
            return src_plan.uv_to_vordiv_spectral_into(u_f64, v_f64, cnt, gm1_mf, vor1, div1);
        }
    }
    let len = cnt * npts_src;
    if u1_buf.len() < len {
        u1_buf.resize(len, 0.0_f64);
    }
    if v1_buf.len() < len {
        v1_buf.resize(len, 0.0_f64);
    }
    if let Some(rot) = src_rot {
        schmidt_rotate_winds_into(
            u_chunk,
            v_chunk,
            cnt,
            &rot.cos_alpha,
            &rot.sin_alpha,
            None,
            false,
            false,
            &mut u1_buf[..len],
            &mut v1_buf[..len],
        )?;
    } else if !need_negate {
        for ((du, dv), (&su, &sv)) in u1_buf[..len]
            .iter_mut()
            .zip(v1_buf[..len].iter_mut())
            .zip(u_chunk.iter().zip(v_chunk.iter()))
        {
            *du = su.to_f64();
            *dv = sv.to_f64();
        }
    } else {
        for ((du, dv), (&su, &sv)) in u1_buf[..len]
            .iter_mut()
            .zip(v1_buf[..len].iter_mut())
            .zip(u_chunk.iter().zip(v_chunk.iter()))
        {
            *du = -su.to_f64();
            *dv = -sv.to_f64();
        }
    }
    src_plan.uv_to_vordiv_spectral_into(&u1_buf[..len], &v1_buf[..len], cnt, gm1_mf, vor1, div1)
}

/// Regrid scalar field(s) `(nfld, src_grid.npoints)` spectrally from `(src_grid, src_params)`
/// to `(tgt_grid, tgt_params)` at spectral truncation `trunc` (`out` shaped `(nfld, tgt_grid.npoints)`).
///
/// Automatically selects the fastest exact tier: Tier 0 (`SpectralPlan` direct) for identical
/// configs, Tier 1 (1D ring Legendre + `FTINV`) for shared poles, Tier 2 (`SO(3)` Wigner-`D` +
/// ring Legendre) for unstretched sources, and Tier 3 (1D de-stretch `T -> T_geo` + Wigner-`D`
/// when `T_geo <= 800`, else blocked 3-term Legendre point evaluation).
#[allow(clippy::too_many_arguments)]
pub fn schmidt_spectral_regrid_into<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    src_grid: &GaussianGridSpec,
    src_params: &SchmidtParams,
    tgt_grid: &GaussianGridSpec,
    tgt_params: &SchmidtParams,
    trunc: usize,
    out: &mut [T],
) -> Result<()> {
    let npts_src = src_grid.npoints;
    let npts_tgt = tgt_grid.npoints;
    if values.len() != nfld * npts_src || out.len() != nfld * npts_tgt {
        return Err(FullposError::dim_mismatch(
            format!(
                "in={} ({nfld}x{npts_src}), out={} ({nfld}x{npts_tgt})",
                nfld * npts_src,
                nfld * npts_tgt
            ),
            format!("in={}, out={}", values.len(), out.len()),
        ));
    }
    let src_plan = global_spectral_cache().get_or_build(src_grid.clone(), trunc)?;
    if src_params.same_config(tgt_params) {
        let _ = global_spectral_cache().get_or_build(tgt_grid.clone(), trunc)?;
    } else {
        let _ = sugaw(tgt_grid.nlat)?;
    }
    if nfld == 0 {
        return Ok(());
    }
    let nspec2 = src_plan.geometry.nspec2;

    // Tier 0: identical Schmidt configuration -> standard SpectralPlan fit + synthesis (0 ns overhead).
    if src_params.same_config(tgt_params) {
        let tgt_plan = global_spectral_cache().get_or_build(tgt_grid.clone(), trunc)?;
        let chunk_cap = choose_schmidt_field_chunk(nfld, &src_plan, RING_FIELD_CHUNK, 1)
            .min(tgt_plan.choose_field_chunk(nfld, 1));
        let mut spec_buf = vec![T::ZERO; chunk_cap * nspec2];
        let mut ws = SpectralWorkspace::new();
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk_cap).min(nfld);
            let cnt = f1 - f0;
            src_plan.fit_into_with_workspace(
                T::as_float_slice(&values[f0 * npts_src..f1 * npts_src]),
                cnt,
                T::as_float_slice_mut(&mut spec_buf[..cnt * nspec2]),
                &mut ws,
            )?;
            if f1 == nfld {
                ws = SpectralWorkspace::new();
            }
            tgt_plan.synthesis_into_with_workspace(
                T::as_float_slice(&spec_buf[..cnt * nspec2]),
                cnt,
                T::as_float_slice_mut(&mut out[f0 * npts_tgt..f1 * npts_tgt]),
                &mut ws,
            )?;
            f0 = f1;
        }
        return Ok(());
    }

    let tgt_quad = sugaw(tgt_grid.nlat)?;

    // Tier 1: same pole (`pole1 == pole2`), different stretching -> bounded chunk fit + 1D ring Legendre + FTINV.
    if src_params.same_pole(tgt_params) {
        let mus_eval: Vec<f64> = tgt_quad
            .mu
            .iter()
            .map(|&mu2| {
                let (mu_t, _) = schmidt_unstretch_mu_and_cos(mu2, tgt_params.rstret);
                schmidt_stretched_mu(mu_t, src_params.rstret)
            })
            .collect();
        let tgt_fft = RingFftTable::build(tgt_grid)?;
        let leg_cache = get_or_build_ring_legendre(trunc, trunc, &mus_eval);
        let chunk_cap = choose_schmidt_field_chunk(nfld, &src_plan, RING_FIELD_CHUNK, 1);
        let mut spec_src = vec![0.0_f64; chunk_cap * nspec2];
        let mut src_f64 = Vec::new();
        let mut ws = SpectralWorkspace::new();
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk_cap).min(nfld);
            let cnt = f1 - f0;
            fit_source_chunk_f64(
                &src_plan,
                &values[f0 * npts_src..f1 * npts_src],
                cnt,
                npts_src,
                &mut src_f64,
                &mut spec_src[..cnt * nspec2],
                &mut ws,
            )?;
            if f1 == nfld {
                ws = SpectralWorkspace::new();
            }
            eval_spectral_at_rings_with_cache(
                &spec_src[..cnt * nspec2],
                cnt,
                trunc,
                trunc,
                tgt_grid,
                &tgt_fft,
                &leg_cache,
                None,
                &mut out[f0 * npts_tgt..f1 * npts_tgt],
            )?;
            f0 = f1;
        }
        return Ok(());
    }

    // Tier 2: unstretched source (`c1 == 1.0`) -> budget-bounded Wigner-D batches with chunked fit & ring synthesis.
    if src_params.is_unstretched() {
        let r1 = src_params.rot_geo_to_tilt();
        let r2 = tgt_params.rot_geo_to_tilt();
        let q = mat3_mul(&r2, &mat3_transpose(&r1));
        let mus_eval: Vec<f64> = tgt_quad
            .mu
            .iter()
            .map(|&mu2| schmidt_unstretch_mu_and_cos(mu2, tgt_params.rstret).0)
            .collect();
        let tgt_fft = RingFftTable::build(tgt_grid)?;
        let leg_cache = get_or_build_ring_legendre(trunc, trunc, &mus_eval);
        let wigner_batch = choose_wigner_field_batch(nfld, nspec2, 3);
        let chunk_cap = choose_schmidt_field_chunk(wigner_batch, &src_plan, RING_FIELD_CHUNK, 1);
        let mut spec_src = vec![0.0_f64; wigner_batch * nspec2];
        let mut spec_rot = vec![0.0_f64; wigner_batch * nspec2];
        let mut src_f64 = Vec::new();
        let mut ws = SpectralWorkspace::new();
        let mut b0 = 0_usize;
        while b0 < nfld {
            let b1 = (b0 + wigner_batch).min(nfld);
            let bcnt = b1 - b0;
            let mut f0 = 0_usize;
            while f0 < bcnt {
                let f1 = (f0 + chunk_cap).min(bcnt);
                let cnt = f1 - f0;
                fit_source_chunk_f64(
                    &src_plan,
                    &values[(b0 + f0) * npts_src..(b0 + f1) * npts_src],
                    cnt,
                    npts_src,
                    &mut src_f64,
                    &mut spec_src[f0 * nspec2..f1 * nspec2],
                    &mut ws,
                )?;
                if b1 == nfld && f1 == bcnt {
                    ws = SpectralWorkspace::new();
                }
                f0 = f1;
            }
            let spec_len = bcnt * nspec2;
            wigner_rotate_spectral(
                &spec_src[..spec_len],
                bcnt,
                trunc,
                &q,
                &mut spec_rot[..spec_len],
            )?;
            eval_spectral_at_rings_with_cache(
                &spec_rot[..spec_len],
                bcnt,
                trunc,
                trunc,
                tgt_grid,
                &tgt_fft,
                &leg_cache,
                None,
                &mut out[b0 * npts_tgt..b1 * npts_tgt],
            )?;
            b0 = b1;
        }
        return Ok(());
    }

    // Tier 3 fast path: budget-bounded Wigner-D batches with chunked fit + 1D de-stretch (T -> T_geo) & ring synthesis.
    let (t_geo, ndgl_geo) = resolve_stretched_dims(trunc, src_params.rstret, None)?;
    if t_geo <= fullpos_core::runtime_config::schmidt_tier3_max_trunc() && npts_tgt >= 512 {
        let nspec2_geo = nspec2_for_truncation(t_geo)?;
        let r1 = src_params.rot_geo_to_tilt();
        let r2 = tgt_params.rot_geo_to_tilt();
        let q = mat3_mul(&r2, &mat3_transpose(&r1));
        let mus_eval: Vec<f64> = tgt_quad
            .mu
            .iter()
            .map(|&mu2| schmidt_unstretch_mu_and_cos(mu2, tgt_params.rstret).0)
            .collect();
        let tgt_fft = RingFftTable::build(tgt_grid)?;
        let wigner_batch = choose_wigner_field_batch(nfld, nspec2_geo, 3);
        let chunk_cap = choose_schmidt_field_chunk(wigner_batch, &src_plan, TIER3_FIELD_CHUNK, 2);
        let plan_ds = get_or_build_destretch(trunc, src_params.rstret, t_geo, ndgl_geo, false)?;
        let leg_cache = get_or_build_ring_legendre(t_geo, t_geo, &mus_eval);
        let mut spec_src = vec![0.0_f64; chunk_cap * nspec2];
        let mut spec_geo = vec![0.0_f64; wigner_batch * nspec2_geo];
        let mut spec_rot = vec![0.0_f64; wigner_batch * nspec2_geo];
        let mut src_f64 = Vec::new();
        let mut ws = SpectralWorkspace::new();
        let mut b0 = 0_usize;
        while b0 < nfld {
            let b1 = (b0 + wigner_batch).min(nfld);
            let bcnt = b1 - b0;
            let mut f0 = 0_usize;
            while f0 < bcnt {
                let f1 = (f0 + chunk_cap).min(bcnt);
                let cnt = f1 - f0;
                fit_source_chunk_f64(
                    &src_plan,
                    &values[(b0 + f0) * npts_src..(b0 + f1) * npts_src],
                    cnt,
                    npts_src,
                    &mut src_f64,
                    &mut spec_src[..cnt * nspec2],
                    &mut ws,
                )?;
                if b1 == nfld && f1 == bcnt {
                    ws = SpectralWorkspace::new();
                }
                plan_ds.apply_into(
                    &[&spec_src[..cnt * nspec2]],
                    cnt,
                    &mut [&mut spec_geo[f0 * nspec2_geo..f1 * nspec2_geo]],
                );
                f0 = f1;
            }
            let rot_len = bcnt * nspec2_geo;
            wigner_rotate_spectral(
                &spec_geo[..rot_len],
                bcnt,
                t_geo,
                &q,
                &mut spec_rot[..rot_len],
            )?;
            eval_spectral_at_rings_with_cache(
                &spec_rot[..rot_len],
                bcnt,
                t_geo,
                t_geo,
                tgt_grid,
                &tgt_fft,
                &leg_cache,
                None,
                &mut out[b0 * npts_tgt..b1 * npts_tgt],
            )?;
            b0 = b1;
        }
        return Ok(());
    }

    // Tier 3 fallback: extreme stretching truncation or tiny target grid -> blocked 3-term Legendre eval.
    let tgt_coords = schmidt_grid_coordinates_with_quad(tgt_grid, &tgt_quad, tgt_params)?;
    let mut lon1_rad = vec![0.0_f64; npts_tgt];
    let mut mu1_pts = vec![0.0_f64; npts_tgt];
    let map_pt = |((&lg, &latg), (l1, m1)): ((&f64, &f64), (&mut f64, &mut f64))| {
        let pt = geographic_to_schmidt_point(lg.to_radians(), latg.to_radians(), src_params);
        *l1 = pt.lon_rad;
        *m1 = pt.mu;
    };
    let chunk = balanced_chunk_size(npts_tgt, 512, 4_096);
    par_chunks_mut_2(
        &mut lon1_rad,
        &mut mu1_pts,
        chunk,
        should_parallelize(npts_tgt),
        |start, l1, m1| {
            let end = start + l1.len();
            tgt_coords.lon_geo_deg[start..end]
                .iter()
                .zip(tgt_coords.lat_geo_deg[start..end].iter())
                .zip(l1.iter_mut().zip(m1.iter_mut()))
                .for_each(map_pt);
        },
    );
    let chunk_cap = choose_schmidt_field_chunk(nfld, &src_plan, RING_FIELD_CHUNK, 1);
    let mut spec_src = vec![0.0_f64; chunk_cap * nspec2];
    let mut src_f64 = Vec::new();
    let mut ws = SpectralWorkspace::new();
    let mut f0 = 0_usize;
    while f0 < nfld {
        let f1 = (f0 + chunk_cap).min(nfld);
        let cnt = f1 - f0;
        fit_source_chunk_f64(
            &src_plan,
            &values[f0 * npts_src..f1 * npts_src],
            cnt,
            npts_src,
            &mut src_f64,
            &mut spec_src[..cnt * nspec2],
            &mut ws,
        )?;
        if f1 == nfld {
            ws = SpectralWorkspace::new();
        }
        eval_scalar_at_points_into(
            &spec_src[..cnt * nspec2],
            cnt,
            trunc,
            &lon1_rad,
            &mu1_pts,
            &mut out[f0 * npts_tgt..f1 * npts_tgt],
        )?;
        f0 = f1;
    }
    Ok(())
}

/// Regrid horizontal wind vector pair `(u, v)` `(nfld, src_grid.npoints)` spectrally from
/// `(src_grid, src_params)` in `src_frame` to `(tgt_grid, tgt_params)` in `tgt_frame`,
/// preserving divergence and vorticity across arbitrary tilted/stretched Schmidt poles.
///
/// Converts inputs into computational reduced winds `(u'/M, v'/M)`, transforms to spectral
/// `(vorticity, divergence)` via `UVTVD`, applies the exact Schmidt transfer tiers documented in
/// [`schmidt_spectral_regrid_into`], and reconstructs `tgt_frame` winds via `VDTUV` and
/// conformal compass rotation.
#[allow(clippy::too_many_arguments)]
pub fn schmidt_spectral_regrid_vector_into<T: FullposFloat>(
    u: &[T],
    v: &[T],
    nfld: usize,
    src_grid: &GaussianGridSpec,
    src_params: &SchmidtParams,
    tgt_grid: &GaussianGridSpec,
    tgt_params: &SchmidtParams,
    trunc: usize,
    src_frame: WindFrame,
    tgt_frame: WindFrame,
    out_u: &mut [T],
    out_v: &mut [T],
) -> Result<()> {
    let npts_src = src_grid.npoints;
    let npts_tgt = tgt_grid.npoints;
    if u.len() != nfld * npts_src
        || v.len() != nfld * npts_src
        || out_u.len() != nfld * npts_tgt
        || out_v.len() != nfld * npts_tgt
    {
        return Err(FullposError::dim_mismatch(
            format!(
                "in={} ({nfld}x{npts_src}), out={} ({nfld}x{npts_tgt})",
                nfld * npts_src,
                nfld * npts_tgt
            ),
            format!(
                "u={}, v={}, out_u={}, out_v={}",
                u.len(),
                v.len(),
                out_u.len(),
                out_v.len()
            ),
        ));
    }
    let src_plan = global_spectral_cache().get_or_build(src_grid.clone(), trunc)?;
    if src_params.same_config(tgt_params) {
        let _ = global_spectral_cache().get_or_build(tgt_grid.clone(), trunc)?;
    } else {
        let _ = sugaw(tgt_grid.nlat)?;
    }
    if nfld == 0 {
        return Ok(());
    }
    let nspec2 = src_plan.geometry.nspec2;

    let gm1_lat = if src_params.is_unstretched() {
        None
    } else {
        Some(schmidt_map_factor_per_lat(
            &src_plan.quadrature,
            src_params,
        )?)
    };
    let gm1_mf = match &gm1_lat {
        Some(lat_vec) => MapFactor::PerLat(lat_vec.as_slice()),
        None => MapFactor::Uniform,
    };
    let need_src_rot = src_frame == WindFrame::Geographic && !src_params.is_north_pole();
    let src_rot = if need_src_rot {
        Some(schmidt_grid_rotation_factors_with_quad(
            src_grid,
            &src_plan.quadrature,
            src_params,
            false,
        )?)
    } else {
        None
    };

    // Tier 0: identical Schmidt configuration -> bounded chunk fit + vordiv_synthesis + M2 + optional rotate.
    if src_params.same_config(tgt_params) {
        let tgt_plan = global_spectral_cache().get_or_build(tgt_grid.clone(), trunc)?;
        let gm2_lat = if tgt_params.is_unstretched() {
            None
        } else {
            Some(schmidt_map_factor_per_lat(
                &tgt_plan.quadrature,
                tgt_params,
            )?)
        };
        let tgt_rot = build_tgt_rot_opt(tgt_grid, &tgt_plan.quadrature, tgt_params, tgt_frame)?;
        let chunk_cap = choose_schmidt_field_chunk(nfld, &src_plan, RING_FIELD_CHUNK, 2)
            .min(tgt_plan.choose_field_chunk(nfld, 2));
        let mut u1_buf = Vec::new();
        let mut v1_buf = Vec::new();
        let mut vor1 = vec![0.0_f64; chunk_cap * nspec2];
        let mut div1 = vec![0.0_f64; chunk_cap * nspec2];
        let mut uv_comp = if tgt_rot.is_some() {
            vec![0.0_f64; 2 * chunk_cap * npts_tgt]
        } else {
            Vec::new()
        };
        let need_negate = tgt_rot.is_none()
            && tgt_frame == WindFrame::Geographic
            && tgt_params.lat_p_deg < 0.0_f64;
        let mut ws = SpectralWorkspace::new();
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk_cap).min(nfld);
            let cnt = f1 - f0;
            let sp_len = cnt * nspec2;
            let gp_len = cnt * npts_tgt;
            fit_vordiv_chunk(
                &src_plan,
                &u[f0 * npts_src..f1 * npts_src],
                &v[f0 * npts_src..f1 * npts_src],
                cnt,
                npts_src,
                gm1_mf,
                src_frame,
                src_params.lat_p_deg,
                src_rot.as_ref(),
                &mut u1_buf,
                &mut v1_buf,
                &mut vor1[..sp_len],
                &mut div1[..sp_len],
            )?;
            let out_u_chunk = &mut out_u[f0 * npts_tgt..f1 * npts_tgt];
            let out_v_chunk = &mut out_v[f0 * npts_tgt..f1 * npts_tgt];
            if tgt_rot.is_some() {
                let (u_comp, v_comp) = uv_comp[..2 * gp_len].split_at_mut(gp_len);
                tgt_plan.vordiv_synthesis_into_with_workspace(
                    FloatSliceRef::F64(&vor1[..sp_len]),
                    FloatSliceRef::F64(&div1[..sp_len]),
                    cnt,
                    FloatSliceMut::F64(u_comp),
                    FloatSliceMut::F64(v_comp),
                    &mut ws,
                )?;
                if let Some(gm2) = &gm2_lat {
                    apply_per_lat_power(u_comp, cnt, tgt_grid, gm2, 1);
                    apply_per_lat_power(v_comp, cnt, tgt_grid, gm2, 1);
                }
                rotate_comp_to_tgt_frame(
                    u_comp,
                    v_comp,
                    cnt,
                    tgt_params,
                    tgt_frame,
                    tgt_rot.as_ref(),
                    out_u_chunk,
                    out_v_chunk,
                )?;
            } else {
                tgt_plan.vordiv_synthesis_into_with_workspace(
                    FloatSliceRef::F64(&vor1[..sp_len]),
                    FloatSliceRef::F64(&div1[..sp_len]),
                    cnt,
                    T::as_float_slice_mut(out_u_chunk),
                    T::as_float_slice_mut(out_v_chunk),
                    &mut ws,
                )?;
                if let Some(gm2) = &gm2_lat {
                    apply_per_lat_power(out_u_chunk, cnt, tgt_grid, gm2, 1);
                    apply_per_lat_power(out_v_chunk, cnt, tgt_grid, gm2, 1);
                }
                if need_negate {
                    let chunk = balanced_chunk_size(gp_len, 512, 4_096);
                    par_chunks_mut_2(
                        out_u_chunk,
                        out_v_chunk,
                        chunk,
                        should_parallelize(gp_len),
                        |_start, du_c, dv_c| {
                            for i in 0..du_c.len() {
                                du_c[i] = T::from_f64(-du_c[i].to_f64());
                                dv_c[i] = T::from_f64(-dv_c[i].to_f64());
                            }
                        },
                    );
                }
            }
            f0 = f1;
        }
        return Ok(());
    }

    let tgt_quad = sugaw(tgt_grid.nlat)?;

    // Tier 1: same pole (`pole1 == pole2`), different stretching -> bounded chunk fit + ring synthesis.
    if src_params.same_pole(tgt_params) {
        let mus_eval: Vec<f64> = tgt_quad
            .mu
            .iter()
            .map(|&mu2| {
                let (mu_t, _) = schmidt_unstretch_mu_and_cos(mu2, tgt_params.rstret);
                schmidt_stretched_mu(mu_t, src_params.rstret)
            })
            .collect();
        if mus_eval.iter().all(|&mu| 1.0_f64 - mu * mu > 1.0e-22) {
            let ring_scale: Vec<f64> = mus_eval
                .iter()
                .map(|&mu1| {
                    let cos1 = (1.0_f64 - mu1 * mu1).sqrt();
                    let gm1 = schmidt_map_factor_at_mu_comp(mu1, src_params.rstret);
                    gm1 / (RA * cos1)
                })
                .collect();
            let tgt_fft = RingFftTable::build(tgt_grid)?;
            let leg_cache = get_or_build_ring_legendre(trunc, trunc + 1, &mus_eval);
            let tgt_rot = build_tgt_rot_opt(tgt_grid, &tgt_quad, tgt_params, tgt_frame)?;
            let chunk_cap = choose_schmidt_field_chunk(nfld, &src_plan, RING_FIELD_CHUNK, 2);
            let mut u1_buf = Vec::new();
            let mut v1_buf = Vec::new();
            let mut vor1 = vec![0.0_f64; chunk_cap * nspec2];
            let mut div1 = vec![0.0_f64; chunk_cap * nspec2];
            let mut f0 = 0_usize;
            while f0 < nfld {
                let f1 = (f0 + chunk_cap).min(nfld);
                let cnt = f1 - f0;
                let sp_len = cnt * nspec2;
                fit_vordiv_chunk(
                    &src_plan,
                    &u[f0 * npts_src..f1 * npts_src],
                    &v[f0 * npts_src..f1 * npts_src],
                    cnt,
                    npts_src,
                    gm1_mf,
                    src_frame,
                    src_params.lat_p_deg,
                    src_rot.as_ref(),
                    &mut u1_buf,
                    &mut v1_buf,
                    &mut vor1[..sp_len],
                    &mut div1[..sp_len],
                )?;
                synth_vordiv_at_rings_and_rotate(
                    &vor1[..sp_len],
                    &div1[..sp_len],
                    cnt,
                    trunc,
                    tgt_grid,
                    &tgt_fft,
                    &leg_cache,
                    &ring_scale,
                    tgt_params,
                    tgt_frame,
                    tgt_rot.as_ref(),
                    &mut out_u[f0 * npts_tgt..f1 * npts_tgt],
                    &mut out_v[f0 * npts_tgt..f1 * npts_tgt],
                )?;
                f0 = f1;
            }
            return Ok(());
        }
    }

    // Precompute unstretched target ring latitudes and scales once for Tier 2 & Tier 3 fast path.
    let mut mus_t = Vec::with_capacity(tgt_grid.nlat);
    let mut ring_scale = Vec::with_capacity(tgt_grid.nlat);
    let mut all_safe = true;
    for &mu2 in &tgt_quad.mu {
        let (mu_t, cos_t) = schmidt_unstretch_mu_and_cos(mu2, tgt_params.rstret);
        if cos_t <= 1.0e-11 {
            all_safe = false;
            break;
        }
        mus_t.push(mu_t);
        ring_scale.push(1.0_f64 / (RA * cos_t));
    }

    // Tier 2: unstretched source (`c1 == 1.0`) -> budget-bounded Wigner-D batches with chunked fit & ring VDTUV + FTINV.
    if src_params.is_unstretched() && all_safe {
        let r1 = src_params.rot_geo_to_tilt();
        let r2 = tgt_params.rot_geo_to_tilt();
        let q = mat3_mul(&r2, &mat3_transpose(&r1));
        let tgt_fft = RingFftTable::build(tgt_grid)?;
        let tgt_rot = build_tgt_rot_opt(tgt_grid, &tgt_quad, tgt_params, tgt_frame)?;
        let leg_cache = get_or_build_ring_legendre(trunc, trunc + 1, &mus_t);
        let wigner_batch = choose_wigner_field_batch(nfld, nspec2, 6);
        let chunk_cap = choose_schmidt_field_chunk(wigner_batch, &src_plan, RING_FIELD_CHUNK, 2);
        let mut vor1 = vec![0.0_f64; wigner_batch * nspec2];
        let mut div1 = vec![0.0_f64; wigner_batch * nspec2];
        let mut vor_rot = vec![0.0_f64; wigner_batch * nspec2];
        let mut div_rot = vec![0.0_f64; wigner_batch * nspec2];
        let mut u1_buf = Vec::new();
        let mut v1_buf = Vec::new();
        let mut b0 = 0_usize;
        while b0 < nfld {
            let b1 = (b0 + wigner_batch).min(nfld);
            let bcnt = b1 - b0;
            let mut f0 = 0_usize;
            while f0 < bcnt {
                let f1 = (f0 + chunk_cap).min(bcnt);
                let cnt = f1 - f0;
                fit_vordiv_chunk(
                    &src_plan,
                    &u[(b0 + f0) * npts_src..(b0 + f1) * npts_src],
                    &v[(b0 + f0) * npts_src..(b0 + f1) * npts_src],
                    cnt,
                    npts_src,
                    gm1_mf,
                    src_frame,
                    src_params.lat_p_deg,
                    src_rot.as_ref(),
                    &mut u1_buf,
                    &mut v1_buf,
                    &mut vor1[f0 * nspec2..f1 * nspec2],
                    &mut div1[f0 * nspec2..f1 * nspec2],
                )?;
                f0 = f1;
            }
            let sp_len = bcnt * nspec2;
            wigner_rotate_spectral_blocks(
                &[&vor1[..sp_len], &div1[..sp_len]],
                bcnt,
                trunc,
                &q,
                &mut [&mut vor_rot[..sp_len], &mut div_rot[..sp_len]],
            )?;
            synth_vordiv_at_rings_and_rotate(
                &vor_rot[..sp_len],
                &div_rot[..sp_len],
                bcnt,
                trunc,
                tgt_grid,
                &tgt_fft,
                &leg_cache,
                &ring_scale,
                tgt_params,
                tgt_frame,
                tgt_rot.as_ref(),
                &mut out_u[b0 * npts_tgt..b1 * npts_tgt],
                &mut out_v[b0 * npts_tgt..b1 * npts_tgt],
            )?;
            b0 = b1;
        }
        return Ok(());
    }

    // Tier 3 fast path: budget-bounded Wigner-D batches with chunked fit + de-stretch (T -> T_geo) & ring VDTUV + FTINV.
    let (t_geo, ndgl_geo) = resolve_stretched_dims(trunc, src_params.rstret, None)?;
    if all_safe
        && t_geo <= fullpos_core::runtime_config::schmidt_tier3_max_trunc()
        && npts_tgt >= 512
    {
        let nspec2_geo = nspec2_for_truncation(t_geo)?;
        let r1 = src_params.rot_geo_to_tilt();
        let r2 = tgt_params.rot_geo_to_tilt();
        let q = mat3_mul(&r2, &mat3_transpose(&r1));
        let tgt_fft = RingFftTable::build(tgt_grid)?;
        let tgt_rot = build_tgt_rot_opt(tgt_grid, &tgt_quad, tgt_params, tgt_frame)?;
        let plan_ds = get_or_build_destretch(trunc, src_params.rstret, t_geo, ndgl_geo, true)?;
        let leg_cache = get_or_build_ring_legendre(t_geo, t_geo + 1, &mus_t);
        let wigner_batch = choose_wigner_field_batch(nfld, nspec2_geo, 6);
        let chunk_cap = choose_schmidt_field_chunk(wigner_batch, &src_plan, TIER3_FIELD_CHUNK, 2);
        let mut u1_buf = Vec::new();
        let mut v1_buf = Vec::new();
        let mut vor1 = vec![0.0_f64; chunk_cap * nspec2];
        let mut div1 = vec![0.0_f64; chunk_cap * nspec2];
        let mut vor_geo = vec![0.0_f64; wigner_batch * nspec2_geo];
        let mut div_geo = vec![0.0_f64; wigner_batch * nspec2_geo];
        let mut vor_rot = vec![0.0_f64; wigner_batch * nspec2_geo];
        let mut div_rot = vec![0.0_f64; wigner_batch * nspec2_geo];
        let mut b0 = 0_usize;
        while b0 < nfld {
            let b1 = (b0 + wigner_batch).min(nfld);
            let bcnt = b1 - b0;
            let mut f0 = 0_usize;
            while f0 < bcnt {
                let f1 = (f0 + chunk_cap).min(bcnt);
                let cnt = f1 - f0;
                let sp_len = cnt * nspec2;
                fit_vordiv_chunk(
                    &src_plan,
                    &u[(b0 + f0) * npts_src..(b0 + f1) * npts_src],
                    &v[(b0 + f0) * npts_src..(b0 + f1) * npts_src],
                    cnt,
                    npts_src,
                    gm1_mf,
                    src_frame,
                    src_params.lat_p_deg,
                    src_rot.as_ref(),
                    &mut u1_buf,
                    &mut v1_buf,
                    &mut vor1[..sp_len],
                    &mut div1[..sp_len],
                )?;
                plan_ds.apply_into(
                    &[&vor1[..sp_len], &div1[..sp_len]],
                    cnt,
                    &mut [
                        &mut vor_geo[f0 * nspec2_geo..f1 * nspec2_geo],
                        &mut div_geo[f0 * nspec2_geo..f1 * nspec2_geo],
                    ],
                );
                f0 = f1;
            }
            let rot_len = bcnt * nspec2_geo;
            wigner_rotate_spectral_blocks(
                &[&vor_geo[..rot_len], &div_geo[..rot_len]],
                bcnt,
                t_geo,
                &q,
                &mut [&mut vor_rot[..rot_len], &mut div_rot[..rot_len]],
            )?;
            synth_vordiv_at_rings_and_rotate(
                &vor_rot[..rot_len],
                &div_rot[..rot_len],
                bcnt,
                t_geo,
                tgt_grid,
                &tgt_fft,
                &leg_cache,
                &ring_scale,
                tgt_params,
                tgt_frame,
                tgt_rot.as_ref(),
                &mut out_u[b0 * npts_tgt..b1 * npts_tgt],
                &mut out_v[b0 * npts_tgt..b1 * npts_tgt],
            )?;
            b0 = b1;
        }
        return Ok(());
    }

    // Tier 3 fallback: extreme stretching truncation or tiny target grid -> blocked point eval.
    let tgt_coords = schmidt_grid_coordinates_with_quad(tgt_grid, &tgt_quad, tgt_params)?;
    let mut lon1_rad = vec![0.0_f64; npts_tgt];
    let mut mu1_pts = vec![0.0_f64; npts_tgt];
    let mut lon_geo_rad = vec![0.0_f64; npts_tgt];
    let mut lat_geo_rad = vec![0.0_f64; npts_tgt];

    type VecMapItem<'a> = (
        ((&'a f64, &'a f64), (&'a mut f64, &'a mut f64)),
        (&'a mut f64, &'a mut f64),
    );
    let map_pt = |(((&lg, &latg), (l1, m1)), (lgr, latgr)): VecMapItem<'_>| {
        let lgr_v = lg.to_radians();
        let latgr_v = latg.to_radians();
        let pt = geographic_to_schmidt_point(lgr_v, latgr_v, src_params);
        *l1 = pt.lon_rad;
        *m1 = pt.mu;
        *lgr = lgr_v;
        *latgr = latgr_v;
    };
    if should_parallelize(npts_tgt) {
        let chunk = balanced_chunk_size(npts_tgt, 512, 4_096);
        let jobs: Vec<_> = lon1_rad
            .chunks_mut(chunk)
            .zip(mu1_pts.chunks_mut(chunk))
            .zip(lon_geo_rad.chunks_mut(chunk))
            .zip(lat_geo_rad.chunks_mut(chunk))
            .enumerate()
            .map(|(c, (((l1, m1), lg), latg))| (c * chunk, l1, m1, lg, latg))
            .collect();
        par_for_each_vec(jobs, true, |(start, l1, m1, lg, latg)| {
            let end = start + l1.len();
            tgt_coords.lon_geo_deg[start..end]
                .iter()
                .zip(tgt_coords.lat_geo_deg[start..end].iter())
                .zip(l1.iter_mut().zip(m1.iter_mut()))
                .zip(lg.iter_mut().zip(latg.iter_mut()))
                .for_each(map_pt);
        });
    } else {
        tgt_coords
            .lon_geo_deg
            .iter()
            .zip(tgt_coords.lat_geo_deg.iter())
            .zip(lon1_rad.iter_mut().zip(mu1_pts.iter_mut()))
            .zip(lon_geo_rad.iter_mut().zip(lat_geo_rad.iter_mut()))
            .for_each(map_pt);
    }

    let chunk_cap = choose_schmidt_field_chunk(nfld, &src_plan, RING_FIELD_CHUNK, 2);
    let mut u1_buf = Vec::new();
    let mut v1_buf = Vec::new();
    let mut vor1 = vec![0.0_f64; chunk_cap * nspec2];
    let mut div1 = vec![0.0_f64; chunk_cap * nspec2];
    let mut f0 = 0_usize;
    while f0 < nfld {
        let f1 = (f0 + chunk_cap).min(nfld);
        let cnt = f1 - f0;
        let sp_len = cnt * nspec2;
        fit_vordiv_chunk(
            &src_plan,
            &u[f0 * npts_src..f1 * npts_src],
            &v[f0 * npts_src..f1 * npts_src],
            cnt,
            npts_src,
            gm1_mf,
            src_frame,
            src_params.lat_p_deg,
            src_rot.as_ref(),
            &mut u1_buf,
            &mut v1_buf,
            &mut vor1[..sp_len],
            &mut div1[..sp_len],
        )?;
        eval_vordiv_at_points_into(
            &vor1[..sp_len],
            &div1[..sp_len],
            cnt,
            trunc,
            src_params,
            &lon1_rad,
            &mu1_pts,
            &lon_geo_rad,
            &lat_geo_rad,
            tgt_params,
            tgt_frame,
            &mut out_u[f0 * npts_tgt..f1 * npts_tgt],
            &mut out_v[f0 * npts_tgt..f1 * npts_tgt],
        )?;
        f0 = f1;
    }
    Ok(())
}

fn build_tgt_rot_opt(
    tgt_grid: &GaussianGridSpec,
    tgt_quad: &GaussianQuadrature,
    tgt_params: &SchmidtParams,
    tgt_frame: WindFrame,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    if tgt_frame == WindFrame::Geographic && !tgt_params.is_north_pole() {
        let rot = schmidt_grid_rotation_factors_with_quad(tgt_grid, tgt_quad, tgt_params, false)?;
        Ok(Some((rot.cos_alpha, rot.sin_alpha)))
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn synth_vordiv_at_rings_and_rotate<T: FullposFloat>(
    vor: &[f64],
    div: &[f64],
    nfld: usize,
    trunc: usize,
    tgt_grid: &GaussianGridSpec,
    tgt_fft: &RingFftTable,
    leg_cache: &RingLegendreCache,
    ring_scale: &[f64],
    tgt_params: &SchmidtParams,
    tgt_frame: WindFrame,
    tgt_rot: Option<&(Vec<f64>, Vec<f64>)>,
    out_u: &mut [T],
    out_v: &mut [T],
) -> Result<()> {
    let nspec2 = nspec2_for_truncation(trunc)?;
    let npts_tgt = tgt_grid.npoints;
    let chunk_cap = choose_ring_field_chunk(nfld, tgt_grid.nlat, trunc, RING_FIELD_CHUNK, 2);
    let mut u_comp = vec![0.0_f64; chunk_cap * npts_tgt];
    let mut v_comp = vec![0.0_f64; chunk_cap * npts_tgt];
    let mut f0 = 0_usize;
    while f0 < nfld {
        let f1 = (f0 + chunk_cap).min(nfld);
        let cnt = f1 - f0;
        let comp_len = cnt * npts_tgt;
        let (u_sp, v_sp, max_deg) = build_vdtuv_specs(
            &vor[f0 * nspec2..f1 * nspec2],
            &div[f0 * nspec2..f1 * nspec2],
            cnt,
            trunc,
        );
        eval_spectral_at_rings_with_cache(
            &u_sp,
            cnt,
            trunc,
            max_deg,
            tgt_grid,
            tgt_fft,
            leg_cache,
            Some(ring_scale),
            &mut u_comp[..comp_len],
        )?;
        eval_spectral_at_rings_with_cache(
            &v_sp,
            cnt,
            trunc,
            max_deg,
            tgt_grid,
            tgt_fft,
            leg_cache,
            Some(ring_scale),
            &mut v_comp[..comp_len],
        )?;
        rotate_comp_to_tgt_frame(
            &u_comp[..comp_len],
            &v_comp[..comp_len],
            cnt,
            tgt_params,
            tgt_frame,
            tgt_rot,
            &mut out_u[f0 * npts_tgt..f1 * npts_tgt],
            &mut out_v[f0 * npts_tgt..f1 * npts_tgt],
        )?;
        f0 = f1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn rotate_comp_to_tgt_frame<T: FullposFloat>(
    u_comp: &[f64],
    v_comp: &[f64],
    nfld: usize,
    tgt_params: &SchmidtParams,
    tgt_frame: WindFrame,
    tgt_rot: Option<&(Vec<f64>, Vec<f64>)>,
    out_u: &mut [T],
    out_v: &mut [T],
) -> Result<()> {
    let total = out_u.len();
    if let Some((ca, sa)) = tgt_rot {
        return schmidt_rotate_winds_into(
            u_comp, v_comp, nfld, ca, sa, None, true, false, out_u, out_v,
        );
    }
    let sign = if tgt_frame == WindFrame::Geographic && tgt_params.lat_p_deg < 0.0_f64 {
        -1.0_f64
    } else {
        1.0_f64
    };
    let chunk = balanced_chunk_size(total, 512, 4_096);
    par_chunks_mut_2(
        out_u,
        out_v,
        chunk,
        should_parallelize(total),
        |start, du_c, dv_c| {
            for i in 0..du_c.len() {
                du_c[i] = T::from_f64(sign * u_comp[start + i]);
                dv_c[i] = T::from_f64(sign * v_comp[start + i]);
            }
        },
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legendre::eval_legendre_on_mus;
    use crate::SpectralPlan;

    #[test]
    fn coordinate_invertibility_and_standard_identity() {
        let params_std = SchmidtParams::standard();
        for &lat in &[-85.0_f64, -40.0, 0.0, 45.0, 88.5] {
            for &lon in &[0.0_f64, 37.5, 180.0, 312.25] {
                let p1 = schmidt_to_geographic_point(
                    lon.to_radians(),
                    lat.to_radians().sin(),
                    &params_std,
                );
                assert!((p1.lon_rad.to_degrees() - lon).abs() < 1e-13);
                assert!((p1.lat_rad.to_degrees() - lat).abs() < 1e-13);
                assert!((p1.map_factor - 1.0).abs() < 1e-14);
                assert!((p1.cos_alpha - 1.0).abs() < 1e-14);
                assert!(p1.sin_alpha.abs() < 1e-14);
            }
        }

        let params = SchmidtParams::new(2.4, 2.0, 46.0).unwrap();
        for &lat_c in &[-82.3_f64, -35.0, 0.0, 27.5, 65.0, 89.1] {
            for &lon_c in &[0.0_f64, 19.3, 123.4, 250.0, 355.7] {
                let geo = schmidt_to_geographic_point(
                    lon_c.to_radians(),
                    lat_c.to_radians().sin(),
                    &params,
                );
                let back = geographic_to_schmidt_point(geo.lon_rad, geo.lat_rad, &params);
                let dlon = wrap_angle_deg_signed(back.lon_rad.to_degrees() - lon_c);
                let dlat = back.lat_rad.to_degrees() - lat_c;
                assert!(dlon.abs() < 1e-11, "dlon={dlon}");
                assert!(dlat.abs() < 1e-12, "dlat={dlat}");
                assert!((geo.map_factor - back.map_factor).abs() < 1e-12);
                assert!(
                    (geo.cos_alpha * geo.cos_alpha + geo.sin_alpha * geo.sin_alpha - 1.0).abs()
                        < 1e-14
                );
                assert!((geo.cos_alpha - back.cos_alpha).abs() < 1e-12);
                assert!((geo.sin_alpha - back.sin_alpha).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn map_factor_area_integral_and_axisymmetric_match() {
        let grid = GaussianGridSpec::regular(64, 128).unwrap();
        let quad = sugaw(grid.nlat).unwrap();
        let params = SchmidtParams::new(2.4, 2.0, 46.0).unwrap();
        let coords = schmidt_grid_coordinates_with_quad(&grid, &quad, &params).unwrap();

        // Area integral: (1 / 4pi) \int M^{-2} dOmega' == 1.0
        let mut area_norm = 0.0_f64;
        let mut off = 0_usize;
        for (jgl, &nlon) in grid.nloen.iter().enumerate() {
            let m_ring = coords.map_factor[off];
            area_norm += quad.weights[jgl] / (m_ring * m_ring);
            off += nlon;
        }
        assert!((area_norm - 1.0_f64).abs() < 1e-14, "area_norm={area_norm}");

        // Axisymmetric lat_p = 90 matches stretched_map_factor_per_lat bit-for-bit.
        let params_ax = SchmidtParams::new(2.4, 0.0, 90.0).unwrap();
        let gm_sch = schmidt_map_factor_per_lat(&quad, &params_ax).unwrap();
        let gm_old = stretched_map_factor_per_lat(&quad, 2.4).unwrap();
        for (a, b) in gm_sch.iter().zip(&gm_old) {
            assert!((a - b).abs() < 1e-15);
        }
    }

    #[test]
    fn wigner_rotation_preserves_spherical_harmonics() {
        let grid = GaussianGridSpec::regular(32, 64).unwrap();
        let trunc = 15_usize;
        let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
        let nspec2 = plan.geometry.nspec2;

        // Synthesize a smooth geographic field of degree <= 10 on F32.
        let mut spec_geo = vec![0.0_f64; nspec2];
        let mut off = 0_usize;
        for m in 0..=trunc {
            for n in m..=trunc {
                if n <= 10 {
                    spec_geo[off] = ((m + 1) as f64) * 0.1 / ((n + 1) as f64);
                    if m > 0 {
                        spec_geo[off + 1] = -((n - m + 1) as f64) * 0.07 / ((n + 1) as f64);
                    }
                }
                off += 2;
            }
        }

        let p2 = SchmidtParams::new(1.0, 2.0, 46.0).unwrap();
        let r2 = p2.rot_geo_to_tilt();
        let mut spec_tilt = vec![0.0_f64; nspec2];
        wigner_rotate_spectral(&spec_geo, 1, trunc, &r2, &mut spec_tilt).unwrap();

        // Evaluate `spec_tilt` on tilted F32 and compare against `spec_geo` evaluated at geographic coords.
        let field_tilt = plan.synthesis(&spec_tilt, 1).unwrap();
        let coords = schmidt_grid_coordinates(&grid, &p2).unwrap();
        let lon_geo_rad: Vec<f64> = coords.lon_geo_deg.iter().map(|d| d.to_radians()).collect();
        let mu_geo: Vec<f64> = coords
            .lat_geo_deg
            .iter()
            .map(|d| d.to_radians().sin())
            .collect();
        let mut field_geo_ref = vec![0.0_f64; grid.npoints];
        eval_scalar_at_points_into(
            &spec_geo,
            1,
            trunc,
            &lon_geo_rad,
            &mu_geo,
            &mut field_geo_ref,
        )
        .unwrap();

        let max_err = field_tilt
            .iter()
            .zip(&field_geo_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-13, "Wigner-D max_err={max_err}");
    }

    #[test]
    fn three_term_legendre_matches_supol() {
        let mus = [-0.99_f64, -0.5, 0.0, 0.42, 0.99];
        let trunc = 31_usize;
        let blocks = eval_legendre_on_mus(&mus, trunc, trunc);
        let tbl = RecurrenceTables::build(trunc, trunc);

        for (row, &mu) in mus.iter().enumerate() {
            let sin_th = (1.0_f64 - mu * mu).sqrt();
            let mut pmm = 1.0_f64;
            for m in 0..=trunc {
                if m > 0 {
                    pmm *= tbl.sector_fac[m] * sin_th;
                }
                assert!((pmm - blocks[m][(row, 0)]).abs() < 1e-13);
                if m < trunc {
                    let p1 = ((2 * m + 3) as f64).sqrt() * mu * pmm;
                    assert!((p1 - blocks[m][(row, 1)]).abs() < 1e-13);
                    let mut p_prev = pmm;
                    let mut p_curr = p1;
                    for (idx_n, &(a_nm, b_nm)) in tbl.ab_by_m[m].iter().enumerate() {
                        let p_next = a_nm * mu * p_curr - b_nm * p_prev;
                        assert!(
                            (p_next - blocks[m][(row, idx_n + 2)]).abs() < 1e-12,
                            "m={m} n={} err={}",
                            m + idx_n + 2,
                            (p_next - blocks[m][(row, idx_n + 2)]).abs()
                        );
                        p_prev = p_curr;
                        p_curr = p_next;
                    }
                }
            }
        }
    }

    #[test]
    fn scalar_and_vector_roundtrip_tilted_stretched() {
        let g1 = GaussianGridSpec::regular(32, 64).unwrap();
        let g2 = GaussianGridSpec::regular(64, 128).unwrap();
        let p1 = SchmidtParams::standard();
        let p2 = SchmidtParams::new(2.4, 2.0, 46.0).unwrap();

        let p1_plan = SpectralPlan::build(g1.clone(), 31).unwrap();
        let nspec2_1 = p1_plan.geometry.nspec2;
        let mut spec_low = vec![0.0_f64; nspec2_1];
        // Degree <= 6 geographic harmonic field.
        let mut off = 0_usize;
        for m in 0..=31 {
            for n in m..=31 {
                if n <= 6 {
                    spec_low[off] = 280.0 * if n == 0 { 1.0 } else { 0.01 / (n as f64) };
                    if m > 0 {
                        spec_low[off + 1] = -0.5 / ((n + 1) as f64);
                    }
                }
                off += 2;
            }
        }
        let field_g1 = p1_plan.synthesis(&spec_low, 1).unwrap();
        let mut field_g2 = vec![0.0_f64; g2.npoints];
        let mut field_back = vec![0.0_f64; g1.npoints];

        schmidt_spectral_regrid_into(&field_g1, 1, &g1, &p1, &g2, &p2, 31, &mut field_g2).unwrap();
        schmidt_spectral_regrid_into(&field_g2, 1, &g2, &p2, &g1, &p1, 63, &mut field_back)
            .unwrap();

        let max_err = field_g1
            .iter()
            .zip(&field_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale = field_g1.iter().map(|a| a.abs()).fold(1.0_f64, f64::max);
        assert!(
            max_err / scale < 1e-12,
            "scalar roundtrip max_err={max_err}, rel={}",
            max_err / scale
        );

        // Vector roundtrip with both rotational and divergent modes up to degree 6.
        let mut vor_low = vec![0.0_f64; nspec2_1];
        let mut div_low = vec![0.0_f64; nspec2_1];
        let mut off = 0_usize;
        for m in 0..=31 {
            for n in m..=31 {
                if (1..=6).contains(&n) {
                    vor_low[off] = 1e-5 / (n as f64);
                    div_low[off] = -0.4e-5 / (n as f64);
                    if m > 0 {
                        vor_low[off + 1] = 0.7e-5 / (n as f64);
                        div_low[off + 1] = 0.3e-5 / (n as f64);
                    }
                }
                off += 2;
            }
        }
        let uv_g1 = p1_plan.vordiv_synthesis(&vor_low, &div_low, 1).unwrap();
        let (u_g1, v_g1) = (&uv_g1[..g1.npoints], &uv_g1[g1.npoints..]);
        let mut u_g2 = vec![0.0_f64; g2.npoints];
        let mut v_g2 = vec![0.0_f64; g2.npoints];
        let mut u_back = vec![0.0_f64; g1.npoints];
        let mut v_back = vec![0.0_f64; g1.npoints];

        schmidt_spectral_regrid_vector_into(
            u_g1,
            v_g1,
            1,
            &g1,
            &p1,
            &g2,
            &p2,
            31,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut u_g2,
            &mut v_g2,
        )
        .unwrap();
        schmidt_spectral_regrid_vector_into(
            &u_g2,
            &v_g2,
            1,
            &g2,
            &p2,
            &g1,
            &p1,
            63,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut u_back,
            &mut v_back,
        )
        .unwrap();

        let err_u = u_g1
            .iter()
            .zip(&u_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let err_v = v_g1
            .iter()
            .zip(&v_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_wind = u_g1
            .iter()
            .chain(v_g1.iter())
            .map(|x| x.abs())
            .fold(1.0_f64, f64::max);
        assert!(
            err_u / max_wind < 1e-12 && err_v / max_wind < 1e-12,
            "vector roundtrip err_u={err_u}, err_v={err_v}, rel_u={}, rel_v={}",
            err_u / max_wind,
            err_v / max_wind
        );
    }

    #[test]
    fn wigner_rotation_accurate_at_t159() {
        let trunc = 159_usize;
        let nspec2 = nspec2_for_truncation(trunc).unwrap();
        let mut spec = vec![0.0_f64; nspec2];
        // Put O(1) energy at low and high degrees (n=1, n=50, n=159)
        spec[2] = 4.0; // m=0, n=1
        spec[2 * 159] = 0.25; // m=0, n=159
        let p2 = SchmidtParams::new(1.0, 2.0, 46.0).unwrap();
        let q = p2.rot_geo_to_tilt();
        let q_inv = mat3_transpose(&q);
        let mut rot = vec![0.0_f64; nspec2];
        let mut back = vec![0.0_f64; nspec2];
        wigner_rotate_spectral(&spec, 1, trunc, &q, &mut rot).unwrap();
        wigner_rotate_spectral(&rot, 1, trunc, &q_inv, &mut back).unwrap();
        let max_err = spec
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-12,
            "T159 Wigner roundtrip max_err={max_err:.3e}"
        );
    }

    #[test]
    fn f160_scalar_and_vector_roundtrip_tilted_stretched() {
        let g1 = GaussianGridSpec::regular(320, 640).unwrap();
        let g2 = GaussianGridSpec::regular(320, 640).unwrap();
        let p1 = SchmidtParams::standard();
        let p2 = SchmidtParams::new(2.4, 2.0, 46.0).unwrap();
        let p1_plan = global_spectral_cache()
            .get_or_build(g1.clone(), 159)
            .unwrap();
        let nspec2 = p1_plan.geometry.nspec2;

        // Smooth band-limited scalar up to degree 12
        let mut spec = vec![0.0_f64; nspec2];
        let mut off = 0_usize;
        for m in 0..=159 {
            for n in m..=159 {
                if n <= 12 {
                    spec[off] = 1.5 / (1.0 + n as f64);
                    if m > 0 {
                        spec[off + 1] = -0.8 / (1.0 + n as f64);
                    }
                }
                off += 2;
            }
        }
        let f_g1 = p1_plan.synthesis(&spec, 1).unwrap();
        let mut f_g2 = vec![0.0_f64; g2.npoints];
        let mut f_back = vec![0.0_f64; g1.npoints];
        schmidt_spectral_regrid_into(&f_g1, 1, &g1, &p1, &g2, &p2, 159, &mut f_g2).unwrap();
        schmidt_spectral_regrid_into(&f_g2, 1, &g2, &p2, &g1, &p1, 159, &mut f_back).unwrap();
        let err_s = f_g1
            .iter()
            .zip(&f_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale_s = f_g1.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
        assert!(
            err_s / scale_s < 1e-12,
            "F160 scalar roundtrip rel={:.3e}",
            err_s / scale_s
        );

        // Band-limited vector wind up to degree 12
        let mut vor = vec![0.0_f64; nspec2];
        let mut div = vec![0.0_f64; nspec2];
        let mut off_v = 0_usize;
        for m in 0..=159 {
            for n in m..=159 {
                if (1..=12).contains(&n) {
                    vor[off_v] = 1e-5 / (n as f64);
                    div[off_v] = -0.5e-5 / (n as f64);
                    if m > 0 {
                        vor[off_v + 1] = 0.6e-5 / (n as f64);
                        div[off_v + 1] = 0.3e-5 / (n as f64);
                    }
                }
                off_v += 2;
            }
        }
        let uv_g1 = p1_plan.vordiv_synthesis(&vor, &div, 1).unwrap();
        let (u_g1, v_g1) = (&uv_g1[..g1.npoints], &uv_g1[g1.npoints..]);
        let mut u_g2 = vec![0.0_f64; g2.npoints];
        let mut v_g2 = vec![0.0_f64; g2.npoints];
        let mut u_back = vec![0.0_f64; g1.npoints];
        let mut v_back = vec![0.0_f64; g1.npoints];
        schmidt_spectral_regrid_vector_into(
            u_g1,
            v_g1,
            1,
            &g1,
            &p1,
            &g2,
            &p2,
            159,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut u_g2,
            &mut v_g2,
        )
        .unwrap();
        schmidt_spectral_regrid_vector_into(
            &u_g2,
            &v_g2,
            1,
            &g2,
            &p2,
            &g1,
            &p1,
            159,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut u_back,
            &mut v_back,
        )
        .unwrap();
        let err_u = u_g1
            .iter()
            .zip(&u_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let err_v = v_g1
            .iter()
            .zip(&v_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale_uv = u_g1
            .iter()
            .chain(v_g1.iter())
            .map(|x| x.abs())
            .fold(1.0_f64, f64::max);
        assert!(
            err_u / scale_uv < 1e-11 && err_v / scale_uv < 1e-11,
            "F160 vector roundtrip rel_u={:.3e}, rel_v={:.3e}",
            err_u / scale_uv,
            err_v / scale_uv
        );
    }

    #[test]
    fn south_pole_minus_90_coordinates_and_regrid_match_limit() {
        for &c in &[1.0_f64, 2.4_f64] {
            for &lon_p in &[0.0_f64, 37.5_f64, 180.0_f64] {
                let p_exact = SchmidtParams::new(c, lon_p, -90.0).unwrap();
                let p_lim = SchmidtParams::new(c, lon_p, -89.99999).unwrap();

                for &lat in &[-65.0_f64, 0.0, 50.0] {
                    for &lon in &[0.0_f64, 42.0, 215.5] {
                        let geo = schmidt_to_geographic_point(
                            lon.to_radians(),
                            lat.to_radians().sin(),
                            &p_exact,
                        );
                        let back = geographic_to_schmidt_point(geo.lon_rad, geo.lat_rad, &p_exact);
                        let dlon = wrap_angle_deg_signed((back.lon_rad.to_degrees()) - lon).abs();
                        let dmu = (back.mu - lat.to_radians().sin()).abs();
                        assert!(
                            dlon < 1e-12 && dmu < 1e-13,
                            "c={c}, lon_p={lon_p}: dlon={dlon}, dmu={dmu}"
                        );

                        let geo_lim = schmidt_to_geographic_point(
                            lon.to_radians(),
                            lat.to_radians().sin(),
                            &p_lim,
                        );
                        let diff_lon = wrap_angle_deg_signed(
                            geo.lon_rad.to_degrees() - geo_lim.lon_rad.to_degrees(),
                        )
                        .abs();
                        let diff_lat = (geo.lat_rad - geo_lim.lat_rad).abs();
                        assert!(
                            diff_lon < 1e-3 && diff_lat < 1e-4,
                            "limit jump at c={c}, lon_p={lon_p}: diff_lon={diff_lon}, diff_lat={diff_lat}"
                        );
                    }
                }
            }
        }

        // Verify beta == pi Wigner-D + F16 -> F32 scalar and vector parity against lat_p = -89.99999
        let g1 = GaussianGridSpec::regular(32, 64).unwrap();
        let g2 = GaussianGridSpec::regular(64, 128).unwrap();
        let p1 = SchmidtParams::standard();
        let p_sp = SchmidtParams::new(2.4, 37.5, -90.0).unwrap();
        let p_lim = SchmidtParams::new(2.4, 37.5, -89.9999999).unwrap();

        let p1_plan = global_spectral_cache()
            .get_or_build(g1.clone(), 31)
            .unwrap();
        let nspec2 = p1_plan.geometry.nspec2;
        let mut spec = vec![0.0_f64; nspec2];
        let mut vor = vec![0.0_f64; nspec2];
        let mut div = vec![0.0_f64; nspec2];
        let mut off = 0_usize;
        for m in 0..=31 {
            for n in m..=31 {
                if n <= 4 {
                    spec[off] = 1.0 / (1.0 + n as f64);
                    if n >= 1 {
                        vor[off] = 1e-5 / (n as f64);
                        div[off] = -0.5e-5 / (n as f64);
                    }
                    if m > 0 {
                        spec[off + 1] = 0.7 / (1.0 + n as f64);
                        vor[off + 1] = 0.6e-5 / (n as f64);
                        div[off + 1] = 0.4e-5 / (n as f64);
                    }
                }
                off += 2;
            }
        }
        let s1 = p1_plan.synthesis(&spec, 1).unwrap();
        let mut s_sp = vec![0.0_f64; g2.npoints];
        let mut s_lim = vec![0.0_f64; g2.npoints];
        let mut s_back = vec![0.0_f64; g1.npoints];
        schmidt_spectral_regrid_into(&s1, 1, &g1, &p1, &g2, &p_sp, 31, &mut s_sp).unwrap();
        schmidt_spectral_regrid_into(&s1, 1, &g1, &p1, &g2, &p_lim, 31, &mut s_lim).unwrap();
        schmidt_spectral_regrid_into(&s_sp, 1, &g2, &p_sp, &g1, &p1, 63, &mut s_back).unwrap();
        let diff_s = s_sp
            .iter()
            .zip(&s_lim)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let rt_s = s1
            .iter()
            .zip(&s_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff_s < 1e-5, "beta==pi scalar jump diff_s={diff_s}");
        assert!(rt_s < 1e-12, "lat_p=-90 scalar roundtrip rt_s={rt_s}");

        let uv1 = p1_plan.vordiv_synthesis(&vor, &div, 1).unwrap();
        let (u1, v1) = (&uv1[..g1.npoints], &uv1[g1.npoints..]);
        let mut u_sp = vec![0.0_f64; g2.npoints];
        let mut v_sp = vec![0.0_f64; g2.npoints];
        let mut u_lim = vec![0.0_f64; g2.npoints];
        let mut v_lim = vec![0.0_f64; g2.npoints];
        let mut u_back = vec![0.0_f64; g1.npoints];
        let mut v_back = vec![0.0_f64; g1.npoints];
        schmidt_spectral_regrid_vector_into(
            u1,
            v1,
            1,
            &g1,
            &p1,
            &g2,
            &p_sp,
            31,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut u_sp,
            &mut v_sp,
        )
        .unwrap();
        schmidt_spectral_regrid_vector_into(
            u1,
            v1,
            1,
            &g1,
            &p1,
            &g2,
            &p_lim,
            31,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut u_lim,
            &mut v_lim,
        )
        .unwrap();
        schmidt_spectral_regrid_vector_into(
            &u_sp,
            &v_sp,
            1,
            &g2,
            &p_sp,
            &g1,
            &p1,
            63,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut u_back,
            &mut v_back,
        )
        .unwrap();
        let diff_u = u_sp
            .iter()
            .zip(&u_lim)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let diff_v = v_sp
            .iter()
            .zip(&v_lim)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let rt_u = u1
            .iter()
            .zip(&u_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let rt_v = v1
            .iter()
            .zip(&v_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff_u < 1e-4 && diff_v < 1e-4,
            "beta==pi vector jump diff_u={diff_u}, diff_v={diff_v}"
        );
        assert!(
            rt_u < 1e-11 && rt_v < 1e-11,
            "lat_p=-90 vector roundtrip rt_u={rt_u}, rt_v={rt_v}"
        );
    }

    #[test]
    fn trunc_zero_pole_hit_vector_regrid_does_not_panic() {
        let g1 = GaussianGridSpec::regular(32, 64).unwrap();
        let g2 = GaussianGridSpec::regular(8, 16).unwrap();
        let q2 = sugaw(g2.nlat).unwrap();
        let p2 = SchmidtParams::standard();
        let p1 = SchmidtParams::new(2.4, 0.0, q2.latitudes_deg[0]).unwrap();
        let u_in = vec![5.0_f64; g1.npoints];
        let v_in = vec![-3.0_f64; g1.npoints];
        let mut u_out = vec![123.0_f64; g2.npoints];
        let mut v_out = vec![456.0_f64; g2.npoints];
        schmidt_spectral_regrid_vector_into(
            &u_in,
            &v_in,
            1,
            &g1,
            &p1,
            &g2,
            &p2,
            0,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut u_out,
            &mut v_out,
        )
        .unwrap();
        assert!(u_out.iter().chain(v_out.iter()).all(|&x| x == 0.0_f64));
    }

    #[test]
    fn schmidt_point_tile_invariance() {
        let g1 = GaussianGridSpec::regular(16, 32).unwrap();
        let g2 = GaussianGridSpec::regular(24, 48).unwrap();
        let p1 = SchmidtParams::new(1.8, 25.0, 62.0).unwrap();
        let p2 = SchmidtParams::new(1.3, -40.0, 75.0).unwrap();
        let trunc = 11_usize;
        let nfld = 2_usize;
        let mut s_in = vec![0.0_f64; nfld * g1.npoints];
        let mut u_in = vec![0.0_f64; nfld * g1.npoints];
        let mut v_in = vec![0.0_f64; nfld * g1.npoints];
        for (i, ((s, u), v)) in s_in
            .iter_mut()
            .zip(u_in.iter_mut())
            .zip(v_in.iter_mut())
            .enumerate()
        {
            let x = (i as f64) * 0.07;
            *s = 280.0 + 10.0 * x.sin() + 3.0 * (2.0 * x).cos();
            *u = 6.0 * x.cos();
            *v = -4.0 * x.sin();
        }

        let run_with_tile = |tile: usize| {
            crate::with_runtime_config(
                |cfg| {
                    cfg.schmidt_tier3_max_trunc = 0;
                    cfg.schmidt_point_tile = tile;
                },
                || {
                    let mut s_out = vec![0.0_f64; nfld * g2.npoints];
                    let mut u_out = vec![0.0_f64; nfld * g2.npoints];
                    let mut v_out = vec![0.0_f64; nfld * g2.npoints];
                    schmidt_spectral_regrid_into(
                        &s_in, nfld, &g1, &p1, &g2, &p2, trunc, &mut s_out,
                    )
                    .unwrap();
                    schmidt_spectral_regrid_vector_into(
                        &u_in,
                        &v_in,
                        nfld,
                        &g1,
                        &p1,
                        &g2,
                        &p2,
                        trunc,
                        WindFrame::Geographic,
                        WindFrame::Geographic,
                        &mut u_out,
                        &mut v_out,
                    )
                    .unwrap();
                    (s_out, u_out, v_out)
                },
            )
        };

        let (s_ref, u_ref, v_ref) = run_with_tile(16);
        for &tile in &[4_usize, 20, 32] {
            let (s_got, u_got, v_got) = run_with_tile(tile);
            let max_diff = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f64, f64::max)
            };
            assert!(max_diff(&s_got, &s_ref) < 1e-13, "scalar tile={tile}");
            assert!(max_diff(&u_got, &u_ref) < 1e-13, "u tile={tile}");
            assert!(max_diff(&v_got, &v_ref) < 1e-13, "v tile={tile}");
        }
    }

    #[test]
    fn schmidt_chunked_regrid_respects_runtime_config_parity() {
        let g1 = GaussianGridSpec::regular(16, 32).unwrap();
        let g2 = GaussianGridSpec::regular(24, 48).unwrap();
        let p_std = SchmidtParams::standard();
        let p_same_pole = SchmidtParams::new(1.7, 0.0, 90.0).unwrap();
        let p_tilt = SchmidtParams::new(2.0, 15.0, 55.0).unwrap();
        let trunc = 11_usize;
        let nfld = 7_usize;
        let s_in: Vec<f64> = (0..nfld * g1.npoints)
            .map(|i| 285.0 + 4.0 * ((i as f64) * 0.05).sin())
            .collect();
        let u_in: Vec<f64> = (0..nfld * g1.npoints)
            .map(|i| 8.0 * ((i as f64) * 0.07).cos())
            .collect();
        let v_in: Vec<f64> = (0..nfld * g1.npoints)
            .map(|i| -5.0 * ((i as f64) * 0.09).sin())
            .collect();

        let run_case = |max_chunk: usize, scratch_bytes: usize| {
            crate::with_runtime_config(
                |cfg| {
                    cfg.max_fields_per_chunk = max_chunk;
                    cfg.fourier_scratch_bytes = scratch_bytes;
                },
                || {
                    let mut synth_out = vec![0.0_f64; nfld * g1.npoints];
                    let nspec2 = nspec2_for_truncation(trunc).unwrap();
                    let mut spec_out = vec![0.0_f64; nfld * nspec2];
                    schmidt_spectral_fit_into(&s_in, nfld, &g1, trunc, &p_tilt, 1, &mut spec_out)
                        .unwrap();
                    schmidt_spectral_synthesis_into(
                        &spec_out,
                        nfld,
                        &g1,
                        trunc,
                        &p_tilt,
                        1,
                        &mut synth_out,
                    )
                    .unwrap();

                    let mut t1_s = vec![0.0_f64; nfld * g2.npoints];
                    let mut t2_s = vec![0.0_f64; nfld * g2.npoints];
                    let mut t3_s = vec![0.0_f64; nfld * g2.npoints];
                    schmidt_spectral_regrid_into(
                        &s_in,
                        nfld,
                        &g1,
                        &p_std,
                        &g2,
                        &p_same_pole,
                        trunc,
                        &mut t1_s,
                    )
                    .unwrap();
                    schmidt_spectral_regrid_into(
                        &s_in, nfld, &g1, &p_std, &g2, &p_tilt, trunc, &mut t2_s,
                    )
                    .unwrap();
                    schmidt_spectral_regrid_into(
                        &s_in,
                        nfld,
                        &g1,
                        &p_tilt,
                        &g2,
                        &p_same_pole,
                        trunc,
                        &mut t3_s,
                    )
                    .unwrap();

                    let mut t2_u = vec![0.0_f64; nfld * g2.npoints];
                    let mut t2_v = vec![0.0_f64; nfld * g2.npoints];
                    let mut t3_u = vec![0.0_f64; nfld * g2.npoints];
                    let mut t3_v = vec![0.0_f64; nfld * g2.npoints];
                    schmidt_spectral_regrid_vector_into(
                        &u_in,
                        &v_in,
                        nfld,
                        &g1,
                        &p_std,
                        &g2,
                        &p_tilt,
                        trunc,
                        WindFrame::Geographic,
                        WindFrame::Geographic,
                        &mut t2_u,
                        &mut t2_v,
                    )
                    .unwrap();
                    schmidt_spectral_regrid_vector_into(
                        &u_in,
                        &v_in,
                        nfld,
                        &g1,
                        &p_tilt,
                        &g2,
                        &p_same_pole,
                        trunc,
                        WindFrame::Geographic,
                        WindFrame::Geographic,
                        &mut t3_u,
                        &mut t3_v,
                    )
                    .unwrap();
                    (synth_out, t1_s, t2_s, t3_s, t2_u, t2_v, t3_u, t3_v)
                },
            )
        };

        let ref_res = run_case(32, 256 * 1024 * 1024);
        let chk_res = run_case(2, 1024);
        let max_diff = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max)
        };
        assert!(max_diff(&ref_res.0, &chk_res.0) < 1e-12);
        assert!(max_diff(&ref_res.1, &chk_res.1) < 1e-12);
        assert!(max_diff(&ref_res.2, &chk_res.2) < 1e-12);
        assert!(max_diff(&ref_res.3, &chk_res.3) < 1e-12);
        assert!(max_diff(&ref_res.4, &chk_res.4) < 1e-12);
        assert!(max_diff(&ref_res.5, &chk_res.5) < 1e-12);
        assert!(max_diff(&ref_res.6, &chk_res.6) < 1e-12);
        assert!(max_diff(&ref_res.7, &chk_res.7) < 1e-12);
    }

    #[test]
    fn computational_src_frame_south_hemisphere_pole_no_sign_flip() {
        let g_src = GaussianGridSpec::regular(64, 128).unwrap();
        let g_tgt = GaussianGridSpec::regular(32, 64).unwrap();
        let p_src_plan = global_spectral_cache()
            .get_or_build(g_src.clone(), 63)
            .unwrap();
        let nspec2_src = p_src_plan.geometry.nspec2;
        let mut vor_src = vec![0.0_f64; nspec2_src];
        let mut div_src = vec![0.0_f64; nspec2_src];
        let mut off = 0_usize;
        for m in 0..=63 {
            for n in m..=63 {
                if (1..=2).contains(&n) {
                    vor_src[off] = 1.0e-5 / (n as f64);
                    div_src[off] = -0.4e-5 / (n as f64);
                    if m > 0 {
                        vor_src[off + 1] = 0.7e-5 / (n as f64);
                        div_src[off + 1] = 0.3e-5 / (n as f64);
                    }
                }
                off += 2;
            }
        }

        let p_std = SchmidtParams::standard();
        let std_uv = p_src_plan.vordiv_synthesis(&vor_src, &div_src, 1).unwrap();
        let (u_std_src, v_std_src) = (&std_uv[..g_src.npoints], &std_uv[g_src.npoints..]);

        let p_tgt_plan = global_spectral_cache()
            .get_or_build(g_tgt.clone(), 31)
            .unwrap();
        let mut vor_tgt = vec![0.0_f64; p_tgt_plan.geometry.nspec2];
        let mut div_tgt = vec![0.0_f64; p_tgt_plan.geometry.nspec2];
        let mut off_t = 0_usize;
        for m in 0..=31 {
            for n in m..=31 {
                if (1..=2).contains(&n) {
                    vor_tgt[off_t] = 1.0e-5 / (n as f64);
                    div_tgt[off_t] = -0.4e-5 / (n as f64);
                    if m > 0 {
                        vor_tgt[off_t + 1] = 0.7e-5 / (n as f64);
                        div_tgt[off_t + 1] = 0.3e-5 / (n as f64);
                    }
                }
                off_t += 2;
            }
        }
        let tgt_uv = p_tgt_plan.vordiv_synthesis(&vor_tgt, &div_tgt, 1).unwrap();
        let (u_tgt_ref, v_tgt_ref) = (&tgt_uv[..g_tgt.npoints], &tgt_uv[g_tgt.npoints..]);

        for &(c, lon_p, lat_p) in &[
            (2.4_f64, 15.0_f64, -46.0_f64),
            (1.0_f64, 0.0_f64, -90.0_f64),
            (2.4_f64, 37.5_f64, -90.0_f64),
        ] {
            let p_south = SchmidtParams::new(c, lon_p, lat_p).unwrap();

            // Obtain exact geographic and computational winds on g_src under `p_south`.
            let mut u_south_geo = vec![0.0_f64; g_src.npoints];
            let mut v_south_geo = vec![0.0_f64; g_src.npoints];
            schmidt_spectral_regrid_vector_into(
                u_std_src,
                v_std_src,
                1,
                &g_src,
                &p_std,
                &g_src,
                &p_south,
                63,
                WindFrame::Geographic,
                WindFrame::Geographic,
                &mut u_south_geo,
                &mut v_south_geo,
            )
            .unwrap();

            let mut u_south_comp = vec![0.0_f64; g_src.npoints];
            let mut v_south_comp = vec![0.0_f64; g_src.npoints];
            let rot = schmidt_grid_rotation_factors_with_quad(
                &g_src,
                &p_src_plan.quadrature,
                &p_south,
                false,
            )
            .unwrap();
            schmidt_rotate_winds_into(
                &u_south_geo,
                &v_south_geo,
                1,
                &rot.cos_alpha,
                &rot.sin_alpha,
                None,
                false,
                false,
                &mut u_south_comp,
                &mut v_south_comp,
            )
            .unwrap();

            // Regrid computational -> geographic on g_tgt (Tier 3 / Tier 2) and on g_src (Tier 0).
            let mut u_out = vec![0.0_f64; g_tgt.npoints];
            let mut v_out = vec![0.0_f64; g_tgt.npoints];
            schmidt_spectral_regrid_vector_into(
                &u_south_comp,
                &v_south_comp,
                1,
                &g_src,
                &p_south,
                &g_tgt,
                &p_std,
                63,
                WindFrame::Computational,
                WindFrame::Geographic,
                &mut u_out,
                &mut v_out,
            )
            .unwrap();

            let max_u = u_tgt_ref.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            let max_v = v_tgt_ref.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            let err_u = u_out
                .iter()
                .zip(u_tgt_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let err_v = v_out
                .iter()
                .zip(v_tgt_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                err_u / max_u < 1e-11 && err_v / max_v < 1e-11,
                "lat_p={lat_p} c={c}: rel_u={:.3e}, rel_v={:.3e}",
                err_u / max_u,
                err_v / max_v
            );

            // Also verify Tier 0 (same_config) and f32 non-fast-path copy (no spurious negation).
            let mut u_t0 = vec![0.0_f64; g_src.npoints];
            let mut v_t0 = vec![0.0_f64; g_src.npoints];
            schmidt_spectral_regrid_vector_into(
                &u_south_comp,
                &v_south_comp,
                1,
                &g_src,
                &p_south,
                &g_src,
                &p_south,
                63,
                WindFrame::Computational,
                WindFrame::Geographic,
                &mut u_t0,
                &mut v_t0,
            )
            .unwrap();
            let max_u_geo = u_south_geo.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            let max_v_geo = v_south_geo.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            let err_t0_u = u_t0
                .iter()
                .zip(&u_south_geo)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let err_t0_v = v_t0
                .iter()
                .zip(&v_south_geo)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                err_t0_u / max_u_geo < 1e-11 && err_t0_v / max_v_geo < 1e-11,
                "tier0 lat_p={lat_p} c={c}: rel_u={:.3e}, rel_v={:.3e}",
                err_t0_u / max_u_geo,
                err_t0_v / max_v_geo
            );

            let u_comp_f32: Vec<f32> = u_south_comp.iter().map(|&x| x as f32).collect();
            let v_comp_f32: Vec<f32> = v_south_comp.iter().map(|&x| x as f32).collect();
            let mut u_out_f32 = vec![0.0_f32; g_tgt.npoints];
            let mut v_out_f32 = vec![0.0_f32; g_tgt.npoints];
            schmidt_spectral_regrid_vector_into(
                &u_comp_f32,
                &v_comp_f32,
                1,
                &g_src,
                &p_south,
                &g_tgt,
                &p_std,
                63,
                WindFrame::Computational,
                WindFrame::Geographic,
                &mut u_out_f32,
                &mut v_out_f32,
            )
            .unwrap();
            let err_f32_u = u_out_f32
                .iter()
                .zip(u_tgt_ref)
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0.0_f64, f64::max);
            let err_f32_v = v_out_f32
                .iter()
                .zip(v_tgt_ref)
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(err_f32_u / max_u < 5e-5 && err_f32_v / max_v < 5e-5);
        }
    }

    #[test]
    fn tier3_point_eval_high_truncation_scaled_legendre_and_tile_invariance() {
        // Independent base-10^100 scaled Legendre reference up to `n = max_deg` for wavenumber `m`.
        const S10_UP: f64 = 1.0e100_f64;
        const S10_DN: f64 = 1.0e-100_f64;
        let norm10 = |v: &mut f64, e: &mut i32| {
            let a = v.abs();
            if a == 0.0_f64 || !a.is_finite() {
                return;
            }
            while v.abs() < S10_DN {
                *v *= S10_UP;
                *e -= 1;
            }
            while v.abs() >= S10_UP {
                *v *= S10_DN;
                *e += 1;
            }
        };
        let to_f64_10 = |mut v: f64, mut e: i32| -> f64 {
            if e <= -5 {
                return 0.0_f64;
            }
            while e < 0 {
                v *= S10_DN;
                e += 1;
            }
            while e > 0 {
                v *= S10_UP;
                e -= 1;
            }
            v
        };
        let ref_pnm_triplet = |mu: f64, m: usize, n_target: usize| -> (f64, f64, f64) {
            let sin_th = (1.0_f64 - mu * mu).max(0.0_f64).sqrt();
            let mut pmm = 1.0_f64;
            let mut emm = 0_i32;
            for k in 1..=m {
                let kf = k as f64;
                pmm *= ((2.0_f64 * kf + 1.0_f64) / (2.0_f64 * kf)).sqrt() * sin_th;
                norm10(&mut pmm, &mut emm);
            }
            let eps = |n: usize| -> f64 {
                let nf = n as f64;
                let mf = m as f64;
                ((nf * nf - mf * mf) / (4.0_f64 * nf * nf - 1.0_f64)).sqrt()
            };
            let mut p_prev = pmm;
            let mut e_prev = emm;
            let mut p_curr = ((2 * m + 3) as f64).sqrt() * mu * p_prev;
            let mut e_curr = e_prev;
            norm10(&mut p_curr, &mut e_curr);
            let mut p_nm1 = 0.0_f64;
            let mut p_n = 0.0_f64;
            let mut p_np1 = 0.0_f64;
            for n in (m + 2)..=(n_target + 1) {
                let e_n = eps(n);
                let e_nm1 = eps(n - 1);
                let a = 1.0_f64 / e_n;
                let b = e_nm1 / e_n;
                let (mut vn, mut en) = if e_curr == e_prev {
                    (a * mu * p_curr - b * p_prev, e_curr)
                } else if e_curr > e_prev {
                    let s = if e_curr - e_prev == 1 { S10_DN } else { 0.0 };
                    (a * mu * p_curr - b * (p_prev * s), e_curr)
                } else {
                    let s = if e_prev - e_curr == 1 { S10_DN } else { 0.0 };
                    (a * mu * (p_curr * s) - b * p_prev, e_prev)
                };
                norm10(&mut vn, &mut en);
                if n == n_target - 1 {
                    p_nm1 = to_f64_10(vn, en);
                } else if n == n_target {
                    p_n = to_f64_10(vn, en);
                } else if n == n_target + 1 {
                    p_np1 = to_f64_10(vn, en);
                }
                p_prev = p_curr;
                e_prev = e_curr;
                p_curr = vn;
                e_curr = en;
            }
            (p_nm1, p_n, p_np1)
        };

        let trunc = 2047_usize;
        let nspec2 = nspec2_for_truncation(trunc).unwrap();
        let mode_offset = |m_target: usize, n_target: usize| -> usize {
            let mut off = 0_usize;
            for m in 0..m_target {
                off += 2 * (trunc + 1 - m);
            }
            off + 2 * (n_target - m_target)
        };

        let lats_deg = [60.0_f64, 70.0_f64, 80.0_f64];
        let lons_deg = [17.0_f64, 83.0_f64, 211.0_f64];
        let mus: Vec<f64> = lats_deg.iter().map(|d| d.to_radians().sin()).collect();
        let lons: Vec<f64> = lons_deg.iter().map(|d| d.to_radians()).collect();

        for &(m_mode, cr, ci, vr, vi, dr, di) in &[
            (
                700_usize,
                1.25_f64,
                -0.75_f64,
                2.5e-5_f64,
                -1.3e-5_f64,
                -1.1e-5_f64,
                0.8e-5_f64,
            ),
            (
                355_usize,
                -0.9_f64,
                1.4_f64,
                -1.7e-5_f64,
                2.1e-5_f64,
                0.6e-5_f64,
                -1.4e-5_f64,
            ),
        ] {
            let n_mode = 2047_usize;
            let off = mode_offset(m_mode, n_mode);
            let mut scalar_spec = vec![0.0_f64; nspec2];
            scalar_spec[off] = cr;
            scalar_spec[off + 1] = ci;

            let mut vor_spec = vec![0.0_f64; nspec2];
            let mut div_spec = vec![0.0_f64; nspec2];
            vor_spec[off] = vr;
            vor_spec[off + 1] = vi;
            div_spec[off] = dr;
            div_spec[off + 1] = di;

            let mut s_out = vec![0.0_f64; lats_deg.len()];
            eval_scalar_at_points_into(&scalar_spec, 1, trunc, &lons, &mus, &mut s_out).unwrap();

            let mut u_out = vec![0.0_f64; lats_deg.len()];
            let mut v_out = vec![0.0_f64; lats_deg.len()];
            let p_std = SchmidtParams::standard();
            eval_vordiv_at_points_into(
                &vor_spec,
                &div_spec,
                1,
                trunc,
                &p_std,
                &lons,
                &mus,
                &lons,
                &lats_deg.iter().map(|d| d.to_radians()).collect::<Vec<_>>(),
                &p_std,
                WindFrame::Geographic,
                &mut u_out,
                &mut v_out,
            )
            .unwrap();

            let nf = n_mode as f64;
            let mf = m_mode as f64;
            let lap = -(RA * RA) / (nf * (nf + 1.0_f64));
            let eps_n = ((nf * nf - mf * mf) / (4.0_f64 * nf * nf - 1.0_f64)).sqrt();
            let np1 = nf + 1.0_f64;
            let eps_np1 = ((np1 * np1 - mf * mf) / (4.0_f64 * np1 * np1 - 1.0_f64)).sqrt();
            let (vhr, vhi) = (lap * vr, lap * vi);
            let (dhr, dhi) = (lap * dr, lap * di);

            for idx in 0..lats_deg.len() {
                let (p_nm1, p_n, p_np1) = ref_pnm_triplet(mus[idx], m_mode, n_mode);
                let (sm, cm) = (mf * lons[idx]).sin_cos();
                let s_ref = 2.0_f64 * (cr * cm - ci * sm) * p_n;
                let s_err = (s_out[idx] - s_ref).abs();
                let s_tol = 1e-11 * s_ref.abs().max(1e-300);
                assert!(
                    s_err <= s_tol,
                    "scalar mode (n={n_mode}, m={m_mode}) lat={}: got={}, ref={}, err={s_err:.3e}",
                    lats_deg[idx],
                    s_out[idx],
                    s_ref
                );

                // Analytical VDTUV wind at standard pole.
                let ur_sum = (-(nf + 1.0_f64) * eps_n * vhr) * p_nm1
                    + (-mf * dhi) * p_n
                    + (nf * eps_np1 * vhr) * p_np1;
                let ui_sum = (-(nf + 1.0_f64) * eps_n * vhi) * p_nm1
                    + (mf * dhr) * p_n
                    + (nf * eps_np1 * vhi) * p_np1;
                let vr_sum = ((nf + 1.0_f64) * eps_n * dhr) * p_nm1
                    + (-mf * vhi) * p_n
                    + (-nf * eps_np1 * dhr) * p_np1;
                let vi_sum = ((nf + 1.0_f64) * eps_n * dhi) * p_nm1
                    + (mf * vhr) * p_n
                    + (-nf * eps_np1 * dhi) * p_np1;
                let scale = 2.0_f64 / (RA * lats_deg[idx].to_radians().cos());
                let u_ref = scale * (ur_sum * cm - ui_sum * sm);
                let v_ref = scale * (vr_sum * cm - vi_sum * sm);
                assert!(
                    (u_out[idx] - u_ref).abs() <= 1e-11 * u_ref.abs().max(1e-300),
                    "u mode (n={n_mode}, m={m_mode}) lat={}: got={}, ref={}",
                    lats_deg[idx],
                    u_out[idx],
                    u_ref
                );
                assert!(
                    (v_out[idx] - v_ref).abs() <= 1e-11 * v_ref.abs().max(1e-300),
                    "v mode (n={n_mode}, m={m_mode}) lat={}: got={}, ref={}",
                    lats_deg[idx],
                    v_out[idx],
                    v_ref
                );
            }

            // Specifically assert turning-point modes are non-zero (were silently dropped before).
            if m_mode == 700 {
                assert!(s_out[1].abs() > 1e-2 && u_out[1].abs() > 1e-2 && v_out[1].abs() > 1e-2);
            }
            if m_mode == 355 {
                assert!(s_out[2].abs() > 1e-2 && u_out[2].abs() > 1e-2 && v_out[2].abs() > 1e-2);
            }

            // Tile invariance: evaluating lat=70° alone vs mixed with equatorial points in same tile.
            let mixed_lats = [0.0_f64, 5.0, 60.0, -3.0, 70.0, 12.0, 80.0, -25.0];
            let mixed_lons = [
                0.1_f64,
                1.2,
                17.0_f64.to_radians(),
                2.3,
                83.0_f64.to_radians(),
                0.7,
                211.0_f64.to_radians(),
                3.1,
            ];
            let mixed_mus: Vec<f64> = mixed_lats.iter().map(|d| d.to_radians().sin()).collect();
            let mixed_lats_rad: Vec<f64> = mixed_lats.iter().map(|d| d.to_radians()).collect();
            let mut s_mixed = vec![0.0_f64; mixed_lats.len()];
            let mut u_mixed = vec![0.0_f64; mixed_lats.len()];
            let mut v_mixed = vec![0.0_f64; mixed_lats.len()];
            eval_scalar_at_points_into(
                &scalar_spec,
                1,
                trunc,
                &mixed_lons,
                &mixed_mus,
                &mut s_mixed,
            )
            .unwrap();
            eval_vordiv_at_points_into(
                &vor_spec,
                &div_spec,
                1,
                trunc,
                &p_std,
                &mixed_lons,
                &mixed_mus,
                &mixed_lons,
                &mixed_lats_rad,
                &p_std,
                WindFrame::Geographic,
                &mut u_mixed,
                &mut v_mixed,
            )
            .unwrap();

            for &(orig_i, mix_i) in &[(0_usize, 2_usize), (1, 4), (2, 6)] {
                let mut s_single = [0.0_f64; 1];
                let mut u_single = [0.0_f64; 1];
                let mut v_single = [0.0_f64; 1];
                eval_scalar_at_points_into(
                    &scalar_spec,
                    1,
                    trunc,
                    &[lons[orig_i]],
                    &[mus[orig_i]],
                    &mut s_single,
                )
                .unwrap();
                eval_vordiv_at_points_into(
                    &vor_spec,
                    &div_spec,
                    1,
                    trunc,
                    &p_std,
                    &[lons[orig_i]],
                    &[mus[orig_i]],
                    &[lons[orig_i]],
                    &[lats_deg[orig_i].to_radians()],
                    &p_std,
                    WindFrame::Geographic,
                    &mut u_single,
                    &mut v_single,
                )
                .unwrap();
                assert_eq!(s_single[0], s_mixed[mix_i]);
                assert_eq!(u_single[0], u_mixed[mix_i]);
                assert_eq!(v_single[0], v_mixed[mix_i]);
                assert_eq!(s_single[0], s_out[orig_i]);
                assert_eq!(u_single[0], u_out[orig_i]);
                assert_eq!(v_single[0], v_out[orig_i]);
            }
        }
    }

    #[test]
    fn schmidt_nan_propagation_coord_bounds_and_nfld_zero_validation() {
        let params = SchmidtParams::new(2.0, 10.0, 45.0).unwrap();
        let params_unit = SchmidtParams::standard();

        // Point-level helpers must propagate NaN without turning it into 0.0 or +inf.
        assert!(schmidt_map_factor_at_mu_comp(f64::NAN, 2.0).is_nan());
        assert!(schmidt_map_factor_at_mu_comp(f64::NAN, 1.0).is_nan());
        let (mu_t, cos_t) = schmidt_unstretch_mu_and_cos(f64::NAN, 2.0);
        assert!(mu_t.is_nan() && cos_t.is_nan());
        let p_geo = schmidt_to_geographic_point(0.0, f64::NAN, &params);
        assert!(p_geo.map_factor.is_nan() && p_geo.lat_rad.is_nan());
        let p_comp = geographic_to_schmidt_point(0.0, f64::NAN, &params);
        assert!(p_comp.map_factor.is_nan() && p_comp.lat_rad.is_nan());
        assert!(schmidt_map_factor_at_geo_point(0.0, f64::NAN, &params).is_nan());
        assert!(schmidt_map_factor_at_geo_point(0.0, f64::NAN, &params_unit).is_nan());

        // Slice-level transforms must reject out-of-range lat & non-finite lon/lat even at rstret=1.0.
        for p in [&params, &params_unit] {
            assert!(schmidt_to_geographic(&[0.0], &[999.0], p).is_err());
            assert!(schmidt_to_geographic(&[f64::NAN], &[0.0], p).is_err());
            assert!(geographic_to_schmidt(&[0.0], &[-91.0], p).is_err());
            assert!(geographic_to_schmidt(&[f64::INFINITY], &[0.0], p).is_err());
            assert!(schmidt_map_factor_geo(&[0.0], &[95.0], p).is_err());
            assert!(schmidt_map_factor_geo(&[f64::NAN], &[0.0], p).is_err());
        }

        // schmidt_rotate_winds_into rejects non-positive/non-finite map_factor (even nfld == 0).
        let ca = [1.0, 1.0];
        let sa = [0.0, 0.0];
        for bad_mf in [
            [0.0, 1.0],
            [-1.0, 1.0],
            [f64::NAN, 1.0],
            [f64::INFINITY, 1.0],
        ] {
            let mut ou = Vec::<f64>::new();
            let mut ov = Vec::<f64>::new();
            assert!(schmidt_rotate_winds_into::<f64, f64>(
                &[],
                &[],
                0,
                &ca,
                &sa,
                Some(&bad_mf),
                false,
                true,
                &mut ou,
                &mut ov,
            )
            .is_err());
        }

        // nfld == 0 still validates truncation compatibility for regrid & regrid_vector.
        let g = GaussianGridSpec::regular(16, 32).unwrap();
        let mut out_s = Vec::<f64>::new();
        let mut out_u = Vec::<f64>::new();
        let mut out_v = Vec::<f64>::new();
        assert!(schmidt_spectral_regrid_into(
            &[],
            0,
            &g,
            &params_unit,
            &g,
            &params,
            99,
            &mut out_s
        )
        .is_err());
        assert!(schmidt_spectral_regrid_vector_into(
            &[],
            &[],
            0,
            &g,
            &params_unit,
            &g,
            &params,
            99,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut out_u,
            &mut out_v
        )
        .is_err());
    }

    #[test]
    fn schmidt_multichunk_tilted_scalar_and_vector_match_single_field_ref() {
        let _cfg_guard = crate::read_runtime_config_lock();
        let grid = GaussianGridSpec::regular(24, 48).unwrap();
        let npts = grid.npoints;
        let trunc = 15;

        // Tier 2: unstretched source -> tilted target (both cos_b > 0 and cos_b < 0).
        // nfld = 19 > RING_FIELD_CHUNK (16), and for vector total_f = 38 > WIGNER_FIELD_BLOCK (32).
        let src_t2 = SchmidtParams::standard();
        let tgt_north = SchmidtParams::new(1.0, 2.0, 46.5).unwrap();
        let tgt_south = SchmidtParams::new(1.0, 35.0, -45.0).unwrap();

        for tgt_params in [&tgt_north, &tgt_south] {
            let nfld_t2 = 19;
            let mut vals = vec![0.0_f64; nfld_t2 * npts];
            let mut u = vec![0.0_f64; nfld_t2 * npts];
            let mut v = vec![0.0_f64; nfld_t2 * npts];
            for f in 0..nfld_t2 {
                let phase = (f as f64) * 0.37;
                for i in 0..npts {
                    let x = (i as f64) * 0.019 + phase;
                    vals[f * npts + i] = x.sin() + 0.3 * (2.0 * x).cos();
                    u[f * npts + i] = (x * 1.1).sin();
                    v[f * npts + i] = (x * 0.9).cos();
                }
            }

            let mut out_batch = vec![0.0_f64; nfld_t2 * npts];
            schmidt_spectral_regrid_into(
                &vals,
                nfld_t2,
                &grid,
                &src_t2,
                &grid,
                tgt_params,
                trunc,
                &mut out_batch,
            )
            .unwrap();

            let mut out_u_batch = vec![0.0_f64; nfld_t2 * npts];
            let mut out_v_batch = vec![0.0_f64; nfld_t2 * npts];
            schmidt_spectral_regrid_vector_into(
                &u,
                &v,
                nfld_t2,
                &grid,
                &src_t2,
                &grid,
                tgt_params,
                trunc,
                WindFrame::Geographic,
                WindFrame::Geographic,
                &mut out_u_batch,
                &mut out_v_batch,
            )
            .unwrap();

            let mut ref_s = vec![0.0_f64; npts];
            let mut ref_u = vec![0.0_f64; npts];
            let mut ref_v = vec![0.0_f64; npts];
            for f in [0_usize, 1, 15, 16, 17, nfld_t2 - 1] {
                schmidt_spectral_regrid_into(
                    &vals[f * npts..(f + 1) * npts],
                    1,
                    &grid,
                    &src_t2,
                    &grid,
                    tgt_params,
                    trunc,
                    &mut ref_s,
                )
                .unwrap();
                schmidt_spectral_regrid_vector_into(
                    &u[f * npts..(f + 1) * npts],
                    &v[f * npts..(f + 1) * npts],
                    1,
                    &grid,
                    &src_t2,
                    &grid,
                    tgt_params,
                    trunc,
                    WindFrame::Geographic,
                    WindFrame::Geographic,
                    &mut ref_u,
                    &mut ref_v,
                )
                .unwrap();
                for i in 0..npts {
                    assert!(
                        (out_batch[f * npts + i] - ref_s[i]).abs() < 1e-12,
                        "Tier 2 scalar mismatch at f={f}, i={i}: batch={}, ref={}",
                        out_batch[f * npts + i],
                        ref_s[i]
                    );
                    assert!(
                        (out_u_batch[f * npts + i] - ref_u[i]).abs() < 1e-12,
                        "Tier 2 vector u mismatch at f={f}, i={i}: batch={}, ref={}",
                        out_u_batch[f * npts + i],
                        ref_u[i]
                    );
                    assert!(
                        (out_v_batch[f * npts + i] - ref_v[i]).abs() < 1e-12,
                        "Tier 2 vector v mismatch at f={f}, i={i}: batch={}, ref={}",
                        out_v_batch[f * npts + i],
                        ref_v[i]
                    );
                }
            }
        }

        // Tier 3: stretched source -> tilted target, nfld = 35 > TIER3_FIELD_CHUNK (32) and > WIGNER_FIELD_BLOCK (32).
        let src_t3 = SchmidtParams::new(1.5, 0.0, 90.0).unwrap();
        let nfld_t3 = 35;
        let mut vals = vec![0.0_f64; nfld_t3 * npts];
        let mut u = vec![0.0_f64; nfld_t3 * npts];
        let mut v = vec![0.0_f64; nfld_t3 * npts];
        for f in 0..nfld_t3 {
            let phase = (f as f64) * 0.23;
            for i in 0..npts {
                let x = (i as f64) * 0.017 + phase;
                vals[f * npts + i] = x.cos() - 0.25 * (2.0 * x).sin();
                u[f * npts + i] = (x * 0.8).sin();
                v[f * npts + i] = (x * 1.2).cos();
            }
        }

        let mut out_batch = vec![0.0_f64; nfld_t3 * npts];
        schmidt_spectral_regrid_into(
            &vals,
            nfld_t3,
            &grid,
            &src_t3,
            &grid,
            &tgt_north,
            trunc,
            &mut out_batch,
        )
        .unwrap();

        let mut out_u_batch = vec![0.0_f64; nfld_t3 * npts];
        let mut out_v_batch = vec![0.0_f64; nfld_t3 * npts];
        schmidt_spectral_regrid_vector_into(
            &u,
            &v,
            nfld_t3,
            &grid,
            &src_t3,
            &grid,
            &tgt_north,
            trunc,
            WindFrame::Geographic,
            WindFrame::Geographic,
            &mut out_u_batch,
            &mut out_v_batch,
        )
        .unwrap();

        let mut ref_s = vec![0.0_f64; npts];
        let mut ref_u = vec![0.0_f64; npts];
        let mut ref_v = vec![0.0_f64; npts];
        for f in [0_usize, 15, 31, 32, nfld_t3 - 1] {
            schmidt_spectral_regrid_into(
                &vals[f * npts..(f + 1) * npts],
                1,
                &grid,
                &src_t3,
                &grid,
                &tgt_north,
                trunc,
                &mut ref_s,
            )
            .unwrap();
            schmidt_spectral_regrid_vector_into(
                &u[f * npts..(f + 1) * npts],
                &v[f * npts..(f + 1) * npts],
                1,
                &grid,
                &src_t3,
                &grid,
                &tgt_north,
                trunc,
                WindFrame::Geographic,
                WindFrame::Geographic,
                &mut ref_u,
                &mut ref_v,
            )
            .unwrap();
            for i in 0..npts {
                assert!(
                    (out_batch[f * npts + i] - ref_s[i]).abs() < 1e-11,
                    "Tier 3 scalar mismatch at f={f}, i={i}: batch={}, ref={}",
                    out_batch[f * npts + i],
                    ref_s[i]
                );
                assert!(
                    (out_u_batch[f * npts + i] - ref_u[i]).abs() < 1e-11,
                    "Tier 3 vector u mismatch at f={f}, i={i}: batch={}, ref={}",
                    out_u_batch[f * npts + i],
                    ref_u[i]
                );
                assert!(
                    (out_v_batch[f * npts + i] - ref_v[i]).abs() < 1e-11,
                    "Tier 3 vector v mismatch at f={f}, i={i}: batch={}, ref={}",
                    out_v_batch[f * npts + i],
                    ref_v[i]
                );
            }
        }

        // Verify antipodal (beta == pi) and azimuthal (beta == 0) fast paths remain exact across multi-chunk calls.
        let tgt_south_pole = SchmidtParams::new(1.0, 0.0, -90.0).unwrap();
        let mut out_sp_batch = vec![0.0_f64; 19 * npts];
        schmidt_spectral_regrid_into(
            &vals[..19 * npts],
            19,
            &grid,
            &src_t2,
            &grid,
            &tgt_south_pole,
            trunc,
            &mut out_sp_batch,
        )
        .unwrap();
        for f in [0_usize, 16, 18] {
            schmidt_spectral_regrid_into(
                &vals[f * npts..(f + 1) * npts],
                1,
                &grid,
                &src_t2,
                &grid,
                &tgt_south_pole,
                trunc,
                &mut ref_s,
            )
            .unwrap();
            for i in 0..npts {
                assert!(
                    (out_sp_batch[f * npts + i] - ref_s[i]).abs() < 1e-12,
                    "beta==pi scalar mismatch at f={f}, i={i}: batch={}, ref={}",
                    out_sp_batch[f * npts + i],
                    ref_s[i]
                );
            }
        }
    }

    #[test]
    fn schmidt_tight_budget_large_nfld_wigner_batch_parity() {
        let grid = GaussianGridSpec::regular(32, 64).unwrap();
        let npts = grid.npoints;
        let trunc = 21_usize;
        let nfld = 45_usize;
        let nspec2 = nspec2_for_truncation(trunc).unwrap();
        let src_t2 = SchmidtParams::new(1.0, 0.0, 90.0).unwrap();
        let src_t3 = SchmidtParams::new(1.5, 10.0, 75.0).unwrap();
        let tgt_t2 = SchmidtParams::new(1.5, 25.0, 48.0).unwrap();
        let tgt_t3 = SchmidtParams::new(1.2, -35.0, 35.0).unwrap();
        let (t_geo, _) = resolve_stretched_dims(trunc, src_t3.rstret, None).unwrap();
        let nspec2_geo = nspec2_for_truncation(t_geo).unwrap();

        let mut vals = vec![0.0_f64; nfld * npts];
        let mut u = vec![0.0_f64; nfld * npts];
        let mut v = vec![0.0_f64; nfld * npts];
        for f in 0..nfld {
            let phase = (f as f64) * 0.19;
            for i in 0..npts {
                let x = (i as f64) * 0.013 + phase;
                vals[f * npts + i] = 280.0 + 3.5 * x.sin() - 0.75 * (2.0 * x).cos();
                u[f * npts + i] = 10.0 * (x * 0.9).cos() + 2.0 * (2.0 * x).sin();
                v[f * npts + i] = -7.0 * (x * 1.1).sin() + 1.5 * (2.0 * x).cos();
            }
        }

        let run_with_budget = |max_chunk: usize, scratch_bytes: usize| {
            crate::with_runtime_config(
                |cfg| {
                    cfg.max_fields_per_chunk = max_chunk;
                    cfg.fourier_scratch_bytes = scratch_bytes;
                },
                || {
                    let b_t2_s = choose_wigner_field_batch(nfld, nspec2, 3);
                    let b_t3_s = choose_wigner_field_batch(nfld, nspec2_geo, 3);
                    let b_t2_v = choose_wigner_field_batch(nfld, nspec2, 6);
                    let b_t3_v = choose_wigner_field_batch(nfld, nspec2_geo, 6);

                    let mut t2_s = vec![0.0_f64; nfld * npts];
                    let mut t3_s = vec![0.0_f64; nfld * npts];
                    let mut t2_u = vec![0.0_f64; nfld * npts];
                    let mut t2_v = vec![0.0_f64; nfld * npts];
                    let mut t3_u = vec![0.0_f64; nfld * npts];
                    let mut t3_v = vec![0.0_f64; nfld * npts];

                    schmidt_spectral_regrid_into(
                        &vals, nfld, &grid, &src_t2, &grid, &tgt_t2, trunc, &mut t2_s,
                    )
                    .unwrap();
                    schmidt_spectral_regrid_into(
                        &vals, nfld, &grid, &src_t3, &grid, &tgt_t3, trunc, &mut t3_s,
                    )
                    .unwrap();
                    schmidt_spectral_regrid_vector_into(
                        &u,
                        &v,
                        nfld,
                        &grid,
                        &src_t2,
                        &grid,
                        &tgt_t2,
                        trunc,
                        WindFrame::Geographic,
                        WindFrame::Geographic,
                        &mut t2_u,
                        &mut t2_v,
                    )
                    .unwrap();
                    schmidt_spectral_regrid_vector_into(
                        &u,
                        &v,
                        nfld,
                        &grid,
                        &src_t3,
                        &grid,
                        &tgt_t3,
                        trunc,
                        WindFrame::Geographic,
                        WindFrame::Geographic,
                        &mut t3_u,
                        &mut t3_v,
                    )
                    .unwrap();

                    (
                        (b_t2_s, b_t3_s, b_t2_v, b_t3_v),
                        t2_s,
                        t3_s,
                        t2_u,
                        t2_v,
                        t3_u,
                        t3_v,
                    )
                },
            )
        };

        let assert_f64_parity = |label: &str, got: &[f64], expected: &[f64]| {
            assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
            for (idx, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
                if a.is_nan() && b.is_nan() {
                    continue;
                }
                assert!(
                    !a.is_nan() && !b.is_nan(),
                    "{label}: NaN mismatch at idx={idx}: got={a}, ref={b}"
                );
                let diff = (a - b).abs();
                let tol = 1e-12_f64 * b.abs().max(1.0_f64);
                assert!(
                    diff <= tol,
                    "{label}: f64 parity mismatch at idx={idx}: got={a}, ref={b}, diff={diff:e}, tol={tol:e}"
                );
            }
        };

        // Single-chunk execution across all nfld fields.
        let (ref_batches, ref_t2_s, ref_t3_s, ref_t2_u, ref_t2_v, ref_t3_u, ref_t3_v) =
            run_with_budget(nfld, 256 * 1024 * 1024);
        assert_eq!(ref_batches, (nfld, nfld, nfld, nfld));

        // Tight scratch budget forcing multiple wigner_batch chunks purely from fourier_scratch_bytes.
        let tight_scratch = nspec2_geo * core::mem::size_of::<f64>() * 18;
        let (mem_batches, mem_t2_s, mem_t3_s, mem_t2_u, mem_t2_v, mem_t3_u, mem_t3_v) =
            run_with_budget(nfld, tight_scratch);
        assert!(mem_batches.0 < nfld && mem_batches.0 >= 1);
        assert!(mem_batches.1 < nfld && mem_batches.1 >= 1);
        assert!(mem_batches.2 < nfld && mem_batches.2 >= 1);
        assert!(mem_batches.3 < nfld && mem_batches.3 >= 1);

        assert_f64_parity("tight_scratch tier2 scalar", &mem_t2_s, &ref_t2_s);
        assert_f64_parity("tight_scratch tier3 scalar", &mem_t3_s, &ref_t3_s);
        assert_f64_parity("tight_scratch tier2 vector u", &mem_t2_u, &ref_t2_u);
        assert_f64_parity("tight_scratch tier2 vector v", &mem_t2_v, &ref_t2_v);
        assert_f64_parity("tight_scratch tier3 vector u", &mem_t3_u, &ref_t3_u);
        assert_f64_parity("tight_scratch tier3 vector v", &mem_t3_v, &ref_t3_v);

        // Tight max_fields_per_chunk forcing multiple wigner_batch chunks.
        let (cap_batches, cap_t2_s, cap_t3_s, cap_t2_u, cap_t2_v, cap_t3_u, cap_t3_v) =
            run_with_budget(7, 256 * 1024 * 1024);
        assert_eq!(cap_batches, (7, 7, 7, 7));

        assert_f64_parity("tight_cap tier2 scalar", &cap_t2_s, &ref_t2_s);
        assert_f64_parity("tight_cap tier3 scalar", &cap_t3_s, &ref_t3_s);
        assert_f64_parity("tight_cap tier2 vector u", &cap_t2_u, &ref_t2_u);
        assert_f64_parity("tight_cap tier2 vector v", &cap_t2_v, &ref_t2_v);
        assert_f64_parity("tight_cap tier3 vector u", &cap_t3_u, &ref_t3_u);
        assert_f64_parity("tight_cap tier3 vector v", &cap_t3_v, &ref_t3_v);
    }

    #[test]
    fn tier0_vector_regrid_unrotated_direct_write_and_chunked_parity() {
        let grid = GaussianGridSpec::regular(16, 32).unwrap();
        let trunc = 10_usize;
        let nfld = 5_usize;
        let npts = grid.npoints;
        let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
        let nspec2 = plan.geometry.nspec2;

        let mut u = vec![0.0_f64; nfld * npts];
        let mut v = vec![0.0_f64; nfld * npts];
        let mut scalar = vec![0.0_f64; nfld * npts];
        for f in 0..nfld {
            let phase = (f as f64 + 1.0) * 0.29;
            for i in 0..npts {
                let x = (i as f64) * 0.017 + phase;
                u[f * npts + i] = 8.0 * x.cos() - 2.5 * (2.0 * x).sin();
                v[f * npts + i] = -5.0 * (1.3 * x).sin() + 1.8 * (2.0 * x).cos();
                scalar[f * npts + i] = 275.0 + 4.0 * x.sin();
            }
        }

        // Test unrotated Tier 0 vector regrid (tgt_rot = None):
        // 1. Stretched computational frame (gm2_lat = Some, need_negate = false)
        // 2. Stretched geographic frame at north pole (gm2_lat = Some, need_negate = false)
        // 3. Stretched geographic frame at south pole (gm2_lat = Some, need_negate = true)
        let cases = [
            (
                SchmidtParams::new(1.8, 0.0, 90.0).unwrap(),
                WindFrame::Computational,
                WindFrame::Computational,
            ),
            (
                SchmidtParams::new(1.5, 0.0, 90.0).unwrap(),
                WindFrame::Geographic,
                WindFrame::Geographic,
            ),
            (
                SchmidtParams::new(1.5, 0.0, -90.0).unwrap(),
                WindFrame::Geographic,
                WindFrame::Geographic,
            ),
        ];

        for (params, src_frame, tgt_frame) in cases {
            let run_vec = |max_chunk: usize| {
                crate::with_runtime_config(
                    |cfg| cfg.max_fields_per_chunk = max_chunk,
                    || {
                        let mut out_u = vec![0.0_f64; nfld * npts];
                        let mut out_v = vec![0.0_f64; nfld * npts];
                        schmidt_spectral_regrid_vector_into(
                            &u, &v, nfld, &grid, &params, &grid, &params, trunc, src_frame,
                            tgt_frame, &mut out_u, &mut out_v,
                        )
                        .unwrap();
                        (out_u, out_v)
                    },
                )
            };
            let (ref_u, ref_v) = run_vec(16);
            let (chk_u, chk_v) = run_vec(2);
            for i in 0..nfld * npts {
                assert!((chk_u[i] - ref_u[i]).abs() <= 1e-12 + 1e-11 * ref_u[i].abs());
                assert!((chk_v[i] - ref_v[i]).abs() <= 1e-12 + 1e-11 * ref_v[i].abs());
            }

            // f32 parity for the same unrotated Tier 0 case.
            let u32: Vec<f32> = u.iter().map(|&x| x as f32).collect();
            let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            let mut out_u32 = vec![0.0_f32; nfld * npts];
            let mut out_v32 = vec![0.0_f32; nfld * npts];
            crate::with_runtime_config(
                |cfg| cfg.max_fields_per_chunk = 2,
                || {
                    schmidt_spectral_regrid_vector_into(
                        &u32,
                        &v32,
                        nfld,
                        &grid,
                        &params,
                        &grid,
                        &params,
                        trunc,
                        src_frame,
                        tgt_frame,
                        &mut out_u32,
                        &mut out_v32,
                    )
                    .unwrap();
                },
            );
            for i in 0..nfld * npts {
                assert!(
                    (f64::from(out_u32[i]) - ref_u[i]).abs() <= 1e-4 * ref_u[i].abs().max(1.0),
                    "f32 Tier 0 u mismatch at {i}"
                );
                assert!(
                    (f64::from(out_v32[i]) - ref_v[i]).abs() <= 1e-4 * ref_v[i].abs().max(1.0),
                    "f32 Tier 0 v mismatch at {i}"
                );
            }
        }

        // Stretched schmidt_spectral_fit_into & schmidt_spectral_synthesis_into chunked workspace parity.
        let p_stretch = SchmidtParams::new(1.8, 12.0, 48.0).unwrap();
        let run_fit_synth = |max_chunk: usize| {
            crate::with_runtime_config(
                |cfg| cfg.max_fields_per_chunk = max_chunk,
                || {
                    let mut coeffs = vec![0.0_f64; nfld * nspec2];
                    let mut back = vec![0.0_f64; nfld * npts];
                    schmidt_spectral_fit_into(
                        &scalar,
                        nfld,
                        &grid,
                        trunc,
                        &p_stretch,
                        1,
                        &mut coeffs,
                    )
                    .unwrap();
                    schmidt_spectral_synthesis_into(
                        &coeffs, nfld, &grid, trunc, &p_stretch, 1, &mut back,
                    )
                    .unwrap();
                    (coeffs, back)
                },
            )
        };
        let (ref_c, ref_b) = run_fit_synth(16);
        let (chk_c, chk_b) = run_fit_synth(2);
        for i in 0..nfld * nspec2 {
            assert!((chk_c[i] - ref_c[i]).abs() <= 1e-12 + 1e-11 * ref_c[i].abs());
        }
        for i in 0..nfld * npts {
            assert!((chk_b[i] - ref_b[i]).abs() <= 1e-12 + 1e-11 * ref_b[i].abs());
        }
    }
}

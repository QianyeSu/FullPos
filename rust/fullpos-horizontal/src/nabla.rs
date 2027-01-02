//! Pure-Rust ECMWF `MIR` `NablaFilter` / `Atlas` `fvm::Nabla` spherical finite-volume
//! differential operators (`nabla_gradient`, `nabla_divergence`, `nabla_curl`, `nabla_laplacian`).
//!
//! Reference upstream designs (`ecmwf/mir` & `ecmwf/atlas`):
//! - `src/mir/action/filter/NablaFilter.{h,cc}` (`nabla-poles-missing-values`)
//! - `src/mir/action/filter/NablaFilterFVMT.{h,cc}`
//! - `atlas/numerics/fvm/Nabla.{h,cc}` (median-dual finite-volume differential operators)
//!
//! # Supported Grid Families & Engines
//! - **Regular Gaussian (`F*`) & Regular Lat-Lon (`LL*`)** ([`NablaGrid::RegularGaussian`],
//!   [`NablaGrid::RegularLatLon`]): `O(nlat + nlon)` separable finite-volume stencil plan
//!   (`< 64 KiB` even on `F480`), exact Gauss-Green spherical band areas matching
//!   [`crate::grid_cell_areas`], across-pole $O(h^2)$ gradient, exact polar-cap closure,
//!   compact 5-point conservative Laplacian, and exact global conservation
//!   ($\sum A_i \nabla\cdot\mathbf{v}_i = 0$, $\sum A_i \zeta_i = 0$, $\sum A_i \nabla^2 f_i = 0$).
//! - **Reduced Gaussian (`O*`, `N*`)** ([`NablaGrid::ReducedGaussian`]): exact zonal-band
//!   overlapping-interface spherical FVM with 5-point trigonometric ring interpolation,
//!   $m=0,1,2$ trigonometrically exact zonal stencils, Gauss-Legendre sub-face quadrature,
//!   and lazily built (`OnceLock`) compact CSR operators; matches [`crate::grid_cell_areas`]
//!   bit-for-bit with $O(h^2)$ accuracy and exact global conservation.
//! - **HEALPix (`H*`, `HN*`)** ([`NablaGrid::Healpix`]): quadratic geodesic WLS gradient over
//!   each pixel's corner-sharing Moore neighborhood paired with exact geodesic-diamond FVM
//!   divergence/curl and conservative `div(grad)` Laplacian, Ring & Nested support, and zero
//!   polar singularity.
//! - **Curvilinear (`ORCA` / `ProjectedGrid`) & Unstructured Meshes** ([`NablaGrid::Curvilinear`],
//!   [`NablaGrid::UnstructuredMesh`]): 3D embedded-sphere element-based median-dual CVFEM
//!   (coordinate-free tangent vectors, immune to antimeridian wraps, poles, and Arctic tripolar
//!   folds; compact Q1 CVFEM Laplacian on closed quads and conservative `div(grad)` Laplacian on
//!   triangular/mixed meshes).
//! - **Connectivity-Free Unstructured Point Clouds** ([`NablaGrid::UnstructuredPoints`]):
//!   geodesic normal-coordinate quadratic weighted least-squares (WLS) with exact Levi-Civita
//!   parallel transport via [`SphereKdTree`].
//!
//! # Performance & Masking Guarantees
//! - All plans are cached on the unit sphere ($R = 1$) in a bounded LRU [`NablaPlanCache`]
//!   cleared by [`clear_nabla_caches`] / [`crate::clear_caches`], so varying `radius` or
//!   `poles_missing_values` reuses the exact same cached plan with zero rebuilds.
//! - Zero-branch finite fast path when `src_mask.is_none()` and all inputs are finite; clean
//!   zero-bleed coastal boundary handling when `src_mask` or `NaN` values are present.
//! - Native `f32` and `f64` execution with Rayon parallelism across fields and spatial tiles.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use fullpos_core::streaming::{
    balanced_chunk_size, par_chunks_mut, par_chunks_mut_2, par_chunks_mut_3, par_for_each_vec,
    par_for_each_vec_with_scratch,
};
use fullpos_core::thread_pool::active_rayon_threads;
use fullpos_core::{
    fij_corner_to_z_lon, runtime_config, FullposError, FullposFloat, HealpixGridSpec, HealpixOrder,
    Result,
};

use crate::digest::Digest256;
use crate::fe::{FeConnectivity, FeMesh};
use crate::grid_bounds::{
    infer_gaussian_lat_bounds_desc, infer_regular_lat_bounds_desc, infer_regular_lon_bounds_asc,
    normalize_explicit_lat_bounds_desc, normalize_explicit_lon_bounds_asc,
};
use crate::plan::{
    should_parallelize, slice_mask_for_field, validate_batch_and_mask, BoundedLruCache,
};
use crate::spatial::{
    chord2_to_arc_rad, cross3, dist2_xyz, dot3, latlon_to_unit_xyz, normalize3, sph_tri_area, sub3,
    KdScratch, SphereKdTree, EARTH_RADIUS_M,
};

const PI: f64 = core::f64::consts::PI;
const HALF_PI: f64 = 0.5 * PI;
const TWO_PI: f64 = 2.0 * PI;

/// Default maximum cached [`NablaPlan`] entries in [`NablaPlanCache`].
pub const DEFAULT_MAX_CACHED_NABLA_PLANS: usize = 4;

/// Tolerance for recognizing coincident vertices on the unit sphere.
const COINCIDENT_D2: f64 = 1.0e-22;

/// Target row strip size for single-field regular-grid parallel execution.
const REGULAR_STRIP_ROWS: usize = 16;

/// Adaptive tile size saturating Rayon cores without oversplitting.
#[inline]
fn adaptive_tile(n_items: usize) -> usize {
    let max_tile = runtime_config::nabla_tile_size();
    balanced_chunk_size(n_items, 512, max_tile)
}

/// Shared 1-output parallel chunk driver (instantiated once per `T`, keeping binary size lean).
fn run_chunks_1<T: FullposFloat>(
    out: &mut [T],
    chunk_len: usize,
    parallel: bool,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    par_chunks_mut(out, chunk_len, parallel, |start, chunk| {
        f(start / chunk_len, chunk);
    });
}

type DualSliceFn<'a, T> = dyn Fn(usize, &mut [T], &mut [T]) + Sync + 'a;

/// Shared 2-output parallel chunk driver (instantiated once per `T`, keeping binary size lean).
fn run_chunks_2<T: FullposFloat>(
    out_x: &mut [T],
    out_y: &mut [T],
    chunk_len: usize,
    parallel: bool,
    f: &DualSliceFn<'_, T>,
) {
    par_chunks_mut_2(out_x, out_y, chunk_len, parallel, |start, cx, cy| {
        f(start / chunk_len, cx, cy);
    });
}

/// Zero-allocation in-place 1-output parallel ring driver for `ReducedRingsPlan`.
fn run_rings_1<T: FullposFloat>(
    out: &mut [T],
    nloen_desc: &[usize],
    lat_asc: bool,
    parallel: bool,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    let nlat = nloen_desc.len();
    let mut slices: Vec<(usize, &mut [T])> = Vec::with_capacity(nlat);
    let mut rem = out;
    if !lat_asc {
        for (r, &n) in nloen_desc.iter().enumerate() {
            let (head, tail) = rem.split_at_mut(n);
            slices.push((r, head));
            rem = tail;
        }
    } else {
        for r in (0..nlat).rev() {
            let (head, tail) = rem.split_at_mut(nloen_desc[r]);
            slices.push((r, head));
            rem = tail;
        }
    }
    par_for_each_vec(slices, parallel, |(r, dst)| f(r, dst));
}

/// Zero-allocation in-place 2-output parallel ring driver for `ReducedRingsPlan`.
fn run_rings_2<T: FullposFloat>(
    out_x: &mut [T],
    out_y: &mut [T],
    nloen_desc: &[usize],
    lat_asc: bool,
    parallel: bool,
    f: &DualSliceFn<'_, T>,
) {
    let nlat = nloen_desc.len();
    let mut slices: Vec<(usize, &mut [T], &mut [T])> = Vec::with_capacity(nlat);
    let mut rem_x = out_x;
    let mut rem_y = out_y;
    if !lat_asc {
        for (r, &n) in nloen_desc.iter().enumerate() {
            let (hx, tx) = rem_x.split_at_mut(n);
            let (hy, ty) = rem_y.split_at_mut(n);
            slices.push((r, hx, hy));
            rem_x = tx;
            rem_y = ty;
        }
    } else {
        for r in (0..nlat).rev() {
            let n = nloen_desc[r];
            let (hx, tx) = rem_x.split_at_mut(n);
            let (hy, ty) = rem_y.split_at_mut(n);
            slices.push((r, hx, hy));
            rem_x = tx;
            rem_y = ty;
        }
    }
    par_for_each_vec(slices, parallel, |(r, dx, dy)| f(r, dx, dy));
}

#[inline]
fn run_1in_2out_with_masked<T: FullposFloat>(
    f: &[T],
    all_valid: bool,
    out_x: &mut [T],
    out_y: &mut [T],
    finite_fn: impl FnOnce(&[T], &mut [T], &mut [T]),
    masked_fn: impl FnOnce(&[T], &mut [T], &mut [T]),
) {
    if all_valid {
        finite_fn(f, out_x, out_y);
    } else {
        masked_fn(f, out_x, out_y);
    }
}

#[inline]
fn run_2in_1out_with_masked<T: FullposFloat>(
    u: &[T],
    v: &[T],
    all_valid: bool,
    out: &mut [T],
    finite_fn: impl FnOnce(&[T], &[T], &mut [T]),
    masked_fn: impl FnOnce(&[T], &[T], &mut [T]),
) {
    if all_valid {
        finite_fn(u, v, out);
    } else {
        masked_fn(u, v, out);
    }
}

#[inline]
fn run_1in_1out_with_masked<T: FullposFloat>(
    f: &[T],
    all_valid: bool,
    out: &mut [T],
    finite_fn: impl FnOnce(&[T], &mut [T]),
    masked_fn: impl FnOnce(&[T], &mut [T]),
) {
    if all_valid {
        finite_fn(f, out);
    } else {
        masked_fn(f, out);
    }
}

// ---------------------------------------------------------------------------
// 3D unit-sphere geometry & Levi-Civita parallel transport helpers
// ---------------------------------------------------------------------------

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Orthonormal local geographic basis `(e_lon, e_lat, r_hat)` at `(lat_rad, lon_rad)`.
#[inline]
fn geo_basis(lat_rad: f64, lon_rad: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let (slat, clat) = lat_rad.sin_cos();
    let (slon, clon) = lon_rad.sin_cos();
    let e_lon = [-slon, clon, 0.0];
    let e_lat = [-slat * clon, -slat * slon, clat];
    let r_hat = [clat * clon, clat * slon, slat];
    (e_lon, e_lat, r_hat)
}

/// Exact great-circle arc length \[rad\] between two unit-sphere points.
#[inline]
fn sph_arc_rad(a: [f64; 3], b: [f64; 3]) -> f64 {
    chord2_to_arc_rad(dist2_xyz(a, b))
}

/// Exact Levi-Civita parallel transport of tangent vector `v_src` (orthogonal to `p_src`)
/// along the shortest geodesic from unit vector `p_src` to unit vector `p_tgt`.
#[inline]
fn parallel_transport(v_src: [f64; 3], p_src: [f64; 3], p_tgt: [f64; 3]) -> [f64; 3] {
    let denom = 1.0 + dot3(p_src, p_tgt);
    if denom > 1.0e-12 {
        let k = dot3(v_src, p_tgt) / denom;
        [
            v_src[0] - k * (p_tgt[0] + p_src[0]),
            v_src[1] - k * (p_tgt[1] + p_src[1]),
            v_src[2] - k * (p_tgt[2] + p_src[2]),
        ]
    } else {
        v_src
    }
}

/// Geodesic normal coordinates `(x, y)` of unit point `p_nbr` in the tangent frame
/// `(e_x, e_y, p_center)` at `p_center` on the unit sphere.
#[inline]
fn geodesic_normal_xy(
    p_center: [f64; 3],
    e_x: [f64; 3],
    e_y: [f64; 3],
    p_nbr: [f64; 3],
) -> Option<(f64, f64)> {
    let d2 = dist2_xyz(p_center, p_nbr);
    if d2 <= COINCIDENT_D2 {
        return None;
    }
    let theta = chord2_to_arc_rad(d2);
    let diff = sub3(p_nbr, p_center);
    let radial = dot3(diff, p_center);
    let tang = sub3(diff, scale3(p_center, radial));
    let t_hat = normalize3(tang)?;
    Some((theta * dot3(t_hat, e_x), theta * dot3(t_hat, e_y)))
}

/// Integrated outward normal vector on the unit sphere for geodesic arc `start -> end`,
/// pointing to the RIGHT of `start -> end` when viewed from outside the sphere
/// (i.e. `outward = (tangent x midpoint) * arc_length`).
#[inline]
fn geodesic_arc_normal_right(start: [f64; 3], end: [f64; 3]) -> [f64; 3] {
    let d2 = dist2_xyz(start, end);
    if d2 <= COINCIDENT_D2 {
        return [0.0, 0.0, 0.0];
    }
    let arc = chord2_to_arc_rad(d2);
    let mid = match normalize3(add3(start, end)) {
        Some(m) => m,
        None => return [0.0, 0.0, 0.0],
    };
    let diff = sub3(end, start);
    let tang = sub3(diff, scale3(mid, dot3(diff, mid)));
    let t_hat = match normalize3(tang) {
        Some(t) => t,
        None => return [0.0, 0.0, 0.0],
    };
    scale3(cross3(t_hat, mid), arc)
}

/// Return `true` when spherical polygon `poly` (ordered CCW on unit sphere) strictly
/// contains unit vector `probe` (used to detect cells covering the North or South pole).
fn sph_polygon_contains_point(poly: &[[f64; 3]], probe: [f64; 3]) -> bool {
    let k = poly.len();
    if k < 3 {
        return false;
    }
    // Quick hemisphere guard
    let mut avg = [0.0; 3];
    for &p in poly {
        avg = add3(avg, p);
    }
    if dot3(avg, probe) <= 0.0 {
        return false;
    }
    for idx in 0..k {
        let a = poly[idx];
        let b = poly[(idx + 1) % k];
        let n = cross3(a, b);
        if dot3(n, probe) < -1.0e-12 {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Public configuration & grid specification
// ---------------------------------------------------------------------------

/// Runtime options for spherical finite-volume differential operators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NablaOptions {
    /// Sphere radius \[m\] (default: ECMWF `YOMCST::RA = 6_371_229.0`).
    pub radius: f64,
    /// When `true` (matching ECMWF MIR `nabla-poles-missing-values`), polar boundary
    /// points/rows emit `NaN`; when `false`, regular spherical FVM polar treatment applies.
    pub poles_missing_values: bool,
}

impl Default for NablaOptions {
    fn default() -> Self {
        Self {
            radius: EARTH_RADIUS_M,
            poles_missing_values: false,
        }
    }
}

impl NablaOptions {
    /// Validate radius positivity and finiteness.
    pub fn validate(&self) -> Result<()> {
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "nabla radius must be positive and finite, got {}",
                self.radius
            )));
        }
        Ok(())
    }
}

/// Grid geometry specification for [`NablaPlan`] and spherical FVM operators.
#[derive(Debug, Clone)]
pub enum NablaGrid {
    /// Regular Gaussian grid (`F*`): `nlat` rings × `nlon` uniform periodic longitudes.
    RegularGaussian {
        /// Ring center latitudes \[radians\], strictly monotonic (ascending or descending).
        lats_rad: Vec<f64>,
        /// Number of equally spaced longitudes per ring (`>= 3`).
        nlon: usize,
        /// Starting longitude \[radians\] of column 0 (typically `0.0`).
        lon0_rad: f64,
        /// Optional `nlat + 1` latitude band edges \[radians\] (same direction as `lats_rad`).
        lat_bounds_rad: Option<Vec<f64>>,
    },
    /// Reduced Gaussian grid (`O*`, `N*`): `nlat` rings with per-ring `nloen[j]` uniform longitudes.
    ReducedGaussian {
        /// Ring center latitudes \[radians\], strictly monotonic (ascending or descending).
        lats_rad: Vec<f64>,
        /// Longitude counts per ring (same order as `lats_rad`).
        nloen: Vec<usize>,
        /// Starting longitude \[radians\] of column 0 on every ring (typically `0.0`).
        lon0_rad: f64,
        /// Optional `nlat + 1` latitude band edges \[radians\] (same direction as `lats_rad`).
        lat_bounds_rad: Option<Vec<f64>>,
    },
    /// Regular latitude-longitude grid (`LL*`), global or regional, ascending or descending,
    /// with or without exact pole rows.
    RegularLatLon {
        /// 1D latitude centers \[radians\], strictly monotonic.
        lats_rad: Vec<f64>,
        /// 1D longitude centers \[radians\], strictly monotonic.
        lons_rad: Vec<f64>,
        /// Optional `nlat + 1` latitude band edges \[radians\].
        lat_bounds_rad: Option<Vec<f64>>,
        /// Optional `nlon + 1` longitude band edges \[radians\].
        lon_bounds_rad: Option<Vec<f64>>,
    },
    /// Global equal-area HEALPix grid (`H<N>` Ring or `HN<N>` Nested).
    Healpix(HealpixGridSpec),
    /// 2D curvilinear mesh (`ORCA` / NEMO ocean grids, or regional `ProjectedGrid` 2D lat/lon).
    Curvilinear {
        /// Flattened row-major latitudes \[radians\] of length `ny * nx`.
        lats_rad: Vec<f64>,
        /// Flattened row-major longitudes \[radians\] of length `ny * nx`.
        lons_rad: Vec<f64>,
        /// Number of grid rows (`>= 2`).
        ny: usize,
        /// Number of grid columns (`>= 2`).
        nx: usize,
        /// Close east-west periodic seam between columns `nx - 1` and `0`.
        periodic_x: bool,
        /// Close northern Arctic tripolar fold along row `ny - 1`.
        tripolar_north: bool,
    },
    /// Unstructured spherical triangle, quad, or mixed CSR mesh.
    UnstructuredMesh(FeMesh),
    /// Connectivity-free unstructured point cloud on the sphere (geodesic WLS stencil).
    UnstructuredPoints {
        /// Node latitudes \[radians\] of length `npoints`.
        lats_rad: Vec<f64>,
        /// Node longitudes \[radians\] of length `npoints`.
        lons_rad: Vec<f64>,
    },
}

impl NablaGrid {
    /// Construct a `RegularGaussian` or `ReducedGaussian` grid with exact cumulative
    /// Gaussian-quadrature latitude band edges matching [`crate::ConservativeGrid::from_gaussian_with_weights`].
    pub fn from_gaussian_with_weights(
        lats_rad: Vec<f64>,
        nloen: Vec<usize>,
        quad_weights: &[f64],
        lon0_rad: f64,
    ) -> Result<Self> {
        let nlat = lats_rad.len();
        if nlat < 2 || nloen.len() != nlat || quad_weights.len() != nlat {
            return Err(FullposError::InvalidGrid(
                "Gaussian NablaGrid requires nlat >= 2 and matching lats_rad, nloen, quad_weights"
                    .to_string(),
            ));
        }
        let edges = crate::conservative::gaussian_lat_edges_from_weights(&lats_rad, quad_weights)?;
        let first = nloen[0];
        if nloen.iter().all(|&n| n == first) {
            Ok(Self::RegularGaussian {
                lats_rad,
                nlon: first,
                lon0_rad,
                lat_bounds_rad: Some(edges),
            })
        } else {
            Ok(Self::ReducedGaussian {
                lats_rad,
                nloen,
                lon0_rad,
                lat_bounds_rad: Some(edges),
            })
        }
    }

    /// Total number of horizontal grid points.
    pub fn npoints(&self) -> usize {
        match self {
            Self::RegularGaussian { lats_rad, nlon, .. } => lats_rad.len().saturating_mul(*nlon),
            Self::ReducedGaussian { nloen, .. } => nloen.iter().copied().sum(),
            Self::RegularLatLon {
                lats_rad, lons_rad, ..
            } => lats_rad.len().saturating_mul(lons_rad.len()),
            Self::Healpix(hp) => hp.npoints,
            Self::Curvilinear { ny, nx, .. } => ny.saturating_mul(*nx),
            Self::UnstructuredMesh(mesh) => mesh.lats_rad.len(),
            Self::UnstructuredPoints { lats_rad, .. } => lats_rad.len(),
        }
    }

    pub(crate) fn digest256(&self) -> Digest256 {
        let mut digest = Digest256::new(0x4e41_424c_4150_4c4e);
        match self {
            Self::RegularGaussian {
                lats_rad,
                nlon,
                lon0_rad,
                lat_bounds_rad,
            } => {
                digest.mix_u64(1);
                digest.mix_u64(*nlon as u64);
                digest.mix_u64(lon0_rad.to_bits());
                digest.mix_f64_slice(lats_rad);
                digest.mix_opt_f64_slice(lat_bounds_rad.as_deref());
            }
            Self::ReducedGaussian {
                lats_rad,
                nloen,
                lon0_rad,
                lat_bounds_rad,
            } => {
                digest.mix_u64(2);
                digest.mix_u64(lon0_rad.to_bits());
                digest.mix_f64_slice(lats_rad);
                digest.mix_usize_slice(nloen);
                digest.mix_opt_f64_slice(lat_bounds_rad.as_deref());
            }
            Self::RegularLatLon {
                lats_rad,
                lons_rad,
                lat_bounds_rad,
                lon_bounds_rad,
            } => {
                digest.mix_u64(3);
                digest.mix_f64_slice(lats_rad);
                digest.mix_f64_slice(lons_rad);
                digest.mix_opt_f64_slice(lat_bounds_rad.as_deref());
                digest.mix_opt_f64_slice(lon_bounds_rad.as_deref());
            }
            Self::Healpix(hp) => {
                digest.mix_u64(4);
                digest.mix_u64(hp.nside as u64);
                digest.mix_u64(hp.npoints as u64);
                digest.mix_u64(match hp.order {
                    HealpixOrder::Ring => 1,
                    HealpixOrder::Nested => 2,
                });
            }
            Self::Curvilinear {
                lats_rad,
                lons_rad,
                ny,
                nx,
                periodic_x,
                tripolar_north,
            } => {
                digest.mix_u64(5);
                digest.mix_u64(*ny as u64);
                digest.mix_u64(*nx as u64);
                digest.mix_u64((u64::from(*periodic_x) << 1) | u64::from(*tripolar_north));
                digest.mix_f64_pair_slice(lats_rad, lons_rad);
            }
            Self::UnstructuredMesh(mesh) => {
                digest.mix_u64(6);
                digest.mix_f64_pair_slice(&mesh.lats_rad, &mesh.lons_rad);
                match &mesh.connectivity {
                    FeConnectivity::Triangles(t) => {
                        digest.mix_u64(11);
                        digest.mix_u32_triples(t);
                    }
                    FeConnectivity::Quads(q) => {
                        digest.mix_u64(12);
                        digest.mix_u32_quads(q);
                    }
                    FeConnectivity::Mixed { offsets, vertices } => {
                        digest.mix_u64(13);
                        digest.mix_u32_slice(offsets);
                        digest.mix_u32_slice(vertices);
                    }
                }
            }
            Self::UnstructuredPoints { lats_rad, lons_rad } => {
                digest.mix_u64(7);
                digest.mix_f64_pair_slice(lats_rad, lons_rad);
            }
        }
        digest
    }

    fn cache_key(&self) -> NablaCacheKey {
        let digest = self.digest256();
        let (variant_tag, dim_a, dim_b, flags) = match self {
            Self::RegularGaussian {
                lats_rad,
                nlon,
                lat_bounds_rad,
                ..
            } => (
                1,
                lats_rad.len(),
                *nlon,
                u64::from(lat_bounds_rad.is_some()),
            ),
            Self::ReducedGaussian {
                lats_rad,
                nloen,
                lat_bounds_rad,
                ..
            } => (
                2,
                lats_rad.len(),
                nloen.len(),
                u64::from(lat_bounds_rad.is_some()),
            ),
            Self::RegularLatLon {
                lats_rad,
                lons_rad,
                lat_bounds_rad,
                lon_bounds_rad,
            } => (
                3,
                lats_rad.len(),
                lons_rad.len(),
                (u64::from(lat_bounds_rad.is_some()) << 1) | u64::from(lon_bounds_rad.is_some()),
            ),
            Self::Healpix(hp) => (
                4,
                hp.nside,
                hp.npoints,
                match hp.order {
                    HealpixOrder::Ring => 1,
                    HealpixOrder::Nested => 2,
                },
            ),
            Self::Curvilinear {
                ny,
                nx,
                periodic_x,
                tripolar_north,
                ..
            } => (
                5,
                *ny,
                *nx,
                (u64::from(*periodic_x) << 1) | u64::from(*tripolar_north),
            ),
            Self::UnstructuredMesh(mesh) => {
                let (conn_len, conn_tag) = match &mesh.connectivity {
                    FeConnectivity::Triangles(t) => (t.len(), 11),
                    FeConnectivity::Quads(q) => (q.len(), 12),
                    FeConnectivity::Mixed { offsets, .. } => (offsets.len(), 13),
                };
                (6, mesh.lats_rad.len(), conn_len, conn_tag)
            }
            Self::UnstructuredPoints { lats_rad, lons_rad } => {
                (7, lats_rad.len(), lons_rad.len(), 0)
            }
        };
        NablaCacheKey {
            digest,
            variant_tag,
            dim_a,
            dim_b,
            flags,
        }
    }
}

// ---------------------------------------------------------------------------
// Monotonicity & band-edge helpers (aligned with conservative.rs)
// ---------------------------------------------------------------------------

fn check_monotonic_lats(lats: &[f64]) -> Result<bool> {
    if lats.len() < 2 {
        return Err(FullposError::InvalidGrid(
            "regular/reduced lat grid requires at least 2 latitude rings".to_string(),
        ));
    }
    if lats.iter().any(|v| !v.is_finite()) {
        return Err(FullposError::InvalidGrid(
            "latitudes must be finite".to_string(),
        ));
    }
    let asc = lats[1] > lats[0];
    for w in lats.windows(2) {
        if (asc && w[1] <= w[0]) || (!asc && w[1] >= w[0]) {
            return Err(FullposError::InvalidGrid(
                "latitudes must be strictly monotonic".to_string(),
            ));
        }
    }
    Ok(asc)
}

fn check_monotonic_lons(lons: &[f64]) -> Result<bool> {
    if lons.len() < 2 {
        return Err(FullposError::InvalidGrid(
            "regular lat/lon grid requires at least 2 longitudes".to_string(),
        ));
    }
    if lons.iter().any(|v| !v.is_finite()) {
        return Err(FullposError::InvalidGrid(
            "longitudes must be finite".to_string(),
        ));
    }
    let desc = lons[1] < lons[0];
    for w in lons.windows(2) {
        if (desc && w[1] >= w[0]) || (!desc && w[1] <= w[0]) {
            return Err(FullposError::InvalidGrid(
                "longitudes must be strictly monotonic".to_string(),
            ));
        }
    }
    Ok(desc)
}

// ---------------------------------------------------------------------------
// Compact CSR sparse operator structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CsrScalar {
    row_ptr: Vec<u32>,
    col_idx: Vec<u32>,
    w: Vec<f64>,
}

#[derive(Debug, Clone)]
struct CsrPair {
    row_ptr: Vec<u32>,
    col_idx: Vec<u32>,
    w: Vec<[f64; 2]>,
}

#[inline]
fn sort_small_row_by_col<V: Copy>(row: &mut [(u32, V)]) {
    let len = row.len();
    if len <= 32 {
        for i in 1..len {
            let key = row[i];
            let mut j = i;
            while j > 0 && row[j - 1].0 > key.0 {
                row[j] = row[j - 1];
                j -= 1;
            }
            row[j] = key;
        }
    } else {
        row.sort_unstable_by_key(|&(c, _)| c);
    }
}

/// Monotonic longitude edge sequence (`k = 1..n` followed by `k = 0`) for a periodic ring of `n`
/// cells, matching `((k as f64 - 0.5) * dlon).rem_euclid(TWO_PI)` bit-for-bit.
#[inline]
fn ring_edge_lon(idx: usize, n: usize, dlon: f64) -> f64 {
    let k = if idx + 1 < n { idx + 1 } else { 0 };
    ((k as f64 - 0.5) * dlon).rem_euclid(TWO_PI)
}

/// Merge the two already-monotonic ring breakpoint sequences over `[0, 2*pi]` in `O(n_n + n_s)`
/// time and `O(1)` stack memory, invoking `f(a, b)` for every sub-segment with `b - a > 1e-14`.
#[inline]
fn for_each_ring_subface(
    n_n: usize,
    dlon_n: f64,
    n_s: usize,
    dlon_s: f64,
    mut f: impl FnMut(f64, f64),
) {
    let mut i_n = 0_usize;
    let mut i_s = 0_usize;
    let mut next_n = if n_n > 0 {
        ring_edge_lon(0, n_n, dlon_n)
    } else {
        TWO_PI
    };
    let mut next_s = if n_s > 0 {
        ring_edge_lon(0, n_s, dlon_s)
    } else {
        TWO_PI
    };
    let mut prev = 0.0_f64;

    loop {
        let cur = match (i_n < n_n, i_s < n_s) {
            (true, true) => {
                if next_n.total_cmp(&next_s).is_le() {
                    let v = next_n;
                    i_n += 1;
                    if i_n < n_n {
                        next_n = ring_edge_lon(i_n, n_n, dlon_n);
                    }
                    v
                } else {
                    let v = next_s;
                    i_s += 1;
                    if i_s < n_s {
                        next_s = ring_edge_lon(i_s, n_s, dlon_s);
                    }
                    v
                }
            }
            (true, false) => {
                let v = next_n;
                i_n += 1;
                if i_n < n_n {
                    next_n = ring_edge_lon(i_n, n_n, dlon_n);
                }
                v
            }
            (false, true) => {
                let v = next_s;
                i_s += 1;
                if i_s < n_s {
                    next_s = ring_edge_lon(i_s, n_s, dlon_s);
                }
                v
            }
            (false, false) => break,
        };
        if cur - prev > 1.0e-14 {
            f(prev, cur);
        }
        prev = cur;
    }
    if TWO_PI - prev > 1.0e-14 {
        f(prev, TWO_PI);
    }
}

/// Inline-capacity sparse row that avoids per-row heap allocations for typical mesh degrees
/// (`<= CAP`) and spills to a heap `Vec` only for high-valence vertices.
#[derive(Clone)]
struct SmallRow<T: Copy, const CAP: usize> {
    inline: [(u32, T); CAP],
    inline_len: u8,
    spill: Vec<(u32, T)>,
}

impl<T: Copy, const CAP: usize> SmallRow<T, CAP> {
    #[inline]
    fn new(zero: T) -> Self {
        Self {
            inline: [(0, zero); CAP],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.inline_len as usize
        } else {
            self.spill.len()
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(u32, T)] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len as usize]
        } else {
            &self.spill
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [(u32, T)] {
        if self.spill.is_empty() {
            &mut self.inline[..self.inline_len as usize]
        } else {
            &mut self.spill
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    #[inline]
    fn push(&mut self, col: u32, val: T) {
        if !self.spill.is_empty() {
            self.spill.push((col, val));
        } else if (self.inline_len as usize) < CAP {
            self.inline[self.inline_len as usize] = (col, val);
            self.inline_len += 1;
        } else {
            self.spill.reserve(CAP * 2);
            self.spill.extend_from_slice(&self.inline[..CAP]);
            self.spill.push((col, val));
            self.inline_len = 0;
        }
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        if self.spill.is_empty() {
            self.inline_len = new_len.min(self.inline_len as usize) as u8;
        } else {
            self.spill.truncate(new_len);
        }
    }
}

#[inline]
fn add_or_push_small_scalar<const CAP: usize>(row: &mut SmallRow<f64, CAP>, col: u32, val: f64) {
    if val == 0.0 {
        return;
    }
    for entry in row.as_mut_slice() {
        if entry.0 == col {
            entry.1 += val;
            return;
        }
    }
    row.push(col, val);
}

#[inline]
fn add_or_push_small_pair<const CAP: usize>(
    row: &mut SmallRow<[f64; 2], CAP>,
    col: u32,
    val: [f64; 2],
) {
    if val[0] == 0.0 && val[1] == 0.0 {
        return;
    }
    for entry in row.as_mut_slice() {
        if entry.0 == col {
            entry.1[0] += val[0];
            entry.1[1] += val[1];
            return;
        }
    }
    row.push(col, val);
}

#[inline]
fn sort_csr_slices_in_place<V: Copy>(cols: &mut [u32], vals: &mut [V]) {
    let len = cols.len();
    for i in 1..len {
        let kc = cols[i];
        let kw = vals[i];
        let mut j = i;
        while j > 0 && cols[j - 1] > kc {
            cols[j] = cols[j - 1];
            vals[j] = vals[j - 1];
            j -= 1;
        }
        cols[j] = kc;
        vals[j] = kw;
    }
}

#[inline]
fn sort_scalar_slices_in_place(cols: &mut [u32], vals: &mut [f64]) {
    sort_csr_slices_in_place(cols, vals);
}

#[inline]
fn sort_pair_slices_in_place(cols: &mut [u32], vals: &mut [[f64; 2]]) {
    sort_csr_slices_in_place(cols, vals);
}

#[inline]
fn coalesce_csr_slice<V: Copy>(
    row_idx: usize,
    row: &mut [(u32, V)],
    drop_diag: bool,
    add: fn(V, V) -> V,
    is_nonzero: fn(V) -> bool,
) -> usize {
    let len = row.len();
    if len <= 32 {
        for i in 1..len {
            let key = row[i];
            let mut j = i;
            while j > 0 && row[j - 1].0 > key.0 {
                row[j] = row[j - 1];
                j -= 1;
            }
            row[j] = key;
        }
    } else {
        row.sort_unstable_by_key(|&(c, _)| c);
    }
    let mut write = 0_usize;
    let mut idx = 0_usize;
    while idx < len {
        let col = row[idx].0;
        let mut sum = row[idx].1;
        idx += 1;
        while idx < len && row[idx].0 == col {
            sum = add(sum, row[idx].1);
            idx += 1;
        }
        if is_nonzero(sum) && (!drop_diag || col as usize != row_idx) {
            row[write] = (col, sum);
            write += 1;
        }
    }
    write
}

#[inline]
fn coalesce_scalar_slice(row_idx: usize, row: &mut [(u32, f64)], drop_diag: bool) -> usize {
    coalesce_csr_slice(row_idx, row, drop_diag, |a, b| a + b, |v| v != 0.0)
}

#[inline]
fn coalesce_pair_slice(row_idx: usize, row: &mut [(u32, [f64; 2])], drop_diag: bool) -> usize {
    coalesce_csr_slice(
        row_idx,
        row,
        drop_diag,
        |a, b| [a[0] + b[0], a[1] + b[1]],
        |v| v[0] != 0.0 || v[1] != 0.0,
    )
}

/// Finalize a pre-populated fixed-stride flat slab into compact CSR buffers via prefix sum
/// and in-place compaction (zero double-buffering and O(1) heap allocations).
fn finalize_fixed_stride_csr_raw<V: Copy>(
    row_lens: &[u32],
    mut col_idx: Vec<u32>,
    mut w: Vec<V>,
    stride: usize,
) -> (Vec<u32>, Vec<u32>, Vec<V>) {
    let nrows = row_lens.len();
    let mut row_ptr = Vec::with_capacity(nrows + 1);
    row_ptr.push(0_u32);
    let mut total_nnz = 0_usize;
    for &len in row_lens {
        total_nnz += len as usize;
        row_ptr.push(total_nnz as u32);
    }
    if total_nnz < nrows * stride {
        let mut dst = 0_usize;
        let mut first_gap = 0_usize;
        while first_gap < nrows && row_lens[first_gap] as usize == stride {
            dst += stride;
            first_gap += 1;
        }
        for (r, &len_u32) in row_lens.iter().enumerate().skip(first_gap) {
            let len = len_u32 as usize;
            if len > 0 {
                let src = r * stride;
                col_idx.copy_within(src..src + len, dst);
                w.copy_within(src..src + len, dst);
                dst += len;
            }
        }
    }
    col_idx.truncate(total_nnz);
    w.truncate(total_nnz);
    if col_idx.capacity() > total_nnz + (total_nnz / 8).max(4096) {
        col_idx.shrink_to_fit();
        w.shrink_to_fit();
    }
    (row_ptr, col_idx, w)
}

fn finalize_fixed_stride_csr_scalar(
    row_lens: &[u32],
    col_idx: Vec<u32>,
    w: Vec<f64>,
    stride: usize,
) -> CsrScalar {
    let (row_ptr, col_idx, w) = finalize_fixed_stride_csr_raw(row_lens, col_idx, w, stride);
    CsrScalar {
        row_ptr,
        col_idx,
        w,
    }
}

fn finalize_fixed_stride_csr_pair(
    row_lens: &[u32],
    col_idx: Vec<u32>,
    w: Vec<[f64; 2]>,
    stride: usize,
) -> CsrPair {
    let (row_ptr, col_idx, w) = finalize_fixed_stride_csr_raw(row_lens, col_idx, w, stride);
    CsrPair {
        row_ptr,
        col_idx,
        w,
    }
}

type CsrChunkTask<'a, V> = (usize, usize, &'a mut [u32], &'a mut [V]);

fn split_csr_row_tasks<'a, V>(
    row_ptr: &[u32],
    col_idx: &'a mut [u32],
    w: &'a mut [V],
    nrows: usize,
    tile: usize,
) -> Vec<CsrChunkTask<'a, V>> {
    let mut col_rest = col_idx;
    let mut w_rest = w;
    let mut tasks = Vec::with_capacity(nrows.div_ceil(tile));
    let mut r_start = 0_usize;
    while r_start < nrows {
        let r_end = (r_start + tile).min(nrows);
        let chunk_nnz = (row_ptr[r_end] - row_ptr[r_start]) as usize;
        let (c_head, c_tail) = col_rest.split_at_mut(chunk_nnz);
        let (w_head, w_tail) = w_rest.split_at_mut(chunk_nnz);
        col_rest = c_tail;
        w_rest = w_tail;
        tasks.push((r_start, r_end, c_head, w_head));
        r_start = r_end;
    }
    tasks
}

fn build_csr_from_small_rows_raw<V: Copy + Send + Sync, const CAP: usize>(
    mut rows: Vec<SmallRow<V, CAP>>,
    zero: V,
    coalesce: fn(usize, &mut [(u32, V)], bool) -> usize,
    drop_diag: bool,
) -> (Vec<u32>, Vec<u32>, Vec<V>) {
    let nrows = rows.len();
    let parallel = should_parallelize(nrows);
    let tile = adaptive_tile(nrows);
    par_chunks_mut(&mut rows, tile, parallel, |r_start, chunk| {
        for (offset, row) in chunk.iter_mut().enumerate() {
            let new_len = coalesce(r_start + offset, row.as_mut_slice(), drop_diag);
            row.truncate(new_len);
        }
    });
    let mut row_ptr = Vec::with_capacity(nrows + 1);
    row_ptr.push(0_u32);
    let mut total_nnz = 0_usize;
    for row in &rows {
        total_nnz += row.len();
        row_ptr.push(total_nnz as u32);
    }
    let mut col_idx = vec![0_u32; total_nnz];
    let mut w = vec![zero; total_nnz];
    if parallel && total_nnz > 0 {
        let tasks = split_csr_row_tasks(&row_ptr, &mut col_idx, &mut w, nrows, tile);
        par_for_each_vec(tasks, true, |(r_start, r_end, c_slice, w_slice)| {
            let mut pos = 0_usize;
            for row in &rows[r_start..r_end] {
                for &(c, val) in row.as_slice() {
                    c_slice[pos] = c;
                    w_slice[pos] = val;
                    pos += 1;
                }
            }
        });
    } else {
        let mut pos = 0_usize;
        for row in &rows {
            for &(c, val) in row.as_slice() {
                col_idx[pos] = c;
                w[pos] = val;
                pos += 1;
            }
        }
    }
    (row_ptr, col_idx, w)
}

fn build_csr_scalar_from_small_rows<const CAP: usize>(
    rows: Vec<SmallRow<f64, CAP>>,
    drop_diag: bool,
) -> CsrScalar {
    let (row_ptr, col_idx, w) =
        build_csr_from_small_rows_raw(rows, 0.0_f64, coalesce_scalar_slice, drop_diag);
    CsrScalar {
        row_ptr,
        col_idx,
        w,
    }
}

fn build_csr_pair_from_small_rows<const CAP: usize>(
    rows: Vec<SmallRow<[f64; 2], CAP>>,
    drop_diag: bool,
) -> CsrPair {
    let (row_ptr, col_idx, w) =
        build_csr_from_small_rows_raw(rows, [0.0_f64; 2], coalesce_pair_slice, drop_diag);
    CsrPair {
        row_ptr,
        col_idx,
        w,
    }
}

/// Permute row & column indices of a `CsrPair` directly in flat CSR buffers using `perm[old] = new`
/// with zero per-row heap allocations.
fn permute_csr_pair(csr: &CsrPair, perm: &[u32]) -> CsrPair {
    let n = perm.len();
    let nnz = csr.col_idx.len();
    let mut inv_perm = vec![0_u32; n];
    let mut new_row_ptr = vec![0_u32; n + 1];
    for (old_r, &new_r_u32) in perm.iter().enumerate() {
        let new_r = new_r_u32 as usize;
        inv_perm[new_r] = old_r as u32;
        new_row_ptr[new_r + 1] = csr.row_ptr[old_r + 1] - csr.row_ptr[old_r];
    }
    for r in 0..n {
        new_row_ptr[r + 1] += new_row_ptr[r];
    }
    let mut new_col_idx = vec![0_u32; nnz];
    let mut new_w = vec![[0.0_f64; 2]; nnz];

    let remap_chunk = |r_start: usize, r_end: usize, c_dst: &mut [u32], w_dst: &mut [[f64; 2]]| {
        let base = new_row_ptr[r_start] as usize;
        let mut sort_buf: Vec<(u32, [f64; 2])> = Vec::new();
        for new_r in r_start..r_end {
            let old_r = inv_perm[new_r] as usize;
            let old_s = csr.row_ptr[old_r] as usize;
            let old_e = csr.row_ptr[old_r + 1] as usize;
            let len = old_e - old_s;
            let dst_s = (new_row_ptr[new_r] as usize) - base;
            let row_c = &mut c_dst[dst_s..dst_s + len];
            let row_w = &mut w_dst[dst_s..dst_s + len];
            for k in 0..len {
                row_c[k] = perm[csr.col_idx[old_s + k] as usize];
                row_w[k] = csr.w[old_s + k];
            }
            if len <= 32 {
                sort_pair_slices_in_place(row_c, row_w);
            } else {
                sort_buf.clear();
                sort_buf.extend((0..len).map(|k| (row_c[k], row_w[k])));
                sort_buf.sort_unstable_by_key(|&(c, _)| c);
                for (k, &(c, wv)) in sort_buf.iter().enumerate() {
                    row_c[k] = c;
                    row_w[k] = wv;
                }
            }
        }
    };

    if should_parallelize(n) && nnz > 0 {
        let tile = adaptive_tile(n);
        let tasks = split_csr_row_tasks(&new_row_ptr, &mut new_col_idx, &mut new_w, n, tile);
        par_for_each_vec(tasks, true, |(r_start, r_end, c_slice, w_slice)| {
            remap_chunk(r_start, r_end, c_slice, w_slice);
        });
    } else if nnz > 0 {
        remap_chunk(0, n, &mut new_col_idx, &mut new_w);
    }

    CsrPair {
        row_ptr: new_row_ptr,
        col_idx: new_col_idx,
        w: new_w,
    }
}

// ---------------------------------------------------------------------------
// Small dense linear solvers & geodesic normal-coordinate WLS
// ---------------------------------------------------------------------------

/// Solve `A * x = b` for an `M x M` matrix (`M <= 5`) using Gaussian elimination with
/// partial pivoting. Returns `None` if singular or ill-conditioned.
fn solve_small_system<const M: usize>(mut a: [[f64; M]; M], mut b: [f64; M]) -> Option<[f64; M]> {
    for k in 0..M {
        let mut piv = k;
        let mut max_val = a[k][k].abs();
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            let v = row[k].abs();
            if v > max_val {
                max_val = v;
                piv = i;
            }
        }
        if !max_val.is_finite() || max_val < 1.0e-13 {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let inv_diag = 1.0 / a[k][k];
        for i in (k + 1)..M {
            let factor = a[i][k] * inv_diag;
            if factor == 0.0 {
                continue;
            }
            for j in (k + 1)..M {
                a[i][j] -= factor * a[k][j];
            }
            b[i] -= factor * b[k];
        }
    }
    let mut x = [0.0; M];
    for k in (0..M).rev() {
        let mut sum = b[k];
        for j in (k + 1)..M {
            sum -= a[k][j] * x[j];
        }
        x[k] = sum / a[k][k];
        if !x[k].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Invert a symmetric `M x M` normal matrix (`M <= 5`) by solving `M` RHS columns.
fn invert_small_matrix<const M: usize>(a: [[f64; M]; M]) -> Option<[[f64; M]; M]> {
    let mut inv = [[0.0; M]; M];
    for col in 0..M {
        let mut e = [0.0; M];
        e[col] = 1.0;
        let sol = solve_small_system(a, e)?;
        for row in 0..M {
            inv[row][col] = sol[row];
        }
    }
    Some(inv)
}

/// Result of a geodesic normal-coordinate WLS stencil fit around node `i`.
struct LocalWlsWeights {
    /// Neighbor indices (excluding center `i`).
    nbrs: Vec<u32>,
    /// Gradient weights `(w_gx, w_gy)` applied to `(f_j - f_i)` on the unit sphere.
    grad: Vec<[f64; 2]>,
    /// Optional Laplacian weights `w_lap` applied to `(f_j - f_i)` on the unit sphere.
    lap: Option<Vec<f64>>,
    /// Parallel-transported divergence/curl coefficients `(w_du, w_dv)` applied to `(u_j, v_j)`
    /// plus center self-weights `(self_du, self_dv)` for `(u_i, v_i)`.
    div: Vec<[f64; 2]>,
    div_self: [f64; 2],
}

struct WlsWorkSlices<'a> {
    basis: &'a mut [[f64; 5]],
    weights: &'a mut [f64],
    grad: &'a mut [[f64; 2]],
    lap: Option<&'a mut [f64]>,
    div: Option<&'a mut [[f64; 2]]>,
}

fn collect_geodesic_wls_neighbors(
    p_i: [f64; 3],
    e_lon_i: [f64; 3],
    e_lat_i: [f64; 3],
    candidates: &[(u32, f64, f64)],
    nbrs: &mut [u32],
    xy: &mut [(f64, f64, f64)],
    nbr_latlon: &mut [(f64, f64)],
) -> (usize, f64) {
    let mut m = 0_usize;
    let mut h_sum = 0.0_f64;
    for &(j, lat_j, lon_j) in candidates.iter().take(nbrs.len()) {
        let p_j = latlon_to_unit_xyz(lat_j, lon_j);
        if let Some((x, y)) = geodesic_normal_xy(p_i, e_lon_i, e_lat_i, p_j) {
            let r = (x * x + y * y).sqrt();
            if r > 1.0e-12 && r.is_finite() {
                nbrs[m] = j;
                xy[m] = (x, y, r);
                nbr_latlon[m] = (lat_j, lon_j);
                h_sum += r;
                m += 1;
            }
        }
    }
    (m, (h_sum / (m.max(1) as f64)).max(1.0e-12))
}

fn solve_geodesic_wls_in_place(
    p_i: [f64; 3],
    e_lon_i: [f64; 3],
    e_lat_i: [f64; 3],
    xy: &[(f64, f64, f64)],
    nbr_latlon: &[(f64, f64)],
    h: f64,
    work: &mut WlsWorkSlices<'_>,
) -> (bool, [f64; 2]) {
    let m = xy.len();
    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;
    let mut has_lap = false;
    let mut solved_quad = false;

    if m >= 6 {
        let mut ata = [[0.0_f64; 5]; 5];
        for (k, &(x, y, r)) in xy.iter().enumerate() {
            let xs = x * inv_h;
            let ys = y * inv_h;
            let b = [xs, ys, 0.5 * xs * xs, xs * ys, 0.5 * ys * ys];
            let rs = r * inv_h;
            let w = 1.0 / (rs * rs + 0.05);
            work.basis[k] = b;
            work.weights[k] = w;
            for r_idx in 0..5 {
                let wb = w * b[r_idx];
                for c_idx in 0..5 {
                    ata[r_idx][c_idx] += wb * b[c_idx];
                }
            }
        }
        if let Some(inv_a) = invert_small_matrix::<5>(ata) {
            let mut ok = true;
            for k in 0..m {
                let b = work.basis[k];
                let w = work.weights[k];
                let mut gx = 0.0;
                let mut gy = 0.0;
                let mut lp = 0.0;
                for q in 0..5 {
                    let wbq = w * b[q];
                    gx += inv_a[0][q] * wbq;
                    gy += inv_a[1][q] * wbq;
                    if work.lap.is_some() {
                        lp += (inv_a[2][q] + inv_a[4][q]) * wbq;
                    }
                }
                let gx_u = gx * inv_h;
                let gy_u = gy * inv_h;
                if !gx_u.is_finite() || !gy_u.is_finite() {
                    ok = false;
                    break;
                }
                work.grad[k] = [gx_u, gy_u];
                if let Some(lap_s) = work.lap.as_deref_mut() {
                    let lp_u = lp * inv_h2;
                    if !lp_u.is_finite() {
                        ok = false;
                        break;
                    }
                    lap_s[k] = lp_u;
                }
            }
            // Guard against wild extrapolation weights on near-collinear coastal stencils
            let max_g = work.grad[..m]
                .iter()
                .map(|g| g[0].abs().max(g[1].abs()))
                .fold(0.0_f64, f64::max);
            if ok && max_g <= 50.0 * inv_h {
                solved_quad = true;
                has_lap = work.lap.is_some();
            }
        }
    }

    if !solved_quad {
        // 2x2 linear WLS fallback
        let mut a00 = 0.0;
        let mut a01 = 0.0;
        let mut a11 = 0.0;
        for (k, &(x, y, r)) in xy.iter().enumerate() {
            let xs = x * inv_h;
            let ys = y * inv_h;
            let rs = r * inv_h;
            let w = 1.0 / (rs * rs + 0.05);
            work.weights[k] = w;
            a00 += w * xs * xs;
            a01 += w * xs * ys;
            a11 += w * ys * ys;
        }
        let det = a00 * a11 - a01 * a01;
        if det > 1.0e-10 * (a00 + a11).powi(2).max(1.0e-20) {
            let inv_det = 1.0 / det;
            let i00 = a11 * inv_det;
            let i01 = -a01 * inv_det;
            let i11 = a00 * inv_det;
            for k in 0..m {
                let xs = xy[k].0 * inv_h;
                let ys = xy[k].1 * inv_h;
                let w = work.weights[k];
                work.grad[k] = [
                    (i00 * xs + i01 * ys) * w * inv_h,
                    (i01 * xs + i11 * ys) * w * inv_h,
                ];
            }
        } else {
            // Rank-1 collinear coastal fallback: project along dominant neighbor direction
            let (x0, y0, r0) = xy[0];
            let inv_r2 = 1.0 / (r0 * r0);
            work.grad[..m].fill([0.0, 0.0]);
            work.grad[0] = [x0 * inv_r2, y0 * inv_r2];
        }
    }

    let mut div_self = [0.0_f64; 2];
    if let Some(div_s) = work.div.as_deref_mut() {
        for (k, &(lat_j, lon_j)) in nbr_latlon.iter().enumerate() {
            let (e_lon_j, e_lat_j, p_j) = geo_basis(lat_j, lon_j);
            let e_lon_tr = parallel_transport(e_lon_j, p_j, p_i);
            let e_lat_tr = parallel_transport(e_lat_j, p_j, p_i);
            let c_uu = dot3(e_lon_tr, e_lon_i);
            let c_uv = dot3(e_lat_tr, e_lon_i);
            let c_vu = dot3(e_lon_tr, e_lat_i);
            let c_vv = dot3(e_lat_tr, e_lat_i);
            let [gx, gy] = work.grad[k];
            div_s[k] = [gx * c_uu + gy * c_vu, gx * c_uv + gy * c_vv];
            div_self[0] -= gx;
            div_self[1] -= gy;
        }
    }

    (has_lap, div_self)
}

/// Compute geodesic normal-coordinate WLS differential weights around `center_idx` using
/// neighbor indices `candidates` (excluding `center_idx`).
///
/// Uses quadratic 5-basis `[x, y, 0.5 x^2, xy, 0.5 y^2]` when `>= 6` well-conditioned
/// neighbors exist (producing `O(h^2)` gradient, divergence, curl, and direct Laplacian),
/// cleanly falling back to linear 2-basis `[x, y]` (or 1D directional projection for a
/// single valid coastal neighbor).
fn compute_geodesic_wls_weights(
    center_lat: f64,
    center_lon: f64,
    candidates: &[(u32, f64, f64)],
    need_div: bool,
    need_lap: bool,
) -> Option<LocalWlsWeights> {
    let cap = candidates.len();
    if cap == 0 {
        return None;
    }
    let (e_lon_i, e_lat_i, p_i) = geo_basis(center_lat, center_lon);
    let mut nbrs = vec![0_u32; cap];
    let mut xy = vec![(0.0_f64, 0.0_f64, 0.0_f64); cap];
    let mut nbr_latlon = vec![(0.0_f64, 0.0_f64); cap];
    let (m, h) = collect_geodesic_wls_neighbors(
        p_i,
        e_lon_i,
        e_lat_i,
        candidates,
        &mut nbrs,
        &mut xy,
        &mut nbr_latlon,
    );
    if m == 0 {
        return None;
    }
    nbrs.truncate(m);
    xy.truncate(m);
    nbr_latlon.truncate(m);

    let mut basis = if m >= 6 {
        vec![[0.0_f64; 5]; m]
    } else {
        Vec::new()
    };
    let mut weights = vec![0.0_f64; m];
    let mut grad = vec![[0.0_f64; 2]; m];
    let mut lap_vec = if need_lap && m >= 6 {
        vec![0.0_f64; m]
    } else {
        Vec::new()
    };
    let mut div = if need_div {
        vec![[0.0_f64; 2]; m]
    } else {
        Vec::new()
    };

    let mut work = WlsWorkSlices {
        basis: &mut basis,
        weights: &mut weights,
        grad: &mut grad,
        lap: (need_lap && m >= 6).then_some(&mut lap_vec[..]),
        div: need_div.then_some(&mut div[..]),
    };
    let (has_lap, div_self) =
        solve_geodesic_wls_in_place(p_i, e_lon_i, e_lat_i, &xy, &nbr_latlon, h, &mut work);

    Some(LocalWlsWeights {
        nbrs,
        grad,
        lap: has_lap.then_some(lap_vec),
        div,
        div_self,
    })
}

/// Maximum neighbor stencil size supported by [`FixedWlsWeights`] on the stack.
const MAX_WLS_NBRS: usize = 16;

/// Stack-allocated geodesic normal-coordinate WLS stencil fit around a node (`<= 16` neighbors),
/// avoiding per-node heap allocations during plan construction.
struct FixedWlsWeights {
    len: usize,
    nbrs: [u32; MAX_WLS_NBRS],
    grad: [[f64; 2]; MAX_WLS_NBRS],
    has_lap: bool,
    lap: [f64; MAX_WLS_NBRS],
    div: [[f64; 2]; MAX_WLS_NBRS],
    div_self: [f64; 2],
}

/// Stack-only equivalent of [`compute_geodesic_wls_weights`] for candidate lists of length
/// `<= MAX_WLS_NBRS`.
fn compute_geodesic_wls_weights_fixed(
    center_lat: f64,
    center_lon: f64,
    candidates: &[(u32, f64, f64)],
    need_div: bool,
    need_lap: bool,
) -> Option<FixedWlsWeights> {
    let (e_lon_i, e_lat_i, p_i) = geo_basis(center_lat, center_lon);
    let mut nbrs = [0_u32; MAX_WLS_NBRS];
    let mut xy = [(0.0_f64, 0.0_f64, 0.0_f64); MAX_WLS_NBRS];
    let mut nbr_latlon = [(0.0_f64, 0.0_f64); MAX_WLS_NBRS];
    let (m, h) = collect_geodesic_wls_neighbors(
        p_i,
        e_lon_i,
        e_lat_i,
        candidates,
        &mut nbrs,
        &mut xy,
        &mut nbr_latlon,
    );
    if m == 0 {
        return None;
    }

    let mut basis = [[0.0_f64; 5]; MAX_WLS_NBRS];
    let mut weights = [0.0_f64; MAX_WLS_NBRS];
    let mut grad = [[0.0_f64; 2]; MAX_WLS_NBRS];
    let mut lap = [0.0_f64; MAX_WLS_NBRS];
    let mut div = [[0.0_f64; 2]; MAX_WLS_NBRS];

    let mut work = WlsWorkSlices {
        basis: &mut basis[..m],
        weights: &mut weights[..m],
        grad: &mut grad[..m],
        lap: (need_lap && m >= 6).then_some(&mut lap[..m]),
        div: need_div.then_some(&mut div[..m]),
    };
    let (has_lap, div_self) = solve_geodesic_wls_in_place(
        p_i,
        e_lon_i,
        e_lat_i,
        &xy[..m],
        &nbr_latlon[..m],
        h,
        &mut work,
    );

    Some(FixedWlsWeights {
        len: m,
        nbrs,
        grad,
        has_lap,
        lap,
        div,
        div_self,
    })
}

/// Evaluate local coastal gradient `(df_dx, df_dy)` on the unit sphere at valid node `i`
/// using only its valid neighbors `valid_nbrs: &[(lat_j, lon_j, f_j)]`.
fn eval_coastal_grad_wls(
    lat_i: f64,
    lon_i: f64,
    f_i: f64,
    valid_nbrs: &[(f64, f64, f64)],
) -> (f64, f64) {
    if valid_nbrs.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let cands: Vec<(u32, f64, f64)> = valid_nbrs
        .iter()
        .enumerate()
        .map(|(k, &(la, lo, _))| (k as u32, la, lo))
        .collect();
    let Some(wls) = compute_geodesic_wls_weights(lat_i, lon_i, &cands, false, false) else {
        return (f64::NAN, f64::NAN);
    };
    let mut gx = 0.0;
    let mut gy = 0.0;
    for (idx, &k_u32) in wls.nbrs.iter().enumerate() {
        let df = valid_nbrs[k_u32 as usize].2 - f_i;
        gx += wls.grad[idx][0] * df;
        gy += wls.grad[idx][1] * df;
    }
    (gx, gy)
}

/// Evaluate local coastal divergence on the unit sphere at valid node `i` using only
/// its valid neighbors `valid_nbrs: &[(lat_j, lon_j, u_j, v_j)]`.
fn eval_coastal_div_wls(
    lat_i: f64,
    lon_i: f64,
    u_i: f64,
    v_i: f64,
    valid_nbrs: &[(f64, f64, f64, f64)],
) -> f64 {
    if valid_nbrs.is_empty() {
        return f64::NAN;
    }
    let cands: Vec<(u32, f64, f64)> = valid_nbrs
        .iter()
        .enumerate()
        .map(|(k, &(la, lo, _, _))| (k as u32, la, lo))
        .collect();
    let Some(wls) = compute_geodesic_wls_weights(lat_i, lon_i, &cands, true, false) else {
        return f64::NAN;
    };
    let mut acc = wls.div_self[0] * u_i + wls.div_self[1] * v_i;
    for (idx, &k_u32) in wls.nbrs.iter().enumerate() {
        let (_, _, uj, vj) = valid_nbrs[k_u32 as usize];
        acc += wls.div[idx][0] * uj + wls.div[idx][1] * vj;
    }
    acc
}

/// Evaluate local coastal Laplacian on the unit sphere at valid node `i` using valid
/// neighbors `valid_nbrs: &[(lat_j, lon_j, f_j)]`. Uses quadratic 5x5 WLS when enough
/// well-conditioned valid neighbors exist, falling back to isotropic valid-neighbor
/// diffusion (constant-exact, zero invalid bleed).
fn eval_coastal_lap_wls(lat_i: f64, lon_i: f64, f_i: f64, valid_nbrs: &[(f64, f64, f64)]) -> f64 {
    if valid_nbrs.is_empty() {
        return f64::NAN;
    }
    let cands: Vec<(u32, f64, f64)> = valid_nbrs
        .iter()
        .enumerate()
        .map(|(k, &(la, lo, _))| (k as u32, la, lo))
        .collect();
    if let Some(wls) = compute_geodesic_wls_weights(lat_i, lon_i, &cands, false, true) {
        if let Some(lap_w) = wls.lap {
            let mut acc = 0.0;
            for (idx, &k_u32) in wls.nbrs.iter().enumerate() {
                acc += lap_w[idx] * (valid_nbrs[k_u32 as usize].2 - f_i);
            }
            return acc;
        }
    }
    // Fallback Neumann-consistent isotropic difference when < 6 valid neighbors
    let p_i = latlon_to_unit_xyz(lat_i, lon_i);
    let mut acc = 0.0;
    let mut w_sum = 0.0;
    for &(la, lo, fj) in valid_nbrs {
        let d = sph_arc_rad(p_i, latlon_to_unit_xyz(la, lo));
        if d > 1.0e-12 {
            let inv_d2 = 1.0 / (d * d);
            acc += inv_d2 * (fj - f_i);
            w_sum += 1.0;
        }
    }
    if w_sum > 0.0 {
        (4.0 / w_sum) * acc
    } else {
        f64::NAN
    }
}

// ---------------------------------------------------------------------------
// Engine 1: Separable Regular Grid Plan (F* and LL*)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RegularPlan {
    nlat: usize,
    nlon: usize,
    npoints: usize,
    lat_asc: bool,
    lon_desc: bool,
    is_periodic_lon: bool,
    has_north_pole_row: bool,
    has_south_pole_row: bool,
    north_polar_boundary: bool,
    south_polar_boundary: bool,
    /// Descending north-to-south latitudes \[rad\] (length `nlat`).
    lats_desc: Vec<f64>,
    /// `cos(lats_desc[r])` (length `nlat`).
    cos_lat: Vec<f64>,
    /// Ascending west-to-east longitudes \[rad\] (length `nlon`).
    lons_asc: Vec<f64>,
    /// Latitude band edges \[rad\], descending (length `nlat + 1`).
    lat_edges_desc: Vec<f64>,
    /// `sin(edge_n) - sin(edge_s)` per descending row (length `nlat`).
    dz: Vec<f64>,
    /// `edge_n - edge_s` \[rad\] per descending row (length `nlat`).
    dphi_band: Vec<f64>,
    /// Longitude cell width `lon_edges[c+1] - lon_edges[c]` \[rad\] (length `nlon`).
    dlon_cell: Vec<f64>,
    /// Distance between adjacent longitude centers `lons_asc[c+1] - lons_asc[c]` (length `nlon`,
    /// where entry `nlon - 1` is the periodic wrap step if `is_periodic_lon`, else `0.0`).
    dlon_step: Vec<f64>,
    /// Longitude cell width used by per-cell stencils. Equal to `dlon_cell` except for a
    /// duplicate-seam grid (`lon[last] == lon[0] + 2*pi`), where both seam columns carry the
    /// merged full cell width `dlon_cell[0] + dlon_cell[nlon - 1]` (area sums keep `dlon_cell`).
    dlon_op: Vec<f64>,
    /// West neighbor of column `0` on a periodic ring (`nlon - 1`, or `nlon - 2` when the last
    /// column duplicates the first one).
    seam_west: usize,
    /// East neighbor of column `nlon - 1` on a periodic ring (`0`, or `1` for a duplicate seam).
    seam_east: usize,
    /// Exact linear interpolation weight on the interior interface `r <-> r+1` for row `r+1`
    /// (`alpha = (lat[r] - edge_s[r]) / (lat[r] - lat[r+1])`, length `nlat - 1`).
    ns_alpha: Vec<f64>,
    /// Exact across-pole longitude shift info for each column `c` (`lon + pi`):
    /// `(c0, c1, frac)` where `val(lon + pi) = (1-frac)*v[c0] + frac*v[c1]`.
    opp_lon: Vec<(usize, usize, f64)>,
    /// Exact `+pi/2` and `-pi/2` longitude shift info for exact pole row `df_dx`.
    plus90_lon: Vec<(usize, usize, f64)>,
    minus90_lon: Vec<(usize, usize, f64)>,
    /// Polar boundary user flat indices (for `poles_missing_values = true`).
    polar_nodes: Vec<u32>,
}

impl RegularPlan {
    fn build_gaussian(
        lats_rad: &[f64],
        nlon: usize,
        lon0_rad: f64,
        lat_bounds_rad: Option<&[f64]>,
    ) -> Result<Self> {
        if nlon < 3 {
            return Err(FullposError::InvalidGrid(format!(
                "regular Gaussian grid requires nlon >= 3, got {nlon}"
            )));
        }
        let dlon = TWO_PI / (nlon as f64);
        let lons_rad: Vec<f64> = (0..nlon).map(|k| lon0_rad + (k as f64) * dlon).collect();
        let lon_bounds: Vec<f64> = (0..=nlon)
            .map(|k| lon0_rad + (k as f64 - 0.5) * dlon)
            .collect();
        Self::build_common(lats_rad, &lons_rad, lat_bounds_rad, Some(&lon_bounds), true)
    }

    fn build_latlon(
        lats_rad: &[f64],
        lons_rad: &[f64],
        lat_bounds_rad: Option<&[f64]>,
        lon_bounds_rad: Option<&[f64]>,
    ) -> Result<Self> {
        Self::build_common(lats_rad, lons_rad, lat_bounds_rad, lon_bounds_rad, false)
    }

    fn build_common(
        lats_rad: &[f64],
        lons_rad: &[f64],
        lat_bounds_rad: Option<&[f64]>,
        lon_bounds_rad: Option<&[f64]>,
        is_gaussian: bool,
    ) -> Result<Self> {
        let lat_asc = check_monotonic_lats(lats_rad)?;
        let lon_desc = check_monotonic_lons(lons_rad)?;
        let nlat = lats_rad.len();
        let nlon = lons_rad.len();
        let npoints = nlat
            .checked_mul(nlon)
            .ok_or_else(|| FullposError::InvalidGrid("RegularPlan npoints overflow".to_string()))?;
        if npoints > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "RegularPlan npoints exceeds u32 index limit".to_string(),
            ));
        }

        let lats_desc: Vec<f64> = if lat_asc {
            lats_rad.iter().rev().copied().collect()
        } else {
            lats_rad.to_vec()
        };
        let lons_asc: Vec<f64> = if lon_desc {
            lons_rad.iter().rev().copied().collect()
        } else {
            lons_rad.to_vec()
        };

        let lat_edges_desc = match lat_bounds_rad {
            Some(b) => normalize_explicit_lat_bounds_desc(b, nlat, lat_asc)?,
            None => {
                if is_gaussian {
                    infer_gaussian_lat_bounds_desc(&lats_desc)
                } else {
                    infer_regular_lat_bounds_desc(&lats_desc)
                }
            }
        };
        let lon_edges_asc = match lon_bounds_rad {
            Some(b) => normalize_explicit_lon_bounds_asc(b, nlon, lon_desc, false)?,
            None => infer_regular_lon_bounds_asc(&lons_asc)?,
        };

        let total_dlon = lon_edges_asc[nlon] - lon_edges_asc[0];
        let lon_tol_rad = runtime_config::mir_351_tol_rad();
        // Duplicate-seam grid (`[0..360]` / `[-180..180]`): the last center repeats the first one
        // one full turn later, so the ring has only `nlon - 1` distinct columns.
        let dup_seam =
            nlon >= 3 && ((lons_asc[nlon - 1] - lons_asc[0]) - TWO_PI).abs() <= lon_tol_rad;
        let is_periodic_lon =
            (total_dlon - TWO_PI).abs() <= lon_tol_rad && nlon - usize::from(dup_seam) >= 3;
        let dup_seam = dup_seam && is_periodic_lon;
        let pole_tol_rad = runtime_config::nabla_pole_tol_rad();

        let cos_lat: Vec<f64> = lats_desc
            .iter()
            .map(|&phi| {
                if (HALF_PI - phi.abs()).abs() <= pole_tol_rad {
                    0.0
                } else {
                    phi.cos()
                }
            })
            .collect();
        let dz: Vec<f64> = (0..nlat)
            .map(|r| (lat_edges_desc[r].sin() - lat_edges_desc[r + 1].sin()).max(0.0))
            .collect();
        let dphi_band: Vec<f64> = (0..nlat)
            .map(|r| lat_edges_desc[r] - lat_edges_desc[r + 1])
            .collect();
        let dlon_cell: Vec<f64> = (0..nlon)
            .map(|c| lon_edges_asc[c + 1] - lon_edges_asc[c])
            .collect();
        let mut dlon_step = vec![0.0_f64; nlon];
        for c in 0..(nlon - 1) {
            dlon_step[c] = lons_asc[c + 1] - lons_asc[c];
        }
        if is_periodic_lon {
            dlon_step[nlon - 1] = if dup_seam {
                // East step of the duplicated seam column equals that of column 0.
                dlon_step[0]
            } else {
                (lons_asc[0] + TWO_PI) - lons_asc[nlon - 1]
            };
        }
        let mut dlon_op = dlon_cell.clone();
        if dup_seam {
            let merged = dlon_cell[0] + dlon_cell[nlon - 1];
            dlon_op[0] = merged;
            dlon_op[nlon - 1] = merged;
        }
        let seam_west = if dup_seam { nlon - 2 } else { nlon - 1 };
        let seam_east = usize::from(dup_seam);

        let ns_alpha: Vec<f64> = (0..(nlat - 1))
            .map(|r| {
                let denom = lats_desc[r] - lats_desc[r + 1];
                ((lats_desc[r] - lat_edges_desc[r + 1]) / denom).clamp(0.0, 1.0)
            })
            .collect();

        let has_north_pole_row = (HALF_PI - lats_desc[0]).abs() <= pole_tol_rad;
        let has_south_pole_row = (HALF_PI + lats_desc[nlat - 1]).abs() <= pole_tol_rad;
        let north_polar_boundary = (HALF_PI - lat_edges_desc[0]).abs() <= 1.0e-6;
        let south_polar_boundary = (HALF_PI + lat_edges_desc[nlat]).abs() <= 1.0e-6;

        let build_lon_shift = |shift: f64| -> Vec<(usize, usize, f64)> {
            if !is_periodic_lon {
                return Vec::new();
            }
            let lon0 = lons_asc[0];
            (0..nlon)
                .map(|c| {
                    let target = (lons_asc[c] + shift - lon0).rem_euclid(TWO_PI);
                    // Locate the first bracketing column `k` (`target <= lons_asc[k + 1] - lon0`)
                    // in ascending periodic `lons_asc - lon0` by binary search (`O(log nlon)`);
                    // `nlon - 1` means the wrap-around bracket.
                    let c0 = lons_asc[1..].partition_point(|&l| (l - lon0) + 1.0e-12 < target);
                    let c1 = (c0 + 1) % nlon;
                    let a = lons_asc[c0] - lon0;
                    let step = dlon_step[c0].max(1.0e-15);
                    let frac = ((target - a).rem_euclid(TWO_PI) / step).clamp(0.0, 1.0);
                    if frac < 1.0e-12 {
                        (c0, c0, 0.0)
                    } else if (1.0 - frac) < 1.0e-12 {
                        (c1, c1, 0.0)
                    } else {
                        (c0, c1, frac)
                    }
                })
                .collect()
        };

        let opp_lon = build_lon_shift(PI);
        let plus90_lon = build_lon_shift(HALF_PI);
        let minus90_lon = build_lon_shift(-HALF_PI);

        let mut polar_nodes = Vec::new();
        if north_polar_boundary {
            let ur = if lat_asc { nlat - 1 } else { 0 };
            for c in 0..nlon {
                polar_nodes.push((ur * nlon + c) as u32);
            }
        }
        if south_polar_boundary {
            let ur = if lat_asc { 0 } else { nlat - 1 };
            for c in 0..nlon {
                polar_nodes.push((ur * nlon + c) as u32);
            }
        }

        Ok(Self {
            nlat,
            nlon,
            npoints,
            lat_asc,
            lon_desc,
            is_periodic_lon,
            has_north_pole_row,
            has_south_pole_row,
            north_polar_boundary,
            south_polar_boundary,
            lats_desc,
            cos_lat,
            lons_asc,
            lat_edges_desc,
            dz,
            dphi_band,
            dlon_cell,
            dlon_step,
            dlon_op,
            seam_west,
            seam_east,
            ns_alpha,
            opp_lon,
            plus90_lon,
            minus90_lon,
            polar_nodes,
        })
    }

    /// West neighbor column of `c` on a periodic ring (skips the duplicated seam column).
    #[inline]
    fn col_w(&self, c: usize) -> usize {
        if c == 0 {
            self.seam_west
        } else {
            c - 1
        }
    }

    /// East neighbor column of `c` on a periodic ring (skips the duplicated seam column).
    #[inline]
    fn col_e(&self, c: usize) -> usize {
        if c + 1 == self.nlon {
            self.seam_east
        } else {
            c + 1
        }
    }

    #[inline]
    fn user_idx(&self, r_desc: usize, c_asc: usize) -> usize {
        let ur = if self.lat_asc {
            self.nlat - 1 - r_desc
        } else {
            r_desc
        };
        let uc = if self.lon_desc {
            self.nlon - 1 - c_asc
        } else {
            c_asc
        };
        ur * self.nlon + uc
    }

    fn cell_areas_unit(&self) -> Vec<f64> {
        let mut areas = vec![0.0_f64; self.npoints];
        for r in 0..self.nlat {
            let dz_r = self.dz[r];
            for c in 0..self.nlon {
                areas[self.user_idx(r, c)] = dz_r * self.dlon_cell[c];
            }
        }
        areas
    }

    #[inline]
    fn sample_shifted_asc(row: &[f64], shift: &[(usize, usize, f64)], c: usize) -> f64 {
        let (c0, c1, frac) = shift[c];
        let v0 = row[c0];
        if frac == 0.0 {
            v0
        } else {
            v0 + frac * (row[c1] - v0)
        }
    }

    #[inline]
    fn sample_shifted_masked<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        r: usize,
        shift: &[(usize, usize, f64)],
        c: usize,
    ) -> Option<f64> {
        let (c0, c1, frac) = shift[c];
        let i0 = self.user_idx(r, c0);
        if !point_valid_scalar(f, mask, i0) {
            return None;
        }
        let v0 = f[i0].to_f64();
        if frac == 0.0 {
            Some(v0)
        } else {
            let i1 = self.user_idx(r, c1);
            if !point_valid_scalar(f, mask, i1) {
                return None;
            }
            Some(v0 + frac * (f[i1].to_f64() - v0))
        }
    }

    fn load_row_asc_f64<T: FullposFloat>(&self, f: &[T], r_desc: usize) -> Vec<f64> {
        let ur = if self.lat_asc {
            self.nlat - 1 - r_desc
        } else {
            r_desc
        };
        let row = &f[ur * self.nlon..(ur + 1) * self.nlon];
        if self.lon_desc {
            row.iter().rev().map(|v| v.to_f64()).collect()
        } else {
            row.iter().map(|v| v.to_f64()).collect()
        }
    }

    fn store_row_asc_f64<T: FullposFloat>(&self, src_asc: &[f64], dst_row: &mut [T]) {
        if self.lon_desc {
            for (dst, &v) in dst_row.iter_mut().rev().zip(src_asc.iter()) {
                *dst = T::from_f64(v);
            }
        } else {
            for (dst, &v) in dst_row.iter_mut().zip(src_asc.iter()) {
                *dst = T::from_f64(v);
            }
        }
    }

    /// 3-point non-uniform Lagrange derivative at `x0` in exact difference form
    /// (bit-exact `0.0` on constant fields).
    #[inline]
    fn lagrange3_deriv(f_plus: f64, f_mid: f64, f_minus: f64, hp: f64, hm: f64) -> f64 {
        let sum = hp + hm;
        (hm / (hp * sum)) * (f_plus - f_mid) + (hp / (hm * sum)) * (f_mid - f_minus)
    }

    /// 3-point one-sided derivative at left boundary `x0` in exact difference form
    /// (bit-exact `0.0` on constant fields).
    #[inline]
    fn lagrange3_left(f0: f64, f1: f64, f2: f64, h1: f64, h2: f64) -> f64 {
        let w1 = h2 / (h1 * (h2 - h1));
        let w2 = -h1 / (h2 * (h2 - h1));
        w1 * (f1 - f0) + w2 * (f2 - f0)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn eval_grad_boundary_row_f64(
        &self,
        is_top: bool,
        r0: &[f64],
        r1: &[f64],
        r2: &[f64],
        inv_r: f64,
        gx_asc: &mut [f64],
        gy_asc: &mut [f64],
    ) {
        let nlat = self.nlat;
        let nlon = self.nlon;
        let r = if is_top { 0 } else { nlat - 1 };
        let is_pole = if is_top {
            self.has_north_pole_row
        } else {
            self.has_south_pole_row
        };
        let cos_r = self.cos_lat[r];
        let inv_cos_r = if cos_r > 0.0 { 1.0 / cos_r } else { 0.0 };

        for c in 0..nlon {
            let fc = r0[c];
            let df_dx = if is_pole {
                if self.is_periodic_lon {
                    let dphi = if is_top {
                        HALF_PI - self.lats_desc[1]
                    } else {
                        self.lats_desc[nlat - 2] + HALF_PI
                    };
                    let fp = Self::sample_shifted_asc(r1, &self.plus90_lon, c);
                    let fm = Self::sample_shifted_asc(r1, &self.minus90_lon, c);
                    (fp - fm) / (2.0 * dphi)
                } else {
                    f64::NAN
                }
            } else if self.is_periodic_lon {
                let c_w = self.col_w(c);
                let c_e = self.col_e(c);
                Self::lagrange3_deriv(r0[c_e], fc, r0[c_w], self.dlon_step[c], self.dlon_step[c_w])
                    * inv_cos_r
            } else if c == 0 {
                let h1 = self.dlon_step[0];
                if nlon >= 3 {
                    Self::lagrange3_left(fc, r0[1], r0[2], h1, self.lons_asc[2] - self.lons_asc[0])
                        * inv_cos_r
                } else {
                    ((r0[1] - fc) / h1) * inv_cos_r
                }
            } else if c + 1 == nlon {
                let h1 = self.dlon_step[nlon - 2];
                if nlon >= 3 {
                    let h2 = self.lons_asc[nlon - 1] - self.lons_asc[nlon - 3];
                    -Self::lagrange3_left(fc, r0[nlon - 2], r0[nlon - 3], h1, h2) * inv_cos_r
                } else {
                    ((fc - r0[nlon - 2]) / h1) * inv_cos_r
                }
            } else {
                Self::lagrange3_deriv(
                    r0[c + 1],
                    fc,
                    r0[c - 1],
                    self.dlon_step[c],
                    self.dlon_step[c - 1],
                ) * inv_cos_r
            };

            let df_dy = if is_top {
                let hm = self.lats_desc[0] - self.lats_desc[1];
                if is_pole {
                    if self.is_periodic_lon {
                        let dphi = HALF_PI - self.lats_desc[1];
                        (Self::sample_shifted_asc(r1, &self.opp_lon, c) - r1[c]) / (2.0 * dphi)
                    } else {
                        (fc - r1[c]) / hm
                    }
                } else if self.north_polar_boundary && self.is_periodic_lon {
                    let hp = 2.0 * (HALF_PI - self.lats_desc[0]);
                    let f_opp = Self::sample_shifted_asc(r0, &self.opp_lon, c);
                    Self::lagrange3_deriv(f_opp, fc, r1[c], hp, hm)
                } else if nlat >= 3 {
                    -Self::lagrange3_left(
                        fc,
                        r1[c],
                        r2[c],
                        hm,
                        self.lats_desc[0] - self.lats_desc[2],
                    )
                } else {
                    (fc - r1[c]) / hm
                }
            } else {
                let hp = self.lats_desc[nlat - 2] - self.lats_desc[nlat - 1];
                if is_pole {
                    if self.is_periodic_lon {
                        let dphi = self.lats_desc[nlat - 2] + HALF_PI;
                        (r1[c] - Self::sample_shifted_asc(r1, &self.opp_lon, c)) / (2.0 * dphi)
                    } else {
                        (r1[c] - fc) / hp
                    }
                } else if self.south_polar_boundary && self.is_periodic_lon {
                    let hm = 2.0 * (HALF_PI + self.lats_desc[nlat - 1]);
                    let f_opp = Self::sample_shifted_asc(r0, &self.opp_lon, c);
                    Self::lagrange3_deriv(r1[c], fc, f_opp, hp, hm)
                } else if nlat >= 3 {
                    let h2 = self.lats_desc[nlat - 3] - self.lats_desc[nlat - 1];
                    Self::lagrange3_left(fc, r1[c], r2[c], hp, h2)
                } else {
                    (r1[c] - fc) / hp
                }
            };

            gx_asc[c] = df_dx * inv_r;
            gy_asc[c] = df_dy * inv_r;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn eval_div_boundary_row_f64(
        &self,
        is_top: bool,
        u0: &[f64],
        v0: &[f64],
        v1: &[f64],
        inv_r: f64,
        out_asc: &mut [f64],
    ) {
        let nlat = self.nlat;
        let nlon = self.nlon;
        let r = if is_top { 0 } else { nlat - 1 };
        let is_pole = if is_top {
            self.has_north_pole_row
        } else {
            self.has_south_pole_row
        };

        if is_pole {
            let cos_f = if is_top {
                self.lat_edges_desc[1].cos()
            } else {
                self.lat_edges_desc[r].cos()
            };
            let alpha = if is_top {
                self.ns_alpha[0]
            } else {
                self.ns_alpha[r - 1]
            };
            let mut flux_sum = 0.0_f64;
            let mut area_sum = 0.0_f64;
            let dz_r = self.dz[r];
            for c in 0..nlon {
                let v_face = if is_top {
                    (1.0 - alpha) * v0[c] + alpha * v1[c]
                } else {
                    (1.0 - alpha) * v1[c] + alpha * v0[c]
                };
                if is_top {
                    flux_sum -= self.dlon_cell[c] * cos_f * v_face;
                } else {
                    flux_sum += self.dlon_cell[c] * cos_f * v_face;
                }
                area_sum += dz_r * self.dlon_cell[c];
            }
            out_asc.fill((flux_sum / area_sum) * inv_r);
            return;
        }

        let dz_r = self.dz[r];
        let dphi_r = self.dphi_band[r];
        let cos_n = if is_top && self.north_polar_boundary {
            0.0
        } else {
            self.lat_edges_desc[r].cos()
        };
        let cos_s = if !is_top && self.south_polar_boundary {
            0.0
        } else {
            self.lat_edges_desc[r + 1].cos()
        };

        for c in 0..nlon {
            let dlon_c = self.dlon_op[c];
            let inv_area = 1.0 / (dz_r * dlon_c);
            let ew_div = if self.is_periodic_lon {
                let cw = self.col_w(c);
                let ce = self.col_e(c);
                dphi_r * 0.5 * (u0[ce] - u0[cw]) * inv_area
            } else if c == 0 {
                dphi_r * (u0[1] - u0[0]) * inv_area
            } else if c + 1 == nlon {
                dphi_r * (u0[nlon - 1] - u0[nlon - 2]) * inv_area
            } else {
                dphi_r * 0.5 * (u0[c + 1] - u0[c - 1]) * inv_area
            };
            let (flux_n, flux_s) = if is_top {
                let a = self.ns_alpha[0];
                let fs = dlon_c * cos_s * ((1.0 - a) * v0[c] + a * v1[c]);
                let fn_ = if self.north_polar_boundary {
                    0.0
                } else {
                    let v_ext = v0[c]
                        + (self.lat_edges_desc[0] - self.lats_desc[0])
                            / (self.lats_desc[0] - self.lats_desc[1])
                            * (v0[c] - v1[c]);
                    dlon_c * cos_n * v_ext
                };
                (fn_, fs)
            } else {
                let a = self.ns_alpha[nlat - 2];
                let fn_ = dlon_c * cos_n * ((1.0 - a) * v1[c] + a * v0[c]);
                let fs = if self.south_polar_boundary {
                    0.0
                } else {
                    let v_ext = v0[c]
                        + (self.lat_edges_desc[nlat] - self.lats_desc[nlat - 1])
                            / (self.lats_desc[nlat - 2] - self.lats_desc[nlat - 1])
                            * (v1[c] - v0[c]);
                    dlon_c * cos_s * v_ext
                };
                (fn_, fs)
            };
            out_asc[c] = (ew_div + (flux_n - flux_s) * inv_area) * inv_r;
        }
    }

    #[inline]
    fn extrap_north_boundary_df(&self, f0: f64, f1: f64, f2: f64) -> f64 {
        let h1 = self.lats_desc[0] - self.lats_desc[1];
        let h2 = self.lats_desc[1] - self.lats_desc[2];
        let d_s = (f0 - f1) / h1;
        let d_s2 = (f1 - f2) / h2;
        let d2 = 2.0 * (d_s - d_s2) / (h1 + h2);
        let delta_n = self.lat_edges_desc[0] - 0.5 * (self.lats_desc[0] + self.lats_desc[1]);
        d_s + delta_n * d2
    }

    #[inline]
    fn extrap_south_boundary_df(&self, f0: f64, f1: f64, f2: f64) -> f64 {
        let nlat = self.nlat;
        let h1 = self.lats_desc[nlat - 2] - self.lats_desc[nlat - 1];
        let h2 = self.lats_desc[nlat - 3] - self.lats_desc[nlat - 2];
        let d_n = (f1 - f0) / h1;
        let d_n2 = (f2 - f1) / h2;
        let d2 = 2.0 * (d_n2 - d_n) / (h1 + h2);
        let delta_s =
            0.5 * (self.lats_desc[nlat - 2] + self.lats_desc[nlat - 1]) - self.lat_edges_desc[nlat];
        d_n - delta_s * d2
    }

    #[inline(never)]
    fn eval_lap_boundary_row_f64(
        &self,
        is_top: bool,
        r0: &[f64],
        r1: &[f64],
        r2: &[f64],
        inv_r2: f64,
        out_asc: &mut [f64],
    ) {
        let nlat = self.nlat;
        let nlon = self.nlon;
        let r = if is_top { 0 } else { nlat - 1 };
        let is_pole = if is_top {
            self.has_north_pole_row
        } else {
            self.has_south_pole_row
        };
        if is_pole {
            let cos_f = if is_top {
                self.lat_edges_desc[1].cos()
            } else {
                self.lat_edges_desc[r].cos()
            };
            let dphi = if is_top {
                self.lats_desc[0] - self.lats_desc[1]
            } else {
                self.lats_desc[r - 1] - self.lats_desc[r]
            };
            let mut flux_sum = 0.0_f64;
            let mut area_sum = 0.0_f64;
            let dz_r = self.dz[r];
            for c in 0..nlon {
                flux_sum += (self.dlon_cell[c] * cos_f / dphi) * (r1[c] - r0[c]);
                area_sum += dz_r * self.dlon_cell[c];
            }
            out_asc.fill((flux_sum / area_sum) * inv_r2);
            return;
        }

        let dz_r = self.dz[r];
        let dphi_r = self.dphi_band[r];
        let inv_cos_r = if self.cos_lat[r] > 0.0 {
            1.0 / self.cos_lat[r]
        } else {
            0.0
        };
        let cos_n = if is_top && self.north_polar_boundary {
            0.0
        } else {
            self.lat_edges_desc[r].cos()
        };
        let cos_s = if !is_top && self.south_polar_boundary {
            0.0
        } else {
            self.lat_edges_desc[r + 1].cos()
        };

        for c in 0..nlon {
            let fc = r0[c];
            let dlon_c = self.dlon_op[c];
            let area = dz_r * dlon_c;
            let mut flux = 0.0_f64;
            if self.is_periodic_lon {
                let cw = self.col_w(c);
                let ce = self.col_e(c);
                flux += ((dphi_r * inv_cos_r) / self.dlon_step[c]) * (r0[ce] - fc)
                    + ((dphi_r * inv_cos_r) / self.dlon_step[cw]) * (r0[cw] - fc);
            } else if c > 0 && c + 1 < nlon {
                flux += ((dphi_r * inv_cos_r) / self.dlon_step[c]) * (r0[c + 1] - fc)
                    + ((dphi_r * inv_cos_r) / self.dlon_step[c - 1]) * (r0[c - 1] - fc);
            } else if c == 0 && nlon >= 3 {
                let h1 = self.dlon_step[0];
                let h2 = self.dlon_step[1];
                let d2f = 2.0 * ((r0[2] - r0[1]) / h2 - (r0[1] - fc) / h1) / (h1 + h2);
                flux += area * d2f * inv_cos_r * inv_cos_r;
            } else if c + 1 == nlon && nlon >= 3 {
                let h1 = self.dlon_step[nlon - 2];
                let h2 = self.dlon_step[nlon - 3];
                let d2f = 2.0 * ((fc - r0[nlon - 2]) / h1 - (r0[nlon - 2] - r0[nlon - 3]) / h2)
                    / (h1 + h2);
                flux += area * d2f * inv_cos_r * inv_cos_r;
            }

            if is_top {
                let gs = dlon_c * cos_s / (self.lats_desc[0] - self.lats_desc[1]);
                flux += gs * (r1[c] - fc);
                if !self.north_polar_boundary && nlat >= 3 {
                    let df_n = self.extrap_north_boundary_df(fc, r1[c], r2[c]);
                    flux += dlon_c * cos_n * df_n;
                }
            } else {
                let gn = dlon_c * cos_n / (self.lats_desc[nlat - 2] - self.lats_desc[nlat - 1]);
                flux += gn * (r1[c] - fc);
                if !self.south_polar_boundary && nlat >= 3 {
                    let df_s = self.extrap_south_boundary_df(fc, r1[c], r2[c]);
                    flux -= dlon_c * cos_s * df_s;
                }
            }
            out_asc[c] = (flux / area) * inv_r2;
        }
    }

    fn apply_gradient_finite<T: FullposFloat>(
        &self,
        f: &[T],
        inv_r: f64,
        out_x: &mut [T],
        out_y: &mut [T],
    ) {
        let nlat = self.nlat;
        let nlon = self.nlon;
        let strip = REGULAR_STRIP_ROWS;

        run_chunks_2(
            out_x,
            out_y,
            strip * nlon,
            should_parallelize(self.npoints),
            &|chunk_idx, gx_chunk, gy_chunk| {
                let ur_start = chunk_idx * strip;
                let nrows = gx_chunk.len() / nlon;
                for dr in 0..nrows {
                    let ur = ur_start + dr;
                    let r = if self.lat_asc { nlat - 1 - ur } else { ur };
                    let s = dr * nlon;
                    let gx_row = &mut gx_chunk[s..s + nlon];
                    let gy_row = &mut gy_chunk[s..s + nlon];

                    if r == 0 || r + 1 == nlat {
                        let is_top = r == 0;
                        let r0 = self.load_row_asc_f64(f, r);
                        let r1 = self.load_row_asc_f64(f, if is_top { 1 } else { nlat - 2 });
                        let r2 = if nlat >= 3 {
                            self.load_row_asc_f64(f, if is_top { 2 } else { nlat - 3 })
                        } else {
                            Vec::new()
                        };
                        let mut gx_asc = vec![0.0_f64; nlon];
                        let mut gy_asc = vec![0.0_f64; nlon];
                        self.eval_grad_boundary_row_f64(
                            is_top,
                            &r0,
                            &r1,
                            &r2,
                            inv_r,
                            &mut gx_asc,
                            &mut gy_asc,
                        );
                        self.store_row_asc_f64(&gx_asc, gx_row);
                        self.store_row_asc_f64(&gy_asc, gy_row);
                        continue;
                    }

                    // Interior row `1 <= r <= nlat - 2`: zero-branch hot loop
                    let inv_cos_r = (1.0 / self.cos_lat[r]) * inv_r;
                    let hp = self.lats_desc[r - 1] - self.lats_desc[r];
                    let hm = self.lats_desc[r] - self.lats_desc[r + 1];
                    let sum = hp + hm;
                    let wn_y = (hm / (hp * sum)) * inv_r;
                    let ws_y = (hp / (hm * sum)) * inv_r;
                    let rn_off = (if self.lat_asc { nlat - r } else { r - 1 }) * nlon;
                    let rc_off = ur * nlon;
                    let rs_off = (if self.lat_asc { nlat - 2 - r } else { r + 1 }) * nlon;
                    let row_n = &f[rn_off..rn_off + nlon];
                    let row_c = &f[rc_off..rc_off + nlon];
                    let row_s = &f[rs_off..rs_off + nlon];

                    for c in 0..nlon {
                        let uc = if self.lon_desc { nlon - 1 - c } else { c };
                        let fc = row_c[uc].to_f64();
                        let df_dy =
                            wn_y * (row_n[uc].to_f64() - fc) + ws_y * (fc - row_s[uc].to_f64());

                        let df_dx = if self.is_periodic_lon {
                            let cw = self.col_w(c);
                            let ce = self.col_e(c);
                            let uw = if self.lon_desc { nlon - 1 - cw } else { cw };
                            let ue = if self.lon_desc { nlon - 1 - ce } else { ce };
                            Self::lagrange3_deriv(
                                row_c[ue].to_f64(),
                                fc,
                                row_c[uw].to_f64(),
                                self.dlon_step[c],
                                self.dlon_step[cw],
                            ) * inv_cos_r
                        } else if c == 0 {
                            let u1 = if self.lon_desc { nlon - 2 } else { 1 };
                            let h1 = self.dlon_step[0];
                            if nlon >= 3 {
                                let u2 = if self.lon_desc { nlon - 3 } else { 2 };
                                Self::lagrange3_left(
                                    fc,
                                    row_c[u1].to_f64(),
                                    row_c[u2].to_f64(),
                                    h1,
                                    self.lons_asc[2] - self.lons_asc[0],
                                ) * inv_cos_r
                            } else {
                                ((row_c[u1].to_f64() - fc) / h1) * inv_cos_r
                            }
                        } else if c + 1 == nlon {
                            let u1 = if self.lon_desc { 1 } else { nlon - 2 };
                            let h1 = self.dlon_step[nlon - 2];
                            if nlon >= 3 {
                                let u2 = if self.lon_desc { 2 } else { nlon - 3 };
                                -Self::lagrange3_left(
                                    fc,
                                    row_c[u1].to_f64(),
                                    row_c[u2].to_f64(),
                                    h1,
                                    self.lons_asc[nlon - 1] - self.lons_asc[nlon - 3],
                                ) * inv_cos_r
                            } else {
                                ((fc - row_c[u1].to_f64()) / h1) * inv_cos_r
                            }
                        } else {
                            let uw = if self.lon_desc { nlon - c } else { c - 1 };
                            let ue = if self.lon_desc { nlon - 2 - c } else { c + 1 };
                            Self::lagrange3_deriv(
                                row_c[ue].to_f64(),
                                fc,
                                row_c[uw].to_f64(),
                                self.dlon_step[c],
                                self.dlon_step[c - 1],
                            ) * inv_cos_r
                        };

                        gx_row[uc] = T::from_f64(df_dx);
                        gy_row[uc] = T::from_f64(df_dy);
                    }
                }
            },
        );
    }

    #[cold]
    #[inline(never)]
    fn apply_gradient_masked<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        inv_r: f64,
        out_x: &mut [T],
        out_y: &mut [T],
    ) {
        let nlat = self.nlat;
        let nlon = self.nlon;
        let strip = REGULAR_STRIP_ROWS;
        let nan_t = T::from_f64(f64::NAN);

        run_chunks_2(
            out_x,
            out_y,
            strip * nlon,
            should_parallelize(self.npoints),
            &|chunk_idx, gx_chunk, gy_chunk| {
                let ur_start = chunk_idx * strip;
                let nrows = gx_chunk.len() / nlon;
                for dr in 0..nrows {
                    let ur = ur_start + dr;
                    let r = if self.lat_asc { nlat - 1 - ur } else { ur };
                    let s = dr * nlon;
                    let gx_row = &mut gx_chunk[s..s + nlon];
                    let gy_row = &mut gy_chunk[s..s + nlon];

                    let is_np = r == 0 && self.has_north_pole_row;
                    let is_sp = r == nlat - 1 && self.has_south_pole_row;
                    let cos_r = self.cos_lat[r];
                    let inv_cos_r = if cos_r > 0.0 { 1.0 / cos_r } else { 0.0 };

                    for c in 0..nlon {
                        let idx = self.user_idx(r, c);
                        let uc = if self.lon_desc { nlon - 1 - c } else { c };
                        if !point_valid_scalar(f, mask, idx) {
                            gx_row[uc] = nan_t;
                            gy_row[uc] = nan_t;
                            continue;
                        }
                        let fc = f[idx].to_f64();

                        let df_dx = if is_np {
                            if self.is_periodic_lon {
                                let dphi = HALF_PI - self.lats_desc[1];
                                match (
                                    self.sample_shifted_masked(f, mask, 1, &self.plus90_lon, c),
                                    self.sample_shifted_masked(f, mask, 1, &self.minus90_lon, c),
                                ) {
                                    (Some(fp), Some(fm)) => (fp - fm) / (2.0 * dphi),
                                    (Some(fp), None) => (fp - fc) / dphi,
                                    (None, Some(fm)) => (fc - fm) / dphi,
                                    (None, None) => f64::NAN,
                                }
                            } else {
                                f64::NAN
                            }
                        } else if is_sp {
                            if self.is_periodic_lon {
                                let dphi = self.lats_desc[nlat - 2] + HALF_PI;
                                match (
                                    self.sample_shifted_masked(
                                        f,
                                        mask,
                                        nlat - 2,
                                        &self.plus90_lon,
                                        c,
                                    ),
                                    self.sample_shifted_masked(
                                        f,
                                        mask,
                                        nlat - 2,
                                        &self.minus90_lon,
                                        c,
                                    ),
                                ) {
                                    (Some(fp), Some(fm)) => (fp - fm) / (2.0 * dphi),
                                    (Some(fp), None) => (fp - fc) / dphi,
                                    (None, Some(fm)) => (fc - fm) / dphi,
                                    (None, None) => f64::NAN,
                                }
                            } else {
                                f64::NAN
                            }
                        } else if self.is_periodic_lon {
                            let c_w = self.col_w(c);
                            let c_e = self.col_e(c);
                            let hp = self.dlon_step[c];
                            let hm = self.dlon_step[c_w];
                            let ie = self.user_idx(r, c_e);
                            let iw = self.user_idx(r, c_w);
                            let ve = point_valid_scalar(f, mask, ie).then(|| f[ie].to_f64());
                            let vw = point_valid_scalar(f, mask, iw).then(|| f[iw].to_f64());
                            match (ve, vw) {
                                (Some(fe), Some(fw)) => {
                                    Self::lagrange3_deriv(fe, fc, fw, hp, hm) * inv_cos_r
                                }
                                (Some(fe), None) => ((fe - fc) / hp) * inv_cos_r,
                                (None, Some(fw)) => ((fc - fw) / hm) * inv_cos_r,
                                (None, None) => f64::NAN,
                            }
                        } else if c == 0 {
                            let i1 = self.user_idx(r, 1);
                            let h1 = self.dlon_step[0];
                            if point_valid_scalar(f, mask, i1) {
                                let f1 = f[i1].to_f64();
                                if nlon >= 3 && point_valid_scalar(f, mask, self.user_idx(r, 2)) {
                                    let i2 = self.user_idx(r, 2);
                                    let h2 = self.lons_asc[2] - self.lons_asc[0];
                                    Self::lagrange3_left(fc, f1, f[i2].to_f64(), h1, h2) * inv_cos_r
                                } else {
                                    ((f1 - fc) / h1) * inv_cos_r
                                }
                            } else {
                                f64::NAN
                            }
                        } else if c + 1 == nlon {
                            let i1 = self.user_idx(r, nlon - 2);
                            let h1 = self.dlon_step[nlon - 2];
                            if point_valid_scalar(f, mask, i1) {
                                let f1 = f[i1].to_f64();
                                if nlon >= 3
                                    && point_valid_scalar(f, mask, self.user_idx(r, nlon - 3))
                                {
                                    let i2 = self.user_idx(r, nlon - 3);
                                    let h2 = self.lons_asc[nlon - 1] - self.lons_asc[nlon - 3];
                                    -Self::lagrange3_left(fc, f1, f[i2].to_f64(), h1, h2)
                                        * inv_cos_r
                                } else {
                                    ((fc - f1) / h1) * inv_cos_r
                                }
                            } else {
                                f64::NAN
                            }
                        } else {
                            let ie = self.user_idx(r, c + 1);
                            let iw = self.user_idx(r, c - 1);
                            let hp = self.dlon_step[c];
                            let hm = self.dlon_step[c - 1];
                            let ve = point_valid_scalar(f, mask, ie).then(|| f[ie].to_f64());
                            let vw = point_valid_scalar(f, mask, iw).then(|| f[iw].to_f64());
                            match (ve, vw) {
                                (Some(fe), Some(fw)) => {
                                    Self::lagrange3_deriv(fe, fc, fw, hp, hm) * inv_cos_r
                                }
                                (Some(fe), None) => ((fe - fc) / hp) * inv_cos_r,
                                (None, Some(fw)) => ((fc - fw) / hm) * inv_cos_r,
                                (None, None) => f64::NAN,
                            }
                        };

                        let df_dy = if is_np {
                            if self.is_periodic_lon {
                                let dphi = HALF_PI - self.lats_desc[1];
                                let i_s = self.user_idx(1, c);
                                let vn = self.sample_shifted_masked(f, mask, 1, &self.opp_lon, c);
                                let vs = point_valid_scalar(f, mask, i_s).then(|| f[i_s].to_f64());
                                match (vn, vs) {
                                    (Some(fn_), Some(fs)) => (fn_ - fs) / (2.0 * dphi),
                                    (Some(fn_), None) => (fn_ - fc) / dphi,
                                    (None, Some(fs)) => (fc - fs) / dphi,
                                    (None, None) => f64::NAN,
                                }
                            } else {
                                let i_s = self.user_idx(1, c);
                                if point_valid_scalar(f, mask, i_s) {
                                    (fc - f[i_s].to_f64()) / (self.lats_desc[0] - self.lats_desc[1])
                                } else {
                                    f64::NAN
                                }
                            }
                        } else if is_sp {
                            if self.is_periodic_lon {
                                let dphi = self.lats_desc[nlat - 2] + HALF_PI;
                                let i_n = self.user_idx(nlat - 2, c);
                                let vn = point_valid_scalar(f, mask, i_n).then(|| f[i_n].to_f64());
                                let vs =
                                    self.sample_shifted_masked(f, mask, nlat - 2, &self.opp_lon, c);
                                match (vn, vs) {
                                    (Some(fn_), Some(fs)) => (fn_ - fs) / (2.0 * dphi),
                                    (Some(fn_), None) => (fn_ - fc) / dphi,
                                    (None, Some(fs)) => (fc - fs) / dphi,
                                    (None, None) => f64::NAN,
                                }
                            } else {
                                let i_n = self.user_idx(nlat - 2, c);
                                if point_valid_scalar(f, mask, i_n) {
                                    (f[i_n].to_f64() - fc)
                                        / (self.lats_desc[nlat - 2] - self.lats_desc[nlat - 1])
                                } else {
                                    f64::NAN
                                }
                            }
                        } else if r == 0 {
                            let i_s = self.user_idx(1, c);
                            let hm = self.lats_desc[0] - self.lats_desc[1];
                            if self.north_polar_boundary && self.is_periodic_lon {
                                let hp = 2.0 * (HALF_PI - self.lats_desc[0]);
                                let vn = self.sample_shifted_masked(f, mask, 0, &self.opp_lon, c);
                                let vs = point_valid_scalar(f, mask, i_s).then(|| f[i_s].to_f64());
                                match (vn, vs) {
                                    (Some(fn_), Some(fs)) => {
                                        Self::lagrange3_deriv(fn_, fc, fs, hp, hm)
                                    }
                                    (Some(fn_), None) => (fn_ - fc) / hp,
                                    (None, Some(fs)) => (fc - fs) / hm,
                                    (None, None) => f64::NAN,
                                }
                            } else if point_valid_scalar(f, mask, i_s) {
                                let fs = f[i_s].to_f64();
                                if nlat >= 3 && point_valid_scalar(f, mask, self.user_idx(2, c)) {
                                    let i_s2 = self.user_idx(2, c);
                                    let h2 = self.lats_desc[0] - self.lats_desc[2];
                                    -Self::lagrange3_left(fc, fs, f[i_s2].to_f64(), hm, h2)
                                } else {
                                    (fc - fs) / hm
                                }
                            } else {
                                f64::NAN
                            }
                        } else if r + 1 == nlat {
                            let i_n = self.user_idx(nlat - 2, c);
                            let hp = self.lats_desc[nlat - 2] - self.lats_desc[nlat - 1];
                            if self.south_polar_boundary && self.is_periodic_lon {
                                let hm = 2.0 * (HALF_PI + self.lats_desc[nlat - 1]);
                                let vn = point_valid_scalar(f, mask, i_n).then(|| f[i_n].to_f64());
                                let vs =
                                    self.sample_shifted_masked(f, mask, nlat - 1, &self.opp_lon, c);
                                match (vn, vs) {
                                    (Some(fn_), Some(fs)) => {
                                        Self::lagrange3_deriv(fn_, fc, fs, hp, hm)
                                    }
                                    (Some(fn_), None) => (fn_ - fc) / hp,
                                    (None, Some(fs)) => (fc - fs) / hm,
                                    (None, None) => f64::NAN,
                                }
                            } else if point_valid_scalar(f, mask, i_n) {
                                let fn_ = f[i_n].to_f64();
                                if nlat >= 3
                                    && point_valid_scalar(f, mask, self.user_idx(nlat - 3, c))
                                {
                                    let i_n2 = self.user_idx(nlat - 3, c);
                                    let h2 = self.lats_desc[nlat - 3] - self.lats_desc[nlat - 1];
                                    Self::lagrange3_left(fc, fn_, f[i_n2].to_f64(), hp, h2)
                                } else {
                                    (fn_ - fc) / hp
                                }
                            } else {
                                f64::NAN
                            }
                        } else {
                            let i_n = self.user_idx(r - 1, c);
                            let i_s = self.user_idx(r + 1, c);
                            let hp = self.lats_desc[r - 1] - self.lats_desc[r];
                            let hm = self.lats_desc[r] - self.lats_desc[r + 1];
                            let vn = point_valid_scalar(f, mask, i_n).then(|| f[i_n].to_f64());
                            let vs = point_valid_scalar(f, mask, i_s).then(|| f[i_s].to_f64());
                            match (vn, vs) {
                                (Some(fn_), Some(fs)) => Self::lagrange3_deriv(fn_, fc, fs, hp, hm),
                                (Some(fn_), None) => (fn_ - fc) / hp,
                                (None, Some(fs)) => (fc - fs) / hm,
                                (None, None) => f64::NAN,
                            }
                        };

                        gx_row[uc] = T::from_f64(df_dx * inv_r);
                        gy_row[uc] = T::from_f64(df_dy * inv_r);
                    }
                }
            },
        );
    }

    /// Unified conservative spherical FVM divergence (`curl_mode = false`: `div(u, v)`) and
    /// curl (`curl_mode = true`: `curl(u, v) = div(v, -u)`).
    fn apply_div_or_curl_finite<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        inv_r: f64,
        curl_mode: bool,
        out: &mut [T],
    ) {
        let nlat = self.nlat;
        let nlon = self.nlon;
        let strip = REGULAR_STRIP_ROWS;

        run_chunks_1(
            out,
            strip * nlon,
            should_parallelize(self.npoints),
            &|chunk_idx, out_chunk| {
                let ur_start = chunk_idx * strip;
                let nrows = out_chunk.len() / nlon;
                for dr in 0..nrows {
                    let ur = ur_start + dr;
                    let r = if self.lat_asc { nlat - 1 - ur } else { ur };
                    let s = dr * nlon;
                    let out_row = &mut out_chunk[s..s + nlon];

                    if r == 0 || r + 1 == nlat {
                        let is_top = r == 0;
                        let r1_idx = if is_top { 1 } else { nlat - 2 };
                        let (u0, v0, v1) = if curl_mode {
                            let u0 = self.load_row_asc_f64(v, r);
                            let mut v0 = self.load_row_asc_f64(u, r);
                            let mut v1 = self.load_row_asc_f64(u, r1_idx);
                            for x in &mut v0 {
                                *x = -*x;
                            }
                            for x in &mut v1 {
                                *x = -*x;
                            }
                            (u0, v0, v1)
                        } else {
                            (
                                self.load_row_asc_f64(u, r),
                                self.load_row_asc_f64(v, r),
                                self.load_row_asc_f64(v, r1_idx),
                            )
                        };
                        let mut out_asc = vec![0.0_f64; nlon];
                        self.eval_div_boundary_row_f64(is_top, &u0, &v0, &v1, inv_r, &mut out_asc);
                        self.store_row_asc_f64(&out_asc, out_row);
                        continue;
                    }

                    // Interior row `1 <= r <= nlat - 2`
                    let dz_r = self.dz[r];
                    let dphi_r = self.dphi_band[r];
                    let cos_n = self.lat_edges_desc[r].cos();
                    let cos_s = self.lat_edges_desc[r + 1].cos();
                    let an = self.ns_alpha[r - 1];
                    let a_s = self.ns_alpha[r];
                    let rn_off = (if self.lat_asc { nlat - r } else { r - 1 }) * nlon;
                    let rc_off = ur * nlon;
                    let rs_off = (if self.lat_asc { nlat - 2 - r } else { r + 1 }) * nlon;

                    let (u_row, vn_row, vc_row, vs_row, sign_v) = if curl_mode {
                        (
                            &v[rc_off..rc_off + nlon],
                            &u[rn_off..rn_off + nlon],
                            &u[rc_off..rc_off + nlon],
                            &u[rs_off..rs_off + nlon],
                            -1.0_f64,
                        )
                    } else {
                        (
                            &u[rc_off..rc_off + nlon],
                            &v[rn_off..rn_off + nlon],
                            &v[rc_off..rc_off + nlon],
                            &v[rs_off..rs_off + nlon],
                            1.0_f64,
                        )
                    };

                    for c in 0..nlon {
                        let uc = if self.lon_desc { nlon - 1 - c } else { c };
                        let dlon_c = self.dlon_op[c];
                        let inv_area = 1.0 / (dz_r * dlon_c);
                        let ew_div = if self.is_periodic_lon {
                            let cw = self.col_w(c);
                            let ce = self.col_e(c);
                            let uw = if self.lon_desc { nlon - 1 - cw } else { cw };
                            let ue = if self.lon_desc { nlon - 1 - ce } else { ce };
                            dphi_r * 0.5 * (u_row[ue].to_f64() - u_row[uw].to_f64()) * inv_area
                        } else if c == 0 {
                            let u1 = if self.lon_desc { nlon - 2 } else { 1 };
                            dphi_r * (u_row[u1].to_f64() - u_row[uc].to_f64()) * inv_area
                        } else if c + 1 == nlon {
                            let u1 = if self.lon_desc { 1 } else { nlon - 2 };
                            dphi_r * (u_row[uc].to_f64() - u_row[u1].to_f64()) * inv_area
                        } else {
                            let uw = if self.lon_desc { nlon - c } else { c - 1 };
                            let ue = if self.lon_desc { nlon - 2 - c } else { c + 1 };
                            dphi_r * 0.5 * (u_row[ue].to_f64() - u_row[uw].to_f64()) * inv_area
                        };
                        let vn = sign_v * vn_row[uc].to_f64();
                        let vc = sign_v * vc_row[uc].to_f64();
                        let vs = sign_v * vs_row[uc].to_f64();
                        let ns_div = (cos_n * ((1.0 - an) * vn + an * vc)
                            - cos_s * ((1.0 - a_s) * vc + a_s * vs))
                            / dz_r;
                        out_row[uc] = T::from_f64((ew_div + ns_div) * inv_r);
                    }
                }
            },
        );
    }

    #[cold]
    #[inline(never)]
    fn apply_div_or_curl_masked<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        mask: Option<&[bool]>,
        inv_r: f64,
        curl_mode: bool,
        out: &mut [T],
    ) {
        let nlat = self.nlat;
        let nlon = self.nlon;
        let nan_t = T::from_f64(f64::NAN);

        #[inline]
        fn eff_uv<T: FullposFloat>(u: &[T], v: &[T], idx: usize, curl_mode: bool) -> (f64, f64) {
            if curl_mode {
                (v[idx].to_f64(), -u[idx].to_f64())
            } else {
                (u[idx].to_f64(), v[idx].to_f64())
            }
        }

        let np_val = if self.has_north_pole_row {
            let cos_s = self.lat_edges_desc[1].cos();
            let alpha = self.ns_alpha[0];
            let mut flux_sum = 0.0_f64;
            let mut area_sum = 0.0_f64;
            let dz0 = self.dz[0];
            for c in 0..nlon {
                let i0 = self.user_idx(0, c);
                let i1 = self.user_idx(1, c);
                if point_valid_vec(u, v, mask, i0) && point_valid_vec(u, v, mask, i1) {
                    let (_, v0) = eff_uv(u, v, i0, curl_mode);
                    let (_, v1) = eff_uv(u, v, i1, curl_mode);
                    flux_sum -= self.dlon_cell[c] * cos_s * ((1.0 - alpha) * v0 + alpha * v1);
                    area_sum += dz0 * self.dlon_cell[c];
                }
            }
            if area_sum > 0.0 {
                T::from_f64((flux_sum / area_sum) * inv_r)
            } else {
                nan_t
            }
        } else {
            T::ZERO
        };

        let sp_val = if self.has_south_pole_row {
            let r = nlat - 1;
            let cos_n = self.lat_edges_desc[r].cos();
            let alpha = self.ns_alpha[r - 1];
            let mut flux_sum = 0.0_f64;
            let mut area_sum = 0.0_f64;
            let dz_r = self.dz[r];
            for c in 0..nlon {
                let in_ = self.user_idx(r - 1, c);
                let is_ = self.user_idx(r, c);
                if point_valid_vec(u, v, mask, in_) && point_valid_vec(u, v, mask, is_) {
                    let (_, vn) = eff_uv(u, v, in_, curl_mode);
                    let (_, vs) = eff_uv(u, v, is_, curl_mode);
                    flux_sum += self.dlon_cell[c] * cos_n * ((1.0 - alpha) * vn + alpha * vs);
                    area_sum += dz_r * self.dlon_cell[c];
                }
            }
            if area_sum > 0.0 {
                T::from_f64((flux_sum / area_sum) * inv_r)
            } else {
                nan_t
            }
        } else {
            T::ZERO
        };

        let strip = REGULAR_STRIP_ROWS;
        run_chunks_1(
            out,
            strip * nlon,
            should_parallelize(self.npoints),
            &|chunk_idx, out_chunk| {
                let ur_start = chunk_idx * strip;
                let nrows = out_chunk.len() / nlon;
                for dr in 0..nrows {
                    let ur = ur_start + dr;
                    let r = if self.lat_asc { nlat - 1 - ur } else { ur };
                    let s = dr * nlon;
                    let out_row = &mut out_chunk[s..s + nlon];

                    if r == 0 && self.has_north_pole_row {
                        for c in 0..nlon {
                            let idx = self.user_idx(0, c);
                            let uc = if self.lon_desc { nlon - 1 - c } else { c };
                            out_row[uc] = if !point_valid_vec(u, v, mask, idx) {
                                nan_t
                            } else {
                                np_val
                            };
                        }
                        continue;
                    }
                    if r == nlat - 1 && self.has_south_pole_row {
                        for c in 0..nlon {
                            let idx = self.user_idx(r, c);
                            let uc = if self.lon_desc { nlon - 1 - c } else { c };
                            out_row[uc] = if !point_valid_vec(u, v, mask, idx) {
                                nan_t
                            } else {
                                sp_val
                            };
                        }
                        continue;
                    }

                    let dz_r = self.dz[r];
                    let dphi_r = self.dphi_band[r];
                    let cos_n = if r == 0 && self.north_polar_boundary {
                        0.0
                    } else {
                        self.lat_edges_desc[r].cos()
                    };
                    let cos_s = if r + 1 == nlat && self.south_polar_boundary {
                        0.0
                    } else {
                        self.lat_edges_desc[r + 1].cos()
                    };
                    let cos_c = self.cos_lat[r];
                    let sin_c = self.lats_desc[r].sin();

                    for c in 0..nlon {
                        let idx = self.user_idx(r, c);
                        let uc = if self.lon_desc { nlon - 1 - c } else { c };
                        if !point_valid_vec(u, v, mask, idx) {
                            out_row[uc] = nan_t;
                            continue;
                        }
                        let (u_c, v_c) = eff_uv(u, v, idx, curl_mode);
                        let dlon_c = self.dlon_op[c];
                        let inv_area = 1.0 / (dz_r * dlon_c);
                        let mut valid_axes = 0_u8;

                        let ie = if self.is_periodic_lon {
                            Some(self.user_idx(r, self.col_e(c)))
                        } else {
                            (c + 1 < nlon).then(|| self.user_idx(r, c + 1))
                        };
                        let iw = if self.is_periodic_lon {
                            Some(self.user_idx(r, self.col_w(c)))
                        } else {
                            (c > 0).then(|| self.user_idx(r, c - 1))
                        };
                        let ve = ie.and_then(|i| {
                            point_valid_vec(u, v, mask, i).then(|| eff_uv(u, v, i, curl_mode).0)
                        });
                        let vw = iw.and_then(|i| {
                            point_valid_vec(u, v, mask, i).then(|| eff_uv(u, v, i, curl_mode).0)
                        });
                        let ew_div = match (ve, vw) {
                            (Some(ue), Some(uw)) => {
                                valid_axes += 1;
                                dphi_r * 0.5 * (ue - uw) * inv_area
                            }
                            (Some(ue), None) => {
                                valid_axes += 1;
                                dphi_r * (ue - u_c) * inv_area
                            }
                            (None, Some(uw)) => {
                                valid_axes += 1;
                                dphi_r * (u_c - uw) * inv_area
                            }
                            (None, None) => 0.0,
                        };

                        let vn_opt = (r > 0).then(|| self.user_idx(r - 1, c)).and_then(|i| {
                            point_valid_vec(u, v, mask, i).then(|| eff_uv(u, v, i, curl_mode).1)
                        });
                        let vs_opt =
                            (r + 1 < nlat)
                                .then(|| self.user_idx(r + 1, c))
                                .and_then(|i| {
                                    point_valid_vec(u, v, mask, i)
                                        .then(|| eff_uv(u, v, i, curl_mode).1)
                                });
                        let has_north_pole_cap = r == 0 && self.north_polar_boundary;
                        let has_south_pole_cap = r + 1 == nlat && self.south_polar_boundary;

                        let ns_div = match (vn_opt, vs_opt) {
                            (Some(vn), Some(vs)) => {
                                valid_axes += 1;
                                let an = self.ns_alpha[r - 1];
                                let a_s = self.ns_alpha[r];
                                let fn_ = dlon_c * cos_n * ((1.0 - an) * vn + an * v_c);
                                let fs_ = dlon_c * cos_s * ((1.0 - a_s) * v_c + a_s * vs);
                                (fn_ - fs_) * inv_area
                            }
                            (None, Some(vs)) if has_north_pole_cap => {
                                valid_axes += 1;
                                let a_s = self.ns_alpha[r];
                                let fs_ = dlon_c * cos_s * ((1.0 - a_s) * v_c + a_s * vs);
                                (-fs_) * inv_area
                            }
                            (Some(vn), None) if has_south_pole_cap => {
                                valid_axes += 1;
                                let an = self.ns_alpha[r - 1];
                                let fn_ = dlon_c * cos_n * ((1.0 - an) * vn + an * v_c);
                                fn_ * inv_area
                            }
                            (Some(vn), None) => {
                                valid_axes += 1;
                                let an = self.ns_alpha[r - 1];
                                let v_face = (1.0 - an) * vn + an * v_c;
                                let dz_half = (self.lat_edges_desc[r].sin() - sin_c).max(1.0e-15);
                                (cos_n * v_face - cos_c * v_c) / dz_half
                            }
                            (None, Some(vs)) => {
                                valid_axes += 1;
                                let a_s = self.ns_alpha[r];
                                let v_face = (1.0 - a_s) * v_c + a_s * vs;
                                let dz_half =
                                    (sin_c - self.lat_edges_desc[r + 1].sin()).max(1.0e-15);
                                (cos_c * v_c - cos_s * v_face) / dz_half
                            }
                            (None, None) => 0.0,
                        };

                        out_row[uc] = if valid_axes == 0 {
                            nan_t
                        } else {
                            T::from_f64((ew_div + ns_div) * inv_r)
                        };
                    }
                }
            },
        );
    }

    /// Compact 5-point conservative spherical FVM Laplacian.
    fn apply_laplacian_single<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        all_valid: bool,
        inv_r2: f64,
        out: &mut [T],
    ) {
        run_1in_1out_with_masked(
            f,
            all_valid,
            out,
            |fi, o| self.apply_laplacian_finite(fi, inv_r2, o),
            |fi, o| self.apply_laplacian_masked(fi, mask, inv_r2, o),
        );
    }

    fn apply_laplacian_finite<T: FullposFloat>(&self, f: &[T], inv_r2: f64, out: &mut [T]) {
        let nlat = self.nlat;
        let nlon = self.nlon;
        let strip = REGULAR_STRIP_ROWS;

        run_chunks_1(
            out,
            strip * nlon,
            should_parallelize(self.npoints),
            &|chunk_idx, out_chunk| {
                let ur_start = chunk_idx * strip;
                let nrows = out_chunk.len() / nlon;
                for dr in 0..nrows {
                    let ur = ur_start + dr;
                    let r = if self.lat_asc { nlat - 1 - ur } else { ur };
                    let s = dr * nlon;
                    let out_row = &mut out_chunk[s..s + nlon];

                    if r == 0 || r + 1 == nlat {
                        let is_top = r == 0;
                        let r0 = self.load_row_asc_f64(f, r);
                        let r1 = self.load_row_asc_f64(f, if is_top { 1 } else { nlat - 2 });
                        let r2 = if nlat >= 3 {
                            self.load_row_asc_f64(f, if is_top { 2 } else { nlat - 3 })
                        } else {
                            Vec::new()
                        };
                        let mut out_asc = vec![0.0_f64; nlon];
                        self.eval_lap_boundary_row_f64(is_top, &r0, &r1, &r2, inv_r2, &mut out_asc);
                        self.store_row_asc_f64(&out_asc, out_row);
                        continue;
                    }

                    // Interior row `1 <= r <= nlat - 2`
                    let dz_r = self.dz[r];
                    let inv_dz_r = 1.0 / dz_r;
                    let dphi_inv_cos = self.dphi_band[r] / self.cos_lat[r];
                    let gn_base =
                        self.lat_edges_desc[r].cos() / (self.lats_desc[r - 1] - self.lats_desc[r]);
                    let gs_base = self.lat_edges_desc[r + 1].cos()
                        / (self.lats_desc[r] - self.lats_desc[r + 1]);
                    let rn_off = (if self.lat_asc { nlat - r } else { r - 1 }) * nlon;
                    let rc_off = ur * nlon;
                    let rs_off = (if self.lat_asc { nlat - 2 - r } else { r + 1 }) * nlon;
                    let row_n = &f[rn_off..rn_off + nlon];
                    let row_c = &f[rc_off..rc_off + nlon];
                    let row_s = &f[rs_off..rs_off + nlon];

                    for c in 0..nlon {
                        let uc = if self.lon_desc { nlon - 1 - c } else { c };
                        let fc = row_c[uc].to_f64();
                        let dlon_c = self.dlon_op[c];
                        let ns_lap = (gn_base * (row_n[uc].to_f64() - fc)
                            + gs_base * (row_s[uc].to_f64() - fc))
                            * inv_dz_r;

                        let ew_lap = if self.is_periodic_lon {
                            let cw = self.col_w(c);
                            let ce = self.col_e(c);
                            let uw = if self.lon_desc { nlon - 1 - cw } else { cw };
                            let ue = if self.lon_desc { nlon - 1 - ce } else { ce };
                            (dphi_inv_cos / (dz_r * dlon_c))
                                * ((row_c[ue].to_f64() - fc) / self.dlon_step[c]
                                    + (row_c[uw].to_f64() - fc) / self.dlon_step[cw])
                        } else if c > 0 && c + 1 < nlon {
                            let uw = if self.lon_desc { nlon - c } else { c - 1 };
                            let ue = if self.lon_desc { nlon - 2 - c } else { c + 1 };
                            (dphi_inv_cos / (dz_r * dlon_c))
                                * ((row_c[ue].to_f64() - fc) / self.dlon_step[c]
                                    + (row_c[uw].to_f64() - fc) / self.dlon_step[c - 1])
                        } else if c == 0 && nlon >= 3 {
                            let u1 = if self.lon_desc { nlon - 2 } else { 1 };
                            let u2 = if self.lon_desc { nlon - 3 } else { 2 };
                            let h1 = self.dlon_step[0];
                            let h2 = self.dlon_step[1];
                            let inv_c2 = 1.0 / (self.cos_lat[r] * self.cos_lat[r]);
                            2.0 * ((row_c[u2].to_f64() - row_c[u1].to_f64()) / h2
                                - (row_c[u1].to_f64() - fc) / h1)
                                / (h1 + h2)
                                * inv_c2
                        } else if c + 1 == nlon && nlon >= 3 {
                            let u1 = if self.lon_desc { 1 } else { nlon - 2 };
                            let u2 = if self.lon_desc { 2 } else { nlon - 3 };
                            let h1 = self.dlon_step[nlon - 2];
                            let h2 = self.dlon_step[nlon - 3];
                            let inv_c2 = 1.0 / (self.cos_lat[r] * self.cos_lat[r]);
                            2.0 * ((fc - row_c[u1].to_f64()) / h1
                                - (row_c[u1].to_f64() - row_c[u2].to_f64()) / h2)
                                / (h1 + h2)
                                * inv_c2
                        } else {
                            0.0
                        };

                        out_row[uc] = T::from_f64((ew_lap + ns_lap) * inv_r2);
                    }
                }
            },
        );
    }

    #[cold]
    #[inline(never)]
    fn apply_laplacian_masked<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        inv_r2: f64,
        out: &mut [T],
    ) {
        let nlat = self.nlat;
        let nlon = self.nlon;
        let nan_t = T::from_f64(f64::NAN);

        let np_val = if self.has_north_pole_row {
            let cos_s = self.lat_edges_desc[1].cos();
            let dphi = self.lats_desc[0] - self.lats_desc[1];
            let mut flux_sum = 0.0_f64;
            let mut area_sum = 0.0_f64;
            let dz0 = self.dz[0];
            for c in 0..nlon {
                let i0 = self.user_idx(0, c);
                let i1 = self.user_idx(1, c);
                if point_valid_scalar(f, mask, i0) && point_valid_scalar(f, mask, i1) {
                    flux_sum +=
                        (self.dlon_cell[c] * cos_s / dphi) * (f[i1].to_f64() - f[i0].to_f64());
                    area_sum += dz0 * self.dlon_cell[c];
                }
            }
            if area_sum > 0.0 {
                T::from_f64((flux_sum / area_sum) * inv_r2)
            } else {
                nan_t
            }
        } else {
            T::ZERO
        };

        let sp_val = if self.has_south_pole_row {
            let r = nlat - 1;
            let cos_n = self.lat_edges_desc[r].cos();
            let dphi = self.lats_desc[r - 1] - self.lats_desc[r];
            let mut flux_sum = 0.0_f64;
            let mut area_sum = 0.0_f64;
            let dz_r = self.dz[r];
            for c in 0..nlon {
                let in_ = self.user_idx(r - 1, c);
                let is_ = self.user_idx(r, c);
                if point_valid_scalar(f, mask, in_) && point_valid_scalar(f, mask, is_) {
                    flux_sum +=
                        (self.dlon_cell[c] * cos_n / dphi) * (f[in_].to_f64() - f[is_].to_f64());
                    area_sum += dz_r * self.dlon_cell[c];
                }
            }
            if area_sum > 0.0 {
                T::from_f64((flux_sum / area_sum) * inv_r2)
            } else {
                nan_t
            }
        } else {
            T::ZERO
        };

        let strip = REGULAR_STRIP_ROWS;
        run_chunks_1(
            out,
            strip * nlon,
            should_parallelize(self.npoints),
            &|chunk_idx, out_chunk| {
                let ur_start = chunk_idx * strip;
                let nrows = out_chunk.len() / nlon;
                for dr in 0..nrows {
                    let ur = ur_start + dr;
                    let r = if self.lat_asc { nlat - 1 - ur } else { ur };
                    let s = dr * nlon;
                    let out_row = &mut out_chunk[s..s + nlon];

                    if r == 0 && self.has_north_pole_row {
                        for c in 0..nlon {
                            let idx = self.user_idx(0, c);
                            let uc = if self.lon_desc { nlon - 1 - c } else { c };
                            out_row[uc] = if !point_valid_scalar(f, mask, idx) {
                                nan_t
                            } else {
                                np_val
                            };
                        }
                        continue;
                    }
                    if r == nlat - 1 && self.has_south_pole_row {
                        for c in 0..nlon {
                            let idx = self.user_idx(r, c);
                            let uc = if self.lon_desc { nlon - 1 - c } else { c };
                            out_row[uc] = if !point_valid_scalar(f, mask, idx) {
                                nan_t
                            } else {
                                sp_val
                            };
                        }
                        continue;
                    }

                    let dz_r = self.dz[r];
                    let dphi_r = self.dphi_band[r];
                    let inv_cos_r = if self.cos_lat[r] > 0.0 {
                        1.0 / self.cos_lat[r]
                    } else {
                        0.0
                    };
                    let cos_n = if r == 0 && self.north_polar_boundary {
                        0.0
                    } else {
                        self.lat_edges_desc[r].cos()
                    };
                    let cos_s = if r + 1 == nlat && self.south_polar_boundary {
                        0.0
                    } else {
                        self.lat_edges_desc[r + 1].cos()
                    };

                    for c in 0..nlon {
                        let idx = self.user_idx(r, c);
                        let uc = if self.lon_desc { nlon - 1 - c } else { c };
                        if !point_valid_scalar(f, mask, idx) {
                            out_row[uc] = nan_t;
                            continue;
                        }
                        let fc = f[idx].to_f64();
                        let dlon_c = self.dlon_op[c];
                        let area = dz_r * dlon_c;
                        let mut flux = 0.0_f64;
                        let mut valid_nbrs = 0_u8;

                        if self.is_periodic_lon {
                            let c_w = self.col_w(c);
                            let c_e = self.col_e(c);
                            let ie = self.user_idx(r, c_e);
                            let iw = self.user_idx(r, c_w);
                            if point_valid_scalar(f, mask, ie) {
                                flux += ((dphi_r * inv_cos_r) / self.dlon_step[c])
                                    * (f[ie].to_f64() - fc);
                                valid_nbrs += 1;
                            }
                            if point_valid_scalar(f, mask, iw) {
                                flux += ((dphi_r * inv_cos_r) / self.dlon_step[c_w])
                                    * (f[iw].to_f64() - fc);
                                valid_nbrs += 1;
                            }
                        } else if c > 0 && c + 1 < nlon {
                            let ie = self.user_idx(r, c + 1);
                            let iw = self.user_idx(r, c - 1);
                            if point_valid_scalar(f, mask, ie) {
                                flux += ((dphi_r * inv_cos_r) / self.dlon_step[c])
                                    * (f[ie].to_f64() - fc);
                                valid_nbrs += 1;
                            }
                            if point_valid_scalar(f, mask, iw) {
                                flux += ((dphi_r * inv_cos_r) / self.dlon_step[c - 1])
                                    * (f[iw].to_f64() - fc);
                                valid_nbrs += 1;
                            }
                        } else if c == 0 && nlon >= 3 {
                            let i1 = self.user_idx(r, 1);
                            let i2 = self.user_idx(r, 2);
                            if point_valid_scalar(f, mask, i1) && point_valid_scalar(f, mask, i2) {
                                let h1 = self.dlon_step[0];
                                let h2 = self.dlon_step[1];
                                let f1 = f[i1].to_f64();
                                let d2f =
                                    2.0 * ((f[i2].to_f64() - f1) / h2 - (f1 - fc) / h1) / (h1 + h2);
                                flux += area * d2f * inv_cos_r * inv_cos_r;
                                valid_nbrs += 2;
                            }
                        } else if c + 1 == nlon && nlon >= 3 {
                            let i1 = self.user_idx(r, nlon - 2);
                            let i2 = self.user_idx(r, nlon - 3);
                            if point_valid_scalar(f, mask, i1) && point_valid_scalar(f, mask, i2) {
                                let h1 = self.dlon_step[nlon - 2];
                                let h2 = self.dlon_step[nlon - 3];
                                let f1 = f[i1].to_f64();
                                let d2f =
                                    2.0 * ((fc - f1) / h1 - (f1 - f[i2].to_f64()) / h2) / (h1 + h2);
                                flux += area * d2f * inv_cos_r * inv_cos_r;
                                valid_nbrs += 2;
                            }
                        }

                        if r > 0 {
                            let in_ = self.user_idx(r - 1, c);
                            if point_valid_scalar(f, mask, in_) {
                                let gn =
                                    dlon_c * cos_n / (self.lats_desc[r - 1] - self.lats_desc[r]);
                                flux += gn * (f[in_].to_f64() - fc);
                                valid_nbrs += 1;
                            }
                        } else if !self.north_polar_boundary && nlat >= 3 {
                            let i1 = self.user_idx(1, c);
                            let i2 = self.user_idx(2, c);
                            if point_valid_scalar(f, mask, i1) && point_valid_scalar(f, mask, i2) {
                                let df_n = self.extrap_north_boundary_df(
                                    fc,
                                    f[i1].to_f64(),
                                    f[i2].to_f64(),
                                );
                                flux += dlon_c * cos_n * df_n;
                                valid_nbrs += 1;
                            }
                        }

                        if r + 1 < nlat {
                            let is_ = self.user_idx(r + 1, c);
                            if point_valid_scalar(f, mask, is_) {
                                let gs =
                                    dlon_c * cos_s / (self.lats_desc[r] - self.lats_desc[r + 1]);
                                flux += gs * (f[is_].to_f64() - fc);
                                valid_nbrs += 1;
                            }
                        } else if !self.south_polar_boundary && nlat >= 3 {
                            let i1 = self.user_idx(nlat - 2, c);
                            let i2 = self.user_idx(nlat - 3, c);
                            if point_valid_scalar(f, mask, i1) && point_valid_scalar(f, mask, i2) {
                                let df_s = self.extrap_south_boundary_df(
                                    fc,
                                    f[i1].to_f64(),
                                    f[i2].to_f64(),
                                );
                                flux -= dlon_c * cos_s * df_s;
                                valid_nbrs += 1;
                            }
                        }

                        out_row[uc] = if valid_nbrs == 0 {
                            nan_t
                        } else {
                            T::from_f64((flux / area) * inv_r2)
                        };
                    }
                }
            },
        );
    }
}

// ---------------------------------------------------------------------------
// Engine 2: Reduced Gaussian Rings Plan (O*, N*)
// ---------------------------------------------------------------------------

/// 5-point (exact for zonal wavenumbers `m = 0, 1, 2` when `n >= 5`) or 3-point (`m = 0, 1`
/// when `n = 3, 4`) trigonometric Lagrange periodic interpolation stencil at longitude `lon_rel`
/// relative to `lon0` on a ring of `n` equally spaced points.
#[inline]
fn periodic_ring_interp_weights(
    n: usize,
    lon_rel: f64,
    row_offset: usize,
) -> ([(u32, f64); 5], usize) {
    let dlon = TWO_PI / (n as f64);
    let pos = (lon_rel.rem_euclid(TWO_PI)) / dlon;
    let i_near = pos.round() as isize;
    let u = pos - (i_near as f64);
    let i0 = i_near.rem_euclid(n as isize) as usize;
    if u.abs() < 1.0e-13 {
        return (
            [
                ((row_offset + i0) as u32, 1.0),
                (0, 0.0),
                (0, 0.0),
                (0, 0.0),
                (0, 0.0),
            ],
            1,
        );
    }

    if n >= 48 {
        // 4-point symmetric cubic Lagrange on offsets {-1, 0, +1, +2} around floor(pos):
        // O(dlon^4) -> full O(h^2) for Laplacian, O(h^3) for gradient, zero sin() overhead.
        let i_fl = pos.floor() as isize;
        let t = pos - (i_fl as f64);
        let om = 1.0 - t;
        let tm2 = 2.0 - t;
        let tp1 = 1.0 + t;
        let w0 = -(t * om * tm2) * (1.0 / 6.0);
        let w1 = (tp1 * om * tm2) * 0.5;
        let w2 = (tp1 * t * tm2) * 0.5;
        let w3 = -(tp1 * t * om) * (1.0 / 6.0);
        let i_base = i_fl.rem_euclid(n as isize) as usize;
        let im1 = if i_base == 0 { n - 1 } else { i_base - 1 };
        let ip1 = if i_base + 1 == n { 0 } else { i_base + 1 };
        let ip2 = if ip1 + 1 == n { 0 } else { ip1 + 1 };
        return (
            [
                ((row_offset + im1) as u32, w0),
                ((row_offset + i_base) as u32, w1),
                ((row_offset + ip1) as u32, w2),
                ((row_offset + ip2) as u32, w3),
                (0, 0.0),
            ],
            4,
        );
    }

    let half_d = PI / (n as f64);
    if n < 5 {
        // 3-point trigonometric Lagrange on offsets {-1, 0, +1}: exact for m = 0, 1
        let s1 = half_d.sin();
        let s2 = (2.0 * half_d).sin();
        let sn = [
            ((u + 1.0) * half_d).sin(),
            (u * half_d).sin(),
            ((u - 1.0) * half_d).sin(),
        ];
        let den = [s1 * s2, -(s1 * s1), s1 * s2];
        let mut w = [
            (sn[1] * sn[2]) / den[0],
            (sn[0] * sn[2]) / den[1],
            (sn[0] * sn[1]) / den[2],
        ];
        let inv_sum = 1.0 / (w[0] + w[1] + w[2]);
        for wi in &mut w {
            *wi *= inv_sum;
        }
        let im1 = if i0 == 0 { n - 1 } else { i0 - 1 };
        let ip1 = if i0 + 1 == n { 0 } else { i0 + 1 };
        return (
            [
                ((row_offset + im1) as u32, w[0]),
                ((row_offset + i0) as u32, w[1]),
                ((row_offset + ip1) as u32, w[2]),
                (0, 0.0),
                (0, 0.0),
            ],
            3,
        );
    }

    // 5-point trigonometric Lagrange on offsets {-2, -1, 0, +1, +2}: exact for m = 0, 1, 2
    let s1 = half_d.sin();
    let s2 = (2.0 * half_d).sin();
    let s3 = (3.0 * half_d).sin();
    let s4 = (4.0 * half_d).sin();
    let sn = [
        ((u + 2.0) * half_d).sin(),
        ((u + 1.0) * half_d).sin(),
        (u * half_d).sin(),
        ((u - 1.0) * half_d).sin(),
        ((u - 2.0) * half_d).sin(),
    ];
    let den = [
        s1 * s2 * s3 * s4,
        -(s1 * s1 * s2 * s3),
        s1 * s1 * s2 * s2,
        -(s1 * s1 * s2 * s3),
        s1 * s2 * s3 * s4,
    ];
    let mut w = [
        (sn[1] * sn[2] * sn[3] * sn[4]) / den[0],
        (sn[0] * sn[2] * sn[3] * sn[4]) / den[1],
        (sn[0] * sn[1] * sn[3] * sn[4]) / den[2],
        (sn[0] * sn[1] * sn[2] * sn[4]) / den[3],
        (sn[0] * sn[1] * sn[2] * sn[3]) / den[4],
    ];
    let inv_sum = 1.0 / (w[0] + w[1] + w[2] + w[3] + w[4]);
    for wi in &mut w {
        *wi *= inv_sum;
    }
    let im2 = (i0 + n - 2) % n;
    let im1 = if i0 == 0 { n - 1 } else { i0 - 1 };
    let ip1 = if i0 + 1 == n { 0 } else { i0 + 1 };
    let ip2 = (i0 + 2) % n;
    (
        [
            ((row_offset + im2) as u32, w[0]),
            ((row_offset + im1) as u32, w[1]),
            ((row_offset + i0) as u32, w[2]),
            ((row_offset + ip1) as u32, w[3]),
            ((row_offset + ip2) as u32, w[4]),
        ],
        5,
    )
}

/// Zonal gradient coefficients `(a1, a2)` (already divided by `cos_lat`) for
/// `df_dx = a1 * (f[k+1] - f[k-1]) + a2 * (f[k+2] - f[k-2])`.
/// Exact for zonal wavenumbers `m = 0, 1, 2` at any `n >= 5` (including polar ring `n = 20`),
/// reducing to the 4th-order central stencil as `n -> inf`.
#[inline]
fn ring_grad_x_coeffs(n: usize, cos_lat: f64) -> (f64, f64) {
    let inv_c = 1.0 / cos_lat;
    let t = PI / (n as f64); // d / 2
    if n >= 5 {
        let s3 = (3.0 * t).sin();
        let a1 = (t.cos() / s3) * inv_c;
        let a2 = (-t.sin() / (2.0 * (4.0 * t).sin() * s3)) * inv_c;
        (a1, a2)
    } else {
        (0.5 / ((2.0 * t).sin() * cos_lat), 0.0)
    }
}

/// Conservative zonal flux-difference coefficients `(c1, c2)` (already scaled by
/// `dphi_band / (dz * dlon)`) for `ew_div = c1 * (u[k+1] - u[k-1]) + c2 * (u[k+2] - u[k-2])`.
/// Telescopes to bit-exact `0.0` around every latitude ring and is exact for `m = 0, 1, 2`
/// at any `n >= 5`.
#[inline]
fn ring_div_u_coeffs(n: usize, dphi_band: f64, dz: f64) -> (f64, f64) {
    let dlon = TWO_PI / (n as f64);
    let ew_scale = dphi_band / (dz * dlon);
    let t = PI / (n as f64);
    if n >= 5 {
        let den_cos = 2.0 * (1.5 * t).cos();
        let c1 = ((2.5 * t).sin() / ((2.0 * t).sin() * den_cos)) * ew_scale;
        let c2 = (-(0.5 * t).sin() / ((4.0 * t).sin() * den_cos)) * ew_scale;
        (c1, c2)
    } else {
        ((0.5 / t.cos()) * ew_scale, 0.0)
    }
}

/// Conservative zonal diffusive-flux coefficients `(b1, b2)` (already scaled by
/// `dphi_band / (dz * cos_lat * dlon)`) for
/// `ew_lap = b1 * (f[k+1] - 2*f[k] + f[k-1]) + b2 * (f[k+2] - 2*f[k] + f[k-2])`.
/// Sums to bit-exact `0.0` around every ring, annihilates constants bit-exactly, and is exact
/// for `m = 0, 1, 2` at any `n >= 5`.
#[inline]
fn ring_lap_x_coeffs(n: usize, dphi_band: f64, dz: f64, cos_lat: f64) -> (f64, f64) {
    let dlon = TWO_PI / (n as f64);
    let ew_scale = dphi_band / (dz * cos_lat * dlon);
    let t = PI / (n as f64);
    if n >= 5 {
        let ch = (0.5 * t).cos();
        let ct = t.cos();
        let b2_raw = -1.0 / (16.0 * ch * ch * ct * (3.0 * t).sin());
        let b1_raw = 0.5 / t.sin() - 4.0 * b2_raw * ct * ct;
        (b1_raw * ew_scale, b2_raw * ew_scale)
    } else {
        ((0.5 / t.sin()) * ew_scale, 0.0)
    }
}

#[derive(Debug)]
struct ReducedRingsPlan {
    nlat: usize,
    npoints: usize,
    lat_asc: bool,
    /// Descending north-to-south ring latitudes \[rad\].
    lats_desc: Vec<f64>,
    cos_lat: Vec<f64>,
    /// Longitude counts per descending ring.
    nloen_desc: Vec<usize>,
    /// Starting flat index in caller's buffer for each descending ring.
    user_offsets_desc: Vec<usize>,
    /// Descending latitude band edges \[rad\] (`nlat + 1`).
    lat_edges_desc: Vec<f64>,
    dz: Vec<f64>,
    dphi_band: Vec<f64>,
    ns_alpha: Vec<f64>,
    /// Exact per-node `(lat_rad, lon_rad)` in caller order (for masked coastal fallback).
    node_lats: Vec<f64>,
    node_lons: Vec<f64>,
    /// Polar boundary flat indices (northernmost & southernmost rings).
    polar_nodes: Vec<u32>,
    /// Lazily constructed meridional gradient CSR (`df_dy`, unit sphere, diagonal dropped).
    grad_y: OnceLock<CsrScalar>,
    /// Lazily constructed meridional divergence CSR (`div_v`, unit sphere).
    div_v: OnceLock<CsrScalar>,
    /// Lazily constructed meridional Laplacian CSR (`lap_ns`, unit sphere, diagonal dropped).
    lap_ns: OnceLock<CsrScalar>,
}

impl ReducedRingsPlan {
    fn build(
        lats_rad: &[f64],
        nloen: &[usize],
        lon0_rad: f64,
        lat_bounds_rad: Option<&[f64]>,
    ) -> Result<Self> {
        let lat_asc = check_monotonic_lats(lats_rad)?;
        let nlat = lats_rad.len();
        if nloen.len() != nlat {
            return Err(FullposError::dim_mismatch(
                format!("{nlat} nloen entries"),
                format!("{} nloen entries", nloen.len()),
            ));
        }
        let mut user_offsets_raw = Vec::with_capacity(nlat);
        let mut acc = 0_usize;
        for (j, &n) in nloen.iter().enumerate() {
            if n < 3 {
                return Err(FullposError::InvalidGrid(format!(
                    "reduced Gaussian ring {j} requires nloen >= 3, got {n}"
                )));
            }
            user_offsets_raw.push(acc);
            acc = acc.checked_add(n).ok_or_else(|| {
                FullposError::InvalidGrid("reduced Gaussian npoints overflow".to_string())
            })?;
        }
        if acc > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "reduced Gaussian npoints exceeds u32 index limit".to_string(),
            ));
        }

        let (lats_desc, nloen_desc, user_offsets_desc) = if lat_asc {
            (
                lats_rad.iter().rev().copied().collect::<Vec<_>>(),
                nloen.iter().rev().copied().collect::<Vec<_>>(),
                user_offsets_raw.into_iter().rev().collect::<Vec<_>>(),
            )
        } else {
            (lats_rad.to_vec(), nloen.to_vec(), user_offsets_raw)
        };

        let lat_edges_desc = match lat_bounds_rad {
            Some(b) => normalize_explicit_lat_bounds_desc(b, nlat, lat_asc)?,
            None => infer_gaussian_lat_bounds_desc(&lats_desc),
        };
        let cos_lat: Vec<f64> = lats_desc.iter().map(|&p| p.cos()).collect();
        let dz: Vec<f64> = (0..nlat)
            .map(|r| (lat_edges_desc[r].sin() - lat_edges_desc[r + 1].sin()).max(0.0))
            .collect();
        let dphi_band: Vec<f64> = (0..nlat)
            .map(|r| lat_edges_desc[r] - lat_edges_desc[r + 1])
            .collect();
        let ns_alpha: Vec<f64> = (0..(nlat - 1))
            .map(|r| {
                let denom = lats_desc[r] - lats_desc[r + 1];
                ((lats_desc[r] - lat_edges_desc[r + 1]) / denom).clamp(0.0, 1.0)
            })
            .collect();

        let mut node_lats = vec![0.0_f64; acc];
        let mut node_lons = vec![0.0_f64; acc];
        for r in 0..nlat {
            let lat = lats_desc[r];
            let n = nloen_desc[r];
            let off = user_offsets_desc[r];
            let dlon = TWO_PI / (n as f64);
            for k in 0..n {
                node_lats[off + k] = lat;
                node_lons[off + k] = lon0_rad + (k as f64) * dlon;
            }
        }

        let mut polar_nodes = Vec::with_capacity(nloen_desc[0] + nloen_desc[nlat - 1]);
        let off0 = user_offsets_desc[0];
        for k in 0..nloen_desc[0] {
            polar_nodes.push((off0 + k) as u32);
        }
        let off_last = user_offsets_desc[nlat - 1];
        for k in 0..nloen_desc[nlat - 1] {
            polar_nodes.push((off_last + k) as u32);
        }

        Ok(Self {
            nlat,
            npoints: acc,
            lat_asc,
            lats_desc,
            cos_lat,
            nloen_desc,
            user_offsets_desc,
            lat_edges_desc,
            dz,
            dphi_band,
            ns_alpha,
            node_lats,
            node_lons,
            polar_nodes,
            grad_y: OnceLock::new(),
            div_v: OnceLock::new(),
            lap_ns: OnceLock::new(),
        })
    }

    fn cell_areas_unit(&self) -> Vec<f64> {
        let mut areas = vec![0.0_f64; self.npoints];
        for r in 0..self.nlat {
            let off = self.user_offsets_desc[r];
            let n = self.nloen_desc[r];
            let a = self.dz[r] * (TWO_PI / (n as f64));
            areas[off..off + n].fill(a);
        }
        areas
    }

    fn get_grad_y(&self) -> &CsrScalar {
        self.grad_y.get_or_init(|| self.build_grad_y_csr())
    }

    fn get_div_v(&self) -> &CsrScalar {
        self.div_v.get_or_init(|| self.build_ns_flux_csr(false))
    }

    fn get_lap_ns(&self) -> &CsrScalar {
        self.lap_ns.get_or_init(|| self.build_ns_flux_csr(true))
    }

    #[inline]
    fn step_to_r(&self, step: usize) -> usize {
        if !self.lat_asc {
            step
        } else {
            self.nlat - 1 - step
        }
    }

    /// Locate `(step, k)` for flat row index `row_idx` in `O(log nlat)` time.
    #[inline]
    fn find_step_and_k(&self, row_idx: usize) -> (usize, usize) {
        let mut lo = 0_usize;
        let mut hi = self.nlat;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let off_mid = self.user_offsets_desc[self.step_to_r(mid)];
            if off_mid <= row_idx {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let off = self.user_offsets_desc[self.step_to_r(lo)];
        (lo, row_idx - off)
    }

    #[inline]
    fn fill_grad_y_row(&self, r: usize, k: usize, dlon: f64, row_buf: &mut SmallRow<f64, 12>) {
        let nlat = self.nlat;
        let n = self.nloen_desc[r];
        let off = self.user_offsets_desc[r];
        let lon_rel = (k as f64) * dlon;
        row_buf.clear();

        let (hp, hm, (n_pts, n_len), (s_pts, s_len)) = if r == 0 {
            let hp = 2.0 * (HALF_PI - self.lats_desc[0]);
            let hm = self.lats_desc[0] - self.lats_desc[1];
            let n_st = periodic_ring_interp_weights(n, lon_rel + PI, off);
            let s_st = periodic_ring_interp_weights(
                self.nloen_desc[1],
                lon_rel,
                self.user_offsets_desc[1],
            );
            (hp, hm, n_st, s_st)
        } else if r + 1 == nlat {
            let hp = self.lats_desc[nlat - 2] - self.lats_desc[nlat - 1];
            let hm = 2.0 * (HALF_PI + self.lats_desc[nlat - 1]);
            let n_st = periodic_ring_interp_weights(
                self.nloen_desc[nlat - 2],
                lon_rel,
                self.user_offsets_desc[nlat - 2],
            );
            let s_st = periodic_ring_interp_weights(n, lon_rel + PI, off);
            (hp, hm, n_st, s_st)
        } else {
            let hp = self.lats_desc[r - 1] - self.lats_desc[r];
            let hm = self.lats_desc[r] - self.lats_desc[r + 1];
            let n_st = periodic_ring_interp_weights(
                self.nloen_desc[r - 1],
                lon_rel,
                self.user_offsets_desc[r - 1],
            );
            let s_st = periodic_ring_interp_weights(
                self.nloen_desc[r + 1],
                lon_rel,
                self.user_offsets_desc[r + 1],
            );
            (hp, hm, n_st, s_st)
        };

        let sum = hp + hm;
        let wn = hm / (hp * sum);
        let ws = -hp / (hm * sum);

        for &(col, wt) in &n_pts[..n_len] {
            add_or_push_small_scalar(row_buf, col, wn * wt);
        }
        for &(col, wt) in &s_pts[..s_len] {
            add_or_push_small_scalar(row_buf, col, ws * wt);
        }
    }

    fn build_grad_y_csr(&self) -> CsrScalar {
        let nrows = self.npoints;
        let parallel = should_parallelize(nrows);
        let tile = adaptive_tile(nrows);

        // Pass 1: count exact nonzeros per row using a stack-only SmallRow<f64, 12>.
        let mut row_counts = vec![0_u32; nrows];
        par_chunks_mut(&mut row_counts, tile, parallel, |r_start, chunk| {
            let mut row_buf = SmallRow::<f64, 12>::new(0.0);
            let (mut step, mut k) = self.find_step_and_k(r_start);
            let mut r = self.step_to_r(step);
            let mut n = self.nloen_desc[r];
            let mut dlon = TWO_PI / (n as f64);

            for (offset, count_slot) in chunk.iter_mut().enumerate() {
                let idx = r_start + offset;
                self.fill_grad_y_row(r, k, dlon, &mut row_buf);
                let mut nnz = 0_u32;
                for &(col, val) in row_buf.as_slice() {
                    if val != 0.0 && col as usize != idx {
                        nnz += 1;
                    }
                }
                *count_slot = nnz;

                k += 1;
                if k == n && idx + 1 < nrows {
                    step += 1;
                    k = 0;
                    r = self.step_to_r(step);
                    n = self.nloen_desc[r];
                    dlon = TWO_PI / (n as f64);
                }
            }
        });

        let mut row_ptr = Vec::with_capacity(nrows + 1);
        row_ptr.push(0_u32);
        let mut total_nnz = 0_usize;
        for &c in &row_counts {
            total_nnz += c as usize;
            row_ptr.push(total_nnz as u32);
        }
        drop(row_counts);

        // Pass 2: allocate exact-sized CSR buffers once and fill disjoint row chunks in parallel.
        let mut col_idx = vec![0_u32; total_nnz];
        let mut w = vec![0.0_f64; total_nnz];
        if total_nnz > 0 {
            let tasks = split_csr_row_tasks(&row_ptr, &mut col_idx, &mut w, nrows, tile);
            par_for_each_vec(tasks, parallel, |(r_start, r_end, c_slice, w_slice)| {
                let mut row_buf = SmallRow::<f64, 12>::new(0.0);
                let (mut step, mut k) = self.find_step_and_k(r_start);
                let mut r = self.step_to_r(step);
                let mut n = self.nloen_desc[r];
                let mut dlon = TWO_PI / (n as f64);
                let mut pos = 0_usize;

                for idx in r_start..r_end {
                    self.fill_grad_y_row(r, k, dlon, &mut row_buf);
                    sort_small_row_by_col(row_buf.as_mut_slice());
                    for &(col, val) in row_buf.as_slice() {
                        if val != 0.0 && col as usize != idx {
                            c_slice[pos] = col;
                            w_slice[pos] = val;
                            pos += 1;
                        }
                    }

                    k += 1;
                    if k == n && idx + 1 < r_end {
                        step += 1;
                        k = 0;
                        r = self.step_to_r(step);
                        n = self.nloen_desc[r];
                        dlon = TWO_PI / (n as f64);
                    }
                }
                debug_assert_eq!(pos, c_slice.len());
            });
        }
        // Diagonal dropped; SpMV evaluates `sum w * (f[col] - f[i])` (bit-exact 0 on constants)
        CsrScalar {
            row_ptr,
            col_idx,
            w,
        }
    }

    /// Partition `0..nlat` into point-balanced contiguous `(step_start, step_end, pt_start, pt_end)`
    /// bands for parallel two-pass meridional flux assembly.
    fn partition_step_bands(&self, parallel: bool) -> Vec<(usize, usize, usize, usize)> {
        let nlat = self.nlat;
        if !parallel || nlat <= 1 {
            return vec![(0, nlat, 0, self.npoints)];
        }
        let target_bands = active_rayon_threads().saturating_mul(2).clamp(1, nlat);
        let mut bands = Vec::with_capacity(target_bands);
        let mut step_start = 0_usize;
        let mut pt_start = 0_usize;
        for b in 0..target_bands {
            if step_start >= nlat {
                break;
            }
            let remaining_bands = target_bands - b;
            let remaining_pts = self.npoints - pt_start;
            let target_pts = remaining_pts.div_ceil(remaining_bands);
            let mut step_end = step_start;
            let mut acc_pts = 0_usize;
            while step_end < nlat {
                let n = self.nloen_desc[self.step_to_r(step_end)];
                acc_pts += n;
                step_end += 1;
                if acc_pts >= target_pts || nlat - step_end < remaining_bands - 1 {
                    break;
                }
            }
            if b + 1 == target_bands && step_end < nlat {
                while step_end < nlat {
                    acc_pts += self.nloen_desc[self.step_to_r(step_end)];
                    step_end += 1;
                }
            }
            let pt_end = pt_start + acc_pts;
            bands.push((step_start, step_end, pt_start, pt_end));
            step_start = step_end;
            pt_start = pt_end;
        }
        debug_assert_eq!(pt_start, self.npoints);
        bands
    }

    /// Accumulate conservative meridional flux contributions across the interface between rings
    /// `pair_r` (north) and `pair_r + 1` (south) into the requested `SmallRow<f64, 24>` buffers.
    fn accumulate_ns_face(
        &self,
        pair_r: usize,
        is_lap: bool,
        mut north_buf: Option<&mut [SmallRow<f64, 24>]>,
        mut south_buf: Option<&mut [SmallRow<f64, 24>]>,
    ) {
        let n_n = self.nloen_desc[pair_r];
        let n_s = self.nloen_desc[pair_r + 1];
        let off_n = self.user_offsets_desc[pair_r];
        let off_s = self.user_offsets_desc[pair_r + 1];
        let dlon_n = TWO_PI / (n_n as f64);
        let dlon_s = TWO_PI / (n_s as f64);
        let inv_area_n = 1.0 / (self.dz[pair_r] * dlon_n);
        let inv_area_s = 1.0 / (self.dz[pair_r + 1] * dlon_s);
        let cos_face = self.lat_edges_desc[pair_r + 1].cos();
        let dphi_ns = self.lats_desc[pair_r] - self.lats_desc[pair_r + 1];
        let alpha = self.ns_alpha[pair_r];
        let use_gl3 = n_n.min(n_s) <= 40;

        for_each_ring_subface(n_n, dlon_n, n_s, dlon_s, |a, b| {
            let width = b - a;
            let mid = 0.5 * (a + b);
            let kn = (((mid / dlon_n) + 0.5).floor() as usize) % n_n;
            let ks = (((mid / dlon_s) + 0.5).floor() as usize) % n_s;

            let (q_pts, q_len): ([(f64, f64); 3], usize) = if use_gl3 {
                let xi = 0.387_298_334_620_741_7 * width;
                (
                    [
                        (mid - xi, width * (5.0 / 18.0)),
                        (mid, width * (8.0 / 18.0)),
                        (mid + xi, width * (5.0 / 18.0)),
                    ],
                    3,
                )
            } else {
                let xi = 0.288_675_134_594_812_9 * width;
                (
                    [(mid - xi, 0.5 * width), (mid + xi, 0.5 * width), (0.0, 0.0)],
                    2,
                )
            };

            for &(q_lon, q_w) in &q_pts[..q_len] {
                let (n_pts, n_len) = periodic_ring_interp_weights(n_n, q_lon, off_n);
                let (s_pts, s_len) = periodic_ring_interp_weights(n_s, q_lon, off_s);

                if is_lap {
                    let c_face = q_w * cos_face / dphi_ns;
                    if let Some(nb) = north_buf.as_deref_mut() {
                        let c_n = -c_face * inv_area_n;
                        let rn = &mut nb[kn];
                        for &(col, wt) in &n_pts[..n_len] {
                            add_or_push_small_scalar(rn, col, c_n * wt);
                        }
                        for &(col, wt) in &s_pts[..s_len] {
                            add_or_push_small_scalar(rn, col, -c_n * wt);
                        }
                    }
                    if let Some(sb) = south_buf.as_deref_mut() {
                        let c_s = c_face * inv_area_s;
                        let rs = &mut sb[ks];
                        for &(col, wt) in &n_pts[..n_len] {
                            add_or_push_small_scalar(rs, col, c_s * wt);
                        }
                        for &(col, wt) in &s_pts[..s_len] {
                            add_or_push_small_scalar(rs, col, -c_s * wt);
                        }
                    }
                } else {
                    let c_face = q_w * cos_face;
                    let wn_face = (1.0 - alpha) * c_face;
                    let ws_face = alpha * c_face;
                    if let Some(nb) = north_buf.as_deref_mut() {
                        let rn = &mut nb[kn];
                        for &(col, wt) in &n_pts[..n_len] {
                            add_or_push_small_scalar(rn, col, -wn_face * inv_area_n * wt);
                        }
                        for &(col, wt) in &s_pts[..s_len] {
                            add_or_push_small_scalar(rn, col, -ws_face * inv_area_n * wt);
                        }
                    }
                    if let Some(sb) = south_buf.as_deref_mut() {
                        let rs = &mut sb[ks];
                        for &(col, wt) in &n_pts[..n_len] {
                            add_or_push_small_scalar(rs, col, wn_face * inv_area_s * wt);
                        }
                        for &(col, wt) in &s_pts[..s_len] {
                            add_or_push_small_scalar(rs, col, ws_face * inv_area_s * wt);
                        }
                    }
                }
            }
        });
    }

    /// Sweep a contiguous `step_start..step_end` ring band using two reusable `SmallRow<f64, 24>`
    /// ring buffers, preserving exact north/south face accumulation order for both `lat_asc` modes.
    fn sweep_ns_band(
        &self,
        step_start: usize,
        step_end: usize,
        is_lap: bool,
        scratch: &mut (Vec<SmallRow<f64, 24>>, Vec<SmallRow<f64, 24>>),
        mut on_row: impl FnMut(usize, &mut SmallRow<f64, 24>),
    ) {
        let nlat = self.nlat;
        if step_start >= step_end {
            return;
        }
        let (curr_ring, next_ring) = scratch;

        if step_start > 0 {
            let r_prev = self.step_to_r(step_start - 1);
            let pair_r = if !self.lat_asc { r_prev } else { r_prev - 1 };
            let n_start = self.nloen_desc[self.step_to_r(step_start)];
            if !self.lat_asc {
                self.accumulate_ns_face(pair_r, is_lap, None, Some(&mut curr_ring[..n_start]));
            } else {
                self.accumulate_ns_face(pair_r, is_lap, Some(&mut curr_ring[..n_start]), None);
            }
        }

        for step in step_start..step_end {
            let r = self.step_to_r(step);
            let n_curr = self.nloen_desc[r];
            let has_next_in_band = step + 1 < step_end;

            if step + 1 < nlat {
                let pair_r = if !self.lat_asc { r } else { r - 1 };
                if has_next_in_band {
                    let n_next = self.nloen_desc[self.step_to_r(step + 1)];
                    if !self.lat_asc {
                        self.accumulate_ns_face(
                            pair_r,
                            is_lap,
                            Some(&mut curr_ring[..n_curr]),
                            Some(&mut next_ring[..n_next]),
                        );
                    } else {
                        self.accumulate_ns_face(
                            pair_r,
                            is_lap,
                            Some(&mut next_ring[..n_next]),
                            Some(&mut curr_ring[..n_curr]),
                        );
                    }
                } else if !self.lat_asc {
                    self.accumulate_ns_face(pair_r, is_lap, Some(&mut curr_ring[..n_curr]), None);
                } else {
                    self.accumulate_ns_face(pair_r, is_lap, None, Some(&mut curr_ring[..n_curr]));
                }
            }

            let off_r = self.user_offsets_desc[r];
            for (k, row) in curr_ring[..n_curr].iter_mut().enumerate() {
                on_row(off_r + k, row);
                row.clear();
            }

            if has_next_in_band {
                std::mem::swap(curr_ring, next_ring);
            }
        }
    }

    /// Build exact overlapping-subface conservative meridional CSR for `div_v` (`is_lap = false`)
    /// or `lap_ns` (`is_lap = true`) using a two-pass parallel ring-band `SmallRow<f64, 24>`
    /// builder (`O(threads * max_nloen)` scratch, zero per-cell heap allocations, exact CSR sizing).
    fn build_ns_flux_csr(&self, is_lap: bool) -> CsrScalar {
        let nrows = self.npoints;
        let parallel = should_parallelize(nrows);
        let bands = self.partition_step_bands(parallel);
        let max_nloen = self.nloen_desc.iter().copied().max().unwrap_or(0);
        let init_scratch = || {
            (
                vec![SmallRow::<f64, 24>::new(0.0); max_nloen],
                vec![SmallRow::<f64, 24>::new(0.0); max_nloen],
            )
        };

        // Pass 1: count exact nonzeros per row across all bands in parallel.
        let mut row_counts = vec![0_u32; nrows];
        let mut count_tasks: Vec<(usize, usize, &mut [u32])> = Vec::with_capacity(bands.len());
        let mut rem_counts = row_counts.as_mut_slice();
        for &(step_start, step_end, pt_start, pt_end) in &bands {
            let (head, tail) = rem_counts.split_at_mut(pt_end - pt_start);
            count_tasks.push((step_start, step_end, head));
            rem_counts = tail;
        }
        par_for_each_vec_with_scratch(
            count_tasks,
            parallel,
            init_scratch,
            |(step_start, step_end, counts_slice), scratch| {
                let mut local_idx = 0_usize;
                self.sweep_ns_band(step_start, step_end, is_lap, scratch, |idx, row| {
                    let mut nnz = 0_u32;
                    for &(col, val) in row.as_slice() {
                        if val != 0.0 && (!is_lap || col as usize != idx) {
                            nnz += 1;
                        }
                    }
                    counts_slice[local_idx] = nnz;
                    local_idx += 1;
                });
                debug_assert_eq!(local_idx, counts_slice.len());
            },
        );

        let mut row_ptr = Vec::with_capacity(nrows + 1);
        row_ptr.push(0_u32);
        let mut total_nnz = 0_usize;
        for &c in &row_counts {
            total_nnz += c as usize;
            row_ptr.push(total_nnz as u32);
        }
        drop(row_counts);

        // Pass 2: allocate exact-sized CSR buffers once and write sorted entries in parallel.
        let mut col_idx = vec![0_u32; total_nnz];
        let mut w = vec![0.0_f64; total_nnz];
        if total_nnz > 0 {
            let mut fill_tasks: Vec<(usize, usize, &mut [u32], &mut [f64])> =
                Vec::with_capacity(bands.len());
            let mut col_rest = col_idx.as_mut_slice();
            let mut w_rest = w.as_mut_slice();
            for &(step_start, step_end, pt_start, pt_end) in &bands {
                let band_nnz = (row_ptr[pt_end] - row_ptr[pt_start]) as usize;
                let (c_head, c_tail) = col_rest.split_at_mut(band_nnz);
                let (w_head, w_tail) = w_rest.split_at_mut(band_nnz);
                fill_tasks.push((step_start, step_end, c_head, w_head));
                col_rest = c_tail;
                w_rest = w_tail;
            }
            par_for_each_vec_with_scratch(
                fill_tasks,
                parallel,
                init_scratch,
                |(step_start, step_end, c_slice, w_slice), scratch| {
                    let mut pos = 0_usize;
                    self.sweep_ns_band(step_start, step_end, is_lap, scratch, |idx, row| {
                        sort_small_row_by_col(row.as_mut_slice());
                        for &(col, val) in row.as_slice() {
                            if val != 0.0 && (!is_lap || col as usize != idx) {
                                c_slice[pos] = col;
                                w_slice[pos] = val;
                                pos += 1;
                            }
                        }
                    });
                    debug_assert_eq!(pos, c_slice.len());
                },
            );
        }

        CsrScalar {
            row_ptr,
            col_idx,
            w,
        }
    }

    fn apply_gradient_finite<T: FullposFloat>(
        &self,
        f: &[T],
        inv_r: f64,
        out_x: &mut [T],
        out_y: &mut [T],
    ) {
        let gy_csr = self.get_grad_y();

        let compute_ring = |r: usize, gx_ring: &mut [T], gy_ring: &mut [T]| {
            let n = self.nloen_desc[r];
            let off = self.user_offsets_desc[r];
            let (a1, a2) = ring_grad_x_coeffs(n, self.cos_lat[r]);
            let use_4pt = a2 != 0.0;

            for k in 0..n {
                let idx = off + k;
                let kw = if k == 0 { n - 1 } else { k - 1 };
                let ke = if k + 1 == n { 0 } else { k + 1 };
                let mut df_dx = a1 * (f[off + ke].to_f64() - f[off + kw].to_f64());
                if use_4pt {
                    let kw2 = if kw == 0 { n - 1 } else { kw - 1 };
                    let ke2 = if ke + 1 == n { 0 } else { ke + 1 };
                    df_dx += a2 * (f[off + ke2].to_f64() - f[off + kw2].to_f64());
                }

                let fc = f[idx].to_f64();
                let s = gy_csr.row_ptr[idx] as usize;
                let e = gy_csr.row_ptr[idx + 1] as usize;
                let mut df_dy = 0.0_f64;
                for p in s..e {
                    df_dy += gy_csr.w[p] * (f[gy_csr.col_idx[p] as usize].to_f64() - fc);
                }
                gx_ring[k] = T::from_f64(df_dx * inv_r);
                gy_ring[k] = T::from_f64(df_dy * inv_r);
            }
        };

        run_rings_2(
            out_x,
            out_y,
            &self.nloen_desc,
            self.lat_asc,
            should_parallelize(self.npoints),
            &compute_ring,
        );
    }

    #[cold]
    #[inline(never)]
    fn apply_gradient_masked<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        inv_r: f64,
        out_x: &mut [T],
        out_y: &mut [T],
    ) {
        let gy_csr = self.get_grad_y();
        let nan_t = T::from_f64(f64::NAN);

        let compute_ring = |r: usize, gx_ring: &mut [T], gy_ring: &mut [T]| {
            let n = self.nloen_desc[r];
            let off = self.user_offsets_desc[r];
            let dlon = TWO_PI / (n as f64);
            let inv_dlon_cos = 1.0 / (dlon * self.cos_lat[r]);
            let (a1, a2) = ring_grad_x_coeffs(n, self.cos_lat[r]);
            let use_4pt = a2 != 0.0;

            for k in 0..n {
                let idx = off + k;
                if !point_valid_scalar(f, mask, idx) {
                    gx_ring[k] = nan_t;
                    gy_ring[k] = nan_t;
                    continue;
                }
                let kw = if k == 0 { n - 1 } else { k - 1 };
                let ke = if k + 1 == n { 0 } else { k + 1 };
                let kw2 = if kw == 0 { n - 1 } else { kw - 1 };
                let ke2 = if ke + 1 == n { 0 } else { ke + 1 };
                let iw = off + kw;
                let ie = off + ke;
                let iw2 = off + kw2;
                let ie2 = off + ke2;

                let s = gy_csr.row_ptr[idx] as usize;
                let e = gy_csr.row_ptr[idx + 1] as usize;
                let all_gy_ok =
                    (s..e).all(|p| point_valid_scalar(f, mask, gy_csr.col_idx[p] as usize));
                let ew_ok = point_valid_scalar(f, mask, ie)
                    && point_valid_scalar(f, mask, iw)
                    && (!use_4pt
                        || (point_valid_scalar(f, mask, ie2) && point_valid_scalar(f, mask, iw2)));

                if all_gy_ok && ew_ok {
                    let fc = f[idx].to_f64();
                    let mut df_dx = a1 * (f[ie].to_f64() - f[iw].to_f64());
                    if use_4pt {
                        df_dx += a2 * (f[ie2].to_f64() - f[iw2].to_f64());
                    }
                    let mut df_dy = 0.0_f64;
                    for p in s..e {
                        df_dy += gy_csr.w[p] * (f[gy_csr.col_idx[p] as usize].to_f64() - fc);
                    }
                    gx_ring[k] = T::from_f64(df_dx * inv_r);
                    gy_ring[k] = T::from_f64(df_dy * inv_r);
                } else if all_gy_ok
                    && (point_valid_scalar(f, mask, ie) || point_valid_scalar(f, mask, iw))
                {
                    let fc = f[idx].to_f64();
                    let df_dx =
                        if point_valid_scalar(f, mask, ie) && point_valid_scalar(f, mask, iw) {
                            0.5 * (f[ie].to_f64() - f[iw].to_f64()) * inv_dlon_cos
                        } else if point_valid_scalar(f, mask, ie) {
                            (f[ie].to_f64() - fc) * inv_dlon_cos
                        } else {
                            (fc - f[iw].to_f64()) * inv_dlon_cos
                        };
                    let mut df_dy = 0.0_f64;
                    for p in s..e {
                        df_dy += gy_csr.w[p] * (f[gy_csr.col_idx[p] as usize].to_f64() - fc);
                    }
                    gx_ring[k] = T::from_f64(df_dx * inv_r);
                    gy_ring[k] = T::from_f64(df_dy * inv_r);
                } else {
                    let mut valid_nbrs = Vec::with_capacity((e - s) + 2);
                    for &nb in &[iw, ie] {
                        if nb != idx && point_valid_scalar(f, mask, nb) {
                            valid_nbrs.push((
                                self.node_lats[nb],
                                self.node_lons[nb],
                                f[nb].to_f64(),
                            ));
                        }
                    }
                    for &col_u32 in &gy_csr.col_idx[s..e] {
                        let nb = col_u32 as usize;
                        if nb != idx && nb != iw && nb != ie && point_valid_scalar(f, mask, nb) {
                            valid_nbrs.push((
                                self.node_lats[nb],
                                self.node_lons[nb],
                                f[nb].to_f64(),
                            ));
                        }
                    }
                    let (gx, gy) = eval_coastal_grad_wls(
                        self.node_lats[idx],
                        self.node_lons[idx],
                        f[idx].to_f64(),
                        &valid_nbrs,
                    );
                    gx_ring[k] = T::from_f64(gx * inv_r);
                    gy_ring[k] = T::from_f64(gy * inv_r);
                }
            }
        };

        run_rings_2(
            out_x,
            out_y,
            &self.nloen_desc,
            self.lat_asc,
            should_parallelize(self.npoints),
            &compute_ring,
        );
    }

    fn apply_div_or_curl_finite<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        inv_r: f64,
        curl_mode: bool,
        out: &mut [T],
    ) {
        let dv_csr = self.get_div_v();

        #[inline]
        fn eff_uv<T: FullposFloat>(u: &[T], v: &[T], idx: usize, curl_mode: bool) -> (f64, f64) {
            if curl_mode {
                (v[idx].to_f64(), -u[idx].to_f64())
            } else {
                (u[idx].to_f64(), v[idx].to_f64())
            }
        }

        let compute_ring = |r: usize, dst: &mut [T]| {
            let n = self.nloen_desc[r];
            let off = self.user_offsets_desc[r];
            let (c1, c2) = ring_div_u_coeffs(n, self.dphi_band[r], self.dz[r]);
            let use_4pt = c2 != 0.0;

            for (k, dst_k) in dst.iter_mut().enumerate().take(n) {
                let idx = off + k;
                let kw = if k == 0 { n - 1 } else { k - 1 };
                let ke = if k + 1 == n { 0 } else { k + 1 };
                let (ue, _) = eff_uv(u, v, off + ke, curl_mode);
                let (uw, _) = eff_uv(u, v, off + kw, curl_mode);
                let mut val = c1 * (ue - uw);
                if use_4pt {
                    let kw2 = if kw == 0 { n - 1 } else { kw - 1 };
                    let ke2 = if ke + 1 == n { 0 } else { ke + 1 };
                    let (ue2, _) = eff_uv(u, v, off + ke2, curl_mode);
                    let (uw2, _) = eff_uv(u, v, off + kw2, curl_mode);
                    val += c2 * (ue2 - uw2);
                }

                let s = dv_csr.row_ptr[idx] as usize;
                let e = dv_csr.row_ptr[idx + 1] as usize;
                for p in s..e {
                    let col = dv_csr.col_idx[p] as usize;
                    let (_, vc) = eff_uv(u, v, col, curl_mode);
                    val += dv_csr.w[p] * vc;
                }
                *dst_k = T::from_f64(val * inv_r);
            }
        };

        run_rings_1(
            out,
            &self.nloen_desc,
            self.lat_asc,
            should_parallelize(self.npoints),
            &compute_ring,
        );
    }

    #[cold]
    #[inline(never)]
    fn apply_div_or_curl_masked<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        mask: Option<&[bool]>,
        inv_r: f64,
        curl_mode: bool,
        out: &mut [T],
    ) {
        let dv_csr = self.get_div_v();
        let nan_t = T::from_f64(f64::NAN);

        #[inline]
        fn eff_uv<T: FullposFloat>(u: &[T], v: &[T], idx: usize, curl_mode: bool) -> (f64, f64) {
            if curl_mode {
                (v[idx].to_f64(), -u[idx].to_f64())
            } else {
                (u[idx].to_f64(), v[idx].to_f64())
            }
        }

        let compute_ring = |r: usize, dst: &mut [T]| {
            let n = self.nloen_desc[r];
            let off = self.user_offsets_desc[r];
            let (c1, c2) = ring_div_u_coeffs(n, self.dphi_band[r], self.dz[r]);
            let use_4pt = c2 != 0.0;

            for (k, dst_k) in dst.iter_mut().enumerate().take(n) {
                let idx = off + k;
                if !point_valid_vec(u, v, mask, idx) {
                    *dst_k = nan_t;
                    continue;
                }
                let kw = if k == 0 { n - 1 } else { k - 1 };
                let ke = if k + 1 == n { 0 } else { k + 1 };
                let kw2 = if kw == 0 { n - 1 } else { kw - 1 };
                let ke2 = if ke + 1 == n { 0 } else { ke + 1 };
                let iw = off + kw;
                let ie = off + ke;
                let iw2 = off + kw2;
                let ie2 = off + ke2;
                let s = dv_csr.row_ptr[idx] as usize;
                let e = dv_csr.row_ptr[idx + 1] as usize;

                let all_ok = point_valid_vec(u, v, mask, ie)
                    && point_valid_vec(u, v, mask, iw)
                    && (!use_4pt
                        || (point_valid_vec(u, v, mask, ie2) && point_valid_vec(u, v, mask, iw2)))
                    && (s..e).all(|p| point_valid_vec(u, v, mask, dv_csr.col_idx[p] as usize));
                if all_ok {
                    let (ue, _) = eff_uv(u, v, ie, curl_mode);
                    let (uw, _) = eff_uv(u, v, iw, curl_mode);
                    let mut val = c1 * (ue - uw);
                    if use_4pt {
                        let (ue2, _) = eff_uv(u, v, ie2, curl_mode);
                        let (uw2, _) = eff_uv(u, v, iw2, curl_mode);
                        val += c2 * (ue2 - uw2);
                    }
                    for p in s..e {
                        let col = dv_csr.col_idx[p] as usize;
                        let (_, vc) = eff_uv(u, v, col, curl_mode);
                        val += dv_csr.w[p] * vc;
                    }
                    *dst_k = T::from_f64(val * inv_r);
                } else {
                    let mut valid_nbrs = Vec::with_capacity((e - s) + 2);
                    for &nb in &[iw, ie] {
                        if nb != idx && point_valid_vec(u, v, mask, nb) {
                            let (un, vn) = eff_uv(u, v, nb, curl_mode);
                            valid_nbrs.push((self.node_lats[nb], self.node_lons[nb], un, vn));
                        }
                    }
                    for &col_u32 in &dv_csr.col_idx[s..e] {
                        let nb = col_u32 as usize;
                        if nb != idx && nb != iw && nb != ie && point_valid_vec(u, v, mask, nb) {
                            let (un, vn) = eff_uv(u, v, nb, curl_mode);
                            valid_nbrs.push((self.node_lats[nb], self.node_lons[nb], un, vn));
                        }
                    }
                    let (uc, vc) = eff_uv(u, v, idx, curl_mode);
                    let div_u = eval_coastal_div_wls(
                        self.node_lats[idx],
                        self.node_lons[idx],
                        uc,
                        vc,
                        &valid_nbrs,
                    );
                    *dst_k = T::from_f64(div_u * inv_r);
                }
            }
        };

        run_rings_1(
            out,
            &self.nloen_desc,
            self.lat_asc,
            should_parallelize(self.npoints),
            &compute_ring,
        );
    }

    fn apply_laplacian_single<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        all_valid: bool,
        inv_r2: f64,
        out: &mut [T],
    ) {
        run_1in_1out_with_masked(
            f,
            all_valid,
            out,
            |fi, o| self.apply_laplacian_finite(fi, inv_r2, o),
            |fi, o| self.apply_laplacian_masked(fi, mask, inv_r2, o),
        );
    }

    fn apply_laplacian_finite<T: FullposFloat>(&self, f: &[T], inv_r2: f64, out: &mut [T]) {
        let lap_csr = self.get_lap_ns();

        let compute_ring = |r: usize, dst: &mut [T]| {
            let n = self.nloen_desc[r];
            let off = self.user_offsets_desc[r];
            let (b1, b2) = ring_lap_x_coeffs(n, self.dphi_band[r], self.dz[r], self.cos_lat[r]);
            let use_5pt = b2 != 0.0;

            for (k, dst_k) in dst.iter_mut().enumerate().take(n) {
                let idx = off + k;
                let fc = f[idx].to_f64();
                let kw = if k == 0 { n - 1 } else { k - 1 };
                let ke = if k + 1 == n { 0 } else { k + 1 };
                let mut val = b1 * ((f[off + ke].to_f64() - fc) + (f[off + kw].to_f64() - fc));
                if use_5pt {
                    let kw2 = if kw == 0 { n - 1 } else { kw - 1 };
                    let ke2 = if ke + 1 == n { 0 } else { ke + 1 };
                    val += b2 * ((f[off + ke2].to_f64() - fc) + (f[off + kw2].to_f64() - fc));
                }

                let s = lap_csr.row_ptr[idx] as usize;
                let e = lap_csr.row_ptr[idx + 1] as usize;
                for p in s..e {
                    val += lap_csr.w[p] * (f[lap_csr.col_idx[p] as usize].to_f64() - fc);
                }
                *dst_k = T::from_f64(val * inv_r2);
            }
        };

        run_rings_1(
            out,
            &self.nloen_desc,
            self.lat_asc,
            should_parallelize(self.npoints),
            &compute_ring,
        );
    }

    #[cold]
    #[inline(never)]
    fn apply_laplacian_masked<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        inv_r2: f64,
        out: &mut [T],
    ) {
        let lap_csr = self.get_lap_ns();
        let nan_t = T::from_f64(f64::NAN);

        let compute_ring = |r: usize, dst: &mut [T]| {
            let n = self.nloen_desc[r];
            let off = self.user_offsets_desc[r];
            let (b1, b2) = ring_lap_x_coeffs(n, self.dphi_band[r], self.dz[r], self.cos_lat[r]);
            let use_5pt = b2 != 0.0;

            for (k, dst_k) in dst.iter_mut().enumerate().take(n) {
                let idx = off + k;
                if !point_valid_scalar(f, mask, idx) {
                    *dst_k = nan_t;
                    continue;
                }
                let kw = if k == 0 { n - 1 } else { k - 1 };
                let ke = if k + 1 == n { 0 } else { k + 1 };
                let kw2 = if kw == 0 { n - 1 } else { kw - 1 };
                let ke2 = if ke + 1 == n { 0 } else { ke + 1 };
                let iw = off + kw;
                let ie = off + ke;
                let iw2 = off + kw2;
                let ie2 = off + ke2;
                let s = lap_csr.row_ptr[idx] as usize;
                let e = lap_csr.row_ptr[idx + 1] as usize;

                let all_ok = point_valid_scalar(f, mask, ie)
                    && point_valid_scalar(f, mask, iw)
                    && (!use_5pt
                        || (point_valid_scalar(f, mask, ie2) && point_valid_scalar(f, mask, iw2)))
                    && (s..e).all(|p| point_valid_scalar(f, mask, lap_csr.col_idx[p] as usize));
                if all_ok {
                    let fc = f[idx].to_f64();
                    let mut val = b1 * ((f[ie].to_f64() - fc) + (f[iw].to_f64() - fc));
                    if use_5pt {
                        val += b2 * ((f[ie2].to_f64() - fc) + (f[iw2].to_f64() - fc));
                    }
                    for p in s..e {
                        val += lap_csr.w[p] * (f[lap_csr.col_idx[p] as usize].to_f64() - fc);
                    }
                    *dst_k = T::from_f64(val * inv_r2);
                } else {
                    let mut valid_nbrs = Vec::with_capacity((e - s) + 2);
                    for &nb in &[iw, ie] {
                        if nb != idx && point_valid_scalar(f, mask, nb) {
                            valid_nbrs.push((
                                self.node_lats[nb],
                                self.node_lons[nb],
                                f[nb].to_f64(),
                            ));
                        }
                    }
                    for &col_u32 in &lap_csr.col_idx[s..e] {
                        let nb = col_u32 as usize;
                        if nb != idx && nb != iw && nb != ie && point_valid_scalar(f, mask, nb) {
                            valid_nbrs.push((
                                self.node_lats[nb],
                                self.node_lons[nb],
                                f[nb].to_f64(),
                            ));
                        }
                    }
                    let lap_u = eval_coastal_lap_wls(
                        self.node_lats[idx],
                        self.node_lons[idx],
                        f[idx].to_f64(),
                        &valid_nbrs,
                    );
                    *dst_k = T::from_f64(lap_u * inv_r2);
                }
            }
        };

        run_rings_1(
            out,
            &self.nloen_desc,
            self.lat_asc,
            should_parallelize(self.npoints),
            &compute_ring,
        );
    }
}

// ---------------------------------------------------------------------------
// Engine 3 & 4: General CSR Spherical FVM Plan (HEALPix, Curvilinear, Unstructured)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct MeshCsrPlan {
    npoints: usize,
    node_lats: Vec<f64>,
    node_lons: Vec<f64>,
    area_unit: Vec<f64>,
    polar_nodes: Vec<u32>,
    grad: CsrPair,
    div: CsrPair,
    /// Compact 1-pass Laplacian CSR (used for HEALPix diamond-edge FVM, Curvilinear Q1 CVFEM,
    /// and PointCloud WLS). When `None`, `apply_laplacian` executes conservative two-pass `div(grad)`.
    lap: Option<CsrScalar>,
}

/// Exact integer corner key for HEALPix `(face, ix, iy)` matching `fij_corner_to_z_lon`.
#[inline]
fn healpix_corner_key(nside: usize, face: usize, ix: usize, iy: usize) -> (u32, u32) {
    const PLL: [isize; 12] = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];
    let ns = nside as isize;
    let jr = ((face >> 2) + 2) as isize * ns - (ix as isize) - (iy as isize);
    if jr == 0 {
        return (0, 0);
    }
    if jr == 4 * ns {
        return ((4 * nside) as u32, 0);
    }
    let nr = if jr < ns {
        jr
    } else if jr > 3 * ns {
        4 * ns - jr
    } else {
        ns
    };
    let jp_half = PLL[face] * nr + (ix as isize) - (iy as isize);
    let jp_mod = jp_half.rem_euclid(8 * nr) as u32;
    (jr as u32, jp_mod)
}

/// Linear-reproducing weights `alpha` (`sum(alpha) == 1`, `sum(alpha_r * d_r) == 0`) at a
/// corner `c_xyz` from `K in {3, 4}` surrounding pixel centers `pix_xyz`.
fn linear_reproducing_corner_weights(c_xyz: [f64; 3], pix_xyz: &[[f64; 3]]) -> [f64; 4] {
    let k = pix_xyz.len();
    debug_assert!(k == 3 || k == 4);
    let axis = if c_xyz[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e1 = normalize3(cross3(axis, c_xyz)).unwrap_or([1.0, 0.0, 0.0]);
    let e2 = cross3(c_xyz, e1);

    let mut dx = [0.0_f64; 4];
    let mut dy = [0.0_f64; 4];
    for r in 0..k {
        if let Some((x, y)) = geodesic_normal_xy(c_xyz, e1, e2, pix_xyz[r]) {
            dx[r] = x;
            dy[r] = y;
        }
    }

    if k == 3 {
        // Exact 3-point barycentric coordinates of origin `(0, 0)` in triangle `(d0, d1, d2)`
        let det = (dx[1] - dx[0]) * (dy[2] - dy[0]) - (dx[2] - dx[0]) * (dy[1] - dy[0]);
        if det.abs() > 1.0e-20 {
            let a0 = (dx[1] * dy[2] - dx[2] * dy[1]) / det;
            let a1 = (dx[2] * dy[0] - dx[0] * dy[2]) / det;
            let a2 = 1.0 - a0 - a1;
            if a0.is_finite() && a1.is_finite() && a2.is_finite() {
                return [a0, a1, a2, 0.0];
            }
        }
        return [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0];
    }

    // K == 4: minimum-norm perturbation around `1/4` satisfying `sum(a) = 1`, `sum(a*dx) = 0`, `sum(a*dy) = 0`
    let mx = 0.25 * (dx[0] + dx[1] + dx[2] + dx[3]);
    let my = 0.25 * (dy[0] + dy[1] + dy[2] + dy[3]);
    let mut cx = [0.0; 4];
    let mut cy = [0.0; 4];
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for r in 0..4 {
        cx[r] = dx[r] - mx;
        cy[r] = dy[r] - my;
        sxx += cx[r] * cx[r];
        sxy += cx[r] * cy[r];
        syy += cy[r] * cy[r];
    }
    let det = sxx * syy - sxy * sxy;
    if det.abs() > 1.0e-24 {
        let inv_det = 1.0 / det;
        let lx = (syy * (-mx) - sxy * (-my)) * inv_det;
        let ly = (-sxy * (-mx) + sxx * (-my)) * inv_det;
        let mut out = [0.0; 4];
        for r in 0..4 {
            out[r] = 0.25 + lx * cx[r] + ly * cy[r];
        }
        if out.iter().all(|v| v.is_finite()) {
            return out;
        }
    }
    [0.25, 0.25, 0.25, 0.25]
}

impl MeshCsrPlan {
    /// Build exact geodesic-diamond FVM plan for HEALPix (`H<N>` Ring or `HN<N>` Nested).
    fn build_healpix(spec: HealpixGridSpec) -> Result<Self> {
        const HP_DIV_STRIDE: usize = 9;
        const HP_GRAD_STRIDE: usize = 8;

        let np = spec.npoints;
        if np > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "HEALPix npoints exceeds u32 index limit".to_string(),
            ));
        }
        let ns = spec.nside;
        let parallel = should_parallelize(np);

        // Build all geometry in Ring order first, then permute to Nested if requested.
        let mut ring_lats = vec![0.0_f64; np];
        let mut ring_lons = vec![0.0_f64; np];
        let mut ring_xyz = vec![[0.0_f64; 3]; np];
        let mut basis_lon = vec![[0.0_f64; 3]; np];
        let mut basis_lat = vec![[0.0_f64; 3]; np];

        let fill_geom_chunk = |start: usize,
                               lats_s: &mut [f64],
                               lons_s: &mut [f64],
                               xyz_s: &mut [[f64; 3]],
                               blon_s: &mut [[f64; 3]],
                               blat_s: &mut [[f64; 3]]| {
            for idx in 0..lats_s.len() {
                let (_, _, lat, lon) = spec.ring_pix_coords(start + idx);
                lats_s[idx] = lat;
                lons_s[idx] = lon;
                let (el, ep, rh) = geo_basis(lat, lon);
                xyz_s[idx] = rh;
                blon_s[idx] = el;
                blat_s[idx] = ep;
            }
        };
        if parallel {
            let tile = adaptive_tile(np);
            let jobs: Vec<_> = ring_lats
                .chunks_mut(tile)
                .zip(ring_lons.chunks_mut(tile))
                .zip(ring_xyz.chunks_mut(tile))
                .zip(basis_lon.chunks_mut(tile))
                .zip(basis_lat.chunks_mut(tile))
                .enumerate()
                .map(|(c_idx, ((((la, lo), xyz), blon), blat))| {
                    (c_idx * tile, la, lo, xyz, blon, blat)
                })
                .collect();
            par_for_each_vec(jobs, true, |(start, la, lo, xyz, blon, blat)| {
                fill_geom_chunk(start, la, lo, xyz, blon, blat);
            });
        } else {
            fill_geom_chunk(
                0,
                &mut ring_lats,
                &mut ring_lons,
                &mut ring_xyz,
                &mut basis_lon,
                &mut basis_lat,
            );
        }

        // Exact integer corner table: map `(jr, jp_mod)` -> `corner_id`
        // Inline `([u32; 4], u8)` avoids allocating `np + 2` per-corner `Vec<u32>`s.
        let n_corners_est = np + 2;
        let mut corner_map: HashMap<(u32, u32), u32> = HashMap::with_capacity(n_corners_est);
        let mut corner_xyz: Vec<[f64; 3]> = Vec::with_capacity(n_corners_est);
        let mut corner_pix: Vec<([u32; 4], u8)> = Vec::with_capacity(n_corners_est);
        // Per pixel: 4 corners `[N, W, S, E]`
        let mut pix_corners: Vec<[u32; 4]> = vec![[0; 4]; np];

        for (p, pc_slot) in pix_corners.iter_mut().enumerate() {
            let (face, ix, iy) = spec.ring_pix_to_fij_general(p);
            let corner_coords = [
                (ix + 1, iy + 1), // N
                (ix, iy + 1),     // W
                (ix, iy),         // S
                (ix + 1, iy),     // E
            ];
            let mut cids = [0_u32; 4];
            for (slot, &(cx, cy)) in corner_coords.iter().enumerate() {
                let key = healpix_corner_key(ns, face, cx, cy);
                let cid = if let Some(&existing) = corner_map.get(&key) {
                    existing
                } else {
                    let id = corner_xyz.len() as u32;
                    let (z, lam) = fij_corner_to_z_lon(ns, face, cx, cy);
                    let lat = z.clamp(-1.0, 1.0).asin();
                    corner_xyz.push(latlon_to_unit_xyz(lat, lam));
                    corner_pix.push(([0_u32; 4], 0_u8));
                    corner_map.insert(key, id);
                    id
                };
                cids[slot] = cid;
                let (plist, plen) = &mut corner_pix[cid as usize];
                let slot_idx = *plen as usize;
                if slot_idx < 4 {
                    plist[slot_idx] = p as u32;
                    *plen += 1;
                }
            }
            *pc_slot = cids;
        }
        drop(corner_map);

        let n_corners = corner_xyz.len();
        let mut corner_weights: Vec<[f64; 4]> = vec![[0.0; 4]; n_corners];
        let compute_corner_w = |cid: usize| -> [f64; 4] {
            let (plist, plen) = corner_pix[cid];
            let k = plen as usize;
            let mut pxyz = [[0.0_f64; 3]; 4];
            for r in 0..k {
                pxyz[r] = ring_xyz[plist[r] as usize];
            }
            linear_reproducing_corner_weights(corner_xyz[cid], &pxyz[..k])
        };
        par_chunks_mut(
            &mut corner_weights,
            adaptive_tile(n_corners),
            should_parallelize(n_corners),
            |start, chunk| {
                for (offset, w_slot) in chunk.iter_mut().enumerate() {
                    *w_slot = compute_corner_w(start + offset);
                }
            },
        );

        // Exact geodesic quad area per pixel
        let mut area_unit = vec![0.0_f64; np];
        let compute_area = |p: usize| -> f64 {
            let [cn, cw, cs, ce] = pix_corners[p];
            let pn = corner_xyz[cn as usize];
            let pw = corner_xyz[cw as usize];
            let ps = corner_xyz[cs as usize];
            let pe = corner_xyz[ce as usize];
            sph_tri_area(pn, pw, ps) + sph_tri_area(pn, ps, pe)
        };
        par_chunks_mut(
            &mut area_unit,
            adaptive_tile(np),
            parallel,
            |start, chunk| {
                for (offset, a) in chunk.iter_mut().enumerate() {
                    *a = compute_area(start + offset);
                }
            },
        );

        // Assemble exact conservative diamond-edge FVM divergence/curl in parallel directly into
        // a fixed-stride flat slab (zero `edge_owner` HashMap, zero per-row heap Vecs).
        // Each pixel shares each of its 4 edges with a unique neighbor found via `corner_pix`
        // intersection; canonical `(min_pix, max_pix)` and `(min(c1, c2), max(c1, c2))` edge
        // orientation guarantees identical edge normals on both sides so shared-edge fluxes
        // cancel to machine precision.
        let mut div_lens = vec![0_u32; np];
        let mut div_col = vec![0_u32; np * HP_DIV_STRIDE];
        let mut div_w = vec![[0.0_f64; 2]; np * HP_DIV_STRIDE];

        let fill_div_chunk = |start: usize,
                              lens_s: &mut [u32],
                              col_s: &mut [u32],
                              w_s: &mut [[f64; 2]]| {
            for (local, len_slot) in lens_s.iter_mut().enumerate() {
                let p = start + local;
                let p_u32 = p as u32;
                let corners = pix_corners[p];
                let inv_ap = 1.0 / area_unit[p];
                let mut row = [(0_u32, [0.0_f64; 2]); HP_DIV_STRIDE];
                let mut rlen = 0_usize;

                for e in 0..4 {
                    let c1 = corners[e];
                    let c2 = corners[(e + 1) % 4];
                    let (p1, l1) = corner_pix[c1 as usize];
                    let (p2, l2) = corner_pix[c2 as usize];
                    let mut nbr = None;
                    for &cand in &p1[..l1 as usize] {
                        if cand != p_u32 && p2[..l2 as usize].contains(&cand) {
                            nbr = Some(cand);
                            break;
                        }
                    }
                    let Some(q_u32) = nbr else {
                        continue;
                    };
                    let (min_pix, max_pix, sign) = if p_u32 < q_u32 {
                        (p_u32, q_u32, 1.0_f64)
                    } else {
                        (q_u32, p_u32, -1.0_f64)
                    };
                    let (ca, cb) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
                    let mut s_vec =
                        geodesic_arc_normal_right(corner_xyz[ca as usize], corner_xyz[cb as usize]);
                    if dot3(
                        s_vec,
                        sub3(ring_xyz[max_pix as usize], ring_xyz[min_pix as usize]),
                    ) < 0.0
                    {
                        s_vec = scale3(s_vec, -1.0);
                    }
                    let scale = sign * inv_ap;

                    for &cid in &[ca, cb] {
                        let (plist, plen) = corner_pix[cid as usize];
                        let wts = corner_weights[cid as usize];
                        for slot in 0..(plen as usize) {
                            let pix_r = plist[slot];
                            let r_idx = pix_r as usize;
                            let wt = 0.5 * wts[slot];
                            let fu = wt * dot3(basis_lon[r_idx], s_vec) * scale;
                            let fv = wt * dot3(basis_lat[r_idx], s_vec) * scale;
                            if fu == 0.0 && fv == 0.0 {
                                continue;
                            }
                            let mut found = false;
                            for entry in &mut row[..rlen] {
                                if entry.0 == pix_r {
                                    entry.1[0] += fu;
                                    entry.1[1] += fv;
                                    found = true;
                                    break;
                                }
                            }
                            if !found && rlen < HP_DIV_STRIDE {
                                row[rlen] = (pix_r, [fu, fv]);
                                rlen += 1;
                            }
                        }
                    }
                }

                let out_len = coalesce_pair_slice(p, &mut row[..rlen], false);
                let base = local * HP_DIV_STRIDE;
                for (k, &(c, wv)) in row[..out_len].iter().enumerate() {
                    col_s[base + k] = c;
                    w_s[base + k] = wv;
                }
                *len_slot = out_len as u32;
            }
        };

        if parallel {
            let tile = adaptive_tile(np);
            let jobs: Vec<_> = div_lens
                .chunks_mut(tile)
                .zip(div_col.chunks_mut(tile * HP_DIV_STRIDE))
                .zip(div_w.chunks_mut(tile * HP_DIV_STRIDE))
                .enumerate()
                .map(|(c_idx, ((ls, cs), ws))| (c_idx * tile, ls, cs, ws))
                .collect();
            par_for_each_vec(jobs, true, |(start, ls, cs, ws)| {
                fill_div_chunk(start, ls, cs, ws);
            });
        } else {
            fill_div_chunk(0, &mut div_lens, &mut div_col, &mut div_w);
        }

        let mut div = finalize_fixed_stride_csr_pair(&div_lens, div_col, div_w, HP_DIV_STRIDE);
        drop(div_lens);
        drop(corner_xyz);
        drop(corner_weights);
        drop(ring_xyz);
        drop(basis_lon);
        drop(basis_lat);

        // For Nested order, compute `perm` once and permute `div` before allocating `grad`
        // to keep peak memory bounded.
        let nested_perm: Option<Vec<u32>> = if spec.order == HealpixOrder::Nested {
            let mut perm = vec![0_u32; np];
            par_chunks_mut(&mut perm, adaptive_tile(np), parallel, |start, chunk| {
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    *slot = spec.ring_to_nest(start + offset) as u32;
                }
            });
            div = permute_csr_pair(&div, &perm);
            Some(perm)
        } else {
            None
        };

        // Quadratic 5-basis geodesic WLS gradient over each pixel's 7-8 corner-sharing Moore
        // neighbors: exact O(h^2) everywhere including |z| = 2/3 transition seam & polar caps.
        let mut grad_lens = vec![0_u32; np];
        let mut grad_col = vec![0_u32; np * HP_GRAD_STRIDE];
        let mut grad_w = vec![[0.0_f64; 2]; np * HP_GRAD_STRIDE];

        let fill_grad_chunk =
            |start: usize, lens_s: &mut [u32], col_s: &mut [u32], w_s: &mut [[f64; 2]]| {
                for (local, len_slot) in lens_s.iter_mut().enumerate() {
                    let p = start + local;
                    let mut nbr_ids = [0_u32; HP_GRAD_STRIDE];
                    let mut n_nbrs = 0_usize;
                    for &cid in &pix_corners[p] {
                        let (plist, plen) = corner_pix[cid as usize];
                        for &q in &plist[..plen as usize] {
                            if q as usize != p
                                && !nbr_ids[..n_nbrs].contains(&q)
                                && n_nbrs < HP_GRAD_STRIDE
                            {
                                nbr_ids[n_nbrs] = q;
                                n_nbrs += 1;
                            }
                        }
                    }
                    let mut cands = [(0_u32, 0.0_f64, 0.0_f64); HP_GRAD_STRIDE];
                    for (k, &q) in nbr_ids[..n_nbrs].iter().enumerate() {
                        cands[k] = (q, ring_lats[q as usize], ring_lons[q as usize]);
                    }
                    let mut out_len = 0_usize;
                    let base = local * HP_GRAD_STRIDE;
                    if let Some(wls) = compute_geodesic_wls_weights_fixed(
                        ring_lats[p],
                        ring_lons[p],
                        &cands[..n_nbrs],
                        false,
                        false,
                    ) {
                        for k in 0..wls.len {
                            let nb = wls.nbrs[k];
                            let gw = wls.grad[k];
                            if (gw[0] != 0.0 || gw[1] != 0.0) && nb as usize != p {
                                col_s[base + out_len] = nb;
                                w_s[base + out_len] = gw;
                                out_len += 1;
                            }
                        }
                        sort_pair_slices_in_place(
                            &mut col_s[base..base + out_len],
                            &mut w_s[base..base + out_len],
                        );
                    }
                    *len_slot = out_len as u32;
                }
            };

        if parallel {
            let tile = adaptive_tile(np);
            let jobs: Vec<_> = grad_lens
                .chunks_mut(tile)
                .zip(grad_col.chunks_mut(tile * HP_GRAD_STRIDE))
                .zip(grad_w.chunks_mut(tile * HP_GRAD_STRIDE))
                .enumerate()
                .map(|(c_idx, ((ls, cs), ws))| (c_idx * tile, ls, cs, ws))
                .collect();
            par_for_each_vec(jobs, true, |(start, ls, cs, ws)| {
                fill_grad_chunk(start, ls, cs, ws);
            });
        } else {
            fill_grad_chunk(0, &mut grad_lens, &mut grad_col, &mut grad_w);
        }

        let mut grad = finalize_fixed_stride_csr_pair(&grad_lens, grad_col, grad_w, HP_GRAD_STRIDE);
        drop(grad_lens);
        drop(pix_corners);
        drop(corner_pix);

        // Ring 0 (first 4 pixels) and last ring (last 4 pixels) are the polar cap rings
        let mut polar_nodes: Vec<u32> = Vec::with_capacity(8);
        for p in 0..4.min(np) {
            polar_nodes.push(p as u32);
        }
        if np >= 8 {
            for p in (np - 4)..np {
                polar_nodes.push(p as u32);
            }
        }

        if let Some(perm) = nested_perm {
            grad = permute_csr_pair(&grad, &perm);
            let mut nest_lats = vec![0.0_f64; np];
            let mut nest_lons = vec![0.0_f64; np];
            let mut nest_areas = vec![0.0_f64; np];
            for r in 0..np {
                let n_idx = perm[r] as usize;
                nest_lats[n_idx] = ring_lats[r];
                nest_lons[n_idx] = ring_lons[r];
                nest_areas[n_idx] = area_unit[r];
            }
            for p in &mut polar_nodes {
                *p = perm[*p as usize];
            }
            polar_nodes.sort_unstable();
            return Ok(Self {
                npoints: np,
                node_lats: nest_lats,
                node_lons: nest_lons,
                area_unit: nest_areas,
                polar_nodes,
                grad,
                div,
                lap: None,
            });
        }

        Ok(Self {
            npoints: np,
            node_lats: ring_lats,
            node_lons: ring_lons,
            area_unit,
            polar_nodes,
            grad,
            div,
            lap: None,
        })
    }

    /// Build 3D embedded-sphere element-based median-dual CVFEM plan for an arbitrary
    /// triangle/quad/mixed [`FeMesh`] (used by both [`NablaGrid::Curvilinear`] and
    /// [`NablaGrid::UnstructuredMesh`]).
    fn build_from_fe_mesh(mesh: &FeMesh, try_compact_cvfem_lap: bool) -> Result<Self> {
        let np = mesh.lats_rad.len();
        if np < 3 {
            return Err(FullposError::InvalidGrid(format!(
                "mesh NablaPlan requires at least 3 nodes, got {np}"
            )));
        }
        if np > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "mesh NablaPlan node count exceeds u32 index limit".to_string(),
            ));
        }

        let parallel = should_parallelize(np);
        let mut node_xyz = vec![[0.0_f64; 3]; np];
        let mut basis_lon = vec![[0.0_f64; 3]; np];
        let mut basis_lat = vec![[0.0_f64; 3]; np];
        let tile = adaptive_tile(np);
        par_chunks_mut_3(
            &mut node_xyz,
            &mut basis_lon,
            &mut basis_lat,
            tile,
            parallel,
            |start, xyz_s, blon_s, blat_s| {
                for k in 0..xyz_s.len() {
                    let i = start + k;
                    let (el, ep, rh) = geo_basis(mesh.lats_rad[i], mesh.lons_rad[i]);
                    xyz_s[k] = rh;
                    blon_s[k] = el;
                    blat_s[k] = ep;
                }
            },
        );

        // Normalize cells: deduplicate collapsed vertices, orient CCW from outside sphere
        let n_cells = mesh.connectivity.n_cells();
        let mut cells: Vec<([u32; 4], usize)> = Vec::with_capacity(n_cells);
        let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(n_cells * 3);
        let mut polar_flags = vec![false; np];
        let pole_tol_rad = runtime_config::nabla_pole_tol_rad();
        for i in 0..np {
            if (HALF_PI - mesh.lats_rad[i].abs()).abs() <= pole_tol_rad {
                polar_flags[i] = true;
            }
        }

        let extract_cell = |e: usize| -> ([u32; 4], usize) {
            match &mesh.connectivity {
                FeConnectivity::Triangles(t) => ([t[e][0], t[e][1], t[e][2], u32::MAX], 3),
                FeConnectivity::Quads(q) => (q[e], 4),
                FeConnectivity::Mixed { offsets, vertices } => {
                    let s = offsets[e] as usize;
                    let len = (offsets[e + 1] as usize) - s;
                    if len == 3 {
                        ([vertices[s], vertices[s + 1], vertices[s + 2], u32::MAX], 3)
                    } else {
                        (
                            [
                                vertices[s],
                                vertices[s + 1],
                                vertices[s + 2],
                                vertices[s + 3],
                            ],
                            4,
                        )
                    }
                }
            }
        };

        for e in 0..n_cells {
            let (raw_v, raw_k) = extract_cell(e);
            // Remove consecutive coincident/duplicate vertices (handles Arctic fold pivot quads)
            let mut v = [0_u32; 4];
            let mut k = 0_usize;
            for &vid in &raw_v[..raw_k] {
                if k == 0
                    || (vid != v[k - 1]
                        && dist2_xyz(node_xyz[vid as usize], node_xyz[v[k - 1] as usize])
                            > COINCIDENT_D2)
                {
                    v[k] = vid;
                    k += 1;
                }
            }
            if k > 1
                && (v[k - 1] == v[0]
                    || dist2_xyz(node_xyz[v[k - 1] as usize], node_xyz[v[0] as usize])
                        <= COINCIDENT_D2)
            {
                k -= 1;
            }
            if k < 3 {
                continue;
            }
            // Check CCW orientation on unit sphere using outward signed volume
            let p0 = node_xyz[v[0] as usize];
            let p1 = node_xyz[v[1] as usize];
            let p2 = node_xyz[v[2] as usize];
            let orient = dot3(cross3(sub3(p1, p0), sub3(p2, p0)), add3(add3(p0, p1), p2));
            if orient.abs() <= 1.0e-24 {
                continue;
            }
            if orient < 0.0 {
                v[..k].reverse();
            }

            // Detect cells enclosing North or South pole (stack array: zero heap allocs)
            let mut poly = [[0.0_f64; 3]; 4];
            for a in 0..k {
                poly[a] = node_xyz[v[a] as usize];
            }
            if sph_polygon_contains_point(&poly[..k], [0.0, 0.0, 1.0])
                || sph_polygon_contains_point(&poly[..k], [0.0, 0.0, -1.0])
            {
                for &vid in &v[..k] {
                    polar_flags[vid as usize] = true;
                }
            }

            for a in 0..k {
                let u = v[a];
                let w = v[(a + 1) % k];
                let key = if u < w { (u, w) } else { (w, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
            cells.push((v, k));
        }

        let mut is_boundary_node = vec![false; np];
        for (&(u, w), &cnt) in &edge_counts {
            if cnt == 1 {
                is_boundary_node[u as usize] = true;
                is_boundary_node[w as usize] = true;
            }
        }
        let has_open_boundary = is_boundary_node.iter().any(|&b| b);

        // Pass 1: Dual areas and raw 3D flux accumulations (inline SmallRow avoids per-row heap
        // allocations for typical degree <= 9 vertices)
        const FE_INLINE_CAP: usize = 9;
        let mut area_unit = vec![0.0_f64; np];
        let mut grad_rows: Vec<SmallRow<[f64; 2], FE_INLINE_CAP>> =
            vec![SmallRow::new([0.0; 2]); np];
        let mut div_rows: Vec<SmallRow<[f64; 2], FE_INLINE_CAP>> =
            vec![SmallRow::new([0.0; 2]); np];
        let use_cvfem_lap = try_compact_cvfem_lap;
        let mut lap_rows: Vec<SmallRow<f64, FE_INLINE_CAP>> = if use_cvfem_lap {
            vec![SmallRow::new(0.0); np]
        } else {
            Vec::new()
        };

        // First accumulate exact dual-cell areas so we can divide flux weights directly
        for &(v, k) in &cells {
            let mut sum_p = [0.0_f64; 3];
            for &vid in &v[..k] {
                sum_p = add3(sum_p, node_xyz[vid as usize]);
            }
            let Some(center) = normalize3(sum_p) else {
                continue;
            };
            let mut mids = [[0.0_f64; 3]; 4];
            for a in 0..k {
                let pa = node_xyz[v[a] as usize];
                let pb = node_xyz[v[(a + 1) % k] as usize];
                mids[a] = normalize3(add3(pa, pb)).unwrap_or(center);
            }
            for a in 0..k {
                let pa = node_xyz[v[a] as usize];
                let m_next = mids[a];
                let m_prev = mids[(a + k - 1) % k];
                let scv_area = sph_tri_area(pa, m_next, center) + sph_tri_area(pa, center, m_prev);
                area_unit[v[a] as usize] += scv_area;
            }
        }

        // Second pass: assemble exact sub-control-volume face fluxes
        for &(v, k) in &cells {
            let mut sum_p = [0.0_f64; 3];
            for &vid in &v[..k] {
                sum_p = add3(sum_p, node_xyz[vid as usize]);
            }
            let Some(center) = normalize3(sum_p) else {
                continue;
            };
            let mut mids = [[0.0_f64; 3]; 4];
            for a in 0..k {
                let pa = node_xyz[v[a] as usize];
                let pb = node_xyz[v[(a + 1) % k] as usize];
                mids[a] = normalize3(add3(pa, pb)).unwrap_or(center);
            }

            // Internal sub-faces `mids[a] -> center` separating vertex `a` (left) and `b = (a+1)%k` (right)
            let mut s_vecs = [[0.0_f64; 3]; 4];
            for a in 0..k {
                let b = (a + 1) % k;
                let va = v[a] as usize;
                let vb = v[b] as usize;
                let s_vec = geodesic_arc_normal_right(mids[a], center);
                s_vecs[a] = s_vec;

                // Linear / bilinear interpolation weights at sub-face midpoint `(mids[a] + center)/2`
                let mut wts = [0.0_f64; 4];
                if k == 3 {
                    let c = (a + 2) % 3;
                    wts[a] = 5.0 / 12.0;
                    wts[b] = 5.0 / 12.0;
                    wts[c] = 2.0 / 12.0;
                } else {
                    let c = (a + 2) % 4;
                    let d = (a + 3) % 4;
                    wts[a] = 3.0 / 8.0;
                    wts[b] = 3.0 / 8.0;
                    wts[c] = 1.0 / 8.0;
                    wts[d] = 1.0 / 8.0;
                }

                let inv_aa = if area_unit[va] > 0.0 {
                    1.0 / area_unit[va]
                } else {
                    0.0
                };
                let inv_ab = if area_unit[vb] > 0.0 {
                    1.0 / area_unit[vb]
                } else {
                    0.0
                };

                // Gradient: `+(f_q - f_a) * S` to `a`, `-(f_q - f_b) * S` to `b`
                let sa_x = dot3(s_vec, basis_lon[va]) * inv_aa;
                let sa_y = dot3(s_vec, basis_lat[va]) * inv_aa;
                let sb_x = -dot3(s_vec, basis_lon[vb]) * inv_ab;
                let sb_y = -dot3(s_vec, basis_lat[vb]) * inv_ab;

                let ga = &mut grad_rows[va];
                add_or_push_small_pair(ga, v[a], [-sa_x, -sa_y]);
                for r in 0..k {
                    add_or_push_small_pair(ga, v[r], [sa_x * wts[r], sa_y * wts[r]]);
                }
                let gb = &mut grad_rows[vb];
                add_or_push_small_pair(gb, v[b], [-sb_x, -sb_y]);
                for r in 0..k {
                    add_or_push_small_pair(gb, v[r], [sb_x * wts[r], sb_y * wts[r]]);
                }

                // Divergence: `+V_q · S / A_a` to `a`, `-V_q · S / A_b` to `b`
                for r in 0..k {
                    let vr = v[r] as usize;
                    let fu = wts[r] * dot3(basis_lon[vr], s_vec);
                    let fv = wts[r] * dot3(basis_lat[vr], s_vec);
                    add_or_push_small_pair(&mut div_rows[va], v[r], [fu * inv_aa, fv * inv_aa]);
                    add_or_push_small_pair(&mut div_rows[vb], v[r], [-fu * inv_ab, -fv * inv_ab]);
                }

                // Boundary half-edges when `(v[a], v[b])` is an open domain boundary edge
                let ekey = if v[a] < v[b] {
                    (v[a], v[b])
                } else {
                    (v[b], v[a])
                };
                if edge_counts.get(&ekey).copied() == Some(1) {
                    // Half-edge `pa -> mids[a]` belongs to dual cell `va` (outward normal = right of `pa -> mids[a]`)
                    let s_ba = geodesic_arc_normal_right(node_xyz[va], mids[a]);
                    let sba_x = dot3(s_ba, basis_lon[va]) * inv_aa;
                    let sba_y = dot3(s_ba, basis_lat[va]) * inv_aa;
                    // Midpoint value `0.75 * f_a + 0.25 * f_b` -> `(f_mid - f_a) = 0.25 * (f_b - f_a)`
                    let ga = &mut grad_rows[va];
                    add_or_push_small_pair(ga, v[a], [-0.25 * sba_x, -0.25 * sba_y]);
                    add_or_push_small_pair(ga, v[b], [0.25 * sba_x, 0.25 * sba_y]);
                    let da = &mut div_rows[va];
                    add_or_push_small_pair(
                        da,
                        v[a],
                        [
                            0.75 * dot3(basis_lon[va], s_ba) * inv_aa,
                            0.75 * dot3(basis_lat[va], s_ba) * inv_aa,
                        ],
                    );
                    add_or_push_small_pair(
                        da,
                        v[b],
                        [
                            0.25 * dot3(basis_lon[vb], s_ba) * inv_aa,
                            0.25 * dot3(basis_lat[vb], s_ba) * inv_aa,
                        ],
                    );

                    // Half-edge `mids[a] -> pb` belongs to dual cell `vb`
                    let s_bb = geodesic_arc_normal_right(mids[a], node_xyz[vb]);
                    let sbb_x = dot3(s_bb, basis_lon[vb]) * inv_ab;
                    let sbb_y = dot3(s_bb, basis_lat[vb]) * inv_ab;
                    let gb = &mut grad_rows[vb];
                    add_or_push_small_pair(gb, v[b], [-0.25 * sbb_x, -0.25 * sbb_y]);
                    add_or_push_small_pair(gb, v[a], [0.25 * sbb_x, 0.25 * sbb_y]);
                    let db = &mut div_rows[vb];
                    add_or_push_small_pair(
                        db,
                        v[a],
                        [
                            0.25 * dot3(basis_lon[va], s_bb) * inv_ab,
                            0.25 * dot3(basis_lat[va], s_bb) * inv_ab,
                        ],
                    );
                    add_or_push_small_pair(
                        db,
                        v[b],
                        [
                            0.75 * dot3(basis_lon[vb], s_bb) * inv_ab,
                            0.75 * dot3(basis_lat[vb], s_bb) * inv_ab,
                        ],
                    );
                }
            }

            // Compact P1 (triangle) & Q1 (quad) CVFEM conservative diffusive flux
            if use_cvfem_lap {
                let axis = if center[2].abs() < 0.9 {
                    [0.0, 0.0, 1.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                if let Some(e1) = normalize3(cross3(axis, center)) {
                    let e2 = cross3(center, e1);
                    let mut qx = [0.0_f64; 4];
                    let mut qy = [0.0_f64; 4];
                    let mut ok = true;
                    for r in 0..k {
                        if let Some((x, y)) =
                            geodesic_normal_xy(center, e1, e2, node_xyz[v[r] as usize])
                        {
                            qx[r] = x;
                            qy[r] = y;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok && k == 3 {
                        // Linear P1 triangle gradient (cotangent-equivalent conservative CVFEM)
                        let det =
                            (qx[1] - qx[0]) * (qy[2] - qy[0]) - (qx[2] - qx[0]) * (qy[1] - qy[0]);
                        if det.abs() > 1.0e-24 {
                            let inv_det = 1.0 / det;
                            let gx_tri = [
                                (qy[1] - qy[2]) * inv_det,
                                (qy[2] - qy[0]) * inv_det,
                                (qy[0] - qy[1]) * inv_det,
                            ];
                            let gy_tri = [
                                (qx[2] - qx[1]) * inv_det,
                                (qx[0] - qx[2]) * inv_det,
                                (qx[1] - qx[0]) * inv_det,
                            ];
                            for a in 0..3 {
                                let b = (a + 1) % 3;
                                let va = v[a] as usize;
                                let vb = v[b] as usize;
                                let s_vec = s_vecs[a];
                                let se1 = dot3(s_vec, e1);
                                let se2 = dot3(s_vec, e2);
                                let inv_aa = if area_unit[va] > 0.0 {
                                    1.0 / area_unit[va]
                                } else {
                                    0.0
                                };
                                let inv_ab = if area_unit[vb] > 0.0 {
                                    1.0 / area_unit[vb]
                                } else {
                                    0.0
                                };
                                for r in 0..3 {
                                    let flux_r = gx_tri[r] * se1 + gy_tri[r] * se2;
                                    add_or_push_small_scalar(
                                        &mut lap_rows[va],
                                        v[r],
                                        flux_r * inv_aa,
                                    );
                                    add_or_push_small_scalar(
                                        &mut lap_rows[vb],
                                        v[r],
                                        -flux_r * inv_ab,
                                    );
                                }
                            }
                        }
                    } else if ok && k == 4 {
                        // Reference quad corners: v0=(0,0), v1=(1,0), v2=(1,1), v3=(0,1)
                        // Sub-face midpoints `(xi, eta)` for internal sub-faces a=0..4:
                        const SCVF_XI_ETA: [(f64, f64); 4] = [
                            (0.5, 0.25), // edge 0-1
                            (0.75, 0.5), // edge 1-2
                            (0.5, 0.75), // edge 2-3
                            (0.25, 0.5), // edge 3-0
                        ];
                        for a in 0..4 {
                            let b = (a + 1) % 4;
                            let va = v[a] as usize;
                            let vb = v[b] as usize;
                            let (xi, eta) = SCVF_XI_ETA[a];
                            let dndxi = [-(1.0 - eta), 1.0 - eta, eta, -eta];
                            let dndeta = [-(1.0 - xi), -xi, xi, 1.0 - xi];
                            let mut j00 = 0.0;
                            let mut j01 = 0.0;
                            let mut j10 = 0.0;
                            let mut j11 = 0.0;
                            for r in 0..4 {
                                j00 += dndxi[r] * qx[r];
                                j01 += dndeta[r] * qx[r];
                                j10 += dndxi[r] * qy[r];
                                j11 += dndeta[r] * qy[r];
                            }
                            let det = j00 * j11 - j01 * j10;
                            if det.abs() <= 1.0e-24 {
                                continue;
                            }
                            let inv_det = 1.0 / det;
                            let s_vec = s_vecs[a];
                            let se1 = dot3(s_vec, e1);
                            let se2 = dot3(s_vec, e2);
                            let inv_aa = if area_unit[va] > 0.0 {
                                1.0 / area_unit[va]
                            } else {
                                0.0
                            };
                            let inv_ab = if area_unit[vb] > 0.0 {
                                1.0 / area_unit[vb]
                            } else {
                                0.0
                            };
                            for r in 0..4 {
                                let gx_r = (j11 * dndxi[r] - j10 * dndeta[r]) * inv_det;
                                let gy_r = (-j01 * dndxi[r] + j00 * dndeta[r]) * inv_det;
                                let flux_r = gx_r * se1 + gy_r * se2;
                                add_or_push_small_scalar(&mut lap_rows[va], v[r], flux_r * inv_aa);
                                add_or_push_small_scalar(&mut lap_rows[vb], v[r], -flux_r * inv_ab);
                            }
                        }
                    }
                }
            }
        }
        drop(edge_counts);
        drop(cells);
        drop(basis_lon);
        drop(basis_lat);

        // For open regional meshes (`ProjectedGrid` / regional `CurvilinearGrid` / open unstructured),
        // replace open boundary rows of `lap_rows` with 2nd-order geodesic WLS using a 2-ring
        // neighborhood so open boundary nodes do not suffer artificial zero-Neumann flux error.
        let lap_opt = if use_cvfem_lap {
            if has_open_boundary {
                let kd = SphereKdTree::build(&mesh.lats_rad, &mesh.lons_rad)?;
                let k_query = np.min(16);
                let fill_bnd_chunk =
                    |start: usize, bnd_s: &[bool], rows_s: &mut [SmallRow<f64, FE_INLINE_CAP>]| {
                        if !bnd_s.iter().any(|&b| b) {
                            return;
                        }
                        let mut scratch = KdScratch::new();
                        let mut knn_buf: Vec<(u32, f64)> = Vec::with_capacity(k_query);
                        let mut cands = [(0_u32, 0.0_f64, 0.0_f64); MAX_WLS_NBRS];
                        for (local, (&is_bnd, row)) in
                            bnd_s.iter().zip(rows_s.iter_mut()).enumerate()
                        {
                            if !is_bnd {
                                continue;
                            }
                            let i = start + local;
                            kd.k_nearest(node_xyz[i], k_query, &mut scratch, &mut knn_buf);
                            let mut n_cands = 0_usize;
                            for &(j, _) in &knn_buf {
                                if j as usize != i && n_cands < MAX_WLS_NBRS {
                                    cands[n_cands] =
                                        (j, mesh.lats_rad[j as usize], mesh.lons_rad[j as usize]);
                                    n_cands += 1;
                                }
                            }
                            if let Some(wls) = compute_geodesic_wls_weights_fixed(
                                mesh.lats_rad[i],
                                mesh.lons_rad[i],
                                &cands[..n_cands],
                                false,
                                true,
                            ) {
                                if wls.has_lap {
                                    row.clear();
                                    let mut self_w = 0.0_f64;
                                    for k in 0..wls.len {
                                        let w_nb = wls.lap[k];
                                        row.push(wls.nbrs[k], w_nb);
                                        self_w -= w_nb;
                                    }
                                    row.push(i as u32, self_w);
                                }
                            }
                        }
                    };
                par_chunks_mut(
                    &mut lap_rows,
                    adaptive_tile(np),
                    parallel,
                    |start, rows_s| {
                        fill_bnd_chunk(
                            start,
                            &is_boundary_node[start..start + rows_s.len()],
                            rows_s,
                        );
                    },
                );
            }
            Some(build_csr_scalar_from_small_rows(lap_rows, true))
        } else {
            None
        };

        let polar_nodes: Vec<u32> = polar_flags
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(i as u32))
            .collect();

        Ok(Self {
            npoints: np,
            node_lats: mesh.lats_rad.clone(),
            node_lons: mesh.lons_rad.clone(),
            area_unit,
            polar_nodes,
            grad: build_csr_pair_from_small_rows(grad_rows, true),
            div: build_csr_pair_from_small_rows(div_rows, false),
            lap: lap_opt,
        })
    }

    /// Build geodesic normal-coordinate quadratic WLS plan for a connectivity-free point cloud.
    fn build_point_cloud(lats_rad: &[f64], lons_rad: &[f64]) -> Result<Self> {
        const PC_GRAD_STRIDE: usize = 15;
        const PC_DIV_STRIDE: usize = 16;
        const PC_LAP_STRIDE: usize = 15;

        let np = lats_rad.len();
        if lons_rad.len() != np {
            return Err(FullposError::dim_mismatch(
                format!("{np} latitudes"),
                format!("{} longitudes", lons_rad.len()),
            ));
        }
        if np < 3 {
            return Err(FullposError::InvalidGrid(format!(
                "unstructured point cloud requires at least 3 points, got {np}"
            )));
        }
        if np > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "unstructured point cloud exceeds u32 index limit".to_string(),
            ));
        }
        let kd = SphereKdTree::build(lats_rad, lons_rad)?;
        let k_query = np.min(16);
        let parallel = should_parallelize(np);

        let mut area_unit = vec![0.0_f64; np];
        let mut grad_lens = vec![0_u32; np];
        let mut grad_col = vec![0_u32; np * PC_GRAD_STRIDE];
        let mut grad_w = vec![[0.0_f64; 2]; np * PC_GRAD_STRIDE];
        let mut div_lens = vec![0_u32; np];
        let mut div_col = vec![0_u32; np * PC_DIV_STRIDE];
        let mut div_w = vec![[0.0_f64; 2]; np * PC_DIV_STRIDE];
        let mut lap_lens = vec![0_u32; np];
        let mut lap_col = vec![0_u32; np * PC_LAP_STRIDE];
        let mut lap_w = vec![0.0_f64; np * PC_LAP_STRIDE];
        let has_all_lap = std::sync::atomic::AtomicBool::new(true);

        #[allow(clippy::too_many_arguments)]
        let fill_pc_chunk = |start: usize,
                             area_s: &mut [f64],
                             g_lens: &mut [u32],
                             g_col: &mut [u32],
                             g_w: &mut [[f64; 2]],
                             d_lens: &mut [u32],
                             d_col: &mut [u32],
                             d_w: &mut [[f64; 2]],
                             l_lens: &mut [u32],
                             l_col: &mut [u32],
                             l_w: &mut [f64]| {
            let mut scratch = KdScratch::new();
            let mut knn_buf: Vec<(u32, f64)> = Vec::with_capacity(k_query);
            let mut cands = [(0_u32, 0.0_f64, 0.0_f64); PC_GRAD_STRIDE];
            let mut chunk_has_all_lap = true;

            for local in 0..area_s.len() {
                let i = start + local;
                let p_i = latlon_to_unit_xyz(lats_rad[i], lons_rad[i]);
                kd.k_nearest(p_i, k_query, &mut scratch, &mut knn_buf);

                let mut n_cands = 0_usize;
                let mut nearest_r = 0.0_f64;
                for &(j, d2) in &knn_buf {
                    if j as usize == i || d2 <= COINCIDENT_D2 {
                        continue;
                    }
                    if nearest_r == 0.0 {
                        nearest_r = chord2_to_arc_rad(d2);
                    }
                    if n_cands < PC_GRAD_STRIDE {
                        cands[n_cands] = (j, lats_rad[j as usize], lons_rad[j as usize]);
                        n_cands += 1;
                    }
                }
                area_s[local] = if nearest_r > 0.0 {
                    0.25 * PI * nearest_r * nearest_r
                } else {
                    4.0 * PI / (np as f64)
                };

                let mut g_len = 0_usize;
                let mut d_len = 0_usize;
                let mut l_len = 0_usize;

                if let Some(wls) = compute_geodesic_wls_weights_fixed(
                    lats_rad[i],
                    lons_rad[i],
                    &cands[..n_cands],
                    true,
                    true,
                ) {
                    let g_base = local * PC_GRAD_STRIDE;
                    for k in 0..wls.len {
                        let nb = wls.nbrs[k];
                        let gw = wls.grad[k];
                        if (gw[0] != 0.0 || gw[1] != 0.0) && nb as usize != i {
                            g_col[g_base + g_len] = nb;
                            g_w[g_base + g_len] = gw;
                            g_len += 1;
                        }
                    }
                    sort_pair_slices_in_place(
                        &mut g_col[g_base..g_base + g_len],
                        &mut g_w[g_base..g_base + g_len],
                    );

                    let d_base = local * PC_DIV_STRIDE;
                    if wls.div_self[0] != 0.0 || wls.div_self[1] != 0.0 {
                        d_col[d_base + d_len] = i as u32;
                        d_w[d_base + d_len] = wls.div_self;
                        d_len += 1;
                    }
                    for k in 0..wls.len {
                        let dw = wls.div[k];
                        if dw[0] != 0.0 || dw[1] != 0.0 {
                            d_col[d_base + d_len] = wls.nbrs[k];
                            d_w[d_base + d_len] = dw;
                            d_len += 1;
                        }
                    }
                    sort_pair_slices_in_place(
                        &mut d_col[d_base..d_base + d_len],
                        &mut d_w[d_base..d_base + d_len],
                    );

                    if wls.has_lap {
                        let l_base = local * PC_LAP_STRIDE;
                        for k in 0..wls.len {
                            let nb = wls.nbrs[k];
                            let w_nb = wls.lap[k];
                            if w_nb != 0.0 && nb as usize != i {
                                l_col[l_base + l_len] = nb;
                                l_w[l_base + l_len] = w_nb;
                                l_len += 1;
                            }
                        }
                        sort_scalar_slices_in_place(
                            &mut l_col[l_base..l_base + l_len],
                            &mut l_w[l_base..l_base + l_len],
                        );
                    } else {
                        chunk_has_all_lap = false;
                    }
                } else {
                    chunk_has_all_lap = false;
                }

                g_lens[local] = g_len as u32;
                d_lens[local] = d_len as u32;
                l_lens[local] = l_len as u32;
            }
            if !chunk_has_all_lap {
                has_all_lap.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        };

        if parallel {
            let tile = adaptive_tile(np);
            let jobs: Vec<_> = area_unit
                .chunks_mut(tile)
                .zip(grad_lens.chunks_mut(tile))
                .zip(grad_col.chunks_mut(tile * PC_GRAD_STRIDE))
                .zip(grad_w.chunks_mut(tile * PC_GRAD_STRIDE))
                .zip(div_lens.chunks_mut(tile))
                .zip(div_col.chunks_mut(tile * PC_DIV_STRIDE))
                .zip(div_w.chunks_mut(tile * PC_DIV_STRIDE))
                .zip(lap_lens.chunks_mut(tile))
                .zip(lap_col.chunks_mut(tile * PC_LAP_STRIDE))
                .zip(lap_w.chunks_mut(tile * PC_LAP_STRIDE))
                .enumerate()
                .map(
                    |(c_idx, (((((((((a, gl), gc), gw), dl), dc), dw), ll), lc), lw))| {
                        (c_idx * tile, a, gl, gc, gw, dl, dc, dw, ll, lc, lw)
                    },
                )
                .collect();
            par_for_each_vec(
                jobs,
                true,
                |(start, a, gl, gc, gw, dl, dc, dw, ll, lc, lw)| {
                    fill_pc_chunk(start, a, gl, gc, gw, dl, dc, dw, ll, lc, lw);
                },
            );
        } else {
            fill_pc_chunk(
                0,
                &mut area_unit,
                &mut grad_lens,
                &mut grad_col,
                &mut grad_w,
                &mut div_lens,
                &mut div_col,
                &mut div_w,
                &mut lap_lens,
                &mut lap_col,
                &mut lap_w,
            );
        }

        let grad = finalize_fixed_stride_csr_pair(&grad_lens, grad_col, grad_w, PC_GRAD_STRIDE);
        let div = finalize_fixed_stride_csr_pair(&div_lens, div_col, div_w, PC_DIV_STRIDE);
        let lap = if has_all_lap.load(std::sync::atomic::Ordering::Relaxed) {
            Some(finalize_fixed_stride_csr_scalar(
                &lap_lens,
                lap_col,
                lap_w,
                PC_LAP_STRIDE,
            ))
        } else {
            None
        };

        let pole_tol_rad = runtime_config::nabla_pole_tol_rad();
        let polar_nodes: Vec<u32> = lats_rad
            .iter()
            .enumerate()
            .filter_map(|(i, &la)| ((HALF_PI - la.abs()).abs() <= pole_tol_rad).then_some(i as u32))
            .collect();

        Ok(Self {
            npoints: np,
            node_lats: lats_rad.to_vec(),
            node_lons: lons_rad.to_vec(),
            area_unit,
            polar_nodes,
            grad,
            div,
            lap,
        })
    }

    fn apply_gradient_finite<T: FullposFloat>(
        &self,
        f: &[T],
        inv_r: f64,
        out_x: &mut [T],
        out_y: &mut [T],
    ) {
        let rp = &self.grad.row_ptr;
        let ci = &self.grad.col_idx;
        let w = &self.grad.w;

        let eval_range = |start: usize, gx_slice: &mut [T], gy_slice: &mut [T]| {
            for (loc, (ox, oy)) in gx_slice.iter_mut().zip(gy_slice.iter_mut()).enumerate() {
                let i = start + loc;
                let fi = f[i].to_f64();
                let s = rp[i] as usize;
                let e = rp[i + 1] as usize;
                let mut ax = 0.0_f64;
                let mut ay = 0.0_f64;
                for p in s..e {
                    let df = f[ci[p] as usize].to_f64() - fi;
                    let [wx, wy] = w[p];
                    ax += wx * df;
                    ay += wy * df;
                }
                *ox = T::from_f64(ax * inv_r);
                *oy = T::from_f64(ay * inv_r);
            }
        };

        let tile = adaptive_tile(self.npoints);
        run_chunks_2(
            out_x,
            out_y,
            tile,
            should_parallelize(self.npoints),
            &|t_idx, gx_c, gy_c| eval_range(t_idx * tile, gx_c, gy_c),
        );
    }

    #[cold]
    #[inline(never)]
    fn apply_gradient_masked<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        inv_r: f64,
        out_x: &mut [T],
        out_y: &mut [T],
    ) {
        let rp = &self.grad.row_ptr;
        let ci = &self.grad.col_idx;
        let w = &self.grad.w;
        let nan_t = T::from_f64(f64::NAN);

        let eval_range = |start: usize, gx_slice: &mut [T], gy_slice: &mut [T]| {
            let mut valid_nbrs = Vec::with_capacity(16);
            for (loc, (ox, oy)) in gx_slice.iter_mut().zip(gy_slice.iter_mut()).enumerate() {
                let i = start + loc;
                if !point_valid_scalar(f, mask, i) {
                    *ox = nan_t;
                    *oy = nan_t;
                    continue;
                }
                let fi = f[i].to_f64();
                let s = rp[i] as usize;
                let e = rp[i + 1] as usize;
                let row_ok = (s..e).all(|p| point_valid_scalar(f, mask, ci[p] as usize));
                if row_ok {
                    let mut ax = 0.0_f64;
                    let mut ay = 0.0_f64;
                    for p in s..e {
                        let df = f[ci[p] as usize].to_f64() - fi;
                        let [wx, wy] = w[p];
                        ax += wx * df;
                        ay += wy * df;
                    }
                    *ox = T::from_f64(ax * inv_r);
                    *oy = T::from_f64(ay * inv_r);
                } else {
                    valid_nbrs.clear();
                    for &col_u32 in &ci[s..e] {
                        let nb = col_u32 as usize;
                        if nb != i && point_valid_scalar(f, mask, nb) {
                            valid_nbrs.push((
                                self.node_lats[nb],
                                self.node_lons[nb],
                                f[nb].to_f64(),
                            ));
                        }
                    }
                    let (gx, gy) = eval_coastal_grad_wls(
                        self.node_lats[i],
                        self.node_lons[i],
                        fi,
                        &valid_nbrs,
                    );
                    *ox = T::from_f64(gx * inv_r);
                    *oy = T::from_f64(gy * inv_r);
                }
            }
        };

        let tile = adaptive_tile(self.npoints);
        run_chunks_2(
            out_x,
            out_y,
            tile,
            should_parallelize(self.npoints),
            &|t_idx, gx_c, gy_c| eval_range(t_idx * tile, gx_c, gy_c),
        );
    }

    fn apply_div_or_curl_finite<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        inv_r: f64,
        curl_mode: bool,
        out: &mut [T],
    ) {
        let rp = &self.div.row_ptr;
        let ci = &self.div.col_idx;
        let w = &self.div.w;

        let eval_range = |start: usize, dst: &mut [T]| {
            if !curl_mode {
                for (loc, slot) in dst.iter_mut().enumerate() {
                    let i = start + loc;
                    let s = rp[i] as usize;
                    let e = rp[i + 1] as usize;
                    let mut acc = 0.0_f64;
                    for p in s..e {
                        let c = ci[p] as usize;
                        let [wu, wv] = w[p];
                        acc += wu * u[c].to_f64() + wv * v[c].to_f64();
                    }
                    *slot = T::from_f64(acc * inv_r);
                }
            } else {
                for (loc, slot) in dst.iter_mut().enumerate() {
                    let i = start + loc;
                    let s = rp[i] as usize;
                    let e = rp[i + 1] as usize;
                    let mut acc = 0.0_f64;
                    for p in s..e {
                        let c = ci[p] as usize;
                        let [wu, wv] = w[p];
                        acc += wu * v[c].to_f64() - wv * u[c].to_f64();
                    }
                    *slot = T::from_f64(acc * inv_r);
                }
            }
        };

        let tile = adaptive_tile(self.npoints);
        run_chunks_1(
            out,
            tile,
            should_parallelize(self.npoints),
            &|t_idx, chunk| eval_range(t_idx * tile, chunk),
        );
    }

    #[cold]
    #[inline(never)]
    fn apply_div_or_curl_masked<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        mask: Option<&[bool]>,
        inv_r: f64,
        curl_mode: bool,
        out: &mut [T],
    ) {
        let rp = &self.div.row_ptr;
        let ci = &self.div.col_idx;
        let w = &self.div.w;
        let nan_t = T::from_f64(f64::NAN);

        let eval_range = |start: usize, dst: &mut [T]| {
            let mut valid_nbrs = Vec::with_capacity(16);
            for (loc, slot) in dst.iter_mut().enumerate() {
                let i = start + loc;
                if !point_valid_vec(u, v, mask, i) {
                    *slot = nan_t;
                    continue;
                }
                let s = rp[i] as usize;
                let e = rp[i + 1] as usize;
                let row_ok = (s..e).all(|p| point_valid_vec(u, v, mask, ci[p] as usize));
                if row_ok {
                    let mut acc = 0.0_f64;
                    if !curl_mode {
                        for p in s..e {
                            let c = ci[p] as usize;
                            let [wu, wv] = w[p];
                            acc += wu * u[c].to_f64() + wv * v[c].to_f64();
                        }
                    } else {
                        for p in s..e {
                            let c = ci[p] as usize;
                            let [wu, wv] = w[p];
                            acc += wu * v[c].to_f64() - wv * u[c].to_f64();
                        }
                    }
                    *slot = T::from_f64(acc * inv_r);
                } else {
                    valid_nbrs.clear();
                    for &col_u32 in &ci[s..e] {
                        let nb = col_u32 as usize;
                        if nb != i && point_valid_vec(u, v, mask, nb) {
                            let (un, vn) = if curl_mode {
                                (v[nb].to_f64(), -u[nb].to_f64())
                            } else {
                                (u[nb].to_f64(), v[nb].to_f64())
                            };
                            valid_nbrs.push((self.node_lats[nb], self.node_lons[nb], un, vn));
                        }
                    }
                    let (uc, vc) = if curl_mode {
                        (v[i].to_f64(), -u[i].to_f64())
                    } else {
                        (u[i].to_f64(), v[i].to_f64())
                    };
                    let val = eval_coastal_div_wls(
                        self.node_lats[i],
                        self.node_lons[i],
                        uc,
                        vc,
                        &valid_nbrs,
                    );
                    *slot = T::from_f64(val * inv_r);
                }
            }
        };

        let tile = adaptive_tile(self.npoints);
        run_chunks_1(
            out,
            tile,
            should_parallelize(self.npoints),
            &|t_idx, chunk| eval_range(t_idx * tile, chunk),
        );
    }

    fn apply_laplacian_single<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        all_valid: bool,
        inv_r2: f64,
        out: &mut [T],
    ) {
        if let Some(ref lap_csr) = self.lap {
            run_1in_1out_with_masked(
                f,
                all_valid,
                out,
                |fi, o| self.apply_laplacian_csr_finite(lap_csr, fi, inv_r2, o),
                |fi, o| self.apply_laplacian_csr_masked(lap_csr, fi, mask, inv_r2, o),
            );
        } else {
            run_1in_1out_with_masked(
                f,
                false,
                out,
                |_, _| unreachable!(),
                |fi, o| self.apply_laplacian_two_pass(fi, mask, all_valid, inv_r2, o),
            );
        }
    }

    fn apply_laplacian_csr_finite<T: FullposFloat>(
        &self,
        lap_csr: &CsrScalar,
        f: &[T],
        inv_r2: f64,
        out: &mut [T],
    ) {
        let rp = &lap_csr.row_ptr;
        let ci = &lap_csr.col_idx;
        let w = &lap_csr.w;

        let eval_range = |start: usize, dst: &mut [T]| {
            for (loc, slot) in dst.iter_mut().enumerate() {
                let i = start + loc;
                let fi = f[i].to_f64();
                let s = rp[i] as usize;
                let e = rp[i + 1] as usize;
                let mut acc = 0.0_f64;
                for p in s..e {
                    acc += w[p] * (f[ci[p] as usize].to_f64() - fi);
                }
                *slot = T::from_f64(acc * inv_r2);
            }
        };

        let tile = adaptive_tile(self.npoints);
        run_chunks_1(
            out,
            tile,
            should_parallelize(self.npoints),
            &|t_idx, chunk| eval_range(t_idx * tile, chunk),
        );
    }

    #[cold]
    #[inline(never)]
    fn apply_laplacian_csr_masked<T: FullposFloat>(
        &self,
        lap_csr: &CsrScalar,
        f: &[T],
        mask: Option<&[bool]>,
        inv_r2: f64,
        out: &mut [T],
    ) {
        let rp = &lap_csr.row_ptr;
        let ci = &lap_csr.col_idx;
        let w = &lap_csr.w;
        let nan_t = T::from_f64(f64::NAN);

        let eval_range = |start: usize, dst: &mut [T]| {
            let mut valid_nbrs = Vec::with_capacity(16);
            for (loc, slot) in dst.iter_mut().enumerate() {
                let i = start + loc;
                if !point_valid_scalar(f, mask, i) {
                    *slot = nan_t;
                    continue;
                }
                let fi = f[i].to_f64();
                let s = rp[i] as usize;
                let e = rp[i + 1] as usize;
                let row_ok = (s..e).all(|p| point_valid_scalar(f, mask, ci[p] as usize));
                if row_ok {
                    let mut acc = 0.0_f64;
                    for p in s..e {
                        acc += w[p] * (f[ci[p] as usize].to_f64() - fi);
                    }
                    *slot = T::from_f64(acc * inv_r2);
                } else {
                    valid_nbrs.clear();
                    for &col_u32 in &ci[s..e] {
                        let nb = col_u32 as usize;
                        if nb != i && point_valid_scalar(f, mask, nb) {
                            valid_nbrs.push((
                                self.node_lats[nb],
                                self.node_lons[nb],
                                f[nb].to_f64(),
                            ));
                        }
                    }
                    let val =
                        eval_coastal_lap_wls(self.node_lats[i], self.node_lons[i], fi, &valid_nbrs);
                    *slot = T::from_f64(val * inv_r2);
                }
            }
        };

        let tile = adaptive_tile(self.npoints);
        run_chunks_1(
            out,
            tile,
            should_parallelize(self.npoints),
            &|t_idx, chunk| eval_range(t_idx * tile, chunk),
        );
    }

    /// Conservative two-pass `div(grad(f))` matching ECMWF Atlas `fvm::Nabla::laplacian`.
    #[inline(never)]
    fn apply_laplacian_two_pass<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        all_valid: bool,
        inv_r2: f64,
        out: &mut [T],
    ) {
        let mut gx = vec![T::ZERO; self.npoints];
        let mut gy = vec![T::ZERO; self.npoints];
        if all_valid {
            self.apply_gradient_finite(f, 1.0, &mut gx, &mut gy);
            self.apply_div_or_curl_finite(&gx, &gy, inv_r2, false, out);
        } else {
            self.apply_gradient_masked(f, mask, 1.0, &mut gx, &mut gy);
            self.apply_div_or_curl_masked(&gx, &gy, mask, inv_r2, false, out);
        }
    }
}

// ---------------------------------------------------------------------------
// Point validity & mask slicing helpers
// ---------------------------------------------------------------------------

#[inline]
fn point_valid_scalar<T: FullposFloat>(f: &[T], mask: Option<&[bool]>, idx: usize) -> bool {
    if let Some(m) = mask {
        if !m[idx] {
            return false;
        }
    }
    f[idx].is_finite()
}

#[inline]
fn point_valid_vec<T: FullposFloat>(u: &[T], v: &[T], mask: Option<&[bool]>, idx: usize) -> bool {
    if let Some(m) = mask {
        if !m[idx] {
            return false;
        }
    }
    u[idx].is_finite() && v[idx].is_finite()
}

#[inline]
fn apply_poles_missing<T: FullposFloat>(buf: &mut [T], polar_nodes: &[u32]) {
    let nan_t = T::from_f64(f64::NAN);
    for &idx in polar_nodes {
        buf[idx as usize] = nan_t;
    }
}

// ---------------------------------------------------------------------------
// Unified NablaPlan & Bounded LRU Cache
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum NablaPlanKind {
    Regular(RegularPlan),
    ReducedRings(ReducedRingsPlan),
    Mesh(MeshCsrPlan),
}

/// Reusable cached spherical finite-volume differential operator plan on the unit sphere.
///
/// Built once per [`NablaGrid`] geometry and reused across repeated calls, multi-level
/// batches, differing planetary radii (`radius`), and both `poles_missing_values` modes.
#[derive(Debug)]
pub struct NablaPlan {
    npoints: usize,
    kind: NablaPlanKind,
}

impl NablaPlan {
    /// Estimate the heap and struct memory footprint of this spherical differential plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::plan::vec_bytes;
        let csr_scalar_bytes =
            |c: &CsrScalar| vec_bytes(&c.row_ptr) + vec_bytes(&c.col_idx) + vec_bytes(&c.w);
        let csr_pair_bytes =
            |c: &CsrPair| vec_bytes(&c.row_ptr) + vec_bytes(&c.col_idx) + vec_bytes(&c.w);
        let kind_bytes = match &self.kind {
            NablaPlanKind::Regular(r) => {
                vec_bytes(&r.lats_desc)
                    + vec_bytes(&r.cos_lat)
                    + vec_bytes(&r.lons_asc)
                    + vec_bytes(&r.lat_edges_desc)
                    + vec_bytes(&r.dz)
                    + vec_bytes(&r.dphi_band)
                    + vec_bytes(&r.dlon_cell)
                    + vec_bytes(&r.dlon_step)
                    + vec_bytes(&r.dlon_op)
                    + vec_bytes(&r.ns_alpha)
                    + vec_bytes(&r.opp_lon)
                    + vec_bytes(&r.plus90_lon)
                    + vec_bytes(&r.minus90_lon)
                    + vec_bytes(&r.polar_nodes)
            }
            NablaPlanKind::ReducedRings(r) => {
                vec_bytes(&r.lats_desc)
                    + vec_bytes(&r.cos_lat)
                    + vec_bytes(&r.nloen_desc)
                    + vec_bytes(&r.user_offsets_desc)
                    + vec_bytes(&r.lat_edges_desc)
                    + vec_bytes(&r.dz)
                    + vec_bytes(&r.dphi_band)
                    + vec_bytes(&r.ns_alpha)
                    + vec_bytes(&r.node_lats)
                    + vec_bytes(&r.node_lons)
                    + vec_bytes(&r.polar_nodes)
                    + r.grad_y.get().map_or(0, csr_scalar_bytes)
                    + r.div_v.get().map_or(0, csr_scalar_bytes)
                    + r.lap_ns.get().map_or(0, csr_scalar_bytes)
            }
            NablaPlanKind::Mesh(m) => {
                vec_bytes(&m.node_lats)
                    + vec_bytes(&m.node_lons)
                    + vec_bytes(&m.area_unit)
                    + vec_bytes(&m.polar_nodes)
                    + csr_pair_bytes(&m.grad)
                    + csr_pair_bytes(&m.div)
                    + m.lap.as_ref().map_or(0, csr_scalar_bytes)
            }
        };
        core::mem::size_of::<Self>() + kind_bytes
    }

    /// Build a reusable unit-sphere [`NablaPlan`] for any supported [`NablaGrid`].
    ///
    /// Automatically promotes uniform `ReducedGaussian` specs to the `O(nlat)`
    /// `RegularPlan` engine and defers `ReducedRings` sparse operator assembly until
    /// first operator invocation (`gradient` / `div_or_curl` / `laplacian`).
    pub fn build(grid: &NablaGrid) -> Result<Self> {
        let kind = match grid {
            NablaGrid::RegularGaussian {
                lats_rad,
                nlon,
                lon0_rad,
                lat_bounds_rad,
            } => NablaPlanKind::Regular(RegularPlan::build_gaussian(
                lats_rad,
                *nlon,
                *lon0_rad,
                lat_bounds_rad.as_deref(),
            )?),
            NablaGrid::ReducedGaussian {
                lats_rad,
                nloen,
                lon0_rad,
                lat_bounds_rad,
            } => {
                // Auto-upgrade uniform reduced Gaussian specs to the O(nlat) Regular engine
                let first = nloen.first().copied().unwrap_or(0);
                if !nloen.is_empty() && nloen.iter().all(|&n| n == first) {
                    NablaPlanKind::Regular(RegularPlan::build_gaussian(
                        lats_rad,
                        first,
                        *lon0_rad,
                        lat_bounds_rad.as_deref(),
                    )?)
                } else {
                    NablaPlanKind::ReducedRings(ReducedRingsPlan::build(
                        lats_rad,
                        nloen,
                        *lon0_rad,
                        lat_bounds_rad.as_deref(),
                    )?)
                }
            }
            NablaGrid::RegularLatLon {
                lats_rad,
                lons_rad,
                lat_bounds_rad,
                lon_bounds_rad,
            } => NablaPlanKind::Regular(RegularPlan::build_latlon(
                lats_rad,
                lons_rad,
                lat_bounds_rad.as_deref(),
                lon_bounds_rad.as_deref(),
            )?),
            NablaGrid::Healpix(spec) => NablaPlanKind::Mesh(MeshCsrPlan::build_healpix(*spec)?),
            NablaGrid::Curvilinear {
                lats_rad,
                lons_rad,
                ny,
                nx,
                periodic_x,
                tripolar_north,
            } => {
                let fe_mesh = FeMesh::from_curvilinear_2d(
                    lats_rad,
                    lons_rad,
                    *ny,
                    *nx,
                    *periodic_x,
                    *tripolar_north,
                )?;
                NablaPlanKind::Mesh(MeshCsrPlan::build_from_fe_mesh(&fe_mesh, true)?)
            }
            NablaGrid::UnstructuredMesh(mesh) => {
                NablaPlanKind::Mesh(MeshCsrPlan::build_from_fe_mesh(mesh, true)?)
            }
            NablaGrid::UnstructuredPoints { lats_rad, lons_rad } => {
                NablaPlanKind::Mesh(MeshCsrPlan::build_point_cloud(lats_rad, lons_rad)?)
            }
        };

        let npoints = match &kind {
            NablaPlanKind::Regular(p) => p.npoints,
            NablaPlanKind::ReducedRings(p) => p.npoints,
            NablaPlanKind::Mesh(p) => p.npoints,
        };
        Ok(Self { npoints, kind })
    }

    /// Number of horizontal grid points.
    #[inline]
    pub fn npoints(&self) -> usize {
        self.npoints
    }

    /// Unit-sphere dual/cell control-volume solid angles \[steradians\] (sum = `4*pi` on global closed grids).
    pub fn cell_areas_unit(&self) -> Vec<f64> {
        match &self.kind {
            NablaPlanKind::Regular(p) => p.cell_areas_unit(),
            NablaPlanKind::ReducedRings(p) => p.cell_areas_unit(),
            NablaPlanKind::Mesh(p) => p.area_unit.clone(),
        }
    }

    /// Polar boundary flat node indices masked to `NaN` when `poles_missing_values = true`.
    #[inline]
    pub fn polar_indices(&self) -> &[u32] {
        match &self.kind {
            NablaPlanKind::Regular(p) => &p.polar_nodes,
            NablaPlanKind::ReducedRings(p) => &p.polar_nodes,
            NablaPlanKind::Mesh(p) => &p.polar_nodes,
        }
    }

    #[inline]
    fn apply_gradient_single<T: FullposFloat>(
        &self,
        f: &[T],
        mask: Option<&[bool]>,
        all_valid: bool,
        inv_r: f64,
        out_x: &mut [T],
        out_y: &mut [T],
    ) {
        run_1in_2out_with_masked(
            f,
            all_valid,
            out_x,
            out_y,
            |fi, ox, oy| match &self.kind {
                NablaPlanKind::Regular(p) => p.apply_gradient_finite(fi, inv_r, ox, oy),
                NablaPlanKind::ReducedRings(p) => p.apply_gradient_finite(fi, inv_r, ox, oy),
                NablaPlanKind::Mesh(p) => p.apply_gradient_finite(fi, inv_r, ox, oy),
            },
            |fi, gx, gy| match &self.kind {
                NablaPlanKind::Regular(p) => p.apply_gradient_masked(fi, mask, inv_r, gx, gy),
                NablaPlanKind::ReducedRings(p) => p.apply_gradient_masked(fi, mask, inv_r, gx, gy),
                NablaPlanKind::Mesh(p) => p.apply_gradient_masked(fi, mask, inv_r, gx, gy),
            },
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn apply_div_or_curl_single<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        mask: Option<&[bool]>,
        all_valid: bool,
        inv_r: f64,
        curl_mode: bool,
        out: &mut [T],
    ) {
        run_2in_1out_with_masked(
            u,
            v,
            all_valid,
            out,
            |ui, vi, o| match &self.kind {
                NablaPlanKind::Regular(p) => {
                    p.apply_div_or_curl_finite(ui, vi, inv_r, curl_mode, o)
                }
                NablaPlanKind::ReducedRings(p) => {
                    p.apply_div_or_curl_finite(ui, vi, inv_r, curl_mode, o)
                }
                NablaPlanKind::Mesh(p) => p.apply_div_or_curl_finite(ui, vi, inv_r, curl_mode, o),
            },
            |ui, vi, o| match &self.kind {
                NablaPlanKind::Regular(p) => {
                    p.apply_div_or_curl_masked(ui, vi, mask, inv_r, curl_mode, o)
                }
                NablaPlanKind::ReducedRings(p) => {
                    p.apply_div_or_curl_masked(ui, vi, mask, inv_r, curl_mode, o)
                }
                NablaPlanKind::Mesh(p) => {
                    p.apply_div_or_curl_masked(ui, vi, mask, inv_r, curl_mode, o)
                }
            },
        );
    }

    /// Compute spherical gradient `(df_dx, df_dy)` for a single field.
    pub fn gradient_single<T: FullposFloat>(
        &self,
        values: &[T],
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<(Vec<T>, Vec<T>)> {
        self.gradient_batch(values, 1, src_mask, options)
    }

    /// Compute spherical gradient `(df_dx, df_dy)` for a batch of `nfields` contiguous fields.
    pub fn gradient_batch<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<(Vec<T>, Vec<T>)> {
        options.validate()?;
        let np = self.npoints;
        let (total, per_field) =
            validate_batch_and_mask("nabla", values.len(), np, np, nfields, src_mask, true)?;
        if nfields == 0 || np == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let inv_r = 1.0 / options.radius;
        let polar_nodes = self.polar_indices();
        let mut out_x = vec![T::ZERO; total];
        let mut out_y = vec![T::ZERO; total];

        // Eagerly initialize lazy ReducedRings CSR before parallel field loop
        if let NablaPlanKind::ReducedRings(p) = &self.kind {
            let _ = p.get_grad_y();
        }

        let run_field = |f_idx: usize, ox: &mut [T], oy: &mut [T]| {
            let s = f_idx * np;
            let f_slice = &values[s..s + np];
            let fm = slice_mask_for_field(src_mask, per_field, f_idx, np);
            let all_valid = fm.is_none() && f_slice.iter().all(|v| v.is_finite());
            self.apply_gradient_single(f_slice, fm, all_valid, inv_r, ox, oy);
            if options.poles_missing_values && !polar_nodes.is_empty() {
                apply_poles_missing(ox, polar_nodes);
                apply_poles_missing(oy, polar_nodes);
            }
        };

        run_chunks_2(
            &mut out_x,
            &mut out_y,
            np,
            nfields > 1 && should_parallelize(total),
            &run_field,
        );
        Ok((out_x, out_y))
    }

    /// Compute spherical divergence `div(u, v)` for a single vector field.
    pub fn divergence_single<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<Vec<T>> {
        self.div_or_curl_batch(u, v, 1, src_mask, options, false)
    }

    /// Compute spherical divergence `div(u, v)` for a batch of `nfields` vector fields.
    pub fn divergence_batch<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<Vec<T>> {
        self.div_or_curl_batch(u, v, nfields, src_mask, options, false)
    }

    /// Compute spherical vertical curl / relative vorticity `curl(u, v)` for a single vector field.
    pub fn curl_single<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<Vec<T>> {
        self.div_or_curl_batch(u, v, 1, src_mask, options, true)
    }

    /// Compute spherical vertical curl / relative vorticity `curl(u, v)` for a batch of `nfields` vector fields.
    pub fn curl_batch<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<Vec<T>> {
        self.div_or_curl_batch(u, v, nfields, src_mask, options, true)
    }

    fn div_or_curl_batch<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        options: NablaOptions,
        curl_mode: bool,
    ) -> Result<Vec<T>> {
        options.validate()?;
        let np = self.npoints;
        if u.len() != v.len() {
            let total = nfields
                .checked_mul(np)
                .ok_or_else(|| FullposError::InvalidArgument("nabla batch size overflow".into()))?;
            return Err(FullposError::dim_mismatch(
                format!("{total} elements ({nfields} x {np})"),
                format!("u={}, v={}", u.len(), v.len()),
            ));
        }
        let (total, per_field) =
            validate_batch_and_mask("nabla", u.len(), np, np, nfields, src_mask, true)?;
        if nfields == 0 || np == 0 {
            return Ok(Vec::new());
        }

        let inv_r = 1.0 / options.radius;
        let polar_nodes = self.polar_indices();
        let mut out = vec![T::ZERO; total];

        if let NablaPlanKind::ReducedRings(p) = &self.kind {
            let _ = p.get_div_v();
        }

        let run_field = |f_idx: usize, dst: &mut [T]| {
            let s = f_idx * np;
            let us = &u[s..s + np];
            let vs = &v[s..s + np];
            let fm = slice_mask_for_field(src_mask, per_field, f_idx, np);
            let all_valid = fm.is_none()
                && us.iter().all(|x| x.is_finite())
                && vs.iter().all(|x| x.is_finite());
            self.apply_div_or_curl_single(us, vs, fm, all_valid, inv_r, curl_mode, dst);
            if options.poles_missing_values && !polar_nodes.is_empty() {
                apply_poles_missing(dst, polar_nodes);
            }
        };

        run_chunks_1(
            &mut out,
            np,
            nfields > 1 && should_parallelize(total),
            &run_field,
        );
        Ok(out)
    }

    /// Compute spherical scalar Laplacian `nabla^2 f` for a single field.
    pub fn laplacian_single<T: FullposFloat>(
        &self,
        values: &[T],
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<Vec<T>> {
        self.laplacian_batch(values, 1, src_mask, options)
    }

    /// Compute spherical scalar Laplacian `nabla^2 f` for a batch of `nfields` fields.
    pub fn laplacian_batch<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<Vec<T>> {
        options.validate()?;
        let np = self.npoints;
        let (total, per_field) =
            validate_batch_and_mask("nabla", values.len(), np, np, nfields, src_mask, true)?;
        if nfields == 0 || np == 0 {
            return Ok(Vec::new());
        }

        let inv_r2 = 1.0 / (options.radius * options.radius);
        let polar_nodes = self.polar_indices();
        let mut out = vec![T::ZERO; total];

        if let NablaPlanKind::ReducedRings(p) = &self.kind {
            let _ = p.get_lap_ns();
        }

        let run_field = |f_idx: usize, dst: &mut [T]| {
            let s = f_idx * np;
            let fs = &values[s..s + np];
            let fm = slice_mask_for_field(src_mask, per_field, f_idx, np);
            let all_valid = fm.is_none() && fs.iter().all(|v| v.is_finite());
            match &self.kind {
                NablaPlanKind::Regular(p) => {
                    p.apply_laplacian_single(fs, fm, all_valid, inv_r2, dst)
                }
                NablaPlanKind::ReducedRings(p) => {
                    p.apply_laplacian_single(fs, fm, all_valid, inv_r2, dst)
                }
                NablaPlanKind::Mesh(p) => p.apply_laplacian_single(fs, fm, all_valid, inv_r2, dst),
            }
            if options.poles_missing_values && !polar_nodes.is_empty() {
                apply_poles_missing(dst, polar_nodes);
            }
        };

        run_chunks_1(
            &mut out,
            np,
            nfields > 1 && should_parallelize(total),
            &run_field,
        );
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Bounded LRU Plan Cache & Module Convenience Entrypoints
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NablaCacheKey {
    digest: Digest256,
    variant_tag: u8,
    dim_a: usize,
    dim_b: usize,
    flags: u64,
}

/// Bounded LRU cache of unit-sphere [`NablaPlan`] instances.
pub struct NablaPlanCache {
    cache: BoundedLruCache<NablaCacheKey, NablaPlan>,
}

impl NablaPlanCache {
    /// Create a [`NablaPlanCache`] with default capacity (`runtime_config::nabla_plan_cache_size()`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`NablaPlanCache`] retaining at most `capacity` plans.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            cache: BoundedLruCache::new(capacity),
        }
    }

    /// Update the maximum cached entries and immediately evict oldest excess entries.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }

    /// Update the byte budget and evict oldest entries while `len > 1 && total_bytes > max_bytes`.
    pub fn set_max_bytes(&self, max_bytes: usize) {
        self.cache.set_max_bytes(max_bytes);
    }

    /// Update both entry and byte limits.
    pub fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        self.cache.set_limits(max_entries, max_bytes);
    }

    /// Retrieve a cached [`NablaPlan`] for `grid` or build and insert it cleanly.
    pub fn get_or_build(&self, grid: &NablaGrid) -> Result<Arc<NablaPlan>> {
        let key = grid.cache_key();
        self.cache.get_or_build_with_bytes(
            key,
            || NablaPlan::build(grid),
            NablaPlan::estimated_bytes,
        )
    }

    /// Number of currently cached plans.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Return the estimated total cached bytes.
    pub fn total_bytes(&self) -> usize {
        self.cache.total_bytes()
    }

    /// Return `true` when no plans are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear all cached plans.
    pub fn clear(&self) {
        self.cache.clear();
    }
}

impl Default for NablaPlanCache {
    fn default() -> Self {
        Self::with_capacity(runtime_config::nabla_plan_cache_size())
    }
}

static GLOBAL_NABLA_CACHE: OnceLock<NablaPlanCache> = OnceLock::new();

/// Access the process-wide bounded LRU [`NablaPlanCache`].
pub fn global_nabla_cache() -> &'static NablaPlanCache {
    GLOBAL_NABLA_CACHE.get_or_init(NablaPlanCache::new)
}

#[inline]
pub(crate) fn cached_nabla_bytes() -> usize {
    GLOBAL_NABLA_CACHE
        .get()
        .map_or(0, NablaPlanCache::total_bytes)
}

/// Clear all cached [`NablaPlan`] instances (also invoked by [`crate::clear_caches`]).
pub fn clear_nabla_caches() {
    if let Some(cache) = GLOBAL_NABLA_CACHE.get() {
        cache.clear();
    }
}

pub(crate) fn sync_nabla_cache_limit() {
    if let Some(cache) = GLOBAL_NABLA_CACHE.get() {
        cache.set_limits(
            runtime_config::nabla_plan_cache_size(),
            runtime_config::horizontal_cache_max_bytes(),
        );
    }
}

/// Cached spherical finite-volume gradient `(df_dx, df_dy)` over `nfields` fields; see [`NablaPlan::gradient_batch`].
pub fn nabla_gradient<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    grid: &NablaGrid,
    src_mask: Option<&[bool]>,
    options: NablaOptions,
) -> Result<(Vec<T>, Vec<T>)> {
    let plan = global_nabla_cache().get_or_build(grid)?;
    plan.gradient_batch(values, nfields, src_mask, options)
}

/// Cached spherical finite-volume divergence `div(u, v)` over `nfields` vector fields; see [`NablaPlan::divergence_batch`].
pub fn nabla_divergence<T: FullposFloat>(
    u: &[T],
    v: &[T],
    nfields: usize,
    grid: &NablaGrid,
    src_mask: Option<&[bool]>,
    options: NablaOptions,
) -> Result<Vec<T>> {
    let plan = global_nabla_cache().get_or_build(grid)?;
    plan.divergence_batch(u, v, nfields, src_mask, options)
}

/// Cached spherical finite-volume curl / relative vorticity `curl(u, v)` over `nfields` vector fields; see [`NablaPlan::curl_batch`].
pub fn nabla_curl<T: FullposFloat>(
    u: &[T],
    v: &[T],
    nfields: usize,
    grid: &NablaGrid,
    src_mask: Option<&[bool]>,
    options: NablaOptions,
) -> Result<Vec<T>> {
    let plan = global_nabla_cache().get_or_build(grid)?;
    plan.curl_batch(u, v, nfields, src_mask, options)
}

/// Cached spherical finite-volume scalar Laplacian `nabla^2 f` over `nfields` fields; see [`NablaPlan::laplacian_batch`].
pub fn nabla_laplacian<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    grid: &NablaGrid,
    src_mask: Option<&[bool]>,
    options: NablaOptions,
) -> Result<Vec<T>> {
    let plan = global_nabla_cache().get_or_build(grid)?;
    plan.laplacian_batch(values, nfields, src_mask, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regular_ll_grid(nlat: usize, nlon: usize, include_poles: bool) -> NablaGrid {
        let lats_rad: Vec<f64> = if include_poles {
            (0..nlat)
                .map(|j| HALF_PI - (j as f64) * PI / ((nlat - 1) as f64))
                .collect()
        } else {
            let dphi = PI / (nlat as f64);
            (0..nlat)
                .map(|j| HALF_PI - (j as f64 + 0.5) * dphi)
                .collect()
        };
        let dlon = TWO_PI / (nlon as f64);
        let lons_rad: Vec<f64> = (0..nlon).map(|k| (k as f64) * dlon).collect();
        NablaGrid::RegularLatLon {
            lats_rad,
            lons_rad,
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        }
    }

    fn y21_field(lats: &[f64], lons: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        // Y_2^1 = sin(phi) * cos(phi) * cos(lambda)
        // df/dx = (1/(R cos phi)) (-sin phi cos phi sin lambda) = -(sin phi sin lambda)/R
        // df/dy = (1/R) (cos^2 phi - sin^2 phi) cos lambda = cos(2 phi) cos(lambda) / R
        // lap   = -6 / R^2 * Y_2^1
        let mut f = Vec::with_capacity(lats.len());
        let mut gx = Vec::with_capacity(lats.len());
        let mut gy = Vec::with_capacity(lats.len());
        let mut lap = Vec::with_capacity(lats.len());
        for (&phi, &lam) in lats.iter().zip(lons.iter()) {
            let (sp, cp) = phi.sin_cos();
            let (sl, cl) = lam.sin_cos();
            let val = sp * cp * cl;
            f.push(val);
            gx.push(-sp * sl);
            gy.push((cp * cp - sp * sp) * cl);
            lap.push(-6.0 * val);
        }
        (f, gx, gy, lap)
    }

    fn rel_l2(actual: &[f64], expected: &[f64], areas: &[f64]) -> f64 {
        let mut err2 = 0.0;
        let mut ref2 = 0.0;
        for ((&a, &e), &w) in actual.iter().zip(expected.iter()).zip(areas.iter()) {
            err2 += w * (a - e) * (a - e);
            ref2 += w * e * e;
        }
        (err2 / ref2.max(1.0e-30)).sqrt()
    }

    /// Duplicate-seam longitude axes (`[0..360]` and `[-180..180]`) must reproduce the seam-free
    /// periodic result for all four operators, with identical seam columns.
    #[test]
    fn test_duplicate_seam_matches_seam_free_periodic_all_operators() {
        let opts = NablaOptions {
            radius: 1.0,
            poles_missing_values: false,
        };
        let nlat = 16_usize;
        let nlon = 32_usize;
        let dphi = PI / (nlat as f64);
        let lats_rad: Vec<f64> = (0..nlat)
            .map(|j| HALF_PI - (j as f64 + 0.5) * dphi)
            .collect();
        let dlon = TWO_PI / (nlon as f64);

        for lon_start in [0.0_f64, -PI] {
            let lons_free: Vec<f64> = (0..nlon).map(|k| lon_start + (k as f64) * dlon).collect();
            let mut lons_dup = lons_free.clone();
            lons_dup.push(lon_start + TWO_PI);

            let free = NablaPlan::build(&NablaGrid::RegularLatLon {
                lats_rad: lats_rad.clone(),
                lons_rad: lons_free.clone(),
                lat_bounds_rad: None,
                lon_bounds_rad: None,
            })
            .unwrap();
            let dup = NablaPlan::build(&NablaGrid::RegularLatLon {
                lats_rad: lats_rad.clone(),
                lons_rad: lons_dup.clone(),
                lat_bounds_rad: None,
                lon_bounds_rad: None,
            })
            .unwrap();

            let build_fields = |lons: &[f64]| {
                let mut la = Vec::new();
                let mut lo = Vec::new();
                for &p in &lats_rad {
                    for &l in lons {
                        la.push(p);
                        lo.push(l);
                    }
                }
                y21_field(&la, &lo)
            };
            let (f_free, gx_free, gy_free, _) = build_fields(&lons_free);
            let (f_dup, gx_dup, gy_dup, _) = build_fields(&lons_dup);

            let check = |name: &str, a_free: &[f64], a_dup: &[f64]| {
                let nd = nlon + 1;
                for r in 0..nlat {
                    for c in 0..nd {
                        let want = a_free[r * nlon + (c % nlon)];
                        let got = a_dup[r * nd + c];
                        assert!(
                            got.is_finite() && (got - want).abs() <= 1.0e-12 + 1.0e-11 * want.abs(),
                            "{name} lon_start={lon_start} r={r} c={c}: got={got} want={want}"
                        );
                    }
                }
            };

            let (gx_f, gy_f) = free.gradient_single(&f_free, None, opts).unwrap();
            let (gx_d, gy_d) = dup.gradient_single(&f_dup, None, opts).unwrap();
            check("grad_x", &gx_f, &gx_d);
            check("grad_y", &gy_f, &gy_d);

            let lap_f = free.laplacian_single(&f_free, None, opts).unwrap();
            let lap_d = dup.laplacian_single(&f_dup, None, opts).unwrap();
            check("laplacian", &lap_f, &lap_d);

            let div_f = free
                .divergence_single(&gx_free, &gy_free, None, opts)
                .unwrap();
            let div_d = dup.divergence_single(&gx_dup, &gy_dup, None, opts).unwrap();
            check("divergence", &div_f, &div_d);

            let curl_f = free.curl_single(&gx_free, &gy_free, None, opts).unwrap();
            let curl_d = dup.curl_single(&gx_dup, &gy_dup, None, opts).unwrap();
            check("curl", &curl_f, &curl_d);
        }
    }

    #[test]
    fn test_regular_ll_convergence_and_conservation() {
        let opts = NablaOptions {
            radius: 1.0,
            poles_missing_values: false,
        };
        let mut errs_g = Vec::new();
        let mut errs_l = Vec::new();
        for &(nlat, nlon) in &[(16, 32), (32, 64), (64, 128)] {
            let grid = regular_ll_grid(nlat, nlon, false);
            let plan = NablaPlan::build(&grid).unwrap();
            let areas = plan.cell_areas_unit();
            assert!((areas.iter().sum::<f64>() - 4.0 * PI).abs() < 1.0e-12);

            let (lats_1d, lons_1d) = match &grid {
                NablaGrid::RegularLatLon {
                    lats_rad, lons_rad, ..
                } => (lats_rad, lons_rad),
                _ => unreachable!(),
            };
            let mut lats = Vec::with_capacity(nlat * nlon);
            let mut lons = Vec::with_capacity(nlat * nlon);
            for &la in lats_1d {
                for &lo in lons_1d {
                    lats.push(la);
                    lons.push(lo);
                }
            }
            let (f, gx_ref, gy_ref, lap_ref) = y21_field(&lats, &lons);
            let (gx, gy) = plan.gradient_single(&f, None, opts).unwrap();
            let lap = plan.laplacian_single(&f, None, opts).unwrap();
            let div = plan
                .divergence_single(&gx_ref, &gy_ref, None, opts)
                .unwrap();
            let curl = plan.curl_single(&gx_ref, &gy_ref, None, opts).unwrap();

            // Global conservation to machine precision
            let int_lap: f64 = areas.iter().zip(lap.iter()).map(|(a, v)| a * v).sum();
            let int_div: f64 = areas.iter().zip(div.iter()).map(|(a, v)| a * v).sum();
            let int_curl: f64 = areas.iter().zip(curl.iter()).map(|(a, v)| a * v).sum();
            assert!(int_lap.abs() < 1.0e-13, "int_lap={int_lap}");
            assert!(int_div.abs() < 1.0e-13, "int_div={int_div}");
            assert!(int_curl.abs() < 1.0e-13, "int_curl={int_curl}");

            // Curl of exact gradient should vanish to O(h^2)
            let curl_l2 = (areas
                .iter()
                .zip(curl.iter())
                .map(|(a, v)| a * v * v)
                .sum::<f64>()
                / (4.0 * PI))
                .sqrt();
            assert!(curl_l2 < 5.0e-2, "curl_l2={curl_l2}");

            errs_g.push(rel_l2(&gx, &gx_ref, &areas).max(rel_l2(&gy, &gy_ref, &areas)));
            errs_l.push(rel_l2(&lap, &lap_ref, &areas));
        }
        // O(h^2) refinement ratio (exact L2 ratio on m=1 with polar log factor is ~3.65 for 32->64)
        assert!(errs_g[0] / errs_g[1] > 3.5, "grad ratios: {errs_g:?}");
        assert!(errs_g[1] / errs_g[2] > 3.7, "grad ratios: {errs_g:?}");
        assert!(errs_l[0] / errs_l[1] > 3.5, "lap ratios: {errs_l:?}");
        assert!(errs_l[1] / errs_l[2] > 3.6, "lap ratios: {errs_l:?}");
    }

    #[test]
    fn test_healpix_y21_convergence_and_conservation() {
        let opts = NablaOptions {
            radius: 1.0,
            poles_missing_values: false,
        };
        let mut errs_g = Vec::new();
        let mut errs_l = Vec::new();
        for &nside in &[8_usize, 16, 32] {
            let spec = HealpixGridSpec::new(nside, HealpixOrder::Ring).unwrap();
            let grid = NablaGrid::Healpix(spec);
            let plan = NablaPlan::build(&grid).unwrap();
            let areas = plan.cell_areas_unit();
            assert!((areas.iter().sum::<f64>() - 4.0 * PI).abs() < 1.0e-11);

            let mut lats = Vec::with_capacity(spec.npoints);
            let mut lons = Vec::with_capacity(spec.npoints);
            for p in 0..spec.npoints {
                let (_, _, la, lo) = spec.ring_pix_coords(p);
                lats.push(la);
                lons.push(lo);
            }
            let (f, gx_ref, gy_ref, lap_ref) = y21_field(&lats, &lons);
            let (gx, gy) = plan.gradient_single(&f, None, opts).unwrap();
            let lap = plan.laplacian_single(&f, None, opts).unwrap();
            let div = plan
                .divergence_single(&gx_ref, &gy_ref, None, opts)
                .unwrap();

            let int_lap: f64 = areas.iter().zip(lap.iter()).map(|(a, v)| a * v).sum();
            let int_div: f64 = areas.iter().zip(div.iter()).map(|(a, v)| a * v).sum();
            assert!(int_lap.abs() < 1.0e-12, "HP int_lap={int_lap}");
            assert!(int_div.abs() < 1.0e-12, "HP int_div={int_div}");

            errs_g.push(rel_l2(&gx, &gx_ref, &areas).max(rel_l2(&gy, &gy_ref, &areas)));
            errs_l.push(rel_l2(&lap, &lap_ref, &areas));
        }
        assert!(errs_g[0] / errs_g[1] > 3.2, "HP grad ratios: {errs_g:?}");
        assert!(errs_g[1] / errs_g[2] > 3.5, "HP grad ratios: {errs_g:?}");
        assert!(errs_l[0] / errs_l[1] > 3.2, "HP lap ratios: {errs_l:?}");
        assert!(errs_l[1] / errs_l[2] > 3.5, "HP lap ratios: {errs_l:?}");
    }

    #[test]
    fn test_solid_body_rotation_and_poles_missing() {
        let grid = regular_ll_grid(19, 36, true);
        let plan = NablaPlan::build(&grid).unwrap();
        let (lats_1d, lons_1d) = match &grid {
            NablaGrid::RegularLatLon {
                lats_rad, lons_rad, ..
            } => (lats_rad, lons_rad),
            _ => unreachable!(),
        };
        let nlat = lats_1d.len();
        let nlon = lons_1d.len();
        let mut u = Vec::with_capacity(nlat * nlon);
        let v = vec![0.0_f64; nlat * nlon];
        let mut zeta_ref = Vec::with_capacity(nlat * nlon);
        for &phi in lats_1d {
            for _ in 0..nlon {
                u.push(phi.cos());
                zeta_ref.push(2.0 * phi.sin() / EARTH_RADIUS_M);
            }
        }
        let div = plan
            .divergence_single(&u, &v, None, NablaOptions::default())
            .unwrap();
        let curl = plan
            .curl_single(&u, &v, None, NablaOptions::default())
            .unwrap();
        assert!(div.iter().all(|&x| x.abs() < 1.0e-18));
        for (&c, &r) in curl.iter().zip(zeta_ref.iter()) {
            assert!((c - r).abs() < 2.0e-2 / EARTH_RADIUS_M, "c={c}, r={r}");
        }

        // poles_missing_values = true masks pole rows cleanly
        let opts_pm = NablaOptions {
            radius: EARTH_RADIUS_M,
            poles_missing_values: true,
        };
        let curl_pm = plan.curl_single(&u, &v, None, opts_pm).unwrap();
        assert!(curl_pm[..nlon].iter().all(|x| x.is_nan()));
        assert!(curl_pm[(nlat - 1) * nlon..].iter().all(|x| x.is_nan()));
        assert!(curl_pm[nlon..(nlat - 1) * nlon]
            .iter()
            .all(|x| x.is_finite()));
    }

    #[test]
    fn test_regional_regular_laplacian_boundary_rows_converge_first_order() {
        let mut north_errs = Vec::new();
        let mut south_errs = Vec::new();
        for dlat_deg in [2.0_f64, 1.0, 0.5, 0.25] {
            let nlat = (30.0 / dlat_deg).round() as usize + 1;
            let nlon = (30.0 / dlat_deg).round() as usize + 1;
            let lats_rad: Vec<f64> = (0..nlat)
                .map(|r| (60.0 - (r as f64) * dlat_deg).to_radians())
                .collect();
            let lons_rad: Vec<f64> = (0..nlon)
                .map(|c| (-15.0 + (c as f64) * dlat_deg).to_radians())
                .collect();
            let grid = NablaGrid::RegularLatLon {
                lats_rad: lats_rad.clone(),
                lons_rad: lons_rad.clone(),
                lat_bounds_rad: None,
                lon_bounds_rad: None,
            };
            let plan = NablaPlan::build(&grid).unwrap();
            let mut f = Vec::with_capacity(nlat * nlon);
            let mut lap_ref = Vec::with_capacity(nlat * nlon);
            for &phi in &lats_rad {
                for _ in 0..nlon {
                    f.push(phi.sin());
                    lap_ref.push(-2.0 * phi.sin());
                }
            }
            let opts = NablaOptions {
                radius: 1.0,
                poles_missing_values: false,
            };
            let lap_unmasked = plan.laplacian_single(&f, None, opts).unwrap();
            let mask = vec![true; nlat * nlon];
            let lap_masked = plan.laplacian_single(&f, Some(&mask), opts).unwrap();

            let mid_c = nlon / 2;
            let n_err = ((lap_unmasked[mid_c] - lap_ref[mid_c]) / lap_ref[mid_c]).abs();
            let s_idx = (nlat - 1) * nlon + mid_c;
            let s_err = ((lap_unmasked[s_idx] - lap_ref[s_idx]) / lap_ref[s_idx]).abs();
            assert!((lap_unmasked[mid_c] - lap_masked[mid_c]).abs() < 1.0e-13);
            assert!((lap_unmasked[s_idx] - lap_masked[s_idx]).abs() < 1.0e-13);
            north_errs.push(n_err);
            south_errs.push(s_err);
        }
        // Assert clean O(h) convergence (~2x reduction per halving of dlat)
        for k in 0..3 {
            let r_n = north_errs[k] / north_errs[k + 1];
            let r_s = south_errs[k] / south_errs[k + 1];
            assert!(
                r_n > 1.8,
                "north boundary O(h) ratio[{k}]={r_n}, errs={north_errs:?}"
            );
            assert!(
                r_s > 1.8,
                "south boundary O(h) ratio[{k}]={r_s}, errs={south_errs:?}"
            );
        }
        assert!(north_errs[3] < 2.0e-3, "north_errs={north_errs:?}");
        assert!(south_errs[3] < 5.0e-3, "south_errs={south_errs:?}");
    }

    fn assert_csr_invariants<V: Copy>(
        row_ptr: &[u32],
        col_idx: &[u32],
        w: &[V],
        nrows: usize,
        no_diag: bool,
        is_nonzero: fn(V) -> bool,
    ) {
        assert_eq!(row_ptr.len(), nrows + 1);
        assert_eq!(row_ptr[0], 0);
        assert_eq!(row_ptr[nrows] as usize, col_idx.len());
        assert_eq!(col_idx.len(), w.len());
        for r in 0..nrows {
            let s = row_ptr[r] as usize;
            let e = row_ptr[r + 1] as usize;
            assert!(s <= e);
            for p in s..e {
                let c = col_idx[p];
                assert!((c as usize) < nrows);
                if no_diag {
                    assert_ne!(c as usize, r, "unexpected diagonal entry at row {r}");
                }
                assert!(is_nonzero(w[p]), "unexpected exact-zero entry at row {r}");
                if p > s {
                    assert!(
                        col_idx[p - 1] < c,
                        "row {r} columns not strictly sorted: {} >= {}",
                        col_idx[p - 1],
                        c
                    );
                }
            }
        }
    }

    fn assert_csr_pair_invariants(csr: &CsrPair, nrows: usize, no_diag: bool) {
        assert_csr_invariants(&csr.row_ptr, &csr.col_idx, &csr.w, nrows, no_diag, |v| {
            v[0] != 0.0 || v[1] != 0.0
        });
    }

    fn assert_csr_scalar_invariants(csr: &CsrScalar, nrows: usize, no_diag: bool) {
        assert_csr_invariants(&csr.row_ptr, &csr.col_idx, &csr.w, nrows, no_diag, |v| {
            v != 0.0
        });
    }

    #[test]
    fn test_permute_csr_pair_matches_reference_sequential_and_parallel() {
        for &n in &[64_usize, 10_000_usize] {
            let mut row_ptr = Vec::with_capacity(n + 1);
            let mut col_idx = Vec::with_capacity(n * 4);
            let mut w = Vec::with_capacity(n * 4);
            row_ptr.push(0_u32);
            for r in 0..n {
                let mut cols = [
                    ((r + n - 1) % n) as u32,
                    r as u32,
                    ((r + 1) % n) as u32,
                    ((r + 7) % n) as u32,
                ];
                cols.sort_unstable();
                let mut prev = u32::MAX;
                for &c in &cols {
                    if c != prev {
                        col_idx.push(c);
                        w.push([(r as f64) * 0.01 + (c as f64) * 0.001, -((c as f64) + 1.0)]);
                        prev = c;
                    }
                }
                row_ptr.push(col_idx.len() as u32);
            }
            let csr = CsrPair {
                row_ptr,
                col_idx,
                w,
            };
            // Deterministic bijection: perm[old] = (old * 37 + 13) % n (gcd(37, n) == 1)
            let perm: Vec<u32> = (0..n).map(|r| ((r * 37 + 13) % n) as u32).collect();

            let got = permute_csr_pair(&csr, &perm);
            assert_csr_pair_invariants(&got, n, false);

            // Reference permutation via explicit per-row sorting
            let mut ref_rows: Vec<Vec<(u32, [f64; 2])>> = vec![Vec::new(); n];
            for (old_r, &new_r_u32) in perm.iter().enumerate() {
                let s = csr.row_ptr[old_r] as usize;
                let e = csr.row_ptr[old_r + 1] as usize;
                let dst = &mut ref_rows[new_r_u32 as usize];
                for p in s..e {
                    dst.push((perm[csr.col_idx[p] as usize], csr.w[p]));
                }
                dst.sort_unstable_by_key(|&(c, _)| c);
            }
            for (r, ref_row) in ref_rows.iter().enumerate() {
                let s = got.row_ptr[r] as usize;
                let e = got.row_ptr[r + 1] as usize;
                assert_eq!(e - s, ref_row.len());
                for (k, &(rc, rw)) in ref_row.iter().enumerate() {
                    assert_eq!(got.col_idx[s + k], rc);
                    assert_eq!(got.w[s + k], rw);
                }
            }
        }
    }

    #[test]
    fn test_healpix_ring_and_nested_csr_parity_and_conservation() {
        let opts = NablaOptions {
            radius: 1.0,
            poles_missing_values: false,
        };
        for &nside in &[8_usize, 32_usize] {
            let spec_ring = HealpixGridSpec::new(nside, HealpixOrder::Ring).unwrap();
            let spec_nest = HealpixGridSpec::new(nside, HealpixOrder::Nested).unwrap();
            let plan_ring = NablaPlan::build(&NablaGrid::Healpix(spec_ring)).unwrap();
            let plan_nest = NablaPlan::build(&NablaGrid::Healpix(spec_nest)).unwrap();

            let np = spec_ring.npoints;
            if let NablaPlanKind::Mesh(m) = &plan_ring.kind {
                assert_csr_pair_invariants(&m.grad, np, true);
                assert_csr_pair_invariants(&m.div, np, false);
            } else {
                panic!("expected Mesh backend for HEALPix Ring");
            }
            if let NablaPlanKind::Mesh(m) = &plan_nest.kind {
                assert_csr_pair_invariants(&m.grad, np, true);
                assert_csr_pair_invariants(&m.div, np, false);
            } else {
                panic!("expected Mesh backend for HEALPix Nested");
            }

            let mut lats_r = Vec::with_capacity(np);
            let mut lons_r = Vec::with_capacity(np);
            for p in 0..np {
                let (_, _, la, lo) = spec_ring.ring_pix_coords(p);
                lats_r.push(la);
                lons_r.push(lo);
            }
            let (f_r, gx_ref_r, gy_ref_r, _) = y21_field(&lats_r, &lons_r);

            let mut f_n = vec![0.0_f64; np];
            let mut u_n = vec![0.0_f64; np];
            let mut v_n = vec![0.0_f64; np];
            for r in 0..np {
                let ni = spec_ring.ring_to_nest(r);
                f_n[ni] = f_r[r];
                u_n[ni] = gx_ref_r[r];
                v_n[ni] = gy_ref_r[r];
            }

            let (gx_r, gy_r) = plan_ring.gradient_single(&f_r, None, opts).unwrap();
            let (gx_n, gy_n) = plan_nest.gradient_single(&f_n, None, opts).unwrap();
            let div_r = plan_ring
                .divergence_single(&gx_ref_r, &gy_ref_r, None, opts)
                .unwrap();
            let div_n = plan_nest.divergence_single(&u_n, &v_n, None, opts).unwrap();
            let curl_r = plan_ring
                .curl_single(&gx_ref_r, &gy_ref_r, None, opts)
                .unwrap();
            let curl_n = plan_nest.curl_single(&u_n, &v_n, None, opts).unwrap();
            let lap_r = plan_ring.laplacian_single(&f_r, None, opts).unwrap();
            let lap_n = plan_nest.laplacian_single(&f_n, None, opts).unwrap();

            for r in 0..np {
                let ni = spec_ring.ring_to_nest(r);
                for (name, a, b) in [
                    ("gx", gx_r[r], gx_n[ni]),
                    ("gy", gy_r[r], gy_n[ni]),
                    ("div", div_r[r], div_n[ni]),
                    ("curl", curl_r[r], curl_n[ni]),
                    ("lap", lap_r[r], lap_n[ni]),
                ] {
                    assert!(
                        (a - b).abs() <= 1.0e-12 + 1.0e-11 * a.abs(),
                        "nside={nside} {name} ring[{r}]={a} != nest[{ni}]={b}"
                    );
                }
            }

            // Global conservation for Nested order to machine precision
            let areas_n = plan_nest.cell_areas_unit();
            let int_div: f64 = areas_n.iter().zip(div_n.iter()).map(|(a, v)| a * v).sum();
            let int_curl: f64 = areas_n.iter().zip(curl_n.iter()).map(|(a, v)| a * v).sum();
            let int_lap: f64 = areas_n.iter().zip(lap_n.iter()).map(|(a, v)| a * v).sum();
            assert!(int_div.abs() < 1.0e-12, "nest int_div={int_div}");
            assert!(int_curl.abs() < 1.0e-12, "nest int_curl={int_curl}");
            assert!(int_lap.abs() < 1.0e-12, "nest int_lap={int_lap}");
        }
    }

    #[test]
    fn test_fe_mesh_and_point_cloud_csr_invariants_and_operators() {
        let opts = NablaOptions {
            radius: 1.0,
            poles_missing_values: false,
        };

        // 1. Open periodic quad FeMesh (exercises both sequential and parallel sizes)
        for &(nlat, nlon) in &[(12_usize, 24_usize), (64_usize, 128_usize)] {
            let np = nlat * nlon;
            let mut lats = Vec::with_capacity(np);
            let mut lons = Vec::with_capacity(np);
            for r in 0..nlat {
                let lat = (75.0 - 150.0 * (r as f64) / ((nlat - 1) as f64)).to_radians();
                for c in 0..nlon {
                    let lon = (360.0 * (c as f64) / (nlon as f64)).to_radians();
                    lats.push(lat);
                    lons.push(lon);
                }
            }
            let mut quads = Vec::with_capacity((nlat - 1) * nlon);
            for r in 0..(nlat - 1) {
                for c in 0..nlon {
                    let cn = (c + 1) % nlon;
                    quads.push([
                        (r * nlon + c) as u32,
                        ((r + 1) * nlon + c) as u32,
                        ((r + 1) * nlon + cn) as u32,
                        (r * nlon + cn) as u32,
                    ]);
                }
            }
            let mesh = FeMesh {
                lats_rad: lats.clone(),
                lons_rad: lons.clone(),
                connectivity: FeConnectivity::Quads(quads),
            };
            let plan = NablaPlan::build(&NablaGrid::UnstructuredMesh(mesh)).unwrap();
            if let NablaPlanKind::Mesh(m) = &plan.kind {
                assert_csr_pair_invariants(&m.grad, np, true);
                assert_csr_pair_invariants(&m.div, np, false);
                if let Some(lap) = &m.lap {
                    assert_csr_scalar_invariants(lap, np, true);
                }
            } else {
                panic!("expected Mesh backend for FeMesh");
            }
            let (f, gx_ref, gy_ref, _) = y21_field(&lats, &lons);
            let (gx, gy) = plan.gradient_single(&f, None, opts).unwrap();
            let div = plan
                .divergence_single(&gx_ref, &gy_ref, None, opts)
                .unwrap();
            let lap = plan.laplacian_single(&f, None, opts).unwrap();
            assert!(gx.iter().all(|v| v.is_finite()));
            assert!(gy.iter().all(|v| v.is_finite()));
            assert!(div.iter().all(|v| v.is_finite()));
            assert!(lap.iter().all(|v| v.is_finite()));
        }

        // 2. Connectivity-free Fibonacci point cloud (sequential and parallel sizes)
        let golden = PI * (3.0 - 5.0_f64.sqrt());
        for &(np, tol) in &[(512_usize, 5.0e-2_f64), (8_192_usize, 1.0e-2_f64)] {
            let mut lats = Vec::with_capacity(np);
            let mut lons = Vec::with_capacity(np);
            for i in 0..np {
                let y = 1.0 - 2.0 * (i as f64 + 0.5) / (np as f64);
                lats.push(y.asin());
                lons.push(((i as f64) * golden).rem_euclid(TWO_PI));
            }
            let plan = NablaPlan::build(&NablaGrid::UnstructuredPoints {
                lats_rad: lats.clone(),
                lons_rad: lons.clone(),
            })
            .unwrap();
            if let NablaPlanKind::Mesh(m) = &plan.kind {
                assert_csr_pair_invariants(&m.grad, np, true);
                assert_csr_pair_invariants(&m.div, np, false);
                let lap = m.lap.as_ref().expect("point cloud should have compact lap");
                assert_csr_scalar_invariants(lap, np, true);
            } else {
                panic!("expected Mesh backend for UnstructuredPoints");
            }
            let (f, gx_ref, gy_ref, lap_ref) = y21_field(&lats, &lons);
            let (gx, gy) = plan.gradient_single(&f, None, opts).unwrap();
            let div = plan
                .divergence_single(&gx_ref, &gy_ref, None, opts)
                .unwrap();
            let lap = plan.laplacian_single(&f, None, opts).unwrap();
            let areas = plan.cell_areas_unit();
            let egx = rel_l2(&gx, &gx_ref, &areas);
            let egy = rel_l2(&gy, &gy_ref, &areas);
            let ediv = rel_l2(&div, &lap_ref, &areas);
            let elap = rel_l2(&lap, &lap_ref, &areas);
            assert!(egx < tol, "np={np} egx={egx} >= {tol}");
            assert!(egy < tol, "np={np} egy={egy} >= {tol}");
            assert!(ediv < tol, "np={np} ediv={ediv} >= {tol}");
            assert!(elap < tol, "np={np} elap={elap} >= {tol}");
        }
    }

    #[test]
    fn test_for_each_ring_subface_matches_sorted_breaks() {
        let pairs = [
            (3_usize, 3_usize),
            (3, 4),
            (3, 7),
            (20, 24),
            (24, 20),
            (36, 40),
            (40, 44),
            (20, 40),
            (97, 131),
            (128, 128),
            (512, 516),
        ];
        for (n_n, n_s) in pairs {
            let dlon_n = TWO_PI / (n_n as f64);
            let dlon_s = TWO_PI / (n_s as f64);

            let mut breaks = Vec::with_capacity(n_n + n_s + 2);
            breaks.push(0.0_f64);
            breaks.push(TWO_PI);
            for k in 0..n_n {
                breaks.push(((k as f64 - 0.5) * dlon_n).rem_euclid(TWO_PI));
            }
            for k in 0..n_s {
                breaks.push(((k as f64 - 0.5) * dlon_s).rem_euclid(TWO_PI));
            }
            breaks.sort_unstable_by(|a, b| a.total_cmp(b));
            let expected: Vec<(u64, u64)> = breaks
                .windows(2)
                .filter(|w| w[1] - w[0] > 1.0e-14)
                .map(|w| (w[0].to_bits(), w[1].to_bits()))
                .collect();

            let mut got = Vec::with_capacity(expected.len());
            for_each_ring_subface(n_n, dlon_n, n_s, dlon_s, |a, b| {
                got.push((a.to_bits(), b.to_bits()));
            });
            assert_eq!(got, expected, "mismatch for ring pair ({n_n}, {n_s})");
        }
    }

    fn ref_add_or_push_scalar(row: &mut Vec<(u32, f64)>, col: u32, val: f64) {
        if val == 0.0 {
            return;
        }
        for entry in row.iter_mut() {
            if entry.0 == col {
                entry.1 += val;
                return;
            }
        }
        row.push((col, val));
    }

    fn ref_build_grad_y_csr(plan: &ReducedRingsPlan) -> CsrScalar {
        let nlat = plan.nlat;
        let mut row_ptr = Vec::with_capacity(plan.npoints + 1);
        let mut col_idx = Vec::new();
        let mut w = Vec::new();
        let mut row_buf: Vec<(u32, f64)> = Vec::with_capacity(12);
        row_ptr.push(0);

        for step in 0..nlat {
            let r = if !plan.lat_asc { step } else { nlat - 1 - step };
            let n = plan.nloen_desc[r];
            let off = plan.user_offsets_desc[r];
            let dlon = TWO_PI / (n as f64);

            for k in 0..n {
                let idx = off + k;
                let lon_rel = (k as f64) * dlon;
                row_buf.clear();

                let (hp, hm, (n_pts, n_len), (s_pts, s_len)) = if r == 0 {
                    let hp = 2.0 * (HALF_PI - plan.lats_desc[0]);
                    let hm = plan.lats_desc[0] - plan.lats_desc[1];
                    let n_st = periodic_ring_interp_weights(n, lon_rel + PI, off);
                    let s_st = periodic_ring_interp_weights(
                        plan.nloen_desc[1],
                        lon_rel,
                        plan.user_offsets_desc[1],
                    );
                    (hp, hm, n_st, s_st)
                } else if r + 1 == nlat {
                    let hp = plan.lats_desc[nlat - 2] - plan.lats_desc[nlat - 1];
                    let hm = 2.0 * (HALF_PI + plan.lats_desc[nlat - 1]);
                    let n_st = periodic_ring_interp_weights(
                        plan.nloen_desc[nlat - 2],
                        lon_rel,
                        plan.user_offsets_desc[nlat - 2],
                    );
                    let s_st = periodic_ring_interp_weights(n, lon_rel + PI, off);
                    (hp, hm, n_st, s_st)
                } else {
                    let hp = plan.lats_desc[r - 1] - plan.lats_desc[r];
                    let hm = plan.lats_desc[r] - plan.lats_desc[r + 1];
                    let n_st = periodic_ring_interp_weights(
                        plan.nloen_desc[r - 1],
                        lon_rel,
                        plan.user_offsets_desc[r - 1],
                    );
                    let s_st = periodic_ring_interp_weights(
                        plan.nloen_desc[r + 1],
                        lon_rel,
                        plan.user_offsets_desc[r + 1],
                    );
                    (hp, hm, n_st, s_st)
                };

                let sum = hp + hm;
                let wn = hm / (hp * sum);
                let ws = -hp / (hm * sum);
                for &(col, wt) in &n_pts[..n_len] {
                    ref_add_or_push_scalar(&mut row_buf, col, wn * wt);
                }
                for &(col, wt) in &s_pts[..s_len] {
                    ref_add_or_push_scalar(&mut row_buf, col, ws * wt);
                }
                row_buf.sort_unstable_by_key(|&(c, _)| c);
                for &(col, val) in &row_buf {
                    if val != 0.0 && col as usize != idx {
                        col_idx.push(col);
                        w.push(val);
                    }
                }
                row_ptr.push(col_idx.len() as u32);
            }
        }
        CsrScalar {
            row_ptr,
            col_idx,
            w,
        }
    }

    fn ref_build_ns_flux_csr(plan: &ReducedRingsPlan, is_lap: bool) -> CsrScalar {
        let nlat = plan.nlat;
        let mut row_ptr = Vec::with_capacity(plan.npoints + 1);
        let mut col_idx = Vec::new();
        let mut w = Vec::new();
        row_ptr.push(0);

        let r0 = if !plan.lat_asc { 0 } else { nlat - 1 };
        let mut curr_ring: Vec<Vec<(u32, f64)>> = vec![Vec::new(); plan.nloen_desc[r0]];
        let mut breaks: Vec<f64> = Vec::new();

        for step in 0..nlat {
            let r = if !plan.lat_asc { step } else { nlat - 1 - step };
            let mut next_ring: Vec<Vec<(u32, f64)>> = if step + 1 < nlat {
                let r_next = if !plan.lat_asc {
                    step + 1
                } else {
                    nlat - 2 - step
                };
                vec![Vec::new(); plan.nloen_desc[r_next]]
            } else {
                Vec::new()
            };

            if step + 1 < nlat {
                let pair_r = if !plan.lat_asc { r } else { r - 1 };
                let n_n = plan.nloen_desc[pair_r];
                let n_s = plan.nloen_desc[pair_r + 1];
                let off_n = plan.user_offsets_desc[pair_r];
                let off_s = plan.user_offsets_desc[pair_r + 1];
                let dlon_n = TWO_PI / (n_n as f64);
                let dlon_s = TWO_PI / (n_s as f64);
                let inv_area_n = 1.0 / (plan.dz[pair_r] * dlon_n);
                let inv_area_s = 1.0 / (plan.dz[pair_r + 1] * dlon_s);
                let cos_face = plan.lat_edges_desc[pair_r + 1].cos();
                let dphi_ns = plan.lats_desc[pair_r] - plan.lats_desc[pair_r + 1];
                let alpha = plan.ns_alpha[pair_r];
                let use_gl3 = n_n.min(n_s) <= 40;

                breaks.clear();
                breaks.push(0.0_f64);
                breaks.push(TWO_PI);
                for k in 0..n_n {
                    breaks.push(((k as f64 - 0.5) * dlon_n).rem_euclid(TWO_PI));
                }
                for k in 0..n_s {
                    breaks.push(((k as f64 - 0.5) * dlon_s).rem_euclid(TWO_PI));
                }
                breaks.sort_unstable_by(|a, b| a.total_cmp(b));

                let (north_buf, south_buf) = if !plan.lat_asc {
                    (&mut curr_ring, &mut next_ring)
                } else {
                    (&mut next_ring, &mut curr_ring)
                };

                for w_seg in breaks.windows(2) {
                    let a = w_seg[0];
                    let b = w_seg[1];
                    let width = b - a;
                    if width <= 1.0e-14 {
                        continue;
                    }
                    let mid = 0.5 * (a + b);
                    let kn = (((mid / dlon_n) + 0.5).floor() as usize) % n_n;
                    let ks = (((mid / dlon_s) + 0.5).floor() as usize) % n_s;

                    let (q_pts, q_len): ([(f64, f64); 3], usize) = if use_gl3 {
                        let xi = 0.387_298_334_620_741_7 * width;
                        (
                            [
                                (mid - xi, width * (5.0 / 18.0)),
                                (mid, width * (8.0 / 18.0)),
                                (mid + xi, width * (5.0 / 18.0)),
                            ],
                            3,
                        )
                    } else {
                        let xi = 0.288_675_134_594_812_9 * width;
                        (
                            [(mid - xi, 0.5 * width), (mid + xi, 0.5 * width), (0.0, 0.0)],
                            2,
                        )
                    };

                    for &(q_lon, q_w) in &q_pts[..q_len] {
                        let (n_pts, n_len) = periodic_ring_interp_weights(n_n, q_lon, off_n);
                        let (s_pts, s_len) = periodic_ring_interp_weights(n_s, q_lon, off_s);
                        if is_lap {
                            let c_face = q_w * cos_face / dphi_ns;
                            let c_n = -c_face * inv_area_n;
                            let c_s = c_face * inv_area_s;
                            let rn = &mut north_buf[kn];
                            for &(col, wt) in &n_pts[..n_len] {
                                ref_add_or_push_scalar(rn, col, c_n * wt);
                            }
                            for &(col, wt) in &s_pts[..s_len] {
                                ref_add_or_push_scalar(rn, col, -c_n * wt);
                            }
                            let rs = &mut south_buf[ks];
                            for &(col, wt) in &n_pts[..n_len] {
                                ref_add_or_push_scalar(rs, col, c_s * wt);
                            }
                            for &(col, wt) in &s_pts[..s_len] {
                                ref_add_or_push_scalar(rs, col, -c_s * wt);
                            }
                        } else {
                            let c_face = q_w * cos_face;
                            let wn_face = (1.0 - alpha) * c_face;
                            let ws_face = alpha * c_face;
                            let rn = &mut north_buf[kn];
                            for &(col, wt) in &n_pts[..n_len] {
                                ref_add_or_push_scalar(rn, col, -wn_face * inv_area_n * wt);
                            }
                            for &(col, wt) in &s_pts[..s_len] {
                                ref_add_or_push_scalar(rn, col, -ws_face * inv_area_n * wt);
                            }
                            let rs = &mut south_buf[ks];
                            for &(col, wt) in &n_pts[..n_len] {
                                ref_add_or_push_scalar(rs, col, wn_face * inv_area_s * wt);
                            }
                            for &(col, wt) in &s_pts[..s_len] {
                                ref_add_or_push_scalar(rs, col, ws_face * inv_area_s * wt);
                            }
                        }
                    }
                }
            }

            let off_r = plan.user_offsets_desc[r];
            for (k, row) in curr_ring.iter_mut().enumerate() {
                let idx = off_r + k;
                row.sort_unstable_by_key(|&(c, _)| c);
                for &(col, val) in row.iter() {
                    if val != 0.0 && (!is_lap || col as usize != idx) {
                        col_idx.push(col);
                        w.push(val);
                    }
                }
                row_ptr.push(col_idx.len() as u32);
            }
            curr_ring = next_ring;
        }
        CsrScalar {
            row_ptr,
            col_idx,
            w,
        }
    }

    fn assert_csr_scalar_bit_exact(got: &CsrScalar, expected: &CsrScalar, label: &str) {
        assert_eq!(got.row_ptr, expected.row_ptr, "{label}: row_ptr mismatch");
        assert_eq!(got.col_idx, expected.col_idx, "{label}: col_idx mismatch");
        assert_eq!(got.w.len(), expected.w.len(), "{label}: w len mismatch");
        for (i, (&a, &b)) in got.w.iter().zip(expected.w.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: w[{i}] bit mismatch got={a} expected={b}"
            );
        }
        assert_eq!(
            got.col_idx.capacity(),
            got.col_idx.len(),
            "{label}: col_idx over-allocated"
        );
        assert_eq!(got.w.capacity(), got.w.len(), "{label}: w over-allocated");
    }

    #[test]
    fn test_reduced_rings_parallel_csr_bit_exact_parity_and_conservation() {
        let make_octahedral = |n: usize| -> (Vec<f64>, Vec<usize>) {
            let nlat = 2 * n;
            let lats: Vec<f64> = (0..nlat)
                .map(|r| HALF_PI * (1.0 - (2.0 * (r as f64) + 1.0) / (nlat as f64)))
                .collect();
            let nloen: Vec<usize> = (0..nlat)
                .map(|r| {
                    let ring = r.min(nlat - 1 - r);
                    20 + 4 * ring
                })
                .collect();
            (lats, nloen)
        };
        let make_classic = |n: usize| -> (Vec<f64>, Vec<usize>) {
            let nlat = 2 * n;
            let lats: Vec<f64> = (0..nlat)
                .map(|r| HALF_PI * (1.0 - (2.0 * (r as f64) + 1.0) / (nlat as f64)))
                .collect();
            let nloen: Vec<usize> = (0..nlat)
                .map(|r| {
                    let c = lats[r].cos();
                    let raw = ((4 * n) as f64 * c).round() as usize;
                    raw.max(18)
                })
                .collect();
            (lats, nloen)
        };

        let cases: Vec<(&str, Vec<f64>, Vec<usize>)> = vec![
            ("tiny_2x3", vec![0.5, -0.5], vec![3, 3]),
            ("tiny_2x3_7", vec![0.6, -0.4], vec![3, 7]),
            ("O16_serial", make_octahedral(16).0, make_octahedral(16).1),
            ("O64_parallel", make_octahedral(64).0, make_octahedral(64).1),
            ("N16_classic", make_classic(16).0, make_classic(16).1),
            ("N48_classic_par", make_classic(48).0, make_classic(48).1),
        ];

        let opts = NablaOptions {
            radius: 1.0,
            poles_missing_values: false,
        };

        for (name, lats_desc, nloen_desc) in cases {
            for lat_asc in [false, true] {
                let (lats, nloen) = if lat_asc {
                    (
                        lats_desc.iter().rev().copied().collect::<Vec<_>>(),
                        nloen_desc.iter().rev().copied().collect::<Vec<_>>(),
                    )
                } else {
                    (lats_desc.clone(), nloen_desc.clone())
                };
                let plan = ReducedRingsPlan::build(&lats, &nloen, 0.0, None).unwrap();
                let np = plan.npoints;

                let grad_y = plan.build_grad_y_csr();
                let div_v = plan.build_ns_flux_csr(false);
                let lap_ns = plan.build_ns_flux_csr(true);

                assert_csr_scalar_invariants(&grad_y, np, true);
                assert_csr_scalar_invariants(&div_v, np, false);
                assert_csr_scalar_invariants(&lap_ns, np, true);

                let ref_grad_y = ref_build_grad_y_csr(&plan);
                let ref_div_v = ref_build_ns_flux_csr(&plan, false);
                let ref_lap_ns = ref_build_ns_flux_csr(&plan, true);

                assert_csr_scalar_bit_exact(
                    &grad_y,
                    &ref_grad_y,
                    &format!("{name} lat_asc={lat_asc} grad_y"),
                );
                assert_csr_scalar_bit_exact(
                    &div_v,
                    &ref_div_v,
                    &format!("{name} lat_asc={lat_asc} div_v"),
                );
                assert_csr_scalar_bit_exact(
                    &lap_ns,
                    &ref_lap_ns,
                    &format!("{name} lat_asc={lat_asc} lap_ns"),
                );

                // Verify global conservation on non-tiny grids
                if np >= 100 {
                    let nabla_plan = NablaPlan::build(&NablaGrid::ReducedGaussian {
                        lats_rad: lats,
                        nloen,
                        lon0_rad: 0.0,
                        lat_bounds_rad: None,
                    })
                    .unwrap();
                    let (f, u, v, _) = y21_field(&plan.node_lats, &plan.node_lons);
                    let div = nabla_plan.divergence_single(&u, &v, None, opts).unwrap();
                    let curl = nabla_plan.curl_single(&u, &v, None, opts).unwrap();
                    let lap = nabla_plan.laplacian_single(&f, None, opts).unwrap();
                    let areas = nabla_plan.cell_areas_unit();
                    let int_div: f64 = areas.iter().zip(div.iter()).map(|(a, x)| a * x).sum();
                    let int_curl: f64 = areas.iter().zip(curl.iter()).map(|(a, x)| a * x).sum();
                    let int_lap: f64 = areas.iter().zip(lap.iter()).map(|(a, x)| a * x).sum();
                    assert!(
                        int_div.abs() < 1.0e-12,
                        "{name} lat_asc={lat_asc} int_div={int_div}"
                    );
                    assert!(
                        int_curl.abs() < 1.0e-12,
                        "{name} lat_asc={lat_asc} int_curl={int_curl}"
                    );
                    assert!(
                        int_lap.abs() < 1.0e-12,
                        "{name} lat_asc={lat_asc} int_lap={int_lap}"
                    );
                }
            }
        }
    }
}

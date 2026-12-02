//! Reusable horizontal interpolation plans (`RegularHorizontalPlan`, `HaloHorizontalPlan`)
//! and bounded LRU plan cache supporting single-field, point-major batch, and field-major
//! batch execution in both `f32` and `f64`.
//!
//! Performance & Peak-RSS Design:
//! - Detects separable 2D target meshes `(n_tlat, n_tlon)` (e.g. `F480`, `F160`, regular lat-lon)
//!   and stores ONLY per-latitude row descriptors + deduplicated per-ring longitude tables (`u32` +
//!   `f64` fractional offset), shrinking `N320 -> F480` plan RAM from ~265 MB to ~4 MB (~65x smaller)
//!   while keeping active ring tables L2-cache resident!
//! - Native Rust polar guard rows (`~safe` points outside `[source_lats[nlat-3], source_lats[2]]`)
//!   handled inside the same single pass with zero Python fallback loops and exact `< 1e-13` parity
//!   with legacy `fullpos` across 100% of rows (interior + poles).
//! - Zero-allocation cache lookup via 128-bit slice fingerprinting + direct slice bit comparison.
//! - Strictly bounded LRU cache (`MAX_CACHED_PLANS = 8` per kind) so RSS stays bounded.
//! - Direct streaming over caller `&[T]` (`f32`/`f64`) with zero `pbuf_ext` copies, zero transpose
//!   copies, and Rayon parallelization across fields/tiles when work >= `PAR_WORK_THRESHOLD`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use fullpos_core::{FullposError, FullposFloat, GaussianGridSpec, Result, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

use crate::suhow::{
    compute_bilinear_point, compute_cubic_qm_point, compute_halo_point_rows,
    compute_quadratic12_point, cubic_lagrange_nonuniform_weights, cubic_lagrange_uniform_weights,
    eval_weno_1d_nonuniform, eval_weno_1d_uniform, fpnear_spiral_coords, normalize_lon_rad,
    weno_nonuniform_lat_weights, InterpolationMethod, MonotonicMode, PolarExtendedRows, PolarMode,
    SourceRowGrid,
};

/// Default OpenIFS missing/undefined fill value (`PUNDEF = 1.0e20`).
pub const DEFAULT_PUNDEF: f64 = 1.0e20;

/// Maximum cached plans per kind (regular / halo) in [`HorizontalPlanCache`].
pub const MAX_CACHED_PLANS: usize = 8;

/// Chunk size for target-point parallel tiling on single/few-field workloads.
const TARGET_TILE_SIZE: usize = 4_096;

/// Two times pi (`2 * PI`).
const TWO_PI: f64 = 2.0 * core::f64::consts::PI;

/// Return `true` when `work_items` meets [`PAR_WORK_THRESHOLD`] and Rayon has >1 worker thread.
#[inline]
pub fn should_parallelize(work_items: usize) -> bool {
    work_items >= PAR_WORK_THRESHOLD && rayon::current_num_threads() > 1
}

/// Exact OpenIFS/FULLPOS regular stencil safe-latitude guard matching
/// `src/fullpos/interpolation/kernels.py::_regular_stencil_safe_mask`.
#[inline]
pub fn is_regular_stencil_safe_lat(plat: f64, source_lats: &[f64]) -> bool {
    let nlat = source_lats.len();
    if nlat < 5 {
        return false;
    }
    let a = source_lats[2];
    let b = source_lats[nlat - 3];
    if a >= b {
        plat <= a && plat >= b
    } else {
        plat >= a && plat <= b
    }
}

/// Deterministic nearest-row + periodic-longitude index for polar guard points when
/// `monotonic=True`, matching `kernels.py::_nearest_horizontal_values` 1:1.
#[inline]
fn nearest_row_index(plat: f64, source_lats: &[f64]) -> usize {
    let mut best_r = 0_usize;
    let mut best_d = (source_lats[0] - plat).abs();
    for (r, &slat) in source_lats.iter().enumerate().skip(1) {
        let d = (slat - plat).abs();
        if d < best_d {
            best_d = d;
            best_r = r;
        }
    }
    best_r
}

#[inline]
fn polar_nearest_mono_col(plon: f64, nloen: usize) -> usize {
    let zloo = normalize_lon_rad(plon);
    let lon_step = TWO_PI / (nloen as f64);
    ((zloo.next_up() / lon_step).floor() as usize) % nloen
}

/// Nearest-halo (`SUHOX1` + `FPNEAR`, `kslwide=1`, `nextafter(lon, +inf)`) source row &
/// `zls_row` for polar guard points when `monotonic=False`.
#[inline]
fn polar_halo_nearest_rows(plat: f64, source_lats: &[f64], p4jp: f64) -> (usize, usize) {
    let nlat_i = source_lats.len() as isize;
    let izlat_raw = (p4jp * (core::f64::consts::FRAC_PI_2 - plat) + 0.75) as isize;
    let izlat = izlat_raw.clamp(1, nlat_i);
    let diff = source_lats[(izlat - 1) as usize] - plat;
    let sign_term = if diff >= 0.0 { 0.5_f64 } else { -0.5_f64 };
    let nint_term = (sign_term - 1.5_f64).round() as isize;
    let ila = izlat + nint_term;
    let kla = ila + 1;

    // For kslwide = 1, FPNEAR's first spiral slot is slot = 1 (jla = 1, jlo = 1, dlon = 0):
    // zls_row = clamp(ila + (1 - 1), 1, nlat), row = clamp(kla + (1 - 1), 1, nlat)
    let zls_row0 = (ila.clamp(1, nlat_i) - 1) as usize;
    let row0 = (kla.clamp(1, nlat_i) - 1) as usize;
    (zls_row0, row0)
}

#[inline]
fn polar_halo_nearest_col(plon: f64, zls_nloen: usize, row_nloen: usize) -> usize {
    let zloo = normalize_lon_rad(plon.next_up());
    let zls = (zls_nloen as f64) / TWO_PI;
    let klo = (zloo * zls) as isize;
    klo.rem_euclid(row_nloen as isize) as usize
}

/// Compute direct 0-based flat source index for an `unsafe` polar guard point.
#[inline]
fn polar_guard_flat_index(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    plat: f64,
    plon: f64,
    p4jp: f64,
    monotonic: MonotonicMode,
) -> u32 {
    if monotonic == MonotonicMode::Clamp4Point {
        let r = nearest_row_index(plat, source_lats);
        let col = polar_nearest_mono_col(plon, grid.nloen[r]);
        (grid.row_offsets[r] + col) as u32
    } else {
        let (zls_r, row0) = polar_halo_nearest_rows(plat, source_lats, p4jp);
        let col = polar_halo_nearest_col(plon, grid.nloen[zls_r], grid.nloen[row0]);
        (grid.row_offsets[row0] + col) as u32
    }
}

/// Cache key identifying a regular horizontal interpolation plan (`SUHOW1` + `FPINT4`/`FPINT12`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RegularPlanKey {
    /// Source `nloen` per latitude ring.
    pub nloen: Vec<usize>,
    /// Bit representation of `source_lats`.
    pub source_lats_bits: Vec<u64>,
    /// Bit representation of `target_lats` (deduplicated to `unique_lats` when separable).
    pub target_lats_bits: Vec<u64>,
    /// Bit representation of `target_lons` (deduplicated to `unique_lons` when separable).
    pub target_lons_bits: Vec<u64>,
    /// Interpolation method (`Bilinear` or `Quadratic12`).
    pub method: InterpolationMethod,
    /// Monotonicity clamping policy.
    pub monotonic: MonotonicMode,
}

/// Cache key identifying a halo horizontal interpolation plan (`SUHOX1` + `FPNEAR`/`FPAVG`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HaloPlanKey {
    /// Source `nloen` per latitude ring.
    pub nloen: Vec<usize>,
    /// Bit representation of `source_lats`.
    pub source_lats_bits: Vec<u64>,
    /// Bit representation of `target_lats` (deduplicated to `unique_lats` when separable).
    pub target_lats_bits: Vec<u64>,
    /// Bit representation of `target_lons` (deduplicated to `unique_lons` when separable).
    pub target_lons_bits: Vec<u64>,
    /// Halo interpolation method (`Nearest` or `Average`).
    pub method: InterpolationMethod,
    /// Halo half-width (`KSLWIDE`).
    pub kslwide: usize,
}

/// Compact target-coordinate key stored inside the LRU cache so separable grids
/// store only `n_tlat + n_tlon` coordinates (~23 KB for `F480` instead of ~30 MB).
#[derive(Debug, Clone)]
pub(crate) enum CompactTargetKey {
    Separable {
        n_tlat: usize,
        n_tlon: usize,
        unique_lats_bits: Vec<u64>,
        unique_lons_bits: Vec<u64>,
    },
    Unstructured {
        lats_bits: Vec<u64>,
        lons_bits: Vec<u64>,
    },
}

impl CompactTargetKey {
    pub(crate) fn from_slices(
        target_lats: &[f64],
        target_lons: &[f64],
        separable: Option<(usize, usize)>,
    ) -> Self {
        if let Some((n_tlat, n_tlon)) = separable {
            let unique_lats_bits = (0..n_tlat)
                .map(|r| target_lats[r * n_tlon].to_bits())
                .collect();
            let unique_lons_bits = target_lons[..n_tlon].iter().map(|v| v.to_bits()).collect();
            Self::Separable {
                n_tlat,
                n_tlon,
                unique_lats_bits,
                unique_lons_bits,
            }
        } else {
            Self::Unstructured {
                lats_bits: target_lats.iter().map(|v| v.to_bits()).collect(),
                lons_bits: target_lons.iter().map(|v| v.to_bits()).collect(),
            }
        }
    }

    pub(crate) fn matches(&self, target_lats: &[f64], target_lons: &[f64]) -> bool {
        match self {
            Self::Separable {
                n_tlat,
                n_tlon,
                unique_lats_bits,
                unique_lons_bits,
            } => {
                if target_lats.len() != n_tlat * n_tlon || target_lons.len() != n_tlat * n_tlon {
                    return false;
                }
                for (r, &lat_bits) in unique_lats_bits.iter().enumerate() {
                    let row_start = r * n_tlon;
                    let lat_row = &target_lats[row_start..row_start + n_tlon];
                    if !lat_row.iter().all(|v| v.to_bits() == lat_bits) {
                        return false;
                    }
                    let lon_row = &target_lons[row_start..row_start + n_tlon];
                    if !lon_row
                        .iter()
                        .zip(unique_lons_bits.iter())
                        .all(|(v, &b)| v.to_bits() == b)
                    {
                        return false;
                    }
                }
                true
            }
            Self::Unstructured {
                lats_bits,
                lons_bits,
            } => {
                target_lats.len() == lats_bits.len()
                    && target_lons.len() == lons_bits.len()
                    && target_lats
                        .iter()
                        .zip(lats_bits.iter())
                        .all(|(v, &b)| v.to_bits() == b)
                    && target_lons
                        .iter()
                        .zip(lons_bits.iter())
                        .all(|(v, &b)| v.to_bits() == b)
            }
        }
    }
}

/// Fast, zero-allocation 128-bit fingerprint for cache candidate filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Fingerprint(u64, u64);

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(crate) fn fingerprint_inputs(
    nloen: &[usize],
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    tag_a: u64,
    tag_b: u64,
) -> Fingerprint {
    let mut h1 = mix64(tag_a ^ ((nloen.len() as u64) << 16) ^ (target_lats.len() as u64));
    let mut h2 = mix64(tag_b ^ ((source_lats.len() as u64) << 24) ^ (target_lons.len() as u64));

    for &n in nloen {
        h1 = h1.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (n as u64);
        h2 = h2.wrapping_add(mix64(n as u64));
    }
    for &lat in source_lats {
        let b = lat.to_bits();
        h1 = h1.rotate_left(17).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b;
        h2 = h2.wrapping_add(mix64(b));
    }
    for (&lat, &lon) in target_lats.iter().zip(target_lons.iter()) {
        let bl = lat.to_bits();
        let bo = lon.to_bits();
        h1 = h1
            .rotate_left(11)
            .wrapping_add(bl)
            .wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ bo;
        h2 = h2.rotate_left(7).wrapping_add(bo) ^ bl.rotate_left(29);
    }
    Fingerprint(mix64(h1), mix64(h2))
}

/// Detect whether flat `(target_lats, target_lons)` form a separable 2D `(n_tlat, n_tlon)` mesh
/// (constant latitude across each contiguous row of `n_tlon` points, identical longitudes per row).
pub(crate) fn detect_separable_mesh(target_lats: &[f64], target_lons: &[f64]) -> Option<(usize, usize)> {
    let n = target_lats.len();
    if n < 4 || target_lons.len() != n {
        return None;
    }
    let lat0_bits = target_lats[0].to_bits();
    let mut n_tlon = 1_usize;
    while n_tlon < n && target_lats[n_tlon].to_bits() == lat0_bits {
        n_tlon += 1;
    }
    if n_tlon < 2 || n % n_tlon != 0 {
        return None;
    }
    let n_tlat = n / n_tlon;
    if n_tlat < 2 {
        return None;
    }
    let lon0 = &target_lons[..n_tlon];
    for r in 1..n_tlat {
        let start = r * n_tlon;
        let row_lat_bits = target_lats[start].to_bits();
        if !target_lats[start..start + n_tlon]
            .iter()
            .all(|v| v.to_bits() == row_lat_bits)
        {
            return None;
        }
        let lon_row = &target_lons[start..start + n_tlon];
        if !lon_row
            .iter()
            .zip(lon0.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return None;
        }
    }
    Some((n_tlat, n_tlon))
}

/// Deduplicated longitude stencil table for one unique `(nloen, lon_shift_pi)` source ring class.
#[derive(Debug, Clone)]
pub(crate) struct RingLonTable {
    pub(crate) col_base: Vec<u32>,
    pub(crate) zdlo: Vec<f64>,
}

/// Compact per-latitude-row descriptor for separable regular horizontal interpolation.
#[derive(Debug, Clone, Copy)]
struct SeparableLatRow {
    /// Starting flat offsets in source field for rows `(r0, r1, r2, r3)`.
    src_off: [usize; 4],
    /// Ring longitude counts `nloen` for rows `(r0, r1, r2, r3)`.
    src_n: [usize; 4],
    /// Index into `ring_tables` for rows `(r0, r1, r2, r3)`.
    ring_idx: [u32; 4],
    /// Latitude weights:
    /// - For `Bilinear`: `[0.0, 1.0 - zdlat, zdlat, 0.0]`
    /// - For `Quadratic12`: `[zwy0, zwy1, zwy2, zwy3]`
    zwy: [f64; 4],
}

/// Row execution mode in a separable regular horizontal plan.
#[derive(Debug, Clone, Copy)]
enum SeparableRowKind {
    /// Interior row (`source_lats[nlat-3] <= lat <= source_lats[2]`): exact `FPINT4`/`FPINT12`.
    Interior(SeparableLatRow),
    /// Polar guard row (`~safe`): native Rust nearest-row copy matching legacy `fullpos` 1:1.
    PolarNearest {
        src_off: usize,
        polar_lon_table_idx: u32,
    },
}

/// One target latitude row in a compact separable 6-row OpenIFS `LAITRI_WENO` mesh plan.
#[derive(Debug, Clone)]
struct SeparableWenoLatRow {
    /// Starting flat source index of each of the 6 bracketing latitude rings.
    src_off: [usize; 6],
    /// Longitude count `NLOEN` of each of the 6 bracketing latitude rings.
    src_n: [usize; 6],
    /// Index into `ring_tables` for each of the 6 bracketing latitude rings.
    ring_idx: [u32; 6],
    /// Exact OpenIFS `SUHSLMER` 4-point non-uniform cubic weights for the 3 overlapping meridional stencils.
    w_sub: [[f64; 4]; 3],
    /// Exact OpenIFS `SUVSLETA`/`LASCAW` ideal linear WENO weights `PCW[0..3]`.
    pcw: [f64; 3],
}

/// Compact unstructured target-point descriptor for 2D tensor-product OpenIFS `LAITRI_WENO`.
#[derive(Debug, Clone)]
struct UnstructuredWenoPoint {
    src_off: [u32; 6],
    src_n: [u32; 6],
    col_base: [u32; 6],
    zdlo: [f64; 6],
    w_sub: [[f64; 4]; 3],
    pcw: [f64; 3],
}

/// Internal storage backend for [`RegularHorizontalPlan`].
#[derive(Debug, Clone)]
enum RegularPlanKernel {
    /// Compact separable mesh plan (e.g. `N320 -> F480`: ~4 MB total instead of ~265 MB)
    /// supporting `Bilinear`, `Quadratic12`, and 16-point `CubicQm`.
    Separable {
        n_tlon: usize,
        rows: Vec<SeparableRowKind>,
        ring_tables: Vec<RingLonTable>,
        polar_lon_tables: Vec<Vec<u32>>,
    },
    /// Compact separable 2D tensor-product OpenIFS `LAITRI_WENO` mesh plan.
    SeparableWeno {
        n_tlon: usize,
        rows: Vec<SeparableWenoLatRow>,
        ring_tables: Vec<RingLonTable>,
    },
    /// General unstructured / scattered / reduced-target 4-point bilinear stencil.
    UnstructuredBilinear {
        indices: Vec<[u32; 4]>,
        weights: Vec<[f64; 4]>,
    },
    /// General unstructured / scattered / reduced-target 12-point bi-quadratic stencil.
    UnstructuredQuadratic12 {
        indices: Vec<[u32; 12]>,
        weights: Vec<[f64; 12]>,
    },
    /// General unstructured / scattered / regional-projection 16-point `CubicQm` (`LAQMLIMITER`).
    UnstructuredCubicQm {
        indices: Vec<[u32; 16]>,
        weights: Vec<[f64; 16]>,
    },
    /// General unstructured / scattered / regional-projection 2D `LAITRI_WENO`.
    UnstructuredWeno { points: Vec<UnstructuredWenoPoint> },
}

/// Precomputed horizontal interpolation plan for regular/reduced Gaussian and lat-lon grids
/// (`SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12`/`LAQMLIMITER`/`LAITRI_WENO` with optional `SLEXTPOL`).
#[derive(Debug, Clone)]
pub struct RegularHorizontalPlan {
    /// Source row-packed grid geometry.
    pub source_grid: SourceRowGrid,
    /// Target point count.
    pub n_targets: usize,
    /// Regular/high-order interpolation method (`Bilinear`, `Quadratic12`, `CubicQm`, or `Weno`).
    pub method: InterpolationMethod,
    /// Monotonicity clamping mode (`Clamp4Point` for `Quadratic12`; implicit for `CubicQm`/`Weno`).
    pub monotonic: MonotonicMode,
    /// Polar treatment policy (`Legacy` guard rows vs `Slextpol` across-pole virtual rows).
    pub polar_mode: PolarMode,
    /// Compact execution table (separable when target is a 2D mesh, compact unstructured otherwise).
    kernel: RegularPlanKernel,
}

impl RegularHorizontalPlan {
    /// Build a [`RegularHorizontalPlan`] from a [`GaussianGridSpec`] and target coordinates (radians).
    pub fn build(
        source_spec: GaussianGridSpec,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
    ) -> Result<Self> {
        Self::build_for_grid_with_polar_mode(
            SourceRowGrid::from(source_spec),
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
            PolarMode::Legacy,
        )
    }

    /// Build a [`RegularHorizontalPlan`] from any [`SourceRowGrid`] (including odd-`nlat` lat-lon grids).
    pub fn build_for_grid(
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
    ) -> Result<Self> {
        Self::build_for_grid_with_polar_mode(
            source_grid,
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
            PolarMode::Legacy,
        )
    }

    /// Build a [`RegularHorizontalPlan`] from any [`SourceRowGrid`] with explicit [`PolarMode`].
    pub fn build_for_grid_with_polar_mode(
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
    ) -> Result<Self> {
        let separable = detect_separable_mesh(target_lats, target_lons);
        Self::build_for_grid_with_hint(
            source_grid,
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
            polar_mode,
            separable,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_for_grid_with_hint(
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
        separable: Option<(usize, usize)>,
    ) -> Result<Self> {
        if !matches!(
            method,
            InterpolationMethod::Bilinear
                | InterpolationMethod::Quadratic12
                | InterpolationMethod::CubicQm
                | InterpolationMethod::Weno
        ) {
            return Err(FullposError::InvalidArgument(
                "RegularHorizontalPlan requires Bilinear, Quadratic12, CubicQm, or Weno method"
                    .to_string(),
            ));
        }
        if monotonic == MonotonicMode::Clamp4Point && method == InterpolationMethod::Bilinear {
            return Err(FullposError::InvalidArgument(
                "monotonic=True is only supported with method='quadratic12', 'cubic_qm', or 'weno'"
                    .to_string(),
            ));
        }
        if source_lats.len() != source_grid.nlat {
            return Err(FullposError::dim_mismatch(
                format!("{} source latitudes", source_grid.nlat),
                format!("{} source latitudes", source_lats.len()),
            ));
        }
        if target_lats.len() != target_lons.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} target latitudes", target_lats.len()),
                format!("{} target longitudes", target_lons.len()),
            ));
        }
        if source_grid.npoints > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "source grid exceeds u32::MAX points".to_string(),
            ));
        }

        // High-order CubicQm/Weno always use full across-pole SLEXTPOL virtual rows.
        let eff_polar_mode = match method {
            InterpolationMethod::CubicQm | InterpolationMethod::Weno => PolarMode::Slextpol,
            _ => polar_mode,
        };
        let pad = if method == InterpolationMethod::Weno {
            3
        } else {
            2
        };
        let ext = PolarExtendedRows::build_with_pad(&source_grid, source_lats, pad)?;
        let n_targets = target_lats.len();
        let p4jp = (source_grid.nlat as f64) / core::f64::consts::PI;

        let kernel = if let Some((n_tlat, n_tlon)) = separable {
            if method == InterpolationMethod::Weno {
                Self::build_separable_weno_kernel(
                    &ext,
                    target_lats,
                    target_lons,
                    n_tlat,
                    n_tlon,
                    p4jp,
                )
            } else {
                Self::build_separable_kernel(
                    &source_grid,
                    source_lats,
                    &ext,
                    target_lats,
                    target_lons,
                    n_tlat,
                    n_tlon,
                    p4jp,
                    method,
                    monotonic,
                    eff_polar_mode,
                )
            }
        } else {
            Self::build_unstructured_kernel(
                &source_grid,
                source_lats,
                &ext,
                target_lats,
                target_lons,
                p4jp,
                method,
                monotonic,
                eff_polar_mode,
            )
        };

        Ok(Self {
            source_grid,
            n_targets,
            method,
            monotonic,
            polar_mode: eff_polar_mode,
            kernel,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_separable_kernel(
        source_grid: &SourceRowGrid,
        source_lats: &[f64],
        ext: &PolarExtendedRows,
        target_lats: &[f64],
        target_lons: &[f64],
        n_tlat: usize,
        n_tlon: usize,
        p4jp: f64,
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
    ) -> RegularPlanKernel {
        let unique_lons = &target_lons[..n_tlon];
        let norm_lons: Vec<f64> = unique_lons.iter().map(|&l| normalize_lon_rad(l)).collect();

        let mut ring_map: HashMap<(usize, bool), u32> = HashMap::new();
        let mut ring_keys: Vec<(usize, bool)> = Vec::new();
        let mut polar_map: HashMap<(usize, usize), u32> = HashMap::new();
        let mut polar_keys: Vec<(usize, usize)> = Vec::new();
        let mut rows = Vec::with_capacity(n_tlat);

        let mut get_ring_idx = |nloen: usize, shift_pi: bool| -> u32 {
            if let Some(&idx) = ring_map.get(&(nloen, shift_pi)) {
                idx
            } else {
                let idx = ring_keys.len() as u32;
                ring_map.insert((nloen, shift_pi), idx);
                ring_keys.push((nloen, shift_pi));
                idx
            }
        };

        let mut get_polar_idx = |zls_nloen: usize, row_nloen: usize| -> u32 {
            if let Some(&idx) = polar_map.get(&(zls_nloen, row_nloen)) {
                idx
            } else {
                let idx = polar_keys.len() as u32;
                polar_map.insert((zls_nloen, row_nloen), idx);
                polar_keys.push((zls_nloen, row_nloen));
                idx
            }
        };

        for ty in 0..n_tlat {
            let plat = target_lats[ty * n_tlon];
            if polar_mode == PolarMode::Legacy && !is_regular_stencil_safe_lat(plat, source_lats) {
                let (src_off, polar_lon_table_idx) = if monotonic == MonotonicMode::Clamp4Point {
                    let r = nearest_row_index(plat, source_lats);
                    let n = source_grid.nloen[r];
                    (source_grid.row_offsets[r], get_polar_idx(0, n))
                } else {
                    let (zls_r, row0) = polar_halo_nearest_rows(plat, source_lats, p4jp);
                    let zls_n = source_grid.nloen[zls_r];
                    let row_n = source_grid.nloen[row0];
                    (source_grid.row_offsets[row0], get_polar_idx(zls_n, row_n))
                };
                rows.push(SeparableRowKind::PolarNearest {
                    src_off,
                    polar_lon_table_idx,
                });
                continue;
            }

            let v_kla = ext.locate_vkla(plat, p4jp);
            let r0 = v_kla - 1;
            let r1 = v_kla;
            let r2 = v_kla + 1;
            let r3 = v_kla + 2;

            let lat0 = ext.vlat[r0];
            let lat1 = ext.vlat[r1];
            let lat2 = ext.vlat[r2];
            let lat3 = ext.vlat[r3];
            let zdlat = (plat - lat1) / (lat2 - lat1);

            let zwy = match method {
                InterpolationMethod::Bilinear => [0.0, 1.0 - zdlat, zdlat, 0.0],
                InterpolationMethod::Quadratic12 => {
                    let zdy = zdlat * (lat2 - lat1);
                    let zdy10 = lat1 - lat0;
                    let zdy21 = lat2 - lat1;
                    let zdy32 = lat3 - lat2;
                    let zwy3 = ((zdy + zdy10) * zdy * (zdy - zdy21))
                        / ((zdy10 + zdy21 + zdy32) * (zdy21 + zdy32) * zdy32);
                    let zwy2 = ((zdy + zdy10) * zdy * (zdy - zdy21 - zdy32))
                        / ((zdy10 + zdy21) * zdy21 * (-zdy32));
                    let zwy1 = ((zdy + zdy10) * (zdy - zdy21) * (zdy - zdy21 - zdy32))
                        / (zdy10 * (-zdy21) * (-zdy21 - zdy32));
                    let zwy0 = 1.0 - zwy1 - zwy2 - zwy3;
                    [zwy0, zwy1, zwy2, zwy3]
                }
                InterpolationMethod::CubicQm => {
                    cubic_lagrange_nonuniform_weights(plat, lat0, lat1, lat2, lat3)
                }
                _ => unreachable!(),
            };

            let (i0, i1, i2, i3) = if method == InterpolationMethod::Bilinear {
                let ri1 = get_ring_idx(ext.nloen[r1], ext.lon_shift_pi[r1]);
                let ri2 = get_ring_idx(ext.nloen[r2], ext.lon_shift_pi[r2]);
                (ri1, ri1, ri2, ri2)
            } else {
                (
                    get_ring_idx(ext.nloen[r0], ext.lon_shift_pi[r0]),
                    get_ring_idx(ext.nloen[r1], ext.lon_shift_pi[r1]),
                    get_ring_idx(ext.nloen[r2], ext.lon_shift_pi[r2]),
                    get_ring_idx(ext.nloen[r3], ext.lon_shift_pi[r3]),
                )
            };

            rows.push(SeparableRowKind::Interior(SeparableLatRow {
                src_off: [
                    ext.row_offsets[r0],
                    ext.row_offsets[r1],
                    ext.row_offsets[r2],
                    ext.row_offsets[r3],
                ],
                src_n: [ext.nloen[r0], ext.nloen[r1], ext.nloen[r2], ext.nloen[r3]],
                ring_idx: [i0, i1, i2, i3],
                zwy,
            }));
        }

        let build_ring = |&(nloen, shift_pi): &(usize, bool)| -> RingLonTable {
            let zlsdepi = (nloen as f64) / TWO_PI;
            let mut col_base = Vec::with_capacity(n_tlon);
            let mut zdlo = Vec::with_capacity(n_tlon);
            for &zloo_base in &norm_lons {
                let zloo = if shift_pi {
                    let s = zloo_base + core::f64::consts::PI;
                    if s >= TWO_PI {
                        s - TWO_PI
                    } else {
                        s
                    }
                } else {
                    zloo_base
                };
                let zlo = zloo * zlsdepi;
                let ilo = zlo as usize;
                col_base.push((ilo % nloen) as u32);
                zdlo.push(zlo - (ilo as f64));
            }
            RingLonTable { col_base, zdlo }
        };

        let ring_tables: Vec<RingLonTable> =
            if should_parallelize(ring_keys.len().saturating_mul(n_tlon)) {
                ring_keys.par_iter().map(build_ring).collect()
            } else {
                ring_keys.iter().map(build_ring).collect()
            };

        let polar_lon_tables: Vec<Vec<u32>> = polar_keys
            .iter()
            .map(|&(zls_n, row_n)| {
                if zls_n == 0 {
                    // monotonic=True polar nearest columns
                    unique_lons
                        .iter()
                        .map(|&lon| polar_nearest_mono_col(lon, row_n) as u32)
                        .collect()
                } else {
                    // monotonic=False SUHOX1/FPNEAR(kslwide=1) polar nearest columns
                    unique_lons
                        .iter()
                        .map(|&lon| polar_halo_nearest_col(lon, zls_n, row_n) as u32)
                        .collect()
                }
            })
            .collect();

        RegularPlanKernel::Separable {
            n_tlon,
            rows,
            ring_tables,
            polar_lon_tables,
        }
    }

    fn build_separable_weno_kernel(
        ext: &PolarExtendedRows,
        target_lats: &[f64],
        target_lons: &[f64],
        n_tlat: usize,
        n_tlon: usize,
        p4jp: f64,
    ) -> RegularPlanKernel {
        let norm_lons: Vec<f64> = target_lons[..n_tlon]
            .iter()
            .map(|&l| normalize_lon_rad(l))
            .collect();

        let mut ring_map: HashMap<(usize, bool), u32> = HashMap::new();
        let mut ring_keys: Vec<(usize, bool)> = Vec::new();
        let mut rows = Vec::with_capacity(n_tlat);

        let mut get_ring_idx = |nloen: usize, shift_pi: bool| -> u32 {
            if let Some(&idx) = ring_map.get(&(nloen, shift_pi)) {
                idx
            } else {
                let idx = ring_keys.len() as u32;
                ring_map.insert((nloen, shift_pi), idx);
                ring_keys.push((nloen, shift_pi));
                idx
            }
        };

        for ty in 0..n_tlat {
            let plat = target_lats[ty * n_tlon];
            let v_kla = ext.locate_vkla(plat, p4jp);
            let r = [
                v_kla - 2,
                v_kla - 1,
                v_kla,
                v_kla + 1,
                v_kla + 2,
                v_kla + 3,
            ];
            let ys = [
                ext.vlat[r[0]],
                ext.vlat[r[1]],
                ext.vlat[r[2]],
                ext.vlat[r[3]],
                ext.vlat[r[4]],
                ext.vlat[r[5]],
            ];
            let (w_sub, pcw) = weno_nonuniform_lat_weights(plat, ys);
            let mut src_off = [0_usize; 6];
            let mut src_n = [0_usize; 6];
            let mut ring_idx = [0_u32; 6];
            for m in 0..6 {
                let vr = r[m];
                src_off[m] = ext.row_offsets[vr];
                src_n[m] = ext.nloen[vr];
                ring_idx[m] = get_ring_idx(ext.nloen[vr], ext.lon_shift_pi[vr]);
            }
            rows.push(SeparableWenoLatRow {
                src_off,
                src_n,
                ring_idx,
                w_sub,
                pcw,
            });
        }

        let build_ring = |&(nloen, shift_pi): &(usize, bool)| -> RingLonTable {
            let zlsdepi = (nloen as f64) / TWO_PI;
            let mut col_base = Vec::with_capacity(n_tlon);
            let mut zdlo = Vec::with_capacity(n_tlon);
            for &zloo_base in &norm_lons {
                let zloo = if shift_pi {
                    let s = zloo_base + core::f64::consts::PI;
                    if s >= TWO_PI {
                        s - TWO_PI
                    } else {
                        s
                    }
                } else {
                    zloo_base
                };
                let zlo = zloo * zlsdepi;
                let ilo = zlo as usize;
                col_base.push((ilo % nloen) as u32);
                zdlo.push(zlo - (ilo as f64));
            }
            RingLonTable { col_base, zdlo }
        };

        let ring_tables: Vec<RingLonTable> =
            if should_parallelize(ring_keys.len().saturating_mul(n_tlon)) {
                ring_keys.par_iter().map(build_ring).collect()
            } else {
                ring_keys.iter().map(build_ring).collect()
            };

        RegularPlanKernel::SeparableWeno {
            n_tlon,
            rows,
            ring_tables,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_unstructured_kernel(
        source_grid: &SourceRowGrid,
        source_lats: &[f64],
        ext: &PolarExtendedRows,
        target_lats: &[f64],
        target_lons: &[f64],
        p4jp: f64,
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
    ) -> RegularPlanKernel {
        let n_targets = target_lats.len();
        let use_par = should_parallelize(n_targets);
        match method {
            InterpolationMethod::Bilinear => {
                let mut indices = vec![[0_u32; 4]; n_targets];
                let mut weights = vec![[0.0_f64; 4]; n_targets];
                let fill_pt = |j: usize| -> ([u32; 4], [f64; 4]) {
                    let plat = target_lats[j];
                    let plon = target_lons[j];
                    if polar_mode == PolarMode::Slextpol
                        || is_regular_stencil_safe_lat(plat, source_lats)
                    {
                        compute_bilinear_point(ext, plat, plon, p4jp)
                    } else {
                        let idx = polar_guard_flat_index(
                            source_grid,
                            source_lats,
                            plat,
                            plon,
                            p4jp,
                            monotonic,
                        );
                        ([idx, idx, idx, idx], [1.0, 0.0, 0.0, 0.0])
                    }
                };
                if use_par {
                    indices
                        .par_chunks_mut(TARGET_TILE_SIZE)
                        .zip(weights.par_chunks_mut(TARGET_TILE_SIZE))
                        .enumerate()
                        .for_each(|(chunk_idx, (idx_c, w_c))| {
                            let base = chunk_idx * TARGET_TILE_SIZE;
                            for k in 0..idx_c.len() {
                                let (idx, w) = fill_pt(base + k);
                                idx_c[k] = idx;
                                w_c[k] = w;
                            }
                        });
                } else {
                    for j in 0..n_targets {
                        let (idx, w) = fill_pt(j);
                        indices[j] = idx;
                        weights[j] = w;
                    }
                }
                RegularPlanKernel::UnstructuredBilinear { indices, weights }
            }
            InterpolationMethod::Quadratic12 => {
                let mut indices = vec![[0_u32; 12]; n_targets];
                let mut weights = vec![[0.0_f64; 12]; n_targets];
                let fill_pt = |j: usize| -> ([u32; 12], [f64; 12]) {
                    let plat = target_lats[j];
                    let plon = target_lons[j];
                    if polar_mode == PolarMode::Slextpol
                        || is_regular_stencil_safe_lat(plat, source_lats)
                    {
                        compute_quadratic12_point(ext, plat, plon, p4jp)
                    } else {
                        let idx = polar_guard_flat_index(
                            source_grid,
                            source_lats,
                            plat,
                            plon,
                            p4jp,
                            monotonic,
                        );
                        let mut w = [0.0_f64; 12];
                        w[0] = 1.0;
                        ([idx; 12], w)
                    }
                };
                if use_par {
                    indices
                        .par_chunks_mut(TARGET_TILE_SIZE)
                        .zip(weights.par_chunks_mut(TARGET_TILE_SIZE))
                        .enumerate()
                        .for_each(|(chunk_idx, (idx_c, w_c))| {
                            let base = chunk_idx * TARGET_TILE_SIZE;
                            for k in 0..idx_c.len() {
                                let (idx, w) = fill_pt(base + k);
                                idx_c[k] = idx;
                                w_c[k] = w;
                            }
                        });
                } else {
                    for j in 0..n_targets {
                        let (idx, w) = fill_pt(j);
                        indices[j] = idx;
                        weights[j] = w;
                    }
                }
                RegularPlanKernel::UnstructuredQuadratic12 { indices, weights }
            }
            InterpolationMethod::CubicQm => {
                let mut indices = vec![[0_u32; 16]; n_targets];
                let mut weights = vec![[0.0_f64; 16]; n_targets];
                let fill_pt = |j: usize| -> ([u32; 16], [f64; 16]) {
                    compute_cubic_qm_point(ext, target_lats[j], target_lons[j], p4jp)
                };
                if use_par {
                    indices
                        .par_chunks_mut(TARGET_TILE_SIZE)
                        .zip(weights.par_chunks_mut(TARGET_TILE_SIZE))
                        .enumerate()
                        .for_each(|(chunk_idx, (idx_c, w_c))| {
                            let base = chunk_idx * TARGET_TILE_SIZE;
                            for k in 0..idx_c.len() {
                                let (idx, w) = fill_pt(base + k);
                                idx_c[k] = idx;
                                w_c[k] = w;
                            }
                        });
                } else {
                    for j in 0..n_targets {
                        let (idx, w) = fill_pt(j);
                        indices[j] = idx;
                        weights[j] = w;
                    }
                }
                RegularPlanKernel::UnstructuredCubicQm { indices, weights }
            }
            InterpolationMethod::Weno => {
                let build_pt = |j: usize| -> UnstructuredWenoPoint {
                    let plat = target_lats[j];
                    let zloo_base = normalize_lon_rad(target_lons[j]);
                    let v_kla = ext.locate_vkla(plat, p4jp);
                    let r = [
                        v_kla - 2,
                        v_kla - 1,
                        v_kla,
                        v_kla + 1,
                        v_kla + 2,
                        v_kla + 3,
                    ];
                    let ys = [
                        ext.vlat[r[0]],
                        ext.vlat[r[1]],
                        ext.vlat[r[2]],
                        ext.vlat[r[3]],
                        ext.vlat[r[4]],
                        ext.vlat[r[5]],
                    ];
                    let (w_sub, pcw) = weno_nonuniform_lat_weights(plat, ys);
                    let mut src_off = [0_u32; 6];
                    let mut src_n = [0_u32; 6];
                    let mut col_base = [0_u32; 6];
                    let mut zdlo = [0.0_f64; 6];
                    for m in 0..6 {
                        let vr = r[m];
                        let n = ext.nloen[vr];
                        src_off[m] = ext.row_offsets[vr] as u32;
                        src_n[m] = n as u32;
                        let zloo = ext.row_zloo(vr, zloo_base);
                        let zlo = zloo * ext.zlsdepi[vr];
                        let ilo = zlo as usize;
                        col_base[m] = (ilo % n) as u32;
                        zdlo[m] = zlo - (ilo as f64);
                    }
                    UnstructuredWenoPoint {
                        src_off,
                        src_n,
                        col_base,
                        zdlo,
                        w_sub,
                        pcw,
                    }
                };
                let points: Vec<UnstructuredWenoPoint> = if use_par {
                    (0..n_targets).into_par_iter().map(build_pt).collect()
                } else {
                    (0..n_targets).map(build_pt).collect()
                };
                RegularPlanKernel::UnstructuredWeno { points }
            }
            _ => unreachable!(),
        }
    }

    /// Return `true` when this plan uses the ultra-compact separable 2D mesh representation.
    #[inline]
    pub fn is_separable(&self) -> bool {
        matches!(
            self.kernel,
            RegularPlanKernel::Separable { .. } | RegularPlanKernel::SeparableWeno { .. }
        )
    }

    /// Apply this plan to a single contiguous source field (`len == source_grid.npoints`),
    /// writing directly into `out` (`len == n_targets`).
    fn apply_field_into<T: FullposFloat>(&self, src: &[T], out: &mut [T], parallelize_inner: bool) {
        debug_assert_eq!(src.len(), self.source_grid.npoints);
        debug_assert_eq!(out.len(), self.n_targets);
        if self.n_targets == 0 {
            return;
        }
        let mono = self.monotonic == MonotonicMode::Clamp4Point;
        match &self.kernel {
            RegularPlanKernel::Separable {
                n_tlon,
                rows,
                ring_tables,
                polar_lon_tables,
            } => {
                let n_tlon = *n_tlon;
                let method = self.method;
                let eval_row = |ty: usize, out_row: &mut [T]| match &rows[ty] {
                    SeparableRowKind::PolarNearest {
                        src_off,
                        polar_lon_table_idx,
                    } => {
                        let cols = &polar_lon_tables[*polar_lon_table_idx as usize];
                        let base = *src_off;
                        for (out_val, &col) in out_row.iter_mut().zip(cols.iter()) {
                            *out_val = src[base + col as usize];
                        }
                    }
                    SeparableRowKind::Interior(row) => match method {
                        InterpolationMethod::Bilinear => {
                            eval_separable_bilinear_row(src, row, ring_tables, out_row);
                        }
                        InterpolationMethod::Quadratic12 => {
                            eval_separable_quadratic12_row(src, row, ring_tables, mono, out_row);
                        }
                        InterpolationMethod::CubicQm => {
                            eval_separable_cubic_qm_row(src, row, ring_tables, out_row);
                        }
                        _ => unreachable!(),
                    },
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    out.par_chunks_mut(n_tlon)
                        .enumerate()
                        .for_each(|(ty, out_row)| eval_row(ty, out_row));
                } else {
                    for (ty, out_row) in out.chunks_mut(n_tlon).enumerate() {
                        eval_row(ty, out_row);
                    }
                }
            }
            RegularPlanKernel::SeparableWeno {
                n_tlon,
                rows,
                ring_tables,
            } => {
                let n_tlon = *n_tlon;
                let eval_row = |ty: usize, out_row: &mut [T]| {
                    eval_separable_weno_row(src, &rows[ty], ring_tables, out_row);
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    out.par_chunks_mut(n_tlon)
                        .enumerate()
                        .for_each(|(ty, out_row)| eval_row(ty, out_row));
                } else {
                    for (ty, out_row) in out.chunks_mut(n_tlon).enumerate() {
                        eval_row(ty, out_row);
                    }
                }
            }
            RegularPlanKernel::UnstructuredBilinear { indices, weights } => {
                if parallelize_inner && should_parallelize(self.n_targets) {
                    out.par_chunks_mut(TARGET_TILE_SIZE)
                        .zip(indices.par_chunks(TARGET_TILE_SIZE))
                        .zip(weights.par_chunks(TARGET_TILE_SIZE))
                        .for_each(|((o_c, i_c), w_c)| {
                            for k in 0..o_c.len() {
                                o_c[k] = eval_bilinear_stencil(src, &i_c[k], &w_c[k]);
                            }
                        });
                } else {
                    for j in 0..self.n_targets {
                        out[j] = eval_bilinear_stencil(src, &indices[j], &weights[j]);
                    }
                }
            }
            RegularPlanKernel::UnstructuredQuadratic12 { indices, weights } => {
                if parallelize_inner && should_parallelize(self.n_targets) {
                    out.par_chunks_mut(TARGET_TILE_SIZE)
                        .zip(indices.par_chunks(TARGET_TILE_SIZE))
                        .zip(weights.par_chunks(TARGET_TILE_SIZE))
                        .for_each(|((o_c, i_c), w_c)| {
                            for k in 0..o_c.len() {
                                o_c[k] = eval_quadratic12_stencil(src, &i_c[k], &w_c[k], mono);
                            }
                        });
                } else {
                    for j in 0..self.n_targets {
                        out[j] = eval_quadratic12_stencil(src, &indices[j], &weights[j], mono);
                    }
                }
            }
            RegularPlanKernel::UnstructuredCubicQm { indices, weights } => {
                if parallelize_inner && should_parallelize(self.n_targets) {
                    out.par_chunks_mut(TARGET_TILE_SIZE)
                        .zip(indices.par_chunks(TARGET_TILE_SIZE))
                        .zip(weights.par_chunks(TARGET_TILE_SIZE))
                        .for_each(|((o_c, i_c), w_c)| {
                            for k in 0..o_c.len() {
                                o_c[k] = eval_cubic_qm_stencil(src, &i_c[k], &w_c[k]);
                            }
                        });
                } else {
                    for j in 0..self.n_targets {
                        out[j] = eval_cubic_qm_stencil(src, &indices[j], &weights[j]);
                    }
                }
            }
            RegularPlanKernel::UnstructuredWeno { points } => {
                if parallelize_inner && should_parallelize(self.n_targets) {
                    out.par_chunks_mut(TARGET_TILE_SIZE)
                        .zip(points.par_chunks(TARGET_TILE_SIZE))
                        .for_each(|(o_c, p_c)| {
                            for k in 0..o_c.len() {
                                o_c[k] = eval_unstructured_weno_point(src, &p_c[k]);
                            }
                        });
                } else {
                    for j in 0..self.n_targets {
                        out[j] = eval_unstructured_weno_point(src, &points[j]);
                    }
                }
            }
        }
    }

    /// Interpolate a single 1D field (`len == source_grid.npoints`) into `n_targets` values.
    pub fn apply_single<T: FullposFloat>(&self, values: &[T]) -> Result<Vec<T>> {
        self.source_grid.validate_field_len(values.len())?;
        let mut out = vec![T::ZERO; self.n_targets];
        self.apply_field_into(values, &mut out, true);
        Ok(out)
    }

    /// Interpolate a batch of `nfields` contiguous fields (`nfields * nsrc`) into `nfields * n_targets`.
    ///
    /// Both Fortran-ordered point-major `(nsrc, nfields)` and C-ordered field-major `(nfields, nsrc)`
    /// share the exact same contiguous flat layout (`field f` at `f * nsrc .. (f + 1) * nsrc`)!
    fn apply_contiguous_batch<T: FullposFloat>(&self, values: &[T], nfields: usize) -> Result<Vec<T>> {
        if nfields == 0 {
            return Err(FullposError::InvalidArgument(
                "values must contain at least one field".to_string(),
            ));
        }
        let nsrc = self.source_grid.npoints;
        let expected_len = nsrc.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("batch input size overflows usize".to_string())
        })?;
        if values.len() != expected_len {
            return Err(FullposError::dim_mismatch(
                format!("{expected_len} elements ({nfields} fields x {nsrc} points)"),
                format!("{} elements", values.len()),
            ));
        }
        let out_len = self.n_targets.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("batch output size overflows usize".to_string())
        })?;
        let mut out = vec![T::ZERO; out_len];
        if self.n_targets == 0 {
            return Ok(out);
        }

        let total_work = out_len;
        let n_threads = rayon::current_num_threads();
        if nfields > 1 && should_parallelize(total_work) {
            if nfields >= n_threads || self.n_targets < PAR_WORK_THRESHOLD {
                // Parallelize across fields (optimal for 137 vertical levels: zero false sharing!)
                out.par_chunks_mut(self.n_targets)
                    .zip(values.par_chunks(nsrc))
                    .for_each(|(out_f, src_f)| {
                        self.apply_field_into(src_f, out_f, false);
                    });
            } else {
                // Few large fields (e.g. 2 fields x 1.84M targets): parallelize inner rows/tiles too!
                out.par_chunks_mut(self.n_targets)
                    .zip(values.par_chunks(nsrc))
                    .for_each(|(out_f, src_f)| {
                        self.apply_field_into(src_f, out_f, true);
                    });
            }
        } else {
            for (out_f, src_f) in out.chunks_mut(self.n_targets).zip(values.chunks(nsrc)) {
                self.apply_field_into(src_f, out_f, nfields == 1);
            }
        }

        Ok(out)
    }

    /// Interpolate a point-major batch `(nsrc, nfields)` (Fortran layout) into `(ntarget, nfields)`.
    pub fn apply_batch<T: FullposFloat>(&self, values: &[T], nfields: usize) -> Result<Vec<T>> {
        self.apply_contiguous_batch(values, nfields)
    }

    /// Interpolate a C-contiguous field-major batch `(nfields, nsrc)` into `(nfields, ntarget)`
    /// without transposing into Fortran layout.
    pub fn apply_batch_field_major<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
    ) -> Result<Vec<T>> {
        self.apply_contiguous_batch(values, nfields)
    }
}

#[inline]
fn eval_bilinear_stencil<T: FullposFloat>(src: &[T], idx: &[u32; 4], w: &[f64; 4]) -> T {
    if w[0] == 1.0 && w[1] == 0.0 && w[2] == 0.0 && w[3] == 0.0 {
        return src[idx[0] as usize];
    }
    let sum = w[0] * src[idx[0] as usize].to_f64()
        + w[1] * src[idx[1] as usize].to_f64()
        + w[2] * src[idx[2] as usize].to_f64()
        + w[3] * src[idx[3] as usize].to_f64();
    T::from_f64(sum)
}

#[inline]
fn eval_quadratic12_stencil<T: FullposFloat>(
    src: &[T],
    idx: &[u32; 12],
    w: &[f64; 12],
    monotonic: bool,
) -> T {
    if w[0] == 1.0 && idx[0] == idx[1] && idx[0] == idx[2] && idx[0] == idx[3] {
        return src[idx[0] as usize];
    }
    let v0 = src[idx[0] as usize];
    let v1 = src[idx[1] as usize];
    let v2 = src[idx[2] as usize];
    let v3 = src[idx[3] as usize];
    let v4 = src[idx[4] as usize];
    let v5 = src[idx[5] as usize];
    let v6 = src[idx[6] as usize];
    let v7 = src[idx[7] as usize];
    let v8 = src[idx[8] as usize];
    let v9 = src[idx[9] as usize];
    let v10 = src[idx[10] as usize];
    let v11 = src[idx[11] as usize];

    let sum = w[0] * v0.to_f64()
        + w[1] * v1.to_f64()
        + w[2] * v2.to_f64()
        + w[3] * v3.to_f64()
        + w[4] * v4.to_f64()
        + w[5] * v5.to_f64()
        + w[6] * v6.to_f64()
        + w[7] * v7.to_f64()
        + w[8] * v8.to_f64()
        + w[9] * v9.to_f64()
        + w[10] * v10.to_f64()
        + w[11] * v11.to_f64();

    let mut out_val = T::from_f64(sum);
    if monotonic {
        out_val = clamp_fpint12_mono(
            out_val,
            [v0, v1, v2, v3],
            [v4, v5, v6, v7, v8, v9, v10, v11],
            w,
        );
    }
    out_val
}

/// Exact OpenIFS `FPINT12` `LDMONO` clamp (`fpint12.F90` lines 163-208 & 292-324).
///
/// The 12-point stencil weights `w` from `SUHOW1`/`SUHOW2` are always computed in `f64`
/// (even when interpolating `f32` fields), so the non-trivial weight threshold must use
/// `10 * f64::EPSILON` rather than `10 * T::EPSILON` (using `10 * f32::EPSILON ≈ 1.19e-6`
/// erroneously drops valid near-boundary core weights `w ~ 1e-8..1e-7` and mis-clamps `f32`
/// values near `0°`/`360°`).
#[inline]
pub(crate) fn clamp_fpint12_mono<T: FullposFloat>(
    val: T,
    core: [T; 4],
    outer: [T; 8],
    w: &[f64; 12],
) -> T {
    const ZE: f64 = f64::EPSILON * 10.0;
    let mut init = false;
    let mut zmn = val;
    let mut zmx = val;
    for k in 0..4 {
        if w[k] >= ZE {
            let vk = core[k];
            if !init {
                zmn = vk;
                zmx = vk;
                init = true;
            } else {
                zmn = zmn.min_val(vk);
                zmx = zmx.max_val(vk);
            }
        }
    }
    if !init {
        for k in 0..8 {
            if w[k + 4] >= ZE {
                let vk = outer[k];
                if !init {
                    zmn = vk;
                    zmx = vk;
                    init = true;
                } else {
                    zmn = zmn.min_val(vk);
                    zmx = zmx.max_val(vk);
                }
            }
        }
    }
    if init {
        zmx.min_val(zmn.max_val(val))
    } else {
        val
    }
}

#[inline]
fn eval_cubic_qm_stencil<T: FullposFloat>(src: &[T], idx: &[u32; 16], w: &[f64; 16]) -> T {
    let mut sum = 0.0_f64;
    for k in 0..16 {
        sum += w[k] * src[idx[k] as usize].to_f64();
    }
    // OpenIFS LAQMLIMITER (Bermejo & Staniforth MWR 1992): clamp to the 4 inner cell corners
    // (row 1 cols 1..2 -> slots 5, 6; row 2 cols 1..2 -> slots 9, 10)
    let f11 = src[idx[5] as usize].to_f64();
    let f21 = src[idx[6] as usize].to_f64();
    let f12 = src[idx[9] as usize].to_f64();
    let f22 = src[idx[10] as usize].to_f64();
    let zmin = f11.min(f21).min(f12).min(f22);
    let zmax = f11.max(f21).max(f12).max(f22);
    T::from_f64(sum.clamp(zmin, zmax))
}

/// Inner hot loop for one target latitude row in separable 16-point `CubicQm` (`LAQMLIMITER`) mode.
#[inline]
fn eval_separable_cubic_qm_row<T: FullposFloat>(
    src: &[T],
    row: &SeparableLatRow,
    ring_tables: &[RingLonTable],
    out_row: &mut [T],
) {
    let n0 = row.src_n[0];
    let n1 = row.src_n[1];
    let n2 = row.src_n[2];
    let n3 = row.src_n[3];
    let s0 = &src[row.src_off[0]..row.src_off[0] + n0];
    let s1 = &src[row.src_off[1]..row.src_off[1] + n1];
    let s2 = &src[row.src_off[2]..row.src_off[2] + n2];
    let s3 = &src[row.src_off[3]..row.src_off[3] + n3];

    let t0 = &ring_tables[row.ring_idx[0] as usize];
    let t1 = &ring_tables[row.ring_idx[1] as usize];
    let t2 = &ring_tables[row.ring_idx[2] as usize];
    let t3 = &ring_tables[row.ring_idx[3] as usize];

    let wy0 = row.zwy[0];
    let wy1 = row.zwy[1];
    let wy2 = row.zwy[2];
    let wy3 = row.zwy[3];

    for (tx, out_val) in out_row.iter_mut().enumerate() {
        let c0 = t0.col_base[tx] as usize;
        let wx0 = cubic_lagrange_uniform_weights(t0.zdlo[tx]);
        let z0 = wx0[0] * s0[wrap_prev(c0, n0)].to_f64()
            + wx0[1] * s0[c0].to_f64()
            + wx0[2] * s0[wrap_next(c0, n0)].to_f64()
            + wx0[3] * s0[wrap_plus2(c0, n0)].to_f64();

        let c1 = t1.col_base[tx] as usize;
        let wx1 = cubic_lagrange_uniform_weights(t1.zdlo[tx]);
        let f11 = s1[c1].to_f64();
        let f21 = s1[wrap_next(c1, n1)].to_f64();
        let z1 = wx1[0] * s1[wrap_prev(c1, n1)].to_f64()
            + wx1[1] * f11
            + wx1[2] * f21
            + wx1[3] * s1[wrap_plus2(c1, n1)].to_f64();

        let c2 = t2.col_base[tx] as usize;
        let wx2 = cubic_lagrange_uniform_weights(t2.zdlo[tx]);
        let f12 = s2[c2].to_f64();
        let f22 = s2[wrap_next(c2, n2)].to_f64();
        let z2 = wx2[0] * s2[wrap_prev(c2, n2)].to_f64()
            + wx2[1] * f12
            + wx2[2] * f22
            + wx2[3] * s2[wrap_plus2(c2, n2)].to_f64();

        let c3 = t3.col_base[tx] as usize;
        let wx3 = cubic_lagrange_uniform_weights(t3.zdlo[tx]);
        let z3 = wx3[0] * s3[wrap_prev(c3, n3)].to_f64()
            + wx3[1] * s3[c3].to_f64()
            + wx3[2] * s3[wrap_next(c3, n3)].to_f64()
            + wx3[3] * s3[wrap_plus2(c3, n3)].to_f64();

        let z_cubic = wy0 * z0 + wy1 * z1 + wy2 * z2 + wy3 * z3;
        let zmin = f11.min(f21).min(f12).min(f22);
        let zmax = f11.max(f21).max(f12).max(f22);
        *out_val = T::from_f64(z_cubic.clamp(zmin, zmax));
    }
}

#[inline]
fn gather_6_periodic<T: FullposFloat>(ring: &[T], c: usize, n: usize) -> [f64; 6] {
    let i1 = wrap_prev(c, n);
    let i0 = wrap_prev(i1, n);
    let i2 = c;
    let i3 = wrap_next(c, n);
    let i4 = wrap_next(i3, n);
    let i5 = wrap_next(i4, n);
    [
        ring[i0].to_f64(),
        ring[i1].to_f64(),
        ring[i2].to_f64(),
        ring[i3].to_f64(),
        ring[i4].to_f64(),
        ring[i5].to_f64(),
    ]
}

/// Inner hot loop for one target latitude row in separable 2D tensor-product `LAITRI_WENO` mode.
#[inline]
fn eval_separable_weno_row<T: FullposFloat>(
    src: &[T],
    row: &SeparableWenoLatRow,
    ring_tables: &[RingLonTable],
    out_row: &mut [T],
) {
    let s: [&[T]; 6] = [
        &src[row.src_off[0]..row.src_off[0] + row.src_n[0]],
        &src[row.src_off[1]..row.src_off[1] + row.src_n[1]],
        &src[row.src_off[2]..row.src_off[2] + row.src_n[2]],
        &src[row.src_off[3]..row.src_off[3] + row.src_n[3]],
        &src[row.src_off[4]..row.src_off[4] + row.src_n[4]],
        &src[row.src_off[5]..row.src_off[5] + row.src_n[5]],
    ];
    let t: [&RingLonTable; 6] = [
        &ring_tables[row.ring_idx[0] as usize],
        &ring_tables[row.ring_idx[1] as usize],
        &ring_tables[row.ring_idx[2] as usize],
        &ring_tables[row.ring_idx[3] as usize],
        &ring_tables[row.ring_idx[4] as usize],
        &ring_tables[row.ring_idx[5] as usize],
    ];

    for (tx, out_val) in out_row.iter_mut().enumerate() {
        let mut z_lat = [0.0_f64; 6];
        for m in 0..6 {
            let u = gather_6_periodic(s[m], t[m].col_base[tx] as usize, row.src_n[m]);
            z_lat[m] = eval_weno_1d_uniform(u, t[m].zdlo[tx]);
        }
        let val = eval_weno_1d_nonuniform(z_lat, &row.w_sub, &row.pcw);
        *out_val = T::from_f64(val);
    }
}

#[inline]
fn eval_unstructured_weno_point<T: FullposFloat>(src: &[T], pt: &UnstructuredWenoPoint) -> T {
    let mut z_lat = [0.0_f64; 6];
    for m in 0..6 {
        let off = pt.src_off[m] as usize;
        let n = pt.src_n[m] as usize;
        let ring = &src[off..off + n];
        let u = gather_6_periodic(ring, pt.col_base[m] as usize, n);
        z_lat[m] = eval_weno_1d_uniform(u, pt.zdlo[m]);
    }
    T::from_f64(eval_weno_1d_nonuniform(z_lat, &pt.w_sub, &pt.pcw))
}

#[inline]
pub(crate) fn wrap_next(c: usize, n: usize) -> usize {
    let next = c + 1;
    if next < n {
        next
    } else {
        0
    }
}

#[inline]
pub(crate) fn wrap_prev(c: usize, n: usize) -> usize {
    if c == 0 {
        n - 1
    } else {
        c - 1
    }
}

#[inline]
pub(crate) fn wrap_plus2(c: usize, n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        let p2 = c + 2;
        if p2 < n {
            p2
        } else {
            p2 - n
        }
    }
}

/// Inner hot loop for one target latitude row in separable bilinear (`FPINT4`) mode.
#[inline]
fn eval_separable_bilinear_row<T: FullposFloat>(
    src: &[T],
    row: &SeparableLatRow,
    ring_tables: &[RingLonTable],
    out_row: &mut [T],
) {
    let n1 = row.src_n[1];
    let s1 = &src[row.src_off[1]..row.src_off[1] + n1];
    let t1 = &ring_tables[row.ring_idx[1] as usize];

    let n2 = row.src_n[2];
    let s2 = &src[row.src_off[2]..row.src_off[2] + n2];
    let t2 = &ring_tables[row.ring_idx[2] as usize];
    let zcy = row.zwy[1];
    let zwy = row.zwy[2];

    for (tx, out_val) in out_row.iter_mut().enumerate() {
        let c1 = t1.col_base[tx] as usize;
        let d1 = t1.zdlo[tx];
        let c2 = t2.col_base[tx] as usize;
        let d2 = t2.zdlo[tx];

        let w1 = (1.0 - d1) * zcy;
        let w2 = d1 * zcy;
        let w3 = (1.0 - d2) * zwy;
        let w4 = d2 * zwy;

        let v1 = s1[c1].to_f64();
        let v2 = s1[wrap_next(c1, n1)].to_f64();
        let v3 = s2[c2].to_f64();
        let v4 = s2[wrap_next(c2, n2)].to_f64();

        *out_val = T::from_f64(w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
    }
}

/// Inner hot loop for one target latitude row in separable 12-point (`FPINT12`) mode.
///
/// Matches `suhow2.F90` + `fpint12.F90` arithmetic order bit-accurately while streaming
/// purely from L2-resident ring tables (`~4 MB` total for `N320 -> F480`).
#[inline]
fn eval_separable_quadratic12_row<T: FullposFloat>(
    src: &[T],
    row: &SeparableLatRow,
    ring_tables: &[RingLonTable],
    monotonic: bool,
    out_row: &mut [T],
) {
    let n0 = row.src_n[0];
    let n1 = row.src_n[1];
    let n2 = row.src_n[2];
    let n3 = row.src_n[3];
    let s0 = &src[row.src_off[0]..row.src_off[0] + n0];
    let s1 = &src[row.src_off[1]..row.src_off[1] + n1];
    let s2 = &src[row.src_off[2]..row.src_off[2] + n2];
    let s3 = &src[row.src_off[3]..row.src_off[3] + n3];

    let t0 = &ring_tables[row.ring_idx[0] as usize];
    let t1 = &ring_tables[row.ring_idx[1] as usize];
    let t2 = &ring_tables[row.ring_idx[2] as usize];
    let t3 = &ring_tables[row.ring_idx[3] as usize];

    let zwy0 = row.zwy[0];
    let zwy1 = row.zwy[1];
    let zwy2 = row.zwy[2];
    let zwy3 = row.zwy[3];

    for (tx, out_val) in out_row.iter_mut().enumerate() {
        let c0 = t0.col_base[tx] as usize;
        let d0 = t0.zdlo[tx];
        let c1 = t1.col_base[tx] as usize;
        let d1 = t1.zdlo[tx];
        let c2 = t2.col_base[tx] as usize;
        let d2 = t2.zdlo[tx];
        let c3 = t3.col_base[tx] as usize;
        let d3 = t3.zdlo[tx];

        // Exact SUHOW2 x-Lagrange weights
        let zwxn3 = ((1.0 + d1) * d1 * (d1 - 1.0)) / 6.0;
        let zwxn2 = -((1.0 + d1) * d1 * (d1 - 2.0)) / 2.0;
        let zwxn1 = ((1.0 + d1) * (d1 - 1.0) * (d1 - 2.0)) / 2.0;
        let zwxn0 = 1.0 - zwxn1 - zwxn2 - zwxn3;

        let zwxs3 = ((1.0 + d2) * d2 * (d2 - 1.0)) / 6.0;
        let zwxs2 = -((1.0 + d2) * d2 * (d2 - 2.0)) / 2.0;
        let zwxs1 = ((1.0 + d2) * (d2 - 1.0) * (d2 - 2.0)) / 2.0;
        let zwxs0 = 1.0 - zwxs1 - zwxs2 - zwxs3;

        let w = [
            zwxn1 * zwy1,
            zwxn2 * zwy1,
            zwxs1 * zwy2,
            zwxs2 * zwy2,
            (1.0 - d0) * zwy0,
            d0 * zwy0,
            zwxn0 * zwy1,
            zwxn3 * zwy1,
            zwxs0 * zwy2,
            zwxs3 * zwy2,
            (1.0 - d3) * zwy3,
            d3 * zwy3,
        ];

        let v1 = s1[c1];
        let v2 = s1[wrap_next(c1, n1)];
        let v3 = s2[c2];
        let v4 = s2[wrap_next(c2, n2)];
        let v5 = s0[c0];
        let v6 = s0[wrap_next(c0, n0)];
        let v7 = s1[wrap_prev(c1, n1)];
        let v8 = s1[wrap_plus2(c1, n1)];
        let v9 = s2[wrap_prev(c2, n2)];
        let v10 = s2[wrap_plus2(c2, n2)];
        let v11 = s3[c3];
        let v12 = s3[wrap_next(c3, n3)];

        let sum = w[0] * v1.to_f64()
            + w[1] * v2.to_f64()
            + w[2] * v3.to_f64()
            + w[3] * v4.to_f64()
            + w[4] * v5.to_f64()
            + w[5] * v6.to_f64()
            + w[6] * v7.to_f64()
            + w[7] * v8.to_f64()
            + w[8] * v9.to_f64()
            + w[9] * v10.to_f64()
            + w[10] * v11.to_f64()
            + w[11] * v12.to_f64();

        let mut val = T::from_f64(sum);
        if monotonic {
            val = clamp_fpint12_mono(
                val,
                [v1, v2, v3, v4],
                [v5, v6, v7, v8, v9, v10, v11, v12],
                &w,
            );
        }
        *out_val = val;
    }
}

/// Per-target-latitude row descriptor for separable halo interpolation (`SUHOX1` + `FPNEAR`/`FPAVG`).
#[derive(Debug, Clone)]
struct SeparableHaloLatRow {
    /// Source row flat offset for each `slot in 0..2*kslwide`.
    src_off: Vec<usize>,
    /// Source ring length `nloen` for each `slot in 0..2*kslwide`.
    src_n: Vec<usize>,
    /// Index into `lon_tables` for each `slot in 0..2*kslwide`.
    lon_table_idx: Vec<u32>,
}

/// Internal storage backend for [`HaloHorizontalPlan`].
#[derive(Debug, Clone)]
enum HaloPlanKernel {
    /// Compact separable mesh halo plan (`~1.5 MB` for `N320 -> F480`).
    Separable {
        n_tlon: usize,
        rows: Vec<SeparableHaloLatRow>,
        lon_tables: Vec<Vec<u32>>,
        /// Precomputed `(jla, dlon)` traversal sequence:
        /// - For `Nearest`: exact `FPNEAR` concentric clockwise spiral.
        /// - For `Average`: row-major `(jla, dlon)`.
        offsets: Vec<(usize, isize)>,
    },
    /// General unstructured / scattered / reduced-target halo plan storing compact `u32` indices.
    Unstructured {
        stencil_len: usize,
        /// Flat 0-based source indices in traversal order (`FPNEAR` spiral or `FPAVG` row-major).
        stencils: Vec<u32>,
    },
}

/// Precomputed halo interpolation plan for nearest/average kernels (`SUHOX1` + `FPNEAR`/`FPAVG`).
#[derive(Debug, Clone)]
pub struct HaloHorizontalPlan {
    /// Source row-packed grid geometry.
    pub source_grid: SourceRowGrid,
    /// Target point count.
    pub n_targets: usize,
    /// Halo interpolation method (`Nearest` or `Average`).
    pub method: InterpolationMethod,
    /// Halo half-width (`KSLWIDE`).
    pub kslwide: usize,
    /// Compact halo execution table.
    kernel: HaloPlanKernel,
}

impl HaloHorizontalPlan {
    /// Build a [`HaloHorizontalPlan`] from a [`GaussianGridSpec`] and target coordinates (radians).
    pub fn build(
        source_spec: GaussianGridSpec,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
    ) -> Result<Self> {
        Self::build_for_grid(
            SourceRowGrid::from(source_spec),
            source_lats,
            target_lats,
            target_lons,
            method,
            kslwide,
        )
    }

    /// Build a [`HaloHorizontalPlan`] from any [`SourceRowGrid`] (including odd-`nlat` lat-lon grids).
    pub fn build_for_grid(
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
    ) -> Result<Self> {
        let separable = detect_separable_mesh(target_lats, target_lons);
        Self::build_for_grid_with_hint(
            source_grid,
            source_lats,
            target_lats,
            target_lons,
            method,
            kslwide,
            separable,
        )
    }

    fn build_for_grid_with_hint(
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
        separable: Option<(usize, usize)>,
    ) -> Result<Self> {
        if !matches!(
            method,
            InterpolationMethod::Nearest | InterpolationMethod::Average
        ) {
            return Err(FullposError::InvalidArgument(
                "HaloHorizontalPlan requires Nearest or Average method".to_string(),
            ));
        }
        if kslwide == 0 {
            return Err(FullposError::InvalidArgument(
                "kslwide must be positive".to_string(),
            ));
        }
        if source_lats.len() != source_grid.nlat {
            return Err(FullposError::dim_mismatch(
                format!("{} source latitudes", source_grid.nlat),
                format!("{} source latitudes", source_lats.len()),
            ));
        }
        if target_lats.len() != target_lons.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} target latitudes", target_lats.len()),
                format!("{} target longitudes", target_lons.len()),
            ));
        }
        if source_grid.npoints > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "source grid exceeds u32::MAX points".to_string(),
            ));
        }

        let n_targets = target_lats.len();
        let width = 2 * kslwide;
        let islw = kslwide as isize;
        let p4jp = (source_grid.nlat as f64) / core::f64::consts::PI;
        let zlsdepi: Vec<f64> = source_grid
            .nloen
            .iter()
            .map(|&n| (n as f64) / TWO_PI)
            .collect();

        let offsets: Vec<(usize, isize)> = match method {
            InterpolationMethod::Nearest => fpnear_spiral_coords(kslwide)
                .into_iter()
                .map(|(jla, jlo)| (jla, (jlo as isize + 1) - islw))
                .collect(),
            InterpolationMethod::Average => {
                let mut v = Vec::with_capacity(width * width);
                for jla in 0..width {
                    for jlo in 0..width {
                        v.push((jla, (jlo as isize + 1) - islw));
                    }
                }
                v
            }
            _ => unreachable!(),
        };

        let kernel = if let Some((n_tlat, n_tlon)) = separable {
            let norm_lons: Vec<f64> = target_lons[..n_tlon]
                .iter()
                .map(|&l| normalize_lon_rad(l))
                .collect();
            let mut lon_map: HashMap<(usize, usize), u32> = HashMap::new();
            let mut lon_keys: Vec<(usize, usize)> = Vec::new();
            let mut rows = Vec::with_capacity(n_tlat);

            let mut get_lon_idx = |zls_n: usize, row_n: usize| -> u32 {
                if let Some(&idx) = lon_map.get(&(zls_n, row_n)) {
                    idx
                } else {
                    let idx = lon_keys.len() as u32;
                    lon_map.insert((zls_n, row_n), idx);
                    lon_keys.push((zls_n, row_n));
                    idx
                }
            };

            let nlat_i = source_grid.nlat as isize;
            for ty in 0..n_tlat {
                let plat = target_lats[ty * n_tlon];
                let izlat_raw = (p4jp * (core::f64::consts::FRAC_PI_2 - plat) + 0.75) as isize;
                let izlat = izlat_raw.clamp(1, nlat_i);
                let diff = source_lats[(izlat - 1) as usize] - plat;
                let sign_term = if diff >= 0.0 { 0.5_f64 } else { -0.5_f64 };
                let nint_term = (sign_term - 1.5_f64).round() as isize;
                let ila = izlat + nint_term;
                let kla = ila + 1;

                let mut src_off = Vec::with_capacity(width);
                let mut src_n = Vec::with_capacity(width);
                let mut lon_table_idx = Vec::with_capacity(width);
                for slot in 1..=width {
                    let slot_i = slot as isize;
                    // Clamp polar halo row index into 1..=nlat matching OpenIFS SLEXTPOL
                    // (KDGSA <= 0, KLOEN(0) = KLOEN(1)), avoiding the legacy _fpint_wrappers.F90
                    // kdgsa=1 out-of-bounds ZLSDEPI(0)/ZLSDEPI(-1) stack read UB.
                    let zls_row = (ila + (slot_i - islw)).clamp(1, nlat_i) as usize;
                    let row = (kla + (slot_i - islw)).clamp(1, nlat_i) as usize;
                    let row0 = row - 1;
                    let zls_n = source_grid.nloen[zls_row - 1];
                    let row_n = source_grid.nloen[row0];
                    src_off.push(source_grid.row_offsets[row0]);
                    src_n.push(row_n);
                    lon_table_idx.push(get_lon_idx(zls_n, row_n));
                }
                rows.push(SeparableHaloLatRow {
                    src_off,
                    src_n,
                    lon_table_idx,
                });
            }

            let lon_tables: Vec<Vec<u32>> = lon_keys
                .iter()
                .map(|&(zls_n, row_n)| {
                    let zls = (zls_n as f64) / TWO_PI;
                    let row_n_i = row_n as isize;
                    norm_lons
                        .iter()
                        .map(|&zloo| ((zloo * zls) as isize).rem_euclid(row_n_i) as u32)
                        .collect()
                })
                .collect();

            HaloPlanKernel::Separable {
                n_tlon,
                rows,
                lon_tables,
                offsets,
            }
        } else {
            let stencil_len = offsets.len();
            let mut stencils = vec![0_u32; n_targets * stencil_len];

            let fill_chunk = |base_j: usize, out_slice: &mut [u32]| {
                let mut pairs = vec![(0_usize, 0_usize); width];
                for (k, chunk) in out_slice.chunks_exact_mut(stencil_len).enumerate() {
                    let j = base_j + k;
                    compute_halo_point_rows(
                        &source_grid,
                        source_lats,
                        &zlsdepi,
                        target_lats[j],
                        target_lons[j],
                        p4jp,
                        kslwide,
                        &mut pairs,
                    );
                    for (ii, &(jla, dlon)) in offsets.iter().enumerate() {
                        let (row0, lon0) = pairs[jla];
                        let n = source_grid.nloen[row0] as isize;
                        let col = (lon0 as isize + dlon).rem_euclid(n) as usize;
                        chunk[ii] = (source_grid.row_offsets[row0] + col) as u32;
                    }
                }
            };

            if should_parallelize(n_targets) {
                let chunk_elems = TARGET_TILE_SIZE * stencil_len;
                stencils
                    .par_chunks_mut(chunk_elems)
                    .enumerate()
                    .for_each(|(c_idx, slice)| fill_chunk(c_idx * TARGET_TILE_SIZE, slice));
            } else {
                fill_chunk(0, &mut stencils);
            }

            HaloPlanKernel::Unstructured {
                stencil_len,
                stencils,
            }
        };

        Ok(Self {
            source_grid,
            n_targets,
            method,
            kslwide,
            kernel,
        })
    }

    fn apply_field_into<T: FullposFloat>(
        &self,
        src: &[T],
        out: &mut [T],
        pundef: T,
        parallelize_inner: bool,
    ) {
        debug_assert_eq!(src.len(), self.source_grid.npoints);
        debug_assert_eq!(out.len(), self.n_targets);
        if self.n_targets == 0 {
            return;
        }
        let pundef_f64 = pundef.to_f64();
        let method = self.method;

        match &self.kernel {
            HaloPlanKernel::Separable {
                n_tlon,
                rows,
                lon_tables,
                offsets,
            } => {
                let n_tlon = *n_tlon;
                let eval_row = |ty: usize, out_row: &mut [T]| {
                    let row = &rows[ty];
                    match method {
                        InterpolationMethod::Nearest => {
                            for (tx, out_val) in out_row.iter_mut().enumerate() {
                                let mut found = pundef;
                                for &(jla, dlon) in offsets {
                                    let n = row.src_n[jla] as isize;
                                    let lon0 =
                                        lon_tables[row.lon_table_idx[jla] as usize][tx] as isize;
                                    let col = (lon0 + dlon).rem_euclid(n) as usize;
                                    let v = src[row.src_off[jla] + col];
                                    if v.to_f64() != pundef_f64 {
                                        found = v;
                                        break;
                                    }
                                }
                                *out_val = found;
                            }
                        }
                        InterpolationMethod::Average => {
                            for (tx, out_val) in out_row.iter_mut().enumerate() {
                                let mut sum = 0.0_f64;
                                let mut cnt = 0_u32;
                                for &(jla, dlon) in offsets {
                                    let n = row.src_n[jla] as isize;
                                    let lon0 =
                                        lon_tables[row.lon_table_idx[jla] as usize][tx] as isize;
                                    let col = (lon0 + dlon).rem_euclid(n) as usize;
                                    let v = src[row.src_off[jla] + col].to_f64();
                                    if v != pundef_f64 {
                                        sum += v;
                                        cnt += 1;
                                    }
                                }
                                *out_val = if cnt > 0 {
                                    T::from_f64(sum / (cnt as f64))
                                } else {
                                    pundef
                                };
                            }
                        }
                        _ => unreachable!(),
                    }
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    out.par_chunks_mut(n_tlon)
                        .enumerate()
                        .for_each(|(ty, out_row)| eval_row(ty, out_row));
                } else {
                    for (ty, out_row) in out.chunks_mut(n_tlon).enumerate() {
                        eval_row(ty, out_row);
                    }
                }
            }
            HaloPlanKernel::Unstructured {
                stencil_len,
                stencils,
            } => {
                let slen = *stencil_len;
                let eval_chunk = |out_c: &mut [T], st_c: &[u32]| match method {
                    InterpolationMethod::Nearest => {
                        for (o, s) in out_c.iter_mut().zip(st_c.chunks_exact(slen)) {
                            let mut found = pundef;
                            for &idx in s {
                                let v = src[idx as usize];
                                if v.to_f64() != pundef_f64 {
                                    found = v;
                                    break;
                                }
                            }
                            *o = found;
                        }
                    }
                    InterpolationMethod::Average => {
                        for (o, s) in out_c.iter_mut().zip(st_c.chunks_exact(slen)) {
                            let mut sum = 0.0_f64;
                            let mut cnt = 0_u32;
                            for &idx in s {
                                let v = src[idx as usize].to_f64();
                                if v != pundef_f64 {
                                    sum += v;
                                    cnt += 1;
                                }
                            }
                            *o = if cnt > 0 {
                                T::from_f64(sum / (cnt as f64))
                            } else {
                                pundef
                            };
                        }
                    }
                    _ => unreachable!(),
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    out.par_chunks_mut(TARGET_TILE_SIZE)
                        .zip(stencils.par_chunks(TARGET_TILE_SIZE * slen))
                        .for_each(|(o_c, s_c)| eval_chunk(o_c, s_c));
                } else {
                    eval_chunk(out, stencils);
                }
            }
        }
    }

    /// Interpolate a single 1D field (`len == source_grid.npoints`) into `n_targets` values.
    pub fn apply_single<T: FullposFloat>(&self, values: &[T]) -> Result<Vec<T>> {
        self.source_grid.validate_field_len(values.len())?;
        let mut out = vec![T::ZERO; self.n_targets];
        let pundef = T::from_f64(DEFAULT_PUNDEF);
        self.apply_field_into(values, &mut out, pundef, true);
        Ok(out)
    }

    /// Interpolate a point-major batch `(nsrc, nfields)` (Fortran layout) into `(ntarget, nfields)`.
    pub fn apply_batch<T: FullposFloat>(&self, values: &[T], nfields: usize) -> Result<Vec<T>> {
        if nfields == 0 {
            return Err(FullposError::InvalidArgument(
                "values must contain at least one field".to_string(),
            ));
        }
        let nsrc = self.source_grid.npoints;
        let expected_len = nsrc.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("batch input size overflows usize".to_string())
        })?;
        if values.len() != expected_len {
            return Err(FullposError::dim_mismatch(
                format!("{expected_len} elements ({nfields} fields x {nsrc} points)"),
                format!("{} elements", values.len()),
            ));
        }
        let out_len = self.n_targets.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("batch output size overflows usize".to_string())
        })?;
        let mut out = vec![T::ZERO; out_len];
        if self.n_targets == 0 {
            return Ok(out);
        }
        let pundef = T::from_f64(DEFAULT_PUNDEF);
        if nfields > 1 && should_parallelize(out_len) {
            let par_inner = nfields < rayon::current_num_threads();
            out.par_chunks_mut(self.n_targets)
                .zip(values.par_chunks(nsrc))
                .for_each(|(out_f, src_f)| {
                    self.apply_field_into(src_f, out_f, pundef, par_inner);
                });
        } else {
            for (out_f, src_f) in out.chunks_mut(self.n_targets).zip(values.chunks(nsrc)) {
                self.apply_field_into(src_f, out_f, pundef, nfields == 1);
            }
        }
        Ok(out)
    }
}

#[derive(Debug)]
struct CachedRegularEntry {
    fingerprint: Fingerprint,
    nloen: Vec<usize>,
    source_lats_bits: Vec<u64>,
    target_key: CompactTargetKey,
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    polar_mode: PolarMode,
    last_used: u64,
    plan: Arc<RegularHorizontalPlan>,
}

#[derive(Debug)]
struct CachedHaloEntry {
    fingerprint: Fingerprint,
    nloen: Vec<usize>,
    source_lats_bits: Vec<u64>,
    target_key: CompactTargetKey,
    method: InterpolationMethod,
    kslwide: usize,
    last_used: u64,
    plan: Arc<HaloHorizontalPlan>,
}

#[derive(Debug, Default)]
struct CacheInner {
    clock: u64,
    regular: Vec<CachedRegularEntry>,
    halo: Vec<CachedHaloEntry>,
}

/// Thread-safe, zero-allocation-lookup, bounded-LRU plan cache for [`RegularHorizontalPlan`]
/// and [`HaloHorizontalPlan`].
#[derive(Debug, Default)]
pub struct HorizontalPlanCache {
    inner: Mutex<CacheInner>,
}

impl HorizontalPlanCache {
    /// Create an empty bounded LRU plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the current number of cached regular and halo plans `(regular_count, halo_count)`.
    pub fn counts(&self) -> (usize, usize) {
        match self.inner.lock() {
            Ok(guard) => (guard.regular.len(), guard.halo.len()),
            Err(_) => (0, 0),
        }
    }

    /// Retrieve a cached [`RegularHorizontalPlan`] or build and insert a new one (`GaussianGridSpec`).
    pub fn get_or_build_regular(
        &self,
        source_spec: GaussianGridSpec,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
    ) -> Result<Arc<RegularHorizontalPlan>> {
        self.get_or_build_regular_for_grid(
            SourceRowGrid::from(source_spec),
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
        )
    }

    /// Retrieve a cached [`RegularHorizontalPlan`] or build and insert a new one (`SourceRowGrid`).
    pub fn get_or_build_regular_for_grid(
        &self,
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
    ) -> Result<Arc<RegularHorizontalPlan>> {
        self.get_or_build_regular_for_grid_with_polar_mode(
            source_grid,
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
            PolarMode::Legacy,
        )
    }

    /// Retrieve a cached [`RegularHorizontalPlan`] or build and insert a new one with explicit [`PolarMode`].
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_build_regular_for_grid_with_polar_mode(
        &self,
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
    ) -> Result<Arc<RegularHorizontalPlan>> {
        let eff_polar_mode = match method {
            InterpolationMethod::CubicQm | InterpolationMethod::Weno => PolarMode::Slextpol,
            _ => polar_mode,
        };
        let fp = fingerprint_inputs(
            &source_grid.nloen,
            source_lats,
            target_lats,
            target_lons,
            (method as u64) | ((eff_polar_mode as u64) << 8),
            monotonic as u64,
        );

        // Zero-allocation cache lookup
        if let Ok(mut guard) = self.inner.lock() {
            let next_tick = guard.clock.wrapping_add(1);
            let mut hit: Option<Arc<RegularHorizontalPlan>> = None;
            for entry in &mut guard.regular {
                if entry.fingerprint == fp
                    && entry.method == method
                    && entry.monotonic == monotonic
                    && entry.polar_mode == eff_polar_mode
                    && entry.nloen == source_grid.nloen
                    && entry.source_lats_bits.len() == source_lats.len()
                    && entry
                        .source_lats_bits
                        .iter()
                        .zip(source_lats.iter())
                        .all(|(&b, v)| b == v.to_bits())
                    && entry.target_key.matches(target_lats, target_lons)
                {
                    entry.last_used = next_tick;
                    hit = Some(Arc::clone(&entry.plan));
                    break;
                }
            }
            if let Some(plan) = hit {
                guard.clock = next_tick;
                return Ok(plan);
            }
        }

        // Build outside the lock so concurrent builders don't block cache readers.
        let separable = detect_separable_mesh(target_lats, target_lons);
        let nloen_key = source_grid.nloen.clone();
        let plan = Arc::new(RegularHorizontalPlan::build_for_grid_with_hint(
            source_grid,
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
            eff_polar_mode,
            separable,
        )?);

        let entry = CachedRegularEntry {
            fingerprint: fp,
            nloen: nloen_key,
            source_lats_bits: source_lats.iter().map(|v| v.to_bits()).collect(),
            target_key: CompactTargetKey::from_slices(target_lats, target_lons, separable),
            method,
            monotonic,
            polar_mode: eff_polar_mode,
            last_used: 0,
            plan: Arc::clone(&plan),
        };

        if let Ok(mut guard) = self.inner.lock() {
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if let Some(existing) = guard.regular.iter_mut().find(|e| {
                e.fingerprint == fp
                    && e.method == method
                    && e.monotonic == monotonic
                    && e.polar_mode == eff_polar_mode
                    && e.nloen == entry.nloen
                    && e.source_lats_bits == entry.source_lats_bits
                    && e.target_key.matches(target_lats, target_lons)
            }) {
                existing.last_used = tick;
                return Ok(Arc::clone(&existing.plan));
            }
            if guard.regular.len() >= MAX_CACHED_PLANS {
                if let Some((evict_idx, _)) = guard
                    .regular
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.last_used)
                {
                    guard.regular.swap_remove(evict_idx);
                }
            }
            let mut entry = entry;
            entry.last_used = tick;
            guard.regular.push(entry);
        }

        Ok(plan)
    }

    /// Retrieve a cached [`HaloHorizontalPlan`] or build and insert a new one (`GaussianGridSpec`).
    pub fn get_or_build_halo(
        &self,
        source_spec: GaussianGridSpec,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
    ) -> Result<Arc<HaloHorizontalPlan>> {
        self.get_or_build_halo_for_grid(
            SourceRowGrid::from(source_spec),
            source_lats,
            target_lats,
            target_lons,
            method,
            kslwide,
        )
    }

    /// Retrieve a cached [`HaloHorizontalPlan`] or build and insert a new one (`SourceRowGrid`).
    pub fn get_or_build_halo_for_grid(
        &self,
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
    ) -> Result<Arc<HaloHorizontalPlan>> {
        let fp = fingerprint_inputs(
            &source_grid.nloen,
            source_lats,
            target_lats,
            target_lons,
            (method as u64) | 0x100,
            kslwide as u64,
        );

        if let Ok(mut guard) = self.inner.lock() {
            let next_tick = guard.clock.wrapping_add(1);
            let mut hit: Option<Arc<HaloHorizontalPlan>> = None;
            for entry in &mut guard.halo {
                if entry.fingerprint == fp
                    && entry.method == method
                    && entry.kslwide == kslwide
                    && entry.nloen == source_grid.nloen
                    && entry.source_lats_bits.len() == source_lats.len()
                    && entry
                        .source_lats_bits
                        .iter()
                        .zip(source_lats.iter())
                        .all(|(&b, v)| b == v.to_bits())
                    && entry.target_key.matches(target_lats, target_lons)
                {
                    entry.last_used = next_tick;
                    hit = Some(Arc::clone(&entry.plan));
                    break;
                }
            }
            if let Some(plan) = hit {
                guard.clock = next_tick;
                return Ok(plan);
            }
        }

        let separable = detect_separable_mesh(target_lats, target_lons);
        let nloen_key = source_grid.nloen.clone();
        let plan = Arc::new(HaloHorizontalPlan::build_for_grid_with_hint(
            source_grid,
            source_lats,
            target_lats,
            target_lons,
            method,
            kslwide,
            separable,
        )?);

        let entry = CachedHaloEntry {
            fingerprint: fp,
            nloen: nloen_key,
            source_lats_bits: source_lats.iter().map(|v| v.to_bits()).collect(),
            target_key: CompactTargetKey::from_slices(target_lats, target_lons, separable),
            method,
            kslwide,
            last_used: 0,
            plan: Arc::clone(&plan),
        };

        if let Ok(mut guard) = self.inner.lock() {
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if let Some(existing) = guard.halo.iter_mut().find(|e| {
                e.fingerprint == fp
                    && e.method == method
                    && e.kslwide == kslwide
                    && e.nloen == entry.nloen
                    && e.source_lats_bits == entry.source_lats_bits
                    && e.target_key.matches(target_lats, target_lons)
            }) {
                existing.last_used = tick;
                return Ok(Arc::clone(&existing.plan));
            }
            if guard.halo.len() >= MAX_CACHED_PLANS {
                if let Some((evict_idx, _)) = guard
                    .halo
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.last_used)
                {
                    guard.halo.swap_remove(evict_idx);
                }
            }
            let mut entry = entry;
            entry.last_used = tick;
            guard.halo.push(entry);
        }

        Ok(plan)
    }

    /// Evict all cached horizontal plans.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.regular.clear();
            guard.halo.clear();
        }
    }
}

static GLOBAL_HORIZONTAL_CACHE: OnceLock<HorizontalPlanCache> = OnceLock::new();

/// Access the process-wide [`HorizontalPlanCache`].
pub fn global_horizontal_cache() -> &'static HorizontalPlanCache {
    GLOBAL_HORIZONTAL_CACHE.get_or_init(HorizontalPlanCache::new)
}

/// Clear all cached horizontal interpolation plans (regular, halo, and masked).
pub fn clear_caches() {
    if let Some(cache) = GLOBAL_HORIZONTAL_CACHE.get() {
        cache.clear();
    }
    crate::masked::clear_masked_caches();
}

/// High-level single-field regular horizontal interpolation (`SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12`).
pub fn horizontal_regular_kernel<T: FullposFloat>(
    values: &[T],
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
) -> Result<Vec<T>> {
    horizontal_regular_kernel_for_grid(
        values,
        SourceRowGrid::from(source_spec),
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
    )
}

/// High-level single-field regular horizontal interpolation for any [`SourceRowGrid`].
pub fn horizontal_regular_kernel_for_grid<T: FullposFloat>(
    values: &[T],
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
) -> Result<Vec<T>> {
    horizontal_regular_kernel_for_grid_with_polar_mode(
        values,
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        PolarMode::Legacy,
    )
}

/// High-level single-field regular/high-order horizontal interpolation with explicit [`PolarMode`].
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_for_grid_with_polar_mode<T: FullposFloat>(
    values: &[T],
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    polar_mode: PolarMode,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_regular_for_grid_with_polar_mode(
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        polar_mode,
    )?;
    plan.apply_single(values)
}

/// High-level point-major batch regular horizontal interpolation `(nsrc, nfields) -> (ntarget, nfields)`.
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
) -> Result<Vec<T>> {
    horizontal_regular_kernel_batch_for_grid(
        values,
        nfields,
        SourceRowGrid::from(source_spec),
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
    )
}

/// High-level point-major batch regular horizontal interpolation for any [`SourceRowGrid`].
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch_for_grid<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
) -> Result<Vec<T>> {
    horizontal_regular_kernel_batch_for_grid_with_polar_mode(
        values,
        nfields,
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        PolarMode::Legacy,
    )
}

/// High-level point-major batch regular/high-order horizontal interpolation with explicit [`PolarMode`].
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch_for_grid_with_polar_mode<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    polar_mode: PolarMode,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_regular_for_grid_with_polar_mode(
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        polar_mode,
    )?;
    plan.apply_batch(values, nfields)
}

/// High-level C-contiguous field-major batch regular horizontal interpolation `(nfields, nsrc) -> (nfields, ntarget)`.
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch_field_major<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
) -> Result<Vec<T>> {
    horizontal_regular_kernel_batch_field_major_for_grid(
        values,
        nfields,
        SourceRowGrid::from(source_spec),
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
    )
}

/// High-level C-contiguous field-major batch regular horizontal interpolation for any [`SourceRowGrid`].
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch_field_major_for_grid<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
) -> Result<Vec<T>> {
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode(
        values,
        nfields,
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        PolarMode::Legacy,
    )
}

/// High-level C-contiguous field-major batch regular/high-order horizontal interpolation with explicit [`PolarMode`].
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    polar_mode: PolarMode,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_regular_for_grid_with_polar_mode(
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        polar_mode,
    )?;
    plan.apply_batch_field_major(values, nfields)
}

/// High-level single-field halo horizontal interpolation (`SUHOX1` + `FPNEAR`/`FPAVG`).
pub fn horizontal_halo_kernel<T: FullposFloat>(
    values: &[T],
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    kslwide: usize,
) -> Result<Vec<T>> {
    horizontal_halo_kernel_for_grid(
        values,
        SourceRowGrid::from(source_spec),
        source_lats,
        target_lats,
        target_lons,
        method,
        kslwide,
    )
}

/// High-level single-field halo horizontal interpolation for any [`SourceRowGrid`].
pub fn horizontal_halo_kernel_for_grid<T: FullposFloat>(
    values: &[T],
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    kslwide: usize,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_halo_for_grid(
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        kslwide,
    )?;
    plan.apply_single(values)
}

/// High-level point-major batch halo horizontal interpolation `(nsrc, nfields) -> (ntarget, nfields)`.
#[allow(clippy::too_many_arguments)]
pub fn horizontal_halo_kernel_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_spec: GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    kslwide: usize,
) -> Result<Vec<T>> {
    horizontal_halo_kernel_batch_for_grid(
        values,
        nfields,
        SourceRowGrid::from(source_spec),
        source_lats,
        target_lats,
        target_lons,
        method,
        kslwide,
    )
}

/// High-level point-major batch halo horizontal interpolation for any [`SourceRowGrid`].
#[allow(clippy::too_many_arguments)]
pub fn horizontal_halo_kernel_batch_for_grid<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    kslwide: usize,
) -> Result<Vec<T>> {
    let plan = global_horizontal_cache().get_or_build_halo_for_grid(
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        kslwide,
    )?;
    plan.apply_batch(values, nfields)
}

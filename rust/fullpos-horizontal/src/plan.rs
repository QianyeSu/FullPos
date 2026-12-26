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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use fullpos_core::{
    runtime_config, FullposError, FullposFloat, GaussianGridSpec, Result, PAR_WORK_THRESHOLD,
};
use rayon::prelude::*;

use crate::suhow::{
    clamp_nan_preserving, compute_bilinear_point, compute_cubic_qm_point, compute_halo_point_rows,
    compute_quadratic12_point, cubic_lagrange_nonuniform_weights, cubic_lagrange_uniform_weights,
    eval_weno_1d_nonuniform, eval_weno_1d_uniform, fpnear_spiral_coords, normalize_lon_rad,
    suhox1_ila_kla, update_bounds_nan_preserving, weno_nonuniform_lat_weights, InterpolationMethod,
    MonotonicMode, PolarExtendedRows, PolarMode, SourceRowGrid,
};

/// Default OpenIFS missing/undefined fill value (`PUNDEF = 1.0e20`).
pub const DEFAULT_PUNDEF: f64 = 1.0e20;

/// Maximum cached plans per kind (regular / halo) in [`HorizontalPlanCache`].
pub const MAX_CACHED_PLANS: usize = 8;

/// Target latitude rows per Rayon parallel strip for separable single/few-field execution.
/// Keeps ~3x–6x rolling zonal ring reuse inside each strip while feeding all CPU cores
/// (e.g. `F480` 960 rows / 16 = 60 strips across 40 cores).
const SEPARABLE_STRIP_ROWS: usize = 16;

/// Two times pi (`2 * PI`).
const TWO_PI: f64 = 2.0 * core::f64::consts::PI;

/// Return `true` when `work_items` meets [`PAR_WORK_THRESHOLD`] and Rayon has >1 worker thread.
#[inline]
pub fn should_parallelize(work_items: usize) -> bool {
    fullpos_core::streaming::should_parallelize(work_items)
}

/// Exact OpenIFS/FULLPOS regular stencil safe-latitude guard matching
/// `src/fullpos/interpolation/kernels.py::_regular_stencil_safe_mask`.
///
/// Returns `true` only when `plat` lies between the 3rd-from-north and 3rd-from-south
/// source rings so 4-row stencils remain strictly inside the source domain under
/// [`PolarMode::Legacy`].
#[inline]
pub fn is_regular_stencil_safe_lat(plat: f64, source_lats: &[f64]) -> bool {
    let nlat = source_lats.len();
    if nlat < 5 || !plat.is_finite() {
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

pub(crate) const INVALID_HALO_IDX: u32 = u32::MAX;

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
    let (ila, kla) = suhox1_ila_kla(plat, source_lats, p4jp);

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
pub(crate) struct Fingerprint(pub(crate) u64, pub(crate) u64);

#[inline]
pub(crate) fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(never)]
pub(crate) fn validate_batch_and_mask(
    ctx: &str,
    values_len: usize,
    n_src: usize,
    n_tgt: usize,
    nfields: usize,
    src_mask: Option<&[bool]>,
    allow_empty_batch: bool,
) -> Result<(usize, bool)> {
    if !allow_empty_batch && nfields == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{ctx} requires nfields >= 1"
        )));
    }
    let expected = n_src.checked_mul(nfields).ok_or_else(|| {
        FullposError::InvalidArgument(format!("{ctx} batch input size overflows usize"))
    })?;
    if values_len != expected {
        return Err(FullposError::dim_mismatch(
            format!("{expected} elements ({nfields} fields x {n_src} src)"),
            format!("{values_len} elements"),
        ));
    }
    let per_field_mask = match src_mask {
        None => false,
        Some(m) if m.len() == n_src => false,
        Some(m) if m.len() == expected => true,
        Some(m) => {
            return Err(FullposError::dim_mismatch(
                format!("{n_src} or {expected} mask entries"),
                format!("{} mask entries", m.len()),
            ));
        }
    };
    let out_len = n_tgt.checked_mul(nfields).ok_or_else(|| {
        FullposError::InvalidArgument(format!("{ctx} batch output size overflows usize"))
    })?;
    Ok((out_len, per_field_mask))
}

#[inline]
pub(crate) fn slice_mask_for_field(
    src_mask: Option<&[bool]>,
    per_field_mask: bool,
    f: usize,
    n_src: usize,
) -> Option<&[bool]> {
    src_mask.map(|m| {
        if per_field_mask {
            &m[f * n_src..(f + 1) * n_src]
        } else {
            m
        }
    })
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
pub(crate) fn detect_separable_mesh(
    target_lats: &[f64],
    target_lons: &[f64],
) -> Option<(usize, usize)> {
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

/// Build per-ring longitude base-column and fractional-offset lookup tables.
pub(crate) fn build_ring_lon_tables(
    ring_keys: &[(usize, bool)],
    norm_lons: &[f64],
) -> Vec<RingLonTable> {
    let n_tlon = norm_lons.len();
    let build_ring = |&(nloen, shift_pi): &(usize, bool)| -> RingLonTable {
        let zlsdepi = (nloen as f64) / TWO_PI;
        let mut col_base = Vec::with_capacity(n_tlon);
        let mut zdlo = Vec::with_capacity(n_tlon);
        for &zloo_base in norm_lons {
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

    if should_parallelize(ring_keys.len().saturating_mul(n_tlon)) {
        ring_keys.par_iter().map(build_ring).collect()
    } else {
        ring_keys.iter().map(build_ring).collect()
    }
}

/// Compact per-latitude-row descriptor for separable regular horizontal interpolation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SeparableLatRow {
    /// Starting flat offsets in source field for rows `(r0, r1, r2, r3)`.
    pub(crate) src_off: [usize; 4],
    /// Ring longitude counts `nloen` for rows `(r0, r1, r2, r3)`.
    pub(crate) src_n: [usize; 4],
    /// Index into `ring_tables` for rows `(r0, r1, r2, r3)`.
    pub(crate) ring_idx: [u32; 4],
    /// Latitude weights:
    /// - For `Bilinear`: `[0.0, 1.0 - zdlat, zdlat, 0.0]`
    /// - For `Quadratic12`: `[zwy0, zwy1, zwy2, zwy3]`
    pub(crate) zwy: [f64; 4],
}

/// Row execution mode in a separable regular horizontal plan.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SeparableRowKind {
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
pub(crate) struct SeparableWenoLatRow {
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
pub(crate) struct UnstructuredWenoPoint {
    src_off: [u32; 6],
    src_n: [u32; 6],
    col_base: [u32; 6],
    zdlo: [f64; 6],
    w_sub: [[f64; 4]; 3],
    pcw: [f64; 3],
}

/// Internal storage backend for [`RegularHorizontalPlan`].
#[derive(Debug, Clone)]
pub(crate) enum RegularPlanKernel {
    /// Compact separable mesh plan (e.g. `N320 -> F480`: ~4 MB total instead of ~265 MB)
    /// supporting `Bilinear`, `Quadratic12`, and 16-point `CubicQm`.
    Separable {
        n_tlon: usize,
        rows: Vec<SeparableRowKind>,
        ring_tables: Vec<RingLonTable>,
        polar_lon_tables: Vec<Vec<u32>>,
        has_nonfinite_polar_lons: bool,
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
///
/// Automatically compacts separable 2D target meshes into per-latitude row descriptors
/// plus deduplicated per-ring longitude tables (`is_separable() == true`) instead of
/// flat per-point stencil tables, cutting high-resolution plan memory by ~65x.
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
    pub(crate) kernel: RegularPlanKernel,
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
            if polar_mode == PolarMode::Legacy
                && plat.is_finite()
                && !is_regular_stencil_safe_lat(plat, source_lats)
            {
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
            let zdlat = if ext.nlat == 1 {
                if plat.is_finite() {
                    0.0
                } else {
                    f64::NAN
                }
            } else {
                (plat - lat1) / (lat2 - lat1)
            };

            let zwy = if !plat.is_finite() {
                [f64::NAN; 4]
            } else if ext.nlat == 1
                && matches!(
                    method,
                    InterpolationMethod::Bilinear | InterpolationMethod::Quadratic12
                )
            {
                [0.0, 1.0, 0.0, 0.0]
            } else {
                match method {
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
                }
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

        let ring_tables = build_ring_lon_tables(&ring_keys, &norm_lons);

        let polar_lon_tables: Vec<Vec<u32>> = polar_keys
            .iter()
            .map(|&(zls_n, row_n)| {
                if zls_n == 0 {
                    // monotonic=True polar nearest columns
                    unique_lons
                        .iter()
                        .map(|&lon| {
                            if lon.is_finite() {
                                polar_nearest_mono_col(lon, row_n) as u32
                            } else {
                                INVALID_HALO_IDX
                            }
                        })
                        .collect()
                } else {
                    // monotonic=False SUHOX1/FPNEAR(kslwide=1) polar nearest columns
                    unique_lons
                        .iter()
                        .map(|&lon| {
                            if lon.is_finite() {
                                polar_halo_nearest_col(lon, zls_n, row_n) as u32
                            } else {
                                INVALID_HALO_IDX
                            }
                        })
                        .collect()
                }
            })
            .collect();
        let has_nonfinite_polar_lons =
            !polar_lon_tables.is_empty() && unique_lons.iter().any(|&lon| !lon.is_finite());

        RegularPlanKernel::Separable {
            n_tlon,
            rows,
            ring_tables,
            polar_lon_tables,
            has_nonfinite_polar_lons,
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
            let r = [v_kla - 2, v_kla - 1, v_kla, v_kla + 1, v_kla + 2, v_kla + 3];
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

        let ring_tables = build_ring_lon_tables(&ring_keys, &norm_lons);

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
        let target_tile = runtime_config::horizontal_target_tile_size();
        match method {
            InterpolationMethod::Bilinear => {
                let mut indices = vec![[0_u32; 4]; n_targets];
                let mut weights = vec![[0.0_f64; 4]; n_targets];
                let fill_pt = |j: usize| -> ([u32; 4], [f64; 4]) {
                    let plat = target_lats[j];
                    let plon = target_lons[j];
                    if !plat.is_finite() || !plon.is_finite() {
                        return ([0, 0, 0, 0], [f64::NAN, 0.0, 0.0, 0.0]);
                    }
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
                        .par_chunks_mut(target_tile)
                        .zip(weights.par_chunks_mut(target_tile))
                        .enumerate()
                        .for_each(|(chunk_idx, (idx_c, w_c))| {
                            let base = chunk_idx * target_tile;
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
                    if !plat.is_finite() || !plon.is_finite() {
                        let mut w = [0.0_f64; 12];
                        w[0] = f64::NAN;
                        return ([0; 12], w);
                    }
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
                        .par_chunks_mut(target_tile)
                        .zip(weights.par_chunks_mut(target_tile))
                        .enumerate()
                        .for_each(|(chunk_idx, (idx_c, w_c))| {
                            let base = chunk_idx * target_tile;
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
                    let plat = target_lats[j];
                    let plon = target_lons[j];
                    if !plat.is_finite() || !plon.is_finite() {
                        return ([0; 16], [f64::NAN; 16]);
                    }
                    compute_cubic_qm_point(ext, plat, plon, p4jp)
                };
                if use_par {
                    indices
                        .par_chunks_mut(target_tile)
                        .zip(weights.par_chunks_mut(target_tile))
                        .enumerate()
                        .for_each(|(chunk_idx, (idx_c, w_c))| {
                            let base = chunk_idx * target_tile;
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
                    let plon = target_lons[j];
                    if !plat.is_finite() || !plon.is_finite() {
                        return UnstructuredWenoPoint {
                            src_off: [0; 6],
                            src_n: [1; 6],
                            col_base: [0; 6],
                            zdlo: [f64::NAN; 6],
                            w_sub: [[f64::NAN; 4]; 3],
                            pcw: [f64::NAN; 3],
                        };
                    }
                    let zloo_base = normalize_lon_rad(plon);
                    let v_kla = ext.locate_vkla(plat, p4jp);
                    let r = [v_kla - 2, v_kla - 1, v_kla, v_kla + 1, v_kla + 2, v_kla + 3];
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

    /// Estimate the heap and struct memory footprint of this horizontal plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        let kernel_bytes = match &self.kernel {
            RegularPlanKernel::Separable {
                rows,
                ring_tables,
                polar_lon_tables,
                ..
            } => {
                vec_bytes(rows)
                    + vec_bytes(ring_tables)
                    + ring_tables.iter().map(ring_lon_table_bytes).sum::<usize>()
                    + vec_bytes(polar_lon_tables)
                    + polar_lon_tables.iter().map(vec_bytes).sum::<usize>()
            }
            RegularPlanKernel::SeparableWeno {
                rows, ring_tables, ..
            } => {
                vec_bytes(rows)
                    + vec_bytes(ring_tables)
                    + ring_tables.iter().map(ring_lon_table_bytes).sum::<usize>()
            }
            RegularPlanKernel::UnstructuredBilinear { indices, weights } => {
                vec_bytes(indices) + vec_bytes(weights)
            }
            RegularPlanKernel::UnstructuredQuadratic12 { indices, weights } => {
                vec_bytes(indices) + vec_bytes(weights)
            }
            RegularPlanKernel::UnstructuredCubicQm { indices, weights } => {
                vec_bytes(indices) + vec_bytes(weights)
            }
            RegularPlanKernel::UnstructuredWeno { points } => vec_bytes(points),
        };
        core::mem::size_of::<Self>() + source_row_grid_bytes(&self.source_grid) + kernel_bytes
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
        let max_nloen = self.source_grid.max_nloen();
        match &self.kernel {
            RegularPlanKernel::Separable {
                n_tlon,
                rows,
                ring_tables,
                polar_lon_tables,
                has_nonfinite_polar_lons,
            } => {
                let n_tlon = *n_tlon;
                let has_nf_polar = *has_nonfinite_polar_lons;
                let par_strips = parallelize_inner
                    && should_parallelize(self.n_targets)
                    && rows.len() > SEPARABLE_STRIP_ROWS;
                let strip_elems = SEPARABLE_STRIP_ROWS * n_tlon;
                match self.method {
                    InterpolationMethod::Bilinear => {
                        let run_strip =
                            |ty_start: usize,
                             out_strip: &mut [T],
                             pad_cache: &mut PaddedRingCache<2>| {
                                for (local_y, out_row) in
                                    out_strip.chunks_exact_mut(n_tlon).enumerate()
                                {
                                    match &rows[ty_start + local_y] {
                                        SeparableRowKind::PolarNearest {
                                            src_off,
                                            polar_lon_table_idx,
                                        } => eval_polar_nearest_row(
                                            src,
                                            *src_off,
                                            &polar_lon_tables[*polar_lon_table_idx as usize],
                                            has_nf_polar,
                                            out_row,
                                        ),
                                        SeparableRowKind::Interior(row) => {
                                            eval_separable_bilinear_row_cached(
                                                src,
                                                row,
                                                ring_tables,
                                                pad_cache,
                                                out_row,
                                            );
                                        }
                                    }
                                }
                            };
                        if par_strips {
                            out.par_chunks_mut(strip_elems).enumerate().for_each_init(
                                || PaddedRingCache::<2>::new(max_nloen),
                                |pad_cache, (strip_idx, out_strip)| {
                                    run_strip(
                                        strip_idx * SEPARABLE_STRIP_ROWS,
                                        out_strip,
                                        pad_cache,
                                    );
                                },
                            );
                        } else {
                            let mut pad_cache = PaddedRingCache::<2>::new(max_nloen);
                            run_strip(0, out, &mut pad_cache);
                        }
                    }
                    InterpolationMethod::Quadratic12 => {
                        let run_strip =
                            |ty_start: usize, out_strip: &mut [T], cache: &mut Quad12RowCache| {
                                for (local_y, out_row) in
                                    out_strip.chunks_exact_mut(n_tlon).enumerate()
                                {
                                    match &rows[ty_start + local_y] {
                                        SeparableRowKind::PolarNearest {
                                            src_off,
                                            polar_lon_table_idx,
                                        } => eval_polar_nearest_row(
                                            src,
                                            *src_off,
                                            &polar_lon_tables[*polar_lon_table_idx as usize],
                                            has_nf_polar,
                                            out_row,
                                        ),
                                        SeparableRowKind::Interior(row) => {
                                            cache.eval_row(src, row, ring_tables, mono, out_row);
                                        }
                                    }
                                }
                            };
                        if par_strips {
                            out.par_chunks_mut(strip_elems).enumerate().for_each_init(
                                || Quad12RowCache::new(n_tlon, max_nloen, mono),
                                |cache, (strip_idx, out_strip)| {
                                    run_strip(strip_idx * SEPARABLE_STRIP_ROWS, out_strip, cache);
                                },
                            );
                        } else {
                            let mut cache = Quad12RowCache::new(n_tlon, max_nloen, mono);
                            run_strip(0, out, &mut cache);
                        }
                    }
                    InterpolationMethod::CubicQm => {
                        let run_strip =
                            |ty_start: usize, out_strip: &mut [T], cache: &mut CubicQmRowCache| {
                                for (local_y, out_row) in
                                    out_strip.chunks_exact_mut(n_tlon).enumerate()
                                {
                                    match &rows[ty_start + local_y] {
                                        SeparableRowKind::PolarNearest {
                                            src_off,
                                            polar_lon_table_idx,
                                        } => eval_polar_nearest_row(
                                            src,
                                            *src_off,
                                            &polar_lon_tables[*polar_lon_table_idx as usize],
                                            has_nf_polar,
                                            out_row,
                                        ),
                                        SeparableRowKind::Interior(row) => {
                                            cache.eval_row(src, row, ring_tables, out_row);
                                        }
                                    }
                                }
                            };
                        if par_strips {
                            out.par_chunks_mut(strip_elems).enumerate().for_each_init(
                                || CubicQmRowCache::new(n_tlon, max_nloen),
                                |cache, (strip_idx, out_strip)| {
                                    run_strip(strip_idx * SEPARABLE_STRIP_ROWS, out_strip, cache);
                                },
                            );
                        } else {
                            let mut cache = CubicQmRowCache::new(n_tlon, max_nloen);
                            run_strip(0, out, &mut cache);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            RegularPlanKernel::SeparableWeno {
                n_tlon,
                rows,
                ring_tables,
            } => {
                let n_tlon = *n_tlon;
                let par_strips = parallelize_inner
                    && should_parallelize(self.n_targets)
                    && rows.len() > SEPARABLE_STRIP_ROWS;
                let run_strip = |ty_start: usize, out_strip: &mut [T], cache: &mut WenoRowCache| {
                    for (local_y, out_row) in out_strip.chunks_exact_mut(n_tlon).enumerate() {
                        cache.eval_row(src, &rows[ty_start + local_y], ring_tables, out_row);
                    }
                };
                if par_strips {
                    out.par_chunks_mut(SEPARABLE_STRIP_ROWS * n_tlon)
                        .enumerate()
                        .for_each_init(
                            || WenoRowCache::new(n_tlon, max_nloen),
                            |cache, (strip_idx, out_strip)| {
                                run_strip(strip_idx * SEPARABLE_STRIP_ROWS, out_strip, cache);
                            },
                        );
                } else {
                    let mut cache = WenoRowCache::new(n_tlon, max_nloen);
                    run_strip(0, out, &mut cache);
                }
            }
            RegularPlanKernel::UnstructuredBilinear { indices, weights } => {
                if parallelize_inner && should_parallelize(self.n_targets) {
                    let target_tile = runtime_config::horizontal_target_tile_size();
                    out.par_chunks_mut(target_tile)
                        .zip(indices.par_chunks(target_tile))
                        .zip(weights.par_chunks(target_tile))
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
                    let target_tile = runtime_config::horizontal_target_tile_size();
                    out.par_chunks_mut(target_tile)
                        .zip(indices.par_chunks(target_tile))
                        .zip(weights.par_chunks(target_tile))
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
                    let target_tile = runtime_config::horizontal_target_tile_size();
                    out.par_chunks_mut(target_tile)
                        .zip(indices.par_chunks(target_tile))
                        .zip(weights.par_chunks(target_tile))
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
                    let target_tile = runtime_config::horizontal_target_tile_size();
                    out.par_chunks_mut(target_tile)
                        .zip(points.par_chunks(target_tile))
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

    fn validate_contiguous_batch_dims(&self, values_len: usize, nfields: usize) -> Result<usize> {
        if nfields == 0 {
            return Err(FullposError::InvalidArgument(
                "values must contain at least one field".to_string(),
            ));
        }
        let nsrc = self.source_grid.npoints;
        let expected_len = nsrc.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("batch input size overflows usize".to_string())
        })?;
        if values_len != expected_len {
            return Err(FullposError::dim_mismatch(
                format!("{expected_len} elements ({nfields} fields x {nsrc} points)"),
                format!("{values_len} elements"),
            ));
        }
        self.n_targets.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("batch output size overflows usize".to_string())
        })
    }

    /// Interpolate a C-contiguous field-major batch `(nfields, nsrc)` directly into a
    /// caller-provided slice `(nfields, n_targets)` without allocating an output buffer.
    pub fn apply_batch_field_major_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        out: &mut [T],
    ) -> Result<()> {
        let out_len = self.validate_contiguous_batch_dims(values.len(), nfields)?;
        if out.len() != out_len {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{out_len} elements ({nfields} fields x {} targets)",
                    self.n_targets
                ),
                format!("{} elements", out.len()),
            ));
        }
        if self.n_targets == 0 {
            return Ok(());
        }

        let nsrc = self.source_grid.npoints;
        let n_threads = fullpos_core::active_rayon_threads();
        if nfields > 1 && should_parallelize(out_len) {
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

        Ok(())
    }

    /// Interpolate a batch of `nfields` contiguous fields (`nfields * nsrc`) into `nfields * n_targets`.
    ///
    /// Both Fortran-ordered point-major `(nsrc, nfields)` and C-ordered field-major `(nfields, nsrc)`
    /// share the exact same contiguous flat layout (`field f` at `f * nsrc .. (f + 1) * nsrc`)!
    fn apply_contiguous_batch<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
    ) -> Result<Vec<T>> {
        let out_len = self.validate_contiguous_batch_dims(values.len(), nfields)?;
        let mut out = vec![T::ZERO; out_len];
        self.apply_batch_field_major_into(values, nfields, &mut out)?;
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
    let val_f = val.to_f64();
    if val_f.is_nan() {
        return T::from_f64(f64::NAN);
    }
    if w[0] >= ZE && w[1] >= ZE && w[2] >= ZE && w[3] >= ZE {
        let c0 = core[0].to_f64();
        let c1 = core[1].to_f64();
        let c2 = core[2].to_f64();
        let c3 = core[3].to_f64();
        if !val_f.is_finite()
            || !(c0.is_finite() & c1.is_finite() & c2.is_finite() & c3.is_finite())
        {
            return T::from_f64(f64::NAN);
        }
        let zmn = c0.min(c1).min(c2.min(c3));
        let zmx = c0.max(c1).max(c2.max(c3));
        return T::from_f64(val_f.clamp(zmn, zmx));
    }
    let mut any_active = false;
    let mut any_nonfinite = false;
    let mut zmn = f64::INFINITY;
    let mut zmx = f64::NEG_INFINITY;
    for k in 0..4 {
        if w[k] >= ZE {
            let v = core[k].to_f64();
            any_active = true;
            any_nonfinite |= !v.is_finite();
            zmn = zmn.min(v);
            zmx = zmx.max(v);
        }
    }
    if !any_active {
        for k in 0..8 {
            if w[k + 4] >= ZE {
                let v = outer[k].to_f64();
                any_active = true;
                any_nonfinite |= !v.is_finite();
                zmn = zmn.min(v);
                zmx = zmx.max(v);
            }
        }
    }
    if !any_active {
        val
    } else if any_nonfinite || !val_f.is_finite() {
        T::from_f64(f64::NAN)
    } else {
        T::from_f64(val_f.clamp(zmn, zmx))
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
    T::from_f64(clamp_nan_preserving(sum, zmin, zmax))
}

/// Copy periodic source latitude ring `ring` (`n >= 1`) into `pad` with length `n + 6`:
/// - `pad[0..2]` = `[ring[(n - 2) mod n], ring[n - 1]]` (left periodic halo)
/// - `pad[2..2 + n]` = `ring[0..n]` widened to `f64`
/// - `pad[2 + n..6 + n]` = `[ring[0], ring[1 mod n], ring[2 mod n], ring[3 mod n]]` (right halo)
///
/// Source longitude `c in 0..n` sits at `pad[c + 2]`, so `c - 2 ..= c + 3` is contiguous
/// `pad[c .. c + 6]` with zero wraparound branches inside the target longitude loop.
#[inline]
fn fill_padded_ring<T: FullposFloat>(ring: &[T], pad: &mut Vec<f64>) {
    let n = ring.len();
    debug_assert!(n >= 1);
    pad.resize(n + 6, 0.0);
    for (d, &v) in pad[2..2 + n].iter_mut().zip(ring.iter()) {
        *d = v.to_f64();
    }
    if n >= 4 {
        pad[0] = pad[n];
        pad[1] = pad[n + 1];
        pad[n + 2] = pad[2];
        pad[n + 3] = pad[3];
        pad[n + 4] = pad[4];
        pad[n + 5] = pad[5];
    } else {
        pad[0] = ring[(2 * n - 2) % n].to_f64();
        pad[1] = ring[n - 1].to_f64();
        pad[n + 2] = ring[0].to_f64();
        pad[n + 3] = ring[1 % n].to_f64();
        pad[n + 4] = ring[2 % n].to_f64();
        pad[n + 5] = ring[3 % n].to_f64();
    }
}

/// Fixed-capacity tag-checked LRU table (`REQ <= SLOTS`) guaranteeing that all `REQ`
/// keys requested for a single target latitude row remain simultaneously resident
/// without evicting any key belonging to the current row.
struct RollingTagTable<K: Copy + PartialEq, const SLOTS: usize> {
    keys: [Option<K>; SLOTS],
    last_used: [u64; SLOTS],
    clock: u64,
}

impl<K: Copy + PartialEq, const SLOTS: usize> RollingTagTable<K, SLOTS> {
    #[inline]
    fn new() -> Self {
        Self {
            keys: [None; SLOTS],
            last_used: [0; SLOTS],
            clock: 0,
        }
    }

    #[inline]
    fn resolve<const REQ: usize, F>(&mut self, req_keys: [K; REQ], mut on_miss: F) -> [usize; REQ]
    where
        F: FnMut(usize, usize),
    {
        debug_assert!(REQ <= SLOTS);
        self.clock = self.clock.wrapping_add(1);
        let now = self.clock;
        let mut out_slots = [usize::MAX; REQ];

        // Pass 1: stamp all existing hits with `now` BEFORE any eviction so a miss
        // cannot evict another slot required by this same target row.
        for (m, &key) in req_keys.iter().enumerate() {
            if let Some(s) = self.keys.iter().position(|k| *k == Some(key)) {
                self.last_used[s] = now;
                out_slots[m] = s;
            }
        }

        // Pass 2: populate misses into the least-recently-used slot (`last_used < now`).
        for (m, &key) in req_keys.iter().enumerate() {
            if out_slots[m] != usize::MAX {
                continue;
            }
            // Re-check in case an earlier miss in this row already populated an identical key.
            if let Some(s) = self.keys.iter().position(|k| *k == Some(key)) {
                self.last_used[s] = now;
                out_slots[m] = s;
                continue;
            }
            let mut victim = 0_usize;
            let mut min_ts = self.last_used[0];
            for (s, &ts) in self.last_used.iter().enumerate().skip(1) {
                if ts < min_ts {
                    min_ts = ts;
                    victim = s;
                }
            }
            self.keys[victim] = Some(key);
            self.last_used[victim] = now;
            on_miss(m, victim);
            out_slots[m] = victim;
        }

        out_slots
    }
}

/// Compact rolling cache of periodic padded source rings (`n + 6` floats) keyed by `src_off`.
struct PaddedRingCache<const SLOTS: usize> {
    tags: RollingTagTable<usize, SLOTS>,
    bufs: [Vec<f64>; SLOTS],
}

impl<const SLOTS: usize> PaddedRingCache<SLOTS> {
    fn new(max_nloen: usize) -> Self {
        Self {
            tags: RollingTagTable::new(),
            bufs: core::array::from_fn(|_| Vec::with_capacity(max_nloen + 6)),
        }
    }

    #[inline]
    fn ensure<const REQ: usize, T: FullposFloat>(
        &mut self,
        src: &[T],
        offs: [usize; REQ],
        ns: [usize; REQ],
    ) -> [usize; REQ] {
        let bufs = &mut self.bufs;
        self.tags.resolve(offs, |m, slot| {
            let off = offs[m];
            let n = ns[m];
            fill_padded_ring(&src[off..off + n], &mut bufs[slot]);
        })
    }

    #[inline]
    fn buf(&self, slot: usize) -> &[f64] {
        &self.bufs[slot]
    }
}

/// Direct copy for `PolarNearest` rows without disturbing any active rolling ring cache.
#[inline]
fn eval_polar_nearest_row<T: FullposFloat>(
    src: &[T],
    src_off: usize,
    cols: &[u32],
    has_nonfinite_lons: bool,
    out_row: &mut [T],
) {
    if has_nonfinite_lons {
        let nan = T::from_f64(f64::NAN);
        for (out_val, &col) in out_row.iter_mut().zip(cols.iter()) {
            *out_val = if col == INVALID_HALO_IDX {
                nan
            } else {
                src[src_off + col as usize]
            };
        }
    } else {
        for (out_val, &col) in out_row.iter_mut().zip(cols.iter()) {
            *out_val = src[src_off + col as usize];
        }
    }
}

/// Fill 1D zonal 4-point uniform cubic interpolation across `0..n_tlon` from a padded ring.
#[inline]
fn fill_cubic_zonal(pad: &[f64], table: &RingLonTable, z_out: &mut [f64]) {
    let n_tlon = z_out.len();
    let col_base = &table.col_base[..n_tlon];
    let zdlo = &table.zdlo[..n_tlon];
    for tx in 0..n_tlon {
        let c = col_base[tx] as usize;
        let wx = cubic_lagrange_uniform_weights(zdlo[tx]);
        z_out[tx] =
            wx[0] * pad[c + 1] + wx[1] * pad[c + 2] + wx[2] * pad[c + 3] + wx[3] * pad[c + 4];
    }
}

/// Fill BOTH 1D zonal linear (`z_lin`) and 4-point cubic (`z_cubic`) interpolation across
/// `0..n_tlon` in a single pass over one padded source ring (`SUHOW2`/`FPINT12`).
#[inline]
fn fill_quad12_zonal(pad: &[f64], table: &RingLonTable, z_lin: &mut [f64], z_cubic: &mut [f64]) {
    let n_tlon = z_lin.len();
    let col_base = &table.col_base[..n_tlon];
    let zdlo = &table.zdlo[..n_tlon];
    for tx in 0..n_tlon {
        let c = col_base[tx] as usize;
        let d = zdlo[tx];
        let p0 = pad[c + 1];
        let p1 = pad[c + 2];
        let p2 = pad[c + 3];
        let p3 = pad[c + 4];
        z_lin[tx] = (1.0 - d) * p1 + d * p2;
        let wx3 = ((1.0 + d) * d * (d - 1.0)) / 6.0;
        let wx2 = -((1.0 + d) * d * (d - 2.0)) * 0.5;
        let wx1 = ((1.0 + d) * (d - 1.0) * (d - 2.0)) * 0.5;
        let wx0 = 1.0 - wx1 - wx2 - wx3;
        z_cubic[tx] = wx0 * p0 + wx1 * p1 + wx2 * p2 + wx3 * p3;
    }
}

/// Fill 1D zonal uniform OpenIFS `LAITRI_WENO` interpolation across `0..n_tlon` from a padded ring.
#[inline]
fn fill_weno_zonal(pad: &[f64], table: &RingLonTable, z_out: &mut [f64]) {
    let n_tlon = z_out.len();
    let col_base = &table.col_base[..n_tlon];
    let zdlo = &table.zdlo[..n_tlon];
    for tx in 0..n_tlon {
        let c = col_base[tx] as usize;
        let u = [
            pad[c],
            pad[c + 1],
            pad[c + 2],
            pad[c + 3],
            pad[c + 4],
            pad[c + 5],
        ];
        z_out[tx] = eval_weno_1d_uniform(u, zdlo[tx]);
    }
}

/// L2-resident 4-slot rolling zonal ring cache + 4-slot padded ring cache for `CubicQm` (`LAQMLIMITER`).
struct CubicQmRowCache {
    z_tags: RollingTagTable<(usize, u32), 4>,
    z_bufs: [Vec<f64>; 4],
    pad_cache: PaddedRingCache<4>,
}

impl CubicQmRowCache {
    fn new(n_tlon: usize, max_nloen: usize) -> Self {
        Self {
            z_tags: RollingTagTable::new(),
            z_bufs: core::array::from_fn(|_| vec![0.0_f64; n_tlon]),
            pad_cache: PaddedRingCache::new(max_nloen),
        }
    }

    #[inline]
    fn eval_row<T: FullposFloat>(
        &mut self,
        src: &[T],
        row: &SeparableLatRow,
        ring_tables: &[RingLonTable],
        out_row: &mut [T],
    ) {
        let n_tlon = out_row.len();
        let pad_slots = self.pad_cache.ensure(src, row.src_off, row.src_n);
        let z_keys = [
            (row.src_off[0], row.ring_idx[0]),
            (row.src_off[1], row.ring_idx[1]),
            (row.src_off[2], row.ring_idx[2]),
            (row.src_off[3], row.ring_idx[3]),
        ];
        let pad_cache = &self.pad_cache;
        let z_bufs = &mut self.z_bufs;
        let zs = self.z_tags.resolve(z_keys, |m, slot| {
            let pad = pad_cache.buf(pad_slots[m]);
            let table = &ring_tables[row.ring_idx[m] as usize];
            fill_cubic_zonal(pad, table, &mut z_bufs[slot][..n_tlon]);
        });

        let z0 = &self.z_bufs[zs[0]][..n_tlon];
        let z1 = &self.z_bufs[zs[1]][..n_tlon];
        let z2 = &self.z_bufs[zs[2]][..n_tlon];
        let z3 = &self.z_bufs[zs[3]][..n_tlon];

        let pad1 = self.pad_cache.buf(pad_slots[1]);
        let pad2 = self.pad_cache.buf(pad_slots[2]);
        let c1_slice = &ring_tables[row.ring_idx[1] as usize].col_base[..n_tlon];
        let c2_slice = &ring_tables[row.ring_idx[2] as usize].col_base[..n_tlon];

        let wy0 = row.zwy[0];
        let wy1 = row.zwy[1];
        let wy2 = row.zwy[2];
        let wy3 = row.zwy[3];

        for tx in 0..n_tlon {
            let z_cubic = wy0 * z0[tx] + wy1 * z1[tx] + wy2 * z2[tx] + wy3 * z3[tx];
            let c1 = c1_slice[tx] as usize;
            let c2 = c2_slice[tx] as usize;
            let f11 = pad1[c1 + 2];
            let f21 = pad1[c1 + 3];
            let f12 = pad2[c2 + 2];
            let f22 = pad2[c2 + 3];
            let zmin = f11.min(f21).min(f12).min(f22);
            let zmax = f11.max(f21).max(f12).max(f22);
            out_row[tx] = T::from_f64(clamp_nan_preserving(z_cubic, zmin, zmax));
        }
    }
}

enum Quad12PadStorage {
    Monotonic(PaddedRingCache<4>),
    NonMonotonic(Vec<f64>),
}

/// L2-resident 4-slot rolling zonal `(z_lin, z_cubic)` cache for separable `Quadratic12` (`FPINT12`).
struct Quad12RowCache {
    z_tags: RollingTagTable<(usize, u32), 4>,
    z_lin: [Vec<f64>; 4],
    z_cubic: [Vec<f64>; 4],
    pad: Quad12PadStorage,
}

impl Quad12RowCache {
    fn new(n_tlon: usize, max_nloen: usize, monotonic: bool) -> Self {
        Self {
            z_tags: RollingTagTable::new(),
            z_lin: core::array::from_fn(|_| vec![0.0_f64; n_tlon]),
            z_cubic: core::array::from_fn(|_| vec![0.0_f64; n_tlon]),
            pad: if monotonic {
                Quad12PadStorage::Monotonic(PaddedRingCache::new(max_nloen))
            } else {
                Quad12PadStorage::NonMonotonic(Vec::with_capacity(max_nloen + 6))
            },
        }
    }

    #[inline]
    fn eval_row<T: FullposFloat>(
        &mut self,
        src: &[T],
        row: &SeparableLatRow,
        ring_tables: &[RingLonTable],
        _monotonic: bool,
        out_row: &mut [T],
    ) {
        let n_tlon = out_row.len();
        let z_keys = [
            (row.src_off[0], row.ring_idx[0]),
            (row.src_off[1], row.ring_idx[1]),
            (row.src_off[2], row.ring_idx[2]),
            (row.src_off[3], row.ring_idx[3]),
        ];
        let zwy0 = row.zwy[0];
        let zwy1 = row.zwy[1];
        let zwy2 = row.zwy[2];
        let zwy3 = row.zwy[3];

        let pad_cache = match &mut self.pad {
            Quad12PadStorage::NonMonotonic(pad_scratch) => {
                let z_lin = &mut self.z_lin;
                let z_cubic = &mut self.z_cubic;
                let zs = self.z_tags.resolve(z_keys, |m, slot| {
                    let off = row.src_off[m];
                    let n = row.src_n[m];
                    fill_padded_ring(&src[off..off + n], pad_scratch);
                    let table = &ring_tables[row.ring_idx[m] as usize];
                    fill_quad12_zonal(
                        pad_scratch,
                        table,
                        &mut z_lin[slot][..n_tlon],
                        &mut z_cubic[slot][..n_tlon],
                    );
                });

                let z0 = &self.z_lin[zs[0]][..n_tlon];
                let z1 = &self.z_cubic[zs[1]][..n_tlon];
                let z2 = &self.z_cubic[zs[2]][..n_tlon];
                let z3 = &self.z_lin[zs[3]][..n_tlon];
                for tx in 0..n_tlon {
                    let sum = zwy0 * z0[tx] + zwy1 * z1[tx] + zwy2 * z2[tx] + zwy3 * z3[tx];
                    out_row[tx] = T::from_f64(sum);
                }
                return;
            }
            Quad12PadStorage::Monotonic(pad_cache) => pad_cache,
        };
        let pad_slots = pad_cache.ensure(src, row.src_off, row.src_n);
        let pad_cache_ref = &*pad_cache;
        let z_lin = &mut self.z_lin;
        let z_cubic = &mut self.z_cubic;
        let zs = self.z_tags.resolve(z_keys, |m, slot| {
            let pad = pad_cache_ref.buf(pad_slots[m]);
            let table = &ring_tables[row.ring_idx[m] as usize];
            fill_quad12_zonal(
                pad,
                table,
                &mut z_lin[slot][..n_tlon],
                &mut z_cubic[slot][..n_tlon],
            );
        });

        let z0 = &self.z_lin[zs[0]][..n_tlon];
        let z1 = &self.z_cubic[zs[1]][..n_tlon];
        let z2 = &self.z_cubic[zs[2]][..n_tlon];
        let z3 = &self.z_lin[zs[3]][..n_tlon];

        let pad1 = pad_cache_ref.buf(pad_slots[1]);
        let pad2 = pad_cache_ref.buf(pad_slots[2]);
        let t1 = &ring_tables[row.ring_idx[1] as usize];
        let t2 = &ring_tables[row.ring_idx[2] as usize];
        let c1_slice = &t1.col_base[..n_tlon];
        let d1_slice = &t1.zdlo[..n_tlon];
        let c2_slice = &t2.col_base[..n_tlon];
        let d2_slice = &t2.zdlo[..n_tlon];

        // OpenIFS FPINT12 LDMONO threshold in f64 (NEVER T::EPSILON — preserves f32 boundary parity).
        const ZE: f64 = f64::EPSILON * 10.0;

        for tx in 0..n_tlon {
            let sum = zwy0 * z0[tx] + zwy1 * z1[tx] + zwy2 * z2[tx] + zwy3 * z3[tx];
            let val_t = T::from_f64(sum);
            let val_f = val_t.to_f64();
            if val_f.is_nan() {
                out_row[tx] = T::from_f64(f64::NAN);
                continue;
            }

            let d1 = d1_slice[tx];
            let d2 = d2_slice[tx];
            let zwxn1 = ((1.0 + d1) * (d1 - 1.0) * (d1 - 2.0)) * 0.5;
            let zwxn2 = -((1.0 + d1) * d1 * (d1 - 2.0)) * 0.5;
            let zwxs1 = ((1.0 + d2) * (d2 - 1.0) * (d2 - 2.0)) * 0.5;
            let zwxs2 = -((1.0 + d2) * d2 * (d2 - 2.0)) * 0.5;

            let w0 = zwxn1 * zwy1;
            let w1 = zwxn2 * zwy1;
            let w2 = zwxs1 * zwy2;
            let w3 = zwxs2 * zwy2;

            let c1 = c1_slice[tx] as usize;
            let c2 = c2_slice[tx] as usize;
            let v0 = pad1[c1 + 2];
            let v1 = pad1[c1 + 3];
            let v2 = pad2[c2 + 2];
            let v3 = pad2[c2 + 3];

            if w0 >= ZE && w1 >= ZE && w2 >= ZE && w3 >= ZE {
                if !val_f.is_finite()
                    || !(v0.is_finite() & v1.is_finite() & v2.is_finite() & v3.is_finite())
                {
                    out_row[tx] = T::from_f64(f64::NAN);
                } else {
                    let zmn = v0.min(v1).min(v2.min(v3));
                    let zmx = v0.max(v1).max(v2.max(v3));
                    out_row[tx] = T::from_f64(val_f.clamp(zmn, zmx));
                }
            } else {
                let mut any_active = false;
                let mut any_nonfinite = false;
                let mut zmn = f64::INFINITY;
                let mut zmx = f64::NEG_INFINITY;
                for (w, v) in [(w0, v0), (w1, v1), (w2, v2), (w3, v3)] {
                    if w >= ZE {
                        any_active = true;
                        any_nonfinite |= !v.is_finite();
                        zmn = zmn.min(v);
                        zmx = zmx.max(v);
                    }
                }
                out_row[tx] = if !any_active {
                    clamp_fpint12_outer_fallback(val_t, src, row, ring_tables, tx)
                } else if any_nonfinite || !val_f.is_finite() {
                    T::from_f64(f64::NAN)
                } else {
                    T::from_f64(val_f.clamp(zmn, zmx))
                };
            }
        }
    }
}

/// Rare outer-8-point `FPINT12` `LDMONO` fallback (`< 0.01%` of points when all 4 core weights `< ZE`).
#[cold]
#[inline(never)]
fn clamp_fpint12_outer_fallback<T: FullposFloat>(
    val: T,
    src: &[T],
    row: &SeparableLatRow,
    ring_tables: &[RingLonTable],
    tx: usize,
) -> T {
    const ZE: f64 = f64::EPSILON * 10.0;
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

    let c0 = t0.col_base[tx] as usize;
    let d0 = t0.zdlo[tx];
    let c1 = t1.col_base[tx] as usize;
    let d1 = t1.zdlo[tx];
    let c2 = t2.col_base[tx] as usize;
    let d2 = t2.zdlo[tx];
    let c3 = t3.col_base[tx] as usize;
    let d3 = t3.zdlo[tx];

    let zwxn3 = ((1.0 + d1) * d1 * (d1 - 1.0)) / 6.0;
    let zwxn2 = -((1.0 + d1) * d1 * (d1 - 2.0)) * 0.5;
    let zwxn1 = ((1.0 + d1) * (d1 - 1.0) * (d1 - 2.0)) * 0.5;
    let zwxn0 = 1.0 - zwxn1 - zwxn2 - zwxn3;

    let zwxs3 = ((1.0 + d2) * d2 * (d2 - 1.0)) / 6.0;
    let zwxs2 = -((1.0 + d2) * d2 * (d2 - 2.0)) * 0.5;
    let zwxs1 = ((1.0 + d2) * (d2 - 1.0) * (d2 - 2.0)) * 0.5;
    let zwxs0 = 1.0 - zwxs1 - zwxs2 - zwxs3;

    let outer_w = [
        (1.0 - d0) * row.zwy[0],
        d0 * row.zwy[0],
        zwxn0 * row.zwy[1],
        zwxn3 * row.zwy[1],
        zwxs0 * row.zwy[2],
        zwxs3 * row.zwy[2],
        (1.0 - d3) * row.zwy[3],
        d3 * row.zwy[3],
    ];
    let outer_v = [
        s0[c0],
        s0[wrap_next(c0, n0)],
        s1[wrap_prev(c1, n1)],
        s1[wrap_plus2(c1, n1)],
        s2[wrap_prev(c2, n2)],
        s2[wrap_plus2(c2, n2)],
        s3[c3],
        s3[wrap_next(c3, n3)],
    ];
    let val_f = val.to_f64();
    if val_f.is_nan() {
        return T::from_f64(f64::NAN);
    }
    let mut init = false;
    let mut zmn = val_f;
    let mut zmx = val_f;
    for k in 0..8 {
        if outer_w[k] >= ZE {
            update_bounds_nan_preserving(&mut init, &mut zmn, &mut zmx, outer_v[k].to_f64());
        }
    }
    if init {
        T::from_f64(clamp_nan_preserving(val_f, zmn, zmx))
    } else {
        val
    }
}

/// L2-resident 6-slot rolling zonal ring cache for separable 2D tensor-product `LAITRI_WENO`.
struct WenoRowCache {
    z_tags: RollingTagTable<(usize, u32), 6>,
    z_bufs: [Vec<f64>; 6],
    pad_scratch: Vec<f64>,
}

impl WenoRowCache {
    fn new(n_tlon: usize, max_nloen: usize) -> Self {
        Self {
            z_tags: RollingTagTable::new(),
            z_bufs: core::array::from_fn(|_| vec![0.0_f64; n_tlon]),
            pad_scratch: Vec::with_capacity(max_nloen + 6),
        }
    }

    #[inline]
    fn eval_row<T: FullposFloat>(
        &mut self,
        src: &[T],
        row: &SeparableWenoLatRow,
        ring_tables: &[RingLonTable],
        out_row: &mut [T],
    ) {
        let n_tlon = out_row.len();
        let z_keys = [
            (row.src_off[0], row.ring_idx[0]),
            (row.src_off[1], row.ring_idx[1]),
            (row.src_off[2], row.ring_idx[2]),
            (row.src_off[3], row.ring_idx[3]),
            (row.src_off[4], row.ring_idx[4]),
            (row.src_off[5], row.ring_idx[5]),
        ];
        let z_bufs = &mut self.z_bufs;
        let pad_scratch = &mut self.pad_scratch;
        let zs = self.z_tags.resolve(z_keys, |m, slot| {
            let off = row.src_off[m];
            let n = row.src_n[m];
            fill_padded_ring(&src[off..off + n], pad_scratch);
            let table = &ring_tables[row.ring_idx[m] as usize];
            fill_weno_zonal(pad_scratch, table, &mut z_bufs[slot][..n_tlon]);
        });

        let z0 = &self.z_bufs[zs[0]][..n_tlon];
        let z1 = &self.z_bufs[zs[1]][..n_tlon];
        let z2 = &self.z_bufs[zs[2]][..n_tlon];
        let z3 = &self.z_bufs[zs[3]][..n_tlon];
        let z4 = &self.z_bufs[zs[4]][..n_tlon];
        let z5 = &self.z_bufs[zs[5]][..n_tlon];
        let w_sub = &row.w_sub;
        let pcw = &row.pcw;

        for tx in 0..n_tlon {
            let z_lat = [z0[tx], z1[tx], z2[tx], z3[tx], z4[tx], z5[tx]];
            out_row[tx] = T::from_f64(eval_weno_1d_nonuniform(z_lat, w_sub, pcw));
        }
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

/// Inner hot loop for one target latitude row in separable bilinear (`FPINT4`) mode
/// using cached periodic padded `s1, s2` rings (zero `wrap_next` branches, `0.0` bit-exact).
#[inline]
fn eval_separable_bilinear_row_cached<T: FullposFloat>(
    src: &[T],
    row: &SeparableLatRow,
    ring_tables: &[RingLonTable],
    pad_cache: &mut PaddedRingCache<2>,
    out_row: &mut [T],
) {
    let n_tlon = out_row.len();
    let [p1, p2] = pad_cache.ensure(
        src,
        [row.src_off[1], row.src_off[2]],
        [row.src_n[1], row.src_n[2]],
    );
    let pad1 = pad_cache.buf(p1);
    let pad2 = pad_cache.buf(p2);

    let t1 = &ring_tables[row.ring_idx[1] as usize];
    let t2 = &ring_tables[row.ring_idx[2] as usize];
    let c1_slice = &t1.col_base[..n_tlon];
    let d1_slice = &t1.zdlo[..n_tlon];
    let c2_slice = &t2.col_base[..n_tlon];
    let d2_slice = &t2.zdlo[..n_tlon];

    let zcy = row.zwy[1];
    let zwy = row.zwy[2];

    for tx in 0..n_tlon {
        let c1 = c1_slice[tx] as usize;
        let d1 = d1_slice[tx];
        let c2 = c2_slice[tx] as usize;
        let d2 = d2_slice[tx];

        let w1 = (1.0 - d1) * zcy;
        let w2 = d1 * zcy;
        let w3 = (1.0 - d2) * zwy;
        let w4 = d2 * zwy;

        let v1 = pad1[c1 + 2];
        let v2 = pad1[c1 + 3];
        let v3 = pad2[c2 + 2];
        let v4 = pad2[c2 + 3];

        out_row[tx] = T::from_f64(w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
    }
}

/// Per-target-latitude row descriptor for separable halo interpolation (`SUHOX1` + `FPNEAR`/`FPAVG`).
#[derive(Debug, Clone)]
pub(crate) struct SeparableHaloLatRow {
    /// Whether this target latitude row is finite (`false` emits `NaN` / empty CSR row).
    pub(crate) valid: bool,
    /// Source row flat offset for each `slot in 0..2*kslwide`.
    pub(crate) src_off: Vec<usize>,
    /// Source ring length `nloen` for each `slot in 0..2*kslwide`.
    pub(crate) src_n: Vec<usize>,
    /// Index into `lon_tables` for each `slot in 0..2*kslwide`.
    pub(crate) lon_table_idx: Vec<u32>,
}

/// Internal storage backend for [`HaloHorizontalPlan`].
#[derive(Debug, Clone)]
pub(crate) enum HaloPlanKernel {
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
    /// Whether any target coordinate is non-finite (`NaN` / `±Inf`).
    pub(crate) has_nonfinite_targets: bool,
    /// Compact halo execution table.
    pub(crate) kernel: HaloPlanKernel,
}

impl HaloHorizontalPlan {
    /// Estimate the heap and struct memory footprint of this halo plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        let kernel_bytes = match &self.kernel {
            HaloPlanKernel::Separable {
                rows,
                lon_tables,
                offsets,
                ..
            } => {
                let rows_inner: usize = rows
                    .iter()
                    .map(|r| {
                        vec_bytes(&r.src_off) + vec_bytes(&r.src_n) + vec_bytes(&r.lon_table_idx)
                    })
                    .sum();
                vec_bytes(rows)
                    + rows_inner
                    + vec_bytes(lon_tables)
                    + lon_tables.iter().map(vec_bytes).sum::<usize>()
                    + vec_bytes(offsets)
            }
            HaloPlanKernel::Unstructured { stencils, .. } => vec_bytes(stencils),
        };
        core::mem::size_of::<Self>() + source_row_grid_bytes(&self.source_grid) + kernel_bytes
    }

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

        let mut has_nonfinite_targets = false;
        let kernel = if let Some((n_tlat, n_tlon)) = separable {
            let unique_lons = &target_lons[..n_tlon];
            if unique_lons.iter().any(|&l| !l.is_finite()) {
                has_nonfinite_targets = true;
            }
            let norm_lons: Vec<f64> = unique_lons.iter().map(|&l| normalize_lon_rad(l)).collect();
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
                if !plat.is_finite() {
                    has_nonfinite_targets = true;
                    rows.push(SeparableHaloLatRow {
                        valid: false,
                        src_off: Vec::new(),
                        src_n: Vec::new(),
                        lon_table_idx: Vec::new(),
                    });
                    continue;
                }
                let (ila, kla) = suhox1_ila_kla(plat, source_lats, p4jp);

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
                    valid: true,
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
                    unique_lons
                        .iter()
                        .zip(norm_lons.iter())
                        .map(|(&raw_lon, &zloo)| {
                            if raw_lon.is_finite() {
                                ((zloo * zls) as isize).rem_euclid(row_n_i) as u32
                            } else {
                                INVALID_HALO_IDX
                            }
                        })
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

            let fill_chunk = |base_j: usize, out_slice: &mut [u32]| -> bool {
                let mut pairs = vec![(0_usize, 0_usize); width];
                let mut any_nf = false;
                for (k, chunk) in out_slice.chunks_exact_mut(stencil_len).enumerate() {
                    let j = base_j + k;
                    let plat = target_lats[j];
                    let plon = target_lons[j];
                    if !plat.is_finite() || !plon.is_finite() {
                        any_nf = true;
                        chunk.fill(INVALID_HALO_IDX);
                        continue;
                    }
                    compute_halo_point_rows(
                        &source_grid,
                        source_lats,
                        &zlsdepi,
                        plat,
                        plon,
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
                any_nf
            };

            has_nonfinite_targets = if should_parallelize(n_targets) {
                let target_tile = runtime_config::horizontal_target_tile_size();
                let chunk_elems = target_tile * stencil_len;
                stencils
                    .par_chunks_mut(chunk_elems)
                    .enumerate()
                    .map(|(c_idx, slice)| fill_chunk(c_idx * target_tile, slice))
                    .reduce(|| false, |a, b| a || b)
            } else {
                fill_chunk(0, &mut stencils)
            };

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
            has_nonfinite_targets,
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
        if self.has_nonfinite_targets {
            self.apply_field_into_impl::<T, true>(src, out, pundef, parallelize_inner);
        } else {
            self.apply_field_into_impl::<T, false>(src, out, pundef, parallelize_inner);
        }
    }

    fn apply_field_into_impl<T: FullposFloat, const CHECK_NONFINITE: bool>(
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
        let nan = T::from_f64(f64::NAN);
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
                    if CHECK_NONFINITE && !row.valid {
                        out_row.fill(nan);
                        return;
                    }
                    let lon_check_table = &lon_tables[row.lon_table_idx[0] as usize];
                    match method {
                        InterpolationMethod::Nearest => {
                            for (tx, out_val) in out_row.iter_mut().enumerate() {
                                if CHECK_NONFINITE && lon_check_table[tx] == INVALID_HALO_IDX {
                                    *out_val = nan;
                                    continue;
                                }
                                let mut found = pundef;
                                for &(jla, dlon) in offsets {
                                    let n = row.src_n[jla] as isize;
                                    let lon0 =
                                        lon_tables[row.lon_table_idx[jla] as usize][tx] as isize;
                                    let col = (lon0 + dlon).rem_euclid(n) as usize;
                                    let v = src[row.src_off[jla] + col];
                                    if crate::kernels::is_defined_pundef(v.to_f64(), pundef_f64) {
                                        found = v;
                                        break;
                                    }
                                }
                                *out_val = found;
                            }
                        }
                        InterpolationMethod::Average => {
                            for (tx, out_val) in out_row.iter_mut().enumerate() {
                                if CHECK_NONFINITE && lon_check_table[tx] == INVALID_HALO_IDX {
                                    *out_val = nan;
                                    continue;
                                }
                                let mut sum = 0.0_f64;
                                let mut cnt = 0_u32;
                                for &(jla, dlon) in offsets {
                                    let n = row.src_n[jla] as isize;
                                    let lon0 =
                                        lon_tables[row.lon_table_idx[jla] as usize][tx] as isize;
                                    let col = (lon0 + dlon).rem_euclid(n) as usize;
                                    let v = src[row.src_off[jla] + col].to_f64();
                                    if crate::kernels::is_defined_pundef(v, pundef_f64) {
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
                            if CHECK_NONFINITE && s[0] == INVALID_HALO_IDX {
                                *o = nan;
                                continue;
                            }
                            let mut found = pundef;
                            for &idx in s {
                                let v = src[idx as usize];
                                if crate::kernels::is_defined_pundef(v.to_f64(), pundef_f64) {
                                    found = v;
                                    break;
                                }
                            }
                            *o = found;
                        }
                    }
                    InterpolationMethod::Average => {
                        for (o, s) in out_c.iter_mut().zip(st_c.chunks_exact(slen)) {
                            if CHECK_NONFINITE && s[0] == INVALID_HALO_IDX {
                                *o = nan;
                                continue;
                            }
                            let mut sum = 0.0_f64;
                            let mut cnt = 0_u32;
                            for &idx in s {
                                let v = src[idx as usize].to_f64();
                                if crate::kernels::is_defined_pundef(v, pundef_f64) {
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
                    let target_tile = runtime_config::horizontal_target_tile_size();
                    out.par_chunks_mut(target_tile)
                        .zip(stencils.par_chunks(target_tile * slen))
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
            let par_inner = nfields < fullpos_core::active_rayon_threads();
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

#[inline]
pub(crate) fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity().saturating_mul(core::mem::size_of::<T>())
}

#[inline]
pub(crate) fn source_row_grid_bytes(g: &SourceRowGrid) -> usize {
    vec_bytes(&g.nloen) + vec_bytes(&g.row_offsets)
}

#[inline]
pub(crate) fn ring_lon_table_bytes(t: &RingLonTable) -> usize {
    vec_bytes(&t.col_base) + vec_bytes(&t.zdlo)
}

#[derive(Debug)]
struct LruEntry<K, V> {
    key: K,
    bytes: usize,
    last_used: u64,
    value: Arc<V>,
}

#[derive(Debug)]
struct LruInner<K, V> {
    clock: u64,
    total_bytes: usize,
    entries: Vec<LruEntry<K, V>>,
}

impl<K, V> Default for LruInner<K, V> {
    fn default() -> Self {
        Self {
            clock: 0,
            total_bytes: 0,
            entries: Vec::new(),
        }
    }
}

/// Generic thread-safe bounded-LRU plan cache shared across horizontal engines.
#[derive(Debug)]
pub(crate) struct BoundedLruCache<K, V> {
    max_entries: AtomicUsize,
    max_bytes: AtomicUsize,
    inner: Mutex<LruInner<K, V>>,
}

impl<K, V> Default for BoundedLruCache<K, V> {
    fn default() -> Self {
        Self::new(runtime_config::horizontal_plan_cache_size())
    }
}

impl<K, V> BoundedLruCache<K, V> {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self::new_with_limits(max_entries, runtime_config::horizontal_cache_max_bytes())
    }

    pub(crate) fn new_with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: AtomicUsize::new(max_entries.max(1)),
            max_bytes: AtomicUsize::new(max_bytes.max(1)),
            inner: Mutex::new(LruInner::default()),
        }
    }

    fn evict_one_lru(guard: &mut LruInner<K, V>) -> bool {
        if let Some((evict_idx, _)) = guard
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
        {
            let removed = guard.entries.swap_remove(evict_idx);
            guard.total_bytes = guard.total_bytes.saturating_sub(removed.bytes);
            true
        } else {
            false
        }
    }

    fn evict_excess(guard: &mut LruInner<K, V>, max_entries: usize, max_bytes: usize) {
        while guard.entries.len() > max_entries {
            if !Self::evict_one_lru(guard) {
                break;
            }
        }
        while guard.entries.len() > 1 && guard.total_bytes > max_bytes {
            if !Self::evict_one_lru(guard) {
                break;
            }
        }
    }

    pub fn set_max_entries(&self, max_entries: usize) {
        let cap = max_entries.max(1);
        self.max_entries.store(cap, Ordering::Relaxed);
        let byte_cap = self.max_bytes.load(Ordering::Relaxed).max(1);
        if let Ok(mut guard) = self.inner.lock() {
            Self::evict_excess(&mut guard, cap, byte_cap);
        }
    }

    pub fn set_max_bytes(&self, max_bytes: usize) {
        let byte_cap = max_bytes.max(1);
        self.max_bytes.store(byte_cap, Ordering::Relaxed);
        let cap = self.max_entries.load(Ordering::Relaxed).max(1);
        if let Ok(mut guard) = self.inner.lock() {
            Self::evict_excess(&mut guard, cap, byte_cap);
        }
    }

    pub fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        let cap = max_entries.max(1);
        let byte_cap = max_bytes.max(1);
        self.max_entries.store(cap, Ordering::Relaxed);
        self.max_bytes.store(byte_cap, Ordering::Relaxed);
        if let Ok(mut guard) = self.inner.lock() {
            Self::evict_excess(&mut guard, cap, byte_cap);
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner.lock().map(|g| g.total_bytes).unwrap_or(0)
    }

    pub(crate) fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.entries.clear();
            guard.total_bytes = 0;
        }
    }

    pub(crate) fn get_by(&self, mut pred: impl FnMut(&K) -> bool) -> Option<Arc<V>> {
        let mut guard = self.inner.lock().ok()?;
        let next_tick = guard.clock.wrapping_add(1);
        let mut hit = None;
        for entry in &mut guard.entries {
            if pred(&entry.key) {
                entry.last_used = next_tick;
                hit = Some(Arc::clone(&entry.value));
                break;
            }
        }
        if hit.is_some() {
            guard.clock = next_tick;
        }
        hit
    }

    pub(crate) fn insert_or_get(
        &self,
        key: K,
        value: Arc<V>,
        pred: impl FnMut(&K, &K) -> bool,
    ) -> Arc<V> {
        self.insert_or_get_with_bytes(key, value, 0, pred)
    }

    pub(crate) fn insert_or_get_with_bytes(
        &self,
        key: K,
        value: Arc<V>,
        bytes: usize,
        mut pred: impl FnMut(&K, &K) -> bool,
    ) -> Arc<V> {
        if let Ok(mut guard) = self.inner.lock() {
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if let Some(existing) = guard.entries.iter_mut().find(|e| pred(&e.key, &key)) {
                existing.last_used = tick;
                return Arc::clone(&existing.value);
            }
            let cap = self.max_entries.load(Ordering::Relaxed).max(1);
            let byte_cap = self.max_bytes.load(Ordering::Relaxed).max(1);
            while guard.entries.len() >= cap {
                if !Self::evict_one_lru(&mut guard) {
                    break;
                }
            }
            guard.total_bytes = guard.total_bytes.saturating_add(bytes);
            guard.entries.push(LruEntry {
                key,
                bytes,
                last_used: tick,
                value: Arc::clone(&value),
            });
            while guard.entries.len() > 1 && guard.total_bytes > byte_cap {
                if !Self::evict_one_lru(&mut guard) {
                    break;
                }
            }
        }
        value
    }

    pub(crate) fn get_or_build_with(
        &self,
        key: K,
        build: impl FnOnce() -> Result<V>,
    ) -> Result<Arc<V>>
    where
        K: PartialEq,
    {
        if let Some(hit) = self.get_by(|k| k == &key) {
            return Ok(hit);
        }
        let val = Arc::new(build()?);
        Ok(self.insert_or_get(key, val, |a, b| a == b))
    }

    pub(crate) fn get_or_build_with_bytes(
        &self,
        key: K,
        build: impl FnOnce() -> Result<V>,
        estimate_bytes: impl FnOnce(&V) -> usize,
    ) -> Result<Arc<V>>
    where
        K: PartialEq,
    {
        if let Some(hit) = self.get_by(|k| k == &key) {
            return Ok(hit);
        }
        let val = Arc::new(build()?);
        let bytes = estimate_bytes(&val);
        Ok(self.insert_or_get_with_bytes(key, val, bytes, |a, b| a == b))
    }
}

#[derive(Debug)]
struct RegularCacheKey {
    fingerprint: Fingerprint,
    nloen: Vec<usize>,
    source_lats_bits: Vec<u64>,
    target_key: CompactTargetKey,
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    polar_mode: PolarMode,
}

#[derive(Debug)]
struct HaloCacheKey {
    fingerprint: Fingerprint,
    nloen: Vec<usize>,
    source_lats_bits: Vec<u64>,
    target_key: CompactTargetKey,
    method: InterpolationMethod,
    kslwide: usize,
}

/// Thread-safe, zero-allocation-lookup, bounded-LRU plan cache for [`RegularHorizontalPlan`]
/// and [`HaloHorizontalPlan`].
///
/// Retains up to [`MAX_CACHED_PLANS`] entries per kind and verifies hits by 128-bit
/// fingerprint plus exact IEEE-754 coordinate bit comparison, building misses outside
/// the cache mutex so concurrent readers never stall.
#[derive(Debug, Default)]
pub struct HorizontalPlanCache {
    regular: BoundedLruCache<RegularCacheKey, RegularHorizontalPlan>,
    halo: BoundedLruCache<HaloCacheKey, HaloHorizontalPlan>,
}

impl HorizontalPlanCache {
    /// Create an empty bounded LRU plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty bounded LRU plan cache retaining at most `max_entries` per kind.
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            regular: BoundedLruCache::new(max_entries),
            halo: BoundedLruCache::new(max_entries),
        }
    }

    /// Update the maximum cached entries per kind and immediately evict oldest excess entries.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.regular.set_max_entries(max_entries);
        self.halo.set_max_entries(max_entries);
    }

    /// Update the byte budget per kind and immediately evict oldest excess entries while `len > 1 && total_bytes > max_bytes`.
    pub fn set_max_bytes(&self, max_bytes: usize) {
        self.regular.set_max_bytes(max_bytes);
        self.halo.set_max_bytes(max_bytes);
    }

    /// Update both entry and byte limits per kind.
    pub fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        self.regular.set_limits(max_entries, max_bytes);
        self.halo.set_limits(max_entries, max_bytes);
    }

    /// Return the current number of cached regular and halo plans `(regular_count, halo_count)`.
    pub fn counts(&self) -> (usize, usize) {
        (self.regular.len(), self.halo.len())
    }

    /// Return the estimated total cached bytes across regular and halo plans.
    pub fn total_bytes(&self) -> usize {
        self.regular
            .total_bytes()
            .saturating_add(self.halo.total_bytes())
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
    ///
    /// Note: `CubicQm` and `Weno` always promote `polar_mode` to [`PolarMode::Slextpol`]
    /// because their 4-row / 6-row stencils require smooth virtual polar extensions.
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

        let matches = |k: &RegularCacheKey| {
            k.fingerprint == fp
                && k.method == method
                && k.monotonic == monotonic
                && k.polar_mode == eff_polar_mode
                && k.nloen == source_grid.nloen
                && k.source_lats_bits.len() == source_lats.len()
                && k.source_lats_bits
                    .iter()
                    .zip(source_lats.iter())
                    .all(|(&b, v)| b == v.to_bits())
                && k.target_key.matches(target_lats, target_lons)
        };
        if let Some(hit) = self.regular.get_by(matches) {
            return Ok(hit);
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

        let key = RegularCacheKey {
            fingerprint: fp,
            nloen: nloen_key,
            source_lats_bits: source_lats.iter().map(|v| v.to_bits()).collect(),
            target_key: CompactTargetKey::from_slices(target_lats, target_lons, separable),
            method,
            monotonic,
            polar_mode: eff_polar_mode,
        };
        let bytes = plan.estimated_bytes();
        Ok(self
            .regular
            .insert_or_get_with_bytes(key, plan, bytes, |a, b| {
                a.fingerprint == b.fingerprint
                    && a.method == b.method
                    && a.monotonic == b.monotonic
                    && a.polar_mode == b.polar_mode
                    && a.nloen == b.nloen
                    && a.source_lats_bits == b.source_lats_bits
                    && a.target_key.matches(target_lats, target_lons)
            }))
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

        let matches = |k: &HaloCacheKey| {
            k.fingerprint == fp
                && k.method == method
                && k.kslwide == kslwide
                && k.nloen == source_grid.nloen
                && k.source_lats_bits.len() == source_lats.len()
                && k.source_lats_bits
                    .iter()
                    .zip(source_lats.iter())
                    .all(|(&b, v)| b == v.to_bits())
                && k.target_key.matches(target_lats, target_lons)
        };
        if let Some(hit) = self.halo.get_by(matches) {
            return Ok(hit);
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

        let key = HaloCacheKey {
            fingerprint: fp,
            nloen: nloen_key,
            source_lats_bits: source_lats.iter().map(|v| v.to_bits()).collect(),
            target_key: CompactTargetKey::from_slices(target_lats, target_lons, separable),
            method,
            kslwide,
        };
        let bytes = plan.estimated_bytes();
        Ok(self
            .halo
            .insert_or_get_with_bytes(key, plan, bytes, |a, b| {
                a.fingerprint == b.fingerprint
                    && a.method == b.method
                    && a.kslwide == b.kslwide
                    && a.nloen == b.nloen
                    && a.source_lats_bits == b.source_lats_bits
                    && a.target_key.matches(target_lats, target_lons)
            }))
    }

    /// Evict all cached horizontal plans.
    pub fn clear(&self) {
        self.regular.clear();
        self.halo.clear();
    }
}

static GLOBAL_HORIZONTAL_CACHE: OnceLock<HorizontalPlanCache> = OnceLock::new();

/// Access the process-wide [`HorizontalPlanCache`].
pub fn global_horizontal_cache() -> &'static HorizontalPlanCache {
    GLOBAL_HORIZONTAL_CACHE.get_or_init(HorizontalPlanCache::new)
}

#[inline]
pub(crate) fn cached_horizontal_plan_bytes() -> usize {
    GLOBAL_HORIZONTAL_CACHE
        .get()
        .map_or(0, HorizontalPlanCache::total_bytes)
}

/// Clear all cached horizontal interpolation plans (regular, halo, masked, conservative,
/// HEALPix, KNN, Restructure, Voronoi, and FiniteElement).
pub fn clear_caches() {
    if let Some(cache) = GLOBAL_HORIZONTAL_CACHE.get() {
        cache.clear();
    }
    crate::masked::clear_masked_caches();
    crate::conservative::clear_conservative_caches();
    crate::gridbox_stats::clear_gridbox_stats_caches();
    crate::cubed_sphere::clear_cubed_sphere_caches();
    crate::healpix::clear_healpix_caches();
    crate::knn::clear_knn_caches();
    crate::knn::clear_restructure_caches();
    crate::voronoi::clear_voronoi_caches();
    crate::fe::clear_fe_caches();
    crate::nabla::clear_nabla_caches();
    crate::ocean_cgrid::clear_cgrid_caches();
}

/// Synchronize all already-initialized horizontal cache capacity limits and byte budgets from [`runtime_config`].
pub fn sync_cache_limits() {
    let max_bytes = runtime_config::horizontal_cache_max_bytes();
    if let Some(cache) = GLOBAL_HORIZONTAL_CACHE.get() {
        cache.set_limits(runtime_config::horizontal_plan_cache_size(), max_bytes);
    }
    crate::masked::sync_masked_cache_limit();
    crate::conservative::sync_conservative_cache_limit();
    crate::conservative_2nd::sync_conservative_2nd_cache_limit();
    crate::conservative_fct::sync_conservative_fct_cache_limit();
    crate::gridbox_stats::sync_gridbox_stats_cache_limit();
    crate::cubed_sphere::sync_cubed_sphere_cache_limit();
    crate::healpix::sync_healpix_cache_limit();
    crate::knn::sync_knn_cache_limit();
    crate::voronoi::sync_voronoi_cache_limit();
    crate::fe::sync_fe_cache_limit();
    crate::nabla::sync_nabla_cache_limit();
    crate::ocean_cgrid::sync_cgrid_cache_limit();
}

#[cfg(test)]
pub(crate) static RUNTIME_CONFIG_TEST_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_lru_cache_set_max_entries_evicts_oldest() {
        let cache = BoundedLruCache::new(4);
        for k in 1..=4_u32 {
            let _ = cache.get_or_build_with(k, || Ok(k * 10)).unwrap();
        }
        assert_eq!(cache.len(), 4);

        // Touch key 1 so key 2 becomes the least-recently-used entry.
        let hit = cache.get_by(|&k| k == 1).unwrap();
        assert_eq!(*hit, 10);

        cache.set_max_entries(2);
        assert_eq!(cache.len(), 2);
        assert!(cache.get_by(|&k| k == 1).is_some());
        assert!(cache.get_by(|&k| k == 4).is_some());
        assert!(cache.get_by(|&k| k == 2).is_none());
        assert!(cache.get_by(|&k| k == 3).is_none());

        // Growing the limit allows retaining more entries up to the new cap.
        cache.set_max_entries(3);
        let _ = cache.get_or_build_with(5, || Ok(50)).unwrap();
        assert_eq!(cache.len(), 3);

        // Zero clamps cleanly to 1.
        cache.set_max_entries(0);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn bounded_lru_cache_byte_budget_evicts_lru_and_keeps_oversized() {
        let cache = BoundedLruCache::new_with_limits(8, 100);
        let _ = cache
            .get_or_build_with_bytes(1_u32, || Ok(vec![0_u8; 60]), |_| 60)
            .unwrap();
        let _ = cache
            .get_or_build_with_bytes(2_u32, || Ok(vec![0_u8; 40]), |_| 40)
            .unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), 100);

        // Touch key 1 so key 2 is LRU.
        assert!(cache.get_by(|&k| k == 1).is_some());

        // Inserting 50B exceeds 100B -> evicts LRU key 2 (40B), leaving 60 + 50 = 110 > 100 -> evicts key 1 (60B), keeping key 3 (50B).
        let _ = cache
            .get_or_build_with_bytes(3_u32, || Ok(vec![0_u8; 50]), |_| 50)
            .unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), 50);
        assert!(cache.get_by(|&k| k == 3).is_some());

        // Oversized single entry (250B > 100B) is retained without evicting itself.
        let v_big = cache
            .get_or_build_with_bytes(4_u32, || Ok(vec![0_u8; 250]), |_| 250)
            .unwrap();
        assert_eq!(v_big.len(), 250);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), 250);
    }

    #[test]
    fn quad12_mono_cubic_qm_and_weno_propagate_nan_without_panic() {
        let spec = GaussianGridSpec::regular(32, 64).unwrap();
        let grid = SourceRowGrid::from(&spec);
        let src_lats: Vec<f64> = (0..spec.nlat)
            .map(|k| (90.0 - 180.0 * (k as f64 + 0.5) / (spec.nlat as f64)).to_radians())
            .collect();

        // Separable target grid + unstructured single-point target grid
        let sep_lats_1d: Vec<f64> = (-6..=6).map(|i| (i as f64 * -8.0).to_radians()).collect();
        let sep_lons_1d: Vec<f64> = (0..16).map(|i| (i as f64 * 22.5).to_radians()).collect();
        let mut sep_lats = Vec::with_capacity(sep_lats_1d.len() * sep_lons_1d.len());
        let mut sep_lons = Vec::with_capacity(sep_lats_1d.len() * sep_lons_1d.len());
        for &la in &sep_lats_1d {
            for &lo in &sep_lons_1d {
                sep_lats.push(la);
                sep_lons.push(lo);
            }
        }
        // Pick an exact target point bracketed cleanly by rows 8..9 and cols 10..11 of F16
        let mid_lat = 0.5 * (src_lats[8] + src_lats[9]);
        let dlon = 2.0 * core::f64::consts::PI / (spec.nloen[8] as f64);
        let mid_lon = 10.5 * dlon;

        // 1. Quadratic12 monotonic: NaN in an outer-8 point and in 1 of 4 core points must return NaN
        for &mode in &[InterpolationMethod::Quadratic12] {
            let plan_sep = RegularHorizontalPlan::build_for_grid_with_polar_mode(
                grid.clone(),
                &src_lats,
                &sep_lats,
                &sep_lons,
                mode,
                MonotonicMode::Clamp4Point,
                PolarMode::Slextpol,
            )
            .unwrap();
            let plan_uns = RegularHorizontalPlan::build_for_grid_with_polar_mode(
                grid.clone(),
                &src_lats,
                &[mid_lat],
                &[mid_lon],
                mode,
                MonotonicMode::Clamp4Point,
                PolarMode::Slextpol,
            )
            .unwrap();

            // Outer-8 slot: row 7 col 10 (north outer row for target between rows 8..9)
            let mut f_outer = vec![280.0_f64; grid.npoints];
            f_outer[7 * spec.nloen[7] + 10] = f64::NAN;
            let out_uns = plan_uns.apply_single(&f_outer).unwrap();
            assert!(
                out_uns[0].is_nan(),
                "outer-8 NaN was swallowed in unstructured Quadratic12 mono"
            );

            // Single core slot: row 8 col 10
            let mut f_core1 = vec![280.0_f64; grid.npoints];
            f_core1[8 * spec.nloen[8] + 10] = f64::NAN;
            assert!(plan_uns.apply_single(&f_core1).unwrap()[0].is_nan());

            // Separable path with NaN patch + f32 parity + all-NaN
            let mut f_sep = vec![280.0_f64; grid.npoints];
            f_sep[16 * spec.nloen[16] + 5] = f64::NAN;
            let out_sep = plan_sep.apply_single(&f_sep).unwrap();
            assert!(out_sep.iter().any(|v| v.is_nan()));
            let out_all_nan = plan_sep
                .apply_single(&vec![f64::NAN; grid.npoints])
                .unwrap();
            assert!(out_all_nan.iter().all(|v| v.is_nan()));
            let f_sep_f32: Vec<f32> = f_sep.iter().map(|&v| v as f32).collect();
            assert!(plan_sep
                .apply_single(&f_sep_f32)
                .unwrap()
                .iter()
                .any(|v| v.is_nan()));
        }

        // 2. CubicQm & Weno: single NaN, 2x1 longitudinal NaN, 2x2 NaN patch, polar NaN, all-NaN
        for &method in &[InterpolationMethod::CubicQm, InterpolationMethod::Weno] {
            let plan_sep = RegularHorizontalPlan::build_for_grid_with_polar_mode(
                grid.clone(),
                &src_lats,
                &sep_lats,
                &sep_lons,
                method,
                MonotonicMode::Off,
                PolarMode::Slextpol,
            )
            .unwrap();
            let plan_uns = RegularHorizontalPlan::build_for_grid_with_polar_mode(
                grid.clone(),
                &src_lats,
                &[mid_lat, src_lats[0] + 0.01],
                &[mid_lon, 0.01],
                method,
                MonotonicMode::Off,
                PolarMode::Slextpol,
            )
            .unwrap();

            // 2x1 adjacent longitudinal NaNs (triggers WENO u[2]=NaN, u[3]=NaN)
            let mut f_2x1 = vec![280.0_f64; grid.npoints];
            f_2x1[8 * spec.nloen[8] + 10] = f64::NAN;
            f_2x1[8 * spec.nloen[8] + 11] = f64::NAN;
            assert!(plan_uns.apply_single(&f_2x1).unwrap()[0].is_nan());
            assert!(plan_sep
                .apply_single(&f_2x1)
                .unwrap()
                .iter()
                .any(|v| v.is_nan()));

            // 2x2 NaN patch (triggers CubicQm 4-corner NaN bounds)
            let mut f_2x2 = f_2x1.clone();
            f_2x2[9 * spec.nloen[9] + 10] = f64::NAN;
            f_2x2[9 * spec.nloen[9] + 11] = f64::NAN;
            assert!(plan_uns.apply_single(&f_2x2).unwrap()[0].is_nan());
            assert!(plan_sep
                .apply_single(&f_2x2)
                .unwrap()
                .iter()
                .any(|v| v.is_nan()));

            // Single polar NaN (direct and mirrored via SLEXTPOL +pi shift)
            let mut f_polar = vec![280.0_f64; grid.npoints];
            f_polar[0] = f64::NAN;
            assert!(plan_uns.apply_single(&f_polar).unwrap()[1].is_nan());
            let mut f_polar_mirror = vec![280.0_f64; grid.npoints];
            f_polar_mirror[spec.nloen[0] / 2] = f64::NAN;
            assert!(plan_uns.apply_single(&f_polar_mirror).unwrap()[1].is_nan());

            // All-NaN in f64 & f32
            assert!(plan_sep
                .apply_single(&vec![f64::NAN; grid.npoints])
                .unwrap()
                .iter()
                .all(|v| v.is_nan()));
            assert!(plan_uns
                .apply_single(&vec![f32::NAN; grid.npoints])
                .unwrap()
                .iter()
                .all(|v| v.is_nan()));
        }
    }

    #[test]
    fn halo_horizontal_plan_and_healpix_nearest_select_exact_regional_and_stretched_rows() {
        use crate::healpix::{
            grid_to_healpix_batch, healpix_pixel_latlon_rad, HealpixInterpMethod,
        };
        use fullpos_core::{HealpixGridSpec, HealpixOrder};

        // Regional 60°N..30°N (1° spacing, nlat = 31)
        let nlat = 31_usize;
        let nlon = 36_usize;
        let src_lats: Vec<f64> = (0..nlat).map(|k| (60.0 - k as f64).to_radians()).collect();
        let grid = SourceRowGrid::from_nloen(vec![nlon; nlat]).unwrap();
        let mut src_vals = vec![0.0_f64; grid.npoints];
        for r in 0..nlat {
            let row_val = 60.0 - r as f64;
            for c in 0..nlon {
                src_vals[r * nlon + c] = row_val;
            }
        }

        // Separable target grid inside 33°N..58°N
        let t_lats_1d: Vec<f64> = vec![55.0, 45.0, 35.0]
            .into_iter()
            .map(f64::to_radians)
            .collect();
        let t_lons_1d: Vec<f64> = (0..4).map(|c| (c as f64 * 10.0).to_radians()).collect();
        let mut t_lats_sep = Vec::new();
        let mut t_lons_sep = Vec::new();
        for &la in &t_lats_1d {
            for &lo in &t_lons_1d {
                t_lats_sep.push(la);
                t_lons_sep.push(lo);
            }
        }

        for &method in &[InterpolationMethod::Nearest, InterpolationMethod::Average] {
            let sep = HaloHorizontalPlan::build_for_grid(
                grid.clone(),
                &src_lats,
                &t_lats_sep,
                &t_lons_sep,
                method,
                1,
            )
            .unwrap();
            let uns = HaloHorizontalPlan::build_for_grid(
                grid.clone(),
                &src_lats,
                &[45.0_f64.to_radians(), 35.0_f64.to_radians()],
                &[5.0_f64.to_radians(), 15.0_f64.to_radians()],
                method,
                1,
            )
            .unwrap();
            let out_sep = sep.apply_single(&src_vals).unwrap();
            let out_uns = uns.apply_single(&src_vals).unwrap();
            let expected_45 = if method == InterpolationMethod::Nearest {
                45.0
            } else {
                44.5
            };
            let expected_35 = if method == InterpolationMethod::Nearest {
                35.0
            } else {
                34.5
            };
            assert!((out_sep[4] - expected_45).abs() < 1.0e-12);
            assert!((out_sep[8] - expected_35).abs() < 1.0e-12);
            assert!((out_uns[0] - expected_45).abs() < 1.0e-12);
            assert!((out_uns[1] - expected_35).abs() < 1.0e-12);
        }

        // Strongly stretched grid -> grid_to_healpix_batch(Nearest)
        let stretched_deg = [85.0_f64, 80.0, 72.0, 60.0, 40.0, 10.0, -30.0, -75.0];
        let s_lats: Vec<f64> = stretched_deg.iter().map(|d| d.to_radians()).collect();
        let s_grid = SourceRowGrid::from_nloen(vec![32; s_lats.len()]).unwrap();
        let mut s_vals = vec![0.0_f64; s_grid.npoints];
        for (r, &lat_d) in stretched_deg.iter().enumerate() {
            s_vals[r * 32..(r + 1) * 32].fill(lat_d);
        }
        let hp = HealpixGridSpec::new(4, HealpixOrder::Ring).unwrap();
        let hp_out = grid_to_healpix_batch(
            &s_vals,
            1,
            s_grid,
            &s_lats,
            hp,
            HealpixInterpMethod::Nearest,
            PolarMode::Legacy,
        )
        .unwrap();
        let (hp_lats, _) = healpix_pixel_latlon_rad(hp);
        for (p, &plat) in hp_lats.iter().enumerate().take(hp.npoints) {
            let (_, kla) =
                suhox1_ila_kla(plat, &s_lats, (s_lats.len() as f64) / core::f64::consts::PI);
            let row0 = (kla.clamp(1, s_lats.len() as isize) - 1) as usize;
            assert!((hp_out[p] - stretched_deg[row0]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn nlat_one_quadratic12_slextpol_separable_matches_unstructured_and_halo_pundef_nan() {
        let nlon = 12_usize;
        let grid = SourceRowGrid::from_nloen(vec![nlon]).unwrap();
        let src_lats = [0.25_f64];
        let src: Vec<f64> = (0..nlon)
            .map(|k| {
                let x = (k as f64) * 2.0 * std::f64::consts::PI / (nlon as f64);
                10.0 + 3.0 * x.sin() + 1.5 * (2.0 * x).cos()
            })
            .collect();
        // Separable 2x3 target mesh with target latitudes != src_lats[0]
        let t_lats_1d = [0.6_f64, -0.4_f64];
        let t_lons_1d = [0.15_f64, 1.35_f64, 4.1_f64];
        let mut t_lats_sep = Vec::new();
        let mut t_lons_sep = Vec::new();
        for &la in &t_lats_1d {
            for &lo in &t_lons_1d {
                t_lats_sep.push(la);
                t_lons_sep.push(lo);
            }
        }
        let mut t_lats_uns = t_lats_sep.clone();
        let mut t_lons_uns = t_lons_sep.clone();
        t_lats_uns.push(0.9_f64);
        t_lons_uns.push(2.2_f64);

        for mono in [MonotonicMode::Off, MonotonicMode::Clamp4Point] {
            let plan_sep = RegularHorizontalPlan::build_for_grid_with_polar_mode(
                grid.clone(),
                &src_lats,
                &t_lats_sep,
                &t_lons_sep,
                InterpolationMethod::Quadratic12,
                mono,
                PolarMode::Slextpol,
            )
            .unwrap();
            let plan_uns = RegularHorizontalPlan::build_for_grid_with_polar_mode(
                grid.clone(),
                &src_lats,
                &t_lats_uns,
                &t_lons_uns,
                InterpolationMethod::Quadratic12,
                mono,
                PolarMode::Slextpol,
            )
            .unwrap();
            let out_sep = plan_sep.apply_single(&src).unwrap();
            let out_uns = plan_uns.apply_single(&src).unwrap();
            for j in 0..t_lats_sep.len() {
                assert!(
                    (out_sep[j] - out_uns[j]).abs() <= 1.0e-12,
                    "nlat=1 Quadratic12 Slextpol mismatch (mono={mono:?}) at j={j}: sep={} vs uns={}",
                    out_sep[j],
                    out_uns[j]
                );
            }
        }

        // HaloHorizontalPlan with pundef = NaN must ignore NaN entries in both Nearest and Average
        let rgrid = SourceRowGrid::from_nloen(vec![8, 8, 8]).unwrap();
        let r_lats = [0.5_f64, 0.0, -0.5];
        let mut r_src = vec![10.0_f64; rgrid.npoints];
        r_src[8] = f64::NAN;
        for method in [InterpolationMethod::Nearest, InterpolationMethod::Average] {
            let sep = HaloHorizontalPlan::build_for_grid_with_hint(
                rgrid.clone(),
                &r_lats,
                &[0.1, 0.1, -0.1, -0.1],
                &[0.0, 0.5, 0.0, 0.5],
                method,
                1,
                Some((2, 2)),
            )
            .unwrap();
            let uns = HaloHorizontalPlan::build_for_grid_with_hint(
                rgrid.clone(),
                &r_lats,
                &[0.0],
                &[0.0],
                method,
                1,
                None,
            )
            .unwrap();
            let mut out_sep = vec![0.0_f64; 4];
            let mut out_uns = vec![0.0_f64; 1];
            sep.apply_field_into(&r_src, &mut out_sep, f64::NAN, false);
            uns.apply_field_into(&r_src, &mut out_uns, f64::NAN, false);
            assert!(out_sep.iter().all(|v| (*v - 10.0).abs() < 1e-14));
            assert!((out_uns[0] - 10.0).abs() < 1e-14);
        }
    }
}

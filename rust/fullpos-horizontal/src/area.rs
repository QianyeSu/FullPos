//! Pure-Rust geographic bounding-box area cropping (`MIR area`) and longitude
//! convention shifting (`MIR shift`) across all FullPos grid families.
//!
//! Supports:
//! - Regular 2D grids (`LL`, `F*`): `O(nlat + nlon)` index/run resolution and
//!   single-pass Rayon batched 2D crop / cyclic-wrap gather (`crop_regular_2d_batch`)
//!   and fused single-pass longitude rolling (`roll_regular_longitude_batch`) with
//!   zero meshgrid or intermediate `np.roll` allocations.
//! - Reduced Gaussian grids (`O*`/`N*`): `O(nlat)` per-ring latitude and `O(1)`
//!   modular longitude run computation with zero full-grid lat/lon materialization,
//!   single-pass Rayon gather (`crop_reduced_gaussian_batch`), and per-ring cyclic
//!   longitude shifting (`shift_reduced_gaussian_longitude_batch`).
//! - HEALPix (`H*`/`HN*`) and `UnstructuredGrid`: Rayon-parallel bounding-box scan
//!   and batched 1D gather (`crop_indexed_1d_batch`).
//! - `ProjectedGrid` and `CurvilinearGrid` (`ORCA`/NEMO): 2D tight bounding-index
//!   cutout (`mode="bbox"`, with optional `mask_outside` NaN masking and shortest
//!   circular-arc `periodic_x` wrapping) plus 1D packed exact cutout (`mode="packed"`).
//!
//! All kernels are native `f32`/`f64`, Rayon-parallel, 100% safe Rust (`zero unsafe`),
//! and use [`ZeroAllocFloat`] (`alloc_zeroed`/`calloc`) for large output buffers.

use rayon::prelude::*;

use fullpos_core::{runtime_config, FullposError, HealpixGridSpec, HealpixOrder, Result};

use crate::plan::{should_parallelize, validate_batch_and_mask};
pub use crate::vector::ZeroAllocFloat;

#[inline]
fn wrap_lon_0_360_tol(lon_deg: f64, lon_tol: f64) -> f64 {
    let mut x = lon_deg.rem_euclid(360.0);
    if x >= 360.0 - lon_tol || x.abs() <= lon_tol {
        x = 0.0;
    }
    x
}

#[inline]
fn wrap_lon_from_west_tol(lon_deg: f64, west: f64, lon_tol: f64) -> f64 {
    let mut d = (lon_deg - west).rem_euclid(360.0);
    if d >= 360.0 - lon_tol || d.abs() <= lon_tol {
        d = 0.0;
    }
    let mut out = west + d;
    if out.abs() <= lon_tol {
        out = 0.0;
    }
    out
}

/// Normalize a longitude in degrees to `[0.0, 360.0)`.
#[inline]
pub fn wrap_lon_0_360(lon_deg: f64) -> f64 {
    wrap_lon_0_360_tol(lon_deg, runtime_config::area_lon_tol())
}

/// Normalize a longitude in degrees into `[west, west + 360.0)`.
#[inline]
pub fn wrap_lon_from_west(lon_deg: f64, west: f64) -> f64 {
    wrap_lon_from_west_tol(lon_deg, west, runtime_config::area_lon_tol())
}

/// Vectorized longitude wrapping into `[west, west + 360.0)`.
pub fn wrap_longitudes_into(lons: &[f64], west: f64) -> Result<Vec<f64>> {
    if !west.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "target west longitude must be finite, got {west}"
        )));
    }
    let n = lons.len();
    let mut out = f64::vec_zeroed(n);
    if n == 0 {
        return Ok(out);
    }
    let lon_tol = runtime_config::area_lon_tol();
    if should_parallelize(n) {
        out.par_iter_mut()
            .zip(lons.par_iter())
            .for_each(|(dst, &lon)| {
                *dst = if lon.is_finite() {
                    wrap_lon_from_west_tol(lon, west, lon_tol)
                } else {
                    lon
                };
            });
    } else {
        for (dst, &lon) in out.iter_mut().zip(lons.iter()) {
            *dst = if lon.is_finite() {
                wrap_lon_from_west_tol(lon, west, lon_tol)
            } else {
                lon
            };
        }
    }
    Ok(out)
}

/// Validated ECMWF MIR geographic bounding box `area = (north, west, south, east)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AreaBox {
    /// Northern latitude bound in degrees `[-90, 90]`.
    pub north: f64,
    /// Western longitude bound in degrees.
    pub west: f64,
    /// Southern latitude bound in degrees `[-90, 90]`.
    pub south: f64,
    /// Eastern longitude bound in degrees.
    pub east: f64,
    /// `true` when `east - west >= 360.0 - 1e-9`.
    pub is_full_lon: bool,
    /// Eastward longitudinal span in `[0.0, 360.0]`.
    pub span_lon: f64,
}

impl AreaBox {
    /// Construct and validate an ECMWF MIR `[north, west, south, east]` bounding box.
    pub fn new(north: f64, west: f64, south: f64, east: f64) -> Result<Self> {
        if !north.is_finite() || !west.is_finite() || !south.is_finite() || !east.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "area bounds must be finite, got ({north}, {west}, {south}, {east})"
            )));
        }
        let lat_tol = runtime_config::area_lat_tol();
        let lon_tol = runtime_config::area_lon_tol();
        let seam_tol = runtime_config::area_seam_tol();
        if south < -90.0 - seam_tol || north > 90.0 + seam_tol {
            return Err(FullposError::InvalidArgument(format!(
                "area latitudes must lie within [-90, 90], got south={south}, north={north}"
            )));
        }
        let north = north.clamp(-90.0, 90.0);
        let south = south.clamp(-90.0, 90.0);
        if north < south - lat_tol {
            return Err(FullposError::InvalidArgument(format!(
                "area north ({north}) must be >= south ({south})"
            )));
        }
        let north = north.max(south);

        let raw_diff = east - west;
        let is_full_lon = raw_diff >= 360.0 - seam_tol;
        let span_lon = if is_full_lon {
            360.0
        } else if raw_diff >= 0.0 {
            raw_diff
        } else {
            let mut rem = raw_diff.rem_euclid(360.0);
            if rem >= 360.0 - lon_tol {
                rem = 0.0;
            }
            rem
        };

        Ok(Self {
            north,
            west,
            south,
            east,
            is_full_lon,
            span_lon,
        })
    }

    #[inline]
    fn contains_lat_tol(&self, lat: f64, lat_tol: f64) -> bool {
        lat.is_finite() && lat >= self.south - lat_tol && lat <= self.north + lat_tol
    }

    #[inline]
    fn map_lon_tol(&self, lon: f64, lon_tol: f64) -> Option<f64> {
        if !lon.is_finite() {
            return None;
        }
        let mut d = (lon - self.west).rem_euclid(360.0);
        if d >= 360.0 - lon_tol || d.abs() <= lon_tol {
            d = 0.0;
        }
        if self.is_full_lon || d <= self.span_lon + lon_tol {
            let mut out = self.west + d;
            if out.abs() <= lon_tol {
                out = 0.0;
            }
            Some(out)
        } else {
            None
        }
    }

    /// Return `true` when `lat` lies inside `[south, north]` (within floating-point tolerance).
    #[inline]
    pub fn contains_lat(&self, lat: f64) -> bool {
        self.contains_lat_tol(lat, runtime_config::area_lat_tol())
    }

    /// Return `Some(lon_unwrapped)` in `[west, west + span_lon]` if `lon` lies inside
    /// the eastward `[west, east]` span, or `None` otherwise.
    #[inline]
    pub fn map_lon(&self, lon: f64) -> Option<f64> {
        self.map_lon_tol(lon, runtime_config::area_lon_tol())
    }

    /// Return `true` if `(lat, lon)` falls inside this bounding box.
    #[inline]
    pub fn contains(&self, lat: f64, lon: f64) -> bool {
        self.contains_lat(lat) && self.map_lon(lon).is_some()
    }
}

#[inline]
fn validate_outer_batch<T>(values: &[T], n_outer: usize, n_pts: usize, label: &str) -> Result<()> {
    validate_batch_and_mask(label, values.len(), n_pts, n_pts, n_outer, None, true).map(|_| ())
}

/// Validate contiguous column run slices `(c_start, c_len)` against `nx` and return total width.
pub fn checked_col_runs_width(runs: &[(usize, usize)], nx: usize, ctx: &str) -> Result<usize> {
    let mut sum_nx = 0usize;
    for (idx, &(c_start, c_len)) in runs.iter().enumerate() {
        let c_end = c_start.checked_add(c_len).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "{ctx} column run[{idx}] ({c_start}, {c_len}) overflows usize"
            ))
        })?;
        if c_end > nx {
            return Err(FullposError::InvalidArgument(format!(
                "{ctx} column run[{idx}] [{c_start}, {c_end}) out of bounds for nx={nx}"
            )));
        }
        sum_nx = sum_nx.checked_add(c_len).ok_or_else(|| {
            FullposError::InvalidArgument(format!("{ctx} column runs total width overflows usize"))
        })?;
    }
    Ok(sum_nx)
}

fn validate_col_runs(
    runs: &[(usize, usize)],
    nx: usize,
    expected_out_nx: usize,
    ctx: &str,
) -> Result<()> {
    let sum_nx = checked_col_runs_width(runs, nx, ctx)?;
    if sum_nx != expected_out_nx {
        return Err(FullposError::InvalidArgument(format!(
            "{ctx} column runs total width {sum_nx} does not match expected out_nx={expected_out_nx}"
        )));
    }
    Ok(())
}

#[inline]
fn checked_2d_out_len(
    n_outer: usize,
    out_ny: usize,
    out_nx: usize,
    ctx: &str,
) -> Result<(usize, usize)> {
    let out_frame_len = out_ny.checked_mul(out_nx).ok_or_else(|| {
        FullposError::InvalidArgument(format!("{ctx} output frame size overflows usize"))
    })?;
    let total_out = n_outer.checked_mul(out_frame_len).ok_or_else(|| {
        FullposError::InvalidArgument(format!("{ctx} output total size overflows usize"))
    })?;
    Ok((out_frame_len, total_out))
}

fn validate_reduced_gaussian_plan(
    n_outer: usize,
    npts_in: usize,
    plan: &ReducedGaussianCropPlan,
) -> Result<(usize, bool)> {
    let out_npts = plan.out_npts;
    let total_out = n_outer.checked_mul(out_npts).ok_or_else(|| {
        FullposError::InvalidArgument(
            "crop_reduced_gaussian_batch output total size overflows usize".to_string(),
        )
    })?;
    let mut sum_count = 0usize;
    let mut contiguous = true;
    for (idx, r) in plan.rows.iter().enumerate() {
        if r.n_ring == 0 || r.k_start >= r.n_ring || r.count > r.n_ring {
            return Err(FullposError::InvalidArgument(format!(
                "crop_reduced_gaussian_batch row[{idx}] invalid ring parameters (k_start={}, count={}, n_ring={})",
                r.k_start, r.count, r.n_ring
            )));
        }
        if r.src_row_offset
            .checked_add(r.n_ring)
            .is_none_or(|e| e > npts_in)
        {
            return Err(FullposError::InvalidArgument(format!(
                "crop_reduced_gaussian_batch row[{idx}] source range [{}, +{}) out of bounds for npts_in={npts_in}",
                r.src_row_offset, r.n_ring
            )));
        }
        if r.out_row_offset
            .checked_add(r.count)
            .is_none_or(|e| e > out_npts)
        {
            return Err(FullposError::InvalidArgument(format!(
                "crop_reduced_gaussian_batch row[{idx}] output range [{}, +{}) out of bounds for out_npts={out_npts}",
                r.out_row_offset, r.count
            )));
        }
        if r.out_row_offset != sum_count {
            contiguous = false;
        }
        sum_count = sum_count.checked_add(r.count).ok_or_else(|| {
            FullposError::InvalidArgument(
                "crop_reduced_gaussian_batch total row count overflows usize".to_string(),
            )
        })?;
        if sum_count > out_npts {
            return Err(FullposError::InvalidArgument(format!(
                "crop_reduced_gaussian_batch total row count {sum_count} exceeds out_npts={out_npts}"
            )));
        }
    }
    Ok((total_out, contiguous))
}

// ---------------------------------------------------------------------------
// 1. Regular 2D (LL / F*) Cropping & Longitude Shifting
// ---------------------------------------------------------------------------

/// Pre-resolved `O(nlat + nlon)` crop plan for a regular 2D `(nlat, nlon)` grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Regular2DCropPlan {
    /// Source latitude row indices retained (preserving source N->S or S->N order).
    pub lat_indices: Vec<usize>,
    /// Source longitude column indices retained in monotonic west-to-east order.
    pub lon_indices: Vec<usize>,
    /// Contiguous column runs `(src_col_start, count)` covering `lon_indices` when
    /// `lon_indices` consists of 1 or 2 contiguous slices (`empty` only for irregular axes).
    pub lon_runs: Vec<(usize, usize)>,
    /// Output 1D latitude axis in degrees (`len == lat_indices.len()`).
    pub out_lats: Vec<f64>,
    /// Output 1D monotonic west-to-east longitude axis in degrees (`len == lon_indices.len()`).
    pub out_lons: Vec<f64>,
}

fn build_contiguous_runs(indices: &[usize]) -> Vec<(usize, usize)> {
    if indices.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::with_capacity(2);
    let mut start = indices[0];
    let mut len = 1usize;
    for &idx in &indices[1..] {
        if idx == start + len {
            len += 1;
        } else {
            runs.push((start, len));
            start = idx;
            len = 1;
        }
    }
    runs.push((start, len));
    runs
}

#[inline]
fn has_duplicate_cyclic_seam(lons: &[f64], lon_tol: f64, seam_tol: f64) -> bool {
    let n = lons.len();
    if n < 2 {
        return false;
    }
    let first = lons[0];
    let last = lons[n - 1];
    first.is_finite()
        && last.is_finite()
        && (last - first).abs() > 360.0 - seam_tol
        && (wrap_lon_0_360_tol(first, lon_tol) - wrap_lon_0_360_tol(last, lon_tol)).abs() < seam_tol
}

/// Resolve `O(nlat + nlon)` indices, contiguous runs, and output coordinates for a regular 2D crop.
pub fn plan_regular_2d_crop(
    lats: &[f64],
    lons: &[f64],
    area: AreaBox,
) -> Result<Regular2DCropPlan> {
    if lats.is_empty() || lons.is_empty() {
        return Err(FullposError::InvalidGrid(
            "regular 2D grid latitudes and longitudes must be non-empty".to_string(),
        ));
    }

    let lat_tol = runtime_config::area_lat_tol();
    let lon_tol = runtime_config::area_lon_tol();
    let seam_tol = runtime_config::area_seam_tol();

    let mut lat_indices = Vec::new();
    let mut out_lats = Vec::new();
    for (i, &lat) in lats.iter().enumerate() {
        if area.contains_lat_tol(lat, lat_tol) {
            lat_indices.push(i);
            out_lats.push(lat);
        }
    }
    if lat_indices.is_empty() {
        return Err(FullposError::InvalidArgument(format!(
            "no grid points fall inside area ({}, {}, {}, {})",
            area.north, area.west, area.south, area.east
        )));
    }

    let nlon = lons.len();
    let dup_seam = has_duplicate_cyclic_seam(lons, lon_tol, seam_tol);
    let preserve_dup_seam = dup_seam
        && area.is_full_lon
        && (wrap_lon_0_360_tol(lons[0], lon_tol) - wrap_lon_0_360_tol(area.west, lon_tol)).abs()
            < seam_tol
        && lons[nlon - 1] > lons[0];

    let (lon_indices, out_lons) = if preserve_dup_seam {
        let idx: Vec<usize> = (0..nlon).collect();
        let first_wrapped = wrap_lon_from_west_tol(lons[0], area.west, lon_tol);
        let vals: Vec<f64> = lons
            .iter()
            .enumerate()
            .map(|(k, &lon)| {
                if k + 1 == nlon {
                    first_wrapped + 360.0
                } else {
                    wrap_lon_from_west_tol(lon, area.west, lon_tol)
                }
            })
            .collect();
        (idx, vals)
    } else {
        let effective_nlon = if dup_seam { nlon - 1 } else { nlon };
        let mut pairs: Vec<(usize, f64)> = Vec::with_capacity(effective_nlon);
        for (j, &lon) in lons[..effective_nlon].iter().enumerate() {
            if let Some(lon_out) = area.map_lon_tol(lon, lon_tol) {
                pairs.push((j, lon_out));
            }
        }
        if pairs.is_empty() {
            return Err(FullposError::InvalidArgument(format!(
                "no grid points fall inside area ({}, {}, {}, {})",
                area.north, area.west, area.south, area.east
            )));
        }

        // Fast O(m) monotonic unwrap/rotation for ascending or descending longitude axes.
        if pairs.len() >= 2 {
            let is_descending_src = effective_nlon >= 2 && lons[effective_nlon - 1] < lons[0];
            if is_descending_src {
                pairs.reverse();
            }
            let min_pos = pairs
                .iter()
                .enumerate()
                .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
                .map(|(pos, _)| pos)
                .unwrap_or(0);
            if min_pos > 0 {
                pairs.rotate_left(min_pos);
            }
            let is_monotonic = pairs.windows(2).all(|w| w[0].1 <= w[1].1 + lon_tol);
            if !is_monotonic {
                pairs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            }
        }

        let mut idx = Vec::with_capacity(pairs.len());
        let mut vals = Vec::with_capacity(pairs.len());
        for (j, lon_out) in pairs {
            idx.push(j);
            vals.push(lon_out);
        }
        (idx, vals)
    };

    let runs = build_contiguous_runs(&lon_indices);
    let lon_runs = if runs.len() <= 2 { runs } else { Vec::new() };

    Ok(Regular2DCropPlan {
        lat_indices,
        lon_indices,
        lon_runs,
        out_lats,
        out_lons,
    })
}

#[inline]
fn gather_regular_row<T: Copy>(
    src_row: &[T],
    dst_row: &mut [T],
    lon_runs: &[(usize, usize)],
    lon_indices: &[usize],
) {
    if !lon_runs.is_empty() {
        let mut out_off = 0usize;
        for &(col_start, count) in lon_runs {
            dst_row[out_off..out_off + count]
                .copy_from_slice(&src_row[col_start..col_start + count]);
            out_off += count;
        }
    } else {
        for (dst, &col) in dst_row.iter_mut().zip(lon_indices.iter()) {
            *dst = src_row[col];
        }
    }
}

/// Execute single-pass Rayon batched 2D crop / cyclic-wrap gather on regular `(n_outer, nlat, nlon)` data.
pub fn crop_regular_2d_batch<T: ZeroAllocFloat>(
    values: &[T],
    n_outer: usize,
    nlat: usize,
    nlon: usize,
    plan: &Regular2DCropPlan,
) -> Result<Vec<T>> {
    let in_frame_len = nlat.checked_mul(nlon).ok_or_else(|| {
        FullposError::InvalidArgument(
            "crop_regular_2d_batch input frame size overflows usize".to_string(),
        )
    })?;
    validate_outer_batch(values, n_outer, in_frame_len, "crop_regular_2d_batch")?;
    for (pos, &r_src) in plan.lat_indices.iter().enumerate() {
        if r_src >= nlat {
            return Err(FullposError::InvalidArgument(format!(
                "crop_regular_2d_batch lat_indices[{pos}] = {r_src} out of bounds for nlat={nlat}"
            )));
        }
    }
    for (pos, &c_src) in plan.lon_indices.iter().enumerate() {
        if c_src >= nlon {
            return Err(FullposError::InvalidArgument(format!(
                "crop_regular_2d_batch lon_indices[{pos}] = {c_src} out of bounds for nlon={nlon}"
            )));
        }
    }
    let out_nlat = plan.lat_indices.len();
    let out_nlon = plan.lon_indices.len();
    if !plan.lon_runs.is_empty() {
        validate_col_runs(&plan.lon_runs, nlon, out_nlon, "crop_regular_2d_batch")?;
    }
    let (out_frame_len, total_out) =
        checked_2d_out_len(n_outer, out_nlat, out_nlon, "crop_regular_2d_batch")?;
    let mut out = T::vec_zeroed(total_out);
    if total_out == 0 {
        return Ok(out);
    }

    let lat_indices = &plan.lat_indices;
    let lon_runs = &plan.lon_runs;
    let lon_indices = &plan.lon_indices;

    if should_parallelize(total_out) {
        out.par_chunks_mut(out_nlon)
            .enumerate()
            .for_each(|(global_row, dst_row)| {
                let frame = global_row / out_nlat;
                let r_out = global_row % out_nlat;
                let r_src = lat_indices[r_out];
                let src_off = frame * in_frame_len + r_src * nlon;
                let src_row = &values[src_off..src_off + nlon];
                gather_regular_row(src_row, dst_row, lon_runs, lon_indices);
            });
    } else {
        for frame in 0..n_outer {
            let in_base = frame * in_frame_len;
            let out_base = frame * out_frame_len;
            for (r_out, &r_src) in lat_indices.iter().enumerate() {
                let src_off = in_base + r_src * nlon;
                let dst_off = out_base + r_out * out_nlon;
                gather_regular_row(
                    &values[src_off..src_off + nlon],
                    &mut out[dst_off..dst_off + out_nlon],
                    lon_runs,
                    lon_indices,
                );
            }
        }
    }

    Ok(out)
}

/// Fused single-pass Rayon longitude cyclic roll for regular 2D `(n_outer, nlat, nlon)` grids.
///
/// Reorders columns to be monotonic west-to-east in `[target_west, target_west + 360.0)`
/// without intermediate `np.roll` or `meshgrid` allocations.
pub fn roll_regular_longitude_batch<T: ZeroAllocFloat>(
    values: &[T],
    n_outer: usize,
    nlat: usize,
    nlon: usize,
    lons: &[f64],
    target_west: f64,
) -> Result<(Vec<T>, Vec<f64>)> {
    if lons.len() != nlon {
        return Err(FullposError::dim_mismatch(
            format!("longitudes length {nlon}"),
            format!("{}", lons.len()),
        ));
    }
    if !target_west.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "target_west must be finite, got {target_west}"
        )));
    }
    if nlon == 0 || nlat == 0 {
        return Err(FullposError::InvalidGrid(
            "regular 2D grid dimensions must be non-empty".to_string(),
        ));
    }
    validate_outer_batch(values, n_outer, nlat * nlon, "roll_regular_longitude_batch")?;

    let lon_tol = runtime_config::area_lon_tol();
    let seam_tol = runtime_config::area_seam_tol();
    let dup_seam = has_duplicate_cyclic_seam(lons, lon_tol, seam_tol);
    let n_eff = if dup_seam { nlon - 1 } else { nlon };

    let mut pairs: Vec<(usize, f64)> = lons[..n_eff]
        .iter()
        .enumerate()
        .map(|(j, &lon)| (j, wrap_lon_from_west_tol(lon, target_west, lon_tol)))
        .collect();

    let is_descending = n_eff >= 2 && lons[n_eff - 1] < lons[0];
    if is_descending {
        pairs.reverse();
    }
    let min_pos = pairs
        .iter()
        .enumerate()
        .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
        .map(|(pos, _)| pos)
        .unwrap_or(0);
    if min_pos > 0 {
        pairs.rotate_left(min_pos);
    }

    let is_monotonic = pairs.windows(2).all(|w| w[0].1 <= w[1].1 + lon_tol);
    if !is_monotonic {
        pairs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    }

    let mut out_lons = Vec::with_capacity(nlon);
    let mut perm = Vec::with_capacity(n_eff);
    for &(j, lon_val) in &pairs {
        perm.push(j);
        out_lons.push(lon_val);
    }
    if dup_seam {
        out_lons.push(out_lons[0] + 360.0);
    }

    let runs = build_contiguous_runs(&perm);
    let fast_runs = if runs.len() <= 2 { Some(runs) } else { None };

    let total = n_outer * nlat * nlon;
    let mut out = T::vec_zeroed(total);
    if total == 0 {
        return Ok((out, out_lons));
    }

    let copy_row = |src_row: &[T], dst_row: &mut [T]| {
        if let Some(ref r) = fast_runs {
            let mut off = 0usize;
            for &(start, count) in r {
                dst_row[off..off + count].copy_from_slice(&src_row[start..start + count]);
                off += count;
            }
        } else {
            for (dst, &src_col) in dst_row[..n_eff].iter_mut().zip(perm.iter()) {
                *dst = src_row[src_col];
            }
        }
        if dup_seam {
            dst_row[n_eff] = dst_row[0];
        }
    };

    if should_parallelize(total) {
        out.par_chunks_mut(nlon)
            .enumerate()
            .for_each(|(row_idx, dst_row)| {
                let off = row_idx * nlon;
                copy_row(&values[off..off + nlon], dst_row);
            });
    } else {
        for (dst_row, src_row) in out.chunks_exact_mut(nlon).zip(values.chunks_exact(nlon)) {
            copy_row(src_row, dst_row);
        }
    }

    Ok((out, out_lons))
}

// ---------------------------------------------------------------------------
// 2. Reduced Gaussian (O* / N*) Cropping & Longitude Shifting
// ---------------------------------------------------------------------------

/// Per-ring descriptor for a cropped reduced Gaussian (`O*`/`N*`) subdomain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReducedGaussianCropRow {
    /// Original global/input ring index (`0..nlat`).
    pub src_ring_idx: usize,
    /// Flat offset of this ring in the input packed buffer.
    pub src_row_offset: usize,
    /// Starting index inside the input ring (`0..n_ring`).
    pub k_start: usize,
    /// Number of retained longitude points on this ring.
    pub count: usize,
    /// Total points on the input ring (`pl_in[src_ring_idx]`).
    pub n_ring: usize,
    /// Flat offset of this ring in the output packed buffer.
    pub out_row_offset: usize,
    /// Latitude of this ring in degrees.
    pub lat_deg: f64,
    /// Canonical longitude step `360.0 / n_global_ring` in degrees.
    pub dlon_deg: f64,
    /// Starting unwrapped longitude in degrees for `k = 0` of this output row.
    pub out_lon_first: f64,
}

/// Pre-resolved `O(nlat)` crop plan for reduced Gaussian grids (zero full-grid lat/lon allocation).
#[derive(Debug, Clone, PartialEq)]
pub struct ReducedGaussianCropPlan {
    pub rows: Vec<ReducedGaussianCropRow>,
    pub pl_out: Vec<usize>,
    pub out_npts: usize,
    pub west: f64,
}

#[inline]
fn canonical_ring_k_start(n: usize, dlon: f64, west: f64, lon_tol: f64) -> usize {
    let w0 = wrap_lon_0_360_tol(west, lon_tol);
    let mut k = (((w0 - lon_tol) / dlon).ceil().max(0.0) as usize) % n;
    let d_curr = ((k as f64) * dlon - west).rem_euclid(360.0);
    let d_curr = if d_curr >= 360.0 - lon_tol {
        0.0
    } else {
        d_curr
    };
    let k_prev = (k + n - 1) % n;
    let d_prev = ((k_prev as f64) * dlon - west).rem_euclid(360.0);
    let d_prev = if d_prev >= 360.0 - lon_tol {
        0.0
    } else {
        d_prev
    };
    if d_prev < d_curr {
        k = k_prev;
    } else {
        let k_next = (k + 1) % n;
        let d_next = ((k_next as f64) * dlon - west).rem_euclid(360.0);
        let d_next = if d_next >= 360.0 - lon_tol {
            0.0
        } else {
            d_next
        };
        if d_next < d_curr {
            k = k_next;
        }
    }
    k
}

#[inline]
fn resolve_canonical_ring_run(
    n: usize,
    k0_shift: usize,
    area: &AreaBox,
    lon_tol: f64,
) -> Option<(usize, usize, f64)> {
    let dlon = 360.0 / (n as f64);
    let k_canon = canonical_ring_k_start(n, dlon, area.west, lon_tol);
    let first_lon = (k_canon as f64) * dlon;
    let lon_first_out = area.map_lon_tol(first_lon, lon_tol)?;

    let mut count = if area.is_full_lon {
        n
    } else {
        let mut d0 = (first_lon - area.west).rem_euclid(360.0);
        if d0 >= 360.0 - lon_tol || d0.abs() <= lon_tol {
            d0 = 0.0;
        }
        let rem = (area.span_lon + lon_tol - d0).max(0.0);
        (1 + (rem / dlon).floor() as usize).min(n)
    };

    while count > 0
        && area
            .map_lon_tol((((k_canon + count - 1) % n) as f64) * dlon, lon_tol)
            .is_none()
    {
        count -= 1;
    }
    while count < n
        && area
            .map_lon_tol((((k_canon + count) % n) as f64) * dlon, lon_tol)
            .is_some()
    {
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let buf_start = (k_canon + n - (k0_shift % n)) % n;
    Some((buf_start, count, lon_first_out))
}

/// Resolve `O(nlat)` crop plan for a global (or shifted global) reduced Gaussian grid (`O*`/`N*`)
/// without materializing full-grid latitude/longitude arrays.
pub fn plan_reduced_gaussian_crop(
    ring_lats: &[f64],
    pl: &[usize],
    ring_first_lons: Option<&[f64]>,
    area: AreaBox,
) -> Result<ReducedGaussianCropPlan> {
    let nlat = pl.len();
    if ring_lats.len() != nlat {
        return Err(FullposError::dim_mismatch(
            format!("ring_lats length {nlat}"),
            format!("{}", ring_lats.len()),
        ));
    }
    if let Some(first_lons) = ring_first_lons {
        if first_lons.len() != nlat {
            return Err(FullposError::dim_mismatch(
                format!("ring_first_lons length {nlat}"),
                format!("{}", first_lons.len()),
            ));
        }
    }

    let lat_tol = runtime_config::area_lat_tol();
    let lon_tol = runtime_config::area_lon_tol();

    let mut rows = Vec::new();
    let mut pl_out = Vec::new();
    let mut src_offset = 0usize;
    let mut out_offset = 0usize;

    for (j, &n) in pl.iter().enumerate() {
        if n == 0 {
            return Err(FullposError::InvalidGrid(format!(
                "pl[{j}] must be positive, got 0"
            )));
        }
        let lat = ring_lats[j];
        if area.contains_lat_tol(lat, lat_tol) {
            let dlon = 360.0 / (n as f64);
            let k0_shift = match ring_first_lons {
                Some(first_lons) => {
                    let w = wrap_lon_0_360_tol(first_lons[j], lon_tol);
                    (w / dlon).round() as usize % n
                }
                None => 0,
            };
            if let Some((buf_start, count, lon_first_out)) =
                resolve_canonical_ring_run(n, k0_shift, &area, lon_tol)
            {
                rows.push(ReducedGaussianCropRow {
                    src_ring_idx: j,
                    src_row_offset: src_offset,
                    k_start: buf_start,
                    count,
                    n_ring: n,
                    out_row_offset: out_offset,
                    lat_deg: lat,
                    dlon_deg: dlon,
                    out_lon_first: lon_first_out,
                });
                pl_out.push(count);
                out_offset += count;
            }
        }
        src_offset += n;
    }

    if out_offset == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "no reduced Gaussian points fall inside area ({}, {}, {}, {})",
            area.north, area.west, area.south, area.east
        )));
    }

    Ok(ReducedGaussianCropPlan {
        rows,
        pl_out,
        out_npts: out_offset,
        west: area.west,
    })
}

/// Resolve `O(nlat)` crop plan for an already-cropped sub-area reduced Gaussian grid from
/// per-ring `ring_lats`, per-ring `pl`, and per-ring `(ring_first_lons, ring_dlons)`.
pub fn plan_reduced_subgrid_crop(
    ring_lats: &[f64],
    pl: &[usize],
    ring_first_lons: &[f64],
    ring_dlons: &[f64],
    area: AreaBox,
) -> Result<ReducedGaussianCropPlan> {
    let nlat = pl.len();
    if ring_lats.len() != nlat || ring_first_lons.len() != nlat || ring_dlons.len() != nlat {
        return Err(FullposError::dim_mismatch(
            format!("per-ring metadata length {nlat}"),
            format!(
                "lats={}, first_lons={}, dlons={}",
                ring_lats.len(),
                ring_first_lons.len(),
                ring_dlons.len()
            ),
        ));
    }
    let lat_tol = runtime_config::area_lat_tol();
    let lon_tol = runtime_config::area_lon_tol();

    let mut rows = Vec::new();
    let mut pl_out = Vec::new();
    let mut src_offset = 0usize;
    let mut out_offset = 0usize;

    for (j, &n) in pl.iter().enumerate() {
        if n == 0 {
            return Err(FullposError::InvalidGrid(format!(
                "pl[{j}] must be positive, got 0"
            )));
        }
        let lat = ring_lats[j];
        let dlon = ring_dlons[j];
        let lon0 = ring_first_lons[j];
        if area.contains_lat_tol(lat, lat_tol) {
            let mut matched: Vec<(usize, f64)> = Vec::new();
            for k in 0..n {
                let lon = lon0 + (k as f64) * dlon;
                if let Some(lon_out) = area.map_lon_tol(lon, lon_tol) {
                    matched.push((k, lon_out));
                }
            }
            if !matched.is_empty() {
                if matched.len() >= 2 {
                    let min_pos = matched
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
                        .map(|(p, _)| p)
                        .unwrap_or(0);
                    if min_pos > 0 {
                        matched.rotate_left(min_pos);
                    }
                    let tol = 1.0e-5 * dlon.abs().max(1.0);
                    let contiguous = matched.windows(2).all(|w| {
                        w[1].0 == (w[0].0 + 1) % n && ((w[1].1 - w[0].1) - dlon).abs() <= tol
                    });
                    if !contiguous {
                        return Err(FullposError::InvalidGrid(
                            "disjoint_subgrid: reduced subgrid crop spans a missing longitude gap"
                                .to_string(),
                        ));
                    }
                }
                let k_start = matched[0].0;
                let lon_first_out = matched[0].1;
                let count = matched.len();
                rows.push(ReducedGaussianCropRow {
                    src_ring_idx: j,
                    src_row_offset: src_offset,
                    k_start,
                    count,
                    n_ring: n,
                    out_row_offset: out_offset,
                    lat_deg: lat,
                    dlon_deg: dlon,
                    out_lon_first: lon_first_out,
                });
                pl_out.push(count);
                out_offset += count;
            }
        }
        src_offset += n;
    }

    if out_offset == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "no reduced Gaussian points fall inside area ({}, {}, {}, {})",
            area.north, area.west, area.south, area.east
        )));
    }

    Ok(ReducedGaussianCropPlan {
        rows,
        pl_out,
        out_npts: out_offset,
        west: area.west,
    })
}

#[inline]
fn gather_reduced_row<T: Copy>(src_ring: &[T], dst_ring: &mut [T], k_start: usize, count: usize) {
    let n = src_ring.len();
    if k_start + count <= n {
        dst_ring.copy_from_slice(&src_ring[k_start..k_start + count]);
    } else {
        let first = n - k_start;
        dst_ring[..first].copy_from_slice(&src_ring[k_start..n]);
        dst_ring[first..].copy_from_slice(&src_ring[..count - first]);
    }
}

/// Execute single-pass Rayon batched gather for a reduced Gaussian crop plan.
pub fn crop_reduced_gaussian_batch<T: ZeroAllocFloat>(
    values: &[T],
    n_outer: usize,
    npts_in: usize,
    plan: &ReducedGaussianCropPlan,
) -> Result<Vec<T>> {
    validate_outer_batch(values, n_outer, npts_in, "crop_reduced_gaussian_batch")?;
    let (total_out, rows_contiguous) = validate_reduced_gaussian_plan(n_outer, npts_in, plan)?;
    let out_npts = plan.out_npts;
    let mut out = T::vec_zeroed(total_out);
    if total_out == 0 {
        return Ok(out);
    }

    let rows = &plan.rows;
    if n_outer >= 4 && should_parallelize(total_out) {
        out.par_chunks_mut(out_npts)
            .enumerate()
            .for_each(|(frame, dst_frame)| {
                let src_frame = &values[frame * npts_in..(frame + 1) * npts_in];
                for r in rows {
                    let src_ring = &src_frame[r.src_row_offset..r.src_row_offset + r.n_ring];
                    let dst_ring = &mut dst_frame[r.out_row_offset..r.out_row_offset + r.count];
                    gather_reduced_row(src_ring, dst_ring, r.k_start, r.count);
                }
            });
    } else if rows_contiguous && should_parallelize(total_out) {
        for frame in 0..n_outer {
            let src_frame = &values[frame * npts_in..(frame + 1) * npts_in];
            let mut rest = &mut out[frame * out_npts..(frame + 1) * out_npts];
            let mut slices = Vec::with_capacity(rows.len());
            for r in rows {
                let (head, tail) = rest.split_at_mut(r.count);
                slices.push((r, head));
                rest = tail;
            }
            slices.into_par_iter().for_each(|(r, dst_ring)| {
                let src_ring = &src_frame[r.src_row_offset..r.src_row_offset + r.n_ring];
                gather_reduced_row(src_ring, dst_ring, r.k_start, r.count);
            });
        }
    } else {
        for frame in 0..n_outer {
            let src_frame = &values[frame * npts_in..(frame + 1) * npts_in];
            let dst_frame = &mut out[frame * out_npts..(frame + 1) * out_npts];
            for r in rows {
                let src_ring = &src_frame[r.src_row_offset..r.src_row_offset + r.n_ring];
                let dst_ring = &mut dst_frame[r.out_row_offset..r.out_row_offset + r.count];
                gather_reduced_row(src_ring, dst_ring, r.k_start, r.count);
            }
        }
    }

    Ok(out)
}

/// Materialize exact cropped `(lat_deg, lon_deg)` 1D vectors from a [`ReducedGaussianCropPlan`].
pub fn materialize_reduced_gaussian_crop_coords(
    plan: &ReducedGaussianCropPlan,
) -> (Vec<f64>, Vec<f64>) {
    let n = plan.out_npts;
    let mut out_lats = f64::vec_zeroed(n);
    let mut out_lons = f64::vec_zeroed(n);
    if n == 0 {
        return (out_lats, out_lons);
    }

    let lon_tol = runtime_config::area_lon_tol();
    let fill_row = |r: &ReducedGaussianCropRow, dlat: &mut [f64], dlon: &mut [f64]| {
        dlat.fill(r.lat_deg);
        for (k, slot) in dlon.iter_mut().enumerate() {
            let mut val = r.out_lon_first + (k as f64) * r.dlon_deg;
            if val.abs() <= lon_tol {
                val = 0.0;
            }
            *slot = val;
        }
    };

    if should_parallelize(n) {
        let mut lat_rest = out_lats.as_mut_slice();
        let mut lon_rest = out_lons.as_mut_slice();
        let mut pairs = Vec::with_capacity(plan.rows.len());
        for r in &plan.rows {
            let (lh, lt) = lat_rest.split_at_mut(r.count);
            let (nh, nt) = lon_rest.split_at_mut(r.count);
            pairs.push((r, lh, nh));
            lat_rest = lt;
            lon_rest = nt;
        }
        pairs
            .into_par_iter()
            .for_each(|(r, dlat, dlon)| fill_row(r, dlat, dlon));
    } else {
        for r in &plan.rows {
            let dlat = &mut out_lats[r.out_row_offset..r.out_row_offset + r.count];
            let dlon = &mut out_lons[r.out_row_offset..r.out_row_offset + r.count];
            fill_row(r, dlat, dlon);
        }
    }

    (out_lats, out_lons)
}

/// Per-ring cyclic longitude shift for reduced Gaussian (`O*`/`N*`) grids,
/// preserving monotonic west-to-east ring longitudes in `[target_west, target_west + 360.0)`.
pub fn shift_reduced_gaussian_longitude_batch<T: ZeroAllocFloat>(
    values: &[T],
    n_outer: usize,
    npts: usize,
    pl: &[usize],
    ring_first_lons: Option<&[f64]>,
    target_west: f64,
    compute_coords: bool,
) -> Result<(Vec<T>, Option<Vec<f64>>)> {
    if !target_west.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "target_west must be finite, got {target_west}"
        )));
    }
    if pl.is_empty() {
        return Err(FullposError::InvalidGrid(
            "reduced Gaussian pl must be non-empty".to_string(),
        ));
    }
    if let Some(first_lons) = ring_first_lons {
        if first_lons.len() != pl.len() {
            return Err(FullposError::dim_mismatch(
                format!("ring_first_lons length {}", pl.len()),
                format!("{}", first_lons.len()),
            ));
        }
    }

    #[derive(Clone, Copy)]
    struct ShiftRing {
        row_offset: usize,
        n: usize,
        shift: usize,
        dlon: f64,
        out_first_lon: f64,
    }

    let lon_tol = runtime_config::area_lon_tol();
    let mut rings = Vec::with_capacity(pl.len());
    let mut offset = 0usize;
    for (j, &n) in pl.iter().enumerate() {
        if n == 0 {
            return Err(FullposError::InvalidGrid(format!(
                "pl[{j}] must be positive, got 0"
            )));
        }
        let dlon = 360.0 / (n as f64);
        let k0 = match ring_first_lons {
            Some(first_lons) => {
                (wrap_lon_0_360_tol(first_lons[j], lon_tol) / dlon).round() as usize % n
            }
            None => 0,
        };
        let k1 = canonical_ring_k_start(n, dlon, target_west, lon_tol);
        let shift = (k1 + n - k0) % n;
        let out_first_lon = wrap_lon_from_west_tol((k1 as f64) * dlon, target_west, lon_tol);
        rings.push(ShiftRing {
            row_offset: offset,
            n,
            shift,
            dlon,
            out_first_lon,
        });
        offset += n;
    }

    if offset != npts {
        return Err(FullposError::dim_mismatch(
            format!("sum(pl) = {offset} grid points"),
            format!("{npts} grid points"),
        ));
    }
    validate_outer_batch(
        values,
        n_outer,
        npts,
        "shift_reduced_gaussian_longitude_batch",
    )?;

    let total = n_outer * npts;
    let mut out = T::vec_zeroed(total);
    if total > 0 {
        if n_outer >= 4 && should_parallelize(total) {
            out.par_chunks_mut(npts)
                .enumerate()
                .for_each(|(frame, dst_frame)| {
                    let src_frame = &values[frame * npts..(frame + 1) * npts];
                    for r in &rings {
                        let src_ring = &src_frame[r.row_offset..r.row_offset + r.n];
                        let dst_ring = &mut dst_frame[r.row_offset..r.row_offset + r.n];
                        gather_reduced_row(src_ring, dst_ring, r.shift, r.n);
                    }
                });
        } else if should_parallelize(total) {
            for frame in 0..n_outer {
                let src_frame = &values[frame * npts..(frame + 1) * npts];
                let mut rest = &mut out[frame * npts..(frame + 1) * npts];
                let mut slices = Vec::with_capacity(rings.len());
                for r in &rings {
                    let (head, tail) = rest.split_at_mut(r.n);
                    slices.push((r, head));
                    rest = tail;
                }
                slices.into_par_iter().for_each(|(r, dst_ring)| {
                    let src_ring = &src_frame[r.row_offset..r.row_offset + r.n];
                    gather_reduced_row(src_ring, dst_ring, r.shift, r.n);
                });
            }
        } else {
            for frame in 0..n_outer {
                let src_frame = &values[frame * npts..(frame + 1) * npts];
                let dst_frame = &mut out[frame * npts..(frame + 1) * npts];
                for r in &rings {
                    let src_ring = &src_frame[r.row_offset..r.row_offset + r.n];
                    let dst_ring = &mut dst_frame[r.row_offset..r.row_offset + r.n];
                    gather_reduced_row(src_ring, dst_ring, r.shift, r.n);
                }
            }
        }
    }

    let out_lons = if compute_coords {
        let mut lons = f64::vec_zeroed(npts);
        let fill_ring_lons = |r: &ShiftRing, dst: &mut [f64]| {
            for (k, slot) in dst.iter_mut().enumerate() {
                let mut val = r.out_first_lon + (k as f64) * r.dlon;
                if val.abs() <= lon_tol {
                    val = 0.0;
                }
                *slot = val;
            }
        };
        if should_parallelize(npts) {
            let mut rest = lons.as_mut_slice();
            let mut slices = Vec::with_capacity(rings.len());
            for r in &rings {
                let (head, tail) = rest.split_at_mut(r.n);
                slices.push((r, head));
                rest = tail;
            }
            slices
                .into_par_iter()
                .for_each(|(r, dst)| fill_ring_lons(r, dst));
        } else {
            for r in &rings {
                fill_ring_lons(r, &mut lons[r.row_offset..r.row_offset + r.n]);
            }
        }
        Some(lons)
    } else {
        None
    };

    Ok((out, out_lons))
}

// ---------------------------------------------------------------------------
// 3. HEALPix (H* / HN*) & UnstructuredGrid Cropping
// ---------------------------------------------------------------------------

/// Scan 1D `(lats, lons)` in Rayon parallel chunks and return matching `(indices, out_lats, out_lons)`.
pub fn plan_indexed_1d_crop(
    lats: &[f64],
    lons: &[f64],
    area: AreaBox,
) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>)> {
    let n = lats.len();
    if lons.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("lons length {n}"),
            format!("{}", lons.len()),
        ));
    }
    if n == 0 {
        return Err(FullposError::InvalidGrid(
            "1D coordinates must be non-empty".to_string(),
        ));
    }

    let lat_tol = runtime_config::area_lat_tol();
    let lon_tol = runtime_config::area_lon_tol();

    let (indices, out_lats, out_lons) = if should_parallelize(n) {
        const CHUNK: usize = 4_096;
        let chunks: Vec<(Vec<usize>, Vec<f64>, Vec<f64>)> = lats
            .par_chunks(CHUNK)
            .zip(lons.par_chunks(CHUNK))
            .enumerate()
            .map(|(cidx, (lat_c, lon_c))| {
                let base = cidx * CHUNK;
                let mut idxs = Vec::new();
                let mut lts = Vec::new();
                let mut lns = Vec::new();
                for (k, (&lat, &lon)) in lat_c.iter().zip(lon_c.iter()).enumerate() {
                    if area.contains_lat_tol(lat, lat_tol) {
                        if let Some(lon_out) = area.map_lon_tol(lon, lon_tol) {
                            idxs.push(base + k);
                            lts.push(lat);
                            lns.push(lon_out);
                        }
                    }
                }
                (idxs, lts, lns)
            })
            .collect();
        let total: usize = chunks.iter().map(|c| c.0.len()).sum();
        let mut idxs = Vec::with_capacity(total);
        let mut lts = Vec::with_capacity(total);
        let mut lns = Vec::with_capacity(total);
        for (ci, clt, cln) in chunks {
            idxs.extend(ci);
            lts.extend(clt);
            lns.extend(cln);
        }
        (idxs, lts, lns)
    } else {
        let mut idxs = Vec::new();
        let mut lts = Vec::new();
        let mut lns = Vec::new();
        for (k, (&lat, &lon)) in lats.iter().zip(lons.iter()).enumerate() {
            if area.contains_lat_tol(lat, lat_tol) {
                if let Some(lon_out) = area.map_lon_tol(lon, lon_tol) {
                    idxs.push(k);
                    lts.push(lat);
                    lns.push(lon_out);
                }
            }
        }
        (idxs, lts, lns)
    };

    if indices.is_empty() {
        return Err(FullposError::InvalidArgument(format!(
            "no points fall inside area ({}, {}, {}, {})",
            area.north, area.west, area.south, area.east
        )));
    }
    Ok((indices, out_lats, out_lons))
}

/// Compute matching pixel indices and `(lat_deg, lon_deg)` coordinates for HEALPix `H<N>`/`HN<N>`
/// without full-grid Python/Rust coordinate materialization.
pub fn plan_healpix_crop(
    nside: usize,
    order: HealpixOrder,
    area: AreaBox,
) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>)> {
    let spec = HealpixGridSpec::new(nside, order)?;
    let lat_tol = runtime_config::area_lat_tol();
    let lon_tol = runtime_config::area_lon_tol();

    let (indices, out_lats, out_lons) = match order {
        HealpixOrder::Ring => {
            let mut idxs = Vec::new();
            let mut lts = Vec::new();
            let mut lns = Vec::new();
            for j in 0..spec.nrings {
                let lat_deg = spec.ring_lat_rad(j).to_degrees();
                if !area.contains_lat_tol(lat_deg, lat_tol) {
                    continue;
                }
                let nlon = spec.ring_nlon(j);
                let base = spec.ring_offset(j);
                let step_deg = 360.0 / (nlon as f64);
                let lon0_deg = spec.ring_lon0_rad(j).to_degrees();
                for k in 0..nlon {
                    let lon_deg = lon0_deg + (k as f64) * step_deg;
                    if let Some(lon_out) = area.map_lon_tol(lon_deg, lon_tol) {
                        idxs.push(base + k);
                        lts.push(lat_deg);
                        lns.push(lon_out);
                    }
                }
            }
            (idxs, lts, lns)
        }
        HealpixOrder::Nested => {
            let np = spec.npoints;
            if should_parallelize(np) {
                const CHUNK: usize = 4_096;
                let nchunks = np.div_ceil(CHUNK);
                let chunks: Vec<(Vec<usize>, Vec<f64>, Vec<f64>)> = (0..nchunks)
                    .into_par_iter()
                    .map(|cidx| {
                        let start = cidx * CHUNK;
                        let end = (start + CHUNK).min(np);
                        let mut idxs = Vec::new();
                        let mut lts = Vec::new();
                        let mut lns = Vec::new();
                        for ipix in start..end {
                            let rpix = spec.nest_to_ring(ipix);
                            let (_, _, lat_rad, lon_rad) = spec.ring_pix_coords(rpix);
                            let lat_deg = lat_rad.to_degrees();
                            if area.contains_lat_tol(lat_deg, lat_tol) {
                                if let Some(lon_out) =
                                    area.map_lon_tol(lon_rad.to_degrees(), lon_tol)
                                {
                                    idxs.push(ipix);
                                    lts.push(lat_deg);
                                    lns.push(lon_out);
                                }
                            }
                        }
                        (idxs, lts, lns)
                    })
                    .collect();
                let total: usize = chunks.iter().map(|c| c.0.len()).sum();
                let mut idxs = Vec::with_capacity(total);
                let mut lts = Vec::with_capacity(total);
                let mut lns = Vec::with_capacity(total);
                for (ci, clt, cln) in chunks {
                    idxs.extend(ci);
                    lts.extend(clt);
                    lns.extend(cln);
                }
                (idxs, lts, lns)
            } else {
                let mut idxs = Vec::new();
                let mut lts = Vec::new();
                let mut lns = Vec::new();
                for ipix in 0..np {
                    let rpix = spec.nest_to_ring(ipix);
                    let (_, _, lat_rad, lon_rad) = spec.ring_pix_coords(rpix);
                    let lat_deg = lat_rad.to_degrees();
                    if area.contains_lat_tol(lat_deg, lat_tol) {
                        if let Some(lon_out) = area.map_lon_tol(lon_rad.to_degrees(), lon_tol) {
                            idxs.push(ipix);
                            lts.push(lat_deg);
                            lns.push(lon_out);
                        }
                    }
                }
                (idxs, lts, lns)
            }
        }
    };

    if indices.is_empty() {
        return Err(FullposError::InvalidArgument(format!(
            "no HEALPix points fall inside area ({}, {}, {}, {})",
            area.north, area.west, area.south, area.east
        )));
    }
    Ok((indices, out_lats, out_lons))
}

/// Batched 1D gather across `(n_outer, npts_in)` -> `(n_outer, indices.len())` in native `f32`/`f64`.
pub fn crop_indexed_1d_batch<T: ZeroAllocFloat>(
    values: &[T],
    n_outer: usize,
    npts_in: usize,
    indices: &[usize],
) -> Result<Vec<T>> {
    validate_outer_batch(values, n_outer, npts_in, "crop_indexed_1d_batch")?;
    for (pos, &idx) in indices.iter().enumerate() {
        if idx >= npts_in {
            return Err(FullposError::InvalidArgument(format!(
                "index[{pos}] = {idx} out of bounds for npts_in={npts_in}"
            )));
        }
    }
    let out_npts = indices.len();
    let total_out = n_outer * out_npts;
    let mut out = T::vec_zeroed(total_out);
    if total_out == 0 {
        return Ok(out);
    }

    if n_outer >= 4 && should_parallelize(total_out) {
        out.par_chunks_mut(out_npts)
            .enumerate()
            .for_each(|(frame, dst)| {
                let src = &values[frame * npts_in..(frame + 1) * npts_in];
                for (slot, &idx) in dst.iter_mut().zip(indices.iter()) {
                    *slot = src[idx];
                }
            });
    } else if should_parallelize(total_out) {
        const TILE: usize = 4_096;
        for frame in 0..n_outer {
            let src = &values[frame * npts_in..(frame + 1) * npts_in];
            let dst_frame = &mut out[frame * out_npts..(frame + 1) * out_npts];
            dst_frame
                .par_chunks_mut(TILE)
                .zip(indices.par_chunks(TILE))
                .for_each(|(dst_chunk, idx_chunk)| {
                    for (slot, &idx) in dst_chunk.iter_mut().zip(idx_chunk.iter()) {
                        *slot = src[idx];
                    }
                });
        }
    } else {
        for frame in 0..n_outer {
            let src = &values[frame * npts_in..(frame + 1) * npts_in];
            let dst = &mut out[frame * out_npts..(frame + 1) * out_npts];
            for (slot, &idx) in dst.iter_mut().zip(indices.iter()) {
                *slot = src[idx];
            }
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// 4. ProjectedGrid & CurvilinearGrid (ORCA) 2D Bounding-Index Cutout (mode="bbox")
// ---------------------------------------------------------------------------

/// Tight 2D `(row_start..row_end, col_runs)` bounding-index cutout plan for 2D curvilinear
/// and projected meshes, with optional `periodic_x` circular arc wrapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bbox2DCropPlan {
    pub row_start: usize,
    pub row_end: usize,
    pub col_runs: Vec<(usize, usize)>,
    pub out_ny: usize,
    pub out_nx: usize,
    /// `true` for points inside `area` in `(out_ny, out_nx)` row-major order.
    pub inside_mask: Vec<bool>,
}

/// Find the tightest contiguous column slice(s) covering all `true` entries in `col_any`.
/// When `periodic_x == true`, wraps across the seam by finding the complement of the
/// longest circular gap of `false` columns.
fn resolve_bbox_col_runs(col_any: &[bool], periodic_x: bool) -> Vec<(usize, usize)> {
    let nx = col_any.len();
    if !periodic_x {
        let i_min = col_any.iter().position(|&b| b).unwrap_or(0);
        let i_max = col_any.iter().rposition(|&b| b).unwrap_or(0);
        return vec![(i_min, i_max - i_min + 1)];
    }

    if col_any.iter().all(|&b| b) {
        return vec![(0, nx)];
    }

    // Find the longest circular run of `false`s by scanning 2*nx.
    let mut best_gap_len = 0usize;
    let mut best_gap_end = 0usize; // index of first `true` after the gap (mod nx)
    let mut cur_len = 0usize;
    for step in 0..(2 * nx) {
        let idx = step % nx;
        if !col_any[idx] {
            cur_len += 1;
            if cur_len > best_gap_len && cur_len <= nx {
                best_gap_len = cur_len;
                best_gap_end = (idx + 1) % nx;
            }
        } else {
            cur_len = 0;
        }
    }

    let kept_len = nx - best_gap_len;
    let start = best_gap_end;
    if start + kept_len <= nx {
        vec![(start, kept_len)]
    } else {
        let first_len = nx - start;
        let second_len = kept_len - first_len;
        vec![(start, first_len), (0, second_len)]
    }
}

/// Compute a tight 2D bounding-index cutout plan for a `(ny, nx)` curvilinear or projected mesh.
pub fn plan_2d_bbox_crop(
    lats_2d: &[f64],
    lons_2d: &[f64],
    ny: usize,
    nx: usize,
    area: AreaBox,
    periodic_x: bool,
) -> Result<Bbox2DCropPlan> {
    if ny == 0 || nx == 0 {
        return Err(FullposError::InvalidGrid(
            "2D mesh dimensions must be positive".to_string(),
        ));
    }
    let npts = ny * nx;
    if lats_2d.len() != npts || lons_2d.len() != npts {
        return Err(FullposError::dim_mismatch(
            format!("2D coordinates of shape ({ny}, {nx})"),
            format!("lats={}, lons={}", lats_2d.len(), lons_2d.len()),
        ));
    }

    let lat_tol = runtime_config::area_lat_tol();
    let lon_tol = runtime_config::area_lon_tol();

    let mut row_any = vec![false; ny];
    let mut col_any = vec![false; nx];
    let mut full_inside = vec![false; npts];

    if should_parallelize(npts) {
        full_inside
            .par_chunks_mut(nx)
            .zip(row_any.par_iter_mut())
            .enumerate()
            .for_each(|(j, (dst_row, r_flag))| {
                let off = j * nx;
                let lat_row = &lats_2d[off..off + nx];
                let lon_row = &lons_2d[off..off + nx];
                let mut any = false;
                for i in 0..nx {
                    let ok = area.contains_lat_tol(lat_row[i], lat_tol)
                        && area.map_lon_tol(lon_row[i], lon_tol).is_some();
                    dst_row[i] = ok;
                    any |= ok;
                }
                *r_flag = any;
            });
        for (j, &has_row) in row_any.iter().enumerate() {
            if has_row {
                let off = j * nx;
                for (c, &ok) in col_any.iter_mut().zip(&full_inside[off..off + nx]) {
                    *c |= ok;
                }
            }
        }
    } else {
        for (j, r_flag) in row_any.iter_mut().enumerate() {
            let off = j * nx;
            let mut any = false;
            for (i, c_flag) in col_any.iter_mut().enumerate() {
                let ok = area.contains_lat_tol(lats_2d[off + i], lat_tol)
                    && area.map_lon_tol(lons_2d[off + i], lon_tol).is_some();
                full_inside[off + i] = ok;
                if ok {
                    any = true;
                    *c_flag = true;
                }
            }
            *r_flag = any;
        }
    }

    let Some(row_start) = row_any.iter().position(|&b| b) else {
        return Err(FullposError::InvalidArgument(format!(
            "no 2D mesh points fall inside area ({}, {}, {}, {})",
            area.north, area.west, area.south, area.east
        )));
    };
    let row_end = row_any.iter().rposition(|&b| b).unwrap_or(row_start) + 1;
    let col_runs = resolve_bbox_col_runs(&col_any, periodic_x);

    let out_ny = row_end - row_start;
    let out_nx: usize = col_runs.iter().map(|&(_, c)| c).sum();
    let mut inside_mask = vec![false; out_ny * out_nx];
    for r_out in 0..out_ny {
        let src_off = (row_start + r_out) * nx;
        let dst_off = r_out * out_nx;
        let mut x_off = 0usize;
        for &(c_start, c_len) in &col_runs {
            inside_mask[dst_off + x_off..dst_off + x_off + c_len]
                .copy_from_slice(&full_inside[src_off + c_start..src_off + c_start + c_len]);
            x_off += c_len;
        }
    }

    Ok(Bbox2DCropPlan {
        row_start,
        row_end,
        col_runs,
        out_ny,
        out_nx,
        inside_mask,
    })
}

/// Execute single-pass Rayon 2D bounding-box gather across `(n_outer, ny, nx)` -> `(n_outer, out_ny, out_nx)`.
/// When `mask_outside == true`, points outside the geographic bounding box are filled with `NaN`.
pub fn crop_2d_bbox_batch<T: ZeroAllocFloat>(
    values: &[T],
    n_outer: usize,
    ny: usize,
    nx: usize,
    plan: &Bbox2DCropPlan,
    mask_outside: bool,
) -> Result<Vec<T>> {
    let in_frame_len = ny.checked_mul(nx).ok_or_else(|| {
        FullposError::InvalidArgument(
            "crop_2d_bbox_batch input frame size overflows usize".to_string(),
        )
    })?;
    validate_outer_batch(values, n_outer, in_frame_len, "crop_2d_bbox_batch")?;
    if plan.row_start > plan.row_end || plan.row_end > ny {
        return Err(FullposError::InvalidArgument(format!(
            "crop_2d_bbox_batch invalid row range [{}, {}) for ny={ny}",
            plan.row_start, plan.row_end
        )));
    }
    let expected_ny = plan.row_end - plan.row_start;
    if plan.out_ny != expected_ny {
        return Err(FullposError::InvalidArgument(format!(
            "crop_2d_bbox_batch out_ny={} does not match row_end - row_start ({expected_ny})",
            plan.out_ny
        )));
    }
    validate_col_runs(&plan.col_runs, nx, plan.out_nx, "crop_2d_bbox_batch")?;
    let (out_frame_len, total_out) =
        checked_2d_out_len(n_outer, plan.out_ny, plan.out_nx, "crop_2d_bbox_batch")?;
    if mask_outside && plan.inside_mask.len() != out_frame_len {
        return Err(FullposError::InvalidArgument(format!(
            "crop_2d_bbox_batch inside_mask length {} does not match out_ny * out_nx ({out_frame_len})",
            plan.inside_mask.len()
        )));
    }

    let out_ny = plan.out_ny;
    let out_nx = plan.out_nx;
    let mut out = T::vec_zeroed(total_out);
    if total_out == 0 {
        return Ok(out);
    }

    let nan_val = T::from_f64(f64::NAN);
    let col_runs = &plan.col_runs;
    let row_start = plan.row_start;
    let inside_mask = &plan.inside_mask;

    let copy_masked_row = |src_row: &[T], dst_row: &mut [T], r_out: usize| {
        let mut x_off = 0usize;
        for &(c_start, c_len) in col_runs {
            dst_row[x_off..x_off + c_len].copy_from_slice(&src_row[c_start..c_start + c_len]);
            x_off += c_len;
        }
        if mask_outside {
            let mask_row = &inside_mask[r_out * out_nx..(r_out + 1) * out_nx];
            for (slot, &ok) in dst_row.iter_mut().zip(mask_row.iter()) {
                if !ok {
                    *slot = nan_val;
                }
            }
        }
    };

    if should_parallelize(total_out) {
        out.par_chunks_mut(out_nx)
            .enumerate()
            .for_each(|(global_row, dst_row)| {
                let frame = global_row / out_ny;
                let r_out = global_row % out_ny;
                let src_off = frame * in_frame_len + (row_start + r_out) * nx;
                copy_masked_row(&values[src_off..src_off + nx], dst_row, r_out);
            });
    } else {
        for frame in 0..n_outer {
            let in_base = frame * in_frame_len;
            let out_base = frame * out_frame_len;
            for r_out in 0..out_ny {
                let src_off = in_base + (row_start + r_out) * nx;
                let dst_off = out_base + r_out * out_nx;
                copy_masked_row(
                    &values[src_off..src_off + nx],
                    &mut out[dst_off..dst_off + out_nx],
                    r_out,
                );
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regular_2d_antimeridian_and_prime_meridian_crop() {
        let lats: Vec<f64> = (0..18).map(|j| 85.0 - (j as f64) * 10.0).collect();
        let lons: Vec<f64> = (0..36).map(|i| (i as f64) * 10.0).collect();
        let mut vals = vec![0.0_f64; 2 * 18 * 36];
        for f in 0..2 {
            for j in 0..18 {
                for i in 0..36 {
                    vals[f * 18 * 36 + j * 36 + i] = (f as f64) * 1000.0 + lats[j] + lons[i] * 0.01;
                }
            }
        }

        // Antimeridian crossing [55, 170, 25, -170] -> lons [170, 180, 190]
        let box_am = AreaBox::new(55.0, 170.0, 25.0, -170.0).unwrap();
        let plan_am = plan_regular_2d_crop(&lats, &lons, box_am).unwrap();
        assert_eq!(plan_am.out_lats, vec![55.0, 45.0, 35.0, 25.0]);
        assert_eq!(plan_am.out_lons, vec![170.0, 180.0, 190.0]);
        let out_am = crop_regular_2d_batch(&vals, 2, 18, 36, &plan_am).unwrap();
        assert_eq!(out_am.len(), 2 * 4 * 3);
        assert!((out_am[0] - (55.0 + 1.70)).abs() < 1e-12);
        assert!((out_am[2] - (55.0 + 1.90)).abs() < 1e-12);

        // Prime meridian crossing [35, -20, 15, 10] -> lons [-20, -10, 0, 10]
        let box_pm = AreaBox::new(35.0, -20.0, 15.0, 10.0).unwrap();
        let plan_pm = plan_regular_2d_crop(&lats, &lons, box_pm).unwrap();
        assert_eq!(plan_pm.out_lons, vec![-20.0, -10.0, 0.0, 10.0]);
        assert_eq!(plan_pm.lon_runs, vec![(34, 2), (0, 2)]);
        let out_pm = crop_regular_2d_batch(&vals, 2, 18, 36, &plan_pm).unwrap();
        assert!((out_pm[0] - (35.0 + 3.40)).abs() < 1e-12);
        assert!((out_pm[2] - (35.0 + 0.00)).abs() < 1e-12);
    }

    #[test]
    fn regular_2d_shift_roundtrip() {
        let lons: Vec<f64> = (0..16).map(|i| (i as f64) * 22.5).collect();
        let vals: Vec<f32> = (0..2 * 8 * 16).map(|k| k as f32).collect();
        let (shifted, lons_pm) =
            roll_regular_longitude_batch(&vals, 2, 8, 16, &lons, -180.0).unwrap();
        assert_eq!(lons_pm[0], -180.0);
        assert_eq!(lons_pm[8], 0.0);
        assert!(lons_pm.windows(2).all(|w| w[0] < w[1]));

        let (back, lons_360) =
            roll_regular_longitude_batch(&shifted, 2, 8, 16, &lons_pm, 0.0).unwrap();
        assert_eq!(lons_360, lons);
        assert_eq!(back, vals);
    }

    #[test]
    fn reduced_gaussian_crop_and_shift_roundtrip() {
        let pl = vec![20, 24, 24, 20];
        let ring_lats = vec![75.0, 25.0, -25.0, -75.0];
        let npts: usize = pl.iter().sum();
        let vals: Vec<f64> = (0..npts).map(|k| k as f64).collect();

        // Crop crossing 0 deg: [30, -15, -30, 15]
        let box_pm = AreaBox::new(30.0, -15.0, -30.0, 15.0).unwrap();
        let plan = plan_reduced_gaussian_crop(&ring_lats, &pl, None, box_pm).unwrap();
        assert_eq!(plan.pl_out, vec![3, 3]); // 345, 0, 15 on 24-pt rings
        let (out_lats, out_lons) = materialize_reduced_gaussian_crop_coords(&plan);
        assert_eq!(out_lats, vec![25.0, 25.0, 25.0, -25.0, -25.0, -25.0]);
        assert_eq!(out_lons, vec![-15.0, 0.0, 15.0, -15.0, 0.0, 15.0]);
        let cropped = crop_reduced_gaussian_batch(&vals, 1, npts, &plan).unwrap();
        assert_eq!(cropped, vec![43.0, 20.0, 21.0, 67.0, 44.0, 45.0]);

        // Shift round-trip [0, 360) -> [-180, 180) -> [0, 360)
        let (shifted, sh_lons_opt) =
            shift_reduced_gaussian_longitude_batch(&vals, 1, npts, &pl, None, -180.0, true)
                .unwrap();
        let sh_lons = sh_lons_opt.unwrap();
        assert_eq!(sh_lons[0], -180.0);
        assert_eq!(sh_lons[20], -180.0);
        let first_lons = vec![sh_lons[0], sh_lons[20], sh_lons[44], sh_lons[68]];
        let (back, back_lons_opt) = shift_reduced_gaussian_longitude_batch(
            &shifted,
            1,
            npts,
            &pl,
            Some(&first_lons),
            0.0,
            true,
        )
        .unwrap();
        assert_eq!(back, vals);
        assert_eq!(back_lons_opt.unwrap()[0], 0.0);
    }

    #[test]
    fn curvilinear_periodic_x_wrap_bbox_and_mask() {
        let ny = 4;
        let nx = 8;
        let mut lats = vec![0.0_f64; ny * nx];
        let mut lons = vec![0.0_f64; ny * nx];
        let mut vals = vec![0.0_f64; ny * nx];
        for j in 0..ny {
            for i in 0..nx {
                lats[j * nx + i] = -30.0 + (j as f64) * 20.0;
                lons[j * nx + i] = (i as f64) * 45.0; // 0, 45, ..., 315
                vals[j * nx + i] = (j * nx + i) as f64;
            }
        }
        // Area wrapping seam 315..45 -> cols [7, 0, 1]
        let box_seam = AreaBox::new(15.0, 315.0, -15.0, 45.0).unwrap();
        let plan = plan_2d_bbox_crop(&lats, &lons, ny, nx, box_seam, true).unwrap();
        assert_eq!(plan.out_ny, 2); // rows 1 (-10) and 2 (+10)
        assert_eq!(plan.out_nx, 3); // cols 7, 0, 1
        assert_eq!(plan.col_runs, vec![(7, 1), (0, 2)]);
        let cropped = crop_2d_bbox_batch(&vals, 1, ny, nx, &plan, true).unwrap();
        assert_eq!(cropped, vec![15.0, 8.0, 9.0, 23.0, 16.0, 17.0]);
    }

    #[test]
    fn crop_2d_bbox_batch_rejects_malformed_plans() {
        let ny = 3_usize;
        let nx = 4_usize;
        let vals: Vec<f64> = (0..ny * nx).map(|k| k as f64).collect();

        let bad_plans = [
            // row_start > row_end
            (
                Bbox2DCropPlan {
                    row_start: 2,
                    row_end: 1,
                    col_runs: vec![(0, 2)],
                    out_ny: 0,
                    out_nx: 2,
                    inside_mask: vec![],
                },
                false,
            ),
            // row_end > ny
            (
                Bbox2DCropPlan {
                    row_start: 0,
                    row_end: 4,
                    col_runs: vec![(0, 2)],
                    out_ny: 4,
                    out_nx: 2,
                    inside_mask: vec![],
                },
                false,
            ),
            // out_ny != row_end - row_start
            (
                Bbox2DCropPlan {
                    row_start: 0,
                    row_end: 2,
                    col_runs: vec![(0, 2)],
                    out_ny: 3,
                    out_nx: 2,
                    inside_mask: vec![],
                },
                false,
            ),
            // col_runs c_start + c_len > nx
            (
                Bbox2DCropPlan {
                    row_start: 0,
                    row_end: 2,
                    col_runs: vec![(2, 4)],
                    out_ny: 2,
                    out_nx: 4,
                    inside_mask: vec![],
                },
                false,
            ),
            // col_runs overflow
            (
                Bbox2DCropPlan {
                    row_start: 0,
                    row_end: 2,
                    col_runs: vec![(usize::MAX, 2)],
                    out_ny: 2,
                    out_nx: 2,
                    inside_mask: vec![],
                },
                false,
            ),
            // sum(c_len) != out_nx
            (
                Bbox2DCropPlan {
                    row_start: 0,
                    row_end: 2,
                    col_runs: vec![(0, 2)],
                    out_ny: 2,
                    out_nx: 3,
                    inside_mask: vec![],
                },
                false,
            ),
            // short inside_mask when mask_outside == true
            (
                Bbox2DCropPlan {
                    row_start: 0,
                    row_end: 2,
                    col_runs: vec![(0, 2)],
                    out_ny: 2,
                    out_nx: 2,
                    inside_mask: vec![true],
                },
                true,
            ),
        ];

        for (plan, mask_outside) in bad_plans {
            let err = crop_2d_bbox_batch(&vals, 1, ny, nx, &plan, mask_outside).unwrap_err();
            assert!(
                matches!(err, FullposError::InvalidArgument(_)),
                "expected InvalidArgument, got {err:?}"
            );
        }

        // Valid baseline without mask_outside (empty inside_mask permitted)
        let ok_plan = Bbox2DCropPlan {
            row_start: 1,
            row_end: 3,
            col_runs: vec![(3, 1), (0, 2)],
            out_ny: 2,
            out_nx: 3,
            inside_mask: vec![],
        };
        let out = crop_2d_bbox_batch(&vals, 1, ny, nx, &ok_plan, false).unwrap();
        assert_eq!(out, vec![7.0, 4.0, 5.0, 11.0, 8.0, 9.0]);
    }

    #[test]
    fn crop_regular_and_reduced_reject_malformed_plans() {
        let reg_vals: Vec<f64> = (0..12).map(|k| k as f64).collect();
        let bad_reg_plans = [
            // lat index out of bounds
            Regular2DCropPlan {
                lat_indices: vec![0, 3],
                lon_indices: vec![0, 1],
                lon_runs: vec![(0, 2)],
                out_lats: vec![],
                out_lons: vec![],
            },
            // lon index out of bounds (irregular empty lon_runs)
            Regular2DCropPlan {
                lat_indices: vec![0, 1],
                lon_indices: vec![0, 4],
                lon_runs: vec![],
                out_lats: vec![],
                out_lons: vec![],
            },
            // lon_runs out of bounds
            Regular2DCropPlan {
                lat_indices: vec![0, 1],
                lon_indices: vec![2, 3],
                lon_runs: vec![(2, 3)],
                out_lats: vec![],
                out_lons: vec![],
            },
            // lon_runs sum != lon_indices.len()
            Regular2DCropPlan {
                lat_indices: vec![0, 1],
                lon_indices: vec![0, 1, 2],
                lon_runs: vec![(0, 2)],
                out_lats: vec![],
                out_lons: vec![],
            },
        ];
        for plan in bad_reg_plans {
            let err = crop_regular_2d_batch(&reg_vals, 1, 3, 4, &plan).unwrap_err();
            assert!(matches!(err, FullposError::InvalidArgument(_)));
        }

        let ok_reg = Regular2DCropPlan {
            lat_indices: vec![1],
            lon_indices: vec![3, 0],
            lon_runs: vec![(3, 1), (0, 1)],
            out_lats: vec![],
            out_lons: vec![],
        };
        assert_eq!(
            crop_regular_2d_batch(&reg_vals, 1, 3, 4, &ok_reg).unwrap(),
            vec![7.0, 4.0]
        );

        let rg_vals: Vec<f64> = (0..10).map(|k| k as f64).collect();
        let make_row =
            |src_row_offset, k_start, count, n_ring, out_row_offset| ReducedGaussianCropRow {
                src_ring_idx: 0,
                src_row_offset,
                k_start,
                count,
                n_ring,
                out_row_offset,
                lat_deg: 0.0,
                dlon_deg: 10.0,
                out_lon_first: 0.0,
            };
        let bad_rg_plans = [
            // src_row_offset + n_ring > npts_in
            ReducedGaussianCropPlan {
                rows: vec![make_row(6, 0, 2, 5, 0)],
                pl_out: vec![2],
                out_npts: 2,
                west: 0.0,
            },
            // out_row_offset + count > out_npts
            ReducedGaussianCropPlan {
                rows: vec![make_row(0, 0, 3, 4, 2)],
                pl_out: vec![3],
                out_npts: 4,
                west: 0.0,
            },
            // k_start >= n_ring
            ReducedGaussianCropPlan {
                rows: vec![make_row(0, 4, 2, 4, 0)],
                pl_out: vec![2],
                out_npts: 2,
                west: 0.0,
            },
            // count > n_ring
            ReducedGaussianCropPlan {
                rows: vec![make_row(0, 0, 5, 4, 0)],
                pl_out: vec![5],
                out_npts: 5,
                west: 0.0,
            },
            // n_ring == 0
            ReducedGaussianCropPlan {
                rows: vec![make_row(0, 0, 0, 0, 0)],
                pl_out: vec![0],
                out_npts: 0,
                west: 0.0,
            },
        ];
        for plan in bad_rg_plans {
            let err = crop_reduced_gaussian_batch(&rg_vals, 1, 10, &plan).unwrap_err();
            assert!(matches!(err, FullposError::InvalidArgument(_)));
        }

        let ok_rg = ReducedGaussianCropPlan {
            rows: vec![make_row(4, 5, 3, 6, 0)],
            pl_out: vec![3],
            out_npts: 3,
            west: 0.0,
        };
        assert_eq!(
            crop_reduced_gaussian_batch(&rg_vals, 1, 10, &ok_rg).unwrap(),
            vec![9.0, 4.0, 5.0]
        );
    }
}

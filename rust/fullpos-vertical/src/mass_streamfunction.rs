//! Pure-Rust native multi-grid overturning mass streamfunction (`mass_streamfunction`)
//! and zero-3D [`StreamingMassStreamfunctionState`].
//!
//! Computes:
//! - Meridional overturning mass streamfunction (Hadley Cell, `psi(phi, p)` in `kg s-1`):
//!   `axis = Meridional`
//! - Zonal overturning mass streamfunction (Walker Cell, `psi_W(lambda, p)` in `kg s-1`
//!   over `[lat_min, lat_max]`): `axis = Zonal`
//!
//! Native geometry-aware support across all 7 FullPos grid families with zero forced
//! 3D horizontal regridding:
//! - `RegularLatLonGrid` and regular `GaussianGrid` (`pl = None`)
//! - Reduced `GaussianGrid` (`O*` / `N*` with `pl`) via exact per-ring zonal integration
//!   and cyclic longitude-band overlap binning
//! - `HealpixGrid`, `CubedSphereGrid`, `CurvilinearGrid`, `ProjectedGrid`, and
//!   `UnstructuredGrid` via conservative area-weighted binning (`grid_cell_areas`)
//!
//! Uses `#66` [`ChunkSeamState`] for contiguous `[k_start, k_stop)` top-down or bottom-up
//! streaming directly onto target pressure levels inside cache-resident tiles (`<= 4096` cols),
//! scalar pure-pressure fast paths (`bk[k] == bk[k + 1] == 0`), and closed-form `O(2D)`
//! barotropic wind increment `(du, dv)` finalization.

use fullpos_core::constants::RA;
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::column_cumsum::{HybridGeom, Pressure1DGeom};
use crate::column_integral::{BoundSpec, ZeroAllocFloat};
use crate::constants::ThermodynamicConstants;
use crate::pp_chain::should_parallelize;
use crate::stream_state::{
    ensure_not_consumed, reset_vec_with, ChunkSeamState, StreamDirection, StreamingAccumulator,
    StreamingMemoryEstimate,
};

enum PtCursorBuf {
    Stack([usize; 256]),
    Heap(Vec<usize>),
}

impl PtCursorBuf {
    #[inline]
    fn new(tile: usize) -> Self {
        if tile <= 256 {
            Self::Stack([0_usize; 256])
        } else {
            Self::Heap(vec![0_usize; tile])
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [usize] {
        match self {
            Self::Stack(arr) => arr.as_mut_slice(),
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// Overturning axis for [`mass_streamfunction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MsfAxis {
    /// Meridional overturning streamfunction `psi(lat, p)` (Hadley Cell).
    #[default]
    Meridional,
    /// Zonal overturning streamfunction `psi_W(lon, p)` (Walker Cell).
    Zonal,
}

/// Handling of target pressure levels below `surface_pressure` (or masked input levels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BelowSurfacePolicy {
    /// Exclude underground points from bin sums; emit `NaN` only when an entire bin is underground.
    #[default]
    Mask,
    /// Clamp underground pressures to surface total mass flux `S_total(j)`.
    Clamp,
    /// Treat underground mass flux contribution as `0.0` (even when `S_total != 0`).
    Zero,
}

/// Compact precomputed horizontal reduction geometry across all 7 FullPos grid families.
#[derive(Debug, Clone)]
pub enum MsfHorizontalMap {
    /// Fast 1-to-1 point-to-bin mapping (regular 2D, reduced Gaussian meridional, area-binned grids).
    OneToOne {
        npoints: usize,
        n_axis: usize,
        axis_coords_deg: Vec<f64>,
        /// Target bin index (`u32::MAX` if excluded, e.g. outside `[lat_min, lat_max]`).
        bin_of_point: Vec<u32>,
        /// Horizontal metric weight `dx` or `dy` [m] (already includes area normalization if any).
        weight_of_point: Vec<f64>,
    },
    /// 1D CSR point-to-bin mapping (used for reduced Gaussian `pl` zonal longitude-band overlap).
    Csr {
        npoints: usize,
        n_axis: usize,
        axis_coords_deg: Vec<f64>,
        row_ptr: Vec<u32>,
        bin_idx: Vec<u32>,
        weights: Vec<f64>,
    },
}

impl MsfHorizontalMap {
    /// Number of horizontal grid points.
    pub fn npoints(&self) -> usize {
        match self {
            Self::OneToOne { npoints, .. } | Self::Csr { npoints, .. } => *npoints,
        }
    }

    /// Number of output axis bins (`nlat`, `nlon`, or `n_bins`).
    pub fn n_axis(&self) -> usize {
        match self {
            Self::OneToOne { n_axis, .. } | Self::Csr { n_axis, .. } => *n_axis,
        }
    }

    /// Output axis coordinates in degrees.
    pub fn axis_coords_deg(&self) -> &[f64] {
        match self {
            Self::OneToOne {
                axis_coords_deg, ..
            }
            | Self::Csr {
                axis_coords_deg, ..
            } => axis_coords_deg,
        }
    }

    /// Heap memory bytes occupied by this horizontal map.
    pub fn memory_bytes(&self) -> u64 {
        match self {
            Self::OneToOne {
                axis_coords_deg,
                bin_of_point,
                weight_of_point,
                ..
            } => {
                ((axis_coords_deg.len() + weight_of_point.len()) * std::mem::size_of::<f64>()
                    + bin_of_point.len() * std::mem::size_of::<u32>()) as u64
            }
            Self::Csr {
                axis_coords_deg,
                row_ptr,
                bin_idx,
                weights,
                ..
            } => {
                ((axis_coords_deg.len() + weights.len()) * std::mem::size_of::<f64>()
                    + (row_ptr.len() + bin_idx.len()) * std::mem::size_of::<u32>())
                    as u64
            }
        }
    }

    /// Build horizontal reduction map for a structured 2D lat-lon or regular Gaussian grid `(nlat, nlon)`.
    pub fn from_regular_2d(
        lats_deg: &[f64],
        lons_deg: &[f64],
        axis: MsfAxis,
        lat_min_deg: f64,
        lat_max_deg: f64,
        radius: f64,
        lat_bounds_deg: Option<&[f64]>,
    ) -> Result<Self> {
        let nlat = lats_deg.len();
        let nlon = lons_deg.len();
        if nlat == 0 || nlon == 0 {
            return Err(FullposError::InvalidArgument(
                "regular 2D grid must have non-zero nlat and nlon".to_string(),
            ));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "earth radius must be positive, got {radius}"
            )));
        }
        let npoints = nlat
            .checked_mul(nlon)
            .ok_or_else(|| FullposError::InvalidArgument("grid npoints overflow".to_string()))?;

        match axis {
            MsfAxis::Meridional => {
                let dlon_rad = compute_1d_lon_widths_rad(lons_deg)?;
                let mut bin_of_point = Vec::with_capacity(npoints);
                let mut weight_of_point = Vec::with_capacity(npoints);
                for (r, &lat_d) in lats_deg.iter().enumerate() {
                    let cos_phi = lat_d.to_radians().cos().max(0.0);
                    let r_cos = radius * cos_phi;
                    for &dl in &dlon_rad {
                        bin_of_point.push(r as u32);
                        weight_of_point.push(r_cos * dl);
                    }
                }
                Ok(Self::OneToOne {
                    npoints,
                    n_axis: nlat,
                    axis_coords_deg: lats_deg.to_vec(),
                    bin_of_point,
                    weight_of_point,
                })
            }
            MsfAxis::Zonal => {
                let dphi_overlap = compute_lat_band_overlaps_rad(
                    lats_deg,
                    lat_bounds_deg,
                    lat_min_deg,
                    lat_max_deg,
                )?;
                let mut bin_of_point = Vec::with_capacity(npoints);
                let mut weight_of_point = Vec::with_capacity(npoints);
                for &dphi in &dphi_overlap {
                    let dy = radius * dphi;
                    if dphi > 0.0 {
                        for c in 0..nlon {
                            bin_of_point.push(c as u32);
                            weight_of_point.push(dy);
                        }
                    } else {
                        for _ in 0..nlon {
                            bin_of_point.push(u32::MAX);
                            weight_of_point.push(0.0);
                        }
                    }
                }
                Ok(Self::OneToOne {
                    npoints,
                    n_axis: nlon,
                    axis_coords_deg: lons_deg.to_vec(),
                    bin_of_point,
                    weight_of_point,
                })
            }
        }
    }

    /// Build horizontal reduction map for a reduced Gaussian grid (`O*` / `N*` with `pl`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_reduced_gaussian(
        lats_deg: &[f64],
        pl: &[usize],
        axis: MsfAxis,
        lat_min_deg: f64,
        lat_max_deg: f64,
        lon_bin_edges_deg: Option<&[f64]>,
        n_bins: Option<usize>,
        radius: f64,
        lat_bounds_deg: Option<&[f64]>,
    ) -> Result<Self> {
        let nlat = lats_deg.len();
        if nlat == 0 || pl.len() != nlat {
            return Err(FullposError::InvalidArgument(format!(
                "reduced Gaussian pl length {} must equal nlat {nlat}",
                pl.len()
            )));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "earth radius must be positive, got {radius}"
            )));
        }
        let mut npoints = 0_usize;
        let mut max_pl = 0_usize;
        for (r, &n) in pl.iter().enumerate() {
            if n == 0 {
                return Err(FullposError::InvalidArgument(format!(
                    "reduced Gaussian pl[{r}] must be positive"
                )));
            }
            npoints = npoints.checked_add(n).ok_or_else(|| {
                FullposError::InvalidArgument("reduced Gaussian npoints overflow".to_string())
            })?;
            max_pl = max_pl.max(n);
        }

        match axis {
            MsfAxis::Meridional => {
                let mut bin_of_point = Vec::with_capacity(npoints);
                let mut weight_of_point = Vec::with_capacity(npoints);
                for (r, (&lat_d, &row_n)) in lats_deg.iter().zip(pl.iter()).enumerate() {
                    let dx = radius * lat_d.to_radians().cos().max(0.0) * (TWO_PI / row_n as f64);
                    for _ in 0..row_n {
                        bin_of_point.push(r as u32);
                        weight_of_point.push(dx);
                    }
                }
                Ok(Self::OneToOne {
                    npoints,
                    n_axis: nlat,
                    axis_coords_deg: lats_deg.to_vec(),
                    bin_of_point,
                    weight_of_point,
                })
            }
            MsfAxis::Zonal => {
                let dphi_overlap = compute_lat_band_overlaps_rad(
                    lats_deg,
                    lat_bounds_deg,
                    lat_min_deg,
                    lat_max_deg,
                )?;
                let (edges_deg, centers_deg) = if let Some(edges) = lon_bin_edges_deg {
                    validate_bin_edges(edges, "lon_bin_edges")?
                } else {
                    let nb = n_bins.unwrap_or(max_pl);
                    if nb == 0 {
                        return Err(FullposError::InvalidArgument(
                            "n_bins must be positive".to_string(),
                        ));
                    }
                    let mut edges = Vec::with_capacity(nb + 1);
                    let step = 360.0 / nb as f64;
                    for b in 0..=nb {
                        edges.push(b as f64 * step);
                    }
                    let mut centers = Vec::with_capacity(nb);
                    for b in 0..nb {
                        centers.push(0.5 * (edges[b] + edges[b + 1]));
                    }
                    (edges, centers)
                };
                let n_axis = centers_deg.len();
                let mut edges_rad: Vec<f64> = edges_deg.iter().map(|d| d.to_radians()).collect();
                // Normalize target bins to [0, 2*pi] relative to edges_rad[0]
                let origin_rad = edges_rad[0];
                for e in &mut edges_rad {
                    *e -= origin_rad;
                }
                let tgt_span = edges_rad[n_axis];
                if tgt_span <= 0.0 || tgt_span > TWO_PI + 1.0e-9 {
                    return Err(FullposError::InvalidArgument(
                        "lon_bin_edges span must lie in (0, 360] degrees".to_string(),
                    ));
                }

                let mut row_ptr = Vec::with_capacity(npoints + 1);
                let mut bin_idx = Vec::with_capacity(npoints * 2);
                let mut weights = Vec::with_capacity(npoints * 2);
                row_ptr.push(0);

                for (r, &row_n) in pl.iter().enumerate() {
                    let dphi = dphi_overlap[r];
                    if dphi <= 0.0 {
                        for _ in 0..row_n {
                            row_ptr.push(bin_idx.len() as u32);
                        }
                        continue;
                    }
                    let dy = radius * dphi;
                    let dlam = TWO_PI / row_n as f64;
                    for i in 0..row_n {
                        // Cell i centered at i * dlam: [ (i - 0.5)*dlam, (i + 0.5)*dlam ]
                        let c0 = ((i as f64 - 0.5) * dlam - origin_rad).rem_euclid(TWO_PI);
                        let c1 = c0 + dlam;
                        // Split across 2*pi seam into at most 2 intervals inside [0, 2*pi]
                        let intervals: [(f64, f64); 2] = if c1 <= TWO_PI + 1.0e-14 {
                            [(c0, c1.min(TWO_PI)), (0.0, 0.0)]
                        } else {
                            [(c0, TWO_PI), (0.0, c1 - TWO_PI)]
                        };
                        for &(ia, ib) in &intervals {
                            if ib <= ia {
                                continue;
                            }
                            if ia >= tgt_span {
                                continue;
                            }
                            let eb = ib.min(tgt_span);
                            // Binary search first target bin overlapping ia
                            let mut lo = 0_usize;
                            let mut hi = n_axis;
                            while lo < hi {
                                let mid = (lo + hi) / 2;
                                if edges_rad[mid + 1] <= ia + 1.0e-15 {
                                    lo = mid + 1;
                                } else {
                                    hi = mid;
                                }
                            }
                            for b in lo..n_axis {
                                if edges_rad[b] >= eb - 1.0e-15 {
                                    break;
                                }
                                let ov = eb.min(edges_rad[b + 1]) - ia.max(edges_rad[b]);
                                let bin_w = edges_rad[b + 1] - edges_rad[b];
                                if ov > 0.0 && bin_w > 0.0 {
                                    bin_idx.push(b as u32);
                                    weights.push(dy * (ov / bin_w));
                                }
                            }
                        }
                        row_ptr.push(bin_idx.len() as u32);
                    }
                }

                Ok(Self::Csr {
                    npoints,
                    n_axis,
                    axis_coords_deg: centers_deg,
                    row_ptr,
                    bin_idx,
                    weights,
                })
            }
        }
    }

    /// Build conservative area-weighted horizontal reduction map for general / unstructured /
    /// HEALPix / Cubed-Sphere / Curvilinear / Projected grids.
    #[allow(clippy::too_many_arguments)]
    pub fn from_area_binned(
        lats_deg: &[f64],
        lons_deg: &[f64],
        cell_areas_sr: &[f64],
        axis: MsfAxis,
        bin_edges_deg: Option<&[f64]>,
        n_bins: Option<usize>,
        lat_min_deg: f64,
        lat_max_deg: f64,
        is_global: bool,
        radius: f64,
    ) -> Result<Self> {
        let npoints = lats_deg.len();
        if npoints == 0 || lons_deg.len() != npoints || cell_areas_sr.len() != npoints {
            return Err(FullposError::DimensionMismatch {
                expected: format!("lats/lons/cell_areas len {npoints}"),
                actual: format!(
                    "lats={}, lons={}, areas={}",
                    lats_deg.len(),
                    lons_deg.len(),
                    cell_areas_sr.len()
                ),
            });
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "earth radius must be positive, got {radius}"
            )));
        }

        match axis {
            MsfAxis::Meridional => {
                let (edges_deg, centers_deg) = if let Some(edges) = bin_edges_deg {
                    validate_bin_edges(edges, "bin_edges")?
                } else {
                    let nb = n_bins.unwrap_or(72);
                    if nb == 0 {
                        return Err(FullposError::InvalidArgument(
                            "n_bins must be positive".to_string(),
                        ));
                    }
                    let mut min_lat = f64::INFINITY;
                    let mut max_lat = f64::NEG_INFINITY;
                    for &la in lats_deg {
                        if la.is_finite() {
                            min_lat = min_lat.min(la);
                            max_lat = max_lat.max(la);
                        }
                    }
                    let (lo, hi) = if is_global {
                        (-90.0, 90.0)
                    } else if min_lat.is_finite() && max_lat > min_lat {
                        let pad = 0.5 * (max_lat - min_lat) / nb as f64;
                        ((min_lat - pad).max(-90.0), (max_lat + pad).min(90.0))
                    } else {
                        (-90.0, 90.0)
                    };
                    uniform_edges_and_centers(lo, hi, nb)
                };
                let n_axis = centers_deg.len();
                let asc = edges_deg[n_axis] > edges_deg[0];
                let mut bin_of_point = vec![u32::MAX; npoints];
                let mut area_sum_in_bin = vec![0.0_f64; n_axis];
                let mut weight_of_point = vec![0.0_f64; npoints];

                for j in 0..npoints {
                    let lat = lats_deg[j];
                    let area = cell_areas_sr[j];
                    if !lat.is_finite() || !area.is_finite() || area <= 0.0 {
                        continue;
                    }
                    if let Some(b) = find_bin_index(lat, &edges_deg, asc) {
                        bin_of_point[j] = b as u32;
                        area_sum_in_bin[b] += area;
                        weight_of_point[j] = area;
                    }
                }

                let mut bin_scale = vec![0.0_f64; n_axis];
                for b in 0..n_axis {
                    let dphi_b = (edges_deg[b + 1] - edges_deg[b]).abs().to_radians();
                    if is_global && area_sum_in_bin[b] > 0.0 {
                        let cos_c = centers_deg[b].to_radians().cos().max(0.0);
                        bin_scale[b] = (TWO_PI * radius * cos_c) / area_sum_in_bin[b];
                    } else if dphi_b > 0.0 {
                        bin_scale[b] = radius / dphi_b;
                    }
                }
                for j in 0..npoints {
                    let b = bin_of_point[j];
                    if b != u32::MAX {
                        weight_of_point[j] *= bin_scale[b as usize];
                    }
                }

                Ok(Self::OneToOne {
                    npoints,
                    n_axis,
                    axis_coords_deg: centers_deg,
                    bin_of_point,
                    weight_of_point,
                })
            }
            MsfAxis::Zonal => {
                if !lat_min_deg.is_finite()
                    || !lat_max_deg.is_finite()
                    || lat_min_deg >= lat_max_deg
                {
                    return Err(FullposError::InvalidArgument(format!(
                        "lat_min ({lat_min_deg}) must be < lat_max ({lat_max_deg})"
                    )));
                }
                let (edges_deg, centers_deg) = if let Some(edges) = bin_edges_deg {
                    validate_bin_edges(edges, "bin_edges")?
                } else {
                    let nb = n_bins.unwrap_or(72);
                    if nb == 0 {
                        return Err(FullposError::InvalidArgument(
                            "n_bins must be positive".to_string(),
                        ));
                    }
                    uniform_edges_and_centers(0.0, 360.0, nb)
                };
                let n_axis = centers_deg.len();
                let asc = edges_deg[n_axis] > edges_deg[0];
                let e_min = edges_deg[0].min(edges_deg[n_axis]);
                let e_max = edges_deg[0].max(edges_deg[n_axis]);
                let span_deg = e_max - e_min;
                let wrap_360 = (span_deg - 360.0).abs() < 1.0e-6;
                let dphi_band = (lat_max_deg.min(90.0) - lat_min_deg.max(-90.0)).to_radians();

                let mut bin_of_point = vec![u32::MAX; npoints];
                let mut dphi_dlon_sum = vec![0.0_f64; n_axis];
                let mut weight_of_point = vec![0.0_f64; npoints];

                for j in 0..npoints {
                    let lat = lats_deg[j];
                    let lon = lons_deg[j];
                    let area = cell_areas_sr[j];
                    if !lat.is_finite() || !lon.is_finite() || !area.is_finite() || area <= 0.0 {
                        continue;
                    }
                    if lat < lat_min_deg || lat > lat_max_deg {
                        continue;
                    }
                    let cos_phi = lat.to_radians().cos().abs().max(1.0e-6);
                    let lon_norm = if wrap_360 {
                        (lon - e_min).rem_euclid(360.0) + e_min
                    } else {
                        lon
                    };
                    if let Some(b) = find_bin_index(lon_norm, &edges_deg, asc) {
                        let dphi_dlon = area / cos_phi;
                        bin_of_point[j] = b as u32;
                        dphi_dlon_sum[b] += dphi_dlon;
                        weight_of_point[j] = dphi_dlon;
                    }
                }

                let mut bin_scale = vec![0.0_f64; n_axis];
                for b in 0..n_axis {
                    let dlam_b = (edges_deg[b + 1] - edges_deg[b]).abs().to_radians();
                    if is_global && dphi_dlon_sum[b] > 0.0 {
                        bin_scale[b] = (radius * dphi_band) / dphi_dlon_sum[b];
                    } else if dlam_b > 0.0 {
                        bin_scale[b] = radius / dlam_b;
                    }
                }
                for j in 0..npoints {
                    let b = bin_of_point[j];
                    if b != u32::MAX {
                        weight_of_point[j] *= bin_scale[b as usize];
                    }
                }

                Ok(Self::OneToOne {
                    npoints,
                    n_axis,
                    axis_coords_deg: centers_deg,
                    bin_of_point,
                    weight_of_point,
                })
            }
        }
    }
}

fn uniform_edges_and_centers(lo: f64, hi: f64, nb: usize) -> (Vec<f64>, Vec<f64>) {
    let mut edges = Vec::with_capacity(nb + 1);
    let step = (hi - lo) / nb as f64;
    for b in 0..=nb {
        edges.push(lo + b as f64 * step);
    }
    let mut centers = Vec::with_capacity(nb);
    for b in 0..nb {
        centers.push(0.5 * (edges[b] + edges[b + 1]));
    }
    (edges, centers)
}

fn validate_bin_edges(edges: &[f64], label: &str) -> Result<(Vec<f64>, Vec<f64>)> {
    if edges.len() < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "{label} must have at least 2 edges"
        )));
    }
    for &e in edges {
        if !e.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "{label} must be finite"
            )));
        }
    }
    let asc = edges[edges.len() - 1] > edges[0];
    let desc = edges[edges.len() - 1] < edges[0];
    if !asc && !desc {
        return Err(FullposError::InvalidArgument(format!(
            "{label} must be strictly monotonic"
        )));
    }
    for w in edges.windows(2) {
        if (asc && w[1] <= w[0]) || (desc && w[1] >= w[0]) {
            return Err(FullposError::InvalidArgument(format!(
                "{label} must be strictly monotonic"
            )));
        }
    }
    let centers: Vec<f64> = edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    Ok((edges.to_vec(), centers))
}

fn find_bin_index(val: f64, edges: &[f64], asc: bool) -> Option<usize> {
    let n_bins = edges.len() - 1;
    if asc {
        if val < edges[0] || val > edges[n_bins] {
            return None;
        }
        if val == edges[n_bins] {
            return Some(n_bins - 1);
        }
        let mut lo = 0_usize;
        let mut hi = n_bins;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if edges[mid] <= val {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    } else {
        if val > edges[0] || val < edges[n_bins] {
            return None;
        }
        if val == edges[n_bins] {
            return Some(n_bins - 1);
        }
        let mut lo = 0_usize;
        let mut hi = n_bins;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if edges[mid] >= val {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }
}

fn compute_1d_lon_widths_rad(lons_deg: &[f64]) -> Result<Vec<f64>> {
    let n = lons_deg.len();
    for &l in lons_deg {
        if !l.is_finite() {
            return Err(FullposError::InvalidArgument(
                "longitudes must be finite".to_string(),
            ));
        }
    }
    if n == 1 {
        return Ok(vec![TWO_PI]);
    }
    let mut widths = Vec::with_capacity(n);
    let step_guess = (lons_deg[1] - lons_deg[0]).abs();
    let total_span = (lons_deg[n - 1] - lons_deg[0]).abs() + step_guess;
    let periodic = (total_span - 360.0).abs() < 1.5 * step_guess.max(1.0e-6);
    if periodic {
        for i in 0..n {
            let prev = if i == 0 {
                lons_deg[n - 1] - 360.0 * (lons_deg[1] - lons_deg[0]).signum()
            } else {
                lons_deg[i - 1]
            };
            let next = if i + 1 == n {
                lons_deg[0] + 360.0 * (lons_deg[1] - lons_deg[0]).signum()
            } else {
                lons_deg[i + 1]
            };
            widths.push((0.5 * (next - prev)).abs().to_radians());
        }
    } else {
        for i in 0..n {
            let w_deg = if i == 0 {
                (lons_deg[1] - lons_deg[0]).abs()
            } else if i + 1 == n {
                (lons_deg[n - 1] - lons_deg[n - 2]).abs()
            } else {
                0.5 * (lons_deg[i + 1] - lons_deg[i - 1]).abs()
            };
            widths.push(w_deg.to_radians());
        }
    }
    Ok(widths)
}

fn compute_lat_band_overlaps_rad(
    lats_deg: &[f64],
    lat_bounds_deg: Option<&[f64]>,
    lat_min_deg: f64,
    lat_max_deg: f64,
) -> Result<Vec<f64>> {
    if !lat_min_deg.is_finite() || !lat_max_deg.is_finite() || lat_min_deg >= lat_max_deg {
        return Err(FullposError::InvalidArgument(format!(
            "lat_min ({lat_min_deg}) must be < lat_max ({lat_max_deg})"
        )));
    }
    let n = lats_deg.len();
    let edges_deg = if let Some(b) = lat_bounds_deg {
        if b.len() != n + 1 {
            return Err(FullposError::DimensionMismatch {
                expected: format!("lat_bounds len {}", n + 1),
                actual: b.len().to_string(),
            });
        }
        b.to_vec()
    } else if n == 1 {
        vec![lat_min_deg, lat_max_deg]
    } else {
        let mut e = Vec::with_capacity(n + 1);
        let desc = lats_deg[n - 1] < lats_deg[0];
        let first = lats_deg[0] - 0.5 * (lats_deg[1] - lats_deg[0]);
        e.push(if desc {
            first.min(90.0)
        } else {
            first.max(-90.0)
        });
        for k in 1..n {
            e.push(0.5 * (lats_deg[k - 1] + lats_deg[k]));
        }
        let last = lats_deg[n - 1] + 0.5 * (lats_deg[n - 1] - lats_deg[n - 2]);
        e.push(if desc {
            last.max(-90.0)
        } else {
            last.min(90.0)
        });
        e
    };

    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let lo = edges_deg[k].min(edges_deg[k + 1]);
        let hi = edges_deg[k].max(edges_deg[k + 1]);
        let ov = (hi.min(lat_max_deg) - lo.max(lat_min_deg)).max(0.0);
        out.push(ov.to_radians());
    }
    Ok(out)
}

/// Target pressure interpolation plan sorted ascending with index permutation back to caller order.
#[derive(Debug, Clone)]
struct TargetPressures {
    sorted_pa: Vec<f64>,
    orig_idx: Vec<usize>,
    n_plev: usize,
}

impl TargetPressures {
    fn new(targets_pa: &[f64]) -> Result<Self> {
        if targets_pa.is_empty() {
            return Err(FullposError::InvalidArgument(
                "target_pressures must be non-empty".to_string(),
            ));
        }
        for (i, &p) in targets_pa.iter().enumerate() {
            if !p.is_finite() || p < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "target_pressures[{i}] must be finite and non-negative, got {p}"
                )));
            }
        }
        let mut pairs: Vec<(f64, usize)> = targets_pa
            .iter()
            .copied()
            .enumerate()
            .map(|(i, p)| (p, i))
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let sorted_pa = pairs.iter().map(|&(p, _)| p).collect();
        let orig_idx = pairs.iter().map(|&(_, i)| i).collect();
        Ok(Self {
            sorted_pa,
            orig_idx,
            n_plev: targets_pa.len(),
        })
    }
}

/// Project one bracket `[p_lo, p_hi]` with endpoints `(s_lo, s_hi)` onto sorted target pressures.
#[inline]
#[allow(clippy::too_many_arguments)]
fn project_bracket_into_bin<const INCLUDE_LO: bool>(
    p_lo: f64,
    p_hi: f64,
    s_lo: f64,
    s_hi: f64,
    p_start_idx: usize,
    targets: &TargetPressures,
    col_j: usize,
    hmap: &MsfHorizontalMap,
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) -> usize {
    let n_plev = targets.n_plev;
    let n_axis = hmap.n_axis();
    let dp = p_hi - p_lo;
    let inv_dp = if dp > 0.0 { 1.0 / dp } else { 0.0 };
    let mut idx = p_start_idx;

    // Advance past any target pressures strictly below p_lo (or <= p_lo when !INCLUDE_LO)
    while idx < n_plev {
        let pt = targets.sorted_pa[idx];
        if INCLUDE_LO {
            if pt >= p_lo {
                break;
            }
        } else if pt > p_lo {
            break;
        }
        idx += 1;
    }

    while idx < n_plev {
        let pt = targets.sorted_pa[idx];
        if pt > p_hi {
            break;
        }
        let val = if dp <= 0.0 {
            s_hi
        } else {
            let alpha = (pt - p_lo) * inv_dp;
            s_lo + alpha * (s_hi - s_lo)
        };
        let p_out = targets.orig_idx[idx];
        let row_off = p_out * n_axis;
        accumulate_point_to_bins(
            col_j,
            val,
            hmap,
            &mut local_psi[row_off..row_off + n_axis],
            &mut local_cnt[row_off..row_off + n_axis],
        );
        idx += 1;
    }
    idx
}

#[inline(always)]
fn accumulate_point_to_bins(
    col_j: usize,
    val: f64,
    hmap: &MsfHorizontalMap,
    psi_row: &mut [f64],
    cnt_row: &mut [u64],
) {
    match hmap {
        MsfHorizontalMap::OneToOne {
            bin_of_point,
            weight_of_point,
            ..
        } => {
            let b = bin_of_point[col_j];
            if b != u32::MAX {
                let bu = b as usize;
                psi_row[bu] += val * weight_of_point[col_j];
                cnt_row[bu] += 1;
            }
        }
        MsfHorizontalMap::Csr {
            row_ptr,
            bin_idx,
            weights,
            ..
        } => {
            let r0 = row_ptr[col_j] as usize;
            let r1 = row_ptr[col_j + 1] as usize;
            for p in r0..r1 {
                let bu = bin_idx[p] as usize;
                psi_row[bu] += val * weights[p];
                cnt_row[bu] += 1;
            }
        }
    }
}

/// Zero-3D streaming overturning mass streamfunction accumulator.
///
/// Consumes contiguous `[k_start, k_stop)` wind chunks (`v` for `Meridional`, `u` for `Zonal`)
/// in either `TopDown` or `BottomUp` order, projecting directly onto target pressure levels
/// using a 1-level [`ChunkSeamState`] (`p_full_prev`, `s_acc`, `s_prev`) into a compact
/// 2D `(n_outer, n_plev, n_axis)` accumulator buffer. Never allocates a 3D `psi_hybrid` array.
#[derive(Debug, Clone)]
pub struct StreamingMassStreamfunctionState {
    n_outer: usize,
    nlev: usize,
    ncol: usize,
    hmap: MsfHorizontalMap,
    targets: TargetPressures,
    hyb: Option<HybridGeom>,
    p1d: Option<Pressure1DGeom>,
    ps: Option<Vec<f64>>,
    direction: StreamDirection,
    below_surface: BelowSurfacePolicy,
    skipna: bool,
    constants: ThermodynamicConstants,
    input_is_f32: bool,
    /// Per-outer-plane 1-level seam state (`ChunkSeamState` contract).
    seams: Vec<ChunkSeamState>,
    /// Precomputed pure-pressure top layer count (scalar fast path where `bk[k] == bk[k+1] == 0`).
    n_pure_p: usize,
    pure_p_half: Vec<f64>,
    pure_p_full: Vec<f64>,
    pure_dp: Vec<f64>,
    /// Compact 2D output accumulator: `(n_outer, n_plev, n_axis)`.
    psi_accum: Vec<f64>,
    active_count: Vec<u64>,
    poisoned: Vec<u8>,
    consumed: bool,
}

impl StreamingMassStreamfunctionState {
    /// Create a hybrid-coordinate streaming mass streamfunction accumulator.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid(
        n_outer: usize,
        nlev: usize,
        hmap: MsfHorizontalMap,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        target_pressures_pa: &[f64],
        direction: StreamDirection,
        below_surface: BelowSurfacePolicy,
        skipna: bool,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev must be positive".to_string(),
            ));
        }
        constants.validate()?;
        let ncol = hmap.npoints();
        let total_cols = n_outer
            .checked_mul(ncol)
            .ok_or_else(|| FullposError::InvalidArgument("column count overflow".to_string()))?;
        let hyb = HybridGeom::new(ak, bk, nlev, ps, total_cols)?;
        let targets = TargetPressures::new(target_pressures_pa)?;

        let mut n_pure_p = 0_usize;
        if !hyb.reversed {
            while n_pure_p + 1 < nlev && bk[n_pure_p] == 0.0 && bk[n_pure_p + 1] == 0.0 {
                n_pure_p += 1;
            }
        }
        let mut pure_p_half = Vec::with_capacity(n_pure_p + 1);
        let mut pure_p_full = Vec::with_capacity(n_pure_p);
        let mut pure_dp = Vec::with_capacity(n_pure_p);
        if n_pure_p > 0 {
            pure_p_half.extend_from_slice(&ak[..=n_pure_p]);
            for k in 0..n_pure_p {
                pure_p_full.push(0.5 * (ak[k] + ak[k + 1]));
                pure_dp.push(ak[k + 1] - ak[k]);
            }
        }

        let mut seams = Vec::with_capacity(n_outer);
        for _ in 0..n_outer {
            // 1 overlap level, 2 field seams: [0] = s_acc, [1] = s_prev; coord_seam = p_full_prev
            seams.push(ChunkSeamState::new(ncol, nlev, 1, 2, direction, false)?);
        }
        let out_len = n_outer * targets.n_plev * hmap.n_axis();
        Ok(Self {
            n_outer,
            nlev,
            ncol,
            hmap,
            targets,
            hyb: Some(hyb),
            p1d: None,
            ps: Some(ps.to_vec()),
            direction,
            below_surface,
            skipna,
            constants,
            input_is_f32: false,
            seams,
            n_pure_p,
            pure_p_half,
            pure_p_full,
            pure_dp,
            psi_accum: vec![0.0_f64; out_len],
            active_count: vec![0_u64; out_len],
            poisoned: vec![0_u8; total_cols],
            consumed: false,
        })
    }

    /// Create a 1D pressure-coordinate streaming mass streamfunction accumulator.
    #[allow(clippy::too_many_arguments)]
    pub fn new_pressure_1d<P: FullposFloat>(
        n_outer: usize,
        nlev: usize,
        hmap: MsfHorizontalMap,
        pressures: &[P],
        is_full: bool,
        ps: Option<&[f64]>,
        target_pressures_pa: &[f64],
        direction: StreamDirection,
        below_surface: BelowSurfacePolicy,
        skipna: bool,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev must be positive".to_string(),
            ));
        }
        constants.validate()?;
        let ncol = hmap.npoints();
        let total_cols = n_outer
            .checked_mul(ncol)
            .ok_or_else(|| FullposError::InvalidArgument("column count overflow".to_string()))?;
        if let Some(ps_s) = ps {
            if ps_s.len() != total_cols {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("surface_pressure len {total_cols}"),
                    actual: ps_s.len().to_string(),
                });
            }
            for (j, &p) in ps_s.iter().enumerate() {
                if !p.is_finite() || p <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "surface_pressure must be positive and finite at column {j}, got {p}"
                    )));
                }
            }
        }
        let p1d = if is_full {
            Pressure1DGeom::from_full(
                pressures,
                nlev,
                BoundSpec::None,
                BoundSpec::None,
                ps.is_some(),
            )?
        } else {
            Pressure1DGeom::from_half(
                pressures,
                nlev,
                BoundSpec::None,
                BoundSpec::None,
                ps.is_some(),
            )?
        };
        let targets = TargetPressures::new(target_pressures_pa)?;
        let mut seams = Vec::with_capacity(n_outer);
        for _ in 0..n_outer {
            seams.push(ChunkSeamState::new(ncol, nlev, 1, 2, direction, false)?);
        }
        let out_len = n_outer * targets.n_plev * hmap.n_axis();
        Ok(Self {
            n_outer,
            nlev,
            ncol,
            hmap,
            targets,
            hyb: None,
            p1d: Some(p1d),
            ps: ps.map(|s| s.to_vec()),
            direction,
            below_surface,
            skipna,
            constants,
            input_is_f32: false,
            seams,
            n_pure_p: 0,
            pure_p_half: Vec::new(),
            pure_p_full: Vec::new(),
            pure_dp: Vec::new(),
            psi_accum: vec![0.0_f64; out_len],
            active_count: vec![0_u64; out_len],
            poisoned: vec![0_u8; total_cols],
            consumed: false,
        })
    }

    /// Record input precision (`f32` vs `f64`) used by `StreamingAccumulator::estimate_memory_bytes`.
    pub fn with_input_is_f32(mut self, input_is_f32: bool) -> Self {
        self.input_is_f32 = input_is_f32;
        self
    }

    /// Output axis coordinates in degrees (latitudes for `Meridional`, longitudes for `Zonal`).
    pub fn axis_coords_deg(&self) -> &[f64] {
        self.hmap.axis_coords_deg()
    }

    /// Number of output axis bins (`nlat`, `nlon`, or `n_bins`).
    pub fn n_axis(&self) -> usize {
        self.hmap.n_axis()
    }

    /// Number of target pressure levels in the output buffer.
    pub fn n_plev(&self) -> usize {
        self.targets.n_plev
    }

    /// Estimate resident state, per-level input, and per-thread tile scratch memory for `chunk_levels`.
    pub fn estimate_memory_bytes_typed(
        &self,
        chunk_levels: usize,
        is_f32: bool,
    ) -> Result<StreamingMemoryEstimate> {
        let elem_bytes: u64 = if is_f32 { 4 } else { 8 };
        let seam_bytes: u64 = self.seams.iter().map(|s| s.memory_bytes()).sum();
        let ps_bytes = self
            .ps
            .as_ref()
            .map_or(0, |v| (v.len() * std::mem::size_of::<f64>()) as u64);
        let out_bytes = (self.psi_accum.len() * std::mem::size_of::<f64>()
            + self.active_count.len() * std::mem::size_of::<u64>()
            + self.poisoned.len()) as u64;
        let state_bytes = seam_bytes + ps_bytes + out_bytes + self.hmap.memory_bytes();
        let total_cols = self.n_outer.saturating_mul(self.ncol);
        let per_level_input_bytes = (total_cols as u64) * elem_bytes;
        let threads = rayon::current_num_threads().max(1) as u64;
        let per_thread_out = (self.targets.n_plev * self.hmap.n_axis()) as u64 * 16;
        let tile_scratch_bytes = threads
            * per_thread_out.max(fullpos_core::runtime_config::stream_tile_cols() as u64 * 16);
        StreamingMemoryEstimate::new(
            total_cols,
            self.nlev,
            chunk_levels,
            state_bytes,
            per_level_input_bytes,
            tile_scratch_bytes,
        )
    }

    /// Clear seam buffers, accumulated streamfunction values, and consumed state for reuse.
    pub fn reset(&mut self) {
        let out_len = self.n_outer * self.targets.n_plev * self.hmap.n_axis();
        let total_cols = self.n_outer * self.ncol;
        for s in &mut self.seams {
            s.reset();
        }
        reset_vec_with(&mut self.psi_accum, out_len, 0.0);
        reset_vec_with(&mut self.active_count, out_len, 0);
        reset_vec_with(&mut self.poisoned, total_cols, 0);
        self.consumed = false;
    }

    /// Ingest a contiguous vertical chunk `[k_start, k_stop)` of wind (`v` for meridional, `u` for zonal)
    /// of shape `(n_outer, chunk_levels, npoints)` directly into the 2D `(n_outer, n_plev, n_axis)` accumulator.
    pub fn update_chunk<T: ZeroAllocFloat>(
        &mut self,
        wind_chunk: &[T],
        chunk_levels: usize,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> Result<()> {
        ensure_not_consumed(self.consumed)?;
        if chunk_levels == 0 {
            return Err(FullposError::InvalidArgument(
                "chunk_levels must be positive".to_string(),
            ));
        }
        let expected_len = self
            .n_outer
            .checked_mul(chunk_levels)
            .and_then(|v| v.checked_mul(self.ncol))
            .ok_or_else(|| FullposError::InvalidArgument("chunk length overflow".to_string()))?;
        if wind_chunk.len() != expected_len {
            return Err(FullposError::DimensionMismatch {
                expected: format!("wind_chunk len {expected_len}"),
                actual: wind_chunk.len().to_string(),
            });
        }
        if self.n_outer == 0 || self.ncol == 0 {
            return Ok(());
        }

        let (ks, ke) = {
            let seam0 = &self.seams[0];
            let ks = match (k_start, self.direction) {
                (Some(v), _) => v,
                (None, StreamDirection::TopDown) => seam0.next_k,
                (None, StreamDirection::BottomUp) => seam0.next_k.saturating_sub(chunk_levels),
            };
            let ke = k_stop.unwrap_or(ks + chunk_levels);
            if ke.saturating_sub(ks) != chunk_levels {
                return Err(FullposError::InvalidArgument(format!(
                    "chunk range [{ks}, {ke}) length {} != chunk_levels {chunk_levels}",
                    ke.saturating_sub(ks)
                )));
            }
            for s in &self.seams {
                s.validate_chunk_range(ks, ke)?;
            }
            (ks, ke)
        };

        if self.hyb.is_some() {
            self.update_hybrid_chunk(wind_chunk, chunk_levels, ks, ke)?;
        } else {
            self.update_pressure_1d_chunk(wind_chunk, chunk_levels, ks, ke)?;
        }

        for s in &mut self.seams {
            s.commit_chunk_range(ks, ke, 1)?;
        }
        Ok(())
    }

    fn update_hybrid_chunk<T: ZeroAllocFloat>(
        &mut self,
        wind_chunk: &[T],
        chunk_levels: usize,
        ks: usize,
        _ke: usize,
    ) -> Result<()> {
        let hyb = self.hyb.as_ref().unwrap();
        let ps_all = self.ps.as_ref().unwrap();
        let ak = &hyb.ak;
        let bk = &hyb.bk;
        let nlev = self.nlev;
        let ncol = self.ncol;
        let n_plev = self.targets.n_plev;
        let n_axis = self.hmap.n_axis();
        let plane_out_len = n_plev * n_axis;
        let rg = self.constants.g;
        let inv_g = 1.0 / rg;
        let skipna = self.skipna;
        let top_down = self.direction == StreamDirection::TopDown;
        let reversed = hyb.reversed;
        let below_surface = self.below_surface;

        if reversed {
            return Err(FullposError::InvalidArgument(
                "StreamingMassStreamfunctionState hybrid mode expects top-to-bottom ordering (p[0] < p[nlev])".to_string(),
            ));
        }

        let n_pure_p = self.n_pure_p;
        let hmap = &self.hmap;
        let targets = &self.targets;
        let pure_p_half = &self.pure_p_half;
        let pure_p_full = &self.pure_p_full;
        let pure_dp = &self.pure_dp;
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();

        for o in 0..self.n_outer {
            let v_plane = &wind_chunk[o * chunk_levels * ncol..(o + 1) * chunk_levels * ncol];
            let ps_plane = &ps_all[o * ncol..(o + 1) * ncol];
            let seam = &mut self.seams[o];
            let is_first_chunk = seam.populated_levels == 0;
            let poison_plane = &mut self.poisoned[o * ncol..(o + 1) * ncol];
            let psi_plane = &mut self.psi_accum[o * plane_out_len..(o + 1) * plane_out_len];
            let cnt_plane = &mut self.active_count[o * plane_out_len..(o + 1) * plane_out_len];

            // Split seam slices manually via raw slice pointers? No, ChunkSeamState fields are `pub`!
            let p_prev_buf = &mut seam.coord_seam[..ncol];
            let (s_acc_buf, s_prev_buf) = seam.field_seams.split_at_mut(ncol);
            let s_prev_buf = &mut s_prev_buf[..ncol];

            let process_tile = |t_idx: usize,
                                p_prev_t: &mut [f64],
                                s_acc_t: &mut [f64],
                                s_prev_t: &mut [f64],
                                poison_t: &mut [u8],
                                local_psi: &mut [f64],
                                local_cnt: &mut [u64],
                                pt_cursor: &mut [usize]| {
                let col_start = t_idx * stream_tile;
                let tile_cols = p_prev_t.len();
                pt_cursor[..tile_cols].fill(0);

                if top_down {
                    // For top_down, target pressures advance monotonically forward!
                    for lk in 0..chunk_levels {
                        let k_glob = ks + lk;
                        let is_first_level = k_glob == 0;
                        let is_last_level = k_glob + 1 == nlev;
                        let v_row =
                            &v_plane[lk * ncol + col_start..lk * ncol + col_start + tile_cols];

                        if k_glob < n_pure_p {
                            // Scalar pure-pressure fast path!
                            let p_h0 = pure_p_half[k_glob];
                            let p_f = pure_p_full[k_glob];
                            let dp_k = pure_dp[k_glob];
                            let p_a_scalar = if is_first_level {
                                p_h0
                            } else {
                                pure_p_full[k_glob - 1]
                            };
                            for lj in 0..tile_cols {
                                let col_j = col_start + lj;
                                if poison_t[lj] != 0 {
                                    continue;
                                }
                                let v_val = v_row[lj].to_f64();
                                if !v_val.is_finite() {
                                    if !skipna {
                                        poison_t[lj] = 1;
                                        continue;
                                    }
                                }
                                let dv = if v_val.is_finite() {
                                    v_val * dp_k * inv_g
                                } else {
                                    0.0
                                };
                                let s_next = s_acc_t[lj] + dv;
                                let s_full = 0.5 * (s_acc_t[lj] + s_next);
                                let s_a = if is_first_level { 0.0 } else { s_prev_t[lj] };
                                let ps_j = ps_plane[col_j];
                                let p_hi_cap = p_f.min(ps_j);
                                if is_first_level {
                                    pt_cursor[lj] = project_bracket_into_bin::<true>(
                                        p_a_scalar,
                                        p_hi_cap,
                                        s_a,
                                        s_full,
                                        pt_cursor[lj],
                                        targets,
                                        col_j,
                                        hmap,
                                        local_psi,
                                        local_cnt,
                                    );
                                } else {
                                    pt_cursor[lj] = project_bracket_into_bin::<false>(
                                        p_a_scalar,
                                        p_hi_cap,
                                        s_a,
                                        s_full,
                                        pt_cursor[lj],
                                        targets,
                                        col_j,
                                        hmap,
                                        local_psi,
                                        local_cnt,
                                    );
                                }
                                p_prev_t[lj] = p_f;
                                s_prev_t[lj] = s_full;
                                s_acc_t[lj] = s_next;
                                if is_last_level {
                                    pt_cursor[lj] = project_bracket_into_bin::<false>(
                                        p_f,
                                        ps_j,
                                        s_full,
                                        s_next,
                                        pt_cursor[lj],
                                        targets,
                                        col_j,
                                        hmap,
                                        local_psi,
                                        local_cnt,
                                    );
                                    handle_below_surface_trailing(
                                        below_surface,
                                        ps_j,
                                        s_next,
                                        pt_cursor[lj],
                                        targets,
                                        col_j,
                                        hmap,
                                        local_psi,
                                        local_cnt,
                                    );
                                }
                            }
                        } else {
                            let a0 = ak[k_glob];
                            let b0 = bk[k_glob];
                            let a1 = ak[k_glob + 1];
                            let b1 = bk[k_glob + 1];
                            let da_k = hyb.da[k_glob];
                            let db_k = hyb.db[k_glob];
                            for lj in 0..tile_cols {
                                let col_j = col_start + lj;
                                if poison_t[lj] != 0 {
                                    continue;
                                }
                                let v_val = v_row[lj].to_f64();
                                if !v_val.is_finite() && !skipna {
                                    poison_t[lj] = 1;
                                    continue;
                                }
                                let ps_j = ps_plane[col_j];
                                let p_h0 = a0 + b0 * ps_j;
                                let p_h1 = a1 + b1 * ps_j;
                                let p_f = 0.5 * (p_h0 + p_h1);
                                let dp_k = da_k + db_k * ps_j;
                                let dv = if v_val.is_finite() {
                                    v_val * dp_k * inv_g
                                } else {
                                    0.0
                                };
                                let s_next = s_acc_t[lj] + dv;
                                let s_full = 0.5 * (s_acc_t[lj] + s_next);
                                let (p_a, s_a) = if is_first_level {
                                    (p_h0, 0.0)
                                } else {
                                    (p_prev_t[lj], s_prev_t[lj])
                                };
                                if is_first_level {
                                    pt_cursor[lj] = project_bracket_into_bin::<true>(
                                        p_a,
                                        p_f.min(ps_j),
                                        s_a,
                                        s_full,
                                        pt_cursor[lj],
                                        targets,
                                        col_j,
                                        hmap,
                                        local_psi,
                                        local_cnt,
                                    );
                                } else {
                                    pt_cursor[lj] = project_bracket_into_bin::<false>(
                                        p_a,
                                        p_f.min(ps_j),
                                        s_a,
                                        s_full,
                                        pt_cursor[lj],
                                        targets,
                                        col_j,
                                        hmap,
                                        local_psi,
                                        local_cnt,
                                    );
                                }
                                p_prev_t[lj] = p_f;
                                s_prev_t[lj] = s_full;
                                s_acc_t[lj] = s_next;
                                if is_last_level {
                                    pt_cursor[lj] = project_bracket_into_bin::<false>(
                                        p_f,
                                        ps_j,
                                        s_full,
                                        s_next,
                                        pt_cursor[lj],
                                        targets,
                                        col_j,
                                        hmap,
                                        local_psi,
                                        local_cnt,
                                    );
                                    handle_below_surface_trailing(
                                        below_surface,
                                        ps_j,
                                        s_next,
                                        pt_cursor[lj],
                                        targets,
                                        col_j,
                                        hmap,
                                        local_psi,
                                        local_cnt,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    // BottomUp: iterate local levels from bottom (`chunk_levels - 1`) upward (`0`).
                    // Accumulates `s_bot` from `0` at `ps` upward; projects `-s_bot` onto brackets.
                    // `+T_0` is added at `finalize()`!
                    for lk in (0..chunk_levels).rev() {
                        let k_glob = ks + lk;
                        let is_bottom_level = k_glob + 1 == nlev;
                        let is_top_level = k_glob == 0;
                        let v_row =
                            &v_plane[lk * ncol + col_start..lk * ncol + col_start + tile_cols];
                        let a0 = ak[k_glob];
                        let b0 = bk[k_glob];
                        let a1 = ak[k_glob + 1];
                        let b1 = bk[k_glob + 1];
                        let da_k = hyb.da[k_glob];
                        let db_k = hyb.db[k_glob];

                        for lj in 0..tile_cols {
                            let col_j = col_start + lj;
                            if poison_t[lj] != 0 {
                                continue;
                            }
                            let v_val = v_row[lj].to_f64();
                            if !v_val.is_finite() && !skipna {
                                poison_t[lj] = 1;
                                continue;
                            }
                            let ps_j = ps_plane[col_j];
                            let p_h0 = a0 + b0 * ps_j;
                            let p_h1 = a1 + b1 * ps_j;
                            let p_f = 0.5 * (p_h0 + p_h1);
                            let dp_k = da_k + db_k * ps_j;
                            let dv = if v_val.is_finite() {
                                v_val * dp_k * inv_g
                            } else {
                                0.0
                            };
                            // Centered midpoint integral `0.5 * (s_acc + s_bot_next)` places the streamfunction
                            // at full-level pressure `p_f` (trapezoidal midpoint across `[p_h0, p_h1]`), matching
                            // top-down `s_full` up to the sign/constant offset `+T_0` resolved at `finalize()`.
                            let s_bot_next = s_acc_t[lj] + dv;
                            let s_bot_full = 0.5 * (s_acc_t[lj] + s_bot_next);

                            // Bracket `[p_full_bot, ps]` (lowest level) or `(p_f, p_prev]` above:
                            // at the surface `s = 0` (`s_b_neg = 0.0`), linearly bridging `p_full_bot -> ps`.
                            let (p_b, s_b_neg) = if is_bottom_level {
                                (ps_j, 0.0)
                            } else {
                                (p_prev_t[lj], -s_prev_t[lj])
                            };
                            let _ = project_bracket_into_bin::<false>(
                                p_f,
                                p_b,
                                -s_bot_full,
                                s_b_neg,
                                0,
                                targets,
                                col_j,
                                hmap,
                                local_psi,
                                local_cnt,
                            );
                            if is_bottom_level {
                                handle_below_surface_trailing(
                                    below_surface,
                                    ps_j,
                                    0.0,
                                    0,
                                    targets,
                                    col_j,
                                    hmap,
                                    local_psi,
                                    local_cnt,
                                );
                            }
                            p_prev_t[lj] = p_f;
                            s_prev_t[lj] = s_bot_full;
                            s_acc_t[lj] = s_bot_next;
                            if is_top_level {
                                let _ = project_bracket_into_bin::<true>(
                                    p_h0,
                                    p_f.min(ps_j),
                                    -s_bot_next,
                                    -s_bot_full,
                                    0,
                                    targets,
                                    col_j,
                                    hmap,
                                    local_psi,
                                    local_cnt,
                                );
                            }
                        }
                    }
                }
                let _ = is_first_chunk;
            };

            let tile_count = ncol.div_ceil(stream_tile);
            if should_parallelize(ncol * chunk_levels) && tile_count > 1 {
                let min_tiles = (tile_count / (rayon::current_num_threads().max(1) * 2)).max(1);
                if let Some((acc_psi, acc_cnt, _)) = p_prev_buf
                    .par_chunks_mut(stream_tile)
                    .zip(s_acc_buf.par_chunks_mut(stream_tile))
                    .zip(s_prev_buf.par_chunks_mut(stream_tile))
                    .zip(poison_plane.par_chunks_mut(stream_tile))
                    .enumerate()
                    .with_min_len(min_tiles)
                    .fold(
                        || {
                            (
                                vec![0.0_f64; plane_out_len],
                                vec![0_u64; plane_out_len],
                                PtCursorBuf::new(stream_tile),
                            )
                        },
                        |(mut acc_psi, mut acc_cnt, mut pt_cursor), (t, (((a, b), c), d))| {
                            process_tile(
                                t,
                                a,
                                b,
                                c,
                                d,
                                &mut acc_psi,
                                &mut acc_cnt,
                                pt_cursor.as_mut_slice(),
                            );
                            (acc_psi, acc_cnt, pt_cursor)
                        },
                    )
                    .reduce_with(|(mut p0, mut c0, cur), (p1, c1, _)| {
                        for (a, b) in p0.iter_mut().zip(p1.iter()) {
                            *a += *b;
                        }
                        for (a, b) in c0.iter_mut().zip(c1.iter()) {
                            *a += *b;
                        }
                        (p0, c0, cur)
                    })
                {
                    for (dst, src) in psi_plane.iter_mut().zip(acc_psi.iter()) {
                        *dst += *src;
                    }
                    for (dst, src) in cnt_plane.iter_mut().zip(acc_cnt.iter()) {
                        *dst += *src;
                    }
                }
            } else {
                let mut pt_cursor = PtCursorBuf::new(stream_tile);
                for (t, (((a, b), c), d)) in p_prev_buf
                    .chunks_mut(stream_tile)
                    .zip(s_acc_buf.chunks_mut(stream_tile))
                    .zip(s_prev_buf.chunks_mut(stream_tile))
                    .zip(poison_plane.chunks_mut(stream_tile))
                    .enumerate()
                {
                    process_tile(
                        t,
                        a,
                        b,
                        c,
                        d,
                        psi_plane,
                        cnt_plane,
                        pt_cursor.as_mut_slice(),
                    );
                }
            }
        }
        Ok(())
    }

    fn update_pressure_1d_chunk<T: ZeroAllocFloat>(
        &mut self,
        wind_chunk: &[T],
        chunk_levels: usize,
        ks: usize,
        _ke: usize,
    ) -> Result<()> {
        let p1d = self.p1d.as_ref().unwrap();
        if p1d.reversed {
            return Err(FullposError::InvalidArgument(
                "StreamingMassStreamfunctionState pressure mode expects ascending pressures (top-to-bottom)".to_string(),
            ));
        }
        let nlev = self.nlev;
        let ncol = self.ncol;
        let n_plev = self.targets.n_plev;
        let n_axis = self.hmap.n_axis();
        let plane_out_len = n_plev * n_axis;
        let inv_g = 1.0 / self.constants.g;
        let skipna = self.skipna;
        let top_down = self.direction == StreamDirection::TopDown;
        let below_surface = self.below_surface;
        let hmap = &self.hmap;
        let targets = &self.targets;
        let ps_opt = self.ps.as_deref();
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();

        for o in 0..self.n_outer {
            let v_plane = &wind_chunk[o * chunk_levels * ncol..(o + 1) * chunk_levels * ncol];
            let ps_plane = ps_opt.map(|s| &s[o * ncol..(o + 1) * ncol]);
            let seam = &mut self.seams[o];
            let poison_plane = &mut self.poisoned[o * ncol..(o + 1) * ncol];
            let psi_plane = &mut self.psi_accum[o * plane_out_len..(o + 1) * plane_out_len];
            let cnt_plane = &mut self.active_count[o * plane_out_len..(o + 1) * plane_out_len];

            let p_prev_buf = &mut seam.coord_seam[..ncol];
            let (s_acc_buf, s_prev_buf) = seam.field_seams.split_at_mut(ncol);
            let s_prev_buf = &mut s_prev_buf[..ncol];

            let tile_count = ncol.div_ceil(stream_tile);
            let process_tile = |t_idx: usize,
                                p_prev_t: &mut [f64],
                                s_acc_t: &mut [f64],
                                s_prev_t: &mut [f64],
                                poison_t: &mut [u8],
                                local_psi: &mut [f64],
                                local_cnt: &mut [u64]| {
                let col_start = t_idx * stream_tile;
                let tile_cols = p_prev_t.len();

                if top_down {
                    for lk in 0..chunk_levels {
                        let k_glob = ks + lk;
                        let is_first = k_glob == 0;
                        let is_last = k_glob + 1 == nlev;
                        let p_lo_k = p1d.p_lo[k_glob];
                        let p_hi_k = p1d.p_hi[k_glob];
                        let p_f = 0.5 * (p_lo_k + p_hi_k);
                        let v_row =
                            &v_plane[lk * ncol + col_start..lk * ncol + col_start + tile_cols];

                        for lj in 0..tile_cols {
                            let col_j = col_start + lj;
                            if poison_t[lj] != 0 {
                                continue;
                            }
                            let ps_j = ps_plane.map_or(p1d.p_hi[nlev - 1], |s| s[col_j]);
                            let col_bot = if p1d.is_full {
                                ps_j.max(p1d.p_hi[nlev - 1]).min(ps_j)
                            } else {
                                ps_j.min(p1d.p_hi[nlev - 1])
                            };
                            let eff_hi = if p1d.is_full && is_last {
                                ps_j.max(p_hi_k)
                            } else {
                                p_hi_k
                            };
                            let active_dp = (eff_hi.min(col_bot) - p_lo_k).max(0.0);
                            let v_val = v_row[lj].to_f64();
                            if active_dp > 0.0 && !v_val.is_finite() && !skipna {
                                poison_t[lj] = 1;
                                continue;
                            }
                            let dv = if active_dp > 0.0 && v_val.is_finite() {
                                v_val * active_dp * inv_g
                            } else {
                                0.0
                            };
                            let s_next = s_acc_t[lj] + dv;
                            let s_full = 0.5 * (s_acc_t[lj] + s_next);
                            let (p_a, s_a) = if is_first {
                                (p_lo_k, 0.0)
                            } else {
                                (p_prev_t[lj], s_prev_t[lj])
                            };
                            if is_first {
                                project_bracket_into_bin::<true>(
                                    p_a,
                                    p_f.min(col_bot),
                                    s_a,
                                    s_full,
                                    0,
                                    targets,
                                    col_j,
                                    hmap,
                                    local_psi,
                                    local_cnt,
                                );
                            } else {
                                project_bracket_into_bin::<false>(
                                    p_a,
                                    p_f.min(col_bot),
                                    s_a,
                                    s_full,
                                    0,
                                    targets,
                                    col_j,
                                    hmap,
                                    local_psi,
                                    local_cnt,
                                );
                            }
                            p_prev_t[lj] = p_f;
                            s_prev_t[lj] = s_full;
                            s_acc_t[lj] = s_next;
                            if is_last {
                                project_bracket_into_bin::<false>(
                                    p_f, col_bot, s_full, s_next, 0, targets, col_j, hmap,
                                    local_psi, local_cnt,
                                );
                                handle_below_surface_trailing(
                                    below_surface,
                                    col_bot,
                                    s_next,
                                    0,
                                    targets,
                                    col_j,
                                    hmap,
                                    local_psi,
                                    local_cnt,
                                );
                            }
                        }
                    }
                } else {
                    for lk in (0..chunk_levels).rev() {
                        let k_glob = ks + lk;
                        let is_bottom = k_glob + 1 == nlev;
                        let is_top = k_glob == 0;
                        let p_lo_k = p1d.p_lo[k_glob];
                        let p_hi_k = p1d.p_hi[k_glob];
                        let p_f = 0.5 * (p_lo_k + p_hi_k);
                        let v_row =
                            &v_plane[lk * ncol + col_start..lk * ncol + col_start + tile_cols];

                        for lj in 0..tile_cols {
                            let col_j = col_start + lj;
                            if poison_t[lj] != 0 {
                                continue;
                            }
                            let ps_j = ps_plane.map_or(p1d.p_hi[nlev - 1], |s| s[col_j]);
                            let col_bot = ps_j.min(p1d.p_hi[nlev - 1]);
                            let eff_hi = if p1d.is_full && is_bottom {
                                ps_j.max(p_hi_k)
                            } else {
                                p_hi_k
                            };
                            let active_dp = (eff_hi.min(col_bot) - p_lo_k).max(0.0);
                            let v_val = v_row[lj].to_f64();
                            if active_dp > 0.0 && !v_val.is_finite() && !skipna {
                                poison_t[lj] = 1;
                                continue;
                            }
                            let dv = if active_dp > 0.0 && v_val.is_finite() {
                                v_val * active_dp * inv_g
                            } else {
                                0.0
                            };
                            let s_bot_next = s_acc_t[lj] + dv;
                            let s_bot_full = 0.5 * (s_acc_t[lj] + s_bot_next);
                            let (p_b, s_b_neg) = if is_bottom {
                                (col_bot, 0.0)
                            } else {
                                (p_prev_t[lj], -s_prev_t[lj])
                            };
                            project_bracket_into_bin::<false>(
                                p_f,
                                p_b,
                                -s_bot_full,
                                s_b_neg,
                                0,
                                targets,
                                col_j,
                                hmap,
                                local_psi,
                                local_cnt,
                            );
                            if is_bottom {
                                handle_below_surface_trailing(
                                    below_surface,
                                    col_bot,
                                    0.0,
                                    0,
                                    targets,
                                    col_j,
                                    hmap,
                                    local_psi,
                                    local_cnt,
                                );
                            }
                            p_prev_t[lj] = p_f;
                            s_prev_t[lj] = s_bot_full;
                            s_acc_t[lj] = s_bot_next;
                            if is_top {
                                project_bracket_into_bin::<true>(
                                    p_lo_k,
                                    p_f.min(col_bot),
                                    -s_bot_next,
                                    -s_bot_full,
                                    0,
                                    targets,
                                    col_j,
                                    hmap,
                                    local_psi,
                                    local_cnt,
                                );
                            }
                        }
                    }
                }
            };

            if should_parallelize(ncol * chunk_levels) && tile_count > 1 {
                let min_tiles = (tile_count / (rayon::current_num_threads().max(1) * 2)).max(1);
                if let Some((acc_psi, acc_cnt)) = p_prev_buf
                    .par_chunks_mut(stream_tile)
                    .zip(s_acc_buf.par_chunks_mut(stream_tile))
                    .zip(s_prev_buf.par_chunks_mut(stream_tile))
                    .zip(poison_plane.par_chunks_mut(stream_tile))
                    .enumerate()
                    .with_min_len(min_tiles)
                    .fold(
                        || (vec![0.0_f64; plane_out_len], vec![0_u64; plane_out_len]),
                        |(mut acc_psi, mut acc_cnt), (t, (((a, b), c), d))| {
                            process_tile(t, a, b, c, d, &mut acc_psi, &mut acc_cnt);
                            (acc_psi, acc_cnt)
                        },
                    )
                    .reduce_with(|(mut p0, mut c0), (p1, c1)| {
                        for (a, b) in p0.iter_mut().zip(p1.iter()) {
                            *a += *b;
                        }
                        for (a, b) in c0.iter_mut().zip(c1.iter()) {
                            *a += *b;
                        }
                        (p0, c0)
                    })
                {
                    for (dst, src) in psi_plane.iter_mut().zip(acc_psi.iter()) {
                        *dst += *src;
                    }
                    for (dst, src) in cnt_plane.iter_mut().zip(acc_cnt.iter()) {
                        *dst += *src;
                    }
                }
            } else {
                for (t, (((a, b), c), d)) in p_prev_buf
                    .chunks_mut(stream_tile)
                    .zip(s_acc_buf.chunks_mut(stream_tile))
                    .zip(s_prev_buf.chunks_mut(stream_tile))
                    .zip(poison_plane.chunks_mut(stream_tile))
                    .enumerate()
                {
                    process_tile(t, a, b, c, d, psi_plane, cnt_plane);
                }
            }
        }
        Ok(())
    }

    /// Finalize streamfunction `(n_outer, n_plev, n_axis)`, optionally adding a 2D barotropic
    /// wind increment (`dv` for `Meridional`, `du` for `Zonal`, shape `(n_outer, ncol)`) in closed
    /// form in a single `O(2D)` pass without re-reading 3D velocity chunks.
    pub fn finalize_with_barotropic(&self, barotropic_wind: Option<&[f64]>) -> Result<Vec<f64>> {
        ensure_not_consumed(self.consumed)?;
        self.validate_barotropic_wind(barotropic_wind)?;
        let mut out = self.psi_accum.clone();
        self.finalize_msf_in_place(&mut out, &self.active_count, barotropic_wind);
        Ok(out)
    }

    /// Finalize streamfunction with optional barotropic increment and zero-copy consumption
    /// (`consume = true`) of internal accumulator buffers.
    pub fn finalize_with_barotropic_consume(
        &mut self,
        barotropic_wind: Option<&[f64]>,
        consume: bool,
    ) -> Result<Vec<f64>> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize_with_barotropic(barotropic_wind);
        }
        self.validate_barotropic_wind(barotropic_wind)?;
        let mut out = std::mem::take(&mut self.psi_accum);
        let cnt = std::mem::take(&mut self.active_count);
        self.finalize_msf_in_place(&mut out, &cnt, barotropic_wind);
        drop(cnt);
        drop(std::mem::take(&mut self.poisoned));
        self.consumed = true;
        Ok(out)
    }

    fn validate_barotropic_wind(&self, barotropic_wind: Option<&[f64]>) -> Result<()> {
        let total_cols = self.n_outer * self.ncol;
        if let Some(bw) = barotropic_wind {
            if bw.len() != total_cols {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("barotropic_wind len {total_cols}"),
                    actual: bw.len().to_string(),
                });
            }
        }
        Ok(())
    }

    fn finalize_msf_in_place(&self, out: &mut [f64], cnt: &[u64], barotropic_wind: Option<&[f64]>) {
        let n_plev = self.targets.n_plev;
        let n_axis = self.hmap.n_axis();
        let plane_out_len = n_plev * n_axis;
        let inv_g = 1.0 / self.constants.g;
        let need_t0 = self.direction == StreamDirection::BottomUp;

        if need_t0 || barotropic_wind.is_some() {
            for o in 0..self.n_outer {
                let psi_plane = &mut out[o * plane_out_len..(o + 1) * plane_out_len];
                let seam = &self.seams[o];
                let t0_plane = &seam.field_seams[..self.ncol];
                let poison_plane = &self.poisoned[o * self.ncol..(o + 1) * self.ncol];
                let bw_plane = barotropic_wind.map(|s| &s[o * self.ncol..(o + 1) * self.ncol]);
                let ps_plane = self
                    .ps
                    .as_deref()
                    .map(|s| &s[o * self.ncol..(o + 1) * self.ncol]);

                for j in 0..self.ncol {
                    if poison_plane[j] != 0 {
                        continue;
                    }
                    let (p_top_j, p_bot_j) = self.col_p_bounds(ps_plane, j);
                    let t0_j = if need_t0 { t0_plane[j] } else { 0.0 };
                    let bw_j = bw_plane.map_or(0.0, |s| s[j]);

                    for p_idx in 0..n_plev {
                        let p_out = self.targets.orig_idx[p_idx];
                        let pt = self.targets.sorted_pa[p_idx];
                        if pt < p_top_j {
                            continue;
                        }
                        if pt <= p_bot_j {
                            let corr = t0_j + bw_j * (pt - p_top_j) * inv_g;
                            if corr != 0.0 {
                                let row_off = p_out * n_axis;
                                match &self.hmap {
                                    MsfHorizontalMap::OneToOne {
                                        bin_of_point,
                                        weight_of_point,
                                        ..
                                    } => {
                                        let b = bin_of_point[j];
                                        if b != u32::MAX {
                                            psi_plane[row_off + b as usize] +=
                                                corr * weight_of_point[j];
                                        }
                                    }
                                    MsfHorizontalMap::Csr {
                                        row_ptr,
                                        bin_idx,
                                        weights,
                                        ..
                                    } => {
                                        let r0 = row_ptr[j] as usize;
                                        let r1 = row_ptr[j + 1] as usize;
                                        for p in r0..r1 {
                                            psi_plane[row_off + bin_idx[p] as usize] +=
                                                corr * weights[p];
                                        }
                                    }
                                }
                            }
                        } else if self.below_surface == BelowSurfacePolicy::Clamp {
                            let corr = t0_j + bw_j * (p_bot_j - p_top_j) * inv_g;
                            if corr != 0.0 {
                                let row_off = p_out * n_axis;
                                match &self.hmap {
                                    MsfHorizontalMap::OneToOne {
                                        bin_of_point,
                                        weight_of_point,
                                        ..
                                    } => {
                                        let b = bin_of_point[j];
                                        if b != u32::MAX {
                                            psi_plane[row_off + b as usize] +=
                                                corr * weight_of_point[j];
                                        }
                                    }
                                    MsfHorizontalMap::Csr {
                                        row_ptr,
                                        bin_idx,
                                        weights,
                                        ..
                                    } => {
                                        let r0 = row_ptr[j] as usize;
                                        let r1 = row_ptr[j + 1] as usize;
                                        for p in r0..r1 {
                                            psi_plane[row_off + bin_idx[p] as usize] +=
                                                corr * weights[p];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Mark bins with 0 active grid cells or poisoned columns (`skipna=False`) as NaN
        for o in 0..self.n_outer {
            let psi_plane = &mut out[o * plane_out_len..(o + 1) * plane_out_len];
            let cnt_plane = &cnt[o * plane_out_len..(o + 1) * plane_out_len];
            let poison_plane = &self.poisoned[o * self.ncol..(o + 1) * self.ncol];
            let ps_plane = self
                .ps
                .as_deref()
                .map(|s| &s[o * self.ncol..(o + 1) * self.ncol]);

            for (dst, &c) in psi_plane.iter_mut().zip(cnt_plane.iter()) {
                if c == 0 {
                    *dst = f64::NAN;
                }
            }
            for (j, &pflag) in poison_plane.iter().enumerate() {
                if pflag == 0 {
                    continue;
                }
                let (p_top_j, p_bot_j) = self.col_p_bounds(ps_plane, j);
                for p_idx in 0..n_plev {
                    let pt = self.targets.sorted_pa[p_idx];
                    if pt < p_top_j
                        || (pt > p_bot_j && self.below_surface == BelowSurfacePolicy::Mask)
                    {
                        continue;
                    }
                    let row_off = self.targets.orig_idx[p_idx] * n_axis;
                    match &self.hmap {
                        MsfHorizontalMap::OneToOne { bin_of_point, .. } => {
                            let b = bin_of_point[j];
                            if b != u32::MAX {
                                psi_plane[row_off + b as usize] = f64::NAN;
                            }
                        }
                        MsfHorizontalMap::Csr {
                            row_ptr, bin_idx, ..
                        } => {
                            let r0 = row_ptr[j] as usize;
                            let r1 = row_ptr[j + 1] as usize;
                            for p in r0..r1 {
                                psi_plane[row_off + bin_idx[p] as usize] = f64::NAN;
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn col_p_bounds(&self, ps_plane: Option<&[f64]>, j: usize) -> (f64, f64) {
        if let Some(ref hyb) = self.hyb {
            let ps_j = ps_plane.unwrap()[j];
            (hyb.ak[0] + hyb.bk[0] * ps_j, ps_j)
        } else {
            let p1d = self.p1d.as_ref().unwrap();
            let top = p1d.p_lo[0];
            let bot = match ps_plane {
                Some(s) => s[j].min(p1d.p_hi[self.nlev - 1]),
                None => p1d.p_hi[self.nlev - 1],
            };
            (top, bot)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_below_surface_trailing(
    policy: BelowSurfacePolicy,
    p_bot: f64,
    s_bot_val: f64,
    p_start_idx: usize,
    targets: &TargetPressures,
    col_j: usize,
    hmap: &MsfHorizontalMap,
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    if policy == BelowSurfacePolicy::Mask {
        return;
    }
    let val = match policy {
        BelowSurfacePolicy::Clamp => s_bot_val,
        BelowSurfacePolicy::Zero => 0.0,
        BelowSurfacePolicy::Mask => unreachable!(),
    };
    let n_plev = targets.n_plev;
    let n_axis = hmap.n_axis();
    let mut idx = p_start_idx;
    while idx < n_plev && targets.sorted_pa[idx] <= p_bot {
        idx += 1;
    }
    while idx < n_plev {
        let p_out = targets.orig_idx[idx];
        let row_off = p_out * n_axis;
        accumulate_point_to_bins(
            col_j,
            val,
            hmap,
            &mut local_psi[row_off..row_off + n_axis],
            &mut local_cnt[row_off..row_off + n_axis],
        );
        idx += 1;
    }
}

impl StreamingAccumulator for StreamingMassStreamfunctionState {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        self.estimate_memory_bytes_typed(chunk_levels, self.input_is_f32)
    }

    fn reset(&mut self) {
        StreamingMassStreamfunctionState::reset(self);
    }

    fn finalize(&self) -> Result<Self::Output> {
        self.finalize_with_barotropic(None)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        self.finalize_with_barotropic_consume(None, consume)
    }
}

/// Full-column overturning mass streamfunction `psi` on hybrid coordinates `(ak, bk, ps)`.
///
/// Streams `(n_outer, nlev, npoints)` wind (`v` for `Meridional`, `u` for `Zonal`) top-down
/// onto `target_pressures_pa` (Pa) using [`StreamingMassStreamfunctionState`], applying
/// centered midpoint integrals, `[p_full_bot, ps]` surface bridging, `below_surface`, and
/// optional `O(2D)` `barotropic_wind` adjustment.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn mass_streamfunction_hybrid<T: ZeroAllocFloat>(
    wind: &[T],
    n_outer: usize,
    nlev: usize,
    hmap: &MsfHorizontalMap,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_pressures_pa: &[f64],
    below_surface: BelowSurfacePolicy,
    skipna: bool,
    barotropic_wind: Option<&[f64]>,
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    let mut state = StreamingMassStreamfunctionState::new_hybrid(
        n_outer,
        nlev,
        hmap.clone(),
        ak,
        bk,
        ps,
        target_pressures_pa,
        StreamDirection::TopDown,
        below_surface,
        skipna,
        *constants,
    )?;
    state.update_chunk(wind, nlev, Some(0), Some(nlev))?;
    state.finalize_with_barotropic(barotropic_wind)
}

/// Full-column overturning mass streamfunction `psi` on 1D pressure levels.
///
/// Accepts ascending or descending `pressures` (Pa) (`is_full = true` midpoints or `false`
/// interfaces) and optional `ps` surface truncation; when `target_pressures_pa` is `None`,
/// emits on the input pressure levels directly.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn mass_streamfunction_pressure_1d<T: ZeroAllocFloat, P: FullposFloat>(
    wind: &[T],
    n_outer: usize,
    nlev: usize,
    hmap: &MsfHorizontalMap,
    pressures: &[P],
    is_full: bool,
    ps: Option<&[f64]>,
    target_pressures_pa: Option<&[f64]>,
    below_surface: BelowSurfacePolicy,
    skipna: bool,
    barotropic_wind: Option<&[f64]>,
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    let npoints = hmap.npoints();
    let expected_len = n_outer
        .checked_mul(nlev)
        .and_then(|v| v.checked_mul(npoints))
        .ok_or_else(|| FullposError::InvalidArgument("wind length overflow".to_string()))?;
    if wind.len() != expected_len {
        return Err(FullposError::DimensionMismatch {
            expected: format!("wind len {expected_len}"),
            actual: wind.len().to_string(),
        });
    }

    if let Some(targets) = target_pressures_pa {
        // Ascending check; if descending, reverse view on-the-fly in Streaming state
        let mut p_vec: Vec<f64> = pressures.iter().map(|v| v.to_f64()).collect();
        let rev = p_vec.len() >= 2 && p_vec[p_vec.len() - 1] < p_vec[0];
        if rev {
            p_vec.reverse();
            let mut w_rev = T::alloc_zeroed(wind.len());
            for o in 0..n_outer {
                for k in 0..nlev {
                    let src_off = (o * nlev + (nlev - 1 - k)) * npoints;
                    let dst_off = (o * nlev + k) * npoints;
                    w_rev[dst_off..dst_off + npoints]
                        .copy_from_slice(&wind[src_off..src_off + npoints]);
                }
            }
            let mut state = StreamingMassStreamfunctionState::new_pressure_1d(
                n_outer,
                nlev,
                hmap.clone(),
                &p_vec,
                is_full,
                ps,
                targets,
                StreamDirection::TopDown,
                below_surface,
                skipna,
                *constants,
            )?;
            state.update_chunk(&w_rev, nlev, Some(0), Some(nlev))?;
            return state.finalize_with_barotropic(barotropic_wind);
        }
        let mut state = StreamingMassStreamfunctionState::new_pressure_1d(
            n_outer,
            nlev,
            hmap.clone(),
            &p_vec,
            is_full,
            ps,
            targets,
            StreamDirection::TopDown,
            below_surface,
            skipna,
            *constants,
        )?;
        state.update_chunk(wind, nlev, Some(0), Some(nlev))?;
        return state.finalize_with_barotropic(barotropic_wind);
    }

    // Native pressure levels directly: output shape (n_outer, nlev, n_axis)
    let p1d = if is_full {
        Pressure1DGeom::from_full(
            pressures,
            nlev,
            BoundSpec::None,
            BoundSpec::None,
            ps.is_some(),
        )?
    } else {
        Pressure1DGeom::from_half(
            pressures,
            nlev,
            BoundSpec::None,
            BoundSpec::None,
            ps.is_some(),
        )?
    };
    let n_axis = hmap.n_axis();
    let inv_g = 1.0 / constants.g;
    let total_cols = n_outer * npoints;
    if let Some(ps_s) = ps {
        if ps_s.len() != total_cols {
            return Err(FullposError::DimensionMismatch {
                expected: format!("surface_pressure len {total_cols}"),
                actual: ps_s.len().to_string(),
            });
        }
    }
    if let Some(bw) = barotropic_wind {
        if bw.len() != total_cols {
            return Err(FullposError::DimensionMismatch {
                expected: format!("barotropic_wind len {total_cols}"),
                actual: bw.len().to_string(),
            });
        }
    }

    let mut out = vec![0.0_f64; n_outer * nlev * n_axis];
    let mut cnt = vec![0_u64; n_outer * nlev * n_axis];
    let rev = p1d.reversed;

    for o in 0..n_outer {
        let w_plane = &wind[o * nlev * npoints..(o + 1) * nlev * npoints];
        let ps_plane = ps.map(|s| &s[o * npoints..(o + 1) * npoints]);
        let bw_plane = barotropic_wind.map(|s| &s[o * npoints..(o + 1) * npoints]);
        let out_plane = &mut out[o * nlev * n_axis..(o + 1) * nlev * n_axis];
        let cnt_plane = &mut cnt[o * nlev * n_axis..(o + 1) * n_axis * nlev];

        for j in 0..npoints {
            let ps_j = ps_plane.map(|s| s[j]);
            let bw_j = bw_plane.map_or(0.0, |s| s[j]);
            let mut s_acc = 0.0_f64;
            let mut poisoned = false;
            let mut step = |k: usize| {
                let p_lo = p1d.p_lo[k];
                let p_hi = p1d.p_hi[k];
                let eff_hi = if is_full && ((!rev && k + 1 == nlev) || (rev && k == 0)) {
                    ps_j.map_or(p_hi, |p_s| p_s.max(p_hi))
                } else {
                    p_hi
                };
                let col_bot = ps_j.map_or(p_hi, |p_s| p_s.min(eff_hi));
                let dp = (col_bot - p_lo).max(0.0);
                let p_mid = 0.5 * (p_lo + p_hi);
                let is_above = ps_j.map_or(true, |p_s| p_mid <= p_s);

                if !is_above {
                    // Below topography
                    match below_surface {
                        BelowSurfacePolicy::Mask => return,
                        BelowSurfacePolicy::Clamp => {
                            let row_off = k * n_axis;
                            accumulate_point_to_bins(
                                j,
                                if poisoned { f64::NAN } else { s_acc },
                                hmap,
                                &mut out_plane[row_off..row_off + n_axis],
                                &mut cnt_plane[row_off..row_off + n_axis],
                            );
                            return;
                        }
                        BelowSurfacePolicy::Zero => {
                            let row_off = k * n_axis;
                            accumulate_point_to_bins(
                                j,
                                0.0,
                                hmap,
                                &mut out_plane[row_off..row_off + n_axis],
                                &mut cnt_plane[row_off..row_off + n_axis],
                            );
                            return;
                        }
                    }
                }
                if poisoned {
                    let row_off = k * n_axis;
                    accumulate_point_to_bins(
                        j,
                        f64::NAN,
                        hmap,
                        &mut out_plane[row_off..row_off + n_axis],
                        &mut cnt_plane[row_off..row_off + n_axis],
                    );
                    return;
                }
                let v_raw = w_plane[k * npoints + j].to_f64();
                if !v_raw.is_finite() {
                    if !skipna {
                        poisoned = true;
                        let row_off = k * n_axis;
                        accumulate_point_to_bins(
                            j,
                            f64::NAN,
                            hmap,
                            &mut out_plane[row_off..row_off + n_axis],
                            &mut cnt_plane[row_off..row_off + n_axis],
                        );
                        return;
                    }
                    // skipna=True: skip masked point
                    return;
                }
                let v_eff = v_raw + bw_j;
                let s_next = s_acc + v_eff * dp * inv_g;
                let s_full = 0.5 * (s_acc + s_next);
                s_acc = s_next;
                let row_off = k * n_axis;
                accumulate_point_to_bins(
                    j,
                    s_full,
                    hmap,
                    &mut out_plane[row_off..row_off + n_axis],
                    &mut cnt_plane[row_off..row_off + n_axis],
                );
            };
            if !rev {
                for k in 0..nlev {
                    step(k);
                }
            } else {
                for k in (0..nlev).rev() {
                    step(k);
                }
            }
        }
    }

    for (dst, &c) in out.iter_mut().zip(cnt.iter()) {
        if c == 0 {
            *dst = f64::NAN;
        }
    }
    Ok(out)
}

/// Default Earth radius constant exported for convenience.
pub const DEFAULT_EARTH_RADIUS: f64 = RA;

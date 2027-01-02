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
use fullpos_core::streaming::par_for_each_vec;
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::column_cumsum::{HybridGeom, Pressure1DGeom};
use crate::column_integral::{BoundSpec, ZeroAllocFloat};
use crate::constants::ThermodynamicConstants;
use crate::pp_chain::should_parallelize;
use crate::stream_state::{
    ensure_not_consumed, fmax_fast, fmin_fast, reset_vec_with, validate_surface_pressures,
    ChunkSeamState, StreamDirection, StreamingAccumulator, StreamingMemoryEstimate,
};

#[expect(
    clippy::large_enum_variant,
    reason = "inline 256-element stack cursor avoids per-worker tile heap allocation"
)]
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

/// Overturning axis for [`mass_streamfunction_hybrid`] and [`mass_streamfunction_pressure_1d`].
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
        /// Horizontal metric weight `dx` or `dy` \[m\] (already includes area normalization if any).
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
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![TWO_PI]);
    }
    let mut widths = Vec::with_capacity(n);
    let span = (lons_deg[n - 1] - lons_deg[0]).abs();
    let d_first = (lons_deg[1] - lons_deg[0]).abs();
    let d_last = (lons_deg[n - 1] - lons_deg[n - 2]).abs();
    let tol = 1.0e-5_f64;
    let periodic = if (span - 360.0).abs() <= tol {
        true
    } else if span < 360.0 - tol {
        let d_wrap = 360.0 - span;
        let est_span = span + 0.5 * (d_first + d_last);
        let is_uniform = n == 2
            || lons_deg
                .windows(2)
                .all(|w| ((w[1] - w[0]).abs() - d_first).abs() <= 1.0e-4 * d_first.max(1.0));
        if is_uniform {
            (est_span - 360.0).abs() <= 1.0e-3 * d_first.max(1.0)
        } else {
            (est_span >= 360.0 - tol
                && (est_span - 360.0).abs() <= 1.0e-3 * d_first.max(d_last).max(1.0))
                || (span >= 240.0 - tol && d_wrap <= d_first.max(d_last) + tol)
        }
    } else {
        false
    };
    if periodic {
        let sgn = (lons_deg[1] - lons_deg[0]).signum();
        for i in 0..n {
            let prev = if i == 0 {
                lons_deg[n - 1] - 360.0 * sgn
            } else {
                lons_deg[i - 1]
            };
            let next = if i + 1 == n {
                lons_deg[0] + 360.0 * sgn
            } else {
                lons_deg[i + 1]
            };
            widths.push((0.5 * (next - prev)).abs().to_radians());
        }
    } else {
        for i in 0..n {
            let w_deg = if i == 0 {
                d_first
            } else if i + 1 == n {
                d_last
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
        let val = if dp <= 0.0 || pt == p_hi {
            s_hi
        } else if pt == p_lo {
            s_lo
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

#[inline(always)]
fn add_weighted_to_bins(col_j: usize, val: f64, hmap: &MsfHorizontalMap, psi_row: &mut [f64]) {
    match hmap {
        MsfHorizontalMap::OneToOne {
            bin_of_point,
            weight_of_point,
            ..
        } => {
            let b = bin_of_point[col_j];
            if b != u32::MAX {
                psi_row[b as usize] += val * weight_of_point[col_j];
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
                psi_row[bin_idx[p] as usize] += val * weights[p];
            }
        }
    }
}

#[inline(always)]
fn mask_bins_nan(col_j: usize, hmap: &MsfHorizontalMap, psi_row: &mut [f64]) {
    match hmap {
        MsfHorizontalMap::OneToOne { bin_of_point, .. } => {
            let b = bin_of_point[col_j];
            if b != u32::MAX {
                psi_row[b as usize] = f64::NAN;
            }
        }
        MsfHorizontalMap::Csr {
            row_ptr, bin_idx, ..
        } => {
            let r0 = row_ptr[col_j] as usize;
            let r1 = row_ptr[col_j + 1] as usize;
            for p in r0..r1 {
                psi_row[bin_idx[p] as usize] = f64::NAN;
            }
        }
    }
}

#[inline(always)]
fn pressure_1d_col_bot(p1d: &Pressure1DGeom, ps_opt: Option<f64>) -> f64 {
    let p_top_end = p1d.p_hi[p1d.p_hi.len() - 1];
    match ps_opt {
        Some(ps_j) if p1d.is_full => ps_j,
        Some(ps_j) => fmin_fast(ps_j, p_top_end),
        None => p_top_end,
    }
}

#[inline(always)]
fn msf_clip_dv(
    p_lo: f64,
    eff_hi: f64,
    col_bot: f64,
    v_val: f64,
    inv_g: f64,
    skipna: bool,
    poison_slot: &mut u8,
) -> Option<f64> {
    let active_dp = fmax_fast(fmin_fast(eff_hi, col_bot) - p_lo, 0.0);
    if active_dp > 0.0 && !v_val.is_finite() && !skipna {
        *poison_slot = 1;
        return None;
    }
    Some(if active_dp > 0.0 && v_val.is_finite() {
        v_val * active_dp * inv_g
    } else {
        0.0
    })
}

#[inline(always)]
fn msf_unclipped_dv(
    dp: f64,
    v_val: f64,
    inv_g: f64,
    skipna: bool,
    poison_slot: &mut u8,
) -> Option<f64> {
    if v_val.is_finite() {
        Some(v_val * dp * inv_g)
    } else if !skipna {
        *poison_slot = 1;
        None
    } else {
        Some(0.0)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn advance_msf_fast_interior<const TOP_DOWN: bool>(
    p_f: f64,
    dv: f64,
    col_j: usize,
    cursor: &mut usize,
    p_prev: &mut f64,
    s_prev: &mut f64,
    s_acc: &mut f64,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    let s_next = *s_acc + dv;
    let s_full = 0.5 * (*s_acc + s_next);
    if TOP_DOWN {
        *cursor = project_bracket_into_bin::<false>(
            *p_prev, p_f, *s_prev, s_full, *cursor, targets, col_j, hmap, local_psi, local_cnt,
        );
    } else {
        let _ = project_bracket_into_bin::<false>(
            p_f, *p_prev, -s_full, -*s_prev, 0, targets, col_j, hmap, local_psi, local_cnt,
        );
    }
    *p_prev = p_f;
    *s_prev = s_full;
    *s_acc = s_next;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn advance_msf_general_step<const TOP_DOWN: bool, const EDGE_START: bool, const EDGE_END: bool>(
    p_lo_k: f64,
    eff_hi: f64,
    col_bot: f64,
    dv: f64,
    col_j: usize,
    cursor: &mut usize,
    p_prev: &mut f64,
    s_prev: &mut f64,
    s_acc: &mut f64,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    below_surface: BelowSurfacePolicy,
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    if TOP_DOWN {
        advance_msf_top_down::<EDGE_START, EDGE_END>(
            p_lo_k,
            eff_hi,
            col_bot,
            dv,
            col_j,
            cursor,
            p_prev,
            s_prev,
            s_acc,
            targets,
            hmap,
            below_surface,
            local_psi,
            local_cnt,
        );
    } else {
        advance_msf_bottom_up::<EDGE_START, EDGE_END>(
            p_lo_k,
            eff_hi,
            col_bot,
            dv,
            col_j,
            p_prev,
            s_prev,
            s_acc,
            targets,
            hmap,
            below_surface,
            local_psi,
            local_cnt,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn advance_msf_top_down<const IS_FIRST: bool, const IS_LAST: bool>(
    p_lo_k: f64,
    eff_hi: f64,
    col_bot: f64,
    dv: f64,
    col_j: usize,
    cursor: &mut usize,
    p_prev: &mut f64,
    s_prev: &mut f64,
    s_acc: &mut f64,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    below_surface: BelowSurfacePolicy,
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    if p_lo_k >= col_bot {
        if IS_FIRST {
            *p_prev = p_lo_k;
            *s_prev = 0.0;
            if p_lo_k == col_bot {
                *cursor = project_bracket_into_bin::<true>(
                    p_lo_k, col_bot, 0.0, 0.0, *cursor, targets, col_j, hmap, local_psi, local_cnt,
                );
            }
        }
    } else {
        let p_f = 0.5 * (p_lo_k + fmin_fast(eff_hi, col_bot));
        let s_next = *s_acc + dv;
        let s_full = 0.5 * (*s_acc + s_next);
        *cursor = if IS_FIRST {
            project_bracket_into_bin::<true>(
                p_lo_k, p_f, 0.0, s_full, *cursor, targets, col_j, hmap, local_psi, local_cnt,
            )
        } else {
            project_bracket_into_bin::<false>(
                *p_prev, p_f, *s_prev, s_full, *cursor, targets, col_j, hmap, local_psi, local_cnt,
            )
        };
        *p_prev = p_f;
        *s_prev = s_full;
        *s_acc = s_next;
    }
    if IS_LAST {
        if *p_prev < col_bot {
            *cursor = project_bracket_into_bin::<false>(
                *p_prev, col_bot, *s_prev, *s_acc, *cursor, targets, col_j, hmap, local_psi,
                local_cnt,
            );
        }
        handle_below_surface_trailing(
            below_surface,
            col_bot,
            *s_acc,
            *cursor,
            targets,
            col_j,
            hmap,
            local_psi,
            local_cnt,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn advance_msf_bottom_up<const IS_BOTTOM: bool, const IS_TOP: bool>(
    p_lo_k: f64,
    eff_hi: f64,
    col_bot: f64,
    dv: f64,
    col_j: usize,
    p_prev: &mut f64,
    s_prev: &mut f64,
    s_acc: &mut f64,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    below_surface: BelowSurfacePolicy,
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    if IS_BOTTOM {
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
    if p_lo_k >= col_bot {
        if IS_BOTTOM {
            *p_prev = col_bot;
            *s_prev = 0.0;
        }
        if IS_TOP && p_lo_k == col_bot {
            let _ = project_bracket_into_bin::<true>(
                p_lo_k, col_bot, -*s_acc, -*s_acc, 0, targets, col_j, hmap, local_psi, local_cnt,
            );
        }
        return;
    }
    let p_f = 0.5 * (p_lo_k + fmin_fast(eff_hi, col_bot));
    let s_bot_next = *s_acc + dv;
    let s_bot_full = 0.5 * (*s_acc + s_bot_next);
    let (p_b, s_b_neg) = if IS_BOTTOM {
        (col_bot, 0.0)
    } else {
        (*p_prev, -*s_prev)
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
    *p_prev = p_f;
    *s_prev = s_bot_full;
    *s_acc = s_bot_next;
    if IS_TOP {
        let _ = project_bracket_into_bin::<true>(
            p_lo_k,
            p_f,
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

#[allow(clippy::too_many_arguments)]
fn run_hybrid_tile_general<
    T: ZeroAllocFloat,
    const TOP_DOWN: bool,
    const EDGE_START: bool,
    const EDGE_END: bool,
>(
    a0: f64,
    b0: f64,
    a1: f64,
    b1: f64,
    v_row: &[T],
    ps_tile: &[f64],
    col_start: usize,
    tile_cols: usize,
    inv_g: f64,
    skipna: bool,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    below_surface: BelowSurfacePolicy,
    pt_cursor: &mut [usize],
    p_prev_t: &mut [f64],
    s_prev_t: &mut [f64],
    s_acc_t: &mut [f64],
    poison_t: &mut [u8],
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    for lj in 0..tile_cols {
        if poison_t[lj] != 0 {
            continue;
        }
        let ps_j = ps_tile[lj];
        let p_h0 = a0 + b0 * ps_j;
        let p_h1 = a1 + b1 * ps_j;
        let Some(dv) = msf_clip_dv(
            p_h0,
            p_h1,
            ps_j,
            v_row[lj].to_f64(),
            inv_g,
            skipna,
            &mut poison_t[lj],
        ) else {
            continue;
        };
        advance_msf_general_step::<TOP_DOWN, EDGE_START, EDGE_END>(
            p_h0,
            p_h1,
            ps_j,
            dv,
            col_start + lj,
            &mut pt_cursor[lj],
            &mut p_prev_t[lj],
            &mut s_prev_t[lj],
            &mut s_acc_t[lj],
            targets,
            hmap,
            below_surface,
            local_psi,
            local_cnt,
        );
    }
}

#[inline(always)]
fn hybrid_layer_ab(ak: &[f64], bk: &[f64], k: usize, reversed: bool) -> (f64, f64, f64, f64) {
    if reversed {
        (ak[k + 1], bk[k + 1], ak[k], bk[k])
    } else {
        (ak[k], bk[k], ak[k + 1], bk[k + 1])
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn run_hybrid_interior_level<T: ZeroAllocFloat, const PHYS_TOP_DOWN: bool>(
    k_glob: usize,
    nlev: usize,
    reversed: bool,
    n_pure_p: usize,
    ak: &[f64],
    bk: &[f64],
    pure_p_half: &[f64],
    pure_p_full: &[f64],
    pure_dp: &[f64],
    v_row: &[T],
    ps_tile: &[f64],
    ps_min: f64,
    ps_max: f64,
    col_start: usize,
    tile_cols: usize,
    inv_g: f64,
    skipna: bool,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    below_surface: BelowSurfacePolicy,
    pt_cursor: &mut [usize],
    p_prev_t: &mut [f64],
    s_prev_t: &mut [f64],
    s_acc_t: &mut [f64],
    poison_t: &mut [u8],
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    let k_phys = if reversed { nlev - 1 - k_glob } else { k_glob };
    if k_phys < n_pure_p {
        let p_h0 = pure_p_half[k_phys];
        let p_h1 = pure_p_half[k_phys + 1];
        if p_h0 < p_h1 && p_h1 <= ps_min {
            let p_f = pure_p_full[k_phys];
            let dp_k = pure_dp[k_phys];
            for lj in 0..tile_cols {
                if poison_t[lj] != 0 {
                    continue;
                }
                let Some(dv) =
                    msf_unclipped_dv(dp_k, v_row[lj].to_f64(), inv_g, skipna, &mut poison_t[lj])
                else {
                    continue;
                };
                advance_msf_fast_interior::<PHYS_TOP_DOWN>(
                    p_f,
                    dv,
                    col_start + lj,
                    &mut pt_cursor[lj],
                    &mut p_prev_t[lj],
                    &mut s_prev_t[lj],
                    &mut s_acc_t[lj],
                    targets,
                    hmap,
                    local_psi,
                    local_cnt,
                );
            }
            return;
        }
        run_hybrid_tile_general::<T, PHYS_TOP_DOWN, false, false>(
            p_h0,
            0.0,
            p_h1,
            0.0,
            v_row,
            ps_tile,
            col_start,
            tile_cols,
            inv_g,
            skipna,
            targets,
            hmap,
            below_surface,
            pt_cursor,
            p_prev_t,
            s_prev_t,
            s_acc_t,
            poison_t,
            local_psi,
            local_cnt,
        );
        return;
    }

    let (a0, b0, a1, b1) = hybrid_layer_ab(ak, bk, k_glob, reversed);
    if hybrid_layer_strictly_above(a0, b0, a1, b1, ps_min, ps_max) {
        for lj in 0..tile_cols {
            if poison_t[lj] != 0 {
                continue;
            }
            let ps_j = ps_tile[lj];
            let p_h0 = a0 + b0 * ps_j;
            let p_h1 = a1 + b1 * ps_j;
            let Some(dv) = msf_unclipped_dv(
                p_h1 - p_h0,
                v_row[lj].to_f64(),
                inv_g,
                skipna,
                &mut poison_t[lj],
            ) else {
                continue;
            };
            advance_msf_fast_interior::<PHYS_TOP_DOWN>(
                0.5 * (p_h0 + p_h1),
                dv,
                col_start + lj,
                &mut pt_cursor[lj],
                &mut p_prev_t[lj],
                &mut s_prev_t[lj],
                &mut s_acc_t[lj],
                targets,
                hmap,
                local_psi,
                local_cnt,
            );
        }
    } else {
        run_hybrid_tile_general::<T, PHYS_TOP_DOWN, false, false>(
            a0,
            b0,
            a1,
            b1,
            v_row,
            ps_tile,
            col_start,
            tile_cols,
            inv_g,
            skipna,
            targets,
            hmap,
            below_surface,
            pt_cursor,
            p_prev_t,
            s_prev_t,
            s_acc_t,
            poison_t,
            local_psi,
            local_cnt,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hybrid_tile<T: ZeroAllocFloat, const PHYS_TOP_DOWN: bool>(
    ks: usize,
    chunk_levels: usize,
    nlev: usize,
    reversed: bool,
    ncol: usize,
    n_pure_p: usize,
    ak: &[f64],
    bk: &[f64],
    pure_p_half: &[f64],
    pure_p_full: &[f64],
    pure_dp: &[f64],
    v_plane: &[T],
    ps_tile: &[f64],
    ps_min: f64,
    ps_max: f64,
    col_start: usize,
    tile_cols: usize,
    inv_g: f64,
    skipna: bool,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    below_surface: BelowSurfacePolicy,
    pt_cursor: &mut [usize],
    p_prev_t: &mut [f64],
    s_prev_t: &mut [f64],
    s_acc_t: &mut [f64],
    poison_t: &mut [u8],
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    if PHYS_TOP_DOWN {
        pt_cursor[..tile_cols].fill(0);
    }
    let index_forward = PHYS_TOP_DOWN != reversed;
    if index_forward {
        let mut lk_start = 0_usize;
        let mut lk_end = chunk_levels;
        if ks == 0 {
            let v_row = &v_plane[col_start..col_start + tile_cols];
            let (a0, b0, a1, b1) = hybrid_layer_ab(ak, bk, 0, reversed);
            if nlev == 1 {
                run_hybrid_tile_general::<T, PHYS_TOP_DOWN, true, true>(
                    a0,
                    b0,
                    a1,
                    b1,
                    v_row,
                    ps_tile,
                    col_start,
                    tile_cols,
                    inv_g,
                    skipna,
                    targets,
                    hmap,
                    below_surface,
                    pt_cursor,
                    p_prev_t,
                    s_prev_t,
                    s_acc_t,
                    poison_t,
                    local_psi,
                    local_cnt,
                );
                return;
            }
            run_hybrid_tile_general::<T, PHYS_TOP_DOWN, true, false>(
                a0,
                b0,
                a1,
                b1,
                v_row,
                ps_tile,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
            lk_start = 1;
        }
        let peel_last = ks + chunk_levels == nlev && lk_end > lk_start;
        if peel_last {
            lk_end -= 1;
        }
        for lk in lk_start..lk_end {
            let k_glob = ks + lk;
            let v_row = &v_plane[lk * ncol + col_start..lk * ncol + col_start + tile_cols];
            run_hybrid_interior_level::<T, PHYS_TOP_DOWN>(
                k_glob,
                nlev,
                reversed,
                n_pure_p,
                ak,
                bk,
                pure_p_half,
                pure_p_full,
                pure_dp,
                v_row,
                ps_tile,
                ps_min,
                ps_max,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
        }
        if peel_last {
            let lk = chunk_levels - 1;
            let k_glob = ks + lk;
            let v_row = &v_plane[lk * ncol + col_start..lk * ncol + col_start + tile_cols];
            let (a0, b0, a1, b1) = hybrid_layer_ab(ak, bk, k_glob, reversed);
            run_hybrid_tile_general::<T, PHYS_TOP_DOWN, false, true>(
                a0,
                b0,
                a1,
                b1,
                v_row,
                ps_tile,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
        }
    } else {
        let mut lk_start = 0_usize;
        let mut lk_end = chunk_levels;
        if ks + chunk_levels == nlev {
            let lk = chunk_levels - 1;
            let k_glob = ks + lk;
            let v_row = &v_plane[lk * ncol + col_start..lk * ncol + col_start + tile_cols];
            let (a0, b0, a1, b1) = hybrid_layer_ab(ak, bk, k_glob, reversed);
            if nlev == 1 {
                run_hybrid_tile_general::<T, PHYS_TOP_DOWN, true, true>(
                    a0,
                    b0,
                    a1,
                    b1,
                    v_row,
                    ps_tile,
                    col_start,
                    tile_cols,
                    inv_g,
                    skipna,
                    targets,
                    hmap,
                    below_surface,
                    pt_cursor,
                    p_prev_t,
                    s_prev_t,
                    s_acc_t,
                    poison_t,
                    local_psi,
                    local_cnt,
                );
                return;
            }
            run_hybrid_tile_general::<T, PHYS_TOP_DOWN, true, false>(
                a0,
                b0,
                a1,
                b1,
                v_row,
                ps_tile,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
            lk_end -= 1;
        }
        let peel_top = ks == 0 && lk_end > lk_start;
        if peel_top {
            lk_start = 1;
        }
        for lk in (lk_start..lk_end).rev() {
            let k_glob = ks + lk;
            let v_row = &v_plane[lk * ncol + col_start..lk * ncol + col_start + tile_cols];
            run_hybrid_interior_level::<T, PHYS_TOP_DOWN>(
                k_glob,
                nlev,
                reversed,
                n_pure_p,
                ak,
                bk,
                pure_p_half,
                pure_p_full,
                pure_dp,
                v_row,
                ps_tile,
                ps_min,
                ps_max,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
        }
        if peel_top {
            let v_row = &v_plane[col_start..col_start + tile_cols];
            let (a0, b0, a1, b1) = hybrid_layer_ab(ak, bk, 0, reversed);
            run_hybrid_tile_general::<T, PHYS_TOP_DOWN, false, true>(
                a0,
                b0,
                a1,
                b1,
                v_row,
                ps_tile,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_p1d_tile_general<
    T: ZeroAllocFloat,
    const TOP_DOWN: bool,
    const EDGE_START: bool,
    const EDGE_END: bool,
>(
    k_glob: usize,
    p1d: &Pressure1DGeom,
    v_row: &[T],
    ps_plane: Option<&[f64]>,
    col_start: usize,
    tile_cols: usize,
    inv_g: f64,
    skipna: bool,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    below_surface: BelowSurfacePolicy,
    pt_cursor: &mut [usize],
    p_prev_t: &mut [f64],
    s_prev_t: &mut [f64],
    s_acc_t: &mut [f64],
    poison_t: &mut [u8],
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    let p_lo_k = p1d.p_lo[k_glob];
    let p_hi_k = p1d.p_hi[k_glob];
    for lj in 0..tile_cols {
        if poison_t[lj] != 0 {
            continue;
        }
        let col_j = col_start + lj;
        let col_bot = pressure_1d_col_bot(p1d, ps_plane.map(|s| s[col_j]));
        let eff_hi = if p1d.is_full && ((TOP_DOWN && EDGE_END) || (!TOP_DOWN && EDGE_START)) {
            fmax_fast(col_bot, p_hi_k)
        } else {
            p_hi_k
        };
        let Some(dv) = msf_clip_dv(
            p_lo_k,
            eff_hi,
            col_bot,
            v_row[lj].to_f64(),
            inv_g,
            skipna,
            &mut poison_t[lj],
        ) else {
            continue;
        };
        advance_msf_general_step::<TOP_DOWN, EDGE_START, EDGE_END>(
            p_lo_k,
            eff_hi,
            col_bot,
            dv,
            col_j,
            &mut pt_cursor[lj],
            &mut p_prev_t[lj],
            &mut s_prev_t[lj],
            &mut s_acc_t[lj],
            targets,
            hmap,
            below_surface,
            local_psi,
            local_cnt,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn run_p1d_interior_level<T: ZeroAllocFloat, const TOP_DOWN: bool>(
    k_glob: usize,
    p1d: &Pressure1DGeom,
    v_row: &[T],
    ps_plane: Option<&[f64]>,
    ps_min: f64,
    col_start: usize,
    tile_cols: usize,
    inv_g: f64,
    skipna: bool,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    below_surface: BelowSurfacePolicy,
    pt_cursor: &mut [usize],
    p_prev_t: &mut [f64],
    s_prev_t: &mut [f64],
    s_acc_t: &mut [f64],
    poison_t: &mut [u8],
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    let p_lo_k = p1d.p_lo[k_glob];
    let p_hi_k = p1d.p_hi[k_glob];
    if p_lo_k < p_hi_k && p_hi_k <= ps_min {
        let p_f = 0.5 * (p_lo_k + p_hi_k);
        let dp_k = p_hi_k - p_lo_k;
        for lj in 0..tile_cols {
            if poison_t[lj] != 0 {
                continue;
            }
            let Some(dv) =
                msf_unclipped_dv(dp_k, v_row[lj].to_f64(), inv_g, skipna, &mut poison_t[lj])
            else {
                continue;
            };
            advance_msf_fast_interior::<TOP_DOWN>(
                p_f,
                dv,
                col_start + lj,
                &mut pt_cursor[lj],
                &mut p_prev_t[lj],
                &mut s_prev_t[lj],
                &mut s_acc_t[lj],
                targets,
                hmap,
                local_psi,
                local_cnt,
            );
        }
    } else {
        run_p1d_tile_general::<T, TOP_DOWN, false, false>(
            k_glob,
            p1d,
            v_row,
            ps_plane,
            col_start,
            tile_cols,
            inv_g,
            skipna,
            targets,
            hmap,
            below_surface,
            pt_cursor,
            p_prev_t,
            s_prev_t,
            s_acc_t,
            poison_t,
            local_psi,
            local_cnt,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_p1d_tile<T: ZeroAllocFloat, const TOP_DOWN: bool, const WIND_REV: bool>(
    ks: usize,
    chunk_levels: usize,
    nlev: usize,
    ncol: usize,
    p1d: &Pressure1DGeom,
    v_plane: &[T],
    ps_plane: Option<&[f64]>,
    ps_min: f64,
    col_start: usize,
    tile_cols: usize,
    inv_g: f64,
    skipna: bool,
    targets: &TargetPressures,
    hmap: &MsfHorizontalMap,
    below_surface: BelowSurfacePolicy,
    pt_cursor: &mut [usize],
    p_prev_t: &mut [f64],
    s_prev_t: &mut [f64],
    s_acc_t: &mut [f64],
    poison_t: &mut [u8],
    local_psi: &mut [f64],
    local_cnt: &mut [u64],
) {
    let src_k = |lk: usize| if WIND_REV { nlev - 1 - (ks + lk) } else { lk };
    if TOP_DOWN {
        pt_cursor[..tile_cols].fill(0);
        let mut lk_start = 0_usize;
        let mut lk_end = chunk_levels;
        if ks == 0 {
            let v_row =
                &v_plane[src_k(0) * ncol + col_start..src_k(0) * ncol + col_start + tile_cols];
            if nlev == 1 {
                run_p1d_tile_general::<T, true, true, true>(
                    0,
                    p1d,
                    v_row,
                    ps_plane,
                    col_start,
                    tile_cols,
                    inv_g,
                    skipna,
                    targets,
                    hmap,
                    below_surface,
                    pt_cursor,
                    p_prev_t,
                    s_prev_t,
                    s_acc_t,
                    poison_t,
                    local_psi,
                    local_cnt,
                );
                return;
            }
            run_p1d_tile_general::<T, true, true, false>(
                0,
                p1d,
                v_row,
                ps_plane,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
            lk_start = 1;
        }
        let peel_last = ks + chunk_levels == nlev && lk_end > lk_start;
        if peel_last {
            lk_end -= 1;
        }
        for lk in lk_start..lk_end {
            let k_glob = ks + lk;
            let v_row =
                &v_plane[src_k(lk) * ncol + col_start..src_k(lk) * ncol + col_start + tile_cols];
            run_p1d_interior_level::<T, true>(
                k_glob,
                p1d,
                v_row,
                ps_plane,
                ps_min,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
        }
        if peel_last {
            let lk = chunk_levels - 1;
            let k_glob = ks + lk;
            let v_row =
                &v_plane[src_k(lk) * ncol + col_start..src_k(lk) * ncol + col_start + tile_cols];
            run_p1d_tile_general::<T, true, false, true>(
                k_glob,
                p1d,
                v_row,
                ps_plane,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
        }
    } else {
        let mut lk_start = 0_usize;
        let mut lk_end = chunk_levels;
        if ks + chunk_levels == nlev {
            let lk = chunk_levels - 1;
            let k_glob = ks + lk;
            let v_row =
                &v_plane[src_k(lk) * ncol + col_start..src_k(lk) * ncol + col_start + tile_cols];
            if nlev == 1 {
                run_p1d_tile_general::<T, false, true, true>(
                    k_glob,
                    p1d,
                    v_row,
                    ps_plane,
                    col_start,
                    tile_cols,
                    inv_g,
                    skipna,
                    targets,
                    hmap,
                    below_surface,
                    pt_cursor,
                    p_prev_t,
                    s_prev_t,
                    s_acc_t,
                    poison_t,
                    local_psi,
                    local_cnt,
                );
                return;
            }
            run_p1d_tile_general::<T, false, true, false>(
                k_glob,
                p1d,
                v_row,
                ps_plane,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
            lk_end -= 1;
        }
        let peel_top = ks == 0 && lk_end > lk_start;
        if peel_top {
            lk_start = 1;
        }
        for lk in (lk_start..lk_end).rev() {
            let k_glob = ks + lk;
            let v_row =
                &v_plane[src_k(lk) * ncol + col_start..src_k(lk) * ncol + col_start + tile_cols];
            run_p1d_interior_level::<T, false>(
                k_glob,
                p1d,
                v_row,
                ps_plane,
                ps_min,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
        }
        if peel_top {
            let v_row =
                &v_plane[src_k(0) * ncol + col_start..src_k(0) * ncol + col_start + tile_cols];
            run_p1d_tile_general::<T, false, false, true>(
                0,
                p1d,
                v_row,
                ps_plane,
                col_start,
                tile_cols,
                inv_g,
                skipna,
                targets,
                hmap,
                below_surface,
                pt_cursor,
                p_prev_t,
                s_prev_t,
                s_acc_t,
                poison_t,
                local_psi,
                local_cnt,
            );
        }
    }
}

#[inline(always)]
fn hybrid_layer_strictly_above(
    a0: f64,
    b0: f64,
    a1: f64,
    b1: f64,
    ps_min: f64,
    ps_max: f64,
) -> bool {
    let p0_min = a0 + b0 * ps_min;
    let p1_min = a1 + b1 * ps_min;
    let p0_max = a0 + b0 * ps_max;
    let p1_max = a1 + b1 * ps_max;
    let top_ok = (a1 == 0.0 && b1 == 1.0)
        || (p1_min < ps_min - 1.0e-12 * ps_min.abs().max(1.0)
            && p1_max < ps_max - 1.0e-12 * ps_max.abs().max(1.0));
    let dp_ok = p1_min - p0_min > 1.0e-12 * p1_min.abs().max(1.0)
        && p1_max - p0_max > 1.0e-12 * p1_max.abs().max(1.0);
    top_ok && dp_ok
}

#[allow(clippy::too_many_arguments)]
fn dispatch_msf_tiles<F>(
    seam_bufs: Option<(&mut [f64], &mut [f64], &mut [f64])>,
    poison_plane: &mut [u8],
    psi_plane: &mut [f64],
    cnt_plane: &mut [u64],
    stream_tile: usize,
    plane_out_len: usize,
    ncol: usize,
    chunk_levels: usize,
    process_tile: F,
) where
    F: Fn(
            usize,
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [u8],
            &mut [f64],
            &mut [u64],
            &mut [usize],
        ) + Sync
        + Send,
{
    let tile_count = ncol.div_ceil(stream_tile);
    let parallel = should_parallelize(ncol * chunk_levels) && tile_count > 1;
    let min_tiles = (tile_count / (fullpos_core::active_rayon_threads().max(1) * 2)).max(1);
    match seam_bufs {
        Some((p_prev_buf, s_acc_buf, s_prev_buf)) => {
            if parallel {
                let batch_elems = min_tiles * stream_tile;
                let n_batches = tile_count.div_ceil(min_tiles);
                let mut partials: Vec<(Vec<f64>, Vec<u64>)> = (0..n_batches)
                    .map(|_| (vec![0.0_f64; plane_out_len], vec![0_u64; plane_out_len]))
                    .collect();
                let jobs: Vec<_> = p_prev_buf
                    .chunks_mut(batch_elems)
                    .zip(s_acc_buf.chunks_mut(batch_elems))
                    .zip(s_prev_buf.chunks_mut(batch_elems))
                    .zip(poison_plane.chunks_mut(batch_elems))
                    .zip(partials.iter_mut())
                    .enumerate()
                    .collect();
                par_for_each_vec(
                    jobs,
                    true,
                    |(b_idx, ((((a_b, b_b), c_b), d_b), (acc_psi, acc_cnt)))| {
                        let mut pt_cursor = PtCursorBuf::new(stream_tile);
                        let t_base = b_idx * min_tiles;
                        for (lt, (((a, b), c), d)) in a_b
                            .chunks_mut(stream_tile)
                            .zip(b_b.chunks_mut(stream_tile))
                            .zip(c_b.chunks_mut(stream_tile))
                            .zip(d_b.chunks_mut(stream_tile))
                            .enumerate()
                        {
                            process_tile(
                                t_base + lt,
                                a,
                                b,
                                c,
                                d,
                                acc_psi,
                                acc_cnt,
                                pt_cursor.as_mut_slice(),
                            );
                        }
                    },
                );
                for (acc_psi, acc_cnt) in partials {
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
        None => {
            if parallel {
                let batch_elems = min_tiles * stream_tile;
                let n_batches = tile_count.div_ceil(min_tiles);
                let mut partials: Vec<(Vec<f64>, Vec<u64>)> = (0..n_batches)
                    .map(|_| (vec![0.0_f64; plane_out_len], vec![0_u64; plane_out_len]))
                    .collect();
                let jobs: Vec<_> = poison_plane
                    .chunks_mut(batch_elems)
                    .zip(partials.iter_mut())
                    .enumerate()
                    .collect();
                par_for_each_vec(jobs, true, |(b_idx, (d_b, (acc_psi, acc_cnt)))| {
                    let mut pt_cursor = PtCursorBuf::new(stream_tile);
                    let mut scratch = vec![0.0_f64; 3 * stream_tile];
                    let t_base = b_idx * min_tiles;
                    for (lt, d) in d_b.chunks_mut(stream_tile).enumerate() {
                        let tw = d.len();
                        let (a, bc) = scratch.split_at_mut(stream_tile);
                        let (b, c) = bc.split_at_mut(stream_tile);
                        a[..tw].fill(0.0);
                        b[..tw].fill(0.0);
                        c[..tw].fill(0.0);
                        process_tile(
                            t_base + lt,
                            &mut a[..tw],
                            &mut b[..tw],
                            &mut c[..tw],
                            d,
                            acc_psi,
                            acc_cnt,
                            pt_cursor.as_mut_slice(),
                        );
                    }
                });
                for (acc_psi, acc_cnt) in partials {
                    for (dst, src) in psi_plane.iter_mut().zip(acc_psi.iter()) {
                        *dst += *src;
                    }
                    for (dst, src) in cnt_plane.iter_mut().zip(acc_cnt.iter()) {
                        *dst += *src;
                    }
                }
            } else {
                let mut pt_cursor = PtCursorBuf::new(stream_tile);
                let mut scratch = vec![0.0_f64; 3 * stream_tile];
                for (t, d) in poison_plane.chunks_mut(stream_tile).enumerate() {
                    let tw = d.len();
                    let (a, bc) = scratch.split_at_mut(stream_tile);
                    let (b, c) = bc.split_at_mut(stream_tile);
                    a[..tw].fill(0.0);
                    b[..tw].fill(0.0);
                    c[..tw].fill(0.0);
                    process_tile(
                        t,
                        &mut a[..tw],
                        &mut b[..tw],
                        &mut c[..tw],
                        d,
                        psi_plane,
                        cnt_plane,
                        pt_cursor.as_mut_slice(),
                    );
                }
            }
        }
    }
}

#[inline]
fn plane_seam_bufs(
    seams: &mut [ChunkSeamState],
    o: usize,
    ncol: usize,
) -> Option<(&mut [f64], &mut [f64], &mut [f64])> {
    let seam = seams.get_mut(o)?;
    let p_prev_buf = &mut seam.coord_seam[..ncol];
    let (s_acc_buf, s_prev_buf) = seam.field_seams.split_at_mut(ncol);
    Some((p_prev_buf, s_acc_buf, &mut s_prev_buf[..ncol]))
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
    #[allow(clippy::too_many_arguments)]
    fn build_state(
        n_outer: usize,
        nlev: usize,
        ncol: usize,
        total_cols: usize,
        hmap: MsfHorizontalMap,
        targets: TargetPressures,
        hyb: Option<HybridGeom>,
        p1d: Option<Pressure1DGeom>,
        ps: Option<Vec<f64>>,
        direction: StreamDirection,
        below_surface: BelowSurfacePolicy,
        skipna: bool,
        constants: ThermodynamicConstants,
        n_pure_p: usize,
        pure_p_half: Vec<f64>,
        pure_p_full: Vec<f64>,
        pure_dp: Vec<f64>,
        allocate_seams: bool,
    ) -> Result<Self> {
        let mut seams = if allocate_seams {
            Vec::with_capacity(n_outer)
        } else {
            Vec::new()
        };
        if allocate_seams {
            for _ in 0..n_outer {
                // 1 overlap level, 2 field seams: [0] = s_acc, [1] = s_prev; coord_seam = p_full_prev
                seams.push(ChunkSeamState::new(ncol, nlev, 1, 2, direction, false)?);
            }
        }
        let out_len = n_outer * targets.n_plev * hmap.n_axis();
        Ok(Self {
            n_outer,
            nlev,
            ncol,
            hmap,
            targets,
            hyb,
            p1d,
            ps,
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

    fn validate_common_ctor(
        n_outer: usize,
        nlev: usize,
        hmap: &MsfHorizontalMap,
        constants: &ThermodynamicConstants,
    ) -> Result<(usize, usize)> {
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
        Ok((ncol, total_cols))
    }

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
        Self::new_hybrid_with_seams(
            n_outer,
            nlev,
            hmap,
            ak,
            bk,
            ps,
            target_pressures_pa,
            direction,
            below_surface,
            skipna,
            constants,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_hybrid_with_seams(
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
        allocate_seams: bool,
    ) -> Result<Self> {
        let (ncol, total_cols) = Self::validate_common_ctor(n_outer, nlev, &hmap, &constants)?;
        let hyb = HybridGeom::new(ak, bk, nlev, ps, total_cols)?;
        let targets = TargetPressures::new(target_pressures_pa)?;

        let mut n_pure_p = 0_usize;
        if hyb.reversed {
            while n_pure_p + 1 < nlev
                && bk[nlev - n_pure_p] == 0.0
                && bk[nlev - 1 - n_pure_p] == 0.0
            {
                n_pure_p += 1;
            }
        } else {
            while n_pure_p + 1 < nlev && bk[n_pure_p] == 0.0 && bk[n_pure_p + 1] == 0.0 {
                n_pure_p += 1;
            }
        }
        let mut pure_p_half = Vec::with_capacity(n_pure_p + 1);
        let mut pure_p_full = Vec::with_capacity(n_pure_p);
        let mut pure_dp = Vec::with_capacity(n_pure_p);
        if n_pure_p > 0 {
            if hyb.reversed {
                for p in 0..=n_pure_p {
                    pure_p_half.push(ak[nlev - p]);
                }
            } else {
                pure_p_half.extend_from_slice(&ak[..=n_pure_p]);
            }
            for p in 0..n_pure_p {
                pure_p_full.push(0.5 * (pure_p_half[p] + pure_p_half[p + 1]));
                pure_dp.push(pure_p_half[p + 1] - pure_p_half[p]);
            }
        }

        let effective_direction = if !allocate_seams && hyb.reversed {
            StreamDirection::BottomUp
        } else {
            direction
        };

        Self::build_state(
            n_outer,
            nlev,
            ncol,
            total_cols,
            hmap,
            targets,
            Some(hyb),
            None,
            Some(ps.to_vec()),
            effective_direction,
            below_surface,
            skipna,
            constants,
            n_pure_p,
            pure_p_half,
            pure_p_full,
            pure_dp,
            allocate_seams,
        )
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
        Self::new_pressure_1d_with_seams(
            n_outer,
            nlev,
            hmap,
            pressures,
            is_full,
            ps,
            target_pressures_pa,
            direction,
            below_surface,
            skipna,
            constants,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_pressure_1d_with_seams<P: FullposFloat>(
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
        allocate_seams: bool,
    ) -> Result<Self> {
        let (ncol, total_cols) = Self::validate_common_ctor(n_outer, nlev, &hmap, &constants)?;
        if let Some(ps_s) = ps {
            validate_surface_pressures(ps_s, total_cols)?;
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
        if p1d.reversed {
            return Err(FullposError::InvalidArgument(
                "StreamingMassStreamfunctionState pressure mode expects ascending pressures (top-to-bottom)".to_string(),
            ));
        }
        let targets = TargetPressures::new(target_pressures_pa)?;
        Self::build_state(
            n_outer,
            nlev,
            ncol,
            total_cols,
            hmap,
            targets,
            None,
            Some(p1d),
            ps.map(|s| s.to_vec()),
            direction,
            below_surface,
            skipna,
            constants,
            0,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            allocate_seams,
        )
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
        let threads = fullpos_core::active_rayon_threads().max(1) as u64;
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

        let (ks, ke) = if self.seams.is_empty() {
            let ks = k_start.unwrap_or(0);
            let ke = k_stop.unwrap_or(ks + chunk_levels);
            if ke.saturating_sub(ks) != chunk_levels || ke > self.nlev {
                return Err(FullposError::InvalidArgument(format!(
                    "chunk range [{ks}, {ke}) length {} != chunk_levels {chunk_levels}",
                    ke.saturating_sub(ks)
                )));
            }
            (ks, ke)
        } else {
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
        let hyb = self.hyb.as_ref().ok_or_else(|| {
            FullposError::InvalidArgument(
                "StreamingMassStreamfunctionState: missing hybrid metadata".to_string(),
            )
        })?;
        let ps_all = self.ps.as_ref().ok_or_else(|| {
            FullposError::InvalidArgument(
                "StreamingMassStreamfunctionState: missing surface pressure for hybrid mode"
                    .to_string(),
            )
        })?;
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
        let reversed = hyb.reversed;
        let phys_top_down = (self.direction == StreamDirection::TopDown) != reversed;
        let below_surface = self.below_surface;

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
            let poison_plane = &mut self.poisoned[o * ncol..(o + 1) * ncol];
            let psi_plane = &mut self.psi_accum[o * plane_out_len..(o + 1) * plane_out_len];
            let cnt_plane = &mut self.active_count[o * plane_out_len..(o + 1) * plane_out_len];
            let seam_bufs = plane_seam_bufs(&mut self.seams, o, ncol);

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
                let ps_tile = &ps_plane[col_start..col_start + tile_cols];
                let mut ps_min = f64::INFINITY;
                let mut ps_max = f64::NEG_INFINITY;
                for &ps_j in ps_tile {
                    ps_min = fmin_fast(ps_min, ps_j);
                    ps_max = fmax_fast(ps_max, ps_j);
                }

                if phys_top_down {
                    run_hybrid_tile::<T, true>(
                        ks,
                        chunk_levels,
                        nlev,
                        reversed,
                        ncol,
                        n_pure_p,
                        ak,
                        bk,
                        pure_p_half,
                        pure_p_full,
                        pure_dp,
                        v_plane,
                        ps_tile,
                        ps_min,
                        ps_max,
                        col_start,
                        tile_cols,
                        inv_g,
                        skipna,
                        targets,
                        hmap,
                        below_surface,
                        pt_cursor,
                        p_prev_t,
                        s_prev_t,
                        s_acc_t,
                        poison_t,
                        local_psi,
                        local_cnt,
                    );
                } else {
                    run_hybrid_tile::<T, false>(
                        ks,
                        chunk_levels,
                        nlev,
                        reversed,
                        ncol,
                        n_pure_p,
                        ak,
                        bk,
                        pure_p_half,
                        pure_p_full,
                        pure_dp,
                        v_plane,
                        ps_tile,
                        ps_min,
                        ps_max,
                        col_start,
                        tile_cols,
                        inv_g,
                        skipna,
                        targets,
                        hmap,
                        below_surface,
                        pt_cursor,
                        p_prev_t,
                        s_prev_t,
                        s_acc_t,
                        poison_t,
                        local_psi,
                        local_cnt,
                    );
                }
            };

            dispatch_msf_tiles(
                seam_bufs,
                poison_plane,
                psi_plane,
                cnt_plane,
                stream_tile,
                plane_out_len,
                ncol,
                chunk_levels,
                process_tile,
            );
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
        self.update_pressure_1d_impl::<T, false>(wind_chunk, chunk_levels, ks)
    }

    fn update_pressure_1d_monolithic<T: ZeroAllocFloat>(
        &mut self,
        wind: &[T],
        wind_rev: bool,
    ) -> Result<()> {
        let nlev = self.nlev;
        if wind_rev {
            self.update_pressure_1d_impl::<T, true>(wind, nlev, 0)?;
        } else {
            self.update_pressure_1d_impl::<T, false>(wind, nlev, 0)?;
        }
        for s in &mut self.seams {
            s.commit_chunk_range(0, nlev, 1)?;
        }
        Ok(())
    }

    fn update_pressure_1d_impl<T: ZeroAllocFloat, const WIND_REV: bool>(
        &mut self,
        wind_chunk: &[T],
        chunk_levels: usize,
        ks: usize,
    ) -> Result<()> {
        let p1d = self.p1d.as_ref().ok_or_else(|| {
            FullposError::InvalidArgument(
                "StreamingMassStreamfunctionState: missing 1D pressure metadata".to_string(),
            )
        })?;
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
            let poison_plane = &mut self.poisoned[o * ncol..(o + 1) * ncol];
            let psi_plane = &mut self.psi_accum[o * plane_out_len..(o + 1) * plane_out_len];
            let cnt_plane = &mut self.active_count[o * plane_out_len..(o + 1) * plane_out_len];
            let seam_bufs = plane_seam_bufs(&mut self.seams, o, ncol);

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
                let ps_min = match ps_plane {
                    Some(ps_s) => {
                        let mut m = f64::INFINITY;
                        for &p_s in &ps_s[col_start..col_start + tile_cols] {
                            m = fmin_fast(m, p_s);
                        }
                        m
                    }
                    None => f64::INFINITY,
                };

                if top_down {
                    run_p1d_tile::<T, true, WIND_REV>(
                        ks,
                        chunk_levels,
                        nlev,
                        ncol,
                        p1d,
                        v_plane,
                        ps_plane,
                        ps_min,
                        col_start,
                        tile_cols,
                        inv_g,
                        skipna,
                        targets,
                        hmap,
                        below_surface,
                        pt_cursor,
                        p_prev_t,
                        s_prev_t,
                        s_acc_t,
                        poison_t,
                        local_psi,
                        local_cnt,
                    );
                } else {
                    run_p1d_tile::<T, false, WIND_REV>(
                        ks,
                        chunk_levels,
                        nlev,
                        ncol,
                        p1d,
                        v_plane,
                        ps_plane,
                        ps_min,
                        col_start,
                        tile_cols,
                        inv_g,
                        skipna,
                        targets,
                        hmap,
                        below_surface,
                        pt_cursor,
                        p_prev_t,
                        s_prev_t,
                        s_acc_t,
                        poison_t,
                        local_psi,
                        local_cnt,
                    );
                }
            };

            dispatch_msf_tiles(
                seam_bufs,
                poison_plane,
                psi_plane,
                cnt_plane,
                stream_tile,
                plane_out_len,
                ncol,
                chunk_levels,
                process_tile,
            );
        }
        Ok(())
    }

    /// Finalize streamfunction `(n_outer, n_plev, n_axis)`, optionally adding a 2D barotropic
    /// wind increment (`dv` for `Meridional`, `du` for `Zonal`, shape `(n_outer, ncol)`) in closed
    /// form in a single `O(2D)` pass without re-reading 3D velocity chunks.
    pub fn finalize_with_barotropic(&self, barotropic_wind: Option<&[f64]>) -> Result<Vec<f64>> {
        ensure_not_consumed(self.consumed)?;
        for s in &self.seams {
            s.ensure_finalizable(
                "StreamingMassStreamfunctionState::finalize_with_barotropic",
                false,
            )?;
        }
        self.validate_barotropic_wind(barotropic_wind)?;
        let mut out = self.psi_accum.clone();
        self.finalize_msf_in_place(&mut out, &self.active_count, barotropic_wind)?;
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
        for s in &self.seams {
            s.ensure_finalizable(
                "StreamingMassStreamfunctionState::finalize_with_barotropic_consume",
                false,
            )?;
        }
        self.validate_barotropic_wind(barotropic_wind)?;
        let mut out = std::mem::take(&mut self.psi_accum);
        let cnt = std::mem::take(&mut self.active_count);
        if let Err(err) = self.finalize_msf_in_place(&mut out, &cnt, barotropic_wind) {
            self.psi_accum = out;
            self.active_count = cnt;
            return Err(err);
        }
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

    fn finalize_msf_in_place(
        &self,
        out: &mut [f64],
        cnt: &[u64],
        barotropic_wind: Option<&[f64]>,
    ) -> Result<()> {
        let n_plev = self.targets.n_plev;
        let n_axis = self.hmap.n_axis();
        let plane_out_len = n_plev * n_axis;
        let inv_g = 1.0 / self.constants.g;
        let hyb_reversed = self.hyb.as_ref().is_some_and(|h| h.reversed);
        let phys_top_down = (self.direction == StreamDirection::TopDown) != hyb_reversed;
        let need_t0 = !phys_top_down;

        if need_t0 || barotropic_wind.is_some() {
            for o in 0..self.n_outer {
                let psi_plane = &mut out[o * plane_out_len..(o + 1) * plane_out_len];
                let t0_plane = if need_t0 {
                    Some(&self.seams[o].field_seams[..self.ncol])
                } else {
                    None
                };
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
                    let (p_top_j, p_bot_j) = self.col_p_bounds(ps_plane, j)?;
                    let t0_j = t0_plane.map_or(0.0, |t0| t0[j]);
                    let bw_j = bw_plane.map_or(0.0, |s| s[j]);

                    for p_idx in 0..n_plev {
                        let p_out = self.targets.orig_idx[p_idx];
                        let pt = self.targets.sorted_pa[p_idx];
                        if pt < p_top_j {
                            continue;
                        }
                        let corr = if pt <= p_bot_j {
                            t0_j + bw_j * (pt - p_top_j) * inv_g
                        } else if self.below_surface == BelowSurfacePolicy::Clamp {
                            t0_j + bw_j * (p_bot_j - p_top_j).max(0.0) * inv_g
                        } else {
                            0.0
                        };
                        if corr != 0.0 {
                            let row_off = p_out * n_axis;
                            add_weighted_to_bins(
                                j,
                                corr,
                                &self.hmap,
                                &mut psi_plane[row_off..row_off + n_axis],
                            );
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
                let (p_top_j, p_bot_j) = self.col_p_bounds(ps_plane, j)?;
                for p_idx in 0..n_plev {
                    let pt = self.targets.sorted_pa[p_idx];
                    if pt < p_top_j
                        || (pt > p_bot_j && self.below_surface == BelowSurfacePolicy::Mask)
                    {
                        continue;
                    }
                    let row_off = self.targets.orig_idx[p_idx] * n_axis;
                    mask_bins_nan(j, &self.hmap, &mut psi_plane[row_off..row_off + n_axis]);
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn col_p_bounds(&self, ps_plane: Option<&[f64]>, j: usize) -> Result<(f64, f64)> {
        if let Some(ref hyb) = self.hyb {
            let ps_j = ps_plane.ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StreamingMassStreamfunctionState: missing surface pressure for hybrid bounds"
                        .to_string(),
                )
            })?[j];
            let top_idx = if hyb.reversed { self.nlev } else { 0 };
            Ok((hyb.ak[top_idx] + hyb.bk[top_idx] * ps_j, ps_j))
        } else {
            let p1d = self.p1d.as_ref().ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StreamingMassStreamfunctionState: missing 1D pressure metadata for bounds"
                        .to_string(),
                )
            })?;
            let top = p1d.p_lo[0];
            let bot = pressure_1d_col_bot(p1d, ps_plane.map(|s| s[j]));
            Ok((top, bot))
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
    let mut state = StreamingMassStreamfunctionState::new_hybrid_with_seams(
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
        false,
    )?;
    state.update_chunk(wind, nlev, Some(0), Some(nlev))?;
    state.finalize_with_barotropic_consume(barotropic_wind, true)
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

    let exp_p = nlev + usize::from(!is_full);
    if pressures.len() != exp_p {
        return Err(FullposError::DimensionMismatch {
            expected: format!("pressures len {exp_p}"),
            actual: pressures.len().to_string(),
        });
    }
    let owned_targets: Vec<f64>;
    let targets: &[f64] = match target_pressures_pa {
        Some(t) => t,
        None => {
            owned_targets = if is_full {
                pressures.iter().map(|v| v.to_f64()).collect()
            } else {
                (0..nlev)
                    .map(|k| 0.5 * (pressures[k].to_f64() + pressures[k + 1].to_f64()))
                    .collect()
            };
            &owned_targets
        }
    };
    let mut p_vec: Vec<f64> = pressures.iter().map(|v| v.to_f64()).collect();
    let rev = p_vec.len() >= 2 && p_vec[p_vec.len() - 1] < p_vec[0];
    if rev {
        p_vec.reverse();
    }
    let mut state = StreamingMassStreamfunctionState::new_pressure_1d_with_seams(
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
        false,
    )?;
    state.update_pressure_1d_monolithic(wind, rev)?;
    state.finalize_with_barotropic_consume(barotropic_wind, true)
}

/// Default Earth radius constant exported for convenience.
pub const DEFAULT_EARTH_RADIUS: f64 = RA;

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_meridional_map() -> MsfHorizontalMap {
        let radius = 1.0 / TWO_PI;
        MsfHorizontalMap::from_regular_2d(
            &[0.0],
            &[0.0],
            MsfAxis::Meridional,
            -5.0,
            5.0,
            radius,
            None,
        )
        .unwrap()
    }

    #[test]
    fn test_msf_truncation_and_bottom_up_top_down_parity() {
        let hmap = unit_meridional_map();
        let tc = ThermodynamicConstants::default();
        let g = tc.g;

        // #225: p_lo < ps < p_f and p_f < ps < p_hi across multiple layers
        let p_half = [0.0, 50_000.0, 100_000.0, 150_000.0];
        let v = [g, g, g];
        let ps = [60_000.0];
        let targets = [25_000.0, 55_000.0, 60_000.0, 60_001.0, 120_000.0];

        for policy in [
            BelowSurfacePolicy::Clamp,
            BelowSurfacePolicy::Mask,
            BelowSurfacePolicy::Zero,
        ] {
            let batch = mass_streamfunction_pressure_1d(
                &v,
                1,
                3,
                &hmap,
                &p_half,
                false,
                Some(&ps),
                Some(&targets),
                policy,
                false,
                None,
                &tc,
            )
            .unwrap();

            for dir in [StreamDirection::TopDown, StreamDirection::BottomUp] {
                let mut acc = StreamingMassStreamfunctionState::new_pressure_1d(
                    1,
                    3,
                    hmap.clone(),
                    &p_half,
                    false,
                    Some(&ps),
                    &targets,
                    dir,
                    policy,
                    false,
                    tc,
                )
                .unwrap();
                let mut ks_list: Vec<usize> = (0..3).collect();
                if dir == StreamDirection::BottomUp {
                    ks_list.reverse();
                }
                for k in ks_list {
                    acc.update_chunk(&v[k..k + 1], 1, Some(k), Some(k + 1))
                        .unwrap();
                }
                let got = acc.finalize_with_barotropic(None).unwrap();
                assert_eq!(got.len(), batch.len());
                for (i, (&a, &b)) in got.iter().zip(batch.iter()).enumerate() {
                    if a.is_nan() && b.is_nan() {
                        continue;
                    }
                    assert!(
                        (a - b).abs() <= 1e-10,
                        "policy={policy:?} dir={dir:?} idx={i}: {a} vs {b}"
                    );
                }
            }
            assert!((batch[0] - 25_000.0).abs() < 1e-10);
            assert!((batch[1] - 55_000.0).abs() < 1e-10);
            assert!((batch[2] - 60_000.0).abs() < 1e-10);
            match policy {
                BelowSurfacePolicy::Clamp => assert!((batch[3] - 60_000.0).abs() < 1e-10),
                BelowSurfacePolicy::Mask => assert!(batch[3].is_nan() && batch[4].is_nan()),
                BelowSurfacePolicy::Zero => assert!(batch[3] == 0.0 && batch[4] == 0.0),
            }
        }

        // #195: is_full=true with ps > p_hi[nlev-1] and barotropic_wind
        let p_full = [20_000.0, 50_000.0, 80_000.0]; // p_hi[-1] = 95_000.0
        let ps_hi = [102_000.0];
        let bw = [0.5 * g];
        let t_hi = [10_000.0, 96_000.0, 102_000.0, 105_000.0];
        for policy in [BelowSurfacePolicy::Clamp, BelowSurfacePolicy::Mask] {
            let batch = mass_streamfunction_pressure_1d(
                &v,
                1,
                3,
                &hmap,
                &p_full,
                true,
                Some(&ps_hi),
                Some(&t_hi),
                policy,
                false,
                Some(&bw),
                &tc,
            )
            .unwrap();
            let mut acc_bu = StreamingMassStreamfunctionState::new_pressure_1d(
                1,
                3,
                hmap.clone(),
                &p_full,
                true,
                Some(&ps_hi),
                &t_hi,
                StreamDirection::BottomUp,
                policy,
                false,
                tc,
            )
            .unwrap();
            acc_bu.update_chunk(&v, 3, Some(0), Some(3)).unwrap();
            let got_bu = acc_bu.finalize_with_barotropic(Some(&bw)).unwrap();
            for (i, (&a, &b)) in got_bu.iter().zip(batch.iter()).enumerate() {
                if a.is_nan() && b.is_nan() {
                    continue;
                }
                assert!((a - b).abs() <= 1e-10, "is_full idx={i}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn test_msf_pressure_1d_descending_and_parallel_tiles_parity() {
        let tc = ThermodynamicConstants::default();
        let nlat = 10_usize;
        let nlon = 16_usize; // 160 points (> stream_tile_cols=64 -> multi-tile + parallel)
        let nlev = 5_usize;
        let lats: Vec<f64> = (0..nlat).map(|r| -45.0 + r as f64 * 10.0).collect();
        let lons: Vec<f64> = (0..nlon)
            .map(|c| c as f64 * (360.0 / nlon as f64))
            .collect();
        let hmap = MsfHorizontalMap::from_regular_2d(
            &lats,
            &lons,
            MsfAxis::Meridional,
            -50.0,
            50.0,
            1.0 / TWO_PI,
            None,
        )
        .unwrap();
        let npoints = hmap.npoints();
        let p_asc = [10_000.0, 30_000.0, 50_000.0, 70_000.0, 90_000.0, 100_000.0];
        let p_desc: Vec<f64> = p_asc.iter().copied().rev().collect();
        let targets = [20_000.0, 55_000.0, 85_000.0, 98_000.0];

        for n_outer in [1_usize, 2_usize] {
            let total = n_outer * nlev * npoints;
            let wind_asc: Vec<f64> = (0..total).map(|i| ((i % 19) as f64 - 9.0) * 0.7).collect();
            let mut wind_desc = vec![0.0_f64; total];
            for o in 0..n_outer {
                for k in 0..nlev {
                    let s_off = (o * nlev + k) * npoints;
                    let d_off = (o * nlev + (nlev - 1 - k)) * npoints;
                    wind_desc[d_off..d_off + npoints]
                        .copy_from_slice(&wind_asc[s_off..s_off + npoints]);
                }
            }
            let ps: Vec<f64> = (0..n_outer * npoints)
                .map(|j| 80_000.0 + (j % 7) as f64 * 3_500.0)
                .collect();
            let bw: Vec<f64> = (0..n_outer * npoints)
                .map(|j| ((j % 5) as f64 - 2.0) * 0.1)
                .collect();

            for policy in [
                BelowSurfacePolicy::Mask,
                BelowSurfacePolicy::Clamp,
                BelowSurfacePolicy::Zero,
            ] {
                let ref_t = mass_streamfunction_pressure_1d(
                    &wind_asc,
                    n_outer,
                    nlev,
                    &hmap,
                    &p_asc,
                    false,
                    Some(&ps),
                    Some(&targets),
                    policy,
                    false,
                    Some(&bw),
                    &tc,
                )
                .unwrap();
                let got_t = mass_streamfunction_pressure_1d(
                    &wind_desc,
                    n_outer,
                    nlev,
                    &hmap,
                    &p_desc,
                    false,
                    Some(&ps),
                    Some(&targets),
                    policy,
                    false,
                    Some(&bw),
                    &tc,
                )
                .unwrap();
                assert_eq!(got_t.len(), ref_t.len());
                for (i, (&a, &b)) in got_t.iter().zip(ref_t.iter()).enumerate() {
                    if a.is_nan() && b.is_nan() {
                        continue;
                    }
                    assert!(
                        (a - b).abs() <= 1e-11,
                        "target desc mismatch at {i}: {a} vs {b}"
                    );
                }

                let ref_nat = mass_streamfunction_pressure_1d(
                    &wind_asc,
                    n_outer,
                    nlev,
                    &hmap,
                    &p_asc[..nlev],
                    true,
                    Some(&ps),
                    None,
                    policy,
                    false,
                    Some(&bw),
                    &tc,
                )
                .unwrap();
                let got_nat = mass_streamfunction_pressure_1d(
                    &wind_desc[..],
                    n_outer,
                    nlev,
                    &hmap,
                    &p_desc[1..],
                    true,
                    Some(&ps),
                    None,
                    policy,
                    false,
                    Some(&bw),
                    &tc,
                )
                .unwrap();
                let n_ax = hmap.n_axis();
                for o in 0..n_outer {
                    for k in 0..nlev {
                        for b in 0..n_ax {
                            let va = ref_nat[(o * nlev + k) * n_ax + b];
                            let vb = got_nat[(o * nlev + (nlev - 1 - k)) * n_ax + b];
                            if va.is_nan() && vb.is_nan() {
                                continue;
                            }
                            assert!(
                                (va - vb).abs() <= 1e-11,
                                "native desc mismatch o={o} k={k} b={b}: {va} vs {vb}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn project_bracket_exact_endpoint_nan_immunity() {
        let targets = TargetPressures::new(&[100.0, 200.0]).unwrap();
        let hmap = MsfHorizontalMap::OneToOne {
            npoints: 1,
            n_axis: 1,
            axis_coords_deg: vec![0.0],
            bin_of_point: vec![0],
            weight_of_point: vec![1.0],
        };
        let mut psi_lo = vec![0.0, 0.0];
        let mut cnt_lo = vec![0u64, 0];
        project_bracket_into_bin::<true>(
            100.0,
            200.0,
            3.5,
            f64::NAN,
            0,
            &TargetPressures::new(&[100.0]).unwrap(),
            0,
            &hmap,
            &mut psi_lo[..1],
            &mut cnt_lo[..1],
        );
        assert_eq!(psi_lo[0], 3.5);
        assert_eq!(cnt_lo[0], 1);

        let mut psi_hi = vec![0.0, 0.0];
        let mut cnt_hi = vec![0u64, 0];
        project_bracket_into_bin::<true>(
            100.0,
            200.0,
            f64::NAN,
            7.25,
            0,
            &targets,
            0,
            &hmap,
            &mut psi_hi,
            &mut cnt_hi,
        );
        assert!(psi_hi[0].is_nan());
        assert_eq!(psi_hi[1], 7.25);
        assert_eq!(cnt_hi[1], 1);
    }

    #[test]
    fn irregular_lon_widths_stretched_global_and_regional() {
        let stretched_global = [0.0, 5.0, 100.0, 200.0, 300.0];
        let w_sg = compute_1d_lon_widths_rad(&stretched_global).unwrap();
        let sum_sg_deg: f64 = w_sg.iter().map(|r| r.to_degrees()).sum();
        assert!((sum_sg_deg - 360.0).abs() <= 1.0e-12);

        let stretched_global_2 = [0.0, 10.0, 60.0, 180.0, 300.0, 355.0];
        let w_sg2 = compute_1d_lon_widths_rad(&stretched_global_2).unwrap();
        let sum_sg2_deg: f64 = w_sg2.iter().map(|r| r.to_degrees()).sum();
        assert!((sum_sg2_deg - 360.0).abs() <= 1.0e-12);

        let regional_coarse = [0.0, 100.0, 200.0];
        let w_reg = compute_1d_lon_widths_rad(&regional_coarse).unwrap();
        let sum_reg_deg: f64 = w_reg.iter().map(|r| r.to_degrees()).sum();
        assert!((sum_reg_deg - 300.0).abs() <= 1.0e-12);

        let regional_stretched = [0.0, 5.0, 100.0, 200.0];
        let w_reg_s = compute_1d_lon_widths_rad(&regional_stretched).unwrap();
        let sum_reg_s_deg: f64 = w_reg_s.iter().map(|r| r.to_degrees()).sum();
        assert!((sum_reg_s_deg - 252.5).abs() <= 1.0e-12);

        let desc_global = [300.0, 200.0, 100.0, 5.0, 0.0];
        let w_dg = compute_1d_lon_widths_rad(&desc_global).unwrap();
        let sum_dg_deg: f64 = w_dg.iter().map(|r| r.to_degrees()).sum();
        assert!((sum_dg_deg - 360.0).abs() <= 1.0e-12);
    }

    #[test]
    fn reversed_hybrid_streaming_msf_matches_ascending_both_directions_and_policies() {
        let tc = ThermodynamicConstants::default();
        let nlat = 6_usize;
        let nlon = 12_usize;
        let nlev = 6_usize;
        let n_outer = 2_usize;
        let lats: Vec<f64> = (0..nlat).map(|r| -50.0 + r as f64 * 20.0).collect();
        let lons: Vec<f64> = (0..nlon).map(|c| c as f64 * 30.0).collect();
        let ak_asc = [0.0_f64, 5_000.0, 15_000.0, 30_000.0, 20_000.0, 8_000.0, 0.0];
        let bk_asc = [0.0_f64, 0.0, 0.0, 0.2, 0.5, 0.8, 1.0];
        let ak_rev: Vec<f64> = ak_asc.iter().copied().rev().collect();
        let bk_rev: Vec<f64> = bk_asc.iter().copied().rev().collect();
        let targets = [8_000.0, 25_000.0, 55_000.0, 85_000.0, 99_000.0];

        for axis in [MsfAxis::Meridional, MsfAxis::Zonal] {
            let hmap = MsfHorizontalMap::from_regular_2d(
                &lats,
                &lons,
                axis,
                -60.0,
                60.0,
                1.0 / TWO_PI,
                None,
            )
            .unwrap();
            let npoints = hmap.npoints();
            let total = n_outer * nlev * npoints;
            let wind_asc: Vec<f64> = (0..total).map(|i| ((i % 17) as f64 - 8.0) * 0.6).collect();
            let mut wind_rev = vec![0.0_f64; total];
            for o in 0..n_outer {
                for k in 0..nlev {
                    let s_off = (o * nlev + k) * npoints;
                    let d_off = (o * nlev + (nlev - 1 - k)) * npoints;
                    wind_rev[d_off..d_off + npoints]
                        .copy_from_slice(&wind_asc[s_off..s_off + npoints]);
                }
            }
            let ps: Vec<f64> = (0..n_outer * npoints)
                .map(|j| 85_000.0 + (j % 7) as f64 * 2_800.0)
                .collect();
            let bw: Vec<f64> = (0..n_outer * npoints)
                .map(|j| ((j % 5) as f64 - 2.0) * 0.15)
                .collect();

            let slice_chunk = |src: &[f64], ks: usize, ke: usize| -> Vec<f64> {
                let cl = ke - ks;
                let mut out = vec![0.0_f64; n_outer * cl * npoints];
                for o in 0..n_outer {
                    let s_off = (o * nlev + ks) * npoints;
                    let d_off = o * cl * npoints;
                    out[d_off..d_off + cl * npoints]
                        .copy_from_slice(&src[s_off..s_off + cl * npoints]);
                }
                out
            };

            for policy in [
                BelowSurfacePolicy::Mask,
                BelowSurfacePolicy::Clamp,
                BelowSurfacePolicy::Zero,
            ] {
                let ref_asc = mass_streamfunction_hybrid(
                    &wind_asc,
                    n_outer,
                    nlev,
                    &hmap,
                    &ak_asc,
                    &bk_asc,
                    &ps,
                    &targets,
                    policy,
                    false,
                    Some(&bw),
                    &tc,
                )
                .unwrap();

                // Monolithic reversed hybrid
                let got_mono = mass_streamfunction_hybrid(
                    &wind_rev,
                    n_outer,
                    nlev,
                    &hmap,
                    &ak_rev,
                    &bk_rev,
                    &ps,
                    &targets,
                    policy,
                    false,
                    Some(&bw),
                    &tc,
                )
                .unwrap();
                for (i, (&a, &b)) in got_mono.iter().zip(ref_asc.iter()).enumerate() {
                    if a.is_nan() && b.is_nan() {
                        continue;
                    }
                    assert!(
                        (a - b).abs() <= 1e-10 * (1.0 + b.abs()),
                        "mono rev msf mismatch ({axis:?}, {policy:?}) idx={i}: {a} vs {b}"
                    );
                }

                // Streaming reversed hybrid in both directions, multi-chunk & reset
                for (dir, chunks) in [
                    (StreamDirection::BottomUp, [(4, 6), (2, 4), (0, 2)]),
                    (StreamDirection::TopDown, [(0, 2), (2, 4), (4, 6)]),
                ] {
                    let mut st = StreamingMassStreamfunctionState::new_hybrid(
                        n_outer,
                        nlev,
                        hmap.clone(),
                        &ak_rev,
                        &bk_rev,
                        &ps,
                        &targets,
                        dir,
                        policy,
                        false,
                        tc,
                    )
                    .unwrap();
                    for (ks, ke) in chunks {
                        let c = slice_chunk(&wind_rev, ks, ke);
                        st.update_chunk(&c, ke - ks, Some(ks), Some(ke)).unwrap();
                    }
                    let got = st.finalize_with_barotropic(Some(&bw)).unwrap();
                    for (i, (&a, &b)) in got.iter().zip(ref_asc.iter()).enumerate() {
                        if a.is_nan() && b.is_nan() {
                            continue;
                        }
                        assert!(
                            (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                            "stream rev msf mismatch ({axis:?}, {policy:?}, {dir:?}) idx={i}: {a} vs {b}"
                        );
                    }

                    st.reset();
                    for (ks, ke) in chunks {
                        let c = slice_chunk(&wind_rev, ks, ke);
                        st.update_chunk(&c, ke - ks, None, None).unwrap();
                    }
                    let got_reset = st
                        .finalize_with_barotropic_consume(Some(&bw), true)
                        .unwrap();
                    for (i, (&a, &b)) in got_reset.iter().zip(got.iter()).enumerate() {
                        if a.is_nan() && b.is_nan() {
                            continue;
                        }
                        assert_eq!(a.to_bits(), b.to_bits(), "reset mismatch idx={i}");
                    }
                }
            }
        }
    }

    #[test]
    fn reversed_hybrid_monolithic_skipna_single_level_and_f32_parity() {
        let tc = ThermodynamicConstants::default();
        let lats: Vec<f64> = (0..4).map(|r| -45.0 + r as f64 * 30.0).collect();
        let lons: Vec<f64> = (0..6).map(|c| c as f64 * 60.0).collect();
        let hmap = MsfHorizontalMap::from_regular_2d(
            &lats,
            &lons,
            MsfAxis::Meridional,
            -90.0,
            90.0,
            1.0 / TWO_PI,
            None,
        )
        .unwrap();
        let npoints = hmap.npoints();
        let n_outer = 2;
        let ps: Vec<f64> = (0..n_outer * npoints)
            .map(|j| 85_000.0 + (j % 7) as f64 * 2_500.0)
            .collect();
        let bw: Vec<f64> = (0..n_outer * npoints)
            .map(|j| ((j % 5) as f64 - 2.0) * 0.1)
            .collect();
        let targets = [25_000.0_f64, 55_000.0, 85_000.0];

        for nlev in [1_usize, 6_usize] {
            let (ak_asc, bk_asc) = if nlev == 1 {
                (vec![0.0_f64, 0.0], vec![0.0_f64, 1.0])
            } else {
                (
                    vec![0.0_f64, 5_000.0, 15_000.0, 20_000.0, 15_000.0, 5_000.0, 0.0],
                    vec![0.0_f64, 0.0, 0.05, 0.25, 0.55, 0.80, 1.0],
                )
            };
            let ak_rev: Vec<f64> = ak_asc.iter().copied().rev().collect();
            let bk_rev: Vec<f64> = bk_asc.iter().copied().rev().collect();

            let mut wind_asc = vec![0.0_f64; n_outer * nlev * npoints];
            for o in 0..n_outer {
                for k in 0..nlev {
                    for p in 0..npoints {
                        wind_asc[(o * nlev + k) * npoints + p] =
                            ((o + 1) as f64) * (((k + p) % 11) as f64 - 5.0) * 0.4;
                    }
                }
            }
            if nlev > 2 {
                wind_asc[npoints + 2] = f64::NAN;
                wind_asc[3 * npoints + 5] = f64::NAN;
            }
            let mut wind_rev = vec![0.0_f64; n_outer * nlev * npoints];
            for o in 0..n_outer {
                for k in 0..nlev {
                    let kf = nlev - 1 - k;
                    for p in 0..npoints {
                        wind_rev[(o * nlev + kf) * npoints + p] =
                            wind_asc[(o * nlev + k) * npoints + p];
                    }
                }
            }

            for skipna in [false, true] {
                let ref_asc = mass_streamfunction_hybrid(
                    &wind_asc,
                    n_outer,
                    nlev,
                    &hmap,
                    &ak_asc,
                    &bk_asc,
                    &ps,
                    &targets,
                    BelowSurfacePolicy::Mask,
                    skipna,
                    Some(&bw),
                    &tc,
                )
                .unwrap();
                let got_rev = mass_streamfunction_hybrid(
                    &wind_rev,
                    n_outer,
                    nlev,
                    &hmap,
                    &ak_rev,
                    &bk_rev,
                    &ps,
                    &targets,
                    BelowSurfacePolicy::Mask,
                    skipna,
                    Some(&bw),
                    &tc,
                )
                .unwrap();
                for (i, (&a, &b)) in got_rev.iter().zip(ref_asc.iter()).enumerate() {
                    if a.is_nan() && b.is_nan() {
                        continue;
                    }
                    assert!(
                        (a - b).abs() <= 1e-12 + 1e-11 * b.abs(),
                        "mono rev msf f64 mismatch (nlev={nlev}, skipna={skipna}) idx={i}: {a} vs {b}"
                    );
                }

                let wind_asc_f32: Vec<f32> = wind_asc.iter().map(|&v| v as f32).collect();
                let wind_rev_f32: Vec<f32> = wind_rev.iter().map(|&v| v as f32).collect();
                let ref_f32 = mass_streamfunction_hybrid(
                    &wind_asc_f32,
                    n_outer,
                    nlev,
                    &hmap,
                    &ak_asc,
                    &bk_asc,
                    &ps,
                    &targets,
                    BelowSurfacePolicy::Mask,
                    skipna,
                    Some(&bw),
                    &tc,
                )
                .unwrap();
                let got_f32 = mass_streamfunction_hybrid(
                    &wind_rev_f32,
                    n_outer,
                    nlev,
                    &hmap,
                    &ak_rev,
                    &bk_rev,
                    &ps,
                    &targets,
                    BelowSurfacePolicy::Mask,
                    skipna,
                    Some(&bw),
                    &tc,
                )
                .unwrap();
                for (i, (&a, &b)) in got_f32.iter().zip(ref_f32.iter()).enumerate() {
                    if a.is_nan() && b.is_nan() {
                        continue;
                    }
                    assert!(
                        (a - b).abs() <= 1e-12 + 1e-11 * b.abs(),
                        "mono rev msf f32 mismatch (nlev={nlev}, skipna={skipna}) idx={i}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_streaming_msf_new_pressure_1d_rejects_descending_eagerly() {
        let hmap = unit_meridional_map();
        let tc = ThermodynamicConstants::default();
        let targets = [25_000.0, 50_000.0, 75_000.0];

        // Descending full pressures (bottom-to-top) must be rejected at construction time.
        let p_full_desc = [90_000.0, 50_000.0, 10_000.0];
        let err_full = StreamingMassStreamfunctionState::new_pressure_1d(
            1,
            3,
            hmap.clone(),
            &p_full_desc,
            true,
            None,
            &targets,
            StreamDirection::TopDown,
            BelowSurfacePolicy::Clamp,
            false,
            tc,
        )
        .expect_err("descending full pressures should fail eagerly in constructor");
        assert!(
            matches!(err_full, FullposError::InvalidArgument(_)),
            "expected InvalidArgument for descending full pressures, got {err_full:?}"
        );

        // Descending half pressures (bottom-to-top) must also be rejected at construction time.
        let p_half_desc = [100_000.0, 60_000.0, 20_000.0, 0.0];
        let err_half = StreamingMassStreamfunctionState::new_pressure_1d(
            1,
            3,
            hmap.clone(),
            &p_half_desc,
            false,
            None,
            &targets,
            StreamDirection::BottomUp,
            BelowSurfacePolicy::Clamp,
            false,
            tc,
        )
        .expect_err("descending half pressures should fail eagerly in constructor");
        assert!(
            matches!(err_half, FullposError::InvalidArgument(_)),
            "expected InvalidArgument for descending half pressures, got {err_half:?}"
        );

        // Ascending full pressures succeed and produce exact parity with monolithic reference.
        let p_full_asc = [10_000.0, 50_000.0, 90_000.0];
        let v = [tc.g, tc.g, tc.g];
        let ref_psi = mass_streamfunction_pressure_1d(
            &v,
            1,
            3,
            &hmap,
            &p_full_asc,
            true,
            None,
            Some(&targets),
            BelowSurfacePolicy::Clamp,
            false,
            None,
            &tc,
        )
        .unwrap();
        let mut st = StreamingMassStreamfunctionState::new_pressure_1d(
            1,
            3,
            hmap,
            &p_full_asc,
            true,
            None,
            &targets,
            StreamDirection::TopDown,
            BelowSurfacePolicy::Clamp,
            false,
            tc,
        )
        .unwrap();
        st.update_chunk(&v, 3, Some(0), Some(3)).unwrap();
        let got_psi = st.finalize().unwrap();
        assert_eq!(got_psi.len(), ref_psi.len());
        for (i, (&got, &expected)) in got_psi.iter().zip(ref_psi.iter()).enumerate() {
            assert!(
                (got - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                "ascending full pressure parity mismatch at idx={i}: got={got}, expected={expected}"
            );
        }
    }

    #[test]
    fn test_streaming_msf_rejects_incomplete_finalize_and_preserves_state() {
        let hmap = unit_meridional_map();
        let tc = ThermodynamicConstants::default();
        let targets = [25_000.0, 50_000.0, 75_000.0];
        let n_outer = 1;
        let nlev = 4;
        let ak = [0.0, 20_000.0, 45_000.0, 75_000.0, 0.0];
        let bk = [0.0, 0.0, 0.0, 0.0, 1.0];
        let ps = [100_000.0];
        let wind = [1.0, 2.0, -0.5, 1.5];

        let ref_hyb = mass_streamfunction_hybrid(
            &wind,
            n_outer,
            nlev,
            &hmap,
            &ak,
            &bk,
            &ps,
            &targets,
            BelowSurfacePolicy::Clamp,
            false,
            None,
            &tc,
        )
        .unwrap();

        let ak_rev: Vec<f64> = ak.iter().copied().rev().collect();
        let bk_rev: Vec<f64> = bk.iter().copied().rev().collect();
        let wind_rev: Vec<f64> = wind.iter().copied().rev().collect();

        // Check TopDown, BottomUp, and reversed-hybrid streaming modes
        let hyb_cases: [(&str, &[f64], &[f64], &[f64], StreamDirection); 4] = [
            ("hyb_top_down", &ak, &bk, &wind, StreamDirection::TopDown),
            ("hyb_bottom_up", &ak, &bk, &wind, StreamDirection::BottomUp),
            (
                "hyb_rev_top_down",
                &ak_rev,
                &bk_rev,
                &wind_rev,
                StreamDirection::TopDown,
            ),
            (
                "hyb_rev_bottom_up",
                &ak_rev,
                &bk_rev,
                &wind_rev,
                StreamDirection::BottomUp,
            ),
        ];

        for (label, ak_c, bk_c, w_c, dir) in hyb_cases {
            let mut st = StreamingMassStreamfunctionState::new_hybrid(
                n_outer,
                nlev,
                hmap.clone(),
                ak_c,
                bk_c,
                &ps,
                &targets,
                dir,
                BelowSurfacePolicy::Clamp,
                false,
                tc,
            )
            .unwrap();

            // Zero-chunk finalize and finalize_with_barotropic_consume(true) must fail
            assert!(
                matches!(st.finalize(), Err(FullposError::InvalidArgument(_))),
                "{label}: expected InvalidArgument on zero-chunk finalize"
            );
            assert!(
                matches!(
                    st.finalize_with_barotropic_consume(None, true),
                    Err(FullposError::InvalidArgument(_))
                ),
                "{label}: expected InvalidArgument on zero-chunk consume finalize"
            );

            // Ingest first half only
            let (first_range, rest_range) = match dir {
                StreamDirection::TopDown => ((0, 2), (2, 4)),
                StreamDirection::BottomUp => ((2, 4), (0, 2)),
            };
            st.update_chunk(
                &w_c[first_range.0..first_range.1],
                2,
                Some(first_range.0),
                Some(first_range.1),
            )
            .unwrap();

            // Partial-chunk finalize and consume finalize must fail without corrupting state
            assert!(
                matches!(
                    st.finalize_with_barotropic(None),
                    Err(FullposError::InvalidArgument(_))
                ),
                "{label}: expected InvalidArgument on partial finalize"
            );
            assert!(
                matches!(
                    st.finalize_with_barotropic_consume(None, true),
                    Err(FullposError::InvalidArgument(_))
                ),
                "{label}: expected InvalidArgument on partial consume finalize"
            );

            // Remaining chunk still succeeds and matches monolithic reference
            st.update_chunk(
                &w_c[rest_range.0..rest_range.1],
                2,
                Some(rest_range.0),
                Some(rest_range.1),
            )
            .unwrap();
            let got = st.finalize().unwrap();
            let got_consume = st.finalize_with_barotropic_consume(None, true).unwrap();
            for (i, ((&a, &b), &exp)) in got
                .iter()
                .zip(got_consume.iter())
                .zip(ref_hyb.iter())
                .enumerate()
            {
                assert!(
                    (a - exp).abs() <= 1e-12 * (1.0 + exp.abs()),
                    "{label}: finalize mismatch idx={i}: {a} vs {exp}"
                );
                assert!(
                    (b - exp).abs() <= 1e-12 * (1.0 + exp.abs()),
                    "{label}: consume finalize mismatch idx={i}: {b} vs {exp}"
                );
            }

            // Reset restores premature-finalize rejection
            st.reset();
            assert!(
                matches!(st.finalize(), Err(FullposError::InvalidArgument(_))),
                "{label}: expected InvalidArgument after reset"
            );
        }

        // 1D pressure streaming mode (BottomUp)
        let p_full = [10_000.0, 35_000.0, 65_000.0, 90_000.0];
        let ref_p1d = mass_streamfunction_pressure_1d(
            &wind,
            n_outer,
            nlev,
            &hmap,
            &p_full,
            true,
            None,
            Some(&targets),
            BelowSurfacePolicy::Clamp,
            false,
            None,
            &tc,
        )
        .unwrap();
        let mut st_p1d = StreamingMassStreamfunctionState::new_pressure_1d(
            n_outer,
            nlev,
            hmap.clone(),
            &p_full,
            true,
            None,
            &targets,
            StreamDirection::BottomUp,
            BelowSurfacePolicy::Clamp,
            false,
            tc,
        )
        .unwrap();
        assert!(matches!(
            st_p1d.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        st_p1d
            .update_chunk(&wind[2..4], 2, Some(2), Some(4))
            .unwrap();
        assert!(matches!(
            st_p1d.finalize_with_barotropic_consume(None, true),
            Err(FullposError::InvalidArgument(_))
        ));
        st_p1d
            .update_chunk(&wind[0..2], 2, Some(0), Some(2))
            .unwrap();
        let got_p1d = st_p1d.finalize_with_barotropic_consume(None, true).unwrap();
        for (i, (&a, &exp)) in got_p1d.iter().zip(ref_p1d.iter()).enumerate() {
            assert!(
                (a - exp).abs() <= 1e-12 * (1.0 + exp.abs()),
                "p1d_bottom_up mismatch idx={i}: {a} vs {exp}"
            );
        }

        // n_outer == 0 edge case remains finalizable
        let st_empty_outer = StreamingMassStreamfunctionState::new_pressure_1d(
            0,
            nlev,
            hmap,
            &p_full,
            true,
            None,
            &targets,
            StreamDirection::TopDown,
            BelowSurfacePolicy::Clamp,
            false,
            tc,
        )
        .unwrap();
        assert!(st_empty_outer.finalize().unwrap().is_empty());
    }

    #[test]
    fn test_streaming_msf_hybrid_empty_grid_validation_and_reversed_order() {
        let hmap = unit_meridional_map();
        let tc = ThermodynamicConstants::default();
        let targets = [25_000.0, 50_000.0, 75_000.0];

        let invalid_cases: [(&str, [f64; 3], [f64; 3]); 5] = [
            ("nan_ak", [0.0, f64::NAN, 0.0], [0.0, 0.5, 1.0]),
            ("nan_bk", [0.0, 2000.0, 0.0], [0.0, f64::NAN, 1.0]),
            ("inf_ak", [0.0, f64::INFINITY, 0.0], [0.0, 0.5, 1.0]),
            (
                "neg_inf_bk",
                [0.0, 2000.0, 0.0],
                [0.0, f64::NEG_INFINITY, 1.0],
            ),
            ("non_monotonic", [0.0, 80_000.0, 0.0], [0.0, 0.5, 1.0]),
        ];
        for (label, ak, bk) in invalid_cases {
            let err = StreamingMassStreamfunctionState::new_hybrid(
                0,
                2,
                hmap.clone(),
                &ak,
                &bk,
                &[],
                &targets,
                StreamDirection::TopDown,
                BelowSurfacePolicy::Clamp,
                false,
                tc,
            )
            .unwrap_err();
            assert!(
                matches!(err, FullposError::InvalidArgument(_)),
                "expected InvalidArgument for {label}, got {err:?}"
            );
        }

        let ak_rev = [0.0, 2000.0, 0.0];
        let bk_rev = [1.0, 0.5, 0.0];
        let mut state = StreamingMassStreamfunctionState::new_hybrid(
            0,
            2,
            hmap,
            &ak_rev,
            &bk_rev,
            &[],
            &targets,
            StreamDirection::TopDown,
            BelowSurfacePolicy::Clamp,
            false,
            tc,
        )
        .unwrap();
        assert!(state.hyb.as_ref().unwrap().reversed);
        state.update_chunk::<f64>(&[], 1, Some(1), Some(2)).unwrap();
        state.update_chunk::<f64>(&[], 1, Some(0), Some(1)).unwrap();
        assert!(state.finalize().unwrap().is_empty());
    }
}

//! Authentic ECMWF `MIR`-compatible first-order area-weighted conservative regridding
//! (`gridbox` + `HEALPixMethod` power-of-2 quadtree).
//!
//! Supports Regular/Reduced Gaussian (`F`/`O`/`N`), Regular Lat-Lon (`LL`, ascending or
//! descending, global or regional), and HEALPix (`H<N>` Ring / `HN<N>` Nested) grids via
//! three specialized high-speed, low-memory engines:
//!
//! - **Fast Path A (`SeparableRings`)**: `O(N)` analytical 1D `z = sin φ` band overlap ×
//!   deduplicated 1D periodic `λ` overlap tables with an L1-resident rolling zonal cache
//!   (`LatLonRings <-> LatLonRings`). Eliminates full 2D CSR matrices (~6x–2000x smaller
//!   plan RAM) while staying 100% mathematically identical even with arbitrary NaNs/masks.
//! - **Fast Path B (`HealpixQuadtree`)**: Exact ECMWF `MIR` `HEALPixMethod` power-of-2
//!   coarsening (`1 / ratio^2` mean over valid children), refinement (exact injection), and
//!   same-resolution reorder/copy with **zero sparse matrix** and `O(1)` extra RAM.
//! - **General Path C (`SparseCsr`)**: `O(N)` spatial `z`-ring bucket candidate search +
//!   exact closed-form analytical Górski `(λ, z)` box integration (`HEALPix <-> LatLonRings`,
//!   exact to `~1e-15` including curved polar-cap edges and pole meridian caps) + compact
//!   `Quad2D` Sutherland–Hodgman clipping (`non-power-of-2 H <-> H`) + Sinkhorn–Knopp
//!   marginal balancing on global grids so BOTH global integral conservation (`< 1e-14` vs
//!   analytical [`grid_cell_areas`]) and constant-field preservation (`< 1e-15`) hold
//!   simultaneously. Compact `u32` CSR indices, bounded LRU cache cleared by [`crate::clear_caches`].

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use fullpos_core::{
    fij_corner_to_z_lon, FullposError, FullposFloat, HealpixGridSpec, HealpixOrder, Result,
    PAR_WORK_THRESHOLD,
};
use rayon::prelude::*;

use crate::nonlinear::{heaviest_weight_index, MissingValueMode};
use crate::plan::{should_parallelize, Fingerprint, MAX_CACHED_PLANS};

const PI: f64 = core::f64::consts::PI;
const HALF_PI: f64 = 0.5 * PI;
const TWO_PI: f64 = 2.0 * PI;

/// ECMWF `MIR-351` 2-microdegree (`2e-6 deg`) latitude/longitude domain edge tolerance [radians].
pub const MIR_351_TOL_RAD: f64 = 2.0e-6 * (PI / 180.0);

/// Target latitude rows per Rayon parallel strip for single-field `SeparableRings` execution.
const CONSERVATIVE_STRIP_ROWS: usize = 16;

/// Target point tile size for parallel `HealpixQuadtree` / `SparseCsr` single-field execution.
const TARGET_TILE_SIZE: usize = 4_096;

/// Grid specification accepted by first-order area-weighted conservative regridding.
#[derive(Debug, Clone)]
pub enum ConservativeGrid {
    /// Regular or reduced Gaussian (`F`/`O`/`N`) or global iso-latitude ring grid.
    GaussianRings {
        /// Ring center latitudes [radians], strictly monotonic (ascending or descending).
        lats_rad: Vec<f64>,
        /// Number of equally spaced longitudes per latitude ring (same order as `lats_rad`).
        nloen: Vec<usize>,
        /// Starting longitude [radians] of column 0 on every ring (usually `0.0`).
        lon0_rad: f64,
        /// Optional explicit `nlat + 1` latitude band edges [radians] (same direction as `lats_rad`).
        /// When `None`, exact ECMWF `MIR` mid-latitude cell edges `[±π/2, ..., ∓π/2]` are used.
        lat_bounds_rad: Option<Vec<f64>>,
    },
    /// Regular latitude-longitude grid (`LL`), global or regional, ascending or descending axes.
    RegularLatLon {
        /// 1D latitude centers [radians], strictly monotonic (ascending or descending).
        lats_rad: Vec<f64>,
        /// 1D longitude centers [radians], strictly monotonic (ascending or descending).
        lons_rad: Vec<f64>,
        /// Optional explicit `nlat + 1` latitude band edges [radians].
        lat_bounds_rad: Option<Vec<f64>>,
        /// Optional explicit `nlon + 1` longitude band edges [radians].
        lon_bounds_rad: Option<Vec<f64>>,
    },
    /// Global equal-area ECMWF HEALPix grid (`H<N>` Ring or `HN<N>` Nested).
    Healpix(HealpixGridSpec),
}

impl ConservativeGrid {
    /// Construct a `GaussianRings` grid with exact Gaussian-quadrature-weight cumulative `z` edges.
    pub fn from_gaussian_with_weights(
        lats_rad: Vec<f64>,
        nloen: Vec<usize>,
        quad_weights: &[f64],
        lon0_rad: f64,
    ) -> Result<Self> {
        let nlat = lats_rad.len();
        if nlat == 0 || nloen.len() != nlat || quad_weights.len() != nlat {
            return Err(FullposError::InvalidGrid(
                "lats_rad, nloen, and quad_weights must be non-empty and have equal length"
                    .to_string(),
            ));
        }
        let ascending = nlat >= 2 && lats_rad[1] > lats_rad[0];
        let w_sum: f64 = quad_weights.iter().copied().sum();
        if !w_sum.is_finite() || w_sum <= 0.0 {
            return Err(FullposError::InvalidGrid(
                "Gaussian quadrature weights must sum to a positive finite value".to_string(),
            ));
        }
        let scale = 2.0 / w_sum;
        let mut edges = Vec::with_capacity(nlat + 1);
        if ascending {
            let mut z = -1.0_f64;
            edges.push(-HALF_PI);
            for (i, &w) in quad_weights.iter().enumerate() {
                z = if i + 1 == nlat {
                    1.0
                } else {
                    (z + w * scale).clamp(-1.0, 1.0)
                };
                edges.push(z.asin());
            }
        } else {
            let mut z = 1.0_f64;
            edges.push(HALF_PI);
            for (i, &w) in quad_weights.iter().enumerate() {
                z = if i + 1 == nlat {
                    -1.0
                } else {
                    (z - w * scale).clamp(-1.0, 1.0)
                };
                edges.push(z.asin());
            }
        }
        Ok(Self::GaussianRings {
            lats_rad,
            nloen,
            lon0_rad,
            lat_bounds_rad: Some(edges),
        })
    }

    /// Return the total number of grid cells in this grid.
    pub fn npoints(&self) -> usize {
        match self {
            Self::GaussianRings { nloen, .. } => nloen.iter().copied().sum(),
            Self::RegularLatLon {
                lats_rad, lons_rad, ..
            } => lats_rad.len().saturating_mul(lons_rad.len()),
            Self::Healpix(hp) => hp.npoints,
        }
    }

    pub(crate) fn fingerprint(&self) -> Fingerprint {
        let mut h1 = 0x517c_c1b7_2722_0a95_u64;
        let mut h2 = 0x9e37_79b9_7f4a_7c15_u64;
        let mix_u64 = |h1: &mut u64, h2: &mut u64, v: u64| {
            *h1 = h1.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ v;
            *h2 = h2
                .rotate_left(7)
                .wrapping_add(v.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        };
        match self {
            Self::GaussianRings {
                lats_rad,
                nloen,
                lon0_rad,
                lat_bounds_rad,
            } => {
                mix_u64(&mut h1, &mut h2, 1);
                mix_u64(&mut h1, &mut h2, lats_rad.len() as u64);
                mix_u64(&mut h1, &mut h2, lon0_rad.to_bits());
                for &v in lats_rad {
                    mix_u64(&mut h1, &mut h2, v.to_bits());
                }
                for &n in nloen {
                    mix_u64(&mut h1, &mut h2, n as u64);
                }
                if let Some(b) = lat_bounds_rad {
                    mix_u64(&mut h1, &mut h2, b.len() as u64);
                    for &v in b {
                        mix_u64(&mut h1, &mut h2, v.to_bits());
                    }
                }
            }
            Self::RegularLatLon {
                lats_rad,
                lons_rad,
                lat_bounds_rad,
                lon_bounds_rad,
            } => {
                mix_u64(&mut h1, &mut h2, 2);
                mix_u64(&mut h1, &mut h2, lats_rad.len() as u64);
                mix_u64(&mut h1, &mut h2, lons_rad.len() as u64);
                for &v in lats_rad {
                    mix_u64(&mut h1, &mut h2, v.to_bits());
                }
                for &v in lons_rad {
                    mix_u64(&mut h1, &mut h2, v.to_bits());
                }
                if let Some(b) = lat_bounds_rad {
                    mix_u64(&mut h1, &mut h2, b.len() as u64);
                    for &v in b {
                        mix_u64(&mut h1, &mut h2, v.to_bits());
                    }
                }
                if let Some(b) = lon_bounds_rad {
                    mix_u64(&mut h1, &mut h2, b.len() as u64);
                    for &v in b {
                        mix_u64(&mut h1, &mut h2, v.to_bits());
                    }
                }
            }
            Self::Healpix(hp) => {
                mix_u64(&mut h1, &mut h2, 3);
                mix_u64(&mut h1, &mut h2, hp.nside as u64);
                mix_u64(
                    &mut h1,
                    &mut h2,
                    match hp.order {
                        HealpixOrder::Ring => 1,
                        HealpixOrder::Nested => 2,
                    },
                );
            }
        }
        Fingerprint(h1, h2)
    }

    pub(crate) fn exact_eq(&self, other: &Self) -> bool {
        let slice_bits_eq = |a: &[f64], b: &[f64]| -> bool {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        };
        let opt_bits_eq = |a: &Option<Vec<f64>>, b: &Option<Vec<f64>>| -> bool {
            match (a, b) {
                (None, None) => true,
                (Some(x), Some(y)) => slice_bits_eq(x, y),
                _ => false,
            }
        };
        match (self, other) {
            (
                Self::GaussianRings {
                    lats_rad: la,
                    nloen: na,
                    lon0_rad: l0a,
                    lat_bounds_rad: ba,
                },
                Self::GaussianRings {
                    lats_rad: lb,
                    nloen: nb,
                    lon0_rad: l0b,
                    lat_bounds_rad: bb,
                },
            ) => {
                slice_bits_eq(la, lb)
                    && na == nb
                    && l0a.to_bits() == l0b.to_bits()
                    && opt_bits_eq(ba, bb)
            }
            (
                Self::RegularLatLon {
                    lats_rad: la,
                    lons_rad: loa,
                    lat_bounds_rad: lba,
                    lon_bounds_rad: loba,
                },
                Self::RegularLatLon {
                    lats_rad: lb,
                    lons_rad: lob,
                    lat_bounds_rad: lbb,
                    lon_bounds_rad: lobb,
                },
            ) => {
                slice_bits_eq(la, lb)
                    && slice_bits_eq(loa, lob)
                    && opt_bits_eq(lba, lbb)
                    && opt_bits_eq(loba, lobb)
            }
            (Self::Healpix(a), Self::Healpix(b)) => a == b,
            _ => false,
        }
    }
}

/// Normalized descending-latitude ring geometry for `GaussianRings` and `RegularLatLon`.
#[derive(Debug, Clone)]
pub(crate) enum RingLonSpec {
    /// Uniform global periodic ring: column `c in 0..n` spans `[lon0 + (c - 0.5)*dlon, lon0 + (c + 0.5)*dlon]`.
    UniformPeriodic { lon0_rad: f64 },
    /// Explicit ascending longitude edges `edges[0..=nlon]` (all rows share `nlon`).
    Explicit {
        edges_rad: Vec<f64>,
        lon_reversed: bool,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct RingGridDesc {
    pub(crate) nlat: usize,
    pub(crate) npoints: usize,
    /// Descending north-to-south `z = sin(lat)` upper edge for each internal row `0..nlat`.
    pub(crate) z_hi: Vec<f64>,
    /// Descending north-to-south `z = sin(lat)` lower edge for each internal row `0..nlat`.
    pub(crate) z_lo: Vec<f64>,
    /// Starting flat index in caller's input/output slice for internal row `r`.
    pub(crate) user_row_offsets: Vec<usize>,
    /// Longitude count per internal row `r`.
    pub(crate) nloen: Vec<usize>,
    pub(crate) lon_spec: RingLonSpec,
    pub(crate) is_global: bool,
}

impl RingGridDesc {
    pub(crate) fn from_conservative_grid(grid: &ConservativeGrid) -> Result<Self> {
        match grid {
            ConservativeGrid::GaussianRings {
                lats_rad,
                nloen,
                lon0_rad,
                lat_bounds_rad,
            } => {
                let nlat = lats_rad.len();
                if nlat == 0 || nloen.len() != nlat {
                    return Err(FullposError::InvalidGrid(
                        "GaussianRings requires non-empty lats_rad and matching nloen".to_string(),
                    ));
                }
                if nloen.contains(&0) {
                    return Err(FullposError::InvalidGrid(
                        "GaussianRings nloen entries must all be positive".to_string(),
                    ));
                }
                let ascending = check_monotonic_lats(lats_rad)?;
                let mut user_offsets = Vec::with_capacity(nlat);
                let mut acc = 0_usize;
                for &n in nloen {
                    user_offsets.push(acc);
                    acc = acc.checked_add(n).ok_or_else(|| {
                        FullposError::InvalidGrid("GaussianRings npoints overflow".to_string())
                    })?;
                }
                let (desc_lats, desc_nloen, desc_offsets) = if ascending {
                    (
                        lats_rad.iter().rev().copied().collect::<Vec<_>>(),
                        nloen.iter().rev().copied().collect::<Vec<_>>(),
                        user_offsets.into_iter().rev().collect::<Vec<_>>(),
                    )
                } else {
                    (lats_rad.clone(), nloen.clone(), user_offsets)
                };

                let edges_desc = match lat_bounds_rad {
                    Some(bounds) => normalize_explicit_lat_bounds(bounds, nlat, ascending)?,
                    None => infer_gaussian_lat_bounds_desc(&desc_lats),
                };

                let (z_hi, z_lo) = lat_edges_to_z_bands(&edges_desc)?;
                let total_dz: f64 = z_hi.iter().zip(z_lo.iter()).map(|(a, b)| a - b).sum();
                let is_global = (total_dz - 2.0).abs() <= 1.0e-7;
                Ok(Self {
                    nlat,
                    npoints: acc,
                    z_hi,
                    z_lo,
                    user_row_offsets: desc_offsets,
                    nloen: desc_nloen,
                    lon_spec: RingLonSpec::UniformPeriodic {
                        lon0_rad: *lon0_rad,
                    },
                    is_global,
                })
            }
            ConservativeGrid::RegularLatLon {
                lats_rad,
                lons_rad,
                lat_bounds_rad,
                lon_bounds_rad,
            } => {
                let nlat = lats_rad.len();
                let nlon = lons_rad.len();
                if nlat == 0 || nlon == 0 {
                    return Err(FullposError::InvalidGrid(
                        "RegularLatLon requires non-empty lats_rad and lons_rad".to_string(),
                    ));
                }
                let npoints = nlat.checked_mul(nlon).ok_or_else(|| {
                    FullposError::InvalidGrid("RegularLatLon npoints overflow".to_string())
                })?;
                let lat_asc = check_monotonic_lats(lats_rad)?;
                let lon_desc = check_monotonic_lons(lons_rad)?;

                let desc_lats: Vec<f64> = if lat_asc {
                    lats_rad.iter().rev().copied().collect()
                } else {
                    lats_rad.clone()
                };
                let user_row_offsets: Vec<usize> = if lat_asc {
                    (0..nlat).rev().map(|r| r * nlon).collect()
                } else {
                    (0..nlat).map(|r| r * nlon).collect()
                };
                let edges_lat = match lat_bounds_rad {
                    Some(bounds) => normalize_explicit_lat_bounds(bounds, nlat, lat_asc)?,
                    None => infer_regular_lat_bounds_desc(&desc_lats),
                };
                let (z_hi, z_lo) = lat_edges_to_z_bands(&edges_lat)?;

                let asc_lons: Vec<f64> = if lon_desc {
                    lons_rad.iter().rev().copied().collect()
                } else {
                    lons_rad.clone()
                };
                let edges_lon = match lon_bounds_rad {
                    Some(bounds) => normalize_explicit_lon_bounds(bounds, nlon, lon_desc)?,
                    None => infer_regular_lon_bounds_asc(&asc_lons)?,
                };
                let total_dlon = edges_lon[nlon] - edges_lon[0];
                let periodic_full_circle = (total_dlon - TWO_PI).abs() <= MIR_351_TOL_RAD;
                let total_dz: f64 = z_hi.iter().zip(z_lo.iter()).map(|(a, b)| a - b).sum();
                let is_global = periodic_full_circle && (total_dz - 2.0).abs() <= 1.0e-7;

                Ok(Self {
                    nlat,
                    npoints,
                    z_hi,
                    z_lo,
                    user_row_offsets,
                    nloen: vec![nlon; nlat],
                    lon_spec: RingLonSpec::Explicit {
                        edges_rad: edges_lon,
                        lon_reversed: lon_desc,
                    },
                    is_global,
                })
            }
            ConservativeGrid::Healpix(_) => Err(FullposError::InvalidArgument(
                "RingGridDesc cannot be built from HEALPix grid".to_string(),
            )),
        }
    }

    #[inline]
    pub(crate) fn cell_lon_bounds(&self, r: usize, c_internal: usize) -> (f64, f64, usize) {
        let n = self.nloen[r];
        match &self.lon_spec {
            RingLonSpec::UniformPeriodic { lon0_rad } => {
                let dlon = TWO_PI / (n as f64);
                let w = *lon0_rad + (c_internal as f64 - 0.5) * dlon;
                (w, w + dlon, c_internal)
            }
            RingLonSpec::Explicit {
                edges_rad,
                lon_reversed,
                ..
            } => {
                let c_user = if *lon_reversed {
                    n - 1 - c_internal
                } else {
                    c_internal
                };
                (edges_rad[c_internal], edges_rad[c_internal + 1], c_user)
            }
        }
    }

    pub(crate) fn cell_areas_user_order(&self) -> Vec<f64> {
        let mut areas = vec![0.0_f64; self.npoints];
        for r in 0..self.nlat {
            let dz = self.z_hi[r] - self.z_lo[r];
            let off = self.user_row_offsets[r];
            let n = self.nloen[r];
            match &self.lon_spec {
                RingLonSpec::UniformPeriodic { .. } => {
                    let a = dz * (TWO_PI / (n as f64));
                    areas[off..off + n].fill(a);
                }
                RingLonSpec::Explicit {
                    edges_rad,
                    lon_reversed,
                    ..
                } => {
                    for c in 0..n {
                        let dlon = edges_rad[c + 1] - edges_rad[c];
                        let c_user = if *lon_reversed { n - 1 - c } else { c };
                        areas[off + c_user] = dz * dlon;
                    }
                }
            }
        }
        areas
    }
}

fn check_monotonic_lats(lats: &[f64]) -> Result<bool> {
    if lats.iter().any(|v| !v.is_finite()) {
        return Err(FullposError::InvalidGrid(
            "latitudes must be finite".to_string(),
        ));
    }
    if lats.len() < 2 {
        return Ok(false);
    }
    let asc = lats[1] > lats[0];
    for w in lats.windows(2) {
        if asc {
            if w[1] <= w[0] {
                return Err(FullposError::InvalidGrid(
                    "latitudes must be strictly monotonic".to_string(),
                ));
            }
        } else if w[1] >= w[0] {
            return Err(FullposError::InvalidGrid(
                "latitudes must be strictly monotonic".to_string(),
            ));
        }
    }
    Ok(asc)
}

fn check_monotonic_lons(lons: &[f64]) -> Result<bool> {
    if lons.iter().any(|v| !v.is_finite()) {
        return Err(FullposError::InvalidGrid(
            "longitudes must be finite".to_string(),
        ));
    }
    if lons.len() < 2 {
        return Ok(false);
    }
    let desc = lons[1] < lons[0];
    for w in lons.windows(2) {
        if desc {
            if w[1] >= w[0] {
                return Err(FullposError::InvalidGrid(
                    "longitudes must be strictly monotonic".to_string(),
                ));
            }
        } else if w[1] <= w[0] {
            return Err(FullposError::InvalidGrid(
                "longitudes must be strictly monotonic".to_string(),
            ));
        }
    }
    Ok(desc)
}

fn normalize_explicit_lat_bounds(bounds: &[f64], nlat: usize, ascending: bool) -> Result<Vec<f64>> {
    if bounds.len() != nlat + 1 {
        return Err(FullposError::dim_mismatch(
            format!("{} latitude bounds", nlat + 1),
            format!("{} latitude bounds", bounds.len()),
        ));
    }
    let desc: Vec<f64> = if ascending {
        bounds.iter().rev().copied().collect()
    } else {
        bounds.to_vec()
    };
    for w in desc.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[0] <= w[1] {
            return Err(FullposError::InvalidGrid(
                "lat_bounds_rad must be finite and strictly monotonic".to_string(),
            ));
        }
    }
    Ok(desc)
}

fn normalize_explicit_lon_bounds(bounds: &[f64], nlon: usize, lon_desc: bool) -> Result<Vec<f64>> {
    if bounds.len() != nlon + 1 {
        return Err(FullposError::dim_mismatch(
            format!("{} longitude bounds", nlon + 1),
            format!("{} longitude bounds", bounds.len()),
        ));
    }
    let asc: Vec<f64> = if lon_desc {
        bounds.iter().rev().copied().collect()
    } else {
        bounds.to_vec()
    };
    for w in asc.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
            return Err(FullposError::InvalidGrid(
                "lon_bounds_rad must be finite and strictly monotonic".to_string(),
            ));
        }
    }
    if asc[nlon] - asc[0] > TWO_PI + MIR_351_TOL_RAD {
        return Err(FullposError::InvalidGrid(
            "lon_bounds_rad span exceeds 2*pi".to_string(),
        ));
    }
    Ok(asc)
}

fn infer_gaussian_lat_bounds_desc(desc_lats: &[f64]) -> Vec<f64> {
    let nlat = desc_lats.len();
    let mut edges = Vec::with_capacity(nlat + 1);
    edges.push(HALF_PI);
    for r in 1..nlat {
        edges.push(0.5 * (desc_lats[r - 1] + desc_lats[r]));
    }
    edges.push(-HALF_PI);
    edges
}

fn infer_regular_lat_bounds_desc(desc_lats: &[f64]) -> Vec<f64> {
    let nlat = desc_lats.len();
    let mut edges = Vec::with_capacity(nlat + 1);
    if nlat == 1 {
        edges.push(HALF_PI);
        edges.push(-HALF_PI);
        return edges;
    }
    let e0_raw = desc_lats[0] + 0.5 * (desc_lats[0] - desc_lats[1]);
    let e0 = if desc_lats[0] >= HALF_PI - MIR_351_TOL_RAD || e0_raw >= HALF_PI - MIR_351_TOL_RAD {
        HALF_PI
    } else {
        e0_raw.min(HALF_PI)
    };
    edges.push(e0);
    for r in 1..nlat {
        edges.push(0.5 * (desc_lats[r - 1] + desc_lats[r]));
    }
    let en_raw = desc_lats[nlat - 1] - 0.5 * (desc_lats[nlat - 2] - desc_lats[nlat - 1]);
    let en = if desc_lats[nlat - 1] <= -HALF_PI + MIR_351_TOL_RAD
        || en_raw <= -HALF_PI + MIR_351_TOL_RAD
    {
        -HALF_PI
    } else {
        en_raw.max(-HALF_PI)
    };
    edges.push(en);
    edges
}

fn infer_regular_lon_bounds_asc(asc_lons: &[f64]) -> Result<Vec<f64>> {
    let nlon = asc_lons.len();
    let mut edges = Vec::with_capacity(nlon + 1);
    if nlon == 1 {
        edges.push(asc_lons[0] - PI);
        edges.push(asc_lons[0] + PI);
        return Ok(edges);
    }
    let span = asc_lons[nlon - 1] - asc_lons[0];
    let d_first = asc_lons[1] - asc_lons[0];
    let d_last = asc_lons[nlon - 1] - asc_lons[nlon - 2];

    if (span - TWO_PI).abs() <= MIR_351_TOL_RAD {
        // Pole/seam-inclusive duplicate endpoint grid (e.g. [0, 1, ..., 360]): half-width boundary cells
        edges.push(asc_lons[0]);
        for c in 1..nlon {
            edges.push(0.5 * (asc_lons[c - 1] + asc_lons[c]));
        }
        edges.push(asc_lons[0] + TWO_PI);
    } else {
        let mut e0 = asc_lons[0] - 0.5 * d_first;
        let mut en = asc_lons[nlon - 1] + 0.5 * d_last;
        if ((en - e0) - TWO_PI).abs() <= MIR_351_TOL_RAD {
            // Snap exact full-circle periodic coverage under MIR-351 2-microdegree tolerance
            en = e0 + TWO_PI;
        } else if en - e0 > TWO_PI + MIR_351_TOL_RAD {
            e0 = asc_lons[0];
            en = asc_lons[nlon - 1].min(e0 + TWO_PI);
        }
        edges.push(e0);
        for c in 1..nlon {
            edges.push(0.5 * (asc_lons[c - 1] + asc_lons[c]));
        }
        edges.push(en);
    }
    Ok(edges)
}

fn lat_edges_to_z_bands(edges_desc: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let nlat = edges_desc.len() - 1;
    let mut z_hi = Vec::with_capacity(nlat);
    let mut z_lo = Vec::with_capacity(nlat);
    for r in 0..nlat {
        let zh = edges_desc[r].clamp(-HALF_PI, HALF_PI).sin();
        let zl = edges_desc[r + 1].clamp(-HALF_PI, HALF_PI).sin();
        if zh <= zl {
            return Err(FullposError::InvalidGrid(format!(
                "degenerate latitude band at row {r}: z_hi={zh} <= z_lo={zl}"
            )));
        }
        z_hi.push(zh);
        z_lo.push(zl);
    }
    Ok((z_hi, z_lo))
}

/// Compute exact cell solid angles [steradians] for every grid cell in caller's layout order.
/// Global grids sum to `4π` to machine precision (`< 1e-14`).
pub fn grid_cell_areas(grid: &ConservativeGrid) -> Result<Vec<f64>> {
    match grid {
        ConservativeGrid::Healpix(hp) => Ok(vec![hp.pixel_area_sr(); hp.npoints]),
        _ => {
            let desc = RingGridDesc::from_conservative_grid(grid)?;
            Ok(desc.cell_areas_user_order())
        }
    }
}

// ============================================================================
// Fast Path A: Separable O(N) LatLonRings <-> LatLonRings Engine
// ============================================================================

/// Specialized storage representation for a 1D cyclic longitude overlap table.
#[derive(Debug, Clone)]
pub(crate) enum LonTableKind {
    /// Exact 1-to-1 identity mapping (`ns == nt`, `full_coverage`, `src_col[ct] == ct`, `w == 1.0`).
    Identity,
    /// Branchless 2-tap overlap (`full_coverage && max_nnz <= 2`).
    /// For 1-tap columns, `c1[ct] = c0[ct]`, `w0[ct] = 1.0`, `w1[ct] = 0.0`.
    TwoTap {
        c0: Vec<u32>,
        c1: Vec<u32>,
        w0: Vec<f64>,
        w1: Vec<f64>,
    },
    /// General variable-length `u32` CSR (`tgt_cov_frac` is empty when `full_coverage == true`).
    Csr {
        col_ptr: Vec<u32>,
        src_col: Vec<u32>,
        w_lon: Vec<f64>,
        tgt_cov_frac: Vec<f64>,
    },
}

/// Deduplicated 1D cyclic longitude overlap table between one source ring class and one target ring class.
#[derive(Debug, Clone)]
pub(crate) struct LonOverlapTable {
    pub(crate) n_tgt_cols: usize,
    /// True if every target column has full overlap (`tgt_cov_frac[ct] == 1.0`).
    pub(crate) full_coverage: bool,
    pub(crate) kind: LonTableKind,
}

#[derive(Debug, Clone)]
pub(crate) struct SepLatTargetRow {
    pub(crate) tgt_user_off: usize,
    pub(crate) n_tgt_cols: usize,
    pub(crate) tgt_lon_reversed: bool,
    /// Overlapping source rows: `(src_row_idx, src_user_off, src_n, dz_ov, lon_table_idx)`.
    pub(crate) overlaps: Vec<(usize, usize, usize, f64, u32)>,
    pub(crate) dz_cov: f64,
    pub(crate) all_tables_full_cov: bool,
}

/// Build an exact `O(n_src + n_tgt)` 1D cyclic longitude overlap table between one source ring
/// and one target ring (handles arbitrary uniform, non-uniform, regional, reversed, and seam-straddling cells).
fn build_lon_overlap_table(
    src: &RingGridDesc,
    rs: usize,
    tgt: &RingGridDesc,
    rt: usize,
) -> LonOverlapTable {
    let ns = src.nloen[rs];
    let nt = tgt.nloen[rt];

    // Build sorted unwrapped source pieces in `[0, 2π]` (splitting any cell straddling `0 / 2π` into 2 pieces).
    // At most 1 source cell straddles the `0 / 2π` seam, so `pieces.len() <= ns + 1`!
    struct Piece {
        w: f64,
        e: f64,
        src_user: u32,
    }
    let mut src_pieces: Vec<Piece> = Vec::with_capacity(ns + 1);
    for cs in 0..ns {
        let (aw, ae, cs_user) = src.cell_lon_bounds(rs, cs);
        let width = ae - aw;
        if width <= 0.0 {
            continue;
        }
        let a0 = aw.rem_euclid(TWO_PI);
        let a1 = a0 + width;
        if a1 <= TWO_PI + 1.0e-14 {
            src_pieces.push(Piece {
                w: a0,
                e: a1.min(TWO_PI),
                src_user: cs_user as u32,
            });
        } else {
            src_pieces.push(Piece {
                w: a0,
                e: TWO_PI,
                src_user: cs_user as u32,
            });
            src_pieces.push(Piece {
                w: 0.0,
                e: (a1 - TWO_PI).min(TWO_PI),
                src_user: cs_user as u32,
            });
        }
    }
    src_pieces.sort_unstable_by(|a, b| a.w.total_cmp(&b.w));

    let mut col_ptr: Vec<u32> = Vec::with_capacity(nt + 1);
    let mut src_col = Vec::with_capacity(nt.saturating_mul(2).max(ns));
    let mut w_lon = Vec::with_capacity(nt.saturating_mul(2).max(ns));
    let mut tgt_cov_frac = Vec::with_capacity(nt);
    let mut full_coverage = true;
    let mut max_nnz = 0_usize;

    let scan_sub_interval = |tw: f64, te: f64, row_entries: &mut Vec<(u32, f64)>| {
        if te <= tw {
            return;
        }
        // Binary search first piece whose `e > tw`
        let start = src_pieces.partition_point(|p| p.e <= tw);
        for p in &src_pieces[start..] {
            if p.w >= te {
                break;
            }
            let ov = p.e.min(te) - p.w.max(tw);
            if ov > 1.0e-15 * TWO_PI {
                if let Some(last) = row_entries.iter_mut().find(|(c, _)| *c == p.src_user) {
                    last.1 += ov;
                } else {
                    row_entries.push((p.src_user, ov));
                }
            }
        }
    };

    let mut row_entries: Vec<(u32, f64)> = Vec::with_capacity(8);
    col_ptr.push(0);
    for ct in 0..nt {
        row_entries.clear();
        let (bw, be, _) = tgt.cell_lon_bounds(rt, ct);
        let width = be - bw;
        if width > 0.0 {
            let b0 = bw.rem_euclid(TWO_PI);
            let b1 = b0 + width;
            if b1 <= TWO_PI + 1.0e-14 {
                scan_sub_interval(b0, b1.min(TWO_PI), &mut row_entries);
            } else {
                scan_sub_interval(b0, TWO_PI, &mut row_entries);
                scan_sub_interval(0.0, (b1 - TWO_PI).min(TWO_PI), &mut row_entries);
            }
        }
        max_nnz = max_nnz.max(row_entries.len());
        let cov: f64 = row_entries.iter().map(|(_, ov)| *ov).sum();
        let col_full = cov > 0.0 && (cov - width).abs() <= 1.0e-11 * width.max(1.0);
        if !col_full {
            full_coverage = false;
        }
        let mut frac_sum = 0.0_f64;
        if col_full && row_entries.len() == 1 {
            src_col.push(row_entries[0].0);
            w_lon.push(1.0);
            frac_sum = 1.0;
        } else {
            let denom = if col_full {
                cov
            } else if width > 0.0 {
                width
            } else {
                1.0
            };
            let inv_denom = 1.0 / denom;
            for &(sc, ov) in &row_entries {
                let w = ov * inv_denom;
                src_col.push(sc);
                w_lon.push(w);
                frac_sum += w;
            }
        }
        col_ptr.push(src_col.len() as u32);
        tgt_cov_frac.push(if col_full { 1.0 } else { frac_sum });
    }

    let is_identity = full_coverage
        && ns == nt
        && max_nnz == 1
        && src_col.len() == nt
        && src_col.iter().enumerate().all(|(ct, &sc)| sc == ct as u32)
        && w_lon.iter().all(|&w| w == 1.0);

    let kind = if is_identity {
        LonTableKind::Identity
    } else if full_coverage && max_nnz <= 2 {
        let mut c0 = Vec::with_capacity(nt);
        let mut c1 = Vec::with_capacity(nt);
        let mut w0 = Vec::with_capacity(nt);
        let mut w1 = Vec::with_capacity(nt);
        for ct in 0..nt {
            let start = col_ptr[ct] as usize;
            let end = col_ptr[ct + 1] as usize;
            debug_assert!(end > start && end - start <= 2);
            let sc0 = src_col[start];
            let wt0 = w_lon[start];
            if end - start == 1 {
                c0.push(sc0);
                c1.push(sc0);
                w0.push(wt0);
                w1.push(0.0);
            } else {
                c0.push(sc0);
                c1.push(src_col[start + 1]);
                w0.push(wt0);
                w1.push(w_lon[start + 1]);
            }
        }
        LonTableKind::TwoTap { c0, c1, w0, w1 }
    } else {
        LonTableKind::Csr {
            col_ptr,
            src_col,
            w_lon,
            tgt_cov_frac: if full_coverage {
                Vec::new()
            } else {
                tgt_cov_frac
            },
        }
    };

    LonOverlapTable {
        n_tgt_cols: nt,
        full_coverage,
        kind,
    }
}

/// 2-slot L1-resident rolling zonal cache for `SeparableRings` (`(src_row_idx, lon_table_idx)`).
struct SepRingZonalCache {
    keys: [Option<(usize, u32)>; 2],
    last_used: [u64; 2],
    clock: u64,
    z_num: [Vec<f64>; 2],
    z_den: [Vec<f64>; 2],
    all_valid: [bool; 2],
}

impl SepRingZonalCache {
    fn new(max_nt: usize) -> Self {
        Self {
            keys: [None; 2],
            last_used: [0; 2],
            clock: 0,
            z_num: [vec![0.0; max_nt], vec![0.0; max_nt]],
            z_den: [vec![0.0; max_nt], vec![0.0; max_nt]],
            all_valid: [false; 2],
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.keys = [None; 2];
        self.last_used = [0; 2];
        self.all_valid = [false; 2];
    }

    #[inline]
    fn get_or_compute<T: FullposFloat>(
        &mut self,
        src_row_idx: usize,
        src_row: &[T],
        src_mask_row: Option<&[bool]>,
        lon_table_idx: u32,
        table: &LonOverlapTable,
    ) -> (&[f64], &[f64], bool) {
        self.clock = self.clock.wrapping_add(1);
        let now = self.clock;
        let key = (src_row_idx, lon_table_idx);
        let nt = table.n_tgt_cols;

        if let Some(s) = self.keys.iter().position(|k| *k == Some(key)) {
            self.last_used[s] = now;
            return (
                &self.z_num[s][..nt],
                &self.z_den[s][..nt],
                self.all_valid[s],
            );
        }

        let slot = if self.last_used[0] <= self.last_used[1] {
            0
        } else {
            1
        };
        self.keys[slot] = Some(key);
        self.last_used[slot] = now;

        let row_valid = src_mask_row.is_none() && src_row.iter().all(|v| v.is_finite());
        self.all_valid[slot] = row_valid;
        let z_num = &mut self.z_num[slot][..nt];
        let z_den = &mut self.z_den[slot][..nt];

        match &table.kind {
            LonTableKind::Identity => {
                if row_valid {
                    for ct in 0..nt {
                        z_num[ct] = src_row[ct].to_f64();
                    }
                } else if let Some(m) = src_mask_row {
                    for ct in 0..nt {
                        if m[ct] {
                            let v = src_row[ct].to_f64();
                            if v.is_finite() {
                                z_num[ct] = v;
                                z_den[ct] = 1.0;
                                continue;
                            }
                        }
                        z_num[ct] = 0.0;
                        z_den[ct] = 0.0;
                    }
                } else {
                    for ct in 0..nt {
                        let v = src_row[ct].to_f64();
                        if v.is_finite() {
                            z_num[ct] = v;
                            z_den[ct] = 1.0;
                        } else {
                            z_num[ct] = 0.0;
                            z_den[ct] = 0.0;
                        }
                    }
                }
            }
            LonTableKind::TwoTap { c0, c1, w0, w1 } => {
                if row_valid {
                    for ct in 0..nt {
                        z_num[ct] = w0[ct] * src_row[c0[ct] as usize].to_f64()
                            + w1[ct] * src_row[c1[ct] as usize].to_f64();
                    }
                } else if let Some(m) = src_mask_row {
                    for ct in 0..nt {
                        let mut acc = 0.0_f64;
                        let mut den = 0.0_f64;
                        let i0 = c0[ct] as usize;
                        if m[i0] {
                            let v0 = src_row[i0].to_f64();
                            if v0.is_finite() {
                                let wt0 = w0[ct];
                                acc += wt0 * v0;
                                den += wt0;
                            }
                        }
                        let wt1 = w1[ct];
                        if wt1 > 0.0 {
                            let i1 = c1[ct] as usize;
                            if m[i1] {
                                let v1 = src_row[i1].to_f64();
                                if v1.is_finite() {
                                    acc += wt1 * v1;
                                    den += wt1;
                                }
                            }
                        }
                        z_num[ct] = acc;
                        z_den[ct] = den;
                    }
                } else {
                    for ct in 0..nt {
                        let mut acc = 0.0_f64;
                        let mut den = 0.0_f64;
                        let v0 = src_row[c0[ct] as usize].to_f64();
                        if v0.is_finite() {
                            let wt0 = w0[ct];
                            acc += wt0 * v0;
                            den += wt0;
                        }
                        let wt1 = w1[ct];
                        if wt1 > 0.0 {
                            let v1 = src_row[c1[ct] as usize].to_f64();
                            if v1.is_finite() {
                                acc += wt1 * v1;
                                den += wt1;
                            }
                        }
                        z_num[ct] = acc;
                        z_den[ct] = den;
                    }
                }
            }
            LonTableKind::Csr {
                col_ptr,
                src_col,
                w_lon,
                tgt_cov_frac,
            } => {
                if row_valid {
                    for ct in 0..nt {
                        let start = col_ptr[ct] as usize;
                        let end = col_ptr[ct + 1] as usize;
                        let mut acc = 0.0_f64;
                        for k in start..end {
                            acc += w_lon[k] * src_row[src_col[k] as usize].to_f64();
                        }
                        z_num[ct] = acc;
                    }
                    if !table.full_coverage {
                        z_den.copy_from_slice(&tgt_cov_frac[..nt]);
                    }
                } else if let Some(m) = src_mask_row {
                    for ct in 0..nt {
                        let start = col_ptr[ct] as usize;
                        let end = col_ptr[ct + 1] as usize;
                        let mut acc = 0.0_f64;
                        let mut den = 0.0_f64;
                        for k in start..end {
                            let c = src_col[k] as usize;
                            if !m[c] {
                                continue;
                            }
                            let v = src_row[c].to_f64();
                            if v.is_finite() {
                                let w = w_lon[k];
                                acc += w * v;
                                den += w;
                            }
                        }
                        z_num[ct] = acc;
                        z_den[ct] = den;
                    }
                } else {
                    for ct in 0..nt {
                        let start = col_ptr[ct] as usize;
                        let end = col_ptr[ct + 1] as usize;
                        let mut acc = 0.0_f64;
                        let mut den = 0.0_f64;
                        for k in start..end {
                            let c = src_col[k] as usize;
                            let v = src_row[c].to_f64();
                            if v.is_finite() {
                                let w = w_lon[k];
                                acc += w * v;
                                den += w;
                            }
                        }
                        z_num[ct] = acc;
                        z_den[ct] = den;
                    }
                }
            }
        }

        (&self.z_num[slot][..nt], &self.z_den[slot][..nt], row_valid)
    }
}

struct SepModeScratch {
    best_w: Vec<f64>,
    best_val: Vec<f64>,
    flags: Vec<u8>,
}

impl SepModeScratch {
    fn new(max_nt: usize) -> Self {
        Self {
            best_w: vec![f64::NEG_INFINITY; max_nt],
            best_val: vec![f64::NAN; max_nt],
            flags: vec![0_u8; max_nt],
        }
    }
}

/// Opaque reusable per-worker scratch for `ConservativePlan::apply_field_into_with_scratch`.
pub(crate) struct ConservativePlanScratch(Option<SepRingsScratch>);

/// Reusable per-worker scratch buffers for `SeparableRings` (zero per-field heap allocations across batches).
struct SepRingsScratch {
    cache: SepRingZonalCache,
    num_buf: Vec<f64>,
    den_buf: Vec<f64>,
    mode: Option<SepModeScratch>,
}

impl SepRingsScratch {
    fn new(max_nt: usize) -> Self {
        Self {
            cache: SepRingZonalCache::new(max_nt),
            num_buf: vec![0.0_f64; max_nt],
            den_buf: vec![0.0_f64; max_nt],
            mode: None,
        }
    }

    #[inline]
    fn reset_for_field(&mut self) {
        self.cache.reset();
    }

    #[inline]
    fn ensure_mode(&mut self, min_len: usize) -> &mut SepModeScratch {
        let cap = self.num_buf.len().max(min_len);
        let m = self.mode.get_or_insert_with(|| SepModeScratch::new(cap));
        if m.best_w.len() < min_len {
            m.best_w.resize(min_len, f64::NEG_INFINITY);
            m.best_val.resize(min_len, f64::NAN);
            m.flags.resize(min_len, 0);
        }
        m
    }
}

// ============================================================================
// General Path C: Exact Closed-Form `(λ, z)` HEALPix Integration + Quad Clipping
// ============================================================================

/// Stack-allocated 2D polygon in `(λ, z)` coordinates for `Quad2D` vs `Quad2D` clipping
/// (intersection of two convex quads has at most 8 vertices; 12-slot buffer is 200 B).
#[derive(Clone, Copy)]
pub(crate) struct Poly2D {
    pub(crate) pts: [(f64, f64); 12],
    pub(crate) len: usize,
}

impl Poly2D {
    #[inline]
    pub(crate) fn empty() -> Self {
        Self {
            pts: [(0.0, 0.0); 12],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, p: (f64, f64)) {
        debug_assert!(self.len < self.pts.len());
        self.pts[self.len] = p;
        self.len += 1;
    }

    #[inline]
    fn area(&self) -> f64 {
        if self.len < 3 {
            return 0.0;
        }
        let mut s = 0.0_f64;
        for i in 0..self.len {
            let (x0, y0) = self.pts[i];
            let (x1, y1) = self.pts[(i + 1) % self.len];
            s += x0 * y1 - x1 * y0;
        }
        0.5 * s.abs()
    }
}

/// Clip `poly` against a half-plane (`eval(p) >= 0.0` is inside) into `out` (stack-only).
#[inline]
pub(crate) fn clip_halfplane<F>(poly: &Poly2D, out: &mut Poly2D, eval: F)
where
    F: Fn((f64, f64)) -> f64,
{
    out.len = 0;
    if poly.len < 3 {
        return;
    }
    let mut prev = poly.pts[poly.len - 1];
    let mut d_prev = eval(prev);
    for &curr in &poly.pts[..poly.len] {
        let d_curr = eval(curr);
        let in_prev = d_prev >= 0.0;
        let in_curr = d_curr >= 0.0;
        if in_prev && in_curr {
            out.push(curr);
        } else if in_prev && !in_curr {
            let denom = d_prev - d_curr;
            if denom.abs() > 0.0 {
                let t = (d_prev / denom).clamp(0.0, 1.0);
                out.push((
                    prev.0 + t * (curr.0 - prev.0),
                    prev.1 + t * (curr.1 - prev.1),
                ));
            }
        } else if !in_prev && in_curr {
            let denom = d_prev - d_curr;
            if denom.abs() > 0.0 {
                let t = (d_prev / denom).clamp(0.0, 1.0);
                out.push((
                    prev.0 + t * (curr.0 - prev.0),
                    prev.1 + t * (curr.1 - prev.1),
                ));
            }
            out.push(curr);
        }
        prev = curr;
        d_prev = d_curr;
    }
}

/// Compact stack-allocated convex polygon with at most 4 vertices (`72 B`).
#[derive(Clone, Copy)]
pub(crate) struct Quad2D {
    pub(crate) pts: [(f64, f64); 4],
    pub(crate) len: u8,
}

impl Quad2D {
    #[inline]
    pub(crate) fn empty() -> Self {
        Self {
            pts: [(0.0, 0.0); 4],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, p: (f64, f64)) {
        debug_assert!((self.len as usize) < 4);
        self.pts[self.len as usize] = p;
        self.len += 1;
    }

    #[inline]
    pub(crate) fn bbox(&self) -> (f64, f64, f64, f64) {
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for &(x, y) in &self.pts[..self.len as usize] {
            if x < x_min {
                x_min = x;
            }
            if x > x_max {
                x_max = x;
            }
            if y < y_min {
                y_min = y;
            }
            if y > y_max {
                y_max = y;
            }
        }
        (x_min, x_max, y_min, y_max)
    }
}

/// Sutherland–Hodgman intersection area of `subject` against a convex CCW `clipper` quad
/// (optionally shifted in `λ` by `clip_shift_x`), swapping `&mut Poly2D` ping-pong refs
/// with zero struct copies per edge.
#[inline]
fn clip_quad_to_convex_quad_area(subject: &Quad2D, clipper: &Quad2D, clip_shift_x: f64) -> f64 {
    let sn = subject.len as usize;
    let cn = clipper.len as usize;
    if sn < 3 || cn < 3 {
        return 0.0;
    }
    let mut buf_a = Poly2D::empty();
    buf_a.pts[..sn].copy_from_slice(&subject.pts[..sn]);
    buf_a.len = sn;
    let mut buf_b = Poly2D::empty();
    let mut cur = &mut buf_a;
    let mut nxt = &mut buf_b;
    for i in 0..cn {
        let (ax_raw, ay) = clipper.pts[i];
        let (bx_raw, by) = clipper.pts[(i + 1) % cn];
        let ax = ax_raw + clip_shift_x;
        let bx = bx_raw + clip_shift_x;
        let ex = bx - ax;
        let ey = by - ay;
        clip_halfplane(cur, nxt, |(px, py)| ex * (py - ay) - ey * (px - ax));
        if nxt.len < 3 {
            return 0.0;
        }
        core::mem::swap(&mut cur, &mut nxt);
    }
    cur.area()
}

#[inline]
pub(crate) fn unwrap_lon_near(mut lam: f64, center_lon: f64) -> f64 {
    while lam - center_lon > PI {
        lam -= TWO_PI;
    }
    while lam - center_lon < -PI {
        lam += TWO_PI;
    }
    lam
}

/// Exact analytical half of a Górski HEALPix pixel in `(λ, z)` space (top or bottom half,
/// never crossing `|z| = 2/3`), parameterized in apex-local `s ∈ [0, 1]` to eliminate `O(N_s)`
/// floating-point cancellation at arbitrary `nside`:
///
/// - On polar caps (`|z| >= 2/3`), `r(s) = r_tip + sign * s` (`r = N_s * sqrt(3*(1 - |z|))`,
///   `|dz| = (2/(3 N_s^2)) r ds`) and both edges satisfy `r(s) * (λ(s) - lam_tip) = k * s`
///   with `|k_w|, |k_e| <= π/2` and `k_e - k_w = π/2` (including pole-touching halves `r_tip = 0`
///   with `k_w = -π/4, k_e = +π/4`), so every term in the closed-form integral is `O(1)` and exact
///   to machine precision (`~1e-15`).
/// - On the equatorial belt (`|z| <= 2/3`), `r(s) = r_tip + sign * s` (`r = 2 N_s - 1.5 N_s z`,
///   `|dz| = (2/(3 N_s)) ds`) and both edges are exact linear functions `λ(s) = lam_tip ± step * s`.
#[derive(Clone, Copy)]
pub(crate) enum HealpixAnalyticHalf {
    NorthCap {
        r_tip: f64,
        sign: f64,
        lam_tip: f64,
        k_w: f64,
        k_e: f64,
    },
    SouthCap {
        m_tip: f64,
        sign: f64,
        lam_tip: f64,
        k_w: f64,
        k_e: f64,
    },
    Equatorial {
        r_tip: f64,
        sign: f64,
        lam_tip: f64,
        step: f64,
    },
}

/// A `HealpixAnalyticHalf` already clipped to one target latitude band `[z_lo, z_hi]` in
/// apex-local `s ∈ [s0, s1] ⊆ [0, 1]`, ready to integrate against arbitrarily many longitude
/// intervals `[cw, ce]` with zero extra `sqrt` and zero `O(N_s)` cancellation.
#[derive(Clone, Copy)]
enum ClippedHpHalf {
    Polar {
        s0: f64,
        s1: f64,
        r_tip: f64,
        sign: f64,
        two_over_3n2: f64,
        lam_tip: f64,
        k_w: f64,
        k_e: f64,
    },
    Equatorial {
        s0: f64,
        s1: f64,
        two_over_3n: f64,
        lam_tip: f64,
        step: f64,
        inv_step: f64,
    },
}

impl ClippedHpHalf {
    #[inline]
    fn lon_box_area(self, cw: f64, ce: f64) -> f64 {
        if ce <= cw {
            return 0.0;
        }
        match self {
            Self::Polar {
                s0,
                s1,
                r_tip,
                sign,
                two_over_3n2,
                lam_tip,
                k_w,
                k_e,
            } => {
                let dcw = cw - lam_tip;
                let dce = ce - lam_tip;
                let mut pts = [0.0_f64; 6];
                pts[0] = s0;
                pts[1] = s1;
                let mut n = 2_usize;

                let mut push_root = |k: f64, dc: f64| {
                    if k != 0.0 {
                        let denom = k - sign * dc;
                        if denom != 0.0 {
                            let s = (dc * r_tip) / denom;
                            if s > s0 && s < s1 {
                                pts[n] = s;
                                n += 1;
                            }
                        }
                    }
                };
                push_root(k_w, dcw);
                push_root(k_w, dce);
                push_root(k_e, dcw);
                push_root(k_e, dce);

                for i in 1..n {
                    let key = pts[i];
                    let mut j = i;
                    while j > 0 && pts[j - 1] > key {
                        pts[j] = pts[j - 1];
                        j -= 1;
                    }
                    pts[j] = key;
                }

                let mut area = 0.0_f64;
                for i in 0..n - 1 {
                    let t0 = pts[i];
                    let t1 = pts[i + 1];
                    let ds = t1 - t0;
                    if ds <= 0.0 {
                        continue;
                    }
                    let sm = 0.5 * (t0 + t1);
                    let rm = r_tip + sign * sm;
                    let lo = (k_w * sm).max(dcw * rm);
                    let hi = (k_e * sm).min(dce * rm);
                    if hi > lo {
                        area += two_over_3n2 * ds * (hi - lo);
                    }
                }
                area
            }
            Self::Equatorial {
                s0,
                s1,
                two_over_3n,
                lam_tip,
                step,
                inv_step,
            } => {
                let dcw = cw - lam_tip;
                let dce = ce - lam_tip;
                let mut pts = [0.0_f64; 6];
                pts[0] = s0;
                pts[1] = s1;
                let mut n = 2_usize;

                let mut push_root = |s: f64| {
                    if s > s0 && s < s1 {
                        pts[n] = s;
                        n += 1;
                    }
                };
                push_root(-dcw * inv_step);
                push_root(-dce * inv_step);
                push_root(dcw * inv_step);
                push_root(dce * inv_step);

                for i in 1..n {
                    let key = pts[i];
                    let mut j = i;
                    while j > 0 && pts[j - 1] > key {
                        pts[j] = pts[j - 1];
                        j -= 1;
                    }
                    pts[j] = key;
                }

                let mut area = 0.0_f64;
                for i in 0..n - 1 {
                    let t0 = pts[i];
                    let t1 = pts[i + 1];
                    let ds = t1 - t0;
                    if ds <= 0.0 {
                        continue;
                    }
                    let sm = 0.5 * (t0 + t1);
                    let w_half = step * sm;
                    let lo = (-w_half).max(dcw);
                    let hi = w_half.min(dce);
                    if hi > lo {
                        area += two_over_3n * ds * (hi - lo);
                    }
                }
                area
            }
        }
    }
}

/// Precomputed HEALPix `r`/`m` coordinates for one descending latitude band `[z_lo, z_hi]`
/// of a `RingGridDesc`, hoisting all `sqrt()` evaluations out of the per-pixel inner loop.
#[derive(Clone, Copy)]
pub(crate) struct RingBandR {
    pub(crate) r_north_hi: f64,
    pub(crate) r_north_lo: f64,
    pub(crate) m_south_lo: f64,
    pub(crate) m_south_hi: f64,
    pub(crate) r_eq_hi: f64,
    pub(crate) r_eq_lo: f64,
}

impl RingBandR {
    #[inline]
    pub(crate) fn from_z_band(zl: f64, zh: f64, ns_f: f64) -> Self {
        const TWO_THIRDS: f64 = 2.0 / 3.0;
        let r_north_hi = if zh >= 1.0 {
            0.0
        } else if zh <= TWO_THIRDS {
            ns_f
        } else {
            ns_f * (3.0 * (1.0 - zh)).max(0.0).sqrt()
        };
        let r_north_lo = if zl >= 1.0 {
            0.0
        } else if zl <= TWO_THIRDS {
            ns_f
        } else {
            ns_f * (3.0 * (1.0 - zl)).max(0.0).sqrt()
        };
        let m_south_lo = if zl <= -1.0 {
            0.0
        } else if zl >= -TWO_THIRDS {
            ns_f
        } else {
            ns_f * (3.0 * (1.0 + zl)).max(0.0).sqrt()
        };
        let m_south_hi = if zh <= -1.0 {
            0.0
        } else if zh >= -TWO_THIRDS {
            ns_f
        } else {
            ns_f * (3.0 * (1.0 + zh)).max(0.0).sqrt()
        };
        let r_eq_hi = if zh >= TWO_THIRDS {
            ns_f
        } else if zh <= -TWO_THIRDS {
            3.0 * ns_f
        } else {
            2.0 * ns_f - 1.5 * ns_f * zh
        };
        let r_eq_lo = if zl >= TWO_THIRDS {
            ns_f
        } else if zl <= -TWO_THIRDS {
            3.0 * ns_f
        } else {
            2.0 * ns_f - 1.5 * ns_f * zl
        };
        Self {
            r_north_hi,
            r_north_lo,
            m_south_lo,
            m_south_hi,
            r_eq_hi,
            r_eq_lo,
        }
    }
}

impl HealpixAnalyticHalf {
    #[inline]
    pub(crate) fn clip_s_interval(
        r_tip: f64,
        sign: f64,
        band_lo: f64,
        band_hi: f64,
    ) -> Option<(f64, f64)> {
        if sign > 0.0 {
            let v0 = r_tip.max(band_lo);
            let v1 = (r_tip + 1.0).min(band_hi);
            if v1 <= v0 {
                None
            } else {
                Some((v0 - r_tip, v1 - r_tip))
            }
        } else {
            let v0 = (r_tip - 1.0).max(band_lo);
            let v1 = r_tip.min(band_hi);
            if v1 <= v0 {
                None
            } else {
                Some((r_tip - v1, r_tip - v0))
            }
        }
    }

    #[inline]
    fn clip_band(
        self,
        band: RingBandR,
        two_over_3n2: f64,
        two_over_3n: f64,
        inv_step: f64,
    ) -> Option<ClippedHpHalf> {
        match self {
            Self::NorthCap {
                r_tip,
                sign,
                lam_tip,
                k_w,
                k_e,
            } => {
                let (s0, s1) =
                    Self::clip_s_interval(r_tip, sign, band.r_north_hi, band.r_north_lo)?;
                Some(ClippedHpHalf::Polar {
                    s0,
                    s1,
                    r_tip,
                    sign,
                    two_over_3n2,
                    lam_tip,
                    k_w,
                    k_e,
                })
            }
            Self::SouthCap {
                m_tip,
                sign,
                lam_tip,
                k_w,
                k_e,
            } => {
                let (s0, s1) =
                    Self::clip_s_interval(m_tip, sign, band.m_south_lo, band.m_south_hi)?;
                Some(ClippedHpHalf::Polar {
                    s0,
                    s1,
                    r_tip: m_tip,
                    sign,
                    two_over_3n2,
                    lam_tip,
                    k_w,
                    k_e,
                })
            }
            Self::Equatorial {
                r_tip,
                sign,
                lam_tip,
                step,
            } => {
                let (s0, s1) = Self::clip_s_interval(r_tip, sign, band.r_eq_hi, band.r_eq_lo)?;
                Some(ClippedHpHalf::Equatorial {
                    s0,
                    s1,
                    two_over_3n,
                    lam_tip,
                    step,
                    inv_step,
                })
            }
        }
    }

    #[inline]
    fn lon_bounds(self) -> (f64, f64) {
        match self {
            Self::NorthCap {
                r_tip,
                sign,
                lam_tip,
                k_w,
                k_e,
            } => {
                let r_mid = r_tip + sign;
                (lam_tip + k_w / r_mid, lam_tip + k_e / r_mid)
            }
            Self::SouthCap {
                m_tip,
                sign,
                lam_tip,
                k_w,
                k_e,
            } => {
                let m_mid = m_tip + sign;
                (lam_tip + k_w / m_mid, lam_tip + k_e / m_mid)
            }
            Self::Equatorial { lam_tip, step, .. } => (lam_tip - step, lam_tip + step),
        }
    }
}

/// Exact analytical decomposition of one HEALPix pixel into top + bottom halves in `(λ, z)`.
#[derive(Clone, Copy)]
pub(crate) struct HealpixAnalyticPixel {
    pub(crate) halves: [HealpixAnalyticHalf; 2],
    pub(crate) x_min: f64,
    pub(crate) x_max: f64,
    pub(crate) y_min: f64,
    pub(crate) y_max: f64,
}

impl HealpixAnalyticPixel {
    #[inline]
    fn z_of_jr(ns: usize, jr: usize) -> f64 {
        if jr == 0 {
            1.0
        } else if jr == ns {
            2.0 / 3.0
        } else if jr == 3 * ns {
            -2.0 / 3.0
        } else if jr == 4 * ns {
            -1.0
        } else {
            let nsf = ns as f64;
            if jr < ns {
                let jf = jr as f64;
                1.0 - (jf * jf) / (3.0 * nsf * nsf)
            } else if jr < 3 * ns {
                ((4 * (ns as isize) - 2 * (jr as isize)) as f64) / (3.0 * nsf)
            } else {
                let mf = (4 * ns - jr) as f64;
                (mf * mf) / (3.0 * nsf * nsf) - 1.0
            }
        }
    }

    #[inline]
    fn build_half(
        ns: usize,
        pll: f64,
        ix: usize,
        iy: usize,
        jr_a: usize,
        jr_b: usize,
        is_top: bool,
    ) -> HealpixAnalyticHalf {
        const QUARTER_PI: f64 = 0.25 * PI;
        let d_ij = (ix as isize - iy as isize) as f64;
        if jr_b <= ns {
            if is_top {
                let r_tip = jr_a as f64;
                if jr_a == 0 {
                    HealpixAnalyticHalf::NorthCap {
                        r_tip: 0.0,
                        sign: 1.0,
                        lam_tip: QUARTER_PI * pll,
                        k_w: -QUARTER_PI,
                        k_e: QUARTER_PI,
                    }
                } else {
                    let inv_r = 1.0 / r_tip;
                    HealpixAnalyticHalf::NorthCap {
                        r_tip,
                        sign: 1.0,
                        lam_tip: QUARTER_PI * (pll + d_ij * inv_r),
                        k_w: -HALF_PI * ((ns - (iy + 1)) as f64) * inv_r,
                        k_e: HALF_PI * ((ns - (ix + 1)) as f64) * inv_r,
                    }
                }
            } else {
                let r_tip = jr_b as f64;
                let inv_r = 1.0 / r_tip;
                HealpixAnalyticHalf::NorthCap {
                    r_tip,
                    sign: -1.0,
                    lam_tip: QUARTER_PI * (pll + d_ij * inv_r),
                    k_w: -HALF_PI * ((ns - ix) as f64) * inv_r,
                    k_e: HALF_PI * ((ns - iy) as f64) * inv_r,
                }
            }
        } else if jr_a >= 3 * ns {
            if is_top {
                let m_tip = (4 * ns - jr_a) as f64;
                let inv_m = 1.0 / m_tip;
                HealpixAnalyticHalf::SouthCap {
                    m_tip,
                    sign: -1.0,
                    lam_tip: QUARTER_PI * (pll + d_ij * inv_m),
                    k_w: -HALF_PI * ((iy + 1) as f64) * inv_m,
                    k_e: HALF_PI * ((ix + 1) as f64) * inv_m,
                }
            } else {
                let m_tip = (4 * ns - jr_b) as f64;
                if jr_b == 4 * ns {
                    HealpixAnalyticHalf::SouthCap {
                        m_tip: 0.0,
                        sign: 1.0,
                        lam_tip: QUARTER_PI * pll,
                        k_w: -QUARTER_PI,
                        k_e: QUARTER_PI,
                    }
                } else {
                    let inv_m = 1.0 / m_tip;
                    HealpixAnalyticHalf::SouthCap {
                        m_tip,
                        sign: 1.0,
                        lam_tip: QUARTER_PI * (pll + d_ij * inv_m),
                        k_w: -HALF_PI * (ix as f64) * inv_m,
                        k_e: HALF_PI * (iy as f64) * inv_m,
                    }
                }
            }
        } else {
            let step = QUARTER_PI / (ns as f64);
            let lam_tip = QUARTER_PI * pll + step * d_ij;
            let (r_tip, sign) = if is_top {
                (jr_a as f64, 1.0)
            } else {
                (jr_b as f64, -1.0)
            };
            HealpixAnalyticHalf::Equatorial {
                r_tip,
                sign,
                lam_tip,
                step,
            }
        }
    }

    #[inline]
    pub(crate) fn from_fij(ns: usize, face: usize, ix: usize, iy: usize) -> Self {
        let f_row = face >> 2;
        let pll = HP_PLL[face] as f64;
        let jr_min = (f_row + 2) * ns - (ix + iy + 2);
        let jr_mid = jr_min + 1;
        let jr_max = jr_min + 2;

        let h_top = Self::build_half(ns, pll, ix, iy, jr_min, jr_mid, true);
        let h_bot = Self::build_half(ns, pll, ix, iy, jr_mid, jr_max, false);
        let (x0_min, x0_max) = h_top.lon_bounds();
        let (x1_min, x1_max) = h_bot.lon_bounds();

        Self {
            halves: [h_top, h_bot],
            x_min: x0_min.min(x1_min),
            x_max: x0_max.max(x1_max),
            y_min: Self::z_of_jr(ns, jr_max),
            y_max: Self::z_of_jr(ns, jr_min),
        }
    }
}

/// Exact general Górski `(face, ix, iy)` for 0-based ring `j` and longitude index `k_lon`,
/// valid for ANY `nside >= 1` (power-of-2 or arbitrary/odd) with zero `sqrt` and zero `asin`.
#[inline]
pub(crate) fn healpix_ring_j_k_to_fij(
    hp: HealpixGridSpec,
    j: usize,
    k_lon: usize,
) -> (usize, usize, usize) {
    let ns = hp.nside;
    if j + 1 < ns {
        let ir = j + 1;
        let q = k_lon / ir;
        let loc = k_lon - q * ir;
        (q, ns - ir + loc, ns - 1 - loc)
    } else if j >= 3 * ns {
        let ir = 4 * ns - 1 - j;
        let q = k_lon / ir;
        let loc = k_lon - q * ir;
        (q + 8, loc, ir - 1 - loc)
    } else {
        let ns_i = ns as isize;
        let ring_1 = (j + 1) as isize;
        let phi_1 = (k_lon + 1) as isize;
        let kshift = (ring_1 - ns_i) & 1;
        let ire = ring_1 - ns_i + 1;
        let irm = 2 * ns_i + 2 - ire;
        let ifm = (phi_1 - (ire >> 1) + ns_i - 1).div_euclid(ns_i);
        let ifp = (phi_1 - (irm >> 1) + ns_i - 1).div_euclid(ns_i);
        let face = if ifp == ifm {
            if ifp == 4 {
                4
            } else {
                (ifp + 4) as usize
            }
        } else if ifp < ifm {
            ifp as usize
        } else {
            (ifm + 8) as usize
        };
        let r = ((2 + (face >> 2)) as isize) * ns_i - ring_1 - 1;
        let mut p = 2 * phi_1 - HP_PLL[face] * ns_i - kshift - 1;
        if p >= 2 * ns_i {
            p -= 8 * ns_i;
        }
        let ix = ((r + p) >> 1) as usize;
        let iy = ((r - p) >> 1) as usize;
        (face, ix, iy)
    }
}

/// Build convex `(λ, z)` sub-quads (1 quad for regular pixels, 2 convex pieces for pole-touching pixels)
/// for general non-power-of-2 `Healpix <-> Healpix` polygon-vs-polygon clipping.
pub(crate) fn healpix_convex_pieces_ring(hp: HealpixGridSpec, rpix: usize) -> ([Quad2D; 2], u8) {
    let ns = hp.nside;
    let (j, k_lon, _, _) = hp.ring_pix_coords(rpix);
    let center_lon = hp.ring_lon0_rad(j) + (k_lon as f64) * hp.ring_dlon_rad(j);
    let (face, ix, iy) = hp.ring_pix_to_fij_general(rpix);
    let jr_n = ((face >> 2) + 2) * ns - (ix + 1) - (iy + 1);
    let jr_s = ((face >> 2) + 2) * ns - ix - iy;

    if jr_n == 0 {
        let (z_w, lam_w_raw) = fij_corner_to_z_lon(ns, face, ix, iy + 1);
        let (z_s, lam_s_raw) = fij_corner_to_z_lon(ns, face, ix, iy);
        let (z_e, lam_e_raw) = fij_corner_to_z_lon(ns, face, ix + 1, iy);
        let lam_w = unwrap_lon_near(lam_w_raw, center_lon);
        let lam_s = unwrap_lon_near(lam_s_raw, center_lon);
        let lam_e = unwrap_lon_near(lam_e_raw, center_lon);
        let mut top = Quad2D::empty();
        top.push((lam_e, 1.0));
        top.push((lam_w, 1.0));
        top.push((lam_w, z_w));
        top.push((lam_e, z_e));
        let mut bot = Quad2D::empty();
        bot.push((lam_e, z_e));
        bot.push((lam_w, z_w));
        bot.push((lam_s, z_s));
        return ([top, bot], 2);
    }
    if jr_s == 4 * ns {
        let (z_n, lam_n_raw) = fij_corner_to_z_lon(ns, face, ix + 1, iy + 1);
        let (z_w, lam_w_raw) = fij_corner_to_z_lon(ns, face, ix, iy + 1);
        let (z_e, lam_e_raw) = fij_corner_to_z_lon(ns, face, ix + 1, iy);
        let lam_n = unwrap_lon_near(lam_n_raw, center_lon);
        let lam_w = unwrap_lon_near(lam_w_raw, center_lon);
        let lam_e = unwrap_lon_near(lam_e_raw, center_lon);
        let mut top = Quad2D::empty();
        top.push((lam_n, z_n));
        top.push((lam_w, z_w));
        top.push((lam_e, z_e));
        let mut bot = Quad2D::empty();
        bot.push((lam_e, z_e));
        bot.push((lam_w, z_w));
        bot.push((lam_w, -1.0));
        bot.push((lam_e, -1.0));
        return ([top, bot], 2);
    }

    let corners = hp.pixel_corners_z_lon_ring(rpix);
    let mut quad = Quad2D::empty();
    for &(z, lam) in &corners {
        quad.push((lam, z));
    }
    ([quad, Quad2D::empty()], 1)
}

/// Zero-allocation cell area descriptor (`Uniform` avoids `vec![area; npix]` for equal-area HEALPix).
#[derive(Clone, Copy)]
pub(crate) enum AreaSpec<'a> {
    Uniform(f64),
    PerCell(&'a [f64]),
}

impl AreaSpec<'_> {
    #[inline]
    pub(crate) fn get(self, idx: usize) -> f64 {
        match self {
            Self::Uniform(a) => a,
            Self::PerCell(s) => s[idx],
        }
    }
}

/// Apply Sinkhorn–Knopp marginal balancing on a sparse CSR overlap matrix `W[t, s] >= 0`
/// for global sphere-to-sphere mappings (`sum(A_src) == sum(A_tgt) == 4π`), then normalize each
/// row `t` by `sum_s W[t, s]` so BOTH:
/// - `sum_s weights[t, s] == 1.0` (`< 1e-15`, exact constant-field preservation), AND
/// - `sum_t A_tgt[t] * weights[t, s] == A_src[s]` (`< 1e-14`, exact global integral conservation).
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_csr_weights(
    n_src: usize,
    n_tgt: usize,
    row_ptr: &[usize],
    col_idx: &[u32],
    raw_areas: &mut [f64],
    a_src: AreaSpec<'_>,
    a_tgt: AreaSpec<'_>,
    both_global: bool,
) {
    if both_global && n_src > 0 && n_tgt > 0 {
        let all_rows_nonempty = (0..n_tgt).all(|t| row_ptr[t] < row_ptr[t + 1]);
        if all_rows_nonempty {
            let mut col_buf = vec![0.0_f64; n_src];
            for (&c, &w) in col_idx.iter().zip(raw_areas.iter()) {
                col_buf[c as usize] += w;
            }
            if col_buf.iter().all(|&v| v > 0.0) {
                const MAX_ITERS: usize = 4096;
                let mut prev_max_rel_err = f64::INFINITY;
                for iter in 0..MAX_ITERS {
                    // Column scaling -> sum_t W[t, s] = A_src[s]
                    // Reuse initial `col_buf` sums on `iter == 0`; precompute `col_scale[c]`
                    // in-place in `O(n_src)` once per iteration instead of dividing in `O(nnz)`.
                    if iter > 0 {
                        col_buf.fill(0.0);
                        for (&c, &w) in col_idx.iter().zip(raw_areas.iter()) {
                            col_buf[c as usize] += w;
                        }
                    }
                    for (c, slot) in col_buf.iter_mut().enumerate() {
                        let cs = *slot;
                        *slot = if cs > 0.0 { a_src.get(c) / cs } else { 1.0 };
                    }
                    for (&c, w) in col_idx.iter().zip(raw_areas.iter_mut()) {
                        *w *= col_buf[c as usize];
                    }

                    // Row scaling -> sum_s W[t, s] = A_tgt[t]
                    let mut max_rel_err = 0.0_f64;
                    for t in 0..n_tgt {
                        let start = row_ptr[t];
                        let end = row_ptr[t + 1];
                        let mut rs = 0.0_f64;
                        for &w in &raw_areas[start..end] {
                            rs += w;
                        }
                        if rs > 0.0 {
                            let target = a_tgt.get(t);
                            let err = (rs - target).abs() / target.max(1.0e-30);
                            if err > max_rel_err {
                                max_rel_err = err;
                            }
                            let scale = target / rs;
                            for w in &mut raw_areas[start..end] {
                                *w *= scale;
                            }
                        }
                    }
                    if max_rel_err < 1.0e-15
                        || (iter >= 8
                            && max_rel_err < 1.0e-12
                            && (prev_max_rel_err - max_rel_err).abs() <= 1.0e-15)
                    {
                        break;
                    }
                    prev_max_rel_err = max_rel_err;
                }
            }
        }
    }

    // Normalize each target row so `sum_s weights[t, s] == 1.0`
    for t in 0..n_tgt {
        let start = row_ptr[t];
        let end = row_ptr[t + 1];
        if start == end {
            continue;
        }
        let mut rs = 0.0_f64;
        for &w in &raw_areas[start..end] {
            rs += w;
        }
        if rs > 0.0 {
            let inv = 1.0 / rs;
            for w in &mut raw_areas[start..end] {
                *w *= inv;
            }
        }
    }
}

/// Compute exact closed-form `(tgt_user_idx, src_user_idx, area)` overlaps between a HEALPix grid
/// and a `RingGridDesc` in strictly `O(N_hp)` time with zero per-pixel heap allocations and zero
/// per-pixel `sqrt()`/`asin()` calls.
/// Emits `(hp_user, ring_user, area)` when `hp_is_target` is `true`, else `(ring_user, hp_user, area)`,
/// avoiding any secondary triplet-swap copy during plan construction.
fn compute_healpix_ring_overlaps(
    hp: HealpixGridSpec,
    ring_grid: &RingGridDesc,
    hp_is_target: bool,
) -> Vec<(u32, u32, f64)> {
    let np = hp.npoints;
    let ns = hp.nside;
    let ns_f = ns as f64;
    let two_over_3n2 = 2.0 / (3.0 * ns_f * ns_f);
    let two_over_3n = 2.0 / (3.0 * ns_f);
    let inv_step = (4.0 * ns_f) / PI;
    let hp_pix_area = hp.pixel_area_sr();
    let is_nested = hp.order == HealpixOrder::Nested;
    let k_shift = ns.trailing_zeros();

    // Precompute `r`/`m` band boundaries once per target latitude row (hoists all `sqrt` out of inner loop).
    let ring_bands: Vec<RingBandR> = (0..ring_grid.nlat)
        .map(|r| RingBandR::from_z_band(ring_grid.z_lo[r], ring_grid.z_hi[r], ns_f))
        .collect();

    let eval_ring = |j: usize, out: &mut Vec<(u32, u32, f64)>| {
        let start = hp.ring_offset(j);
        let n_pix = hp.ring_nlon(j);
        for k_lon in 0..n_pix {
            let rpix = start + k_lon;
            let (face, ix, iy) = healpix_ring_j_k_to_fij(hp, j, k_lon);
            let pix = HealpixAnalyticPixel::from_fij(ns, face, ix, iy);
            let (x_min, x_max, y_min, y_max) = (pix.x_min, pix.x_max, pix.y_min, pix.y_max);
            if y_max <= y_min || x_max <= x_min {
                continue;
            }

            // `ring_grid.z_hi` / `z_lo` are strictly descending north-to-south:
            // Find first row `r` with `z_lo[r] < y_max` (skip rows wholly north of `y_max`)
            let r_start = ring_grid.z_lo.partition_point(|&zl| zl >= y_max);
            let hp_user = if is_nested {
                hp_fij_to_nest(face, ix, iy, k_shift) as u32
            } else {
                rpix as u32
            };

            for r in r_start..ring_grid.nlat {
                let zh = ring_grid.z_hi[r];
                let zl = ring_grid.z_lo[r];
                if zh <= y_min {
                    break;
                }
                let band = ring_bands[r];
                let c0 = pix.halves[0].clip_band(band, two_over_3n2, two_over_3n, inv_step);
                let c1 = pix.halves[1].clip_band(band, two_over_3n2, two_over_3n, inv_step);
                if c0.is_none() && c1.is_none() {
                    continue;
                }

                let dz = zh - zl;
                let n_col = ring_grid.nloen[r];
                let row_off = ring_grid.user_row_offsets[r];

                match &ring_grid.lon_spec {
                    RingLonSpec::UniformPeriodic { lon0_rad } => {
                        let dlon = TWO_PI / (n_col as f64);
                        let inv_dlon = 1.0 / dlon;
                        let area_tol = 1.0e-15 * hp_pix_area.min(dz * dlon);
                        // Exact overlapping integer column range covering `(x_min, x_max)` in O(1):
                        // cell `ci` spans `[lon0 + (ci - 0.5)*dlon, lon0 + (ci + 0.5)*dlon]`.
                        let c_lo =
                            ((x_min - *lon0_rad) * inv_dlon + 0.5 - 1.0e-12).floor() as isize;
                        let c_hi =
                            ((x_max - *lon0_rad) * inv_dlon + 0.5 + 1.0e-12).ceil() as isize - 1;
                        for ci in c_lo..=c_hi {
                            let cw = *lon0_rad + (ci as f64 - 0.5) * dlon;
                            let ce = *lon0_rad + (ci as f64 + 0.5) * dlon;
                            if ce <= x_min || cw >= x_max {
                                continue;
                            }
                            let area = c0.map_or(0.0, |h| h.lon_box_area(cw, ce))
                                + c1.map_or(0.0, |h| h.lon_box_area(cw, ce));
                            if area > area_tol {
                                let c_mod = ci.rem_euclid(n_col as isize) as usize;
                                let ring_user = (row_off + c_mod) as u32;
                                if hp_is_target {
                                    out.push((hp_user, ring_user, area));
                                } else {
                                    out.push((ring_user, hp_user, area));
                                }
                            }
                        }
                    }
                    RingLonSpec::Explicit {
                        edges_rad,
                        lon_reversed,
                        ..
                    } => {
                        // Exact periodic shift range `k * 2π` overlapping `(x_min, x_max)`
                        let dom_w0 = edges_rad[0];
                        let dom_e0 = edges_rad[n_col];
                        let k_lo = ((x_min - dom_e0) / TWO_PI).floor() as isize;
                        let k_hi = ((x_max - dom_w0) / TWO_PI).ceil() as isize;
                        for k in k_lo..=k_hi {
                            let shift = (k as f64) * TWO_PI;
                            let dom_w = dom_w0 + shift;
                            let dom_e = dom_e0 + shift;
                            if dom_e <= x_min || dom_w >= x_max {
                                continue;
                            }
                            let c_start =
                                edges_rad[1..=n_col].partition_point(|&e| e + shift <= x_min);
                            for c in c_start..n_col {
                                let cw = edges_rad[c] + shift;
                                let ce = edges_rad[c + 1] + shift;
                                if cw >= x_max {
                                    break;
                                }
                                let area = c0.map_or(0.0, |h| h.lon_box_area(cw, ce))
                                    + c1.map_or(0.0, |h| h.lon_box_area(cw, ce));
                                let area_tol = 1.0e-15 * hp_pix_area.min(dz * (ce - cw));
                                if area > area_tol {
                                    let c_user = if *lon_reversed { n_col - 1 - c } else { c };
                                    let ring_user = (row_off + c_user) as u32;
                                    if hp_is_target {
                                        out.push((hp_user, ring_user, area));
                                    } else {
                                        out.push((ring_user, hp_user, area));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if should_parallelize(np) {
        let chunks: Vec<Vec<(u32, u32, f64)>> = (0..hp.nrings)
            .into_par_iter()
            .map(|j| {
                let n = hp.ring_nlon(j);
                let mut local = Vec::with_capacity(n * 4);
                eval_ring(j, &mut local);
                local
            })
            .collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut c in chunks {
            all.append(&mut c);
        }
        all
    } else {
        let mut all = Vec::with_capacity(np * 4);
        for j in 0..hp.nrings {
            eval_ring(j, &mut all);
        }
        all
    }
}

/// Test-only diagnostic returning `(max_rel_hp_err, max_rel_ring_err)` of raw pre-Sinkhorn
/// analytical overlaps vs exact HEALPix pixel area `4π/(12*nside^2)` and exact target box areas.
#[cfg(test)]
pub(crate) fn debug_raw_healpix_ring_overlap_errors(
    hp: HealpixGridSpec,
    ring: &ConservativeGrid,
) -> (f64, f64) {
    let desc = RingGridDesc::from_conservative_grid(ring).expect("valid ring grid");
    let triplets = compute_healpix_ring_overlaps(hp, &desc, false);
    let mut ring_sums = vec![0.0_f64; desc.npoints];
    let mut hp_sums = vec![0.0_f64; hp.npoints];
    for &(r_idx, h_idx, area) in &triplets {
        ring_sums[r_idx as usize] += area;
        hp_sums[h_idx as usize] += area;
    }
    let hp_exact = hp.pixel_area_sr();
    let max_hp_err = hp_sums
        .iter()
        .map(|&s| (s - hp_exact).abs() / hp_exact)
        .fold(0.0_f64, f64::max);
    let ring_exact = desc.cell_areas_user_order();
    let max_ring_err = ring_sums
        .iter()
        .zip(ring_exact.iter())
        .map(|(&s, &e)| (s - e).abs() / e)
        .fold(0.0_f64, f64::max);
    (max_hp_err, max_ring_err)
}

#[cfg(test)]
pub(crate) fn debug_check_ring_j_k_to_fij(hp: HealpixGridSpec) {
    for j in 0..hp.nrings {
        let start = hp.ring_offset(j);
        let n = hp.ring_nlon(j);
        for k in 0..n {
            let rpix = start + k;
            assert_eq!(
                healpix_ring_j_k_to_fij(hp, j, k),
                hp.ring_pix_to_fij_general(rpix),
                "fij mismatch for nside={} j={} k={} rpix={}",
                hp.nside,
                j,
                k,
                rpix
            );
            if hp.order == HealpixOrder::Nested {
                let (f, ix, iy) = healpix_ring_j_k_to_fij(hp, j, k);
                assert_eq!(
                    hp_fij_to_nest(f, ix, iy, hp.nside.trailing_zeros()),
                    hp.ring_to_nest(rpix),
                    "nest mismatch for nside={} rpix={}",
                    hp.nside,
                    rpix
                );
            }
        }
    }
}

/// Build `SparseCsr` from arbitrary non-power-of-2 `Healpix -> Healpix` via `z`-ring bucket indexing.
fn build_general_hp_to_hp_csr(
    src_hp: HealpixGridSpec,
    tgt_hp: HealpixGridSpec,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    // Precompute target ring `[z_min, z_max]` bounds + target pixel convex pieces & lon bboxes
    let tgt_nrings = tgt_hp.nrings;
    let tgt_np = tgt_hp.npoints;
    let tgt_nested = tgt_hp.order == HealpixOrder::Nested;
    let src_nested = src_hp.order == HealpixOrder::Nested;

    struct TgtPixGeom {
        pieces: [Quad2D; 2],
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        user_idx: u32,
        npieces: u8,
    }

    let mut tgt_geoms = Vec::with_capacity(tgt_np);
    let mut ring_z_min = vec![f64::INFINITY; tgt_nrings];
    let mut ring_z_max = vec![f64::NEG_INFINITY; tgt_nrings];
    for j in 0..tgt_nrings {
        let start = tgt_hp.ring_offset(j);
        let n = tgt_hp.ring_nlon(j);
        let mut r_ymin = f64::INFINITY;
        let mut r_ymax = f64::NEG_INFINITY;
        for rpix in start..start + n {
            let (pieces, npieces) = healpix_convex_pieces_ring(tgt_hp, rpix);
            let mut x_min = f64::INFINITY;
            let mut x_max = f64::NEG_INFINITY;
            let mut y_min = f64::INFINITY;
            let mut y_max = f64::NEG_INFINITY;
            for p in &pieces[..npieces as usize] {
                let (a, b, c, d) = p.bbox();
                x_min = x_min.min(a);
                x_max = x_max.max(b);
                y_min = y_min.min(c);
                y_max = y_max.max(d);
            }
            r_ymin = r_ymin.min(y_min);
            r_ymax = r_ymax.max(y_max);
            let user_idx = if tgt_nested {
                tgt_hp.ring_to_nest(rpix) as u32
            } else {
                rpix as u32
            };
            tgt_geoms.push(TgtPixGeom {
                pieces,
                x_min,
                x_max,
                y_min,
                y_max,
                user_idx,
                npieces,
            });
        }
        ring_z_min[j] = r_ymin;
        ring_z_max[j] = r_ymax;
    }

    let eval_src_ring = |js: usize| -> Vec<(u32, u32, f64)> {
        let s_start = src_hp.ring_offset(js);
        let s_n = src_hp.ring_nlon(js);
        let mut local = Vec::with_capacity(s_n * 4);
        for s_rpix in s_start..s_start + s_n {
            let (s_pieces, s_np) = healpix_convex_pieces_ring(src_hp, s_rpix);
            let mut sx_min = f64::INFINITY;
            let mut sx_max = f64::NEG_INFINITY;
            let mut sy_min = f64::INFINITY;
            let mut sy_max = f64::NEG_INFINITY;
            for p in &s_pieces[..s_np as usize] {
                let (a, b, c, d) = p.bbox();
                sx_min = sx_min.min(a);
                sx_max = sx_max.max(b);
                sy_min = sy_min.min(c);
                sy_max = sy_max.max(d);
            }
            let src_user = if src_nested {
                src_hp.ring_to_nest(s_rpix) as u32
            } else {
                s_rpix as u32
            };

            // Scan only overlapping target rings (`ring_z_min/max` monotonic descending!)
            let rt_start = ring_z_min.partition_point(|&zmin| zmin >= sy_max);
            for (jt, &zmax_t) in ring_z_max.iter().enumerate().skip(rt_start) {
                if zmax_t <= sy_min {
                    break;
                }
                let t_start = tgt_hp.ring_offset(jt);
                let t_n = tgt_hp.ring_nlon(jt);
                let dlon_t = tgt_hp.ring_dlon_rad(jt);
                let lon0_t = tgt_hp.ring_lon0_rad(jt);
                let c_lo = ((sx_min - lon0_t) / dlon_t - 1.5).floor() as isize;
                let c_hi = ((sx_max - lon0_t) / dlon_t + 1.5).ceil() as isize;
                let span = (c_hi - c_lo + 1).min(t_n as isize);
                for k in 0..span {
                    let ct = (c_lo + k).rem_euclid(t_n as isize) as usize;
                    let tg = &tgt_geoms[t_start + ct];
                    if tg.y_max <= sy_min || tg.y_min >= sy_max {
                        continue;
                    }
                    let mut area = 0.0_f64;
                    for shift in [-TWO_PI, 0.0, TWO_PI] {
                        if tg.x_max + shift <= sx_min || tg.x_min + shift >= sx_max {
                            continue;
                        }
                        for sp in &s_pieces[..s_np as usize] {
                            for tp in &tg.pieces[..tg.npieces as usize] {
                                area += clip_quad_to_convex_quad_area(sp, tp, shift);
                            }
                        }
                    }
                    if area > 1.0e-18 {
                        local.push((tg.user_idx, src_user, area));
                    }
                }
            }
        }
        local
    };

    let triplets = if should_parallelize(src_hp.npoints) {
        let chunks: Vec<Vec<(u32, u32, f64)>> = (0..src_hp.nrings)
            .into_par_iter()
            .map(eval_src_ring)
            .collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut c in chunks {
            all.append(&mut c);
        }
        all
    } else {
        let mut all = Vec::with_capacity(src_hp.npoints * 4);
        for js in 0..src_hp.nrings {
            all.extend(eval_src_ring(js));
        }
        all
    };

    let (row_ptr, col_idx, mut weights) = triplets_to_csr(tgt_np, triplets);
    finalize_csr_weights(
        src_hp.npoints,
        tgt_np,
        &row_ptr,
        &col_idx,
        &mut weights,
        AreaSpec::Uniform(src_hp.pixel_area_sr()),
        AreaSpec::Uniform(tgt_hp.pixel_area_sr()),
        true,
    );
    (row_ptr, col_idx, weights)
}

/// Convert unsorted `(tgt_idx, src_idx, area)` triplets into canonical sorted CSR, summing duplicates,
/// consuming and freeing the temporary triplet buffer immediately upon completion.
pub(crate) fn triplets_to_csr(
    n_tgt: usize,
    mut triplets: Vec<(u32, u32, f64)>,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    if should_parallelize(triplets.len()) {
        triplets.par_sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    } else {
        triplets.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }
    let mut row_ptr = vec![0_usize; n_tgt + 1];
    let mut col_idx = Vec::with_capacity(triplets.len());
    let mut weights = Vec::with_capacity(triplets.len());

    let mut cur_t = 0_usize;
    for &(t_u32, s_u32, area) in triplets.iter() {
        let t = t_u32 as usize;
        if t >= n_tgt || area <= 0.0 {
            continue;
        }
        while cur_t < t {
            cur_t += 1;
            row_ptr[cur_t] = col_idx.len();
        }
        if col_idx.len() > row_ptr[t] && *col_idx.last().unwrap() == s_u32 {
            *weights.last_mut().unwrap() += area;
        } else {
            col_idx.push(s_u32);
            weights.push(area);
        }
    }
    while cur_t < n_tgt {
        cur_t += 1;
        row_ptr[cur_t] = col_idx.len();
    }
    (row_ptr, col_idx, weights)
}

// ============================================================================
// Fast Path B Helpers: Zero-isqrt O(1)-RAM Direct HEALPix Quadtree Mapping
// ============================================================================

pub(crate) const HP_PLL: [isize; 12] = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];

const HP_NEST_MASKS: [u64; 6] = [
    0x0000_0000_ffff_ffff,
    0x0000_ffff_0000_ffff,
    0x00ff_00ff_00ff_00ff,
    0x0f0f_0f0f_0f0f_0f0f,
    0x3333_3333_3333_3333,
    0x5555_5555_5555_5555,
];

#[inline]
fn hp_nest_encode_bits(n: usize) -> usize {
    let mut b = (n as u64) & HP_NEST_MASKS[0];
    b = (b ^ (b << 16)) & HP_NEST_MASKS[1];
    b = (b ^ (b << 8)) & HP_NEST_MASKS[2];
    b = (b ^ (b << 4)) & HP_NEST_MASKS[3];
    b = (b ^ (b << 2)) & HP_NEST_MASKS[4];
    b = (b ^ (b << 1)) & HP_NEST_MASKS[5];
    b as usize
}

#[inline]
fn hp_nest_decode_bits(n: usize) -> usize {
    let mut b = (n as u64) & HP_NEST_MASKS[5];
    b = (b ^ (b >> 1)) & HP_NEST_MASKS[4];
    b = (b ^ (b >> 2)) & HP_NEST_MASKS[3];
    b = (b ^ (b >> 4)) & HP_NEST_MASKS[2];
    b = (b ^ (b >> 8)) & HP_NEST_MASKS[1];
    b = (b ^ (b >> 16)) & HP_NEST_MASKS[0];
    b as usize
}

#[inline]
pub(crate) fn hp_fij_to_nest(f: usize, i: usize, j: usize, k_shift: u32) -> usize {
    (f << (2 * k_shift)) + hp_nest_encode_bits(i) + (hp_nest_encode_bits(j) << 1)
}

#[inline]
pub(crate) fn hp_nest_to_fij(mut n: usize, k_shift: u32) -> (usize, usize, usize) {
    let f = n >> (2 * k_shift);
    n &= (1_usize << (2 * k_shift)) - 1;
    let i = hp_nest_decode_bits(n);
    let j = hp_nest_decode_bits(n >> 1);
    (f, i, j)
}

/// Exact direct `(face, ix, iy) -> Ring pixel index` for power-of-2 `hp.nside` (zero Morton decode).
#[inline]
pub(crate) fn hp_fij_to_ring(hp: HealpixGridSpec, f: usize, i: usize, j: usize) -> usize {
    let ns = hp.nside;
    if ns == 1 {
        return f;
    }
    let ncap = hp.ncap();
    let ring = ((f >> 2) + 2) * ns - i - j - 1;
    if ring < ns {
        let r0 = 2 * ring * (ring - 1);
        let r = ((HP_PLL[f] * (ring as isize) + (i as isize) - (j as isize) + 1) >> 1) - 1;
        let col = if r < 0 {
            (r + (4 * ns) as isize) as usize
        } else {
            r as usize
        };
        r0 + col
    } else if ring < 3 * ns {
        let r0 = ncap + (ring - ns) * (4 * ns);
        let shift = ((ring - ns) & 1) as isize;
        let r = ((HP_PLL[f] * (ns as isize) + (i as isize) - (j as isize) + 1 + shift) >> 1) - 1;
        let col = if r < 0 {
            (r + (4 * ns) as isize) as usize
        } else {
            r as usize
        };
        r0 + col
    } else {
        let n = 4 * ns - ring;
        let r0 = hp.npoints - 2 * n * (n + 1);
        let r = ((HP_PLL[f] * (n as isize) + (i as isize) - (j as isize) + 1) >> 1) - 1;
        let col = if r < 0 {
            (r + (4 * ns) as isize) as usize
        } else {
            r as usize
        };
        r0 + col
    }
}

/// Visit every pixel `(k_lon, face, ix, iy)` on 0-based ring `j_ring` of a power-of-2 HEALPix grid
/// with zero `isqrt`, zero integer division, and zero Morton bit operations.
#[inline]
pub(crate) fn for_each_ring_pixel_fij<F>(hp: HealpixGridSpec, j_ring: usize, mut body: F)
where
    F: FnMut(usize, usize, usize, usize),
{
    let ns = hp.nside;
    if ns == 1 {
        let base = 4 * j_ring;
        for k_lon in 0..4 {
            body(k_lon, base + k_lon, 0, 0);
        }
        return;
    }
    if j_ring < ns - 1 {
        let nring_u = j_ring + 1;
        let ix_base = ns - nring_u;
        let iy_top = ns - 1;
        for q in 0..4 {
            let k_base = q * nring_u;
            for loc in 0..nring_u {
                body(k_base + loc, q, ix_base + loc, iy_top - loc);
            }
        }
    } else if j_ring < 3 * ns {
        let k_shift = ns.trailing_zeros();
        let ns_i = ns as isize;
        let ring_1 = (j_ring + 1) as isize;
        let tmp = (j_ring - (ns - 1)) as isize;
        let nlon = 4 * ns;
        let shift = ring_1 & 1;
        let off_m = (1 + tmp) >> 1;
        let off_p = (1 - tmp + 2 * ns_i) >> 1;
        for k_lon in 0..nlon {
            let phi_0 = k_lon as isize;
            let ifm = 1 + ((phi_0 - off_m) >> k_shift);
            let ifp = 1 + ((phi_0 - off_p) >> k_shift);
            let f = if ifp == ifm {
                (ifp | 4) as usize
            } else if ifp < ifm {
                ifp as usize
            } else {
                (ifm + 8) as usize
            };
            let r = (((2 + (f >> 2)) << k_shift) as isize) - ring_1 - 1;
            let mut p = 2 * phi_0 + 1 - HP_PLL[f] * ns_i - shift;
            if p >= 2 * ns_i {
                p -= 8 * ns_i;
            }
            body(k_lon, f, ((r + p) >> 1) as usize, ((r - p) >> 1) as usize);
        }
    } else {
        let nring_u = 4 * ns - 1 - j_ring;
        let iy_top = nring_u - 1;
        for q in 0..4 {
            let f = q + 8;
            let k_base = q * nring_u;
            for loc in 0..nring_u {
                body(k_base + loc, f, loc, iy_top - loc);
            }
        }
    }
}

/// Apply `f(j_ring, out_ring_slice)` across all rings of `t_hp`, optionally parallelized in strips.
pub(crate) fn apply_hp_target_rings<T, F>(
    t_hp: HealpixGridSpec,
    out: &mut [T],
    parallelize_inner: bool,
    f: F,
) where
    T: FullposFloat,
    F: Fn(usize, &mut [T]) + Sync,
{
    if parallelize_inner
        && should_parallelize(t_hp.npoints)
        && t_hp.nrings > CONSERVATIVE_STRIP_ROWS
    {
        let mut ring_slices: Vec<&mut [T]> = Vec::with_capacity(t_hp.nrings);
        let mut rem = out;
        for j in 0..t_hp.nrings {
            let (head, tail) = rem.split_at_mut(t_hp.ring_nlon(j));
            ring_slices.push(head);
            rem = tail;
        }
        ring_slices
            .par_chunks_mut(CONSERVATIVE_STRIP_ROWS)
            .enumerate()
            .for_each(|(strip_idx, chunk)| {
                let base_j = strip_idx * CONSERVATIVE_STRIP_ROWS;
                for (ly, row_out) in chunk.iter_mut().enumerate() {
                    f(base_j + ly, row_out);
                }
            });
    } else {
        let mut rem = out;
        for j in 0..t_hp.nrings {
            let (row_out, tail) = rem.split_at_mut(t_hp.ring_nlon(j));
            f(j, row_out);
            rem = tail;
        }
    }
}

#[inline]
fn eval_separable_target_row<T: FullposFloat>(
    src: &[T],
    src_mask: Option<&[bool]>,
    lon_tables: &[LonOverlapTable],
    row: &SepLatTargetRow,
    out_row: &mut [T],
    scratch: &mut SepRingsScratch,
) -> bool {
    let nt = row.n_tgt_cols;
    if row.overlaps.is_empty() || row.dz_cov <= 0.0 {
        out_row.fill(T::from_f64(f64::NAN));
        return true;
    }
    // Fast single-overlap shortcut (~50% of rows during upsampling): skip `num_buf`/`den_buf`
    // and `dz_ov / dz_ov` round-trip completely!
    if row.overlaps.len() == 1 {
        let (rs, s_off, s_n, _, tab_idx) = row.overlaps[0];
        let s_row = &src[s_off..s_off + s_n];
        let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
        let table = &lon_tables[tab_idx as usize];
        let (z_num, z_den, row_valid) = scratch
            .cache
            .get_or_compute(rs, s_row, m_row, tab_idx, table);
        if row_valid && table.full_coverage {
            if row.tgt_lon_reversed {
                for ct in 0..nt {
                    out_row[nt - 1 - ct] = T::from_f64(z_num[ct]);
                }
            } else {
                for ct in 0..nt {
                    out_row[ct] = T::from_f64(z_num[ct]);
                }
            }
        } else if row.tgt_lon_reversed {
            for ct in 0..nt {
                let d = z_den[ct];
                out_row[nt - 1 - ct] = if d > 0.0 {
                    T::from_f64(z_num[ct] / d)
                } else {
                    T::from_f64(f64::NAN)
                };
            }
        } else {
            for ct in 0..nt {
                let d = z_den[ct];
                out_row[ct] = if d > 0.0 {
                    T::from_f64(z_num[ct] / d)
                } else {
                    T::from_f64(f64::NAN)
                };
            }
        }
        return row_valid;
    }

    let num = &mut scratch.num_buf[..nt];
    let den = &mut scratch.den_buf[..nt];

    // Check whether fast all-valid unmasked path applies for this target row
    let mut fast_mode = src_mask.is_none() && row.all_tables_full_cov;
    let mut all_rows_valid = src_mask.is_none();
    let mut den_initialized = false;
    let mut dz_accum = 0.0_f64;

    for (ov_idx, &(rs, s_off, s_n, dz_ov, tab_idx)) in row.overlaps.iter().enumerate() {
        let s_row = &src[s_off..s_off + s_n];
        let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
        let table = &lon_tables[tab_idx as usize];
        let (z_num, z_den, row_valid) = scratch
            .cache
            .get_or_compute(rs, s_row, m_row, tab_idx, table);
        all_rows_valid &= row_valid;

        if fast_mode && !row_valid {
            // Transition cleanly from fast mode to masked/NaN mode
            fast_mode = false;
            den.fill(dz_accum);
            den_initialized = true;
        }

        if ov_idx == 0 {
            for ct in 0..nt {
                num[ct] = dz_ov * z_num[ct];
            }
        } else {
            for ct in 0..nt {
                num[ct] += dz_ov * z_num[ct];
            }
        }

        if fast_mode {
            dz_accum += dz_ov;
        } else {
            if !den_initialized {
                den.fill(0.0);
                den_initialized = true;
            }
            if row_valid && table.full_coverage {
                for d in den.iter_mut() {
                    *d += dz_ov;
                }
            } else {
                for ct in 0..nt {
                    den[ct] += dz_ov * z_den[ct];
                }
            }
        }
    }

    if fast_mode {
        let inv_dz = 1.0 / dz_accum;
        if row.tgt_lon_reversed {
            for ct in 0..nt {
                out_row[nt - 1 - ct] = T::from_f64(num[ct] * inv_dz);
            }
        } else {
            for ct in 0..nt {
                out_row[ct] = T::from_f64(num[ct] * inv_dz);
            }
        }
    } else if row.tgt_lon_reversed {
        for ct in 0..nt {
            let d = den[ct];
            out_row[nt - 1 - ct] = if d > 0.0 {
                T::from_f64(num[ct] / d)
            } else {
                T::from_f64(f64::NAN)
            };
        }
    } else {
        for ct in 0..nt {
            let d = den[ct];
            out_row[ct] = if d > 0.0 {
                T::from_f64(num[ct] / d)
            } else {
                T::from_f64(f64::NAN)
            };
        }
    }
    all_rows_valid
}

#[inline]
pub(crate) fn sep_cell_valid_val<T: FullposFloat>(
    s_row: &[T],
    m_row: Option<&[bool]>,
    col: usize,
) -> (bool, f64) {
    if m_row.is_some_and(|m| !m[col]) {
        return (false, f64::NAN);
    }
    let v = s_row[col].to_f64();
    if v.is_finite() {
        (true, v)
    } else {
        (false, f64::NAN)
    }
}

#[cold]
#[inline(never)]
fn eval_separable_target_row_mode_cold<T: FullposFloat>(
    src: &[T],
    src_mask: Option<&[bool]>,
    lon_tables: &[LonOverlapTable],
    row: &SepLatTargetRow,
    out_row: &mut [T],
    scratch: &mut SepRingsScratch,
    missing_mode: MissingValueMode,
) {
    let nt = row.n_tgt_cols;
    let nan = T::from_f64(f64::NAN);
    if row.overlaps.is_empty() || row.dz_cov <= 0.0 {
        out_row.fill(nan);
        return;
    }
    let mscratch = scratch.ensure_mode(nt);
    match missing_mode {
        MissingValueMode::Heaviest => {
            mscratch.best_w[..nt].fill(f64::NEG_INFINITY);
            mscratch.best_val[..nt].fill(f64::NAN);
            for &(_, s_off, s_n, dz_ov, tab_idx) in &row.overlaps {
                if dz_ov <= 0.0 {
                    continue;
                }
                let s_row = &src[s_off..s_off + s_n];
                let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
                match &lon_tables[tab_idx as usize].kind {
                    LonTableKind::Identity => {
                        for ct in 0..nt {
                            if mscratch.best_w[ct] < dz_ov {
                                mscratch.best_w[ct] = dz_ov;
                                mscratch.best_val[ct] = sep_cell_valid_val(s_row, m_row, ct).1;
                            }
                        }
                    }
                    LonTableKind::TwoTap { c0, c1, w0, w1 } => {
                        for ct in 0..nt {
                            let wt0 = dz_ov * w0[ct];
                            if w0[ct] > 0.0 && mscratch.best_w[ct] < wt0 {
                                mscratch.best_w[ct] = wt0;
                                mscratch.best_val[ct] =
                                    sep_cell_valid_val(s_row, m_row, c0[ct] as usize).1;
                            }
                            if w1[ct] > 0.0 {
                                let wt1 = dz_ov * w1[ct];
                                if mscratch.best_w[ct] < wt1 {
                                    mscratch.best_w[ct] = wt1;
                                    mscratch.best_val[ct] =
                                        sep_cell_valid_val(s_row, m_row, c1[ct] as usize).1;
                                }
                            }
                        }
                    }
                    LonTableKind::Csr {
                        col_ptr,
                        src_col,
                        w_lon,
                        ..
                    } => {
                        for ct in 0..nt {
                            let start = col_ptr[ct] as usize;
                            let end = col_ptr[ct + 1] as usize;
                            for k in start..end {
                                if w_lon[k] > 0.0 {
                                    let wt = dz_ov * w_lon[k];
                                    if mscratch.best_w[ct] < wt {
                                        mscratch.best_w[ct] = wt;
                                        mscratch.best_val[ct] =
                                            sep_cell_valid_val(s_row, m_row, src_col[k] as usize).1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if row.tgt_lon_reversed {
                for ct in 0..nt {
                    out_row[nt - 1 - ct] = T::from_f64(mscratch.best_val[ct]);
                }
            } else {
                for ct in 0..nt {
                    out_row[ct] = T::from_f64(mscratch.best_val[ct]);
                }
            }
        }
        MissingValueMode::MissingIfAny => {
            mscratch.flags[..nt].fill(0);
            for &(_, s_off, s_n, dz_ov, tab_idx) in &row.overlaps {
                if dz_ov <= 0.0 {
                    continue;
                }
                let s_row = &src[s_off..s_off + s_n];
                let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
                if m_row.is_none() && s_row.iter().all(|v| v.is_finite()) {
                    continue;
                }
                match &lon_tables[tab_idx as usize].kind {
                    LonTableKind::Identity => {
                        for (ct, flag) in mscratch.flags[..nt].iter_mut().enumerate() {
                            if !sep_cell_valid_val(s_row, m_row, ct).0 {
                                *flag = 1;
                            }
                        }
                    }
                    LonTableKind::TwoTap { c0, c1, w0, w1 } => {
                        for ct in 0..nt {
                            if (w0[ct] > 0.0
                                && !sep_cell_valid_val(s_row, m_row, c0[ct] as usize).0)
                                || (w1[ct] > 0.0
                                    && !sep_cell_valid_val(s_row, m_row, c1[ct] as usize).0)
                            {
                                mscratch.flags[ct] = 1;
                            }
                        }
                    }
                    LonTableKind::Csr {
                        col_ptr,
                        src_col,
                        w_lon,
                        ..
                    } => {
                        for ct in 0..nt {
                            let start = col_ptr[ct] as usize;
                            let end = col_ptr[ct + 1] as usize;
                            for k in start..end {
                                if w_lon[k] > 0.0
                                    && !sep_cell_valid_val(s_row, m_row, src_col[k] as usize).0
                                {
                                    mscratch.flags[ct] = 1;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if row.tgt_lon_reversed {
                for ct in 0..nt {
                    if mscratch.flags[ct] != 0 {
                        out_row[nt - 1 - ct] = nan;
                    }
                }
            } else {
                for ct in 0..nt {
                    if mscratch.flags[ct] != 0 {
                        out_row[ct] = nan;
                    }
                }
            }
        }
        MissingValueMode::MissingIfHeaviest => {
            mscratch.best_w[..nt].fill(f64::NEG_INFINITY);
            mscratch.flags[..nt].fill(0);
            for &(_, s_off, s_n, dz_ov, tab_idx) in &row.overlaps {
                if dz_ov <= 0.0 {
                    continue;
                }
                let s_row = &src[s_off..s_off + s_n];
                let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
                match &lon_tables[tab_idx as usize].kind {
                    LonTableKind::Identity => {
                        for ct in 0..nt {
                            if mscratch.best_w[ct] < dz_ov {
                                mscratch.best_w[ct] = dz_ov;
                                mscratch.flags[ct] =
                                    u8::from(sep_cell_valid_val(s_row, m_row, ct).0);
                            }
                        }
                    }
                    LonTableKind::TwoTap { c0, c1, w0, w1 } => {
                        for ct in 0..nt {
                            let wt0 = dz_ov * w0[ct];
                            if w0[ct] > 0.0 && mscratch.best_w[ct] < wt0 {
                                mscratch.best_w[ct] = wt0;
                                mscratch.flags[ct] =
                                    u8::from(sep_cell_valid_val(s_row, m_row, c0[ct] as usize).0);
                            }
                            if w1[ct] > 0.0 {
                                let wt1 = dz_ov * w1[ct];
                                if mscratch.best_w[ct] < wt1 {
                                    mscratch.best_w[ct] = wt1;
                                    mscratch.flags[ct] = u8::from(
                                        sep_cell_valid_val(s_row, m_row, c1[ct] as usize).0,
                                    );
                                }
                            }
                        }
                    }
                    LonTableKind::Csr {
                        col_ptr,
                        src_col,
                        w_lon,
                        ..
                    } => {
                        for ct in 0..nt {
                            let start = col_ptr[ct] as usize;
                            let end = col_ptr[ct + 1] as usize;
                            for k in start..end {
                                if w_lon[k] > 0.0 {
                                    let wt = dz_ov * w_lon[k];
                                    if mscratch.best_w[ct] < wt {
                                        mscratch.best_w[ct] = wt;
                                        mscratch.flags[ct] = u8::from(
                                            sep_cell_valid_val(s_row, m_row, src_col[k] as usize).0,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if row.tgt_lon_reversed {
                for ct in 0..nt {
                    if mscratch.flags[ct] == 0 {
                        out_row[nt - 1 - ct] = nan;
                    }
                }
            } else {
                for ct in 0..nt {
                    if mscratch.flags[ct] == 0 {
                        out_row[ct] = nan;
                    }
                }
            }
        }
        MissingValueMode::Renormalize | MissingValueMode::MissingIfAll => {}
    }
}

#[inline]
fn eval_separable_target_row_with_mode<T: FullposFloat>(
    src: &[T],
    src_mask: Option<&[bool]>,
    lon_tables: &[LonOverlapTable],
    row: &SepLatTargetRow,
    out_row: &mut [T],
    scratch: &mut SepRingsScratch,
    missing_mode: MissingValueMode,
) {
    if missing_mode == MissingValueMode::Heaviest {
        eval_separable_target_row_mode_cold(
            src,
            src_mask,
            lon_tables,
            row,
            out_row,
            scratch,
            missing_mode,
        );
        return;
    }
    let all_valid = eval_separable_target_row(src, src_mask, lon_tables, row, out_row, scratch);
    if !missing_mode.is_renormalize() && !all_valid {
        eval_separable_target_row_mode_cold(
            src,
            src_mask,
            lon_tables,
            row,
            out_row,
            scratch,
            missing_mode,
        );
    }
}

#[inline]
fn apply_separable_seq_with_scratch<T: FullposFloat>(
    rows: &[SepLatTargetRow],
    lon_tables: &[LonOverlapTable],
    src: &[T],
    src_mask: Option<&[bool]>,
    out: &mut [T],
    scratch: &mut SepRingsScratch,
    missing_mode: MissingValueMode,
) {
    scratch.reset_for_field();
    if missing_mode.is_renormalize() {
        for row in rows {
            let out_row = &mut out[row.tgt_user_off..row.tgt_user_off + row.n_tgt_cols];
            let _ = eval_separable_target_row(src, src_mask, lon_tables, row, out_row, scratch);
        }
    } else {
        for row in rows {
            let out_row = &mut out[row.tgt_user_off..row.tgt_user_off + row.n_tgt_cols];
            eval_separable_target_row_with_mode(
                src,
                src_mask,
                lon_tables,
                row,
                out_row,
                scratch,
                missing_mode,
            );
        }
    }
}

/// Strictly `O(1)`-RAM hoisted HEALPix power-of-2 quadtree kernel (`SameNside`, `Coarsen`, `Refine`).
fn apply_healpix_quadtree_into<T: FullposFloat>(
    mode: &QuadtreeMode,
    src: &[T],
    src_mask: Option<&[bool]>,
    out: &mut [T],
    missing_mode: MissingValueMode,
    parallelize_inner: bool,
) {
    match mode {
        QuadtreeMode::SameNside {
            src: s_hp,
            tgt: t_hp,
        } => {
            let par = parallelize_inner && should_parallelize(t_hp.npoints);
            match (s_hp.order, t_hp.order, src_mask) {
                (HealpixOrder::Ring, HealpixOrder::Ring, None)
                | (HealpixOrder::Nested, HealpixOrder::Nested, None) => {
                    out.copy_from_slice(src);
                }
                (HealpixOrder::Ring, HealpixOrder::Ring, Some(mask))
                | (HealpixOrder::Nested, HealpixOrder::Nested, Some(mask)) => {
                    let nan = T::from_f64(f64::NAN);
                    if par {
                        out.par_chunks_mut(TARGET_TILE_SIZE)
                            .zip(src.par_chunks(TARGET_TILE_SIZE))
                            .zip(mask.par_chunks(TARGET_TILE_SIZE))
                            .for_each(|((o_c, s_c), m_c)| {
                                for ((o, &s), &m) in o_c.iter_mut().zip(s_c).zip(m_c) {
                                    *o = if m { s } else { nan };
                                }
                            });
                    } else {
                        for ((o, &s), &m) in out.iter_mut().zip(src).zip(mask) {
                            *o = if m { s } else { nan };
                        }
                    }
                }
                (HealpixOrder::Ring, HealpixOrder::Nested, None) => {
                    if par {
                        out.par_chunks_mut(TARGET_TILE_SIZE).enumerate().for_each(
                            |(c_idx, chunk)| {
                                let base = c_idx * TARGET_TILE_SIZE;
                                for (k, dst) in chunk.iter_mut().enumerate() {
                                    *dst = src[s_hp.nest_to_ring(base + k)];
                                }
                            },
                        );
                    } else {
                        for (t_nest, dst) in out.iter_mut().enumerate() {
                            *dst = src[s_hp.nest_to_ring(t_nest)];
                        }
                    }
                }
                (HealpixOrder::Ring, HealpixOrder::Nested, Some(mask)) => {
                    let nan = T::from_f64(f64::NAN);
                    if par {
                        out.par_chunks_mut(TARGET_TILE_SIZE).enumerate().for_each(
                            |(c_idx, chunk)| {
                                let base = c_idx * TARGET_TILE_SIZE;
                                for (k, dst) in chunk.iter_mut().enumerate() {
                                    let s_idx = s_hp.nest_to_ring(base + k);
                                    *dst = if mask[s_idx] { src[s_idx] } else { nan };
                                }
                            },
                        );
                    } else {
                        for (t_nest, dst) in out.iter_mut().enumerate() {
                            let s_idx = s_hp.nest_to_ring(t_nest);
                            *dst = if mask[s_idx] { src[s_idx] } else { nan };
                        }
                    }
                }
                (HealpixOrder::Nested, HealpixOrder::Ring, None) => {
                    let k_shift = s_hp.nside.trailing_zeros();
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, ix, iy| {
                            row_out[k_lon] = src[hp_fij_to_nest(f, ix, iy, k_shift)];
                        });
                    });
                }
                (HealpixOrder::Nested, HealpixOrder::Ring, Some(mask)) => {
                    let k_shift = s_hp.nside.trailing_zeros();
                    let nan = T::from_f64(f64::NAN);
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, ix, iy| {
                            let s_idx = hp_fij_to_nest(f, ix, iy, k_shift);
                            row_out[k_lon] = if mask[s_idx] { src[s_idx] } else { nan };
                        });
                    });
                }
            }
        }
        QuadtreeMode::Coarsen {
            src: s_hp,
            tgt: t_hp,
            shift,
        } => {
            let shift = *shift;
            let lr = shift / 2;
            let ratio = 1_usize << lr;
            let n_children = 1_usize << shift;
            let inv_children = 1.0 / (n_children as f64);
            let par = parallelize_inner && should_parallelize(t_hp.npoints);

            if missing_mode == MissingValueMode::Heaviest {
                eval_healpix_coarsen_heaviest(*s_hp, *t_hp, shift, src, src_mask, out, par);
                return;
            }

            let mean_slice_unmasked = |chunk: &[T]| -> T {
                let mut sum = 0.0_f64;
                for &v in chunk {
                    sum += v.to_f64();
                }
                if sum.is_finite() {
                    return T::from_f64(sum * inv_children);
                }
                if missing_mode == MissingValueMode::MissingIfAny
                    || (missing_mode == MissingValueMode::MissingIfHeaviest
                        && !chunk[0].to_f64().is_finite())
                {
                    return T::from_f64(f64::NAN);
                }
                let mut s_val = 0.0_f64;
                let mut cnt = 0_usize;
                for &v in chunk {
                    let vf = v.to_f64();
                    if vf.is_finite() {
                        s_val += vf;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    T::from_f64(s_val / (cnt as f64))
                } else {
                    T::from_f64(f64::NAN)
                }
            };

            let mean_slice_masked = |chunk: &[T], m_chunk: &[bool]| -> T {
                if missing_mode == MissingValueMode::MissingIfHeaviest
                    && (!m_chunk[0] || !chunk[0].to_f64().is_finite())
                {
                    return T::from_f64(f64::NAN);
                }
                let mut s_val = 0.0_f64;
                let mut cnt = 0_usize;
                for (&v, &m) in chunk.iter().zip(m_chunk.iter()) {
                    if !m {
                        if missing_mode == MissingValueMode::MissingIfAny {
                            return T::from_f64(f64::NAN);
                        }
                        continue;
                    }
                    let vf = v.to_f64();
                    if vf.is_finite() {
                        s_val += vf;
                        cnt += 1;
                    } else if missing_mode == MissingValueMode::MissingIfAny {
                        return T::from_f64(f64::NAN);
                    }
                }
                if cnt > 0 {
                    T::from_f64(s_val / (cnt as f64))
                } else {
                    T::from_f64(f64::NAN)
                }
            };

            let mean_ring_block_unmasked = |f: usize, tx: usize, ty: usize| -> T {
                let sx0 = tx << lr;
                let sy0 = ty << lr;
                let mut sum = 0.0_f64;
                for sy in sy0..sy0 + ratio {
                    for sx in sx0..sx0 + ratio {
                        sum += src[hp_fij_to_ring(*s_hp, f, sx, sy)].to_f64();
                    }
                }
                if sum.is_finite() {
                    return T::from_f64(sum * inv_children);
                }
                if missing_mode == MissingValueMode::MissingIfAny {
                    return T::from_f64(f64::NAN);
                }
                let mut s_val = 0.0_f64;
                let mut cnt = 0_usize;
                let mut min_s = usize::MAX;
                for sy in sy0..sy0 + ratio {
                    for sx in sx0..sx0 + ratio {
                        let s_idx = hp_fij_to_ring(*s_hp, f, sx, sy);
                        min_s = min_s.min(s_idx);
                        let vf = src[s_idx].to_f64();
                        if vf.is_finite() {
                            s_val += vf;
                            cnt += 1;
                        }
                    }
                }
                if missing_mode == MissingValueMode::MissingIfHeaviest
                    && !src[min_s].to_f64().is_finite()
                {
                    return T::from_f64(f64::NAN);
                }
                if cnt > 0 {
                    T::from_f64(s_val / (cnt as f64))
                } else {
                    T::from_f64(f64::NAN)
                }
            };

            let mean_ring_block_masked = |mask: &[bool], f: usize, tx: usize, ty: usize| -> T {
                let sx0 = tx << lr;
                let sy0 = ty << lr;
                let mut s_val = 0.0_f64;
                let mut cnt = 0_usize;
                let mut min_s = usize::MAX;
                for sy in sy0..sy0 + ratio {
                    for sx in sx0..sx0 + ratio {
                        let s_idx = hp_fij_to_ring(*s_hp, f, sx, sy);
                        min_s = min_s.min(s_idx);
                        if !mask[s_idx] {
                            if missing_mode == MissingValueMode::MissingIfAny {
                                return T::from_f64(f64::NAN);
                            }
                            continue;
                        }
                        let vf = src[s_idx].to_f64();
                        if vf.is_finite() {
                            s_val += vf;
                            cnt += 1;
                        } else if missing_mode == MissingValueMode::MissingIfAny {
                            return T::from_f64(f64::NAN);
                        }
                    }
                }
                if missing_mode == MissingValueMode::MissingIfHeaviest
                    && (!mask[min_s] || !src[min_s].to_f64().is_finite())
                {
                    return T::from_f64(f64::NAN);
                }
                if cnt > 0 {
                    T::from_f64(s_val / (cnt as f64))
                } else {
                    T::from_f64(f64::NAN)
                }
            };

            match (s_hp.order, t_hp.order, src_mask) {
                (HealpixOrder::Nested, HealpixOrder::Nested, None) => {
                    if par {
                        let s_tile = TARGET_TILE_SIZE * n_children;
                        out.par_chunks_mut(TARGET_TILE_SIZE)
                            .zip(src.par_chunks(s_tile))
                            .for_each(|(o_c, s_c)| {
                                for (dst, ch) in o_c.iter_mut().zip(s_c.chunks_exact(n_children)) {
                                    *dst = mean_slice_unmasked(ch);
                                }
                            });
                    } else {
                        for (dst, ch) in out.iter_mut().zip(src.chunks_exact(n_children)) {
                            *dst = mean_slice_unmasked(ch);
                        }
                    }
                }
                (HealpixOrder::Nested, HealpixOrder::Nested, Some(mask)) => {
                    if par {
                        let s_tile = TARGET_TILE_SIZE * n_children;
                        out.par_chunks_mut(TARGET_TILE_SIZE)
                            .zip(src.par_chunks(s_tile))
                            .zip(mask.par_chunks(s_tile))
                            .for_each(|((o_c, s_c), m_c)| {
                                for ((dst, ch), mch) in o_c
                                    .iter_mut()
                                    .zip(s_c.chunks_exact(n_children))
                                    .zip(m_c.chunks_exact(n_children))
                                {
                                    *dst = mean_slice_masked(ch, mch);
                                }
                            });
                    } else {
                        for ((dst, ch), mch) in out
                            .iter_mut()
                            .zip(src.chunks_exact(n_children))
                            .zip(mask.chunks_exact(n_children))
                        {
                            *dst = mean_slice_masked(ch, mch);
                        }
                    }
                }
                (HealpixOrder::Ring, HealpixOrder::Ring, None) => {
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            row_out[k_lon] = mean_ring_block_unmasked(f, tx, ty);
                        });
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Ring, Some(mask)) => {
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            row_out[k_lon] = mean_ring_block_masked(mask, f, tx, ty);
                        });
                    });
                }
                (HealpixOrder::Nested, HealpixOrder::Ring, None) => {
                    let t_k = t_hp.nside.trailing_zeros();
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let p_nest = hp_fij_to_nest(f, tx, ty, t_k);
                            let c0 = p_nest << shift;
                            row_out[k_lon] = mean_slice_unmasked(&src[c0..c0 + n_children]);
                        });
                    });
                }
                (HealpixOrder::Nested, HealpixOrder::Ring, Some(mask)) => {
                    let t_k = t_hp.nside.trailing_zeros();
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let p_nest = hp_fij_to_nest(f, tx, ty, t_k);
                            let c0 = p_nest << shift;
                            row_out[k_lon] = mean_slice_masked(
                                &src[c0..c0 + n_children],
                                &mask[c0..c0 + n_children],
                            );
                        });
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Nested, None) => {
                    let t_k = t_hp.nside.trailing_zeros();
                    if par {
                        out.par_chunks_mut(TARGET_TILE_SIZE).enumerate().for_each(
                            |(c_idx, chunk)| {
                                let base = c_idx * TARGET_TILE_SIZE;
                                for (k, dst) in chunk.iter_mut().enumerate() {
                                    let (f, tx, ty) = hp_nest_to_fij(base + k, t_k);
                                    *dst = mean_ring_block_unmasked(f, tx, ty);
                                }
                            },
                        );
                    } else {
                        for (p_nest, dst) in out.iter_mut().enumerate() {
                            let (f, tx, ty) = hp_nest_to_fij(p_nest, t_k);
                            *dst = mean_ring_block_unmasked(f, tx, ty);
                        }
                    }
                }
                (HealpixOrder::Ring, HealpixOrder::Nested, Some(mask)) => {
                    let t_k = t_hp.nside.trailing_zeros();
                    if par {
                        out.par_chunks_mut(TARGET_TILE_SIZE).enumerate().for_each(
                            |(c_idx, chunk)| {
                                let base = c_idx * TARGET_TILE_SIZE;
                                for (k, dst) in chunk.iter_mut().enumerate() {
                                    let (f, tx, ty) = hp_nest_to_fij(base + k, t_k);
                                    *dst = mean_ring_block_masked(mask, f, tx, ty);
                                }
                            },
                        );
                    } else {
                        for (p_nest, dst) in out.iter_mut().enumerate() {
                            let (f, tx, ty) = hp_nest_to_fij(p_nest, t_k);
                            *dst = mean_ring_block_masked(mask, f, tx, ty);
                        }
                    }
                }
            }
        }
        QuadtreeMode::Refine {
            src: s_hp,
            tgt: t_hp,
            shift,
        } => {
            let shift = *shift;
            let lr = shift / 2;
            let n_children = 1_usize << shift;
            let par = parallelize_inner && should_parallelize(t_hp.npoints);
            let nan = T::from_f64(f64::NAN);

            match (s_hp.order, t_hp.order, src_mask) {
                (HealpixOrder::Nested, HealpixOrder::Nested, None) => {
                    if par {
                        let o_tile = TARGET_TILE_SIZE * n_children;
                        out.par_chunks_mut(o_tile)
                            .zip(src.par_chunks(TARGET_TILE_SIZE))
                            .for_each(|(o_c, s_c)| {
                                for (ch, &v) in o_c.chunks_exact_mut(n_children).zip(s_c.iter()) {
                                    ch.fill(v);
                                }
                            });
                    } else {
                        for (ch, &v) in out.chunks_exact_mut(n_children).zip(src.iter()) {
                            ch.fill(v);
                        }
                    }
                }
                (HealpixOrder::Nested, HealpixOrder::Nested, Some(mask)) => {
                    if par {
                        let o_tile = TARGET_TILE_SIZE * n_children;
                        out.par_chunks_mut(o_tile)
                            .zip(src.par_chunks(TARGET_TILE_SIZE))
                            .zip(mask.par_chunks(TARGET_TILE_SIZE))
                            .for_each(|((o_c, s_c), m_c)| {
                                for ((ch, &v), &m) in o_c
                                    .chunks_exact_mut(n_children)
                                    .zip(s_c.iter())
                                    .zip(m_c.iter())
                                {
                                    ch.fill(if m { v } else { nan });
                                }
                            });
                    } else {
                        for ((ch, &v), &m) in out
                            .chunks_exact_mut(n_children)
                            .zip(src.iter())
                            .zip(mask.iter())
                        {
                            ch.fill(if m { v } else { nan });
                        }
                    }
                }
                (HealpixOrder::Ring, HealpixOrder::Ring, None) => {
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            row_out[k_lon] = src[hp_fij_to_ring(*s_hp, f, tx >> lr, ty >> lr)];
                        });
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Ring, Some(mask)) => {
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let s_idx = hp_fij_to_ring(*s_hp, f, tx >> lr, ty >> lr);
                            row_out[k_lon] = if mask[s_idx] { src[s_idx] } else { nan };
                        });
                    });
                }
                (HealpixOrder::Nested, HealpixOrder::Ring, None) => {
                    let s_k = s_hp.nside.trailing_zeros();
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let p_nest = hp_fij_to_nest(f, tx >> lr, ty >> lr, s_k);
                            row_out[k_lon] = src[p_nest];
                        });
                    });
                }
                (HealpixOrder::Nested, HealpixOrder::Ring, Some(mask)) => {
                    let s_k = s_hp.nside.trailing_zeros();
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let p_nest = hp_fij_to_nest(f, tx >> lr, ty >> lr, s_k);
                            row_out[k_lon] = if mask[p_nest] { src[p_nest] } else { nan };
                        });
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Nested, None) => {
                    if par {
                        let o_tile = TARGET_TILE_SIZE * n_children;
                        out.par_chunks_mut(o_tile)
                            .enumerate()
                            .for_each(|(c_idx, o_c)| {
                                let base_p = c_idx * TARGET_TILE_SIZE;
                                for (k, ch) in o_c.chunks_exact_mut(n_children).enumerate() {
                                    ch.fill(src[s_hp.nest_to_ring(base_p + k)]);
                                }
                            });
                    } else {
                        for (p_nest, ch) in out.chunks_exact_mut(n_children).enumerate() {
                            ch.fill(src[s_hp.nest_to_ring(p_nest)]);
                        }
                    }
                }
                (HealpixOrder::Ring, HealpixOrder::Nested, Some(mask)) => {
                    if par {
                        let o_tile = TARGET_TILE_SIZE * n_children;
                        out.par_chunks_mut(o_tile)
                            .enumerate()
                            .for_each(|(c_idx, o_c)| {
                                let base_p = c_idx * TARGET_TILE_SIZE;
                                for (k, ch) in o_c.chunks_exact_mut(n_children).enumerate() {
                                    let s_idx = s_hp.nest_to_ring(base_p + k);
                                    ch.fill(if mask[s_idx] { src[s_idx] } else { nan });
                                }
                            });
                    } else {
                        for (p_nest, ch) in out.chunks_exact_mut(n_children).enumerate() {
                            let s_idx = s_hp.nest_to_ring(p_nest);
                            ch.fill(if mask[s_idx] { src[s_idx] } else { nan });
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// ConservativePlan + Execution + Bounded LRU Cache
// ============================================================================

#[derive(Debug, Clone)]
pub(crate) enum QuadtreeMode {
    SameNside {
        src: HealpixGridSpec,
        tgt: HealpixGridSpec,
    },
    Coarsen {
        src: HealpixGridSpec,
        tgt: HealpixGridSpec,
        shift: u32,
    },
    Refine {
        src: HealpixGridSpec,
        tgt: HealpixGridSpec,
        shift: u32,
    },
}

#[derive(Debug, Clone)]
pub(crate) enum ConservativeKernel {
    /// Fast Path A: Separable `O(N)` `LatLonRings <-> LatLonRings` with rolling zonal cache.
    SeparableRings {
        rows: Vec<SepLatTargetRow>,
        lon_tables: Vec<LonOverlapTable>,
        max_tgt_cols: usize,
        is_regular_tgt: bool,
        tgt_nlon: usize,
    },
    /// Fast Path B: Zero-matrix `O(1)`-RAM exact MIR `HEALPixMethod` power-of-2 quadtree.
    HealpixQuadtree(QuadtreeMode),
    /// General Path C: Compact `u32` CSR (`H <-> LatLonRings` & arbitrary non-power-of-2 `H <-> H`).
    SparseCsr {
        row_ptr: Vec<usize>,
        col_idx: Vec<u32>,
        weights: Vec<f64>,
    },
}

/// Reusable first-order area-weighted conservative regridding plan (ECMWF `MIR` `gridbox` / `HEALPixMethod`).
#[derive(Debug, Clone)]
pub struct ConservativePlan {
    /// Number of source grid cells.
    pub n_src: usize,
    /// Number of target grid cells.
    pub n_tgt: usize,
    pub(crate) kernel: ConservativeKernel,
}

impl ConservativePlan {
    /// Build a [`ConservativePlan`] between any pair of [`ConservativeGrid`]s.
    pub fn build(src: &ConservativeGrid, tgt: &ConservativeGrid) -> Result<Self> {
        let n_src = src.npoints();
        let n_tgt = tgt.npoints();
        if n_src > u32::MAX as usize || n_tgt > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "ConservativeGrid exceeds u32::MAX cells".to_string(),
            ));
        }

        let kernel = match (src, tgt) {
            // Fast Path B: HEALPix <-> HEALPix power-of-2 quadtree or same-nside
            (ConservativeGrid::Healpix(s_hp), ConservativeGrid::Healpix(t_hp)) => {
                if s_hp.nside == t_hp.nside
                    && (s_hp.order == t_hp.order || s_hp.nside.is_power_of_two())
                {
                    ConservativeKernel::HealpixQuadtree(QuadtreeMode::SameNside {
                        src: *s_hp,
                        tgt: *t_hp,
                    })
                } else if s_hp.nside.is_power_of_two() && t_hp.nside.is_power_of_two() {
                    if s_hp.nside > t_hp.nside {
                        let ratio = s_hp.nside / t_hp.nside;
                        ConservativeKernel::HealpixQuadtree(QuadtreeMode::Coarsen {
                            src: *s_hp,
                            tgt: *t_hp,
                            shift: 2 * ratio.trailing_zeros(),
                        })
                    } else {
                        let ratio = t_hp.nside / s_hp.nside;
                        ConservativeKernel::HealpixQuadtree(QuadtreeMode::Refine {
                            src: *s_hp,
                            tgt: *t_hp,
                            shift: 2 * ratio.trailing_zeros(),
                        })
                    }
                } else {
                    let (row_ptr, col_idx, weights) = build_general_hp_to_hp_csr(*s_hp, *t_hp);
                    ConservativeKernel::SparseCsr {
                        row_ptr,
                        col_idx,
                        weights,
                    }
                }
            }
            // General Path C: HEALPix -> LatLonRings
            (ConservativeGrid::Healpix(s_hp), tgt_other) => {
                let t_desc = RingGridDesc::from_conservative_grid(tgt_other)?;
                let triplets = compute_healpix_ring_overlaps(*s_hp, &t_desc, false);
                let (row_ptr, col_idx, mut weights) = triplets_to_csr(t_desc.npoints, triplets);
                let a_tgt = t_desc.cell_areas_user_order();
                finalize_csr_weights(
                    s_hp.npoints,
                    t_desc.npoints,
                    &row_ptr,
                    &col_idx,
                    &mut weights,
                    AreaSpec::Uniform(s_hp.pixel_area_sr()),
                    AreaSpec::PerCell(&a_tgt),
                    t_desc.is_global,
                );
                ConservativeKernel::SparseCsr {
                    row_ptr,
                    col_idx,
                    weights,
                }
            }
            // General Path C: LatLonRings -> HEALPix
            (src_other, ConservativeGrid::Healpix(t_hp)) => {
                let s_desc = RingGridDesc::from_conservative_grid(src_other)?;
                let triplets = compute_healpix_ring_overlaps(*t_hp, &s_desc, true);
                let (row_ptr, col_idx, mut weights) = triplets_to_csr(t_hp.npoints, triplets);
                let a_src = s_desc.cell_areas_user_order();
                finalize_csr_weights(
                    s_desc.npoints,
                    t_hp.npoints,
                    &row_ptr,
                    &col_idx,
                    &mut weights,
                    AreaSpec::PerCell(&a_src),
                    AreaSpec::Uniform(t_hp.pixel_area_sr()),
                    s_desc.is_global,
                );
                ConservativeKernel::SparseCsr {
                    row_ptr,
                    col_idx,
                    weights,
                }
            }
            // Fast Path A: LatLonRings <-> LatLonRings separable O(N) engine
            (src_other, tgt_other) => {
                let s_desc = RingGridDesc::from_conservative_grid(src_other)?;
                let t_desc = RingGridDesc::from_conservative_grid(tgt_other)?;
                Self::build_separable_rings(&s_desc, &t_desc)
            }
        };

        Ok(Self {
            n_src,
            n_tgt,
            kernel,
        })
    }

    fn build_separable_rings(s_desc: &RingGridDesc, t_desc: &RingGridDesc) -> ConservativeKernel {
        let mut lon_map: HashMap<(usize, usize), u32> = HashMap::new();
        let mut lon_pairs: Vec<(usize, usize)> = Vec::new();
        let mut rows = Vec::with_capacity(t_desc.nlat);

        let tgt_lon_reversed = matches!(
            t_desc.lon_spec,
            RingLonSpec::Explicit {
                lon_reversed: true,
                ..
            }
        );

        // Two-pointer sweep over descending `z` bands: `O(nlat_s + nlat_t)`!
        let mut rs_cursor = 0_usize;
        for rt in 0..t_desc.nlat {
            let t_zh = t_desc.z_hi[rt];
            let t_zl = t_desc.z_lo[rt];
            while rs_cursor < s_desc.nlat && s_desc.z_lo[rs_cursor] >= t_zh {
                rs_cursor += 1;
            }
            let mut overlaps = Vec::with_capacity(4);
            let mut dz_cov = 0.0_f64;
            let mut rs = rs_cursor;
            while rs < s_desc.nlat {
                let s_zh = s_desc.z_hi[rs];
                let s_zl = s_desc.z_lo[rs];
                if s_zh <= t_zl {
                    break;
                }
                let dz_ov = s_zh.min(t_zh) - s_zl.max(t_zl);
                if dz_ov > 1.0e-15 {
                    let ns = s_desc.nloen[rs];
                    let nt = t_desc.nloen[rt];
                    let tab_idx = if let Some(&idx) = lon_map.get(&(ns, nt)) {
                        idx
                    } else {
                        let idx = lon_pairs.len() as u32;
                        lon_map.insert((ns, nt), idx);
                        lon_pairs.push((rs, rt));
                        idx
                    };
                    overlaps.push((rs, s_desc.user_row_offsets[rs], ns, dz_ov, tab_idx));
                    dz_cov += dz_ov;
                }
                rs += 1;
            }
            rows.push(SepLatTargetRow {
                tgt_user_off: t_desc.user_row_offsets[rt],
                n_tgt_cols: t_desc.nloen[rt],
                tgt_lon_reversed,
                overlaps,
                dz_cov,
                all_tables_full_cov: true,
            });
        }

        let lon_tables: Vec<LonOverlapTable> = if should_parallelize(lon_pairs.len() * 256) {
            lon_pairs
                .par_iter()
                .map(|&(rs, rt)| build_lon_overlap_table(s_desc, rs, t_desc, rt))
                .collect()
        } else {
            lon_pairs
                .iter()
                .map(|&(rs, rt)| build_lon_overlap_table(s_desc, rs, t_desc, rt))
                .collect()
        };

        for row in &mut rows {
            row.all_tables_full_cov = !row.overlaps.is_empty()
                && row
                    .overlaps
                    .iter()
                    .all(|&(_, _, _, _, ti)| lon_tables[ti as usize].full_coverage);
        }

        let max_tgt_cols = t_desc.nloen.iter().copied().max().unwrap_or(0);
        let first_n = t_desc.nloen.first().copied().unwrap_or(0);
        let is_regular_tgt = t_desc.nloen.iter().all(|&n| n == first_n);
        ConservativeKernel::SeparableRings {
            rows,
            lon_tables,
            max_tgt_cols,
            is_regular_tgt,
            tgt_nlon: first_n,
        }
    }

    /// Return which specialized internal engine is used (`"separable_rings"`, `"healpix_quadtree"`, or `"sparse_csr"`).
    pub fn engine_name(&self) -> &'static str {
        match self.kernel {
            ConservativeKernel::SeparableRings { .. } => "separable_rings",
            ConservativeKernel::HealpixQuadtree(_) => "healpix_quadtree",
            ConservativeKernel::SparseCsr { .. } => "sparse_csr",
        }
    }

    /// Borrow the underlying CSR `(row_ptr, col_idx, weights)` directly when this plan uses
    /// [`ConservativeKernel::SparseCsr`], avoiding any materialization copy.
    #[inline]
    pub(crate) fn sparse_csr(&self) -> Option<(&[usize], &[u32], &[f64])> {
        match &self.kernel {
            ConservativeKernel::SparseCsr {
                row_ptr,
                col_idx,
                weights,
            } => Some((row_ptr, col_idx, weights)),
            _ => None,
        }
    }

    fn apply_field_into<T: FullposFloat>(
        &self,
        src: &[T],
        src_mask: Option<&[bool]>,
        out: &mut [T],
        missing_mode: MissingValueMode,
        parallelize_inner: bool,
    ) {
        debug_assert_eq!(src.len(), self.n_src);
        debug_assert_eq!(out.len(), self.n_tgt);
        if self.n_tgt == 0 {
            return;
        }

        match &self.kernel {
            ConservativeKernel::SeparableRings {
                rows,
                lon_tables,
                max_tgt_cols,
                is_regular_tgt,
                tgt_nlon,
            } => {
                let par_strips = parallelize_inner
                    && should_parallelize(self.n_tgt)
                    && rows.len() > CONSERVATIVE_STRIP_ROWS;

                // Determine whether user rows are ascending (`rows[0].tgt_user_off > rows[last].tgt_user_off`)
                let rows_in_user_order =
                    rows.len() <= 1 || rows[0].tgt_user_off < rows[rows.len() - 1].tgt_user_off;

                if par_strips && *is_regular_tgt && rows_in_user_order {
                    let strip_elems = CONSERVATIVE_STRIP_ROWS * (*tgt_nlon);
                    out.par_chunks_mut(strip_elems).enumerate().for_each_init(
                        || SepRingsScratch::new(*max_tgt_cols),
                        |scratch, (strip_idx, out_strip)| {
                            let base_rt = strip_idx * CONSERVATIVE_STRIP_ROWS;
                            for (ly, out_row) in out_strip.chunks_exact_mut(*tgt_nlon).enumerate() {
                                eval_separable_target_row_with_mode(
                                    src,
                                    src_mask,
                                    lon_tables,
                                    &rows[base_rt + ly],
                                    out_row,
                                    scratch,
                                    missing_mode,
                                );
                            }
                        },
                    );
                } else if par_strips {
                    // Safe disjoint row-slice parallelization for reduced or ascending target grids
                    let mut out_rows_user: Vec<&mut [T]> = Vec::with_capacity(rows.len());
                    if rows_in_user_order {
                        let mut rem = out;
                        for r in rows {
                            let (head, tail) = rem.split_at_mut(r.n_tgt_cols);
                            out_rows_user.push(head);
                            rem = tail;
                        }
                    } else {
                        let mut rem = out;
                        for r in rows.iter().rev() {
                            let (head, tail) = rem.split_at_mut(r.n_tgt_cols);
                            out_rows_user.push(head);
                            rem = tail;
                        }
                        out_rows_user.reverse();
                    }
                    out_rows_user
                        .par_chunks_mut(CONSERVATIVE_STRIP_ROWS)
                        .enumerate()
                        .for_each_init(
                            || SepRingsScratch::new(*max_tgt_cols),
                            |scratch, (strip_idx, slice_chunk)| {
                                let base_rt = strip_idx * CONSERVATIVE_STRIP_ROWS;
                                for (ly, out_row) in slice_chunk.iter_mut().enumerate() {
                                    eval_separable_target_row_with_mode(
                                        src,
                                        src_mask,
                                        lon_tables,
                                        &rows[base_rt + ly],
                                        out_row,
                                        scratch,
                                        missing_mode,
                                    );
                                }
                            },
                        );
                } else {
                    let mut scratch = SepRingsScratch::new(*max_tgt_cols);
                    apply_separable_seq_with_scratch(
                        rows,
                        lon_tables,
                        src,
                        src_mask,
                        out,
                        &mut scratch,
                        missing_mode,
                    );
                }
            }
            ConservativeKernel::HealpixQuadtree(mode) => {
                apply_healpix_quadtree_into(
                    mode,
                    src,
                    src_mask,
                    out,
                    missing_mode,
                    parallelize_inner,
                );
            }
            ConservativeKernel::SparseCsr {
                row_ptr,
                col_idx,
                weights,
            } => {
                let all_valid = missing_mode != MissingValueMode::Heaviest
                    && src_mask.is_none()
                    && src.iter().all(|v| v.is_finite());
                if !all_valid {
                    eval_sparse_csr_slow(
                        row_ptr,
                        col_idx,
                        weights,
                        src,
                        src_mask,
                        out,
                        self.n_tgt,
                        missing_mode,
                        parallelize_inner,
                    );
                    return;
                }
                let eval_fast = |base: usize, out_slice: &mut [T]| {
                    for (k, dst) in out_slice.iter_mut().enumerate() {
                        let t = base + k;
                        let start = row_ptr[t];
                        let end = row_ptr[t + 1];
                        if start == end {
                            *dst = T::from_f64(f64::NAN);
                            continue;
                        }
                        let mut acc = 0.0_f64;
                        for j in start..end {
                            acc += weights[j] * src[col_idx[j] as usize].to_f64();
                        }
                        *dst = T::from_f64(acc);
                    }
                };
                if parallelize_inner && should_parallelize(self.n_tgt) {
                    out.par_chunks_mut(TARGET_TILE_SIZE)
                        .enumerate()
                        .for_each(|(c_idx, chunk)| eval_fast(c_idx * TARGET_TILE_SIZE, chunk));
                } else {
                    eval_fast(0, out);
                }
            }
        }
    }

    pub(crate) fn new_scratch(&self) -> ConservativePlanScratch {
        match &self.kernel {
            ConservativeKernel::SeparableRings { max_tgt_cols, .. } => {
                ConservativePlanScratch(Some(SepRingsScratch::new(*max_tgt_cols)))
            }
            _ => ConservativePlanScratch(None),
        }
    }

    pub(crate) fn apply_field_into_with_scratch<T: FullposFloat>(
        &self,
        src: &[T],
        src_mask: Option<&[bool]>,
        out: &mut [T],
        missing_mode: MissingValueMode,
        scratch: &mut ConservativePlanScratch,
        parallelize_inner: bool,
    ) {
        if let ConservativeKernel::SeparableRings {
            rows,
            lon_tables,
            max_tgt_cols,
            ..
        } = &self.kernel
        {
            let par_strips = parallelize_inner
                && should_parallelize(self.n_tgt)
                && rows.len() > CONSERVATIVE_STRIP_ROWS;
            if !par_strips {
                let s = scratch
                    .0
                    .get_or_insert_with(|| SepRingsScratch::new(*max_tgt_cols));
                apply_separable_seq_with_scratch(
                    rows,
                    lon_tables,
                    src,
                    src_mask,
                    out,
                    s,
                    missing_mode,
                );
                return;
            }
        }
        self.apply_field_into(src, src_mask, out, missing_mode, parallelize_inner);
    }

    /// Apply conservative regridding to a single field (`len == n_src`) with optional `src_mask`.
    pub fn apply_single<T: FullposFloat>(
        &self,
        values: &[T],
        src_mask: Option<&[bool]>,
    ) -> Result<Vec<T>> {
        self.apply_single_with_mode(values, src_mask, MissingValueMode::Renormalize)
    }

    /// Apply conservative regridding to a single field (`len == n_src`) with optional `src_mask`
    /// and explicit [`MissingValueMode`].
    pub fn apply_single_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        if values.len() != self.n_src {
            return Err(FullposError::dim_mismatch(
                format!("{} source cells", self.n_src),
                format!("{} elements", values.len()),
            ));
        }
        if let Some(m) = src_mask {
            if m.len() != self.n_src {
                return Err(FullposError::dim_mismatch(
                    format!("{} source mask entries", self.n_src),
                    format!("{} mask entries", m.len()),
                ));
            }
        }
        let mut out = vec![T::ZERO; self.n_tgt];
        self.apply_field_into(values, src_mask, &mut out, missing_mode, true);
        Ok(out)
    }

    /// Apply conservative regridding to a C-contiguous field-major batch `(nfields, n_src) -> (nfields, n_tgt)`
    /// with optional shared `(n_src,)` or per-field `(nfields, n_src)` `src_mask`.
    pub fn apply_batch<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
    ) -> Result<Vec<T>> {
        self.apply_batch_with_mode(values, nfields, src_mask, MissingValueMode::Renormalize)
    }

    /// Apply conservative regridding to a C-contiguous field-major batch `(nfields, n_src) -> (nfields, n_tgt)`
    /// with optional `src_mask` and explicit [`MissingValueMode`].
    pub fn apply_batch_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        if nfields == 0 {
            return Err(FullposError::InvalidArgument(
                "nfields must be positive".to_string(),
            ));
        }
        let expected = self.n_src.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("conservative batch size overflows usize".to_string())
        })?;
        if values.len() != expected {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{expected} elements ({nfields} fields x {} cells)",
                    self.n_src
                ),
                format!("{} elements", values.len()),
            ));
        }
        let per_field_mask = match src_mask {
            None => false,
            Some(m) if m.len() == self.n_src => false,
            Some(m) if m.len() == expected => true,
            Some(m) => {
                return Err(FullposError::dim_mismatch(
                    format!("{} or {expected} mask entries", self.n_src),
                    format!("{} mask entries", m.len()),
                ));
            }
        };
        let out_len = self.n_tgt.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("conservative output size overflows usize".to_string())
        })?;
        let mut out = vec![T::ZERO; out_len];
        if self.n_tgt == 0 {
            return Ok(out);
        }

        let n_threads = rayon::current_num_threads();
        if nfields > 1 && should_parallelize(out_len) {
            let par_inner = nfields < n_threads && self.n_tgt >= PAR_WORK_THRESHOLD;
            if !par_inner {
                if let ConservativeKernel::SeparableRings {
                    rows,
                    lon_tables,
                    max_tgt_cols,
                    ..
                } = &self.kernel
                {
                    // Reuse one `SepRingsScratch` per Rayon worker across all fields (0 per-field allocs).
                    out.par_chunks_exact_mut(self.n_tgt)
                        .zip(values.par_chunks_exact(self.n_src))
                        .enumerate()
                        .for_each_init(
                            || SepRingsScratch::new(*max_tgt_cols),
                            |scratch, (f, (out_f, src_f))| {
                                let mask_f = src_mask.map(|m| {
                                    if per_field_mask {
                                        &m[f * self.n_src..(f + 1) * self.n_src]
                                    } else {
                                        m
                                    }
                                });
                                apply_separable_seq_with_scratch(
                                    rows,
                                    lon_tables,
                                    src_f,
                                    mask_f,
                                    out_f,
                                    scratch,
                                    missing_mode,
                                );
                            },
                        );
                    return Ok(out);
                }
            }
            out.par_chunks_exact_mut(self.n_tgt)
                .zip(values.par_chunks_exact(self.n_src))
                .enumerate()
                .for_each(|(f, (out_f, src_f))| {
                    let mask_f = src_mask.map(|m| {
                        if per_field_mask {
                            &m[f * self.n_src..(f + 1) * self.n_src]
                        } else {
                            m
                        }
                    });
                    self.apply_field_into(src_f, mask_f, out_f, missing_mode, par_inner);
                });
        } else if nfields > 1 {
            if let ConservativeKernel::SeparableRings {
                rows,
                lon_tables,
                max_tgt_cols,
                ..
            } = &self.kernel
            {
                let mut scratch = SepRingsScratch::new(*max_tgt_cols);
                for (f, (out_f, src_f)) in out
                    .chunks_exact_mut(self.n_tgt)
                    .zip(values.chunks_exact(self.n_src))
                    .enumerate()
                {
                    let mask_f = src_mask.map(|m| {
                        if per_field_mask {
                            &m[f * self.n_src..(f + 1) * self.n_src]
                        } else {
                            m
                        }
                    });
                    apply_separable_seq_with_scratch(
                        rows,
                        lon_tables,
                        src_f,
                        mask_f,
                        out_f,
                        &mut scratch,
                        missing_mode,
                    );
                }
                return Ok(out);
            }
            for (f, (out_f, src_f)) in out
                .chunks_exact_mut(self.n_tgt)
                .zip(values.chunks_exact(self.n_src))
                .enumerate()
            {
                let mask_f = src_mask.map(|m| {
                    if per_field_mask {
                        &m[f * self.n_src..(f + 1) * self.n_src]
                    } else {
                        m
                    }
                });
                self.apply_field_into(src_f, mask_f, out_f, missing_mode, false);
            }
        } else {
            self.apply_field_into(values, src_mask, &mut out, missing_mode, true);
        }
        Ok(out)
    }
}

#[derive(Debug)]
struct CachedConservativeEntry {
    src_fp: Fingerprint,
    tgt_fp: Fingerprint,
    src_grid: ConservativeGrid,
    tgt_grid: ConservativeGrid,
    last_used: u64,
    plan: Arc<ConservativePlan>,
}

#[derive(Debug, Default)]
struct ConservativeCacheInner {
    clock: u64,
    entries: Vec<CachedConservativeEntry>,
}

/// Thread-safe bounded-LRU cache for [`ConservativePlan`] instances (`MAX_CACHED_PLANS = 8`).
#[derive(Debug, Default)]
pub struct ConservativePlanCache {
    inner: Mutex<ConservativeCacheInner>,
}

impl ConservativePlanCache {
    /// Create an empty bounded LRU conservative plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return current count of cached conservative plans.
    pub fn len(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    /// Return `true` when no plans are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`ConservativePlan`] or build and insert a new one.
    pub fn get_or_build(
        &self,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
    ) -> Result<Arc<ConservativePlan>> {
        let src_fp = src.fingerprint();
        let tgt_fp = tgt.fingerprint();

        if let Ok(mut guard) = self.inner.lock() {
            if let Some(pos) = guard.entries.iter().position(|e| {
                e.src_fp == src_fp
                    && e.tgt_fp == tgt_fp
                    && e.src_grid.exact_eq(src)
                    && e.tgt_grid.exact_eq(tgt)
            }) {
                guard.clock = guard.clock.wrapping_add(1);
                let tick = guard.clock;
                guard.entries[pos].last_used = tick;
                return Ok(Arc::clone(&guard.entries[pos].plan));
            }
        }

        let plan = Arc::new(ConservativePlan::build(src, tgt)?);
        let entry = CachedConservativeEntry {
            src_fp,
            tgt_fp,
            src_grid: src.clone(),
            tgt_grid: tgt.clone(),
            last_used: 0,
            plan: Arc::clone(&plan),
        };

        if let Ok(mut guard) = self.inner.lock() {
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if guard.entries.len() >= MAX_CACHED_PLANS {
                if let Some((evict_idx, _)) = guard
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.last_used)
                {
                    guard.entries.swap_remove(evict_idx);
                }
            }
            let mut entry = entry;
            entry.last_used = tick;
            guard.entries.push(entry);
        }

        Ok(plan)
    }

    /// Evict all cached [`ConservativePlan`] entries.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.entries.clear();
        }
    }
}

static GLOBAL_CONSERVATIVE_CACHE: OnceLock<ConservativePlanCache> = OnceLock::new();

/// Access the process-wide [`ConservativePlanCache`].
pub fn global_conservative_cache() -> &'static ConservativePlanCache {
    GLOBAL_CONSERVATIVE_CACHE.get_or_init(ConservativePlanCache::new)
}

/// Clear all cached conservative regridding plans (also invoked by [`crate::clear_caches`]).
pub fn clear_conservative_caches() {
    if let Some(cache) = GLOBAL_CONSERVATIVE_CACHE.get() {
        cache.clear();
    }
    crate::conservative_2nd::clear_conservative_2nd_caches();
    crate::conservative_fct::clear_conservative_fct_caches();
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_healpix_coarsen_heaviest<T: FullposFloat>(
    s_hp: HealpixGridSpec,
    t_hp: HealpixGridSpec,
    shift: u32,
    src: &[T],
    src_mask: Option<&[bool]>,
    out: &mut [T],
    par: bool,
) {
    let lr = shift / 2;
    let ratio = 1_usize << lr;
    let nan = T::from_f64(f64::NAN);
    let pick_slice = |c0: usize| -> T {
        let v = src[c0];
        if src_mask.is_none_or(|m| m[c0]) && v.to_f64().is_finite() {
            v
        } else {
            nan
        }
    };
    let pick_ring_block = |f: usize, tx: usize, ty: usize| -> T {
        let sx0 = tx << lr;
        let sy0 = ty << lr;
        let mut min_s = usize::MAX;
        for sy in sy0..sy0 + ratio {
            for sx in sx0..sx0 + ratio {
                min_s = min_s.min(hp_fij_to_ring(s_hp, f, sx, sy));
            }
        }
        let v = src[min_s];
        if src_mask.is_none_or(|m| m[min_s]) && v.to_f64().is_finite() {
            v
        } else {
            nan
        }
    };
    match (s_hp.order, t_hp.order) {
        (HealpixOrder::Nested, HealpixOrder::Nested) => {
            if par {
                out.par_chunks_mut(TARGET_TILE_SIZE)
                    .enumerate()
                    .for_each(|(c_idx, chunk)| {
                        let base = c_idx * TARGET_TILE_SIZE;
                        for (k, dst) in chunk.iter_mut().enumerate() {
                            *dst = pick_slice((base + k) << shift);
                        }
                    });
            } else {
                for (t_nest, dst) in out.iter_mut().enumerate() {
                    *dst = pick_slice(t_nest << shift);
                }
            }
        }
        (HealpixOrder::Ring, HealpixOrder::Ring) => {
            apply_hp_target_rings(t_hp, out, par, |j_ring, row_out| {
                for_each_ring_pixel_fij(t_hp, j_ring, |k_lon, f, tx, ty| {
                    row_out[k_lon] = pick_ring_block(f, tx, ty);
                });
            });
        }
        (HealpixOrder::Nested, HealpixOrder::Ring) => {
            let t_k = t_hp.nside.trailing_zeros();
            apply_hp_target_rings(t_hp, out, par, |j_ring, row_out| {
                for_each_ring_pixel_fij(t_hp, j_ring, |k_lon, f, tx, ty| {
                    let p_nest = hp_fij_to_nest(f, tx, ty, t_k);
                    row_out[k_lon] = pick_slice(p_nest << shift);
                });
            });
        }
        (HealpixOrder::Ring, HealpixOrder::Nested) => {
            let t_k = t_hp.nside.trailing_zeros();
            if par {
                out.par_chunks_mut(TARGET_TILE_SIZE)
                    .enumerate()
                    .for_each(|(c_idx, chunk)| {
                        let base = c_idx * TARGET_TILE_SIZE;
                        for (k, dst) in chunk.iter_mut().enumerate() {
                            let (f, tx, ty) = hp_nest_to_fij(base + k, t_k);
                            *dst = pick_ring_block(f, tx, ty);
                        }
                    });
            } else {
                for (p_nest, dst) in out.iter_mut().enumerate() {
                    let (f, tx, ty) = hp_nest_to_fij(p_nest, t_k);
                    *dst = pick_ring_block(f, tx, ty);
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_sparse_csr_slow<T: FullposFloat>(
    row_ptr: &[usize],
    col_idx: &[u32],
    weights: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    out: &mut [T],
    n_tgt: usize,
    missing_mode: MissingValueMode,
    parallelize_inner: bool,
) {
    let eval_range = |base: usize, out_slice: &mut [T]| {
        eval_sparse_csr_range_slow(
            row_ptr,
            col_idx,
            weights,
            src,
            src_mask,
            base,
            out_slice,
            missing_mode,
        );
    };
    if parallelize_inner && should_parallelize(n_tgt) {
        out.par_chunks_mut(TARGET_TILE_SIZE)
            .enumerate()
            .for_each(|(c_idx, chunk)| eval_range(c_idx * TARGET_TILE_SIZE, chunk));
    } else {
        eval_range(0, out);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_sparse_csr_range_slow<T: FullposFloat>(
    row_ptr: &[usize],
    col_idx: &[u32],
    weights: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    base: usize,
    out_slice: &mut [T],
    missing_mode: MissingValueMode,
) {
    let nan = T::from_f64(f64::NAN);
    if missing_mode == MissingValueMode::Heaviest {
        for (k, dst) in out_slice.iter_mut().enumerate() {
            let t = base + k;
            let start = row_ptr[t];
            let end = row_ptr[t + 1];
            *dst = heaviest_weight_index(&weights[start..end]).map_or(nan, |off| {
                let c = col_idx[start + off] as usize;
                if src_mask.is_some_and(|m| !m[c]) {
                    nan
                } else {
                    let v = src[c];
                    if v.to_f64().is_finite() {
                        v
                    } else {
                        nan
                    }
                }
            });
        }
    } else if missing_mode == MissingValueMode::MissingIfAny {
        for (k, dst) in out_slice.iter_mut().enumerate() {
            let t = base + k;
            let start = row_ptr[t];
            let end = row_ptr[t + 1];
            let mut acc = 0.0_f64;
            let mut wsum = 0.0_f64;
            let mut any_missing = false;
            for j in start..end {
                let w = weights[j];
                if w <= 0.0 {
                    continue;
                }
                let c = col_idx[j] as usize;
                if src_mask.is_some_and(|m| !m[c]) {
                    any_missing = true;
                    break;
                }
                let v = src[c].to_f64();
                if !v.is_finite() {
                    any_missing = true;
                    break;
                }
                acc += w * v;
                wsum += w;
            }
            *dst = if !any_missing && wsum > 0.0 {
                T::from_f64(acc / wsum)
            } else {
                nan
            };
        }
    } else {
        let check_heaviest = missing_mode == MissingValueMode::MissingIfHeaviest;
        for (k, dst) in out_slice.iter_mut().enumerate() {
            let t = base + k;
            let start = row_ptr[t];
            let end = row_ptr[t + 1];
            let mut acc = 0.0_f64;
            let mut wsum = 0.0_f64;
            let mut heaviest_w = f64::NEG_INFINITY;
            let mut heaviest_missing = false;
            for j in start..end {
                let c = col_idx[j] as usize;
                let w = weights[j];
                let masked_out = src_mask.is_some_and(|m| !m[c]);
                let v = src[c].to_f64();
                let miss = masked_out || !v.is_finite();
                if !miss {
                    acc += w * v;
                    wsum += w;
                }
                if check_heaviest && heaviest_w < w {
                    heaviest_w = w;
                    heaviest_missing = miss;
                }
            }
            *dst = if wsum > 0.0 && !(check_heaviest && heaviest_missing) {
                T::from_f64(acc / wsum)
            } else {
                nan
            };
        }
    }
}

/// High-level batched first-order area-weighted conservative regridding
/// `(nfields, n_src) -> (nfields, n_tgt)` with cached plan reuse, native `f32`/`f64`,
/// and NaN/mask weight renormalization.
pub fn apply_conservative_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
) -> Result<Vec<T>> {
    apply_conservative_batch_with_mode(
        values,
        nfields,
        src,
        tgt,
        src_mask,
        MissingValueMode::Renormalize,
    )
}

/// High-level batched first-order area-weighted conservative regridding with explicit [`MissingValueMode`].
pub fn apply_conservative_batch_with_mode<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_conservative_cache().get_or_build(src, tgt)?;
    plan.apply_batch_with_mode(values, nfields, src_mask, missing_mode)
}

/// High-level single-field first-order area-weighted conservative regridding.
pub fn apply_conservative_single<T: FullposFloat>(
    values: &[T],
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
) -> Result<Vec<T>> {
    apply_conservative_single_with_mode(values, src, tgt, src_mask, MissingValueMode::Renormalize)
}

/// High-level single-field first-order area-weighted conservative regridding with explicit [`MissingValueMode`].
pub fn apply_conservative_single_with_mode<T: FullposFloat>(
    values: &[T],
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_conservative_cache().get_or_build(src, tgt)?;
    plan.apply_single_with_mode(values, src_mask, missing_mode)
}

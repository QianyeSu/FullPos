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
use std::sync::{Arc, OnceLock};

use fullpos_core::streaming::{
    par_chunks_mut, par_chunks_mut_with_scratch, par_for_each_vec, par_map_collect,
};
use fullpos_core::{
    runtime_config, FullposError, FullposFloat, HealpixGridSpec, HealpixOrder, Result,
    PAR_WORK_THRESHOLD,
};

use crate::grid_bounds::{
    infer_gaussian_lat_bounds_desc, infer_regular_lat_bounds_desc, infer_regular_lon_bounds_asc,
    normalize_explicit_lat_bounds_desc, normalize_explicit_lon_bounds_asc,
};
use crate::nonlinear::MissingValueMode;
use crate::plan::{
    should_parallelize, slice_mask_for_field, validate_batch_and_mask, BoundedLruCache, Fingerprint,
};
use crate::weights::eval_csr_row_missing;

const PI: f64 = core::f64::consts::PI;
const HALF_PI: f64 = 0.5 * PI;
const TWO_PI: f64 = 2.0 * PI;

/// ECMWF `MIR-351` 2-microdegree (`2e-6 deg`) latitude/longitude domain edge tolerance \[radians\].
pub const MIR_351_TOL_RAD: f64 = 2.0e-6 * (PI / 180.0);

/// Target latitude rows per Rayon parallel strip for single-field `SeparableRings` execution.
const CONSERVATIVE_STRIP_ROWS: usize = 16;

/// Target point tile size for parallel `HealpixQuadtree` / `SparseCsr` single-field execution.
#[inline]
pub(crate) fn target_tile_size() -> usize {
    runtime_config::horizontal_target_tile_size().max(1)
}

#[inline]
pub(crate) fn csr_slab_budget_bytes() -> usize {
    (runtime_config::horizontal_cache_max_bytes() / 8).clamp(64 * 1024, 64 * 1024 * 1024)
}

/// Grid specification accepted by first-order area-weighted conservative regridding.
#[derive(Debug, Clone)]
pub enum ConservativeGrid {
    /// Regular or reduced Gaussian (`F`/`O`/`N`) or global iso-latitude ring grid.
    GaussianRings {
        /// Ring center latitudes \[radians\], strictly monotonic (ascending or descending).
        lats_rad: Vec<f64>,
        /// Number of equally spaced longitudes per latitude ring (same order as `lats_rad`).
        nloen: Vec<usize>,
        /// Starting longitude \[radians\] of column 0 on every ring (usually `0.0`).
        lon0_rad: f64,
        /// Optional explicit `nlat + 1` latitude band edges \[radians\] (same direction as `lats_rad`).
        /// When `None`, exact ECMWF `MIR` mid-latitude cell edges `[±π/2, ..., ∓π/2]` are used.
        lat_bounds_rad: Option<Vec<f64>>,
    },
    /// Regular latitude-longitude grid (`LL`), global or regional, ascending or descending axes.
    RegularLatLon {
        /// 1D latitude centers \[radians\], strictly monotonic (ascending or descending).
        lats_rad: Vec<f64>,
        /// 1D longitude centers \[radians\], strictly monotonic (ascending or descending).
        lons_rad: Vec<f64>,
        /// Optional explicit `nlat + 1` latitude band edges \[radians\].
        lat_bounds_rad: Option<Vec<f64>>,
        /// Optional explicit `nlon + 1` longitude band edges \[radians\].
        lon_bounds_rad: Option<Vec<f64>>,
    },
    /// Global equal-area ECMWF HEALPix grid (`H<N>` Ring or `HN<N>` Nested).
    Healpix(HealpixGridSpec),
}

/// Compute `nlat + 1` cumulative latitude edges \[radians\] from Gaussian latitudes and
/// quadrature weights.
pub(crate) fn gaussian_lat_edges_from_weights(
    lats_rad: &[f64],
    quad_weights: &[f64],
) -> Result<Vec<f64>> {
    let nlat = lats_rad.len();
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
    Ok(edges)
}

impl ConservativeGrid {
    /// Construct a `GaussianRings` grid with exact Gaussian-quadrature-weight cumulative `z` edges.
    ///
    /// Integrates normalized quadrature weights cumulatively in `z = sin(lat)` from
    /// `±1` to `∓1` (clamping the final boundary at `±pi/2`), matching `SUGAW` cell
    /// solid angles bit-for-bit rather than falling back to mid-latitude averages.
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
        let edges = gaussian_lat_edges_from_weights(&lats_rad, quad_weights)?;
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
    /// Descending north-to-south upper latitude edge `phi` \[rad\] for each internal row, retained
    /// so polar band widths and integrals avoid `1 - |sin(phi)|` cancellation.
    pub(crate) phi_hi: Vec<f64>,
    /// Descending north-to-south lower latitude edge `phi` \[rad\] for each internal row.
    pub(crate) phi_lo: Vec<f64>,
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
                    Some(bounds) => normalize_explicit_lat_bounds_desc(bounds, nlat, ascending)?,
                    None => infer_gaussian_lat_bounds_desc(&desc_lats),
                };

                let (z_hi, z_lo, phi_hi, phi_lo) = lat_edges_to_z_bands(&edges_desc)?;
                let total_dz: f64 = z_hi.iter().zip(z_lo.iter()).map(|(a, b)| a - b).sum();
                let is_global = (total_dz - 2.0).abs() <= 1.0e-7;
                Ok(Self {
                    nlat,
                    npoints: acc,
                    z_hi,
                    z_lo,
                    phi_hi,
                    phi_lo,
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
                    Some(bounds) => normalize_explicit_lat_bounds_desc(bounds, nlat, lat_asc)?,
                    None => infer_regular_lat_bounds_desc(&desc_lats),
                };
                let (z_hi, z_lo, phi_hi, phi_lo) = lat_edges_to_z_bands(&edges_lat)?;

                let asc_lons: Vec<f64> = if lon_desc {
                    lons_rad.iter().rev().copied().collect()
                } else {
                    lons_rad.clone()
                };
                let edges_lon = match lon_bounds_rad {
                    Some(bounds) => {
                        normalize_explicit_lon_bounds_asc(bounds, nlon, lon_desc, true)?
                    }
                    None => infer_regular_lon_bounds_asc(&asc_lons)?,
                };
                let total_dlon = edges_lon[nlon] - edges_lon[0];
                let periodic_full_circle =
                    (total_dlon - TWO_PI).abs() <= runtime_config::mir_351_tol_rad();
                let total_dz: f64 = z_hi.iter().zip(z_lo.iter()).map(|(a, b)| a - b).sum();
                let is_global = periodic_full_circle && (total_dz - 2.0).abs() <= 1.0e-7;

                Ok(Self {
                    nlat,
                    npoints,
                    z_hi,
                    z_lo,
                    phi_hi,
                    phi_lo,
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
            let dz = band_dz(self.phi_lo[r], self.phi_hi[r]);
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

type LatBands = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// `(z_hi, z_lo, phi_hi, phi_lo)` per descending latitude band; `phi_*` are the clamped edge
/// latitudes retained for cancellation-free polar quantities.
fn lat_edges_to_z_bands(edges_desc: &[f64]) -> Result<LatBands> {
    let nlat = edges_desc.len() - 1;
    let mut z_hi = Vec::with_capacity(nlat);
    let mut z_lo = Vec::with_capacity(nlat);
    let mut phi_hi = Vec::with_capacity(nlat);
    let mut phi_lo = Vec::with_capacity(nlat);
    for r in 0..nlat {
        let ph = edges_desc[r].clamp(-HALF_PI, HALF_PI);
        let pl = edges_desc[r + 1].clamp(-HALF_PI, HALF_PI);
        let zh = ph.sin();
        let zl = pl.sin();
        if zh <= zl {
            return Err(FullposError::InvalidGrid(format!(
                "degenerate latitude band at row {r}: z_hi={zh} <= z_lo={zl}"
            )));
        }
        z_hi.push(zh);
        z_lo.push(zl);
        phi_hi.push(ph);
        phi_lo.push(pl);
    }
    Ok((z_hi, z_lo, phi_hi, phi_lo))
}

/// `pi/2 - fl(pi/2)`: the low-order part of `pi/2`, used to form exact polar colatitudes.
const HALF_PI_LO: f64 = 6.123_233_995_736_766e-17;

/// `cos(mean latitude)` of the band `[phi_lo, phi_hi]`, evaluated from the colatitude near the
/// poles so it keeps full relative accuracy at `|phi| -> pi/2`.
#[inline]
fn cos_mean_lat(phi_lo: f64, phi_hi: f64) -> f64 {
    let m = 0.5 * (phi_hi + phi_lo);
    if m > 0.25 * PI {
        (0.5 * ((HALF_PI - phi_hi) + (HALF_PI - phi_lo)) + HALF_PI_LO).sin()
    } else if m < -0.25 * PI {
        (0.5 * ((HALF_PI + phi_hi) + (HALF_PI + phi_lo)) + HALF_PI_LO).sin()
    } else {
        m.cos()
    }
}

/// Cancellation-free `sin(phi_hi) - sin(phi_lo) = 2 cos(mean) sin(dphi / 2)` of a latitude band.
#[inline]
pub(crate) fn band_dz(phi_lo: f64, phi_hi: f64) -> f64 {
    2.0 * cos_mean_lat(phi_lo, phi_hi) * (0.5 * (phi_hi - phi_lo)).sin()
}

/// `x - sin(x)` evaluated by its Maclaurin series for small `|x|` to avoid cancellation.
#[inline]
fn x_minus_sin(x: f64) -> f64 {
    // Series switch point: below it the 6-term series is exact to double precision, above it
    // the direct difference loses at most ~3 digits.
    const SERIES_MAX_ABS: f64 = 0.1;
    if x.abs() < SERIES_MAX_ABS {
        let x2 = x * x;
        let poly = 1.0 / 6.0
            - x2 * (1.0 / 120.0
                - x2 * (1.0 / 5_040.0
                    - x2 * (1.0 / 362_880.0
                        - x2 * (1.0 / 39_916_800.0 - x2 * (1.0 / 6_227_020_800.0)))));
        x * x2 * poly
    } else {
        x - x.sin()
    }
}

/// Cancellation-free `integral_{phi_lo}^{phi_hi} cos^2(phi) dphi`, i.e.
/// `integral sqrt(1 - z^2) dz` over the band, via
/// `0.5 * [(d - sin d) + 2 sin(d) cos^2(mean)]` with `d = phi_hi - phi_lo` (all terms positive).
#[inline]
pub(crate) fn band_integral_cos_z(phi_lo: f64, phi_hi: f64) -> f64 {
    let d = phi_hi - phi_lo;
    let c = cos_mean_lat(phi_lo, phi_hi);
    0.5 * (x_minus_sin(d) + 2.0 * d.sin() * c * c)
}

/// Compute exact cell solid angles \[steradians\] for every grid cell in caller's layout order.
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
#[derive(Clone, Copy)]
pub(crate) struct LonPiece {
    pub(crate) w: f64,
    pub(crate) e: f64,
    pub(crate) src_user: u32,
}

/// Build sorted unwrapped source longitude pieces in `[0, 2π]` (splitting any cell straddling `0 / 2π`).
pub(crate) fn build_ring_lon_pieces(src: &RingGridDesc, rs: usize) -> Vec<LonPiece> {
    let ns = src.nloen[rs];
    // At most 1 source cell straddles the `0 / 2π` seam, so `pieces.len() <= ns + 1`!
    let mut src_pieces: Vec<LonPiece> = Vec::with_capacity(ns + 1);
    for cs in 0..ns {
        let (aw, ae, cs_user) = src.cell_lon_bounds(rs, cs);
        let width = ae - aw;
        if width <= 0.0 {
            continue;
        }
        let a0 = aw.rem_euclid(TWO_PI);
        let a1 = a0 + width;
        if a1 <= TWO_PI + 1.0e-14 {
            src_pieces.push(LonPiece {
                w: a0,
                e: a1.min(TWO_PI),
                src_user: cs_user as u32,
            });
        } else {
            src_pieces.push(LonPiece {
                w: a0,
                e: TWO_PI,
                src_user: cs_user as u32,
            });
            src_pieces.push(LonPiece {
                w: 0.0,
                e: (a1 - TWO_PI).min(TWO_PI),
                src_user: cs_user as u32,
            });
        }
    }
    src_pieces.sort_unstable_by(|a, b| a.w.total_cmp(&b.w));
    src_pieces
}

/// Visit all overlapping source longitude sub-intervals for target cell `[bw, be]`, returning `be - bw`.
#[inline]
pub(crate) fn visit_lon_piece_overlaps(
    src_pieces: &[LonPiece],
    bw: f64,
    be: f64,
    mut on_overlap: impl FnMut(u32, f64, f64),
) -> f64 {
    let width = be - bw;
    if width <= 0.0 {
        return width;
    }
    let mut scan_sub_interval = |tw: f64, te: f64| {
        if te <= tw {
            return;
        }
        // Binary search first piece whose `e > tw`
        let start = src_pieces.partition_point(|p| p.e <= tw);
        for p in &src_pieces[start..] {
            if p.w >= te {
                break;
            }
            let l0 = p.w.max(tw);
            let l1 = p.e.min(te);
            if l1 - l0 > 1.0e-15 * TWO_PI {
                on_overlap(p.src_user, l0, l1);
            }
        }
    };
    let b0 = bw.rem_euclid(TWO_PI);
    let b1 = b0 + width;
    if b1 <= TWO_PI + 1.0e-14 {
        scan_sub_interval(b0, b1.min(TWO_PI));
    } else {
        scan_sub_interval(b0, TWO_PI);
        scan_sub_interval(0.0, (b1 - TWO_PI).min(TWO_PI));
    }
    width
}

fn build_lon_overlap_table(
    src: &RingGridDesc,
    rs: usize,
    tgt: &RingGridDesc,
    rt: usize,
) -> LonOverlapTable {
    let ns = src.nloen[rs];
    let nt = tgt.nloen[rt];
    let src_pieces = build_ring_lon_pieces(src, rs);

    let mut col_ptr: Vec<u32> = Vec::with_capacity(nt + 1);
    let mut src_col = Vec::with_capacity(nt.saturating_mul(2).max(ns));
    let mut w_lon = Vec::with_capacity(nt.saturating_mul(2).max(ns));
    let mut tgt_cov_frac = Vec::with_capacity(nt);
    let mut full_coverage = true;
    let mut max_nnz = 0_usize;

    let mut row_entries: Vec<(u32, f64)> = Vec::with_capacity(8);
    col_ptr.push(0);
    for ct in 0..nt {
        row_entries.clear();
        let (bw, be, _) = tgt.cell_lon_bounds(rt, ct);
        let width = visit_lon_piece_overlaps(&src_pieces, bw, be, |src_user, l0, l1| {
            let ov = l1 - l0;
            if let Some(last) = row_entries.iter_mut().find(|(c, _)| *c == src_user) {
                last.1 += ov;
            } else {
                row_entries.push((src_user, ov));
            }
        });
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

/// Stack-allocated 2D polygon in `(λ, z)` coordinates.
#[cfg(test)]
pub(crate) trait Pt2: Copy {
    fn xy(self) -> (f64, f64);
}

#[cfg(test)]
impl Pt2 for (f64, f64) {
    #[inline(always)]
    fn xy(self) -> (f64, f64) {
        self
    }
}

#[cfg(test)]
impl Pt2 for [f64; 2] {
    #[inline(always)]
    fn xy(self) -> (f64, f64) {
        (self[0], self[1])
    }
}

#[cfg(test)]
#[inline(always)]
fn shoelace_area(pts: &[(f64, f64)]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0_f64;
    for i in 0..pts.len() {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % pts.len()];
        s += x0 * y1 - x1 * y0;
    }
    0.5 * s.abs()
}

/// (intersection of two convex quads has at most 8 vertices; 12-slot buffer is 200 B).
#[derive(Clone, Copy)]
pub(crate) struct Poly2D<const N: usize = 12> {
    pub(crate) pts: [(f64, f64); N],
    pub(crate) len: usize,
}

impl<const N: usize> Poly2D<N> {
    #[inline]
    pub(crate) fn empty() -> Self {
        Self {
            pts: [(0.0, 0.0); N],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn try_push(&mut self, p: (f64, f64)) -> bool {
        if self.len >= self.pts.len() {
            return false;
        }
        self.pts[self.len] = p;
        self.len += 1;
        true
    }

    #[cfg(test)]
    #[inline]
    fn area(&self) -> f64 {
        shoelace_area(&self.pts[..self.len])
    }
}

#[inline(always)]
fn clip_halfplane_emit<F, E>(pts: &[(f64, f64)], eval: F, mut emit: E) -> bool
where
    F: Fn((f64, f64)) -> f64,
    E: FnMut((f64, f64)) -> bool,
{
    if pts.len() < 3 {
        return true;
    }
    let mut prev = pts[pts.len() - 1];
    let mut d_prev = eval(prev);
    for &curr in pts {
        let d_curr = eval(curr);
        let in_prev = d_prev >= 0.0;
        let in_curr = d_curr >= 0.0;
        if in_prev && in_curr {
            if !emit(curr) {
                return false;
            }
        } else if in_prev && !in_curr {
            let denom = d_prev - d_curr;
            if denom.abs() > 0.0 {
                let t = (d_prev / denom).clamp(0.0, 1.0);
                if !emit((
                    prev.0 + t * (curr.0 - prev.0),
                    prev.1 + t * (curr.1 - prev.1),
                )) {
                    return false;
                }
            }
        } else if !in_prev && in_curr {
            let denom = d_prev - d_curr;
            if denom.abs() > 0.0 {
                let t = (d_prev / denom).clamp(0.0, 1.0);
                if !emit((
                    prev.0 + t * (curr.0 - prev.0),
                    prev.1 + t * (curr.1 - prev.1),
                )) {
                    return false;
                }
            }
            if !emit(curr) {
                return false;
            }
        }
        prev = curr;
        d_prev = d_curr;
    }
    true
}

/// Clip `poly` against a half-plane (`eval(p) >= 0.0` is inside) into `out` (stack-only),
/// returning `false` if `out` exceeds its fixed capacity `N`.
#[inline]
pub(crate) fn clip_halfplane_checked<const N: usize, F>(
    poly: &Poly2D<N>,
    out: &mut Poly2D<N>,
    eval: F,
) -> bool
where
    F: Fn((f64, f64)) -> f64,
{
    out.len = 0;
    clip_halfplane_emit(&poly.pts[..poly.len], eval, |p| out.try_push(p))
}

/// Clip `poly` against a half-plane (`eval(p) >= 0.0` is inside) into `out` (stack-only).
#[inline]
pub(crate) fn clip_halfplane<const N: usize, F>(poly: &Poly2D<N>, out: &mut Poly2D<N>, eval: F)
where
    F: Fn((f64, f64)) -> f64,
{
    let ok = clip_halfplane_checked(poly, out, eval);
    debug_assert!(ok, "Poly2D<{N}> capacity exceeded in clip_halfplane");
}

/// Compact stack-allocated convex polygon with at most 4 vertices (`72 B`).
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct Quad2D {
    pub(crate) pts: [(f64, f64); 4],
    pub(crate) len: u8,
}

#[cfg(test)]
#[cold]
#[inline(never)]
fn clip_poly_heap_from_edge(
    mut cur: Vec<(f64, f64)>,
    clipper: &Quad2D,
    clip_shift_x: f64,
    start_edge: usize,
) -> f64 {
    let cn = clipper.len as usize;
    if cur.len() < 3 || cn < 3 {
        return 0.0;
    }
    let mut nxt = Vec::with_capacity(cur.len() + 4);
    for i in start_edge..cn {
        let (ax_raw, ay) = clipper.pts[i];
        let (bx_raw, by) = clipper.pts[(i + 1) % cn];
        let ax = ax_raw + clip_shift_x;
        let bx = bx_raw + clip_shift_x;
        let ex = bx - ax;
        let ey = by - ay;
        nxt.clear();
        clip_halfplane_emit(
            &cur,
            |(px, py)| ex * (py - ay) - ey * (px - ax),
            |p| {
                nxt.push(p);
                true
            },
        );
        if nxt.len() < 3 {
            return 0.0;
        }
        core::mem::swap(&mut cur, &mut nxt);
    }
    shoelace_area(&cur)
}

#[cfg(test)]
#[inline]
pub(crate) fn clip_poly_to_convex_quad_area<const N: usize, P: Pt2>(
    subject: &[P],
    clipper: &Quad2D,
    clip_shift_x: f64,
) -> f64 {
    let sn = subject.len();
    let cn = clipper.len as usize;
    if sn < 3 || cn < 3 {
        return 0.0;
    }
    if sn > N {
        return clip_poly_heap_from_edge(
            subject.iter().map(|p| p.xy()).collect(),
            clipper,
            clip_shift_x,
            0,
        );
    }
    let mut buf_a = Poly2D::<N>::empty();
    for (dst, &src) in buf_a.pts[..sn].iter_mut().zip(subject.iter()) {
        *dst = src.xy();
    }
    buf_a.len = sn;
    let mut buf_b = Poly2D::<N>::empty();
    let mut cur = &mut buf_a;
    let mut nxt = &mut buf_b;
    for i in 0..cn {
        let (ax_raw, ay) = clipper.pts[i];
        let (bx_raw, by) = clipper.pts[(i + 1) % cn];
        let ax = ax_raw + clip_shift_x;
        let bx = bx_raw + clip_shift_x;
        let ex = bx - ax;
        let ey = by - ay;
        if !clip_halfplane_checked(cur, nxt, |(px, py)| ex * (py - ay) - ey * (px - ax)) {
            return clip_poly_heap_from_edge(cur.pts[..cur.len].to_vec(), clipper, clip_shift_x, i);
        }
        if nxt.len < 3 {
            return 0.0;
        }
        core::mem::swap(&mut cur, &mut nxt);
    }
    cur.area()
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

#[inline]
fn sort_breakpoints_6(pts: &mut [f64; 6], n: usize) {
    for i in 1..n {
        let key = pts[i];
        let mut j = i;
        while j > 0 && pts[j - 1] > key {
            pts[j] = pts[j - 1];
            j -= 1;
        }
        pts[j] = key;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn polar_lon_breakpoints(
    s0: f64,
    s1: f64,
    r_tip: f64,
    sign: f64,
    k_w: f64,
    k_e: f64,
    dcw: f64,
    dce: f64,
) -> ([f64; 6], usize) {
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
    sort_breakpoints_6(&mut pts, n);
    (pts, n)
}

#[inline]
pub(crate) fn equatorial_lon_breakpoints(
    s0: f64,
    s1: f64,
    inv_step: f64,
    dcw: f64,
    dce: f64,
) -> ([f64; 6], usize) {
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
    sort_breakpoints_6(&mut pts, n);
    (pts, n)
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
                let (pts, n) = polar_lon_breakpoints(s0, s1, r_tip, sign, k_w, k_e, dcw, dce);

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
                let (pts, n) = equatorial_lon_breakpoints(s0, s1, inv_step, dcw, dce);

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

/// Coordinate family for an exact overlap between two `HealpixAnalyticHalf` pieces.
#[derive(Clone, Copy)]
pub(crate) enum HpHalfOverlapKind {
    /// Polar cap (`z = z_sign * (1 - u^2 / 3)`), parameterized by `t = u - u0`.
    Polar { z_sign: f64, u0: f64 },
    /// Equatorial belt (`z = (2/3) * (2 - v)`), parameterized by `t = v - v0`.
    Equatorial { v0: f64 },
}

/// Exact piecewise-linear overlap plan between two `HealpixAnalyticHalf` pieces in
/// grid-independent polar `u = sqrt(3*(1 - |z|))` or equatorial `v = 2 - 1.5*z` coordinates.
///
/// On every sub-interval `[pts[i], pts[i + 1]]`, `hi(t) - lo(t)` is an exact affine function
/// of `t` with zero `O(N_s)` cancellation, so the midpoint rule gives exact overlap area to
/// machine precision (`~1e-16`), and smooth Gauss–Legendre quadrature gives high-order
/// 3D first moments.
#[derive(Clone, Copy)]
pub(crate) struct HpHalfOverlapPlan {
    pub(crate) kind: HpHalfOverlapKind,
    pub(crate) lam_ref: f64,
    pub(crate) cw1: f64,
    pub(crate) mw1: f64,
    pub(crate) ce1: f64,
    pub(crate) me1: f64,
    pub(crate) cw2: f64,
    pub(crate) mw2: f64,
    pub(crate) ce2: f64,
    pub(crate) me2: f64,
    pub(crate) pts: [f64; 6],
    pub(crate) n_pts: usize,
}

impl HpHalfOverlapPlan {
    #[inline]
    fn build_from_lines(
        kind: HpHalfOverlapKind,
        lam_ref: f64,
        t_max: f64,
        lines: [(f64, f64); 4],
    ) -> Self {
        let [(cw1, mw1), (ce1, me1), (cw2, mw2), (ce2, me2)] = lines;
        let mut pts = [0.0_f64; 6];
        pts[0] = 0.0;
        pts[1] = t_max;
        let mut n_pts = 2_usize;
        let mut push_cross = |c1: f64, m1: f64, c2: f64, m2: f64| {
            let dm = m1 - m2;
            if dm != 0.0 {
                let t = (c2 - c1) / dm;
                if t > 0.0 && t < t_max {
                    pts[n_pts] = t;
                    n_pts += 1;
                }
            }
        };
        push_cross(cw1, mw1, cw2, mw2);
        push_cross(ce1, me1, ce2, me2);
        push_cross(cw1, mw1, ce2, me2);
        push_cross(ce1, me1, cw2, mw2);
        sort_breakpoints_6(&mut pts, n_pts);
        Self {
            kind,
            lam_ref,
            cw1,
            mw1,
            ce1,
            me1,
            cw2,
            mw2,
            ce2,
            me2,
            pts,
            n_pts,
        }
    }

    #[inline]
    fn build_polar(
        z_sign: f64,
        ns_a: f64,
        (ra, sa, la, kwa, kea): (f64, f64, f64, f64, f64),
        ns_b: f64,
        (rb, sb, lb, kwb, keb): (f64, f64, f64, f64, f64),
        shift_b: f64,
    ) -> Option<Self> {
        let (ua_lo, ua_hi) = if sa > 0.0 {
            (ra / ns_a, (ra + 1.0) / ns_a)
        } else {
            ((ra - 1.0) / ns_a, ra / ns_a)
        };
        let (ub_lo, ub_hi) = if sb > 0.0 {
            (rb / ns_b, (rb + 1.0) / ns_b)
        } else {
            ((rb - 1.0) / ns_b, rb / ns_b)
        };
        let u0 = ua_lo.max(ub_lo);
        let u1 = ua_hi.min(ub_hi);
        let du_max = u1 - u0;
        if du_max <= 0.0 {
            return None;
        }
        let lam_ref = la;
        let dlam_b = (lb + shift_b) - lam_ref;
        let sa0 = sa * (ns_a * u0 - ra);
        let sb0 = sb * (ns_b * u0 - rb);
        let inv_na = 1.0 / ns_a;
        let inv_nb = 1.0 / ns_b;
        Some(Self::build_from_lines(
            HpHalfOverlapKind::Polar { z_sign, u0 },
            lam_ref,
            du_max,
            [
                (kwa * inv_na * sa0, sa * kwa),
                (kea * inv_na * sa0, sa * kea),
                (u0 * dlam_b + kwb * inv_nb * sb0, dlam_b + sb * kwb),
                (u0 * dlam_b + keb * inv_nb * sb0, dlam_b + sb * keb),
            ],
        ))
    }

    #[inline]
    pub(crate) fn build(
        ns_a: f64,
        ha: HealpixAnalyticHalf,
        ns_b: f64,
        hb: HealpixAnalyticHalf,
        shift_b: f64,
    ) -> Option<Self> {
        const QUARTER_PI: f64 = 0.25 * PI;
        match (ha, hb) {
            (
                HealpixAnalyticHalf::NorthCap {
                    r_tip: ra,
                    sign: sa,
                    lam_tip: la,
                    k_w: kwa,
                    k_e: kea,
                },
                HealpixAnalyticHalf::NorthCap {
                    r_tip: rb,
                    sign: sb,
                    lam_tip: lb,
                    k_w: kwb,
                    k_e: keb,
                },
            ) => Self::build_polar(
                1.0,
                ns_a,
                (ra, sa, la, kwa, kea),
                ns_b,
                (rb, sb, lb, kwb, keb),
                shift_b,
            ),
            (
                HealpixAnalyticHalf::SouthCap {
                    m_tip: ra,
                    sign: sa,
                    lam_tip: la,
                    k_w: kwa,
                    k_e: kea,
                },
                HealpixAnalyticHalf::SouthCap {
                    m_tip: rb,
                    sign: sb,
                    lam_tip: lb,
                    k_w: kwb,
                    k_e: keb,
                },
            ) => Self::build_polar(
                -1.0,
                ns_a,
                (ra, sa, la, kwa, kea),
                ns_b,
                (rb, sb, lb, kwb, keb),
                shift_b,
            ),
            (
                HealpixAnalyticHalf::Equatorial {
                    r_tip: ra,
                    sign: sa,
                    lam_tip: la,
                    step: step_a,
                },
                HealpixAnalyticHalf::Equatorial {
                    r_tip: rb,
                    sign: sb,
                    lam_tip: lb,
                    step: step_b,
                },
            ) => {
                let (va_lo, va_hi) = if sa > 0.0 {
                    (ra / ns_a, (ra + 1.0) / ns_a)
                } else {
                    ((ra - 1.0) / ns_a, ra / ns_a)
                };
                let (vb_lo, vb_hi) = if sb > 0.0 {
                    (rb / ns_b, (rb + 1.0) / ns_b)
                } else {
                    ((rb - 1.0) / ns_b, rb / ns_b)
                };
                let v0 = va_lo.max(vb_lo);
                let v1 = va_hi.min(vb_hi);
                let dv_max = v1 - v0;
                if dv_max <= 0.0 {
                    return None;
                }
                let lam_ref = la;
                let dlam_b = (lb + shift_b) - lam_ref;
                let sa0 = sa * (ns_a * v0 - ra);
                let sb0 = sb * (ns_b * v0 - rb);
                Some(Self::build_from_lines(
                    HpHalfOverlapKind::Equatorial { v0 },
                    lam_ref,
                    dv_max,
                    [
                        (-step_a * sa0, -sa * QUARTER_PI),
                        (step_a * sa0, sa * QUARTER_PI),
                        (dlam_b - step_b * sb0, -sb * QUARTER_PI),
                        (dlam_b + step_b * sb0, sb * QUARTER_PI),
                    ],
                ))
            }
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn exact_area(&self) -> f64 {
        const TWO_THIRDS: f64 = 2.0 / 3.0;
        let mut area = 0.0_f64;
        for i in 0..self.n_pts - 1 {
            let t0 = self.pts[i];
            let t1 = self.pts[i + 1];
            let dt = t1 - t0;
            if dt <= 0.0 {
                continue;
            }
            let tm = 0.5 * (t0 + t1);
            let lo = (self.cw1 + self.mw1 * tm).max(self.cw2 + self.mw2 * tm);
            let hi = (self.ce1 + self.me1 * tm).min(self.ce2 + self.me2 * tm);
            if hi > lo {
                area += TWO_THIRDS * dt * (hi - lo);
            }
        }
        area
    }
}

/// Exact overlap area between two `HealpixAnalyticPixel`s (with `pb` shifted by `shift_b` in `λ`).
#[inline]
pub(crate) fn healpix_pixel_overlap_area(
    ns_a: f64,
    pa: &HealpixAnalyticPixel,
    ns_b: f64,
    pb: &HealpixAnalyticPixel,
    shift_b: f64,
) -> f64 {
    let mut area = 0.0_f64;
    for &ha in &pa.halves {
        for &hb in &pb.halves {
            if let Some(plan) = HpHalfOverlapPlan::build(ns_a, ha, ns_b, hb, shift_b) {
                area += plan.exact_area();
            }
        }
    }
    area
}

#[inline]
fn sort_breakpoints_8(pts: &mut [f64; 8], n: usize) {
    for i in 1..n {
        let key = pts[i];
        let mut j = i;
        while j > 0 && pts[j - 1] > key {
            pts[j] = pts[j - 1];
            j -= 1;
        }
        pts[j] = key;
    }
}

#[inline]
fn solve_depressed_cubic_bracket(
    q: f64,
    p: f64,
    b: f64,
    mut lo: f64,
    mut hi: f64,
    flo: f64,
) -> f64 {
    let mut u = 0.5 * (lo + hi);
    for _ in 0..32 {
        let fu = (q * u * u + p) * u - b;
        if fu == 0.0 || (hi - lo) <= 1.0e-15 * (1.0 + u) {
            return u;
        }
        if (fu > 0.0) == (flo > 0.0) {
            lo = u;
        } else {
            hi = u;
        }
        let dfu = 3.0 * q * u * u + p;
        let newton = if dfu.abs() > 1.0e-30 {
            u - fu / dfu
        } else {
            0.5 * (lo + hi)
        };
        u = if newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
    }
    0.5 * (lo + hi)
}

#[inline]
fn push_depressed_cubic_roots(
    q: f64,
    p: f64,
    b: f64,
    u_lo: f64,
    u_hi: f64,
    pts: &mut [f64; 8],
    n: &mut usize,
) {
    if q.abs() <= 1.0e-18 {
        if p.abs() > 1.0e-30 {
            let u = b / p;
            if u > u_lo && u < u_hi {
                pts[*n] = u;
                *n += 1;
            }
        }
        return;
    }
    let eval = |u: f64| (q * u * u + p) * u - b;
    let mut segs = [u_lo, u_hi, 0.0];
    let mut n_segs = 2_usize;
    let disc = -p / (3.0 * q);
    if disc > 0.0 {
        let u_stat = disc.sqrt();
        if u_stat > u_lo && u_stat < u_hi {
            segs[1] = u_stat;
            segs[2] = u_hi;
            n_segs = 3;
        }
    }
    for i in 0..n_segs - 1 {
        let a = segs[i];
        let c = segs[i + 1];
        let fa = eval(a);
        let fc = eval(c);
        if fa == 0.0 {
            if a > u_lo && a < u_hi {
                pts[*n] = a;
                *n += 1;
            }
        } else if (fa > 0.0) != (fc > 0.0) && fc != 0.0 {
            let root = solve_depressed_cubic_bracket(q, p, b, a, c, fa);
            if root > u_lo && root < u_hi {
                pts[*n] = root;
                *n += 1;
            }
        }
    }
}

#[inline]
fn clip_edge_to_z_band(
    la: f64,
    za: f64,
    lb: f64,
    zb: f64,
    z_min: f64,
    z_max: f64,
) -> Option<(f64, f64, f64, f64)> {
    let dz = zb - za;
    if dz == 0.0 {
        return None;
    }
    let (t0, t1) = if dz > 0.0 {
        (((z_min - za) / dz).max(0.0), ((z_max - za) / dz).min(1.0))
    } else {
        (((z_max - za) / dz).max(0.0), ((z_min - za) / dz).min(1.0))
    };
    if t1 <= t0 {
        return None;
    }
    let dlam = lb - la;
    Some((la + t0 * dlam, za + t0 * dz, la + t1 * dlam, za + t1 * dz))
}

#[inline]
fn poly_edge_vs_polar_half_integral(
    z_sign: f64,
    ns: f64,
    (r_tip, sign, lam_tip, k_w, k_e): (f64, f64, f64, f64, f64),
    shift_hp: f64,
    (la, za, lb, zb): (f64, f64, f64, f64),
) -> f64 {
    const TWO_THIRDS: f64 = 2.0 / 3.0;
    const INV_SQRT3: f64 = 0.577_350_269_189_625_7;

    let (u_min, u_max) = if sign > 0.0 {
        (r_tip / ns, (r_tip + 1.0) / ns)
    } else {
        ((r_tip - 1.0) / ns, r_tip / ns)
    };
    let (z_min, z_max) = if z_sign > 0.0 {
        (
            1.0 - (u_max * u_max) / 3.0,
            if u_min == 0.0 {
                1.0
            } else {
                1.0 - (u_min * u_min) / 3.0
            },
        )
    } else {
        (
            if u_min == 0.0 {
                -1.0
            } else {
                -1.0 + (u_min * u_min) / 3.0
            },
            -1.0 + (u_max * u_max) / 3.0,
        )
    };

    let Some((l0, z0, l1, z1)) = clip_edge_to_z_band(la, za, lb, zb, z_min, z_max) else {
        return 0.0;
    };
    let dz = z1 - z0;
    let z_dir = if dz > 0.0 { 1.0 } else { -1.0 };
    let u_of_z = |z: f64| {
        let arg = if z_sign > 0.0 {
            3.0 * (1.0 - z)
        } else {
            3.0 * (1.0 + z)
        };
        arg.max(0.0).sqrt().clamp(u_min, u_max)
    };
    let u0_e = u_of_z(z0);
    let u1_e = u_of_z(z1);
    let u_lo = u0_e.min(u1_e);
    let u_hi = u0_e.max(u1_e);
    if u_hi <= u_lo {
        return 0.0;
    }

    let lam_ref = lam_tip + shift_hp;
    let slope = (l1 - l0) / dz;
    let (p, q) = if z_sign > 0.0 {
        ((l0 - lam_ref) + slope * (1.0 - z0), -slope / 3.0)
    } else {
        ((l0 - lam_ref) - slope * (1.0 + z0), slope / 3.0)
    };
    let aw = k_w * sign;
    let bw = -aw * (r_tip / ns);
    let ae = k_e * sign;
    let be = -ae * (r_tip / ns);

    let mut pts = [0.0_f64; 8];
    pts[0] = u_lo;
    pts[1] = u_hi;
    let mut n = 2_usize;
    push_depressed_cubic_roots(q, p - aw, bw, u_lo, u_hi, &mut pts, &mut n);
    push_depressed_cubic_roots(q, p - ae, be, u_lo, u_hi, &mut pts, &mut n);
    sort_breakpoints_8(&mut pts, n);

    let mut acc = 0.0_f64;
    for i in 0..n - 1 {
        let a = pts[i];
        let c = pts[i + 1];
        let du = c - a;
        if du <= 0.0 {
            continue;
        }
        let um = 0.5 * (a + c);
        let half = 0.5 * du * INV_SQRT3;
        let eval_g = |u: f64| {
            let ue = (p + q * u * u) * u;
            let uw = aw * u + bw;
            let u_hi_b = ae * u + be;
            (ue.min(u_hi_b) - uw).max(0.0)
        };
        // 2-point Gauss-Legendre is exact for every polynomial of degree <= 3.
        acc += (0.5 * TWO_THIRDS * du) * (eval_g(um - half) + eval_g(um + half));
    }
    z_dir * acc
}

#[inline]
fn poly_edge_vs_equatorial_half_integral(
    ns: f64,
    (r_tip, sign, lam_tip, step): (f64, f64, f64, f64),
    shift_hp: f64,
    (la, za, lb, zb): (f64, f64, f64, f64),
) -> f64 {
    const TWO_THIRDS: f64 = 2.0 / 3.0;
    const QUARTER_PI: f64 = 0.25 * PI;

    let (v_min, v_max) = if sign > 0.0 {
        (r_tip / ns, (r_tip + 1.0) / ns)
    } else {
        ((r_tip - 1.0) / ns, r_tip / ns)
    };
    let z_min = TWO_THIRDS * (2.0 - v_max);
    let z_max = TWO_THIRDS * (2.0 - v_min);
    let Some((l0, z0, l1, z1)) = clip_edge_to_z_band(la, za, lb, zb, z_min, z_max) else {
        return 0.0;
    };
    let dz = z1 - z0;
    let z_dir = if dz > 0.0 { 1.0 } else { -1.0 };
    let v0_e = (2.0 - 1.5 * z0).clamp(v_min, v_max);
    let v1_e = (2.0 - 1.5 * z1).clamp(v_min, v_max);
    let v_lo = v0_e.min(v1_e);
    let v_hi = v0_e.max(v1_e);
    if v_hi <= v_lo {
        return 0.0;
    }

    let lam_ref = lam_tip + shift_hp;
    let dv_max = v_hi - v_lo;
    let slope_v = (l1 - l0) / (v1_e - v0_e);
    let c_edge = (l0 - lam_ref) + slope_v * (v_lo - v0_e);
    let s0 = sign * (ns * v_lo - r_tip);
    let cw = -step * s0;
    let mw = -sign * QUARTER_PI;
    let ce = step * s0;
    let me = sign * QUARTER_PI;

    let mut pts = [0.0_f64; 6];
    pts[0] = 0.0;
    pts[1] = dv_max;
    let mut n = 2_usize;
    let mut push_lin = |c_b: f64, m_b: f64| {
        let dm = slope_v - m_b;
        if dm != 0.0 {
            let t = (c_b - c_edge) / dm;
            if t > 0.0 && t < dv_max {
                pts[n] = t;
                n += 1;
            }
        }
    };
    push_lin(cw, mw);
    push_lin(ce, me);
    sort_breakpoints_6(&mut pts, n);

    let mut acc = 0.0_f64;
    for i in 0..n - 1 {
        let a = pts[i];
        let c = pts[i + 1];
        let dt = c - a;
        if dt <= 0.0 {
            continue;
        }
        let tm = 0.5 * (a + c);
        let le_val = c_edge + slope_v * tm;
        let lw_val = cw + mw * tm;
        let lhi_val = ce + me * tm;
        acc += TWO_THIRDS * dt * (le_val.min(lhi_val) - lw_val).max(0.0);
    }
    z_dir * acc
}

/// Exact overlap area between a closed `(λ, z)` polygon (convex or non-convex, e.g. from
/// a cubed-sphere cell) and an exact `HealpixAnalyticPixel` (shifted by `shift_hp` in `λ`),
/// computed via Green's theorem `∫∫_poly 1_H dλ dz = sign * ∮_{∂poly} F_H(λ, z) dz`.
pub(crate) fn poly_lon_z_vs_healpix_pixel_area(
    poly: &[[f64; 2]],
    ns: f64,
    pix: &HealpixAnalyticPixel,
    shift_hp: f64,
) -> f64 {
    let m = poly.len();
    if m < 3 {
        return 0.0;
    }
    let mut signed_area2 = 0.0_f64;
    for i in 0..m {
        let a = poly[i];
        let b = poly[(i + 1) % m];
        signed_area2 += a[0] * b[1] - b[0] * a[1];
    }
    if signed_area2.abs() <= 1.0e-24 {
        return 0.0;
    }
    let orient = if signed_area2 > 0.0 { 1.0 } else { -1.0 };

    let mut total = 0.0_f64;
    for &half in &pix.halves {
        let mut h_acc = 0.0_f64;
        match half {
            HealpixAnalyticHalf::NorthCap {
                r_tip,
                sign,
                lam_tip,
                k_w,
                k_e,
            } => {
                for i in 0..m {
                    let a = poly[i];
                    let b = poly[(i + 1) % m];
                    h_acc += poly_edge_vs_polar_half_integral(
                        1.0,
                        ns,
                        (r_tip, sign, lam_tip, k_w, k_e),
                        shift_hp,
                        (a[0], a[1], b[0], b[1]),
                    );
                }
            }
            HealpixAnalyticHalf::SouthCap {
                m_tip,
                sign,
                lam_tip,
                k_w,
                k_e,
            } => {
                for i in 0..m {
                    let a = poly[i];
                    let b = poly[(i + 1) % m];
                    h_acc += poly_edge_vs_polar_half_integral(
                        -1.0,
                        ns,
                        (m_tip, sign, lam_tip, k_w, k_e),
                        shift_hp,
                        (a[0], a[1], b[0], b[1]),
                    );
                }
            }
            HealpixAnalyticHalf::Equatorial {
                r_tip,
                sign,
                lam_tip,
                step,
            } => {
                for i in 0..m {
                    let a = poly[i];
                    let b = poly[(i + 1) % m];
                    h_acc += poly_edge_vs_equatorial_half_integral(
                        ns,
                        (r_tip, sign, lam_tip, step),
                        shift_hp,
                        (a[0], a[1], b[0], b[1]),
                    );
                }
            }
        }
        total += (orient * h_acc).max(0.0);
    }
    total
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

/// Partition target rows `0..n_tgt` into at most `n_parts` non-empty, disjoint,
/// non-zero-balanced ranges covering `0..n_tgt`.
pub(crate) fn partition_csr_row_ranges(
    row_ptr: &[usize],
    n_tgt: usize,
    n_parts: usize,
) -> Vec<(usize, usize)> {
    if n_tgt == 0 {
        return Vec::new();
    }
    let n_parts = n_parts.max(1);
    let nnz = row_ptr[n_tgt];
    if n_parts == 1 || nnz == 0 {
        return vec![(0, n_tgt)];
    }
    let mut ranges = Vec::with_capacity(n_parts);
    let mut start = 0_usize;
    for p in 0..n_parts {
        if start >= n_tgt {
            break;
        }
        if p + 1 == n_parts {
            ranges.push((start, n_tgt));
            break;
        }
        let target = ((nnz as u128 * (p + 1) as u128) / (n_parts as u128)) as usize;
        let rel = row_ptr[start..=n_tgt].partition_point(|&off| off < target);
        let end = (start + rel).min(n_tgt);
        if end > start {
            ranges.push((start, end));
            start = end;
        }
    }
    if ranges.is_empty() {
        ranges.push((0, n_tgt));
    }
    ranges
}

/// Split a mutable CSR value slice into disjoint per-partition slices matching `ranges`.
fn split_csr_values_mut<'a>(
    row_ptr: &[usize],
    ranges: &[(usize, usize)],
    values: &'a mut [f64],
) -> Vec<&'a mut [f64]> {
    let mut out = Vec::with_capacity(ranges.len());
    let mut rest = values;
    for &(r0, r1) in ranges {
        let len = row_ptr[r1].saturating_sub(row_ptr[r0]);
        let (head, tail) = rest.split_at_mut(len);
        out.push(head);
        rest = tail;
    }
    out
}

const SINKHORN_COL_CHUNK: usize = 4096;

#[inline]
fn sinkhorn_col_scales(col_buf: &mut [f64], a_src: AreaSpec<'_>, use_par: bool) {
    if use_par {
        par_chunks_mut(col_buf, SINKHORN_COL_CHUNK, true, |c0, dst_chunk| {
            for (off, slot) in dst_chunk.iter_mut().enumerate() {
                let cs = *slot;
                *slot = if cs > 0.0 {
                    a_src.get(c0 + off) / cs
                } else {
                    1.0
                };
            }
        });
    } else {
        for (c, slot) in col_buf.iter_mut().enumerate() {
            let cs = *slot;
            *slot = if cs > 0.0 { a_src.get(c) / cs } else { 1.0 };
        }
    }
}

struct PartitionColSum {
    c_min: usize,
    sums: Vec<f64>,
}

/// Compute compact exclusive source-column spans `[c_min, c_end)` touched by each CSR row partition.
pub(crate) fn partition_csr_col_spans(
    row_ptr: &[usize],
    col_idx: &[u32],
    ranges: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    par_map_collect(ranges.len(), 1, true, |i| {
        let (r0, r1) = ranges[i];
        let cols = &col_idx[row_ptr[r0]..row_ptr[r1]];
        let Some(&first) = cols.first() else {
            return (0, 0);
        };
        let mut c_min = first as usize;
        let mut c_max = c_min;
        for &c in &cols[1..] {
            let ci = c as usize;
            if ci < c_min {
                c_min = ci;
            } else if ci > c_max {
                c_max = ci;
            }
        }
        (c_min, c_max.saturating_add(1))
    })
}

fn sinkhorn_par_col_sums(
    part_col_sums: &mut [PartitionColSum],
    part_slices: &[&mut [f64]],
    ranges: &[(usize, usize)],
    row_ptr: &[usize],
    col_idx: &[u32],
    zero_first: bool,
) {
    let jobs: Vec<_> = part_col_sums
        .iter_mut()
        .zip(part_slices.iter())
        .zip(ranges.iter())
        .collect();
    par_for_each_vec(jobs, true, |((local, part_ws), &(r0, r1))| {
        if local.sums.is_empty() {
            return;
        }
        if zero_first {
            local.sums.fill(0.0);
        }
        let c_min = local.c_min;
        let part_cols = &col_idx[row_ptr[r0]..row_ptr[r1]];
        for (&c, &w) in part_cols.iter().zip(part_ws.iter()) {
            local.sums[(c as usize) - c_min] += w;
        }
    });
}

fn sinkhorn_reduce_cols(
    col_buf: &mut [f64],
    part_col_sums: &[PartitionColSum],
    a_src: Option<AreaSpec<'_>>,
) {
    par_chunks_mut(col_buf, SINKHORN_COL_CHUNK, true, |c0, dst_chunk| {
        let c1 = c0 + dst_chunk.len();
        dst_chunk.fill(0.0);
        for local in part_col_sums {
            let lo = c0.max(local.c_min);
            let hi = c1.min(local.c_min + local.sums.len());
            if lo < hi {
                let src_slice = &local.sums[lo - local.c_min..hi - local.c_min];
                let dst_slice = &mut dst_chunk[lo - c0..hi - c0];
                for (dst, &v) in dst_slice.iter_mut().zip(src_slice.iter()) {
                    *dst += v;
                }
            }
        }
        if let Some(a_src) = a_src {
            for (off, slot) in dst_chunk.iter_mut().enumerate() {
                let cs = *slot;
                *slot = if cs > 0.0 {
                    a_src.get(c0 + off) / cs
                } else {
                    1.0
                };
            }
        }
    });
}

#[inline]
fn sinkhorn_row_scale_range(
    r0: usize,
    r1: usize,
    row_ptr: &[usize],
    col_idx: &[u32],
    part_ws: &mut [f64],
    col_scale: &[f64],
    a_tgt: AreaSpec<'_>,
) -> f64 {
    let nnz0 = row_ptr[r0];
    let part_cols = &col_idx[nnz0..row_ptr[r1]];
    let mut local_max_rel_err = 0.0_f64;
    for t in r0..r1 {
        let start = row_ptr[t] - nnz0;
        let end = row_ptr[t + 1] - nnz0;
        let row_cols = &part_cols[start..end];
        let row_ws = &mut part_ws[start..end];
        let mut rs = 0.0_f64;
        for (&c, w) in row_cols.iter().zip(row_ws.iter_mut()) {
            let scaled = *w * col_scale[c as usize];
            *w = scaled;
            rs += scaled;
        }
        if rs > 0.0 {
            let target = a_tgt.get(t);
            let err = (rs - target).abs() / target.max(1.0e-30);
            if err > local_max_rel_err {
                local_max_rel_err = err;
            }
            let scale = target / rs;
            for w in row_ws.iter_mut() {
                *w *= scale;
            }
        }
    }
    local_max_rel_err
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
    let nnz = raw_areas.len();
    let use_par = should_parallelize(nnz);
    let par_ranges = if use_par && n_tgt > 0 {
        let n_threads = fullpos_core::active_rayon_threads().max(1);
        Some(partition_csr_row_ranges(row_ptr, n_tgt, n_threads))
    } else {
        None
    };

    if both_global && n_src > 0 && n_tgt > 0 {
        let all_rows_nonempty = (0..n_tgt).all(|t| row_ptr[t] < row_ptr[t + 1]);
        if all_rows_nonempty {
            let max_iters = runtime_config::conservative_max_iters();
            let mut col_buf = vec![0.0_f64; n_src];
            let (ranges_ref, mut part_slices): (&[(usize, usize)], Vec<&mut [f64]>) =
                if let Some(ref ranges) = par_ranges {
                    (
                        ranges.as_slice(),
                        split_csr_values_mut(row_ptr, ranges, raw_areas),
                    )
                } else {
                    (&[], vec![&mut *raw_areas])
                };

            // Compute initial column sums sequentially with zero extra heap allocation so
            // grids that converge on iter == 0 (e.g. aligned ring-to-ring overlaps) never
            // pay parallel privatization page-faults or zero-fill overhead.
            if par_ranges.is_some() {
                for (part_ws, &(r0, r1)) in part_slices.iter().zip(ranges_ref.iter()) {
                    let part_cols = &col_idx[row_ptr[r0]..row_ptr[r1]];
                    for (&c, &w) in part_cols.iter().zip(part_ws.iter()) {
                        col_buf[c as usize] += w;
                    }
                }
            } else {
                for (&c, &w) in col_idx.iter().zip(part_slices[0].iter()) {
                    col_buf[c as usize] += w;
                }
            }

            if col_buf.iter().all(|&v| v > 0.0) {
                let mut part_col_sums: Option<Vec<PartitionColSum>> = None;
                let mut prev_max_rel_err = f64::INFINITY;
                for iter in 0..max_iters {
                    if iter == 0 {
                        sinkhorn_col_scales(&mut col_buf, a_src, use_par);
                    } else {
                        if iter == 1 && use_par && ranges_ref.len() >= 2 {
                            let spans = partition_csr_col_spans(row_ptr, col_idx, ranges_ref);
                            let total_span: usize =
                                spans.iter().map(|&(lo, hi)| hi.saturating_sub(lo)).sum();
                            let total_bytes =
                                total_span.saturating_mul(core::mem::size_of::<f64>());
                            if total_bytes <= csr_slab_budget_bytes()
                                && (nnz >= n_src.saturating_mul(4) || total_span <= nnz)
                            {
                                part_col_sums = Some(
                                    spans
                                        .into_iter()
                                        .map(|(lo, hi)| PartitionColSum {
                                            c_min: lo,
                                            sums: vec![0.0_f64; hi.saturating_sub(lo)],
                                        })
                                        .collect(),
                                );
                            }
                        }

                        if let Some(sums) = part_col_sums.as_mut() {
                            sinkhorn_par_col_sums(
                                sums,
                                &part_slices,
                                ranges_ref,
                                row_ptr,
                                col_idx,
                                iter > 1,
                            );
                            sinkhorn_reduce_cols(&mut col_buf, sums, Some(a_src));
                        } else {
                            col_buf.fill(0.0);
                            if par_ranges.is_some() {
                                for (part_ws, &(r0, r1)) in
                                    part_slices.iter().zip(ranges_ref.iter())
                                {
                                    let part_cols = &col_idx[row_ptr[r0]..row_ptr[r1]];
                                    for (&c, &w) in part_cols.iter().zip(part_ws.iter()) {
                                        col_buf[c as usize] += w;
                                    }
                                }
                            } else {
                                for (&c, &w) in col_idx.iter().zip(part_slices[0].iter()) {
                                    col_buf[c as usize] += w;
                                }
                            }
                            sinkhorn_col_scales(&mut col_buf, a_src, use_par);
                        }
                    }

                    // Fused column-scale multiply + target-row sum, rel-err check, and row-scale pass.
                    let max_rel_err = if par_ranges.is_some() {
                        let mut errs = vec![0.0_f64; part_slices.len()];
                        let jobs: Vec<_> = part_slices
                            .iter_mut()
                            .zip(ranges_ref.iter())
                            .zip(errs.iter_mut())
                            .collect();
                        par_for_each_vec(jobs, true, |((part_ws, &(r0, r1)), err_slot)| {
                            *err_slot = sinkhorn_row_scale_range(
                                r0, r1, row_ptr, col_idx, part_ws, &col_buf, a_tgt,
                            );
                        });
                        errs.into_iter().fold(0.0_f64, f64::max)
                    } else {
                        sinkhorn_row_scale_range(
                            0,
                            n_tgt,
                            row_ptr,
                            col_idx,
                            part_slices[0],
                            &col_buf,
                            a_tgt,
                        )
                    };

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
    if let Some(ref ranges) = par_ranges {
        let part_slices = split_csr_values_mut(row_ptr, ranges, raw_areas);
        let jobs: Vec<(&mut [f64], (usize, usize))> = part_slices
            .into_iter()
            .zip(ranges.iter().copied())
            .collect();
        par_for_each_vec(jobs, true, |(part_ws, (r0, r1))| {
            let nnz0 = row_ptr[r0];
            for t in r0..r1 {
                let start = row_ptr[t] - nnz0;
                let end = row_ptr[t + 1] - nnz0;
                if start == end {
                    continue;
                }
                let row_ws = &mut part_ws[start..end];
                let mut rs = 0.0_f64;
                for &w in row_ws.iter() {
                    rs += w;
                }
                if rs > 0.0 {
                    let inv = 1.0 / rs;
                    for w in row_ws.iter_mut() {
                        *w *= inv;
                    }
                }
            }
        });
    } else {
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
}

/// Compute exact closed-form `(tgt_user_idx, src_user_idx, area)` overlaps between a HEALPix grid
/// and a `RingGridDesc` in strictly `O(N_hp)` time with zero per-pixel heap allocations and zero
/// per-pixel `sqrt()`/`asin()` calls.
/// Emits `(hp_user, ring_user, area)` when `hp_is_target` is `true`, else `(ring_user, hp_user, area)`,
/// avoiding any secondary triplet-swap copy during plan construction.
fn eval_hp_ring_overlaps_for_rings<F>(
    hp: HealpixGridSpec,
    ring_grid: &RingGridDesc,
    hp_is_target: bool,
    ring_range: core::ops::Range<usize>,
    target_row_range: Option<(usize, usize)>,
    mut emit_chunks: F,
) where
    F: FnMut(Vec<Vec<(u32, u32, f64)>>),
{
    let ns = hp.nside;
    let ns_f = ns as f64;
    let two_over_3n2 = 2.0 / (3.0 * ns_f * ns_f);
    let two_over_3n = 2.0 / (3.0 * ns_f);
    let inv_step = (4.0 * ns_f) / PI;
    let hp_pix_area = hp.pixel_area_sr();
    let is_nested = hp.order == HealpixOrder::Nested;
    let k_shift = ns.trailing_zeros();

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

                let push_entry =
                    |hp_u: u32, ring_u: u32, area: f64, out: &mut Vec<(u32, u32, f64)>| {
                        let (t_u, s_u) = if hp_is_target {
                            (hp_u, ring_u)
                        } else {
                            (ring_u, hp_u)
                        };
                        if let Some((t_lo, t_hi)) = target_row_range {
                            let tu = t_u as usize;
                            if tu < t_lo || tu >= t_hi {
                                return;
                            }
                            out.push(((tu - t_lo) as u32, s_u, area));
                        } else {
                            out.push((t_u, s_u, area));
                        }
                    };

                match &ring_grid.lon_spec {
                    RingLonSpec::UniformPeriodic { lon0_rad } => {
                        let dlon = TWO_PI / (n_col as f64);
                        let inv_dlon = 1.0 / dlon;
                        let area_tol = 1.0e-15 * hp_pix_area.min(dz * dlon);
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
                                push_entry(hp_user, ring_user, area, out);
                            }
                        }
                    }
                    RingLonSpec::Explicit {
                        edges_rad,
                        lon_reversed,
                        ..
                    } => {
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
                                    push_entry(hp_user, ring_user, area, out);
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    let n_rings_work = ring_range.end.saturating_sub(ring_range.start);
    let est_work: usize = ring_range.clone().map(|j| hp.ring_nlon(j)).sum();
    if should_parallelize(est_work) && n_rings_work > 1 {
        let r0 = ring_range.start;
        let chunks: Vec<Vec<(u32, u32, f64)>> = par_map_collect(n_rings_work, 1, true, |k| {
            let j = r0 + k;
            let n = hp.ring_nlon(j);
            let mut local = Vec::with_capacity(n * 4);
            eval_ring(j, &mut local);
            local
        });
        emit_chunks(chunks);
    } else {
        let mut all = Vec::with_capacity(est_work.min(65_536) * 4);
        for j in ring_range {
            eval_ring(j, &mut all);
        }
        emit_chunks(vec![all]);
    }
}

pub(crate) fn append_csr_slab(
    dst_row_ptr: &mut Vec<usize>,
    dst_col_idx: &mut Vec<u32>,
    dst_weights: &mut Vec<f64>,
    slab_rp: &[usize],
    slab_ci: Vec<u32>,
    slab_w: Vec<f64>,
) {
    let base_nnz = dst_col_idx.len();
    for &rp in &slab_rp[1..] {
        dst_row_ptr.push(base_nnz + rp);
    }
    dst_col_idx.extend_from_slice(&slab_ci);
    dst_weights.extend_from_slice(&slab_w);
}

fn build_healpix_ring_csr(
    hp: HealpixGridSpec,
    ring_grid: &RingGridDesc,
    hp_is_target: bool,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let n_tgt = if hp_is_target {
        hp.npoints
    } else {
        ring_grid.npoints
    };
    let budget_bytes = csr_slab_budget_bytes();
    // ~4 triplets/cell * 16 bytes = 64 bytes/row conservatively.
    let max_rows_per_slab = (budget_bytes / 64).max(256);

    if n_tgt <= max_rows_per_slab {
        let mut out: Option<(Vec<usize>, Vec<u32>, Vec<f64>)> = None;
        eval_hp_ring_overlaps_for_rings(
            hp,
            ring_grid,
            hp_is_target,
            0..hp.nrings,
            None,
            |chunks| {
                out = Some(chunks_to_csr(n_tgt, chunks));
            },
        );
        return out.unwrap_or_else(|| (vec![0; n_tgt + 1], Vec::new(), Vec::new()));
    }

    if hp_is_target && hp.order == HealpixOrder::Ring {
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        row_ptr.push(0);
        let mut col_idx = Vec::new();
        let mut weights = Vec::new();
        let mut j0 = 0_usize;
        while j0 < hp.nrings {
            let off0 = hp.ring_offset(j0);
            let mut j1 = j0 + 1;
            let mut wave_pts = hp.ring_nlon(j0);
            while j1 < hp.nrings && wave_pts < max_rows_per_slab {
                wave_pts += hp.ring_nlon(j1);
                j1 += 1;
            }
            eval_hp_ring_overlaps_for_rings(
                hp,
                ring_grid,
                true,
                j0..j1,
                Some((off0, off0 + wave_pts)),
                |chunks| {
                    let (rp, ci, w) = chunks_to_csr(wave_pts, chunks);
                    append_csr_slab(&mut row_ptr, &mut col_idx, &mut weights, &rp, ci, w);
                },
            );
            j0 = j1;
        }
        return (row_ptr, col_idx, weights);
    }

    if !hp_is_target && ring_grid.nlat > 1 {
        let ascending =
            ring_grid.user_row_offsets[0] <= ring_grid.user_row_offsets[ring_grid.nlat - 1];
        let order: Vec<usize> = if ascending {
            (0..ring_grid.nlat).collect()
        } else {
            (0..ring_grid.nlat).rev().collect()
        };
        let hp_z_bounds: Vec<(f64, f64)> = (0..hp.nrings)
            .map(|j| {
                let mut zmin = f64::INFINITY;
                let mut zmax = f64::NEG_INFINITY;
                let n_pix = hp.ring_nlon(j);
                for k in 0..n_pix {
                    let (f, ix, iy) = healpix_ring_j_k_to_fij(hp, j, k);
                    let p = HealpixAnalyticPixel::from_fij(hp.nside, f, ix, iy);
                    zmin = zmin.min(p.y_min);
                    zmax = zmax.max(p.y_max);
                }
                (zmin, zmax)
            })
            .collect();

        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        row_ptr.push(0);
        let mut col_idx = Vec::new();
        let mut weights = Vec::new();
        let mut idx = 0_usize;
        while idx < order.len() {
            let r_first = order[idx];
            let base_row = ring_grid.user_row_offsets[r_first];
            let mut slab_pts = ring_grid.nloen[r_first];
            let mut z_lo = ring_grid.z_lo[r_first];
            let mut z_hi = ring_grid.z_hi[r_first];
            let mut end_idx = idx + 1;
            while end_idx < order.len() && slab_pts < max_rows_per_slab {
                let r_cur = order[end_idx];
                slab_pts += ring_grid.nloen[r_cur];
                z_lo = z_lo.min(ring_grid.z_lo[r_cur]);
                z_hi = z_hi.max(ring_grid.z_hi[r_cur]);
                end_idx += 1;
            }
            let j_lo = hp_z_bounds
                .iter()
                .position(|&(ymin, ymax)| ymax > z_lo && ymin < z_hi)
                .unwrap_or(hp.nrings);
            let j_hi = hp_z_bounds
                .iter()
                .rposition(|&(ymin, ymax)| ymax > z_lo && ymin < z_hi)
                .map_or(j_lo, |p| p + 1);
            if j_lo < j_hi {
                eval_hp_ring_overlaps_for_rings(
                    hp,
                    ring_grid,
                    false,
                    j_lo..j_hi,
                    Some((base_row, base_row + slab_pts)),
                    |chunks| {
                        let (rp, ci, w) = chunks_to_csr(slab_pts, chunks);
                        append_csr_slab(&mut row_ptr, &mut col_idx, &mut weights, &rp, ci, w);
                    },
                );
            } else {
                let empty_rp = vec![0_usize; slab_pts + 1];
                append_csr_slab(
                    &mut row_ptr,
                    &mut col_idx,
                    &mut weights,
                    &empty_rp,
                    Vec::new(),
                    Vec::new(),
                );
            }
            idx = end_idx;
        }
        return (row_ptr, col_idx, weights);
    }

    // Fallback: Nested HEALPix target exceeding slab budget -> target-row range slabs
    let mut row_ptr = Vec::with_capacity(n_tgt + 1);
    row_ptr.push(0);
    let mut col_idx = Vec::new();
    let mut weights = Vec::new();
    for t0 in (0..n_tgt).step_by(max_rows_per_slab) {
        let slab_pts = (n_tgt - t0).min(max_rows_per_slab);
        eval_hp_ring_overlaps_for_rings(
            hp,
            ring_grid,
            hp_is_target,
            0..hp.nrings,
            Some((t0, t0 + slab_pts)),
            |chunks| {
                let (rp, ci, w) = chunks_to_csr(slab_pts, chunks);
                append_csr_slab(&mut row_ptr, &mut col_idx, &mut weights, &rp, ci, w);
            },
        );
    }
    (row_ptr, col_idx, weights)
}

#[cfg(test)]
fn compute_healpix_ring_overlaps(
    hp: HealpixGridSpec,
    ring_grid: &RingGridDesc,
    hp_is_target: bool,
) -> Vec<(u32, u32, f64)> {
    let mut all = Vec::new();
    eval_hp_ring_overlaps_for_rings(hp, ring_grid, hp_is_target, 0..hp.nrings, None, |chunks| {
        for c in chunks {
            all.extend(c);
        }
    });
    all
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

pub(crate) struct HealpixTargetGeom {
    pub(crate) pix: HealpixAnalyticPixel,
    pub(crate) user_idx: u32,
}

/// Precompute exact analytic HEALPix target pixels and per-ring `[z_min, z_max]` bounds.
pub(crate) fn precompute_healpix_target_geoms(
    tgt_hp: HealpixGridSpec,
) -> (Vec<HealpixTargetGeom>, Vec<f64>, Vec<f64>) {
    let tgt_nrings = tgt_hp.nrings;
    let tgt_np = tgt_hp.npoints;
    let tgt_nested = tgt_hp.order == HealpixOrder::Nested;
    let ns = tgt_hp.nside;

    let mut tgt_geoms = Vec::with_capacity(tgt_np);
    let mut ring_z_min = vec![f64::INFINITY; tgt_nrings];
    let mut ring_z_max = vec![f64::NEG_INFINITY; tgt_nrings];
    for j in 0..tgt_nrings {
        let start = tgt_hp.ring_offset(j);
        let n = tgt_hp.ring_nlon(j);
        let mut r_ymin = f64::INFINITY;
        let mut r_ymax = f64::NEG_INFINITY;
        for k_lon in 0..n {
            let rpix = start + k_lon;
            let (face, ix, iy) = healpix_ring_j_k_to_fij(tgt_hp, j, k_lon);
            let pix = HealpixAnalyticPixel::from_fij(ns, face, ix, iy);
            r_ymin = r_ymin.min(pix.y_min);
            r_ymax = r_ymax.max(pix.y_max);
            let user_idx = if tgt_nested {
                tgt_hp.ring_to_nest(rpix) as u32
            } else {
                rpix as u32
            };
            tgt_geoms.push(HealpixTargetGeom { pix, user_idx });
        }
        ring_z_min[j] = r_ymin;
        ring_z_max[j] = r_ymax;
    }
    (tgt_geoms, ring_z_min, ring_z_max)
}

/// Build `SparseCsr` from arbitrary non-power-of-2 `Healpix -> Healpix` via `z`-ring bucket indexing
/// and exact analytic Górski polar-cap / equatorial boundary integration.
fn build_general_hp_to_hp_csr(
    src_hp: HealpixGridSpec,
    tgt_hp: HealpixGridSpec,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let tgt_nrings = tgt_hp.nrings;
    let tgt_np = tgt_hp.npoints;
    let tgt_nested = tgt_hp.order == HealpixOrder::Nested;
    let src_nested = src_hp.order == HealpixOrder::Nested;
    let ns_src = src_hp.nside;
    let ns_src_f = ns_src as f64;
    let ns_tgt_f = tgt_hp.nside as f64;
    let area_eps = 1.0e-14 * src_hp.pixel_area_sr().min(tgt_hp.pixel_area_sr());

    let (tgt_geoms, ring_z_min, ring_z_max) = precompute_healpix_target_geoms(tgt_hp);

    let eval_src_ring = |js: usize| -> Vec<(u32, u32, f64)> {
        let s_start = src_hp.ring_offset(js);
        let s_n = src_hp.ring_nlon(js);
        let mut local = Vec::with_capacity(s_n * 4);
        for k_lon in 0..s_n {
            let s_rpix = s_start + k_lon;
            let (face, ix, iy) = healpix_ring_j_k_to_fij(src_hp, js, k_lon);
            let s_pix = HealpixAnalyticPixel::from_fij(ns_src, face, ix, iy);
            let src_user = if src_nested {
                src_hp.ring_to_nest(s_rpix) as u32
            } else {
                s_rpix as u32
            };

            // Scan only overlapping target rings (`ring_z_min/max` monotonic descending!)
            let rt_start = ring_z_min.partition_point(|&zmin| zmin >= s_pix.y_max);
            for (jt, &zmax_t) in ring_z_max.iter().enumerate().skip(rt_start) {
                if zmax_t <= s_pix.y_min {
                    break;
                }
                let t_start = tgt_hp.ring_offset(jt);
                let t_n = tgt_hp.ring_nlon(jt);
                let dlon_t = tgt_hp.ring_dlon_rad(jt);
                let lon0_t = tgt_hp.ring_lon0_rad(jt);
                let c_lo = ((s_pix.x_min - lon0_t) / dlon_t - 1.5).floor() as isize;
                let c_hi = ((s_pix.x_max - lon0_t) / dlon_t + 1.5).ceil() as isize;
                let span = (c_hi - c_lo + 1).min(t_n as isize);
                for k in 0..span {
                    let ct = (c_lo + k).rem_euclid(t_n as isize) as usize;
                    let tg = &tgt_geoms[t_start + ct];
                    if tg.pix.y_max <= s_pix.y_min || tg.pix.y_min >= s_pix.y_max {
                        continue;
                    }
                    let mut area = 0.0_f64;
                    for shift in [-TWO_PI, 0.0, TWO_PI] {
                        if tg.pix.x_max + shift <= s_pix.x_min
                            || tg.pix.x_min + shift >= s_pix.x_max
                        {
                            continue;
                        }
                        area +=
                            healpix_pixel_overlap_area(ns_src_f, &s_pix, ns_tgt_f, &tg.pix, shift);
                    }
                    if area > area_eps {
                        local.push((tg.user_idx, src_user, area));
                    }
                }
            }
        }
        local
    };

    let budget_bytes = csr_slab_budget_bytes();
    let max_rows_per_slab = (budget_bytes / 64).max(256);
    let (row_ptr, col_idx, mut weights) = if tgt_np <= max_rows_per_slab {
        let chunks: Vec<Vec<(u32, u32, f64)>> = if should_parallelize(src_hp.npoints) {
            par_map_collect(src_hp.nrings, 1, true, &eval_src_ring)
        } else {
            (0..src_hp.nrings).map(eval_src_ring).collect()
        };
        chunks_to_csr(tgt_np, chunks)
    } else if !tgt_nested {
        // Target Ring order: process target rings in z-slabs, visiting only overlapping source rings.
        let src_z_bounds: Vec<(f64, f64)> = (0..src_hp.nrings)
            .map(|js| {
                let (face, ix, iy) = healpix_ring_j_k_to_fij(src_hp, js, 0);
                let pix = HealpixAnalyticPixel::from_fij(ns_src, face, ix, iy);
                (pix.y_min, pix.y_max)
            })
            .collect();
        let mut rp = Vec::with_capacity(tgt_np + 1);
        rp.push(0);
        let mut ci = Vec::new();
        let mut ws = Vec::new();
        let mut jt0 = 0_usize;
        while jt0 < tgt_nrings {
            let off0 = tgt_hp.ring_offset(jt0);
            let mut jt1 = jt0 + 1;
            let mut slab_pts = tgt_hp.ring_nlon(jt0);
            while jt1 < tgt_nrings && slab_pts < max_rows_per_slab {
                slab_pts += tgt_hp.ring_nlon(jt1);
                jt1 += 1;
            }
            let z_lo = ring_z_min[jt0..jt1]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let z_hi = ring_z_max[jt0..jt1]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let active_js: Vec<usize> = (0..src_hp.nrings)
                .filter(|&js| src_z_bounds[js].1 > z_lo && src_z_bounds[js].0 < z_hi)
                .collect();
            let filter_map = |js: usize| -> Vec<(u32, u32, f64)> {
                let mut v = eval_src_ring(js);
                v.retain(|&(t, _, _)| (t as usize) >= off0 && (t as usize) < off0 + slab_pts);
                for entry in &mut v {
                    entry.0 -= off0 as u32;
                }
                v
            };
            let chunks: Vec<Vec<(u32, u32, f64)>> = if should_parallelize(active_js.len() * 8) {
                par_map_collect(active_js.len(), 1, true, |i| filter_map(active_js[i]))
            } else {
                active_js.into_iter().map(filter_map).collect()
            };
            let (srp, sci, sw) = chunks_to_csr(slab_pts, chunks);
            append_csr_slab(&mut rp, &mut ci, &mut ws, &srp, sci, sw);
            jt0 = jt1;
        }
        (rp, ci, ws)
    } else {
        let chunks: Vec<Vec<(u32, u32, f64)>> = if should_parallelize(src_hp.npoints) {
            par_map_collect(src_hp.nrings, 1, true, &eval_src_ring)
        } else {
            (0..src_hp.nrings).map(eval_src_ring).collect()
        };
        chunks_to_csr(tgt_np, chunks)
    };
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

#[inline]
fn sort_dedup_row_slices(cols: &mut [u32], weights: &mut [f64]) -> usize {
    let len = cols.len();
    if len == 0 {
        return 0;
    }
    if len == 1 {
        return usize::from(weights[0] > 0.0);
    }
    if len <= 32 {
        for i in 1..len {
            let key_c = cols[i];
            let key_w = weights[i];
            let mut j = i;
            while j > 0 && cols[j - 1] > key_c {
                cols[j] = cols[j - 1];
                weights[j] = weights[j - 1];
                j -= 1;
            }
            cols[j] = key_c;
            weights[j] = key_w;
        }
    } else {
        let mut tmp: Vec<(u32, f64)> = cols.iter().copied().zip(weights.iter().copied()).collect();
        tmp.sort_unstable_by_key(|a| a.0);
        for (i, (c, w)) in tmp.into_iter().enumerate() {
            cols[i] = c;
            weights[i] = w;
        }
    }
    let mut write = 0_usize;
    for i in 0..len {
        let c = cols[i];
        let w = weights[i];
        if w <= 0.0 {
            continue;
        }
        if write > 0 && cols[write - 1] == c {
            weights[write - 1] += w;
        } else {
            cols[write] = c;
            weights[write] = w;
            write += 1;
        }
    }
    write
}

/// Build canonical sorted, duplicate-coalesced CSR directly in target-row tiles without
/// materializing a global `(tgt, src, area)` triplet vector.
pub(crate) fn build_row_tiled_csr<F>(n_tgt: usize, eval_row: F) -> (Vec<usize>, Vec<u32>, Vec<f64>)
where
    F: Fn(usize, &mut Vec<(u32, f64)>) + Sync,
{
    if n_tgt == 0 {
        return (vec![0], Vec::new(), Vec::new());
    }
    let tile_rows = target_tile_size().clamp(64, 4096);
    let max_wave_rows = (csr_slab_budget_bytes() / 256).max(tile_rows).min(n_tgt);
    let mut row_ptr = Vec::with_capacity(n_tgt + 1);
    row_ptr.push(0_usize);
    let mut col_idx = Vec::new();
    let mut weights = Vec::new();

    struct TileCsr {
        counts: Vec<u32>,
        cols: Vec<u32>,
        ws: Vec<f64>,
    }

    for w0 in (0..n_tgt).step_by(max_wave_rows) {
        let w1 = (w0 + max_wave_rows).min(n_tgt);
        let wave_len = w1 - w0;
        if should_parallelize(wave_len) {
            let sub_rows =
                (wave_len / (fullpos_core::active_rayon_threads() * 4).max(1)).clamp(64, tile_rows);
            let n_sub = wave_len.div_ceil(sub_rows);
            let tiles: Vec<TileCsr> = par_map_collect(n_sub, 1, true, |ti| {
                let s0 = w0 + ti * sub_rows;
                let s1 = (s0 + sub_rows).min(w1);
                let len = s1 - s0;
                let mut counts = Vec::with_capacity(len);
                let mut cols = Vec::with_capacity(len * 4);
                let mut ws = Vec::with_capacity(len * 4);
                let mut row_buf: Vec<(u32, f64)> = Vec::with_capacity(16);
                for t in s0..s1 {
                    row_buf.clear();
                    eval_row(t, &mut row_buf);
                    row_buf.sort_unstable_by_key(|a| a.0);
                    let mut uniq = 0_usize;
                    for &(c, w) in &row_buf {
                        if w <= 0.0 {
                            continue;
                        }
                        match (uniq > 0, cols.last(), ws.last_mut()) {
                            (true, Some(&last_c), Some(last_w)) if last_c == c => {
                                *last_w += w;
                            }
                            _ => {
                                cols.push(c);
                                ws.push(w);
                                uniq += 1;
                            }
                        }
                    }
                    counts.push(uniq as u32);
                }
                TileCsr { counts, cols, ws }
            });
            let mut offset = col_idx.len();
            for tile in tiles {
                for cnt in tile.counts {
                    offset += cnt as usize;
                    row_ptr.push(offset);
                }
                col_idx.extend_from_slice(&tile.cols);
                weights.extend_from_slice(&tile.ws);
            }
        } else {
            let mut row_buf: Vec<(u32, f64)> = Vec::with_capacity(16);
            for t in w0..w1 {
                row_buf.clear();
                eval_row(t, &mut row_buf);
                row_buf.sort_unstable_by_key(|a| a.0);
                let base_len = col_idx.len();
                for &(c, w) in &row_buf {
                    if w <= 0.0 {
                        continue;
                    }
                    match (col_idx.len() > base_len, col_idx.last(), weights.last_mut()) {
                        (true, Some(&last_c), Some(last_w)) if last_c == c => {
                            *last_w += w;
                        }
                        _ => {
                            col_idx.push(c);
                            weights.push(w);
                        }
                    }
                }
                row_ptr.push(col_idx.len());
            }
        }
    }
    (row_ptr, col_idx, weights)
}

/// Two-pass counting CSR assembly directly from worker triplet chunks without concatenating
/// into a secondary global `Vec<(u32, u32, f64)>` buffer.
pub(crate) fn chunks_to_csr(
    n_tgt: usize,
    mut chunks: Vec<Vec<(u32, u32, f64)>>,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let mut row_ptr = vec![0_usize; n_tgt + 1];
    for chunk in &chunks {
        for &(t_u32, _, area) in chunk {
            let t = t_u32 as usize;
            if t < n_tgt && area > 0.0 {
                row_ptr[t + 1] += 1;
            }
        }
    }
    for t in 0..n_tgt {
        row_ptr[t + 1] += row_ptr[t];
    }
    let total_nnz = row_ptr[n_tgt];
    if total_nnz == 0 {
        return (row_ptr, Vec::new(), Vec::new());
    }

    let mut write_pos = row_ptr[..n_tgt].to_vec();
    let mut col_idx = vec![0_u32; total_nnz];
    let mut weights = vec![0.0_f64; total_nnz];
    for chunk in chunks.drain(..) {
        for (t_u32, s_u32, area) in chunk {
            let t = t_u32 as usize;
            if t < n_tgt && area > 0.0 {
                let pos = write_pos[t];
                write_pos[t] = pos + 1;
                col_idx[pos] = s_u32;
                weights[pos] = area;
            }
        }
    }
    drop(write_pos);
    drop(chunks);

    let mut new_counts = vec![0_u32; n_tgt];
    let mut any_shrunk = false;
    for t in 0..n_tgt {
        let s = row_ptr[t];
        let e = row_ptr[t + 1];
        let u = sort_dedup_row_slices(&mut col_idx[s..e], &mut weights[s..e]);
        new_counts[t] = u as u32;
        if u != e - s {
            any_shrunk = true;
        }
    }

    if any_shrunk {
        let mut write = 0_usize;
        let mut prev_start = 0_usize;
        for t in 0..n_tgt {
            let next_start = row_ptr[t + 1];
            let cnt = new_counts[t] as usize;
            if write != prev_start && cnt > 0 {
                col_idx.copy_within(prev_start..prev_start + cnt, write);
                weights.copy_within(prev_start..prev_start + cnt, write);
            }
            row_ptr[t] = write;
            write += cnt;
            prev_start = next_start;
        }
        row_ptr[n_tgt] = write;
        col_idx.truncate(write);
        weights.truncate(write);
        col_idx.shrink_to_fit();
        weights.shrink_to_fit();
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
        par_chunks_mut(
            &mut ring_slices,
            CONSERVATIVE_STRIP_ROWS,
            true,
            |base_j, chunk| {
                for (ly, row_out) in chunk.iter_mut().enumerate() {
                    f(base_j + ly, row_out);
                }
            },
        );
    } else {
        let mut rem = out;
        for j in 0..t_hp.nrings {
            let (row_out, tail) = rem.split_at_mut(t_hp.ring_nlon(j));
            f(j, row_out);
            rem = tail;
        }
    }
}

/// Shared fast-path/masked-path denominator accumulator and finalizer for separable ring rows.
pub(crate) struct SepRowDenAccum {
    fast_mode: bool,
    all_rows_valid: bool,
    den_initialized: bool,
    dz_accum: f64,
}

impl SepRowDenAccum {
    #[inline]
    pub(crate) fn new(has_mask: bool, all_tables_full_cov: bool) -> Self {
        Self {
            fast_mode: !has_mask && all_tables_full_cov,
            all_rows_valid: !has_mask,
            den_initialized: false,
            dz_accum: 0.0,
        }
    }

    #[inline]
    pub(crate) fn pre_row(&mut self, row_valid: bool, den: &mut [f64]) {
        self.all_rows_valid &= row_valid;
        if self.fast_mode && !row_valid {
            // Transition cleanly from fast mode to masked/NaN mode
            self.fast_mode = false;
            den.fill(self.dz_accum);
            self.den_initialized = true;
        }
    }

    #[inline]
    pub(crate) fn post_row(
        &mut self,
        dz_ov: f64,
        row_valid: bool,
        table_full_cov: bool,
        z_den: &[f64],
        den: &mut [f64],
    ) {
        if self.fast_mode {
            self.dz_accum += dz_ov;
        } else {
            if !self.den_initialized {
                den.fill(0.0);
                self.den_initialized = true;
            }
            if row_valid && table_full_cov {
                for d in den.iter_mut() {
                    *d += dz_ov;
                }
            } else {
                for ct in 0..den.len() {
                    den[ct] += dz_ov * z_den[ct];
                }
            }
        }
    }

    #[inline]
    pub(crate) fn finalize_row<T: FullposFloat>(
        &self,
        num: &[f64],
        den: &[f64],
        tgt_lon_reversed: bool,
        out_row: &mut [T],
    ) -> bool {
        let nt = num.len();
        if self.fast_mode {
            let inv_dz = 1.0 / self.dz_accum;
            if tgt_lon_reversed {
                for ct in 0..nt {
                    out_row[nt - 1 - ct] = T::from_f64(num[ct] * inv_dz);
                }
            } else {
                for ct in 0..nt {
                    out_row[ct] = T::from_f64(num[ct] * inv_dz);
                }
            }
        } else if tgt_lon_reversed {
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
        self.all_rows_valid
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
    let mut den_acc = SepRowDenAccum::new(src_mask.is_some(), row.all_tables_full_cov);

    for (ov_idx, &(rs, s_off, s_n, dz_ov, tab_idx)) in row.overlaps.iter().enumerate() {
        let s_row = &src[s_off..s_off + s_n];
        let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
        let table = &lon_tables[tab_idx as usize];
        let (z_num, z_den, row_valid) = scratch
            .cache
            .get_or_compute(rs, s_row, m_row, tab_idx, table);
        den_acc.pre_row(row_valid, den);

        if ov_idx == 0 {
            for ct in 0..nt {
                num[ct] = dz_ov * z_num[ct];
            }
        } else {
            for ct in 0..nt {
                num[ct] += dz_ov * z_num[ct];
            }
        }

        den_acc.post_row(dz_ov, row_valid, table.full_coverage, z_den, den);
    }

    den_acc.finalize_row(num, den, row.tgt_lon_reversed, out_row)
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
                        let tile = target_tile_size();
                        par_chunks_mut(out, tile, true, |start, o_c| {
                            let len = o_c.len();
                            for ((o, &s), &m) in o_c
                                .iter_mut()
                                .zip(&src[start..start + len])
                                .zip(&mask[start..start + len])
                            {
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
                        let tile = target_tile_size();
                        par_chunks_mut(out, tile, true, |base, chunk| {
                            for (k, dst) in chunk.iter_mut().enumerate() {
                                *dst = src[s_hp.nest_to_ring(base + k)];
                            }
                        });
                    } else {
                        for (t_nest, dst) in out.iter_mut().enumerate() {
                            *dst = src[s_hp.nest_to_ring(t_nest)];
                        }
                    }
                }
                (HealpixOrder::Ring, HealpixOrder::Nested, Some(mask)) => {
                    let nan = T::from_f64(f64::NAN);
                    if par {
                        let tile = target_tile_size();
                        par_chunks_mut(out, tile, true, |base, chunk| {
                            for (k, dst) in chunk.iter_mut().enumerate() {
                                let s_idx = s_hp.nest_to_ring(base + k);
                                *dst = if mask[s_idx] { src[s_idx] } else { nan };
                            }
                        });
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
                        let tile = target_tile_size();
                        par_chunks_mut(out, tile, true, |start, o_c| {
                            let s0 = start * n_children;
                            let s1 = s0 + o_c.len() * n_children;
                            for (dst, ch) in
                                o_c.iter_mut().zip(src[s0..s1].chunks_exact(n_children))
                            {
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
                        let tile = target_tile_size();
                        par_chunks_mut(out, tile, true, |start, o_c| {
                            let s0 = start * n_children;
                            let s1 = s0 + o_c.len() * n_children;
                            for ((dst, ch), mch) in o_c
                                .iter_mut()
                                .zip(src[s0..s1].chunks_exact(n_children))
                                .zip(mask[s0..s1].chunks_exact(n_children))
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
                        let tile = target_tile_size();
                        par_chunks_mut(out, tile, true, |base, chunk| {
                            for (k, dst) in chunk.iter_mut().enumerate() {
                                let (f, tx, ty) = hp_nest_to_fij(base + k, t_k);
                                *dst = mean_ring_block_unmasked(f, tx, ty);
                            }
                        });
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
                        let tile = target_tile_size();
                        par_chunks_mut(out, tile, true, |base, chunk| {
                            for (k, dst) in chunk.iter_mut().enumerate() {
                                let (f, tx, ty) = hp_nest_to_fij(base + k, t_k);
                                *dst = mean_ring_block_masked(mask, f, tx, ty);
                            }
                        });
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
                        let tile = target_tile_size();
                        let o_tile = tile * n_children;
                        par_chunks_mut(out, o_tile, true, |start, o_c| {
                            let s0 = start / n_children;
                            let s1 = s0 + o_c.len() / n_children;
                            for (ch, &v) in o_c.chunks_exact_mut(n_children).zip(&src[s0..s1]) {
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
                        let tile = target_tile_size();
                        let o_tile = tile * n_children;
                        par_chunks_mut(out, o_tile, true, |start, o_c| {
                            let s0 = start / n_children;
                            let s1 = s0 + o_c.len() / n_children;
                            for ((ch, &v), &m) in o_c
                                .chunks_exact_mut(n_children)
                                .zip(&src[s0..s1])
                                .zip(&mask[s0..s1])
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
                        let tile = target_tile_size();
                        let o_tile = tile * n_children;
                        par_chunks_mut(out, o_tile, true, |start, o_c| {
                            let base_p = start / n_children;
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
                        let tile = target_tile_size();
                        let o_tile = tile * n_children;
                        par_chunks_mut(out, o_tile, true, |start, o_c| {
                            let base_p = start / n_children;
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
///
/// Selects the lowest-memory exact engine for each `(src, tgt)` pair: `SeparableRings`
/// for ring-to-ring (`F`/`O`/`N`/`LL`), `HealpixQuadtree` for power-of-2 HEALPix, or
/// `SparseCsr` with analytical Górski / Sutherland–Hodgman overlaps and Sinkhorn–Knopp
/// marginal balancing on global grids.
#[derive(Debug, Clone)]
pub struct ConservativePlan {
    /// Number of source grid cells.
    pub n_src: usize,
    /// Number of target grid cells.
    pub n_tgt: usize,
    pub(crate) kernel: ConservativeKernel,
}

impl ConservativePlan {
    /// Estimate the heap and struct memory footprint of this conservative plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::plan::vec_bytes;
        let kernel_bytes = match &self.kernel {
            ConservativeKernel::SeparableRings {
                rows, lon_tables, ..
            } => {
                let rows_inner: usize = rows.iter().map(|r| vec_bytes(&r.overlaps)).sum();
                let tables_inner: usize = lon_tables
                    .iter()
                    .map(|t| match &t.kind {
                        LonTableKind::Identity => 0,
                        LonTableKind::TwoTap { c0, c1, w0, w1 } => {
                            vec_bytes(c0) + vec_bytes(c1) + vec_bytes(w0) + vec_bytes(w1)
                        }
                        LonTableKind::Csr {
                            col_ptr,
                            src_col,
                            w_lon,
                            tgt_cov_frac,
                        } => {
                            vec_bytes(col_ptr)
                                + vec_bytes(src_col)
                                + vec_bytes(w_lon)
                                + vec_bytes(tgt_cov_frac)
                        }
                    })
                    .sum();
                vec_bytes(rows) + rows_inner + vec_bytes(lon_tables) + tables_inner
            }
            ConservativeKernel::HealpixQuadtree(_) => 0,
            ConservativeKernel::SparseCsr {
                row_ptr,
                col_idx,
                weights,
            } => vec_bytes(row_ptr) + vec_bytes(col_idx) + vec_bytes(weights),
        };
        core::mem::size_of::<Self>() + kernel_bytes
    }

    /// Build a [`ConservativePlan`] between any pair of [`ConservativeGrid`]s; see [`ConservativePlanCache`] for cached reuse.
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
                let (row_ptr, col_idx, mut weights) = build_healpix_ring_csr(*s_hp, &t_desc, false);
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
                let (row_ptr, col_idx, mut weights) = build_healpix_ring_csr(*t_hp, &s_desc, true);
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
                if s_zh <= t_zl {
                    break;
                }
                let dz_ov = band_dz(
                    s_desc.phi_lo[rs].max(t_desc.phi_lo[rt]),
                    s_desc.phi_hi[rs].min(t_desc.phi_hi[rt]),
                );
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
            par_map_collect(lon_pairs.len(), 1, true, |i| {
                let (rs, rt) = lon_pairs[i];
                build_lon_overlap_table(s_desc, rs, t_desc, rt)
            })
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
                    par_chunks_mut_with_scratch(
                        out,
                        strip_elems,
                        true,
                        || SepRingsScratch::new(*max_tgt_cols),
                        |start, out_strip, scratch| {
                            let base_rt = start / (*tgt_nlon);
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
                    par_chunks_mut_with_scratch(
                        &mut out_rows_user,
                        CONSERVATIVE_STRIP_ROWS,
                        true,
                        || SepRingsScratch::new(*max_tgt_cols),
                        |base_rt, slice_chunk, scratch| {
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
                    let tile = target_tile_size();
                    par_chunks_mut(out, tile, true, |start, chunk| eval_fast(start, chunk));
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

    /// Apply conservative regridding to a single `f64` field compiled at `fullpos-horizontal` optimization level.
    #[inline(never)]
    pub fn apply_single_with_mode_f64(
        &self,
        values: &[f64],
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<f64>> {
        self.apply_single_with_mode(values, src_mask, missing_mode)
    }

    /// Apply conservative regridding to a single `f32` field compiled at `fullpos-horizontal` optimization level.
    #[inline(never)]
    pub fn apply_single_with_mode_f32(
        &self,
        values: &[f32],
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<f32>> {
        self.apply_single_with_mode(values, src_mask, missing_mode)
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

    /// Apply conservative regridding to an `f64` C-contiguous field-major batch compiled at `fullpos-horizontal` optimization level.
    #[inline(never)]
    pub fn apply_batch_with_mode_f64(
        &self,
        values: &[f64],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<f64>> {
        self.apply_batch_with_mode(values, nfields, src_mask, missing_mode)
    }

    /// Apply conservative regridding to an `f32` C-contiguous field-major batch compiled at `fullpos-horizontal` optimization level.
    #[inline(never)]
    pub fn apply_batch_with_mode_f32(
        &self,
        values: &[f32],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<f32>> {
        self.apply_batch_with_mode(values, nfields, src_mask, missing_mode)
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
        let (out_len, per_field_mask) = validate_batch_and_mask(
            "conservative",
            values.len(),
            self.n_src,
            self.n_tgt,
            nfields,
            src_mask,
            false,
        )?;
        let mut out = vec![T::ZERO; out_len];
        if self.n_tgt == 0 {
            return Ok(out);
        }

        let n_threads = fullpos_core::active_rayon_threads();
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
                    let n_tgt = self.n_tgt;
                    let n_src = self.n_src;
                    par_chunks_mut_with_scratch(
                        &mut out,
                        n_tgt,
                        true,
                        || SepRingsScratch::new(*max_tgt_cols),
                        |start, out_f, scratch| {
                            let f = start / n_tgt;
                            let src_f = &values[f * n_src..(f + 1) * n_src];
                            let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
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
            let n_tgt = self.n_tgt;
            let n_src = self.n_src;
            par_chunks_mut(&mut out, n_tgt, true, |start, out_f| {
                let f = start / n_tgt;
                let src_f = &values[f * n_src..(f + 1) * n_src];
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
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
                    let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, self.n_src);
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
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, self.n_src);
                self.apply_field_into(src_f, mask_f, out_f, missing_mode, false);
            }
        } else {
            self.apply_field_into(values, src_mask, &mut out, missing_mode, true);
        }
        Ok(out)
    }
}

#[derive(Debug)]
struct ConservativeCacheKey {
    src_fp: Fingerprint,
    tgt_fp: Fingerprint,
    src_grid: ConservativeGrid,
    tgt_grid: ConservativeGrid,
}

/// Thread-safe bounded-LRU cache for [`ConservativePlan`] instances (`MAX_CACHED_PLANS = 8`).
#[derive(Debug, Default)]
pub struct ConservativePlanCache {
    cache: BoundedLruCache<ConservativeCacheKey, ConservativePlan>,
}

impl ConservativePlanCache {
    /// Create an empty bounded LRU conservative plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return current count of cached conservative plans.
    pub fn len(&self) -> usize {
        self.cache.len()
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

        if let Some(hit) = self.cache.get_by(|k| {
            k.src_fp == src_fp
                && k.tgt_fp == tgt_fp
                && k.src_grid.exact_eq(src)
                && k.tgt_grid.exact_eq(tgt)
        }) {
            return Ok(hit);
        }

        let plan = Arc::new(ConservativePlan::build(src, tgt)?);
        let bytes = plan.estimated_bytes();
        let key = ConservativeCacheKey {
            src_fp,
            tgt_fp,
            src_grid: src.clone(),
            tgt_grid: tgt.clone(),
        };
        Ok(self
            .cache
            .insert_or_get_with_bytes(key, plan, bytes, |a, b| {
                a.src_fp == b.src_fp
                    && a.tgt_fp == b.tgt_fp
                    && a.src_grid.exact_eq(&b.src_grid)
                    && a.tgt_grid.exact_eq(&b.tgt_grid)
            }))
    }

    /// Evict all cached [`ConservativePlan`] entries.
    pub fn clear(&self) {
        self.cache.clear();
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

    /// Return the estimated total cached bytes.
    pub fn total_bytes(&self) -> usize {
        self.cache.total_bytes()
    }
}

static GLOBAL_CONSERVATIVE_CACHE: OnceLock<ConservativePlanCache> = OnceLock::new();

/// Access the process-wide [`ConservativePlanCache`].
pub fn global_conservative_cache() -> &'static ConservativePlanCache {
    GLOBAL_CONSERVATIVE_CACHE.get_or_init(ConservativePlanCache::new)
}

#[inline]
pub(crate) fn cached_conservative_bytes() -> usize {
    GLOBAL_CONSERVATIVE_CACHE
        .get()
        .map_or(0, ConservativePlanCache::total_bytes)
}

/// Clear all cached conservative regridding plans (also invoked by [`crate::clear_caches`]).
pub fn clear_conservative_caches() {
    if let Some(cache) = GLOBAL_CONSERVATIVE_CACHE.get() {
        cache.clear();
    }
    crate::conservative_2nd::clear_conservative_2nd_caches();
    crate::conservative_fct::clear_conservative_fct_caches();
}

pub(crate) fn sync_conservative_cache_limit() {
    if let Some(cache) = GLOBAL_CONSERVATIVE_CACHE.get() {
        cache.set_limits(
            runtime_config::horizontal_plan_cache_size(),
            runtime_config::horizontal_cache_max_bytes(),
        );
    }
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
                let tile = target_tile_size();
                par_chunks_mut(out, tile, true, |base, chunk| {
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
                let tile = target_tile_size();
                par_chunks_mut(out, tile, true, |base, chunk| {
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
        let tile = target_tile_size();
        par_chunks_mut(out, tile, true, |start, chunk| eval_range(start, chunk));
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
    for (k, dst) in out_slice.iter_mut().enumerate() {
        let t = base + k;
        let start = row_ptr[t];
        let end = row_ptr[t + 1];
        *dst = eval_csr_row_missing(
            src,
            src_mask,
            &col_idx[start..end],
            &weights[start..end],
            missing_mode,
            nan,
            None,
            true,
        );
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

#[cfg(test)]
mod csr_assembly_tests {
    use super::*;

    #[test]
    fn row_tiled_and_chunks_csr_coalesce_and_slab_parity() {
        let _rw = crate::plan::RUNTIME_CONFIG_TEST_LOCK
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let prev = runtime_config::snapshot();
        struct Guard(runtime_config::RuntimeConfig);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = runtime_config::set_runtime_config(self.0);
            }
        }
        let _guard = Guard(prev);

        let chunks = vec![
            vec![
                (2_u32, 3_u32, 0.25),
                (0_u32, 1_u32, 0.5),
                (2_u32, 1_u32, 0.25),
            ],
            vec![
                (2_u32, 3_u32, 0.5),
                (99_u32, 0_u32, 1.0),
                (0_u32, 1_u32, -1.0),
            ],
        ];
        let (rp, ci, w) = chunks_to_csr(4, chunks);
        assert_eq!(rp, vec![0, 1, 1, 3, 3]);
        assert_eq!(ci, vec![1, 1, 3]);
        assert!((w[0] - 0.5).abs() < 1e-15);
        assert!((w[1] - 0.25).abs() < 1e-15);
        assert!((w[2] - 0.75).abs() < 1e-15);

        let (rp_rt, ci_rt, w_rt) = build_row_tiled_csr(4, |t, out| match t {
            0 => out.push((1, 0.5)),
            2 => {
                out.push((3, 0.25));
                out.push((1, 0.25));
                out.push((3, 0.5));
            }
            _ => {}
        });
        assert_eq!(rp, rp_rt);
        assert_eq!(ci, ci_rt);
        assert_eq!(w, w_rt);

        let hp = HealpixGridSpec::new(8, HealpixOrder::Ring).unwrap();
        let ring = ConservativeGrid::RegularLatLon {
            lats_rad: (0..18)
                .map(|i| (-85.0 + 10.0 * i as f64).to_radians())
                .collect(),
            lons_rad: (0..36)
                .map(|j| (5.0 + 10.0 * j as f64).to_radians())
                .collect(),
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        };
        let baseline = ConservativePlan::build(&ConservativeGrid::Healpix(hp), &ring).unwrap();

        let mut cfg = prev;
        cfg.horizontal_cache_max_bytes = 512 * 1024;
        cfg.horizontal_target_tile_size = 64;
        runtime_config::set_runtime_config(cfg).unwrap();
        let slabbed = ConservativePlan::build(&ConservativeGrid::Healpix(hp), &ring).unwrap();

        let src: Vec<f64> = (0..hp.npoints).map(|i| ((i as f64) * 0.1).cos()).collect();
        let out_b = baseline.apply_single(&src, None).unwrap();
        let out_s = slabbed.apply_single(&src, None).unwrap();
        for (a, b) in out_b.iter().zip(out_s.iter()) {
            assert!((a - b).abs() <= 1.0e-14, "mismatch {a} vs {b}");
        }
    }

    #[test]
    fn polar_band_dz_and_cos_integral_keep_relative_accuracy_near_pole() {
        // Reference from exact colatitudes `psi = pi/2 - phi` (double-double `pi/2`) and
        // short Maclaurin series of `1 - cos(psi)` and `int sin^2(psi) dpsi`.
        let colat = |phi: f64| (HALF_PI - phi) + HALF_PI_LO;
        for (a, b) in [(1.0e-5_f64, 3.0e-5_f64), (0.0, 1.0e-5), (2.0e-4, 2.5e-4)] {
            let phi_hi = HALF_PI - a;
            let phi_lo = HALF_PI - b;
            let (pa, pb) = (colat(phi_hi), colat(phi_lo));
            let ref_dz = 0.5 * (pb * pb - pa * pa) - (pb.powi(4) - pa.powi(4)) / 24.0;
            let f = |p: f64| p.powi(3) / 3.0 - p.powi(5) / 15.0;
            let ref_ic = f(pb) - f(pa);
            let dz = band_dz(phi_lo, phi_hi);
            let ic = band_integral_cos_z(phi_lo, phi_hi);
            assert!(
                ((dz - ref_dz) / ref_dz).abs() < 1.0e-11,
                "dz={dz} ref={ref_dz} (a={a}, b={b})"
            );
            assert!(
                ((ic - ref_ic) / ref_ic).abs() < 1.0e-11,
                "ic={ic} ref={ref_ic} (a={a}, b={b})"
            );
            // Mirror-symmetric southern band.
            let dz_s = band_dz(-phi_hi, -phi_lo);
            let ic_s = band_integral_cos_z(-phi_hi, -phi_lo);
            assert!(((dz_s - ref_dz) / ref_dz).abs() < 1.0e-11);
            assert!(((ic_s - ref_ic) / ref_ic).abs() < 1.0e-11);
        }
        // Equatorial band: closed forms.
        let (lo, hi) = (-0.1_f64, 0.2_f64);
        let dz = band_dz(lo, hi);
        assert!((dz - (hi.sin() - lo.sin())).abs() < 1.0e-15);
        let ic = band_integral_cos_z(lo, hi);
        let ref_ic = 0.5 * ((hi - lo) + 0.5 * ((2.0 * hi).sin() - (2.0 * lo).sin()));
        assert!((ic - ref_ic).abs() < 1.0e-15);
    }

    #[test]
    fn regular_latlon_rejects_over_2pi_longitude_span_without_negative_areas() {
        let lats_rad: Vec<f64> = (0..4)
            .map(|i| (-67.5 + 45.0 * i as f64).to_radians())
            .collect();
        // Centers spanning 0..365 deg (inferred edge span > 360 deg).
        let over = ConservativeGrid::RegularLatLon {
            lats_rad: lats_rad.clone(),
            lons_rad: [0.0_f64, 120.0, 240.0, 365.0]
                .iter()
                .map(|d| d.to_radians())
                .collect(),
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        };
        assert!(matches!(
            grid_cell_areas(&over),
            Err(FullposError::InvalidGrid(_))
        ));

        // Regular 4-point grid with exactly 360 deg coverage remains valid and positive.
        let ok = ConservativeGrid::RegularLatLon {
            lats_rad,
            lons_rad: [0.0_f64, 90.0, 180.0, 270.0]
                .iter()
                .map(|d| d.to_radians())
                .collect(),
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        };
        let areas = grid_cell_areas(&ok).unwrap();
        assert!(areas.iter().all(|&a| a > 0.0));
        let total: f64 = areas.iter().sum();
        assert!((total - 4.0 * core::f64::consts::PI).abs() < 1.0e-12);
    }

    #[test]
    fn partition_csr_row_ranges_handles_edge_cases_and_balances_nnz() {
        assert!(partition_csr_row_ranges(&[0], 0, 4).is_empty());
        assert_eq!(partition_csr_row_ranges(&[0, 0, 0, 0], 3, 4), vec![(0, 3)]);
        assert_eq!(
            partition_csr_row_ranges(&[0, 10, 20, 30, 40], 4, 1),
            vec![(0, 4)]
        );
        assert_eq!(
            partition_csr_row_ranges(&[0, 10, 20, 30, 40], 4, 4),
            vec![(0, 1), (1, 2), (2, 3), (3, 4)]
        );

        // Skewed CSR where row 0 holds almost all nnz.
        let skewed = [0, 100, 101, 102];
        let ranges = partition_csr_row_ranges(&skewed, 3, 4);
        assert_eq!(ranges.first().map(|r| r.0), Some(0));
        assert_eq!(ranges.last().map(|r| r.1), Some(3));
        for w in ranges.windows(2) {
            assert!(w[0].0 < w[0].1);
            assert_eq!(w[0].1, w[1].0);
        }

        // Trailing empty rows must still be covered.
        let trailing_empty = [0, 5, 10, 15, 20, 20, 20];
        let ranges = partition_csr_row_ranges(&trailing_empty, 6, 4);
        assert_eq!(ranges.first().map(|r| r.0), Some(0));
        assert_eq!(ranges.last().map(|r| r.1), Some(6));
        for w in ranges.windows(2) {
            assert!(w[0].0 < w[0].1);
            assert_eq!(w[0].1, w[1].0);
        }
    }

    fn make_global_latlon(nlat: usize, nlon: usize) -> ConservativeGrid {
        let dlat = 180.0 / (nlat as f64);
        let dlon = 360.0 / (nlon as f64);
        ConservativeGrid::RegularLatLon {
            lats_rad: (0..nlat)
                .map(|i| (90.0 - (i as f64 + 0.5) * dlat).to_radians())
                .collect(),
            lons_rad: (0..nlon)
                .map(|j| ((j as f64 + 0.5) * dlon).to_radians())
                .collect(),
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        }
    }

    #[test]
    fn parallel_sinkhorn_and_2nd_order_builds_are_bit_deterministic() {
        use crate::conservative_2nd::Conservative2ndPlan;
        use crate::cubed_sphere::{
            build_cubed_sphere_conservative_csr, CubedSphereLayout, CubedSphereOrConservative,
            CubedSphereSpec,
        };

        let h32 = ConservativeGrid::Healpix(HealpixGridSpec::new(32, HealpixOrder::Ring).unwrap());
        let ll = make_global_latlon(90, 180);
        let h18 = ConservativeGrid::Healpix(HealpixGridSpec::new(18, HealpixOrder::Ring).unwrap());
        let h30 = ConservativeGrid::Healpix(HealpixGridSpec::new(30, HealpixOrder::Ring).unwrap());

        // 1st-order ConservativePlan CSR pairs (nnz > PAR_WORK_THRESHOLD = 16_384).
        for (src, tgt) in [(&h32, &ll), (&ll, &h32), (&h18, &h30)] {
            let p1 = ConservativePlan::build(src, tgt).unwrap();
            let p2 = ConservativePlan::build(src, tgt).unwrap();
            let (rp1, ci1, w1) = p1.sparse_csr().expect("expected SparseCsr");
            let (rp2, ci2, w2) = p2.sparse_csr().expect("expected SparseCsr");
            assert!(w1.len() >= PAR_WORK_THRESHOLD);
            assert_eq!(rp1, rp2);
            assert_eq!(ci1, ci2);
            assert_eq!(w1.len(), w2.len());
            for (a, b) in w1.iter().zip(w2.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        // 2nd-order Conservative2ndPlan CSR pairs.
        for (src, tgt) in [(&h32, &ll), (&ll, &h32), (&h18, &h30)] {
            let p1 = Conservative2ndPlan::build(src, tgt).unwrap();
            let p2 = Conservative2ndPlan::build(src, tgt).unwrap();
            let (rp1, ci1, w1, m1) = p1.sparse_csr().expect("expected SparseCsr");
            let (rp2, ci2, w2, m2) = p2.sparse_csr().expect("expected SparseCsr");
            assert!(w1.len() >= PAR_WORK_THRESHOLD);
            assert_eq!(rp1, rp2);
            assert_eq!(ci1, ci2);
            for (a, b) in w1.iter().zip(w2.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in m1.iter().zip(m2.iter()) {
                for d in 0..3 {
                    assert_eq!(a[d].to_bits(), b[d].to_bits());
                }
            }
        }

        // Cubed-sphere conservative CSR.
        let c32 = CubedSphereOrConservative::CubedSphere(
            CubedSphereSpec::new(
                32,
                CubedSphereLayout::Equiangular,
                fullpos_core::constants::RA,
            )
            .unwrap(),
        );
        let c48 = CubedSphereOrConservative::CubedSphere(
            CubedSphereSpec::new(
                48,
                CubedSphereLayout::Equiangular,
                fullpos_core::constants::RA,
            )
            .unwrap(),
        );
        let cs1 = build_cubed_sphere_conservative_csr(&c32, &c48).unwrap();
        let cs2 = build_cubed_sphere_conservative_csr(&c32, &c48).unwrap();
        assert!(cs1.weights.len() >= PAR_WORK_THRESHOLD);
        assert_eq!(cs1.row_ptr, cs2.row_ptr);
        assert_eq!(cs1.col_idx, cs2.col_idx);
        for (a, b) in cs1.weights.iter().zip(cs2.weights.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn parallel_csr_conservation_and_row_sum_accuracy() {
        use crate::conservative_2nd::{Conservative2ndPlan, SlopeLimiter};
        use crate::cubed_sphere::{
            build_cubed_sphere_conservative_csr, CubedSphereLayout, CubedSphereOrConservative,
            CubedSphereSpec,
        };

        let check_csr_conservation = |name: &str,
                                      row_ptr: &[usize],
                                      col_idx: &[u32],
                                      weights: &[f64],
                                      a_src: &[f64],
                                      a_tgt: &[f64],
                                      check_per_cell: bool| {
            let n_src = a_src.len();
            let n_tgt = a_tgt.len();
            let mut max_row_err = 0.0_f64;
            let mut col_acc = vec![0.0_f64; n_src];
            for t in 0..n_tgt {
                let s = row_ptr[t];
                let e = row_ptr[t + 1];
                let mut rs = 0.0_f64;
                let at = a_tgt[t];
                for k in s..e {
                    let w = weights[k];
                    rs += w;
                    col_acc[col_idx[k] as usize] += at * w;
                }
                let err = (rs - 1.0).abs();
                if err > max_row_err {
                    max_row_err = err;
                }
            }
            assert!(
                max_row_err < 1.0e-15,
                "{name}: max row-sum error {max_row_err:.3e} >= 1e-15"
            );
            let total_src_area: f64 = a_src.iter().sum();
            let global_area_diff: f64 =
                col_acc.iter().zip(a_src.iter()).map(|(&c, &a)| c - a).sum();
            let global_area_rel_err = global_area_diff.abs() / total_src_area;
            assert!(
                    global_area_rel_err < 1.0e-14,
                    "{name}: global source-area conservation rel error {global_area_rel_err:.3e} >= 1e-14"
                );
            if check_per_cell {
                let mut max_col_rel_err = 0.0_f64;
                for s in 0..n_src {
                    let err = (col_acc[s] - a_src[s]).abs() / a_src[s];
                    if err > max_col_rel_err {
                        max_col_rel_err = err;
                    }
                }
                assert!(
                        max_col_rel_err < 1.0e-13,
                        "{name}: max per-cell source-area conservation rel error {max_col_rel_err:.3e} >= 1e-13"
                    );
            }
        };

        let h32 = ConservativeGrid::Healpix(HealpixGridSpec::new(32, HealpixOrder::Ring).unwrap());
        let ll = make_global_latlon(90, 180);
        let h18 = ConservativeGrid::Healpix(HealpixGridSpec::new(18, HealpixOrder::Ring).unwrap());
        let h30 = ConservativeGrid::Healpix(HealpixGridSpec::new(30, HealpixOrder::Ring).unwrap());

        for (label, src, tgt, check_per_cell) in [
            ("H32->LL90x180", &h32, &ll, true),
            ("LL90x180->H32", &ll, &h32, true),
            ("H18->H30", &h18, &h30, false),
        ] {
            let a_src = grid_cell_areas(src).unwrap();
            let a_tgt = grid_cell_areas(tgt).unwrap();

            let p1 = ConservativePlan::build(src, tgt).unwrap();
            let (rp, ci, w) = p1.sparse_csr().expect("expected SparseCsr");
            check_csr_conservation(label, rp, ci, w, &a_src, &a_tgt, check_per_cell);

            let p2 = Conservative2ndPlan::build(src, tgt).unwrap();
            let (rp2, ci2, w2, _m2) = p2.sparse_csr().expect("expected SparseCsr");
            check_csr_conservation(
                &format!("{label} (2nd)"),
                rp2,
                ci2,
                w2,
                &a_src,
                &a_tgt,
                check_per_cell,
            );

            // Also verify 2nd-order field integral conservation and constant preservation.
            let field: Vec<f64> = (0..a_src.len())
                .map(|i| 2.0 + ((i as f64) * 0.013).sin())
                .collect();
            let out = p2
                .apply_single_with_mode(
                    &field,
                    None,
                    SlopeLimiter::BarthJespersen,
                    MissingValueMode::default(),
                )
                .unwrap();
            let src_int: f64 = field.iter().zip(a_src.iter()).map(|(f, a)| f * a).sum();
            let tgt_int: f64 = out.iter().zip(a_tgt.iter()).map(|(f, a)| f * a).sum();
            let rel_int_err = (tgt_int - src_int).abs() / src_int.abs();
            let int_tol = if check_per_cell { 1.0e-14 } else { 1.0e-6 };
            assert!(
                rel_int_err < int_tol,
                "{label} (2nd): global integral rel err {rel_int_err:.3e} >= {int_tol:.1e}"
            );
        }

        // Cubed-sphere C32 -> C48.
        let c32_spec = CubedSphereSpec::new(
            32,
            CubedSphereLayout::Equiangular,
            fullpos_core::constants::RA,
        )
        .unwrap();
        let c48_spec = CubedSphereSpec::new(
            48,
            CubedSphereLayout::Equiangular,
            fullpos_core::constants::RA,
        )
        .unwrap();
        let c32_areas = c32_spec.cell_areas_sr();
        let c48_areas = c48_spec.cell_areas_sr();
        let cs = build_cubed_sphere_conservative_csr(
            &CubedSphereOrConservative::CubedSphere(c32_spec),
            &CubedSphereOrConservative::CubedSphere(c48_spec),
        )
        .unwrap();
        let rp_usize: Vec<usize> = cs.row_ptr.iter().map(|&v| v as usize).collect();
        check_csr_conservation(
            "C32->C48",
            &rp_usize,
            &cs.col_idx,
            &cs.weights,
            &c32_areas,
            &c48_areas,
            true,
        );
    }
}

//! Authentic ECMWF / ERA6 / Anemoi HEALPix (`H<N>`, `HN<N>`) grid specification,
//! ring/nested reordering (`eckit/geo/order/HEALPix`), pixel-angle mapping (Górski 2005),
//! bilinear ring weights, and spherical boundary polygons for conservative clipping.
//!
//! Reference conventions:
//! - `eckit::geo::grid::reduced::HEALPix` (`ring_cos_theta`, `ring_nlon`, `ring_lon0`)
//! - `eckit::geo::order::HEALPix` (`CodecFijNest`, `Renumber::ring_to_nest`, `nest_to_ring`)
//! - `atlas::grid::detail::grid::Healpix` (`H<n>` canonical naming)

#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
    )
)]

use core::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::streaming::{par_chunks_mut, STREAM_TILE_COLS};

use crate::error::{FullposError, Result};

const TWO_PI: f64 = 2.0 * PI;
const FOUR_PI: f64 = 4.0 * PI;
const HALF_PI: f64 = 0.5 * PI;

/// ECMWF HEALPix pixel ordering convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HealpixOrder {
    /// North-to-south iso-latitude ring ordering (GRIB2 `orderingConvention = "ring"`).
    Ring,
    /// Hierarchical Morton Z-order quadtree ordering (GRIB2 `orderingConvention = "nested"`).
    Nested,
}

impl HealpixOrder {
    /// Parse `"ring"` / `"r"` or `"nested"` / `"n"` (case-insensitive).
    pub fn parse(order: &str) -> Result<Self> {
        match order.trim().to_ascii_lowercase().as_str() {
            "ring" | "r" => Ok(Self::Ring),
            "nested" | "nest" | "n" => Ok(Self::Nested),
            other => Err(FullposError::InvalidGrid(format!(
                "unsupported HEALPix ordering {other:?}; expected 'ring' or 'nested'"
            ))),
        }
    }

    /// Canonical ECMWF string representation (`"ring"` or `"nested"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::Nested => "nested",
        }
    }
}

/// Validated descriptor for an ECMWF HEALPix global equal-area spherical grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HealpixGridSpec {
    /// Resolution parameter `Nside` (`>= 1`, must be a power of 2 for `Nested` ordering).
    pub nside: usize,
    /// Pixel ordering convention (`Ring` or `Nested`).
    pub order: HealpixOrder,
    /// Total number of iso-latitude rings (`4 * nside - 1`).
    pub nrings: usize,
    /// Total number of global pixels (`12 * nside * nside`).
    pub npoints: usize,
}

impl HealpixGridSpec {
    /// Construct and validate a [`HealpixGridSpec`].
    pub fn new(nside: usize, order: HealpixOrder) -> Result<Self> {
        if nside == 0 {
            return Err(FullposError::InvalidGrid(
                "HEALPix nside must be >= 1".to_string(),
            ));
        }
        if order == HealpixOrder::Nested && !nside.is_power_of_two() {
            return Err(FullposError::InvalidGrid(format!(
                "HEALPix nested ordering requires power-of-2 nside, got {nside}"
            )));
        }
        let nrings = nside
            .checked_mul(4)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| FullposError::InvalidGrid("HEALPix nside overflow".to_string()))?;
        let npoints = nside
            .checked_mul(nside)
            .and_then(|v| v.checked_mul(12))
            .ok_or_else(|| FullposError::InvalidGrid("HEALPix npix overflow".to_string()))?;
        Ok(Self {
            nside,
            order,
            nrings,
            npoints,
        })
    }

    /// Parse canonical ECMWF HEALPix grid names:
    /// `H<N>`, `HR<N>`, `H<N>R` (`Ring`), `HN<N>`, `H<N>N` (`Nested`), case-insensitive.
    pub fn parse(name: &str) -> Result<Self> {
        let trimmed = name.trim();
        let upper = trimmed.to_ascii_uppercase();
        let rest = upper.strip_prefix('H').ok_or_else(|| {
            FullposError::InvalidGrid(format!(
                "invalid HEALPix grid specifier {trimmed:?}: must start with 'H'"
            ))
        })?;
        let (order, digits) = if let Some(d) = rest.strip_prefix('N') {
            (HealpixOrder::Nested, d)
        } else if let Some(d) = rest.strip_prefix('R') {
            (HealpixOrder::Ring, d)
        } else if let Some(d) = rest.strip_suffix('N') {
            (HealpixOrder::Nested, d)
        } else if let Some(d) = rest.strip_suffix('R') {
            (HealpixOrder::Ring, d)
        } else {
            (HealpixOrder::Ring, rest)
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(FullposError::InvalidGrid(format!(
                "invalid HEALPix grid specifier {trimmed:?}"
            )));
        }
        let nside = digits.parse::<usize>().map_err(|_| {
            FullposError::InvalidGrid(format!("invalid HEALPix nside in {trimmed:?}"))
        })?;
        Self::new(nside, order)
    }

    /// Canonical ECMWF name (`H<N>` for Ring, `HN<N>` for Nested).
    pub fn canonical_name(self) -> String {
        match self.order {
            HealpixOrder::Ring => format!("H{}", self.nside),
            HealpixOrder::Nested => format!("HN{}", self.nside),
        }
    }

    /// Exact spherical solid angle of every pixel in steradians (`4π / npix`).
    #[inline]
    pub fn pixel_area_sr(self) -> f64 {
        FOUR_PI / (self.npoints as f64)
    }

    /// Number of polar-cap pixels per hemisphere (`2 * nside * (nside - 1)`).
    #[inline]
    pub const fn ncap(self) -> usize {
        2usize
            .saturating_mul(self.nside)
            .saturating_mul(self.nside.saturating_sub(1))
    }

    /// Number of longitude pixels on 0-based ring `j` (`0..nrings`, north-to-south).
    #[inline]
    pub const fn ring_nlon(self, j: usize) -> usize {
        if j < self.nside {
            4usize.saturating_mul(j.saturating_add(1))
        } else if j < 3usize.saturating_mul(self.nside) {
            4usize.saturating_mul(self.nside)
        } else {
            4usize.saturating_mul(
                4usize
                    .saturating_mul(self.nside)
                    .saturating_sub(1)
                    .saturating_sub(j),
            )
        }
    }

    /// Starting 0-based ring-ordered flat pixel offset of ring `j` (`0..=nrings`).
    #[inline]
    pub const fn ring_offset(self, j: usize) -> usize {
        if j < self.nside {
            2usize.saturating_mul(j).saturating_mul(j.saturating_add(1))
        } else if j <= 3usize.saturating_mul(self.nside) {
            self.ncap().saturating_add(
                j.saturating_add(1)
                    .saturating_sub(self.nside)
                    .saturating_mul(4)
                    .saturating_mul(self.nside),
            )
        } else {
            let rem = 4usize
                .saturating_mul(self.nside)
                .saturating_sub(1)
                .saturating_sub(j);
            self.npoints.saturating_sub(
                2usize
                    .saturating_mul(rem)
                    .saturating_mul(rem.saturating_add(1)),
            )
        }
    }

    /// Exact `z = sin(latitude) = cos(colatitude)` of 0-based ring `j` (`0..nrings`, north-to-south).
    #[inline]
    pub fn ring_z(self, j: usize) -> f64 {
        let r = j.saturating_add(1);
        let ns = self.nside;
        let two_ns = 2usize.saturating_mul(ns);
        if r == two_ns {
            return 0.0;
        }
        if r > two_ns {
            return -self.ring_z(
                4usize
                    .saturating_mul(ns)
                    .saturating_sub(2)
                    .saturating_sub(j),
            );
        }
        let nsf = ns as f64;
        if r < ns {
            let rf = r as f64;
            1.0 - (rf * rf) / (3.0 * nsf * nsf)
        } else {
            4usize
                .saturating_mul(ns)
                .saturating_sub(2usize.saturating_mul(r)) as f64
                / (3.0 * nsf)
        }
    }

    /// Exact latitude \[radians\] of 0-based ring `j`.
    #[inline]
    pub fn ring_lat_rad(self, j: usize) -> f64 {
        if j.saturating_add(1) == 2usize.saturating_mul(self.nside) {
            0.0
        } else {
            self.ring_z(j).clamp(-1.0, 1.0).asin()
        }
    }

    /// Longitudinal grid spacing `dλ` \[radians\] on 0-based ring `j`.
    #[inline]
    pub fn ring_dlon_rad(self, j: usize) -> f64 {
        TWO_PI / (self.ring_nlon(j) as f64)
    }

    /// Starting longitude `λ_0` \[radians\] of the first pixel on 0-based ring `j`
    /// (`eckit/geo/grid/reduced/HEALPix.cc:113`).
    #[inline]
    pub fn ring_lon0_rad(self, j: usize) -> f64 {
        let step = self.ring_dlon_rad(j);
        let half_shifted = j < self.nside
            || j >= 3usize.saturating_mul(self.nside)
            || (j.saturating_add(self.nside) & 1) == 1;
        if half_shifted {
            0.5 * step
        } else {
            0.0
        }
    }

    /// Return longitude counts per ring (`len == nrings`, north-to-south).
    pub fn ring_nlons(self) -> Vec<usize> {
        (0..self.nrings).map(|j| self.ring_nlon(j)).collect()
    }

    /// Return the `nrings` iso-latitude ring latitudes in degrees (north-to-south).
    pub fn ring_latitudes_deg(self) -> Vec<f64> {
        (0..self.nrings)
            .map(|j| self.ring_lat_rad(j).to_degrees())
            .collect()
    }

    /// Convert a Ring-ordered pixel index (`0..npix`) to `(ring_j, lon_idx, lat_rad, lon_rad)`.
    #[inline]
    #[expect(
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ipix < 12 * nside^2 <= usize::MAX guarantees all ring arithmetic and sqrt ring indices are non-negative and in-range"
    )]
    pub fn ring_pix_coords(self, ipix: usize) -> (usize, usize, f64, f64) {
        let ncap = self.ncap();
        let ns = self.nside;
        let (j, k_lon) = if ipix < ncap {
            let p = ipix + 1;
            let iring = (((p as f64) * 0.5).sqrt() - 0.5).floor() as usize + 1;
            // Exact integer step check (immune to float rounding near boundaries)
            let iring = if 2 * iring * (iring + 1) <= ipix {
                iring + 1
            } else if 2 * iring * (iring - 1) > ipix {
                iring - 1
            } else {
                iring
            };
            let j = iring - 1;
            (j, ipix - 2 * iring * (iring - 1))
        } else if ipix < self.npoints - ncap {
            let ip = ipix - ncap;
            let row = ip / (4 * ns);
            (ns - 1 + row, ip - row * 4 * ns)
        } else {
            let ip = self.npoints - 1 - ipix;
            let p = ip + 1;
            let iring_s = (((p as f64) * 0.5).sqrt() - 0.5).floor() as usize + 1;
            let iring_s = if 2 * iring_s * (iring_s + 1) <= ip {
                iring_s + 1
            } else if 2 * iring_s * (iring_s - 1) > ip {
                iring_s - 1
            } else {
                iring_s
            };
            let j = 4 * ns - 1 - iring_s;
            let start = self.ring_offset(j);
            (j, ipix - start)
        };
        let lat = self.ring_lat_rad(j);
        let lon = self.ring_lon0_rad(j) + (k_lon as f64) * self.ring_dlon_rad(j);
        (j, k_lon, lat, lon)
    }

    /// Return `(lat_rad, lon_rad)` for a pixel in the grid's native ordering (`Ring` or `Nested`).
    #[inline]
    pub fn pix2ang(self, ipix: usize) -> Result<(f64, f64)> {
        if ipix >= self.npoints {
            return Err(FullposError::InvalidArgument(format!(
                "HEALPix pixel index {ipix} out of bounds (npix={})",
                self.npoints
            )));
        }
        let rpix = match self.order {
            HealpixOrder::Ring => ipix,
            HealpixOrder::Nested => self.nest_to_ring(ipix),
        };
        let (_, _, lat, lon) = self.ring_pix_coords(rpix);
        Ok((lat, lon))
    }

    /// Full per-pixel `(latitudes_deg, longitudes_deg)` vectors in `0..360°` longitude
    /// and the grid's configured ordering (`Ring` or `Nested`).
    pub fn latlon_deg(self) -> (Vec<f64>, Vec<f64>) {
        let np = self.npoints;
        let mut ring_lats = Vec::with_capacity(np);
        let mut ring_lons = Vec::with_capacity(np);
        for j in 0..self.nrings {
            let lat_deg = self.ring_lat_rad(j).to_degrees();
            let nlon = self.ring_nlon(j);
            let step_deg = 360.0 / (nlon as f64);
            let lon0_deg = self.ring_lon0_rad(j).to_degrees();
            for k in 0..nlon {
                ring_lats.push(lat_deg);
                ring_lons.push(lon0_deg + (k as f64) * step_deg);
            }
        }
        match self.order {
            HealpixOrder::Ring => (ring_lats, ring_lons),
            HealpixOrder::Nested => {
                let nest_lats = (0..np).map(|n| ring_lats[self.nest_to_ring(n)]).collect();
                let nest_lons = (0..np).map(|n| ring_lons[self.nest_to_ring(n)]).collect();
                (nest_lats, nest_lons)
            }
        }
    }

    /// Find the nearest Ring-ordered pixel index for geographic coordinates `(lat_rad, lon_rad)`
    /// (Górski et al. 2005 exact analytic projection).
    #[inline]
    #[expect(
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "Górski analytic projection bounds ir, ip, jp, jm by nside where 12 * nside^2 <= usize::MAX"
    )]
    pub fn ang2pix_ring(self, lat_rad: f64, lon_rad: f64) -> usize {
        let z = lat_rad.sin().clamp(-1.0, 1.0);
        let za = z.abs();
        let phi = lon_rad.rem_euclid(TWO_PI);
        let raw_tt = phi / HALF_PI; // in [0, 4]
        let tt = if raw_tt >= 4.0 { 0.0 } else { raw_tt }; // in [0, 4)
        let nside = self.nside;
        let nsf = nside as f64;

        if za <= 2.0 / 3.0 {
            // Equatorial belt
            let temp1 = nsf * (0.5 + tt);
            let temp2 = nsf * 0.75 * z;
            let ns_i = nside as isize;
            let mut jp = (temp1 - temp2).floor() as isize;
            let mut jm = (temp1 + temp2).floor() as isize;

            let mut ir = ns_i + 1 + jp - jm; // 1..=2*nside+1
            if ir < 1 {
                // Near z = +2/3 and tt = k/nside - ulp, temp1 + temp2 can round up onto
                // an integer while temp1 - temp2 stays below k - nside, producing ir <= 0.
                jm = jp + ns_i;
                ir = 1;
            } else if ir > 2 * ns_i + 1 {
                // Near z = -2/3 and tt = k/nside - ulp, temp1 - temp2 can round up onto
                // an integer while temp1 + temp2 stays below k - nside, producing ir > 2*nside+1.
                jp = jm + ns_i;
                ir = 2 * ns_i + 1;
            }
            let ir = ir as usize;
            let kshift = 1 - (ir & 1);
            let nl4 = 4 * ns_i;
            let t1 = jp + jm - ns_i + kshift as isize + 1;
            let mut ip = if nside > 1 { t1.div_euclid(2) } else { t1 >> 1 };
            ip = ip.rem_euclid(nl4);

            let j = nside - 1 + (ir - 1);
            self.ring_offset(j) + ip as usize
        } else {
            // Polar caps
            let tp = tt - tt.floor();
            let tmp = nsf * (3.0 * (1.0 - za)).max(0.0).sqrt();
            let jp = (tp * tmp).floor() as isize;
            let jm = ((1.0 - tp) * tmp).floor() as isize;
            let ir = (jp + jm + 1).clamp(1, nside as isize) as usize;
            let ip = (tt * (ir as f64)).floor().rem_euclid((4 * ir) as f64) as usize;

            if z > 0.0 {
                2 * ir * (ir - 1) + ip
            } else {
                self.npoints - 2 * ir * (ir + 1) + ip
            }
        }
    }

    /// Find the nearest pixel index in the grid's configured ordering (`Ring` or `Nested`).
    #[inline]
    pub fn ang2pix(self, lat_rad: f64, lon_rad: f64) -> usize {
        let rpix = self.ang2pix_ring(lat_rad, lon_rad);
        match self.order {
            HealpixOrder::Ring => rpix,
            HealpixOrder::Nested => self.ring_to_nest(rpix),
        }
    }

    /// Checked variant of [`Self::ang2pix_ring`]: returns `None` when `lat_rad` or `lon_rad`
    /// is non-finite (`NaN` or `+/-inf`) instead of aliasing to pixel `npoints - 4`.
    #[inline]
    pub fn try_ang2pix_ring(self, lat_rad: f64, lon_rad: f64) -> Option<usize> {
        if !lat_rad.is_finite() || !lon_rad.is_finite() {
            return None;
        }
        Some(self.ang2pix_ring(lat_rad, lon_rad))
    }

    /// Checked variant of [`Self::ang2pix`]: returns `None` when `lat_rad` or `lon_rad`
    /// is non-finite (`NaN` or `+/-inf`).
    #[inline]
    pub fn try_ang2pix(self, lat_rad: f64, lon_rad: f64) -> Option<usize> {
        let rpix = self.try_ang2pix_ring(lat_rad, lon_rad)?;
        Some(match self.order {
            HealpixOrder::Ring => rpix,
            HealpixOrder::Nested => self.ring_to_nest(rpix),
        })
    }

    /// Exact 4-neighbor bilinear interpolation stencil on iso-latitude rings of a Ring-ordered
    /// HEALPix grid (`([p_nw, p_ne, p_sw, p_se], [w_nw, w_ne, w_sw, w_se])` with `sum(w) == 1`).
    ///
    /// Uses two bracketing iso-latitude rings (clamping cleanly inside polar rings when
    /// `|z| > ring_z(0)`). Returns Ring-ordered indices; callers convert via `ring_to_nest`
    /// if the input buffer uses `Nested` ordering.
    #[inline]
    #[expect(
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "ring indices are clamped to 0..nrings and rel is rem_euclid-normalized in [0, nlon)"
    )]
    pub fn ring_bilinear_weights(self, lat_rad: f64, lon_rad: f64) -> ([usize; 4], [f64; 4]) {
        let z = lat_rad.sin().clamp(-1.0, 1.0);
        let lat_clamped = z.asin();
        let phi = lon_rad.rem_euclid(TWO_PI);

        let nrings = self.nrings;
        let lat_n = self.ring_lat_rad(0);
        let lat_s = -lat_n;

        let (j_n, j_s, w_s) = if lat_clamped >= lat_n || nrings == 1 {
            (0usize, 0usize, 0.0)
        } else if lat_clamped <= lat_s {
            (nrings - 1, nrings - 1, 0.0)
        } else {
            // Monotonic descending ring_z -> locate enclosing ring index directly analytically
            let za = z.abs();
            let ns = self.nside as f64;
            let approx_r = if z > 2.0 / 3.0 {
                (3.0 * ns * ns * (1.0 - za)).max(0.0).sqrt()
            } else if z >= -2.0 / 3.0 {
                2.0 * ns - 1.5 * ns * z
            } else {
                4.0 * ns - (3.0 * ns * ns * (1.0 - za)).max(0.0).sqrt()
            };
            let mut j = (approx_r.floor() as isize - 1).clamp(0, (nrings - 2) as isize) as usize;
            while j + 1 < nrings - 1 && lat_clamped < self.ring_lat_rad(j + 1) {
                j += 1;
            }
            while j > 0 && lat_clamped > self.ring_lat_rad(j) {
                j -= 1;
            }
            let la = self.ring_lat_rad(j);
            let lb = self.ring_lat_rad(j + 1);
            let denom = la - lb;
            let t = if denom > 0.0 {
                ((la - lat_clamped) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (j, j + 1, t)
        };
        let w_n = 1.0 - w_s;

        let ring_pair = |j: usize| -> (usize, usize, f64, f64) {
            let nlon = self.ring_nlon(j);
            let dlon = self.ring_dlon_rad(j);
            let lon0 = self.ring_lon0_rad(j);
            let rel = (phi - lon0).rem_euclid(TWO_PI) / dlon;
            let k0_f = rel.floor();
            let frac = (rel - k0_f).clamp(0.0, 1.0);
            let k0 = (k0_f as usize) % nlon;
            let k1 = (k0 + 1) % nlon;
            let base = self.ring_offset(j);
            (base + k0, base + k1, 1.0 - frac, frac)
        };

        let (p_nw, p_ne, w_nw_x, w_ne_x) = ring_pair(j_n);
        let (p_sw, p_se, w_sw_x, w_se_x) = ring_pair(j_s);

        (
            [p_nw, p_ne, p_sw, p_se],
            [w_n * w_nw_x, w_n * w_ne_x, w_s * w_sw_x, w_s * w_se_x],
        )
    }

    /// Exact ECMWF `eckit/geo/order/HEALPix.cc` mapping: Ring pixel `0..npix` -> Nested pixel `0..npix`.
    /// Requires `nside.is_power_of_two()`.
    #[inline]
    #[expect(
        clippy::arithmetic_side_effects,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "rpix < npoints <= usize::MAX with power-of-2 nside keeps all eckit ring/face arithmetic non-negative and in-bounds"
    )]
    pub fn ring_to_nest(self, rpix: usize) -> usize {
        debug_assert!(self.nside.is_power_of_two());
        assert!(
            rpix < self.npoints,
            "ring pixel index {rpix} out of bounds (npoints={})",
            self.npoints
        );
        if self.nside == 1 {
            return rpix;
        }
        let ns = self.nside;
        let ncap = self.ncap();
        let k = ns.trailing_zeros();

        let to_nest =
            |f: usize, ring_1: isize, nring: isize, phi_1: isize, shift: isize| -> usize {
                let r = (((2 + (f >> 2)) << k) as isize) - ring_1 - 1;
                let mut p = 2 * phi_1 - (PLL[f] as isize) * nring - shift - 1;
                let ns_i = ns as isize;
                if p >= 2 * ns_i {
                    p -= 8 * ns_i;
                }
                let i = ((r + p) >> 1) as usize;
                let j = ((r - p) >> 1) as usize;
                fij_to_nest(f, i, j, k)
            };

        if rpix < ncap {
            let mut nring = ((1 + isqrt(2 * rpix + 1)) >> 1) as isize;
            while (2 * nring * (nring - 1)) as usize > rpix {
                nring -= 1;
            }
            while (2 * nring * (nring + 1)) as usize <= rpix {
                nring += 1;
            }
            let phi_1 = 1 + (rpix as isize) - 2 * nring * (nring - 1);
            let f = ((phi_1 - 1) / nring) as usize;
            to_nest(f, nring, nring, phi_1, 0)
        } else if rpix >= self.npoints - ncap {
            let rem = self
                .npoints
                .checked_sub(rpix)
                .and_then(|d| d.checked_mul(2))
                .and_then(|v| v.checked_sub(1))
                .unwrap_or(0);
            let mut nring = ((1 + isqrt(rem)) >> 1) as isize;
            while self
                .npoints
                .saturating_sub(2 * nring as usize * (nring as usize + 1))
                > rpix
            {
                nring += 1;
            }
            while self
                .npoints
                .saturating_sub(2 * nring as usize * (nring as usize - 1))
                <= rpix
            {
                nring -= 1;
            }
            let phi_1 =
                1 + (rpix as isize) + 2 * nring * (nring - 1) + 4 * nring - (self.npoints as isize);
            let ring_1 = (4 * ns as isize) - nring;
            let f = ((phi_1 - 1) / nring) as usize + 8;
            to_nest(f, ring_1, nring, phi_1, 0)
        } else {
            let ip = rpix - ncap;
            let tmp = ip >> (k + 2);
            let nring = ns as isize;
            let phi_1 = (ip - tmp * 4 * ns + 1) as isize;
            let ring_1 = (tmp + ns) as isize;
            let ifm = 1 + ((phi_1 - 1 - ((1 + tmp as isize) >> 1)) >> k);
            let ifp = 1 + ((phi_1 - 1 - ((1 - tmp as isize + 2 * ns as isize) >> 1)) >> k);
            let f = if ifp == ifm {
                (ifp | 4) as usize
            } else if ifp < ifm {
                ifp as usize
            } else {
                (ifm + 8) as usize
            };
            to_nest(f, ring_1, nring, phi_1, ring_1 & 1)
        }
    }

    /// Exact ECMWF `eckit/geo/order/HEALPix.cc` mapping: Nested pixel `0..npix` -> Ring pixel `0..npix`.
    /// Requires `nside.is_power_of_two()`.
    #[inline]
    #[expect(
        clippy::arithmetic_side_effects,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "npix < npoints <= usize::MAX with power-of-2 nside keeps all eckit face-to-ring arithmetic non-negative and in-bounds"
    )]
    pub fn nest_to_ring(self, npix: usize) -> usize {
        debug_assert!(self.nside.is_power_of_two());
        assert!(
            npix < self.npoints,
            "nested pixel index {npix} out of bounds (npoints={})",
            self.npoints
        );
        if self.nside == 1 {
            return npix;
        }
        let ns = self.nside;
        let ncap = self.ncap();
        let k = ns.trailing_zeros();
        let (f, i, j) = nest_to_fij(npix, k);

        let to_ring_local = |f: usize, i: usize, j: usize, nring: usize, shift: isize| -> usize {
            let q = (nring >> 2) as isize;
            let r =
                ((PLL[f] as isize) * q + (i as isize) - (j as isize) + 1 + shift).div_euclid(2) - 1;
            if r < 0 {
                (r + (4 * ns) as isize) as usize
            } else {
                r as usize
            }
        };

        let ring = ((f >> 2) + 2) * ns - i - j - 1;
        if ring < ns {
            let nring = 4 * ring;
            let r0 = 2 * ring * (ring - 1);
            r0 + to_ring_local(f, i, j, nring, 0)
        } else if ring < 3 * ns {
            let nring = 4 * ns;
            let r0 = ncap + (ring - ns) * nring;
            let shift = ((ring - ns) & 1) as isize;
            r0 + to_ring_local(f, i, j, nring, shift)
        } else {
            let n = 4 * ns - ring;
            let nring = 4 * n;
            let r0 = self.npoints - 2 * n * (n + 1);
            r0 + to_ring_local(f, i, j, nring, 0)
        }
    }

    /// Compute the exact 4 spherical corners `(z = sin φ, λ)` of Ring pixel `rpix`
    /// in counter-clockwise order in `(λ, z)` (`[North, West, South, East]`, returned
    /// with unwrapped `λ` around center `λ_c` for seam-aware Sutherland–Hodgman clipping).
    pub fn pixel_corners_z_lon_ring(self, rpix: usize) -> [(f64, f64); 4] {
        let (j, k_lon, _, _) = self.ring_pix_coords(rpix);
        let ns = self.nside;
        let (face, ix, iy) = self.ring_pix_to_fij_general(rpix);

        // 4 corners on base face `face` ordered counter-clockwise in `(λ, z)`:
        // North `(ix+1, iy+1)`, West `(ix, iy+1)`, South `(ix, iy)`, East `(ix+1, iy)`.
        let pts = [
            fij_corner_to_z_lon(ns, face, ix.saturating_add(1), iy.saturating_add(1)),
            fij_corner_to_z_lon(ns, face, ix, iy.saturating_add(1)),
            fij_corner_to_z_lon(ns, face, ix, iy),
            fij_corner_to_z_lon(ns, face, ix.saturating_add(1), iy),
        ];

        // Unwrap longitudes cleanly relative to pixel center longitude.
        let center_lon = self.ring_lon0_rad(j) + (k_lon as f64) * self.ring_dlon_rad(j);
        let mut out = [(0.0_f64, 0.0_f64); 4];
        for (idx, &(z_c, mut lam)) in pts.iter().enumerate() {
            if (z_c.abs() - 1.0).abs() <= 1.0e-14 {
                // North/South pole degenerate vertex: align longitude to center_lon so polygon stays flat in `(z, λ)`.
                lam = center_lon;
            } else {
                while lam - center_lon > PI {
                    lam -= TWO_PI;
                }
                while lam - center_lon < -PI {
                    lam += TWO_PI;
                }
            }
            out[idx] = (z_c, lam);
        }
        out
    }

    /// Exact general Górski `(face, ix, iy)` decomposition valid for ANY `nside >= 1`
    /// (both power-of-2 and odd/arbitrary `nside`), used for exact pixel boundary corners.
    #[inline]
    #[expect(
        clippy::arithmetic_side_effects,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "rpix < npoints <= usize::MAX guarantees non-negative ix, iy < nside and ir >= 1"
    )]
    pub fn ring_pix_to_fij_general(self, rpix: usize) -> (usize, usize, usize) {
        let ns = self.nside as isize;
        let ncap = self.ncap();
        let (face, ring_1, nring, phi_1, shift) = if rpix < ncap {
            let (j, k_lon, _, _) = self.ring_pix_coords(rpix);
            let ir = (j + 1) as isize;
            let f = k_lon / (ir as usize);
            (f.min(3), ir, ir, (k_lon + 1) as isize, 0_isize)
        } else if rpix >= self.npoints - ncap {
            let (j, k_lon, _, _) = self.ring_pix_coords(rpix);
            let ir = (4 * self.nside - 1 - j) as isize;
            let ring_1 = 4 * ns - ir;
            let f = (k_lon / (ir as usize)).min(3) + 8;
            (f, ring_1, ir, (k_lon + 1) as isize, 0_isize)
        } else {
            let ip = rpix - ncap;
            let tmp = ip / (4 * self.nside);
            let phi_1 = (ip - tmp * 4 * self.nside + 1) as isize;
            let ring_1 = (tmp + self.nside) as isize;
            let kshift = (ring_1 - ns) & 1;
            // Exact Górski / healpix_cxx equatorial face selection valid for ALL `nside >= 1`
            let ire = ring_1 - ns + 1;
            let irm = 2 * ns + 2 - ire;
            let ifm = (phi_1 - (ire >> 1) + ns - 1).div_euclid(ns);
            let ifp = (phi_1 - (irm >> 1) + ns - 1).div_euclid(ns);
            let f = if ifp == ifm {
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
            (f, ring_1, ns, phi_1, kshift)
        };
        let r = ((2 + (face >> 2)) as isize) * ns - ring_1 - 1;
        let mut p = 2 * phi_1 - (PLL[face] as isize) * nring - shift - 1;
        if p >= 2 * ns {
            p -= 8 * ns;
        }
        let ix = ((r + p) >> 1) as usize;
        let iy = ((r - p) >> 1) as usize;
        (face, ix, iy)
    }
}

/// Górski et al. (2005) forward projection of base-face grid corner `(ix, iy) in [0, nside]^2`
/// onto spherical `(z = sin φ, λ)` coordinates.
#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_wrap,
    reason = "nside, face <= 11, and ix, iy <= nside fit comfortably within isize"
)]
pub fn fij_corner_to_z_lon(nside: usize, face: usize, ix: usize, iy: usize) -> (f64, f64) {
    let nsf = nside as f64;
    let jr = ((face >> 2) + 2) as isize * (nside as isize) - (ix as isize) - (iy as isize);
    let (z, nr) = if jr < nside as isize {
        let jrf = jr as f64;
        (1.0 - (jrf * jrf) / (3.0 * nsf * nsf), jrf)
    } else if jr > 3 * (nside as isize) {
        let jm = (4 * (nside as isize) - jr) as f64;
        ((jm * jm) / (3.0 * nsf * nsf) - 1.0, jm)
    } else {
        let jrf = jr as f64;
        ((4.0 * nsf - 2.0 * jrf) / (3.0 * nsf), nsf)
    };

    let jp_half = (PLL[face] as f64) * nr + (ix as f64) - (iy as f64);
    let phi = if nr <= 0.0 {
        0.0
    } else {
        (jp_half * (PI / (4.0 * nr))).rem_euclid(TWO_PI)
    };
    (z.clamp(-1.0, 1.0), phi)
}

type HealpixLutKey = (usize, bool);

struct HealpixLutEntry {
    key: HealpixLutKey,
    bytes: usize,
    last_used: u64,
    lut: Arc<Vec<u32>>,
}

#[derive(Default)]
struct HealpixLutCacheInner {
    entries: Vec<HealpixLutEntry>,
    total_bytes: usize,
    clock: u64,
}

struct HealpixLutCache {
    max_entries: AtomicUsize,
    max_bytes: AtomicUsize,
    inner: Mutex<HealpixLutCacheInner>,
}

impl HealpixLutCache {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: AtomicUsize::new(max_entries.max(1)),
            max_bytes: AtomicUsize::new(max_bytes.max(1)),
            inner: Mutex::new(HealpixLutCacheInner::default()),
        }
    }

    fn evict_one_lru(guard: &mut HealpixLutCacheInner, evicted: &mut Vec<Arc<Vec<u32>>>) -> bool {
        if let Some((evict_idx, _)) = guard
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
        {
            let removed = guard.entries.swap_remove(evict_idx);
            guard.total_bytes = guard.total_bytes.saturating_sub(removed.bytes);
            evicted.push(removed.lut);
            true
        } else {
            false
        }
    }

    fn evict_excess(
        guard: &mut HealpixLutCacheInner,
        max_entries: usize,
        max_bytes: usize,
        evicted: &mut Vec<Arc<Vec<u32>>>,
    ) {
        while guard.entries.len() > max_entries {
            if !Self::evict_one_lru(guard, evicted) {
                break;
            }
        }
        while guard.entries.len() > 1 && guard.total_bytes > max_bytes {
            if !Self::evict_one_lru(guard, evicted) {
                break;
            }
        }
    }

    fn get(&self, key: HealpixLutKey) -> Option<Arc<Vec<u32>>> {
        let mut guard = self.inner.lock().ok()?;
        let next_tick = guard.clock.wrapping_add(1);
        let mut hit = None;
        for entry in &mut guard.entries {
            if entry.key == key {
                entry.last_used = next_tick;
                hit = Some(Arc::clone(&entry.lut));
                break;
            }
        }
        if hit.is_some() {
            guard.clock = next_tick;
        }
        hit
    }

    fn insert_or_get(&self, key: HealpixLutKey, lut: Arc<Vec<u32>>, bytes: usize) -> Arc<Vec<u32>> {
        let mut evicted = Vec::new();
        let result = if let Ok(mut guard) = self.inner.lock() {
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if let Some(existing) = guard.entries.iter_mut().find(|e| e.key == key) {
                existing.last_used = tick;
                Arc::clone(&existing.lut)
            } else {
                let cap = self.max_entries.load(Ordering::Relaxed).max(1);
                let byte_cap = self.max_bytes.load(Ordering::Relaxed).max(1);
                while guard.entries.len() >= cap {
                    if !Self::evict_one_lru(&mut guard, &mut evicted) {
                        break;
                    }
                }
                guard.total_bytes = guard.total_bytes.saturating_add(bytes);
                guard.entries.push(HealpixLutEntry {
                    key,
                    bytes,
                    last_used: tick,
                    lut: Arc::clone(&lut),
                });
                while guard.entries.len() > 1 && guard.total_bytes > byte_cap {
                    if !Self::evict_one_lru(&mut guard, &mut evicted) {
                        break;
                    }
                }
                lut
            }
        } else {
            lut
        };
        drop(evicted);
        result
    }

    fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        let cap = max_entries.max(1);
        let byte_cap = max_bytes.max(1);
        self.max_entries.store(cap, Ordering::Relaxed);
        self.max_bytes.store(byte_cap, Ordering::Relaxed);
        let mut evicted = Vec::new();
        if let Ok(mut guard) = self.inner.lock() {
            Self::evict_excess(&mut guard, cap, byte_cap, &mut evicted);
        }
        drop(evicted);
    }

    fn total_bytes(&self) -> usize {
        self.inner.lock().map_or(0, |g| g.total_bytes)
    }

    fn clear(&self) {
        let mut evicted = Vec::new();
        if let Ok(mut guard) = self.inner.lock() {
            evicted.extend(guard.entries.drain(..).map(|e| e.lut));
            guard.total_bytes = 0;
        }
        drop(evicted);
    }
}

static GLOBAL_HEALPIX_LUT_CACHE: OnceLock<HealpixLutCache> = OnceLock::new();

fn global_healpix_lut_cache() -> &'static HealpixLutCache {
    GLOBAL_HEALPIX_LUT_CACHE.get_or_init(|| {
        HealpixLutCache::new(
            crate::runtime_config::healpix_coord_cache_size(),
            crate::runtime_config::horizontal_cache_max_bytes(),
        )
    })
}

/// Clear all cached HEALPix ring/nested reorder lookup tables.
pub fn clear_healpix_lut_cache() {
    if let Some(cache) = GLOBAL_HEALPIX_LUT_CACHE.get() {
        cache.clear();
    }
}

/// Return the estimated memory footprint (in bytes) of cached HEALPix reorder lookup tables.
#[inline]
pub fn cached_healpix_lut_bytes() -> usize {
    GLOBAL_HEALPIX_LUT_CACHE
        .get()
        .map_or(0, HealpixLutCache::total_bytes)
}

/// Synchronize the HEALPix LUT cache entry and byte limits from [`crate::runtime_config`].
pub fn sync_healpix_lut_cache_limit() {
    if let Some(cache) = GLOBAL_HEALPIX_LUT_CACHE.get() {
        cache.set_limits(
            crate::runtime_config::healpix_coord_cache_size(),
            crate::runtime_config::horizontal_cache_max_bytes(),
        );
    }
}

fn get_or_build_healpix_lut(spec: HealpixGridSpec, ring_to_nested: bool) -> Arc<Vec<u32>> {
    let key = (spec.nside, ring_to_nested);
    let cache = global_healpix_lut_cache();
    if let Some(hit) = cache.get(key) {
        return hit;
    }
    let lut = Arc::new(build_healpix_lut(spec, ring_to_nested));
    let bytes = lut.capacity().saturating_mul(core::mem::size_of::<u32>());
    cache.insert_or_get(key, lut, bytes)
}

struct HealpixReorderPlan {
    ring_to_nested: bool,
    par: bool,
    lut: Option<Arc<Vec<u32>>>,
}

#[inline(never)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "caller checks u32::try_from(spec.npoints).is_ok() before building u32 LUT"
)]
fn build_healpix_lut(spec: HealpixGridSpec, ring_to_nested: bool) -> Vec<u32> {
    let np = spec.npoints;
    let par = crate::streaming::should_parallelize(np);
    let tile = STREAM_TILE_COLS.saturating_mul(4);
    let mut lut = Vec::with_capacity(np);
    {
        let spare = &mut lut.spare_capacity_mut()[..np];
        if ring_to_nested {
            par_chunks_mut(spare, tile, par, |start, chunk| {
                for (k, dst) in chunk.iter_mut().enumerate() {
                    dst.write(spec.nest_to_ring(start.saturating_add(k)) as u32);
                }
            });
        } else {
            par_chunks_mut(spare, tile, par, |start, chunk| {
                for (k, dst) in chunk.iter_mut().enumerate() {
                    dst.write(spec.ring_to_nest(start.saturating_add(k)) as u32);
                }
            });
        }
    }
    // SAFETY: `par_chunks_mut` partitions `spare[..np]` into disjoint contiguous chunks
    // covering every index `0..np`, and every slot is initialized via `MaybeUninit::write`.
    unsafe {
        lut.set_len(np);
    }
    lut
}

#[inline(never)]
fn prepare_healpix_reorder(
    val_len: usize,
    nfields: usize,
    spec: HealpixGridSpec,
    to_order: HealpixOrder,
) -> Result<Option<HealpixReorderPlan>> {
    let np = spec.npoints;
    let expected = nfields
        .checked_mul(np)
        .ok_or_else(|| FullposError::InvalidArgument("HEALPix buffer size overflow".to_string()))?;
    if val_len != expected {
        return Err(FullposError::DimensionMismatch {
            expected: expected.to_string(),
            actual: val_len.to_string(),
        });
    }
    if spec.order == to_order || np == 0 || nfields == 0 {
        return Ok(None);
    }
    if !spec.nside.is_power_of_two() {
        return Err(FullposError::InvalidGrid(format!(
            "HEALPix nested reordering requires power-of-2 nside, got {}",
            spec.nside
        )));
    }
    let ring_to_nested = matches!(
        (spec.order, to_order),
        (HealpixOrder::Ring, HealpixOrder::Nested)
    );
    let par = crate::streaming::should_parallelize(expected);
    let lut = if u32::try_from(np).is_ok() {
        Some(get_or_build_healpix_lut(spec, ring_to_nested))
    } else {
        None
    };
    Ok(Some(HealpixReorderPlan {
        ring_to_nested,
        par,
        lut,
    }))
}

#[inline(never)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "prepare_healpix_reorder guarantees np >= 1 and values.len() == nfields * np"
)]
fn reorder_width<W: Copy + Send + Sync>(
    values: &[W],
    spec: HealpixGridSpec,
    plan: &HealpixReorderPlan,
) -> Vec<W> {
    let np = spec.npoints;
    let expected = values.len();
    let tile = STREAM_TILE_COLS * 4;

    // Cached `u32` LUT path (`np <= u32::MAX`): field-tiled parallel writes with zero per-pixel division.
    if let Some(lut) = plan.lut.as_deref() {
        let lut_slice = lut.as_slice();
        let mut out = Vec::with_capacity(expected);
        {
            let spare = &mut out.spare_capacity_mut()[..expected];
            par_chunks_mut(spare, np, plan.par, |field_start, field_out| {
                let src = &values[field_start..field_start + np];
                par_chunks_mut(field_out, tile, plan.par, |pix_start, chunk| {
                    let lut_chunk = &lut_slice[pix_start..pix_start + chunk.len()];
                    for (dst, &src_idx) in chunk.iter_mut().zip(lut_chunk.iter()) {
                        dst.write(src[src_idx as usize]);
                    }
                });
            });
        }
        // SAFETY: outer `par_chunks_mut` covers all `nfields` fields of length `np` disjointly
        // (`nfields * np == expected`), and inner `par_chunks_mut` initializes every slot via `MaybeUninit::write`.
        unsafe {
            out.set_len(expected);
        }
        return out;
    }

    // Ultra-large grid fallback (`np > u32::MAX`): compute index on the fly with zero LUT RAM and zero division.
    let mut out = Vec::with_capacity(expected);
    {
        let spare = &mut out.spare_capacity_mut()[..expected];
        if plan.ring_to_nested {
            par_chunks_mut(spare, np, plan.par, |field_start, field_out| {
                let src = &values[field_start..field_start + np];
                par_chunks_mut(field_out, tile, plan.par, |pix_start, chunk| {
                    for (k, dst) in chunk.iter_mut().enumerate() {
                        dst.write(src[spec.nest_to_ring(pix_start + k)]);
                    }
                });
            });
        } else {
            par_chunks_mut(spare, np, plan.par, |field_start, field_out| {
                let src = &values[field_start..field_start + np];
                par_chunks_mut(field_out, tile, plan.par, |pix_start, chunk| {
                    for (k, dst) in chunk.iter_mut().enumerate() {
                        dst.write(src[spec.ring_to_nest(pix_start + k)]);
                    }
                });
            });
        }
    }
    // SAFETY: outer and inner `par_chunks_mut` partition `spare[..expected]` disjointly and
    // initialize every slot via `MaybeUninit::write`.
    unsafe {
        out.set_len(expected);
    }
    out
}

/// Permute a batch `(nfields, npix)` of HEALPix fields between `Ring` and `Nested` ordering.
pub fn healpix_reorder_batch<T: Copy + Send + Sync>(
    values: &[T],
    nfields: usize,
    spec: HealpixGridSpec,
    to_order: HealpixOrder,
) -> Result<Vec<T>> {
    #[repr(C, align(4))]
    #[derive(Clone, Copy)]
    struct Raw4([std::mem::MaybeUninit<u8>; 4]);

    #[repr(C, align(8))]
    #[derive(Clone, Copy)]
    struct Raw8([std::mem::MaybeUninit<u8>; 8]);

    let Some(plan) = prepare_healpix_reorder(values.len(), nfields, spec, to_order)? else {
        return Ok(values.to_vec());
    };
    let size = std::mem::size_of::<T>();
    let align = std::mem::align_of::<T>();
    if size == 4 && align == std::mem::align_of::<Raw4>() && !std::mem::needs_drop::<T>() {
        // SAFETY: `T` is `Copy` with identical 4-byte size/alignment to `Raw4`, `MaybeUninit<u8>`
        // preserves uninitialized padding bytes and pointer provenance without inspecting bits, and
        // `reorder_width` returns a `Vec<Raw4>` matching `Vec<T>`'s allocator layout.
        let src =
            unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<Raw4>(), values.len()) };
        let mut out = std::mem::ManuallyDrop::new(reorder_width(src, spec, &plan));
        // SAFETY: `out` has identical 4-byte size, alignment, and non-drop layout as `T`,
        // and ownership was transferred into `ManuallyDrop` to prevent double-free.
        return Ok(unsafe {
            Vec::from_raw_parts(out.as_mut_ptr().cast::<T>(), out.len(), out.capacity())
        });
    }
    if size == 8 && align == std::mem::align_of::<Raw8>() && !std::mem::needs_drop::<T>() {
        // SAFETY: `T` is `Copy` with identical 8-byte size/alignment to `Raw8`, `MaybeUninit<u8>`
        // preserves uninitialized padding bytes and pointer provenance without inspecting bits, and
        // `reorder_width` returns a `Vec<Raw8>` matching `Vec<T>`'s allocator layout.
        let src =
            unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<Raw8>(), values.len()) };
        let mut out = std::mem::ManuallyDrop::new(reorder_width(src, spec, &plan));
        // SAFETY: `out` has identical 8-byte size, alignment, and non-drop layout as `T`,
        // and ownership was transferred into `ManuallyDrop` to prevent double-free.
        return Ok(unsafe {
            Vec::from_raw_parts(out.as_mut_ptr().cast::<T>(), out.len(), out.capacity())
        });
    }
    Ok(reorder_width(values, spec, &plan))
}

const PLL: [usize; 12] = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];

const NEST_MASKS: [u64; 6] = [
    0x0000_0000_ffff_ffff,
    0x0000_ffff_0000_ffff,
    0x00ff_00ff_00ff_00ff,
    0x0f0f_0f0f_0f0f_0f0f,
    0x3333_3333_3333_3333,
    0x5555_5555_5555_5555,
];

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Morton bit interleave fits within usize width for valid HEALPix pixel indices"
)]
fn nest_encode_bits(n: usize) -> usize {
    let mut b = (n as u64) & NEST_MASKS[0];
    b = (b ^ (b << 16)) & NEST_MASKS[1];
    b = (b ^ (b << 8)) & NEST_MASKS[2];
    b = (b ^ (b << 4)) & NEST_MASKS[3];
    b = (b ^ (b << 2)) & NEST_MASKS[4];
    b = (b ^ (b << 1)) & NEST_MASKS[5];
    b as usize
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "NEST_MASKS[0] is 32 bits wide so decoded coordinate always fits in usize"
)]
fn nest_decode_bits(n: usize) -> usize {
    let mut b = (n as u64) & NEST_MASKS[5];
    b = (b ^ (b >> 1)) & NEST_MASKS[4];
    b = (b ^ (b >> 2)) & NEST_MASKS[3];
    b = (b ^ (b >> 4)) & NEST_MASKS[2];
    b = (b ^ (b >> 8)) & NEST_MASKS[1];
    b = (b ^ (b >> 16)) & NEST_MASKS[0];
    b as usize
}

#[inline]
fn fij_to_nest(f: usize, i: usize, j: usize, k: u32) -> usize {
    let shift = 2u32.saturating_mul(k);
    (f << shift) | nest_encode_bits(i) | (nest_encode_bits(j) << 1)
}

#[inline]
fn nest_to_fij(mut n: usize, k: u32) -> (usize, usize, usize) {
    let shift = 2u32.saturating_mul(k);
    let f = n >> shift;
    n &= (1_usize << shift).saturating_sub(1);
    let i = nest_decode_bits(n);
    let j = nest_decode_bits(n >> 1);
    (f, i, j)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "sqrt(n + 0.5) is strictly positive and bounded by sqrt(usize::MAX)"
)]
fn isqrt(n: usize) -> usize {
    (n as f64 + 0.5).sqrt() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn healpix_parse_canonical_ecmwf_names() {
        let g1 = HealpixGridSpec::parse("H32").unwrap();
        assert_eq!(g1.nside, 32);
        assert_eq!(g1.order, HealpixOrder::Ring);
        assert_eq!(g1.nrings, 127);
        assert_eq!(g1.npoints, 12 * 32 * 32);
        assert_eq!(g1.canonical_name(), "H32");

        let g2 = HealpixGridSpec::parse("hn64").unwrap();
        assert_eq!(g2.nside, 64);
        assert_eq!(g2.order, HealpixOrder::Nested);
        assert_eq!(g2.canonical_name(), "HN64");

        let g3 = HealpixGridSpec::parse("H12R").unwrap();
        assert_eq!(g3.nside, 12);
        assert_eq!(g3.order, HealpixOrder::Ring);
        assert_eq!(g3.npoints, 12 * 144);

        // Nested requires power of 2
        assert!(HealpixGridSpec::parse("HN12").is_err());
        assert!(HealpixGridSpec::parse("H0").is_err());
        assert!(HealpixGridSpec::parse("O32").is_err());
    }

    #[test]
    fn healpix_ring_geometry_symmetry_and_area() {
        for &ns in &[1usize, 2, 4, 12, 32] {
            let g = HealpixGridSpec::new(ns, HealpixOrder::Ring).unwrap();
            let sum_nlon: usize = (0..g.nrings).map(|j| g.ring_nlon(j)).sum();
            assert_eq!(sum_nlon, g.npoints);
            assert_eq!(g.ring_offset(g.nrings), g.npoints);
            assert!((g.pixel_area_sr() * g.npoints as f64 - FOUR_PI).abs() < 1.0e-15);

            for j in 0..g.nrings {
                let sym = g.nrings - 1 - j;
                assert!((g.ring_z(j) + g.ring_z(sym)).abs() < 1.0e-15);
                assert_eq!(g.ring_nlon(j), g.ring_nlon(sym));
                assert!((g.ring_lon0_rad(j) - g.ring_lon0_rad(sym)).abs() < 1.0e-15);
            }
            assert_eq!(g.ring_z(2 * ns - 1), 0.0);
        }
    }

    #[test]
    fn healpix_ring_nested_bijection_and_ang2pix_roundtrip() {
        for &ns in &[1usize, 2, 4, 8, 16] {
            let g = HealpixGridSpec::new(ns, HealpixOrder::Ring).unwrap();
            let mut seen_nest = vec![false; g.npoints];
            for r in 0..g.npoints {
                let n = g.ring_to_nest(r);
                assert!(n < g.npoints);
                assert!(!seen_nest[n], "collision at ns={ns} n={n}");
                seen_nest[n] = true;
                assert_eq!(g.nest_to_ring(n), r, "inverse mismatch ns={ns} r={r}");
                let (f_gen, ix_gen, iy_gen) = g.ring_pix_to_fij_general(r);
                let (f_bit, ix_bit, iy_bit) = nest_to_fij(n, ns.trailing_zeros());
                assert_eq!((f_gen, ix_gen, iy_gen), (f_bit, ix_bit, iy_bit));

                let (lat, lon) = g.pix2ang(r).unwrap();
                assert_eq!(g.ang2pix_ring(lat, lon), r, "ang2pix failed ns={ns} r={r}");
            }
        }
    }

    #[test]
    fn healpix_nested_quadtree_parent_child_geometric_consistency() {
        let fine = HealpixGridSpec::new(8, HealpixOrder::Nested).unwrap();
        let coarse = HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap();
        for n_fine in 0..fine.npoints {
            let (lat, lon) = fine.pix2ang(n_fine).unwrap();
            let n_parent = coarse.ang2pix(lat, lon);
            assert_eq!(
                n_parent,
                n_fine >> 2,
                "nested child {n_fine} expected parent {}, got {n_parent}",
                n_fine >> 2
            );
        }
    }

    #[test]
    fn healpix_bilinear_weights_exact_constants_and_bounds() {
        let g = HealpixGridSpec::new(8, HealpixOrder::Ring).unwrap();
        for &lat_d in &[-89.9_f64, -60.0, -23.5, 0.0, 35.0, 78.2, 89.9] {
            for &lon_d in &[0.0_f64, 22.5, 90.0, 180.0, 315.0, 359.9] {
                let (idx, w) = g.ring_bilinear_weights(lat_d.to_radians(), lon_d.to_radians());
                assert!((w.iter().sum::<f64>() - 1.0).abs() < 1.0e-14);
                for (&i, &wi) in idx.iter().zip(w.iter()) {
                    assert!(i < g.npoints);
                    assert!((0.0..=1.0 + 1.0e-14).contains(&wi));
                }
            }
        }
        // Evaluating at a pixel center returns that exact pixel with weight ~ 1.0
        for p in [0, 7, 100, 384, g.npoints - 1] {
            let (lat, lon) = g.pix2ang(p).unwrap();
            let (idx, w) = g.ring_bilinear_weights(lat, lon);
            let acc: f64 = idx
                .iter()
                .zip(w.iter())
                .map(|(&i, &wi)| if i == p { wi } else { 0.0 })
                .sum();
            assert!((acc - 1.0).abs() < 1.0e-12, "p={p} weight={acc}");
        }
    }

    #[test]
    fn healpix_pixel_corners_ccw_area_and_prime_meridian_seam() {
        for &ns in &[1usize, 2, 3, 4, 8] {
            let g = HealpixGridSpec::new(ns, HealpixOrder::Ring).unwrap();
            let exact_area = g.pixel_area_sr();
            let mut saw_prime_meridian = false;
            let mut saw_north_pole = false;
            let mut saw_south_pole = false;

            for r in 0..g.npoints {
                let (j, _k, lat_c, lon_c) = g.ring_pix_coords(r);
                let z_c = lat_c.sin();
                let corners = g.pixel_corners_z_lon_ring(r);

                // North >= West/East >= South in z
                assert!(
                    corners[0].0 >= corners[1].0 - 1.0e-14
                        && corners[0].0 >= corners[3].0 - 1.0e-14
                        && corners[2].0 <= corners[1].0 + 1.0e-14
                        && corners[2].0 <= corners[3].0 + 1.0e-14,
                    "z ordering invalid for ns={ns} r={r}: {corners:?}"
                );

                // Unwrapped longitudes stay tight around center_lon (no 2π wrap jumps)
                for &(zc, lam) in &corners {
                    assert!(
                        (-1.0 - 1.0e-15..=1.0 + 1.0e-15).contains(&zc),
                        "z out of bounds: {zc}"
                    );
                    assert!(
                        (lam - lon_c).abs() <= PI + 1.0e-12,
                        "unwrapped lon jump at ns={ns} r={r}: lon_c={lon_c}, corners={corners:?}"
                    );
                }
                if lon_c.abs() < 1.0e-12 || (TWO_PI - lon_c).abs() < 1.0e-12 {
                    saw_prime_meridian = true;
                    // Pixel centered at λ = 0 must straddle 0 symmetrically: West < 0 < East
                    assert!(
                        corners[1].1 < lon_c && corners[3].1 > lon_c,
                        "prime meridian pixel not unwrapped symmetrically at ns={ns} r={r}: {corners:?}"
                    );
                }
                if (corners[0].0 - 1.0).abs() < 1.0e-14 {
                    saw_north_pole = true;
                }
                if (corners[2].0 + 1.0).abs() < 1.0e-14 {
                    saw_south_pole = true;
                }

                // Signed shoelace area in (λ, z) must be strictly positive (CCW)
                let mut signed_2a = 0.0;
                for i in 0..4 {
                    let (z0, l0) = corners[i];
                    let (z1, l1) = corners[(i + 1) % 4];
                    signed_2a += l0 * z1 - l1 * z0;
                }
                let area = 0.5 * signed_2a;
                assert!(
                    area > 0.0,
                    "corners not CCW in (λ, z) for ns={ns} r={r}: area={area} corners={corners:?}"
                );

                // Center must lie within corner bounding box
                let z_min = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
                let z_max = corners
                    .iter()
                    .map(|c| c.0)
                    .fold(f64::NEG_INFINITY, f64::max);
                let l_min = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
                let l_max = corners
                    .iter()
                    .map(|c| c.1)
                    .fold(f64::NEG_INFINITY, f64::max);
                assert!(
                    z_c >= z_min - 1.0e-14 && z_c <= z_max + 1.0e-14,
                    "z_c outside bounds ns={ns} r={r}"
                );
                assert!(
                    lon_c >= l_min - 1.0e-14 && lon_c <= l_max + 1.0e-14,
                    "lon_c outside bounds ns={ns} r={r}"
                );

                // Strictly interior equatorial diamonds (all 4 corners in equatorial belt)
                // and pole-touching diamonds (ns >= 2) have exact planar (λ, z) area == 4π / npix.
                let is_equatorial_diamond = j >= ns && j < 3 * ns - 1;
                let is_pole_diamond = ns >= 2 && (j == 0 || j == g.nrings - 1);
                if is_equatorial_diamond || is_pole_diamond {
                    assert!(
                        (area - exact_area).abs() < 1.0e-14 * exact_area.max(1.0),
                        "area mismatch at ns={ns} r={r} j={j}: got {area}, expected {exact_area}"
                    );
                } else if ns == 1 && (j == 0 || j == 2) {
                    assert!(
                        (area - 0.25 * PI).abs() < 1.0e-14,
                        "ns=1 polar kite area mismatch at r={r}: got {area}"
                    );
                }
            }
            assert!(saw_prime_meridian && saw_north_pole && saw_south_pole);
        }
    }

    #[test]
    fn healpix_reorder_batch_single_multi_serial_and_parallel() {
        // Serial small grid (single + multi field, f32 & f64)
        let ring = HealpixGridSpec::new(4, HealpixOrder::Ring).unwrap();
        let nest = HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap();
        let (rlats, rlons) = ring.latlon_deg();
        let (nlats, nlons) = nest.latlon_deg();

        let n_from_r = healpix_reorder_batch(&rlats, 1, ring, HealpixOrder::Nested).unwrap();
        assert_eq!(n_from_r, nlats);
        let r_back = healpix_reorder_batch(&n_from_r, 1, nest, HealpixOrder::Ring).unwrap();
        assert_eq!(r_back, rlats);

        let mut two_f32: Vec<f32> = rlats.iter().map(|&v| v as f32).collect();
        two_f32.extend(rlons.iter().map(|&v| v as f32));
        let n_two = healpix_reorder_batch(&two_f32, 2, ring, HealpixOrder::Nested).unwrap();
        let expected_n0: Vec<f32> = nlats.iter().map(|&v| v as f32).collect();
        let expected_n1: Vec<f32> = nlons.iter().map(|&v| v as f32).collect();
        assert_eq!(&n_two[..ring.npoints], expected_n0.as_slice());
        assert_eq!(&n_two[ring.npoints..], expected_n1.as_slice());

        // Parallel threshold grid (`H64`: np = 49,152 >= PAR_WORK_THRESHOLD)
        let ring64 = HealpixGridSpec::new(64, HealpixOrder::Ring).unwrap();
        let nest64 = HealpixGridSpec::new(64, HealpixOrder::Nested).unwrap();
        let f1: Vec<f64> = (0..ring64.npoints).map(|i| i as f64).collect();
        let f1_n = healpix_reorder_batch(&f1, 1, ring64, HealpixOrder::Nested).unwrap();
        let f1_r = healpix_reorder_batch(&f1_n, 1, nest64, HealpixOrder::Ring).unwrap();
        assert_eq!(f1_r, f1);

        let mut f2 = f1.clone();
        f2.extend(f1.iter().map(|&v| -v - 1.0));
        let f2_n = healpix_reorder_batch(&f2, 2, ring64, HealpixOrder::Nested).unwrap();
        let f2_r = healpix_reorder_batch(&f2_n, 2, nest64, HealpixOrder::Ring).unwrap();
        assert_eq!(f2_r, f2);
    }

    #[test]
    fn healpix_reorder_batch_padded_types_preserve_roundtrip() {
        #[repr(C, align(4))]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Padded4(u8);

        #[repr(C, align(8))]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Padded8(u8, u32);

        assert_eq!(std::mem::size_of::<Padded4>(), 4);
        assert_eq!(std::mem::align_of::<Padded4>(), 4);
        assert_eq!(std::mem::size_of::<Padded8>(), 8);
        assert_eq!(std::mem::align_of::<Padded8>(), 8);

        let ring = HealpixGridSpec::new(4, HealpixOrder::Ring).unwrap();
        let nest = HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap();

        let p4: Vec<Padded4> = (0..ring.npoints)
            .map(|i| Padded4((i % 251) as u8))
            .collect();
        let p4_n = healpix_reorder_batch(&p4, 1, ring, HealpixOrder::Nested).unwrap();
        for i in 0..ring.npoints {
            assert_eq!(p4_n[i], p4[nest.nest_to_ring(i)]);
        }
        let p4_r = healpix_reorder_batch(&p4_n, 1, nest, HealpixOrder::Ring).unwrap();
        assert_eq!(p4_r, p4);

        let p8: Vec<Padded8> = (0..ring.npoints)
            .map(|i| Padded8((i % 251) as u8, (i * 17) as u32))
            .collect();
        let p8_n = healpix_reorder_batch(&p8, 1, ring, HealpixOrder::Nested).unwrap();
        for i in 0..ring.npoints {
            assert_eq!(p8_n[i], p8[nest.nest_to_ring(i)]);
        }
        let p8_r = healpix_reorder_batch(&p8_n, 1, nest, HealpixOrder::Ring).unwrap();
        assert_eq!(p8_r, p8);
    }

    #[test]
    fn try_ang2pix_rejects_non_finite_coordinates() {
        for order in [HealpixOrder::Ring, HealpixOrder::Nested] {
            let g = HealpixGridSpec::new(8, order).unwrap();
            assert_eq!(g.try_ang2pix_ring(f64::NAN, 0.0), None);
            assert_eq!(g.try_ang2pix_ring(0.0, f64::NAN), None);
            assert_eq!(g.try_ang2pix_ring(f64::NAN, f64::NAN), None);
            assert_eq!(g.try_ang2pix_ring(f64::INFINITY, 0.0), None);
            assert_eq!(g.try_ang2pix_ring(0.0, f64::NEG_INFINITY), None);
            assert_eq!(g.try_ang2pix(f64::NAN, f64::NAN), None);
            assert_eq!(g.try_ang2pix(f64::INFINITY, 1.0), None);
            assert!(g.try_ang2pix(0.25, 1.0).is_some());
        }
    }

    fn brute_nearest_ring_pixel(g: HealpixGridSpec, lat_rad: f64, lon_rad: f64) -> (usize, f64) {
        let (slat, clat) = lat_rad.sin_cos();
        let (slon, clon) = lon_rad.sin_cos();
        let x = clat * clon;
        let y = clat * slon;
        let z = slat;

        let mut best_dot = -2.0_f64;
        let mut best_pix = 0_usize;
        let mut p = 0_usize;
        for j in 0..g.nrings {
            let zj = g.ring_z(j);
            let cj = (1.0 - zj * zj).max(0.0).sqrt();
            let nlon = g.ring_nlon(j);
            let dlon = g.ring_dlon_rad(j);
            let lon0 = g.ring_lon0_rad(j);
            for k in 0..nlon {
                let lam = lon0 + (k as f64) * dlon;
                let (slam, clam) = lam.sin_cos();
                let dot = x * (cj * clam) + y * (cj * slam) + z * zj;
                if dot > best_dot {
                    best_dot = dot;
                    best_pix = p;
                }
                p += 1;
            }
        }
        (best_pix, best_dot.clamp(-1.0, 1.0))
    }

    fn sphere_dist(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
        let dlat = 0.5 * (lat2 - lat1);
        let dlon = 0.5 * (lon2 - lon1);
        let h = dlat.sin().powi(2) + lat1.cos() * lat2.cos() * dlon.sin().powi(2);
        2.0 * h.clamp(0.0, 1.0).sqrt().asin()
    }

    fn ulp_neighborhood(val: f64, radius: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(2 * radius + 1);
        let mut lo = val;
        for _ in 0..radius {
            lo = lo.next_down();
            out.push(lo);
        }
        out.push(val);
        let mut hi = val;
        for _ in 0..radius {
            hi = hi.next_up();
            out.push(hi);
        }
        out
    }

    #[test]
    fn healpix_ang2pix_z23_ulp_boundary_exhaustiveness_vs_nearest_center() {
        // Exact reproducer from #464: previously panicked on H2, hung in ring_to_nest on HN2,
        // and silently returned pixels 19..72 deg away on H4/HN4/H8+.
        let repro_lat = (-41.810314895778596_f64).to_radians();
        let repro_lon = 314.99999999999994_f64.to_radians();
        for &ns in &[1usize, 2, 3, 4, 8, 32] {
            let ring = HealpixGridSpec::new(ns, HealpixOrder::Ring).unwrap();
            for &(lat, lon) in &[
                (repro_lat, repro_lon),
                (-repro_lat, 134.99999999999997_f64.to_radians()),
                (repro_lat, 134.99999999999997_f64.to_radians()),
                (-repro_lat, repro_lon),
            ] {
                let rpix = ring.ang2pix_ring(lat, lon);
                assert!(rpix < ring.npoints);
                let (plat, plon) = ring.pix2ang(rpix).unwrap();
                let assigned_dot = (lat.sin() * plat.sin()
                    + lat.cos() * plat.cos() * (lon - plon).cos())
                .clamp(-1.0, 1.0);
                let (_bpix, max_dot) = brute_nearest_ring_pixel(ring, lat, lon);
                assert!(
                    (assigned_dot - max_dot).abs() < 1.0e-12,
                    "repro mismatch ns={ns}: assigned_dot={assigned_dot} max_dot={max_dot}"
                );
                if ns.is_power_of_two() {
                    let nest = HealpixGridSpec::new(ns, HealpixOrder::Nested).unwrap();
                    let npix = nest.ang2pix(lat, lon);
                    assert!(npix < nest.npoints);
                    assert_eq!(nest.nest_to_ring(npix), rpix);
                }
            }
        }

        // Exhaustive ULP neighborhood scan around |z| = 2/3 and tt = k/(2*nside), k*0.5.
        for &ns in &[1usize, 2, 3, 4, 8, 32] {
            let ring = HealpixGridSpec::new(ns, HealpixOrder::Ring).unwrap();
            let nest = ns
                .is_power_of_two()
                .then(|| HealpixGridSpec::new(ns, HealpixOrder::Nested).unwrap());
            let lat_pos_z23 = (2.0_f64 / 3.0_f64).asin();
            let lat_neg_z23 = -lat_pos_z23;

            let mut tt_samples: Vec<f64> = Vec::new();
            for k in 0..8 {
                tt_samples.push(0.5 * (k as f64));
            }
            if ns <= 8 {
                for k in 0..(8 * ns) {
                    tt_samples.push((k as f64) / ((2 * ns) as f64));
                }
            } else {
                for k in [0usize, 1, 2, ns, 2 * ns, 3 * ns, 4 * ns, 6 * ns, 7 * ns] {
                    tt_samples.push((k as f64) / ((2 * ns) as f64));
                }
            }

            // 1. Exact |z| = 2/3 must agree with brute-force nearest pixel center on S^2.
            for &lat in &[lat_pos_z23, lat_neg_z23] {
                for &tt_base in &tt_samples {
                    let lon_base = tt_base * HALF_PI;
                    for lon in ulp_neighborhood(lon_base, 2) {
                        let rpix = ring.ang2pix_ring(lat, lon);
                        assert!(rpix < ring.npoints);
                        let (plat, plon) = ring.pix2ang(rpix).unwrap();
                        let assigned_dot = (lat.sin() * plat.sin()
                            + lat.cos() * plat.cos() * (lon - plon).cos())
                        .clamp(-1.0, 1.0);
                        let (_bpix, max_dot) = brute_nearest_ring_pixel(ring, lat, lon);
                        assert!(
                            (assigned_dot - max_dot).abs() < 1.0e-12,
                            "z=+-2/3 mismatch ns={ns} lat={lat} lon={lon}: dot={assigned_dot} max={max_dot}"
                        );
                        if let Some(ng) = nest {
                            let npix = ng.ang2pix(lat, lon);
                            assert!(npix < ng.npoints);
                            assert_eq!(ng.nest_to_ring(npix), rpix);
                        }
                    }
                }
            }

            // 2. |z| = 2/3 +/- ULP neighborhoods: no out-of-bounds, no wrong-ring jump,
            //    and ring index stays within 1 ring of brute-force nearest center.
            let max_allowed_dist = 1.6 * (FOUR_PI / (ring.npoints as f64)).sqrt();
            for &lat0 in &[lat_pos_z23, lat_neg_z23] {
                for lat in ulp_neighborhood(lat0, 2) {
                    for &tt_base in &[0.0_f64, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5] {
                        for lon in ulp_neighborhood(tt_base * HALF_PI, 2) {
                            let rpix = ring.ang2pix_ring(lat, lon);
                            assert!(rpix < ring.npoints);
                            let (j_got, _, plat, plon) = ring.ring_pix_coords(rpix);
                            let (bpix, _) = brute_nearest_ring_pixel(ring, lat, lon);
                            let (j_best, _, _, _) = ring.ring_pix_coords(bpix);
                            assert!(
                                j_got.abs_diff(j_best) <= 1,
                                "ring jump ns={ns}: j_got={j_got} vs j_best={j_best}"
                            );
                            let d = sphere_dist(lat, lon, plat, plon);
                            assert!(
                                d <= max_allowed_dist,
                                "distance spike ns={ns}: d={d} > {max_allowed_dist}"
                            );
                            if let Some(ng) = nest {
                                let npix = ng.ang2pix(lat, lon);
                                assert!(npix < ng.npoints);
                                assert_eq!(ng.nest_to_ring(npix), rpix);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn ring_to_nest_oob_panics_cleanly_without_underflow_loop() {
        let g = HealpixGridSpec::new(2, HealpixOrder::Nested).unwrap();
        let _ = g.ring_to_nest(g.npoints + 3);
    }

    #[test]
    fn healpix_reorder_bit_exact_special_floats_f32_and_f64() {
        // Test both serial (H8) and parallel (H64) sizes, single-field and multi-field,
        // and both directions for strict 0.0 ULP bit-exact preservation including custom
        // NaN payloads, -0.0, +/-INFINITY, and subnormals.
        let special_f32: [f32; 8] = [
            f32::from_bits(0x7fc0_1234), // custom quiet NaN payload
            f32::from_bits(0x7f80_0001), // signaling-bit NaN payload
            f32::from_bits(0xffc0_cafe), // negative custom NaN payload
            -0.0_f32,
            0.0_f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x0000_0001), // smallest positive subnormal
        ];
        let special_f64: [f64; 8] = [
            f64::from_bits(0x7ff8_0000_0000_1234), // custom quiet NaN payload
            f64::from_bits(0x7ff0_0000_0000_0001), // signaling-bit NaN payload
            f64::from_bits(0xfff8_dead_beef_cafe), // negative custom NaN payload
            -0.0_f64,
            0.0_f64,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x0000_0000_0000_0001), // smallest positive subnormal
        ];

        for nside in [8usize, 64usize] {
            let ring = HealpixGridSpec::new(nside, HealpixOrder::Ring).unwrap();
            let nest = HealpixGridSpec::new(nside, HealpixOrder::Nested).unwrap();
            let np = ring.npoints;

            for nfields in [1usize, 3usize] {
                let vals32: Vec<f32> = (0..nfields * np)
                    .map(|idx| {
                        if idx % 7 == 0 {
                            special_f32[(idx / 7) % special_f32.len()]
                        } else {
                            (idx as f32) * 0.125 - 10.0
                        }
                    })
                    .collect();

                let n32 =
                    healpix_reorder_batch(&vals32, nfields, ring, HealpixOrder::Nested).unwrap();
                for f in 0..nfields {
                    for i in 0..np {
                        let got = n32[f * np + i].to_bits();
                        let exp = vals32[f * np + nest.nest_to_ring(i)].to_bits();
                        assert_eq!(got, exp, "f32 r->n bit mismatch nside={nside} f={f} i={i}");
                    }
                }
                let r32 = healpix_reorder_batch(&n32, nfields, nest, HealpixOrder::Ring).unwrap();
                for idx in 0..vals32.len() {
                    assert_eq!(
                        r32[idx].to_bits(),
                        vals32[idx].to_bits(),
                        "f32 roundtrip bit mismatch nside={nside} nfields={nfields} idx={idx}"
                    );
                }

                let vals64: Vec<f64> = (0..nfields * np)
                    .map(|idx| {
                        if idx % 7 == 0 {
                            special_f64[(idx / 7) % special_f64.len()]
                        } else {
                            (idx as f64) * 0.0625 - 25.0
                        }
                    })
                    .collect();

                let n64 =
                    healpix_reorder_batch(&vals64, nfields, ring, HealpixOrder::Nested).unwrap();
                for f in 0..nfields {
                    for i in 0..np {
                        let got = n64[f * np + i].to_bits();
                        let exp = vals64[f * np + nest.nest_to_ring(i)].to_bits();
                        assert_eq!(got, exp, "f64 r->n bit mismatch nside={nside} f={f} i={i}");
                    }
                }
                let r64 = healpix_reorder_batch(&n64, nfields, nest, HealpixOrder::Ring).unwrap();
                for idx in 0..vals64.len() {
                    assert_eq!(
                        r64[idx].to_bits(),
                        vals64[idx].to_bits(),
                        "f64 roundtrip bit mismatch nside={nside} nfields={nfields} idx={idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn healpix_reorder_fallback_no_lut_matches_reference() {
        let ring = HealpixGridSpec::new(64, HealpixOrder::Ring).unwrap();
        let nest = HealpixGridSpec::new(64, HealpixOrder::Nested).unwrap();
        let np = ring.npoints;
        let nfields = 3usize;
        let vals: Vec<f64> = (0..nfields * np).map(|i| i as f64).collect();

        for par in [false, true] {
            let plan_r2n = HealpixReorderPlan {
                ring_to_nested: true,
                par,
                lut: None,
            };
            let n_out = reorder_width(&vals, ring, &plan_r2n);
            for f in 0..nfields {
                for i in 0..np {
                    assert_eq!(
                        n_out[f * np + i].to_bits(),
                        vals[f * np + nest.nest_to_ring(i)].to_bits()
                    );
                }
            }

            let plan_n2r = HealpixReorderPlan {
                ring_to_nested: false,
                par,
                lut: None,
            };
            let r_out = reorder_width(&n_out, nest, &plan_n2r);
            assert_eq!(r_out, vals);
        }
    }

    #[test]
    fn healpix_lut_cache_lru_entry_and_byte_eviction() {
        let cache = HealpixLutCache::new(2, 1024);
        assert_eq!(cache.total_bytes(), 0);

        let a = Arc::new(vec![1_u32; 64]); // 256 bytes
        let b = Arc::new(vec![2_u32; 64]); // 256 bytes
        let c = Arc::new(vec![3_u32; 64]); // 256 bytes

        let a_ref = cache.insert_or_get((4, true), Arc::clone(&a), 256);
        assert!(Arc::ptr_eq(&a_ref, &a));
        assert_eq!(cache.total_bytes(), 256);

        let _ = cache.insert_or_get((8, true), Arc::clone(&b), 256);
        assert_eq!(cache.total_bytes(), 512);

        // Touch (4, true) so (8, true) becomes LRU.
        let hit = cache.get((4, true)).unwrap();
        assert!(Arc::ptr_eq(&hit, &a));

        // Insert (16, true) -> evicts (8, true) due to max_entries=2.
        let _ = cache.insert_or_get((16, true), Arc::clone(&c), 256);
        assert_eq!(cache.total_bytes(), 512);
        assert!(cache.get((4, true)).is_some());
        assert!(cache.get((16, true)).is_some());
        assert!(cache.get((8, true)).is_none());

        // Lower byte budget to 300 bytes -> evicts oldest entry, leaving only latest.
        cache.set_limits(2, 300);
        assert_eq!(cache.total_bytes(), 256);
        assert!(cache.get((16, true)).is_some());
        assert!(cache.get((4, true)).is_none());

        // Clear resets to 0.
        cache.clear();
        assert_eq!(cache.total_bytes(), 0);
        assert!(cache.get((16, true)).is_none());
    }

    #[test]
    fn healpix_reorder_edge_cases_and_errors() {
        let ring4 = HealpixGridSpec::new(4, HealpixOrder::Ring).unwrap();
        let nest4 = HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap();
        let np = ring4.npoints;

        // nfields == 0 returns empty Vec.
        let empty: Vec<f64> = Vec::new();
        assert_eq!(
            healpix_reorder_batch(&empty, 0, ring4, HealpixOrder::Nested).unwrap(),
            empty
        );

        // spec.order == to_order returns identical copy.
        let vals: Vec<f64> = (0..np).map(|i| i as f64).collect();
        assert_eq!(
            healpix_reorder_batch(&vals, 1, ring4, HealpixOrder::Ring).unwrap(),
            vals
        );
        assert_eq!(
            healpix_reorder_batch(&vals, 1, nest4, HealpixOrder::Nested).unwrap(),
            vals
        );

        // Non-power-of-two nside errors on ring <-> nested reorder.
        let ring3 = HealpixGridSpec::new(3, HealpixOrder::Ring).unwrap();
        let vals3 = vec![0.0_f64; ring3.npoints];
        assert!(matches!(
            healpix_reorder_batch(&vals3, 1, ring3, HealpixOrder::Nested),
            Err(FullposError::InvalidGrid(_))
        ));

        // Dimension mismatch errors.
        assert!(matches!(
            healpix_reorder_batch(&vals[..np - 1], 1, ring4, HealpixOrder::Nested),
            Err(FullposError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            healpix_reorder_batch(&vals, 2, ring4, HealpixOrder::Nested),
            Err(FullposError::DimensionMismatch { .. })
        ));
    }
}

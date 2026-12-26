//! OpenIFS CY49R1/CY50R1 3D Semi-Lagrangian point and trajectory interpolation.
//!
//! Reference upstream OpenIFS routines:
//! - `LAITLI` (`laitli.F90`): 8-point trilinear interpolation.
//! - `LAITLIF` (`laitlif.F90`, CY50R1): linear 3D/2D (`LD2D`) trilinear wrapper with
//!   optional COMAD deformation weights (`LDCOMAD` / `LASCAW`) and additive output (`LDADD`).
//! - `LAITRI` (`laitri.F90`): 32-point compact SL tricubic interpolation (`KQM=0`).
//! - `LAITRIQM3D` (`laitriqm3d.F90`): 32-point tricubic with 8-point Bermejo–Staniforth
//!   3D quasi-monotone limiter (`KQM=2`).
//! - `LAITVSPCQM` (`laitvspcqm.F90` + `suvsplip.F90` + `vspltrans` + `lascaw.F90`):
//!   vertical cubic B-spline (`SUVSPLIP` / `PVINTWS`) + horizontal 12-point cubic
//!   Lagrange with monotone vertical clamping and 8-point 3D quasi-monotone limiting.
//! - `LAITRI_WENO` (`laitri_weno.F90`): 56-point 3D WENO (`NEDER=1`, `alpha=2.0`) with
//!   `KQM=2` monotonicity safeguard.
//! - `LASCAW_VINTW` (`lascaw_vintw.F90`) and `SLEXTPOL` (`slextpol.F90`) for exact
//!   across-pole (`±90°`) and periodic (`0°/360°`, `±180°`) horizontal continuity.

use core::f64::consts::{FRAC_PI_2, PI};

use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

const TWO_PI: f64 = 2.0 * PI;
const WENO_EPS_MAX: f64 = 100.0 * f64::EPSILON;

/// Verbatim OpenIFS `LAITRI_WENO` `NEDER = 1` (`D1 + D2 + D3`) smoothness coefficients.
const WENO_ZC: [[f64; 10]; 3] = [
    [
        61.0 / 45.0,
        331.0 / 30.0,
        331.0 / 30.0,
        61.0 / 45.0,
        -141.0 / 20.0,
        179.0 / 30.0,
        -293.0 / 180.0,
        -1259.0 / 60.0,
        179.0 / 30.0,
        -141.0 / 20.0,
    ],
    [
        61.0 / 45.0,
        248.0 / 15.0,
        721.0 / 30.0,
        407.0 / 90.0,
        -553.0 / 60.0,
        103.0 / 10.0,
        -683.0 / 180.0,
        -2309.0 / 60.0,
        439.0 / 30.0,
        -1193.0 / 60.0,
    ],
    [
        407.0 / 90.0,
        721.0 / 30.0,
        248.0 / 15.0,
        61.0 / 45.0,
        -1193.0 / 60.0,
        439.0 / 30.0,
        -683.0 / 180.0,
        -2309.0 / 60.0,
        103.0 / 10.0,
        -553.0 / 60.0,
    ],
];

/// Supported OpenIFS CY49R1 3D Semi-Lagrangian interpolation kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sl3dMethod {
    /// 8-point trilinear (`LAITLI`).
    Linear,
    /// 32-point unconstrained tricubic (`LAITRI`, `KQM = 0`).
    Cubic,
    /// 32-point tricubic with 8-point Bermejo–Staniforth 3D QM limiter (`LAITRIQM3D`).
    CubicQm,
    /// Vertical cubic B-spline + horizontal 12-point cubic Lagrange + QM (`LAITVSPCQM`).
    Vspcqm,
    /// 56-point 3D WENO (`LAITRI_WENO`, `KQM = 2`).
    Weno,
}

/// Horizontal/3D stencil mode: full `O(h^4)` 64-point tensor-product vs OpenIFS compact 32/56-point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Sl3dStencil {
    /// Full 4x4 horizontal stencil on all vertical levels (64-pt tricubic, true `O(h^4)` in 3D).
    #[default]
    Full,
    /// Authentic OpenIFS compact SL stencil (32-pt `LAITRI`/`LAITRIQM3D`/`LAITVSPCQM`, 56-pt `LAITRI_WENO`).
    Compact,
}

impl Sl3dStencil {
    /// Parse a stencil name (`"full"`/`"64"` or `"compact"`/`"32"`).
    pub fn parse(stencil: &str) -> Result<Self> {
        let lower = stencil.trim().to_ascii_lowercase().replace('-', "_");
        match lower.as_str() {
            "full" | "full64" | "64" | "tensor" => Ok(Self::Full),
            "compact" | "compact32" | "32" | "56" | "openifs" => Ok(Self::Compact),
            _ => Err(FullposError::InvalidArgument(format!(
                "stencil must be 'full' or 'compact', got '{stencil}'"
            ))),
        }
    }
}

impl Sl3dMethod {
    /// Parse a 3D Semi-Lagrangian method name, also inferring OpenIFS compact stencil
    /// when OpenIFS routine names (`"laitri"`, `"laitriqm3d"`, `"laitvspcqm"`, `"laitri_weno"`)
    /// are requested explicitly.
    pub fn parse_with_default_stencil(method: &str) -> Result<(Self, Sl3dStencil)> {
        let lower = method.trim().to_ascii_lowercase().replace('-', "_");
        match lower.as_str() {
            "linear" | "trilinear" | "laitli" | "laitlif" => {
                Ok((Self::Linear, Sl3dStencil::Compact))
            }
            "cubic" | "tricubic" => Ok((Self::Cubic, Sl3dStencil::Full)),
            "laitri" => Ok((Self::Cubic, Sl3dStencil::Compact)),
            "cubic_qm" | "tricubic_qm" | "qm3d" => Ok((Self::CubicQm, Sl3dStencil::Full)),
            "laitriqm3d" => Ok((Self::CubicQm, Sl3dStencil::Compact)),
            "vspcqm" | "spline_qm" => Ok((Self::Vspcqm, Sl3dStencil::Full)),
            "laitvspcqm" => Ok((Self::Vspcqm, Sl3dStencil::Compact)),
            "weno" | "weno3d" => Ok((Self::Weno, Sl3dStencil::Full)),
            "laitri_weno" => Ok((Self::Weno, Sl3dStencil::Compact)),
            _ => Err(FullposError::InvalidArgument(format!(
                "method must be 'linear', 'cubic', 'cubic_qm', 'vspcqm', or 'weno', got '{method}'"
            ))),
        }
    }

    /// Parse a 3D Semi-Lagrangian method name.
    pub fn parse(method: &str) -> Result<Self> {
        Self::parse_with_default_stencil(method).map(|(m, _)| m)
    }
}

/// Vertical out-of-bounds handling policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Sl3dBounds {
    /// Clamp query vertical coordinates to `[z_min, z_max]`.
    #[default]
    Clamp,
    /// Linearly extrapolate in the vertical coordinate beyond boundary levels.
    Extrapolate,
    /// Return `NaN` for points outside `[z_min, z_max]`.
    Nan,
}

impl Sl3dBounds {
    /// Parse a vertical bounds policy string (`"clamp"`, `"extrapolate"`, `"nan"`).
    pub fn parse(bounds: &str) -> Result<Self> {
        let lower = bounds.trim().to_ascii_lowercase().replace('-', "_");
        match lower.as_str() {
            "clamp" | "clip" => Ok(Self::Clamp),
            "extrapolate" | "extrap" => Ok(Self::Extrapolate),
            "nan" | "mask" => Ok(Self::Nan),
            _ => Err(FullposError::InvalidArgument(format!(
                "bounds must be 'clamp', 'extrapolate', or 'nan', got '{bounds}'"
            ))),
        }
    }
}

/// Polar-extended horizontal row geometry (`SLEXTPOL`) for 3D SL interpolation.
///
/// Handles regular lat-lon, regular Gaussian (`F*`/`N*`), and reduced/octahedral
/// Gaussian (`O*`/`N*`) source grids, including ascending-latitude source arrays
/// without requiring a full-volume Python copy (`lat_reversed`).
#[derive(Debug, Clone)]
pub struct Sl3dHorizontalGrid {
    /// Total number of source horizontal grid points per vertical level.
    pub npts_horiz: usize,
    /// Number of real source latitude rings.
    pub nlat: usize,
    /// Virtual latitudes in radians, strictly decreasing (`len == nlat + 4`).
    vlat: Vec<f64>,
    /// Whether virtual row crosses a pole (requiring `+pi` longitude shift).
    lon_shift_pi: Vec<bool>,
    /// `nloen / (2 * pi)` for each virtual row.
    zlsdepi: Vec<f64>,
    /// Number of longitude points on each virtual row.
    nloen: Vec<usize>,
    /// Physical flat offset into a single level for each virtual row.
    row_offsets: Vec<usize>,
    /// First-longitude origin in radians (`0.0` for `[0, 2*pi)`).
    lon0_rad: f64,
    /// Fast O(1) `SUHOW1` latitude estimate factor `nlat / pi`.
    p4jp: f64,
}

impl Sl3dHorizontalGrid {
    /// Build a polar-extended horizontal descriptor from `nloen` (north-to-south)
    /// and `src_lats_rad` (strictly monotonic: decreasing if `!lat_reversed`, or
    /// increasing if `lat_reversed`).
    pub fn new(
        nloen: &[usize],
        src_lats_rad: &[f64],
        lon0_rad: f64,
        lat_reversed: bool,
    ) -> Result<Self> {
        let nlat = nloen.len();
        if nlat == 0 {
            return Err(FullposError::InvalidGrid(
                "nloen must contain at least one latitude ring".to_string(),
            ));
        }
        if src_lats_rad.len() != nlat {
            return Err(FullposError::dim_mismatch(
                format!("{nlat} source latitudes"),
                format!("{} source latitudes", src_lats_rad.len()),
            ));
        }
        if !lon0_rad.is_finite() {
            return Err(FullposError::InvalidGrid(
                "lon0_rad must be finite".to_string(),
            ));
        }

        let mut phys_offsets = Vec::with_capacity(nlat);
        let mut offset = 0_usize;
        for (j, &count) in nloen.iter().enumerate() {
            if count == 0 {
                return Err(FullposError::InvalidGrid(format!(
                    "nloen[{j}] must be positive, got 0"
                )));
            }
            phys_offsets.push(offset);
            offset = offset.checked_add(count).ok_or_else(|| {
                FullposError::InvalidGrid("horizontal grid point count overflows usize".to_string())
            })?;
        }

        // Normalize source latitudes into strictly decreasing north-to-south order,
        // mapping logical row `r` to physical memory row `phys_r`.
        let mut n2s_lats = Vec::with_capacity(nlat);
        let mut n2s_nloen = Vec::with_capacity(nlat);
        let mut n2s_offsets = Vec::with_capacity(nlat);
        for r in 0..nlat {
            let phys_r = if lat_reversed { nlat - 1 - r } else { r };
            let lat = src_lats_rad[phys_r];
            if !lat.is_finite() {
                return Err(FullposError::InvalidGrid(format!(
                    "source_lats[{phys_r}] is not finite: {lat}"
                )));
            }
            if r > 0 && lat >= n2s_lats[r - 1] {
                return Err(FullposError::InvalidGrid(
                    "source_lats must be strictly monotonic".to_string(),
                ));
            }
            n2s_lats.push(lat);
            n2s_nloen.push(nloen[phys_r]);
            n2s_offsets.push(phys_offsets[phys_r]);
        }

        let pad = 2_usize;
        let vlen = nlat + 2 * pad;
        let mut vlat = vec![0.0_f64; vlen];
        let mut src_row = vec![0_usize; vlen];
        let mut lon_shift_pi = vec![false; vlen];

        for r in 0..nlat {
            vlat[r + pad] = n2s_lats[r];
            src_row[r + pad] = r;
        }

        if nlat == 1 {
            let lat0 = n2s_lats[0];
            for k in 1..=pad {
                vlat[pad - k] = lat0 + (k as f64);
                src_row[pad - k] = 0;
                vlat[pad + k] = lat0 - (k as f64);
                src_row[pad + k] = 0;
            }
        } else {
            let dlat_north = n2s_lats[0] - n2s_lats[1];
            let north_gap = FRAC_PI_2 - n2s_lats[0];
            let near_north_pole = north_gap <= 1.5 * dlat_north || (nlat == 2 && n2s_lats[0] > 0.0);

            for k in 1..=pad {
                let dst = pad - k;
                if near_north_pole {
                    let mirror_r = if north_gap > 1.0e-12 { k - 1 } else { k };
                    if mirror_r < nlat {
                        vlat[dst] = PI - n2s_lats[mirror_r];
                        src_row[dst] = mirror_r;
                        lon_shift_pi[dst] = true;
                    } else {
                        let step = vlat[dst + 1] - vlat[dst + 2];
                        vlat[dst] = vlat[dst + 1] + step.max(dlat_north);
                        src_row[dst] = nlat - 1;
                        lon_shift_pi[dst] = north_gap > 1.0e-12;
                    }
                } else {
                    vlat[dst] = n2s_lats[0] + (k as f64) * dlat_north;
                    src_row[dst] = 0;
                }
            }

            let dlat_south = n2s_lats[nlat - 2] - n2s_lats[nlat - 1];
            let south_gap = n2s_lats[nlat - 1] + FRAC_PI_2;
            let near_south_pole =
                south_gap <= 1.5 * dlat_south || (nlat == 2 && n2s_lats[nlat - 1] < 0.0);

            for k in 1..=pad {
                let dst = pad + nlat - 1 + k;
                if near_south_pole {
                    let offset_k = if south_gap > 1.0e-12 { k } else { k + 1 };
                    if offset_k <= nlat {
                        let mirror_r = nlat - offset_k;
                        vlat[dst] = -PI - n2s_lats[mirror_r];
                        src_row[dst] = mirror_r;
                        lon_shift_pi[dst] = true;
                    } else {
                        let step = vlat[dst - 2] - vlat[dst - 1];
                        vlat[dst] = vlat[dst - 1] - step.max(dlat_south);
                        src_row[dst] = 0;
                        lon_shift_pi[dst] = south_gap > 1.0e-12;
                    }
                } else {
                    vlat[dst] = n2s_lats[nlat - 1] - (k as f64) * dlat_south;
                    src_row[dst] = nlat - 1;
                }
            }
        }

        let mut zlsdepi = Vec::with_capacity(vlen);
        let mut ext_nloen = Vec::with_capacity(vlen);
        let mut ext_offsets = Vec::with_capacity(vlen);
        for &r in &src_row {
            let n = n2s_nloen[r];
            ext_nloen.push(n);
            ext_offsets.push(n2s_offsets[r]);
            zlsdepi.push((n as f64) / TWO_PI);
        }

        Ok(Self {
            npts_horiz: offset,
            nlat,
            vlat,
            lon_shift_pi,
            zlsdepi,
            nloen: ext_nloen,
            row_offsets: ext_offsets,
            lon0_rad,
            p4jp: (nlat as f64) / PI,
        })
    }

    #[inline]
    fn locate_vkla(&self, plat: f64) -> usize {
        if self.nlat == 1 {
            return 2;
        }
        let min_vkla = 1_usize;
        let max_vkla = self.nlat + 1;
        let izlat_1based = (self.p4jp * (FRAC_PI_2 - plat) + 0.75) as isize;
        let v_izlat = (izlat_1based + 1).clamp(min_vkla as isize, (max_vkla + 1) as isize) as usize;
        let guess = if self.vlat[v_izlat] >= plat {
            v_izlat
        } else {
            v_izlat.saturating_sub(1)
        };
        if guess >= min_vkla
            && guess <= max_vkla
            && self.vlat[guess] >= plat
            && plat > self.vlat[guess + 1]
        {
            return guess;
        }
        if plat >= self.vlat[min_vkla] {
            return min_vkla;
        }
        if plat <= self.vlat[max_vkla + 1] {
            return max_vkla;
        }
        let mut lo = min_vkla;
        let mut hi = max_vkla;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if self.vlat[mid] >= plat {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    #[inline]
    fn row_zloo(&self, vrow: usize, zloo_base: f64) -> f64 {
        if self.lon_shift_pi[vrow] {
            let shifted = zloo_base + PI;
            if shifted >= TWO_PI {
                shifted - TWO_PI
            } else {
                shifted
            }
        } else {
            zloo_base
        }
    }

    #[inline]
    fn row_lon_4(&self, vr: usize, zloo_base: f64) -> ([u32; 4], f64) {
        let n = self.nloen[vr];
        let off = self.row_offsets[vr];
        let zloo = self.row_zloo(vr, zloo_base);
        let zlo = zloo * self.zlsdepi[vr];
        let mut ilo = zlo as usize;
        let mut d = zlo - (ilo as f64);
        if ilo >= n {
            ilo %= n;
            d = 0.0;
        }
        let i1 = ilo;
        let i0 = if i1 == 0 { n - 1 } else { i1 - 1 };
        let i2 = if i1 + 1 == n { 0 } else { i1 + 1 };
        let i3 = (i1 + 2) % n;
        (
            [
                (off + i0) as u32,
                (off + i1) as u32,
                (off + i2) as u32,
                (off + i3) as u32,
            ],
            d,
        )
    }

    #[inline]
    fn row_lon_2(&self, vr: usize, zloo_base: f64) -> ([u32; 2], f64) {
        let n = self.nloen[vr];
        let off = self.row_offsets[vr];
        let zloo = self.row_zloo(vr, zloo_base);
        let zlo = zloo * self.zlsdepi[vr];
        let mut ilo = zlo as usize;
        let mut d = zlo - (ilo as f64);
        if ilo >= n {
            ilo %= n;
            d = 0.0;
        }
        let i1 = ilo;
        let i2 = if i1 + 1 == n { 0 } else { i1 + 1 };
        ([(off + i1) as u32, (off + i2) as u32], d)
    }
}

#[inline]
fn normalize_lon_rad(plon: f64) -> f64 {
    let mut zloo = plon % TWO_PI;
    if zloo < 0.0 {
        zloo += TWO_PI;
    }
    if zloo >= TWO_PI {
        zloo = 0.0;
    }
    zloo
}

/// Verbatim OpenIFS `LASCAW_CLO` 4-point uniform cubic Lagrange weights for nodes `{-1, 0, 1, 2}`
/// evaluated at `d in [0, 1]`.
#[inline]
fn cubic_lagrange_uniform_weights(d: f64) -> [f64; 4] {
    let w1 = 0.5 * (d + 1.0) * (d - 1.0) * (d - 2.0);
    let w2 = -0.5 * (d + 1.0) * d * (d - 2.0);
    let w3 = (1.0 / 6.0) * (d + 1.0) * d * (d - 1.0);
    let w0 = 1.0 - w1 - w2 - w3;
    [w0, w1, w2, w3]
}

/// Verbatim OpenIFS `SUHSLMER` / `LASCAW_VINTW` 4-point non-uniform cubic Lagrange weights.
#[inline]
fn cubic_lagrange_nonuniform_weights(y: f64, y0: f64, y1: f64, y2: f64, y3: f64) -> [f64; 4] {
    let d1 = y0 - y1;
    let d2 = y0 - y2;
    let d3 = y0 - y3;
    let d4 = y1 - y2;
    let d5 = y1 - y3;
    let d6 = y2 - y3;

    let ripi1 = -1.0 / (d1 * d4 * d5);
    let ripi2 = 1.0 / (d2 * d4 * d6);
    let ripi3 = -1.0 / (d3 * d5 * d6);

    let g0 = y - y0;
    let g1 = y - y1;
    let g2 = y - y2;
    let g3 = y - y3;

    let w1 = g0 * g2 * g3 * ripi1;
    let w2 = g0 * g1 * g3 * ripi2;
    let w3 = g0 * g1 * g2 * ripi3;
    let w0 = 1.0 - w1 - w2 - w3;
    [w0, w1, w2, w3]
}

/// Verbatim OpenIFS `SUVSLETA` + `LASCAW` 6-node WENO weights for non-uniform vertical levels.
#[inline]
fn weno_nonuniform_weights(y: f64, ys: [f64; 6]) -> ([[f64; 3]; 3], [f64; 3]) {
    let wc = cubic_lagrange_nonuniform_weights(y, ys[1], ys[2], ys[3], ys[4]);
    let wl = cubic_lagrange_nonuniform_weights(y, ys[2], ys[3], ys[4], ys[5]);
    let wu = cubic_lagrange_nonuniform_weights(y, ys[0], ys[1], ys[2], ys[3]);

    let zd1 = ys[0] - ys[4];
    let zd2 = ys[0] - ys[5];
    let zd3 = ys[1] - ys[4];
    let zd4 = ys[1] - ys[5];
    let zd5 = ys[1] - ys[0];

    let gamma3 = 1.0 / (zd1 * zd2);
    let gamma2 = 1.0 / (zd2 * zd4);
    let gamma1 = (1.0 - (zd3 * zd4) / (zd1 * zd2)) / (zd5 * zd4);

    let c1 = gamma1 * (y - ys[0]) * (y - ys[5]);
    let c2 = gamma2 * (y - ys[0]) * (y - ys[1]);
    let c3 = gamma3 * (y - ys[4]) * (y - ys[5]);

    (
        [
            [wc[1], wc[2], wc[3]],
            [wl[1], wl[2], wl[3]],
            [wu[1], wu[2], wu[3]],
        ],
        [c1, c2, c3],
    )
}

#[inline]
fn weno_smoothness_beta(k: usize, y0: f64, y1: f64, y2: f64, y3: f64) -> f64 {
    // Shift by y1 so smoothness indicators depend strictly on differences and avoid cancellation
    // under large constant background offsets (e.g. T ~ 300 K or geopotential ~ 1e5).
    let d0 = y0 - y1;
    let d2 = y2 - y1;
    let d3 = y3 - y1;
    let c = &WENO_ZC[k];
    (c[0] * d3 * d3
        + c[1] * d2 * d2
        + c[3] * d0 * d0
        + c[4] * d3 * d2
        + c[6] * d3 * d0
        + c[8] * d2 * d0)
        .max(0.0)
}

#[inline]
fn weno_combine_vertical(z: [f64; 6], p: [f64; 3], pcw: [f64; 3], clamp_vert: bool) -> f64 {
    let b0 = weno_smoothness_beta(0, z[1], z[2], z[3], z[4]);
    let b1 = weno_smoothness_beta(1, z[2], z[3], z[4], z[5]);
    let b2 = weno_smoothness_beta(2, z[0], z[1], z[2], z[3]);

    let weno_eps = fullpos_core::runtime_config::weno_eps();
    let s0 = b0 + weno_eps;
    let s1 = b1 + weno_eps;
    let s2 = b2 + weno_eps;
    let d0 = (s0 * s0).max(WENO_EPS_MAX);
    let d1 = (s1 * s1).max(WENO_EPS_MAX);
    let d2 = (s2 * s2).max(WENO_EPS_MAX);

    let ww0 = pcw[0] / d0;
    let ww1 = pcw[1] / d1;
    let ww2 = pcw[2] / d2;
    let inv_s = 1.0 / (ww0 + ww1 + ww2);
    let w0 = ww0 * inv_s;
    let w1 = ww1 * inv_s;

    let val = w0 * (p[0] - p[2]) + w1 * (p[1] - p[2]) + p[2];
    if clamp_vert {
        let lo = z[2].min(z[3]);
        let hi = z[2].max(z[3]);
        val.clamp(lo, hi)
    } else {
        val
    }
}

/// OpenIFS CY49R1 `SUVSPLIP` + `VSPLTRANS` precomputed cubic B-spline solver.
///
/// Internally always operates in strictly ascending coordinate order `v_asc[0..nlev]`
/// (`v_flipped` indicates whether `k_asc` maps to `nlev - 1 - k_asc` in input `data`).
#[derive(Debug, Clone)]
struct SplineSetup {
    nlev: usize,
    v_asc: Vec<f64>,
    v_flipped: bool,
    /// `RFVV[jk_idx][piece][coeff]` for `jk in -1..=nlev+2` (`len = nlev + 4`),
    /// where `piece in 0..4` (`1..=4` in Fortran) and `coeff in 0..4` (degree 0..3).
    rfvv: Vec<[[f64; 4]; 4]>,
    /// Tridiagonal band for `nlev >= 3`: `(lower, diag, upper)` with `len == nlev`.
    tri_lower: Vec<f64>,
    tri_diag: Vec<f64>,
    tri_upper: Vec<f64>,
    /// Boundary reconstruction coefficients `RVSPC(2), RVSPC(3), RVSPC(6), RVSPC(7)`.
    rvspc_c0_1: f64,
    rvspc_c0_2: f64,
    rvspc_cn1_m1: f64,
    rvspc_cn1_0: f64,
}

impl SplineSetup {
    fn build(v_raw: &[f64]) -> Result<Self> {
        let nlev = v_raw.len();
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "vertical levels must not be empty".to_string(),
            ));
        }
        let v_flipped = nlev >= 2 && v_raw[1] < v_raw[0];
        let v_asc: Vec<f64> = if v_flipped {
            v_raw.iter().copied().rev().collect()
        } else {
            v_raw.to_vec()
        };
        for i in 1..nlev {
            if v_asc[i] <= v_asc[i - 1] {
                return Err(FullposError::InvalidArgument(
                    "vertical coordinates must be strictly monotonic".to_string(),
                ));
            }
        }
        if nlev < 3 {
            return Ok(Self {
                nlev,
                v_asc,
                v_flipped,
                rfvv: Vec::new(),
                tri_lower: Vec::new(),
                tri_diag: Vec::new(),
                tri_upper: Vec::new(),
                rvspc_c0_1: 0.0,
                rvspc_c0_2: 0.0,
                rvspc_cn1_m1: 0.0,
                rvspc_cn1_0: 0.0,
            });
        }

        // Knot spacings ZDELTA(-3..=nlev+4) stored at index `delta_idx = jk + 3`.
        let mut delta = vec![0.0_f64; nlev + 8];
        let d_top = v_asc[1] - v_asc[0];
        let d_bot = v_asc[nlev - 1] - v_asc[nlev - 2];
        delta[0] = d_top;
        delta[1] = d_top;
        delta[2] = d_top;
        delta[3] = d_top;
        for jk in 1..nlev {
            delta[jk + 3] = v_asc[jk] - v_asc[jk - 1];
        }
        for jk in nlev..=(nlev + 4) {
            delta[jk + 3] = d_bot;
        }

        let mut rfvv = vec![[[0.0_f64; 4]; 4]; nlev + 4];
        let zbmax = 4.0 / 6.0;
        for (jk_off, rfvv_slot) in rfvv.iter_mut().enumerate() {
            let jk = (jk_off as isize) - 1; // -1..=nlev+2
            let d1 = delta[(jk - 2 + 3) as usize];
            let d2 = delta[(jk - 1 + 3) as usize];
            let d3 = delta[(jk + 3) as usize];
            let d4 = delta[(jk + 1 + 3) as usize];

            let a13 = d3 * d3 * d3;
            let a14 = d4 * d4 * d4 + 3.0 * d3 * d4 * d4 + 3.0 * d3 * d3 * d4;
            let a21 = d1 * d1 + 2.0 * d1 * d2;
            let a22 = d2 * d2;
            let a23 = d3 * d3;
            let a24 = d4 * d4 + 2.0 * d3 * d4;
            let a31 = d1;
            let a32 = d2;
            let a33 = -d3;
            let a34 = -d4;
            let a41 = d1 * d1 * d1 + 3.0 * d1 * d1 * d2 + 3.0 * d1 * d2 * d2;
            let a42 = d2 * d2 * d2;

            let b11 = a22 - a21 * a42 / a41;
            let b12 = a23 - a24 * a13 / a14;
            let b21 = a32 - a31 * a42 / a41;
            let b22 = a33 - a34 * a13 / a14;
            let rhs1 = -zbmax * (a21 / a41 + a24 / a14);
            let rhs2 = -zbmax * (a31 / a41 + a34 / a14);
            let detb = b11 * b22 - b12 * b21;

            let ddd2 = (rhs1 * b22 - rhs2 * b12) / detb;
            let ddd3 = (rhs2 * b11 - rhs1 * b21) / detb;
            let ddd1 = (zbmax - a42 * ddd2) / a41;
            let ddd4 = (zbmax - a13 * ddd3) / a14;

            let aaa2 = d1 * d1 * d1 * ddd1;
            let bbb2 = 3.0 * d1 * d1 * ddd1;
            let ccc2 = 3.0 * d1 * ddd1;

            let aaa3 = d4 * d4 * d4 * ddd4;
            let bbb3 = 3.0 * d4 * d4 * ddd4;
            let ccc3 = 3.0 * d4 * ddd4;

            rfvv_slot[0] = [0.0, 0.0, 0.0, ddd1];
            rfvv_slot[1] = [aaa2, bbb2, ccc2, ddd2];

            let del3 = d3;
            let del3_2 = del3 * del3;
            let del3_3 = del3_2 * del3;
            rfvv_slot[2] = [
                aaa3 + bbb3 * del3 + ccc3 * del3_2 + ddd3 * del3_3,
                -bbb3 - 2.0 * ccc3 * del3 - 3.0 * ddd3 * del3_2,
                ccc3 + 3.0 * ddd3 * del3,
                -ddd3,
            ];

            let del4 = d4;
            let del4_2 = del4 * del4;
            let del4_3 = del4_2 * del4;
            rfvv_slot[3] = [
                ddd4 * del4_3,
                -3.0 * ddd4 * del4_2,
                3.0 * ddd4 * del4,
                -ddd4,
            ];
        }

        // Build colocation + natural boundary matrix SF (IDIM x IDIM, IDIM = nlev + 2).
        // `jk` index in `rfvv` is `jk_off = jk + 1`.
        let rfvv_at = |piece: usize, jk: isize, coeff: usize| -> f64 {
            rfvv[(jk + 1) as usize][piece - 1][coeff - 1]
        };

        let s11 = 2.0 * rfvv_at(4, 0, 3);
        let s12 = 2.0 * rfvv_at(3, 1, 3);
        let s13 = 2.0 * rfvv_at(2, 2, 3);

        let sf_n = nlev as isize;
        let sm1 = 2.0 * rfvv_at(4, sf_n - 1, 3);
        let sm2 = 2.0 * rfvv_at(3, sf_n, 3);
        let sm3 = 2.0 * rfvv_at(2, sf_n + 1, 3);

        let mut tri_lower = vec![0.0_f64; nlev];
        let mut tri_diag = vec![0.0_f64; nlev];
        let mut tri_upper = vec![0.0_f64; nlev];

        // Row JR = 2 (1st full level, jr_idx = 0)
        let s21 = rfvv_at(4, 0, 1);
        let s22 = rfvv_at(3, 1, 1);
        let s23 = rfvv_at(2, 2, 1);
        tri_diag[0] = s22 - s21 * s12 / s11;
        tri_upper[0] = s23 - s21 * s13 / s11;

        for jr in 2..=(nlev - 1) {
            let j_f = jr as isize;
            tri_lower[jr - 1] = rfvv_at(4, j_f - 1, 1);
            tri_diag[jr - 1] = rfvv_at(3, j_f, 1);
            tri_upper[jr - 1] = rfvv_at(2, j_f + 1, 1);
        }

        // Row JR = nlev + 1 (last full level, jr_idx = nlev - 1)
        let sn_m = rfvv_at(4, sf_n - 1, 1);
        let sn_d = rfvv_at(3, sf_n, 1);
        let sn_p = rfvv_at(2, sf_n + 1, 1);
        tri_lower[nlev - 1] = sn_m - sn_p * sm1 / sm3;
        tri_diag[nlev - 1] = sn_d - sn_p * sm2 / sm3;

        Ok(Self {
            nlev,
            v_asc,
            v_flipped,
            rfvv,
            tri_lower,
            tri_diag,
            tri_upper,
            rvspc_c0_1: -s12 / s11,
            rvspc_c0_2: -s13 / s11,
            rvspc_cn1_m1: -sm1 / sm3,
            rvspc_cn1_0: -sm2 / sm3,
        })
    }

    #[inline]
    fn pvintws(&self, ilevv_asc: usize, z_asc: f64) -> [f64; 4] {
        if self.nlev < 3 {
            let d = if self.nlev == 1 {
                0.0
            } else {
                (z_asc - self.v_asc[0]) / (self.v_asc[1] - self.v_asc[0])
            };
            return [1.0 - d, d, 0.0, 0.0];
        }
        let zd2 = z_asc - self.v_asc[ilevv_asc];
        let eval_piece = |piece_idx: usize, jk_off: usize| -> f64 {
            let c = &self.rfvv[jk_off][piece_idx];
            c[0] + zd2 * (c[1] + zd2 * (c[2] + zd2 * c[3]))
        };
        // ilevv_asc is 0-based (0..=nlev-2), matching 0-based ILEVV in LASCAW:
        // RFVV(4, ILEVV), RFVV(3, ILEVV+1), RFVV(2, ILEVV+2), RFVV(1, ILEVV+3)
        // where jk_off = jk + 1.
        let base = ilevv_asc + 1;
        [
            eval_piece(3, base),
            eval_piece(2, base + 1),
            eval_piece(1, base + 2),
            eval_piece(0, base + 3),
        ]
    }

    /// Handle trivial `nlev < 3` spline coefficients (`nlev == 1` or `nlev == 2`).
    #[inline]
    fn solve_trivial_column<T: FullposFloat>(
        &self,
        field: &[T],
        npts_horiz: usize,
        col: usize,
        out_c: &mut [f64],
    ) -> bool {
        let nlev = self.nlev;
        debug_assert!(nlev < 3 && out_c.len() >= nlev + 2);
        if nlev == 1 {
            let v = field[col].to_f64();
            out_c[0] = v;
            out_c[1] = v;
            out_c[2] = v;
            return v.is_finite();
        }
        let k0 = if self.v_flipped { 1 } else { 0 };
        let k1 = 1 - k0;
        let v0 = field[k0 * npts_horiz + col].to_f64();
        let v1 = field[k1 * npts_horiz + col].to_f64();
        out_c[0] = v0;
        out_c[1] = v1;
        out_c[2] = v1;
        out_c[3] = v1;
        v0.is_finite() && v1.is_finite()
    }
}

/// Pre-factored Thomas coefficients for `SplineSetup` so column solves are O(nlev)
/// with ZERO per-column temporary vectors!
#[derive(Debug, Clone)]
struct SplineThomas {
    setup: SplineSetup,
    inv_denom: Vec<f64>,
    c_prime: Vec<f64>,
}

impl SplineThomas {
    fn build(v_raw: &[f64]) -> Result<Self> {
        let setup = SplineSetup::build(v_raw)?;
        let nlev = setup.nlev;
        let mut inv_denom = vec![0.0_f64; nlev];
        let mut c_prime = vec![0.0_f64; nlev];
        if nlev >= 3 {
            let d0 = 1.0 / setup.tri_diag[0];
            inv_denom[0] = d0;
            c_prime[0] = setup.tri_upper[0] * d0;
            for i in 1..nlev {
                let m = setup.tri_lower[i] * c_prime[i - 1];
                let d = 1.0 / (setup.tri_diag[i] - m);
                inv_denom[i] = d;
                c_prime[i] = if i + 1 < nlev {
                    setup.tri_upper[i] * d
                } else {
                    0.0
                };
            }
        }
        Ok(Self {
            setup,
            inv_denom,
            c_prime,
        })
    }

    #[inline]
    fn solve_column<T: FullposFloat>(
        &self,
        field: &[T],
        npts_horiz: usize,
        col: usize,
        out_c: &mut [f64],
    ) -> bool {
        let nlev = self.setup.nlev;
        if nlev < 3 {
            return self
                .setup
                .solve_trivial_column(field, npts_horiz, col, out_c);
        }
        let flipped = self.setup.v_flipped;
        for k_asc in 0..nlev {
            let phys_k = if flipped { nlev - 1 - k_asc } else { k_asc };
            let v = field[phys_k * npts_horiz + col].to_f64();
            if !v.is_finite() {
                out_c[..nlev + 2].fill(f64::NAN);
                return false;
            }
            out_c[k_asc + 1] = v;
        }
        // Forward substitution in-place into out_c[1..=nlev]
        out_c[1] *= self.inv_denom[0];
        for i in 1..nlev {
            let rhs = out_c[i + 1] - self.setup.tri_lower[i] * out_c[i];
            out_c[i + 1] = rhs * self.inv_denom[i];
        }
        // Back substitution in-place into out_c[1..=nlev]
        for i in (0..nlev - 1).rev() {
            out_c[i + 1] -= self.c_prime[i] * out_c[i + 2];
        }
        // Reconstruct ghost B-spline coefficients c_0 and c_{nlev+1}
        out_c[0] = self.setup.rvspc_c0_1 * out_c[1] + self.setup.rvspc_c0_2 * out_c[2];
        out_c[nlev + 1] =
            self.setup.rvspc_cn1_m1 * out_c[nlev - 1] + self.setup.rvspc_cn1_0 * out_c[nlev];
        true
    }

    /// Precompute full B-spline coefficient array `PXSPSL` `(npts_horiz, nlev + 2)` into `coeffs`.
    fn solve_all_into<T: FullposFloat>(&self, field: &[T], npts_horiz: usize, coeffs: &mut [T]) {
        let nlev = self.setup.nlev;
        let stride_c = nlev + 2;
        debug_assert_eq!(coeffs.len(), stride_c * npts_horiz);
        if fullpos_core::streaming::should_parallelize(npts_horiz.saturating_mul(nlev)) {
            coeffs.par_chunks_mut(stride_c).enumerate().for_each_init(
                || vec![0.0_f64; stride_c],
                |tmp, (col, out_c)| {
                    self.solve_column(field, npts_horiz, col, tmp);
                    for (dst, &v) in out_c.iter_mut().zip(tmp.iter()) {
                        *dst = T::from_f64(v);
                    }
                },
            );
        } else {
            let mut tmp = vec![0.0_f64; stride_c];
            for (col, out_c) in coeffs.chunks_mut(stride_c).enumerate() {
                self.solve_column(field, npts_horiz, col, &mut tmp);
                for (dst, &v) in out_c.iter_mut().zip(tmp.iter()) {
                    *dst = T::from_f64(v);
                }
            }
        }
    }
}

/// Vertical coordinate specification (either fixed pressure levels or hybrid `ak/bk`).
enum VerticalSpec<'a, T: FullposFloat> {
    Pressure {
        /// Original levels (length `nlev`).
        levels: &'a [f64],
        /// Transformed coordinate (`levels` or `ln(levels)`).
        z_coords: Vec<f64>,
        descending: bool,
        z_min: f64,
        z_max: f64,
        log_p: bool,
    },
    Hybrid {
        ak_mid: Vec<f64>,
        bk_mid: Vec<f64>,
        sp: &'a [T],
        #[allow(dead_code)]
        grid: &'a Sl3dHorizontalGrid,
        log_p: bool,
        #[allow(dead_code)]
        use_cubic_sp: bool,
        /// Optional reference levels `v_ref` for `Vspcqm` spline space.
        v_ref: Vec<f64>,
        v_ref_flipped: bool,
    },
}

#[derive(Debug, Clone, Copy)]
struct VerticalQuery {
    /// Physical level indices `[k0, k1, k2, k3, k_m2, k_p3]` (for 32pt uses `[0..4]`, WENO uses `[4,0,1,2,3,5]`).
    k: [usize; 6],
    pdver: f64,
    pvintw: [f64; 3],
    /// WENO vertical weights `(central, lower, upper)` & ideal weights `pcw` when `weno_full == true`.
    weno_vw: [f64; 9],
    weno_pcw: [f64; 3],
    /// `Vspcqm` B-spline weights `pvintws[4]` and ascending spline start index `k_asc`.
    pvintws: [f64; 4],
    k_asc: usize,
    is_linear_vert: bool,
    is_extrap: bool,
    weno_full: bool,
    weno_cubic_fallback: bool,
    out_of_bounds_nan: bool,
}

#[derive(Clone, Copy)]
enum PsEval<'a> {
    Bilinear(&'a BilinearStencil),
    Horiz(&'a HorizStencil),
}

impl<'a, T: FullposFloat> VerticalSpec<'a, T> {
    #[inline]
    fn nlev(&self) -> usize {
        match self {
            Self::Pressure { levels, .. } => levels.len(),
            Self::Hybrid { ak_mid, .. } => ak_mid.len(),
        }
    }

    fn locate(
        &self,
        ps_eval: PsEval<'_>,
        level: f64,
        bounds: Sl3dBounds,
        method: Sl3dMethod,
        spline: Option<&SplineThomas>,
    ) -> VerticalQuery {
        let mut q = VerticalQuery {
            k: [0; 6],
            pdver: 0.0,
            pvintw: [0.0; 3],
            weno_vw: [0.0; 9],
            weno_pcw: [0.0; 3],
            pvintws: [0.0; 4],
            k_asc: 0,
            is_linear_vert: true,
            is_extrap: false,
            weno_full: false,
            weno_cubic_fallback: false,
            out_of_bounds_nan: false,
        };
        let nlev = self.nlev();
        if !level.is_finite() {
            q.out_of_bounds_nan = true;
            return q;
        }

        match self {
            Self::Pressure {
                z_coords,
                descending,
                z_min,
                z_max,
                log_p,
                ..
            } => {
                if *log_p && level <= 0.0 {
                    match bounds {
                        Sl3dBounds::Clamp => {}
                        Sl3dBounds::Nan | Sl3dBounds::Extrapolate => {
                            q.out_of_bounds_nan = true;
                            return q;
                        }
                    }
                }
                let mut zq = if *log_p {
                    if level <= 0.0 {
                        *z_min
                    } else {
                        level.ln()
                    }
                } else {
                    level
                };
                if !zq.is_finite() {
                    q.out_of_bounds_nan = true;
                    return q;
                }
                if nlev == 1 {
                    if bounds == Sl3dBounds::Nan
                        && (zq - z_coords[0]).abs() > 1.0e-12 * z_coords[0].abs().max(1.0)
                    {
                        q.out_of_bounds_nan = true;
                    }
                    q.pvintws = [1.0, 0.0, 0.0, 0.0];
                    return q;
                }
                if zq < *z_min || zq > *z_max {
                    match bounds {
                        Sl3dBounds::Nan => {
                            q.out_of_bounds_nan = true;
                            return q;
                        }
                        Sl3dBounds::Clamp => {
                            zq = zq.clamp(*z_min, *z_max);
                        }
                        Sl3dBounds::Extrapolate => {
                            q.is_extrap = true;
                        }
                    }
                }

                // Bracket k1 in 0..=nlev-2
                let k1 = if !*descending {
                    if zq <= z_coords[0] {
                        0
                    } else if zq >= z_coords[nlev - 1] {
                        nlev - 2
                    } else {
                        let p = z_coords.partition_point(|&z| z <= zq);
                        p.saturating_sub(1).min(nlev - 2)
                    }
                } else if zq >= z_coords[0] {
                    0
                } else if zq <= z_coords[nlev - 1] {
                    nlev - 2
                } else {
                    let p = z_coords.partition_point(|&z| z >= zq);
                    p.saturating_sub(1).min(nlev - 2)
                };
                let k2 = k1 + 1;
                let k0 = k1.saturating_sub(1);
                let k3 = (k1 + 2).min(nlev - 1);
                let km2 = k1.saturating_sub(2);
                let kp3 = (k1 + 3).min(nlev - 1);
                q.k = [k0, k1, k2, k3, km2, kp3];
                q.pdver = (zq - z_coords[k1]) / (z_coords[k2] - z_coords[k1]);

                match method {
                    Sl3dMethod::Linear => {
                        q.is_linear_vert = true;
                    }
                    Sl3dMethod::Cubic | Sl3dMethod::CubicQm => {
                        if !q.is_extrap && k1 >= 1 && k1 + 2 < nlev {
                            let w = cubic_lagrange_nonuniform_weights(
                                zq,
                                z_coords[k0],
                                z_coords[k1],
                                z_coords[k2],
                                z_coords[k3],
                            );
                            q.pvintw = [w[1], w[2], w[3]];
                            q.is_linear_vert = false;
                        } else {
                            q.is_linear_vert = true;
                        }
                    }
                    Sl3dMethod::Weno => {
                        if !q.is_extrap && k1 >= 2 && k1 + 3 < nlev {
                            let ys = [
                                z_coords[km2],
                                z_coords[k0],
                                z_coords[k1],
                                z_coords[k2],
                                z_coords[k3],
                                z_coords[kp3],
                            ];
                            let (vw, pcw) = weno_nonuniform_weights(zq, ys);
                            q.weno_vw = [
                                vw[0][0], vw[0][1], vw[0][2], vw[1][0], vw[1][1], vw[1][2],
                                vw[2][0], vw[2][1], vw[2][2],
                            ];
                            q.weno_pcw = pcw;
                            q.weno_full = true;
                            q.is_linear_vert = false;
                        } else if !q.is_extrap && k1 >= 1 && k1 + 2 < nlev {
                            let w = cubic_lagrange_nonuniform_weights(
                                zq,
                                z_coords[k0],
                                z_coords[k1],
                                z_coords[k2],
                                z_coords[k3],
                            );
                            q.pvintw = [w[1], w[2], w[3]];
                            q.weno_cubic_fallback = true;
                            q.is_linear_vert = false;
                        } else {
                            q.is_linear_vert = true;
                        }
                    }
                    Sl3dMethod::Vspcqm => {
                        if let Some(sp_th) = spline {
                            let flipped = sp_th.setup.v_flipped;
                            let k_asc = if flipped { nlev - 1 - k2 } else { k1 };
                            q.k_asc = k_asc;
                            q.pvintws = sp_th.setup.pvintws(k_asc, zq);
                            q.is_linear_vert = q.is_extrap || nlev < 2;
                        }
                    }
                }
            }
            Self::Hybrid {
                ak_mid,
                bk_mid,
                log_p,
                v_ref,
                v_ref_flipped,
                sp,
                ..
            } => {
                if *log_p && level <= 0.0 {
                    match bounds {
                        Sl3dBounds::Clamp => {}
                        Sl3dBounds::Nan | Sl3dBounds::Extrapolate => {
                            q.out_of_bounds_nan = true;
                            return q;
                        }
                    }
                }
                let ps_q = match ps_eval {
                    PsEval::Bilinear(hs) => eval_bilinear_2d_with_stencil(sp, hs),
                    PsEval::Horiz(hs) => eval_bicubic_qm_2d_with_stencil(sp, hs),
                };
                if !ps_q.is_finite() || ps_q <= 0.0 {
                    q.out_of_bounds_nan = true;
                    return q;
                }
                let p_at = |kk: usize| -> f64 { ak_mid[kk] + bk_mid[kk] * ps_q };
                if nlev == 1 {
                    let p0 = p_at(0);
                    if bounds == Sl3dBounds::Nan && (level - p0).abs() > 1.0e-12 * p0.abs().max(1.0)
                    {
                        q.out_of_bounds_nan = true;
                    }
                    q.pvintws = [1.0, 0.0, 0.0, 0.0];
                    return q;
                }

                let p_first = p_at(0);
                let p_last = p_at(nlev - 1);
                let descending = p_last < p_first;
                let (p_min, p_max) = if descending {
                    (p_last, p_first)
                } else {
                    (p_first, p_last)
                };

                let mut p_q = level;
                if p_q < p_min || p_q > p_max {
                    match bounds {
                        Sl3dBounds::Nan => {
                            q.out_of_bounds_nan = true;
                            return q;
                        }
                        Sl3dBounds::Clamp => {
                            p_q = p_q.clamp(p_min, p_max);
                        }
                        Sl3dBounds::Extrapolate => {
                            if *log_p && p_q <= 0.0 {
                                q.out_of_bounds_nan = true;
                                return q;
                            }
                            q.is_extrap = true;
                        }
                    }
                }

                // O(log nlev) binary search over affine profile p_k(ps_q) without allocation.
                let k1 = if !descending {
                    if p_q <= p_first {
                        0
                    } else if p_q >= p_last {
                        nlev - 2
                    } else {
                        let mut lo = 0_usize;
                        let mut hi = nlev - 1;
                        while lo + 1 < hi {
                            let mid = lo + (hi - lo) / 2;
                            if p_at(mid) <= p_q {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        lo.min(nlev - 2)
                    }
                } else if p_q >= p_first {
                    0
                } else if p_q <= p_last {
                    nlev - 2
                } else {
                    let mut lo = 0_usize;
                    let mut hi = nlev - 1;
                    while lo + 1 < hi {
                        let mid = lo + (hi - lo) / 2;
                        if p_at(mid) >= p_q {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    lo.min(nlev - 2)
                };

                let k2 = k1 + 1;
                let k0 = k1.saturating_sub(1);
                let k3 = (k1 + 2).min(nlev - 1);
                let km2 = k1.saturating_sub(2);
                let kp3 = (k1 + 3).min(nlev - 1);
                q.k = [k0, k1, k2, k3, km2, kp3];

                let z_at = |kk: usize| -> f64 {
                    let pv = p_at(kk);
                    if *log_p {
                        pv.max(1.0e-12).ln()
                    } else {
                        pv
                    }
                };
                let zq = if *log_p { p_q.max(1.0e-12).ln() } else { p_q };
                let z1 = z_at(k1);
                let z2 = z_at(k2);
                q.pdver = (zq - z1) / (z2 - z1);

                match method {
                    Sl3dMethod::Linear => {
                        q.is_linear_vert = true;
                    }
                    Sl3dMethod::Cubic | Sl3dMethod::CubicQm => {
                        if !q.is_extrap && k1 >= 1 && k1 + 2 < nlev {
                            let w =
                                cubic_lagrange_nonuniform_weights(zq, z_at(k0), z1, z2, z_at(k3));
                            q.pvintw = [w[1], w[2], w[3]];
                            q.is_linear_vert = false;
                        } else {
                            q.is_linear_vert = true;
                        }
                    }
                    Sl3dMethod::Weno => {
                        if !q.is_extrap && k1 >= 2 && k1 + 3 < nlev {
                            let ys = [z_at(km2), z_at(k0), z1, z2, z_at(k3), z_at(kp3)];
                            let (vw, pcw) = weno_nonuniform_weights(zq, ys);
                            q.weno_vw = [
                                vw[0][0], vw[0][1], vw[0][2], vw[1][0], vw[1][1], vw[1][2],
                                vw[2][0], vw[2][1], vw[2][2],
                            ];
                            q.weno_pcw = pcw;
                            q.weno_full = true;
                            q.is_linear_vert = false;
                        } else if !q.is_extrap && k1 >= 1 && k1 + 2 < nlev {
                            let w =
                                cubic_lagrange_nonuniform_weights(zq, z_at(k0), z1, z2, z_at(k3));
                            q.pvintw = [w[1], w[2], w[3]];
                            q.weno_cubic_fallback = true;
                            q.is_linear_vert = false;
                        } else {
                            q.is_linear_vert = true;
                        }
                    }
                    Sl3dMethod::Vspcqm => {
                        if let Some(sp_th) = spline {
                            let k_asc = if *v_ref_flipped { nlev - 1 - k2 } else { k1 };
                            q.k_asc = k_asc;
                            let d_asc = if *v_ref_flipped {
                                1.0 - q.pdver
                            } else {
                                q.pdver
                            };
                            let z_ref_q = v_ref[k_asc] + d_asc * (v_ref[k_asc + 1] - v_ref[k_asc]);
                            q.pvintws = sp_th.setup.pvintws(k_asc, z_ref_q);
                            q.is_linear_vert = q.is_extrap || nlev < 2;
                        }
                    }
                }
            }
        }
        q
    }
}

#[derive(Debug, Clone, Copy)]
struct BilinearStencil {
    h4: [u32; 4],
    pdlat: f64,
    d1: f64,
    d2: f64,
}

#[derive(Debug, Clone, Copy)]
struct HorizStencil {
    h_idx: [u32; 16],
    pdlat: f64,
    pdlo: [f64; 4],
    pcla: [f64; 3],
    pclo: [[f64; 4]; 4],
}

#[inline]
fn build_bilinear_stencil(grid: &Sl3dHorizontalGrid, plat: f64, plon: f64) -> BilinearStencil {
    let plat_c = plat.clamp(-FRAC_PI_2, FRAC_PI_2);
    let zloo_base = normalize_lon_rad(plon - grid.lon0_rad);
    if grid.nlat == 1 {
        let (idx, d) = grid.row_lon_2(2, zloo_base);
        return BilinearStencil {
            h4: [idx[0], idx[1], idx[0], idx[1]],
            pdlat: 0.0,
            d1: d,
            d2: d,
        };
    }
    let r1 = grid.locate_vkla(plat_c);
    let r2 = r1 + 1;
    let pdlat = (plat_c - grid.vlat[r1]) / (grid.vlat[r2] - grid.vlat[r1]);
    let (idx1, d1) = grid.row_lon_2(r1, zloo_base);
    let (idx2, d2) = grid.row_lon_2(r2, zloo_base);
    BilinearStencil {
        h4: [idx1[0], idx1[1], idx2[0], idx2[1]],
        pdlat,
        d1,
        d2,
    }
}

#[inline]
fn eval_bilinear_2d_with_stencil<T: FullposFloat>(sp: &[T], hs: &BilinearStencil) -> f64 {
    let f11 = sp[hs.h4[0] as usize].to_f64();
    let f21 = sp[hs.h4[1] as usize].to_f64();
    let f12 = sp[hs.h4[2] as usize].to_f64();
    let f22 = sp[hs.h4[3] as usize].to_f64();
    let z1 = f11 + hs.d1 * (f21 - f11);
    let z2 = f12 + hs.d2 * (f22 - f12);
    z1 + hs.pdlat * (z2 - z1)
}

#[inline]
fn build_horiz_stencil(grid: &Sl3dHorizontalGrid, plat: f64, plon: f64) -> HorizStencil {
    let plat_c = plat.clamp(-FRAC_PI_2, FRAC_PI_2);
    let zloo_base = normalize_lon_rad(plon - grid.lon0_rad);
    if grid.nlat == 1 {
        let (idx4, d) = grid.row_lon_4(2, zloo_base);
        let h_idx = [
            idx4[0], idx4[1], idx4[2], idx4[3], idx4[0], idx4[1], idx4[2], idx4[3], idx4[0],
            idx4[1], idx4[2], idx4[3], idx4[0], idx4[1], idx4[2], idx4[3],
        ];
        let w = cubic_lagrange_uniform_weights(d);
        return HorizStencil {
            h_idx,
            pdlat: 0.0,
            pdlo: [d; 4],
            pcla: [1.0, 0.0, 0.0],
            pclo: [w; 4],
        };
    }
    let v_kla = grid.locate_vkla(plat_c);
    let r = [v_kla - 1, v_kla, v_kla + 1, v_kla + 2];
    let pdlat = (plat_c - grid.vlat[r[1]]) / (grid.vlat[r[2]] - grid.vlat[r[1]]);
    let w_lat = cubic_lagrange_nonuniform_weights(
        plat_c,
        grid.vlat[r[0]],
        grid.vlat[r[1]],
        grid.vlat[r[2]],
        grid.vlat[r[3]],
    );
    let (idx0, d0) = grid.row_lon_4(r[0], zloo_base);
    let (idx1, d1) = grid.row_lon_4(r[1], zloo_base);
    let (idx2, d2) = grid.row_lon_4(r[2], zloo_base);
    let (idx3, d3) = grid.row_lon_4(r[3], zloo_base);
    let h_idx = [
        idx0[0], idx0[1], idx0[2], idx0[3], idx1[0], idx1[1], idx1[2], idx1[3], idx2[0], idx2[1],
        idx2[2], idx2[3], idx3[0], idx3[1], idx3[2], idx3[3],
    ];
    let pclo = [
        cubic_lagrange_uniform_weights(d0),
        cubic_lagrange_uniform_weights(d1),
        cubic_lagrange_uniform_weights(d2),
        cubic_lagrange_uniform_weights(d3),
    ];
    HorizStencil {
        h_idx,
        pdlat,
        pdlo: [d0, d1, d2, d3],
        pcla: [w_lat[1], w_lat[2], w_lat[3]],
        pclo,
    }
}

#[inline]
fn eval_bicubic_qm_2d_with_stencil<T: FullposFloat>(sp: &[T], hs: &HorizStencil) -> f64 {
    let mut row_vals = [0.0_f64; 4];
    for m in 0..4 {
        let base = 4 * m;
        let f0 = sp[hs.h_idx[base] as usize].to_f64();
        let f1 = sp[hs.h_idx[base + 1] as usize].to_f64();
        let f2 = sp[hs.h_idx[base + 2] as usize].to_f64();
        let f3 = sp[hs.h_idx[base + 3] as usize].to_f64();
        let w = &hs.pclo[m];
        row_vals[m] = f0 + w[1] * (f1 - f0) + w[2] * (f2 - f0) + w[3] * (f3 - f0);
    }
    let f11 = sp[hs.h_idx[5] as usize].to_f64();
    let f21 = sp[hs.h_idx[6] as usize].to_f64();
    let f12 = sp[hs.h_idx[9] as usize].to_f64();
    let f22 = sp[hs.h_idx[10] as usize].to_f64();
    let val = row_vals[0]
        + hs.pcla[0] * (row_vals[1] - row_vals[0])
        + hs.pcla[1] * (row_vals[2] - row_vals[0])
        + hs.pcla[2] * (row_vals[3] - row_vals[0]);
    if !(f11.is_finite()
        && f21.is_finite()
        && f12.is_finite()
        && f22.is_finite()
        && val.is_finite())
    {
        return f64::NAN;
    }
    let lo = f11.min(f21).min(f12).min(f22);
    let hi = f11.max(f21).max(f12).max(f22);
    val.clamp(lo, hi)
}

#[inline]
fn eval_trilinear_with_stencil<T: FullposFloat>(
    field: &[T],
    npts_horiz: usize,
    hs: &BilinearStencil,
    k_pair: (usize, usize),
    pdver: f64,
) -> f64 {
    let (k1, k2) = k_pair;
    let off1 = k1 * npts_horiz;
    let off2 = k2 * npts_horiz;
    let f111 = field[off1 + hs.h4[0] as usize].to_f64();
    let f211 = field[off1 + hs.h4[1] as usize].to_f64();
    let f121 = field[off1 + hs.h4[2] as usize].to_f64();
    let f221 = field[off1 + hs.h4[3] as usize].to_f64();
    let f112 = field[off2 + hs.h4[0] as usize].to_f64();
    let f212 = field[off2 + hs.h4[1] as usize].to_f64();
    let f122 = field[off2 + hs.h4[2] as usize].to_f64();
    let f222 = field[off2 + hs.h4[3] as usize].to_f64();

    if !(f111.is_finite()
        && f211.is_finite()
        && f121.is_finite()
        && f221.is_finite()
        && f112.is_finite()
        && f212.is_finite()
        && f122.is_finite()
        && f222.is_finite())
    {
        return f64::NAN;
    }
    let zsuplo1 = f111 + hs.d1 * (f211 - f111);
    let zsuplo2 = f121 + hs.d2 * (f221 - f121);
    let zsup = zsuplo1 + hs.pdlat * (zsuplo2 - zsuplo1);
    let zinflo1 = f112 + hs.d1 * (f212 - f112);
    let zinflo2 = f122 + hs.d2 * (f222 - f122);
    let zinf = zinflo1 + hs.pdlat * (zinflo2 - zinflo1);
    zsup + pdver * (zinf - zsup)
}

/// Evaluate 16-point (4x4) horizontal cubic Lagrange slice at one vertical level `k`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_horiz_16_level<T: FullposFloat>(
    field: &[T],
    level_off: usize,
    h_idx: &[u32; 16],
    pclo: &[[f64; 4]; 4],
    pcla: &[f64; 3],
    qm_horiz: bool,
) -> (f64, f64, f64, f64, f64, bool) {
    let mut row_vals = [0.0_f64; 4];
    for m in 0..4 {
        let base = 4 * m;
        let f0 = field[level_off + h_idx[base] as usize].to_f64();
        let f1 = field[level_off + h_idx[base + 1] as usize].to_f64();
        let f2 = field[level_off + h_idx[base + 2] as usize].to_f64();
        let f3 = field[level_off + h_idx[base + 3] as usize].to_f64();
        if !(f0.is_finite() && f1.is_finite() && f2.is_finite() && f3.is_finite()) {
            return (f64::NAN, 0.0, 0.0, 0.0, 0.0, false);
        }
        let w = &pclo[m];
        let mut r = f0 + w[1] * (f1 - f0) + w[2] * (f2 - f0) + w[3] * (f3 - f0);
        if qm_horiz && (m == 1 || m == 2) {
            r = r.clamp(f1.min(f2), f1.max(f2));
        }
        row_vals[m] = r;
    }
    let f11 = field[level_off + h_idx[5] as usize].to_f64();
    let f21 = field[level_off + h_idx[6] as usize].to_f64();
    let f12 = field[level_off + h_idx[9] as usize].to_f64();
    let f22 = field[level_off + h_idx[10] as usize].to_f64();
    let mut z = row_vals[0]
        + pcla[0] * (row_vals[1] - row_vals[0])
        + pcla[1] * (row_vals[2] - row_vals[0])
        + pcla[2] * (row_vals[3] - row_vals[0]);
    if qm_horiz {
        z = z.clamp(row_vals[1].min(row_vals[2]), row_vals[1].max(row_vals[2]));
    }
    (z, f11, f21, f12, f22, true)
}

/// Evaluate 12-point horizontal cubic Lagrange slice at one vertical level `k` (OpenIFS `LAITRI`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_horiz_12_level<T: FullposFloat>(
    field: &[T],
    level_off: usize,
    h_idx: &[u32; 16],
    pdlo: &[f64; 4],
    pclo1: &[f64; 4],
    pclo2: &[f64; 4],
    pcla: &[f64; 3],
    qm_horiz: bool,
) -> (f64, f64, f64, f64, f64, bool) {
    let f01 = field[level_off + h_idx[1] as usize].to_f64();
    let f02 = field[level_off + h_idx[2] as usize].to_f64();
    let f10 = field[level_off + h_idx[4] as usize].to_f64();
    let f11 = field[level_off + h_idx[5] as usize].to_f64();
    let f12 = field[level_off + h_idx[6] as usize].to_f64();
    let f13 = field[level_off + h_idx[7] as usize].to_f64();
    let f20 = field[level_off + h_idx[8] as usize].to_f64();
    let f21 = field[level_off + h_idx[9] as usize].to_f64();
    let f22 = field[level_off + h_idx[10] as usize].to_f64();
    let f23 = field[level_off + h_idx[11] as usize].to_f64();
    let f31 = field[level_off + h_idx[13] as usize].to_f64();
    let f32 = field[level_off + h_idx[14] as usize].to_f64();

    if !(f01.is_finite()
        && f02.is_finite()
        && f10.is_finite()
        && f11.is_finite()
        && f12.is_finite()
        && f13.is_finite()
        && f20.is_finite()
        && f21.is_finite()
        && f22.is_finite()
        && f23.is_finite()
        && f31.is_finite()
        && f32.is_finite())
    {
        return (f64::NAN, f11, f21, f12, f22, false);
    }

    let z0 = f01 + pdlo[0] * (f02 - f01);
    let mut z1 = f10 + pclo1[1] * (f11 - f10) + pclo1[2] * (f12 - f10) + pclo1[3] * (f13 - f10);
    let mut z2 = f20 + pclo2[1] * (f21 - f20) + pclo2[2] * (f22 - f20) + pclo2[3] * (f23 - f20);
    let z3 = f31 + pdlo[3] * (f32 - f31);

    if qm_horiz {
        z1 = z1.clamp(f11.min(f12), f11.max(f12));
        z2 = z2.clamp(f21.min(f22), f21.max(f22));
    }
    let mut z = z0 + pcla[0] * (z1 - z0) + pcla[1] * (z2 - z0) + pcla[2] * (z3 - z0);
    if qm_horiz {
        z = z.clamp(z1.min(z2), z1.max(z2));
    }
    (z, f11, f21, f12, f22, true)
}

/// Evaluate 4-point horizontal bilinear slice at an outer vertical level `k`.
#[inline]
fn eval_horiz_4_level<T: FullposFloat>(
    field: &[T],
    level_off: usize,
    h_idx: &[u32; 16],
    pdlat: f64,
    pdlo1: f64,
    pdlo2: f64,
) -> (f64, bool) {
    let f11 = field[level_off + h_idx[5] as usize].to_f64();
    let f21 = field[level_off + h_idx[6] as usize].to_f64();
    let f12 = field[level_off + h_idx[9] as usize].to_f64();
    let f22 = field[level_off + h_idx[10] as usize].to_f64();
    if !(f11.is_finite() && f21.is_finite() && f12.is_finite() && f22.is_finite()) {
        return (f64::NAN, false);
    }
    let z1 = f11 + pdlo1 * (f21 - f11);
    let z2 = f12 + pdlo2 * (f22 - f12);
    (z1 + pdlat * (z2 - z1), true)
}

#[inline(always)]
fn qm_bounds_8(
    f111: f64,
    f211: f64,
    f121: f64,
    f221: f64,
    f112: f64,
    f212: f64,
    f122: f64,
    f222: f64,
) -> (f64, f64) {
    let zmin = f111
        .min(f211)
        .min(f121)
        .min(f221)
        .min(f112)
        .min(f212)
        .min(f122)
        .min(f222);
    let zmax = f111
        .max(f211)
        .max(f121)
        .max(f221)
        .max(f112)
        .max(f212)
        .max(f122)
        .max(f222);
    (zmin, zmax)
}

const QM_TILE_COLS: usize = 128;

/// Compute OpenIFS CY50R1 `LAQMLIMITER` vertical layer-thickness ratios `ZRVETA`
/// from half-level hybrid/eta coordinates `vetah` (`len == nlev + 1`).
///
/// Returns `zrveta[k] = (vetah[k + 1] - vetah[k]) / (vetah[k + 2] - vetah[k + 1])`
/// for `k in 0..nlev - 1` and `1.0` for `k == nlev - 1`.
pub fn compute_vetah_ratios(vetah: &[f64], nlev: usize) -> Result<Vec<f64>> {
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "nlev must be at least 1".to_string(),
        ));
    }
    let expected_len = nlev + 1;
    if vetah.len() != expected_len {
        return Err(FullposError::dim_mismatch(
            format!("vetah length {expected_len} (nlev + 1)"),
            format!("vetah length {}", vetah.len()),
        ));
    }
    for (i, &v) in vetah.iter().enumerate() {
        if !v.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "vetah[{i}] must be finite, got {v}"
            )));
        }
    }
    for k in 0..nlev {
        let dk = vetah[k + 1] - vetah[k];
        if !dk.is_finite() || dk == 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "vetah[{k} + 1] - vetah[{k}] must be finite and non-zero, got {dk}"
            )));
        }
    }
    let mut zrveta = Vec::with_capacity(nlev);
    for k in 0..nlev - 1 {
        let ratio = (vetah[k + 1] - vetah[k]) / (vetah[k + 2] - vetah[k + 1]);
        if !ratio.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "vetah ratio at level {k} is not finite"
            )));
        }
        zrveta.push(ratio);
    }
    zrveta.push(1.0);
    Ok(zrveta)
}

#[inline(always)]
fn ilmc_limit_step(
    raw_val: f64,
    zmin: f64,
    zmax: f64,
    zrveta_k: f64,
    zsurpl: &mut f64,
    conserve_vertical: bool,
) -> f64 {
    let zxf = if conserve_vertical {
        raw_val + *zsurpl
    } else {
        raw_val
    };
    if !zxf.is_finite() || !zmin.is_finite() || !zmax.is_finite() {
        *zsurpl = 0.0;
        return f64::NAN;
    }
    let (lo, hi) = if zmin <= zmax {
        (zmin, zmax)
    } else {
        (zmax, zmin)
    };
    let limited = zxf.min(hi).max(lo);
    if conserve_vertical {
        let zdmax = zxf.max(hi) - hi;
        let zdmin = zxf.min(lo) - lo;
        let surplus = if zdmax.abs() >= zdmin.abs() {
            zdmax
        } else {
            zdmin
        };
        *zsurpl = surplus * zrveta_k;
    }
    limited
}

#[inline(always)]
fn ilmc_apply_raw_step(
    raw_val: f64,
    zmin: f64,
    zmax: f64,
    has_bounds: bool,
    zrveta_k: f64,
    zsurpl: &mut f64,
    conserve_vertical: bool,
) -> f64 {
    if has_bounds {
        ilmc_limit_step(raw_val, zmin, zmax, zrveta_k, zsurpl, conserve_vertical)
    } else if !raw_val.is_finite() {
        *zsurpl = 0.0;
        f64::NAN
    } else if conserve_vertical {
        let out = raw_val + *zsurpl;
        *zsurpl = 0.0;
        out
    } else {
        raw_val
    }
}

fn split_level_col_tiles_mut<T>(
    buf: &mut [T],
    nlev: usize,
    ncol: usize,
    tile_cols: usize,
) -> Vec<(usize, Vec<&mut [T]>)> {
    let n_tiles = ncol.div_ceil(tile_cols);
    let mut tiles: Vec<(usize, Vec<&mut [T]>)> = (0..n_tiles)
        .map(|ti| (ti * tile_cols, Vec::with_capacity(nlev)))
        .collect();
    for row in buf.chunks_exact_mut(ncol) {
        for (ti, chunk) in row.chunks_mut(tile_cols).enumerate() {
            tiles[ti].1.push(chunk);
        }
    }
    tiles
}

fn split_multi_level_col_tiles_mut<'a, 'b, T>(
    out_slices: &'b mut [&'a mut [T]],
    nlev: usize,
    ncol: usize,
    tile_cols: usize,
) -> Vec<(usize, Vec<Vec<&'b mut [T]>>)>
where
    'a: 'b,
{
    let n_fields = out_slices.len();
    let n_tiles = ncol.div_ceil(tile_cols);
    let mut tiles: Vec<(usize, Vec<Vec<&'b mut [T]>>)> = (0..n_tiles)
        .map(|ti| {
            (
                ti * tile_cols,
                (0..n_fields).map(|_| Vec::with_capacity(nlev)).collect(),
            )
        })
        .collect();
    for (f_idx, slice) in out_slices.iter_mut().enumerate() {
        for row in slice.chunks_exact_mut(ncol) {
            for (ti, chunk) in row.chunks_mut(tile_cols).enumerate() {
                tiles[ti].1[f_idx].push(chunk);
            }
        }
    }
    tiles
}

/// Apply the OpenIFS CY50R1 `LAQMLIMITER` (`LDQM3DCONS`) vertical ILMC mass-conserving
/// Bermejo–Staniforth quasi-monotone limiter on C-contiguous `(nlev, ncol)` arrays.
///
/// Sweeps top-down (`k = 0..nlev`) inside L1-cache-resident column tiles (`TILE_COLS = 128`)
/// with stack-allocated `zsurpl`, clamping each value into `[zmin, zmax]` (ordered `(min, max)`
/// if `zmin > zmax`) and propagating overshoot/undershoot excess downward weighted by
/// `compute_vetah_ratios` when `conserve_vertical == true`.
pub fn apply_qm_limiter<T: FullposFloat>(
    pxf: &[T],
    zmin: &[T],
    zmax: &[T],
    vetah: Option<&[f64]>,
    nlev: usize,
    ncol: usize,
    conserve_vertical: bool,
) -> Result<Vec<T>> {
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "nlev must be at least 1".to_string(),
        ));
    }
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(
            "ncol must be at least 1".to_string(),
        ));
    }
    let total = nlev
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("nlev * ncol overflows usize".to_string()))?;
    if pxf.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} elements ({nlev} x {ncol}) for pxf"),
            format!("{} elements", pxf.len()),
        ));
    }
    if zmin.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} elements ({nlev} x {ncol}) for zmin"),
            format!("{} elements", zmin.len()),
        ));
    }
    if zmax.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} elements ({nlev} x {ncol}) for zmax"),
            format!("{} elements", zmax.len()),
        ));
    }
    let zrveta = match vetah {
        Some(vh) => compute_vetah_ratios(vh, nlev)?,
        None if conserve_vertical => vec![1.0_f64; nlev],
        None => Vec::new(),
    };

    let mut out = vec![T::zero(); total];
    let run_tile = |t0: usize, out_rows: &mut [&mut [T]]| {
        let tile_len = out_rows[0].len();
        let mut zsurpl = [0.0_f64; QM_TILE_COLS];
        for (k, out_row) in out_rows.iter_mut().enumerate() {
            let row_off = k * ncol + t0;
            let r_k = if conserve_vertical { zrveta[k] } else { 0.0 };
            let pxf_row = &pxf[row_off..row_off + tile_len];
            let zmin_row = &zmin[row_off..row_off + tile_len];
            let zmax_row = &zmax[row_off..row_off + tile_len];
            for lj in 0..tile_len {
                let v = ilmc_limit_step(
                    pxf_row[lj].to_f64(),
                    zmin_row[lj].to_f64(),
                    zmax_row[lj].to_f64(),
                    r_k,
                    &mut zsurpl[lj],
                    conserve_vertical,
                );
                out_row[lj] = T::from_f64(v);
            }
        }
    };

    let par = ncol > QM_TILE_COLS && fullpos_core::streaming::should_parallelize(total);
    if par {
        let mut tiles = split_level_col_tiles_mut(&mut out, nlev, ncol, QM_TILE_COLS);
        tiles.par_iter_mut().for_each(|(t0, out_rows)| {
            run_tile(*t0, out_rows);
        });
    } else {
        for t0 in (0..ncol).step_by(QM_TILE_COLS) {
            let t1 = (t0 + QM_TILE_COLS).min(ncol);
            let tile_len = t1 - t0;
            let mut zsurpl = [0.0_f64; QM_TILE_COLS];
            for k in 0..nlev {
                let row_off = k * ncol + t0;
                let r_k = if conserve_vertical { zrveta[k] } else { 0.0 };
                let pxf_row = &pxf[row_off..row_off + tile_len];
                let zmin_row = &zmin[row_off..row_off + tile_len];
                let zmax_row = &zmax[row_off..row_off + tile_len];
                let out_row = &mut out[row_off..row_off + tile_len];
                for lj in 0..tile_len {
                    let v = ilmc_limit_step(
                        pxf_row[lj].to_f64(),
                        zmin_row[lj].to_f64(),
                        zmax_row[lj].to_f64(),
                        r_k,
                        &mut zsurpl[lj],
                        conserve_vertical,
                    );
                    out_row[lj] = T::from_f64(v);
                }
            }
        }
    }
    Ok(out)
}

#[inline]
fn eval_cubic_point_raw<T: FullposFloat>(
    field: &[T],
    npts_horiz: usize,
    hs: &HorizStencil,
    vq: &VerticalQuery,
    qm3d: bool,
    stencil: Sl3dStencil,
) -> (f64, f64, f64, bool) {
    let h_idx = &hs.h_idx;
    let pdlo = &hs.pdlo;
    let pcla = &hs.pcla;
    let (z1, f111, f211, f121, f221, ok1, z2, f112, f212, f122, f222, ok2, z0, ok0, z3, ok3) =
        match stencil {
            Sl3dStencil::Full => {
                let (z1, a1, b1, c1, d1, ok1) =
                    eval_horiz_16_level(field, vq.k[1] * npts_horiz, h_idx, &hs.pclo, pcla, false);
                let (z2, a2, b2, c2, d2, ok2) =
                    eval_horiz_16_level(field, vq.k[2] * npts_horiz, h_idx, &hs.pclo, pcla, false);
                let (z0, ok0) = if vq.is_linear_vert {
                    (0.0, true)
                } else {
                    let (v, _, _, _, _, ok) = eval_horiz_16_level(
                        field,
                        vq.k[0] * npts_horiz,
                        h_idx,
                        &hs.pclo,
                        pcla,
                        false,
                    );
                    (v, ok)
                };
                let (z3, ok3) = if vq.is_linear_vert {
                    (0.0, true)
                } else {
                    let (v, _, _, _, _, ok) = eval_horiz_16_level(
                        field,
                        vq.k[3] * npts_horiz,
                        h_idx,
                        &hs.pclo,
                        pcla,
                        false,
                    );
                    (v, ok)
                };
                (
                    z1, a1, b1, c1, d1, ok1, z2, a2, b2, c2, d2, ok2, z0, ok0, z3, ok3,
                )
            }
            Sl3dStencil::Compact => {
                let (z1, a1, b1, c1, d1, ok1) = eval_horiz_12_level(
                    field,
                    vq.k[1] * npts_horiz,
                    h_idx,
                    pdlo,
                    &hs.pclo[1],
                    &hs.pclo[2],
                    pcla,
                    false,
                );
                let (z2, a2, b2, c2, d2, ok2) = eval_horiz_12_level(
                    field,
                    vq.k[2] * npts_horiz,
                    h_idx,
                    pdlo,
                    &hs.pclo[1],
                    &hs.pclo[2],
                    pcla,
                    false,
                );
                let (z0, ok0) = if vq.is_linear_vert {
                    (0.0, true)
                } else {
                    eval_horiz_4_level(
                        field,
                        vq.k[0] * npts_horiz,
                        h_idx,
                        hs.pdlat,
                        pdlo[1],
                        pdlo[2],
                    )
                };
                let (z3, ok3) = if vq.is_linear_vert {
                    (0.0, true)
                } else {
                    eval_horiz_4_level(
                        field,
                        vq.k[3] * npts_horiz,
                        h_idx,
                        hs.pdlat,
                        pdlo[1],
                        pdlo[2],
                    )
                };
                (
                    z1, a1, b1, c1, d1, ok1, z2, a2, b2, c2, d2, ok2, z0, ok0, z3, ok3,
                )
            }
        };

    if !(ok0 && ok1 && ok2 && ok3) {
        return (f64::NAN, 0.0, 0.0, false);
    }

    let val = if vq.is_linear_vert {
        z1 + vq.pdver * (z2 - z1)
    } else {
        z0 + vq.pvintw[0] * (z1 - z0) + vq.pvintw[1] * (z2 - z0) + vq.pvintw[2] * (z3 - z0)
    };

    if !val.is_finite() {
        return (f64::NAN, 0.0, 0.0, false);
    }
    if qm3d && !vq.is_extrap {
        let (zmin, zmax) = qm_bounds_8(f111, f211, f121, f221, f112, f212, f122, f222);
        (val, zmin, zmax, true)
    } else {
        (val, 0.0, 0.0, false)
    }
}

#[inline]
fn eval_weno_point_raw<T: FullposFloat>(
    field: &[T],
    npts_horiz: usize,
    hs: &HorizStencil,
    vq: &VerticalQuery,
    stencil: Sl3dStencil,
) -> (f64, f64, f64, bool) {
    let h_idx = &hs.h_idx;
    let pdlo = &hs.pdlo;
    let pcla = &hs.pcla;
    let pclo1 = &hs.pclo[1];
    let pclo2 = &hs.pclo[2];
    let pclo_full = &hs.pclo;

    let qm_1d = stencil == Sl3dStencil::Compact;
    let (z2, f111, f211, f121, f221, ok2) = match stencil {
        Sl3dStencil::Full => {
            eval_horiz_16_level(field, vq.k[1] * npts_horiz, h_idx, pclo_full, pcla, qm_1d)
        }
        Sl3dStencil::Compact => eval_horiz_12_level(
            field,
            vq.k[1] * npts_horiz,
            h_idx,
            pdlo,
            pclo1,
            pclo2,
            pcla,
            qm_1d,
        ),
    };
    let (z3, f112, f212, f122, f222, ok3) = match stencil {
        Sl3dStencil::Full => {
            eval_horiz_16_level(field, vq.k[2] * npts_horiz, h_idx, pclo_full, pcla, qm_1d)
        }
        Sl3dStencil::Compact => eval_horiz_12_level(
            field,
            vq.k[2] * npts_horiz,
            h_idx,
            pdlo,
            pclo1,
            pclo2,
            pcla,
            qm_1d,
        ),
    };
    if !(ok2 && ok3) {
        return (f64::NAN, 0.0, 0.0, false);
    }

    let val = if vq.weno_full {
        let (z0, ok0) = match stencil {
            Sl3dStencil::Full => {
                let (v, _, _, _, _, ok) =
                    eval_horiz_16_level(field, vq.k[4] * npts_horiz, h_idx, pclo_full, pcla, false);
                (v, ok)
            }
            Sl3dStencil::Compact => eval_horiz_4_level(
                field,
                vq.k[4] * npts_horiz,
                h_idx,
                hs.pdlat,
                pdlo[1],
                pdlo[2],
            ),
        };
        let (z1, _, _, _, _, ok1) = match stencil {
            Sl3dStencil::Full => {
                eval_horiz_16_level(field, vq.k[0] * npts_horiz, h_idx, pclo_full, pcla, false)
            }
            Sl3dStencil::Compact => eval_horiz_12_level(
                field,
                vq.k[0] * npts_horiz,
                h_idx,
                pdlo,
                pclo1,
                pclo2,
                pcla,
                false,
            ),
        };
        let (z4, _, _, _, _, ok4) = match stencil {
            Sl3dStencil::Full => {
                eval_horiz_16_level(field, vq.k[3] * npts_horiz, h_idx, pclo_full, pcla, false)
            }
            Sl3dStencil::Compact => eval_horiz_12_level(
                field,
                vq.k[3] * npts_horiz,
                h_idx,
                pdlo,
                pclo1,
                pclo2,
                pcla,
                false,
            ),
        };
        let (z5, ok5) = match stencil {
            Sl3dStencil::Full => {
                let (v, _, _, _, _, ok) =
                    eval_horiz_16_level(field, vq.k[5] * npts_horiz, h_idx, pclo_full, pcla, false);
                (v, ok)
            }
            Sl3dStencil::Compact => eval_horiz_4_level(
                field,
                vq.k[5] * npts_horiz,
                h_idx,
                hs.pdlat,
                pdlo[1],
                pdlo[2],
            ),
        };
        if !(ok0 && ok1 && ok4 && ok5) {
            return (f64::NAN, 0.0, 0.0, false);
        }
        let z = [z0, z1, z2, z3, z4, z5];
        let p0 =
            z1 + vq.weno_vw[0] * (z2 - z1) + vq.weno_vw[1] * (z3 - z1) + vq.weno_vw[2] * (z4 - z1);
        let p1 =
            z2 + vq.weno_vw[3] * (z3 - z2) + vq.weno_vw[4] * (z4 - z2) + vq.weno_vw[5] * (z5 - z2);
        let p2 =
            z0 + vq.weno_vw[6] * (z1 - z0) + vq.weno_vw[7] * (z2 - z0) + vq.weno_vw[8] * (z3 - z0);
        weno_combine_vertical(z, [p0, p1, p2], vq.weno_pcw, qm_1d)
    } else if vq.weno_cubic_fallback {
        let (z1, ok1) = match stencil {
            Sl3dStencil::Full => {
                let (v, _, _, _, _, ok) =
                    eval_horiz_16_level(field, vq.k[0] * npts_horiz, h_idx, pclo_full, pcla, false);
                (v, ok)
            }
            Sl3dStencil::Compact => eval_horiz_4_level(
                field,
                vq.k[0] * npts_horiz,
                h_idx,
                hs.pdlat,
                pdlo[1],
                pdlo[2],
            ),
        };
        let (z4, ok4) = match stencil {
            Sl3dStencil::Full => {
                let (v, _, _, _, _, ok) =
                    eval_horiz_16_level(field, vq.k[3] * npts_horiz, h_idx, pclo_full, pcla, false);
                (v, ok)
            }
            Sl3dStencil::Compact => eval_horiz_4_level(
                field,
                vq.k[3] * npts_horiz,
                h_idx,
                hs.pdlat,
                pdlo[1],
                pdlo[2],
            ),
        };
        if !(ok1 && ok4) {
            return (f64::NAN, 0.0, 0.0, false);
        }
        let p = z1 + vq.pvintw[0] * (z2 - z1) + vq.pvintw[1] * (z3 - z1) + vq.pvintw[2] * (z4 - z1);
        if qm_1d {
            p.clamp(z2.min(z3), z2.max(z3))
        } else {
            p
        }
    } else {
        let p = z2 + vq.pdver * (z3 - z2);
        if vq.is_extrap || !qm_1d {
            p
        } else {
            p.clamp(z2.min(z3), z2.max(z3))
        }
    };

    if !val.is_finite() {
        return (f64::NAN, 0.0, 0.0, false);
    }
    if vq.is_extrap {
        (val, 0.0, 0.0, false)
    } else {
        let (zmin, zmax) = qm_bounds_8(f111, f211, f121, f221, f112, f212, f122, f222);
        (val, zmin, zmax, true)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_vspcqm_point_raw<T: FullposFloat>(
    field: &[T],
    npts_horiz: usize,
    spline: &SplineThomas,
    precomputed_c: Option<&[T]>,
    col_scratch: &mut [f64],
    hs: &HorizStencil,
    vq: &VerticalQuery,
    stencil: Sl3dStencil,
) -> (f64, f64, f64, bool) {
    let h_idx = &hs.h_idx;
    let pdlo = &hs.pdlo;
    let pcla = &hs.pcla;
    let nlev = spline.setup.nlev;
    let stride_c = nlev + 2;
    let off1 = vq.k[1] * npts_horiz;
    let off2 = vq.k[2] * npts_horiz;

    let mut vert_col = |h_slot: usize| -> (f64, f64, f64, bool) {
        let col = h_idx[h_slot] as usize;
        let f1 = field[off1 + col].to_f64();
        let f2 = field[off2 + col].to_f64();
        if !(f1.is_finite() && f2.is_finite()) {
            return (f64::NAN, f1, f2, false);
        }
        if vq.is_extrap || nlev < 2 {
            let v = if nlev == 1 {
                f1
            } else {
                f1 + vq.pdver * (f2 - f1)
            };
            return (v, f1, f2, v.is_finite());
        }
        if nlev == 2 {
            let v = f1 + vq.pdver * (f2 - f1);
            let lo = f1.min(f2);
            let hi = f1.max(f2);
            return (v.clamp(lo, hi), f1, f2, true);
        }

        let ks = vq.k_asc;
        let (c0, c1, c2, c3) = if let Some(c_all) = precomputed_c {
            let c_slice = &c_all[col * stride_c..(col + 1) * stride_c];
            (
                c_slice[ks].to_f64(),
                c_slice[ks + 1].to_f64(),
                c_slice[ks + 2].to_f64(),
                c_slice[ks + 3].to_f64(),
            )
        } else {
            spline.solve_column(field, npts_horiz, col, col_scratch);
            (
                col_scratch[ks],
                col_scratch[ks + 1],
                col_scratch[ks + 2],
                col_scratch[ks + 3],
            )
        };
        if !(c0.is_finite() && c1.is_finite() && c2.is_finite() && c3.is_finite()) {
            let v = f1 + vq.pdver * (f2 - f1);
            let lo = f1.min(f2);
            let hi = f1.max(f2);
            return (v.clamp(lo, hi), f1, f2, true);
        }
        let val = vq.pvintws[0] * c0 + vq.pvintws[1] * c1 + vq.pvintws[2] * c2 + vq.pvintws[3] * c3;
        let lo = f1.min(f2);
        let hi = f1.max(f2);
        (val.clamp(lo, hi), f1, f2, true)
    };

    let (zla0, zla1, zla2, zla3, f111, f112, f211, f212, f121, f122, f221, f222) = match stencil {
        Sl3dStencil::Full => {
            let mut z_rows = [0.0_f64; 4];
            let mut c_inner = [0.0_f64; 8];
            for m in 0..4 {
                let b = 4 * m;
                let (v0, _, _, ok0) = vert_col(b);
                let (v1, a1, a2, ok1) = vert_col(b + 1);
                let (v2, b1, b2, ok2) = vert_col(b + 2);
                let (v3, _, _, ok3) = vert_col(b + 3);
                if !(ok0 && ok1 && ok2 && ok3) {
                    return (f64::NAN, 0.0, 0.0, false);
                }
                if m == 1 {
                    c_inner[0] = a1;
                    c_inner[1] = a2;
                    c_inner[2] = b1;
                    c_inner[3] = b2;
                } else if m == 2 {
                    c_inner[4] = a1;
                    c_inner[5] = a2;
                    c_inner[6] = b1;
                    c_inner[7] = b2;
                }
                let w = &hs.pclo[m];
                z_rows[m] = v0 + w[1] * (v1 - v0) + w[2] * (v2 - v0) + w[3] * (v3 - v0);
            }
            (
                z_rows[0], z_rows[1], z_rows[2], z_rows[3], c_inner[0], c_inner[1], c_inner[2],
                c_inner[3], c_inner[4], c_inner[5], c_inner[6], c_inner[7],
            )
        }
        Sl3dStencil::Compact => {
            let (z01, _, _, ok0) = vert_col(1);
            let (z02, _, _, ok1) = vert_col(2);
            let (z10, _, _, ok2) = vert_col(4);
            let (z11, f111, f112, ok3) = vert_col(5);
            let (z12, f211, f212, ok4) = vert_col(6);
            let (z13, _, _, ok5) = vert_col(7);
            let (z20, _, _, ok6) = vert_col(8);
            let (z21, f121, f122, ok7) = vert_col(9);
            let (z22, f221, f222, ok8) = vert_col(10);
            let (z23, _, _, ok9) = vert_col(11);
            let (z31, _, _, ok10) = vert_col(13);
            let (z32, _, _, ok11) = vert_col(14);

            if !(ok0 && ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && ok8 && ok9 && ok10 && ok11)
            {
                return (f64::NAN, 0.0, 0.0, false);
            }
            let pclo1 = &hs.pclo[1];
            let pclo2 = &hs.pclo[2];
            let zla0 = z01 + pdlo[0] * (z02 - z01);
            let zla1 =
                z10 + pclo1[1] * (z11 - z10) + pclo1[2] * (z12 - z10) + pclo1[3] * (z13 - z10);
            let zla2 =
                z20 + pclo2[1] * (z21 - z20) + pclo2[2] * (z22 - z20) + pclo2[3] * (z23 - z20);
            let zla3 = z31 + pdlo[3] * (z32 - z31);
            (
                zla0, zla1, zla2, zla3, f111, f112, f211, f212, f121, f122, f221, f222,
            )
        }
    };

    let pxf = zla0 + pcla[0] * (zla1 - zla0) + pcla[1] * (zla2 - zla0) + pcla[2] * (zla3 - zla0);
    if !pxf.is_finite() {
        return (f64::NAN, 0.0, 0.0, false);
    }
    if vq.is_extrap {
        (pxf, 0.0, 0.0, false)
    } else {
        let (zmin, zmax) = qm_bounds_8(f111, f211, f121, f221, f112, f212, f122, f222);
        (pxf, zmin, zmax, true)
    }
}

/// Precomputed 3D Semi-Lagrangian stencil plan shared across multiple fields/variables.
#[derive(Debug, Clone)]
pub struct Sl3dPlan {
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    nlev: usize,
    npts_horiz: usize,
    n_pts: usize,
    spline: Option<SplineThomas>,
    storage: Sl3dPlanStorage,
}

#[derive(Debug, Clone)]
enum Sl3dPlanStorage {
    Linear(Vec<LinearPlanPoint>),
    Cubic(Vec<CubicPlanPoint>),
    Vspcqm(Vec<VspcqmPlanPoint>),
    Weno(Vec<WenoPlanPoint>),
}

#[derive(Debug, Clone, Copy)]
struct LinearPlanPoint {
    h4: [u32; 4],
    k1: u32,
    k2: u32,
    pdlat: f64,
    d1: f64,
    d2: f64,
    pdver: f64,
    is_nan: bool,
}

#[derive(Debug, Clone, Copy)]
struct CubicPlanPoint {
    h_idx: [u32; 16],
    v_k: [u32; 4],
    pdlat: f64,
    pdlo: [f64; 4],
    pcla: [f64; 3],
    pdver: f64,
    pvintw: [f64; 3],
    flags: u8,
}

#[derive(Debug, Clone, Copy)]
struct VspcqmPlanPoint {
    h_idx: [u32; 16],
    k1: u32,
    k2: u32,
    k_asc: u32,
    pdlo: [f64; 4],
    pcla: [f64; 3],
    pdver: f64,
    pvintws: [f64; 4],
    flags: u8,
}

#[derive(Debug, Clone, Copy)]
struct WenoPlanPoint {
    h_idx: [u32; 16],
    v_k: [u32; 6],
    pdlat: f64,
    pdlo: [f64; 4],
    pcla: [f64; 3],
    pdver: f64,
    pvintw: [f64; 3],
    weno_vw: [f64; 9],
    weno_pcw: [f64; 3],
    flags: u8,
}

const FLAG_NAN: u8 = 1 << 0;
const FLAG_LINEAR_VERT: u8 = 1 << 1;
const FLAG_EXTRAP: u8 = 1 << 2;
const FLAG_WENO_FULL: u8 = 1 << 3;
const FLAG_WENO_CUBIC_FALLBACK: u8 = 1 << 4;

#[inline]
fn pack_vq_flags(vq: &VerticalQuery) -> u8 {
    let mut flags = 0_u8;
    if vq.out_of_bounds_nan {
        flags |= FLAG_NAN;
    }
    if vq.is_linear_vert {
        flags |= FLAG_LINEAR_VERT;
    }
    if vq.is_extrap {
        flags |= FLAG_EXTRAP;
    }
    if vq.weno_full {
        flags |= FLAG_WENO_FULL;
    }
    if vq.weno_cubic_fallback {
        flags |= FLAG_WENO_CUBIC_FALLBACK;
    }
    flags
}

#[inline]
fn horiz_stencil_from_parts(
    h_idx: [u32; 16],
    pdlat: f64,
    pdlo: [f64; 4],
    pcla: [f64; 3],
    stencil: Sl3dStencil,
) -> HorizStencil {
    let pclo1 = cubic_lagrange_uniform_weights(pdlo[1]);
    let pclo2 = cubic_lagrange_uniform_weights(pdlo[2]);
    let pclo = if stencil == Sl3dStencil::Full {
        [
            cubic_lagrange_uniform_weights(pdlo[0]),
            pclo1,
            pclo2,
            cubic_lagrange_uniform_weights(pdlo[3]),
        ]
    } else {
        [[0.0; 4], pclo1, pclo2, [0.0; 4]]
    };
    HorizStencil {
        h_idx,
        pdlat,
        pdlo,
        pcla,
        pclo,
    }
}

fn prepare_pressure_spec<'a, T: FullposFloat>(
    levels: &'a [f64],
    log_p: bool,
    method: Sl3dMethod,
) -> Result<(VerticalSpec<'a, T>, Option<SplineThomas>)> {
    if levels.is_empty() {
        return Err(FullposError::InvalidArgument(
            "levels must not be empty".to_string(),
        ));
    }
    let mut z_coords = Vec::with_capacity(levels.len());
    for (i, &p) in levels.iter().enumerate() {
        if !p.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "levels[{i}] must be finite, got {p}"
            )));
        }
        if log_p && p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "levels[{i}] must be positive when log_p=True, got {p}"
            )));
        }
        z_coords.push(if log_p { p.ln() } else { p });
    }
    let descending = z_coords.len() >= 2 && z_coords[1] < z_coords[0];
    for i in 1..z_coords.len() {
        if (!descending && z_coords[i] <= z_coords[i - 1])
            || (descending && z_coords[i] >= z_coords[i - 1])
        {
            return Err(FullposError::InvalidArgument(
                "levels must be strictly monotonic".to_string(),
            ));
        }
    }
    let (z_min, z_max) = if descending {
        (z_coords[z_coords.len() - 1], z_coords[0])
    } else {
        (z_coords[0], z_coords[z_coords.len() - 1])
    };
    let spline = if method == Sl3dMethod::Vspcqm {
        Some(SplineThomas::build(&z_coords)?)
    } else {
        None
    };
    Ok((
        VerticalSpec::Pressure {
            levels,
            z_coords,
            descending,
            z_min,
            z_max,
            log_p,
        },
        spline,
    ))
}

fn build_mid_hybrid_ab(ak: &[f64], bk: &[f64], nlev: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if ak.len() != bk.len() {
        return Err(FullposError::dim_mismatch(
            format!("ak.len() == bk.len() ({})", ak.len()),
            format!("bk.len() = {}", bk.len()),
        ));
    }
    let (ak_mid, bk_mid) = if ak.len() == nlev + 1 {
        let mut am = Vec::with_capacity(nlev);
        let mut bm = Vec::with_capacity(nlev);
        for k in 0..nlev {
            am.push(0.5 * (ak[k] + ak[k + 1]));
            bm.push(0.5 * (bk[k] + bk[k + 1]));
        }
        (am, bm)
    } else if ak.len() == nlev {
        (ak.to_vec(), bk.to_vec())
    } else {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {nlev} or {}", nlev + 1),
            format!("ak/bk length {}", ak.len()),
        ));
    };
    for i in 0..nlev {
        if !ak_mid[i].is_finite() || !bk_mid[i].is_finite() {
            return Err(FullposError::InvalidArgument(
                "hybrid coefficients ak/bk must be finite".to_string(),
            ));
        }
    }
    Ok((ak_mid, bk_mid))
}

fn prepare_hybrid_spec<'a, T: FullposFloat>(
    ak: &[f64],
    bk: &[f64],
    sp: &'a [T],
    grid: &'a Sl3dHorizontalGrid,
    nlev: usize,
    log_p: bool,
    method: Sl3dMethod,
) -> Result<(VerticalSpec<'a, T>, Option<SplineThomas>)> {
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "nlev must be positive".to_string(),
        ));
    }
    grid.validate_sp_len(sp.len())?;
    let (ak_mid, bk_mid) = build_mid_hybrid_ab(ak, bk, nlev)?;

    // Choose a clean reference surface pressure (mean finite sp) for B-spline knots when Vspcqm.
    let mut sum_sp = 0.0_f64;
    let mut cnt_sp = 0_usize;
    for &v in sp {
        let vf = v.to_f64();
        if vf.is_finite() && vf > 0.0 {
            sum_sp += vf;
            cnt_sp += 1;
        }
    }
    let ps_ref = if cnt_sp > 0 {
        sum_sp / (cnt_sp as f64)
    } else {
        101_325.0
    };

    // Validate strict monotonicity at ps_ref.
    let mut p_ref = Vec::with_capacity(nlev);
    for k in 0..nlev {
        let pk = ak_mid[k] + bk_mid[k] * ps_ref;
        if log_p && pk <= 0.0 {
            return Err(FullposError::InvalidArgument(
                "hybrid full-level pressure must be positive when log_p=True".to_string(),
            ));
        }
        p_ref.push(if log_p { pk.ln() } else { pk });
    }
    let desc = nlev >= 2 && p_ref[1] < p_ref[0];
    for i in 1..nlev {
        if (!desc && p_ref[i] <= p_ref[i - 1]) || (desc && p_ref[i] >= p_ref[i - 1]) {
            return Err(FullposError::InvalidArgument(
                "hybrid full-level pressures must be strictly monotonic".to_string(),
            ));
        }
    }

    let (spline, v_ref, v_ref_flipped) = if method == Sl3dMethod::Vspcqm {
        let th = SplineThomas::build(&p_ref)?;
        let v_asc = th.setup.v_asc.clone();
        let fl = th.setup.v_flipped;
        (Some(th), v_asc, fl)
    } else {
        (None, Vec::new(), false)
    };

    Ok((
        VerticalSpec::Hybrid {
            ak_mid,
            bk_mid,
            sp,
            grid,
            log_p,
            use_cubic_sp: method != Sl3dMethod::Linear,
            v_ref,
            v_ref_flipped,
        },
        spline,
    ))
}

impl Sl3dHorizontalGrid {
    fn validate_sp_len(&self, len: usize) -> Result<()> {
        if len != self.npts_horiz {
            return Err(FullposError::dim_mismatch(
                format!("{} surface pressure points", self.npts_horiz),
                format!("{len} surface pressure points"),
            ));
        }
        Ok(())
    }
}

fn validate_query_coords(
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
) -> Result<usize> {
    let n = target_lats_rad.len();
    if target_lons_rad.len() != n || target_levels.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("{n} target query points"),
            format!(
                "lats={}, lons={}, levels={}",
                n,
                target_lons_rad.len(),
                target_levels.len()
            ),
        ));
    }
    Ok(n)
}

/// OpenIFS CY50R1 `LAITLIF` / `LASCAW` COMAD deformation-aware linear weight parameters.
#[derive(Debug, Clone, Copy)]
pub struct Sl3dComadWeights<'a> {
    /// Master COMAD enable switch (`LDCOMAD`).
    pub enabled: bool,
    /// Horizontal COMAD switch (`LDCOMADH`: scales zonal `stddis_u` & meridional `stddis_v`).
    pub horiz: bool,
    /// Vertical COMAD switch (`LDCOMADV`: scales vertical `stddis_w`).
    pub vert: bool,
    /// Zonal deformation factor `PSTDDISU` (`len == 1` broadcast or `len == n_pts`).
    pub stddis_u: Option<&'a [f64]>,
    /// Meridional deformation factor `PSTDDISV` (`len == 1` broadcast or `len == n_pts`).
    pub stddis_v: Option<&'a [f64]>,
    /// Vertical deformation factor `PSTDDISW` (`len == 1` broadcast or `len == n_pts`).
    pub stddis_w: Option<&'a [f64]>,
}

impl Default for Sl3dComadWeights<'_> {
    fn default() -> Self {
        Self {
            enabled: false,
            horiz: true,
            vert: true,
            stddis_u: None,
            stddis_v: None,
            stddis_w: None,
        }
    }
}

/// Execution options for 3D Semi-Lagrangian evaluation (`LAITLIF` / `LAQMLIMITER`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Sl3dApplyOptions<'a> {
    /// Accumulate into `out` (`out += interpolated`, OpenIFS `LDADD = .TRUE.`).
    pub add: bool,
    /// Evaluate only the lowest target vertical level (`KFLEV`, OpenIFS `LD2D = .TRUE.`).
    pub two_dimensional: bool,
    /// Enable CY50R1 `LAQMLIMITER` (`LDQM3DCONS`) vertical ILMC mass conservation.
    pub conserve_vertical: bool,
    /// Optional half-level coordinates `vetah` (`len == nlev_out + 1`) for ILMC ratios.
    pub vetah: Option<&'a [f64]>,
    /// Number of output vertical levels when target points are laid out as `(nlev_out, ncol_out)`.
    pub nlev_out: Option<usize>,
}

fn validate_comad_slice(name: &str, slice: Option<&[f64]>, n_pts: usize) -> Result<()> {
    if let Some(s) = slice {
        if s.len() != 1 && s.len() != n_pts {
            return Err(FullposError::dim_mismatch(
                format!("{name} length 1 or {n_pts}"),
                format!("{name} length {}", s.len()),
            ));
        }
    }
    Ok(())
}

fn validate_comad_weights(
    method: Sl3dMethod,
    n_pts: usize,
    comad: Sl3dComadWeights<'_>,
) -> Result<()> {
    validate_comad_slice("stddis_u", comad.stddis_u, n_pts)?;
    validate_comad_slice("stddis_v", comad.stddis_v, n_pts)?;
    validate_comad_slice("stddis_w", comad.stddis_w, n_pts)?;
    if comad.enabled && method != Sl3dMethod::Linear {
        return Err(FullposError::InvalidArgument(
            "comad=True is only supported with linear ('linear', 'laitli', or 'laitlif') interpolation"
                .to_string(),
        ));
    }
    Ok(())
}

#[inline]
fn comad_scale_at(slice: Option<&[f64]>, pt_idx: usize) -> f64 {
    match slice {
        None => 1.0,
        Some([v]) => *v,
        Some(s) => s[pt_idx],
    }
}

#[inline]
fn slice_comad_range(slice: Option<&[f64]>, start_pt: usize, out_pts: usize) -> Option<&[f64]> {
    match slice {
        None => None,
        Some(s) if s.len() <= 1 => Some(s),
        Some(s) => Some(&s[start_pt..start_pt + out_pts]),
    }
}

#[inline]
fn slice_comad_weights<'a>(
    comad: Sl3dComadWeights<'a>,
    start_pt: usize,
    out_pts: usize,
) -> Sl3dComadWeights<'a> {
    Sl3dComadWeights {
        enabled: comad.enabled,
        horiz: comad.horiz,
        vert: comad.vert,
        stddis_u: slice_comad_range(comad.stddis_u, start_pt, out_pts),
        stddis_v: slice_comad_range(comad.stddis_v, start_pt, out_pts),
        stddis_w: slice_comad_range(comad.stddis_w, start_pt, out_pts),
    }
}

#[inline]
fn apply_comad_linear_weights(
    pdlat: f64,
    d1: f64,
    d2: f64,
    pdver: f64,
    su: f64,
    sv: f64,
    sw: f64,
) -> (f64, f64, f64, f64, bool) {
    if !(su.is_finite() && sv.is_finite() && sw.is_finite()) {
        return (0.0, 0.0, 0.0, 0.0, true);
    }
    let pdlat_mad = pdlat * sv + 0.5 * (1.0 - sv);
    let d1_mad = d1 * su + 0.5 * (1.0 - su);
    let d2_mad = d2 * su + 0.5 * (1.0 - su);
    let pdver_mad = 0.5 + (pdver - 0.5) * sw;
    (pdlat_mad, d1_mad, d2_mad, pdver_mad, false)
}

#[inline(always)]
fn write_sl3d_out<T: FullposFloat>(dst: &mut T, val: f64, add: bool) {
    *dst = if add {
        T::from_f64(dst.to_f64() + val)
    } else {
        T::from_f64(val)
    };
}

fn validate_out_slice_len(nbatch: usize, out_pts: usize, out_len: usize) -> Result<()> {
    let expected = nbatch.checked_mul(out_pts).ok_or_else(|| {
        FullposError::InvalidArgument("output element count overflows usize".to_string())
    })?;
    if out_len != expected {
        return Err(FullposError::dim_mismatch(
            format!("{expected} output elements ({nbatch} x {out_pts})"),
            format!("{out_len} output elements"),
        ));
    }
    Ok(())
}

#[allow(clippy::type_complexity, clippy::manual_is_multiple_of)]
fn resolve_apply_plan(
    method: Sl3dMethod,
    n_pts: usize,
    opts: Sl3dApplyOptions<'_>,
) -> Result<(usize, usize, Option<(usize, usize, Vec<f64>)>)> {
    if opts.two_dimensional {
        if opts.conserve_vertical {
            return Err(FullposError::InvalidArgument(
                "two_dimensional=True cannot be combined with conserve_vertical=True".to_string(),
            ));
        }
        let nl = opts.nlev_out.unwrap_or(1);
        if nl == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev_out must be at least 1".to_string(),
            ));
        }
        if n_pts % nl != 0 {
            return Err(FullposError::dim_mismatch(
                format!("n_pts divisible by nlev_out={nl}"),
                format!("n_pts={n_pts}"),
            ));
        }
        if let Some(vh) = opts.vetah {
            let _ = compute_vetah_ratios(vh, nl)?;
        }
        let ncol_out = n_pts / nl;
        let start_pt = (nl - 1) * ncol_out;
        return Ok((start_pt, ncol_out, None));
    }
    let cons = validate_conserve_vertical(
        method,
        n_pts,
        opts.conserve_vertical,
        opts.vetah,
        opts.nlev_out,
    )?;
    Ok((0, n_pts, cons))
}

#[inline]
fn build_linear_plan_point<T: FullposFloat>(
    grid: &Sl3dHorizontalGrid,
    vspec: &VerticalSpec<'_, T>,
    pt: (f64, f64, f64),
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    pt_idx: usize,
) -> LinearPlanPoint {
    let (plat, plon, level) = pt;
    if !(plat.is_finite() && plon.is_finite() && level.is_finite()) {
        return LinearPlanPoint {
            h4: [0; 4],
            k1: 0,
            k2: 0,
            pdlat: 0.0,
            d1: 0.0,
            d2: 0.0,
            pdver: 0.0,
            is_nan: true,
        };
    }
    let hs = build_bilinear_stencil(grid, plat, plon);
    let vq = vspec.locate(
        PsEval::Bilinear(&hs),
        level,
        bounds,
        Sl3dMethod::Linear,
        None,
    );
    let (pdlat, d1, d2, pdver, comad_nan) = if comad.enabled {
        let su = if comad.horiz {
            comad_scale_at(comad.stddis_u, pt_idx)
        } else {
            1.0
        };
        let sv = if comad.horiz {
            comad_scale_at(comad.stddis_v, pt_idx)
        } else {
            1.0
        };
        let sw = if comad.vert {
            comad_scale_at(comad.stddis_w, pt_idx)
        } else {
            1.0
        };
        apply_comad_linear_weights(hs.pdlat, hs.d1, hs.d2, vq.pdver, su, sv, sw)
    } else {
        (hs.pdlat, hs.d1, hs.d2, vq.pdver, false)
    };
    LinearPlanPoint {
        h4: hs.h4,
        k1: vq.k[1] as u32,
        k2: vq.k[2] as u32,
        pdlat,
        d1,
        d2,
        pdver,
        is_nan: vq.out_of_bounds_nan || comad_nan,
    }
}

#[inline]
fn build_horiz_vq<T: FullposFloat>(
    grid: &Sl3dHorizontalGrid,
    vspec: &VerticalSpec<'_, T>,
    spline: Option<&SplineThomas>,
    pt: (f64, f64, f64),
    bounds: Sl3dBounds,
    method: Sl3dMethod,
) -> Option<(HorizStencil, VerticalQuery)> {
    let (plat, plon, level) = pt;
    if !(plat.is_finite() && plon.is_finite() && level.is_finite()) {
        return None;
    }
    let hs = build_horiz_stencil(grid, plat, plon);
    let vq = vspec.locate(PsEval::Horiz(&hs), level, bounds, method, spline);
    Some((hs, vq))
}

impl Sl3dPlan {
    /// Precompute a reusable 3D Semi-Lagrangian stencil plan for fixed pressure levels.
    ///
    /// Builds `SLEXTPOL` across-pole virtual rows (if regular/reduced Gaussian) and vertical
    /// `SUVSPLIP` tridiagonal spline weights once when `method == Sl3dMethod::Vspcqm`,
    /// amortizing setup across repeated [`Sl3dPlan::apply_batch`] calls.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pressure(
        grid: &Sl3dHorizontalGrid,
        levels: &[f64],
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
    ) -> Result<Self> {
        Self::from_pressure_with_comad(
            grid,
            levels,
            target_lats_rad,
            target_lons_rad,
            target_levels,
            method,
            stencil,
            log_p,
            bounds,
            Sl3dComadWeights::default(),
        )
    }

    /// Precompute a reusable 3D Semi-Lagrangian stencil plan for fixed pressure levels
    /// with optional OpenIFS CY50R1 `LAITLIF` COMAD deformation weights.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pressure_with_comad(
        grid: &Sl3dHorizontalGrid,
        levels: &[f64],
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
    ) -> Result<Self> {
        let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
        validate_comad_weights(method, n_pts, comad)?;
        let (vspec, spline) = prepare_pressure_spec::<f64>(levels, log_p, method)?;
        let storage = build_plan_storage(
            grid,
            &vspec,
            spline.as_ref(),
            target_lats_rad,
            target_lons_rad,
            target_levels,
            bounds,
            method,
            comad,
            n_pts,
        );
        Ok(Self {
            method,
            stencil,
            nlev: levels.len(),
            npts_horiz: grid.npts_horiz,
            n_pts,
            spline,
            storage,
        })
    }

    /// Precompute a reusable 3D Semi-Lagrangian stencil plan for hybrid `(ak, bk, sp)` levels.
    ///
    /// Evaluates column half/full pressures from `sp` via `GPHPRE` and constructs `SLEXTPOL`
    /// polar extensions + optional vertical B-spline preconditioning for [`Sl3dPlan::apply_batch`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_hybrid<T: FullposFloat>(
        grid: &Sl3dHorizontalGrid,
        ak: &[f64],
        bk: &[f64],
        sp: &[T],
        nlev: usize,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
    ) -> Result<Self> {
        Self::from_hybrid_with_comad(
            grid,
            ak,
            bk,
            sp,
            nlev,
            target_lats_rad,
            target_lons_rad,
            target_levels,
            method,
            stencil,
            log_p,
            bounds,
            Sl3dComadWeights::default(),
        )
    }

    /// Precompute a reusable 3D Semi-Lagrangian stencil plan for hybrid `(ak, bk, sp)` levels
    /// with optional OpenIFS CY50R1 `LAITLIF` COMAD deformation weights.
    #[allow(clippy::too_many_arguments)]
    pub fn from_hybrid_with_comad<T: FullposFloat>(
        grid: &Sl3dHorizontalGrid,
        ak: &[f64],
        bk: &[f64],
        sp: &[T],
        nlev: usize,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
    ) -> Result<Self> {
        let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
        validate_comad_weights(method, n_pts, comad)?;
        let (vspec, spline) = prepare_hybrid_spec(ak, bk, sp, grid, nlev, log_p, method)?;
        let storage = build_plan_storage(
            grid,
            &vspec,
            spline.as_ref(),
            target_lats_rad,
            target_lons_rad,
            target_levels,
            bounds,
            method,
            comad,
            n_pts,
        );
        Ok(Self {
            method,
            stencil,
            nlev,
            npts_horiz: grid.npts_horiz,
            n_pts,
            spline,
            storage,
        })
    }

    /// Number of query points in this plan.
    #[inline]
    pub fn n_pts(&self) -> usize {
        self.n_pts
    }

    /// Number of vertical levels expected by this plan.
    #[inline]
    pub fn nlev(&self) -> usize {
        self.nlev
    }

    /// Number of horizontal points per level expected by this plan.
    #[inline]
    pub fn npts_horiz(&self) -> usize {
        self.npts_horiz
    }

    /// Apply this precomputed 3D stencil plan to `nbatch` 3D fields of layout `(nbatch, nlev, npts_horiz)`.
    ///
    /// Gathers across the `SLEXTPOL` virtual polar halo in native `T` (`f32`/`f64`) with
    /// `f64` accumulation where required by OpenIFS parity.
    pub fn apply_batch<T: FullposFloat>(&self, data: &[T], nbatch: usize) -> Result<Vec<T>> {
        self.apply_batch_with_conservation(data, nbatch, false, None, None)
    }

    /// Apply this precomputed 3D stencil plan with optional CY50R1 `LDQM3DCONS` vertical ILMC
    /// mass-conserving post-limiting over `(nlev_out, ncol_out)` target columns.
    pub fn apply_batch_with_conservation<T: FullposFloat>(
        &self,
        data: &[T],
        nbatch: usize,
        conserve_vertical: bool,
        vetah: Option<&[f64]>,
        nlev_out: Option<usize>,
    ) -> Result<Vec<T>> {
        self.apply_batch_with_options(
            data,
            nbatch,
            Sl3dApplyOptions {
                add: false,
                two_dimensional: false,
                conserve_vertical,
                vetah,
                nlev_out,
            },
        )
    }

    /// Apply this precomputed 3D stencil plan with full CY50R1 `LAITLIF`/`LAQMLIMITER` options,
    /// allocating a fresh output buffer.
    pub fn apply_batch_with_options<T: FullposFloat>(
        &self,
        data: &[T],
        nbatch: usize,
        opts: Sl3dApplyOptions<'_>,
    ) -> Result<Vec<T>> {
        if opts.add {
            return Err(FullposError::InvalidArgument(
                "add=True requires a pre-existing output buffer via apply_batch_into_with_options"
                    .to_string(),
            ));
        }
        let (_, out_pts, _) = resolve_apply_plan(self.method, self.n_pts, opts)?;
        let mut out = vec![T::zero(); nbatch * out_pts];
        self.apply_batch_into_with_options(data, nbatch, &mut out, opts)?;
        Ok(out)
    }

    /// Apply this precomputed 3D stencil plan into a caller-provided `out` slice (`add=True`
    /// accumulates `out += interpolated`, `two_dimensional=True` evaluates only the bottom target
    /// level `nlev_out - 1`).
    pub fn apply_batch_into_with_options<T: FullposFloat>(
        &self,
        data: &[T],
        nbatch: usize,
        out: &mut [T],
        opts: Sl3dApplyOptions<'_>,
    ) -> Result<()> {
        let field_len = self.nlev * self.npts_horiz;
        let expected = nbatch * field_len;
        if data.len() != expected {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{expected} elements ({nbatch} x {} x {})",
                    self.nlev, self.npts_horiz
                ),
                format!("{} elements", data.len()),
            ));
        }
        let (start_pt, out_pts, cons) = resolve_apply_plan(self.method, self.n_pts, opts)?;
        validate_out_slice_len(nbatch, out_pts, out.len())?;
        if out_pts == 0 || nbatch == 0 {
            return Ok(());
        }
        let use_pre_c = matches!((&self.spline, self.method), (Some(_), Sl3dMethod::Vspcqm))
            && out_pts * 12 >= self.npts_horiz;
        let mut c_buf = if use_pre_c {
            vec![T::zero(); (self.nlev + 2) * self.npts_horiz]
        } else {
            Vec::new()
        };
        for b in 0..nbatch {
            let field = &data[b * field_len..(b + 1) * field_len];
            let dst = &mut out[b * out_pts..(b + 1) * out_pts];
            let pre_c = if use_pre_c {
                let sp_th = self.spline.as_ref().ok_or_else(|| {
                    FullposError::InvalidArgument("Vspcqm requires spline".to_string())
                })?;
                sp_th.solve_all_into(field, self.npts_horiz, &mut c_buf);
                Some(c_buf.as_slice())
            } else {
                None
            };
            if let Some((nl, ncol, ref zrveta)) = cons {
                self.apply_single_into_conserving(field, dst, pre_c, nl, ncol, zrveta, opts.add)?;
            } else {
                self.apply_single_into(field, dst, pre_c, start_pt, out_pts, opts.add)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn eval_cubic_plan_raw<T: FullposFloat>(
        pt: &CubicPlanPoint,
        field: &[T],
        npts_horiz: usize,
        qm3d: bool,
        stencil: Sl3dStencil,
    ) -> (f64, f64, f64, bool) {
        if (pt.flags & FLAG_NAN) != 0 {
            return (f64::NAN, 0.0, 0.0, false);
        }
        let hs = horiz_stencil_from_parts(pt.h_idx, pt.pdlat, pt.pdlo, pt.pcla, stencil);
        let vq = VerticalQuery {
            k: [
                pt.v_k[0] as usize,
                pt.v_k[1] as usize,
                pt.v_k[2] as usize,
                pt.v_k[3] as usize,
                0,
                0,
            ],
            pdver: pt.pdver,
            pvintw: pt.pvintw,
            weno_vw: [0.0; 9],
            weno_pcw: [0.0; 3],
            pvintws: [0.0; 4],
            k_asc: 0,
            is_linear_vert: (pt.flags & FLAG_LINEAR_VERT) != 0,
            is_extrap: (pt.flags & FLAG_EXTRAP) != 0,
            weno_full: false,
            weno_cubic_fallback: false,
            out_of_bounds_nan: false,
        };
        eval_cubic_point_raw(field, npts_horiz, &hs, &vq, qm3d, stencil)
    }

    #[inline]
    fn eval_weno_plan_raw<T: FullposFloat>(
        pt: &WenoPlanPoint,
        field: &[T],
        npts_horiz: usize,
        stencil: Sl3dStencil,
    ) -> (f64, f64, f64, bool) {
        if (pt.flags & FLAG_NAN) != 0 {
            return (f64::NAN, 0.0, 0.0, false);
        }
        let hs = horiz_stencil_from_parts(pt.h_idx, pt.pdlat, pt.pdlo, pt.pcla, stencil);
        let vq = VerticalQuery {
            k: [
                pt.v_k[0] as usize,
                pt.v_k[1] as usize,
                pt.v_k[2] as usize,
                pt.v_k[3] as usize,
                pt.v_k[4] as usize,
                pt.v_k[5] as usize,
            ],
            pdver: pt.pdver,
            pvintw: pt.pvintw,
            weno_vw: pt.weno_vw,
            weno_pcw: pt.weno_pcw,
            pvintws: [0.0; 4],
            k_asc: 0,
            is_linear_vert: (pt.flags & FLAG_LINEAR_VERT) != 0,
            is_extrap: (pt.flags & FLAG_EXTRAP) != 0,
            weno_full: (pt.flags & FLAG_WENO_FULL) != 0,
            weno_cubic_fallback: (pt.flags & FLAG_WENO_CUBIC_FALLBACK) != 0,
            out_of_bounds_nan: false,
        };
        eval_weno_point_raw(field, npts_horiz, &hs, &vq, stencil)
    }

    #[inline]
    fn eval_vspcqm_plan_raw<T: FullposFloat>(
        pt: &VspcqmPlanPoint,
        field: &[T],
        npts_horiz: usize,
        sp_th: &SplineThomas,
        precomputed_c: Option<&[T]>,
        scratch: &mut [f64],
        stencil: Sl3dStencil,
    ) -> (f64, f64, f64, bool) {
        if (pt.flags & FLAG_NAN) != 0 {
            return (f64::NAN, 0.0, 0.0, false);
        }
        let hs = horiz_stencil_from_parts(pt.h_idx, 0.0, pt.pdlo, pt.pcla, stencil);
        let vq = VerticalQuery {
            k: [0, pt.k1 as usize, pt.k2 as usize, 0, 0, 0],
            pdver: pt.pdver,
            pvintw: [0.0; 3],
            weno_vw: [0.0; 9],
            weno_pcw: [0.0; 3],
            pvintws: pt.pvintws,
            k_asc: pt.k_asc as usize,
            is_linear_vert: (pt.flags & FLAG_LINEAR_VERT) != 0,
            is_extrap: (pt.flags & FLAG_EXTRAP) != 0,
            weno_full: false,
            weno_cubic_fallback: false,
            out_of_bounds_nan: false,
        };
        eval_vspcqm_point_raw(
            field,
            npts_horiz,
            sp_th,
            precomputed_c,
            scratch,
            &hs,
            &vq,
            stencil,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_single_into_conserving<T: FullposFloat>(
        &self,
        field: &[T],
        dst: &mut [T],
        precomputed_c: Option<&[T]>,
        nlev_out: usize,
        ncol_out: usize,
        zrveta: &[f64],
        add: bool,
    ) -> Result<()> {
        enum ResolvedConserving<'a> {
            Cubic(&'a [CubicPlanPoint]),
            Weno(&'a [WenoPlanPoint]),
            Vspcqm(&'a [VspcqmPlanPoint], &'a SplineThomas),
        }

        let resolved = match &self.storage {
            Sl3dPlanStorage::Cubic(pts) => ResolvedConserving::Cubic(pts),
            Sl3dPlanStorage::Weno(pts) => ResolvedConserving::Weno(pts),
            Sl3dPlanStorage::Vspcqm(pts) => {
                let sp_th = self.spline.as_ref().ok_or_else(|| {
                    FullposError::InvalidArgument("Vspcqm requires spline".to_string())
                })?;
                ResolvedConserving::Vspcqm(pts, sp_th)
            }
            Sl3dPlanStorage::Linear(_) => {
                return Err(FullposError::InvalidArgument(
                    "conserving mode requires non-linear SL3D method".to_string(),
                ));
            }
        };
        let npts_horiz = self.npts_horiz;
        let stencil = self.stencil;
        let par =
            ncol_out > QM_TILE_COLS && fullpos_core::streaming::should_parallelize(self.n_pts);
        let scratch_len =
            if matches!(resolved, ResolvedConserving::Vspcqm(..)) && precomputed_c.is_none() {
                self.nlev + 2
            } else {
                0
            };
        let eval_conserving = |i: usize, scratch: &mut [f64]| -> (f64, f64, f64, bool) {
            match resolved {
                ResolvedConserving::Cubic(pts) => Self::eval_cubic_plan_raw(
                    &pts[i],
                    field,
                    npts_horiz,
                    self.method == Sl3dMethod::CubicQm,
                    stencil,
                ),
                ResolvedConserving::Weno(pts) => {
                    Self::eval_weno_plan_raw(&pts[i], field, npts_horiz, stencil)
                }
                ResolvedConserving::Vspcqm(pts, sp_th) => Self::eval_vspcqm_plan_raw(
                    &pts[i],
                    field,
                    npts_horiz,
                    sp_th,
                    precomputed_c,
                    scratch,
                    stencil,
                ),
            }
        };
        let run_tile = |t0: usize, out_rows: &mut [&mut [T]], scratch: &mut [f64]| {
            let tile_len = out_rows[0].len();
            let mut zsurpl = [0.0_f64; QM_TILE_COLS];
            for (k, out_row) in out_rows.iter_mut().enumerate() {
                let r_k = zrveta[k];
                let row_base = k * ncol_out + t0;
                for lj in 0..tile_len {
                    let (val, zmin, zmax, has_bounds) = eval_conserving(row_base + lj, scratch);
                    let limited = ilmc_apply_raw_step(
                        val,
                        zmin,
                        zmax,
                        has_bounds,
                        r_k,
                        &mut zsurpl[lj],
                        true,
                    );
                    write_sl3d_out(&mut out_row[lj], limited, add);
                }
            }
        };
        if par {
            let mut tiles = split_level_col_tiles_mut(dst, nlev_out, ncol_out, QM_TILE_COLS);
            tiles.par_iter_mut().for_each_init(
                || vec![0.0_f64; scratch_len],
                |scratch, (t0, out_rows)| {
                    run_tile(*t0, out_rows, scratch);
                },
            );
        } else {
            let mut scratch = vec![0.0_f64; scratch_len];
            for t0 in (0..ncol_out).step_by(QM_TILE_COLS) {
                let t1 = (t0 + QM_TILE_COLS).min(ncol_out);
                let tile_len = t1 - t0;
                let mut zsurpl = [0.0_f64; QM_TILE_COLS];
                for (k, &r_k) in zrveta.iter().enumerate() {
                    let row_base = k * ncol_out + t0;
                    for lj in 0..tile_len {
                        let i = row_base + lj;
                        let (val, zmin, zmax, has_bounds) = eval_conserving(i, &mut scratch);
                        let limited = ilmc_apply_raw_step(
                            val,
                            zmin,
                            zmax,
                            has_bounds,
                            r_k,
                            &mut zsurpl[lj],
                            true,
                        );
                        write_sl3d_out(&mut dst[i], limited, add);
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_single_into<T: FullposFloat>(
        &self,
        field: &[T],
        dst: &mut [T],
        precomputed_c: Option<&[T]>,
        pt_start: usize,
        pt_len: usize,
        add: bool,
    ) -> Result<()> {
        let npts_horiz = self.npts_horiz;
        let par = fullpos_core::streaming::should_parallelize(pt_len);
        let pt_end = pt_start + pt_len;
        match &self.storage {
            Sl3dPlanStorage::Linear(pts) => {
                let pts = &pts[pt_start..pt_end];
                let eval_lin = |pt: &LinearPlanPoint| -> f64 {
                    if pt.is_nan {
                        return f64::NAN;
                    }
                    let hs = BilinearStencil {
                        h4: pt.h4,
                        pdlat: pt.pdlat,
                        d1: pt.d1,
                        d2: pt.d2,
                    };
                    eval_trilinear_with_stencil(
                        field,
                        npts_horiz,
                        &hs,
                        (pt.k1 as usize, pt.k2 as usize),
                        pt.pdver,
                    )
                };
                if par {
                    dst.par_chunks_mut(256)
                        .zip(pts.par_chunks(256))
                        .for_each(|(oc, pc)| {
                            for (o, pt) in oc.iter_mut().zip(pc.iter()) {
                                write_sl3d_out(o, eval_lin(pt), add);
                            }
                        });
                } else {
                    for (o, pt) in dst.iter_mut().zip(pts.iter()) {
                        write_sl3d_out(o, eval_lin(pt), add);
                    }
                }
            }
            Sl3dPlanStorage::Cubic(pts) => {
                let pts = &pts[pt_start..pt_end];
                let qm3d = self.method == Sl3dMethod::CubicQm;
                let stencil = self.stencil;
                let eval_c = |pt: &CubicPlanPoint| -> f64 {
                    let (val, zmin, zmax, has_bounds) =
                        Self::eval_cubic_plan_raw(pt, field, npts_horiz, qm3d, stencil);
                    if has_bounds {
                        val.clamp(zmin, zmax)
                    } else {
                        val
                    }
                };
                if par {
                    dst.par_chunks_mut(256)
                        .zip(pts.par_chunks(256))
                        .for_each(|(oc, pc)| {
                            for (o, pt) in oc.iter_mut().zip(pc.iter()) {
                                write_sl3d_out(o, eval_c(pt), add);
                            }
                        });
                } else {
                    for (o, pt) in dst.iter_mut().zip(pts.iter()) {
                        write_sl3d_out(o, eval_c(pt), add);
                    }
                }
            }
            Sl3dPlanStorage::Weno(pts) => {
                let pts = &pts[pt_start..pt_end];
                let stencil = self.stencil;
                let eval_w = |pt: &WenoPlanPoint| -> f64 {
                    let (val, zmin, zmax, has_bounds) =
                        Self::eval_weno_plan_raw(pt, field, npts_horiz, stencil);
                    if has_bounds {
                        val.clamp(zmin, zmax)
                    } else {
                        val
                    }
                };
                if par {
                    dst.par_chunks_mut(256)
                        .zip(pts.par_chunks(256))
                        .for_each(|(oc, pc)| {
                            for (o, pt) in oc.iter_mut().zip(pc.iter()) {
                                write_sl3d_out(o, eval_w(pt), add);
                            }
                        });
                } else {
                    for (o, pt) in dst.iter_mut().zip(pts.iter()) {
                        write_sl3d_out(o, eval_w(pt), add);
                    }
                }
            }
            Sl3dPlanStorage::Vspcqm(pts) => {
                let pts = &pts[pt_start..pt_end];
                let stencil = self.stencil;
                let sp_th = self.spline.as_ref().ok_or_else(|| {
                    FullposError::InvalidArgument("Vspcqm requires spline".to_string())
                })?;
                let scratch_len = if precomputed_c.is_none() {
                    self.nlev + 2
                } else {
                    0
                };
                let eval_v = |pt: &VspcqmPlanPoint, scratch: &mut [f64]| -> f64 {
                    let (val, zmin, zmax, has_bounds) = Self::eval_vspcqm_plan_raw(
                        pt,
                        field,
                        npts_horiz,
                        sp_th,
                        precomputed_c,
                        scratch,
                        stencil,
                    );
                    if has_bounds {
                        val.clamp(zmin, zmax)
                    } else {
                        val
                    }
                };
                if par {
                    dst.par_chunks_mut(256)
                        .zip(pts.par_chunks(256))
                        .for_each_init(
                            || vec![0.0_f64; scratch_len],
                            |scratch, (oc, pc)| {
                                for (o, pt) in oc.iter_mut().zip(pc.iter()) {
                                    write_sl3d_out(o, eval_v(pt, scratch), add);
                                }
                            },
                        );
                } else {
                    let mut scratch = vec![0.0_f64; scratch_len];
                    for (o, pt) in dst.iter_mut().zip(pts.iter()) {
                        write_sl3d_out(o, eval_v(pt, &mut scratch), add);
                    }
                }
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn build_plan_storage<T: FullposFloat>(
    grid: &Sl3dHorizontalGrid,
    vspec: &VerticalSpec<'_, T>,
    spline: Option<&SplineThomas>,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    bounds: Sl3dBounds,
    method: Sl3dMethod,
    comad: Sl3dComadWeights<'_>,
    n_pts: usize,
) -> Sl3dPlanStorage {
    let par = fullpos_core::streaming::should_parallelize(n_pts);
    match method {
        Sl3dMethod::Linear => {
            let pts = if par {
                (0..n_pts)
                    .into_par_iter()
                    .map(|i| {
                        build_linear_plan_point(
                            grid,
                            vspec,
                            (target_lats_rad[i], target_lons_rad[i], target_levels[i]),
                            bounds,
                            comad,
                            i,
                        )
                    })
                    .collect()
            } else {
                (0..n_pts)
                    .map(|i| {
                        build_linear_plan_point(
                            grid,
                            vspec,
                            (target_lats_rad[i], target_lons_rad[i], target_levels[i]),
                            bounds,
                            comad,
                            i,
                        )
                    })
                    .collect()
            };
            Sl3dPlanStorage::Linear(pts)
        }
        Sl3dMethod::Cubic | Sl3dMethod::CubicQm => {
            let mk = |i: usize| -> CubicPlanPoint {
                match build_horiz_vq(
                    grid,
                    vspec,
                    spline,
                    (target_lats_rad[i], target_lons_rad[i], target_levels[i]),
                    bounds,
                    method,
                ) {
                    None => CubicPlanPoint {
                        h_idx: [0; 16],
                        v_k: [0; 4],
                        pdlat: 0.0,
                        pdlo: [0.0; 4],
                        pcla: [0.0; 3],
                        pdver: 0.0,
                        pvintw: [0.0; 3],
                        flags: FLAG_NAN,
                    },
                    Some((hs, vq)) => CubicPlanPoint {
                        h_idx: hs.h_idx,
                        v_k: [
                            vq.k[0] as u32,
                            vq.k[1] as u32,
                            vq.k[2] as u32,
                            vq.k[3] as u32,
                        ],
                        pdlat: hs.pdlat,
                        pdlo: hs.pdlo,
                        pcla: hs.pcla,
                        pdver: vq.pdver,
                        pvintw: vq.pvintw,
                        flags: pack_vq_flags(&vq),
                    },
                }
            };
            let pts = if par {
                (0..n_pts).into_par_iter().map(mk).collect()
            } else {
                (0..n_pts).map(mk).collect()
            };
            Sl3dPlanStorage::Cubic(pts)
        }
        Sl3dMethod::Weno => {
            let mk = |i: usize| -> WenoPlanPoint {
                match build_horiz_vq(
                    grid,
                    vspec,
                    spline,
                    (target_lats_rad[i], target_lons_rad[i], target_levels[i]),
                    bounds,
                    method,
                ) {
                    None => WenoPlanPoint {
                        h_idx: [0; 16],
                        v_k: [0; 6],
                        pdlat: 0.0,
                        pdlo: [0.0; 4],
                        pcla: [0.0; 3],
                        pdver: 0.0,
                        pvintw: [0.0; 3],
                        weno_vw: [0.0; 9],
                        weno_pcw: [0.0; 3],
                        flags: FLAG_NAN,
                    },
                    Some((hs, vq)) => WenoPlanPoint {
                        h_idx: hs.h_idx,
                        v_k: [
                            vq.k[0] as u32,
                            vq.k[1] as u32,
                            vq.k[2] as u32,
                            vq.k[3] as u32,
                            vq.k[4] as u32,
                            vq.k[5] as u32,
                        ],
                        pdlat: hs.pdlat,
                        pdlo: hs.pdlo,
                        pcla: hs.pcla,
                        pdver: vq.pdver,
                        pvintw: vq.pvintw,
                        weno_vw: vq.weno_vw,
                        weno_pcw: vq.weno_pcw,
                        flags: pack_vq_flags(&vq),
                    },
                }
            };
            let pts = if par {
                (0..n_pts).into_par_iter().map(mk).collect()
            } else {
                (0..n_pts).map(mk).collect()
            };
            Sl3dPlanStorage::Weno(pts)
        }
        Sl3dMethod::Vspcqm => {
            let mk = |i: usize| -> VspcqmPlanPoint {
                match build_horiz_vq(
                    grid,
                    vspec,
                    spline,
                    (target_lats_rad[i], target_lons_rad[i], target_levels[i]),
                    bounds,
                    method,
                ) {
                    None => VspcqmPlanPoint {
                        h_idx: [0; 16],
                        k1: 0,
                        k2: 0,
                        k_asc: 0,
                        pdlo: [0.0; 4],
                        pcla: [0.0; 3],
                        pdver: 0.0,
                        pvintws: [0.0; 4],
                        flags: FLAG_NAN,
                    },
                    Some((hs, vq)) => VspcqmPlanPoint {
                        h_idx: hs.h_idx,
                        k1: vq.k[1] as u32,
                        k2: vq.k[2] as u32,
                        k_asc: vq.k_asc as u32,
                        pdlo: hs.pdlo,
                        pcla: hs.pcla,
                        pdver: vq.pdver,
                        pvintws: vq.pvintws,
                        flags: pack_vq_flags(&vq),
                    },
                }
            };
            let pts = if par {
                (0..n_pts).into_par_iter().map(mk).collect()
            } else {
                (0..n_pts).map(mk).collect()
            };
            Sl3dPlanStorage::Vspcqm(pts)
        }
    }
}

fn validate_conserve_vertical(
    method: Sl3dMethod,
    n_pts: usize,
    conserve_vertical: bool,
    vetah: Option<&[f64]>,
    nlev_out: Option<usize>,
) -> Result<Option<(usize, usize, Vec<f64>)>> {
    if !conserve_vertical {
        if let Some(nl) = nlev_out {
            if nl == 0 {
                return Err(FullposError::InvalidArgument(
                    "nlev_out must be at least 1".to_string(),
                ));
            }
            if n_pts % nl != 0 {
                return Err(FullposError::dim_mismatch(
                    format!("n_pts divisible by nlev_out={nl}"),
                    format!("n_pts={n_pts}"),
                ));
            }
            if let Some(vh) = vetah {
                let _ = compute_vetah_ratios(vh, nl)?;
            }
        }
        return Ok(None);
    }

    if !matches!(
        method,
        Sl3dMethod::CubicQm | Sl3dMethod::Vspcqm | Sl3dMethod::Weno
    ) {
        return Err(FullposError::InvalidArgument(format!(
            "conserve_vertical=True requires a quasi-monotone method ('cubic_qm', 'vspcqm', or 'weno'), got {method:?}"
        )));
    }
    let nl = nlev_out.ok_or_else(|| {
        FullposError::InvalidArgument(
            "conserve_vertical=True requires nlev_out >= 1 describing the (nlev_out, ncol_out) target layout"
                .to_string(),
        )
    })?;
    if nl == 0 {
        return Err(FullposError::InvalidArgument(
            "nlev_out must be at least 1".to_string(),
        ));
    }
    if n_pts % nl != 0 {
        return Err(FullposError::dim_mismatch(
            format!("n_pts divisible by nlev_out={nl}"),
            format!("n_pts={n_pts}"),
        ));
    }
    let ncol_out = n_pts / nl;
    let zrveta = match vetah {
        Some(vh) => compute_vetah_ratios(vh, nl)?,
        None => vec![1.0_f64; nl],
    };
    Ok(Some((nl, ncol_out, zrveta)))
}

#[derive(Clone, Copy)]
enum NonLinearKernel<'a> {
    Cubic { qm3d: bool },
    Weno,
    Vspcqm(&'a SplineThomas),
}

#[derive(Clone, Copy)]
enum EvalKernel<'a> {
    Linear,
    NonLinear(NonLinearKernel<'a>),
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_point_raw<T: FullposFloat>(
    kernel: NonLinearKernel<'_>,
    stencil: Sl3dStencil,
    field: &[T],
    npts_horiz: usize,
    scratch: &mut [f64],
    hs: &HorizStencil,
    vq: &VerticalQuery,
) -> (f64, f64, f64, bool) {
    match kernel {
        NonLinearKernel::Cubic { qm3d } => {
            eval_cubic_point_raw(field, npts_horiz, hs, vq, qm3d, stencil)
        }
        NonLinearKernel::Weno => eval_weno_point_raw(field, npts_horiz, hs, vq, stencil),
        NonLinearKernel::Vspcqm(sp_th) => {
            eval_vspcqm_point_raw(field, npts_horiz, sp_th, None, scratch, hs, vq, stencil)
        }
    }
}

/// Zero-plan-allocation fused multi-field evaluation sharing per-point geometry & weights
/// in registers across all `fields` simultaneously.
#[allow(clippy::too_many_arguments)]
fn interpolate_many_fused_into<T: FullposFloat>(
    fields: &[&[T]],
    out_slices: &mut [&mut [T]],
    grid: &Sl3dHorizontalGrid,
    vspec: &VerticalSpec<'_, T>,
    spline: Option<&SplineThomas>,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    add: bool,
    conserving: Option<(usize, usize, &[f64])>,
) -> Result<()> {
    let n_pts = target_lats_rad.len();
    let n_fields = fields.len();
    if n_pts == 0 || n_fields == 0 {
        return Ok(());
    }
    let eval_kernel = match method {
        Sl3dMethod::Linear => EvalKernel::Linear,
        Sl3dMethod::Cubic => EvalKernel::NonLinear(NonLinearKernel::Cubic { qm3d: false }),
        Sl3dMethod::CubicQm => EvalKernel::NonLinear(NonLinearKernel::Cubic { qm3d: true }),
        Sl3dMethod::Weno => EvalKernel::NonLinear(NonLinearKernel::Weno),
        Sl3dMethod::Vspcqm => {
            let sp_th = spline.ok_or_else(|| {
                FullposError::InvalidArgument("Vspcqm requires spline".to_string())
            })?;
            EvalKernel::NonLinear(NonLinearKernel::Vspcqm(sp_th))
        }
    };
    let npts_horiz = grid.npts_horiz;
    let nlev = vspec.nlev();
    let par = fullpos_core::streaming::should_parallelize(n_pts);

    if let (EvalKernel::NonLinear(NonLinearKernel::Vspcqm(sp_th)), true) =
        (eval_kernel, n_pts * 12 >= npts_horiz)
    {
        let mut c_buf = vec![T::zero(); (nlev + 2) * npts_horiz];
        for (f_idx, &field) in fields.iter().enumerate() {
            sp_th.solve_all_into(field, npts_horiz, &mut c_buf);
            let dst: &mut [T] = out_slices[f_idx];
            let eval_one_raw = |i: usize| -> (f64, f64, f64, bool) {
                let plat = target_lats_rad[i];
                let plon = target_lons_rad[i];
                let level = target_levels[i];
                if !(plat.is_finite() && plon.is_finite() && level.is_finite()) {
                    return (f64::NAN, 0.0, 0.0, false);
                }
                let hs = build_horiz_stencil(grid, plat, plon);
                let vq = vspec.locate(PsEval::Horiz(&hs), level, bounds, method, spline);
                if vq.out_of_bounds_nan {
                    return (f64::NAN, 0.0, 0.0, false);
                }
                eval_vspcqm_point_raw(
                    field,
                    npts_horiz,
                    sp_th,
                    Some(c_buf.as_slice()),
                    &mut [],
                    &hs,
                    &vq,
                    stencil,
                )
            };
            if let Some((nlev_out, ncol_out, zrveta)) = conserving {
                let par_tiles = par && ncol_out > QM_TILE_COLS;
                if par_tiles {
                    let mut tiles =
                        split_level_col_tiles_mut(dst, nlev_out, ncol_out, QM_TILE_COLS);
                    tiles.par_iter_mut().for_each(|(t0, out_rows)| {
                        let tile_len = out_rows[0].len();
                        let mut zsurpl = [0.0_f64; QM_TILE_COLS];
                        for (k, out_row) in out_rows.iter_mut().enumerate() {
                            let r_k = zrveta[k];
                            let row_base = k * ncol_out + *t0;
                            for lj in 0..tile_len {
                                let (val, zmin, zmax, has_bounds) = eval_one_raw(row_base + lj);
                                let limited = ilmc_apply_raw_step(
                                    val,
                                    zmin,
                                    zmax,
                                    has_bounds,
                                    r_k,
                                    &mut zsurpl[lj],
                                    true,
                                );
                                write_sl3d_out(&mut out_row[lj], limited, add);
                            }
                        }
                    });
                } else {
                    for t0 in (0..ncol_out).step_by(QM_TILE_COLS) {
                        let t1 = (t0 + QM_TILE_COLS).min(ncol_out);
                        let tile_len = t1 - t0;
                        let mut zsurpl = [0.0_f64; QM_TILE_COLS];
                        for (k, &r_k) in zrveta.iter().enumerate() {
                            let row_base = k * ncol_out + t0;
                            for lj in 0..tile_len {
                                let gi = row_base + lj;
                                let (val, zmin, zmax, has_bounds) = eval_one_raw(gi);
                                let limited = ilmc_apply_raw_step(
                                    val,
                                    zmin,
                                    zmax,
                                    has_bounds,
                                    r_k,
                                    &mut zsurpl[lj],
                                    true,
                                );
                                write_sl3d_out(&mut dst[gi], limited, add);
                            }
                        }
                    }
                }
            } else if par {
                const CHUNK: usize = 256;
                dst.par_chunks_mut(CHUNK)
                    .enumerate()
                    .for_each(|(chunk_idx, out_chunk)| {
                        let base = chunk_idx * CHUNK;
                        for (local_i, o) in out_chunk.iter_mut().enumerate() {
                            let (val, zmin, zmax, has_bounds) = eval_one_raw(base + local_i);
                            let v = if has_bounds {
                                val.clamp(zmin, zmax)
                            } else {
                                val
                            };
                            write_sl3d_out(o, v, add);
                        }
                    });
            } else {
                for (i, o) in dst.iter_mut().enumerate() {
                    let (val, zmin, zmax, has_bounds) = eval_one_raw(i);
                    let v = if has_bounds {
                        val.clamp(zmin, zmax)
                    } else {
                        val
                    };
                    write_sl3d_out(o, v, add);
                }
            }
        }
        return Ok(());
    }

    let scratch_len = if method == Sl3dMethod::Vspcqm {
        nlev + 2
    } else {
        0
    };

    if n_fields == 1 {
        let field = fields[0];
        let dst: &mut [T] = out_slices[0];
        let eval_one_raw = |i: usize, scratch: &mut [f64]| -> (f64, f64, f64, bool) {
            let plat = target_lats_rad[i];
            let plon = target_lons_rad[i];
            let level = target_levels[i];
            if !(plat.is_finite() && plon.is_finite() && level.is_finite()) {
                return (f64::NAN, 0.0, 0.0, false);
            }
            let nl_kernel = match eval_kernel {
                EvalKernel::Linear => {
                    let pt =
                        build_linear_plan_point(grid, vspec, (plat, plon, level), bounds, comad, i);
                    if pt.is_nan {
                        return (f64::NAN, 0.0, 0.0, false);
                    }
                    let hs = BilinearStencil {
                        h4: pt.h4,
                        pdlat: pt.pdlat,
                        d1: pt.d1,
                        d2: pt.d2,
                    };
                    return (
                        eval_trilinear_with_stencil(
                            field,
                            npts_horiz,
                            &hs,
                            (pt.k1 as usize, pt.k2 as usize),
                            pt.pdver,
                        ),
                        0.0,
                        0.0,
                        false,
                    );
                }
                EvalKernel::NonLinear(nl) => nl,
            };
            let hs = build_horiz_stencil(grid, plat, plon);
            let vq = vspec.locate(PsEval::Horiz(&hs), level, bounds, method, spline);
            if vq.out_of_bounds_nan {
                return (f64::NAN, 0.0, 0.0, false);
            }
            eval_point_raw(nl_kernel, stencil, field, npts_horiz, scratch, &hs, &vq)
        };
        if let Some((nlev_out, ncol_out, zrveta)) = conserving {
            let par_tiles = par && ncol_out > QM_TILE_COLS;
            if par_tiles {
                let mut tiles = split_level_col_tiles_mut(dst, nlev_out, ncol_out, QM_TILE_COLS);
                tiles.par_iter_mut().for_each_init(
                    || vec![0.0_f64; scratch_len],
                    |scratch, (t0, out_rows)| {
                        let tile_len = out_rows[0].len();
                        let mut zsurpl = [0.0_f64; QM_TILE_COLS];
                        for (k, out_row) in out_rows.iter_mut().enumerate() {
                            let r_k = zrveta[k];
                            let row_base = k * ncol_out + *t0;
                            for lj in 0..tile_len {
                                let (val, zmin, zmax, has_bounds) =
                                    eval_one_raw(row_base + lj, scratch);
                                let limited = ilmc_apply_raw_step(
                                    val,
                                    zmin,
                                    zmax,
                                    has_bounds,
                                    r_k,
                                    &mut zsurpl[lj],
                                    true,
                                );
                                write_sl3d_out(&mut out_row[lj], limited, add);
                            }
                        }
                    },
                );
            } else {
                let mut scratch = vec![0.0_f64; scratch_len];
                for t0 in (0..ncol_out).step_by(QM_TILE_COLS) {
                    let t1 = (t0 + QM_TILE_COLS).min(ncol_out);
                    let tile_len = t1 - t0;
                    let mut zsurpl = [0.0_f64; QM_TILE_COLS];
                    for (k, &r_k) in zrveta.iter().enumerate() {
                        let row_base = k * ncol_out + t0;
                        for lj in 0..tile_len {
                            let gi = row_base + lj;
                            let (val, zmin, zmax, has_bounds) = eval_one_raw(gi, &mut scratch);
                            let limited = ilmc_apply_raw_step(
                                val,
                                zmin,
                                zmax,
                                has_bounds,
                                r_k,
                                &mut zsurpl[lj],
                                true,
                            );
                            write_sl3d_out(&mut dst[gi], limited, add);
                        }
                    }
                }
            }
        } else if par {
            dst.par_chunks_mut(256).enumerate().for_each_init(
                || vec![0.0_f64; scratch_len],
                |scratch, (chunk_idx, out_chunk)| {
                    let base = chunk_idx * 256;
                    for (local_i, o) in out_chunk.iter_mut().enumerate() {
                        let (val, zmin, zmax, has_bounds) = eval_one_raw(base + local_i, scratch);
                        let v = if has_bounds {
                            val.clamp(zmin, zmax)
                        } else {
                            val
                        };
                        write_sl3d_out(o, v, add);
                    }
                },
            );
        } else {
            let mut scratch = vec![0.0_f64; scratch_len];
            for (i, o) in dst.iter_mut().enumerate() {
                let (val, zmin, zmax, has_bounds) = eval_one_raw(i, &mut scratch);
                let v = if has_bounds {
                    val.clamp(zmin, zmax)
                } else {
                    val
                };
                write_sl3d_out(o, v, add);
            }
        }
        return Ok(());
    }

    const TILE: usize = 32;
    struct FusedTile {
        lin: Vec<LinearPlanPoint>,
        hs: Vec<HorizStencil>,
        vq: Vec<VerticalQuery>,
        scratch: Vec<f64>,
        zsurpl: Vec<f64>,
    }
    let zsurpl_cap = if conserving.is_some() {
        n_fields * QM_TILE_COLS
    } else {
        0
    };
    let init_tile = || FusedTile {
        lin: if method == Sl3dMethod::Linear {
            Vec::with_capacity(TILE)
        } else {
            Vec::new()
        },
        hs: if method != Sl3dMethod::Linear {
            Vec::with_capacity(TILE)
        } else {
            Vec::new()
        },
        vq: if method != Sl3dMethod::Linear {
            Vec::with_capacity(TILE)
        } else {
            Vec::new()
        },
        scratch: vec![0.0_f64; scratch_len],
        zsurpl: vec![0.0_f64; zsurpl_cap],
    };

    let build_nonlin_subtile = |gi_start: usize, sub_len: usize, tile: &mut FusedTile| {
        tile.hs.clear();
        tile.vq.clear();
        for local_i in 0..sub_len {
            let gi = gi_start + local_i;
            let plat = target_lats_rad[gi];
            let plon = target_lons_rad[gi];
            let level = target_levels[gi];
            if !(plat.is_finite() && plon.is_finite() && level.is_finite()) {
                tile.hs.push(HorizStencil {
                    h_idx: [0; 16],
                    pdlat: 0.0,
                    pdlo: [0.0; 4],
                    pcla: [0.0; 3],
                    pclo: [[0.0; 4]; 4],
                });
                tile.vq.push(VerticalQuery {
                    k: [0; 6],
                    pdver: 0.0,
                    pvintw: [0.0; 3],
                    weno_vw: [0.0; 9],
                    weno_pcw: [0.0; 3],
                    pvintws: [0.0; 4],
                    k_asc: 0,
                    is_linear_vert: true,
                    is_extrap: false,
                    weno_full: false,
                    weno_cubic_fallback: false,
                    out_of_bounds_nan: true,
                });
            } else {
                let hs = build_horiz_stencil(grid, plat, plon);
                let vq = vspec.locate(PsEval::Horiz(&hs), level, bounds, method, spline);
                tile.hs.push(hs);
                tile.vq.push(vq);
            }
        }
    };

    if let Some((nlev_out, ncol_out, zrveta)) = conserving {
        let nl_kernel = match eval_kernel {
            EvalKernel::NonLinear(nl) => nl,
            EvalKernel::Linear => {
                return Err(FullposError::InvalidArgument(
                    "conserving mode requires non-linear SL3D method".to_string(),
                ));
            }
        };
        let eval_multi_tile =
            |t0: usize, out_rows_per_field: &mut [Vec<&mut [T]>], tile: &mut FusedTile| {
                let tile_len = out_rows_per_field[0][0].len();
                tile.zsurpl[..n_fields * QM_TILE_COLS].fill(0.0);
                for k in 0..nlev_out {
                    let r_k = zrveta[k];
                    let row_base = k * ncol_out + t0;
                    for sub_start in (0..tile_len).step_by(TILE) {
                        let sub_end = (sub_start + TILE).min(tile_len);
                        let sub_len = sub_end - sub_start;
                        build_nonlin_subtile(row_base + sub_start, sub_len, tile);
                        for (f_idx, &field) in fields.iter().enumerate() {
                            let zsurpl_f =
                                &mut tile.zsurpl[f_idx * QM_TILE_COLS..(f_idx + 1) * QM_TILE_COLS];
                            let dst_row = &mut out_rows_per_field[f_idx][k][sub_start..sub_end];
                            for t in 0..sub_len {
                                let vq = &tile.vq[t];
                                let out_v = if vq.out_of_bounds_nan {
                                    zsurpl_f[sub_start + t] = 0.0;
                                    f64::NAN
                                } else {
                                    let (val, zmin, zmax, has_bounds) = eval_point_raw(
                                        nl_kernel,
                                        stencil,
                                        field,
                                        npts_horiz,
                                        &mut tile.scratch,
                                        &tile.hs[t],
                                        vq,
                                    );
                                    ilmc_apply_raw_step(
                                        val,
                                        zmin,
                                        zmax,
                                        has_bounds,
                                        r_k,
                                        &mut zsurpl_f[sub_start + t],
                                        true,
                                    )
                                };
                                write_sl3d_out(&mut dst_row[t], out_v, add);
                            }
                        }
                    }
                }
            };
        let mut tiles =
            split_multi_level_col_tiles_mut(out_slices, nlev_out, ncol_out, QM_TILE_COLS);
        let par_tiles = par && ncol_out > QM_TILE_COLS;
        if par_tiles {
            tiles
                .par_iter_mut()
                .for_each_init(init_tile, |tile, (t0, out_rows_per_field)| {
                    eval_multi_tile(*t0, out_rows_per_field, tile);
                });
        } else {
            let mut tile = init_tile();
            for (t0, out_rows_per_field) in &mut tiles {
                eval_multi_tile(*t0, out_rows_per_field, &mut tile);
            }
        }
        return Ok(());
    }

    let eval_chunk_tiled =
        |base: usize, len: usize, bundle: &mut [&mut [T]], tile: &mut FusedTile| {
            for sub_start in (0..len).step_by(TILE) {
                let sub_end = (sub_start + TILE).min(len);
                let sub_len = sub_end - sub_start;
                let nl_kernel = match eval_kernel {
                    EvalKernel::Linear => {
                        tile.lin.clear();
                        for local_i in sub_start..sub_end {
                            let gi = base + local_i;
                            tile.lin.push(build_linear_plan_point(
                                grid,
                                vspec,
                                (target_lats_rad[gi], target_lons_rad[gi], target_levels[gi]),
                                bounds,
                                comad,
                                gi,
                            ));
                        }
                        for (f_idx, &field) in fields.iter().enumerate() {
                            let dst = &mut bundle[f_idx][sub_start..sub_end];
                            for (t, pt) in tile.lin.iter().enumerate() {
                                let val = if pt.is_nan {
                                    f64::NAN
                                } else {
                                    let hs = BilinearStencil {
                                        h4: pt.h4,
                                        pdlat: pt.pdlat,
                                        d1: pt.d1,
                                        d2: pt.d2,
                                    };
                                    eval_trilinear_with_stencil(
                                        field,
                                        npts_horiz,
                                        &hs,
                                        (pt.k1 as usize, pt.k2 as usize),
                                        pt.pdver,
                                    )
                                };
                                write_sl3d_out(&mut dst[t], val, add);
                            }
                        }
                        continue;
                    }
                    EvalKernel::NonLinear(nl) => nl,
                };
                build_nonlin_subtile(base + sub_start, sub_len, tile);
                for (f_idx, &field) in fields.iter().enumerate() {
                    let dst = &mut bundle[f_idx][sub_start..sub_end];
                    for t in 0..sub_len {
                        let vq = &tile.vq[t];
                        let out_v = if vq.out_of_bounds_nan {
                            f64::NAN
                        } else {
                            let (val, zmin, zmax, has_bounds) = eval_point_raw(
                                nl_kernel,
                                stencil,
                                field,
                                npts_horiz,
                                &mut tile.scratch,
                                &tile.hs[t],
                                vq,
                            );
                            if has_bounds {
                                val.clamp(zmin, zmax)
                            } else {
                                val
                            }
                        };
                        write_sl3d_out(&mut dst[t], out_v, add);
                    }
                }
            }
        };

    if par {
        const CHUNK: usize = 256;
        let n_chunks = n_pts.div_ceil(CHUNK);
        let mut iters: Vec<_> = out_slices.iter_mut().map(|s| s.chunks_mut(CHUNK)).collect();
        let mut flat_bundles: Vec<&mut [T]> = Vec::with_capacity(n_chunks * n_fields);
        for _ in 0..n_chunks {
            for it in &mut iters {
                flat_bundles.push(it.next().ok_or_else(|| {
                    FullposError::InvalidArgument("chunk count mismatch".to_string())
                })?);
            }
        }
        flat_bundles
            .par_chunks_mut(n_fields)
            .enumerate()
            .for_each_init(init_tile, |tile, (chunk_idx, bundle)| {
                let len = bundle[0].len();
                eval_chunk_tiled(chunk_idx * CHUNK, len, bundle, tile);
            });
    } else {
        let mut tile = init_tile();
        eval_chunk_tiled(0, n_pts, out_slices, &mut tile);
    }
    Ok(())
}

/// 3D Semi-Lagrangian point interpolation on pressure levels (`data`: `(nbatch, nlev, npts_horiz)`).
///
/// Uses zero-plan fused evaluation across all `nbatch` fields (zero per-point plan buffer).
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure<T: FullposFloat>(
    data: &[T],
    nbatch: usize,
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
) -> Result<Vec<T>> {
    sl3d_interpolate_pressure_with_options(
        data,
        nbatch,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions::default(),
    )
}

/// 3D Semi-Lagrangian point interpolation on pressure levels with optional CY50R1 `LDQM3DCONS`
/// vertical ILMC mass-conserving post-limiting over `(nlev_out, ncol_out)` target columns.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_with_conservation<T: FullposFloat>(
    data: &[T],
    nbatch: usize,
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    conserve_vertical: bool,
    vetah: Option<&[f64]>,
    nlev_out: Option<usize>,
) -> Result<Vec<T>> {
    sl3d_interpolate_pressure_with_options(
        data,
        nbatch,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions {
            add: false,
            two_dimensional: false,
            conserve_vertical,
            vetah,
            nlev_out,
        },
    )
}

/// 3D Semi-Lagrangian point interpolation on pressure levels with full CY50R1 `LAITLIF` /
/// `LAQMLIMITER` options, allocating a fresh output buffer.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_with_options<T: FullposFloat>(
    data: &[T],
    nbatch: usize,
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
) -> Result<Vec<T>> {
    if opts.add {
        return Err(FullposError::InvalidArgument(
            "add=True requires a pre-existing output buffer via sl3d_interpolate_pressure_into_with_options"
                .to_string(),
        ));
    }
    let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
    let (_, out_pts, _) = resolve_apply_plan(method, n_pts, opts)?;
    let mut out = vec![T::zero(); nbatch * out_pts];
    sl3d_interpolate_pressure_into_with_options(
        data,
        nbatch,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
        &mut out,
    )?;
    Ok(out)
}

/// 3D Semi-Lagrangian point interpolation on pressure levels writing or accumulating (`add=True`)
/// directly into caller-provided `out`.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_into_with_options<T: FullposFloat>(
    data: &[T],
    nbatch: usize,
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
    out: &mut [T],
) -> Result<()> {
    let nlev = levels.len();
    let field_len = nlev * grid.npts_horiz;
    let expected = nbatch * field_len;
    if data.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!(
                "{expected} elements ({nbatch} x {nlev} x {})",
                grid.npts_horiz
            ),
            format!("{} elements", data.len()),
        ));
    }
    let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
    validate_comad_weights(method, n_pts, comad)?;
    let (start_pt, out_pts, cons) = resolve_apply_plan(method, n_pts, opts)?;
    validate_out_slice_len(nbatch, out_pts, out.len())?;
    let (vspec, spline) = prepare_pressure_spec::<T>(levels, log_p, method)?;
    if nbatch == 0 || out_pts == 0 {
        return Ok(());
    }
    let fields: Vec<&[T]> = (0..nbatch)
        .map(|b| &data[b * field_len..(b + 1) * field_len])
        .collect();
    let mut out_slices: Vec<&mut [T]> = out.chunks_mut(out_pts).collect();
    let cons_ref = cons.as_ref().map(|(nl, nc, zv)| (*nl, *nc, zv.as_slice()));
    let eff_comad = slice_comad_weights(comad, start_pt, out_pts);
    interpolate_many_fused_into(
        &fields,
        &mut out_slices,
        grid,
        &vspec,
        spline.as_ref(),
        &target_lats_rad[start_pt..start_pt + out_pts],
        &target_lons_rad[start_pt..start_pt + out_pts],
        &target_levels[start_pt..start_pt + out_pts],
        method,
        stencil,
        bounds,
        eff_comad,
        opts.add,
        cons_ref,
    )?;
    Ok(())
}

/// Zero-plan fused multi-variable 3D interpolation on fixed pressure levels.
///
/// Shares one `SLEXTPOL` horizontal/vertical coordinate lookup across all `fields`
/// (`(nlev, npts_horiz)` each) so multi-tracer trajectory sampling avoids recomputing stencils.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_many<T: FullposFloat>(
    fields: &[&[T]],
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
) -> Result<Vec<Vec<T>>> {
    sl3d_interpolate_pressure_many_with_options(
        fields,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions::default(),
    )
}

/// Zero-plan fused multi-variable 3D interpolation on fixed pressure levels with optional
/// CY50R1 `LDQM3DCONS` vertical ILMC mass-conserving post-limiting.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_many_with_conservation<T: FullposFloat>(
    fields: &[&[T]],
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    conserve_vertical: bool,
    vetah: Option<&[f64]>,
    nlev_out: Option<usize>,
) -> Result<Vec<Vec<T>>> {
    sl3d_interpolate_pressure_many_with_options(
        fields,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions {
            add: false,
            two_dimensional: false,
            conserve_vertical,
            vetah,
            nlev_out,
        },
    )
}

/// Zero-plan fused multi-variable 3D interpolation on fixed pressure levels with full CY50R1
/// `LAITLIF` / `LAQMLIMITER` options, allocating fresh output buffers.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_many_with_options<T: FullposFloat>(
    fields: &[&[T]],
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
) -> Result<Vec<Vec<T>>> {
    if opts.add {
        return Err(FullposError::InvalidArgument(
            "add=True requires pre-existing output buffers via sl3d_interpolate_pressure_many_into_with_options"
                .to_string(),
        ));
    }
    let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
    let (_, out_pts, _) = resolve_apply_plan(method, n_pts, opts)?;
    let mut outs: Vec<Vec<T>> = (0..fields.len())
        .map(|_| vec![T::zero(); out_pts])
        .collect();
    let mut out_slices: Vec<&mut [T]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
    sl3d_interpolate_pressure_many_into_with_options(
        fields,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
        &mut out_slices,
    )?;
    Ok(outs)
}

/// Zero-plan fused multi-variable 3D interpolation on fixed pressure levels writing or
/// accumulating (`add=True`) directly into `out_slices`.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_many_into_with_options<T: FullposFloat>(
    fields: &[&[T]],
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
    out_slices: &mut [&mut [T]],
) -> Result<()> {
    let nlev = levels.len();
    let field_len = nlev * grid.npts_horiz;
    for (idx, &f) in fields.iter().enumerate() {
        if f.len() != field_len {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{field_len} elements ({nlev} x {}) for field[{idx}]",
                    grid.npts_horiz
                ),
                format!("{} elements", f.len()),
            ));
        }
    }
    if out_slices.len() != fields.len() {
        return Err(FullposError::dim_mismatch(
            format!("{} output buffers", fields.len()),
            format!("{} output buffers", out_slices.len()),
        ));
    }
    let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
    validate_comad_weights(method, n_pts, comad)?;
    let (start_pt, out_pts, cons) = resolve_apply_plan(method, n_pts, opts)?;
    for slice in out_slices.iter() {
        validate_out_slice_len(1, out_pts, slice.len())?;
    }
    let (vspec, spline) = prepare_pressure_spec::<T>(levels, log_p, method)?;
    if fields.is_empty() || out_pts == 0 {
        return Ok(());
    }
    let cons_ref = cons.as_ref().map(|(nl, nc, zv)| (*nl, *nc, zv.as_slice()));
    let eff_comad = slice_comad_weights(comad, start_pt, out_pts);
    interpolate_many_fused_into(
        fields,
        out_slices,
        grid,
        &vspec,
        spline.as_ref(),
        &target_lats_rad[start_pt..start_pt + out_pts],
        &target_lons_rad[start_pt..start_pt + out_pts],
        &target_levels[start_pt..start_pt + out_pts],
        method,
        stencil,
        bounds,
        eff_comad,
        opts.add,
        cons_ref,
    )?;
    Ok(())
}

/// 3D Semi-Lagrangian point interpolation on hybrid `(ak, bk, sp)` model levels.
///
/// `sp_shared`: if `true`, `sp` has length `npts_horiz` (fused across all `nbatch` fields);
/// if `false`, `sp` has length `nbatch * npts_horiz`.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid<T: FullposFloat>(
    data: &[T],
    nbatch: usize,
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    sp_shared: bool,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
) -> Result<Vec<T>> {
    sl3d_interpolate_hybrid_with_options(
        data,
        nbatch,
        nlev,
        grid,
        ak,
        bk,
        sp,
        sp_shared,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions::default(),
    )
}

/// 3D Semi-Lagrangian point interpolation on hybrid `(ak, bk, sp)` model levels with optional
/// CY50R1 `LDQM3DCONS` vertical ILMC mass-conserving post-limiting.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_with_conservation<T: FullposFloat>(
    data: &[T],
    nbatch: usize,
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    sp_shared: bool,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    conserve_vertical: bool,
    vetah: Option<&[f64]>,
    nlev_out: Option<usize>,
) -> Result<Vec<T>> {
    sl3d_interpolate_hybrid_with_options(
        data,
        nbatch,
        nlev,
        grid,
        ak,
        bk,
        sp,
        sp_shared,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions {
            add: false,
            two_dimensional: false,
            conserve_vertical,
            vetah,
            nlev_out,
        },
    )
}

/// 3D Semi-Lagrangian point interpolation on hybrid `(ak, bk, sp)` model levels with full CY50R1
/// `LAITLIF` / `LAQMLIMITER` options, allocating a fresh output buffer.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_with_options<T: FullposFloat>(
    data: &[T],
    nbatch: usize,
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    sp_shared: bool,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
) -> Result<Vec<T>> {
    if opts.add {
        return Err(FullposError::InvalidArgument(
            "add=True requires a pre-existing output buffer via sl3d_interpolate_hybrid_into_with_options"
                .to_string(),
        ));
    }
    let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
    let (_, out_pts, _) = resolve_apply_plan(method, n_pts, opts)?;
    let mut out = vec![T::zero(); nbatch * out_pts];
    sl3d_interpolate_hybrid_into_with_options(
        data,
        nbatch,
        nlev,
        grid,
        ak,
        bk,
        sp,
        sp_shared,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
        &mut out,
    )?;
    Ok(out)
}

/// 3D Semi-Lagrangian point interpolation on hybrid `(ak, bk, sp)` model levels writing or
/// accumulating (`add=True`) directly into caller-provided `out`.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_into_with_options<T: FullposFloat>(
    data: &[T],
    nbatch: usize,
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    sp_shared: bool,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
    out: &mut [T],
) -> Result<()> {
    let field_len = nlev * grid.npts_horiz;
    let expected = nbatch * field_len;
    if data.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!(
                "{expected} elements ({nbatch} x {nlev} x {})",
                grid.npts_horiz
            ),
            format!("{} elements", data.len()),
        ));
    }
    let expected_sp = if sp_shared {
        grid.npts_horiz
    } else {
        nbatch * grid.npts_horiz
    };
    if sp.len() != expected_sp {
        return Err(FullposError::dim_mismatch(
            format!("{expected_sp} surface pressure values"),
            format!("{} surface pressure values", sp.len()),
        ));
    }
    let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
    validate_comad_weights(method, n_pts, comad)?;
    let (start_pt, out_pts, cons) = resolve_apply_plan(method, n_pts, opts)?;
    validate_out_slice_len(nbatch, out_pts, out.len())?;
    if nbatch == 0 || out_pts == 0 {
        let _ = build_mid_hybrid_ab(ak, bk, nlev)?;
        return Ok(());
    }
    let cons_ref = cons.as_ref().map(|(nl, nc, zv)| (*nl, *nc, zv.as_slice()));
    let eff_comad = slice_comad_weights(comad, start_pt, out_pts);
    let q_lat = &target_lats_rad[start_pt..start_pt + out_pts];
    let q_lon = &target_lons_rad[start_pt..start_pt + out_pts];
    let q_lev = &target_levels[start_pt..start_pt + out_pts];
    if sp_shared {
        let (vspec, spline) =
            prepare_hybrid_spec(ak, bk, &sp[..grid.npts_horiz], grid, nlev, log_p, method)?;
        let fields: Vec<&[T]> = (0..nbatch)
            .map(|b| &data[b * field_len..(b + 1) * field_len])
            .collect();
        let mut out_slices: Vec<&mut [T]> = out.chunks_mut(out_pts).collect();
        interpolate_many_fused_into(
            &fields,
            &mut out_slices,
            grid,
            &vspec,
            spline.as_ref(),
            q_lat,
            q_lon,
            q_lev,
            method,
            stencil,
            bounds,
            eff_comad,
            opts.add,
            cons_ref,
        )?;
        return Ok(());
    }
    for b in 0..nbatch {
        let field = &data[b * field_len..(b + 1) * field_len];
        let sp_b = &sp[b * grid.npts_horiz..(b + 1) * grid.npts_horiz];
        let (vspec, spline) = prepare_hybrid_spec(ak, bk, sp_b, grid, nlev, log_p, method)?;
        let dst = &mut out[b * out_pts..(b + 1) * out_pts];
        let mut out_slices = [dst];
        interpolate_many_fused_into(
            &[field],
            &mut out_slices,
            grid,
            &vspec,
            spline.as_ref(),
            q_lat,
            q_lon,
            q_lev,
            method,
            stencil,
            bounds,
            eff_comad,
            opts.add,
            cons_ref,
        )?;
    }
    Ok(())
}

/// Zero-plan fused multi-variable 3D interpolation on hybrid `(ak, bk, sp)` model levels.
///
/// Shares the `sp`-derived hybrid vertical bracket and `SLEXTPOL` polar stencil across all
/// `fields` without storing an intermediate [`Sl3dPlan`].
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_many<T: FullposFloat>(
    fields: &[&[T]],
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
) -> Result<Vec<Vec<T>>> {
    sl3d_interpolate_hybrid_many_with_options(
        fields,
        nlev,
        grid,
        ak,
        bk,
        sp,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions::default(),
    )
}

/// Zero-plan fused multi-variable 3D interpolation on hybrid `(ak, bk, sp)` model levels with
/// optional CY50R1 `LDQM3DCONS` vertical ILMC mass-conserving post-limiting.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_many_with_conservation<T: FullposFloat>(
    fields: &[&[T]],
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    conserve_vertical: bool,
    vetah: Option<&[f64]>,
    nlev_out: Option<usize>,
) -> Result<Vec<Vec<T>>> {
    sl3d_interpolate_hybrid_many_with_options(
        fields,
        nlev,
        grid,
        ak,
        bk,
        sp,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions {
            add: false,
            two_dimensional: false,
            conserve_vertical,
            vetah,
            nlev_out,
        },
    )
}

/// Zero-plan fused multi-variable 3D interpolation on hybrid `(ak, bk, sp)` model levels with full
/// CY50R1 `LAITLIF` / `LAQMLIMITER` options, allocating fresh output buffers.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_many_with_options<T: FullposFloat>(
    fields: &[&[T]],
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
) -> Result<Vec<Vec<T>>> {
    if opts.add {
        return Err(FullposError::InvalidArgument(
            "add=True requires pre-existing output buffers via sl3d_interpolate_hybrid_many_into_with_options"
                .to_string(),
        ));
    }
    let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
    let (_, out_pts, _) = resolve_apply_plan(method, n_pts, opts)?;
    let mut outs: Vec<Vec<T>> = (0..fields.len())
        .map(|_| vec![T::zero(); out_pts])
        .collect();
    let mut out_slices: Vec<&mut [T]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
    sl3d_interpolate_hybrid_many_into_with_options(
        fields,
        nlev,
        grid,
        ak,
        bk,
        sp,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
        &mut out_slices,
    )?;
    Ok(outs)
}

/// Zero-plan fused multi-variable 3D interpolation on hybrid `(ak, bk, sp)` model levels writing
/// or accumulating (`add=True`) directly into `out_slices`.
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_many_into_with_options<T: FullposFloat>(
    fields: &[&[T]],
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
    out_slices: &mut [&mut [T]],
) -> Result<()> {
    let field_len = nlev * grid.npts_horiz;
    for (idx, &f) in fields.iter().enumerate() {
        if f.len() != field_len {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{field_len} elements ({nlev} x {}) for field[{idx}]",
                    grid.npts_horiz
                ),
                format!("{} elements", f.len()),
            ));
        }
    }
    if out_slices.len() != fields.len() {
        return Err(FullposError::dim_mismatch(
            format!("{} output buffers", fields.len()),
            format!("{} output buffers", out_slices.len()),
        ));
    }
    let n_pts = validate_query_coords(target_lats_rad, target_lons_rad, target_levels)?;
    validate_comad_weights(method, n_pts, comad)?;
    let (start_pt, out_pts, cons) = resolve_apply_plan(method, n_pts, opts)?;
    for slice in out_slices.iter() {
        validate_out_slice_len(1, out_pts, slice.len())?;
    }
    let (vspec, spline) = prepare_hybrid_spec(ak, bk, sp, grid, nlev, log_p, method)?;
    if fields.is_empty() || out_pts == 0 {
        return Ok(());
    }
    let cons_ref = cons.as_ref().map(|(nl, nc, zv)| (*nl, *nc, zv.as_slice()));
    let eff_comad = slice_comad_weights(comad, start_pt, out_pts);
    interpolate_many_fused_into(
        fields,
        out_slices,
        grid,
        &vspec,
        spline.as_ref(),
        &target_lats_rad[start_pt..start_pt + out_pts],
        &target_lons_rad[start_pt..start_pt + out_pts],
        &target_levels[start_pt..start_pt + out_pts],
        method,
        stencil,
        bounds,
        eff_comad,
        opts.add,
        cons_ref,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fullpos_core::GaussianGridSpec;

    fn regular_ll_grid(nlat: usize, nlon: usize) -> (Sl3dHorizontalGrid, Vec<f64>, Vec<f64>) {
        let dlat = PI / (nlat as f64);
        let dlon = TWO_PI / (nlon as f64);
        let lats: Vec<f64> = (0..nlat)
            .map(|j| FRAC_PI_2 - ((j as f64) + 0.5) * dlat)
            .collect();
        let lons: Vec<f64> = (0..nlon).map(|i| (i as f64) * dlon).collect();
        let nloen = vec![nlon; nlat];
        let grid = Sl3dHorizontalGrid::new(&nloen, &lats, 0.0, false).unwrap();
        (grid, lats, lons)
    }

    #[test]
    fn cubic_polynomial_exactness_and_vspcqm_smoothness() {
        let nlev = 12_usize;
        let nlat = 16_usize;
        let nlon = 32_usize;
        let (grid, lats, lons) = regular_ll_grid(nlat, nlon);
        let levels: Vec<f64> = (0..nlev).map(|k| 100.0 + (k as f64) * 80.0).collect();

        // Smooth 3D polynomial: affine in z and cubic in local (lat, lon) away from wrap
        let f_poly = |lat: f64, lon: f64, z: f64| -> f64 {
            let x = lon - 2.0;
            let y = lat;
            250.0 + 3.0 * x + 0.4 * x * x + 0.1 * x * x * x + 4.0 * y - 0.5 * y * y
                + 0.2 * y * y * y
                + 0.02 * (z - 500.0)
                + 1.0e-5 * (z - 500.0).powi(2)
                - 2.0e-8 * (z - 500.0).powi(3)
        };

        let mut data = Vec::with_capacity(nlev * nlat * nlon);
        for &z in &levels {
            for &lat in &lats {
                for &lon in &lons {
                    data.push(f_poly(lat, lon, z));
                }
            }
        }

        let qlat = vec![0.15, -0.22, 0.05];
        let qlon = vec![1.75, 2.35, 2.05];
        let qlev = vec![380.0, 620.0, 510.0];

        for method in [Sl3dMethod::Cubic, Sl3dMethod::CubicQm, Sl3dMethod::Weno] {
            let out = sl3d_interpolate_pressure(
                &data,
                1,
                &grid,
                &levels,
                &qlat,
                &qlon,
                &qlev,
                method,
                Sl3dStencil::Full,
                false,
                Sl3dBounds::Clamp,
            )
            .unwrap();
            for i in 0..3 {
                let truth = f_poly(qlat[i], qlon[i], qlev[i]);
                assert!(
                    (out[i] - truth).abs() < 1.0e-10,
                    "method={method:?} i={i}: got {}, truth={truth}",
                    out[i]
                );
            }
        }

        // Vspcqm spline should reproduce knots and remain accurate on smooth fields
        let out_sp = sl3d_interpolate_pressure(
            &data,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Vspcqm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
        )
        .unwrap();
        for i in 0..3 {
            let truth = f_poly(qlat[i], qlon[i], qlev[i]);
            assert!((out_sp[i] - truth).abs() < 1.0e-3);
        }
    }

    #[test]
    fn qm_methods_never_overshoot_3d_step() {
        let nlev = 10_usize;
        let (grid, lats, lons) = regular_ll_grid(12, 24);
        let levels: Vec<f64> = (0..nlev).map(|k| (k as f64) * 100.0 + 100.0).collect();

        let mut data = Vec::with_capacity(nlev * grid.npts_horiz);
        for (k, _) in levels.iter().enumerate() {
            for &lat in &lats {
                for &lon in &lons {
                    let val = if k >= 4 && lat >= 0.0 && lon >= PI {
                        1.0
                    } else {
                        0.0
                    };
                    data.push(val);
                }
            }
        }

        let mut qlat = Vec::new();
        let mut qlon = Vec::new();
        let mut qlev = Vec::new();
        for k in 0..15 {
            qlat.push(-0.4 + 0.06 * (k as f64));
            qlon.push(2.6 + 0.08 * (k as f64));
            qlev.push(350.0 + 25.0 * (k as f64));
        }

        for method in [
            Sl3dMethod::Linear,
            Sl3dMethod::CubicQm,
            Sl3dMethod::Vspcqm,
            Sl3dMethod::Weno,
        ] {
            let out = sl3d_interpolate_pressure(
                &data,
                1,
                &grid,
                &levels,
                &qlat,
                &qlon,
                &qlev,
                method,
                Sl3dStencil::Full,
                false,
                Sl3dBounds::Clamp,
            )
            .unwrap();
            for &v in &out {
                assert!((-1.0e-15..=1.0 + 1.0e-15).contains(&v), "{method:?}: {v}");
            }
        }
    }

    #[test]
    fn across_pole_and_reduced_octahedral_smoothness() {
        let spec = GaussianGridSpec::octahedral(8).unwrap();
        let nlat = spec.nlat;
        let lats: Vec<f64> = (0..nlat)
            .map(|j| FRAC_PI_2 - ((j as f64) + 0.5) * (PI / (nlat as f64)))
            .collect();
        let grid = Sl3dHorizontalGrid::new(&spec.nloen, &lats, 0.0, false).unwrap();
        let levels = vec![200.0, 500.0, 800.0, 1000.0];

        let mut data = Vec::with_capacity(levels.len() * grid.npts_horiz);
        for &p in &levels {
            for (r, &lat) in lats.iter().enumerate() {
                let n = spec.nloen[r];
                for c in 0..n {
                    let lon = (c as f64) * TWO_PI / (n as f64);
                    data.push(280.0 + 10.0 * lat.sin() + 5.0 * lat.cos() * lon.cos() - 0.01 * p);
                }
            }
        }

        let qlat = vec![FRAC_PI_2, -FRAC_PI_2, 0.0];
        let qlon = vec![0.7, 3.9, TWO_PI - 0.001];
        let qlev = vec![650.0, 650.0, 350.0];
        let out = sl3d_interpolate_pressure(
            &data,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
        )
        .unwrap();
        for i in 0..3 {
            let truth =
                280.0 + 10.0 * qlat[i].sin() + 5.0 * qlat[i].cos() * qlon[i].cos() - 0.01 * qlev[i];
            assert!((out[i] - truth).abs() < 0.05, "i={i}: {}, {truth}", out[i]);
        }
    }

    #[test]
    fn hybrid_matches_pressure_levels_and_ascending_lat_zero_copy() {
        let nlev = 6_usize;
        let nlat = 10_usize;
        let nlon = 20_usize;
        let (grid, lats, lons) = regular_ll_grid(nlat, nlon);

        let ak = vec![0.0, 5000.0, 15000.0, 30000.0, 50000.0, 75000.0, 100000.0];
        let bk = vec![0.0; nlev + 1];
        let sp = vec![101325.0_f64; grid.npts_horiz];
        let p_mid: Vec<f64> = (0..nlev).map(|k| 0.5 * (ak[k] + ak[k + 1])).collect();

        let mut data_desc = Vec::with_capacity(nlev * grid.npts_horiz);
        for &p in &p_mid {
            for &lat in &lats {
                for &lon in &lons {
                    data_desc.push(250.0 + 20.0 * lat.cos() * lon.sin() + 0.0002 * p);
                }
            }
        }

        // Same data with ascending latitudes (lat_reversed = true)
        let lats_asc: Vec<f64> = lats.iter().copied().rev().collect();
        let mut data_asc = Vec::with_capacity(data_desc.len());
        for k in 0..nlev {
            for r in (0..nlat).rev() {
                let row_start = k * grid.npts_horiz + r * nlon;
                data_asc.extend_from_slice(&data_desc[row_start..row_start + nlon]);
            }
        }
        let nloen = vec![nlon; nlat];
        let grid_asc = Sl3dHorizontalGrid::new(&nloen, &lats_asc, 0.0, true).unwrap();

        let qlat = vec![0.3, -0.5, 0.9];
        let qlon = vec![0.2, 4.1, 6.2];
        let qlev = vec![12000.0, 42000.0, 82000.0];

        let out_p = sl3d_interpolate_pressure(
            &data_desc,
            1,
            &grid,
            &p_mid,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
        )
        .unwrap();
        let out_h = sl3d_interpolate_hybrid(
            &data_desc,
            1,
            nlev,
            &grid,
            &ak,
            &bk,
            &sp,
            true,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
        )
        .unwrap();
        let out_rev = sl3d_interpolate_pressure(
            &data_asc,
            1,
            &grid_asc,
            &p_mid,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
        )
        .unwrap();

        for i in 0..3 {
            assert!((out_p[i] - out_h[i]).abs() < 1.0e-12);
            assert!((out_p[i] - out_rev[i]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn compute_vetah_ratios_matches_fortran_and_validates() {
        let vetah = [0.0, 0.1, 0.35, 0.75, 1.0];
        let ratios = compute_vetah_ratios(&vetah, 4).unwrap();
        assert_eq!(ratios.len(), 4);
        assert!((ratios[0] - 0.1 / 0.25).abs() < 1.0e-15);
        assert!((ratios[1] - 0.25 / 0.40).abs() < 1.0e-15);
        assert!((ratios[2] - 0.40 / 0.25).abs() < 1.0e-15);
        assert_eq!(ratios[3], 1.0);

        let one = compute_vetah_ratios(&[0.0, 1.0], 1).unwrap();
        assert_eq!(one, vec![1.0]);

        assert!(compute_vetah_ratios(&[0.0, 1.0], 0).is_err());
        assert!(compute_vetah_ratios(&[0.0, 0.5, 1.0], 3).is_err());
        assert!(compute_vetah_ratios(&[0.0, f64::NAN, 1.0], 2).is_err());
        assert!(compute_vetah_ratios(&[0.0, 0.5, 0.5], 2).is_err());
    }

    #[test]
    fn apply_qm_limiter_conserves_vertical_mass_f64_and_f32() {
        let nlev = 4_usize;
        let ncol = 3_usize;
        let vetah = [0.0, 0.15, 0.45, 0.8, 1.0];
        let d_eta: Vec<f64> = (0..nlev).map(|k| vetah[k + 1] - vetah[k]).collect();

        // Column 0: overshoot at k=0 absorbed at k=1; Column 1: undershoot at k=0 absorbed at k=1..2;
        // Column 2: non-finite level resets surplus cleanly.
        let pxf = vec![
            1.6,
            -0.4,
            0.5, // k=0
            0.5,
            0.25,
            f64::NAN, // k=1
            0.4,
            0.5,
            0.9, // k=2
            0.3,
            0.4,
            0.2, // k=3
        ];
        let zmin = vec![
            0.0, 0.0, 0.0, // k=0
            0.0, 0.1, 0.0, // k=1
            0.0, 0.0, 0.0, // k=2
            0.0, 0.0, 0.0, // k=3
        ];
        let zmax = vec![
            1.0, 1.0, 1.0, // k=0
            1.0, 1.0, 1.0, // k=1
            1.0, 1.0, 1.0, // k=2
            1.0, 1.0, 1.0, // k=3
        ];

        let out_cons =
            apply_qm_limiter(&pxf, &zmin, &zmax, Some(&vetah), nlev, ncol, true).unwrap();
        let out_nocons =
            apply_qm_limiter(&pxf, &zmin, &zmax, Some(&vetah), nlev, ncol, false).unwrap();

        for idx in 0..pxf.len() {
            if pxf[idx].is_finite() {
                assert!(
                    out_cons[idx] >= zmin[idx] && out_cons[idx] <= zmax[idx],
                    "idx={idx}: {} not in [{}, {}]",
                    out_cons[idx],
                    zmin[idx],
                    zmax[idx]
                );
                assert_eq!(out_nocons[idx], pxf[idx].clamp(zmin[idx], zmax[idx]));
            } else {
                assert!(out_cons[idx].is_nan());
            }
        }

        // Exact vertical mass conservation on columns 0 and 1
        for j in 0..2 {
            let mut mass_raw = 0.0_f64;
            let mut mass_lim = 0.0_f64;
            for k in 0..nlev {
                let idx = k * ncol + j;
                mass_raw += d_eta[k] * pxf[idx];
                mass_lim += d_eta[k] * out_cons[idx];
            }
            assert!(
                (mass_lim - mass_raw).abs() < 1.0e-14,
                "col {j}: mass_lim={mass_lim} vs mass_raw={mass_raw}"
            );
        }
        // Col 2 after NaN at k=1 has zero carried surplus into k=2
        assert_eq!(out_cons[2 * ncol + 2], 0.9);

        // f32 path + uniform default vetah (None) + parallel multi-tile path (ncol > 128)
        let ncol_big = 260_usize;
        let nlev_big = 70_usize; // 70 * 260 = 18200 >= PAR_WORK_THRESHOLD
        let mut pxf32 = vec![0.5_f32; nlev_big * ncol_big];
        let zmin32 = vec![0.0_f32; nlev_big * ncol_big];
        let zmax32 = vec![1.0_f32; nlev_big * ncol_big];
        for j in 0..ncol_big {
            pxf32[j] = 1.4_f32; // overshoot at top level, absorbed at k=1
        }
        let out32 =
            apply_qm_limiter(&pxf32, &zmin32, &zmax32, None, nlev_big, ncol_big, true).unwrap();
        for j in 0..ncol_big {
            assert_eq!(out32[j], 1.0_f32);
            assert!((out32[ncol_big + j] - 0.9_f32).abs() < 1.0e-6);
            let sum_raw: f64 = (0..nlev_big).map(|k| pxf32[k * ncol_big + j] as f64).sum();
            let sum_lim: f64 = (0..nlev_big).map(|k| out32[k * ncol_big + j] as f64).sum();
            assert!((sum_lim - sum_raw).abs() < 1.0e-4);
        }
    }

    #[test]
    fn sl3d_conserve_vertical_ilmc_integration() {
        let nlev_src = 8_usize;
        let (grid, lats, lons) = regular_ll_grid(12, 24);
        let levels_src: Vec<f64> = (0..nlev_src).map(|k| 100.0 + (k as f64) * 120.0).collect();

        // Sharp step in level/lon/lat so unconstrained cubic overshoots at k=0 and k=1 absorbs it.
        let mut data = Vec::with_capacity(nlev_src * grid.npts_horiz);
        for (k, _) in levels_src.iter().enumerate() {
            for &lat in &lats {
                for &lon in &lons {
                    let val = if k >= 3 {
                        2.0 + 1.0 * lat.cos() * lon.sin()
                    } else {
                        0.0
                    };
                    data.push(val);
                }
            }
        }

        // Columnar target layout: (nlev_out = 4, ncol_out = 3)
        let nlev_out = 4_usize;
        let ncol_out = 3_usize;
        let col_lats = [-0.2, 0.05, 0.25];
        let col_lons = [1.1, 2.5, 4.2];
        let out_levels = [280.0, 580.0, 700.0, 820.0];
        let vetah = [0.0, 0.15, 0.45, 0.75, 1.0];
        let d_eta: Vec<f64> = (0..nlev_out).map(|k| vetah[k + 1] - vetah[k]).collect();

        let mut qlat = Vec::with_capacity(nlev_out * ncol_out);
        let mut qlon = Vec::with_capacity(nlev_out * ncol_out);
        let mut qlev = Vec::with_capacity(nlev_out * ncol_out);
        for &p in &out_levels {
            for j in 0..ncol_out {
                qlat.push(col_lats[j]);
                qlon.push(col_lons[j]);
                qlev.push(p);
            }
        }

        // Unconstrained Cubic vs conserving CubicQm: mass must match when bounds allow absorbing excess.
        let out_raw = sl3d_interpolate_pressure(
            &data,
            1,
            &grid,
            &levels_src,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Cubic,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
        )
        .unwrap();
        let out_cons = sl3d_interpolate_pressure_with_conservation(
            &data,
            1,
            &grid,
            &levels_src,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
            true,
            Some(&vetah),
            Some(nlev_out),
        )
        .unwrap();

        let plan = Sl3dPlan::from_pressure(
            &grid,
            &levels_src,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
        )
        .unwrap();
        let out_plan = plan
            .apply_batch_with_conservation(&data, 1, true, Some(&vetah), Some(nlev_out))
            .unwrap();
        assert_eq!(out_cons, out_plan);

        let out_many = sl3d_interpolate_pressure_many_with_conservation(
            &[&data, &data],
            &grid,
            &levels_src,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
            true,
            Some(&vetah),
            Some(nlev_out),
        )
        .unwrap();
        assert_eq!(out_many[0], out_cons);
        assert_eq!(out_many[1], out_cons);

        for j in 0..ncol_out {
            let mut mass_raw = 0.0_f64;
            let mut mass_cons = 0.0_f64;
            for k in 0..nlev_out {
                let idx = k * ncol_out + j;
                mass_raw += d_eta[k] * out_raw[idx];
                mass_cons += d_eta[k] * out_cons[idx];
            }
            assert!(
                (mass_cons - mass_raw).abs() < 1.0e-12,
                "col {j}: mass_cons={mass_cons} vs mass_raw={mass_raw}"
            );
        }

        // Weno and Vspcqm also run cleanly with conserve_vertical=true
        for method in [Sl3dMethod::Weno, Sl3dMethod::Vspcqm] {
            let out_m = sl3d_interpolate_pressure_with_conservation(
                &data,
                1,
                &grid,
                &levels_src,
                &qlat,
                &qlon,
                &qlev,
                method,
                Sl3dStencil::Compact,
                false,
                Sl3dBounds::Clamp,
                true,
                Some(&vetah),
                Some(nlev_out),
            )
            .unwrap();
            assert_eq!(out_m.len(), nlev_out * ncol_out);
            for &v in &out_m {
                assert!(v.is_finite());
            }
        }

        // Hybrid conserving check (pressure == hybrid when bk=0)
        let ak_src = vec![
            40.0, 160.0, 280.0, 400.0, 520.0, 640.0, 760.0, 880.0, 1000.0,
        ];
        let bk_src = vec![0.0; nlev_src + 1];
        let sp = vec![101325.0_f64; grid.npts_horiz];
        let out_hyb = sl3d_interpolate_hybrid_with_conservation(
            &data,
            1,
            nlev_src,
            &grid,
            &ak_src,
            &bk_src,
            &sp,
            true,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
            true,
            Some(&vetah),
            Some(nlev_out),
        )
        .unwrap();
        for i in 0..out_cons.len() {
            assert!((out_hyb[i] - out_cons[i]).abs() < 1.0e-12);
        }

        // Validation checks: non-QM method, non-divisible n_pts, bad vetah length
        assert!(sl3d_interpolate_pressure_with_conservation(
            &data,
            1,
            &grid,
            &levels_src,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Cubic,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
            true,
            Some(&vetah),
            Some(nlev_out),
        )
        .is_err());
        assert!(sl3d_interpolate_pressure_with_conservation(
            &data,
            1,
            &grid,
            &levels_src,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
            true,
            Some(&vetah),
            Some(5), // 12 % 5 != 0
        )
        .is_err());
        assert!(sl3d_interpolate_pressure_with_conservation(
            &data,
            1,
            &grid,
            &levels_src,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
            true,
            Some(&[0.0, 0.5, 1.0]), // len 3 != nlev_out + 1
            Some(nlev_out),
        )
        .is_err());
    }

    #[test]
    fn laitlif_comad_add_and_two_dimensional_parity() {
        let (method, stencil) = Sl3dMethod::parse_with_default_stencil("laitlif").unwrap();
        assert_eq!(method, Sl3dMethod::Linear);
        assert_eq!(stencil, Sl3dStencil::Compact);

        let nlev = 4_usize;
        let nlat = 8_usize;
        let nlon = 16_usize;
        let (grid, lats, lons) = regular_ll_grid(nlat, nlon);
        let levels = vec![200.0, 400.0, 600.0, 800.0];
        let mut data = Vec::with_capacity(nlev * grid.npts_horiz);
        for &p in &levels {
            for &lat in &lats {
                for &lon in &lons {
                    data.push(
                        250.0
                            + 12.0 * (2.0 * lat).sin()
                            + 7.0 * (3.0 * lon).cos()
                            + 0.03 * p
                            + 1.0e-4 * (p - 400.0).powi(2),
                    );
                }
            }
        }

        // Un-COMAD vs COMAD(horiz+vert): compute exact trilinear reference by inverting
        // the affine weight formula when departure cell brackets match.
        let qlat = vec![0.12, -0.25, 0.31, -0.14];
        let qlon = vec![1.10, 2.75, 4.20, 5.15];
        let qlev = vec![330.0, 540.0, 460.0, 710.0];
        let stddis_u = vec![0.80, 1.25, 0.90, 1.10];
        let stddis_v = vec![0.75, 1.20, 0.85, 1.15];
        let stddis_w = vec![0.70, 1.30, 0.95, 0.80];

        // 1) comad=false ignores stddis_* and matches default Linear
        let baseline = sl3d_interpolate_pressure(
            &data,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
        )
        .unwrap();
        let comad_off = sl3d_interpolate_pressure_with_options(
            &data,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            Sl3dComadWeights {
                enabled: false,
                horiz: true,
                vert: true,
                stddis_u: Some(&stddis_u),
                stddis_v: Some(&stddis_v),
                stddis_w: Some(&stddis_w),
            },
            Sl3dApplyOptions::default(),
        )
        .unwrap();
        assert_eq!(baseline, comad_off);

        // 2) Full COMAD parity against explicit CY50R1 LASCAW weight scaling:
        //    w_mad = 0.5 + (w - 0.5) * stddis
        let comad_full = Sl3dComadWeights {
            enabled: true,
            horiz: true,
            vert: true,
            stddis_u: Some(&stddis_u),
            stddis_v: Some(&stddis_v),
            stddis_w: Some(&stddis_w),
        };
        let out_comad = sl3d_interpolate_pressure_with_options(
            &data,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            comad_full,
            Sl3dApplyOptions::default(),
        )
        .unwrap();

        let plan_base = Sl3dPlan::from_pressure(
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
        )
        .unwrap();
        let plan_comad = Sl3dPlan::from_pressure_with_comad(
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            comad_full,
        )
        .unwrap();
        let out_plan_comad = plan_comad
            .apply_batch_with_options(&data, 1, Sl3dApplyOptions::default())
            .unwrap();
        for i in 0..4 {
            assert!((out_comad[i] - out_plan_comad[i]).abs() < 1.0e-13);
            assert!((out_comad[i] - baseline[i]).abs() > 1.0e-5);
        }

        // Verify exact formula by checking weight transform on an explicit point stencil
        let (Sl3dPlanStorage::Linear(base_pts), Sl3dPlanStorage::Linear(mad_pts)) =
            (&plan_base.storage, &plan_comad.storage)
        else {
            panic!("expected Sl3dPlanStorage::Linear");
        };
        let bs = &base_pts[0];
        let ms = &mad_pts[0];
        assert_eq!(bs.k1, ms.k1);
        assert_eq!(bs.k2, ms.k2);
        assert_eq!(bs.h4, ms.h4);
        assert!((ms.pdlat - (bs.pdlat * stddis_v[0] + 0.5 * (1.0 - stddis_v[0]))).abs() < 1.0e-14);
        assert!((ms.d1 - (bs.d1 * stddis_u[0] + 0.5 * (1.0 - stddis_u[0]))).abs() < 1.0e-14);
        assert!((ms.d2 - (bs.d2 * stddis_u[0] + 0.5 * (1.0 - stddis_u[0]))).abs() < 1.0e-14);
        assert!((ms.pdver - (0.5 + (bs.pdver - 0.5) * stddis_w[0])).abs() < 1.0e-14);

        // 3) Scalar broadcast stddis + horiz/vert switches + hybrid parity + f32
        let ak = vec![200.0, 200.0, 400.0, 600.0, 800.0];
        let bk = vec![0.0; nlev + 1];
        let sp = vec![101325.0_f64; grid.npts_horiz];
        let p_mid: Vec<f64> = (0..nlev).map(|k| 0.5 * (ak[k] + ak[k + 1])).collect();
        let mut data_hyb = Vec::with_capacity(data.len());
        for &p in &p_mid {
            for &lat in &lats {
                for &lon in &lons {
                    data_hyb.push(
                        250.0 + 12.0 * (2.0 * lat).sin() + 7.0 * (3.0 * lon).cos() + 0.03 * p,
                    );
                }
            }
        }
        let comad_scalar = Sl3dComadWeights {
            enabled: true,
            horiz: true,
            vert: false,
            stddis_u: Some(&[0.85]),
            stddis_v: Some(&[1.15]),
            stddis_w: Some(&[0.25]), // ignored because vert=false
        };
        let out_p_scalar = sl3d_interpolate_pressure_with_options(
            &data_hyb,
            1,
            &grid,
            &p_mid,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            comad_scalar,
            Sl3dApplyOptions::default(),
        )
        .unwrap();
        let out_h_scalar = sl3d_interpolate_hybrid_with_options(
            &data_hyb,
            1,
            nlev,
            &grid,
            &ak,
            &bk,
            &sp,
            true,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            comad_scalar,
            Sl3dApplyOptions::default(),
        )
        .unwrap();
        for i in 0..4 {
            assert!((out_p_scalar[i] - out_h_scalar[i]).abs() < 1.0e-12);
        }

        let data_f32: Vec<f32> = data.iter().map(|&v| v as f32).collect();
        let out_f32 = sl3d_interpolate_pressure_with_options(
            &data_f32,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            comad_full,
            Sl3dApplyOptions::default(),
        )
        .unwrap();
        for i in 0..4 {
            assert!(((out_f32[i] as f64) - out_comad[i]).abs() < 1.0e-4);
        }

        // Non-finite stddis propagates NaN gracefully
        let nan_comad = sl3d_interpolate_pressure_with_options(
            &data,
            1,
            &grid,
            &levels,
            &qlat[..1],
            &qlon[..1],
            &qlev[..1],
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            Sl3dComadWeights {
                enabled: true,
                horiz: true,
                vert: true,
                stddis_u: Some(&[f64::NAN]),
                stddis_v: None,
                stddis_w: None,
            },
            Sl3dApplyOptions::default(),
        )
        .unwrap();
        assert!(nan_comad[0].is_nan());

        // 4) LDADD (add=true) accumulates onto pre-existing buffer (including many + conserve_vertical)
        let mut acc_buf = vec![10.0, -5.0, 2.5, 1.0];
        let opts_add = Sl3dApplyOptions {
            add: true,
            ..Default::default()
        };
        sl3d_interpolate_pressure_into_with_options(
            &data,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            comad_full,
            opts_add,
            &mut acc_buf,
        )
        .unwrap();
        let expected_seed = [10.0, -5.0, 2.5, 1.0];
        for i in 0..4 {
            assert!((acc_buf[i] - (expected_seed[i] + out_comad[i])).abs() < 1.0e-12);
        }

        // Many hybrid with add=true
        let sp_f32 = vec![101325.0_f32; grid.npts_horiz];
        let data_hyb_f32: Vec<f32> = data_hyb.iter().map(|&v| v as f32).collect();
        let mut out_m0 = vec![1.0_f32; 4];
        let mut out_m1 = vec![-2.0_f32; 4];
        let mut out_slices: [&mut [f32]; 2] = [&mut out_m0, &mut out_m1];
        sl3d_interpolate_hybrid_many_into_with_options(
            &[&data_hyb_f32, &data_hyb_f32],
            nlev,
            &grid,
            &ak,
            &bk,
            &sp_f32,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            comad_scalar,
            opts_add,
            &mut out_slices,
        )
        .unwrap();
        for i in 0..4 {
            assert!((out_m0[i] as f64 - (1.0 + out_h_scalar[i])).abs() < 1.0e-4);
            assert!((out_m1[i] as f64 - (-2.0 + out_h_scalar[i])).abs() < 1.0e-4);
        }

        // 5) LD2D (two_dimensional=true): slices lowest target vertical level (nlev_out - 1)
        //    Layout: (nlev_out=2, ncol=2) -> points [2..4]
        let opts_2d_add = Sl3dApplyOptions {
            add: true,
            two_dimensional: true,
            conserve_vertical: false,
            vetah: None,
            nlev_out: Some(2),
        };
        let mut out_2d = vec![3.0, -4.0];
        plan_comad
            .apply_batch_into_with_options(&data, 1, &mut out_2d, opts_2d_add)
            .unwrap();
        assert!((out_2d[0] - (3.0 + out_comad[2])).abs() < 1.0e-12);
        assert!((out_2d[1] - (-4.0 + out_comad[3])).abs() < 1.0e-12);

        // Single-level source surface field (nlev=1) with two_dimensional=true
        let surf_data = &data[..grid.npts_horiz];
        let out_surf_2d = sl3d_interpolate_pressure_with_options(
            surf_data,
            1,
            &grid,
            &[1000.0],
            &qlat,
            &qlon,
            &[1000.0; 4],
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            Sl3dComadWeights {
                enabled: true,
                horiz: true,
                vert: true,
                stddis_u: Some(&stddis_u),
                stddis_v: Some(&stddis_v),
                stddis_w: Some(&stddis_w),
            },
            Sl3dApplyOptions {
                two_dimensional: true,
                nlev_out: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(out_surf_2d.len(), 2);

        // Validation guards
        // - COMAD enabled on non-linear method must fail
        assert!(sl3d_interpolate_pressure_with_options(
            &data,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Cubic,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
            comad_full,
            Sl3dApplyOptions::default(),
        )
        .is_err());
        // - add=true without out buffer fails
        assert!(sl3d_interpolate_pressure_with_options(
            &data,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::Linear,
            Sl3dStencil::Compact,
            false,
            Sl3dBounds::Clamp,
            comad_full,
            opts_add,
        )
        .is_err());
        // - two_dimensional + conserve_vertical rejected
        assert!(sl3d_interpolate_pressure_with_options(
            &data,
            1,
            &grid,
            &levels,
            &qlat,
            &qlon,
            &qlev,
            Sl3dMethod::CubicQm,
            Sl3dStencil::Full,
            false,
            Sl3dBounds::Clamp,
            Sl3dComadWeights::default(),
            Sl3dApplyOptions {
                two_dimensional: true,
                conserve_vertical: true,
                ..Default::default()
            },
        )
        .is_err());

        // - single-level Hybrid with log_p=true and level <= 0.0 outputs NaN for Nan/Extrapolate (#339)
        let (hgrid, _, _) = regular_ll_grid(4, 8);
        let single_data = vec![290.0_f64; hgrid.npts_horiz];
        let sp_single = vec![100_000.0_f64; hgrid.npts_horiz];
        for bounds in [Sl3dBounds::Nan, Sl3dBounds::Extrapolate] {
            let out_bad_p = sl3d_interpolate_hybrid(
                &single_data,
                1,
                1,
                &hgrid,
                &[0.0, 0.0],
                &[0.5, 1.0],
                &sp_single,
                true,
                &[0.1, 0.2],
                &[0.5, 1.0],
                &[0.0, -50.0],
                Sl3dMethod::Linear,
                Sl3dStencil::Compact,
                true,
                bounds,
            )
            .unwrap();
            assert!(out_bad_p.iter().all(|v| v.is_nan()));
        }
    }

    #[test]
    fn test_weno_smoothness_beta_shift_invariant() {
        let base = [1.0e-5, -2.0e-5, 3.5e-5, -1.5e-5];
        for (offset, tol) in [(1.0_f64, 1.0e-10), (1.0e6_f64, 1.0e-5)] {
            for k in 0..3 {
                let b_base = weno_smoothness_beta(k, base[0], base[1], base[2], base[3]);
                let b_shift = weno_smoothness_beta(
                    k,
                    offset + base[0],
                    offset + base[1],
                    offset + base[2],
                    offset + base[3],
                );
                let rel_err = (b_shift - b_base).abs() / b_base.abs().max(1.0e-30);
                assert!(
                    rel_err < tol,
                    "weno_smoothness_beta({k}, offset={offset}) lost precision: b_base={b_base}, b_shift={b_shift}, rel_err={rel_err}"
                );
            }
        }
    }
}

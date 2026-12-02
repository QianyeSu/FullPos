//! Vector & 2nd-order symmetric tensor rotation (`FPTENSOR`/`FPGEO`) and
//! regional meteorological map projection grids (`LambertConformal`, `Mercator`,
//! `PolarStereographic`, `RotatedLatLon`).
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/fullpos/fptensor.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpgeo.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpgeophy.F90`
//!
//! Spherical Earth geometry uses ECMWF `YOMCST::RA = 6_371_229.0 m` by default.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use fullpos_core::constants::{DEG2RAD, RA, RAD2DEG};
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::plan::should_parallelize;

const TWO_PI: f64 = 2.0 * PI;

#[inline]
fn wrap_lon_rad_pm_pi(lon: f64) -> f64 {
    let mut x = (lon + PI).rem_euclid(TWO_PI) - PI;
    if x <= -PI {
        x += TWO_PI;
    }
    x
}

#[inline]
fn wrap_lon_deg_0_360(lon_deg: f64) -> f64 {
    let mut x = lon_deg.rem_euclid(360.0);
    if x >= 360.0 || x == -0.0 {
        x = 0.0;
    }
    x
}

// ---------------------------------------------------------------------------
// 1. Vector & 2nd-Order Tensor Rotation + Map-Factor Scaling (FPTENSOR / FPGEO)
// ---------------------------------------------------------------------------

/// Rotate a 2D horizontal vector field `(u, v)` using OpenIFS `FPGEO` / `FPTENSOR`
/// rotation cosines `(cos_alpha, sin_alpha)` (`fpgeo.F90:115-116`).
///
/// Forward (`inverse = false`, geographic east/north -> target grid x/y):
/// ```text
/// u_rot =  u * cos_alpha + v * sin_alpha
/// v_rot = -u * sin_alpha + v * cos_alpha
/// ```
/// Inverse (`inverse = true`, target grid x/y -> geographic east/north):
/// ```text
/// u_geo =  u * cos_alpha - v * sin_alpha
/// v_geo =  u * sin_alpha + v * cos_alpha
/// ```
///
/// Preserves vector magnitude `u^2 + v^2` and supports native `f32`/`f64` with Rayon.
pub fn rotate_vector_field<T: FullposFloat>(
    u: &[T],
    v: &[T],
    cos_alpha: &[T],
    sin_alpha: &[T],
    inverse: bool,
) -> Result<(Vec<T>, Vec<T>)> {
    let n = u.len();
    if v.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("v length {n}"),
            format!("{}", v.len()),
        ));
    }
    let m = cos_alpha.len();
    if sin_alpha.len() != m {
        return Err(FullposError::dim_mismatch(
            format!("sin_alpha length {m}"),
            format!("{}", sin_alpha.len()),
        ));
    }
    if m == 0 && n > 0 {
        return Err(FullposError::InvalidArgument(
            "cos_alpha and sin_alpha must not be empty".to_string(),
        ));
    }
    if n > 0 && n % m != 0 {
        return Err(FullposError::dim_mismatch(
            format!("u/v length divisible by rotation grid size {m}"),
            format!("{n}"),
        ));
    }

    let sgn = if inverse { -1.0_f64 } else { 1.0_f64 };
    let mut u_out = vec![T::ZERO; n];
    let mut v_out = vec![T::ZERO; n];

    if n == 0 {
        return Ok((u_out, v_out));
    }

    let rotate_point = |i: usize| -> (T, T) {
        let k = if m == n { i } else { i % m };
        let ui = u[i].to_f64();
        let vi = v[i].to_f64();
        let c = cos_alpha[k].to_f64();
        let s = sgn * sin_alpha[k].to_f64();
        let ur = ui * c + vi * s;
        let vr = -ui * s + vi * c;
        (T::from_f64(ur), T::from_f64(vr))
    };

    if should_parallelize(n) {
        let u_ptr = u_out.as_mut_ptr() as usize;
        let v_ptr = v_out.as_mut_ptr() as usize;
        const CHUNK: usize = 4_096;
        let nchunks = n.div_ceil(CHUNK);
        (0..nchunks).into_par_iter().for_each(|ch| {
            let start = ch * CHUNK;
            let end = (start + CHUNK).min(n);
            for i in start..end {
                let (ur, vr) = rotate_point(i);
                // SAFETY: Each chunk `[start..end)` is disjoint.
                unsafe {
                    *(u_ptr as *mut T).add(i) = ur;
                    *(v_ptr as *mut T).add(i) = vr;
                }
            }
        });
    } else {
        for i in 0..n {
            let (ur, vr) = rotate_point(i);
            u_out[i] = ur;
            v_out[i] = vr;
        }
    }

    Ok((u_out, v_out))
}

/// Rotate a symmetric 2nd-order horizontal tensor field `T = [[t11, t12], [t12, t22]]`
/// under the exact orthogonal transformation `T' = R * T * R^T` consistent with
/// [`rotate_vector_field`], where `R = [[c, s], [-s, c]]` (`s` negated when `inverse = true`).
///
/// Formulas:
/// ```text
/// t11' = c^2 * t11 + 2 * c * s * t12 + s^2 * t22
/// t12' = (c^2 - s^2) * t12 + c * s * (t22 - t11)
/// t22' = s^2 * t11 - 2 * c * s * t12 + c^2 * t22
/// ```
///
/// Strictly preserves trace (`t11 + t22`), determinant (`t11 * t22 - t12^2`), Frobenius norm,
/// and rank-1 outer products `v * v^T`.
pub fn rotate_tensor_field<T: FullposFloat>(
    t11: &[T],
    t12: &[T],
    t22: &[T],
    cos_alpha: &[T],
    sin_alpha: &[T],
    inverse: bool,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    let n = t11.len();
    if t12.len() != n || t22.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("t11/t12/t22 all length {n}"),
            format!("t12={}, t22={}", t12.len(), t22.len()),
        ));
    }
    let m = cos_alpha.len();
    if sin_alpha.len() != m {
        return Err(FullposError::dim_mismatch(
            format!("sin_alpha length {m}"),
            format!("{}", sin_alpha.len()),
        ));
    }
    if m == 0 && n > 0 {
        return Err(FullposError::InvalidArgument(
            "cos_alpha and sin_alpha must not be empty".to_string(),
        ));
    }
    if n > 0 && n % m != 0 {
        return Err(FullposError::dim_mismatch(
            format!("tensor length divisible by rotation grid size {m}"),
            format!("{n}"),
        ));
    }

    let sgn = if inverse { -1.0_f64 } else { 1.0_f64 };
    let mut o11 = vec![T::ZERO; n];
    let mut o12 = vec![T::ZERO; n];
    let mut o22 = vec![T::ZERO; n];

    if n == 0 {
        return Ok((o11, o12, o22));
    }

    let rotate_point = |i: usize| -> (T, T, T) {
        let k = if m == n { i } else { i % m };
        let a11 = t11[i].to_f64();
        let a12 = t12[i].to_f64();
        let a22 = t22[i].to_f64();
        let c = cos_alpha[k].to_f64();
        let s = sgn * sin_alpha[k].to_f64();
        let c2 = c * c;
        let s2 = s * s;
        let cs = c * s;
        let r11 = c2 * a11 + 2.0 * cs * a12 + s2 * a22;
        let r12 = (c2 - s2) * a12 + cs * (a22 - a11);
        let r22 = s2 * a11 - 2.0 * cs * a12 + c2 * a22;
        (T::from_f64(r11), T::from_f64(r12), T::from_f64(r22))
    };

    if should_parallelize(n) {
        let p11 = o11.as_mut_ptr() as usize;
        let p12 = o12.as_mut_ptr() as usize;
        let p22 = o22.as_mut_ptr() as usize;
        const CHUNK: usize = 4_096;
        let nchunks = n.div_ceil(CHUNK);
        (0..nchunks).into_par_iter().for_each(|ch| {
            let start = ch * CHUNK;
            let end = (start + CHUNK).min(n);
            for i in start..end {
                let (r11, r12, r22) = rotate_point(i);
                // SAFETY: Each chunk `[start..end)` is disjoint.
                unsafe {
                    *(p11 as *mut T).add(i) = r11;
                    *(p12 as *mut T).add(i) = r12;
                    *(p22 as *mut T).add(i) = r22;
                }
            }
        });
    } else {
        for i in 0..n {
            let (r11, r12, r22) = rotate_point(i);
            o11[i] = r11;
            o12[i] = r12;
            o22[i] = r22;
        }
    }

    Ok((o11, o12, o22))
}

/// Scale a tensor/derivative field by powers of the map scale factor `PGM^order` and return
/// the OpenIFS `FPTENSOR` across-pole parity (`-1.0` for `order == 1`, `+1.0` otherwise)
/// matching `extern/fullpos/upstream/arpifs/fullpos/fptensor.F90:92-119`.
pub fn scale_tensor_by_map_factor<T: FullposFloat>(
    values: &[T],
    map_factor: &[T],
    order: u32,
) -> Result<(Vec<T>, f64)> {
    let n = values.len();
    let m = map_factor.len();
    if m == 0 && n > 0 {
        return Err(FullposError::InvalidArgument(
            "map_factor must not be empty".to_string(),
        ));
    }
    if n > 0 && n % m != 0 {
        return Err(FullposError::dim_mismatch(
            format!("values length divisible by map_factor length {m}"),
            format!("{n}"),
        ));
    }
    let parity = if order == 1 { -1.0 } else { 1.0 };
    if order == 0 || n == 0 {
        return Ok((values.to_vec(), parity));
    }

    let mut out = vec![T::ZERO; n];
    let scale_at = |i: usize| -> T {
        let gm = map_factor[if m == n { i } else { i % m }].to_f64();
        let factor = match order {
            1 => gm,
            2 => gm * gm,
            k => gm.powi(k as i32),
        };
        T::from_f64(values[i].to_f64() * factor)
    };

    if should_parallelize(n) {
        out.par_iter_mut()
            .enumerate()
            .for_each(|(i, dst)| *dst = scale_at(i));
    } else {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = scale_at(i);
        }
    }
    Ok((out, parity))
}

// ---------------------------------------------------------------------------
// 2. Regional Projection Grid Specifications (Lambert / Mercator / Polar / Rotated LL)
// ---------------------------------------------------------------------------

/// Specification for regional meteorological projection grids supported by FULLPOS.
#[derive(Debug, Clone, PartialEq)]
pub enum ProjectionSpec {
    /// Spherical Lambert Conformal Conic projection (tangent or two-standard-parallel secant).
    LambertConformal {
        lat1_deg: f64,
        lat2_deg: f64,
        lat0_deg: f64,
        lon0_deg: f64,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
        earth_radius: f64,
    },
    /// Spherical Mercator projection with optional true-scale latitude `lat_ts_deg`.
    Mercator {
        lat_ts_deg: f64,
        lat0_deg: f64,
        lon0_deg: f64,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
        earth_radius: f64,
    },
    /// Spherical Polar Stereographic projection (North or South Pole).
    PolarStereographic {
        north_pole: bool,
        lat_ts_deg: f64,
        lon0_deg: f64,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
        earth_radius: f64,
    },
    /// WMO GRIB2 / COSMO / HARMONIE Rotated Latitude-Longitude sphere.
    RotatedLatLon {
        south_pole_lat_deg: f64,
        south_pole_lon_deg: f64,
        angle_of_rotation_deg: f64,
        rlat_start_deg: f64,
        rlon_start_deg: f64,
        dlat_deg: f64,
        dlon_deg: f64,
        nx: usize,
        ny: usize,
    },
}

/// Evaluated 2D `(ny, nx)` geographic coordinates, meridian rotation cosines, and map scale factors.
#[derive(Debug, Clone)]
pub struct ProjectedGridGeometry {
    pub ny: usize,
    pub nx: usize,
    /// Geographic latitude [deg] in `[-90, 90]`, row-major `(ny, nx)`.
    pub lats_deg: Vec<f64>,
    /// Geographic longitude [deg] in `[0, 360)`, row-major `(ny, nx)`.
    pub lons_deg: Vec<f64>,
    /// Local rotation cosine (`cos(alpha)`) mapping geographic `(u, v)` to grid `(u_grid, v_grid)`.
    pub cos_alpha: Vec<f64>,
    /// Local rotation sine (`sin(alpha)`) mapping geographic `(u, v)` to grid `(u_grid, v_grid)`.
    pub sin_alpha: Vec<f64>,
    /// Conformal map scale factor `m` (`1.0` at standard parallel(s) / everywhere on sphere).
    pub map_factor: Vec<f64>,
}

/// Precomputed constants for fast projection evaluation.
enum PreparedProjection {
    Lambert {
        n: f64,
        f_scale: f64,
        rho0: f64,
        lon0_rad: f64,
        r: f64,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
    },
    Mercator {
        rk0: f64,
        k0: f64,
        y_off: f64,
        lon0_rad: f64,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
    },
    Polar {
        hemi: f64,
        two_r_k0: f64,
        two_k0: f64,
        lon0_rad: f64,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
    },
    Rotated {
        /// Exact 3x3 orthogonal matrix `Q` mapping rotated-frame unit vectors to geographic frame.
        q: [[f64; 3]; 3],
        rlat_start_deg: f64,
        rlon_start_deg: f64,
        dlat_deg: f64,
        dlon_deg: f64,
        nx: usize,
        ny: usize,
    },
}

fn matmul3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
fn matvec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn matvec3_t(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

impl ProjectionSpec {
    /// Default Earth radius matching OpenIFS `YOMCST::RA` [m].
    pub const DEFAULT_EARTH_RADIUS: f64 = RA;

    fn prepare(&self) -> Result<PreparedProjection> {
        match *self {
            Self::LambertConformal {
                lat1_deg,
                lat2_deg,
                lat0_deg,
                lon0_deg,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                earth_radius,
            } => {
                if nx == 0 || ny == 0 {
                    return Err(FullposError::InvalidGrid(
                        "projection grid nx and ny must be positive".to_string(),
                    ));
                }
                if !earth_radius.is_finite() || earth_radius <= 0.0 {
                    return Err(FullposError::InvalidArgument(
                        "earth_radius must be positive and finite".to_string(),
                    ));
                }
                if !(lat1_deg.abs() < 90.0 && lat2_deg.abs() < 90.0 && lat0_deg.abs() < 90.0) {
                    return Err(FullposError::InvalidArgument(
                        "Lambert Conformal latitudes lat1, lat2, lat0 must lie strictly in (-90, 90)"
                            .to_string(),
                    ));
                }
                let phi1 = lat1_deg * DEG2RAD;
                let phi2 = lat2_deg * DEG2RAD;
                let phi0 = lat0_deg * DEG2RAD;
                let lon0_rad = lon0_deg * DEG2RAD;

                let n = if (phi1 - phi2).abs() < 1.0e-10 {
                    phi1.sin()
                } else {
                    let num = (phi1.cos() / phi2.cos()).ln();
                    let den =
                        ((FRAC_PI_4 + 0.5 * phi2).tan() / (FRAC_PI_4 + 0.5 * phi1).tan()).ln();
                    num / den
                };
                if !n.is_finite() || n.abs() < 1.0e-10 {
                    return Err(FullposError::InvalidArgument(
                        "Lambert Conformal standard parallels produce degenerate cone constant n == 0 (use Mercator instead)"
                            .to_string(),
                    ));
                }
                let t1 = (FRAC_PI_4 + 0.5 * phi1).tan();
                let t0 = (FRAC_PI_4 + 0.5 * phi0).tan();
                let f_scale = phi1.cos() * t1.powf(n) / n;
                let rho0 = earth_radius * f_scale / t0.powf(n);

                Ok(PreparedProjection::Lambert {
                    n,
                    f_scale,
                    rho0,
                    lon0_rad,
                    r: earth_radius,
                    nx,
                    ny,
                    dx,
                    dy,
                    x0,
                    y0,
                })
            }
            Self::Mercator {
                lat_ts_deg,
                lat0_deg,
                lon0_deg,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                earth_radius,
            } => {
                if nx == 0 || ny == 0 {
                    return Err(FullposError::InvalidGrid(
                        "projection grid nx and ny must be positive".to_string(),
                    ));
                }
                if !earth_radius.is_finite() || earth_radius <= 0.0 {
                    return Err(FullposError::InvalidArgument(
                        "earth_radius must be positive and finite".to_string(),
                    ));
                }
                if !(lat_ts_deg.abs() < 89.999 && lat0_deg.abs() < 89.999) {
                    return Err(FullposError::InvalidArgument(
                        "Mercator lat_ts and lat0 must lie strictly in (-89.999, 89.999)"
                            .to_string(),
                    ));
                }
                let k0 = (lat_ts_deg * DEG2RAD).cos();
                let rk0 = earth_radius * k0;
                let y_off = rk0 * (FRAC_PI_4 + 0.5 * lat0_deg * DEG2RAD).tan().ln();
                Ok(PreparedProjection::Mercator {
                    rk0,
                    k0,
                    y_off,
                    lon0_rad: lon0_deg * DEG2RAD,
                    nx,
                    ny,
                    dx,
                    dy,
                    x0,
                    y0,
                })
            }
            Self::PolarStereographic {
                north_pole,
                lat_ts_deg,
                lon0_deg,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                earth_radius,
            } => {
                if nx == 0 || ny == 0 {
                    return Err(FullposError::InvalidGrid(
                        "projection grid nx and ny must be positive".to_string(),
                    ));
                }
                if !earth_radius.is_finite() || earth_radius <= 0.0 {
                    return Err(FullposError::InvalidArgument(
                        "earth_radius must be positive and finite".to_string(),
                    ));
                }
                let hemi = if north_pole { 1.0 } else { -1.0 };
                let sin_ts = (lat_ts_deg * DEG2RAD).sin();
                let two_k0 = 1.0 + hemi * sin_ts;
                if two_k0 <= 1.0e-8 {
                    return Err(FullposError::InvalidArgument(format!(
                        "PolarStereographic lat_ts={lat_ts_deg} is incompatible with north_pole={north_pole}"
                    )));
                }
                Ok(PreparedProjection::Polar {
                    hemi,
                    two_r_k0: earth_radius * two_k0,
                    two_k0,
                    lon0_rad: lon0_deg * DEG2RAD,
                    nx,
                    ny,
                    dx,
                    dy,
                    x0,
                    y0,
                })
            }
            Self::RotatedLatLon {
                south_pole_lat_deg,
                south_pole_lon_deg,
                angle_of_rotation_deg,
                rlat_start_deg,
                rlon_start_deg,
                dlat_deg,
                dlon_deg,
                nx,
                ny,
            } => {
                if nx == 0 || ny == 0 {
                    return Err(FullposError::InvalidGrid(
                        "projection grid nx and ny must be positive".to_string(),
                    ));
                }
                if !(-90.0..=90.0).contains(&south_pole_lat_deg) {
                    return Err(FullposError::InvalidArgument(
                        "south_pole_lat_deg must lie in [-90, 90]".to_string(),
                    ));
                }
                let beta = FRAC_PI_2 + south_pole_lat_deg * DEG2RAD;
                let lp = south_pole_lon_deg * DEG2RAD;
                let gr = angle_of_rotation_deg * DEG2RAD;

                // Q = R_z(lp) * R_y(-beta) * R_z(gr)
                // Check: maps rotated south pole (0, 0, -1) -> (cos(phi_p)*cos(lp), cos(phi_p)*sin(lp), sin(phi_p))
                // and for unrotated (phi_p = -90, lp = 0, gr = 0) reduces identically to I_3.
                let (slp, clp) = lp.sin_cos();
                let (sb, cb) = (-beta).sin_cos();
                let (sg, cg) = gr.sin_cos();

                let rz_lp = [[clp, -slp, 0.0], [slp, clp, 0.0], [0.0, 0.0, 1.0]];
                let ry_nb = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
                let rz_gr = [[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]];
                let q = matmul3(matmul3(rz_lp, ry_nb), rz_gr);

                Ok(PreparedProjection::Rotated {
                    q,
                    rlat_start_deg,
                    rlon_start_deg,
                    dlat_deg,
                    dlon_deg,
                    nx,
                    ny,
                })
            }
        }
    }

    /// Evaluate the full 2D `(ny, nx)` geographic coordinates, rotation cosines `(cos_alpha, sin_alpha)`,
    /// and conformal map scale factor for this regional projection grid.
    pub fn grid_latlon_and_rotation(&self) -> Result<ProjectedGridGeometry> {
        let prep = self.prepare()?;
        let (ny, nx) = prep.dims();
        let total = ny * nx;

        let mut lats_deg = vec![0.0_f64; total];
        let mut lons_deg = vec![0.0_f64; total];
        let mut cos_alpha = vec![1.0_f64; total];
        let mut sin_alpha = vec![0.0_f64; total];
        let mut map_factor = vec![1.0_f64; total];

        let eval_cell = |idx: usize| -> (f64, f64, f64, f64, f64) {
            let iy = idx / nx;
            let ix = idx % nx;
            let (x, y) = prep.grid_xy(ix, iy);
            prep.inverse_with_rotation(x, y)
        };

        if should_parallelize(total) {
            let p_lat = lats_deg.as_mut_ptr() as usize;
            let p_lon = lons_deg.as_mut_ptr() as usize;
            let p_c = cos_alpha.as_mut_ptr() as usize;
            let p_s = sin_alpha.as_mut_ptr() as usize;
            let p_m = map_factor.as_mut_ptr() as usize;
            const CHUNK: usize = 4_096;
            let nchunks = total.div_ceil(CHUNK);
            (0..nchunks).into_par_iter().for_each(|ch| {
                let start = ch * CHUNK;
                let end = (start + CHUNK).min(total);
                for idx in start..end {
                    let (lat, lon, ca, sa, mf) = eval_cell(idx);
                    // SAFETY: Chunks `[start..end)` are pairwise disjoint.
                    unsafe {
                        *(p_lat as *mut f64).add(idx) = lat;
                        *(p_lon as *mut f64).add(idx) = lon;
                        *(p_c as *mut f64).add(idx) = ca;
                        *(p_s as *mut f64).add(idx) = sa;
                        *(p_m as *mut f64).add(idx) = mf;
                    }
                }
            });
        } else {
            for idx in 0..total {
                let (lat, lon, ca, sa, mf) = eval_cell(idx);
                lats_deg[idx] = lat;
                lons_deg[idx] = lon;
                cos_alpha[idx] = ca;
                sin_alpha[idx] = sa;
                map_factor[idx] = mf;
            }
        }

        Ok(ProjectedGridGeometry {
            ny,
            nx,
            lats_deg,
            lons_deg,
            cos_alpha,
            sin_alpha,
            map_factor,
        })
    }

    /// Forward spherical-to-projection coordinate mapping `(lats_deg, lons_deg) -> (x, y)`.
    ///
    /// For `LambertConformal`, `Mercator`, and `PolarStereographic`, `(x, y)` are projected
    /// Cartesian meters. For `RotatedLatLon`, `(x, y)` are `(rlon_deg, rlat_deg)` in degrees.
    pub fn forward(&self, lats_deg: &[f64], lons_deg: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let n = lats_deg.len();
        if lons_deg.len() != n {
            return Err(FullposError::dim_mismatch(
                format!("lons_deg length {n}"),
                format!("{}", lons_deg.len()),
            ));
        }
        let prep = self.prepare()?;
        let mut xs = vec![0.0_f64; n];
        let mut ys = vec![0.0_f64; n];

        if should_parallelize(n) {
            let px = xs.as_mut_ptr() as usize;
            let py = ys.as_mut_ptr() as usize;
            const CHUNK: usize = 4_096;
            let nchunks = n.div_ceil(CHUNK);
            (0..nchunks).into_par_iter().for_each(|ch| {
                let start = ch * CHUNK;
                let end = (start + CHUNK).min(n);
                for i in start..end {
                    let (x, y) = prep.forward_point(lats_deg[i], lons_deg[i]);
                    // SAFETY: Chunks `[start..end)` are pairwise disjoint.
                    unsafe {
                        *(px as *mut f64).add(i) = x;
                        *(py as *mut f64).add(i) = y;
                    }
                }
            });
        } else {
            for i in 0..n {
                let (x, y) = prep.forward_point(lats_deg[i], lons_deg[i]);
                xs[i] = x;
                ys[i] = y;
            }
        }
        Ok((xs, ys))
    }

    /// Inverse projection-to-spherical coordinate mapping `(x, y) -> (lats_deg, lons_deg)`.
    pub fn inverse(&self, xs: &[f64], ys: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let n = xs.len();
        if ys.len() != n {
            return Err(FullposError::dim_mismatch(
                format!("ys length {n}"),
                format!("{}", ys.len()),
            ));
        }
        let prep = self.prepare()?;
        let mut lats = vec![0.0_f64; n];
        let mut lons = vec![0.0_f64; n];
        for i in 0..n {
            let (lat, lon, _, _, _) = prep.inverse_with_rotation(xs[i], ys[i]);
            lats[i] = lat;
            lons[i] = lon;
        }
        Ok((lats, lons))
    }
}

impl PreparedProjection {
    #[inline]
    fn dims(&self) -> (usize, usize) {
        match *self {
            Self::Lambert { ny, nx, .. }
            | Self::Mercator { ny, nx, .. }
            | Self::Polar { ny, nx, .. }
            | Self::Rotated { ny, nx, .. } => (ny, nx),
        }
    }

    #[inline]
    fn grid_xy(&self, ix: usize, iy: usize) -> (f64, f64) {
        match *self {
            Self::Lambert { x0, y0, dx, dy, .. }
            | Self::Mercator { x0, y0, dx, dy, .. }
            | Self::Polar { x0, y0, dx, dy, .. } => (x0 + (ix as f64) * dx, y0 + (iy as f64) * dy),
            Self::Rotated {
                rlon_start_deg,
                rlat_start_deg,
                dlon_deg,
                dlat_deg,
                ..
            } => (
                rlon_start_deg + (ix as f64) * dlon_deg,
                rlat_start_deg + (iy as f64) * dlat_deg,
            ),
        }
    }

    #[inline]
    fn forward_point(&self, lat_deg: f64, lon_deg: f64) -> (f64, f64) {
        let phi = lat_deg * DEG2RAD;
        let lam = lon_deg * DEG2RAD;
        match *self {
            Self::Lambert {
                n,
                f_scale,
                rho0,
                lon0_rad,
                r,
                ..
            } => {
                let dlam = wrap_lon_rad_pm_pi(lam - lon0_rad);
                let theta = n * dlam;
                let t = (FRAC_PI_4 + 0.5 * phi).tan();
                let rho = if t <= 1.0e-15 {
                    0.0
                } else {
                    r * f_scale / t.powf(n)
                };
                let (st, ct) = theta.sin_cos();
                (rho * st, rho0 - rho * ct)
            }
            Self::Mercator {
                rk0,
                y_off,
                lon0_rad,
                ..
            } => {
                let dlam = wrap_lon_rad_pm_pi(lam - lon0_rad);
                let x = rk0 * dlam;
                let y = rk0 * (FRAC_PI_4 + 0.5 * phi).tan().ln() - y_off;
                (x, y)
            }
            Self::Polar {
                hemi,
                two_r_k0,
                lon0_rad,
                ..
            } => {
                let dlam = wrap_lon_rad_pm_pi(lam - lon0_rad);
                let rho = two_r_k0 * (FRAC_PI_4 - 0.5 * hemi * phi).tan();
                let (sd, cd) = dlam.sin_cos();
                (rho * sd, -hemi * rho * cd)
            }
            Self::Rotated { q, .. } => {
                let (sp, cp) = phi.sin_cos();
                let (sl, cl) = lam.sin_cos();
                let rg = [cp * cl, cp * sl, sp];
                let rr = matvec3_t(&q, rg);
                let rlat_deg = rr[2].clamp(-1.0, 1.0).asin() * RAD2DEG;
                let rlon_deg = rr[1].atan2(rr[0]) * RAD2DEG;
                (rlon_deg, rlat_deg)
            }
        }
    }

    #[inline]
    fn inverse_with_rotation(&self, x: f64, y: f64) -> (f64, f64, f64, f64, f64) {
        match *self {
            Self::Lambert {
                n,
                f_scale,
                rho0,
                lon0_rad,
                r,
                ..
            } => {
                let yp = rho0 - y;
                let sgn = if n >= 0.0 { 1.0 } else { -1.0 };
                let rho_abs = x.hypot(yp);
                if rho_abs < 1.0e-12 {
                    let lat_deg = sgn * 90.0;
                    let lon_deg = wrap_lon_deg_0_360(lon0_rad * RAD2DEG);
                    return (lat_deg, lon_deg, 1.0, 0.0, 1.0);
                }
                let rho = sgn * rho_abs;
                let theta = (sgn * x).atan2(sgn * yp);
                let phi = 2.0 * (r * f_scale / rho).powf(1.0 / n).atan() - FRAC_PI_2;
                let lam = lon0_rad + theta / n;
                let (st, ct) = theta.sin_cos();
                let cos_phi = phi.cos().max(1.0e-12);
                let mf = (n * rho) / (r * cos_phi);
                // cos_alpha = cos(theta), sin_alpha = -sin(theta)
                (
                    phi * RAD2DEG,
                    wrap_lon_deg_0_360(lam * RAD2DEG),
                    ct,
                    -st,
                    mf,
                )
            }
            Self::Mercator {
                rk0,
                k0,
                y_off,
                lon0_rad,
                ..
            } => {
                let lam = lon0_rad + x / rk0;
                let phi = 2.0 * ((y + y_off) / rk0).exp().atan() - FRAC_PI_2;
                let mf = k0 / phi.cos().max(1.0e-12);
                (
                    phi * RAD2DEG,
                    wrap_lon_deg_0_360(lam * RAD2DEG),
                    1.0,
                    0.0,
                    mf,
                )
            }
            Self::Polar {
                hemi,
                two_r_k0,
                two_k0,
                lon0_rad,
                ..
            } => {
                let rho = x.hypot(y);
                let phi = hemi * (FRAC_PI_2 - 2.0 * (rho / two_r_k0).atan());
                let dlam = if rho < 1.0e-12 {
                    0.0
                } else {
                    x.atan2(-hemi * y)
                };
                let lam = lon0_rad + dlam;
                let theta = hemi * dlam;
                let (st, ct) = theta.sin_cos();
                let mf = two_k0 / (1.0 + hemi * phi.sin()).max(1.0e-12);
                (
                    phi * RAD2DEG,
                    wrap_lon_deg_0_360(lam * RAD2DEG),
                    ct,
                    -st,
                    mf,
                )
            }
            Self::Rotated { q, .. } => {
                let rlon = x * DEG2RAD;
                let rlat = y * DEG2RAD;
                let (srp, crp) = rlat.sin_cos();
                let (srl, crl) = rlon.sin_cos();
                let rr = [crp * crl, crp * srl, srp];
                let rg = matvec3(&q, rr);
                let phi = rg[2].clamp(-1.0, 1.0).asin();
                let lam = rg[1].atan2(rg[0]);

                // Rotated-grid east unit vector in geographic Cartesian coordinates
                let e_x_rot = [-srl, crl, 0.0];
                let e_x_geo = matvec3(&q, e_x_rot);

                // Geographic local east & north basis vectors
                let (sp, cp) = phi.sin_cos();
                let (sl, cl) = lam.sin_cos();
                let (ca, sa) = if cp < 1.0e-12 {
                    (1.0, 0.0)
                } else {
                    let e_lon = [-sl, cl, 0.0];
                    let e_lat = [-sp * cl, -sp * sl, cp];
                    let c = e_x_geo[0] * e_lon[0] + e_x_geo[1] * e_lon[1] + e_x_geo[2] * e_lon[2];
                    let s = e_x_geo[0] * e_lat[0] + e_x_geo[1] * e_lat[1] + e_x_geo[2] * e_lat[2];
                    let norm = c.hypot(s).max(1.0e-15);
                    (c / norm, s / norm)
                };

                (
                    phi * RAD2DEG,
                    wrap_lon_deg_0_360(lam * RAD2DEG),
                    ca,
                    sa,
                    1.0,
                )
            }
        }
    }
}

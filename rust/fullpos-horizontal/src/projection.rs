//! Vector & 2nd-order symmetric tensor rotation (`FPTENSOR`/`FPGEO`) and
//! regional meteorological map projection grids (`LambertConformal`, `Mercator`,
//! `PolarStereographic`, `RotatedLatLon`, `Laea`, `SpaceView`).
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/fullpos/fptensor.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpgeo.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpgeophy.F90`
//!
//! Spherical Earth geometry uses ECMWF `YOMCST::RA = 6_371_229.0 m` by default.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use fullpos_core::constants::{DEG2RAD, RA, RAD2DEG};
use fullpos_core::streaming::{
    par_chunks_mut, par_chunks_mut_2, par_chunks_mut_3, par_for_each_vec,
};
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::plan::should_parallelize;
use crate::spatial::{wrap_lon_deg_0_360, wrap_lon_rad_pm_pi};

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
    if n > 0 && !n.is_multiple_of(m) {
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
        const CHUNK: usize = 4_096;
        par_chunks_mut_2(&mut u_out, &mut v_out, CHUNK, true, |start, u_c, v_c| {
            for lj in 0..u_c.len() {
                let (ur, vr) = rotate_point(start + lj);
                u_c[lj] = ur;
                v_c[lj] = vr;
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
    if n > 0 && !n.is_multiple_of(m) {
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
        const CHUNK: usize = 4_096;
        par_chunks_mut_3(
            &mut o11,
            &mut o12,
            &mut o22,
            CHUNK,
            true,
            |start, c11, c12, c22| {
                for lj in 0..c11.len() {
                    let (r11, r12, r22) = rotate_point(start + lj);
                    c11[lj] = r11;
                    c12[lj] = r12;
                    c22[lj] = r22;
                }
            },
        );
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
    if n > 0 && !n.is_multiple_of(m) {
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
        par_chunks_mut(&mut out, 4_096, true, |start, chunk| {
            for (k, dst) in chunk.iter_mut().enumerate() {
                *dst = scale_at(start + k);
            }
        });
    } else {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = scale_at(i);
        }
    }
    Ok((out, parity))
}

// ---------------------------------------------------------------------------
// 2. Regional Projection Grid Specifications (Lambert / Mercator / Polar / Rotated LL / LAEA / SpaceView)
// ---------------------------------------------------------------------------

/// Geostationary scanning gimbal sweep axis (`CF-1.8` `sweep_angle_axis`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceViewSweep {
    /// Outer gimbal along X (E/W), inner along Y (N/S) — GOES-R ABI convention.
    X,
    /// Outer gimbal along Y (N/S), inner along X (E/W) — Meteosat SEVIRI / Himawari AHI / CGMS convention.
    Y,
}

/// Validate WMO GRIB2 southern-pole parameters for Lambert Conformal grids.
///
/// Mirrors `MIR 2.0.0` (`479313cb`): rotated Lambert is unsupported; only unrotated
/// south poles `(-90, 0)` or `(0, 0)` (modulo `360°` longitude) are permitted.
#[inline(never)]
pub fn validate_unrotated_lambert_south_pole(
    south_pole_lat_deg: f64,
    south_pole_lon_deg: f64,
) -> Result<()> {
    if !south_pole_lat_deg.is_finite() || !south_pole_lon_deg.is_finite() {
        return Err(FullposError::InvalidArgument(
            "Lambert: southern pole coordinates must be finite".to_string(),
        ));
    }
    let lon_rem = south_pole_lon_deg.rem_euclid(360.0);
    let lon_zero = lon_rem.min(360.0 - lon_rem) <= 1.0e-9;
    let lat_ok = (south_pole_lat_deg + 90.0).abs() <= 1.0e-9 || south_pole_lat_deg.abs() <= 1.0e-9;
    if !lon_zero || !lat_ok {
        return Err(FullposError::InvalidArgument(
            "Lambert: rotation (southern pole other than [-90, 0] or [0, 0]) is not supported"
                .to_string(),
        ));
    }
    Ok(())
}

/// Specification for regional meteorological projection grids supported by FULLPOS.
#[derive(Debug, Clone, PartialEq)]
pub enum ProjectionSpec {
    /// Spherical or ellipsoidal Lambert Conformal Conic projection (tangent or two-standard-parallel secant).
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
        semi_major_axis: f64,
        semi_minor_axis: f64,
    },
    /// Spherical or ellipsoidal Mercator projection with optional true-scale latitude `lat_ts_deg`.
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
        semi_major_axis: f64,
        semi_minor_axis: f64,
    },
    /// Spherical or ellipsoidal Polar Stereographic projection (North or South Pole).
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
        semi_major_axis: f64,
        semi_minor_axis: f64,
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
    /// Spherical or ellipsoidal Lambert Azimuthal Equal-Area projection (GRIB2 GDT 3.140 / Snyder 1987).
    Laea {
        lat0_deg: f64,
        lon0_deg: f64,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
        semi_major_axis: f64,
        semi_minor_axis: f64,
    },
    /// Geostationary Satellite View projection (WMO GRIB2 GDT 3.90 / CGMS / CF-1.8 `geostationary`).
    SpaceView {
        sat_lon_deg: f64,
        sat_lat_deg: f64,
        altitude: f64,
        sweep_axis: SpaceViewSweep,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
        semi_major_axis: f64,
        semi_minor_axis: f64,
    },
    /// Spherical or ellipsoidal Transverse Mercator projection (WMO GRIB2 GDT 3.12 / Karney 2011).
    TransverseMercator {
        lat0_deg: f64,
        lon0_deg: f64,
        k0: f64,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
        semi_major_axis: f64,
        semi_minor_axis: f64,
    },
    /// Spherical or ellipsoidal Albers Equal-Area Conic projection (WMO GRIB2 GDT 3.31 / Snyder 1987).
    Albers {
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
        semi_major_axis: f64,
        semi_minor_axis: f64,
    },
}

/// Evaluated 2D `(ny, nx)` geographic coordinates, meridian rotation cosines, and map scale factors.
#[derive(Debug, Clone)]
pub struct ProjectedGridGeometry {
    pub ny: usize,
    pub nx: usize,
    /// Geographic latitude \[deg\] in `[-90, 90]`, row-major `(ny, nx)`.
    pub lats_deg: Vec<f64>,
    /// Geographic longitude \[deg\] in `[0, 360)`, row-major `(ny, nx)`.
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
        af_scale: f64,
        inv_af_scale: f64,
        inv_n: f64,
        rho0: f64,
        lon0_rad: f64,
        a: f64,
        e: f64,
        e2: f64,
        conformal_coeffs: [f64; 6],
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
    },
    Mercator {
        ak0: f64,
        k0: f64,
        y_off: f64,
        lon0_rad: f64,
        e: f64,
        e2: f64,
        conformal_coeffs: [f64; 6],
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
    },
    Polar {
        hemi: f64,
        a: f64,
        e: f64,
        e2: f64,
        rho_scale: f64,
        k0_pole: f64,
        lon0_rad: f64,
        conformal_coeffs: [f64; 6],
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
    Laea {
        lon0_rad: f64,
        a: f64,
        e2: f64,
        e: f64,
        qp: f64,
        rq: f64,
        sin_b1: f64,
        cos_b1: f64,
        d_param: f64,
        polar_hemi: i8,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
    },
    SpaceView {
        a: f64,
        e2: f64,
        gamma: f64,
        altitude: f64,
        sat_pos: [f64; 3],
        u_sub: [f64; 3],
        e_east: [f64; 3],
        e_north: [f64; 3],
        sweep_axis: SpaceViewSweep,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
    },
    TransverseMercator {
        lon0_rad: f64,
        k0: f64,
        a: f64,
        e: f64,
        e2: f64,
        k_a: f64,
        y_0: f64,
        alpha: [f64; 6],
        beta: [f64; 6],
        conformal_coeffs: [f64; 6],
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
    },
    Albers {
        lon0_rad: f64,
        a: f64,
        e: f64,
        e2: f64,
        n: f64,
        c_param: f64,
        rho0_a: f64,
        qp: f64,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        x0: f64,
        y0: f64,
    },
}

#[inline]
fn conformal_m(phi: f64, e2: f64) -> f64 {
    if e2 == 0.0 {
        return phi.cos();
    }
    let (sp, cp) = phi.sin_cos();
    cp / (1.0 - e2 * sp * sp).sqrt()
}

#[inline]
fn conformal_t(phi: f64, e: f64) -> f64 {
    let t = (FRAC_PI_4 - 0.5 * phi).tan();
    if e < 1.0e-12 {
        return t;
    }
    let es = e * phi.sin();
    t / ((1.0 - es) / (1.0 + es)).powf(0.5 * e)
}

#[inline]
fn isometric_psi(phi: f64, e: f64) -> f64 {
    let psi_sph = (FRAC_PI_4 + 0.5 * phi).tan().ln();
    if e < 1.0e-12 {
        return psi_sph;
    }
    psi_sph - e * (e * phi.sin()).atanh()
}

#[inline]
fn figure_eccentricity_and_conformal_coeffs(a: f64, b: f64) -> (f64, f64, [f64; 6]) {
    let ratio = b / a;
    let e2 = (1.0 - ratio * ratio).max(0.0);
    let e = e2.sqrt();
    if e < 1.0e-12 {
        return (0.0, 0.0, [0.0; 6]);
    }
    let n_flat = (a - b) / (a + b);
    (e, e2, conformal_to_geodetic_coeffs(n_flat))
}

#[inline]
fn karney_taup(phi: f64, e: f64) -> f64 {
    let (sp, cp) = phi.sin_cos();
    if cp.abs() < 1.0e-15 {
        return sp.signum() * 1.0e16;
    }
    let tau = sp / cp;
    if e < 1.0e-12 {
        return tau;
    }
    let tau1 = 1.0_f64.hypot(tau);
    let sig = (e * (e * sp).atanh()).sinh();
    1.0_f64.hypot(sig) * tau - sig * tau1
}

#[inline]
fn clenshaw_sin2(x_rad: f64, coeffs: &[f64]) -> f64 {
    let (s2, c2) = (2.0 * x_rad).sin_cos();
    let w = 2.0 * c2;
    let (mut b1, mut b2) = (0.0_f64, 0.0_f64);
    for &c in coeffs.iter().rev() {
        let b0 = c + w * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    x_rad + b1 * s2
}

#[inline]
fn conformal_to_geodetic_coeffs(n: f64) -> [f64; 6] {
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n2 * n2;
    let n5 = n4 * n;
    let n6 = n3 * n3;
    [
        2.0 * n - (2.0 / 3.0) * n2 - 2.0 * n3 + (116.0 / 45.0) * n4 + (26.0 / 45.0) * n5
            - (2854.0 / 675.0) * n6,
        (7.0 / 3.0) * n2 - (8.0 / 5.0) * n3 - (227.0 / 45.0) * n4
            + (2704.0 / 315.0) * n5
            + (2323.0 / 945.0) * n6,
        (56.0 / 15.0) * n3 - (136.0 / 35.0) * n4 - (1262.0 / 105.0) * n5 + (73814.0 / 2835.0) * n6,
        (4279.0 / 630.0) * n4 - (332.0 / 35.0) * n5 - (399_572.0 / 14_175.0) * n6,
        (4174.0 / 315.0) * n5 - (144_838.0 / 6237.0) * n6,
        (601_676.0 / 22_275.0) * n6,
    ]
}

#[inline]
fn conformal_chi_to_phi(chi: f64, e: f64, e2: f64, precomputed_coeffs: Option<&[f64; 6]>) -> f64 {
    if e < 1.0e-12 {
        return chi;
    }
    if e2 < 0.05 {
        let owned;
        let coeffs = match precomputed_coeffs {
            Some(c) => c,
            None => {
                let s = (1.0 - e2).sqrt();
                let n = e2 / ((1.0 + s) * (1.0 + s));
                owned = conformal_to_geodetic_coeffs(n);
                &owned
            }
        };
        return clenshaw_sin2(chi, coeffs);
    }
    // Newton fallback for high-eccentricity ellipsoids (e^2 >= 0.05).
    let sin_chi = chi.sin();
    if sin_chi.abs() >= 1.0 - 1.0e-15 {
        return sin_chi.signum() * FRAC_PI_2;
    }
    let psi_target = sin_chi.atanh();
    let one_m_e2 = 1.0 - e2;
    let s = (1.0 - e2).sqrt();
    let n = e2 / ((1.0 + s) * (1.0 + s));
    let mut phi = clenshaw_sin2(chi, &conformal_to_geodetic_coeffs(n))
        .clamp(-FRAC_PI_2 + 1.0e-12, FRAC_PI_2 - 1.0e-12);
    for _ in 0..15 {
        let (sp, cp) = phi.sin_cos();
        if cp.abs() < 1.0e-14 {
            break;
        }
        let psi_val = sp.atanh() - e * (e * sp).atanh();
        let dphi = (psi_target - psi_val) * cp * (1.0 - e2 * sp * sp) / one_m_e2;
        phi = (phi + dphi).clamp(-FRAC_PI_2 + 1.0e-12, FRAC_PI_2 - 1.0e-12);
        if dphi.abs() < 1.0e-15 {
            break;
        }
    }
    phi
}

#[cfg(test)]
fn conformal_phi(t: f64, e: f64) -> f64 {
    if !t.is_finite() {
        return -FRAC_PI_2;
    }
    if t <= 0.0 {
        return FRAC_PI_2;
    }
    let chi = FRAC_PI_2 - 2.0 * t.atan();
    conformal_chi_to_phi(chi, e, e * e, None)
}

fn krueger_step(xi: f64, eta: f64, coeffs: &[f64; 6], sign: f64) -> (f64, f64) {
    let (s2x, c2x) = (2.0 * xi).sin_cos();
    let (sh2e, ch2e) = ((2.0 * eta).sinh(), (2.0 * eta).cosh());
    let (sr, si) = (s2x * ch2e, c2x * sh2e);
    let (wr, wi) = (2.0 * c2x * ch2e, -2.0 * s2x * sh2e);
    let (mut br1, mut bi1, mut br2, mut bi2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &c in coeffs.iter().rev() {
        let tr = sign * c + (wr * br1 - wi * bi1) - br2;
        let ti = (wr * bi1 + wi * br1) - bi2;
        br2 = br1;
        bi2 = bi1;
        br1 = tr;
        bi1 = ti;
    }
    (xi + (sr * br1 - si * bi1), eta + (sr * bi1 + si * br1))
}

fn krueger_inv_with_deriv(xi: f64, eta: f64, beta: &[f64; 6]) -> (f64, f64, f64, f64) {
    let (s2x, c2x) = (2.0 * xi).sin_cos();
    let (sh2e, ch2e) = ((2.0 * eta).sinh(), (2.0 * eta).cosh());
    let (sr, si) = (s2x * ch2e, c2x * sh2e);
    let (wr, wi) = (2.0 * c2x * ch2e, -2.0 * s2x * sh2e);
    let (mut br1, mut bi1, mut br2, mut bi2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut dr1, mut di1, mut dr2, mut di2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (idx, &b) in beta.iter().enumerate().rev() {
        let tr = -b + (wr * br1 - wi * bi1) - br2;
        let ti = (wr * bi1 + wi * br1) - bi2;
        br2 = br1;
        bi2 = bi1;
        br1 = tr;
        bi1 = ti;

        let d_k = 2.0 * ((idx + 1) as f64) * b;
        let ur = d_k + (wr * dr1 - wi * di1) - dr2;
        let ui = (wr * di1 + wi * dr1) - di2;
        dr2 = dr1;
        di2 = di1;
        dr1 = ur;
        di1 = ui;
    }
    let xi_p = xi + (sr * br1 - si * bi1);
    let eta_p = eta + (sr * bi1 + si * br1);
    let p_d = 1.0 - (0.5 * (wr * dr1 - wi * di1) - dr2);
    let q_d = -(0.5 * (wr * di1 + wi * dr1) - di2);
    (xi_p, eta_p, p_d, q_d)
}

fn validate_figure_axes(name: &str, semi_major: f64, semi_minor: f64) -> Result<(f64, f64)> {
    if !semi_major.is_finite()
        || !semi_minor.is_finite()
        || semi_major <= 0.0
        || semi_minor <= 0.0
        || semi_minor > semi_major * (1.0 + 1.0e-12)
    {
        return Err(FullposError::InvalidArgument(format!(
            "{name} semi_major_axis and semi_minor_axis must be positive with semi_minor_axis <= semi_major_axis"
        )));
    }
    Ok((semi_major, semi_minor.min(semi_major)))
}

#[inline]
fn atanh_over_e(e: f64, s: f64) -> f64 {
    let es = e * s;
    if es.abs() < 1.0e-4 {
        let es2 = es * es;
        s * (1.0 + es2 * (1.0 / 3.0 + es2 * (1.0 / 5.0 + es2 / 7.0)))
    } else {
        es.atanh() / e
    }
}

#[inline]
fn authalic_q(phi: f64, e: f64, e2: f64) -> f64 {
    let s = phi.sin();
    if e2 < 1.0e-15 {
        return 2.0 * s;
    }
    let one_m_e2 = 1.0 - e2;
    let denom = 1.0 - e2 * s * s;
    one_m_e2 * (s / denom + atanh_over_e(e, s))
}

#[inline]
fn polar_delta_q(colat: f64, e: f64, e2: f64) -> f64 {
    let (c, u) = colat.sin_cos();
    let one_m_u = (c * c) / (1.0 + u);
    let one_m_e2u = 1.0 - e2 * u;
    one_m_u * (1.0 + e2 * u) / (1.0 - e2 * u * u)
        + (1.0 - e2) * atanh_over_e(e, one_m_u / one_m_e2u)
}

#[inline]
fn polar_phi_from_delta_q(dq: f64, h: f64, qp: f64, e: f64, e2: f64) -> f64 {
    if dq <= 0.0 {
        return h * FRAC_PI_2;
    }
    if e2 < 1.0e-15 {
        let s = (1.0 - 0.5 * dq).clamp(-1.0, 1.0);
        if dq < 1.0 {
            let colat = 2.0 * (0.25 * dq).clamp(0.0, 1.0).sqrt().asin();
            return h * (FRAC_PI_2 - colat);
        }
        return h * s.asin();
    }
    if dq >= 0.5 * qp {
        return geodetic_phi_from_q((h * (qp - dq)).clamp(-qp, qp), qp, e, e2);
    }
    let mut colat = 2.0 * (0.5 * dq / qp).clamp(0.0, 1.0).sqrt().asin();
    for _ in 0..7 {
        let (c, u) = colat.sin_cos();
        if c < 1.0e-15 {
            break;
        }
        let dq_val = polar_delta_q(colat, e, e2);
        let one_m_e2u2 = 1.0 - e2 * u * u;
        let dcolat = (dq - dq_val) * (one_m_e2u2 * one_m_e2u2) / (2.0 * (1.0 - e2) * c);
        colat = (colat + dcolat).clamp(0.0, FRAC_PI_2);
        if dcolat.abs() < 1.0e-15 {
            break;
        }
    }
    h * (FRAC_PI_2 - colat)
}

#[inline]
fn geodetic_phi_from_q(q_target: f64, qp: f64, e: f64, e2: f64) -> f64 {
    if e2 < 1.0e-15 {
        return (0.5 * q_target).clamp(-1.0, 1.0).asin();
    }
    let ratio = q_target / qp;
    if ratio.abs() >= 1.0 - 1.0e-15 {
        return ratio.signum() * FRAC_PI_2;
    }
    let beta = ratio.asin();
    let g_target = q_target / (1.0 - e2);
    if e2 < 0.05 {
        let s = (1.0 - e2).sqrt();
        let n = e2 / ((1.0 + s) * (1.0 + s));
        let n2 = n * n;
        let n3 = n2 * n;
        let coeffs = [
            (4.0 / 3.0) * n + (4.0 / 45.0) * n2 - (16.0 / 35.0) * n3,
            (46.0 / 45.0) * n2 + (152.0 / 945.0) * n3,
            (3044.0 / 2835.0) * n3,
        ];
        let mut phi = clenshaw_sin2(beta, &coeffs).clamp(-FRAC_PI_2, FRAC_PI_2);
        let (s, c) = phi.sin_cos();
        if c.abs() >= 1.0e-14 {
            let one_m_e2s2 = 1.0 - e2 * s * s;
            let g_val = s / one_m_e2s2 + atanh_over_e(e, s);
            let dphi = 0.5 * one_m_e2s2 * one_m_e2s2 / c * (g_target - g_val);
            phi = (phi + dphi).clamp(-FRAC_PI_2, FRAC_PI_2);
        }
        return phi;
    }
    let mut phi = beta;
    for _ in 0..6 {
        let (s, c) = phi.sin_cos();
        if c.abs() < 1.0e-14 {
            break;
        }
        let one_m_e2s2 = 1.0 - e2 * s * s;
        let g_val = s / one_m_e2s2 + atanh_over_e(e, s);
        let dphi = 0.5 * one_m_e2s2 * one_m_e2s2 / c * (g_target - g_val);
        phi = (phi + dphi).clamp(-FRAC_PI_2, FRAC_PI_2);
        if dphi.abs() < 1.0e-15 {
            break;
        }
    }
    phi
}

#[inline]
fn polar_decomp_cos_sin(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    let cc = a + d;
    let ss = b - c;
    let norm = cc.hypot(ss);
    if norm < 1.0e-15 || !norm.is_finite() {
        (1.0, 0.0)
    } else {
        (cc / norm, ss / norm)
    }
}

#[inline]
fn singular_values_2x2(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    let s1 = a * a + b * b + c * c + d * d;
    let two_det = 2.0 * (a * d - b * c).abs();
    let sum_sig = (s1 + two_det).max(0.0).sqrt();
    let diff_sig = (s1 - two_det).max(0.0).sqrt();
    (0.5 * (sum_sig - diff_sig), 0.5 * (sum_sig + diff_sig))
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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
    /// Default Earth radius matching OpenIFS `YOMCST::RA` \[m\].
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
                semi_major_axis,
                semi_minor_axis,
            } => {
                if nx == 0 || ny == 0 {
                    return Err(FullposError::InvalidGrid(
                        "projection grid nx and ny must be positive".to_string(),
                    ));
                }
                let (a, b) =
                    validate_figure_axes("LambertConformal", semi_major_axis, semi_minor_axis)?;
                if !(lat1_deg.abs() < 90.0 && lat2_deg.abs() < 90.0 && lat0_deg.abs() < 90.0) {
                    return Err(FullposError::InvalidArgument(
                        "Lambert Conformal latitudes lat1, lat2, lat0 must lie strictly in (-90, 90)"
                            .to_string(),
                    ));
                }
                let (e, e2, conformal_coeffs) = figure_eccentricity_and_conformal_coeffs(a, b);
                let phi1 = lat1_deg * DEG2RAD;
                let phi2 = lat2_deg * DEG2RAD;
                let phi0 = lat0_deg * DEG2RAD;
                let lon0_rad = lon0_deg * DEG2RAD;

                let m1 = conformal_m(phi1, e2);
                let t1 = conformal_t(phi1, e);
                let t0 = conformal_t(phi0, e);

                let n = if (phi1 - phi2).abs() < 1.0e-10 {
                    phi1.sin()
                } else {
                    let m2 = conformal_m(phi2, e2);
                    let t2 = conformal_t(phi2, e);
                    (m1.ln() - m2.ln()) / (t1.ln() - t2.ln())
                };
                if !n.is_finite() || n.abs() < 1.0e-10 {
                    return Err(FullposError::InvalidArgument(
                        "Lambert Conformal standard parallels produce degenerate cone constant n == 0 (use Mercator instead)"
                            .to_string(),
                    ));
                }
                let f_scale = m1 / (n * t1.powf(n));
                let af_scale = a * f_scale;
                let inv_af_scale = 1.0 / af_scale;
                let inv_n = 1.0 / n;
                let rho0 = af_scale * t0.powf(n);

                Ok(PreparedProjection::Lambert {
                    n,
                    af_scale,
                    inv_af_scale,
                    inv_n,
                    rho0,
                    lon0_rad,
                    a,
                    e,
                    e2,
                    conformal_coeffs,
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
                semi_major_axis,
                semi_minor_axis,
            } => {
                if nx == 0 || ny == 0 {
                    return Err(FullposError::InvalidGrid(
                        "projection grid nx and ny must be positive".to_string(),
                    ));
                }
                let (a, b) = validate_figure_axes("Mercator", semi_major_axis, semi_minor_axis)?;
                if !(lat_ts_deg.abs() < 89.999 && lat0_deg.abs() < 89.999) {
                    return Err(FullposError::InvalidArgument(
                        "Mercator lat_ts and lat0 must lie strictly in (-89.999, 89.999)"
                            .to_string(),
                    ));
                }
                let (e, e2, conformal_coeffs) = figure_eccentricity_and_conformal_coeffs(a, b);
                let k0 = conformal_m(lat_ts_deg * DEG2RAD, e2);
                let ak0 = a * k0;
                let y_off = ak0 * isometric_psi(lat0_deg * DEG2RAD, e);
                Ok(PreparedProjection::Mercator {
                    ak0,
                    k0,
                    y_off,
                    lon0_rad: lon0_deg * DEG2RAD,
                    e,
                    e2,
                    conformal_coeffs,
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
                semi_major_axis,
                semi_minor_axis,
            } => {
                if nx == 0 || ny == 0 {
                    return Err(FullposError::InvalidGrid(
                        "projection grid nx and ny must be positive".to_string(),
                    ));
                }
                let (a, b) =
                    validate_figure_axes("PolarStereographic", semi_major_axis, semi_minor_axis)?;
                let hemi = if north_pole { 1.0 } else { -1.0 };
                if !lat_ts_deg.is_finite() || !(-90.0..=90.0).contains(&lat_ts_deg) {
                    return Err(FullposError::InvalidArgument(format!(
                        "PolarStereographic lat_ts={lat_ts_deg} must be finite and within [-90, 90]"
                    )));
                }
                let phi_ts = lat_ts_deg * DEG2RAD;
                let sin_ts = phi_ts.sin();
                let two_k0_sph = 1.0 + hemi * sin_ts;
                if two_k0_sph <= 1.0e-8 {
                    return Err(FullposError::InvalidArgument(format!(
                        "PolarStereographic lat_ts={lat_ts_deg} is incompatible with north_pole={north_pole}"
                    )));
                }
                let (e, e2, conformal_coeffs) = figure_eccentricity_and_conformal_coeffs(a, b);
                let (rho_scale, k0_pole) = if e < 1.0e-12 {
                    (a * two_k0_sph, 0.5 * two_k0_sph)
                } else {
                    let e_factor = ((1.0 + e).powf(1.0 + e) * (1.0 - e).powf(1.0 - e)).sqrt();
                    if (hemi * lat_ts_deg - 90.0).abs() <= 1.0e-9 {
                        (2.0 * a / e_factor, 1.0)
                    } else {
                        let m_c = conformal_m(phi_ts, e2);
                        let t_c = conformal_t(hemi * phi_ts, e);
                        let rs = a * m_c / t_c;
                        (rs, 0.5 * (rs / a) * e_factor)
                    }
                };
                Ok(PreparedProjection::Polar {
                    hemi,
                    a,
                    e,
                    e2,
                    rho_scale,
                    k0_pole,
                    lon0_rad: lon0_deg * DEG2RAD,
                    conformal_coeffs,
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

                // Q = R_z(lp) * R_y(-beta) * R_z(-gr)
                // Check: maps rotated south pole (0, 0, -1) -> (cos(phi_p)*cos(lp), cos(phi_p)*sin(lp), sin(phi_p))
                // and for unrotated (phi_p = -90, lp = 0, gr = 0) reduces identically to I_3.
                let (slp, clp) = lp.sin_cos();
                let (sb, cb) = (-beta).sin_cos();
                let (sg, cg) = gr.sin_cos();

                let rz_lp = [[clp, -slp, 0.0], [slp, clp, 0.0], [0.0, 0.0, 1.0]];
                let ry_nb = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
                // Match PROJ `ob_tran` / `eckit::geo::projection::Rotation::inv`: Q = Rz(lp)*Ry(-beta)*Rz(-gr).
                let rz_gr = [[cg, sg, 0.0], [-sg, cg, 0.0], [0.0, 0.0, 1.0]];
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
            Self::Laea {
                lat0_deg,
                lon0_deg,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                semi_major_axis,
                semi_minor_axis,
            } => {
                if nx == 0 || ny == 0 {
                    return Err(FullposError::InvalidGrid(
                        "projection grid nx and ny must be positive".to_string(),
                    ));
                }
                if !semi_major_axis.is_finite()
                    || !semi_minor_axis.is_finite()
                    || semi_major_axis <= 0.0
                    || semi_minor_axis <= 0.0
                    || semi_minor_axis > semi_major_axis * (1.0 + 1.0e-12)
                {
                    return Err(FullposError::InvalidArgument(
                        "LAEA semi_major_axis and semi_minor_axis must be positive with semi_minor_axis <= semi_major_axis"
                            .to_string(),
                    ));
                }
                if !(-90.0..=90.0).contains(&lat0_deg) || !lon0_deg.is_finite() {
                    return Err(FullposError::InvalidArgument(
                        "LAEA lat0_deg must lie in [-90, 90] and lon0_deg must be finite"
                            .to_string(),
                    ));
                }
                let a = semi_major_axis;
                let b = semi_minor_axis.min(a);
                let e2 = (1.0 - (b / a) * (b / a)).max(0.0);
                let e = e2.sqrt();
                let phi1 = lat0_deg * DEG2RAD;
                let lon0_rad = lon0_deg * DEG2RAD;
                let qp = if e2 < 1.0e-15 {
                    2.0
                } else {
                    authalic_q(FRAC_PI_2, e, e2)
                };
                let rq = if e2 < 1.0e-15 {
                    a
                } else {
                    a * (0.5 * qp).sqrt()
                };
                let polar_hemi = if (lat0_deg - 90.0).abs() <= 1.0e-11 {
                    1_i8
                } else if (lat0_deg + 90.0).abs() <= 1.0e-11 {
                    -1_i8
                } else {
                    0_i8
                };
                let (sin_b1, cos_b1, d_param) = if polar_hemi != 0 {
                    let h = polar_hemi as f64;
                    (h, 0.0, 1.0)
                } else if e2 < 1.0e-15 {
                    let (s1, c1) = phi1.sin_cos();
                    (s1, c1, 1.0)
                } else {
                    let q1 = authalic_q(phi1, e, e2);
                    let b1 = (q1 / qp).clamp(-1.0, 1.0).asin();
                    let (sb1, cb1) = b1.sin_cos();
                    let (sp1, cp1) = phi1.sin_cos();
                    let m1 = cp1 / (1.0 - e2 * sp1 * sp1).sqrt();
                    let d_val = if cb1.abs() > 1.0e-14 {
                        a * m1 / (rq * cb1)
                    } else {
                        1.0
                    };
                    (sb1, cb1, d_val)
                };
                Ok(PreparedProjection::Laea {
                    lon0_rad,
                    a,
                    e2,
                    e,
                    qp,
                    rq,
                    sin_b1,
                    cos_b1,
                    d_param,
                    polar_hemi,
                    nx,
                    ny,
                    dx,
                    dy,
                    x0,
                    y0,
                })
            }
            Self::SpaceView {
                sat_lon_deg,
                sat_lat_deg,
                altitude,
                sweep_axis,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                semi_major_axis,
                semi_minor_axis,
            } => {
                if nx == 0 || ny == 0 {
                    return Err(FullposError::InvalidGrid(
                        "projection grid nx and ny must be positive".to_string(),
                    ));
                }
                if !altitude.is_finite() || altitude <= 0.0 {
                    return Err(FullposError::InvalidArgument(
                        "SpaceView altitude must be positive and finite".to_string(),
                    ));
                }
                if !(-90.0..=90.0).contains(&sat_lat_deg) || !sat_lon_deg.is_finite() {
                    return Err(FullposError::InvalidArgument(
                        "SpaceView sat_lat_deg must lie in [-90, 90] and sat_lon_deg must be finite"
                            .to_string(),
                    ));
                }
                if !semi_major_axis.is_finite()
                    || !semi_minor_axis.is_finite()
                    || semi_major_axis <= 0.0
                    || semi_minor_axis <= 0.0
                    || semi_minor_axis > semi_major_axis * (1.0 + 1.0e-12)
                {
                    return Err(FullposError::InvalidArgument(
                        "SpaceView semi_major_axis and semi_minor_axis must be positive with semi_minor_axis <= semi_major_axis"
                            .to_string(),
                    ));
                }
                let a = semi_major_axis;
                let b = semi_minor_axis.min(a);
                let e2 = (1.0 - (b / a) * (b / a)).max(0.0);
                let gamma = (a / b) * (a / b);
                let phi0 = sat_lat_deg * DEG2RAD;
                let lam0 = sat_lon_deg * DEG2RAD;
                let (sp0, cp0) = phi0.sin_cos();
                let (sl0, cl0) = lam0.sin_cos();
                let u_sub = [cp0 * cl0, cp0 * sl0, sp0];
                let e_east = [-sl0, cl0, 0.0];
                let e_north = [-sp0 * cl0, -sp0 * sl0, cp0];
                let nu0 = a / (1.0 - e2 * sp0 * sp0).sqrt();
                let sat_pos = [
                    (nu0 + altitude) * cp0 * cl0,
                    (nu0 + altitude) * cp0 * sl0,
                    (nu0 * (1.0 - e2) + altitude) * sp0,
                ];
                Ok(PreparedProjection::SpaceView {
                    a,
                    e2,
                    gamma,
                    altitude,
                    sat_pos,
                    u_sub,
                    e_east,
                    e_north,
                    sweep_axis,
                    nx,
                    ny,
                    dx,
                    dy,
                    x0,
                    y0,
                })
            }
            Self::TransverseMercator {
                lat0_deg,
                lon0_deg,
                k0,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                semi_major_axis,
                semi_minor_axis,
            } => prepare_transverse_mercator(
                lat0_deg,
                lon0_deg,
                k0,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                semi_major_axis,
                semi_minor_axis,
            ),
            Self::Albers {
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
                semi_major_axis,
                semi_minor_axis,
            } => prepare_albers(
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
                semi_major_axis,
                semi_minor_axis,
            ),
        }
    }

    /// Evaluate the full 2D `(ny, nx)` principal map scale factors `(h, k)` for this projection grid.
    ///
    /// For equal-area `Laea`, `h * k == 1.0` everywhere on the valid domain.
    /// For conformal projections, `h == k == map_factor`.
    /// For `RotatedLatLon`, meridional scale `h == 1.0` and zonal scale `k == 1 / cos(rlat)`.
    pub fn grid_scale_factors(&self) -> Result<(Vec<f64>, Vec<f64>)> {
        let prep = self.prepare()?;
        let (ny, nx) = prep.dims();
        let total = ny * nx;
        if let PreparedProjection::Rotated {
            rlat_start_deg,
            dlat_deg,
            ..
        } = prep
        {
            let h_vec = vec![1.0_f64; total];
            let mut k_vec = vec![0.0_f64; total];
            let k_1d: Vec<f64> = (0..ny)
                .map(|iy| {
                    let rlat = (rlat_start_deg + (iy as f64) * dlat_deg) * DEG2RAD;
                    1.0 / rlat.cos().max(1.0e-12)
                })
                .collect();
            if should_parallelize(total) {
                par_chunks_mut(&mut k_vec, nx, true, |start, k_row| {
                    k_row.fill(k_1d[start / nx]);
                });
            } else {
                for (iy, &k_val) in k_1d.iter().enumerate() {
                    let off = iy * nx;
                    k_vec[off..off + nx].fill(k_val);
                }
            }
            return Ok((h_vec, k_vec));
        }
        let mut h_vec = vec![0.0_f64; total];
        let mut k_vec = vec![0.0_f64; total];

        if let PreparedProjection::Mercator {
            ak0,
            k0,
            y_off,
            e,
            e2,
            conformal_coeffs,
            dy,
            y0,
            ..
        } = prep
        {
            let mf_1d: Vec<f64> = (0..ny)
                .map(|iy| {
                    let y = y0 + (iy as f64) * dy;
                    let chi = 2.0 * ((y + y_off) / ak0).exp().atan() - FRAC_PI_2;
                    let phi = conformal_chi_to_phi(chi, e, e2, Some(&conformal_coeffs));
                    k0 / conformal_m(phi, e2).max(1.0e-12)
                })
                .collect();
            if should_parallelize(total) {
                par_chunks_mut_2(&mut h_vec, &mut k_vec, nx, true, |start, h_row, k_row| {
                    let mf = mf_1d[start / nx];
                    h_row.fill(mf);
                    k_row.fill(mf);
                });
            } else {
                for (iy, &mf) in mf_1d.iter().enumerate() {
                    let off = iy * nx;
                    h_vec[off..off + nx].fill(mf);
                    k_vec[off..off + nx].fill(mf);
                }
            }
            return Ok((h_vec, k_vec));
        }

        if should_parallelize(total) {
            const CHUNK: usize = 4_096;
            par_chunks_mut_2(
                &mut h_vec,
                &mut k_vec,
                CHUNK,
                true,
                |base, h_chunk, k_chunk| {
                    for (off, (h_slot, k_slot)) in
                        h_chunk.iter_mut().zip(k_chunk.iter_mut()).enumerate()
                    {
                        let idx = base + off;
                        let iy = idx / nx;
                        let ix = idx % nx;
                        let (x, y) = prep.grid_xy(ix, iy);
                        let (h, k) = prep.scale_factors_at_xy(x, y);
                        *h_slot = h;
                        *k_slot = k;
                    }
                },
            );
        } else {
            for idx in 0..total {
                let iy = idx / nx;
                let ix = idx % nx;
                let (x, y) = prep.grid_xy(ix, iy);
                let (h, k) = prep.scale_factors_at_xy(x, y);
                h_vec[idx] = h;
                k_vec[idx] = k;
            }
        }
        Ok((h_vec, k_vec))
    }

    /// Evaluate the full 2D `(ny, nx)` geographic coordinates, rotation cosines `(cos_alpha, sin_alpha)`,
    /// and conformal map scale factor for this regional projection grid.
    pub fn grid_latlon_and_rotation(&self) -> Result<ProjectedGridGeometry> {
        let prep = self.prepare()?;
        let (ny, nx) = prep.dims();
        let total = ny * nx;

        let mut lats_deg = vec![0.0_f64; total];
        let mut lons_deg = vec![0.0_f64; total];
        let mut cos_alpha = vec![0.0_f64; total];
        let mut sin_alpha = vec![0.0_f64; total];
        let mut map_factor = vec![0.0_f64; total];

        match prep {
            PreparedProjection::Mercator {
                ak0,
                k0,
                y_off,
                lon0_rad,
                e,
                e2,
                conformal_coeffs,
                dx,
                dy,
                x0,
                y0,
                ..
            } => {
                let lons_1d: Vec<f64> = (0..nx)
                    .map(|ix| {
                        let x = x0 + (ix as f64) * dx;
                        wrap_lon_deg_0_360((lon0_rad + x / ak0) * RAD2DEG)
                    })
                    .collect();
                let mut lats_1d = Vec::with_capacity(ny);
                let mut mf_1d = Vec::with_capacity(ny);
                for iy in 0..ny {
                    let y = y0 + (iy as f64) * dy;
                    let chi = 2.0 * ((y + y_off) / ak0).exp().atan() - FRAC_PI_2;
                    let phi = conformal_chi_to_phi(chi, e, e2, Some(&conformal_coeffs));
                    lats_1d.push(phi * RAD2DEG);
                    mf_1d.push(k0 / conformal_m(phi, e2).max(1.0e-12));
                }
                if should_parallelize(total) {
                    let jobs: Vec<_> = lats_deg
                        .chunks_mut(nx)
                        .zip(lons_deg.chunks_mut(nx))
                        .zip(cos_alpha.chunks_mut(nx))
                        .zip(sin_alpha.chunks_mut(nx))
                        .zip(map_factor.chunks_mut(nx))
                        .enumerate()
                        .collect();
                    par_for_each_vec(jobs, true, |(iy, ((((la_r, lo_r), ca_r), sa_r), mf_r))| {
                        la_r.fill(lats_1d[iy]);
                        lo_r.copy_from_slice(&lons_1d);
                        ca_r.fill(1.0);
                        sa_r.fill(0.0);
                        mf_r.fill(mf_1d[iy]);
                    });
                } else {
                    for iy in 0..ny {
                        let off = iy * nx;
                        lats_deg[off..off + nx].fill(lats_1d[iy]);
                        lons_deg[off..off + nx].copy_from_slice(&lons_1d);
                        cos_alpha[off..off + nx].fill(1.0);
                        sin_alpha[off..off + nx].fill(0.0);
                        map_factor[off..off + nx].fill(mf_1d[iy]);
                    }
                }
            }
            PreparedProjection::Rotated {
                q,
                rlat_start_deg,
                rlon_start_deg,
                dlat_deg,
                dlon_deg,
                ..
            } => {
                let y_table: Vec<(f64, f64)> = (0..ny)
                    .map(|iy| ((rlat_start_deg + (iy as f64) * dlat_deg) * DEG2RAD).sin_cos())
                    .collect();
                let x_table: Vec<([f64; 3], [f64; 3])> = (0..nx)
                    .map(|ix| {
                        let (srl, crl) =
                            ((rlon_start_deg + (ix as f64) * dlon_deg) * DEG2RAD).sin_cos();
                        let u_x = [
                            q[0][0] * crl + q[0][1] * srl,
                            q[1][0] * crl + q[1][1] * srl,
                            q[2][0] * crl + q[2][1] * srl,
                        ];
                        let e_x_geo = [
                            -q[0][0] * srl + q[0][1] * crl,
                            -q[1][0] * srl + q[1][1] * crl,
                            -q[2][0] * srl + q[2][1] * crl,
                        ];
                        (u_x, e_x_geo)
                    })
                    .collect();
                let eval_rot_row = |iy: usize,
                                    la_r: &mut [f64],
                                    lo_r: &mut [f64],
                                    ca_r: &mut [f64],
                                    sa_r: &mut [f64],
                                    mf_r: &mut [f64]| {
                    let (srp, crp) = y_table[iy];
                    let mf_row = 1.0 / crp.max(1.0e-12);
                    let q02 = srp * q[0][2];
                    let q12 = srp * q[1][2];
                    let q22 = srp * q[2][2];
                    for ix in 0..nx {
                        let (u_x, e_x_geo) = x_table[ix];
                        let rx = crp * u_x[0] + q02;
                        let ry = crp * u_x[1] + q12;
                        let rz = (crp * u_x[2] + q22).clamp(-1.0, 1.0);
                        let phi = rz.asin();
                        let lam = ry.atan2(rx);
                        let cp = rx.hypot(ry);
                        let (sl, cl) = if cp < 1.0e-12 {
                            lam.sin_cos()
                        } else {
                            let inv_cp = 1.0 / cp;
                            (ry * inv_cp, rx * inv_cp)
                        };
                        let c = -e_x_geo[0] * sl + e_x_geo[1] * cl;
                        let s = -rz * (e_x_geo[0] * cl + e_x_geo[1] * sl) + cp * e_x_geo[2];
                        let norm = c.hypot(s);
                        let (ca, sa) = if norm < 1.0e-15 || !norm.is_finite() {
                            (1.0, 0.0)
                        } else {
                            (c / norm, s / norm)
                        };
                        la_r[ix] = phi * RAD2DEG;
                        lo_r[ix] = wrap_lon_deg_0_360(lam * RAD2DEG);
                        ca_r[ix] = ca;
                        sa_r[ix] = sa;
                        mf_r[ix] = mf_row;
                    }
                };
                if should_parallelize(total) {
                    let jobs: Vec<_> = lats_deg
                        .chunks_mut(nx)
                        .zip(lons_deg.chunks_mut(nx))
                        .zip(cos_alpha.chunks_mut(nx))
                        .zip(sin_alpha.chunks_mut(nx))
                        .zip(map_factor.chunks_mut(nx))
                        .enumerate()
                        .collect();
                    par_for_each_vec(jobs, true, |(iy, ((((la_r, lo_r), ca_r), sa_r), mf_r))| {
                        eval_rot_row(iy, la_r, lo_r, ca_r, sa_r, mf_r);
                    });
                } else {
                    for iy in 0..ny {
                        let off = iy * nx;
                        eval_rot_row(
                            iy,
                            &mut lats_deg[off..off + nx],
                            &mut lons_deg[off..off + nx],
                            &mut cos_alpha[off..off + nx],
                            &mut sin_alpha[off..off + nx],
                            &mut map_factor[off..off + nx],
                        );
                    }
                }
            }
            _ => {
                let eval_cell = |idx: usize| -> (f64, f64, f64, f64, f64) {
                    let iy = idx / nx;
                    let ix = idx % nx;
                    let (x, y) = prep.grid_xy(ix, iy);
                    prep.inverse_with_rotation(x, y)
                };

                if should_parallelize(total) {
                    const CHUNK: usize = 4_096;
                    let jobs: Vec<_> = lats_deg
                        .chunks_mut(CHUNK)
                        .zip(lons_deg.chunks_mut(CHUNK))
                        .zip(cos_alpha.chunks_mut(CHUNK))
                        .zip(sin_alpha.chunks_mut(CHUNK))
                        .zip(map_factor.chunks_mut(CHUNK))
                        .enumerate()
                        .collect();
                    par_for_each_vec(
                        jobs,
                        true,
                        |(ch, ((((lat_c, lon_c), ca_c), sa_c), mf_c))| {
                            let start = ch * CHUNK;
                            for lj in 0..lat_c.len() {
                                let (lat, lon, ca, sa, mf) = eval_cell(start + lj);
                                lat_c[lj] = lat;
                                lon_c[lj] = lon;
                                ca_c[lj] = ca;
                                sa_c[lj] = sa;
                                mf_c[lj] = mf;
                            }
                        },
                    );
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
            const CHUNK: usize = 4_096;
            par_chunks_mut_2(&mut xs, &mut ys, CHUNK, true, |start, x_chunk, y_chunk| {
                let len = x_chunk.len();
                let lat_chunk = &lats_deg[start..start + len];
                let lon_chunk = &lons_deg[start..start + len];
                for i in 0..len {
                    let (x, y) = prep.forward_point(lat_chunk[i], lon_chunk[i]);
                    x_chunk[i] = x;
                    y_chunk[i] = y;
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
        if should_parallelize(n) {
            const CHUNK: usize = 4_096;
            par_chunks_mut_2(
                &mut lats,
                &mut lons,
                CHUNK,
                true,
                |start, lat_chunk, lon_chunk| {
                    let len = lat_chunk.len();
                    let x_chunk = &xs[start..start + len];
                    let y_chunk = &ys[start..start + len];
                    for i in 0..len {
                        let (lat, lon) = prep.inverse_latlon_only(x_chunk[i], y_chunk[i]);
                        lat_chunk[i] = lat;
                        lon_chunk[i] = lon;
                    }
                },
            );
        } else {
            for i in 0..n {
                let (lat, lon) = prep.inverse_latlon_only(xs[i], ys[i]);
                lats[i] = lat;
                lons[i] = lon;
            }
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
            | Self::Rotated { ny, nx, .. }
            | Self::Laea { ny, nx, .. }
            | Self::SpaceView { ny, nx, .. }
            | Self::TransverseMercator { ny, nx, .. }
            | Self::Albers { ny, nx, .. } => (ny, nx),
        }
    }

    #[inline]
    fn grid_xy(&self, ix: usize, iy: usize) -> (f64, f64) {
        match *self {
            Self::Lambert { x0, y0, dx, dy, .. }
            | Self::Mercator { x0, y0, dx, dy, .. }
            | Self::Polar { x0, y0, dx, dy, .. }
            | Self::Laea { x0, y0, dx, dy, .. }
            | Self::SpaceView { x0, y0, dx, dy, .. }
            | Self::TransverseMercator { x0, y0, dx, dy, .. }
            | Self::Albers { x0, y0, dx, dy, .. } => (x0 + (ix as f64) * dx, y0 + (iy as f64) * dy),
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
    #[allow(clippy::too_many_arguments)]
    fn laea_jacobian(
        phi: f64,
        sin_b: f64,
        dlam: f64,
        a: f64,
        e2: f64,
        rq: f64,
        sin_b1: f64,
        cos_b1: f64,
        d_param: f64,
    ) -> Option<(f64, f64, f64, f64)> {
        let s = sin_b;
        let c = (1.0 - s * s).max(0.0).sqrt();
        let zeta = if e2 < 1.0e-15 {
            1.0
        } else {
            let (sp, cp) = phi.sin_cos();
            if cp < 1.0e-7 {
                1.0
            } else {
                let m = cp / (1.0 - e2 * sp * sp).sqrt();
                (rq * c) / (a * m)
            }
        };
        let (sl, cl) = dlam.sin_cos();
        let g = 1.0 + sin_b1 * s + cos_b1 * c * cl;
        if g <= 1.0e-15 {
            return None;
        }
        let kp = (2.0 / g).sqrt();
        let inv_2g = 0.5 / g;

        let a_s = kp * cl + kp * inv_2g * cos_b1 * c * sl * sl;
        let c_s = kp * sin_b1 * sl + kp * inv_2g * cos_b1 * sl * (cos_b1 * s - sin_b1 * c * cl);
        let dg_db = sin_b1 * c - cos_b1 * s * cl;
        let b_s = -kp * s * sl - kp * inv_2g * dg_db * c * sl;
        let d_s = kp * (cos_b1 * c + sin_b1 * s * cl)
            - kp * inv_2g * dg_db * (cos_b1 * s - sin_b1 * c * cl);

        let j00 = d_param * zeta * a_s;
        let j01 = (d_param / zeta) * b_s;
        let j10 = (zeta / d_param) * c_s;
        let j11 = d_s / (d_param * zeta);
        Some((j00, j01, j10, j11))
    }

    #[inline]
    fn scale_factors_at_xy(&self, x: f64, y: f64) -> (f64, f64) {
        if !x.is_finite() || !y.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        match *self {
            Self::Laea {
                a,
                e2,
                e,
                qp,
                rq,
                sin_b1,
                cos_b1,
                d_param,
                polar_hemi,
                ..
            } => {
                let (phi, sin_b, dlam, valid) = Self::laea_inverse_rad(
                    x, y, a, e2, e, qp, rq, sin_b1, cos_b1, d_param, polar_hemi,
                );
                if !valid {
                    return (f64::NAN, f64::NAN);
                }
                match Self::laea_jacobian(phi, sin_b, dlam, a, e2, rq, sin_b1, cos_b1, d_param) {
                    Some((j00, j01, j10, j11)) => singular_values_2x2(j00, j01, j10, j11),
                    None => (f64::NAN, f64::NAN),
                }
            }
            Self::SpaceView { .. } => self.space_view_scale_factors(x, y),
            Self::Rotated { .. } => (1.0, 1.0 / (y * DEG2RAD).cos().max(1.0e-12)),
            Self::Albers {
                a,
                e,
                e2,
                n,
                c_param,
                rho0_a,
                qp,
                ..
            } => scale_albers(x, y, a, e, e2, n, c_param, rho0_a, qp),
            _ => {
                let (_, _, _, _, mf) = self.inverse_with_rotation(x, y);
                (mf, mf)
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn laea_inverse_rad(
        x: f64,
        y: f64,
        a: f64,
        e2: f64,
        e: f64,
        qp: f64,
        rq: f64,
        sin_b1: f64,
        cos_b1: f64,
        d_param: f64,
        polar_hemi: i8,
    ) -> (f64, f64, f64, bool) {
        if !x.is_finite() || !y.is_finite() {
            return (f64::NAN, f64::NAN, f64::NAN, false);
        }
        if polar_hemi != 0 {
            let h = polar_hemi as f64;
            let rho = x.hypot(y);
            if rho < 1.0e-12 * a {
                return (h * FRAC_PI_2, h, 0.0, true);
            }
            let max_rho = a * (2.0 * qp).sqrt();
            if rho > max_rho * (1.0 + 1.0e-11) {
                return (f64::NAN, f64::NAN, f64::NAN, false);
            }
            let ratio_a = (rho / a).min((2.0 * qp).sqrt());
            let dq = ratio_a * ratio_a;
            let phi = polar_phi_from_delta_q(dq, h, qp, e, e2);
            let sin_b = if e2 < 1.0e-15 {
                phi.sin()
            } else {
                (h * (1.0 - dq / qp)).clamp(-1.0, 1.0)
            };
            let dlam = x.atan2(-h * y);
            return (phi, sin_b, dlam, true);
        }
        let xd = x / d_param;
        let dy = d_param * y;
        let rho = xd.hypot(dy);
        if rho < 1.0e-12 * a {
            let phi = if e2 < 1.0e-15 {
                sin_b1.clamp(-1.0, 1.0).asin()
            } else {
                geodetic_phi_from_q(qp * sin_b1, qp, e, e2)
            };
            return (phi, sin_b1, 0.0, true);
        }
        let two_rq = 2.0 * rq;
        if rho > two_rq * (1.0 + 1.0e-11) {
            return (f64::NAN, f64::NAN, f64::NAN, false);
        }
        let ce = 2.0 * (rho / two_rq).min(1.0).asin();
        let (sc, cc) = ce.sin_cos();
        let sin_b = (cc * sin_b1 + dy * sc * cos_b1 / rho).clamp(-1.0, 1.0);
        let q = qp * sin_b;
        let phi = geodetic_phi_from_q(q, qp, e, e2);
        let dlam =
            (x * sc).atan2(d_param * rho * cos_b1 * cc - d_param * d_param * y * sin_b1 * sc);
        (phi, sin_b, dlam, true)
    }

    #[inline]
    fn forward_point(&self, lat_deg: f64, lon_deg: f64) -> (f64, f64) {
        let phi = lat_deg * DEG2RAD;
        let lam = lon_deg * DEG2RAD;
        match *self {
            Self::Lambert {
                n,
                af_scale,
                rho0,
                lon0_rad,
                e,
                ..
            } => {
                if !lat_deg.is_finite() || !lon_deg.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                let dlam = wrap_lon_rad_pm_pi(lam - lon0_rad);
                let theta = n * dlam;
                let is_south_pole = lat_deg <= -90.0;
                let is_north_pole = lat_deg >= 90.0;
                let rho = if n > 0.0 {
                    if is_south_pole {
                        return (f64::NAN, f64::NAN);
                    }
                    if is_north_pole {
                        0.0
                    } else {
                        let t = conformal_t(phi, e);
                        if !t.is_finite() || t >= 1.0e15 {
                            return (f64::NAN, f64::NAN);
                        }
                        if t <= 1.0e-15 {
                            0.0
                        } else {
                            af_scale * t.powf(n)
                        }
                    }
                } else {
                    if is_north_pole {
                        return (f64::NAN, f64::NAN);
                    }
                    if is_south_pole {
                        0.0
                    } else {
                        let t = conformal_t(phi, e);
                        if t <= 1.0e-15 {
                            return (f64::NAN, f64::NAN);
                        }
                        if !t.is_finite() || t >= 1.0e15 {
                            0.0
                        } else {
                            af_scale * t.powf(n)
                        }
                    }
                };
                if !rho.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                let (st, ct) = theta.sin_cos();
                (rho * st, rho0 - rho * ct)
            }
            Self::Mercator {
                ak0,
                y_off,
                lon0_rad,
                e,
                ..
            } => {
                if !(lat_deg.abs() < 90.0 && lon_deg.is_finite()) {
                    return (f64::NAN, f64::NAN);
                }
                let dlam = wrap_lon_rad_pm_pi(lam - lon0_rad);
                let x = ak0 * dlam;
                let y = ak0 * isometric_psi(phi, e) - y_off;
                (x, y)
            }
            Self::Polar {
                hemi,
                e,
                rho_scale,
                lon0_rad,
                ..
            } => {
                if !(lat_deg.abs() < 90.0 && lon_deg.is_finite()) {
                    return if lat_deg.is_finite() && lon_deg.is_finite() && hemi * lat_deg >= 90.0 {
                        (0.0, 0.0)
                    } else {
                        (f64::NAN, f64::NAN)
                    };
                }
                let dlam = wrap_lon_rad_pm_pi(lam - lon0_rad);
                let rho = rho_scale * conformal_t(hemi * phi, e);
                let (sd, cd) = dlam.sin_cos();
                (rho * sd, -hemi * rho * cd)
            }
            Self::Rotated { ref q, .. } => {
                if !lat_deg.is_finite() || !lon_deg.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                let (sp, cp) = phi.sin_cos();
                let (sl, cl) = lam.sin_cos();
                let rg = [cp * cl, cp * sl, sp];
                let rr = matvec3_t(q, rg);
                let rlat_deg = rr[2].clamp(-1.0, 1.0).asin() * RAD2DEG;
                let rlon_deg = rr[1].atan2(rr[0]) * RAD2DEG;
                (rlon_deg, rlat_deg)
            }
            Self::Laea {
                lon0_rad,
                a,
                e2,
                e,
                qp,
                rq,
                sin_b1,
                cos_b1,
                d_param,
                polar_hemi,
                ..
            } => {
                if !lat_deg.is_finite() || !lon_deg.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                let dlam = wrap_lon_rad_pm_pi(lam - lon0_rad);
                let (sd, cd) = dlam.sin_cos();
                if polar_hemi != 0 {
                    let h = polar_hemi as f64;
                    let arg = if h * phi >= 0.0 {
                        let colat = (FRAC_PI_2 - h * phi).max(0.0);
                        if e2 < 1.0e-15 {
                            4.0 * (0.5 * colat).sin().powi(2)
                        } else {
                            polar_delta_q(colat, e, e2)
                        }
                    } else {
                        let q = authalic_q(phi, e, e2);
                        (qp - h * q).max(0.0)
                    };
                    let rho = a * arg.sqrt();
                    return (rho * sd, -h * rho * cd);
                }
                let q = authalic_q(phi, e, e2);
                let sin_b = if e2 < 1.0e-15 {
                    phi.sin()
                } else {
                    (q / qp).clamp(-1.0, 1.0)
                };
                let cos_b = (1.0 - sin_b * sin_b).max(0.0).sqrt();
                let denom = 1.0 + sin_b1 * sin_b + cos_b1 * cos_b * cd;
                if denom <= 1.0e-15 {
                    return (2.0 * rq * d_param, 0.0);
                }
                let b_scale = rq * (2.0 / denom).sqrt();
                let x = b_scale * d_param * cos_b * sd;
                let y = (b_scale / d_param) * (cos_b1 * sin_b - sin_b1 * cos_b * cd);
                (x, y)
            }
            Self::SpaceView {
                a,
                e2,
                sat_pos,
                u_sub,
                e_east,
                e_north,
                sweep_axis,
                ..
            } => {
                if !lat_deg.is_finite() || !lon_deg.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                let (sp, cp) = phi.sin_cos();
                let (sl, cl) = lam.sin_cos();
                let nu = a / (1.0 - e2 * sp * sp).sqrt();
                let px = nu * cp * cl;
                let py = nu * cp * sl;
                let pz = nu * (1.0 - e2) * sp;
                let n_vec = [cp * cl, cp * sl, sp];
                let to_sat = [sat_pos[0] - px, sat_pos[1] - py, sat_pos[2] - pz];
                if dot3(n_vec, to_sat) < -1.0e-12 * a {
                    return (f64::NAN, f64::NAN);
                }
                let s_vec = [-to_sat[0], -to_sat[1], -to_sat[2]];
                let s1 = -dot3(s_vec, u_sub);
                let s2 = dot3(s_vec, e_east);
                let s3 = dot3(s_vec, e_north);
                if s1 <= 0.0 {
                    return (f64::NAN, f64::NAN);
                }
                match sweep_axis {
                    SpaceViewSweep::Y => {
                        let x = s2.atan2(s1);
                        let y = s3.atan2(s1.hypot(s2));
                        (x, y)
                    }
                    SpaceViewSweep::X => {
                        let x = s2.atan2(s1.hypot(s3));
                        let y = s3.atan2(s1);
                        (x, y)
                    }
                }
            }
            Self::TransverseMercator {
                lon0_rad,
                e,
                k_a,
                y_0,
                ref alpha,
                ..
            } => forward_transverse_mercator(lat_deg, lon_deg, lon0_rad, e, k_a, y_0, alpha),
            Self::Albers {
                lon0_rad,
                a,
                e,
                e2,
                n,
                c_param,
                rho0_a,
                ..
            } => forward_albers(lat_deg, lon_deg, lon0_rad, a, e, e2, n, c_param, rho0_a),
        }
    }

    #[inline]
    fn inverse_with_rotation(&self, x: f64, y: f64) -> (f64, f64, f64, f64, f64) {
        if !x.is_finite() || !y.is_finite() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        match *self {
            Self::Lambert {
                n,
                inv_af_scale,
                inv_n,
                rho0,
                lon0_rad,
                a,
                e,
                e2,
                ref conformal_coeffs,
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
                let t = (rho * inv_af_scale).powf(inv_n);
                let chi = FRAC_PI_2 - 2.0 * t.atan();
                let phi = conformal_chi_to_phi(chi, e, e2, Some(conformal_coeffs));
                let lam = lon0_rad + theta * inv_n;
                let (st, ct) = theta.sin_cos();
                let m = conformal_m(phi, e2).max(1.0e-12);
                let mf = (n * rho) / (a * m);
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
                ak0,
                k0,
                y_off,
                lon0_rad,
                e,
                e2,
                ref conformal_coeffs,
                ..
            } => {
                let lam = lon0_rad + x / ak0;
                let chi = 2.0 * ((y + y_off) / ak0).exp().atan() - FRAC_PI_2;
                let phi = conformal_chi_to_phi(chi, e, e2, Some(conformal_coeffs));
                let mf = k0 / conformal_m(phi, e2).max(1.0e-12);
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
                a,
                e,
                e2,
                rho_scale,
                k0_pole,
                lon0_rad,
                ref conformal_coeffs,
                ..
            } => {
                let rho = x.hypot(y);
                let chi_hemi = FRAC_PI_2 - 2.0 * (rho / rho_scale).atan();
                let phi = hemi * conformal_chi_to_phi(chi_hemi, e, e2, Some(conformal_coeffs));
                let dlam = if rho < 1.0e-12 {
                    0.0
                } else {
                    x.atan2(-hemi * y)
                };
                let lam = lon0_rad + dlam;
                let theta = hemi * dlam;
                let (st, ct) = theta.sin_cos();
                let mf = if e < 1.0e-12 {
                    (2.0 * k0_pole) / (1.0 + hemi * phi.sin()).max(1.0e-12)
                } else if hemi * phi > 0.0 && phi.cos().abs() <= 1.0e-7 {
                    k0_pole
                } else {
                    rho / (a * conformal_m(phi, e2).max(1.0e-12))
                };
                (
                    phi * RAD2DEG,
                    wrap_lon_deg_0_360(lam * RAD2DEG),
                    ct,
                    -st,
                    mf,
                )
            }
            Self::Rotated { ref q, .. } => {
                let rlon = x * DEG2RAD;
                let rlat = y * DEG2RAD;
                let (srp, crp) = rlat.sin_cos();
                let (srl, crl) = rlon.sin_cos();
                let rr = [crp * crl, crp * srl, srp];
                let rg = matvec3(q, rr);
                let phi = rg[2].clamp(-1.0, 1.0).asin();
                let lam = rg[1].atan2(rg[0]);

                // Rotated-grid east unit vector in geographic Cartesian coordinates
                let e_x_rot = [-srl, crl, 0.0];
                let e_x_geo = matvec3(q, e_x_rot);

                // Geographic local east & north basis vectors
                let (sp, cp) = phi.sin_cos();
                let (sl, cl) = lam.sin_cos();
                let e_lon = [-sl, cl, 0.0];
                let e_lat = [-sp * cl, -sp * sl, cp];
                let c = e_x_geo[0] * e_lon[0] + e_x_geo[1] * e_lon[1] + e_x_geo[2] * e_lon[2];
                let s = e_x_geo[0] * e_lat[0] + e_x_geo[1] * e_lat[1] + e_x_geo[2] * e_lat[2];
                let norm = c.hypot(s);
                let (ca, sa) = if norm < 1.0e-15 || !norm.is_finite() {
                    (1.0, 0.0)
                } else {
                    (c / norm, s / norm)
                };

                (
                    phi * RAD2DEG,
                    wrap_lon_deg_0_360(lam * RAD2DEG),
                    ca,
                    sa,
                    1.0 / crp.max(1.0e-12),
                )
            }
            Self::Laea {
                lon0_rad,
                a,
                e2,
                e,
                qp,
                rq,
                sin_b1,
                cos_b1,
                d_param,
                polar_hemi,
                ..
            } => {
                let (phi, sin_b, dlam, valid) = Self::laea_inverse_rad(
                    x, y, a, e2, e, qp, rq, sin_b1, cos_b1, d_param, polar_hemi,
                );
                if !valid {
                    return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
                }
                let lam = lon0_rad + dlam;
                let (ca, sa) =
                    match Self::laea_jacobian(phi, sin_b, dlam, a, e2, rq, sin_b1, cos_b1, d_param)
                    {
                        Some((j00, j01, j10, j11)) => polar_decomp_cos_sin(j00, j01, j10, j11),
                        None => (1.0, 0.0),
                    };
                (
                    phi * RAD2DEG,
                    wrap_lon_deg_0_360(lam * RAD2DEG),
                    ca,
                    sa,
                    1.0,
                )
            }
            Self::SpaceView { .. } => {
                let Some(sol) = self.space_view_solve(x, y, true) else {
                    return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
                };
                let (sp, cp) = sol.phi.sin_cos();
                let (sl, cl) = sol.lam.sin_cos();
                let tol = 1.0e-15 * sol.a;
                let mf = if sol.c_norm > tol && sol.t > 0.0 && sol.sqrt_disc > 0.0 {
                    sol.altitude * (sol.sqrt_disc / sol.c_norm).sqrt() / sol.t
                } else {
                    0.0
                };
                let e_lon = [-sl, cl, 0.0];
                let e_lat = [-sp * cl, -sp * sl, cp];
                let m00 = dot3(sol.wx, e_lon);
                let m01 = dot3(sol.wy, e_lon);
                let m10 = dot3(sol.wx, e_lat);
                let m11 = dot3(sol.wy, e_lat);
                let (ca, sa) = polar_decomp_cos_sin(m00, m10, m01, m11);

                (
                    sol.phi * RAD2DEG,
                    wrap_lon_deg_0_360(sol.lam * RAD2DEG),
                    ca,
                    sa,
                    mf,
                )
            }
            Self::TransverseMercator {
                lon0_rad,
                k0,
                a,
                e,
                e2,
                k_a,
                y_0,
                ref beta,
                ref conformal_coeffs,
                ..
            } => inverse_transverse_mercator(
                x,
                y,
                lon0_rad,
                k0,
                a,
                e,
                e2,
                k_a,
                y_0,
                beta,
                conformal_coeffs,
            ),
            Self::Albers {
                lon0_rad,
                a,
                e,
                e2,
                n,
                c_param,
                rho0_a,
                qp,
                ..
            } => inverse_albers(x, y, lon0_rad, a, e, e2, n, c_param, rho0_a, qp),
        }
    }

    #[inline]
    fn inverse_latlon_only(&self, x: f64, y: f64) -> (f64, f64) {
        if !x.is_finite() || !y.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        match *self {
            Self::Lambert {
                n,
                inv_af_scale,
                inv_n,
                rho0,
                lon0_rad,
                e,
                e2,
                ref conformal_coeffs,
                ..
            } => {
                let yp = rho0 - y;
                let sgn = if n >= 0.0 { 1.0 } else { -1.0 };
                let rho_abs = x.hypot(yp);
                if rho_abs < 1.0e-12 {
                    return (sgn * 90.0, wrap_lon_deg_0_360(lon0_rad * RAD2DEG));
                }
                let rho = sgn * rho_abs;
                let theta = (sgn * x).atan2(sgn * yp);
                let t = (rho * inv_af_scale).powf(inv_n);
                let chi = FRAC_PI_2 - 2.0 * t.atan();
                let phi = conformal_chi_to_phi(chi, e, e2, Some(conformal_coeffs));
                let lam = lon0_rad + theta * inv_n;
                (phi * RAD2DEG, wrap_lon_deg_0_360(lam * RAD2DEG))
            }
            Self::Mercator {
                ak0,
                y_off,
                lon0_rad,
                e,
                e2,
                ref conformal_coeffs,
                ..
            } => {
                let lam = lon0_rad + x / ak0;
                let chi = 2.0 * ((y + y_off) / ak0).exp().atan() - FRAC_PI_2;
                let phi = conformal_chi_to_phi(chi, e, e2, Some(conformal_coeffs));
                (phi * RAD2DEG, wrap_lon_deg_0_360(lam * RAD2DEG))
            }
            Self::Polar {
                hemi,
                e,
                e2,
                rho_scale,
                lon0_rad,
                ref conformal_coeffs,
                ..
            } => {
                let rho = x.hypot(y);
                let chi_hemi = FRAC_PI_2 - 2.0 * (rho / rho_scale).atan();
                let phi = hemi * conformal_chi_to_phi(chi_hemi, e, e2, Some(conformal_coeffs));
                let dlam = if rho < 1.0e-12 {
                    0.0
                } else {
                    x.atan2(-hemi * y)
                };
                (
                    phi * RAD2DEG,
                    wrap_lon_deg_0_360((lon0_rad + dlam) * RAD2DEG),
                )
            }
            Self::Rotated { ref q, .. } => {
                let rlon = x * DEG2RAD;
                let rlat = y * DEG2RAD;
                let (srp, crp) = rlat.sin_cos();
                let (srl, crl) = rlon.sin_cos();
                let rr = [crp * crl, crp * srl, srp];
                let rg = matvec3(q, rr);
                let phi = rg[2].clamp(-1.0, 1.0).asin();
                let lam = rg[1].atan2(rg[0]);
                (phi * RAD2DEG, wrap_lon_deg_0_360(lam * RAD2DEG))
            }
            Self::Laea {
                lon0_rad,
                a,
                e2,
                e,
                qp,
                rq,
                sin_b1,
                cos_b1,
                d_param,
                polar_hemi,
                ..
            } => {
                let (phi, _, dlam, valid) = Self::laea_inverse_rad(
                    x, y, a, e2, e, qp, rq, sin_b1, cos_b1, d_param, polar_hemi,
                );
                if !valid {
                    return (f64::NAN, f64::NAN);
                }
                (
                    phi * RAD2DEG,
                    wrap_lon_deg_0_360((lon0_rad + dlam) * RAD2DEG),
                )
            }
            Self::SpaceView { .. } => self.space_view_ray_latlon(x, y),
            Self::TransverseMercator {
                lon0_rad,
                e,
                e2,
                k_a,
                y_0,
                ref beta,
                ref conformal_coeffs,
                ..
            } => inverse_transverse_mercator_latlon_only(
                x,
                y,
                lon0_rad,
                e,
                e2,
                k_a,
                y_0,
                beta,
                conformal_coeffs,
            ),
            Self::Albers {
                lon0_rad,
                a,
                e,
                e2,
                n,
                c_param,
                rho0_a,
                qp,
                ..
            } => inverse_albers_latlon_only(x, y, lon0_rad, a, e, e2, n, c_param, rho0_a, qp),
        }
    }

    #[inline]
    fn space_view_ray_latlon(&self, x: f64, y: f64) -> (f64, f64) {
        let Self::SpaceView {
            a,
            gamma,
            sat_pos,
            u_sub,
            e_east,
            e_north,
            sweep_axis,
            ..
        } = *self
        else {
            return (f64::NAN, f64::NAN);
        };
        if !x.is_finite() || !y.is_finite() || x.abs() >= FRAC_PI_2 || y.abs() >= FRAC_PI_2 {
            return (f64::NAN, f64::NAN);
        }
        let (sx, cx) = x.sin_cos();
        let (sy, cy) = y.sin_cos();
        let (c1, c2, c3) = match sweep_axis {
            SpaceViewSweep::Y => (cy * cx, cy * sx, sy),
            SpaceViewSweep::X => (cx * cy, sx, cx * sy),
        };
        let d = [
            -c1 * u_sub[0] + c2 * e_east[0] + c3 * e_north[0],
            -c1 * u_sub[1] + c2 * e_east[1] + c3 * e_north[1],
            -c1 * u_sub[2] + c2 * e_east[2] + c3 * e_north[2],
        ];
        let a_q = 1.0 + (gamma - 1.0) * d[2] * d[2];
        let b_h = sat_pos[0] * d[0] + sat_pos[1] * d[1] + gamma * sat_pos[2] * d[2];
        let c_q =
            sat_pos[0] * sat_pos[0] + sat_pos[1] * sat_pos[1] + gamma * sat_pos[2] * sat_pos[2]
                - a * a;
        let mut disc = b_h * b_h - a_q * c_q;
        if disc < 1.0e-2 * a * a * a_q {
            let cx_d = sat_pos[1] * d[2] - sat_pos[2] * d[1];
            let cy_d = sat_pos[2] * d[0] - sat_pos[0] * d[2];
            let cz_d = sat_pos[0] * d[1] - sat_pos[1] * d[0];
            let cross_norm = (gamma * (cx_d * cx_d + cy_d * cy_d) + cz_d * cz_d).sqrt();
            let a_sqrt_aq = a * a_q.sqrt();
            disc = (a_sqrt_aq - cross_norm) * (a_sqrt_aq + cross_norm);
        }
        if disc < 0.0 || b_h >= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let t = c_q / (-b_h + disc.sqrt());
        let px = sat_pos[0] + t * d[0];
        let py = sat_pos[1] + t * d[1];
        let pz = sat_pos[2] + t * d[2];
        let phi = (gamma * pz).atan2(px.hypot(py));
        let lam = py.atan2(px);
        (phi * RAD2DEG, wrap_lon_deg_0_360(lam * RAD2DEG))
    }

    #[inline]
    fn space_view_solve(&self, x: f64, y: f64, need_angles: bool) -> Option<SpaceViewSolution> {
        let Self::SpaceView {
            a,
            gamma,
            altitude,
            sat_pos,
            u_sub,
            e_east,
            e_north,
            sweep_axis,
            ..
        } = *self
        else {
            return None;
        };
        if !x.is_finite() || !y.is_finite() || x.abs() >= FRAC_PI_2 || y.abs() >= FRAC_PI_2 {
            return None;
        }
        let (sx, cx) = x.sin_cos();
        let (sy, cy) = y.sin_cos();
        let (d1, d2, d3, dd1_dx, dd2_dx, dd3_dx, dd1_dy, dd2_dy, dd3_dy) = match sweep_axis {
            SpaceViewSweep::Y => (
                cy * cx,
                cy * sx,
                sy,
                -cy * sx,
                cy * cx,
                0.0,
                -sy * cx,
                -sy * sx,
                cy,
            ),
            SpaceViewSweep::X => (
                cx * cy,
                sx,
                cx * sy,
                -sx * cy,
                cx,
                -sx * sy,
                -cx * sy,
                0.0,
                cx * cy,
            ),
        };
        let to_ecef = |c1: f64, c2: f64, c3: f64| -> [f64; 3] {
            [
                -c1 * u_sub[0] + c2 * e_east[0] + c3 * e_north[0],
                -c1 * u_sub[1] + c2 * e_east[1] + c3 * e_north[1],
                -c1 * u_sub[2] + c2 * e_east[2] + c3 * e_north[2],
            ]
        };
        let d = to_ecef(d1, d2, d3);
        let dd_dx = to_ecef(dd1_dx, dd2_dx, dd3_dx);
        let dd_dy = to_ecef(dd1_dy, dd2_dy, dd3_dy);

        let a_q = 1.0 + (gamma - 1.0) * d[2] * d[2];
        let b_h = sat_pos[0] * d[0] + sat_pos[1] * d[1] + gamma * sat_pos[2] * d[2];
        let c_q =
            sat_pos[0] * sat_pos[0] + sat_pos[1] * sat_pos[1] + gamma * sat_pos[2] * sat_pos[2]
                - a * a;
        let mut disc = b_h * b_h - a_q * c_q;
        if disc < 1.0e-2 * a * a * a_q {
            let cx_d = sat_pos[1] * d[2] - sat_pos[2] * d[1];
            let cy_d = sat_pos[2] * d[0] - sat_pos[0] * d[2];
            let cz_d = sat_pos[0] * d[1] - sat_pos[1] * d[0];
            let cross_norm = (gamma * (cx_d * cx_d + cy_d * cy_d) + cz_d * cz_d).sqrt();
            let a_sqrt_aq = a * a_q.sqrt();
            disc = (a_sqrt_aq - cross_norm) * (a_sqrt_aq + cross_norm);
        }
        if disc < 0.0 || b_h >= 0.0 {
            return None;
        }
        let sqrt_disc = disc.sqrt();
        let t = c_q / (-b_h + sqrt_disc);
        let px = sat_pos[0] + t * d[0];
        let py = sat_pos[1] + t * d[1];
        let pz = sat_pos[2] + t * d[2];
        let (phi, lam) = if need_angles {
            let rho = px.hypot(py);
            ((gamma * pz).atan2(rho), py.atan2(px))
        } else {
            (0.0, 0.0)
        };

        let g_vec = [px, py, gamma * pz];
        let g_ddx = dot3(g_vec, dd_dx);
        let g_ddy = dot3(g_vec, dd_dy);
        let wx = [
            sqrt_disc * dd_dx[0] + g_ddx * d[0],
            sqrt_disc * dd_dx[1] + g_ddx * d[1],
            sqrt_disc * dd_dx[2] + g_ddx * d[2],
        ];
        let wy = [
            sqrt_disc * dd_dy[0] + g_ddy * d[0],
            sqrt_disc * dd_dy[1] + g_ddy * d[1],
            sqrt_disc * dd_dy[2] + g_ddy * d[2],
        ];
        // On the interior disk a single cross3(wx, wy) suffices; near the limb factor
        // sqrt_disc out of wx x wy algebraically to prevent catastrophic cancellation:
        // wx x wy = sqrt_disc * (sqrt_disc * (dd_dx x dd_dy) + g_ddy * (dd_dx x d) - g_ddx * (dd_dy x d))
        let c_norm = if sqrt_disc > 1.0e-3 * a {
            let c = cross3(wx, wy);
            (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() / sqrt_disc
        } else {
            let c_xy = cross3(dd_dx, dd_dy);
            let c_xd = cross3(dd_dx, d);
            let c_yd = cross3(dd_dy, d);
            let c_red = [
                sqrt_disc * c_xy[0] + g_ddy * c_xd[0] - g_ddx * c_yd[0],
                sqrt_disc * c_xy[1] + g_ddy * c_xd[1] - g_ddx * c_yd[1],
                sqrt_disc * c_xy[2] + g_ddy * c_xd[2] - g_ddx * c_yd[2],
            ];
            (c_red[0] * c_red[0] + c_red[1] * c_red[1] + c_red[2] * c_red[2]).sqrt()
        };
        Some(SpaceViewSolution {
            phi,
            lam,
            wx,
            wy,
            c_norm,
            t,
            sqrt_disc,
            altitude,
            a,
        })
    }

    #[inline]
    fn space_view_scale_factors(&self, x: f64, y: f64) -> (f64, f64) {
        let Some(sol) = self.space_view_solve(x, y, false) else {
            return (f64::NAN, f64::NAN);
        };
        let s1 = dot3(sol.wx, sol.wx) + dot3(sol.wy, sol.wy);
        let det_m = sol.sqrt_disc * sol.c_norm;
        let sum_sig = (s1 + 2.0 * det_m).max(0.0).sqrt();
        let diff_sig = (s1 - 2.0 * det_m).max(0.0).sqrt();
        let sig_max = 0.5 * (sum_sig + diff_sig);
        let tol = 1.0e-15 * sol.a;
        if sig_max > tol && sol.c_norm > tol && sol.t > 0.0 {
            let h = sol.altitude * sol.sqrt_disc / (sol.t * sig_max);
            // Using sig_min = det_m / sig_max = (sqrt_disc * c_norm) / sig_max cancels sqrt_disc
            // analytically so tangential scale factor k stays smooth and finite up to the limb.
            let k = sol.altitude * sig_max / (sol.t * sol.c_norm);
            (h, k)
        } else {
            (0.0, 0.0)
        }
    }
}

#[derive(Clone, Copy)]
struct SpaceViewSolution {
    phi: f64,
    lam: f64,
    wx: [f64; 3],
    wy: [f64; 3],
    c_norm: f64,
    t: f64,
    sqrt_disc: f64,
    altitude: f64,
    a: f64,
}

#[allow(clippy::too_many_arguments)]
fn prepare_transverse_mercator(
    lat0_deg: f64,
    lon0_deg: f64,
    k0: f64,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    x0: f64,
    y0: f64,
    semi_major_axis: f64,
    semi_minor_axis: f64,
) -> Result<PreparedProjection> {
    if nx == 0 || ny == 0 {
        return Err(FullposError::InvalidGrid(
            "projection grid nx and ny must be positive".to_string(),
        ));
    }
    let (a, b) = validate_figure_axes("TransverseMercator", semi_major_axis, semi_minor_axis)?;
    if !lat0_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || !lon0_deg.is_finite()
        || !k0.is_finite()
        || k0 <= 0.0
    {
        return Err(FullposError::InvalidArgument(
            "TransverseMercator requires lat0_deg in [-90, 90], finite lon0_deg, and k0 > 0"
                .to_string(),
        ));
    }
    let e2 = (1.0 - (b / a) * (b / a)).max(0.0);
    let e = e2.sqrt();
    let n = (a - b) / (a + b);
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n3 * n;
    let n5 = n4 * n;
    let n6 = n5 * n;
    let k_a = k0 * a / (1.0 + n) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
    let alpha = [
        n / 2.0 - 2.0 * n2 / 3.0 + 5.0 * n3 / 16.0 + 41.0 * n4 / 180.0 - 127.0 * n5 / 288.0
            + 7_891.0 * n6 / 37_800.0,
        13.0 * n2 / 48.0 - 3.0 * n3 / 5.0 + 557.0 * n4 / 1_440.0 + 281.0 * n5 / 630.0
            - 1_983_433.0 * n6 / 1_935_360.0,
        61.0 * n3 / 240.0 - 103.0 * n4 / 140.0
            + 15_061.0 * n5 / 26_880.0
            + 167_603.0 * n6 / 181_440.0,
        49_561.0 * n4 / 161_280.0 - 179.0 * n5 / 168.0 + 6_601_661.0 * n6 / 7_257_600.0,
        34_729.0 * n5 / 80_640.0 - 3_418_889.0 * n6 / 1_995_840.0,
        212_378_941.0 * n6 / 319_334_400.0,
    ];
    let beta = [
        n / 2.0 - 2.0 * n2 / 3.0 + 37.0 * n3 / 96.0 - n4 / 360.0 - 81.0 * n5 / 512.0
            + 96_199.0 * n6 / 604_800.0,
        n2 / 48.0 + n3 / 15.0 - 437.0 * n4 / 1_440.0 + 46.0 * n5 / 105.0
            - 1_118_711.0 * n6 / 3_870_720.0,
        17.0 * n3 / 480.0 - 37.0 * n4 / 840.0 - 209.0 * n5 / 4_480.0 + 5_569.0 * n6 / 90_720.0,
        4_397.0 * n4 / 161_280.0 - 11.0 * n5 / 504.0 - 830_251.0 * n6 / 7_257_600.0,
        4_583.0 * n5 / 161_280.0 - 108_847.0 * n6 / 3_991_680.0,
        20_648_693.0 * n6 / 638_668_800.0,
    ];
    let phi_0 = lat0_deg * DEG2RAD;
    let chi_0 = if (phi_0.abs() - FRAC_PI_2).abs() < 1.0e-14 {
        phi_0.signum() * FRAC_PI_2
    } else {
        karney_taup(phi_0, e).atan()
    };
    let y_0 = k_a * krueger_step(chi_0, 0.0, &alpha, 1.0).0;
    let conformal_coeffs = conformal_to_geodetic_coeffs(n);
    Ok(PreparedProjection::TransverseMercator {
        lon0_rad: lon0_deg * DEG2RAD,
        k0,
        a,
        e,
        e2,
        k_a,
        y_0,
        alpha,
        beta,
        conformal_coeffs,
        nx,
        ny,
        dx,
        dy,
        x0,
        y0,
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_albers(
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
    semi_major_axis: f64,
    semi_minor_axis: f64,
) -> Result<PreparedProjection> {
    if nx == 0 || ny == 0 {
        return Err(FullposError::InvalidGrid(
            "projection grid nx and ny must be positive".to_string(),
        ));
    }
    let (a, b) = validate_figure_axes("Albers", semi_major_axis, semi_minor_axis)?;
    if !lat1_deg.is_finite()
        || !lat2_deg.is_finite()
        || !lat0_deg.is_finite()
        || !lon0_deg.is_finite()
        || lat1_deg.abs() > 90.0
        || lat2_deg.abs() > 90.0
        || lat0_deg.abs() > 90.0
    {
        return Err(FullposError::InvalidArgument(
            "Albers latitudes must lie in [-90, 90] and lon0_deg must be finite".to_string(),
        ));
    }
    let e2 = (1.0 - (b / a) * (b / a)).max(0.0);
    let e = e2.sqrt();
    let phi1 = lat1_deg * DEG2RAD;
    let phi2 = lat2_deg * DEG2RAD;
    let phi0 = lat0_deg * DEG2RAD;
    let m1 = conformal_m(phi1, e2);
    let q1 = authalic_q(phi1, e, e2);
    let n = if (lat1_deg - lat2_deg).abs() <= 1.0e-11 {
        phi1.sin()
    } else {
        let m2 = conformal_m(phi2, e2);
        let q2 = authalic_q(phi2, e, e2);
        (m1 * m1 - m2 * m2) / (q2 - q1)
    };
    if !n.is_finite() || n.abs() < 1.0e-10 {
        return Err(FullposError::InvalidArgument(
            "Albers standard parallels produce degenerate cone constant n == 0".to_string(),
        ));
    }
    let c_param = m1 * m1 + n * q1;
    let q0 = authalic_q(phi0, e, e2);
    let rad0_raw = c_param - n * q0;
    let rad0 = if (-1.0e-12..0.0).contains(&rad0_raw) {
        0.0
    } else if rad0_raw < 0.0 {
        return Err(FullposError::InvalidArgument(
            "Albers origin latitude is outside projection domain".to_string(),
        ));
    } else {
        rad0_raw
    };
    let rho0_a = rad0.sqrt() / n;
    let qp = if e2 < 1.0e-15 {
        2.0
    } else {
        authalic_q(FRAC_PI_2, e, e2)
    };
    Ok(PreparedProjection::Albers {
        lon0_rad: lon0_deg * DEG2RAD,
        a,
        e,
        e2,
        n,
        c_param,
        rho0_a,
        qp,
        nx,
        ny,
        dx,
        dy,
        x0,
        y0,
    })
}

#[inline(never)]
fn forward_transverse_mercator(
    lat_deg: f64,
    lon_deg: f64,
    lon0_rad: f64,
    e: f64,
    k_a: f64,
    y_0: f64,
    alpha: &[f64; 6],
) -> (f64, f64) {
    if !lat_deg.is_finite() || !lon_deg.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let phi = lat_deg * DEG2RAD;
    let dlam = wrap_lon_rad_pm_pi(lon_deg * DEG2RAD - lon0_rad);
    // Equatorial elliptic branch cut: on an ellipsoid (e > 0), the conformal TM branch cut
    // starts along the equator at |dlam| >= (1 - e) * pi/2 (~82.6 deg on WGS84).
    if e > 1.0e-12 && phi.abs() < 2.0 * DEG2RAD && dlam.abs() >= (1.0 - e) * FRAC_PI_2 {
        return (f64::NAN, f64::NAN);
    }
    let (sl, cl) = dlam.sin_cos();
    let (xi0, eta0) = if (phi.abs() - FRAC_PI_2).abs() < 1.0e-14 {
        (phi.signum() * FRAC_PI_2, 0.0)
    } else {
        let taup = karney_taup(phi, e);
        (taup.atan2(cl), (sl / taup.hypot(cl)).asinh())
    };
    if !eta0.is_finite() || eta0.abs() > 10.0 {
        return (f64::NAN, f64::NAN);
    }
    let (xi, eta) = krueger_step(xi0, eta0, alpha, 1.0);
    if !xi.is_finite() || !eta.is_finite() || eta.abs() > 10.0 {
        return (f64::NAN, f64::NAN);
    }
    let x = k_a * eta;
    let y = k_a * xi - y_0;
    if !x.is_finite() || !y.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    (x, y)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn forward_albers(
    lat_deg: f64,
    lon_deg: f64,
    lon0_rad: f64,
    a: f64,
    e: f64,
    e2: f64,
    n: f64,
    c_param: f64,
    rho0_a: f64,
) -> (f64, f64) {
    if !lat_deg.is_finite() || !lon_deg.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let phi = lat_deg * DEG2RAD;
    let c_raw = c_param - n * authalic_q(phi, e, e2);
    let c = if (-1.0e-12..0.0).contains(&c_raw) {
        0.0
    } else if c_raw < 0.0 {
        return (f64::NAN, f64::NAN);
    } else {
        c_raw
    };
    if c == 0.0 {
        return (0.0, a * rho0_a);
    }
    let rho_a = c.sqrt() / n;
    let theta = n * wrap_lon_rad_pm_pi(lon_deg * DEG2RAD - lon0_rad);
    let (st, ct) = theta.sin_cos();
    (a * rho_a * st, a * (rho0_a - rho_a * ct))
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn inverse_transverse_mercator(
    x: f64,
    y: f64,
    lon0_rad: f64,
    k0: f64,
    a: f64,
    e: f64,
    e2: f64,
    k_a: f64,
    y_0: f64,
    beta: &[f64; 6],
    conformal_coeffs: &[f64; 6],
) -> (f64, f64, f64, f64, f64) {
    if !x.is_finite() || !y.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let xi_arg = (y + y_0) / k_a;
    let eta_arg = x / k_a;
    if eta_arg.abs() > 10.0 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let (xi, eta, p_d, q_d) = krueger_inv_with_deriv(xi_arg, eta_arg, beta);
    if !xi.is_finite() || !eta.is_finite() || eta.abs() > 10.0 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let (sxi, cxi) = xi.sin_cos();
    let (sh_eta, ch_eta) = (eta.sinh(), eta.cosh());
    let chi = sxi.atan2(sh_eta.hypot(cxi));
    let lam = lon0_rad + sh_eta.atan2(cxi);
    let phi = conformal_chi_to_phi(chi, e, e2, Some(conformal_coeffs));

    let r_den = sh_eta * sh_eta + cxi * cxi;
    let (sp, cp) = phi.sin_cos();
    let (ca, sa) = if cp < 1.0e-12 || r_den < 1.0e-24 {
        (1.0, 0.0)
    } else {
        let inv_sq = 1.0 / r_den.sqrt();
        let a_m = cxi * inv_sq;
        let b_m = sxi * sh_eta * inv_sq / ch_eta;
        let east = -b_m * q_d + a_m * p_d;
        let north = -a_m * q_d - b_m * p_d;
        let norm = east.hypot(north).max(1.0e-15);
        (east / norm, north / norm)
    };
    let mf = if cp < 1.0e-12 || r_den < 1.0e-24 {
        k0
    } else {
        (k_a / a) * (1.0 - e2 * sp * sp).sqrt() / cp * r_den.sqrt() / p_d.hypot(q_d)
    };
    (phi * RAD2DEG, wrap_lon_deg_0_360(lam * RAD2DEG), ca, sa, mf)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn inverse_transverse_mercator_latlon_only(
    x: f64,
    y: f64,
    lon0_rad: f64,
    e: f64,
    e2: f64,
    k_a: f64,
    y_0: f64,
    beta: &[f64; 6],
    conformal_coeffs: &[f64; 6],
) -> (f64, f64) {
    if !x.is_finite() || !y.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let xi_arg = (y + y_0) / k_a;
    let eta_arg = x / k_a;
    if eta_arg.abs() > 10.0 {
        return (f64::NAN, f64::NAN);
    }
    let (xi, eta) = krueger_step(xi_arg, eta_arg, beta, -1.0);
    if !xi.is_finite() || !eta.is_finite() || eta.abs() > 10.0 {
        return (f64::NAN, f64::NAN);
    }
    let (sxi, cxi) = xi.sin_cos();
    let sh_eta = eta.sinh();
    let chi = sxi.atan2(sh_eta.hypot(cxi));
    let lam = lon0_rad + sh_eta.atan2(cxi);
    let phi = conformal_chi_to_phi(chi, e, e2, Some(conformal_coeffs));
    (phi * RAD2DEG, wrap_lon_deg_0_360(lam * RAD2DEG))
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn inverse_albers(
    x: f64,
    y: f64,
    lon0_rad: f64,
    a: f64,
    e: f64,
    e2: f64,
    n: f64,
    c_param: f64,
    rho0_a: f64,
    qp: f64,
) -> (f64, f64, f64, f64, f64) {
    if !x.is_finite() || !y.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let mut xa = x / a;
    let mut ya = rho0_a - y / a;
    let mut rho = xa.hypot(ya);
    if rho <= 1.0e-12 {
        let q_apex = c_param / n;
        if q_apex.abs() > qp * (1.0 + 1.0e-12) {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        let lat_deg = if n > 0.0 { 90.0 } else { -90.0 };
        return (
            lat_deg,
            wrap_lon_deg_0_360(lon0_rad * RAD2DEG),
            1.0,
            0.0,
            1.0,
        );
    }
    if n < 0.0 {
        rho = -rho;
        xa = -xa;
        ya = -ya;
    }
    let q = (c_param - rho * rho * n * n) / n;
    if q.abs() > qp * (1.0 + 1.0e-12) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let phi = geodetic_phi_from_q(q.clamp(-qp, qp), qp, e, e2);
    let theta = xa.atan2(ya);
    let lam = lon0_rad + theta / n;
    let (st, ct) = theta.sin_cos();
    (
        phi * RAD2DEG,
        wrap_lon_deg_0_360(lam * RAD2DEG),
        ct,
        -st,
        1.0,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn inverse_albers_latlon_only(
    x: f64,
    y: f64,
    lon0_rad: f64,
    a: f64,
    e: f64,
    e2: f64,
    n: f64,
    c_param: f64,
    rho0_a: f64,
    qp: f64,
) -> (f64, f64) {
    if !x.is_finite() || !y.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mut xa = x / a;
    let mut ya = rho0_a - y / a;
    let mut rho = xa.hypot(ya);
    if rho <= 1.0e-12 {
        let q_apex = c_param / n;
        if q_apex.abs() > qp * (1.0 + 1.0e-12) {
            return (f64::NAN, f64::NAN);
        }
        let lat_deg = if n > 0.0 { 90.0 } else { -90.0 };
        return (lat_deg, wrap_lon_deg_0_360(lon0_rad * RAD2DEG));
    }
    if n < 0.0 {
        rho = -rho;
        xa = -xa;
        ya = -ya;
    }
    let q = (c_param - rho * rho * n * n) / n;
    if q.abs() > qp * (1.0 + 1.0e-12) {
        return (f64::NAN, f64::NAN);
    }
    let phi = geodetic_phi_from_q(q.clamp(-qp, qp), qp, e, e2);
    let theta = xa.atan2(ya);
    let lam = lon0_rad + theta / n;
    (phi * RAD2DEG, wrap_lon_deg_0_360(lam * RAD2DEG))
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn scale_albers(
    x: f64,
    y: f64,
    a: f64,
    e: f64,
    e2: f64,
    n: f64,
    c_param: f64,
    rho0_a: f64,
    qp: f64,
) -> (f64, f64) {
    if !x.is_finite() || !y.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let xa = x / a;
    let ya = rho0_a - y / a;
    let mut rho = xa.hypot(ya);
    if rho <= 1.0e-12 {
        let q_apex = c_param / n;
        if q_apex.abs() > qp * (1.0 + 1.0e-12) {
            return (f64::NAN, f64::NAN);
        }
        let k_pole = n.abs().sqrt();
        return (1.0 / k_pole, k_pole);
    }
    if n < 0.0 {
        rho = -rho;
    }
    let q = (c_param - rho * rho * n * n) / n;
    if q.abs() > qp * (1.0 + 1.0e-12) {
        return (f64::NAN, f64::NAN);
    }
    let phi = geodetic_phi_from_q(q.clamp(-qp, qp), qp, e, e2);
    let m = conformal_m(phi, e2);
    if m <= 1.0e-14 {
        let k_pole = n.abs().sqrt();
        return (1.0 / k_pole, k_pole);
    }
    let k = (n * rho) / m;
    if k <= 1.0e-15 {
        (f64::NAN, f64::NAN)
    } else {
        (1.0 / k, k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mercator_forward_propagates_non_finite_inputs_to_both_coordinates() {
        let spec = ProjectionSpec::Mercator {
            lat_ts_deg: 20.0,
            lat0_deg: 0.0,
            lon0_deg: 10.0,
            nx: 4,
            ny: 4,
            dx: 10_000.0,
            dy: 10_000.0,
            x0: 0.0,
            y0: 0.0,
            semi_major_axis: 6_371_229.0,
            semi_minor_axis: 6_371_229.0,
        };
        let lats = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 30.0, 30.0, 30.0];
        let lons = [10.0, 10.0, 10.0, f64::NAN, f64::INFINITY, 12.0];
        let (xs, ys) = spec.forward(&lats, &lons).unwrap();
        for i in 0..5 {
            assert!(
                xs[i].is_nan() && ys[i].is_nan(),
                "i={i}: ({}, {})",
                xs[i],
                ys[i]
            );
        }
        assert!(xs[5].is_finite() && ys[5].is_finite());
    }

    #[test]
    fn spherical_polar_laea_matches_snyder_and_roundtrips_across_equator() {
        let r = 6_371_229.0_f64;
        for lat0 in [90.0_f64, -90.0_f64] {
            let h = lat0.signum();
            let spec = ProjectionSpec::Laea {
                lat0_deg: lat0,
                lon0_deg: 25.0,
                nx: 5,
                ny: 5,
                dx: 100_000.0,
                dy: 100_000.0,
                x0: -200_000.0,
                y0: -200_000.0,
                semi_major_axis: r,
                semi_minor_axis: r,
            };
            let prep = spec.prepare().unwrap();

            // Near-oblique (|lat0| = 89.99999) and near-spherical ellipsoid continuity
            let spec_oblique = ProjectionSpec::Laea {
                lat0_deg: h * 89.999_99,
                lon0_deg: 25.0,
                nx: 5,
                ny: 5,
                dx: 100_000.0,
                dy: 100_000.0,
                x0: -200_000.0,
                y0: -200_000.0,
                semi_major_axis: r,
                semi_minor_axis: r,
            };
            let spec_near_sph = ProjectionSpec::Laea {
                lat0_deg: lat0,
                lon0_deg: 25.0,
                nx: 5,
                ny: 5,
                dx: 100_000.0,
                dy: 100_000.0,
                x0: -200_000.0,
                y0: -200_000.0,
                semi_major_axis: r,
                semi_minor_axis: r * (1.0 - 1.0e-12),
            };

            let test_lats = [80.0, 60.0, 30.0, 0.001, -0.001, -30.0, -60.0];
            let test_lons = vec![70.0_f64; test_lats.len()];
            let (xs, ys) = spec.forward(&test_lats, &test_lons).unwrap();
            let (ox, oy) = spec_oblique.forward(&test_lats, &test_lons).unwrap();
            let (ex, ey) = spec_near_sph.forward(&test_lats, &test_lons).unwrap();
            let (rt_lats, rt_lons) = spec.inverse(&xs, &ys).unwrap();

            for i in 0..test_lats.len() {
                let phi = test_lats[i] * DEG2RAD;
                let colat = FRAC_PI_2 - h * phi;
                let rho_snyder = 2.0 * r * (0.5 * colat).sin();
                let rho_got = xs[i].hypot(ys[i]);
                assert!(
                    (rho_got - rho_snyder).abs() <= 1.0e-7,
                    "lat0={lat0}, lat={}: rho_got={rho_got}, rho_snyder={rho_snyder}",
                    test_lats[i]
                );
                assert!(
                    (xs[i] - ox[i]).abs() <= 10.0 && (ys[i] - oy[i]).abs() <= 10.0,
                    "lat0={lat0} lat={}: ({}, {}) vs oblique ({}, {})",
                    test_lats[i],
                    xs[i],
                    ys[i],
                    ox[i],
                    oy[i]
                );
                assert!((xs[i] - ex[i]).abs() <= 1.0e-3 && (ys[i] - ey[i]).abs() <= 1.0e-3);

                assert!(
                    (rt_lats[i] - test_lats[i]).abs() <= 1.0e-11,
                    "lat0={lat0}, lat={}: rt_lat={}",
                    test_lats[i],
                    rt_lats[i]
                );
                let dlon = (rt_lons[i] - test_lons[i] + 180.0).rem_euclid(360.0) - 180.0;
                assert!(dlon.abs() <= 1.0e-11, "dlon={dlon}");

                let (scale_h, scale_k) = prep.scale_factors_at_xy(xs[i], ys[i]);
                assert!(
                    (scale_h * scale_k - 1.0).abs() <= 1.0e-12,
                    "lat0={lat0}, lat={}: h*k={}",
                    test_lats[i],
                    scale_h * scale_k
                );
            }

            // Equator continuity: +0.001 deg vs -0.001 deg (indices 3 and 4)
            let rho_pos = xs[3].hypot(ys[3]);
            let rho_neg = xs[4].hypot(ys[4]);
            assert!(
                (rho_pos - rho_neg).abs() < 500.0,
                "equator jump detected: rho_pos={rho_pos}, rho_neg={rho_neg}"
            );
        }
    }

    #[test]
    fn lcc_antipodal_pole_returns_nan_and_space_view_scale_factors_match_jacobian() {
        // 1. Northern LCC (n > 0): +90 -> finite cone apex (0, rho0); -90 -> (NaN, NaN)
        let lcc_n = ProjectionSpec::LambertConformal {
            lat1_deg: 30.0,
            lat2_deg: 60.0,
            lat0_deg: 45.0,
            lon0_deg: 0.0,
            nx: 5,
            ny: 5,
            dx: 50_000.0,
            dy: 50_000.0,
            x0: -100_000.0,
            y0: -100_000.0,
            semi_major_axis: 6_371_229.0,
            semi_minor_axis: 6_371_229.0,
        };
        let (x_np, y_np) = lcc_n.forward(&[90.0], &[0.0]).unwrap();
        let (x_sp, y_sp) = lcc_n.forward(&[-90.0], &[0.0]).unwrap();
        assert!(x_np[0].abs() < 1e-12 && y_np[0].is_finite() && y_np[0] > 0.0);
        assert!(x_sp[0].is_nan() && y_sp[0].is_nan());

        // Southern LCC (n < 0): -90 -> finite cone apex (0, rho0); +90 -> (NaN, NaN)
        let lcc_s = ProjectionSpec::LambertConformal {
            lat1_deg: -30.0,
            lat2_deg: -60.0,
            lat0_deg: -45.0,
            lon0_deg: 0.0,
            nx: 5,
            ny: 5,
            dx: 50_000.0,
            dy: 50_000.0,
            x0: -100_000.0,
            y0: -100_000.0,
            semi_major_axis: 6_371_229.0,
            semi_minor_axis: 6_371_229.0,
        };
        let (xs_np, ys_np) = lcc_s.forward(&[90.0], &[0.0]).unwrap();
        let (xs_sp, ys_sp) = lcc_s.forward(&[-90.0], &[0.0]).unwrap();
        assert!(xs_np[0].is_nan() && ys_np[0].is_nan());
        assert!(xs_sp[0].abs() < 1e-12 && ys_sp[0].is_finite() && ys_sp[0] < 0.0);

        // 2. SpaceView principal scale factors (h, k) vs mf^2 and finite-difference surface Jacobian
        let a = 6_378_169.0_f64;
        let b = 6_356_583.8_f64;
        let sv = ProjectionSpec::SpaceView {
            sat_lon_deg: 0.0,
            sat_lat_deg: 0.0,
            altitude: 35_785_831.0,
            sweep_axis: SpaceViewSweep::Y,
            nx: 11,
            ny: 11,
            dx: 0.03,
            dy: 0.03,
            x0: -0.15,
            y0: -0.15,
            semi_major_axis: a,
            semi_minor_axis: b,
        };
        let prep = sv.prepare().unwrap();
        let (h_grid, k_grid) = sv.grid_scale_factors().unwrap();
        let mf_grid = sv.grid_latlon_and_rotation().unwrap().map_factor;
        for idx in 0..h_grid.len() {
            if mf_grid[idx].is_nan() {
                assert!(h_grid[idx].is_nan() && k_grid[idx].is_nan());
            } else {
                assert!(
                    (h_grid[idx] * k_grid[idx] - mf_grid[idx] * mf_grid[idx]).abs()
                        <= 1.0e-12 + 1.0e-11 * mf_grid[idx] * mf_grid[idx],
                    "h*k != mf^2 at idx={idx}: h={} k={} mf={}",
                    h_grid[idx],
                    k_grid[idx],
                    mf_grid[idx]
                );
            }
        }
        // Off-nadir point (0.10, 0.06): h < k, and matches centered finite-difference Jacobian
        let x0 = 0.10_f64;
        let y0 = 0.06_f64;
        let (h_off, k_off) = prep.scale_factors_at_xy(x0, y0);
        assert!(h_off < k_off);
        let (_, _, _, _, mf_off) = prep.inverse_with_rotation(x0, y0);
        assert!((h_off * k_off - mf_off * mf_off).abs() <= 1.0e-12);

        let eps = 1.0e-6_f64;
        let e2 = 1.0 - (b * b) / (a * a);
        let to_ecef_pt = |lat_deg: f64, lon_deg: f64| -> [f64; 3] {
            let phi = lat_deg * DEG2RAD;
            let lam = lon_deg * DEG2RAD;
            let (sp, cp) = phi.sin_cos();
            let (sl, cl) = lam.sin_cos();
            let nu = a / (1.0 - e2 * sp * sp).sqrt();
            [nu * cp * cl, nu * cp * sl, nu * (1.0 - e2) * sp]
        };
        let (la_xp, lo_xp, _, _, _) = prep.inverse_with_rotation(x0 + eps, y0);
        let (la_xm, lo_xm, _, _, _) = prep.inverse_with_rotation(x0 - eps, y0);
        let (la_yp, lo_yp, _, _, _) = prep.inverse_with_rotation(x0, y0 + eps);
        let (la_ym, lo_ym, _, _, _) = prep.inverse_with_rotation(x0, y0 - eps);
        let p_xp = to_ecef_pt(la_xp, lo_xp);
        let p_xm = to_ecef_pt(la_xm, lo_xm);
        let p_yp = to_ecef_pt(la_yp, lo_yp);
        let p_ym = to_ecef_pt(la_ym, lo_ym);
        let alt = 35_785_831.0_f64;
        let jx = [
            (p_xp[0] - p_xm[0]) / (2.0 * eps * alt),
            (p_xp[1] - p_xm[1]) / (2.0 * eps * alt),
            (p_xp[2] - p_xm[2]) / (2.0 * eps * alt),
        ];
        let jy = [
            (p_yp[0] - p_ym[0]) / (2.0 * eps * alt),
            (p_yp[1] - p_ym[1]) / (2.0 * eps * alt),
            (p_yp[2] - p_ym[2]) / (2.0 * eps * alt),
        ];
        let s1 = dot3(jx, jx) + dot3(jy, jy);
        let c = cross3(jx, jy);
        let det = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        let sig_min_inv = 0.5 * ((s1 + 2.0 * det).sqrt() - (s1 - 2.0 * det).sqrt());
        let sig_max_inv = 0.5 * ((s1 + 2.0 * det).sqrt() + (s1 - 2.0 * det).sqrt());
        let fd_h = 1.0 / sig_max_inv;
        let fd_k = 1.0 / sig_min_inv;
        assert!((h_off - fd_h).abs() <= 1.0e-8, "h={h_off} vs fd={fd_h}");
        assert!((k_off - fd_k).abs() <= 1.0e-8, "k={k_off} vs fd={fd_k}");
    }

    #[test]
    fn rotated_angle_identity_lambert_pole_tmerc_and_albers() {
        // 1. Rotation::inv (-90, 10, 10) must be exact identity everywhere.
        let rot_id = ProjectionSpec::RotatedLatLon {
            south_pole_lat_deg: -90.0,
            south_pole_lon_deg: 10.0,
            angle_of_rotation_deg: 10.0,
            rlat_start_deg: -20.0,
            rlon_start_deg: -15.0,
            dlat_deg: 10.0,
            dlon_deg: 15.0,
            nx: 3,
            ny: 5,
        };
        let g = rot_id.grid_latlon_and_rotation().unwrap();
        for iy in 0..5 {
            for ix in 0..3 {
                let idx = iy * 3 + ix;
                let exp_lat = -20.0 + (iy as f64) * 10.0;
                let exp_lon = wrap_lon_deg_0_360(-15.0 + (ix as f64) * 15.0);
                assert!((g.lats_deg[idx] - exp_lat).abs() <= 1.0e-12);
                assert!((g.lons_deg[idx] - exp_lon).abs() <= 1.0e-12);
                assert!((g.cos_alpha[idx] - 1.0).abs() <= 1.0e-12);
                assert!(g.sin_alpha[idx].abs() <= 1.0e-12);
            }
        }
        let rot_nz = ProjectionSpec::RotatedLatLon {
            south_pole_lat_deg: -42.0,
            south_pole_lon_deg: 18.0,
            angle_of_rotation_deg: 27.5,
            rlat_start_deg: -5.0,
            rlon_start_deg: -5.0,
            dlat_deg: 2.5,
            dlon_deg: 2.5,
            nx: 5,
            ny: 5,
        };
        let dlon_deg = |a: f64, b: f64| (a - b + 540.0).rem_euclid(360.0) - 180.0;
        let g_nz = rot_nz.grid_latlon_and_rotation().unwrap();
        let (rx, ry) = rot_nz.forward(&g_nz.lats_deg, &g_nz.lons_deg).unwrap();
        let (la2, lo2) = rot_nz.inverse(&rx, &ry).unwrap();
        for idx in 0..g_nz.lats_deg.len() {
            assert!((la2[idx] - g_nz.lats_deg[idx]).abs() <= 1.0e-11);
            assert!(dlon_deg(lo2[idx], g_nz.lons_deg[idx]).abs() <= 1.0e-11);
        }

        // 2. Unrotated Lambert south-pole guard.
        assert!(validate_unrotated_lambert_south_pole(-90.0, 0.0).is_ok());
        assert!(validate_unrotated_lambert_south_pole(0.0, 0.0).is_ok());
        assert!(validate_unrotated_lambert_south_pole(-90.0, 360.0).is_ok());
        assert!(validate_unrotated_lambert_south_pole(-80.0, 0.0).is_err());
        assert!(validate_unrotated_lambert_south_pole(-90.0, 15.0).is_err());
        assert!(validate_unrotated_lambert_south_pole(f64::NAN, 0.0).is_err());

        // 3. Transverse Mercator (WGS84, k0=0.9996) roundtrip + scale + rotation check.
        let a_wgs = 6_378_137.0_f64;
        let b_wgs = 6_356_752.314_245_179_f64;
        let tmerc = ProjectionSpec::TransverseMercator {
            lat0_deg: 10.0,
            lon0_deg: 9.0,
            k0: 0.9996,
            nx: 7,
            ny: 7,
            dx: 50_000.0,
            dy: 50_000.0,
            x0: 350_000.0,
            y0: 4_000_000.0,
            semi_major_axis: a_wgs,
            semi_minor_axis: b_wgs,
        };
        let tm_geom = tmerc.grid_latlon_and_rotation().unwrap();
        let (tm_x, tm_y) = tmerc.forward(&tm_geom.lats_deg, &tm_geom.lons_deg).unwrap();
        let (tm_la, tm_lo) = tmerc.inverse(&tm_x, &tm_y).unwrap();
        for idx in 0..tm_geom.lats_deg.len() {
            assert!((tm_la[idx] - tm_geom.lats_deg[idx]).abs() <= 1.0e-8);
            assert!(dlon_deg(tm_lo[idx], tm_geom.lons_deg[idx]).abs() <= 1.0e-8);
        }
        let tm_prep = tmerc.prepare().unwrap();
        let (tx0, ty0) = tm_prep.forward_point(10.0, 9.0);
        assert!(tx0.abs() <= 1.0e-9 && ty0.abs() <= 1.0e-9);
        let (_, _, _, _, mf_origin) = tm_prep.inverse_with_rotation(tx0, ty0);
        assert!((mf_origin - 0.9996).abs() <= 1.0e-12);

        // Centered finite-difference check for Transverse Mercator rotation & scale factor.
        let eps = 1.0e-5_f64;
        let la_c = 42.0_f64;
        let lo_c = 13.5_f64;
        let (xc, yc) = tm_prep.forward_point(la_c, lo_c);
        let (_, _, ca_c, sa_c, mf_c) = tm_prep.inverse_with_rotation(xc, yc);
        let (xp, yp) = tm_prep.forward_point(la_c, lo_c + eps);
        let (xm, ym) = tm_prep.forward_point(la_c, lo_c - eps);
        let dx_dlon = (xp - xm) / (2.0 * eps * DEG2RAD);
        let dy_dlon = (yp - ym) / (2.0 * eps * DEG2RAD);
        let e2_wgs = 1.0 - (b_wgs / a_wgs).powi(2);
        let sp = (la_c * DEG2RAD).sin();
        let nu = a_wgs / (1.0 - e2_wgs * sp * sp).sqrt();
        let ds_dlon = nu * (la_c * DEG2RAD).cos();
        let fd_mf = dx_dlon.hypot(dy_dlon) / ds_dlon;
        let fd_ca = dx_dlon / dx_dlon.hypot(dy_dlon);
        let fd_sa = -dy_dlon / dx_dlon.hypot(dy_dlon);
        assert!((mf_c - fd_mf).abs() <= 1.0e-7, "mf={mf_c} vs fd={fd_mf}");
        assert!((ca_c - fd_ca).abs() <= 1.0e-7, "ca={ca_c} vs fd={fd_ca}");
        assert!((sa_c - fd_sa).abs() <= 1.0e-7, "sa={sa_c} vs fd={fd_sa}");

        // 4. Albers Equal-Area (secant NH + SH + tangent): roundtrip, h*k == 1, cone apex NaN.
        for &(l1, l2, l0, lon0) in &[
            (29.5, 45.5, 37.5, -96.0),
            (45.0, 45.0, 45.0, 10.0),
            (-30.0, -60.0, -45.0, 135.0),
        ] {
            let aea = ProjectionSpec::Albers {
                lat1_deg: l1,
                lat2_deg: l2,
                lat0_deg: l0,
                lon0_deg: lon0,
                nx: 5,
                ny: 5,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -100_000.0,
                y0: -100_000.0,
                semi_major_axis: a_wgs,
                semi_minor_axis: b_wgs,
            };
            let ag = aea.grid_latlon_and_rotation().unwrap();
            let (ax, ay) = aea.forward(&ag.lats_deg, &ag.lons_deg).unwrap();
            let (ala, alo) = aea.inverse(&ax, &ay).unwrap();
            for idx in 0..ag.lats_deg.len() {
                assert!((ala[idx] - ag.lats_deg[idx]).abs() <= 1.0e-8);
                assert!(dlon_deg(alo[idx], ag.lons_deg[idx]).abs() <= 1.0e-8);
            }
            let (ah, ak) = aea.grid_scale_factors().unwrap();
            for (&hi, &ki) in ah.iter().zip(ak.iter()) {
                assert!((hi * ki - 1.0).abs() <= 1.0e-12);
            }
            let ap = aea.prepare().unwrap();
            let (sx, sy) = ap.forward_point(l1, lon0 + 5.0);
            let (sh, sk) = ap.scale_factors_at_xy(sx, sy);
            assert!((sh - 1.0).abs() <= 1.0e-11 && (sk - 1.0).abs() <= 1.0e-11);
        }

        // Verify non-polar Albers cone apex (rho = 0) yields NaN rather than false pole.
        let aea_nonpolar = ProjectionSpec::Albers {
            lat1_deg: 29.5,
            lat2_deg: 45.5,
            lat0_deg: 37.5,
            lon0_deg: -96.0,
            nx: 1,
            ny: 1,
            dx: 1_000.0,
            dy: 1_000.0,
            x0: 0.0,
            y0: 0.0,
            semi_major_axis: a_wgs,
            semi_minor_axis: b_wgs,
        }
        .prepare()
        .unwrap();
        let rho0_m = match aea_nonpolar {
            PreparedProjection::Albers { a, rho0_a, .. } => a * rho0_a,
            _ => unreachable!(),
        };
        let (apex_la, apex_lo, _, _, _) = aea_nonpolar.inverse_with_rotation(0.0, rho0_m);
        assert!(apex_la.is_nan() && apex_lo.is_nan());
    }

    #[test]
    fn clenshaw_conformal_and_authalic_helpers_and_karney_taup_accuracy() {
        let wgs84_e2 = 1.0 - (6_356_752.314_245_179_f64 / 6_378_137.0_f64).powi(2);
        let grs80_e2 = 1.0 - (6_356_752.314_140_356_f64 / 6_378_137.0_f64).powi(2);

        for &e2 in &[0.0_f64, wgs84_e2, grs80_e2, 0.045, 0.12] {
            let e = e2.sqrt();
            let qp = if e2 < 1.0e-15 {
                2.0
            } else {
                authalic_q(FRAC_PI_2, e, e2)
            };
            for deg in (-89_i32..=89_i32).step_by(7) {
                let phi = (deg as f64) * DEG2RAD;
                // Karney tau' vs conformal_t: tan(chi) == (1 - t^2) / (2 * t)
                let t = conformal_t(phi, e);
                let chi_ref = FRAC_PI_2 - 2.0 * t.atan();
                let chi_taup = karney_taup(phi, e).atan();
                assert!(
                    (chi_taup - chi_ref).abs() <= 1.0e-15,
                    "e2={e2}, deg={deg}: chi_taup={chi_taup} vs chi_ref={chi_ref}"
                );

                // conformal_phi 6th-order Karney Clenshaw roundtrip accuracy
                let phi_c = conformal_phi(t, e);
                let tol_c = if e2 < 0.02 {
                    1.0e-15
                } else if e2 < 0.05 {
                    1.0e-11
                } else {
                    1.0e-13
                };
                assert!(
                    (phi_c - phi).abs() <= tol_c,
                    "conformal_phi e2={e2}, deg={deg}: err={}",
                    (phi_c - phi).abs()
                );
                if e2 < 0.02 {
                    assert!(
                        (phi_c - phi).abs() * RAD2DEG < 1.0e-13,
                        "conformal_phi deg err >= 1e-13: {}",
                        (phi_c - phi).abs() * RAD2DEG
                    );
                }

                // geodetic_phi_from_q: 3-term Clenshaw + 1 Newton polish reaches <= 1e-15
                // forward-residual everywhere (angle error scaled by 1/cos(phi) conditioning).
                let q = authalic_q(phi, e, e2);
                let phi_q = geodetic_phi_from_q(q, qp, e, e2);
                let tol_q = (1.0e-15 / phi.cos()).max(1.0e-15);
                assert!(
                    (phi_q - phi).abs() <= tol_q,
                    "geodetic_phi_from_q e2={e2}, deg={deg}: err={}",
                    (phi_q - phi).abs()
                );
                assert!(
                    (authalic_q(phi_q, e, e2) - q).abs() <= 1.0e-15,
                    "geodetic_phi_from_q residual e2={e2}, deg={deg}"
                );
            }
        }
    }

    #[test]
    fn polar_secant_albers_tmerc_branch_cut_and_hoisted_inverse_parity() {
        let figures = [
            ("sphere", 6_371_229.0_f64, 6_371_229.0_f64),
            ("WGS84", 6_378_137.0_f64, 6_356_752.314_245_179_f64),
            ("GRS80", 6_378_137.0_f64, 6_356_752.314_140_356_f64),
        ];

        // 1. Polar-secant Albers: lat2 = ±90 deg with lat0 = ±90 deg and oblique lat0.
        for &(label, a, b) in &figures {
            for &(lat1, lat2, lat0) in &[
                (60.0_f64, 90.0_f64, 90.0_f64),
                (60.0, 90.0, 45.0),
                (-60.0, -90.0, -90.0),
                (-60.0, -90.0, -45.0),
            ] {
                let spec = ProjectionSpec::Albers {
                    lat1_deg: lat1,
                    lat2_deg: lat2,
                    lat0_deg: lat0,
                    lon0_deg: 15.0,
                    nx: 3,
                    ny: 3,
                    dx: 50_000.0,
                    dy: 50_000.0,
                    x0: -50_000.0,
                    y0: -50_000.0,
                    semi_major_axis: a,
                    semi_minor_axis: b,
                };
                let prep = spec.prepare().unwrap();
                let (n_val, rho0_a) = match prep {
                    PreparedProjection::Albers { n, rho0_a, .. } => (n, rho0_a),
                    _ => unreachable!(),
                };
                let (px, py) = prep.forward_point(lat2, 123.0);
                assert!(
                    px.abs() <= 1.0e-12 && (py - a * rho0_a).abs() <= 1.0e-9,
                    "{label} ({lat1}, {lat2}, {lat0}): ({px}, {py}) vs (0, {})",
                    a * rho0_a
                );
                let (h_pole, k_pole) = prep.scale_factors_at_xy(px, py);
                assert!(
                    (h_pole - 1.0 / n_val.abs().sqrt()).abs() <= 1.0e-12
                        && (k_pole - n_val.abs().sqrt()).abs() <= 1.0e-12
                        && (h_pole * k_pole - 1.0).abs() <= 1.0e-12,
                    "{label} ({lat1}, {lat2}, {lat0}): h={h_pole}, k={k_pole}, n={n_val}"
                );
            }
        }

        // 2. Transverse Mercator equatorial elliptic branch cut vs valid high-dlam off-equator.
        let tmerc = ProjectionSpec::TransverseMercator {
            lat0_deg: 0.0,
            lon0_deg: 0.0,
            k0: 0.9996,
            nx: 4,
            ny: 4,
            dx: 50_000.0,
            dy: 50_000.0,
            x0: -75_000.0,
            y0: -75_000.0,
            semi_major_axis: 6_378_137.0,
            semi_minor_axis: 6_356_752.314_245_179,
        };
        let (bx, by) = tmerc
            .forward(&[0.0, 0.0, 0.0, 0.0], &[85.0, 89.0, 90.0, 100.0])
            .unwrap();
        for i in 0..4 {
            assert!(
                bx[i].is_nan() && by[i].is_nan(),
                "expected NaN on equatorial branch cut i={i}: ({}, {})",
                bx[i],
                by[i]
            );
        }
        let (vx, vy) = tmerc.forward(&[45.0, 45.0], &[15.0, 90.0]).unwrap();
        assert!(vx[0].is_finite() && vy[0].is_finite() && vx[1].is_finite() && vy[1].is_finite());
        let (rla, rlo) = tmerc.inverse(&vx, &vy).unwrap();
        assert!((rla[0] - 45.0).abs() < 1.0e-13 && (rlo[0] - 15.0).abs() < 1.0e-13);
        assert!((rla[1] - 45.0).abs() <= 1.0e-10 && (rlo[1] - 90.0).abs() <= 1.0e-10);

        // 3. inverse_latlon_only and hoisted Mercator / RotatedLatLon parity against pointwise inverse_with_rotation.
        let specs = [
            ProjectionSpec::Mercator {
                lat_ts_deg: 20.0,
                lat0_deg: 5.0,
                lon0_deg: -15.0,
                nx: 7,
                ny: 5,
                dx: 40_000.0,
                dy: 35_000.0,
                x0: -120_000.0,
                y0: -70_000.0,
                semi_major_axis: 6_371_229.0,
                semi_minor_axis: 6_371_229.0,
            },
            ProjectionSpec::RotatedLatLon {
                south_pole_lat_deg: -35.0,
                south_pole_lon_deg: 12.0,
                angle_of_rotation_deg: 18.0,
                rlat_start_deg: -6.0,
                rlon_start_deg: -8.0,
                dlat_deg: 2.5,
                dlon_deg: 3.0,
                nx: 7,
                ny: 5,
            },
            ProjectionSpec::Laea {
                lat0_deg: 52.0,
                lon0_deg: 10.0,
                nx: 6,
                ny: 5,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -125_000.0,
                y0: -100_000.0,
                semi_major_axis: 6_378_137.0,
                semi_minor_axis: 6_356_752.314_245_179,
            },
            tmerc,
        ];
        for spec in &specs {
            let prep = spec.prepare().unwrap();
            let geom = spec.grid_latlon_and_rotation().unwrap();
            let (sh, sk) = spec.grid_scale_factors().unwrap();
            let mut xs = Vec::with_capacity(geom.ny * geom.nx);
            let mut ys = Vec::with_capacity(geom.ny * geom.nx);
            for iy in 0..geom.ny {
                for ix in 0..geom.nx {
                    let idx = iy * geom.nx + ix;
                    let (x, y) = prep.grid_xy(ix, iy);
                    xs.push(x);
                    ys.push(y);
                    let (la, lo, ca, sa, mf) = prep.inverse_with_rotation(x, y);
                    assert!((geom.lats_deg[idx] - la).abs() <= 1.0e-13);
                    assert!((geom.lons_deg[idx] - lo).abs() <= 1.0e-13);
                    assert!((geom.cos_alpha[idx] - ca).abs() <= 1.0e-13);
                    assert!((geom.sin_alpha[idx] - sa).abs() <= 1.0e-13);
                    assert!((geom.map_factor[idx] - mf).abs() <= 1.0e-13);
                    let (h_pt, k_pt) = prep.scale_factors_at_xy(x, y);
                    assert!((sh[idx] - h_pt).abs() <= 1.0e-13 && (sk[idx] - k_pt).abs() <= 1.0e-13);
                }
            }
            let (inv_la, inv_lo) = spec.inverse(&xs, &ys).unwrap();
            for idx in 0..xs.len() {
                assert!((inv_la[idx] - geom.lats_deg[idx]).abs() <= 1.0e-13);
                assert!((inv_lo[idx] - geom.lons_deg[idx]).abs() <= 1.0e-13);
            }
        }
    }

    #[test]
    fn rotated_latlon_scale_factors_and_pole_clamping() {
        let spec = ProjectionSpec::RotatedLatLon {
            south_pole_lat_deg: -35.0,
            south_pole_lon_deg: 18.0,
            angle_of_rotation_deg: 12.5,
            rlat_start_deg: -90.0,
            rlon_start_deg: -30.0,
            dlat_deg: 30.0,
            dlon_deg: 20.0,
            nx: 4,
            ny: 7,
        };
        let prep = spec.prepare().unwrap();
        let (h_grid, k_grid) = spec.grid_scale_factors().unwrap();
        let geom = spec.grid_latlon_and_rotation().unwrap();

        let rlats = [-90.0_f64, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0];
        for (iy, &rlat_deg) in rlats.iter().enumerate() {
            let expected_k = 1.0 / (rlat_deg * DEG2RAD).cos().max(1.0e-12);
            for ix in 0..4 {
                let idx = iy * 4 + ix;
                assert_eq!(h_grid[idx], 1.0);
                assert!(k_grid[idx].is_finite());
                assert!(geom.map_factor[idx].is_finite());
                if rlat_deg == 0.0 {
                    assert_eq!(k_grid[idx], 1.0);
                    assert_eq!(geom.map_factor[idx], 1.0);
                } else {
                    assert!((k_grid[idx] - expected_k).abs() <= 1.0e-12 * expected_k);
                    assert!((geom.map_factor[idx] - expected_k).abs() <= 1.0e-12 * expected_k);
                }
                let (x, y) = prep.grid_xy(ix, iy);
                let (h_pt, k_pt) = prep.scale_factors_at_xy(x, y);
                let (_, _, _, _, mf_pt) = prep.inverse_with_rotation(x, y);
                assert_eq!(h_pt, 1.0);
                assert!((k_pt - k_grid[idx]).abs() <= 1.0e-12 * expected_k);
                assert!((mf_pt - geom.map_factor[idx]).abs() <= 1.0e-12 * expected_k);
            }
        }
    }

    #[test]
    fn pole_and_nonfinite_projection_guards() {
        let merc = ProjectionSpec::Mercator {
            lat_ts_deg: 20.0,
            lat0_deg: 0.0,
            lon0_deg: 10.0,
            nx: 4,
            ny: 4,
            dx: 10_000.0,
            dy: 10_000.0,
            x0: 0.0,
            y0: 0.0,
            semi_major_axis: 6_371_229.0,
            semi_minor_axis: 6_371_229.0,
        };
        let (mx, my) = merc
            .forward(&[90.0, -90.0, 90.01, -90.01, 45.0], &[10.0; 5])
            .unwrap();
        for i in 0..4 {
            assert!(
                mx[i].is_nan() && my[i].is_nan(),
                "mercator pole i={i}: ({}, {})",
                mx[i],
                my[i]
            );
        }
        assert!(mx[4].is_finite() && my[4].is_finite());

        let polar_n = ProjectionSpec::PolarStereographic {
            north_pole: true,
            lat_ts_deg: 60.0,
            lon0_deg: 10.0,
            nx: 4,
            ny: 4,
            dx: 10_000.0,
            dy: 10_000.0,
            x0: 0.0,
            y0: 0.0,
            semi_major_axis: 6_371_229.0,
            semi_minor_axis: 6_371_229.0,
        };
        let (pnx, pny) = polar_n
            .forward(
                &[90.0, -90.0, -90.01, f64::NAN, 70.0, 70.0],
                &[25.0, 25.0, 25.0, 25.0, f64::INFINITY, 25.0],
            )
            .unwrap();
        assert_eq!((pnx[0], pny[0]), (0.0, 0.0));
        for i in 1..5 {
            assert!(
                pnx[i].is_nan() && pny[i].is_nan(),
                "north polar i={i}: ({}, {})",
                pnx[i],
                pny[i]
            );
        }
        assert!(pnx[5].is_finite() && pny[5].is_finite());

        let polar_s = ProjectionSpec::PolarStereographic {
            north_pole: false,
            lat_ts_deg: -60.0,
            lon0_deg: 10.0,
            nx: 4,
            ny: 4,
            dx: 10_000.0,
            dy: 10_000.0,
            x0: 0.0,
            y0: 0.0,
            semi_major_axis: 6_371_229.0,
            semi_minor_axis: 6_371_229.0,
        };
        let (psx, psy) = polar_s
            .forward(&[-90.0, 90.0, 90.01, -70.0], &[25.0; 4])
            .unwrap();
        assert_eq!((psx[0], psy[0]), (0.0, 0.0));
        assert!(psx[1].is_nan() && psy[1].is_nan());
        assert!(psx[2].is_nan() && psy[2].is_nan());
        assert!(psx[3].is_finite() && psy[3].is_finite());

        let lcc_n = ProjectionSpec::LambertConformal {
            lat1_deg: 30.0,
            lat2_deg: 60.0,
            lat0_deg: 45.0,
            lon0_deg: 0.0,
            nx: 4,
            ny: 4,
            dx: 10_000.0,
            dy: 10_000.0,
            x0: 0.0,
            y0: 0.0,
            semi_major_axis: 6_371_229.0,
            semi_minor_axis: 6_371_229.0,
        };
        let lcc_s = ProjectionSpec::LambertConformal {
            lat1_deg: -30.0,
            lat2_deg: -60.0,
            lat0_deg: -45.0,
            lon0_deg: 0.0,
            nx: 4,
            ny: 4,
            dx: 10_000.0,
            dy: 10_000.0,
            x0: 0.0,
            y0: 0.0,
            semi_major_axis: 6_371_229.0,
            semi_minor_axis: 6_371_229.0,
        };
        let rot = ProjectionSpec::RotatedLatLon {
            south_pole_lat_deg: -90.0,
            south_pole_lon_deg: 0.0,
            angle_of_rotation_deg: 0.0,
            rlat_start_deg: -10.0,
            rlon_start_deg: -10.0,
            dlat_deg: 5.0,
            dlon_deg: 5.0,
            nx: 4,
            ny: 4,
        };

        let (rx_nf, ry_nf) = rot
            .forward(&[0.0, f64::NAN, f64::INFINITY], &[f64::NAN, 0.0, 0.0])
            .unwrap();
        for i in 0..3 {
            assert!(rx_nf[i].is_nan() && ry_nf[i].is_nan());
        }

        let bad_xs = [
            f64::NAN,
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            f64::NAN,
        ];
        let bad_ys = [
            f64::INFINITY,
            f64::NAN,
            0.0,
            f64::NEG_INFINITY,
            f64::NAN,
            0.0,
        ];
        for spec in [&lcc_n, &lcc_s, &merc, &polar_n, &polar_s, &rot] {
            let prep = spec.prepare().unwrap();
            let (inv_la, inv_lo) = spec.inverse(&bad_xs, &bad_ys).unwrap();
            for i in 0..bad_xs.len() {
                assert!(
                    inv_la[i].is_nan() && inv_lo[i].is_nan(),
                    "inverse i={i}: ({}, {})",
                    inv_la[i],
                    inv_lo[i]
                );
                let (la, lo, ca, sa, mf) = prep.inverse_with_rotation(bad_xs[i], bad_ys[i]);
                assert!(
                    la.is_nan() && lo.is_nan() && ca.is_nan() && sa.is_nan() && mf.is_nan(),
                    "inverse_with_rotation i={i}: ({la}, {lo}, {ca}, {sa}, {mf})"
                );
                let (sh, sk) = prep.scale_factors_at_xy(bad_xs[i], bad_ys[i]);
                assert!(
                    sh.is_nan() && sk.is_nan(),
                    "scale_factors_at_xy i={i}: ({sh}, {sk})"
                );
            }
        }
    }

    #[test]
    fn space_view_limb_scale_factors_and_map_factor_remain_stable_near_horizon() {
        let a = 6_371_229.0_f64;
        let alt = 35_785_831.0_f64;
        let r_sat = a + alt;
        let x_limb = (a / r_sat).asin();
        let t_limb = (r_sat * r_sat - a * a).sqrt();

        for sweep_axis in [SpaceViewSweep::Y, SpaceViewSweep::X] {
            let k_limb_exact = match sweep_axis {
                SpaceViewSweep::Y => alt / t_limb,
                SpaceViewSweep::X => alt / (t_limb * x_limb.cos()),
            };
            let sv = ProjectionSpec::SpaceView {
                sat_lon_deg: 0.0,
                sat_lat_deg: 0.0,
                altitude: alt,
                sweep_axis,
                nx: 5,
                ny: 5,
                dx: 0.05,
                dy: 0.05,
                x0: -0.1,
                y0: -0.1,
                semi_major_axis: a,
                semi_minor_axis: a,
            };
            let prep = sv.prepare().unwrap();

            // Approach x_limb along y = 0 from delta = 1e-14 down to 1e-17 rad (1 ULP is ~2.78e-17).
            for &delta in &[1.0e-14_f64, 1.0e-15, 1.0e-16, 3.0e-17, 1.0e-17] {
                let x = x_limb - delta;
                if x >= x_limb {
                    continue;
                }
                let (h, k) = prep.scale_factors_at_xy(x, 0.0);
                let (lat, lon, _, _, mf) = prep.inverse_with_rotation(x, 0.0);
                assert!(lat.is_finite() && lon.is_finite());
                assert!(h.is_finite() && h >= 0.0, "delta={delta}: h={h}");
                assert!(k.is_finite() && k > 0.0, "delta={delta}: k={k}");
                assert!(
                    (k - k_limb_exact).abs() <= 1.0e-6,
                    "sweep={sweep_axis:?} delta={delta}: k={k} vs expected {k_limb_exact}"
                );
                // Analytical spherical radial scale factor using factored discriminant:
                // h = alt * sqrt((a - r_sat*sin x)*(a + r_sat*sin x)) / (t * a)
                let (sx, cx) = x.sin_cos();
                let disc = ((a - r_sat * sx) * (a + r_sat * sx)).max(0.0);
                let sd = disc.sqrt();
                let t_exact = (r_sat * r_sat - a * a) / (r_sat * cx + sd);
                let h_exact = alt * sd / (t_exact * a);
                if h_exact > 0.0 {
                    let rel_h = (h - h_exact).abs() / h_exact;
                    assert!(
                        rel_h <= 1.0e-12,
                        "sweep={sweep_axis:?} delta={delta}: h={h} vs {h_exact} (rel={rel_h})"
                    );
                }
                assert!(
                    (h * k - mf * mf).abs() <= 1.0e-14 + 1.0e-12 * mf * mf,
                    "sweep={sweep_axis:?} delta={delta}: h*k={} vs mf^2={}",
                    h * k,
                    mf * mf
                );
            }

            // Off-disk returns (NaN, NaN)
            let (h_off, k_off) = prep.scale_factors_at_xy(x_limb + 1.0e-6, 0.0);
            assert!(h_off.is_nan() && k_off.is_nan());
            let (la_off, lo_off, _, _, mf_off) = prep.inverse_with_rotation(x_limb + 1.0e-6, 0.0);
            assert!(la_off.is_nan() && lo_off.is_nan() && mf_off.is_nan());
        }

        // Dimensionless threshold invariance: scaling (a, alt) by 2^-20 (exact in IEEE 754)
        // must give identical (h, k, mf) without triggering any dimensional cutoff.
        let scale_factor = 2.0_f64.powi(-20);
        let sv_small = ProjectionSpec::SpaceView {
            sat_lon_deg: 0.0,
            sat_lat_deg: 0.0,
            altitude: alt * scale_factor,
            sweep_axis: SpaceViewSweep::Y,
            nx: 3,
            ny: 3,
            dx: 0.05,
            dy: 0.05,
            x0: -0.05,
            y0: -0.05,
            semi_major_axis: a * scale_factor,
            semi_minor_axis: a * scale_factor,
        }
        .prepare()
        .unwrap();
        let sv_earth = ProjectionSpec::SpaceView {
            sat_lon_deg: 0.0,
            sat_lat_deg: 0.0,
            altitude: alt,
            sweep_axis: SpaceViewSweep::Y,
            nx: 3,
            ny: 3,
            dx: 0.05,
            dy: 0.05,
            x0: -0.05,
            y0: -0.05,
            semi_major_axis: a,
            semi_minor_axis: a,
        }
        .prepare()
        .unwrap();
        let x_near = x_limb - 1.0e-15;
        let (hs, ks) = sv_small.scale_factors_at_xy(x_near, 0.0);
        let (he, ke) = sv_earth.scale_factors_at_xy(x_near, 0.0);
        let (_, _, _, _, mfs) = sv_small.inverse_with_rotation(x_near, 0.0);
        let (_, _, _, _, mfe) = sv_earth.inverse_with_rotation(x_near, 0.0);
        assert!((hs - he).abs() <= 1.0e-12 + 1.0e-10 * he);
        assert!((ks - ke).abs() <= 1.0e-12);
        assert!((mfs - mfe).abs() <= 1.0e-12 + 1.0e-10 * mfe);
    }

    #[test]
    fn polar_stereographic_lat_ts_validation() {
        let make_spec = |north_pole: bool, lat_ts_deg: f64| ProjectionSpec::PolarStereographic {
            north_pole,
            lat_ts_deg,
            lon0_deg: 0.0,
            nx: 4,
            ny: 4,
            dx: 10_000.0,
            dy: 10_000.0,
            x0: 0.0,
            y0: 0.0,
            semi_major_axis: 6_371_229.0,
            semi_minor_axis: 6_371_229.0,
        };

        for (north_pole, lat_ts_deg) in [
            (true, -90.0),
            (true, 95.0),
            (true, f64::NAN),
            (true, f64::INFINITY),
            (false, 90.0),
            (false, -95.0),
            (false, f64::NAN),
            (false, f64::NEG_INFINITY),
        ] {
            match make_spec(north_pole, lat_ts_deg).prepare() {
                Err(FullposError::InvalidArgument(_)) => {}
                Err(other) => panic!(
                    "north_pole={north_pole}, lat_ts={lat_ts_deg}: expected InvalidArgument, got {other:?}"
                ),
                Ok(_) => panic!(
                    "north_pole={north_pole}, lat_ts={lat_ts_deg}: expected InvalidArgument, got Ok"
                ),
            }
        }

        for (north_pole, lat_ts_deg) in [
            (true, 0.0),
            (true, -0.0),
            (true, 60.0),
            (true, 90.0),
            (true, -60.0),
            (false, 0.0),
            (false, -0.0),
            (false, -60.0),
            (false, -90.0),
            (false, 60.0),
        ] {
            make_spec(north_pole, lat_ts_deg)
                .prepare()
                .expect("finite PolarStereographic lat_ts with positive scale factor must succeed");
        }
    }

    #[test]
    fn ellipsoidal_lambert_mercator_polar_snyder_roundtrip_scale_and_validation() {
        let wgs_a = 6_378_137.0_f64;
        let wgs_b = 6_356_752.314_245_179_f64;
        let wgs_e2 = 1.0 - (wgs_b / wgs_a).powi(2);

        // 1. Snyder USGS PP 1395 p. 296-297 Clarke 1866 Lambert Conformal numerical example:
        //    a = 6378206.4, e = 0.0822719, lat1 = 33, lat2 = 45, lat0 = 23, lon0 = -96
        //    Point (lat = 35, lon = -75) -> x = 1894410.9 m, y = 1564649.5 m, k = 0.9970171
        let clarke_a = 6_378_206.4_f64;
        let clarke_b = 6_356_583.8_f64;
        let lcc_snyder = ProjectionSpec::LambertConformal {
            lat1_deg: 33.0,
            lat2_deg: 45.0,
            lat0_deg: 23.0,
            lon0_deg: -96.0,
            nx: 3,
            ny: 3,
            dx: 10_000.0,
            dy: 10_000.0,
            x0: 0.0,
            y0: 0.0,
            semi_major_axis: clarke_a,
            semi_minor_axis: clarke_b,
        };
        let (sx, sy) = lcc_snyder.forward(&[35.0], &[-75.0]).unwrap();
        assert!((sx[0] - 1_894_410.9).abs() < 0.2, "x={}", sx[0]);
        assert!((sy[0] - 1_564_649.5).abs() < 0.2, "y={}", sy[0]);
        let prep_snyder = lcc_snyder.prepare().unwrap();
        let (rla, rlo, _, _, mf) = prep_snyder.inverse_with_rotation(sx[0], sy[0]);
        assert!((rla - 35.0).abs() < 1.0e-12);
        let dlon = (rlo - (-75.0) + 180.0).rem_euclid(360.0) - 180.0;
        assert!(dlon.abs() < 1.0e-12);
        assert!((mf - 0.997_017_1).abs() < 1.0e-6, "mf={mf}");

        // 2. WGS84 roundtrip, hoisted Mercator parity, and true-scale latitude checks
        let wgs_specs = [
            ProjectionSpec::LambertConformal {
                lat1_deg: 30.0,
                lat2_deg: 60.0,
                lat0_deg: 45.0,
                lon0_deg: 10.0,
                nx: 5,
                ny: 5,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -100_000.0,
                y0: -100_000.0,
                semi_major_axis: wgs_a,
                semi_minor_axis: wgs_b,
            },
            ProjectionSpec::LambertConformal {
                lat1_deg: -35.0,
                lat2_deg: -55.0,
                lat0_deg: -45.0,
                lon0_deg: 140.0,
                nx: 5,
                ny: 5,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -100_000.0,
                y0: -100_000.0,
                semi_major_axis: wgs_a,
                semi_minor_axis: wgs_b,
            },
            ProjectionSpec::Mercator {
                lat_ts_deg: 20.0,
                lat0_deg: 15.0,
                lon0_deg: -30.0,
                nx: 5,
                ny: 5,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -100_000.0,
                y0: -100_000.0,
                semi_major_axis: wgs_a,
                semi_minor_axis: wgs_b,
            },
            ProjectionSpec::PolarStereographic {
                north_pole: true,
                lat_ts_deg: 60.0,
                lon0_deg: -45.0,
                nx: 5,
                ny: 5,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -100_000.0,
                y0: -100_000.0,
                semi_major_axis: wgs_a,
                semi_minor_axis: wgs_b,
            },
            ProjectionSpec::PolarStereographic {
                north_pole: false,
                lat_ts_deg: -71.0,
                lon0_deg: 0.0,
                nx: 5,
                ny: 5,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -100_000.0,
                y0: -100_000.0,
                semi_major_axis: wgs_a,
                semi_minor_axis: wgs_b,
            },
            ProjectionSpec::PolarStereographic {
                north_pole: true,
                lat_ts_deg: 90.0,
                lon0_deg: 0.0,
                nx: 5,
                ny: 5,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -100_000.0,
                y0: -100_000.0,
                semi_major_axis: wgs_a,
                semi_minor_axis: wgs_b,
            },
        ];
        for spec in &wgs_specs {
            let prep = spec.prepare().unwrap();
            let geom = spec.grid_latlon_and_rotation().unwrap();
            let (sh, sk) = spec.grid_scale_factors().unwrap();
            let (fx, fy) = spec.forward(&geom.lats_deg, &geom.lons_deg).unwrap();
            let (rla, rlo) = spec.inverse(&fx, &fy).unwrap();
            for iy in 0..geom.ny {
                for ix in 0..geom.nx {
                    let idx = iy * geom.nx + ix;
                    let (gx, gy) = prep.grid_xy(ix, iy);
                    assert!((fx[idx] - gx).abs() <= 1.0e-7);
                    assert!((fy[idx] - gy).abs() <= 1.0e-7);
                    assert!((rla[idx] - geom.lats_deg[idx]).abs() <= 1.0e-12);
                    let dl = (rlo[idx] - geom.lons_deg[idx] + 180.0).rem_euclid(360.0) - 180.0;
                    assert!(dl.abs() <= 1.0e-12);
                    assert!((sh[idx] - geom.map_factor[idx]).abs() <= 1.0e-13);
                    assert!((sk[idx] - geom.map_factor[idx]).abs() <= 1.0e-13);
                }
            }
        }

        // True-scale parallel check: scale factor == 1.0 at lat_ts for WGS84 Mercator and Polar
        let merc_prep = wgs_specs[2].prepare().unwrap();
        let (mx, my) = wgs_specs[2].forward(&[20.0], &[-30.0]).unwrap();
        let (_, _, _, _, mf_m) = merc_prep.inverse_with_rotation(mx[0], my[0]);
        assert!((mf_m - 1.0).abs() < 1.0e-14, "merc mf at lat_ts={mf_m}");
        // Equator scale factor on WGS84 Mercator with lat_ts = 20 deg equals conformal_m(20 deg)
        let (ex, ey) = wgs_specs[2].forward(&[0.0], &[-30.0]).unwrap();
        let (_, _, _, _, mf_eq) = merc_prep.inverse_with_rotation(ex[0], ey[0]);
        let expected_k0 = conformal_m(20.0 * DEG2RAD, wgs_e2);
        assert!((mf_eq - expected_k0).abs() < 1.0e-14);

        let ps_prep = wgs_specs[3].prepare().unwrap();
        let (px, py) = wgs_specs[3].forward(&[60.0], &[-45.0]).unwrap();
        let (_, _, _, _, mf_p) = ps_prep.inverse_with_rotation(px[0], py[0]);
        assert!((mf_p - 1.0).abs() < 1.0e-14, "polar mf at lat_ts={mf_p}");
        let (np_lat, _, _, _, mf_np) = ps_prep.inverse_with_rotation(0.0, 0.0);
        assert!(
            (np_lat - 90.0).abs() < 1.0e-12 && mf_np > 0.9 && mf_np < 1.0,
            "north pole mf should snap to k0_pole: lat={np_lat}, mf={mf_np}"
        );
        let (sp_lat, _, _, _, mf_sp) = ps_prep.inverse_with_rotation(0.0, -1.0e16);
        assert!(
            (sp_lat + 90.0).abs() < 1.0e-6 && mf_sp > 1.0e6,
            "antipodal pole mf should diverge instead of snapping to k0_pole: lat={sp_lat}, mf={mf_sp}"
        );

        // 3. Invalid figure axes rejected at prepare()
        let bad_specs = [
            ProjectionSpec::LambertConformal {
                lat1_deg: 30.0,
                lat2_deg: 60.0,
                lat0_deg: 45.0,
                lon0_deg: 0.0,
                nx: 2,
                ny: 2,
                dx: 1000.0,
                dy: 1000.0,
                x0: 0.0,
                y0: 0.0,
                semi_major_axis: 6_356_752.0,
                semi_minor_axis: 6_378_137.0,
            },
            ProjectionSpec::Mercator {
                lat_ts_deg: 0.0,
                lat0_deg: 0.0,
                lon0_deg: 0.0,
                nx: 2,
                ny: 2,
                dx: 1000.0,
                dy: 1000.0,
                x0: 0.0,
                y0: 0.0,
                semi_major_axis: -1.0,
                semi_minor_axis: 1.0,
            },
            ProjectionSpec::PolarStereographic {
                north_pole: true,
                lat_ts_deg: 60.0,
                lon0_deg: 0.0,
                nx: 2,
                ny: 2,
                dx: 1000.0,
                dy: 1000.0,
                x0: 0.0,
                y0: 0.0,
                semi_major_axis: 6_378_137.0,
                semi_minor_axis: 0.0,
            },
        ];
        for bad in &bad_specs {
            assert!(bad.prepare().is_err());
        }
    }

    fn reconstruct_wind_3d(
        lat_deg: f64,
        lon_deg: f64,
        ca: f64,
        sa: f64,
        u_grid: f64,
        v_grid: f64,
    ) -> [f64; 3] {
        let u_geo = ca * u_grid - sa * v_grid;
        let v_geo = sa * u_grid + ca * v_grid;
        let (sp, cp) = (lat_deg * DEG2RAD).sin_cos();
        let (sl, cl) = (lon_deg * DEG2RAD).sin_cos();
        let e_lon = [-sl, cl, 0.0];
        let e_lat = [-sp * cl, -sp * sl, cp];
        [
            u_geo * e_lon[0] + v_geo * e_lat[0],
            u_geo * e_lon[1] + v_geo * e_lat[1],
            u_geo * e_lon[2] + v_geo * e_lat[2],
        ]
    }

    fn angle_deg_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
        let cr = cross3(a, b);
        let cr_norm = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        cr_norm.atan2(dot3(a, b)) * RAD2DEG
    }

    #[test]
    fn rotated_latlon_polar_wind_rotation_is_continuous_and_matches_grid_eval() {
        let cases = [
            (-30.0_f64, 10.0_f64, 0.0_f64),
            (-30.0_f64, 10.0_f64, 23.5_f64),
            (-45.0_f64, 0.0_f64, 0.0_f64),
            (-90.0_f64, 0.0_f64, 35.0_f64),
        ];
        let u_grid = 12.0_f64;
        let v_grid = -5.0_f64;
        let eps = 1.0e-5_f64;

        for (sp_lat, sp_lon, rot_ang) in cases {
            let probe = ProjectionSpec::RotatedLatLon {
                south_pole_lat_deg: sp_lat,
                south_pole_lon_deg: sp_lon,
                angle_of_rotation_deg: rot_ang,
                rlat_start_deg: 0.0,
                rlon_start_deg: 0.0,
                dlat_deg: 1.0,
                dlon_deg: 1.0,
                nx: 2,
                ny: 2,
            };
            let (xs, ys) = probe.forward(&[90.0, -90.0], &[0.0, 0.0]).unwrap();

            for (pole_idx, &pole_lat) in [90.0_f64, -90.0_f64].iter().enumerate() {
                let x_pole = xs[pole_idx];
                let y_pole = ys[pole_idx];
                let spec = ProjectionSpec::RotatedLatLon {
                    south_pole_lat_deg: sp_lat,
                    south_pole_lon_deg: sp_lon,
                    angle_of_rotation_deg: rot_ang,
                    rlat_start_deg: y_pole - eps,
                    rlon_start_deg: x_pole - eps,
                    dlat_deg: eps,
                    dlon_deg: eps,
                    nx: 3,
                    ny: 3,
                };
                let prep = spec.prepare().unwrap();
                let geom = spec.grid_latlon_and_rotation().unwrap();

                // Center cell (ix=1, iy=1) hits the geographic pole.
                let center = 4_usize;
                assert!(
                    (geom.lats_deg[center] - pole_lat).abs() <= 1.0e-11,
                    "pole_lat={pole_lat}: got {}",
                    geom.lats_deg[center]
                );

                // Parity between grid_latlon_and_rotation (eval_rot_row) and inverse_with_rotation.
                // At exact poles, O(1e-16) associativity differences in (rx, ry) can shift the
                // coordinate-singular longitude `lam`, so `(ca, sa)` rotates accordingly while the
                // reconstructed 3D wind vector must remain invariant.
                for iy in 0..3 {
                    for ix in 0..3 {
                        let idx = iy * 3 + ix;
                        let (x, y) = prep.grid_xy(ix, iy);
                        let (lat_p, lon_p, ca_p, sa_p, mf_p) = prep.inverse_with_rotation(x, y);
                        assert!(
                            (geom.lats_deg[idx] - lat_p).abs() <= 2.0e-6,
                            "lat mismatch: {} vs {}",
                            geom.lats_deg[idx],
                            lat_p
                        );
                        assert!((geom.map_factor[idx] - mf_p).abs() <= 1.0e-12);
                        assert!((ca_p.hypot(sa_p) - 1.0).abs() <= 1.0e-14);
                        assert!(
                            (geom.cos_alpha[idx].hypot(geom.sin_alpha[idx]) - 1.0).abs() <= 1.0e-14
                        );
                        if idx != center && (geom.lats_deg[idx].abs() < 89.999_999) {
                            let dlon =
                                (geom.lons_deg[idx] - lon_p + 180.0).rem_euclid(360.0) - 180.0;
                            assert!(dlon.abs() <= 1.0e-7, "dlon={dlon}");
                            assert!((geom.cos_alpha[idx] - ca_p).abs() <= 1.0e-8);
                            assert!((geom.sin_alpha[idx] - sa_p).abs() <= 1.0e-8);
                        }
                        let w_grid = reconstruct_wind_3d(
                            geom.lats_deg[idx],
                            geom.lons_deg[idx],
                            geom.cos_alpha[idx],
                            geom.sin_alpha[idx],
                            u_grid,
                            v_grid,
                        );
                        let w_pt = reconstruct_wind_3d(lat_p, lon_p, ca_p, sa_p, u_grid, v_grid);
                        let parity_err = angle_deg_3d(w_grid, w_pt);
                        assert!(
                            parity_err <= 1.0e-6,
                            "RotatedLatLon ({sp_lat}, {sp_lon}, {rot_ang}) pole={pole_lat} idx={idx}: grid vs point 3D wind parity err {parity_err} deg"
                        );
                    }
                }

                // 3D wind vector at the pole must match surrounding off-pole neighbors continuously.
                let w_pole = reconstruct_wind_3d(
                    geom.lats_deg[center],
                    geom.lons_deg[center],
                    geom.cos_alpha[center],
                    geom.sin_alpha[center],
                    u_grid,
                    v_grid,
                );
                for &nbr in &[1_usize, 3, 5, 7] {
                    let w_nbr = reconstruct_wind_3d(
                        geom.lats_deg[nbr],
                        geom.lons_deg[nbr],
                        geom.cos_alpha[nbr],
                        geom.sin_alpha[nbr],
                        u_grid,
                        v_grid,
                    );
                    let err_deg = angle_deg_3d(w_pole, w_nbr);
                    assert!(
                        err_deg <= 1.0e-3,
                        "RotatedLatLon ({sp_lat}, {sp_lon}, {rot_ang}) pole={pole_lat} nbr={nbr}: wind dir jump {err_deg} deg"
                    );
                }
            }
        }
    }

    #[test]
    fn space_view_polar_wind_rotation_is_continuous_and_matches_grid_eval() {
        let a = 6_371_229.0_f64;
        let alt = 35_785_831.0_f64;
        let u_grid = 9.0_f64;
        let v_grid = 7.0_f64;
        let eps = 1.0e-6_f64;

        for sweep_axis in [SpaceViewSweep::Y, SpaceViewSweep::X] {
            for (sat_lat, sat_lon, pole_lat) in
                [(30.0_f64, 45.0_f64, 90.0_f64), (-30.0, 45.0, -90.0)]
            {
                let probe = ProjectionSpec::SpaceView {
                    sat_lon_deg: sat_lon,
                    sat_lat_deg: sat_lat,
                    altitude: alt,
                    sweep_axis,
                    nx: 2,
                    ny: 2,
                    dx: 0.01,
                    dy: 0.01,
                    x0: 0.0,
                    y0: 0.0,
                    semi_major_axis: a,
                    semi_minor_axis: a,
                };
                let (xs, ys) = probe.forward(&[pole_lat], &[0.0]).unwrap();
                let x_pole = xs[0];
                let y_pole = ys[0];
                assert!(x_pole.is_finite() && y_pole.is_finite());

                let spec = ProjectionSpec::SpaceView {
                    sat_lon_deg: sat_lon,
                    sat_lat_deg: sat_lat,
                    altitude: alt,
                    sweep_axis,
                    nx: 3,
                    ny: 3,
                    dx: eps,
                    dy: eps,
                    x0: x_pole - eps,
                    y0: y_pole - eps,
                    semi_major_axis: a,
                    semi_minor_axis: a,
                };
                let prep = spec.prepare().unwrap();
                let geom = spec.grid_latlon_and_rotation().unwrap();

                let center = 4_usize;
                assert!(
                    (geom.lats_deg[center] - pole_lat).abs() <= 1.0e-10,
                    "sweep={sweep_axis:?} pole_lat={pole_lat}: got {}",
                    geom.lats_deg[center]
                );

                // Parity between grid_latlon_and_rotation and inverse_with_rotation.
                for iy in 0..3 {
                    for ix in 0..3 {
                        let idx = iy * 3 + ix;
                        let (x, y) = prep.grid_xy(ix, iy);
                        let (lat_p, lon_p, ca_p, sa_p, mf_p) = prep.inverse_with_rotation(x, y);
                        assert!((geom.lats_deg[idx] - lat_p).abs() <= 1.0e-12);
                        assert!((geom.lons_deg[idx] - lon_p).abs() <= 1.0e-12);
                        assert!((geom.cos_alpha[idx] - ca_p).abs() <= 1.0e-12);
                        assert!((geom.sin_alpha[idx] - sa_p).abs() <= 1.0e-12);
                        assert!((geom.map_factor[idx] - mf_p).abs() <= 1.0e-12);
                        assert!((ca_p.hypot(sa_p) - 1.0).abs() <= 1.0e-14);
                    }
                }

                // 3D wind vector at the pole must match surrounding off-pole neighbors continuously.
                let w_pole = reconstruct_wind_3d(
                    geom.lats_deg[center],
                    geom.lons_deg[center],
                    geom.cos_alpha[center],
                    geom.sin_alpha[center],
                    u_grid,
                    v_grid,
                );
                for &nbr in &[1_usize, 3, 5, 7] {
                    let w_nbr = reconstruct_wind_3d(
                        geom.lats_deg[nbr],
                        geom.lons_deg[nbr],
                        geom.cos_alpha[nbr],
                        geom.sin_alpha[nbr],
                        u_grid,
                        v_grid,
                    );
                    let err_deg = angle_deg_3d(w_pole, w_nbr);
                    assert!(
                        err_deg <= 1.0e-2,
                        "SpaceView sweep={sweep_axis:?} sat=({sat_lat}, {sat_lon}) pole={pole_lat} nbr={nbr}: wind dir jump {err_deg} deg"
                    );
                }
            }
        }
    }
}

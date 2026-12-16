//! ECMWF `ecTrans` Gaussian quadrature nodes and weights (`SUGAW` / `GAWL` / `CPLEDN`).
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/suleg_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/sugaw_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/gawl_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/cpledn_mod.F90`
//!
//! Normalization matches IFS / ECMWF `ecTrans`:
//! - `ZFN(0, 0) = 2.0_f64` so that `0.5 * integral_{-1}^{1} [P_n^m(mu)]^2 dmu = 1`.
//! - Quadrature weights `weights` (`F%RW` / `PW` from `CPLEDN`) sum to `1.0` over the full
//!   sphere (`0.5` per hemisphere), matching `LEDIR` directly with no extra `0.5` factor.

use core::f64::consts::{FRAC_PI_2, PI};

use fullpos_core::constants::RA;
use fullpos_core::{FullposError, Result};
use rayon::prelude::*;

/// Gauss-Legendre quadrature data for `nlat` Gaussian latitude rings (north to south).
#[derive(Debug, Clone)]
pub struct GaussianQuadrature {
    /// Total number of latitude rings (`NDGLG = 2 * N` for Gaussian grids).
    pub nlat: usize,
    /// `mu = sin(lat) = cos(colat)` nodes ordered north-to-south (`+1 -> -1`).
    pub mu: Vec<f64>,
    /// ECMWF IFS Gauss-Legendre quadrature weights (`sum(weights) == 1.0`, `0.5` per hemisphere).
    pub weights: Vec<f64>,
    /// Colatitudes `theta = acos(mu)` in radians (`0 -> pi`).
    pub colatitudes_rad: Vec<f64>,
    /// Latitudes `asin(mu)` in degrees (`+90 -> -90`).
    pub latitudes_deg: Vec<f64>,
    /// `cos(lat) = cos(asin(mu))` per ring (`ZCOS` in `SULEG`).
    pub cos_lat: Vec<f64>,
    /// `1 / cos(lat)` per ring.
    pub inv_cos_lat: Vec<f64>,
    /// `1 - mu^2 = cos(lat)^2` per ring (`F%R1MU2` in `SULEG`).
    pub r1mu2: Vec<f64>,
    /// `1 / (RA * cos(lat))` per ring (`F%RACTHE` in `SULEG`).
    pub racthe: Vec<f64>,
}

/// Compute row `jn` of ECMWF `ZFN(jn, 0..=jn)` Fourier expansion coefficients for the
/// IFS-normalized ordinary Legendre polynomial `\bar{P}_n^0(cos theta)`.
///
/// Matches `suleg_mod.F90` lines 255-266 with `ZFN(0, 0) = 2.0_f64`.
pub(crate) fn compute_zfn_row(jn: usize) -> Vec<f64> {
    let mut row = vec![0.0_f64; jn + 1];
    let mut zfnn = 2.0_f64;
    for jgl in 1..=jn {
        let j = jgl as f64;
        zfnn *= (1.0_f64 - 0.25_f64 / (j * j)).sqrt();
    }
    let iodd = jn % 2;
    row[jn] = zfnn;
    let mut jgl = 2_usize;
    while jgl <= jn.saturating_sub(iodd) {
        let num = ((jgl - 1) as f64) * ((2 * jn - jgl + 2) as f64);
        let den = (jgl as f64) * ((2 * jn - jgl + 1) as f64);
        row[jn - jgl] = row[jn - jgl + 2] * (num / den);
        jgl += 2;
    }
    row
}

/// Perform one Newton step (`kflag == 0`) or compute the IFS Gaussian quadrature weight
/// (`kflag == 1`) for the ordinary Legendre polynomial of degree `kn` at colatitude `px`.
///
/// Ported line-for-line from `cpledn_mod.F90`.
#[inline]
fn cpledn(kn: usize, kodd: usize, pfn: &[f64], px: f64, kflag: u8, pxn_in: f64) -> (f64, f64, f64) {
    let zdlx = px;
    let mut zdlk = if kodd == 0 { 0.5_f64 * pfn[0] } else { 0.0_f64 };
    let mut zdlldn = 0.0_f64;
    let mut ik = 1_usize;

    if kflag == 0 {
        let mut jn = 2 - kodd;
        while jn <= kn {
            let jnf = jn as f64;
            let angle = jnf * zdlx;
            let (s, c) = angle.sin_cos();
            let coef = pfn[ik];
            zdlk += coef * c;
            zdlldn -= coef * jnf * s;
            ik += 1;
            jn += 2;
        }
        let zdlmod = if zdlldn == 0.0_f64 || !zdlldn.is_finite() {
            f64::NAN
        } else {
            -zdlk / zdlldn
        };
        let zdlxn = zdlx + zdlmod;
        (0.0_f64, zdlxn, zdlmod)
    } else {
        let mut jn = 2 - kodd;
        while jn <= kn {
            let jnf = jn as f64;
            let coef = pfn[ik];
            zdlldn -= coef * jnf * (jnf * zdlx).sin();
            ik += 1;
            jn += 2;
        }
        let pw = if zdlldn == 0.0_f64 || !zdlldn.is_finite() {
            f64::NAN
        } else {
            ((2 * kn + 1) as f64) / (zdlldn * zdlldn)
        };
        (pw, pxn_in, 0.0_f64)
    }
}

/// Refine a single northern-hemisphere Gaussian colatitude and compute its IFS weight.
///
/// Ported line-for-line from `gawl_mod.F90`.
fn gawl(pfn: &[f64], colat_init: f64, kn: usize) -> Result<(f64, f64)> {
    const ITEMAX: usize = 20;
    let peps = f64::EPSILON;
    let tol = peps * 1000.0_f64;
    let iodd = kn % 2;

    let mut zx = colat_init;
    let mut zxn = colat_init;
    let mut zw = 0.0_f64;
    let mut iflag = 0_u8;
    let mut converged = false;

    for _jter in 1..=(ITEMAX + 1) {
        let (w_new, xn_new, pmod) = cpledn(kn, iodd, pfn, zx, iflag, zxn);
        if !xn_new.is_finite()
            || (iflag == 0 && !pmod.is_finite())
            || (iflag == 1 && !w_new.is_finite())
        {
            break;
        }
        zx = xn_new;
        zxn = xn_new;
        if iflag == 1 {
            zw = w_new;
            converged = true;
            break;
        }
        if pmod.abs() <= tol {
            iflag = 1;
        }
    }

    if !converged {
        return Err(FullposError::NumericalError(format!(
            "SUGAW/GAWL failed to converge within {ITEMAX} iterations for nlat={kn}"
        )));
    }
    Ok((zxn, zw))
}

/// Compute ECMWF `SUGAW` Gauss-Legendre quadrature nodes, weights, and latitude trigonometry.
///
/// Nodes are returned in north-to-south order (`mu` strictly decreasing from near `+1` to `-1`).
/// Weights follow authentic IFS `ecTrans` normalization (`sum(weights) == 1.0`, `0.5` per
/// hemisphere).
pub fn sugaw(nlat: usize) -> Result<GaussianQuadrature> {
    if nlat == 0 {
        return Err(FullposError::InvalidGrid(
            "Gaussian latitude count nlat must be positive".to_string(),
        ));
    }

    let zfn_row = compute_zfn_row(nlat);
    let iodd = nlat % 2;
    let mut pfn = vec![0.0_f64; nlat.div_ceil(2) + 1];
    let mut ik = iodd;
    let mut jgl = iodd;
    while jgl <= nlat {
        pfn[ik] = zfn_row[jgl];
        ik += 1;
        jgl += 2;
    }

    let ins2 = nlat / 2;
    let kn_f = nlat as f64;
    let denom_z = (4 * nlat + 2) as f64;
    let denom_corr = 8.0_f64 * kn_f * kn_f;

    let initial_colats: Vec<f64> = (1..=ins2)
        .map(|j1| {
            let z = ((4 * j1 - 1) as f64) * PI / denom_z;
            z + 1.0_f64 / (z.tan() * denom_corr)
        })
        .collect();

    let refined: Result<Vec<(f64, f64)>> =
        if ins2 >= 256 && fullpos_core::active_rayon_threads() > 1 {
            initial_colats
                .par_iter()
                .map(|&z0| gawl(&pfn, z0, nlat))
                .collect()
        } else {
            initial_colats
                .iter()
                .map(|&z0| gawl(&pfn, z0, nlat))
                .collect()
        };
    let refined = refined?;

    let mut mu = vec![0.0_f64; nlat];
    let mut weights = vec![0.0_f64; nlat];
    let mut colatitudes_rad = vec![0.0_f64; nlat];

    for j in 0..ins2 {
        let (colat, w) = refined[j];
        let mu_n = colat.cos();
        let sym = nlat - 1 - j;

        colatitudes_rad[j] = colat;
        colatitudes_rad[sym] = PI - colat;
        mu[j] = mu_n;
        mu[sym] = -mu_n;
        weights[j] = w;
        weights[sym] = w;
    }

    if iodd == 1 {
        let mid = ins2;
        let (w_eq, _, _) = cpledn(nlat, 1, &pfn, FRAC_PI_2, 1, FRAC_PI_2);
        colatitudes_rad[mid] = FRAC_PI_2;
        mu[mid] = 0.0_f64;
        weights[mid] = w_eq;
    }

    let mut latitudes_deg = Vec::with_capacity(nlat);
    let mut cos_lat = Vec::with_capacity(nlat);
    let mut inv_cos_lat = Vec::with_capacity(nlat);
    let mut r1mu2 = Vec::with_capacity(nlat);
    let mut racthe = Vec::with_capacity(nlat);

    for &m in &mu {
        // Matches suleg_mod.F90 lines 391-394 verbatim.
        let lat_rad = m.asin();
        let zcos = lat_rad.cos();
        latitudes_deg.push(lat_rad.to_degrees());
        cos_lat.push(zcos);
        inv_cos_lat.push(1.0_f64 / zcos);
        r1mu2.push(zcos * zcos);
        racthe.push(1.0_f64 / zcos / RA);
    }

    Ok(GaussianQuadrature {
        nlat,
        mu,
        weights,
        colatitudes_rad,
        latitudes_deg,
        cos_lat,
        inv_cos_lat,
        r1mu2,
        racthe,
    })
}

/// Return ECMWF `SUGAW` Gaussian latitudes in degrees (north-to-south) for `nlat` latitude rings.
///
/// Convenience wrapper around [`sugaw`]; rejects `nlat == 0`.
pub fn gaussian_latitudes_ecmwf(nlat: usize) -> Result<Vec<f64>> {
    Ok(sugaw(nlat)?.latitudes_deg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sugaw_odd_even_and_high_resolution_quadrature_invariants() {
        assert!(sugaw(0).is_err());
        assert!(gaussian_latitudes_ecmwf(0).is_err());

        // nlat == 1 (equatorial single ring)
        let q1 = sugaw(1).unwrap();
        assert_eq!(q1.mu, vec![0.0_f64]);
        assert!((q1.weights[0] - 1.0_f64).abs() < 1.0e-15);
        assert!((q1.cos_lat[0] - 1.0_f64).abs() < 1.0e-15);

        // Odd and even Gaussian latitude counts (including nlat=3, 5, ..., and large TCo639 nlat=1280)
        for &nlat in &[2_usize, 3, 5, 16, 64, 1280] {
            let q = sugaw(nlat).unwrap();
            assert_eq!(q.mu.len(), nlat);
            assert_eq!(q.weights.len(), nlat);
            assert!(q.mu.iter().all(|v| v.is_finite()));
            assert!(q.weights.iter().all(|v| v.is_finite() && *v > 0.0));
            assert!(q.racthe.iter().all(|v| v.is_finite() && *v > 0.0));

            let sum_w: f64 = q.weights.iter().sum();
            assert!(
                (sum_w - 1.0_f64).abs() < 1.0e-13,
                "nlat={nlat}: weight sum={sum_w}"
            );
            if nlat % 2 == 1 {
                let mid = nlat / 2;
                assert_eq!(q.mu[mid], 0.0_f64);
            }
            for j in 0..(nlat / 2) {
                let sym = nlat - 1 - j;
                assert_eq!(q.mu[sym], -q.mu[j]);
                assert_eq!(q.weights[sym], q.weights[j]);
            }
            if nlat >= 4 {
                // Exact integration of P_2^0(mu)^2 -> 0.5 * int (1.5*mu^2 - 0.5)^2 * 5 dmu = 1
                let norm2: f64 =
                    q.mu.iter()
                        .zip(&q.weights)
                        .map(|(&m, &w)| {
                            let p2 = 5.0_f64.sqrt() * (1.5_f64 * m * m - 0.5_f64);
                            p2 * p2 * w
                        })
                        .sum();
                assert!(
                    (norm2 - 1.0_f64).abs() < 1.0e-13,
                    "nlat={nlat}: norm2={norm2}"
                );
            }
        }
    }

    #[test]
    fn gawl_rejects_degenerate_zero_derivative_without_nan_leak() {
        let zero_pfn = vec![0.0_f64; 4];
        assert!(gawl(&zero_pfn, 0.5_f64, 4).is_err());
    }
}

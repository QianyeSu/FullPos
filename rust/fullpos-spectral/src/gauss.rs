//! ECMWF `ecTrans` Gaussian quadrature nodes and weights (`SUGAW` / `GAWLA`).
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/sugaw_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/gawla_mod.F90`

use fullpos_core::{FullposError, Result};

/// Gauss-Legendre quadrature data for `nlat` Gaussian latitude rings (north to south).
#[derive(Debug, Clone)]
pub struct GaussianQuadrature {
    /// Total number of latitude rings (`NDGLG = 2 * N`).
    pub nlat: usize,
    /// `mu = sin(lat)` nodes ordered north-to-south (`+1 -> -1`).
    pub mu: Vec<f64>,
    /// Gauss-Legendre quadrature weights (`sum(weights) == 2.0`).
    pub weights: Vec<f64>,
    /// Colatitudes `theta = acos(mu)` in radians (`0 -> pi`).
    pub colatitudes_rad: Vec<f64>,
    /// Latitudes `asin(mu)` in degrees (`+90 -> -90`).
    pub latitudes_deg: Vec<f64>,
    /// `cos(lat) = sqrt(1 - mu^2)` per ring.
    pub cos_lat: Vec<f64>,
    /// `1 / cos(lat)` (`1 / sqrt(1 - mu^2)`) per ring.
    pub inv_cos_lat: Vec<f64>,
}

/// Compute ECMWF `SUGAW` Gauss-Legendre quadrature nodes, weights, and latitude trigonometry.
pub fn sugaw(_nlat: usize) -> Result<GaussianQuadrature> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::sugaw",
        "Phase 2 spectral ecTrans worker (ECMWF SUGAW)",
    ))
}

/// Return ECMWF Gaussian latitudes in degrees (north-to-south) for `nlat` latitude rings.
pub fn gaussian_latitudes_ecmwf(_nlat: usize) -> Result<Vec<f64>> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::gaussian_latitudes_ecmwf",
        "Phase 2 spectral ecTrans worker (ECMWF SUGAW)",
    ))
}

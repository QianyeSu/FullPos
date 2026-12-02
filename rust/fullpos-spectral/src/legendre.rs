//! ECMWF `ecTrans` associated Legendre polynomials (`SUPOL` / `SULEG`) and
//! symmetric/antisymmetric Legendre transforms (`LEINV` / `LEDIR`).
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/supol_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/suleg_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/leinv_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/ledir_mod.F90`

use faer::Mat;
use fullpos_core::{FullposError, Result};

use crate::gauss::GaussianQuadrature;

/// Precomputed per-zonal-wavenumber `m` Legendre matrices split into symmetric (even `n - m`)
/// and antisymmetric (odd `n - m`) blocks for `faer` DGEMM execution.
#[derive(Debug, Clone)]
pub struct LegendreTable {
    /// Triangular truncation (`T`).
    pub trunc: usize,
    /// Number of northern-hemisphere Gaussian rings (`NDGNH = nlat / 2`).
    pub ndgnh: usize,
    /// Per-wavenumber `m` symmetric Legendre blocks (`even (n - m)`), shaped `(ndgnh, n_sym)`.
    pub sym_blocks: Vec<Mat<f64>>,
    /// Per-wavenumber `m` antisymmetric Legendre blocks (`odd (n - m)`), shaped `(ndgnh, n_asym)`.
    pub asym_blocks: Vec<Mat<f64>>,
}

/// Evaluate normalised associated Legendre polynomials `P_n^m(mu)` for one latitude (`SUPOL`).
pub fn supol(_trunc: usize, _mu: f64, _sin_theta: f64) -> Result<Vec<f64>> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::supol",
        "Phase 2 spectral ecTrans worker (ECMWF SUPOL)",
    ))
}

/// Build the full hemispheric Legendre transform table (`SULEG`) for `trunc` and `quad`.
pub fn suleg(_trunc: usize, _quad: &GaussianQuadrature) -> Result<LegendreTable> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::suleg",
        "Phase 2 spectral ecTrans worker (ECMWF SULEG)",
    ))
}

/// Inverse Legendre transform from spectral coefficients to Fourier space (`LEINV`).
pub fn leinv(
    _table: &LegendreTable,
    _spectral: &[f64],
    _nfld: usize,
    _fourier: &mut [f64],
) -> Result<()> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::leinv",
        "Phase 2 spectral ecTrans worker (ECMWF LEINV)",
    ))
}

/// Direct Legendre transform from Fourier space to spectral coefficients (`LEDIR`).
pub fn ledir(
    _table: &LegendreTable,
    _fourier: &[f64],
    _nfld: usize,
    _spectral: &mut [f64],
) -> Result<()> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::ledir",
        "Phase 2 spectral ecTrans worker (ECMWF LEDIR)",
    ))
}

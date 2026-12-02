//! ECMWF `ecTrans` spectral geometry, wavenumber packing, and spectral derivative/wind factors
//! (`VDTUV`, `UVTVD`, `SPNSDE`, `FSC`, `LDFOU2`).
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/vdtuv_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/uvtvd_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/spnsde_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/fsc_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/ldfou2_mod.F90`

use fullpos_core::{FullposError, GaussianGridSpec, Result};

/// Precomputed spectral indexing and recurrence factors for triangular truncation `T`.
#[derive(Debug, Clone)]
pub struct SpectralGeometry {
    /// Target/source global Gaussian grid descriptor.
    pub grid: GaussianGridSpec,
    /// Triangular spectral truncation (`NSMAX = T`).
    pub trunc: usize,
    /// Real spectral coefficient count `(T + 1) * (T + 2)` (`NSPEC2`).
    pub nspec2: usize,
    /// Starting real-element offset for each zonal wavenumber `m = 0..=trunc`.
    pub m_offsets: Vec<usize>,
    /// Maximum zonal wavenumber active on each northern-hemisphere latitude ring (`LDFOU2`).
    pub ring_max_m: Vec<usize>,
    /// Laplacian eigenvalues `-n * (n + 1) / RA^2` (`RLAPDI`, `n = 0..=trunc`).
    pub rlapdi: Vec<f64>,
    /// Inverse Laplacian eigenvalues `-RA^2 / (n * (n + 1))` (`RLAPIN`, `0.0` at `n = 0`).
    pub rlapin: Vec<f64>,
}

impl SpectralGeometry {
    /// Validate `grid` and `trunc` and construct [`SpectralGeometry`].
    pub fn build(_grid: GaussianGridSpec, _trunc: usize) -> Result<Self> {
        Err(FullposError::not_implemented(
            "fullpos-spectral::SpectralGeometry::build",
            "Phase 2 spectral ecTrans worker (LDFOU2/FSC/VDTUV/UVTVD/SPNSDE setup)",
        ))
    }
}

/// Convert spectral vorticity & divergence (`VOR`, `DIV`) to spectral wind components (`U`, `V`)
/// following ECMWF `ecTrans` `VDTUV`.
pub fn vdtuv(
    _geom: &SpectralGeometry,
    _vor: &[f64],
    _div: &[f64],
    _u_spec: &mut [f64],
    _v_spec: &mut [f64],
) -> Result<()> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::vdtuv",
        "Phase 2 spectral ecTrans worker (ECMWF VDTUV)",
    ))
}

/// Convert spectral wind components (`U`, `V`) to spectral vorticity & divergence (`VOR`, `DIV`)
/// following ECMWF `ecTrans` `UVTVD`.
pub fn uvtvd(
    _geom: &SpectralGeometry,
    _u_spec: &[f64],
    _v_spec: &[f64],
    _vor: &mut [f64],
    _div: &mut [f64],
) -> Result<()> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::uvtvd",
        "Phase 2 spectral ecTrans worker (ECMWF UVTVD)",
    ))
}

/// Compute spectral north-south derivative (`cos(lat) * d/d(lat)`) coefficients (`SPNSDE`).
pub fn spnsde(_geom: &SpectralGeometry, _spec: &[f64], _spec_ns: &mut [f64]) -> Result<()> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::spnsde",
        "Phase 2 spectral ecTrans worker (ECMWF SPNSDE)",
    ))
}

/// Apply Fourier-space scaling and east-west differentiation (`1 / (RA * cos(lat))` and `i * m`)
/// following ECMWF `ecTrans` `FSC`.
pub fn fsc_scale_and_ew_derivative(
    _geom: &SpectralGeometry,
    _fourier: &mut [f64],
    _ew_deriv: Option<&mut [f64]>,
) -> Result<()> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::fsc_scale_and_ew_derivative",
        "Phase 2 spectral ecTrans worker (ECMWF FSC)",
    ))
}

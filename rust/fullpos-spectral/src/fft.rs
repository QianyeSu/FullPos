//! ECMWF `ecTrans` per-latitude-ring zonal real FFT transforms (`FTINV` / `FTDIR`).
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/ftinv_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/ftdir_mod.F90`

use core::fmt;
use std::collections::HashMap;
use std::sync::Arc;

use fullpos_core::{FullposError, GaussianGridSpec, Result};
use num_complex::Complex64;
use realfft::{ComplexToReal, RealToComplex};
use rustfft::Fft;

/// Cached per-ring real/complex FFT plan table covering every unique `nloen` in a Gaussian grid.
#[derive(Default)]
pub struct RingFftTable {
    /// Distinct latitude ring lengths planned for this grid.
    pub unique_lengths: Vec<usize>,
    /// Real-to-complex forward plans keyed by ring length (`FTDIR`).
    pub r2c_plans: HashMap<usize, Arc<dyn RealToComplex<f64>>>,
    /// Complex-to-real inverse plans keyed by ring length (`FTINV`).
    pub c2r_plans: HashMap<usize, Arc<dyn ComplexToReal<f64>>>,
    /// Optional complex FFT plans keyed by ring length for general/diagnostic transforms.
    pub c2c_plans: HashMap<usize, Arc<dyn Fft<f64>>>,
}

impl fmt::Debug for RingFftTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RingFftTable")
            .field("unique_lengths", &self.unique_lengths)
            .field("r2c_count", &self.r2c_plans.len())
            .field("c2r_count", &self.c2r_plans.len())
            .field("c2c_count", &self.c2c_plans.len())
            .finish()
    }
}

impl RingFftTable {
    /// Build real-to-complex and complex-to-real FFT plans for all ring lengths in `grid`.
    pub fn build(_grid: &GaussianGridSpec) -> Result<Self> {
        Err(FullposError::not_implemented(
            "fullpos-spectral::RingFftTable::build",
            "Phase 2 spectral ecTrans worker (ECMWF FTINV/FTDIR FFT planning)",
        ))
    }
}

/// Inverse zonal Fourier transform (complex Fourier modes -> real grid-point longitudes, `FTINV`).
pub fn ftinv(
    _table: &RingFftTable,
    _grid: &GaussianGridSpec,
    _fourier: &[Complex64],
    _gridpoint: &mut [f64],
) -> Result<()> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::ftinv",
        "Phase 2 spectral ecTrans worker (ECMWF FTINV)",
    ))
}

/// Direct zonal Fourier transform (real grid-point longitudes -> complex Fourier modes, `FTDIR`).
pub fn ftdir(
    _table: &RingFftTable,
    _grid: &GaussianGridSpec,
    _gridpoint: &[f64],
    _fourier: &mut [Complex64],
) -> Result<()> {
    Err(FullposError::not_implemented(
        "fullpos-spectral::ftdir",
        "Phase 2 spectral ecTrans worker (ECMWF FTDIR)",
    ))
}

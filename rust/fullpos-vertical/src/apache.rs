//! OpenIFS CY49R1 `APACHE` coupled vertical interpolation and `LESCALE` planetary boundary-layer
//! pressure-scaling adjustments.
//!
//! Reference upstream routine (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/pp_obs/apache.F90`

use fullpos_core::{FullposError, FullposFloat, Result};

/// Coupled `(T, U, V, Q)` output returned by OpenIFS `APACHE`.
#[derive(Debug, Clone)]
pub struct ApacheTuvqResult<T: FullposFloat> {
    /// Interpolated temperature `(ncol, nout)`.
    pub temperature: Vec<T>,
    /// Interpolated zonal wind `(ncol, nout)`.
    pub u: Vec<T>,
    /// Interpolated meridional wind `(ncol, nout)`.
    pub v: Vec<T>,
    /// Interpolated specific humidity `(ncol, nout)`.
    pub q: Vec<T>,
}

/// Compute `LESCALE` boundary-layer pressure scaling adjustment when target surface pressure
/// differs from source surface pressure (`YOMPPVI%LESCALE`).
pub fn lescale(
    _source_ps: &[f64],
    _target_ps: &[f64],
    _target_pressures: &[f64],
    _ncol: usize,
    _nout: usize,
) -> Result<Vec<f64>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::lescale",
        "Phase 2 vertical worker (OpenIFS CY49R1 APACHE LESCALE)",
    ))
}

/// Execute coupled OpenIFS CY49R1 `APACHE` vertical interpolation of `(T, U, V, Q)` onto
/// per-column target pressures with optional `target_ps` and `enable_lescale`.
#[allow(clippy::too_many_arguments)]
pub fn apache<T: FullposFloat>(
    _ncol: usize,
    _nlev: usize,
    _nout: usize,
    _t: &[T],
    _u: &[T],
    _v: &[T],
    _q: &[T],
    _ak: &[f64],
    _bk: &[f64],
    _ps: &[f64],
    _targets: &[f64],
    _target_ps: Option<&[f64]>,
    _enable_lescale: bool,
) -> Result<ApacheTuvqResult<T>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::apache",
        "Phase 2 vertical worker (OpenIFS CY49R1 APACHE)",
    ))
}

/// Convenience alias matching `_vertical_native.apache_column_pressure_tuvq`.
#[allow(clippy::too_many_arguments)]
pub fn apache_column_pressure_tuvq<T: FullposFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
) -> Result<ApacheTuvqResult<T>> {
    apache(
        ncol,
        nlev,
        nout,
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        targets,
        target_ps,
        enable_lescale,
    )
}

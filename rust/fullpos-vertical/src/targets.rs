//! OpenIFS CY49R1 vertical target-surface pressure solvers:
//! `PPLETA`, `PPLTETA`, `PPLTP`, `PPLTW`, `FPPS`, `FPVIEW`, and model-level identity (`CDCONF='M'`).
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppleta.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/pplteta.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppltp.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppltw.F90` (CY49R1 `ZSECUR = EPSILON * 1000` single-precision safe)
//! - `extern/fullpos/upstream/arpifs/fullpos/fpps.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpview.F90`

use fullpos_core::{FullposError, FullposFloat, Result};

/// Compute target pressures on eta / fractional model-level indices (`PPLETA` + `GPHPRE`).
pub fn ppleta(
    _ak: &[f64],
    _bk: &[f64],
    _ps: &[f64],
    _eta_levels: &[f64],
) -> Result<Vec<f64>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::ppleta",
        "Phase 2 vertical worker (OpenIFS PPLETA)",
    ))
}

/// Compute target pressures for isentropic potential-temperature surfaces (`PPLTETA`).
///
/// Supports both dry-air and CY49R1 moist-air `theta` (when `specific_humidity` is supplied).
pub fn pplteta(
    _temperature: &[f64],
    _specific_humidity: Option<&[f64]>,
    _ncol: usize,
    _nlev: usize,
    _ak: &[f64],
    _bk: &[f64],
    _ps: &[f64],
    _theta_levels: &[f64],
) -> Result<Vec<f64>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::pplteta",
        "Phase 2 vertical worker (OpenIFS PPLTETA / moist-air theta)",
    ))
}

/// Compute target pressures for potential-vorticity surfaces (`PPLTP`).
#[allow(clippy::too_many_arguments)]
pub fn ppltp(
    _pv: &[f64],
    _ncol: usize,
    _nlev: usize,
    _ak: &[f64],
    _bk: &[f64],
    _ps: &[f64],
    _coriolis: &[f64],
    _pv_levels: &[f64],
) -> Result<Vec<f64>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::ppltp",
        "Phase 2 vertical worker (OpenIFS PPLTP)",
    ))
}

/// Compute geopotential of a target temperature/wet-bulb temperature (`PPLTW`, CY49R1).
///
/// Implements the CY49R1 single-precision-safe guard `ZSECUR = T::EPSILON * 1000`
/// (replacing the legacy hardcoded `1e-12` threshold that broke under `f32`).
pub fn ppltw<T: FullposFloat>(
    _pgeo: &[T],
    _pt: &[T],
    _ncol: usize,
    _nlev: usize,
    _target_temp: T,
) -> Result<Vec<T>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::ppltw",
        "Phase 2 vertical worker (OpenIFS CY49R1 PPLTW with f32-safe ZSECUR)",
    ))
}

/// Invert geopotential / height surfaces to target pressures (`FPPS`).
#[allow(clippy::too_many_arguments)]
pub fn fpps(
    _temperature: &[f64],
    _specific_humidity: Option<&[f64]>,
    _ncol: usize,
    _nlev: usize,
    _ak: &[f64],
    _bk: &[f64],
    _ps: &[f64],
    _orography_geopotential: &[f64],
    _target_geopotentials: &[f64],
    _above_sea: bool,
) -> Result<Vec<f64>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::fpps",
        "Phase 2 vertical worker (OpenIFS FPPS)",
    ))
}

/// Determine surface-level visibility / underground clamping masks (`FPVIEW`).
pub fn fpview(_target_pressures: &[f64], _ps: &[f64], _ncol: usize, _nout: usize) -> Result<Vec<bool>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::fpview",
        "Phase 2 vertical worker (OpenIFS FPVIEW)",
    ))
}

/// OpenIFS `CDCONF='M'` model-level vertical pass-through / identity shortcut.
///
/// When source and target hybrid `(ak, bk)` coefficients and surface pressures match identically,
/// `CDCONF='M'` preserves model-level values without vertical re-interpolation drift.
pub fn model_level<T: FullposFloat>(
    _values: &[T],
    _ncol: usize,
    _nlev: usize,
    _src_ak: &[f64],
    _src_bk: &[f64],
    _dst_ak: &[f64],
    _dst_bk: &[f64],
) -> Result<Vec<T>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::model_level",
        "Phase 2 vertical worker (OpenIFS CDCONF='M' model-level identity/hybrid path)",
    ))
}

// ---------------------------------------------------------------------------
// High-level target-pressure entry points matching `_vertical_native`
// ---------------------------------------------------------------------------

/// Alias for [`ppleta`] matching `_vertical_native.eta_pressures`.
pub fn eta_pressures(ak: &[f64], bk: &[f64], ps: &[f64], levels: &[f64]) -> Result<Vec<f64>> {
    ppleta(ak, bk, ps, levels)
}

/// Compute potential-temperature target pressures (`GPTET` + `PPLTETA`).
pub fn theta_pressures(
    temperature: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<Vec<f64>> {
    pplteta(temperature, None, ncol, nlev, ak, bk, ps, levels)
}

/// Compute isothermal target pressures (`PPLTW` + `FPPS`).
pub fn temperature_pressures(
    _temperature: &[f64],
    _ncol: usize,
    _nlev: usize,
    _ak: &[f64],
    _bk: &[f64],
    _ps: &[f64],
    _levels: &[f64],
) -> Result<Vec<f64>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::temperature_pressures",
        "Phase 2 vertical worker (OpenIFS CY49R1 PPLTW + FPPS)",
    ))
}

/// Compute height-above-orography target pressures (`GPHPRE` + `GPGEO` + `FPPS`).
#[allow(clippy::too_many_arguments)]
pub fn height_above_orography_pressures(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
) -> Result<Vec<f64>> {
    fpps(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        false,
    )
}

/// Compute height-above-mean-sea-level target pressures (`GPHPRE` + `GPGEO` + `FPPS`).
#[allow(clippy::too_many_arguments)]
pub fn height_above_sea_pressures(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
) -> Result<Vec<f64>> {
    fpps(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        true,
    )
}

/// Alias for [`ppltp`] matching `_vertical_native.potential_vorticity_pressures`.
#[allow(clippy::too_many_arguments)]
pub fn potential_vorticity_pressures(
    pv: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
    levels: &[f64],
) -> Result<Vec<f64>> {
    ppltp(pv, ncol, nlev, ak, bk, ps, coriolis, levels)
}

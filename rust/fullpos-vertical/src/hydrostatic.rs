//! OpenIFS CY49R1 hydrostatic and thermodynamic column diagnostics:
//! `GPHPRE`, `GPGEO`, `GPRCP`, `GPTET`, and `GPPVO`.
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/adiab/gphpre.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gpgeo.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gprcp.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gppvo.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/gptet.F90` (or `legacy/src/_vertical_native_wrappers.F90`)

use fullpos_core::{FullposError, FullposFloat, Result};

/// Half-level and full-level pressures + `XYB` hydrostatic factors from OpenIFS `GPHPRE`.
#[derive(Debug, Clone)]
pub struct HalfFullPressures {
    /// Number of columns (`KPROMA`).
    pub ncol: usize,
    /// Number of full model levels (`KFLEV`).
    pub nlev: usize,
    /// Half-level pressures `PRESH` `(ncol, nlev + 1)`.
    pub presh: Vec<f64>,
    /// Full-level pressures `PRESF` `(ncol, nlev)`.
    pub presf: Vec<f64>,
    /// Layer thickness `DELP = p_{k+1/2} - p_{k-1/2}` `(ncol, nlev)`.
    pub delp: Vec<f64>,
    /// Log-pressure thickness `LNPR = ln(p_{k+1/2} / p_{k-1/2})` `(ncol, nlev)`.
    pub lnpr: Vec<f64>,
    /// Full-level interpolation factor `ALPHA` `(ncol, nlev)` (`RHYDR0 = ln(2)` at top when `p_{1/2} = 0`).
    pub alph: Vec<f64>,
}

/// Half-level and full-level geopotential profiles from OpenIFS `GPGEO`.
#[derive(Debug, Clone)]
pub struct GeopotentialProfile {
    /// Number of columns (`KPROMA`).
    pub ncol: usize,
    /// Number of full model levels (`KFLEV`).
    pub nlev: usize,
    /// Half-level geopotential `PHI` `(ncol, nlev + 1)` [m2 s-2].
    pub phi_half: Vec<f64>,
    /// Full-level geopotential `PHIF` `(ncol, nlev)` [m2 s-2].
    pub phi_full: Vec<f64>,
}

/// Moist-air thermodynamic parameters (`R`, `Cp`, `kappa = R / Cp`) from OpenIFS `GPRCP`.
#[derive(Debug, Clone)]
pub struct MoistThermoProfile {
    /// Gas constant `R` `(ncol, nlev)` [J kg-1 K-1].
    pub r: Vec<f64>,
    /// Specific heat at constant pressure `Cp` `(ncol, nlev)` [J kg-1 K-1].
    pub cp: Vec<f64>,
    /// Poisson exponent `kappa = R / Cp` `(ncol, nlev)` [1].
    pub kappa: Vec<f64>,
}

/// Model-level Ertel potential vorticity and moist/dry potential temperature from OpenIFS `GPPVO`.
#[derive(Debug, Clone)]
pub struct PotentialVorticityDiagnostics<T: FullposFloat> {
    /// Potential vorticity `PV` `(ncol, nlev)` [K m2 kg-1 s-1].
    pub pv: Vec<T>,
    /// Potential temperature `theta` `(ncol, nlev)` [K].
    pub theta: Vec<T>,
}

/// Compute half-level and full-level pressures and hydrostatic `XYB` factors (`GPHPRE`, CY49R1).
pub fn gphpre(_ak: &[f64], _bk: &[f64], _ps: &[f64]) -> Result<HalfFullPressures> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::gphpre",
        "Phase 2 vertical worker (OpenIFS CY49R1 GPHPRE)",
    ))
}

/// Integrate hydrostatic geopotential at half and full levels (`GPGEO`, CY49R1).
pub fn gpgeo(
    _temperature: &[f64],
    _r_moist: &[f64],
    _pressures: &HalfFullPressures,
    _orography_geopotential: &[f64],
) -> Result<GeopotentialProfile> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::gpgeo",
        "Phase 2 vertical worker (OpenIFS CY49R1 GPGEO)",
    ))
}

/// Compute moist-air `R`, `Cp`, and `kappa = R / Cp` from specific humidity (`GPRCP`, CY49R1).
pub fn gprcp(_q: &[f64], _ncol: usize, _nlev: usize) -> Result<MoistThermoProfile> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::gprcp",
        "Phase 2 vertical worker (OpenIFS CY49R1 GPRCP)",
    ))
}

/// Compute `kappa = R / Cp` directly from specific humidity `q` `(ncol, nlev)` via `GPRCP`.
pub fn gprcp_kappa<T: FullposFloat>(_q: &[T], _ncol: usize, _nlev: usize) -> Result<Vec<T>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::gprcp_kappa",
        "Phase 2 vertical worker (OpenIFS CY49R1 GPRCP)",
    ))
}

/// Compute potential temperature `theta = T * (RATM / p)^kappa` (`GPTET`), supporting moist-air `kappa`.
///
/// When `kappa` is `None`, dry-air `RKAPPA = RD / RCPD` is used; when `Some(kappa)` is provided
/// (from [`gprcp`]), moist-air `theta` is evaluated consistently with CY49R1 `GPPVO`.
pub fn gptet(
    _temperature: &[f64],
    _presf: &[f64],
    _kappa: Option<&[f64]>,
    _ncol: usize,
    _nlev: usize,
) -> Result<Vec<f64>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::gptet",
        "Phase 2 vertical worker (OpenIFS GPTET moist/dry theta)",
    ))
}

/// Diagnose Ertel potential vorticity and moist-air potential temperature (`GPPVO`, CY49R1).
#[allow(clippy::too_many_arguments)]
pub fn gppvo<T: FullposFloat>(
    _ncol: usize,
    _nlev: usize,
    _u: &[T],
    _v: &[T],
    _temperature: &[T],
    _vorticity: &[T],
    _tm: &[T],
    _tl: &[T],
    _spm: &[T],
    _spl: &[T],
    _kappa: &[T],
    _ak: &[f64],
    _bk: &[f64],
    _ps: &[f64],
    _coriolis: &[f64],
) -> Result<PotentialVorticityDiagnostics<T>> {
    Err(FullposError::not_implemented(
        "fullpos-vertical::gppvo",
        "Phase 2 vertical worker (OpenIFS CY49R1 GPPVO)",
    ))
}

/// Convenience alias matching `_vertical_native.diagnose_potential_vorticity`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_potential_vorticity<T: FullposFloat>(
    ncol: usize,
    nlev: usize,
    u: &[T],
    v: &[T],
    temperature: &[T],
    vorticity: &[T],
    tm: &[T],
    tl: &[T],
    spm: &[T],
    spl: &[T],
    kappa: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
) -> Result<PotentialVorticityDiagnostics<T>> {
    gppvo(
        ncol,
        nlev,
        u,
        v,
        temperature,
        vorticity,
        tm,
        tl,
        spm,
        spl,
        kappa,
        ak,
        bk,
        ps,
        coriolis,
    )
}

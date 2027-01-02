//! OpenIFS CY49R1 hydrostatic and thermodynamic column diagnostics:
//! `GPHPRE`, `GPGEO`, `GPRCP`, `GPTET`, and `GPPVO`.
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/adiab/gphpre.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gpgeo.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gprcp.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gptet.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gppvo.F90`
//!
//! # Level Ordering & Top-Pressure Handling
//! - Model levels are ordered **top-down** (`k = 0` at TOA, `k = nlev - 1` at surface):
//!   `GPHPRE` advances downward (`p_half[k] = ak[k] + bk[k] * ps`), clamping the top level
//!   against `TOPPRES` (`RHYDR0 = ln(2)` when `p_{1/2} <= TOPPRES`), while `GPGEO` integrates
//!   geopotential **bottom-up** from surface orography `phi_half[nlev]`.
//! - Pure-pressure top levels (`bk[k] == bk[k + 1] == 0`, capped at `nlev - 1`) are factored
//!   into `HybridTopPrefix` once per batch instead of recomputing per column.

use fullpos_core::constants::{RATM, RHYDR0};
use fullpos_core::streaming::{
    eval_thin_alph_over_eps, par_chunks_mut_3, par_for_each_vec, try_par_chunks_mut,
    try_par_chunks_mut_2, try_par_for_each_vec,
};
use fullpos_core::thermo::saturation_vapor_pressure_tetens;
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::constants::{
    default_custom_thermo, resolve_custom_thermo, CustomThermo, ThermoConstSource,
    ThermodynamicConstants,
};
pub(crate) use crate::pp_chain::should_parallelize;
use crate::pp_chain::{FloatOutBuf, FloatOutSlice, FloatSlice};
use crate::stream_state::{
    tolerant_surface_pressure_bounds, validate_hybrid_coeffs, validate_hybrid_monotonicity_range,
    validate_surface_pressures,
};

/// Minimum half/full level pressure floor used by legacy PP-chain column wrappers \[Pa\].
pub(crate) const PP_PRESSURE_FLOOR: f64 = 0.1;

/// `ln(0.1)` used for level `0` in `PPINIT` (`PRXP(:, 0, 3..=4)`).
pub(crate) const LN_TOP_FLOOR: f64 = -2.302_585_092_994_045_5;

/// Precomputed pure-pressure top-level prefix (`0..n_pure_p`, where `bk[k] == 0.0 && bk[k + 1] == 0.0`)
/// shared across every column in a hybrid batch (e.g., top ~25 pure-pressure levels of ECMWF/ERA5 L137).
///
/// Strictly caps `n_pure_p <= nlev - 1` so the bottom half-level `presh[nlev] = ps` always remains
/// column-dependent (preserving `gphpre.F90` verbatim even on pure-pressure test grids).
#[derive(Debug, Clone)]
pub(crate) struct HybridTopPrefix {
    /// Number of pure-pressure full layers `0..n_pure_p` (`0 <= n_pure_p <= nlev - 1`).
    pub n_pure_p: usize,
    /// Half-level pressures `0..=n_pure_p` (len = `n_pure_p + 1` when `n_pure_p > 0`).
    pub presh: Vec<f64>,
    /// Full-level pressures `0..n_pure_p`.
    pub presf: Vec<f64>,
    /// `GPHPRE` `delp[0..n_pure_p]` (empty for `build_pp`).
    pub delp: Vec<f64>,
    /// `GPHPRE` `rdelp[0..n_pure_p]` (empty for `build_pp`).
    pub rdelp: Vec<f64>,
    /// `GPHPRE` `lnpr[0..n_pure_p]` (empty for `build_pp`).
    pub lnpr: Vec<f64>,
    /// `GPHPRE` `alph[0..n_pure_p]` (empty for `build_pp`).
    pub alph: Vec<f64>,
    /// `GPHPRE` `rtgr[0..n_pure_p]` (empty for `build_pp`).
    pub rtgr: Vec<f64>,
    /// `PPINIT` `ln_presh[0..=n_pure_p]` (`[0] = LN_TOP_FLOOR`, `[k] = presh[k].ln()`).
    pub ln_presh: Vec<f64>,
    /// `PPINIT` `ln_presf[0..=n_pure_p]` (`[0] = LN_TOP_FLOOR`, `[k] = presf[k - 1].ln()`).
    pub ln_presf: Vec<f64>,
    /// `PPINIT` `inv_dp_f[0..n_pure_p]`.
    pub inv_dp_f: Vec<f64>,
    /// `PPINIT` `inv_dlnp_f[0..n_pure_p]`.
    pub inv_dlnp_f: Vec<f64>,
    /// `PPINIT` `inv_dp_h[0..n_pure_p]`.
    pub inv_dp_h: Vec<f64>,
    /// `PPINIT` `inv_dlnp_h[0..n_pure_p]`.
    pub inv_dlnp_h: Vec<f64>,
}

struct PrefixPpTables {
    ln_presh: Vec<f64>,
    ln_presf: Vec<f64>,
    inv_dp_f: Vec<f64>,
    inv_dlnp_f: Vec<f64>,
    inv_dp_h: Vec<f64>,
    inv_dlnp_h: Vec<f64>,
}

impl HybridTopPrefix {
    #[inline]
    fn empty() -> Self {
        Self {
            n_pure_p: 0,
            presh: Vec::new(),
            presf: Vec::new(),
            delp: Vec::new(),
            rdelp: Vec::new(),
            lnpr: Vec::new(),
            alph: Vec::new(),
            rtgr: Vec::new(),
            ln_presh: Vec::new(),
            ln_presf: Vec::new(),
            inv_dp_f: Vec::new(),
            inv_dlnp_f: Vec::new(),
            inv_dp_h: Vec::new(),
            inv_dlnp_h: Vec::new(),
        }
    }

    #[inline]
    fn count_pure_p(bk: &[f64]) -> usize {
        let nlev = bk.len().saturating_sub(1);
        let mut m = 0;
        while m + 1 < nlev && bk[m] == 0.0 && bk[m + 1] == 0.0 {
            m += 1;
        }
        m
    }

    fn populate_pp_tables(presh: &[f64], presf: &[f64]) -> PrefixPpTables {
        let m = presf.len();
        let mut ln_presh = vec![0.0_f64; m + 1];
        let mut ln_presf = vec![0.0_f64; m + 1];
        let mut inv_dp_f = vec![0.0_f64; m];
        let mut inv_dlnp_f = vec![0.0_f64; m];
        let mut inv_dp_h = vec![0.0_f64; m];
        let mut inv_dlnp_h = vec![0.0_f64; m];

        ln_presh[0] = LN_TOP_FLOOR;
        ln_presf[0] = LN_TOP_FLOOR;
        for k in 1..=m {
            ln_presh[k] = presh[k].ln();
            ln_presf[k] = presf[k - 1].ln();
        }
        for k in 0..m {
            let pf_prev = if k == 0 {
                PP_PRESSURE_FLOOR
            } else {
                presf[k - 1]
            };
            inv_dp_h[k] = 1.0 / (presh[k + 1] - presh[k]);
            inv_dp_f[k] = 1.0 / (presf[k] - pf_prev);
            inv_dlnp_h[k] = 1.0 / (ln_presh[k + 1] - ln_presh[k]);
            inv_dlnp_f[k] = 1.0 / (ln_presf[k + 1] - ln_presf[k]);
        }
        PrefixPpTables {
            ln_presh,
            ln_presf,
            inv_dp_f,
            inv_dlnp_f,
            inv_dp_h,
            inv_dlnp_h,
        }
    }

    /// Build a full `GPHPRE` + `PPINIT` pure-pressure top prefix once per hybrid batch.
    pub(crate) fn build_gphpre(
        ak: &[f64],
        bk: &[f64],
        vdelb: &[f64],
        vc: &[f64],
        has_zero_top: bool,
        top_pressure: f64,
        laprxpk: bool,
    ) -> Result<Self> {
        let m = Self::count_pure_p(bk);
        if m == 0 {
            return Ok(Self::empty());
        }

        let mut presh = vec![0.0_f64; m + 1];
        presh.copy_from_slice(&ak[..=m]);
        let mut presf = vec![0.0_f64; m];
        let mut delp = vec![0.0_f64; m];
        let mut rdelp = vec![0.0_f64; m];
        let mut lnpr = vec![0.0_f64; m];
        let mut alph = vec![0.0_f64; m];
        let mut rtgr = vec![0.0_f64; m];

        let k_start = init_gphpre_top(
            &presh,
            vdelb,
            has_zero_top,
            top_pressure,
            &mut delp,
            &mut rdelp,
            &mut lnpr,
            &mut alph,
            &mut rtgr,
        )?;
        eval_gphpre_xyb_range(
            k_start, m, bk, vdelb, vc, &presh, &mut delp, &mut rdelp, &mut lnpr, &mut alph,
            &mut rtgr,
        )?;
        fill_gphpre_presf_range(0, m, laprxpk, &presh, &alph, &mut presf);

        let pp = Self::populate_pp_tables(&presh, &presf);

        Ok(Self {
            n_pure_p: m,
            presh,
            presf,
            delp,
            rdelp,
            lnpr,
            alph,
            rtgr,
            ln_presh: pp.ln_presh,
            ln_presf: pp.ln_presf,
            inv_dp_f: pp.inv_dp_f,
            inv_dlnp_f: pp.inv_dlnp_f,
            inv_dp_h: pp.inv_dp_h,
            inv_dlnp_h: pp.inv_dlnp_h,
        })
    }

    /// Build a `PP_PRESSURE_FLOOR`-clamped pure-pressure top prefix for `PPINIT`/`compute_pp_pressures_col`
    /// kernels (`pressure_ppq`, `pressure_ppt`, `pressure_ppuv`, `pressure_ppvvel`, `pplteta`, `ppltp`).
    pub(crate) fn build_pp(ak: &[f64], bk: &[f64]) -> Self {
        let m = Self::count_pure_p(bk);
        if m == 0 {
            return Self::empty();
        }
        let mut presh = vec![0.0_f64; m + 1];
        for k in 0..=m {
            let p = ak[k];
            presh[k] = if p <= 0.0 { PP_PRESSURE_FLOOR } else { p };
        }
        let mut presf = vec![0.0_f64; m];
        for k in 0..m {
            let p = 0.5 * (presh[k] + presh[k + 1]);
            presf[k] = if p <= 0.0 { PP_PRESSURE_FLOOR } else { p };
        }
        let pp = Self::populate_pp_tables(&presh, &presf);
        Self {
            n_pure_p: m,
            presh,
            presf,
            delp: Vec::new(),
            rdelp: Vec::new(),
            lnpr: Vec::new(),
            alph: Vec::new(),
            rtgr: Vec::new(),
            ln_presh: pp.ln_presh,
            ln_presf: pp.ln_presf,
            inv_dp_f: pp.inv_dp_f,
            inv_dlnp_f: pp.inv_dlnp_f,
            inv_dp_h: pp.inv_dp_h,
            inv_dlnp_h: pp.inv_dlnp_h,
        }
    }
}

/// Build hybrid layer coordinate differences `vdelb[k] = bk[k+1] - bk[k]` and `vc[k] = ak[k+1]*bk[k] - ak[k]*bk[k+1]`.
pub(crate) fn build_vdelb_vc(ak: &[f64], bk: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let nlev = ak.len().saturating_sub(1);
    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    (vdelb, vc)
}

/// Half-level and full-level pressures + `XYB` hydrostatic factors from OpenIFS CY49R1 `GPHPRE`.
#[derive(Debug, Clone)]
pub struct HalfFullPressures {
    /// Number of columns (`KPROMA`).
    pub ncol: usize,
    /// Number of full model levels (`KFLEV`).
    pub nlev: usize,
    /// Half-level pressures `PRESH` `(ncol, nlev + 1)` \[Pa\].
    pub presh: Vec<f64>,
    /// Full-level pressures `PRESF` `(ncol, nlev)` \[Pa\].
    pub presf: Vec<f64>,
    /// Layer thickness `DELP = p_{k+1/2} - p_{k-1/2}` `(ncol, nlev)` \[Pa\].
    pub delp: Vec<f64>,
    /// Reciprocal layer thickness `RDELP = 1 / DELP` `(ncol, nlev)` [Pa-1].
    pub rdelp: Vec<f64>,
    /// Log-pressure thickness `LNPR = ln(p_{k+1/2} / p_{k-1/2})` `(ncol, nlev)` \[1\].
    pub lnpr: Vec<f64>,
    /// Full-level interpolation factor `ALPHA` `(ncol, nlev)` (`RHYDR0 = ln(2)` at top when `p_{1/2} <= TOPPRES`).
    pub alph: Vec<f64>,
    /// Pressure gradient factor `RTGR = RDELP * (VDELB + VC * LNPR * RDELP)` `(ncol, nlev)` [Pa-1].
    pub rtgr: Vec<f64>,
}

/// Half-level and full-level geopotential profiles from OpenIFS CY49R1 `GPGEO`.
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

/// Moist-air thermodynamic parameters (`R`, `Cp`, `kappa = R / Cp`) from OpenIFS CY49R1 `GPRCP`.
#[derive(Debug, Clone)]
pub struct MoistThermoProfile {
    /// Gas constant `R` `(ncol, nlev)` [J kg-1 K-1].
    pub r: Vec<f64>,
    /// Specific heat at constant pressure `Cp` `(ncol, nlev)` [J kg-1 K-1].
    pub cp: Vec<f64>,
    /// Poisson exponent `kappa = R / Cp` `(ncol, nlev)` \[1\].
    pub kappa: Vec<f64>,
}

/// Model-level Ertel potential vorticity and moist/dry potential temperature from OpenIFS CY49R1 `GPPVO`.
#[derive(Debug, Clone)]
pub struct PotentialVorticityDiagnostics<T: FullposFloat> {
    /// Potential vorticity `PV` `(ncol, nlev)` [K m2 kg-1 s-1].
    pub pv: Vec<T>,
    /// Potential temperature `theta` `(ncol, nlev)` \[K\].
    pub theta: Vec<T>,
    /// Optional zonal gradient of potential temperature `PTETAL` `(ncol, nlev)` [K m-1].
    pub theta_l: Option<Vec<T>>,
    /// Optional meridional gradient of potential temperature `PTETAM` `(ncol, nlev)` [K m-1].
    pub theta_m: Option<Vec<T>>,
}

/// Validate hybrid half-level coefficient slices `(ak, bk)` and return `nlev = ak.len() - 1`.
pub(crate) fn validate_hybrid_ab(ak: &[f64], bk: &[f64], min_nlev: usize) -> Result<usize> {
    if ak.len() != bk.len() {
        return Err(FullposError::dim_mismatch(
            format!("ak.len() == bk.len() ({})", ak.len()),
            format!("bk.len() = {}", bk.len()),
        ));
    }
    if ak.len() < min_nlev + 1 {
        return Err(FullposError::InvalidArgument(format!(
            "hybrid coefficients must contain at least {} half levels, got {}",
            min_nlev + 1,
            ak.len()
        )));
    }
    Ok(ak.len() - 1)
}

/// Compute clamped PP-chain half/full pressures for a single column (matching legacy PP wrappers).
///
/// Half-level pressures are evaluated at every `k in 0..=nlev` via `ak[k] + bk[k] * ps`,
/// clamping values `<= 0` to `0.1 Pa`, and full-level pressures as midpoints `0.5 * (p_{k-1/2} + p_{k+1/2})`.
#[inline]
pub(crate) fn compute_pp_pressures_col(
    ak: &[f64],
    bk: &[f64],
    ps: f64,
    presh: &mut [f64],
    presf: &mut [f64],
) {
    let nlev = presf.len();
    for k in 0..=nlev {
        let p = ak[k] + bk[k] * ps;
        presh[k] = if p <= 0.0 { PP_PRESSURE_FLOOR } else { p };
    }
    for k in 0..nlev {
        let p = 0.5 * (presh[k] + presh[k + 1]);
        presf[k] = if p <= 0.0 { PP_PRESSURE_FLOOR } else { p };
    }
}

/// Populate half- and full-level pressures using a precomputed [`HybridTopPrefix`] for
/// pure-pressure top levels `0..n_pure_p` (bit-for-bit identical to [`compute_pp_pressures_col`]).
#[inline]
pub(crate) fn compute_pp_pressures_col_with_prefix(
    ak: &[f64],
    bk: &[f64],
    ps: f64,
    prefix: &HybridTopPrefix,
    presh: &mut [f64],
    presf: &mut [f64],
) {
    let nlev = presf.len();
    let m = prefix.n_pure_p;
    if m == 0 {
        compute_pp_pressures_col(ak, bk, ps, presh, presf);
        return;
    }
    presh[..=m].copy_from_slice(&prefix.presh);
    presf[..m].copy_from_slice(&prefix.presf);
    for k in (m + 1)..=nlev {
        let p = ak[k] + bk[k] * ps;
        presh[k] = if p <= 0.0 { PP_PRESSURE_FLOOR } else { p };
    }
    for k in m..nlev {
        let p = 0.5 * (presh[k] + presh[k + 1]);
        presf[k] = if p <= 0.0 { PP_PRESSURE_FLOOR } else { p };
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn init_gphpre_top(
    presh: &[f64],
    vdelb: &[f64],
    has_zero_top: bool,
    top_pressure: f64,
    delp: &mut [f64],
    rdelp: &mut [f64],
    lnpr: &mut [f64],
    alph: &mut [f64],
    rtgr: &mut [f64],
) -> Result<usize> {
    if has_zero_top {
        if !presh[0].is_finite() || !presh[1].is_finite() || presh[1] <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: invalid half-level pressure at top layer ({}, {})",
                presh[0], presh[1]
            )));
        }
        let dp0 = presh[1] - presh[0];
        if !dp0.is_finite() || dp0 <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive pressure thickness at top model layer: {dp0}"
            )));
        }
        let rdp0 = 1.0 / dp0;
        delp[0] = dp0;
        rdelp[0] = rdp0;
        lnpr[0] = (presh[1] / top_pressure).ln();
        alph[0] = RHYDR0;
        rtgr[0] = rdp0 * vdelb[0];
        Ok(1)
    } else {
        if !presh[0].is_finite() || presh[0] <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive top half-level pressure: {}",
                presh[0]
            )));
        }
        Ok(0)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_gphpre_xyb_range(
    k_start: usize,
    k_end: usize,
    bk: &[f64],
    vdelb: &[f64],
    vc: &[f64],
    presh: &[f64],
    delp: &mut [f64],
    rdelp: &mut [f64],
    lnpr: &mut [f64],
    alph: &mut [f64],
    rtgr: &mut [f64],
) -> Result<()> {
    if k_start >= k_end {
        return Ok(());
    }
    let mut inv_prev = 1.0 / presh[k_start];
    for k in k_start..k_end {
        let p_bot = presh[k + 1];
        let p_top = presh[k];
        if !p_top.is_finite() || !p_bot.is_finite() || p_bot <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: invalid half-level pressure at level {}: {p_bot}",
                k + 1
            )));
        }
        let dp = p_bot - p_top;
        if !dp.is_finite() || dp <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive pressure thickness at layer {k}: {dp}"
            )));
        }
        let rdp = 1.0 / dp;
        delp[k] = dp;
        rdelp[k] = rdp;
        if p_top > 0.0 && dp <= 1.0e-2 * p_top {
            let eps = dp / p_top;
            let ln_ratio = eps.ln_1p();
            let alph_over_eps = eval_thin_alph_over_eps(eps);
            let a_k = eps * alph_over_eps;
            lnpr[k] = ln_ratio;
            alph[k] = a_k;
            rtgr[k] = (bk[k] * (1.0 - a_k) + vdelb[k] * alph_over_eps) / p_top;
        } else {
            let ln_ratio = (p_bot * inv_prev).ln();
            lnpr[k] = ln_ratio;
            alph[k] = 1.0 - p_top * rdp * ln_ratio;
            rtgr[k] = rdp * (vdelb[k] + vc[k] * ln_ratio * rdp);
        }
        inv_prev = 1.0 / p_bot;
    }
    Ok(())
}

#[inline]
fn fill_gphpre_presf_range(
    k_start: usize,
    k_end: usize,
    laprxpk: bool,
    presh: &[f64],
    alph: &[f64],
    presf: &mut [f64],
) {
    if laprxpk {
        for k in k_start..k_end {
            presf[k] = 0.5 * (presh[k] + presh[k + 1]);
        }
    } else {
        for k in k_start..k_end {
            presf[k] = (-alph[k]).exp() * presh[k + 1];
        }
    }
}

#[inline]
fn fill_gphpre_presh_tail(ak: &[f64], bk: &[f64], ps: f64, k_start: usize, presh: &mut [f64]) {
    let nlev = presh.len() - 1;
    for k in k_start..=nlev {
        presh[k] = ak[k] + bk[k] * ps;
    }
}

#[inline]
fn eval_gphpre_presf_midpoint_range(
    k_start: usize,
    k_end: usize,
    presh: &[f64],
    presf: &mut [f64],
) -> Result<()> {
    for k in k_start..k_end {
        let p_bot = presh[k + 1];
        let p_top = presh[k];
        if !p_top.is_finite() || !p_bot.is_finite() || p_bot <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: invalid half-level pressure at level {}: {p_bot}",
                k + 1
            )));
        }
        if p_bot <= p_top {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive pressure thickness at layer {k}"
            )));
        }
        presf[k] = 0.5 * (p_top + p_bot);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finish_gphpre_batch(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    ps_min: f64,
    ps_max: f64,
    has_zero_top: bool,
    laprxpk: bool,
    top_pressure: f64,
) -> Result<(Vec<f64>, Vec<f64>, bool, HybridTopPrefix)> {
    let reversed = validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?;
    if reversed {
        return Err(FullposError::InvalidArgument(
            "hybrid half-level pressures must be strictly ascending top-down (level 0 at TOA -> level nlev at surface)"
                .to_string(),
        ));
    }
    let (vdelb, vc) = build_vdelb_vc(ak, bk);
    let prefix =
        HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top, top_pressure, laprxpk)?;
    Ok((vdelb, vc, has_zero_top, prefix))
}

/// Validate `ps`, compute `vdelb`/`vc`, detect `has_zero_top`, and build `HybridTopPrefix`
/// for hybrid-coordinate `GPHPRE` batch kernels.
pub(crate) fn prepare_gphpre_batch(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    laprxpk: bool,
    top_pressure: f64,
) -> Result<(Vec<f64>, Vec<f64>, bool, HybridTopPrefix)> {
    let nlev = ak.len().saturating_sub(1);
    validate_hybrid_coeffs(ak, bk, nlev)?;
    let (ps_min, ps_max) = validate_surface_pressures(ps, ps.len())?;
    let has_zero_top = ps.iter().any(|&p_s| ak[0] + bk[0] * p_s <= top_pressure);
    finish_gphpre_batch(
        ak,
        bk,
        nlev,
        ps_min,
        ps_max,
        has_zero_top,
        laprxpk,
        top_pressure,
    )
}

/// Tolerant variant of [`prepare_gphpre_batch`] for weather/diagnostic hybrid kernels:
/// ignores masked (`NaN`, non-finite, or `<= 0.0`) `surface_pressure` columns and falls back
/// to `101_325.0 Pa` when every column is masked.
pub(crate) fn prepare_gphpre_batch_tolerant(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    laprxpk: bool,
    top_pressure: f64,
) -> Result<(Vec<f64>, Vec<f64>, bool, HybridTopPrefix)> {
    let nlev = ak.len().saturating_sub(1);
    validate_hybrid_coeffs(ak, bk, nlev)?;
    let ((ps_min, ps_max), _) = tolerant_surface_pressure_bounds(ps, ps.len())?;
    let has_zero_top = !ps.is_empty()
        && (ak[0] + bk[0] * ps_min <= top_pressure || ak[0] + bk[0] * ps_max <= top_pressure);
    finish_gphpre_batch(
        ak,
        bk,
        nlev,
        ps_min,
        ps_max,
        has_zero_top,
        laprxpk,
        top_pressure,
    )
}

/// Compute CY49R1 `GPHPRE` half/full pressures and `XYB` factors for a single column,
/// reusing precomputed pure-pressure top levels from [`HybridTopPrefix`] (bit-for-bit identical
/// to [`gphpre_col`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gphpre_col_with_prefix(
    ak: &[f64],
    bk: &[f64],
    vdelb: &[f64],
    vc: &[f64],
    ps: f64,
    has_zero_top: bool,
    top_pressure: f64,
    laprxpk: bool,
    prefix: &HybridTopPrefix,
    presh: &mut [f64],
    presf: &mut [f64],
    delp: &mut [f64],
    rdelp: &mut [f64],
    lnpr: &mut [f64],
    alph: &mut [f64],
    rtgr: &mut [f64],
) -> Result<()> {
    let m = prefix.n_pure_p;
    if m == 0 {
        return gphpre_col(
            ak,
            bk,
            vdelb,
            vc,
            ps,
            has_zero_top,
            top_pressure,
            laprxpk,
            presh,
            presf,
            delp,
            rdelp,
            lnpr,
            alph,
            rtgr,
        );
    }
    let nlev = presf.len();
    if !ps.is_finite() || ps <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "surface pressure must be positive and finite, got {ps}"
        )));
    }
    presh[..=m].copy_from_slice(&prefix.presh);
    presf[..m].copy_from_slice(&prefix.presf);
    delp[..m].copy_from_slice(&prefix.delp);
    rdelp[..m].copy_from_slice(&prefix.rdelp);
    lnpr[..m].copy_from_slice(&prefix.lnpr);
    alph[..m].copy_from_slice(&prefix.alph);
    rtgr[..m].copy_from_slice(&prefix.rtgr);

    fill_gphpre_presh_tail(ak, bk, ps, m + 1, presh);
    eval_gphpre_xyb_range(m, nlev, bk, vdelb, vc, presh, delp, rdelp, lnpr, alph, rtgr)?;
    fill_gphpre_presf_range(m, nlev, laprxpk, presh, alph, presf);
    Ok(())
}

/// Compute ONLY `GPHPRE` half- and full-level pressures (`LAPRXPK = true`) with exact `GPHPRE`
/// validation and [`HybridTopPrefix`] reuse, skipping unused `delp`/`rdelp`/`lnpr`/`alph`/`rtgr`
/// (used by `APACHE`, bit-for-bit identical to `gphpre_col`'s `presh` and `presf`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gphpre_pressures_col_with_prefix(
    ak: &[f64],
    bk: &[f64],
    ps: f64,
    has_zero_top: bool,
    prefix: &HybridTopPrefix,
    presh: &mut [f64],
    presf: &mut [f64],
) -> Result<()> {
    let nlev = presf.len();
    if !ps.is_finite() || ps <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "surface pressure must be positive and finite, got {ps}"
        )));
    }
    let m = prefix.n_pure_p;
    if m > 0 {
        presh[..=m].copy_from_slice(&prefix.presh);
        presf[..m].copy_from_slice(&prefix.presf);
        fill_gphpre_presh_tail(ak, bk, ps, m + 1, presh);
        return eval_gphpre_presf_midpoint_range(m, nlev, presh, presf);
    }

    fill_gphpre_presh_tail(ak, bk, ps, 0, presh);
    let k_start = if has_zero_top {
        if presh[1] <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive half-level pressure at level 1: {}",
                presh[1]
            )));
        }
        if presh[1] == presh[0] {
            return Err(FullposError::NumericalError(
                "gphpre: zero pressure thickness at top model layer".to_string(),
            ));
        }
        presf[0] = 0.5 * (presh[0] + presh[1]);
        1
    } else {
        if presh[0] <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive top half-level pressure: {}",
                presh[0]
            )));
        }
        0
    };
    eval_gphpre_presf_midpoint_range(k_start, nlev, presh, presf)
}

/// Compute CY49R1 `GPHPRE` half/full pressures and `XYB` factors for a single column.
///
/// Mirrors `extern/fullpos/upstream/arpifs/adiab/gphpre.F90` (`LVERTFE = .FALSE.`, `NDLNPR = 0`).
/// In particular, `presh[nlev]` is kept equal to `ps`, while `presh[0..nlev]` are evaluated from
/// `ak[k] + bk[k] * ps`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gphpre_col(
    ak: &[f64],
    bk: &[f64],
    vdelb: &[f64],
    vc: &[f64],
    ps: f64,
    has_zero_top: bool,
    top_pressure: f64,
    laprxpk: bool,
    presh: &mut [f64],
    presf: &mut [f64],
    delp: &mut [f64],
    rdelp: &mut [f64],
    lnpr: &mut [f64],
    alph: &mut [f64],
    rtgr: &mut [f64],
) -> Result<()> {
    let nlev = presf.len();
    if !ps.is_finite() || ps <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "surface pressure must be positive and finite, got {ps}"
        )));
    }
    fill_gphpre_presh_tail(ak, bk, ps, 0, presh);
    let k_start = init_gphpre_top(
        presh,
        vdelb,
        has_zero_top,
        top_pressure,
        delp,
        rdelp,
        lnpr,
        alph,
        rtgr,
    )?;
    eval_gphpre_xyb_range(
        k_start, nlev, bk, vdelb, vc, presh, delp, rdelp, lnpr, alph, rtgr,
    )?;
    fill_gphpre_presf_range(0, nlev, laprxpk, presh, alph, presf);
    Ok(())
}

/// Compute half-level and full-level pressures and hydrostatic `XYB` factors (`GPHPRE`, CY49R1).
///
/// Uses the standard OpenIFS FULLPOS vertical discretization (`LVERTFE = false`, `NDLNPR = 0`,
/// `LAPRXPK = true`).
pub fn gphpre(ak: &[f64], bk: &[f64], ps: &[f64]) -> Result<HalfFullPressures> {
    gphpre_with_laprxpk(ak, bk, ps, true)
}

/// Compute `GPHPRE` with explicit `LAPRXPK` selection (`true` = arithmetic midpoint,
/// `false` = exponential `exp(-alpha) * p_{k+1/2}`).
pub fn gphpre_with_laprxpk(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    laprxpk: bool,
) -> Result<HalfFullPressures> {
    let nlev = validate_hybrid_ab(ak, bk, 1)?;
    let ncol = ps.len();
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(
            "gphpre requires at least one column".to_string(),
        ));
    }

    // Match gphpre.F90 lines 235-245 global IFIRST test over the column set.
    let top_pressure = fullpos_core::runtime_config::top_pressure_pa();
    let (vdelb, vc, has_zero_top, prefix) =
        prepare_gphpre_batch(ak, bk, ps, laprxpk, top_pressure)?;

    let nlev_h = nlev + 1;
    let total_f = ncol * nlev;
    let mut presh = vec![0.0_f64; ncol * nlev_h];
    let mut presf = vec![0.0_f64; total_f];
    let mut delp = vec![0.0_f64; total_f];
    let mut rdelp = vec![0.0_f64; total_f];
    let mut lnpr = vec![0.0_f64; total_f];
    let mut alph = vec![0.0_f64; total_f];
    let mut rtgr = vec![0.0_f64; total_f];

    if should_parallelize(total_f) {
        const TILE_COLS: usize = 64;
        let jobs: Vec<_> = presh
            .chunks_mut(TILE_COLS * nlev_h)
            .zip(presf.chunks_mut(TILE_COLS * nlev))
            .zip(delp.chunks_mut(TILE_COLS * nlev))
            .zip(rdelp.chunks_mut(TILE_COLS * nlev))
            .zip(lnpr.chunks_mut(TILE_COLS * nlev))
            .zip(alph.chunks_mut(TILE_COLS * nlev))
            .zip(rtgr.chunks_mut(TILE_COLS * nlev))
            .zip(ps.chunks(TILE_COLS))
            .collect();
        try_par_for_each_vec(
            jobs,
            true,
            |(((((((ph_t, pf_t), dp_t), rdp_t), lp_t), al_t), rt_t), ps_t)| -> Result<()> {
                for (lj, &p_s) in ps_t.iter().enumerate() {
                    let fh = lj * nlev_h..(lj + 1) * nlev_h;
                    let ff = lj * nlev..(lj + 1) * nlev;
                    gphpre_col_with_prefix(
                        ak,
                        bk,
                        &vdelb,
                        &vc,
                        p_s,
                        has_zero_top,
                        top_pressure,
                        laprxpk,
                        &prefix,
                        &mut ph_t[fh],
                        &mut pf_t[ff.clone()],
                        &mut dp_t[ff.clone()],
                        &mut rdp_t[ff.clone()],
                        &mut lp_t[ff.clone()],
                        &mut al_t[ff.clone()],
                        &mut rt_t[ff],
                    )?;
                }
                Ok(())
            },
        )?;
    } else {
        for (j, &ps_j) in ps.iter().enumerate() {
            let fh = j * nlev_h..(j + 1) * nlev_h;
            let ff = j * nlev..(j + 1) * nlev;
            gphpre_col_with_prefix(
                ak,
                bk,
                &vdelb,
                &vc,
                ps_j,
                has_zero_top,
                top_pressure,
                laprxpk,
                &prefix,
                &mut presh[fh],
                &mut presf[ff.clone()],
                &mut delp[ff.clone()],
                &mut rdelp[ff.clone()],
                &mut lnpr[ff.clone()],
                &mut alph[ff.clone()],
                &mut rtgr[ff],
            )?;
        }
    }

    Ok(HalfFullPressures {
        ncol,
        nlev,
        presh,
        presf,
        delp,
        rdelp,
        lnpr,
        alph,
        rtgr,
    })
}

/// Integrate hydrostatic geopotential for a single column (CY49R1 `GPGEO` VFD).
#[inline]
pub(crate) fn gpgeo_col(
    temp: &[f64],
    r_moist: &[f64],
    lnpr: &[f64],
    alph: &[f64],
    orog: f64,
    phi_half: &mut [f64],
    phi_full: &mut [f64],
) {
    let nlev = temp.len();
    phi_half[nlev] = orog;
    for k in (0..nlev).rev() {
        let rt = r_moist[k] * temp[k];
        let phi_bot = phi_half[k + 1];
        phi_half[k] = phi_bot + rt * lnpr[k];
        phi_full[k] = phi_bot + alph[k] * rt;
    }
}

/// Integrate hydrostatic geopotential for a single column (CY49R1 `GPGEO` VFD) and return
/// `true` iff `phi_half[1..=nlev]` is finite and non-increasing
/// (`phi_half[1] >= phi_half[2] >= ... >= phi_half[nlev]`).
#[inline]
pub(crate) fn gpgeo_col_monotonic(
    temp: &[f64],
    r_moist: &[f64],
    lnpr: &[f64],
    alph: &[f64],
    orog: f64,
    phi_half: &mut [f64],
    phi_full: &mut [f64],
) -> bool {
    let nlev = temp.len();
    let mut non_increasing_finite = orog.is_finite();
    phi_half[nlev] = orog;
    for k in (0..nlev).rev() {
        let rt = r_moist[k] * temp[k];
        let phi_bot = phi_half[k + 1];
        let phi_top = phi_bot + rt * lnpr[k];
        phi_half[k] = phi_top;
        phi_full[k] = phi_bot + alph[k] * rt;
        if k >= 1 {
            non_increasing_finite &= phi_top >= phi_bot && phi_top < f64::INFINITY;
        }
    }
    non_increasing_finite
}

/// Integrate hydrostatic geopotential at half and full levels (`GPGEO`, CY49R1).
///
/// Accumulates **bottom-up** (`k = nlev - 1` down to `0`) from `orography_geopotential`
/// (`phi_half[nlev]`): `phi_full[k] = phi_half[k + 1] + alph[k] * R_k * T_k` and
/// `phi_half[k] = phi_half[k + 1] + lnpr[k] * R_k * T_k` using `(alph, lnpr)` from [`gphpre`].
pub fn gpgeo(
    temperature: &[f64],
    r_moist: &[f64],
    pressures: &HalfFullPressures,
    orography_geopotential: &[f64],
) -> Result<GeopotentialProfile> {
    let ncol = pressures.ncol;
    let nlev = pressures.nlev;
    let total = ncol * nlev;
    if temperature.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total} ({ncol}x{nlev})"),
            temperature.len().to_string(),
        ));
    }
    if r_moist.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("r_moist length {total} ({ncol}x{nlev})"),
            r_moist.len().to_string(),
        ));
    }
    if orography_geopotential.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("orography_geopotential length {ncol}"),
            orography_geopotential.len().to_string(),
        ));
    }

    let nlev_h = nlev + 1;
    let mut phi_half = vec![0.0_f64; ncol * nlev_h];
    let mut phi_full = vec![0.0_f64; total];

    if should_parallelize(total) {
        const TILE_COLS: usize = 64;
        let jobs: Vec<_> = phi_half
            .chunks_mut(TILE_COLS * nlev_h)
            .zip(phi_full.chunks_mut(TILE_COLS * nlev))
            .enumerate()
            .collect();
        par_for_each_vec(jobs, true, |(ti, (ph_t, pf_t))| {
            let col_start = ti * TILE_COLS;
            let tw = pf_t.len() / nlev;
            for lj in 0..tw {
                let j = col_start + lj;
                let ff = j * nlev..(j + 1) * nlev;
                let lfh = lj * nlev_h..(lj + 1) * nlev_h;
                let lff = lj * nlev..(lj + 1) * nlev;
                gpgeo_col(
                    &temperature[ff.clone()],
                    &r_moist[ff.clone()],
                    &pressures.lnpr[ff.clone()],
                    &pressures.alph[ff],
                    orography_geopotential[j],
                    &mut ph_t[lfh],
                    &mut pf_t[lff],
                );
            }
        });
    } else {
        for (j, &orog) in orography_geopotential.iter().enumerate() {
            let fh = j * nlev_h..(j + 1) * nlev_h;
            let ff = j * nlev..(j + 1) * nlev;
            gpgeo_col(
                &temperature[ff.clone()],
                &r_moist[ff.clone()],
                &pressures.lnpr[ff.clone()],
                &pressures.alph[ff.clone()],
                orog,
                &mut phi_half[fh],
                &mut phi_full[ff],
            );
        }
    }

    Ok(GeopotentialProfile {
        ncol,
        nlev,
        phi_half,
        phi_full,
    })
}

#[inline]
pub(crate) fn gprcp_point_with(q: f64, tc: CustomThermo) -> (f64, f64, f64) {
    tc.gprcp_point(q)
}

#[inline(never)]
fn gprcp_impl(q: &[f64], ncol: usize, nlev: usize, tc: CustomThermo) -> Result<MoistThermoProfile> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "gprcp requires non-empty (ncol, nlev) dimensions".to_string(),
        ));
    }
    let total = ncol * nlev;
    if q.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("q length {total} ({ncol}x{nlev})"),
            q.len().to_string(),
        ));
    }

    let mut r = vec![0.0_f64; total];
    let mut cp = vec![0.0_f64; total];
    let mut kappa = vec![0.0_f64; total];

    let run_chunk = |q_s: &[f64], r_s: &mut [f64], cp_s: &mut [f64], k_s: &mut [f64]| {
        for i in 0..q_s.len() {
            let (rv, cpv, kv) = tc.gprcp_point(q_s[i]);
            r_s[i] = rv;
            cp_s[i] = cpv;
            k_s[i] = kv;
        }
    };

    par_chunks_mut_3(
        &mut r,
        &mut cp,
        &mut kappa,
        4096,
        should_parallelize(total),
        |start, r_s, cp_s, k_s| run_chunk(&q[start..start + r_s.len()], r_s, cp_s, k_s),
    );

    Ok(MoistThermoProfile { r, cp, kappa })
}

/// Compute moist-air `R`, `Cp`, and `kappa = R / Cp` from specific humidity (`GPRCP`, CY49R1).
pub fn gprcp(q: &[f64], ncol: usize, nlev: usize) -> Result<MoistThermoProfile> {
    gprcp_impl(q, ncol, nlev, resolve_custom_thermo(None)?)
}

/// Compute moist-air `R`, `Cp`, and `kappa = R / Cp` with custom [`ThermodynamicConstants`].
pub fn gprcp_with_constants(
    q: &[f64],
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<MoistThermoProfile> {
    gprcp_impl(q, ncol, nlev, constants.into_effective_custom()?)
}

#[inline(never)]
fn run_gprcp_kappa_chunk(
    q: FloatSlice<'_>,
    start: usize,
    mut out_chunk: FloatOutSlice<'_>,
    tc: CustomThermo,
) {
    let len = out_chunk.len();
    let mut q_buf = [0.0_f64; 256];
    let mut out_buf = [0.0_f64; 256];
    let mut off = 0;
    while off < len {
        let n = (len - off).min(256);
        let q_s = q.read_f64(start + off..start + off + n, &mut q_buf);
        for i in 0..n {
            let (_, _, kv) = tc.gprcp_point(q_s[i]);
            out_buf[i] = kv;
        }
        out_chunk.write_f64(off..off + n, &out_buf[..n]);
        off += n;
    }
}

#[inline(never)]
fn gprcp_kappa_impl(
    q: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    tc: CustomThermo,
) -> Result<FloatOutBuf> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "gprcp_kappa requires non-empty (ncol, nlev) dimensions".to_string(),
        ));
    }
    let total = ncol * nlev;
    if q.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("q length {total} ({ncol}x{nlev})"),
            q.len().to_string(),
        ));
    }

    let mut out = FloatOutBuf::zeros(total, q.is_f32());
    let par = should_parallelize(total);
    out.for_each_chunk_mut(4096, par, |chunk_idx, chunk| {
        run_gprcp_kappa_chunk(q, chunk_idx * 4096, chunk, tc);
        Ok(())
    })?;
    Ok(out)
}

/// Compute `kappa = R / Cp` directly from specific humidity `q` `(ncol, nlev)` via CY49R1 `GPRCP`.
pub fn gprcp_kappa<T: FullposFloat>(q: &[T], ncol: usize, nlev: usize) -> Result<Vec<T>> {
    gprcp_kappa_impl(
        FloatSlice::from_slice(q),
        ncol,
        nlev,
        resolve_custom_thermo(None)?,
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Compute `kappa = R / Cp` with custom [`ThermodynamicConstants`].
pub fn gprcp_kappa_with_constants<T: FullposFloat>(
    q: &[T],
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    gprcp_kappa_impl(
        FloatSlice::from_slice(q),
        ncol,
        nlev,
        constants.into_effective_custom()?,
    )
    .and_then(FloatOutBuf::into_vec)
}

#[inline(never)]
fn run_gptet_chunk(
    temperature: &[f64],
    presf: &[f64],
    kappa: Option<&[f64]>,
    start: usize,
    out: &mut [f64],
    zusratm: f64,
    rkappa: f64,
) -> Result<()> {
    for i in 0..out.len() {
        let g_idx = start + i;
        let p = presf[g_idx];
        if p <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gptet: non-positive full-level pressure {p}"
            )));
        }
        let k = kappa.map_or(rkappa, |kap| kap[g_idx]);
        out[i] = temperature[g_idx] * (p * zusratm).powf(-k);
    }
    Ok(())
}

#[inline(never)]
fn gptet_impl(
    temperature: &[f64],
    presf: &[f64],
    kappa: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    tc: CustomThermo,
) -> Result<Vec<f64>> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "gptet requires non-empty (ncol, nlev) dimensions".to_string(),
        ));
    }
    let total = ncol * nlev;
    if temperature.len() != total || presf.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and presf length {total} ({ncol}x{nlev})"),
            format!("({}, {})", temperature.len(), presf.len()),
        ));
    }
    if let Some(kap) = kappa {
        if kap.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("kappa length {total} ({ncol}x{nlev})"),
                kap.len().to_string(),
            ));
        }
    }

    let zusratm = 1.0 / RATM;
    let rkappa = tc.rkappa();
    let mut theta = vec![0.0_f64; total];

    try_par_chunks_mut(
        &mut theta,
        4096,
        should_parallelize(total),
        |start, chunk| run_gptet_chunk(temperature, presf, kappa, start, chunk, zusratm, rkappa),
    )?;

    Ok(theta)
}

/// Compute potential temperature `theta = T * (presf / RATM)^(-kappa)` (`GPTET`),
/// supporting both dry-air `RKAPPA = RD / RCPD` and moist-air `kappa` from [`gprcp`].
pub fn gptet(
    temperature: &[f64],
    presf: &[f64],
    kappa: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
) -> Result<Vec<f64>> {
    gptet_impl(
        temperature,
        presf,
        kappa,
        ncol,
        nlev,
        resolve_custom_thermo(None)?,
    )
}

/// Compute potential temperature `theta` with custom [`ThermodynamicConstants`].
pub fn gptet_with_constants(
    temperature: &[f64],
    presf: &[f64],
    kappa: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    gptet_impl(
        temperature,
        presf,
        kappa,
        ncol,
        nlev,
        constants.into_effective_custom()?,
    )
}

/// Diagnose Ertel potential vorticity and moist-air potential temperature (`GPPVO`, CY49R1).
///
/// Mirrors `extern/fullpos/upstream/arpifs/adiab/gppvo.F90` and
/// `legacy/src/_vertical_native_wrappers.F90` (`fullpos_diagnose_potential_vorticity_c`).
#[allow(clippy::too_many_arguments)]
pub fn gppvo<T: FullposFloat>(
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
    gppvo_with_gradients(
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
        false,
    )
}

/// Diagnose Ertel potential vorticity and moist-air potential temperature with custom
/// [`ThermodynamicConstants`] (`GPPVO`, CY49R1).
#[allow(clippy::too_many_arguments)]
pub fn gppvo_with_constants<T: FullposFloat>(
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
    constants: &ThermodynamicConstants,
) -> Result<PotentialVorticityDiagnostics<T>> {
    gppvo_with_gradients_and_constants(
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
        false,
        constants,
    )
}

/// Diagnose Ertel potential vorticity, potential temperature, and optionally CY49R1
/// `PTETAL` / `PTETAM` horizontal potential-temperature gradients (`GPPVO`, CY49R1).
#[allow(clippy::too_many_arguments)]
pub fn gppvo_with_gradients<T: FullposFloat>(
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
    include_theta_gradients: bool,
) -> Result<PotentialVorticityDiagnostics<T>> {
    gppvo_with_gradients_erased(
        ncol,
        nlev,
        FloatSlice::from_slice(u),
        FloatSlice::from_slice(v),
        FloatSlice::from_slice(temperature),
        FloatSlice::from_slice(vorticity),
        FloatSlice::from_slice(tm),
        FloatSlice::from_slice(tl),
        FloatSlice::from_slice(spm),
        FloatSlice::from_slice(spl),
        FloatSlice::from_slice(kappa),
        ak,
        bk,
        ps,
        coriolis,
        include_theta_gradients,
        resolve_custom_thermo(None)?,
    )
    .and_then(GppvoOutBufs::into_diagnostics)
}

/// Diagnose Ertel potential vorticity and moist-air potential temperature with custom
/// [`ThermodynamicConstants`] (`GPPVO`, CY49R1).
#[allow(clippy::too_many_arguments)]
pub fn gppvo_with_gradients_and_constants<T: FullposFloat>(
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
    include_theta_gradients: bool,
    constants: &ThermodynamicConstants,
) -> Result<PotentialVorticityDiagnostics<T>> {
    gppvo_with_gradients_erased(
        ncol,
        nlev,
        FloatSlice::from_slice(u),
        FloatSlice::from_slice(v),
        FloatSlice::from_slice(temperature),
        FloatSlice::from_slice(vorticity),
        FloatSlice::from_slice(tm),
        FloatSlice::from_slice(tl),
        FloatSlice::from_slice(spm),
        FloatSlice::from_slice(spl),
        FloatSlice::from_slice(kappa),
        ak,
        bk,
        ps,
        coriolis,
        include_theta_gradients,
        constants.into_effective_custom()?,
    )
    .and_then(GppvoOutBufs::into_diagnostics)
}

struct GppvoOutBufs {
    pv: FloatOutBuf,
    theta: FloatOutBuf,
    theta_l: Option<FloatOutBuf>,
    theta_m: Option<FloatOutBuf>,
}

impl GppvoOutBufs {
    fn into_diagnostics<T: FullposFloat>(self) -> Result<PotentialVorticityDiagnostics<T>> {
        Ok(PotentialVorticityDiagnostics {
            pv: self.pv.into_vec()?,
            theta: self.theta.into_vec()?,
            theta_l: self.theta_l.map(FloatOutBuf::into_vec).transpose()?,
            theta_m: self.theta_m.map(FloatOutBuf::into_vec).transpose()?,
        })
    }
}

fn for_each_gppvo_chunk_mut(
    pv: &mut FloatOutBuf,
    theta: &mut FloatOutBuf,
    theta_l: &mut Option<FloatOutBuf>,
    theta_m: &mut Option<FloatOutBuf>,
    chunk_elems: usize,
    par: bool,
    f: impl Fn(
            usize,
            FloatOutSlice<'_>,
            FloatOutSlice<'_>,
            Option<FloatOutSlice<'_>>,
            Option<FloatOutSlice<'_>>,
        ) -> Result<()>
        + Sync,
) -> Result<()> {
    if !par {
        return f(
            0,
            pv.as_mut_slice(),
            theta.as_mut_slice(),
            theta_l.as_mut().map(FloatOutBuf::as_mut_slice),
            theta_m.as_mut().map(FloatOutBuf::as_mut_slice),
        );
    }
    match (pv, theta, theta_l, theta_m) {
        (
            FloatOutBuf::F32(pv_v),
            FloatOutBuf::F32(th_v),
            Some(FloatOutBuf::F32(tl_v)),
            Some(FloatOutBuf::F32(tm_v)),
        ) => {
            let jobs: Vec<_> = pv_v
                .chunks_mut(chunk_elems)
                .zip(th_v.chunks_mut(chunk_elems))
                .zip(tl_v.chunks_mut(chunk_elems))
                .zip(tm_v.chunks_mut(chunk_elems))
                .enumerate()
                .collect();
            try_par_for_each_vec(jobs, true, |(idx, (((pv_c, th_c), tl_c), tm_c))| {
                f(
                    idx,
                    FloatOutSlice::F32(pv_c),
                    FloatOutSlice::F32(th_c),
                    Some(FloatOutSlice::F32(tl_c)),
                    Some(FloatOutSlice::F32(tm_c)),
                )
            })
        }
        (FloatOutBuf::F32(pv_v), FloatOutBuf::F32(th_v), None, None) => {
            try_par_chunks_mut_2(pv_v, th_v, chunk_elems, true, |start, pv_c, th_c| {
                f(
                    start / chunk_elems,
                    FloatOutSlice::F32(pv_c),
                    FloatOutSlice::F32(th_c),
                    None,
                    None,
                )
            })
        }
        (
            FloatOutBuf::F64(pv_v),
            FloatOutBuf::F64(th_v),
            Some(FloatOutBuf::F64(tl_v)),
            Some(FloatOutBuf::F64(tm_v)),
        ) => {
            let jobs: Vec<_> = pv_v
                .chunks_mut(chunk_elems)
                .zip(th_v.chunks_mut(chunk_elems))
                .zip(tl_v.chunks_mut(chunk_elems))
                .zip(tm_v.chunks_mut(chunk_elems))
                .enumerate()
                .collect();
            try_par_for_each_vec(jobs, true, |(idx, (((pv_c, th_c), tl_c), tm_c))| {
                f(
                    idx,
                    FloatOutSlice::F64(pv_c),
                    FloatOutSlice::F64(th_c),
                    Some(FloatOutSlice::F64(tl_c)),
                    Some(FloatOutSlice::F64(tm_c)),
                )
            })
        }
        (FloatOutBuf::F64(pv_v), FloatOutBuf::F64(th_v), None, None) => {
            try_par_chunks_mut_2(pv_v, th_v, chunk_elems, true, |start, pv_c, th_c| {
                f(
                    start / chunk_elems,
                    FloatOutSlice::F64(pv_c),
                    FloatOutSlice::F64(th_c),
                    None,
                    None,
                )
            })
        }
        _ => unreachable!("mismatched GppvoOutBufs variants"),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_gppvo_tile(
    nlev: usize,
    u: FloatSlice<'_>,
    v: FloatSlice<'_>,
    temperature: FloatSlice<'_>,
    vorticity: FloatSlice<'_>,
    tm: FloatSlice<'_>,
    tl: FloatSlice<'_>,
    spm: FloatSlice<'_>,
    spl: FloatSlice<'_>,
    kappa: FloatSlice<'_>,
    ak: &[f64],
    bk: &[f64],
    zvbf: &[f64],
    ps: &[f64],
    coriolis: &[f64],
    rg: f64,
    zusratm: f64,
    zgs2: f64,
    col_start: usize,
    mut pv_chunk: FloatOutSlice<'_>,
    mut th_chunk: FloatOutSlice<'_>,
    mut th_l_chunk: Option<FloatOutSlice<'_>>,
    mut th_m_chunk: Option<FloatOutSlice<'_>>,
) -> Result<()> {
    let tile_cols = pv_chunk.len() / nlev;
    let is_f32 = u.is_f32();
    let scratch_len = if is_f32 { nlev } else { 0 };
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut rdelp = vec![0.0_f64; nlev];
    let mut theta_f64 = vec![0.0_f64; nlev];
    let mut ztetal = vec![0.0_f64; nlev];
    let mut ztetam = vec![0.0_f64; nlev];
    let mut pv_f64 = vec![0.0_f64; nlev];

    let mut u_buf = vec![0.0_f64; scratch_len];
    let mut v_buf = vec![0.0_f64; scratch_len];
    let mut t_buf = vec![0.0_f64; scratch_len];
    let mut vort_buf = vec![0.0_f64; scratch_len];
    let mut tm_buf = vec![0.0_f64; scratch_len];
    let mut tl_buf = vec![0.0_f64; scratch_len];
    let mut kap_buf = vec![0.0_f64; scratch_len];

    for local_j in 0..tile_cols {
        let j = col_start + local_j;
        let base = j * nlev;
        let local_r = local_j * nlev..(local_j + 1) * nlev;
        let ps_j = ps[j];
        let cor_j = coriolis[j];
        let spm_j = spm.get_f64(j);
        let spl_j = spl.get_f64(j);

        // Build half-level and full-level pressures + 1/delp (matching fullpos_diagnose_potential_vorticity_c).
        for k in 0..=nlev {
            let p = ak[k] + bk[k] * ps_j;
            if !p.is_finite() || p < 0.0 || (k > 0 && p <= 0.0) {
                return Err(FullposError::NumericalError(format!(
                    "gppvo: invalid half-level pressure {p} at col {j}, half-level {k}"
                )));
            }
            presh[k] = p;
        }

        let t_col = temperature.read_f64(base..base + nlev, &mut t_buf);
        let kap_col = kappa.read_f64(base..base + nlev, &mut kap_buf);
        let tm_col = tm.read_f64(base..base + nlev, &mut tm_buf);
        let tl_col = tl.read_f64(base..base + nlev, &mut tl_buf);

        for k in 0..nlev {
            let pf = 0.5 * (presh[k] + presh[k + 1]);
            if !pf.is_finite() || pf <= 0.0 {
                return Err(FullposError::NumericalError(format!(
                    "gppvo: non-positive full-level pressure {pf} at col {j}, level {k}"
                )));
            }
            let dp = presh[k + 1] - presh[k];
            if !dp.is_finite() || dp <= 0.0 {
                return Err(FullposError::NumericalError(format!(
                    "gppvo: non-positive pressure thickness at col {j}, level {k}: {dp}"
                )));
            }
            rdelp[k] = 1.0 / dp;

            let tk = t_col[k];
            let kapk = kap_col[k];
            let tmk = tm_col[k];
            let tlk = tl_col[k];

            let zpresm = zvbf[k] * spm_j;
            let zpresl = zvbf[k] * spl_j;
            let zuspt = 1.0 / tk;
            let zkspres = kapk / pf;
            let th = tk * (pf * zusratm).powf(-kapk);
            let th_m = th * (tmk * zuspt - zkspres * zpresm);
            let th_l = th * (tlk * zuspt - zkspres * zpresl);

            theta_f64[k] = th;
            ztetam[k] = th_m;
            ztetal[k] = th_l;
        }
        th_chunk.write_f64(local_r.clone(), &theta_f64);
        if let Some(ref mut out_l) = th_l_chunk {
            out_l.write_f64(local_r.clone(), &ztetal);
        }
        if let Some(ref mut out_m) = th_m_chunk {
            out_m.write_f64(local_r.clone(), &ztetam);
        }

        let u_col = u.read_f64(base..base + nlev, &mut u_buf);
        let v_col = v.read_f64(base..base + nlev, &mut v_buf);
        let vort_col = vorticity.read_f64(base..base + nlev, &mut vort_buf);

        // Vertical gradients and PV assembly (gppvo.F90 lines 232-268).
        for k in 0..nlev {
            let (zuz, zvz, ztetaz) = if k == 0 {
                let zgsdpt = rg * rdelp[0];
                (
                    (u_col[1] - u_col[0]) * zgsdpt,
                    (v_col[1] - v_col[0]) * zgsdpt,
                    (theta_f64[1] - theta_f64[0]) * zgsdpt,
                )
            } else if k == nlev - 1 {
                let zgsdpb = rg * rdelp[nlev - 1];
                (
                    (u_col[nlev - 1] - u_col[nlev - 2]) * zgsdpb,
                    (v_col[nlev - 1] - v_col[nlev - 2]) * zgsdpb,
                    (theta_f64[nlev - 1] - theta_f64[nlev - 2]) * zgsdpb,
                )
            } else {
                let zgs2dp = zgs2 * rdelp[k];
                (
                    (u_col[k + 1] - u_col[k - 1]) * zgs2dp,
                    (v_col[k + 1] - v_col[k - 1]) * zgs2dp,
                    (theta_f64[k + 1] - theta_f64[k - 1]) * zgs2dp,
                )
            };

            pv_f64[k] = -(vort_col[k] + cor_j) * ztetaz + zvz * ztetal[k] - zuz * ztetam[k];
        }
        pv_chunk.write_f64(local_r, &pv_f64);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn gppvo_with_gradients_erased(
    ncol: usize,
    nlev: usize,
    u: FloatSlice<'_>,
    v: FloatSlice<'_>,
    temperature: FloatSlice<'_>,
    vorticity: FloatSlice<'_>,
    tm: FloatSlice<'_>,
    tl: FloatSlice<'_>,
    spm: FloatSlice<'_>,
    spl: FloatSlice<'_>,
    kappa: FloatSlice<'_>,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
    include_theta_gradients: bool,
    tc: CustomThermo,
) -> Result<GppvoOutBufs> {
    if ncol == 0 || nlev <= 1 {
        return Err(FullposError::InvalidArgument(format!(
            "gppvo requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk half levels = {}", nlev + 1),
            format!("{}", ak.len()),
        ));
    }
    validate_hybrid_coeffs(ak, bk, nlev)?;
    let (ps_min, ps_max) = validate_surface_pressures(ps, ncol)?;
    if validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)? {
        return Err(FullposError::InvalidArgument(
            "gppvo: hybrid half-level pressures must be strictly ascending top-down".to_string(),
        ));
    }
    let total = ncol * nlev;
    for (name, len) in [
        ("u", u.len()),
        ("v", v.len()),
        ("temperature", temperature.len()),
        ("vorticity", vorticity.len()),
        ("tm", tm.len()),
        ("tl", tl.len()),
        ("kappa", kappa.len()),
    ] {
        if len != total {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {total} ({ncol}x{nlev})"),
                len.to_string(),
            ));
        }
    }
    for (name, len) in [
        ("spm", spm.len()),
        ("spl", spl.len()),
        ("ps", ps.len()),
        ("coriolis", coriolis.len()),
    ] {
        if len != ncol {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {ncol}"),
                len.to_string(),
            ));
        }
    }

    // Precompute full-level B-coefficients `ZVBF = 0.5 * (VBH(k-1) + VBH(k))` (gppvo.F90 line 184).
    let mut zvbf = vec![0.0_f64; nlev];
    for k in 0..nlev {
        zvbf[k] = 0.5 * (bk[k] + bk[k + 1]);
    }

    let is_f32 = u.is_f32();
    let mut pv_out = FloatOutBuf::zeros(total, is_f32);
    let mut theta_out = FloatOutBuf::zeros(total, is_f32);
    let mut theta_l_out = if include_theta_gradients {
        Some(FloatOutBuf::zeros(total, is_f32))
    } else {
        None
    };
    let mut theta_m_out = if include_theta_gradients {
        Some(FloatOutBuf::zeros(total, is_f32))
    } else {
        None
    };

    let rg = tc.g();
    let zusratm = 1.0 / RATM;
    let zgs2 = rg * 0.5;
    let tile_cols_size: usize = 256;
    let par = should_parallelize(total);

    for_each_gppvo_chunk_mut(
        &mut pv_out,
        &mut theta_out,
        &mut theta_l_out,
        &mut theta_m_out,
        tile_cols_size * nlev,
        par,
        |tile_idx, pv_c, th_c, th_l_c, th_m_c| {
            run_gppvo_tile(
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
                &zvbf,
                ps,
                coriolis,
                rg,
                zusratm,
                zgs2,
                tile_idx * tile_cols_size,
                pv_c,
                th_c,
                th_l_c,
                th_m_c,
            )
        },
    )?;

    Ok(GppvoOutBufs {
        pv: pv_out,
        theta: theta_out,
        theta_l: theta_l_out,
        theta_m: theta_m_out,
    })
}

/// Diagnose Ertel potential vorticity (`GPPVO`) matching `_vertical_native.diagnose_potential_vorticity`.
///
/// Evaluates `PV = -g * [ (zeta + f) * dtheta/dp - (dv/dp * dtheta/dx - du/dp * dtheta/dy) ]`
/// on top-down hybrid levels `(ak, bk, ps)` using `DefaultThermo` constants.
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

/// Diagnose Ertel potential vorticity with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_potential_vorticity_with_constants<T: FullposFloat>(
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
    constants: &ThermodynamicConstants,
) -> Result<PotentialVorticityDiagnostics<T>> {
    gppvo_with_constants(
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
        constants,
    )
}

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 Relative Humidity (`GPRH`, `gprh.F90` + `fcttre.func.h`)
// ---------------------------------------------------------------------------

pub use fullpos_core::thermo::{
    foealfa, foealfa_with_constants, saturation_vapor_pressure,
    saturation_vapor_pressure_with_constants,
};

/// Single-point OpenIFS CY49R1 `GPRH` relative humidity (fractional) and saturation vapor pressure \[Pa\].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gprh_point_with(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
    tc: &CustomThermo,
) -> (f64, f64) {
    let es = saturation_vapor_pressure_tetens(
        temperature,
        tc.t_ref(),
        tc.es_triple_point(),
        water_only,
        tc.r3les(),
        tc.r4les(),
        tc.r3ies(),
        tc.r4ies(),
        tc.rtice_offset(),
        tc.inv_rtice_span(),
    );
    let retv = tc.retv();
    let zrh =
        (pressure * specific_humidity * (retv + 1.0)) / ((1.0 + retv * specific_humidity) * es);
    let rh = if clip { zrh.clamp(rh_min, rh_max) } else { zrh };
    (rh, es)
}

#[inline]
#[allow(dead_code)]
pub(crate) fn gprh_point(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
) -> (f64, f64) {
    gprh_point_with(
        temperature,
        specific_humidity,
        pressure,
        water_only,
        clip,
        rh_min,
        rh_max,
        &default_custom_thermo(),
    )
}

#[derive(Clone, Copy)]
enum GprhPressure<'a> {
    Pres1D(&'a [f64]),
    Pres2D(&'a [f64]),
    Hybrid {
        ak: &'a [f64],
        bk: &'a [f64],
        ps: &'a [f64],
    },
}

/// Compute relative humidity `(ncol, nlev)` from `(temperature, specific_humidity, pressure)`
/// via OpenIFS CY49R1 `GPRH` (`gprh.F90` + `FOEEWM`/`FOEEWMO`), in cache-resident 256-column tiles.
///
/// - When `pressure_is_1d == true`: `pressure` has length `nlev` (constant pressure levels \[Pa\],
///   broadcast across all columns with zero 2D pressure allocation).
/// - When `pressure_is_1d == false`: `pressure` has length `ncol * nlev` (per-column pressures \[Pa\]).
/// - Returns fractional relative humidity (`0..1` when `clip = true, rh_min = 0, rh_max = 1`).
#[allow(clippy::too_many_arguments)]
pub fn gprh<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
) -> Result<Vec<T>> {
    let p_mode = if pressure_is_1d {
        GprhPressure::Pres1D(pressure)
    } else {
        GprhPressure::Pres2D(pressure)
    };
    gprh_unified_impl(
        FloatSlice::from_slice(temperature),
        FloatSlice::from_slice(specific_humidity),
        p_mode,
        ncol,
        nlev,
        water_only,
        clip,
        rh_min,
        rh_max,
        None,
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Compute relative humidity `(ncol, nlev)` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn gprh_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    let p_mode = if pressure_is_1d {
        GprhPressure::Pres1D(pressure)
    } else {
        GprhPressure::Pres2D(pressure)
    };
    gprh_unified_impl(
        FloatSlice::from_slice(temperature),
        FloatSlice::from_slice(specific_humidity),
        p_mode,
        ncol,
        nlev,
        water_only,
        clip,
        rh_min,
        rh_max,
        Some(constants),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Compute model-level relative humidity `(ncol, nlev)` directly from hybrid `(ak, bk, ps)`
/// via OpenIFS CY49R1 `GPHPRE` + `GPRH` without allocating a full 3D pressure grid.
#[allow(clippy::too_many_arguments)]
pub fn gprh_hybrid<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
) -> Result<Vec<T>> {
    gprh_unified_impl(
        FloatSlice::from_slice(temperature),
        FloatSlice::from_slice(specific_humidity),
        GprhPressure::Hybrid { ak, bk, ps },
        ncol,
        nlev,
        water_only,
        clip,
        rh_min,
        rh_max,
        None,
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Compute model-level relative humidity `(ncol, nlev)` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn gprh_hybrid_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    gprh_unified_impl(
        FloatSlice::from_slice(temperature),
        FloatSlice::from_slice(specific_humidity),
        GprhPressure::Hybrid { ak, bk, ps },
        ncol,
        nlev,
        water_only,
        clip,
        rh_min,
        rh_max,
        Some(constants),
    )
    .and_then(FloatOutBuf::into_vec)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_gprh_tile(
    temperature: FloatSlice<'_>,
    specific_humidity: FloatSlice<'_>,
    p_mode: GprhPressure<'_>,
    nlev: usize,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
    tc: &CustomThermo,
    col_start: usize,
    mut out_chunk: FloatOutSlice<'_>,
) -> Result<()> {
    let tile_cols = out_chunk.len() / nlev;
    let is_f32 = temperature.is_f32();
    let scratch_len = if is_f32 { nlev } else { 0 };
    let mut t_buf = vec![0.0_f64; scratch_len];
    let mut q_buf = vec![0.0_f64; scratch_len];
    let is_hybrid = matches!(p_mode, GprhPressure::Hybrid { .. });
    let mut presh = vec![0.0_f64; if is_hybrid { nlev + 1 } else { 0 }];
    let mut presf = vec![0.0_f64; if is_hybrid { nlev } else { 0 }];

    for local_j in 0..tile_cols {
        let j = col_start + local_j;
        let base = j * nlev;
        let t_col = temperature.read_f64(base..base + nlev, &mut t_buf);
        let q_col = specific_humidity.read_f64(base..base + nlev, &mut q_buf);
        let p_col: &[f64] = match p_mode {
            GprhPressure::Pres1D(p) => p,
            GprhPressure::Pres2D(p) => {
                let p_slice = &p[base..base + nlev];
                for &pv in p_slice {
                    if !pv.is_finite() || pv <= 0.0 {
                        return Err(FullposError::InvalidArgument(format!(
                            "gprh: pressure must be positive and finite, got {pv}"
                        )));
                    }
                }
                p_slice
            }
            GprhPressure::Hybrid { ak, bk, ps } => {
                fill_gphpre_presh_tail(ak, bk, ps[j], 0, &mut presh);
                for k in 0..nlev {
                    let pf = 0.5 * (presh[k] + presh[k + 1]);
                    if !pf.is_finite() || pf <= 0.0 {
                        return Err(FullposError::NumericalError(format!(
                            "gprh_hybrid: non-positive full-level pressure {pf} at col {j}, level {k}"
                        )));
                    }
                    presf[k] = pf;
                }
                &presf
            }
        };
        let out_range = local_j * nlev..(local_j + 1) * nlev;
        match &mut out_chunk {
            FloatOutSlice::F64(out_f64) => {
                let dst = &mut out_f64[out_range];
                for k in 0..nlev {
                    let (rh, _) = gprh_point_with(
                        t_col[k], q_col[k], p_col[k], water_only, clip, rh_min, rh_max, tc,
                    );
                    dst[k] = rh;
                }
            }
            FloatOutSlice::F32(out_f32) => {
                let dst = &mut out_f32[out_range];
                for k in 0..nlev {
                    let (rh, _) = gprh_point_with(
                        t_col[k], q_col[k], p_col[k], water_only, clip, rh_min, rh_max, tc,
                    );
                    dst[k] = rh as f32;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn gprh_unified_impl(
    temperature: FloatSlice<'_>,
    specific_humidity: FloatSlice<'_>,
    p_mode: GprhPressure<'_>,
    ncol: usize,
    nlev: usize,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
    constants: Option<&ThermodynamicConstants>,
) -> Result<FloatOutBuf> {
    let caller = if matches!(p_mode, GprhPressure::Hybrid { .. }) {
        "gprh_hybrid"
    } else {
        "gprh"
    };
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires non-empty (ncol, nlev) dimensions, got ({ncol}, {nlev})"
        )));
    }
    if let GprhPressure::Hybrid { ak, bk, .. } = p_mode {
        let ab_nlev = validate_hybrid_ab(ak, bk, 1)?;
        if ab_nlev != nlev {
            return Err(FullposError::dim_mismatch(
                format!("ak/bk half levels = {}", nlev + 1),
                ak.len().to_string(),
            ));
        }
    }
    let total = ncol * nlev;
    if temperature.len() != total || specific_humidity.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and specific_humidity length {total} ({ncol}x{nlev})"),
            format!("({}, {})", temperature.len(), specific_humidity.len()),
        ));
    }
    match p_mode {
        GprhPressure::Pres1D(p) => {
            if p.len() != nlev {
                return Err(FullposError::dim_mismatch(
                    format!("pressure length {nlev}"),
                    p.len().to_string(),
                ));
            }
            for &pv in p {
                if !pv.is_finite() || pv <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "gprh: pressure must be positive and finite, got {pv}"
                    )));
                }
            }
        }
        GprhPressure::Pres2D(p) => {
            if p.len() != total {
                return Err(FullposError::dim_mismatch(
                    format!("pressure length {total}"),
                    p.len().to_string(),
                ));
            }
        }
        GprhPressure::Hybrid { ak, bk, ps } => {
            if ps.len() != ncol {
                return Err(FullposError::dim_mismatch(
                    format!("ps length {ncol}"),
                    ps.len().to_string(),
                ));
            }
            let mut ps_min = f64::INFINITY;
            let mut ps_max = f64::NEG_INFINITY;
            for (j, &p_s) in ps.iter().enumerate() {
                if !p_s.is_finite() || p_s <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "gprh_hybrid: surface pressure must be positive and finite at col {j}, got {p_s}"
                    )));
                }
                if p_s < ps_min {
                    ps_min = p_s;
                }
                if p_s > ps_max {
                    ps_max = p_s;
                }
            }
            validate_hybrid_coeffs(ak, bk, nlev)?;
            let _ = validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?;
        }
    }
    if clip && (!rh_min.is_finite() || !rh_max.is_finite() || rh_min > rh_max) {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires finite rh_min <= rh_max when clip=true, got ({rh_min}, {rh_max})"
        )));
    }

    let mut out = FloatOutBuf::zeros(total, temperature.is_f32());
    let par = should_parallelize(total);
    let rh_tile = fullpos_core::runtime_config::rh_tile_cols();
    let tc = resolve_custom_thermo(constants)?;
    out.for_each_chunk_mut(rh_tile * nlev, par, |tile_idx, chunk| {
        run_gprh_tile(
            temperature,
            specific_humidity,
            p_mode,
            nlev,
            water_only,
            clip,
            rh_min,
            rh_max,
            &tc,
            tile_idx * rh_tile,
            chunk,
        )
    })?;

    Ok(out)
}

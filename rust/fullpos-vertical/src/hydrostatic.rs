//! OpenIFS CY49R1 hydrostatic and thermodynamic column diagnostics:
//! `GPHPRE`, `GPGEO`, `GPRCP`, `GPTET`, and `GPPVO`.
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/adiab/gphpre.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gpgeo.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gprcp.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gptet.F90`
//! - `extern/fullpos/upstream/arpifs/adiab/gppvo.F90`

use fullpos_core::constants::{RATM, RHYDR0, RTT, TOPPRES};
use fullpos_core::{FullposError, FullposFloat, Result, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

use crate::constants::{DefaultThermo, ThermoConstSource, ThermodynamicConstants};
use crate::fast_math::fast_exp_f64;

/// Authentic ECMWF OpenIFS CY49R1 `YOETHF` saturation-vapor-pressure constants (`suethf.F90`).
///
/// Note `(RETV + 1.0) * R2ES == (RV / RD) * (611.21 * RD / RV) == 611.21 Pa`.
const ES_TRIPLE_POINT: f64 = 611.21;
const R3LES: f64 = 17.502;
const R4LES: f64 = 32.19;
const R3IES: f64 = 22.587;
const R4IES: f64 = -0.7;
const RTWAT: f64 = RTT;
const RTICE: f64 = RTT - 23.0;
const RTWAT_RTICE_R: f64 = 1.0 / (RTWAT - RTICE);
const RH_TILE_COLS: usize = 256;

/// Minimum half/full level pressure floor used by legacy PP-chain column wrappers [Pa].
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

        let k_start = if has_zero_top {
            if presh[1] <= 0.0 {
                return Err(FullposError::NumericalError(format!(
                    "gphpre: non-positive half-level pressure at level 1: {}",
                    presh[1]
                )));
            }
            let dp0 = presh[1] - presh[0];
            if dp0 == 0.0 {
                return Err(FullposError::NumericalError(
                    "gphpre: zero pressure thickness at top model layer".to_string(),
                ));
            }
            let rdp0 = 1.0 / dp0;
            delp[0] = dp0;
            rdelp[0] = rdp0;
            lnpr[0] = (presh[1] / TOPPRES).ln();
            alph[0] = RHYDR0;
            rtgr[0] = rdp0 * vdelb[0];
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

        if k_start < m {
            let mut inv_prev = 1.0 / presh[k_start];
            for k in k_start..m {
                let p_bot = presh[k + 1];
                let p_top = presh[k];
                if p_bot <= 0.0 {
                    return Err(FullposError::NumericalError(format!(
                        "gphpre: non-positive half-level pressure at level {}: {p_bot}",
                        k + 1
                    )));
                }
                let dp = p_bot - p_top;
                if dp == 0.0 {
                    return Err(FullposError::NumericalError(format!(
                        "gphpre: zero pressure thickness at layer {k}"
                    )));
                }
                let rdp = 1.0 / dp;
                let ln_ratio = (p_bot * inv_prev).ln();
                delp[k] = dp;
                rdelp[k] = rdp;
                lnpr[k] = ln_ratio;
                alph[k] = 1.0 - p_top * rdp * ln_ratio;
                rtgr[k] = rdp * (vdelb[k] + vc[k] * ln_ratio * rdp);
                inv_prev = 1.0 / p_bot;
            }
        }

        if laprxpk {
            for k in 0..m {
                presf[k] = 0.5 * (presh[k] + presh[k + 1]);
            }
        } else {
            for k in 0..m {
                presf[k] = (-alph[k]).exp() * presh[k + 1];
            }
        }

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

/// Half-level and full-level pressures + `XYB` hydrostatic factors from OpenIFS CY49R1 `GPHPRE`.
#[derive(Debug, Clone)]
pub struct HalfFullPressures {
    /// Number of columns (`KPROMA`).
    pub ncol: usize,
    /// Number of full model levels (`KFLEV`).
    pub nlev: usize,
    /// Half-level pressures `PRESH` `(ncol, nlev + 1)` [Pa].
    pub presh: Vec<f64>,
    /// Full-level pressures `PRESF` `(ncol, nlev)` [Pa].
    pub presf: Vec<f64>,
    /// Layer thickness `DELP = p_{k+1/2} - p_{k-1/2}` `(ncol, nlev)` [Pa].
    pub delp: Vec<f64>,
    /// Reciprocal layer thickness `RDELP = 1 / DELP` `(ncol, nlev)` [Pa-1].
    pub rdelp: Vec<f64>,
    /// Log-pressure thickness `LNPR = ln(p_{k+1/2} / p_{k-1/2})` `(ncol, nlev)` [1].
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
    /// Poisson exponent `kappa = R / Cp` `(ncol, nlev)` [1].
    pub kappa: Vec<f64>,
}

/// Model-level Ertel potential vorticity and moist/dry potential temperature from OpenIFS CY49R1 `GPPVO`.
#[derive(Debug, Clone)]
pub struct PotentialVorticityDiagnostics<T: FullposFloat> {
    /// Potential vorticity `PV` `(ncol, nlev)` [K m2 kg-1 s-1].
    pub pv: Vec<T>,
    /// Potential temperature `theta` `(ncol, nlev)` [K].
    pub theta: Vec<T>,
    /// Optional zonal gradient of potential temperature `PTETAL` `(ncol, nlev)` [K m-1].
    pub theta_l: Option<Vec<T>>,
    /// Optional meridional gradient of potential temperature `PTETAM` `(ncol, nlev)` [K m-1].
    pub theta_m: Option<Vec<T>>,
}

#[inline]
pub(crate) fn should_parallelize(work_items: usize) -> bool {
    work_items >= PAR_WORK_THRESHOLD && rayon::current_num_threads() > 1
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

    for k in (m + 1)..nlev {
        presh[k] = ak[k] + bk[k] * ps;
    }
    presh[nlev] = ps;

    let mut inv_prev = 1.0 / presh[m];
    for k in m..nlev {
        let p_bot = presh[k + 1];
        let p_top = presh[k];
        if p_bot <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive half-level pressure at level {}: {p_bot}",
                k + 1
            )));
        }
        let dp = p_bot - p_top;
        if dp == 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: zero pressure thickness at layer {k}"
            )));
        }
        let rdp = 1.0 / dp;
        let ln_ratio = (p_bot * inv_prev).ln();
        delp[k] = dp;
        rdelp[k] = rdp;
        lnpr[k] = ln_ratio;
        alph[k] = 1.0 - p_top * rdp * ln_ratio;
        rtgr[k] = rdp * (vdelb[k] + vc[k] * ln_ratio * rdp);
        inv_prev = 1.0 / p_bot;
    }

    if laprxpk {
        for k in m..nlev {
            presf[k] = 0.5 * (presh[k] + presh[k + 1]);
        }
    } else {
        for k in m..nlev {
            presf[k] = (-alph[k]).exp() * presh[k + 1];
        }
    }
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
        for k in (m + 1)..nlev {
            presh[k] = ak[k] + bk[k] * ps;
        }
        presh[nlev] = ps;
        for k in m..nlev {
            let p_bot = presh[k + 1];
            let p_top = presh[k];
            if p_bot <= 0.0 {
                return Err(FullposError::NumericalError(format!(
                    "gphpre: non-positive half-level pressure at level {}: {p_bot}",
                    k + 1
                )));
            }
            if p_bot == p_top {
                return Err(FullposError::NumericalError(format!(
                    "gphpre: zero pressure thickness at layer {k}"
                )));
            }
            presf[k] = 0.5 * (p_top + p_bot);
        }
        return Ok(());
    }

    for k in 0..nlev {
        presh[k] = ak[k] + bk[k] * ps;
    }
    presh[nlev] = ps;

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
    for k in k_start..nlev {
        let p_bot = presh[k + 1];
        let p_top = presh[k];
        if p_bot <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive half-level pressure at level {}: {p_bot}",
                k + 1
            )));
        }
        if p_bot == p_top {
            return Err(FullposError::NumericalError(format!(
                "gphpre: zero pressure thickness at layer {k}"
            )));
        }
        presf[k] = 0.5 * (p_top + p_bot);
    }
    Ok(())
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
    for k in 0..nlev {
        presh[k] = ak[k] + bk[k] * ps;
    }
    presh[nlev] = ps;

    let k_start = if has_zero_top {
        // IFIRST == 2 in gphpre.F90 (top half-level pressure <= TOPPRES)
        if presh[1] <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive half-level pressure at level 1: {}",
                presh[1]
            )));
        }
        let dp0 = presh[1] - presh[0];
        if dp0 == 0.0 {
            return Err(FullposError::NumericalError(
                "gphpre: zero pressure thickness at top model layer".to_string(),
            ));
        }
        let rdp0 = 1.0 / dp0;
        delp[0] = dp0;
        rdelp[0] = rdp0;
        lnpr[0] = (presh[1] / TOPPRES).ln();
        alph[0] = RHYDR0;
        rtgr[0] = rdp0 * vdelb[0];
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

    let mut inv_prev = 1.0 / presh[k_start];
    for k in k_start..nlev {
        let p_bot = presh[k + 1];
        let p_top = presh[k];
        if p_bot <= 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: non-positive half-level pressure at level {}: {p_bot}",
                k + 1
            )));
        }
        let dp = p_bot - p_top;
        if dp == 0.0 {
            return Err(FullposError::NumericalError(format!(
                "gphpre: zero pressure thickness at layer {k}"
            )));
        }
        let rdp = 1.0 / dp;
        let ln_ratio = (p_bot * inv_prev).ln();
        delp[k] = dp;
        rdelp[k] = rdp;
        lnpr[k] = ln_ratio;
        alph[k] = 1.0 - p_top * rdp * ln_ratio;
        rtgr[k] = rdp * (vdelb[k] + vc[k] * ln_ratio * rdp);
        inv_prev = 1.0 / p_bot;
    }

    if laprxpk {
        for k in 0..nlev {
            presf[k] = 0.5 * (presh[k] + presh[k + 1]);
        }
    } else {
        for k in 0..nlev {
            presf[k] = (-alph[k]).exp() * presh[k + 1];
        }
    }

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

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }

    for &p_s in ps {
        if !p_s.is_finite() || p_s <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "surface pressure must be positive and finite, got {p_s}"
            )));
        }
    }

    // Match gphpre.F90 lines 235-245 global IFIRST test over the column set.
    let has_zero_top = ps.iter().any(|&p_s| ak[0] + bk[0] * p_s <= TOPPRES);
    let prefix = HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top, laprxpk)?;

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
        presh
            .par_chunks_mut(nlev_h)
            .zip(presf.par_chunks_mut(nlev))
            .zip(delp.par_chunks_mut(nlev))
            .zip(rdelp.par_chunks_mut(nlev))
            .zip(lnpr.par_chunks_mut(nlev))
            .zip(alph.par_chunks_mut(nlev))
            .zip(rtgr.par_chunks_mut(nlev))
            .zip(ps.par_iter())
            .try_for_each(
                |(((((((ph, pf), dp), rdp), lp), al), rt), &p_s)| -> Result<()> {
                    gphpre_col_with_prefix(
                        ak,
                        bk,
                        &vdelb,
                        &vc,
                        p_s,
                        has_zero_top,
                        laprxpk,
                        &prefix,
                        ph,
                        pf,
                        dp,
                        rdp,
                        lp,
                        al,
                        rt,
                    )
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

/// Integrate hydrostatic geopotential at half and full levels (`GPGEO`, CY49R1).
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
        phi_half
            .par_chunks_mut(nlev_h)
            .zip(phi_full.par_chunks_mut(nlev))
            .zip(temperature.par_chunks(nlev))
            .zip(r_moist.par_chunks(nlev))
            .zip(pressures.lnpr.par_chunks(nlev))
            .zip(pressures.alph.par_chunks(nlev))
            .zip(orography_geopotential.par_iter())
            .for_each(|((((((ph, pf), t), r), lp), al), &orog)| {
                gpgeo_col(t, r, lp, al, orog, ph, pf);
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

/// Compute moist-air `R`, `Cp`, and `kappa = R / Cp` for one specific-humidity value (`GPRCP`).
#[inline]
pub(crate) fn gprcp_point(q: f64) -> (f64, f64, f64) {
    DefaultThermo.gprcp_point(q)
}

#[inline]
pub(crate) fn gprcp_point_with<C: ThermoConstSource>(q: f64, tc: C) -> (f64, f64, f64) {
    tc.gprcp_point(q)
}

fn gprcp_impl<C: ThermoConstSource>(
    q: &[f64],
    ncol: usize,
    nlev: usize,
    tc: C,
) -> Result<MoistThermoProfile> {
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

    if should_parallelize(total) {
        r.par_iter_mut()
            .zip(cp.par_iter_mut())
            .zip(kappa.par_iter_mut())
            .zip(q.par_iter())
            .for_each(|(((r_out, cp_out), kap_out), &qv)| {
                let (rv, cpv, kv) = tc.gprcp_point(qv);
                *r_out = rv;
                *cp_out = cpv;
                *kap_out = kv;
            });
    } else {
        for i in 0..total {
            let (rv, cpv, kv) = tc.gprcp_point(q[i]);
            r[i] = rv;
            cp[i] = cpv;
            kappa[i] = kv;
        }
    }

    Ok(MoistThermoProfile { r, cp, kappa })
}

/// Compute moist-air `R`, `Cp`, and `kappa = R / Cp` from specific humidity (`GPRCP`, CY49R1).
pub fn gprcp(q: &[f64], ncol: usize, nlev: usize) -> Result<MoistThermoProfile> {
    gprcp_impl(q, ncol, nlev, DefaultThermo)
}

/// Compute moist-air `R`, `Cp`, and `kappa = R / Cp` with custom [`ThermodynamicConstants`].
pub fn gprcp_with_constants(
    q: &[f64],
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<MoistThermoProfile> {
    if constants.is_default() {
        gprcp_impl(q, ncol, nlev, DefaultThermo)
    } else {
        gprcp_impl(q, ncol, nlev, constants.into_custom()?)
    }
}

fn gprcp_kappa_impl<T: FullposFloat, C: ThermoConstSource>(
    q: &[T],
    ncol: usize,
    nlev: usize,
    tc: C,
) -> Result<Vec<T>> {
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

    let mut out = vec![T::ZERO; total];
    if should_parallelize(total) {
        out.par_iter_mut().zip(q.par_iter()).for_each(|(dst, &qv)| {
            let (_, _, kv) = tc.gprcp_point(qv.to_f64());
            *dst = T::from_f64(kv);
        });
    } else {
        for i in 0..total {
            let (_, _, kv) = tc.gprcp_point(q[i].to_f64());
            out[i] = T::from_f64(kv);
        }
    }
    Ok(out)
}

/// Compute `kappa = R / Cp` directly from specific humidity `q` `(ncol, nlev)` via CY49R1 `GPRCP`.
pub fn gprcp_kappa<T: FullposFloat>(q: &[T], ncol: usize, nlev: usize) -> Result<Vec<T>> {
    gprcp_kappa_impl(q, ncol, nlev, DefaultThermo)
}

/// Compute `kappa = R / Cp` with custom [`ThermodynamicConstants`].
pub fn gprcp_kappa_with_constants<T: FullposFloat>(
    q: &[T],
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    if constants.is_default() {
        gprcp_kappa_impl(q, ncol, nlev, DefaultThermo)
    } else {
        gprcp_kappa_impl(q, ncol, nlev, constants.into_custom()?)
    }
}

fn gptet_impl<C: ThermoConstSource>(
    temperature: &[f64],
    presf: &[f64],
    kappa: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    tc: C,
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

    if should_parallelize(total) {
        match kappa {
            Some(kap) => {
                theta
                    .par_iter_mut()
                    .zip(temperature.par_iter())
                    .zip(presf.par_iter())
                    .zip(kap.par_iter())
                    .try_for_each(|(((th, &t), &p), &k)| -> Result<()> {
                        if p <= 0.0 {
                            return Err(FullposError::NumericalError(format!(
                                "gptet: non-positive full-level pressure {p}"
                            )));
                        }
                        *th = t * (p * zusratm).powf(-k);
                        Ok(())
                    })?;
            }
            None => {
                theta
                    .par_iter_mut()
                    .zip(temperature.par_iter())
                    .zip(presf.par_iter())
                    .try_for_each(|((th, &t), &p)| -> Result<()> {
                        if p <= 0.0 {
                            return Err(FullposError::NumericalError(format!(
                                "gptet: non-positive full-level pressure {p}"
                            )));
                        }
                        *th = t * (p * zusratm).powf(-rkappa);
                        Ok(())
                    })?;
            }
        }
    } else {
        for i in 0..total {
            let p = presf[i];
            if p <= 0.0 {
                return Err(FullposError::NumericalError(format!(
                    "gptet: non-positive full-level pressure {p}"
                )));
            }
            let k = kappa.map_or(rkappa, |kap| kap[i]);
            theta[i] = temperature[i] * (p * zusratm).powf(-k);
        }
    }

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
    gptet_impl(temperature, presf, kappa, ncol, nlev, DefaultThermo)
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
    if constants.is_default() {
        gptet_impl(temperature, presf, kappa, ncol, nlev, DefaultThermo)
    } else {
        gptet_impl(temperature, presf, kappa, ncol, nlev, constants.into_custom()?)
    }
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
    gppvo_with_gradients_impl(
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
        include_theta_gradients,
        DefaultThermo,
    )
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
    if constants.is_default() {
        gppvo_with_gradients_impl(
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
            include_theta_gradients,
            DefaultThermo,
        )
    } else {
        gppvo_with_gradients_impl(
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
            include_theta_gradients,
            constants.into_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn gppvo_with_gradients_impl<T: FullposFloat, C: ThermoConstSource>(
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
    tc: C,
) -> Result<PotentialVorticityDiagnostics<T>> {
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

    let mut pv_out = vec![T::ZERO; total];
    let mut theta_out = vec![T::ZERO; total];
    let mut theta_l_out = if include_theta_gradients {
        vec![T::ZERO; total]
    } else {
        Vec::new()
    };
    let mut theta_m_out = if include_theta_gradients {
        vec![T::ZERO; total]
    } else {
        Vec::new()
    };

    let rg = tc.g();
    let zusratm = 1.0 / RATM;
    let zgs2 = rg * 0.5;
    let tile_cols_size: usize = 256;

    let run_tile = |col_start: usize,
                    pv_chunk: &mut [T],
                    th_chunk: &mut [T],
                    mut th_l_chunk: Option<&mut [T]>,
                    mut th_m_chunk: Option<&mut [T]>|
     -> Result<()> {
        let tile_cols = pv_chunk.len() / nlev;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut rdelp = vec![0.0_f64; nlev];
        let mut theta_f64 = vec![0.0_f64; nlev];
        let mut ztetal = vec![0.0_f64; nlev];
        let mut ztetam = vec![0.0_f64; nlev];

        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let base = j * nlev;
            let local_r = local_j * nlev..(local_j + 1) * nlev;
            let ps_j = ps[j];
            let cor_j = coriolis[j];
            let spm_j = spm[j].to_f64();
            let spl_j = spl[j].to_f64();

            // Build half-level and full-level pressures + 1/|delp| (matching fullpos_diagnose_potential_vorticity_c).
            for k in 0..=nlev {
                let p = ak[k] + bk[k] * ps_j;
                if p < 0.0 || (k > 0 && p <= 0.0) {
                    return Err(FullposError::NumericalError(format!(
                        "gppvo: invalid half-level pressure {p} at col {j}, half-level {k}"
                    )));
                }
                presh[k] = p;
            }

            let pv_col = &mut pv_chunk[local_r.clone()];
            let th_col = &mut th_chunk[local_r.clone()];
            let mut th_l_col = th_l_chunk.as_deref_mut().map(|s| &mut s[local_r.clone()]);
            let mut th_m_col = th_m_chunk.as_deref_mut().map(|s| &mut s[local_r.clone()]);

            for k in 0..nlev {
                let pf = 0.5 * (presh[k] + presh[k + 1]);
                if pf <= 0.0 {
                    return Err(FullposError::NumericalError(format!(
                        "gppvo: non-positive full-level pressure {pf} at col {j}, level {k}"
                    )));
                }
                let dp = (presh[k + 1] - presh[k]).abs();
                if dp == 0.0 {
                    return Err(FullposError::NumericalError(format!(
                        "gppvo: zero pressure thickness at col {j}, level {k}"
                    )));
                }
                rdelp[k] = 1.0 / dp;

                let idx = base + k;
                let tk = temperature[idx].to_f64();
                let kapk = kappa[idx].to_f64();
                let tmk = tm[idx].to_f64();
                let tlk = tl[idx].to_f64();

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
                th_col[k] = T::from_f64(th);
                if let Some(ref mut out_l) = th_l_col {
                    out_l[k] = T::from_f64(th_l);
                }
                if let Some(ref mut out_m) = th_m_col {
                    out_m[k] = T::from_f64(th_m);
                }
            }

            // Vertical gradients and PV assembly (gppvo.F90 lines 232-268).
            for k in 0..nlev {
                let (zuz, zvz, ztetaz) = if k == 0 {
                    let zgsdpt = rg * rdelp[0];
                    (
                        (u[base + 1].to_f64() - u[base].to_f64()) * zgsdpt,
                        (v[base + 1].to_f64() - v[base].to_f64()) * zgsdpt,
                        (theta_f64[1] - theta_f64[0]) * zgsdpt,
                    )
                } else if k == nlev - 1 {
                    let zgsdpb = rg * rdelp[nlev - 1];
                    (
                        (u[base + nlev - 1].to_f64() - u[base + nlev - 2].to_f64()) * zgsdpb,
                        (v[base + nlev - 1].to_f64() - v[base + nlev - 2].to_f64()) * zgsdpb,
                        (theta_f64[nlev - 1] - theta_f64[nlev - 2]) * zgsdpb,
                    )
                } else {
                    let zgs2dp = zgs2 * rdelp[k];
                    (
                        (u[base + k + 1].to_f64() - u[base + k - 1].to_f64()) * zgs2dp,
                        (v[base + k + 1].to_f64() - v[base + k - 1].to_f64()) * zgs2dp,
                        (theta_f64[k + 1] - theta_f64[k - 1]) * zgs2dp,
                    )
                };

                let pv_val = -(vorticity[base + k].to_f64() + cor_j) * ztetaz + zvz * ztetal[k]
                    - zuz * ztetam[k];
                pv_col[k] = T::from_f64(pv_val);
            }
        }
        Ok(())
    };

    if should_parallelize(total) {
        let chunk_elems = tile_cols_size * nlev;
        if include_theta_gradients {
            pv_out
                .par_chunks_mut(chunk_elems)
                .zip(theta_out.par_chunks_mut(chunk_elems))
                .zip(theta_l_out.par_chunks_mut(chunk_elems))
                .zip(theta_m_out.par_chunks_mut(chunk_elems))
                .enumerate()
                .try_for_each(|(tile_idx, (((pv_c, th_c), th_l_c), th_m_c))| {
                    run_tile(
                        tile_idx * tile_cols_size,
                        pv_c,
                        th_c,
                        Some(th_l_c),
                        Some(th_m_c),
                    )
                })?;
        } else {
            pv_out
                .par_chunks_mut(chunk_elems)
                .zip(theta_out.par_chunks_mut(chunk_elems))
                .enumerate()
                .try_for_each(|(tile_idx, (pv_c, th_c))| {
                    run_tile(tile_idx * tile_cols_size, pv_c, th_c, None, None)
                })?;
        }
    } else if include_theta_gradients {
        run_tile(
            0,
            &mut pv_out,
            &mut theta_out,
            Some(&mut theta_l_out),
            Some(&mut theta_m_out),
        )?;
    } else {
        run_tile(0, &mut pv_out, &mut theta_out, None, None)?;
    }

    Ok(PotentialVorticityDiagnostics {
        pv: pv_out,
        theta: theta_out,
        theta_l: if include_theta_gradients {
            Some(theta_l_out)
        } else {
            None
        },
        theta_m: if include_theta_gradients {
            Some(theta_m_out)
        } else {
            None
        },
    })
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

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 Relative Humidity (`GPRH`, `gprh.F90` + `fcttre.func.h`)
// ---------------------------------------------------------------------------

#[inline(always)]
fn foealfa_impl<C: ThermoConstSource>(temperature: f64, tc: C) -> f64 {
    let rtwat = tc.t_ref();
    let rtice = rtwat - 23.0;
    let x = (temperature.clamp(rtice, rtwat) - rtice) * RTWAT_RTICE_R;
    (x * x).min(1.0)
}

/// ECMWF liquid-phase fraction `FOEALFA(T)` (`fcttre.func.h`, `RTWAT = RTT`, `RTICE = RTT - 23 K`).
#[inline]
pub fn foealfa(temperature: f64) -> f64 {
    foealfa_impl(temperature, DefaultThermo)
}

/// ECMWF liquid-phase fraction `FOEALFA(T)` with custom [`ThermodynamicConstants`].
#[inline]
pub fn foealfa_with_constants(temperature: f64, constants: &ThermodynamicConstants) -> f64 {
    let rtwat = constants.t_ref;
    let rtice = rtwat - 23.0;
    let x = (temperature.clamp(rtice, rtwat) - rtice) * RTWAT_RTICE_R;
    (x * x).min(1.0)
}

#[inline(always)]
fn saturation_vapor_pressure_impl<C: ThermoConstSource>(
    temperature: f64,
    water_only: bool,
    tc: C,
) -> f64 {
    let t_ref = tc.t_ref();
    let t = temperature.max(R4LES + 1.0);
    if water_only {
        return ES_TRIPLE_POINT * fast_exp_f64(R3LES * (t - t_ref) / (t - R4LES));
    }
    let alpha = foealfa_impl(t, tc);
    if alpha >= 1.0 {
        ES_TRIPLE_POINT * fast_exp_f64(R3LES * (t - t_ref) / (t - R4LES))
    } else if alpha <= 0.0 {
        ES_TRIPLE_POINT * fast_exp_f64(R3IES * (t - t_ref) / (t - R4IES))
    } else {
        let ew = ES_TRIPLE_POINT * fast_exp_f64(R3LES * (t - t_ref) / (t - R4LES));
        let ei = ES_TRIPLE_POINT * fast_exp_f64(R3IES * (t - t_ref) / (t - R4IES));
        alpha * ew + (1.0 - alpha) * ei
    }
}

/// ECMWF saturation vapor pressure `e_s(T)` [Pa] (`(RETV + 1) * FOEEWM(T)` / `FOEEWMO(T)`).
///
/// - `water_only = false`: mixed water/ice phase (`FOEEWM`, default in OpenIFS `GPRH`).
/// - `water_only = true`: WMO liquid-water-only (`FOEEWMO`, `LDWMORH = .TRUE.`).
#[inline]
pub fn saturation_vapor_pressure(temperature: f64, water_only: bool) -> f64 {
    saturation_vapor_pressure_impl(temperature, water_only, DefaultThermo)
}

/// ECMWF saturation vapor pressure `e_s(T)` [Pa] with custom [`ThermodynamicConstants`].
#[inline]
pub fn saturation_vapor_pressure_with_constants(
    temperature: f64,
    water_only: bool,
    constants: &ThermodynamicConstants,
) -> f64 {
    let rtwat = constants.t_ref;
    let rtice = rtwat - 23.0;
    let t = temperature.max(R4LES + 1.0);
    if water_only {
        return ES_TRIPLE_POINT * fast_exp_f64(R3LES * (t - rtwat) / (t - R4LES));
    }
    let x = (t.clamp(rtice, rtwat) - rtice) * RTWAT_RTICE_R;
    let alpha = (x * x).min(1.0);
    if alpha >= 1.0 {
        ES_TRIPLE_POINT * fast_exp_f64(R3LES * (t - rtwat) / (t - R4LES))
    } else if alpha <= 0.0 {
        ES_TRIPLE_POINT * fast_exp_f64(R3IES * (t - rtwat) / (t - R4IES))
    } else {
        let ew = ES_TRIPLE_POINT * fast_exp_f64(R3LES * (t - rtwat) / (t - R4LES));
        let ei = ES_TRIPLE_POINT * fast_exp_f64(R3IES * (t - rtwat) / (t - R4IES));
        alpha * ew + (1.0 - alpha) * ei
    }
}

/// Single-point OpenIFS CY49R1 `GPRH` relative humidity (fractional) and saturation vapor pressure [Pa].
#[inline(always)]
pub(crate) fn gprh_point_with<C: ThermoConstSource>(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
    tc: C,
) -> (f64, f64) {
    let es = saturation_vapor_pressure_impl(temperature, water_only, tc);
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
        DefaultThermo,
    )
}

/// Compute relative humidity `(ncol, nlev)` from `(temperature, specific_humidity, pressure)`
/// via OpenIFS CY49R1 `GPRH` (`gprh.F90` + `FOEEWM`/`FOEEWMO`), in cache-resident 256-column tiles.
///
/// - When `pressure_is_1d == true`: `pressure` has length `nlev` (constant pressure levels [Pa],
///   broadcast across all columns with zero 2D pressure allocation).
/// - When `pressure_is_1d == false`: `pressure` has length `ncol * nlev` (per-column pressures [Pa]).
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
    gprh_impl(
        temperature,
        specific_humidity,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        water_only,
        clip,
        rh_min,
        rh_max,
        DefaultThermo,
    )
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
    if constants.is_default() {
        gprh_impl(
            temperature,
            specific_humidity,
            pressure,
            ncol,
            nlev,
            pressure_is_1d,
            water_only,
            clip,
            rh_min,
            rh_max,
            DefaultThermo,
        )
    } else {
        gprh_impl(
            temperature,
            specific_humidity,
            pressure,
            ncol,
            nlev,
            pressure_is_1d,
            water_only,
            clip,
            rh_min,
            rh_max,
            constants.into_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn gprh_impl<T: FullposFloat, C: ThermoConstSource>(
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
    tc: C,
) -> Result<Vec<T>> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "gprh requires non-empty (ncol, nlev) dimensions, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total || specific_humidity.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and specific_humidity length {total} ({ncol}x{nlev})"),
            format!("({}, {})", temperature.len(), specific_humidity.len()),
        ));
    }
    let expected_p = if pressure_is_1d { nlev } else { total };
    if pressure.len() != expected_p {
        return Err(FullposError::dim_mismatch(
            format!("pressure length {expected_p}"),
            pressure.len().to_string(),
        ));
    }
    if clip && (!rh_min.is_finite() || !rh_max.is_finite() || rh_min > rh_max) {
        return Err(FullposError::InvalidArgument(format!(
            "gprh requires finite rh_min <= rh_max when clip=true, got ({rh_min}, {rh_max})"
        )));
    }
    for &p in pressure {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "gprh: pressure must be positive and finite, got {p}"
            )));
        }
    }

    let mut out = vec![T::ZERO; total];
    let run_tile = |col_start: usize, out_chunk: &mut [T]| {
        let tile_cols = out_chunk.len() / nlev;
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let base = j * nlev;
            let dst = &mut out_chunk[local_j * nlev..(local_j + 1) * nlev];
            if pressure_is_1d {
                for k in 0..nlev {
                    let (rh, _) = gprh_point_with(
                        temperature[base + k].to_f64(),
                        specific_humidity[base + k].to_f64(),
                        pressure[k],
                        water_only,
                        clip,
                        rh_min,
                        rh_max,
                        tc,
                    );
                    dst[k] = T::from_f64(rh);
                }
            } else {
                for k in 0..nlev {
                    let (rh, _) = gprh_point_with(
                        temperature[base + k].to_f64(),
                        specific_humidity[base + k].to_f64(),
                        pressure[base + k],
                        water_only,
                        clip,
                        rh_min,
                        rh_max,
                        tc,
                    );
                    dst[k] = T::from_f64(rh);
                }
            }
        }
    };

    if should_parallelize(total) {
        out.par_chunks_mut(RH_TILE_COLS * nlev)
            .enumerate()
            .for_each(|(tile_idx, chunk)| run_tile(tile_idx * RH_TILE_COLS, chunk));
    } else {
        run_tile(0, &mut out);
    }

    Ok(out)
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
    gprh_hybrid_impl(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        water_only,
        clip,
        rh_min,
        rh_max,
        DefaultThermo,
    )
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
    if constants.is_default() {
        gprh_hybrid_impl(
            temperature,
            specific_humidity,
            ncol,
            nlev,
            ak,
            bk,
            ps,
            water_only,
            clip,
            rh_min,
            rh_max,
            DefaultThermo,
        )
    } else {
        gprh_hybrid_impl(
            temperature,
            specific_humidity,
            ncol,
            nlev,
            ak,
            bk,
            ps,
            water_only,
            clip,
            rh_min,
            rh_max,
            constants.into_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn gprh_hybrid_impl<T: FullposFloat, C: ThermoConstSource>(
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
    tc: C,
) -> Result<Vec<T>> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "gprh_hybrid requires non-empty (ncol, nlev) dimensions, got ({ncol}, {nlev})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 1)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk half levels = {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    let total = ncol * nlev;
    if temperature.len() != total || specific_humidity.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and specific_humidity length {total} ({ncol}x{nlev})"),
            format!("({}, {})", temperature.len(), specific_humidity.len()),
        ));
    }
    if ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps length {ncol}"),
            ps.len().to_string(),
        ));
    }
    if clip && (!rh_min.is_finite() || !rh_max.is_finite() || rh_min > rh_max) {
        return Err(FullposError::InvalidArgument(format!(
            "gprh_hybrid requires finite rh_min <= rh_max when clip=true, got ({rh_min}, {rh_max})"
        )));
    }
    for (j, &p_s) in ps.iter().enumerate() {
        if !p_s.is_finite() || p_s <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "gprh_hybrid: surface pressure must be positive and finite at col {j}, got {p_s}"
            )));
        }
    }

    let mut out = vec![T::ZERO; total];
    let run_tile = |col_start: usize, out_chunk: &mut [T]| -> Result<()> {
        let tile_cols = out_chunk.len() / nlev;
        let mut presh = vec![0.0_f64; nlev + 1];
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let ps_j = ps[j];
            for k in 0..nlev {
                presh[k] = ak[k] + bk[k] * ps_j;
            }
            presh[nlev] = ps_j;
            let base = j * nlev;
            let dst = &mut out_chunk[local_j * nlev..(local_j + 1) * nlev];
            for k in 0..nlev {
                let pf = 0.5 * (presh[k] + presh[k + 1]);
                if !pf.is_finite() || pf <= 0.0 {
                    return Err(FullposError::NumericalError(format!(
                        "gprh_hybrid: non-positive full-level pressure {pf} at col {j}, level {k}"
                    )));
                }
                let (rh, _) = gprh_point_with(
                    temperature[base + k].to_f64(),
                    specific_humidity[base + k].to_f64(),
                    pf,
                    water_only,
                    clip,
                    rh_min,
                    rh_max,
                    tc,
                );
                dst[k] = T::from_f64(rh);
            }
        }
        Ok(())
    };

    if should_parallelize(total) {
        out.par_chunks_mut(RH_TILE_COLS * nlev)
            .enumerate()
            .try_for_each(|(tile_idx, chunk)| run_tile(tile_idx * RH_TILE_COLS, chunk))?;
    } else {
        run_tile(0, &mut out)?;
    }

    Ok(out)
}

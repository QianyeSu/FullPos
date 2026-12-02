//! OpenIFS CY49R1 FULLPOS vertical post-processing interpolation chain (`PP*` routines):
//! `PPINIT`, `PPFLEV`, `PPINTP`, `PPITPQ`, `PPSTA`, `PPQ`, `PPUV`, `PPT`, `PPT_OLD`,
//! `PP2DINT`, `PPGEOP`, `PPPMER`, and `ISRCHFLT`.
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppinit.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppflev.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppintp.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppitpq.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppsta.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppq.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppuv.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppt.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppt_old.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/pp2dint.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppgeop.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/pppmer.F90`
//! - `extern/fullpos/upstream/ifsaux/support/isrchflt.F`

use fullpos_core::constants::{
    RD, RDTDZ1, RDTDZ2, RDTDZ3, RDTDZ4, RDTDZ5, RDTDZ6, RDTDZ7, RDTDZ8, RDTDZ9, RG, RPABOV,
    RPMEPO, RPMES2, RPMESO, RPSTPO, RPSTR2, RPSTRA, RPTROP, RTABOV, RTMEPO, RTMES2, RTMESO,
    RTSTPO, RTSTR2, RTSTRA, RTSUR, RTTROP, RZABOV, RZMEPO, RZMES2, RZMESO, RZSTPO, RZSTR2, RZSTRA,
    RZTROP, VP00,
};
use fullpos_core::{FullposError, FullposFloat, Result, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

use crate::hydrostatic::{compute_pp_pressures_col, gpgeo_col, validate_hybrid_ab};
use crate::targets::is_identity_hybrid_grid;

/// `ln(0.1)` used for level `0` in `PPINIT` (`PRXP(:, 0, 3..=4)`).
pub(crate) const LN_TOP_FLOOR: f64 = -2.302_585_092_994_045_5;

/// Return `true` when `work_items` exceeds [`PAR_WORK_THRESHOLD`] and Rayon has >1 worker thread.
#[inline]
pub fn should_parallelize(work_items: usize) -> bool {
    work_items >= PAR_WORK_THRESHOLD && rayon::current_num_threads() > 1
}

/// Fortran `SIGN(a, b)`: returns `|a|` with the sign of `b` (treating `+0.0` as positive).
#[inline]
pub(crate) fn fortran_sign(a: f64, b: f64) -> f64 {
    if b < 0.0 {
        -a.abs()
    } else {
        a.abs()
    }
}

/// Precomputed vertical pressure coordinate tables produced by OpenIFS `PPINIT`.
#[derive(Debug, Clone)]
pub struct PpInitState {
    /// Number of columns (`KPROMA`).
    pub ncol: usize,
    /// Number of model levels (`KFLEV`).
    pub nlev: usize,
    /// Half-level pressures `(ncol, nlev + 1)` (`PRXP(:, 0..=KFLEV, 1)`).
    pub presh: Vec<f64>,
    /// Full-level pressures `(ncol, nlev)` (`PRXP(:, 1..=KFLEV, 2)`).
    pub presf: Vec<f64>,
    /// `ln(PRESH)` `(ncol, nlev + 1)` with entry `0` set to `ln(0.1)` (`PRXP(:, 0..=KFLEV, 3)`).
    pub ln_presh: Vec<f64>,
    /// `ln(PRESF)` `(ncol, nlev)` (`PRXP(:, 1..=KFLEV, 4)`).
    pub ln_presf: Vec<f64>,
    /// `PRXPD(:, 0..KFLEV, 1)`: `1 / (presh[k+1] - presh[k])`.
    pub inv_dp_h: Vec<f64>,
    /// `PRXPD(:, 0..KFLEV, 2)`: `1 / (presf[k+1] - presf[k])` (with `presf[0] = 0.1`).
    pub inv_dp_f: Vec<f64>,
    /// `PRXPD(:, 0..KFLEV, 3)`: `1 / (ln_presh[k+1] - ln_presh[k])`.
    pub inv_dlnp_h: Vec<f64>,
    /// `PRXPD(:, 0..KFLEV, 4)`: `1 / (ln_presf[k+1] - ln_presf[k])` (with `ln_presf[0] = ln(0.1)`).
    pub inv_dlnp_f: Vec<f64>,
}

/// Per-column `PPINIT` coordinate tables (zero cross-column allocation for parallel kernels).
#[derive(Debug, Clone)]
pub(crate) struct PpColTables {
    pub nlev: usize,
    pub presh: Vec<f64>,     // len = nlev + 1  (PRXP(:, 0..=nlev, 1))
    pub presf_ext: Vec<f64>, // len = nlev + 1  (PRXP(:, 0..=nlev, 2), index 0 = 0.1)
    pub ln_presh: Vec<f64>,  // len = nlev + 1  (PRXP(:, 0..=nlev, 3), index 0 = ln(0.1))
    pub ln_presf: Vec<f64>,  // len = nlev + 1  (PRXP(:, 0..=nlev, 4), index 0 = ln(0.1))
    pub inv_dp_h: Vec<f64>,  // len = nlev      (PRXPD(:, 0..nlev, 1))
    pub inv_dp_f: Vec<f64>,  // len = nlev      (PRXPD(:, 0..nlev, 2))
    pub inv_dlnp_h: Vec<f64>,// len = nlev      (PRXPD(:, 0..nlev, 3))
    pub inv_dlnp_f: Vec<f64>,// len = nlev      (PRXPD(:, 0..nlev, 4))
}

impl PpColTables {
    pub(crate) fn new(nlev: usize) -> Self {
        Self {
            nlev,
            presh: vec![0.0; nlev + 1],
            presf_ext: vec![0.0; nlev + 1],
            ln_presh: vec![0.0; nlev + 1],
            ln_presf: vec![0.0; nlev + 1],
            inv_dp_h: vec![0.0; nlev],
            inv_dp_f: vec![0.0; nlev],
            inv_dlnp_h: vec![0.0; nlev],
            inv_dlnp_f: vec![0.0; nlev],
        }
    }

    /// Populate from half-level `presh` (`nlev + 1`) and full-level `presf` (`nlev`),
    /// mirroring `ppinit.F90` lines 87-112 bit-for-bit.
    pub(crate) fn fill_from_pressures(&mut self, presh: &[f64], presf: &[f64]) {
        let nlev = self.nlev;
        self.presh[0] = presh[0];
        self.presf_ext[0] = 0.1;
        self.ln_presh[0] = LN_TOP_FLOOR;
        self.ln_presf[0] = LN_TOP_FLOOR;

        for k in 1..=nlev {
            self.presh[k] = presh[k];
            self.presf_ext[k] = presf[k - 1];
            self.ln_presh[k] = presh[k].ln();
            self.ln_presf[k] = presf[k - 1].ln();
        }

        for k in 0..nlev {
            self.inv_dp_h[k] = 1.0 / (self.presh[k + 1] - self.presh[k]);
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_h[k] = 1.0 / (self.ln_presh[k + 1] - self.ln_presh[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
    }

    #[inline]
    pub(crate) fn prxp(&self, k: usize, slct: usize) -> f64 {
        match slct {
            1 => self.presh[k],
            2 => self.presf_ext[k],
            3 => self.ln_presh[k],
            4 => self.ln_presf[k],
            _ => unreachable!("invalid KSLCT {slct}"),
        }
    }

    #[inline]
    pub(crate) fn prxpd(&self, k: usize, slct: usize) -> f64 {
        match slct {
            1 => self.inv_dp_h[k],
            2 => self.inv_dp_f[k],
            3 => self.inv_dlnp_h[k],
            4 => self.inv_dlnp_f[k],
            _ => unreachable!("invalid KSLCT {slct}"),
        }
    }
}

/// Per-column level-bracket struct matching `PPFLEV`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PpBracketPoint {
    /// 1-based half-level bracket index (`KLEVB(:, :, 1)` = `KLEVB(:, :, 3)`), in `1..=nlev`.
    pub klevb_half: usize,
    /// 1-based full-level bracket index (`KLEVB(:, :, 2)` = `KLEVB(:, :, 4)`), in `1..=nlev`.
    pub klevb_full: usize,
    /// `true` if `target_p > presf[nlev - 1]` (below lowest full model level).
    pub ldbelo: bool,
    /// `true` if `target_p > presh[nlev]` (below model surface).
    pub ldbels: bool,
}

impl PpBracketPoint {
    #[inline]
    pub(crate) fn index_for_slct(self, slct: usize) -> usize {
        if slct == 1 || slct == 3 {
            self.klevb_half
        } else {
            self.klevb_full
        }
    }
}

/// Locate bracketing half/full level for one target pressure in one column (`PPFLEV`).
#[inline]
pub(crate) fn ppflev_point(presh: &[f64], presf: &[f64], target_p: f64) -> PpBracketPoint {
    let nlev = presf.len();
    let mut k_half = nlev + 1;
    for jlev in 1..=nlev {
        if presh[jlev] > target_p {
            k_half = jlev;
            break;
        }
    }
    let ilb = k_half.min(nlev);
    let k_full = if presf[ilb - 1] - target_p >= 0.0 {
        ilb
    } else {
        (ilb + 1).min(nlev)
    };
    PpBracketPoint {
        klevb_half: ilb,
        klevb_full: k_full,
        ldbelo: target_p > presf[nlev - 1],
        ldbels: target_p > presh[nlev],
    }
}

/// Level-bracketing indices and below-surface flags produced by OpenIFS `PPFLEV`.
#[derive(Debug, Clone)]
pub struct PpLevelBrackets {
    /// Number of columns.
    pub ncol: usize,
    /// Number of target levels (`KLEVP`).
    pub nout: usize,
    /// Full-level lower bracket indices `KLEVB(:, :, 2/4)` `(ncol, nout)` (1-based `1..=nlev`).
    pub klevb: Vec<usize>,
    /// Half-level lower bracket indices `KLEVB(:, :, 1/3)` `(ncol, nout)` (1-based `1..=nlev`).
    pub klevb_half: Vec<usize>,
    /// Below-lowest-full-level flags `LDBELO` `(ncol, nout)`.
    pub ldbelo: Vec<bool>,
    /// Below-surface-pressure flags `LDBELS` `(ncol, nout)`.
    pub ldbels: Vec<bool>,
}

/// Initialize vertical pressure & log-pressure coordinate arrays (`PPINIT`).
pub fn ppinit(presh: &[f64], presf: &[f64], ncol: usize, nlev: usize) -> Result<PpInitState> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "ppinit requires ncol >= 1 and nlev >= 1".to_string(),
        ));
    }
    let nlev_h = nlev + 1;
    if presh.len() != ncol * nlev_h {
        return Err(FullposError::dim_mismatch(
            format!("presh length {} ({ncol}x{nlev_h})", ncol * nlev_h),
            presh.len().to_string(),
        ));
    }
    if presf.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("presf length {} ({ncol}x{nlev})", ncol * nlev),
            presf.len().to_string(),
        ));
    }

    let mut ln_presh = vec![0.0_f64; ncol * nlev_h];
    let mut ln_presf = vec![0.0_f64; ncol * nlev];
    let mut inv_dp_h = vec![0.0_f64; ncol * nlev];
    let mut inv_dp_f = vec![0.0_f64; ncol * nlev];
    let mut inv_dlnp_h = vec![0.0_f64; ncol * nlev];
    let mut inv_dlnp_f = vec![0.0_f64; ncol * nlev];

    for j in 0..ncol {
        let ph = &presh[j * nlev_h..(j + 1) * nlev_h];
        let pf = &presf[j * nlev..(j + 1) * nlev];
        let lph = &mut ln_presh[j * nlev_h..(j + 1) * nlev_h];
        let lpf = &mut ln_presf[j * nlev..(j + 1) * nlev];
        let idph = &mut inv_dp_h[j * nlev..(j + 1) * nlev];
        let idpf = &mut inv_dp_f[j * nlev..(j + 1) * nlev];
        let idlph = &mut inv_dlnp_h[j * nlev..(j + 1) * nlev];
        let idlpf = &mut inv_dlnp_f[j * nlev..(j + 1) * nlev];

        lph[0] = LN_TOP_FLOOR;
        for k in 1..=nlev {
            if ph[k] <= 0.0 || pf[k - 1] <= 0.0 {
                return Err(FullposError::NumericalError(format!(
                    "ppinit: non-positive pressure at col {j}, level {k}"
                )));
            }
            lph[k] = ph[k].ln();
            lpf[k - 1] = pf[k - 1].ln();
        }
        for k in 0..nlev {
            let pf_prev = if k == 0 { 0.1 } else { pf[k - 1] };
            let lpf_prev = if k == 0 { LN_TOP_FLOOR } else { lpf[k - 1] };
            idph[k] = 1.0 / (ph[k + 1] - ph[k]);
            idpf[k] = 1.0 / (pf[k] - pf_prev);
            idlph[k] = 1.0 / (lph[k + 1] - lph[k]);
            idlpf[k] = 1.0 / (lpf[k] - lpf_prev);
        }
    }

    Ok(PpInitState {
        ncol,
        nlev,
        presh: presh.to_vec(),
        presf: presf.to_vec(),
        ln_presh,
        ln_presf,
        inv_dp_h,
        inv_dp_f,
        inv_dlnp_h,
        inv_dlnp_f,
    })
}

/// Extract a per-column [`PpColTables`] view from [`PpInitState`].
fn col_tables_from_state(state: &PpInitState, j: usize) -> PpColTables {
    let nlev = state.nlev;
    let nlev_h = nlev + 1;
    let ph = &state.presh[j * nlev_h..(j + 1) * nlev_h];
    let pf = &state.presf[j * nlev..(j + 1) * nlev];
    let lph = &state.ln_presh[j * nlev_h..(j + 1) * nlev_h];
    let lpf = &state.ln_presf[j * nlev..(j + 1) * nlev];
    let mut presf_ext = Vec::with_capacity(nlev_h);
    presf_ext.push(0.1);
    presf_ext.extend_from_slice(pf);
    let mut ln_presf = Vec::with_capacity(nlev_h);
    ln_presf.push(LN_TOP_FLOOR);
    ln_presf.extend_from_slice(lpf);
    PpColTables {
        nlev,
        presh: ph.to_vec(),
        presf_ext,
        ln_presh: lph.to_vec(),
        ln_presf,
        inv_dp_h: state.inv_dp_h[j * nlev..(j + 1) * nlev].to_vec(),
        inv_dp_f: state.inv_dp_f[j * nlev..(j + 1) * nlev].to_vec(),
        inv_dlnp_h: state.inv_dlnp_h[j * nlev..(j + 1) * nlev].to_vec(),
        inv_dlnp_f: state.inv_dlnp_f[j * nlev..(j + 1) * nlev].to_vec(),
    }
}

/// Locate bracketing model levels for target pressures (`PPFLEV`).
pub fn ppflev(
    state: &PpInitState,
    target_pressures: &[f64],
    nout: usize,
) -> Result<PpLevelBrackets> {
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nlev_h = nlev + 1;
    if nout == 0 {
        return Err(FullposError::InvalidArgument(
            "ppflev requires nout >= 1".to_string(),
        ));
    }
    if target_pressures.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("target_pressures length {} ({ncol}x{nout})", ncol * nout),
            target_pressures.len().to_string(),
        ));
    }

    let total = ncol * nout;
    let mut klevb = vec![0usize; total];
    let mut klevb_half = vec![0usize; total];
    let mut ldbelo = vec![false; total];
    let mut ldbels = vec![false; total];

    for j in 0..ncol {
        let ph = &state.presh[j * nlev_h..(j + 1) * nlev_h];
        let pf = &state.presf[j * nlev..(j + 1) * nlev];
        let base = j * nout;
        for lev in 0..nout {
            let b = ppflev_point(ph, pf, target_pressures[base + lev]);
            klevb[base + lev] = b.klevb_full;
            klevb_half[base + lev] = b.klevb_half;
            ldbelo[base + lev] = b.ldbelo;
            ldbels[base + lev] = b.ldbels;
        }
    }

    Ok(PpLevelBrackets {
        ncol,
        nout,
        klevb,
        klevb_half,
        ldbelo,
        ldbels,
    })
}

/// Monotonic threshold search helper matching OpenIFS `ISRCHFLT` (`isrchflt.F`).
///
/// Returns the **1-based** index of the first element strictly less than `target`,
/// `0` if `array` is empty, or `array.len() + 1` if no element satisfies `x < target`.
pub fn isrchflt(array: &[f64], target: f64) -> Result<usize> {
    if array.is_empty() {
        return Ok(0);
    }
    for (idx, &val) in array.iter().enumerate() {
        if val < target {
            return Ok(idx + 1);
        }
    }
    Ok(array.len() + 1)
}

/// 1-based first-element `>= target` search matching OpenIFS `isrchfge.body.h`.
#[inline]
pub(crate) fn isrchfge(array: &[f64], target: f64) -> usize {
    if array.is_empty() {
        return 0;
    }
    for (idx, &val) in array.iter().enumerate() {
        if val >= target {
            return idx + 1;
        }
    }
    array.len() + 1
}

/// 1-based multi-step PV search matching OpenIFS `isrchfltpv.body.h`.
pub(crate) fn isrchfltpv(array: &[f64], target: f64, nbiter: usize) -> Result<usize> {
    let n = array.len();
    if n == 0 {
        return Ok(0);
    }
    if !matches!(nbiter, 0 | 1 | 2 | 3 | 4 | 5 | 6 | 8) {
        return Err(FullposError::InvalidArgument(format!(
            "ISRCHFLTPV: unsupported KITERPV value {nbiter}"
        )));
    }
    if n > nbiter {
        for i in 0..(n - nbiter) {
            if (0..=nbiter).all(|step| array[i + step] < target) {
                return Ok(i + 1);
            }
        }
    }
    if nbiter > 0 {
        let start = n.saturating_sub(nbiter);
        for (offset, &val) in array[start..n].iter().enumerate() {
            if val < target {
                return Ok(start + offset + 1);
            }
        }
    }
    Ok(n + 1)
}

// ---------------------------------------------------------------------------
// Standard Atmosphere (`PPSTA`)
// ---------------------------------------------------------------------------

const PPSTA_ZZ: [f64; 9] = [
    0.0, RZTROP, RZSTRA, RZSTR2, RZSTPO, RZMESO, RZMES2, RZMEPO, RZABOV,
];
const PPSTA_ZT: [f64; 9] = [
    RTSUR, RTTROP, RTSTRA, RTSTR2, RTSTPO, RTMESO, RTMES2, RTMEPO, RTABOV,
];
const PPSTA_ZP: [f64; 9] = [
    VP00, RPTROP, RPSTRA, RPSTR2, RPSTPO, RPMESO, RPMES2, RPMEPO, RPABOV,
];
const PPSTA_ZDTDZ: [f64; 9] = [
    RDTDZ1, RDTDZ2, RDTDZ3, RDTDZ4, RDTDZ5, RDTDZ6, RDTDZ7, RDTDZ8, RDTDZ9,
];

/// Evaluate OpenIFS ICAO standard atmosphere `(temperature [K], geopotential [m2 s-2])`
/// at pressure `p` and `lnp = ln(p)` (`ppsta.F90`).
#[inline]
pub(crate) fn ppsta_point(p: f64, lnp: f64) -> (f64, f64) {
    let ipr = if p >= PPSTA_ZP[1] {
        0
    } else if p >= PPSTA_ZP[2] {
        1
    } else if p >= PPSTA_ZP[3] {
        2
    } else if p >= PPSTA_ZP[4] {
        3
    } else if p >= PPSTA_ZP[5] {
        4
    } else if p >= PPSTA_ZP[6] {
        5
    } else if p >= PPSTA_ZP[7] {
        6
    } else if p >= PPSTA_ZP[8] {
        7
    } else {
        8
    };

    let zrog = RD / RG;
    let dtdz = PPSTA_ZDTDZ[ipr];
    let (zstz, pstt) = if dtdz != 0.0 {
        let zstz = PPSTA_ZZ[ipr]
            + (PPSTA_ZT[ipr] / dtdz) * ((p / PPSTA_ZP[ipr]).powf(-dtdz * zrog) - 1.0);
        let pstt = PPSTA_ZT[ipr] + dtdz * (zstz - PPSTA_ZZ[ipr]);
        (zstz, pstt)
    } else {
        let zstz = PPSTA_ZZ[ipr] - PPSTA_ZT[ipr] * zrog * (lnp - PPSTA_ZP[ipr].ln());
        (zstz, PPSTA_ZT[ipr])
    };
    (pstt, zstz * RG)
}

/// Standard-atmosphere temperature profile helper (`PPSTA`, returning `PSTT` [K]).
pub fn ppsta(pressures: &[f64]) -> Result<Vec<f64>> {
    let (temps, _) = ppsta_full(pressures)?;
    Ok(temps)
}

/// Standard-atmosphere temperature (`PSTT` [K]) and geopotential (`PSTFI` [m2 s-2]) (`PPSTA`).
pub fn ppsta_full(pressures: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut temps = vec![0.0_f64; pressures.len()];
    let mut geops = vec![0.0_f64; pressures.len()];
    for (i, &p) in pressures.iter().enumerate() {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ppsta: pressure must be positive and finite, got {p}"
            )));
        }
        let (t, phi) = ppsta_point(p, p.ln());
        temps[i] = t;
        geops[i] = phi;
    }
    Ok((temps, geops))
}

// ---------------------------------------------------------------------------
// Single-column core PP kernels (`PPINTP`, `PPITPQ`, `PPQ`, `PPUV`, `PPT`, `PPT_OLD`, `PP2DINT`, `PPGEOP`, `PPPMER`)
// ---------------------------------------------------------------------------

/// Single-point linear interpolation (`PPINTP`, `ppintp.F90` lines 131-143).
///
/// `pfldi` has length `nlev + 1` (indexed `0..=nlev`). Only called when `!ldbelo`.
#[inline]
pub(crate) fn ppintp_point(
    tables: &PpColTables,
    bracket: PpBracketPoint,
    kslct: usize,
    prpresc: f64,
    pfldi: &[f64],
) -> f64 {
    let ibl = bracket.index_for_slct(kslct);
    let iab = ibl - 1;
    let f_bl = pfldi[ibl];
    let df = f_bl - pfldi[iab];
    let dx = prpresc - tables.prxp(ibl, kslct);
    if df == 0.0 || dx == 0.0 {
        f_bl
    } else {
        f_bl + df * dx * tables.prxpd(iab, kslct)
    }
}

/// Quadratic top-level override for one target coordinate (`PPITPQ`, `ppitpq.F90` lines 109-143).
///
/// Overwrites `*pzpp` when `prpresc < prxp(i2, ksl)`.
#[inline]
pub(crate) fn ppitpq_point(
    tables: &PpColTables,
    ksl: usize,
    prpresc: f64,
    pfld: &[f64],
    pzpp: &mut f64,
) {
    let (i1, i2, i3) = if ksl == 1 || ksl == 3 {
        (0usize, 1usize, 2usize)
    } else {
        (1usize, 2usize, 3usize)
    };
    if i3 > tables.nlev {
        return;
    }
    let x2 = tables.prxp(i2, ksl);
    if prpresc < x2 {
        let x1 = tables.prxp(i1, ksl);
        let x3 = tables.prxp(i3, ksl);
        let zden1 = (x2 - x1) * (x1 - x3);
        let zden2 = (x2 - x3) * (x1 - x3);
        let f1 = pfld[i1];
        let f2 = pfld[i2];
        let f3 = pfld[i3];
        *pzpp = f2
            + (f2 - f1) * (prpresc - x2) * (prpresc - x3) / zden1
            - (f2 - f3) * (prpresc - x1) * (prpresc - x2) / zden2;
    }
}

/// Single-column `PPQ` (`ppq.F90`), writing interpolated values into `out` (`nout`).
pub(crate) fn ppq_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    pqf: &[f64],
    out: &mut [f64],
    zqf_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    zqf_buf[0] = pqf[0];
    zqf_buf[1..=nlev].copy_from_slice(&pqf[..nlev]);
    let zs = pqf[nlev - 1];
    for (lev, (&b, &p)) in brackets.iter().zip(target_p.iter()).enumerate() {
        out[lev] = if b.ldbelo {
            zs
        } else {
            ppintp_point(tables, b, 2, p, zqf_buf)
        };
    }
}

/// Single-column `PPUV` (`ppuv.F90`, `LRPPUV_CSTEXT = false`, `LRPPUV_CALLITPQ = true`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppuv_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_lnp: &[f64],
    puf: &[f64],
    pvf: &[f64],
    u_out: &mut [f64],
    v_out: &mut [f64],
    zuf_buf: &mut [f64],
    zvf_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    zuf_buf[1..=nlev].copy_from_slice(&puf[..nlev]);
    zvf_buf[1..=nlev].copy_from_slice(&pvf[..nlev]);

    if nlev == 1 {
        zuf_buf[0] = puf[0];
        zvf_buf[0] = pvf[0];
    } else {
        // ISLCT = 4: ZUF(0) = PUF(2) + PRXP(2,4)*PRXPD(1,4)*(PUF(1)-PUF(2))
        let factor = tables.prxp(2, 4) * tables.prxpd(1, 4);
        zuf_buf[0] = puf[1] + factor * (puf[0] - puf[1]);
        zvf_buf[0] = pvf[1] + factor * (pvf[0] - pvf[1]);
    }

    let u_bot = puf[nlev - 1];
    let v_bot = pvf[nlev - 1];
    for (lev, (&b, &lnp)) in brackets.iter().zip(target_lnp.iter()).enumerate() {
        let mut u_val = if b.ldbelo {
            u_bot
        } else {
            ppintp_point(tables, b, 4, lnp, zuf_buf)
        };
        let mut v_val = if b.ldbelo {
            v_bot
        } else {
            ppintp_point(tables, b, 4, lnp, zvf_buf)
        };
        ppitpq_point(tables, 4, lnp, zuf_buf, &mut u_val);
        ppitpq_point(tables, 4, lnp, zvf_buf, &mut v_val);
        u_out[lev] = u_val;
        v_out[lev] = v_val;
    }
}

/// Single-column `PPT` (`ppt.F90`, `LOLDPP = false`, `LNOTS_T = false`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppt_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    pr0: &[f64],
    ptf: &[f64],
    out: &mut [f64],
    ztf_buf: &mut [f64],
    zr0_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    for k in 1..=nlev {
        let (st_t, _) = ppsta_point(tables.presf_ext[k], tables.ln_presf[k]);
        ztf_buf[k] = ptf[k - 1] - st_t * RD / pr0[k - 1];
        zr0_buf[k] = pr0[k - 1];
    }
    ztf_buf[0] = ztf_buf[1];
    zr0_buf[0] = zr0_buf[1];

    // Below-surface extrapolation coefficient (ppt.F90 lines 292-301)
    let zalpha = if ldextr {
        let ztxx = 298.0;
        let zfi2000 = 2000.0 * RG;
        let zfi2500 = 2500.0 * RG;
        let zusdfi = 1.0 / (zfi2500 - zfi2000);
        let zalpc = -RDTDZ1 * RD / RG;
        let zxxx = RD * ((porog - zfi2000) * zusdfi).clamp(0.0, 1.0);
        (zalpc + zxxx * (ztxx - pt0).min(0.0) / porog.max(zfi2000)).max(0.0)
    } else {
        0.0
    };

    let ln_psurf = tables.ln_presh[nlev];
    let ln_pbot = tables.ln_presf[nlev];

    for (lev, (&b, (&p, &lnp))) in brackets
        .iter()
        .zip(target_p.iter().zip(target_lnp.iter()))
        .enumerate()
    {
        if !b.ldbelo {
            let (st_t_target, _) = ppsta_point(p, lnp);
            let zrp = ppintp_point(tables, b, 2, p, zr0_buf);
            let ibl = b.klevb_full;
            let ln_ibl = tables.ln_presf[ibl];
            let ln_iab = tables.ln_presf[ibl - 1];
            let ln_h_iab = tables.ln_presh[ibl - 1];
            let df = ztf_buf[ibl - 1] - ztf_buf[ibl];
            let quad_term = if df == 0.0 || lnp == ln_ibl {
                0.0
            } else {
                let denom = ln_ibl - ln_iab;
                let zxx = (ln_ibl - lnp) / denom;
                let zgam = (ln_iab + ln_ibl - 2.0 * ln_h_iab) / denom;
                df * (zxx + 3.0 * zgam * zxx * (zxx - 1.0))
            };
            out[lev] = st_t_target * RD / zrp + ztf_buf[ibl] + quad_term;
        } else if !b.ldbels {
            let zxx = (ln_psurf - lnp) / (ln_psurf - ln_pbot);
            out[lev] = ptstar + zxx * (ptf[nlev - 1] - ptstar);
        } else if ldextr {
            let zalp = zalpha * (lnp - ln_psurf);
            out[lev] = ptstar * (1.0 + (1.0 + (0.5 + zalp / 6.0) * zalp) * zalp);
        } else {
            out[lev] = ptf[nlev - 1];
        }
    }
}

/// Single-column `PPT_OLD` (`ppt_old.F90`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppt_old_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    ptf: &[f64],
    out: &mut [f64],
    zptf_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    zptf_buf[0] = ptf[0];
    zptf_buf[1..=nlev].copy_from_slice(&ptf[..nlev]);

    let zalpha = if ldextr {
        let ztx = 298.0;
        let zfi2000 = 2000.0 * RG;
        let zfi2500 = 2500.0 * RG;
        let zusdfi = 1.0 / (zfi2500 - zfi2000);
        let zalphac = -RDTDZ1 * RD / RG;
        let ztplat = pt0.min(ztx);
        let zcoefpl = ((porog - zfi2000) * zusdfi).clamp(0.0, 1.0);
        (zalphac + (RD * zcoefpl * (ztplat - pt0)) / porog.max(zfi2000)).max(0.0)
    } else {
        0.0
    };

    let psurf = tables.presh[nlev];
    let pbot = tables.presf_ext[nlev];

    for (lev, (&b, &p)) in brackets.iter().zip(target_p.iter()).enumerate() {
        if !b.ldbelo {
            out[lev] = ppintp_point(tables, b, 2, p, zptf_buf);
        } else if !b.ldbels {
            let zcoef = (psurf - p) / (psurf - pbot);
            out[lev] = ptstar + zcoef * (ptf[nlev - 1] - ptstar);
        } else if ldextr {
            let zlnprt = (p / psurf).ln();
            let zalflpr = zalpha * zlnprt;
            let zalflp2 = zalflpr * zalflpr;
            let zalflp3 = zalflp2 * zalflpr;
            out[lev] = ptstar * (1.0 + zalflpr + 0.5 * zalflp2 + (1.0 / 6.0) * zalflp3);
        } else {
            out[lev] = ptf[nlev - 1];
        }
    }
}

/// Single-point OpenIFS `PPPMER` mean sea-level pressure reduction (`pppmer.F90`).
#[inline]
pub(crate) fn pppmer_point(prpress: f64, porog: f64, ptstar: f64, pt0: f64, ldqnh: bool) -> f64 {
    let ztx = 290.5;
    let zty = 255.0;
    let zdtdzsg = -RDTDZ1 / RG;

    let (ztstar, zalpha) = if ldqnh {
        let zt0 = 288.15;
        let zts = zt0 + (-zdtdzsg) * porog;
        let zorog = fortran_sign(porog.abs().max(1.0), porog);
        (zts, RD * (zt0 - zts) / zorog)
    } else {
        let zts = if ptstar < zty {
            0.5 * (zty + ptstar)
        } else if ptstar < ztx {
            ptstar
        } else {
            0.5 * (ztx + ptstar)
        };
        let mut zt0 = zts + zdtdzsg * porog;
        if ztx > zts && zt0 > ztx {
            zt0 = ztx;
        } else if ztx <= zts && zt0 > zts {
            zt0 = zts;
        } else {
            zt0 = pt0;
        }
        let zorog = fortran_sign(porog.abs().max(1.0), porog);
        (zts, RD * (zt0 - zts) / zorog)
    };

    if porog.abs() >= 0.001 {
        let zx = porog / (RD * ztstar);
        let zy = zalpha * zx;
        let zy2 = zy * zy;
        prpress * (zx * (1.0 - 0.5 * zy + (1.0 / 3.0) * zy2)).exp()
    } else {
        prpress
    }
}

// ---------------------------------------------------------------------------
// Public PP-chain building-block functions
// ---------------------------------------------------------------------------

/// Linear-in-pressure vertical interpolation (`PPINTP`, `KSLCT = 2`).
pub fn ppintp(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, values, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut pfldi = vec![0.0_f64; nlev + 1];

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let vcol = &values[j * nlev..(j + 1) * nlev];
        pfldi[0] = vcol[0];
        pfldi[1..=nlev].copy_from_slice(vcol);
        let base = j * nout;
        for lev in 0..nout {
            let b = PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            };
            out[base + lev] = if b.ldbelo {
                vcol[nlev - 1]
            } else {
                ppintp_point(&tables, b, 2, target_pressures[base + lev], &pfldi)
            };
        }
    }
    Ok(out)
}

/// Quadratic top-level vertical interpolation kernel (`PPITPQ`, `KSL = 4`, in `ln(P)`).
///
/// Initializes interior/below levels with linear-in-`ln(P)` interpolation (`PPINTP`) and
/// applies OpenIFS `PPITPQ` quadratic polynomial fit to levels above the second full level.
pub fn ppitpq(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, values, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut pfldi = vec![0.0_f64; nlev + 1];

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let vcol = &values[j * nlev..(j + 1) * nlev];
        pfldi[0] = vcol[0];
        pfldi[1..=nlev].copy_from_slice(vcol);
        let base = j * nout;
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppitpq: target pressure must be positive, got {p}"
                )));
            }
            let lnp = p.ln();
            let b = PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            };
            let mut val = if b.ldbelo {
                vcol[nlev - 1]
            } else {
                ppintp_point(&tables, b, 4, lnp, &pfldi)
            };
            ppitpq_point(&tables, 4, lnp, &pfldi, &mut val);
            out[base + lev] = val;
        }
    }
    Ok(out)
}

/// Scalar/humidity vertical interpolation (`PPQ`).
pub fn ppq(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, values, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut zqf_buf = vec![0.0_f64; nlev + 1];
    let mut b_col = Vec::with_capacity(nout);

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let base = j * nout;
        b_col.clear();
        for lev in 0..nout {
            b_col.push(PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            });
        }
        ppq_col(
            &tables,
            &b_col,
            &target_pressures[base..base + nout],
            &values[j * nlev..(j + 1) * nlev],
            &mut out[base..base + nout],
            &mut zqf_buf,
        );
    }
    Ok(out)
}

/// Horizontal wind `(u, v)` vertical interpolation (`PPUV`).
pub fn ppuv(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    u: &[f64],
    v: &[f64],
    target_pressures: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    validate_pp_inputs(state, brackets, u, target_pressures)?;
    if v.len() != u.len() {
        return Err(FullposError::dim_mismatch(
            format!("v length {}", u.len()),
            v.len().to_string(),
        ));
    }
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut u_out = vec![0.0_f64; ncol * nout];
    let mut v_out = vec![0.0_f64; ncol * nout];
    let mut zuf_buf = vec![0.0_f64; nlev + 1];
    let mut zvf_buf = vec![0.0_f64; nlev + 1];
    let mut lnp_col = vec![0.0_f64; nout];
    let mut b_col = Vec::with_capacity(nout);

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let base = j * nout;
        b_col.clear();
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppuv: target pressure must be positive, got {p}"
                )));
            }
            lnp_col[lev] = p.ln();
            b_col.push(PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            });
        }
        ppuv_col(
            &tables,
            &b_col,
            &lnp_col,
            &u[j * nlev..(j + 1) * nlev],
            &v[j * nlev..(j + 1) * nlev],
            &mut u_out[base..base + nout],
            &mut v_out[base..base + nout],
            &mut zuf_buf,
            &mut zvf_buf,
        );
    }
    Ok((u_out, v_out))
}

/// Temperature vertical interpolation with standard-lapse below-ground extrapolation (`PPT`).
pub fn ppt(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, temperature, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let pr0 = vec![RD; nlev];
    let mut ztf_buf = vec![0.0_f64; nlev + 1];
    let mut zr0_buf = vec![0.0_f64; nlev + 1];
    let mut lnp_col = vec![0.0_f64; nout];
    let mut b_col = Vec::with_capacity(nout);

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let base = j * nout;
        let tcol = &temperature[j * nlev..(j + 1) * nlev];
        let tstar = tcol[nlev - 1];
        b_col.clear();
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppt: target pressure must be positive, got {p}"
                )));
            }
            lnp_col[lev] = p.ln();
            b_col.push(PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            });
        }
        ppt_col(
            &tables,
            &b_col,
            &target_pressures[base..base + nout],
            &lnp_col,
            true,
            0.0,
            tstar,
            tstar,
            &pr0,
            tcol,
            &mut out[base..base + nout],
            &mut ztf_buf,
            &mut zr0_buf,
        );
    }
    Ok(out)
}

/// Legacy temperature vertical interpolation (`PPT_OLD`).
pub fn ppt_old(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, temperature, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut zptf_buf = vec![0.0_f64; nlev + 1];
    let mut b_col = Vec::with_capacity(nout);

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let base = j * nout;
        let tcol = &temperature[j * nlev..(j + 1) * nlev];
        let tstar = tcol[nlev - 1];
        b_col.clear();
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppt_old: target pressure must be positive, got {p}"
                )));
            }
            b_col.push(PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            });
        }
        ppt_old_col(
            &tables,
            &b_col,
            &target_pressures[base..base + nout],
            true,
            0.0,
            tstar,
            tstar,
            tcol,
            &mut out[base..base + nout],
            &mut zptf_buf,
        );
    }
    Ok(out)
}

/// 2D vertical interpolation helper (`PP2DINT`: linear extrapolation at top, surface clamp at bottom).
pub fn pp2dint(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, values, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    if nlev < 2 {
        return Err(FullposError::InvalidArgument(
            "pp2dint requires at least 2 model levels".to_string(),
        ));
    }
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut pfldi = vec![0.0_f64; nlev + 1];

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let vcol = &values[j * nlev..(j + 1) * nlev];
        pfldi[0] = vcol[0];
        pfldi[1..=nlev].copy_from_slice(vcol);
        let base = j * nout;
        for lev in 0..nout {
            let ldbelo = brackets.ldbelo[base + lev];
            out[base + lev] = if ldbelo {
                pfldi[nlev]
            } else {
                let ibl = brackets.klevb[base + lev].max(2);
                let iab = ibl - 1;
                let df = pfldi[ibl] - pfldi[iab];
                let dx = target_pressures[base + lev] - tables.prxp(ibl, 2);
                if df == 0.0 || dx == 0.0 {
                    pfldi[ibl]
                } else {
                    pfldi[ibl] + df * dx * tables.prxpd(iab, 2)
                }
            };
        }
    }
    Ok(out)
}

/// Geopotential vertical interpolation & underground extrapolation (`PPGEOP`, `ppgeop.F90`).
pub fn ppgeop(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    phi_full: &[f64],
    temperature: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, temperature, target_pressures)?;
    if phi_full.len() != temperature.len() {
        return Err(FullposError::dim_mismatch(
            format!("phi_full length {}", temperature.len()),
            phi_full.len().to_string(),
        ));
    }
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nlev_h = nlev + 1;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];

    let mut lnpr = vec![0.0_f64; nlev];
    let mut alph = vec![0.0_f64; nlev];
    let mut zsttf = vec![0.0_f64; nlev + 1];
    let mut zfldh = vec![0.0_f64; nlev_h];
    let mut zfldf = vec![0.0_f64; nlev];
    let r0 = vec![RD; nlev];

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let ph = &state.presh[j * nlev_h..(j + 1) * nlev_h];
        let pf = &state.presf[j * nlev..(j + 1) * nlev];
        let tcol = &temperature[j * nlev..(j + 1) * nlev];
        let phicol = &phi_full[j * nlev..(j + 1) * nlev];

        // Compute lnpr and alph consistent with GPHPRE from half-level pressures.
        for k in 0..nlev {
            let p_top = ph[k];
            let p_bot = ph[k + 1];
            if k == 0 && p_top <= 0.1 {
                lnpr[k] = (p_bot / 0.1).ln();
                alph[k] = core::f64::consts::LN_2;
            } else {
                let dp = p_bot - p_top;
                let lr = (p_bot / p_top).ln();
                lnpr[k] = lr;
                alph[k] = 1.0 - p_top * lr / dp;
            }
        }

        // Recover column surface geopotential (orography) from bottom full-level geopotential.
        let orog = phicol[nlev - 1] - alph[nlev - 1] * RD * tcol[nlev - 1];
        let ptstar = tcol[nlev - 1];

        // Compute temperature departures from ICAO standard atmosphere.
        for k in 0..nlev {
            let (st_t, _) = ppsta_point(pf[k], tables.ln_presf[k + 1]);
            zsttf[k + 1] = tcol[k] - st_t;
        }
        gpgeo_col(&zsttf[1..=nlev], &r0, &lnpr, &alph, 0.0, &mut zfldh, &mut zfldf);
        for k in 1..=nlev {
            zsttf[k] *= RD;
        }
        zsttf[0] = zsttf[1];

        let (_, zstzh) = ppsta_point(ph[nlev], tables.ln_presh[nlev]);

        // Downward extrapolation parameters (ppgeop.F90 lines 306-327).
        let ztx = 290.5;
        let zty = 255.0;
        let zdtdzsg = -RDTDZ1 / RG;
        let ztstar = if ptstar < zty {
            0.5 * (zty + ptstar)
        } else if ptstar < ztx {
            ptstar
        } else {
            0.5 * (ztx + ptstar)
        };
        let mut zt0 = ztstar + zdtdzsg * orog;
        if ztx > ztstar && zt0 > ztx {
            zt0 = ztx;
        } else if ztx <= ztstar && zt0 > ztstar {
            zt0 = ztstar;
        }
        let zorog = fortran_sign(orog.abs().max(1.0), orog);
        let zalpha = RD * (zt0 - ztstar) / zorog;

        let base = j * nout;
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppgeop: target pressure must be positive, got {p}"
                )));
            }
            let lnp = p.ln();
            let ldbelo = brackets.ldbelo[base + lev];
            let ldbels = brackets.ldbels[base + lev];
            if ldbels {
                let zlnprt = lnp - tables.ln_presh[nlev];
                let zalflpr = zalpha * zlnprt;
                out[base + lev] =
                    orog - RD * ztstar * zlnprt * (1.0 + zalflpr * (0.5 + zalflpr / 6.0));
            } else {
                let dep = if !ldbelo {
                    let ibl = brackets.klevb[base + lev];
                    let ln_ibl = tables.ln_presf[ibl];
                    let ln_iab = tables.ln_presf[ibl - 1];
                    let ln_h_iab = tables.ln_presh[ibl - 1];
                    let denom = ln_ibl - ln_iab;
                    let zxx = if denom == 0.0 {
                        0.0
                    } else {
                        (ln_ibl - lnp) / denom
                    };
                    let zgam = if denom == 0.0 {
                        0.0
                    } else {
                        (ln_iab + ln_ibl - 2.0 * ln_h_iab) / denom
                    };
                    let zval = (0.5 + zgam * (zxx - 1.5)) * zxx;
                    zfldf[ibl - 1]
                        + (ln_ibl - lnp) * (zsttf[ibl] + (zsttf[ibl - 1] - zsttf[ibl]) * zval)
                } else {
                    let zxx = (tables.ln_presh[nlev] - lnp)
                        / (tables.ln_presh[nlev] - tables.ln_presf[nlev]);
                    zxx * zfldf[nlev - 1]
                };
                let (_, zstzp) = ppsta_point(p, lnp);
                out[base + lev] = orog - zstzh + zstzp + dep;
            }
        }
    }
    Ok(out)
}

/// Mean sea-level pressure reduction (`PPPMER`, `pppmer.F90`).
pub fn pppmer(ps: &[f64], orog: &[f64], t_star: &[f64], t0: &[f64]) -> Result<Vec<f64>> {
    let ncol = ps.len();
    if orog.len() != ncol || t_star.len() != ncol || t0.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("all inputs length {ncol}"),
            format!("({}, {}, {})", orog.len(), t_star.len(), t0.len()),
        ));
    }
    let mut out = vec![0.0_f64; ncol];
    for j in 0..ncol {
        out[j] = pppmer_point(ps[j], orog[j], t_star[j], t0[j], false);
    }
    Ok(out)
}

fn validate_pp_inputs(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<()> {
    if brackets.ncol != state.ncol {
        return Err(FullposError::dim_mismatch(
            format!("brackets.ncol == state.ncol ({})", state.ncol),
            brackets.ncol.to_string(),
        ));
    }
    let expected_in = state.ncol * state.nlev;
    if values.len() != expected_in {
        return Err(FullposError::dim_mismatch(
            format!("values length {expected_in}"),
            values.len().to_string(),
        ));
    }
    let expected_out = brackets.ncol * brackets.nout;
    if target_pressures.len() != expected_out {
        return Err(FullposError::dim_mismatch(
            format!("target_pressures length {expected_out}"),
            target_pressures.len().to_string(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// High-level batch dispatchers matching `_vertical_native` PyO3 endpoints
// ---------------------------------------------------------------------------

fn validate_batch_common(
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
) -> Result<()> {
    if ncol == 0 || nlev <= 1 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "vertical PP interpolation requires ncol >= 1, nlev >= 2, nout >= 1; got ({ncol}, {nlev}, {nout})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    if ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps length {ncol}"),
            ps.len().to_string(),
        ));
    }
    Ok(())
}

/// Interpolate scalar fields `(ncol, nlev)` to 1D constant pressure levels using `PPQ`.
pub fn pressure_ppq<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<Vec<T>> {
    let nout = levels.len();
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    for &p in levels {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "pressure_ppq: level pressure must be positive and finite, got {p}"
            )));
        }
    }

    let mut out = vec![T::ZERO; ncol * nout];
    let run_chunk = |col_start: usize, out_chunk: &mut [T]| {
        let chunk_cols = out_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut brackets = Vec::with_capacity(nout);
        let mut col_vals = vec![0.0_f64; nlev];
        let mut col_out = vec![0.0_f64; nout];
        let mut zqf_buf = vec![0.0_f64; nlev + 1];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col(ak, bk, ps[j], &mut presh, &mut presf);
            tables.fill_from_pressures(&presh, &presf);
            brackets.clear();
            for &p in levels {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            ppq_col(&tables, &brackets, levels, &col_vals, &mut col_out, &mut zqf_buf);
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                dst[k] = T::from_f64(col_out[k]);
            }
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let cols_per_chunk = (PAR_WORK_THRESHOLD / nlev.max(nout)).clamp(64, 1024);
        out.par_chunks_mut(cols_per_chunk * nout)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                run_chunk(chunk_idx * cols_per_chunk, chunk);
            });
    } else {
        run_chunk(0, &mut out);
    }
    Ok(out)
}

/// Interpolate temperature `(ncol, nlev)` to 1D constant pressure levels using `PPT`.
pub fn pressure_ppt<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<Vec<T>> {
    let nout = levels.len();
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    let mut lnp_levels = Vec::with_capacity(nout);
    for &p in levels {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "pressure_ppt: level pressure must be positive and finite, got {p}"
            )));
        }
        lnp_levels.push(p.ln());
    }

    let mut out = vec![T::ZERO; ncol * nout];
    let run_chunk = |col_start: usize, out_chunk: &mut [T]| {
        let chunk_cols = out_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut brackets = Vec::with_capacity(nout);
        let mut col_vals = vec![0.0_f64; nlev];
        let mut col_out = vec![0.0_f64; nout];
        let mut ztf_buf = vec![0.0_f64; nlev + 1];
        let mut zr0_buf = vec![0.0_f64; nlev + 1];
        let pr0 = vec![RD; nlev];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col(ak, bk, ps[j], &mut presh, &mut presf);
            tables.fill_from_pressures(&presh, &presf);
            brackets.clear();
            for &p in levels {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            let tstar = col_vals[nlev - 1];
            ppt_col(
                &tables,
                &brackets,
                levels,
                &lnp_levels,
                true,
                0.0,
                tstar,
                tstar,
                &pr0,
                &col_vals,
                &mut col_out,
                &mut ztf_buf,
                &mut zr0_buf,
            );
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                dst[k] = T::from_f64(col_out[k]);
            }
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let cols_per_chunk = (PAR_WORK_THRESHOLD / nlev.max(nout)).clamp(64, 1024);
        out.par_chunks_mut(cols_per_chunk * nout)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                run_chunk(chunk_idx * cols_per_chunk, chunk);
            });
    } else {
        run_chunk(0, &mut out);
    }
    Ok(out)
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to 1D constant pressure levels using `PPUV`.
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppuv<T: FullposFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<(Vec<T>, Vec<T>)> {
    let nout = levels.len();
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if u.len() != ncol * nlev || v.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("u and v length {} ({ncol}x{nlev})", ncol * nlev),
            format!("({}, {})", u.len(), v.len()),
        ));
    }
    let mut lnp_levels = Vec::with_capacity(nout);
    for &p in levels {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "pressure_ppuv: level pressure must be positive and finite, got {p}"
            )));
        }
        lnp_levels.push(p.ln());
    }

    let mut u_out = vec![T::ZERO; ncol * nout];
    let mut v_out = vec![T::ZERO; ncol * nout];

    let run_chunk = |col_start: usize, u_chunk: &mut [T], v_chunk: &mut [T]| {
        let chunk_cols = u_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut brackets = Vec::with_capacity(nout);
        let mut u_col = vec![0.0_f64; nlev];
        let mut v_col = vec![0.0_f64; nlev];
        let mut uo_col = vec![0.0_f64; nout];
        let mut vo_col = vec![0.0_f64; nout];
        let mut zuf_buf = vec![0.0_f64; nlev + 1];
        let mut zvf_buf = vec![0.0_f64; nlev + 1];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col(ak, bk, ps[j], &mut presh, &mut presf);
            tables.fill_from_pressures(&presh, &presf);
            brackets.clear();
            for &p in levels {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let u_s = &u[j * nlev..(j + 1) * nlev];
            let v_s = &v[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                u_col[k] = u_s[k].to_f64();
                v_col[k] = v_s[k].to_f64();
            }
            ppuv_col(
                &tables,
                &brackets,
                &lnp_levels,
                &u_col,
                &v_col,
                &mut uo_col,
                &mut vo_col,
                &mut zuf_buf,
                &mut zvf_buf,
            );
            let udst = &mut u_chunk[local_j * nout..(local_j + 1) * nout];
            let vdst = &mut v_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                udst[k] = T::from_f64(uo_col[k]);
                vdst[k] = T::from_f64(vo_col[k]);
            }
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let cols_per_chunk = (PAR_WORK_THRESHOLD / nlev.max(nout)).clamp(64, 1024);
        u_out
            .par_chunks_mut(cols_per_chunk * nout)
            .zip(v_out.par_chunks_mut(cols_per_chunk * nout))
            .enumerate()
            .for_each(|(chunk_idx, (uc, vc))| {
                run_chunk(chunk_idx * cols_per_chunk, uc, vc);
            });
    } else {
        run_chunk(0, &mut u_out, &mut v_out);
    }

    Ok((u_out, v_out))
}

/// Interpolate scalar fields `(ncol, nlev)` to per-column target pressures `(ncol, nout)` using `PPQ`.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppq<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
) -> Result<Vec<T>> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    if targets.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("targets length {} ({ncol}x{nout})", ncol * nout),
            targets.len().to_string(),
        ));
    }
    for &p in targets {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "column_pressure_ppq: target pressure must be positive and finite, got {p}"
            )));
        }
    }

    let mut out = vec![T::ZERO; ncol * nout];
    let run_chunk = |col_start: usize, out_chunk: &mut [T]| {
        let chunk_cols = out_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut brackets = Vec::with_capacity(nout);
        let mut col_vals = vec![0.0_f64; nlev];
        let mut col_out = vec![0.0_f64; nout];
        let mut zqf_buf = vec![0.0_f64; nlev + 1];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col(ak, bk, ps[j], &mut presh, &mut presf);
            tables.fill_from_pressures(&presh, &presf);
            let t_slice = &targets[j * nout..(j + 1) * nout];
            brackets.clear();
            for &p in t_slice {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            ppq_col(&tables, &brackets, t_slice, &col_vals, &mut col_out, &mut zqf_buf);
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                dst[k] = T::from_f64(col_out[k]);
            }
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let cols_per_chunk = (PAR_WORK_THRESHOLD / nlev.max(nout)).clamp(64, 1024);
        out.par_chunks_mut(cols_per_chunk * nout)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                run_chunk(chunk_idx * cols_per_chunk, chunk);
            });
    } else {
        run_chunk(0, &mut out);
    }
    Ok(out)
}

/// Interpolate temperature `(ncol, nlev)` to per-column target pressures `(ncol, nout)` using `PPT`.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppt<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
) -> Result<Vec<T>> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    if targets.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("targets length {} ({ncol}x{nout})", ncol * nout),
            targets.len().to_string(),
        ));
    }
    for &p in targets {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "column_pressure_ppt: target pressure must be positive and finite, got {p}"
            )));
        }
    }

    let mut out = vec![T::ZERO; ncol * nout];
    let run_chunk = |col_start: usize, out_chunk: &mut [T]| {
        let chunk_cols = out_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut brackets = Vec::with_capacity(nout);
        let mut lnp_col = vec![0.0_f64; nout];
        let mut col_vals = vec![0.0_f64; nlev];
        let mut col_out = vec![0.0_f64; nout];
        let mut ztf_buf = vec![0.0_f64; nlev + 1];
        let mut zr0_buf = vec![0.0_f64; nlev + 1];
        let pr0 = vec![RD; nlev];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col(ak, bk, ps[j], &mut presh, &mut presf);
            tables.fill_from_pressures(&presh, &presf);
            let t_slice = &targets[j * nout..(j + 1) * nout];
            brackets.clear();
            for (k, &p) in t_slice.iter().enumerate() {
                lnp_col[k] = p.ln();
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            let tstar = col_vals[nlev - 1];
            ppt_col(
                &tables,
                &brackets,
                t_slice,
                &lnp_col,
                true,
                0.0,
                tstar,
                tstar,
                &pr0,
                &col_vals,
                &mut col_out,
                &mut ztf_buf,
                &mut zr0_buf,
            );
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                dst[k] = T::from_f64(col_out[k]);
            }
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let cols_per_chunk = (PAR_WORK_THRESHOLD / nlev.max(nout)).clamp(64, 1024);
        out.par_chunks_mut(cols_per_chunk * nout)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                run_chunk(chunk_idx * cols_per_chunk, chunk);
            });
    } else {
        run_chunk(0, &mut out);
    }
    Ok(out)
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to per-column target pressures `(ncol, nout)` using `PPUV`.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppuv<T: FullposFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
) -> Result<(Vec<T>, Vec<T>)> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if u.len() != ncol * nlev || v.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("u and v length {} ({ncol}x{nlev})", ncol * nlev),
            format!("({}, {})", u.len(), v.len()),
        ));
    }
    if targets.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("targets length {} ({ncol}x{nout})", ncol * nout),
            targets.len().to_string(),
        ));
    }
    for &p in targets {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "column_pressure_ppuv: target pressure must be positive and finite, got {p}"
            )));
        }
    }

    let mut u_out = vec![T::ZERO; ncol * nout];
    let mut v_out = vec![T::ZERO; ncol * nout];

    let run_chunk = |col_start: usize, u_chunk: &mut [T], v_chunk: &mut [T]| {
        let chunk_cols = u_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut brackets = Vec::with_capacity(nout);
        let mut lnp_col = vec![0.0_f64; nout];
        let mut u_col = vec![0.0_f64; nlev];
        let mut v_col = vec![0.0_f64; nlev];
        let mut uo_col = vec![0.0_f64; nout];
        let mut vo_col = vec![0.0_f64; nout];
        let mut zuf_buf = vec![0.0_f64; nlev + 1];
        let mut zvf_buf = vec![0.0_f64; nlev + 1];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col(ak, bk, ps[j], &mut presh, &mut presf);
            tables.fill_from_pressures(&presh, &presf);
            let t_slice = &targets[j * nout..(j + 1) * nout];
            brackets.clear();
            for (k, &p) in t_slice.iter().enumerate() {
                lnp_col[k] = p.ln();
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let u_s = &u[j * nlev..(j + 1) * nlev];
            let v_s = &v[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                u_col[k] = u_s[k].to_f64();
                v_col[k] = v_s[k].to_f64();
            }
            ppuv_col(
                &tables,
                &brackets,
                &lnp_col,
                &u_col,
                &v_col,
                &mut uo_col,
                &mut vo_col,
                &mut zuf_buf,
                &mut zvf_buf,
            );
            let udst = &mut u_chunk[local_j * nout..(local_j + 1) * nout];
            let vdst = &mut v_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                udst[k] = T::from_f64(uo_col[k]);
                vdst[k] = T::from_f64(vo_col[k]);
            }
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let cols_per_chunk = (PAR_WORK_THRESHOLD / nlev.max(nout)).clamp(64, 1024);
        u_out
            .par_chunks_mut(cols_per_chunk * nout)
            .zip(v_out.par_chunks_mut(cols_per_chunk * nout))
            .enumerate()
            .for_each(|(chunk_idx, (uc, vc))| {
                run_chunk(chunk_idx * cols_per_chunk, uc, vc);
            });
    } else {
        run_chunk(0, &mut u_out, &mut v_out);
    }

    Ok((u_out, v_out))
}

fn fill_hybrid_target_pressures_col(
    ps_j: f64,
    target_ak: &[f64],
    target_bk: &[f64],
    out_p: &mut [f64],
    col_idx: usize,
) -> Result<()> {
    for (k, dst) in out_p.iter_mut().enumerate() {
        let p = 0.5
            * (target_ak[k] + target_bk[k] * ps_j + target_ak[k + 1] + target_bk[k + 1] * ps_j);
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "hybrid target pressures must be positive and finite, got {p} at col {col_idx}, level {k}"
            )));
        }
        *dst = p;
    }
    Ok(())
}

fn validate_hybrid_target_pressures(
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<usize> {
    let nout = validate_hybrid_ab(target_ak, target_bk, 1)?;
    for (j, &ps_j) in ps.iter().enumerate() {
        if !ps_j.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "hybrid surface pressure must be finite at col {j}, got {ps_j}"
            )));
        }
        for k in 0..nout {
            let p = 0.5
                * (target_ak[k]
                    + target_bk[k] * ps_j
                    + target_ak[k + 1]
                    + target_bk[k + 1] * ps_j);
            if !p.is_finite() || p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "hybrid target pressures must be positive and finite, got {p} at col {j}, level {k}"
                )));
            }
        }
    }
    Ok(nout)
}

/// Interpolate scalar fields `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` using `PPQ`.
///
/// Uses the OpenIFS `CDCONF='M'` identity-copy fast path when source and target hybrid
/// `(ak, bk)` coefficients coincide identically, and cache-resident column tiling (zero full-grid
/// target-pressure intermediate allocation) otherwise.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppq<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<Vec<T>> {
    let nout = validate_hybrid_ab(target_ak, target_bk, 1)?;
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    if is_identity_hybrid_grid(ak, bk, target_ak, target_bk) {
        validate_hybrid_target_pressures(ps, target_ak, target_bk)?;
        return Ok(values.to_vec());
    }

    let mut out = vec![T::ZERO; ncol * nout];
    let run_chunk = |col_start: usize, out_chunk: &mut [T]| -> Result<()> {
        let chunk_cols = out_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut target_p = vec![0.0_f64; nout];
        let mut brackets = Vec::with_capacity(nout);
        let mut col_vals = vec![0.0_f64; nlev];
        let mut col_out = vec![0.0_f64; nout];
        let mut zqf_buf = vec![0.0_f64; nlev + 1];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            fill_hybrid_target_pressures_col(ps[j], target_ak, target_bk, &mut target_p, j)?;
            compute_pp_pressures_col(ak, bk, ps[j], &mut presh, &mut presf);
            tables.fill_from_pressures(&presh, &presf);
            brackets.clear();
            for &p in &target_p {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            ppq_col(&tables, &brackets, &target_p, &col_vals, &mut col_out, &mut zqf_buf);
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                dst[k] = T::from_f64(col_out[k]);
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let cols_per_chunk = (PAR_WORK_THRESHOLD / nlev.max(nout)).clamp(64, 512);
        out.par_chunks_mut(cols_per_chunk * nout)
            .enumerate()
            .try_for_each(|(chunk_idx, chunk)| run_chunk(chunk_idx * cols_per_chunk, chunk))?;
    } else {
        run_chunk(0, &mut out)?;
    }
    Ok(out)
}

/// Interpolate temperature `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` using `PPT`.
///
/// Uses the OpenIFS `CDCONF='M'` identity-copy fast path when source and target hybrid
/// `(ak, bk)` coefficients coincide identically, and cache-resident column tiling otherwise.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppt<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<Vec<T>> {
    let nout = validate_hybrid_ab(target_ak, target_bk, 1)?;
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    if is_identity_hybrid_grid(ak, bk, target_ak, target_bk) {
        validate_hybrid_target_pressures(ps, target_ak, target_bk)?;
        return Ok(values.to_vec());
    }

    let mut out = vec![T::ZERO; ncol * nout];
    let run_chunk = |col_start: usize, out_chunk: &mut [T]| -> Result<()> {
        let chunk_cols = out_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut target_p = vec![0.0_f64; nout];
        let mut target_lnp = vec![0.0_f64; nout];
        let mut brackets = Vec::with_capacity(nout);
        let mut col_vals = vec![0.0_f64; nlev];
        let mut col_out = vec![0.0_f64; nout];
        let mut ztf_buf = vec![0.0_f64; nlev + 1];
        let mut zr0_buf = vec![0.0_f64; nlev + 1];
        let pr0 = vec![RD; nlev];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            fill_hybrid_target_pressures_col(ps[j], target_ak, target_bk, &mut target_p, j)?;
            compute_pp_pressures_col(ak, bk, ps[j], &mut presh, &mut presf);
            tables.fill_from_pressures(&presh, &presf);
            brackets.clear();
            for (k, &p) in target_p.iter().enumerate() {
                target_lnp[k] = p.ln();
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            let tstar = col_vals[nlev - 1];
            ppt_col(
                &tables,
                &brackets,
                &target_p,
                &target_lnp,
                true,
                0.0,
                tstar,
                tstar,
                &pr0,
                &col_vals,
                &mut col_out,
                &mut ztf_buf,
                &mut zr0_buf,
            );
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                dst[k] = T::from_f64(col_out[k]);
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let cols_per_chunk = (PAR_WORK_THRESHOLD / nlev.max(nout)).clamp(64, 512);
        out.par_chunks_mut(cols_per_chunk * nout)
            .enumerate()
            .try_for_each(|(chunk_idx, chunk)| run_chunk(chunk_idx * cols_per_chunk, chunk))?;
    } else {
        run_chunk(0, &mut out)?;
    }
    Ok(out)
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` using `PPUV`.
///
/// Uses the OpenIFS `CDCONF='M'` identity-copy fast path when source and target hybrid
/// `(ak, bk)` coefficients coincide identically, and cache-resident column tiling otherwise.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppuv<T: FullposFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<(Vec<T>, Vec<T>)> {
    let nout = validate_hybrid_ab(target_ak, target_bk, 1)?;
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if u.len() != ncol * nlev || v.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("u and v length {} ({ncol}x{nlev})", ncol * nlev),
            format!("({}, {})", u.len(), v.len()),
        ));
    }
    if is_identity_hybrid_grid(ak, bk, target_ak, target_bk) {
        validate_hybrid_target_pressures(ps, target_ak, target_bk)?;
        return Ok((u.to_vec(), v.to_vec()));
    }

    let mut u_out = vec![T::ZERO; ncol * nout];
    let mut v_out = vec![T::ZERO; ncol * nout];

    let run_chunk = |col_start: usize, u_chunk: &mut [T], v_chunk: &mut [T]| -> Result<()> {
        let chunk_cols = u_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut target_p = vec![0.0_f64; nout];
        let mut target_lnp = vec![0.0_f64; nout];
        let mut brackets = Vec::with_capacity(nout);
        let mut u_col = vec![0.0_f64; nlev];
        let mut v_col = vec![0.0_f64; nlev];
        let mut uo_col = vec![0.0_f64; nout];
        let mut vo_col = vec![0.0_f64; nout];
        let mut zuf_buf = vec![0.0_f64; nlev + 1];
        let mut zvf_buf = vec![0.0_f64; nlev + 1];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            fill_hybrid_target_pressures_col(ps[j], target_ak, target_bk, &mut target_p, j)?;
            compute_pp_pressures_col(ak, bk, ps[j], &mut presh, &mut presf);
            tables.fill_from_pressures(&presh, &presf);
            brackets.clear();
            for (k, &p) in target_p.iter().enumerate() {
                target_lnp[k] = p.ln();
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let u_s = &u[j * nlev..(j + 1) * nlev];
            let v_s = &v[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                u_col[k] = u_s[k].to_f64();
                v_col[k] = v_s[k].to_f64();
            }
            ppuv_col(
                &tables,
                &brackets,
                &target_lnp,
                &u_col,
                &v_col,
                &mut uo_col,
                &mut vo_col,
                &mut zuf_buf,
                &mut zvf_buf,
            );
            let udst = &mut u_chunk[local_j * nout..(local_j + 1) * nout];
            let vdst = &mut v_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                udst[k] = T::from_f64(uo_col[k]);
                vdst[k] = T::from_f64(vo_col[k]);
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let cols_per_chunk = (PAR_WORK_THRESHOLD / nlev.max(nout)).clamp(64, 512);
        u_out
            .par_chunks_mut(cols_per_chunk * nout)
            .zip(v_out.par_chunks_mut(cols_per_chunk * nout))
            .enumerate()
            .try_for_each(|(chunk_idx, (uc, vc))| {
                run_chunk(chunk_idx * cols_per_chunk, uc, vc)
            })?;
    } else {
        run_chunk(0, &mut u_out, &mut v_out)?;
    }

    Ok((u_out, v_out))
}

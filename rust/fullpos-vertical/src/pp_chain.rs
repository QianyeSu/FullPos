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
    RD, RDTDZ1, RDTDZ2, RDTDZ3, RDTDZ4, RDTDZ5, RDTDZ6, RDTDZ7, RDTDZ8, RDTDZ9, RG, RPABOV, RPMEPO,
    RPMES2, RPMESO, RPSTPO, RPSTR2, RPSTRA, RPTROP, RTABOV, RTMEPO, RTMES2, RTMESO, RTSTPO, RTSTR2,
    RTSTRA, RTSUR, RTTROP, RZABOV, RZMEPO, RZMES2, RZMESO, RZSTPO, RZSTR2, RZSTRA, RZTROP,
    TOPPRES, VP00,
};
use fullpos_core::{FullposError, FullposFloat, Result, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

use crate::constants::{DefaultThermo, ThermoConstSource, ThermodynamicConstants};
use crate::fast_math::{fast_exp_f64, fast_ln_f64};
use crate::hydrostatic::{
    compute_pp_pressures_col_with_prefix, gpgeo_col, gphpre_col_with_prefix, validate_hybrid_ab,
    HybridTopPrefix, LN_TOP_FLOOR,
};
use crate::targets::{is_identity_hybrid_grid, VERTICAL_TILE_COLS};

/// Authentic ECMWF OpenIFS CY49R1 `YOETHF` / `fcttre.func.h` `FOEEWM(T)`:
/// `R2ES * (FOEALFA(T) * exp(R3LES*(T-RTT)/(T-R4LES)) + (1 - FOEALFA(T)) * exp(R3IES*(T-RTT)/(T-R4IES)))`
/// where `R2ES = 611.21 * RD / RV` (`suethf.F90`, matching `fpsaturcap.F90` & `gprh.F90`).
///
/// Short-circuits unused liquid/ice `exp()` outside the mixed-phase band `(RTT - 23 K, RTT)` with
/// `0.0` ULP loss, and uses inlineable `<= 1 ULP` [`fast_exp_f64`].
#[inline(always)]
pub(crate) fn foeewm_cy49r1_with_tc<C: ThermoConstSource>(t: f64, tc: C) -> f64 {
    let r2es = tc.r2es();
    let t_ref = tc.t_ref();
    let rtice = t_ref - 23.0;
    const R3LES: f64 = 17.502;
    const R4LES: f64 = 32.19;
    const R3IES: f64 = 22.587;
    const R4IES: f64 = -0.7;
    let t_safe = t.max(R4LES + 1.0);
    let x = (t_safe.clamp(rtice, t_ref) - rtice) * (1.0 / 23.0);
    let alpha = (x * x).min(1.0);
    if alpha >= 1.0 {
        r2es * fast_exp_f64(R3LES * (t_safe - t_ref) / (t_safe - R4LES))
    } else if alpha <= 0.0 {
        r2es * fast_exp_f64(R3IES * (t_safe - t_ref) / (t_safe - R4IES))
    } else {
        let ew = fast_exp_f64(R3LES * (t_safe - t_ref) / (t_safe - R4LES));
        let ei = fast_exp_f64(R3IES * (t_safe - t_ref) / (t_safe - R4IES));
        r2es * (alpha * ew + (1.0 - alpha) * ei)
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) fn foeewm_cy49r1(t: f64) -> f64 {
    foeewm_cy49r1_with_tc(t, DefaultThermo)
}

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
    pub presh: Vec<f64>,      // len = nlev + 1  (PRXP(:, 0..=nlev, 1))
    pub presf_ext: Vec<f64>,  // len = nlev + 1  (PRXP(:, 0..=nlev, 2), index 0 = 0.1)
    pub ln_presh: Vec<f64>,   // len = nlev + 1  (PRXP(:, 0..=nlev, 3), index 0 = ln(0.1))
    pub ln_presf: Vec<f64>,   // len = nlev + 1  (PRXP(:, 0..=nlev, 4), index 0 = ln(0.1))
    pub inv_dp_h: Vec<f64>,   // len = nlev      (PRXPD(:, 0..nlev, 1))
    pub inv_dp_f: Vec<f64>,   // len = nlev      (PRXPD(:, 0..nlev, 2))
    pub inv_dlnp_h: Vec<f64>, // len = nlev      (PRXPD(:, 0..nlev, 3))
    pub inv_dlnp_f: Vec<f64>, // len = nlev      (PRXPD(:, 0..nlev, 4))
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
    #[allow(dead_code)]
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

    /// Populate from `GPHPRE` outputs `(presh, presf, lnpr)`, reconstructing `ln_presh` via
    /// `ln_presh[k + 1] = ln_presh[k] + lnpr[k]` (eliminating `nlev - 1` redundant `presh.ln()`
    /// calls per column) and skipping unused half-level reciprocal tables (`inv_dp_h`, `inv_dlnp_h`)
    /// when `need_half_inv == false`.
    #[allow(dead_code)]
    pub(crate) fn fill_from_gphpre_full(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        lnpr: &[f64],
        need_half_inv: bool,
    ) {
        let nlev = self.nlev;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);
        self.ln_presh[0] = LN_TOP_FLOOR;
        self.ln_presf[0] = LN_TOP_FLOOR;

        if nlev >= 1 {
            self.ln_presh[1] = presh[1].ln();
            self.ln_presf[1] = presf[0].ln();
            for k in 1..nlev {
                self.ln_presh[k + 1] = self.ln_presh[k] + lnpr[k];
                self.ln_presf[k + 1] = presf[k].ln();
            }
        }

        for k in 0..nlev {
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
        if need_half_inv {
            for k in 0..nlev {
                self.inv_dp_h[k] = 1.0 / (self.presh[k + 1] - self.presh[k]);
                self.inv_dlnp_h[k] = 1.0 / (self.ln_presh[k + 1] - self.ln_presh[k]);
            }
        }
    }

    /// Populate from `GPHPRE` outputs reusing precomputed [`HybridTopPrefix`] for `0..n_pure_p`
    /// and reconstructing `ln_presh[k + 1] = ln_presh[k] + lnpr[k]` for `k >= n_pure_p`
    /// (zero per-column `presh.ln()` calls when `n_pure_p > 0`).
    pub(crate) fn fill_from_gphpre_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        lnpr: &[f64],
        prefix: &HybridTopPrefix,
        need_half_inv: bool,
    ) {
        let m = prefix.n_pure_p;
        if m == 0 {
            self.fill_from_gphpre_full(presh, presf, lnpr, need_half_inv);
            return;
        }
        let nlev = self.nlev;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);

        self.ln_presh[..=m].copy_from_slice(&prefix.ln_presh);
        self.ln_presf[..=m].copy_from_slice(&prefix.ln_presf);
        self.inv_dp_f[..m].copy_from_slice(&prefix.inv_dp_f);
        self.inv_dlnp_f[..m].copy_from_slice(&prefix.inv_dlnp_f);

        for k in m..nlev {
            self.ln_presh[k + 1] = self.ln_presh[k] + lnpr[k];
            self.ln_presf[k + 1] = presf[k].ln();
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
        if need_half_inv {
            self.inv_dp_h[..m].copy_from_slice(&prefix.inv_dp_h);
            self.inv_dlnp_h[..m].copy_from_slice(&prefix.inv_dlnp_h);
            for k in m..nlev {
                self.inv_dp_h[k] = 1.0 / (self.presh[k + 1] - self.presh[k]);
                self.inv_dlnp_h[k] = 1.0 / (self.ln_presh[k + 1] - self.ln_presh[k]);
            }
        }
    }

    /// Populate all full-level channels (`presf_ext`, `ln_presh`, `ln_presf`, `inv_dp_f`,
    /// `inv_dlnp_f`, plus optional half-level reciprocals) copying pure-pressure levels `0..n_pure_p`
    /// from [`HybridTopPrefix`] (bit-for-bit identical to [`Self::fill_from_pressures`], used by `APACHE`).
    pub(crate) fn fill_full_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        prefix: &HybridTopPrefix,
        need_half_inv: bool,
    ) {
        let nlev = self.nlev;
        let m = prefix.n_pure_p;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);

        if m > 0 {
            self.ln_presh[..=m].copy_from_slice(&prefix.ln_presh);
            self.ln_presf[..=m].copy_from_slice(&prefix.ln_presf);
            self.inv_dp_f[..m].copy_from_slice(&prefix.inv_dp_f);
            self.inv_dlnp_f[..m].copy_from_slice(&prefix.inv_dlnp_f);
        } else {
            self.ln_presh[0] = LN_TOP_FLOOR;
            self.ln_presf[0] = LN_TOP_FLOOR;
        }
        for k in m..nlev {
            self.ln_presh[k + 1] = presh[k + 1].ln();
            self.ln_presf[k + 1] = presf[k].ln();
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
        if need_half_inv {
            if m > 0 {
                self.inv_dp_h[..m].copy_from_slice(&prefix.inv_dp_h);
                self.inv_dlnp_h[..m].copy_from_slice(&prefix.inv_dlnp_h);
            }
            for k in m..nlev {
                self.inv_dp_h[k] = 1.0 / (self.presh[k + 1] - self.presh[k]);
                self.inv_dlnp_h[k] = 1.0 / (self.ln_presh[k + 1] - self.ln_presh[k]);
            }
        }
    }

    /// Populate only the active bottom suffix `k_src_start..nlev` of full-level tables using
    /// SIMD-friendly `fast_ln_f64` (used by `APACHE` System ESCALE over active PBL levels).
    pub(crate) fn fill_suffix_with_fast_ln(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        k_src_start: usize,
    ) {
        let nlev = self.nlev;
        if nlev == 0 {
            return;
        }
        let k0 = k_src_start.min(nlev - 1);
        self.presh[k0..=nlev].copy_from_slice(&presh[k0..=nlev]);
        if k0 == 0 {
            self.presf_ext[0] = 0.1;
            self.ln_presh[0] = LN_TOP_FLOOR;
            self.ln_presf[0] = LN_TOP_FLOOR;
        }
        for k in k0..nlev {
            self.presf_ext[k + 1] = presf[k];
            let ph = presh[k + 1];
            self.ln_presh[k + 1] = if ph <= TOPPRES {
                LN_TOP_FLOOR
            } else {
                fast_ln_f64(ph)
            };
            self.ln_presf[k + 1] = fast_ln_f64(presf[k]);
        }
        let inv_start = if k0 == 0 { 0 } else { k0 + 1 };
        for k in inv_start..nlev {
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
    }

    /// Populate ONLY linear-in-P full-level channel (`KSLCT = 2`: `presf_ext`, `inv_dp_f`) for
    /// `PPQ` and `PPVVEL` — ZERO `.ln()` calls per column, bit-for-bit identical.
    pub(crate) fn fill_linear_p_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        prefix: &HybridTopPrefix,
    ) {
        let nlev = self.nlev;
        let m = prefix.n_pure_p;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);
        if m > 0 {
            self.inv_dp_f[..m].copy_from_slice(&prefix.inv_dp_f);
        }
        for k in m..nlev {
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
        }
    }

    /// Populate ONLY `ln(P)` full-level channel (`KSLCT = 4`: `ln_presf`, `inv_dlnp_f`) for
    /// `PPUV` — skips all `presh.ln()`, `inv_dp_*`, and `inv_dlnp_h`, bit-for-bit identical.
    pub(crate) fn fill_ln_p_full_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        prefix: &HybridTopPrefix,
    ) {
        let nlev = self.nlev;
        let m = prefix.n_pure_p;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);
        if m > 0 {
            self.ln_presf[..=m].copy_from_slice(&prefix.ln_presf);
            self.inv_dlnp_f[..m].copy_from_slice(&prefix.inv_dlnp_f);
        } else {
            self.ln_presf[0] = LN_TOP_FLOOR;
        }
        for k in m..nlev {
            self.ln_presf[k + 1] = presf[k].ln();
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
    }

    /// Populate channels required by `PPT` (`presf_ext`, `ln_presh`, `ln_presf`, `inv_dp_f`),
    /// skipping unused `inv_dp_h`, `inv_dlnp_h`, `inv_dlnp_f`, bit-for-bit identical.
    pub(crate) fn fill_for_ppt_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        prefix: &HybridTopPrefix,
    ) {
        let nlev = self.nlev;
        let m = prefix.n_pure_p;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);
        if m > 0 {
            self.ln_presh[..=m].copy_from_slice(&prefix.ln_presh);
            self.ln_presf[..=m].copy_from_slice(&prefix.ln_presf);
            self.inv_dp_f[..m].copy_from_slice(&prefix.inv_dp_f);
        } else {
            self.ln_presh[0] = LN_TOP_FLOOR;
            self.ln_presf[0] = LN_TOP_FLOOR;
        }
        for k in m..nlev {
            self.ln_presh[k + 1] = presh[k + 1].ln();
            self.ln_presf[k + 1] = presf[k].ln();
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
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
    for (jlev, &ph) in presh.iter().enumerate().take(nlev + 1).skip(1) {
        if ph > target_p {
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
/// Exact hydrostatically continuous ICAO standard-atmosphere layer boundary pressures [Pa]
/// computed from sea-level `P0 = 101325.0 Pa` with `YOMCST::{RD, RG}` (matching OpenIFS `susta.F90`).
/// Ensures `dT = 0` and `dz = 0` to `< 1e-11 m` across all 8 layer interfaces in `PPGEOP`.
const PPSTA_ICAO_ZP: [f64; 9] = [
    101_325.0,
    22_632.844_165_641_865,
    5_475.256_102_080_422,
    868.113_707_312_701_5,
    110.923_695_072_636_96,
    66.950_146_165_112_63,
    3.957_344_124_992_901_3,
    0.373_491_037_467_006_07,
    0.145_787_681_017_248_7,
];
const PPSTA_ZDTDZ: [f64; 9] = [
    RDTDZ1, RDTDZ2, RDTDZ3, RDTDZ4, RDTDZ5, RDTDZ6, RDTDZ7, RDTDZ8, RDTDZ9,
];

#[inline]
fn ppsta_eval_table_with_tc<C: ThermoConstSource>(
    p: f64,
    lnp: f64,
    zp: &[f64; 9],
    tc: C,
) -> (f64, f64) {
    let ipr = if p >= zp[1] {
        0
    } else if p >= zp[2] {
        1
    } else if p >= zp[3] {
        2
    } else if p >= zp[4] {
        3
    } else if p >= zp[5] {
        4
    } else if p >= zp[6] {
        5
    } else if p >= zp[7] {
        6
    } else if p >= zp[8] {
        7
    } else {
        8
    };

    let rg = tc.g();
    let zrog = tc.rd() / rg;
    let dtdz = PPSTA_ZDTDZ[ipr];
    let (zstz, pstt) = if dtdz != 0.0 {
        let zstz =
            PPSTA_ZZ[ipr] + (PPSTA_ZT[ipr] / dtdz) * ((p / zp[ipr]).powf(-dtdz * zrog) - 1.0);
        let pstt = PPSTA_ZT[ipr] + dtdz * (zstz - PPSTA_ZZ[ipr]);
        (zstz, pstt)
    } else {
        let zstz = PPSTA_ZZ[ipr] - PPSTA_ZT[ipr] * zrog * (lnp - zp[ipr].ln());
        (zstz, PPSTA_ZT[ipr])
    };
    (pstt, zstz * rg)
}

/// Evaluate OpenIFS standard atmosphere `(temperature [K], geopotential [m2 s-2])`
/// at pressure `p` and `lnp = ln(p)` (`ppsta.F90` with legacy `VP00` table for `PPT` parity).
#[inline]
pub(crate) fn ppsta_point(p: f64, lnp: f64) -> (f64, f64) {
    ppsta_eval_table_with_tc(p, lnp, &PPSTA_ZP, DefaultThermo)
}

#[inline]
pub(crate) fn ppsta_point_with_tc<C: ThermoConstSource>(p: f64, lnp: f64, tc: C) -> (f64, f64) {
    ppsta_eval_table_with_tc(p, lnp, &PPSTA_ZP, tc)
}

/// Evaluate hydrostatically continuous ICAO standard atmosphere (`susta.F90`, `P0 = 101325 Pa`)
/// for `PPGEOP` departure integration (zero tropopause height discontinuity).
#[inline]
#[allow(dead_code)]
pub(crate) fn ppsta_icao_point(p: f64, lnp: f64) -> (f64, f64) {
    ppsta_eval_table_with_tc(p, lnp, &PPSTA_ICAO_ZP, DefaultThermo)
}

#[inline]
pub(crate) fn ppsta_icao_point_with_tc<C: ThermoConstSource>(
    p: f64,
    lnp: f64,
    tc: C,
) -> (f64, f64) {
    ppsta_eval_table_with_tc(p, lnp, &PPSTA_ICAO_ZP, tc)
}

/// Standard-atmosphere temperature profile helper (`PPSTA`, returning `PSTT` [K]).
pub fn ppsta(pressures: &[f64]) -> Result<Vec<f64>> {
    let (temps, _) = ppsta_full(pressures)?;
    Ok(temps)
}

/// Standard-atmosphere temperature profile helper with custom [`ThermodynamicConstants`].
pub fn ppsta_with_constants(
    pressures: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    let (temps, _) = ppsta_full_with_constants(pressures, constants)?;
    Ok(temps)
}

/// Standard-atmosphere temperature (`PSTT` [K]) and geopotential (`PSTFI` [m2 s-2]) (`PPSTA`).
pub fn ppsta_full(pressures: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    ppsta_full_impl(pressures, DefaultThermo)
}

/// Standard-atmosphere temperature and geopotential with custom [`ThermodynamicConstants`].
pub fn ppsta_full_with_constants(
    pressures: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if constants.is_default() {
        ppsta_full_impl(pressures, DefaultThermo)
    } else {
        ppsta_full_impl(pressures, constants.into_custom()?)
    }
}

fn ppsta_full_impl<C: ThermoConstSource>(pressures: &[f64], tc: C) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut temps = vec![0.0_f64; pressures.len()];
    let mut geops = vec![0.0_f64; pressures.len()];
    for (i, &p) in pressures.iter().enumerate() {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ppsta: pressure must be positive and finite, got {p}"
            )));
        }
        let (t, phi) = ppsta_point_with_tc(p, p.ln(), tc);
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
        *pzpp = f2 + (f2 - f1) * (prpresc - x2) * (prpresc - x3) / zden1
            - (f2 - f3) * (prpresc - x1) * (prpresc - x2) / zden2;
    }
}

#[inline]
fn ppq_eval_point(
    tables: &PpColTables,
    b: PpBracketPoint,
    p: f64,
    zs: f64,
    zqf_buf: &[f64],
) -> f64 {
    if b.ldbelo {
        zs
    } else {
        ppintp_point(tables, b, 2, p, zqf_buf)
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
        out[lev] = ppq_eval_point(tables, b, p, zs, zqf_buf);
    }
}

/// Active-level `PPQ` blending `q_out[lev] = w * q_out[lev] + (1 - w) * escale` where `w < 1.0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppq_col_blend_masked(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    zwalfaf: &[f64],
    k_src_start: usize,
    pqf: &[f64],
    q_out: &mut [f64],
    zqf_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    let k0 = k_src_start.min(nlev - 1);
    if k0 == 0 {
        zqf_buf[0] = pqf[0];
    }
    zqf_buf[k0 + 1..=nlev].copy_from_slice(&pqf[k0..nlev]);
    let zs = pqf[nlev - 1];
    for lev in 0..target_p.len() {
        let w = zwalfaf[lev];
        if w < 1.0 {
            let v = ppq_eval_point(tables, brackets[lev], target_p[lev], zs, zqf_buf);
            q_out[lev] = w * q_out[lev] + (1.0 - w) * v;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ppuv_eval_point(
    tables: &PpColTables,
    b: PpBracketPoint,
    lnp: f64,
    u_bot: f64,
    v_bot: f64,
    zuf_buf: &[f64],
    zvf_buf: &[f64],
    do_itpq: bool,
) -> (f64, f64) {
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
    if do_itpq {
        ppitpq_point(tables, 4, lnp, zuf_buf, &mut u_val);
        ppitpq_point(tables, 4, lnp, zvf_buf, &mut v_val);
    }
    (u_val, v_val)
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
        let (u_val, v_val) = ppuv_eval_point(tables, b, lnp, u_bot, v_bot, zuf_buf, zvf_buf, true);
        u_out[lev] = u_val;
        v_out[lev] = v_val;
    }
}

/// Active-level `PPUV` blending `u_out/v_out` where `zwalfaf[lev] < 1.0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppuv_col_blend_masked(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_lnp: &[f64],
    zwalfaf: &[f64],
    k_src_start: usize,
    puf: &[f64],
    pvf: &[f64],
    u_out: &mut [f64],
    v_out: &mut [f64],
    zuf_buf: &mut [f64],
    zvf_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    let k0 = k_src_start.min(nlev - 1);
    zuf_buf[k0 + 1..=nlev].copy_from_slice(&puf[k0..nlev]);
    zvf_buf[k0 + 1..=nlev].copy_from_slice(&pvf[k0..nlev]);
    let do_itpq = k0 == 0;
    if do_itpq {
        if nlev == 1 {
            zuf_buf[0] = puf[0];
            zvf_buf[0] = pvf[0];
        } else {
            let factor = tables.prxp(2, 4) * tables.prxpd(1, 4);
            zuf_buf[0] = puf[1] + factor * (puf[0] - puf[1]);
            zvf_buf[0] = pvf[1] + factor * (pvf[0] - pvf[1]);
        }
    }
    let u_bot = puf[nlev - 1];
    let v_bot = pvf[nlev - 1];
    for lev in 0..target_lnp.len() {
        let w = zwalfaf[lev];
        if w < 1.0 {
            let (u_val, v_val) = ppuv_eval_point(
                tables,
                brackets[lev],
                target_lnp[lev],
                u_bot,
                v_bot,
                zuf_buf,
                zvf_buf,
                do_itpq,
            );
            u_out[lev] = w * u_out[lev] + (1.0 - w) * u_val;
            v_out[lev] = w * v_out[lev] + (1.0 - w) * v_val;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ppt_eval_point_with_tc<C: ThermoConstSource>(
    tables: &PpColTables,
    b: PpBracketPoint,
    p: f64,
    lnp: f64,
    ldextr: bool,
    zalpha: f64,
    ptstar: f64,
    ptf_bot: f64,
    ln_psurf: f64,
    ln_pbot: f64,
    ztf_buf: &[f64],
    zr0_buf: &[f64],
    tc: C,
) -> f64 {
    if !b.ldbelo {
        let (st_t_target, _) = ppsta_point_with_tc(p, lnp, tc);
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
        st_t_target * tc.rd() / zrp + ztf_buf[ibl] + quad_term
    } else if !b.ldbels {
        let zxx = (ln_psurf - lnp) / (ln_psurf - ln_pbot);
        ptstar + zxx * (ptf_bot - ptstar)
    } else if ldextr {
        let zalp = zalpha * (lnp - ln_psurf);
        ptstar * (1.0 + (1.0 + (0.5 + zalp / 6.0) * zalp) * zalp)
    } else {
        ptf_bot
    }
}

/// Single-column `PPT` (`ppt.F90`, `LOLDPP = false`, `LNOTS_T = false`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppt_col_with_tc<C: ThermoConstSource>(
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
    tc: C,
) {
    let rd = tc.rd();
    let rg = tc.g();
    let nlev = tables.nlev;
    for k in 1..=nlev {
        let (st_t, _) = ppsta_point_with_tc(tables.presf_ext[k], tables.ln_presf[k], tc);
        ztf_buf[k] = ptf[k - 1] - st_t * rd / pr0[k - 1];
        zr0_buf[k] = pr0[k - 1];
    }
    ztf_buf[0] = ztf_buf[1];
    zr0_buf[0] = zr0_buf[1];

    // Below-surface extrapolation coefficient (ppt.F90 lines 292-301)
    let zalpha = if ldextr {
        let ztxx = 298.0;
        let zfi2000 = 2000.0 * rg;
        let zfi2500 = 2500.0 * rg;
        let zusdfi = 1.0 / (zfi2500 - zfi2000);
        let zalpc = -RDTDZ1 * rd / rg;
        let zxxx = rd * ((porog - zfi2000) * zusdfi).clamp(0.0, 1.0);
        (zalpc + zxxx * (ztxx - pt0).min(0.0) / porog.max(zfi2000)).max(0.0)
    } else {
        0.0
    };

    let ln_psurf = tables.ln_presh[nlev];
    let ln_pbot = tables.ln_presf[nlev];
    let ptf_bot = ptf[nlev - 1];

    for (lev, (&b, (&p, &lnp))) in brackets
        .iter()
        .zip(target_p.iter().zip(target_lnp.iter()))
        .enumerate()
    {
        out[lev] = ppt_eval_point_with_tc(
            tables, b, p, lnp, ldextr, zalpha, ptstar, ptf_bot, ln_psurf, ln_pbot, ztf_buf,
            zr0_buf, tc,
        );
    }
}

#[allow(clippy::too_many_arguments, dead_code)]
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
    ppt_col_with_tc(
        tables,
        brackets,
        target_p,
        target_lnp,
        ldextr,
        porog,
        ptstar,
        pt0,
        pr0,
        ptf,
        out,
        ztf_buf,
        zr0_buf,
        DefaultThermo,
    );
}

/// Active-level `PPT` evaluating `ppsta_point` only on `k_src_start..nlev` and blending into `t_out` where `w < 1.0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppt_col_blend_masked_with_tc<C: ThermoConstSource>(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    zwalfaf: &[f64],
    k_src_start: usize,
    any_non_below: bool,
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    pr0: &[f64],
    ptf: &[f64],
    t_out: &mut [f64],
    ztf_buf: &mut [f64],
    zr0_buf: &mut [f64],
    tc: C,
) {
    let rd = tc.rd();
    let rg = tc.g();
    let nlev = tables.nlev;
    let k0 = k_src_start.min(nlev - 1);
    if any_non_below {
        for k in (k0 + 1)..=nlev {
            let (st_t, _) = ppsta_point_with_tc(tables.presf_ext[k], tables.ln_presf[k], tc);
            ztf_buf[k] = ptf[k - 1] - st_t * rd / pr0[k - 1];
            zr0_buf[k] = pr0[k - 1];
        }
        if k0 == 0 {
            ztf_buf[0] = ztf_buf[1];
            zr0_buf[0] = zr0_buf[1];
        }
    }

    let zalpha = if ldextr {
        let ztxx = 298.0;
        let zfi2000 = 2000.0 * rg;
        let zfi2500 = 2500.0 * rg;
        let zusdfi = 1.0 / (zfi2500 - zfi2000);
        let zalpc = -RDTDZ1 * rd / rg;
        let zxxx = rd * ((porog - zfi2000) * zusdfi).clamp(0.0, 1.0);
        (zalpc + zxxx * (ztxx - pt0).min(0.0) / porog.max(zfi2000)).max(0.0)
    } else {
        0.0
    };

    let ln_psurf = tables.ln_presh[nlev];
    let ln_pbot = tables.ln_presf[nlev];
    let ptf_bot = ptf[nlev - 1];

    for lev in 0..target_p.len() {
        let w = zwalfaf[lev];
        if w < 1.0 {
            let val = ppt_eval_point_with_tc(
                tables,
                brackets[lev],
                target_p[lev],
                target_lnp[lev],
                ldextr,
                zalpha,
                ptstar,
                ptf_bot,
                ln_psurf,
                ln_pbot,
                ztf_buf,
                zr0_buf,
                tc,
            );
            t_out[lev] = w * t_out[lev] + (1.0 - w) * val;
        }
    }
}

#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn ppt_col_blend_masked(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    zwalfaf: &[f64],
    k_src_start: usize,
    any_non_below: bool,
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    pr0: &[f64],
    ptf: &[f64],
    t_out: &mut [f64],
    ztf_buf: &mut [f64],
    zr0_buf: &mut [f64],
) {
    ppt_col_blend_masked_with_tc(
        tables,
        brackets,
        target_p,
        target_lnp,
        zwalfaf,
        k_src_start,
        any_non_below,
        ldextr,
        porog,
        ptstar,
        pt0,
        pr0,
        ptf,
        t_out,
        ztf_buf,
        zr0_buf,
        DefaultThermo,
    );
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
pub(crate) fn pppmer_point_with_tc<C: ThermoConstSource>(
    prpress: f64,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    ldqnh: bool,
    tc: C,
) -> f64 {
    let rd = tc.rd();
    let rg = tc.g();
    let ztx = 290.5;
    let zty = 255.0;
    let zdtdzsg = -RDTDZ1 / rg;

    let (ztstar, zalpha) = if ldqnh {
        let zt0 = 288.15;
        let zts = zt0 + (-zdtdzsg) * porog;
        let zorog = fortran_sign(porog.abs().max(1.0), porog);
        (zts, rd * (zt0 - zts) / zorog)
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
        (zts, rd * (zt0 - zts) / zorog)
    };

    if porog.abs() >= 0.001 {
        let zx = porog / (rd * ztstar);
        let zy = zalpha * zx;
        let zy2 = zy * zy;
        prpress * (zx * (1.0 - 0.5 * zy + (1.0 / 3.0) * zy2)).exp()
    } else {
        prpress
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) fn pppmer_point(prpress: f64, porog: f64, ptstar: f64, pt0: f64, ldqnh: bool) -> f64 {
    pppmer_point_with_tc(prpress, porog, ptstar, pt0, ldqnh, DefaultThermo)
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
    ppt_impl(state, brackets, temperature, target_pressures, DefaultThermo)
}

/// Temperature vertical interpolation (`PPT`) with custom [`ThermodynamicConstants`].
pub fn ppt_with_constants(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    if constants.is_default() {
        ppt_impl(state, brackets, temperature, target_pressures, DefaultThermo)
    } else {
        ppt_impl(
            state,
            brackets,
            temperature,
            target_pressures,
            constants.into_custom()?,
        )
    }
}

fn ppt_impl<C: ThermoConstSource>(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
    tc: C,
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, temperature, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let pr0 = vec![tc.rd(); nlev];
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
        ppt_col_with_tc(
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
            tc,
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

/// Single-column OpenIFS CY49R1 `PP2DINT` (`pp2dint.F90:129-149`): linear interpolation with
/// linear upward extrapolation above the top full model level (`IBL = MAX(2, KLEVB)`) and
/// constant bottom full-level clamp below the lowest full level (`LDBELO`).
///
/// Operates directly on typed column slices with zero intermediate `col_vals`/`col_out` copies.
/// `slct == 2` interpolates linearly in `P`; `slct == 4` interpolates linearly in `ln(P)`.
#[inline]
pub(crate) fn pp2dint_col<T: FullposFloat>(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_coord: &[f64],
    v_slice: &[T],
    slct: usize,
    out: &mut [T],
) {
    let nlev = tables.nlev;
    let bot = v_slice[nlev - 1];
    for (lev, (&b, &coord)) in brackets.iter().zip(target_coord.iter()).enumerate() {
        if b.ldbelo {
            out[lev] = bot;
        } else {
            let ibl = b.klevb_full.max(2);
            let iab = ibl - 1;
            let f_bl = v_slice[ibl - 1].to_f64();
            let f_ab = v_slice[iab - 1].to_f64();
            let df = f_bl - f_ab;
            let dx = coord - tables.prxp(ibl, slct);
            let val = if df == 0.0 || dx == 0.0 {
                f_bl
            } else {
                f_bl + df * dx * tables.prxpd(iab, slct)
            };
            out[lev] = T::from_f64(val);
        }
    }
}

/// 256-column tiled Rayon OpenIFS CY49R1 `PP2DINT` interpolation of `values` `(ncol, nlev)` to
/// 1D constant pressure `levels` [Pa] (`log_pressure = false` -> linear in `P`, `true` -> linear in `ln(P)`).
///
/// Linearly extrapolates above the top model full level and clamps to the lowest model full level
/// below surface (`pp2dint.F90`), with zero per-column heap allocation and native `f32`/`f64` support.
#[allow(clippy::too_many_arguments)]
pub fn pressure_pp2dint<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    log_pressure: bool,
) -> Result<Vec<T>> {
    let nout = levels.len();
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "pressure_pp2dint requires at least 2 model levels, got {nlev}"
        )));
    }
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    for &p in levels {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "pressure_pp2dint: level pressure must be positive and finite, got {p}"
            )));
        }
    }

    let slct = if log_pressure { 4 } else { 2 };
    let lnp_levels: Vec<f64> = if log_pressure {
        levels.iter().map(|&p| p.ln()).collect()
    } else {
        Vec::new()
    };
    let target_coord: &[f64] = if log_pressure { &lnp_levels } else { levels };
    let prefix = HybridTopPrefix::build_pp(ak, bk);

    let mut out = vec![T::ZERO; ncol * nout];
    let make_scratch = || {
        (
            vec![0.0_f64; nlev + 1],
            vec![0.0_f64; nlev],
            PpColTables::new(nlev),
            Vec::with_capacity(nout),
        )
    };
    let run_tile = |(presh, presf, tables, brackets): &mut (
        Vec<f64>,
        Vec<f64>,
        PpColTables,
        Vec<PpBracketPoint>,
    ),
                    col_start: usize,
                    out_chunk: &mut [T]| {
        let tile_cols = out_chunk.len() / nout;
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, presh, presf);
            if log_pressure {
                tables.fill_ln_p_full_with_prefix(presh, presf, &prefix);
            } else {
                tables.fill_linear_p_with_prefix(presh, presf, &prefix);
            }
            brackets.clear();
            for &p in levels {
                brackets.push(ppflev_point(presh, presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            pp2dint_col(tables, brackets, target_coord, v_slice, slct, dst);
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        out.par_chunks_mut(VERTICAL_TILE_COLS * nout)
            .enumerate()
            .for_each_init(make_scratch, |scratch, (tile_idx, chunk)| {
                run_tile(scratch, tile_idx * VERTICAL_TILE_COLS, chunk)
            });
    } else {
        let mut scratch = make_scratch();
        run_tile(&mut scratch, 0, &mut out);
    }
    Ok(out)
}

/// 256-column tiled Rayon OpenIFS CY49R1 `PP2DINT` interpolation of `values` `(ncol, nlev)` to
/// per-column target pressures `(ncol, nout)` [Pa] (`log_pressure = false` -> linear in `P`,
/// `true` -> linear in `ln(P)`), with zero per-column heap allocation and native `f32`/`f64` support.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_pp2dint<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    log_pressure: bool,
) -> Result<Vec<T>> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "column_pressure_pp2dint requires at least 2 model levels, got {nlev}"
        )));
    }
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
                "column_pressure_pp2dint: target pressure must be positive and finite, got {p}"
            )));
        }
    }

    let slct = if log_pressure { 4 } else { 2 };
    let prefix = HybridTopPrefix::build_pp(ak, bk);

    let mut out = vec![T::ZERO; ncol * nout];
    let make_scratch = || {
        (
            vec![0.0_f64; nlev + 1],
            vec![0.0_f64; nlev],
            PpColTables::new(nlev),
            Vec::with_capacity(nout),
            if log_pressure {
                vec![0.0_f64; nout]
            } else {
                Vec::new()
            },
        )
    };
    let run_tile = |(presh, presf, tables, brackets, lnp_col): &mut (
        Vec<f64>,
        Vec<f64>,
        PpColTables,
        Vec<PpBracketPoint>,
        Vec<f64>,
    ),
                    col_start: usize,
                    out_chunk: &mut [T]| {
        let tile_cols = out_chunk.len() / nout;
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, presh, presf);
            if log_pressure {
                tables.fill_ln_p_full_with_prefix(presh, presf, &prefix);
            } else {
                tables.fill_linear_p_with_prefix(presh, presf, &prefix);
            }
            let t_slice = &targets[j * nout..(j + 1) * nout];
            brackets.clear();
            let coord_slice: &[f64] = if log_pressure {
                for (k, &p) in t_slice.iter().enumerate() {
                    lnp_col[k] = fast_ln_f64(p);
                    brackets.push(ppflev_point(presh, presf, p));
                }
                lnp_col.as_slice()
            } else {
                for &p in t_slice {
                    brackets.push(ppflev_point(presh, presf, p));
                }
                t_slice
            };
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            pp2dint_col(tables, brackets, coord_slice, v_slice, slct, dst);
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        out.par_chunks_mut(VERTICAL_TILE_COLS * nout)
            .enumerate()
            .for_each_init(make_scratch, |scratch, (tile_idx, chunk)| {
                run_tile(scratch, tile_idx * VERTICAL_TILE_COLS, chunk)
            });
    } else {
        let mut scratch = make_scratch();
        run_tile(&mut scratch, 0, &mut out);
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

        // Compute temperature departures from continuous ICAO standard atmosphere.
        for k in 0..nlev {
            let (st_t, _) = ppsta_icao_point(pf[k], tables.ln_presf[k + 1]);
            zsttf[k + 1] = tcol[k] - st_t;
        }
        gpgeo_col(
            &zsttf[1..=nlev],
            &r0,
            &lnpr,
            &alph,
            0.0,
            &mut zfldh,
            &mut zfldf,
        );
        for v in zsttf.iter_mut().take(nlev + 1).skip(1) {
            *v *= RD;
        }
        zsttf[0] = zsttf[1];

        let (_, zstzh) = ppsta_icao_point(ph[nlev], tables.ln_presh[nlev]);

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
                let (_, zstzp) = ppsta_icao_point(p, lnp);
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

pub(crate) fn validate_batch_common(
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

    let prefix = HybridTopPrefix::build_pp(ak, bk);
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
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_linear_p_with_prefix(&presh, &presf, &prefix);
            brackets.clear();
            for &p in levels {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            ppq_col(
                &tables,
                &brackets,
                levels,
                &col_vals,
                &mut col_out,
                &mut zqf_buf,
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
    pressure_ppt_impl(values, ncol, nlev, ak, bk, ps, levels, DefaultThermo)
}

/// Interpolate temperature `(ncol, nlev)` to 1D constant pressure levels using `PPT` with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppt_with_constants<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    if constants.is_default() {
        pressure_ppt_impl(values, ncol, nlev, ak, bk, ps, levels, DefaultThermo)
    } else {
        pressure_ppt_impl(
            values,
            ncol,
            nlev,
            ak,
            bk,
            ps,
            levels,
            constants.into_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn pressure_ppt_impl<T: FullposFloat, C: ThermoConstSource>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    tc: C,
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

    let prefix = HybridTopPrefix::build_pp(ak, bk);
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
        let pr0 = vec![tc.rd(); nlev];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_for_ppt_with_prefix(&presh, &presf, &prefix);
            brackets.clear();
            for &p in levels {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            let tstar = col_vals[nlev - 1];
            ppt_col_with_tc(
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
                tc,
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

    let prefix = HybridTopPrefix::build_pp(ak, bk);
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
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_ln_p_full_with_prefix(&presh, &presf, &prefix);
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

    let prefix = HybridTopPrefix::build_pp(ak, bk);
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
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_linear_p_with_prefix(&presh, &presf, &prefix);
            let t_slice = &targets[j * nout..(j + 1) * nout];
            brackets.clear();
            for &p in t_slice {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            ppq_col(
                &tables,
                &brackets,
                t_slice,
                &col_vals,
                &mut col_out,
                &mut zqf_buf,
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
    column_pressure_ppt_impl(values, ncol, nlev, nout, ak, bk, ps, targets, DefaultThermo)
}

/// Interpolate temperature `(ncol, nlev)` to 2D per-column target pressures `(ncol, nout)` using
/// `PPT` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppt_with_constants<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    if constants.is_default() {
        column_pressure_ppt_impl(values, ncol, nlev, nout, ak, bk, ps, targets, DefaultThermo)
    } else {
        column_pressure_ppt_impl(
            values,
            ncol,
            nlev,
            nout,
            ak,
            bk,
            ps,
            targets,
            constants.into_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn column_pressure_ppt_impl<T: FullposFloat, C: ThermoConstSource>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    tc: C,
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
    let prefix = HybridTopPrefix::build_pp(ak, bk);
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
        let pr0 = vec![tc.rd(); nlev];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_for_ppt_with_prefix(&presh, &presf, &prefix);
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
            ppt_col_with_tc(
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
                tc,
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

    let prefix = HybridTopPrefix::build_pp(ak, bk);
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
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_ln_p_full_with_prefix(&presh, &presf, &prefix);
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
        let p =
            0.5 * (target_ak[k] + target_bk[k] * ps_j + target_ak[k + 1] + target_bk[k + 1] * ps_j);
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
                * (target_ak[k] + target_bk[k] * ps_j + target_ak[k + 1] + target_bk[k + 1] * ps_j);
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

    let prefix = HybridTopPrefix::build_pp(ak, bk);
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
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_linear_p_with_prefix(&presh, &presf, &prefix);
            brackets.clear();
            for &p in &target_p {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let v_slice = &values[j * nlev..(j + 1) * nlev];
            for k in 0..nlev {
                col_vals[k] = v_slice[k].to_f64();
            }
            ppq_col(
                &tables,
                &brackets,
                &target_p,
                &col_vals,
                &mut col_out,
                &mut zqf_buf,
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
    hybrid_pressure_ppt_impl(
        values,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        target_ak,
        target_bk,
        DefaultThermo,
    )
}

/// Interpolate temperature `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` using
/// `PPT` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppt_with_constants<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    if constants.is_default() {
        hybrid_pressure_ppt_impl(
            values,
            ncol,
            nlev,
            ak,
            bk,
            ps,
            target_ak,
            target_bk,
            DefaultThermo,
        )
    } else {
        hybrid_pressure_ppt_impl(
            values,
            ncol,
            nlev,
            ak,
            bk,
            ps,
            target_ak,
            target_bk,
            constants.into_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn hybrid_pressure_ppt_impl<T: FullposFloat, C: ThermoConstSource>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
    tc: C,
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

    let prefix = HybridTopPrefix::build_pp(ak, bk);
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
        let pr0 = vec![tc.rd(); nlev];

        for local_j in 0..chunk_cols {
            let j = col_start + local_j;
            fill_hybrid_target_pressures_col(ps[j], target_ak, target_bk, &mut target_p, j)?;
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_for_ppt_with_prefix(&presh, &presf, &prefix);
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
            ppt_col_with_tc(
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
                tc,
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

    let prefix = HybridTopPrefix::build_pp(ak, bk);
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
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_ln_p_full_with_prefix(&presh, &presf, &prefix);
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
            .try_for_each(|(chunk_idx, (uc, vc))| run_chunk(chunk_idx * cols_per_chunk, uc, vc))?;
    } else {
        run_chunk(0, &mut u_out, &mut v_out)?;
    }

    Ok((u_out, v_out))
}

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 POS Classic Diagnostics: `CTSTAR`, `PPGEOP` tiled batch, `PPPMER` tiled batch
// ---------------------------------------------------------------------------

/// Compute OpenIFS CY49R1 surface extrapolation temperature `PTSTAR` and standard sea-level
/// temperature `PT0` from the lowest model level (`ctstar.F90:93-98`).
#[inline]
pub(crate) fn ctstar_point_with_tc<C: ThermoConstSource>(
    t_bot: f64,
    pres_surf: f64,
    pres_bot: f64,
    orog: f64,
    tc: C,
) -> (f64, f64) {
    let zdtdzsg = -RDTDZ1 / tc.g();
    let zalpha = zdtdzsg * tc.rd();
    let ptstar = t_bot * (1.0 + zalpha * (pres_surf / pres_bot - 1.0));
    let pt0 = ptstar + zdtdzsg * orog;
    (ptstar, pt0)
}

#[inline]
pub fn ctstar_point(t_bot: f64, pres_surf: f64, pres_bot: f64, orog: f64) -> (f64, f64) {
    ctstar_point_with_tc(t_bot, pres_surf, pres_bot, orog, DefaultThermo)
}

#[inline]
pub fn ctstar_point_with_constants(
    t_bot: f64,
    pres_surf: f64,
    pres_bot: f64,
    orog: f64,
    constants: &ThermodynamicConstants,
) -> Result<(f64, f64)> {
    if constants.is_default() {
        Ok(ctstar_point_with_tc(t_bot, pres_surf, pres_bot, orog, DefaultThermo))
    } else {
        Ok(ctstar_point_with_tc(
            t_bot,
            pres_surf,
            pres_bot,
            orog,
            constants.into_custom()?,
        ))
    }
}

/// Zero-allocation single-column OpenIFS CY49R1 `PPGEOP` (`ppgeop.F90`, `LOLDPP = false`, `LDEXTR = true`).
#[allow(clippy::too_many_arguments)]
fn ppgeop_col_with_tc<C: ThermoConstSource>(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    orog: f64,
    ptstar: f64,
    pr0: &[f64],
    lnpr: &[f64],
    alph: &[f64],
    ptf: &[f64],
    out: &mut [f64],
    zt_dep: &mut [f64],
    zfldh: &mut [f64],
    zfldf: &mut [f64],
    zsttf: &mut [f64],
    tc: C,
) {
    let rd = tc.rd();
    let rg = tc.g();
    let nlev = tables.nlev;
    // 1.1 Moist temperature departures from continuous ICAO standard atmosphere (ppgeop.F90:179-184)
    for k in 0..nlev {
        let (st_t, _) = ppsta_icao_point_with_tc(tables.presf_ext[k + 1], tables.ln_presf[k + 1], tc);
        zt_dep[k] = ptf[k] - st_t * rd / pr0[k];
    }
    // Hydrostatic integration of geopotential departure from surface ZFLDH(KFLEV) = 0 (ppgeop.F90:186-191)
    gpgeo_col(zt_dep, pr0, lnpr, alph, 0.0, zfldh, zfldf);
    for k in 1..=nlev {
        zsttf[k] = zt_dep[k - 1] * pr0[k - 1];
    }
    zsttf[0] = zsttf[1];

    // 1.5 ICAO surface geopotential (ppgeop.F90:292-293)
    let (_, zstzh) = ppsta_icao_point_with_tc(tables.presh[nlev], tables.ln_presh[nlev], tc);

    // 1.6 Downward extrapolation coefficients (ppgeop.F90:306-327)
    let ztx = 290.5;
    let zty = 255.0;
    let zdtdzsg = -RDTDZ1 / rg;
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
    let zalpha = rd * (zt0 - ztstar) / zorog;

    let ln_psurf = tables.ln_presh[nlev];
    let ln_pbot = tables.ln_presf[nlev];

    for (lev, (&b, (&p, &lnp))) in brackets
        .iter()
        .zip(target_p.iter().zip(target_lnp.iter()))
        .enumerate()
    {
        if b.ldbels {
            let zlnprt = lnp - ln_psurf;
            let zalflpr = zalpha * zlnprt;
            out[lev] = orog - rd * ztstar * zlnprt * (1.0 + zalflpr * (0.5 + zalflpr / 6.0));
        } else {
            let dep = if !b.ldbelo {
                let ibl = b.klevb_full;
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
                let zxx = (ln_psurf - lnp) / (ln_psurf - ln_pbot);
                zxx * zfldf[nlev - 1]
            };
            let (_, zstzp) = ppsta_icao_point_with_tc(p, lnp, tc);
            out[lev] = orog - zstzh + zstzp + dep;
        }
    }
}

/// Shared cache-resident 256-column tiled `PPGEOP` engine for constant or per-column target pressures.
#[allow(clippy::too_many_arguments)]
fn ppgeop_tiled_impl<T: FullposFloat, C: ThermoConstSource>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: &[f64],
    targets_are_1d: bool,
    return_height: bool,
    tc: C,
) -> Result<Vec<T>> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    let total_in = ncol * nlev;
    if temperature.len() != total_in {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total_in} ({ncol}x{nlev})"),
            temperature.len().to_string(),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total_in {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total_in} ({ncol}x{nlev})"),
                q.len().to_string(),
            ));
        }
    }
    if orography_geopotential.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("orography_geopotential length {ncol}"),
            orography_geopotential.len().to_string(),
        ));
    }
    let expected_tgt = if targets_are_1d { nout } else { ncol * nout };
    if targets.len() != expected_tgt {
        return Err(FullposError::dim_mismatch(
            format!("targets length {expected_tgt}"),
            targets.len().to_string(),
        ));
    }
    for (j, (&p_s, &orog)) in ps.iter().zip(orography_geopotential.iter()).enumerate() {
        if !p_s.is_finite() || p_s <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ppgeop: surface pressure must be positive and finite at col {j}, got {p_s}"
            )));
        }
        if !orog.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "ppgeop: orography_geopotential must be finite at col {j}, got {orog}"
            )));
        }
    }
    for &p in targets {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ppgeop: target pressure must be positive and finite, got {p}"
            )));
        }
    }

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    let has_zero_top = ps.iter().any(|&p_s| ak[0] + bk[0] * p_s <= TOPPRES);
    let prefix = HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top, true)?;
    let lnp_1d: Vec<f64> = if targets_are_1d {
        targets.iter().map(|&p| p.ln()).collect()
    } else {
        Vec::new()
    };
    let rd = tc.rd();
    let inv_rg = if return_height { 1.0 / tc.g() } else { 1.0 };

    let mut out = vec![T::ZERO; ncol * nout];
    let run_tile = |col_start: usize, out_chunk: &mut [T]| -> Result<()> {
        let tile_cols = out_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut delp = vec![0.0_f64; nlev];
        let mut rdelp = vec![0.0_f64; nlev];
        let mut lnpr = vec![0.0_f64; nlev];
        let mut alph = vec![0.0_f64; nlev];
        let mut rtgr = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);

        let mut t_col = vec![0.0_f64; nlev];
        let mut pr0 = vec![rd; nlev];
        let mut zt_dep = vec![0.0_f64; nlev];
        let mut zfldh = vec![0.0_f64; nlev + 1];
        let mut zfldf = vec![0.0_f64; nlev];
        let mut zsttf = vec![0.0_f64; nlev + 1];

        let mut brackets = Vec::with_capacity(nout);
        let mut lnp_col = if targets_are_1d {
            Vec::new()
        } else {
            vec![0.0_f64; nout]
        };
        let mut col_out = vec![0.0_f64; nout];

        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let ps_j = ps[j];
            let orog_j = orography_geopotential[j];

            gphpre_col_with_prefix(
                ak,
                bk,
                &vdelb,
                &vc,
                ps_j,
                has_zero_top,
                true,
                &prefix,
                &mut presh,
                &mut presf,
                &mut delp,
                &mut rdelp,
                &mut lnpr,
                &mut alph,
                &mut rtgr,
            )?;
            tables.fill_from_gphpre_with_prefix(&presh, &presf, &lnpr, &prefix, false);

            let base = j * nlev;
            for k in 0..nlev {
                t_col[k] = temperature[base + k].to_f64();
            }
            if let Some(q) = specific_humidity {
                for k in 0..nlev {
                    pr0[k] = tc.r_moist(q[base + k].to_f64());
                }
            }

            let (ptstar, _) = ctstar_point_with_tc(t_col[nlev - 1], ps_j, presf[nlev - 1], orog_j, tc);

            let (tgt_p, tgt_lnp): (&[f64], &[f64]) = if targets_are_1d {
                (targets, &lnp_1d)
            } else {
                let tp = &targets[j * nout..(j + 1) * nout];
                for (k, &p) in tp.iter().enumerate() {
                    lnp_col[k] = p.ln();
                }
                (tp, &lnp_col)
            };

            brackets.clear();
            for &p in tgt_p {
                brackets.push(ppflev_point(&presh, &presf, p));
            }

            ppgeop_col_with_tc(
                &tables,
                &brackets,
                tgt_p,
                tgt_lnp,
                orog_j,
                ptstar,
                &pr0,
                &lnpr,
                &alph,
                &t_col,
                &mut col_out,
                &mut zt_dep,
                &mut zfldh,
                &mut zfldf,
                &mut zsttf,
                tc,
            );

            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                dst[k] = T::from_f64(col_out[k] * inv_rg);
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        out.par_chunks_mut(VERTICAL_TILE_COLS * nout)
            .enumerate()
            .try_for_each(|(tile_idx, chunk)| run_tile(tile_idx * VERTICAL_TILE_COLS, chunk))?;
    } else {
        run_tile(0, &mut out)?;
    }

    Ok(out)
}

/// Diagnose geopotential `z` [m2 s-2] (or geopotential height `gh = z / RG` [m] when
/// `return_height = true`) on constant pressure levels `levels` `(nout,)` via OpenIFS CY49R1
/// `GPHPRE` + `GPRCP` + `GPGEO` + `CTSTAR` + `PPGEOP` in cache-resident 256-column tiles.
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppgeop<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    return_height: bool,
) -> Result<Vec<T>> {
    ppgeop_tiled_impl(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        levels.len(),
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        true,
        return_height,
        DefaultThermo,
    )
}

/// Diagnose geopotential `z` [m2 s-2] or `gh` [m] on constant pressure levels with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppgeop_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    return_height: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    if constants.is_default() {
        ppgeop_tiled_impl(
            temperature,
            specific_humidity,
            ncol,
            nlev,
            levels.len(),
            ak,
            bk,
            ps,
            orography_geopotential,
            levels,
            true,
            return_height,
            DefaultThermo,
        )
    } else {
        ppgeop_tiled_impl(
            temperature,
            specific_humidity,
            ncol,
            nlev,
            levels.len(),
            ak,
            bk,
            ps,
            orography_geopotential,
            levels,
            true,
            return_height,
            constants.into_custom()?,
        )
    }
}

/// Diagnose geopotential `z` [m2 s-2] (or geopotential height `gh = z / RG` [m] when
/// `return_height = true`) on per-column target pressures `targets` `(ncol, nout)` via OpenIFS
/// CY49R1 `GPHPRE` + `GPRCP` + `GPGEO` + `CTSTAR` + `PPGEOP` in cache-resident 256-column tiles.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppgeop<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: &[f64],
    return_height: bool,
) -> Result<Vec<T>> {
    ppgeop_tiled_impl(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        orography_geopotential,
        targets,
        false,
        return_height,
        DefaultThermo,
    )
}

/// Diagnose geopotential `z` [m2 s-2] or `gh` [m] on per-column target pressures with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppgeop_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: &[f64],
    return_height: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    if constants.is_default() {
        ppgeop_tiled_impl(
            temperature,
            specific_humidity,
            ncol,
            nlev,
            nout,
            ak,
            bk,
            ps,
            orography_geopotential,
            targets,
            false,
            return_height,
            DefaultThermo,
        )
    } else {
        ppgeop_tiled_impl(
            temperature,
            specific_humidity,
            ncol,
            nlev,
            nout,
            ak,
            bk,
            ps,
            orography_geopotential,
            targets,
            false,
            return_height,
            constants.into_custom()?,
        )
    }
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) [Pa] via OpenIFS CY49R1 `CTSTAR` + `PPPMER`
/// in cache-resident 256-column tiles, supporting native `f32`/`f64` and Rayon parallelism.
///
/// - When `bottom_level_pressure` is `Some(p_bot)`, `t_star` is treated as lowest-model-level
///   temperature and extrapolated to surface `(PTSTAR, PT0)` via `ctstar_point`.
/// - When `bottom_level_pressure` is `None`, `t_star` is used directly as `PTSTAR`, and `PT0`
///   uses `t0` if supplied or `PTSTAR + (-RDTDZ1 / RG) * orog` otherwise.
pub fn pppmer_batch<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
) -> Result<Vec<T>> {
    pppmer_batch_impl(
        ps,
        orography_geopotential,
        t_star,
        t0,
        bottom_level_pressure,
        qnh,
        DefaultThermo,
    )
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) [Pa] with custom [`ThermodynamicConstants`].
pub fn pppmer_batch_with_constants<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    if constants.is_default() {
        pppmer_batch_impl(
            ps,
            orography_geopotential,
            t_star,
            t0,
            bottom_level_pressure,
            qnh,
            DefaultThermo,
        )
    } else {
        pppmer_batch_impl(
            ps,
            orography_geopotential,
            t_star,
            t0,
            bottom_level_pressure,
            qnh,
            constants.into_custom()?,
        )
    }
}

fn pppmer_batch_impl<T: FullposFloat, C: ThermoConstSource>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    tc: C,
) -> Result<Vec<T>> {
    let ncol = ps.len();
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(
            "diagnose_msl requires at least one column".to_string(),
        ));
    }
    if orography_geopotential.len() != ncol || t_star.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("orography_geopotential and t_star length {ncol}"),
            format!("({}, {})", orography_geopotential.len(), t_star.len()),
        ));
    }
    if let Some(t0_s) = t0 {
        if t0_s.len() != ncol {
            return Err(FullposError::dim_mismatch(
                format!("t0 length {ncol}"),
                t0_s.len().to_string(),
            ));
        }
    }
    if let Some(pbot_s) = bottom_level_pressure {
        if pbot_s.len() != ncol {
            return Err(FullposError::dim_mismatch(
                format!("bottom_level_pressure length {ncol}"),
                pbot_s.len().to_string(),
            ));
        }
    }

    let zdtdzsg = -RDTDZ1 / tc.g();
    let mut out = vec![T::ZERO; ncol];

    let run_tile = |col_start: usize, out_chunk: &mut [T]| -> Result<()> {
        for (local_j, dst) in out_chunk.iter_mut().enumerate() {
            let j = col_start + local_j;
            let ps_j = ps[j].to_f64();
            let orog_j = orography_geopotential[j].to_f64();
            let ts_in = t_star[j].to_f64();
            if !ps_j.is_finite() || ps_j <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "diagnose_msl: surface pressure must be positive and finite at col {j}, got {ps_j}"
                )));
            }
            if !orog_j.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "diagnose_msl: orography_geopotential must be finite at col {j}, got {orog_j}"
                )));
            }
            if !ts_in.is_finite() || ts_in <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "diagnose_msl: temperature must be positive and finite at col {j}, got {ts_in}"
                )));
            }

            let (eff_tstar, eff_t0) = if let Some(pbot_s) = bottom_level_pressure {
                let pbot = pbot_s[j];
                if !pbot.is_finite() || pbot <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "diagnose_msl: bottom_level_pressure must be positive and finite at col {j}, got {pbot}"
                    )));
                }
                let (ct_ts, ct_t0) = ctstar_point_with_tc(ts_in, ps_j, pbot, orog_j, tc);
                let final_t0 = t0.map_or(ct_t0, |a| a[j].to_f64());
                (ct_ts, final_t0)
            } else {
                let final_t0 = t0.map_or(ts_in + zdtdzsg * orog_j, |a| a[j].to_f64());
                (ts_in, final_t0)
            };

            let msl = pppmer_point_with_tc(ps_j, orog_j, eff_tstar, eff_t0, qnh, tc);
            *dst = T::from_f64(msl);
        }
        Ok(())
    };

    if should_parallelize(ncol) {
        out.par_chunks_mut(VERTICAL_TILE_COLS)
            .enumerate()
            .try_for_each(|(tile_idx, chunk)| run_tile(tile_idx * VERTICAL_TILE_COLS, chunk))?;
    } else {
        run_tile(0, &mut out)?;
    }

    Ok(out)
}

/// Convenience alias for [`pppmer_batch`].
pub fn diagnose_msl<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
) -> Result<Vec<T>> {
    pppmer_batch(
        ps,
        orography_geopotential,
        t_star,
        t0,
        bottom_level_pressure,
        qnh,
    )
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) [Pa] with custom [`ThermodynamicConstants`].
pub fn diagnose_msl_with_constants<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    pppmer_batch_with_constants(
        ps,
        orography_geopotential,
        t_star,
        t0,
        bottom_level_pressure,
        qnh,
        constants,
    )
}

#[cfg(test)]
mod tier1_parity_tests {
    use super::*;
    use crate::hydrostatic::{
        compute_pp_pressures_col, gphpre_col, gphpre_pressures_col_with_prefix,
    };

    fn era5_like_l137_ab(zero_top: bool) -> (Vec<f64>, Vec<f64>) {
        let nlev = 137;
        let n_pure_half = 26; // bk[0..=25] == 0.0 -> n_pure_p == 25 pure-pressure layers
        let mut ak = vec![0.0_f64; nlev + 1];
        let mut bk = vec![0.0_f64; nlev + 1];
        for k in 0..=nlev {
            if k < n_pure_half {
                let frac = (k as f64) / ((n_pure_half - 1) as f64);
                ak[k] = if zero_top && k == 0 {
                    0.0
                } else {
                    1.0 + 7500.0 * frac * frac
                };
                bk[k] = 0.0;
            } else {
                let frac = ((k - (n_pure_half - 1)) as f64) / ((nlev - (n_pure_half - 1)) as f64);
                let b = frac.powi(3);
                ak[k] = 7501.0 * (1.0 - frac) + 15000.0 * frac * (1.0 - b);
                bk[k] = b;
            }
        }
        ak[nlev] = 0.0;
        bk[nlev] = 1.0;
        (ak, bk)
    }

    #[test]
    fn test_hybrid_top_prefix_and_ppinit_dedup_l137_parity() {
        let nlev = 137;
        let ps = 98765.4321_f64;

        for &zero_top in &[true, false] {
            let (ak, bk) = era5_like_l137_ab(zero_top);
            let mut vdelb = vec![0.0_f64; nlev];
            let mut vc = vec![0.0_f64; nlev];
            for k in 0..nlev {
                vdelb[k] = bk[k + 1] - bk[k];
                vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
            }
            let has_zero_top = ak[0] + bk[0] * ps <= TOPPRES;
            assert_eq!(has_zero_top, zero_top);

            let prefix =
                HybridTopPrefix::build_gphpre(&ak, &bk, &vdelb, &vc, has_zero_top, true).unwrap();
            assert_eq!(prefix.n_pure_p, 25);

            // Reference gphpre_col vs gphpre_col_with_prefix (0.0 bit-exact!)
            let (mut ph0, mut pf0, mut dp0, mut rdp0, mut lp0, mut al0, mut rt0) = (
                vec![0.0; nlev + 1],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
            );
            let (mut ph1, mut pf1, mut dp1, mut rdp1, mut lp1, mut al1, mut rt1) = (
                vec![0.0; nlev + 1],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
            );
            gphpre_col(
                &ak,
                &bk,
                &vdelb,
                &vc,
                ps,
                has_zero_top,
                true,
                &mut ph0,
                &mut pf0,
                &mut dp0,
                &mut rdp0,
                &mut lp0,
                &mut al0,
                &mut rt0,
            )
            .unwrap();
            gphpre_col_with_prefix(
                &ak,
                &bk,
                &vdelb,
                &vc,
                ps,
                has_zero_top,
                true,
                &prefix,
                &mut ph1,
                &mut pf1,
                &mut dp1,
                &mut rdp1,
                &mut lp1,
                &mut al1,
                &mut rt1,
            )
            .unwrap();
            assert_eq!(ph0, ph1);
            assert_eq!(pf0, pf1);
            assert_eq!(dp0, dp1);
            assert_eq!(rdp0, rdp1);
            assert_eq!(lp0, lp1);
            assert_eq!(al0, al1);
            assert_eq!(rt0, rt1);

            // gphpre_pressures_col_with_prefix (APACHE fast path): 0.0 bit-exact!
            let mut ph2 = vec![0.0; nlev + 1];
            let mut pf2 = vec![0.0; nlev];
            gphpre_pressures_col_with_prefix(
                &ak,
                &bk,
                ps,
                has_zero_top,
                &prefix,
                &mut ph2,
                &mut pf2,
            )
            .unwrap();
            assert_eq!(ph0, ph2);
            assert_eq!(pf0, pf2);

            // PpColTables parity: fill_from_pressures vs fill_from_gphpre_full / _with_prefix / fill_full_with_prefix
            let mut t_ref = PpColTables::new(nlev);
            t_ref.fill_from_pressures(&ph0, &pf0);

            let mut t_gp = PpColTables::new(nlev);
            t_gp.fill_from_gphpre_full(&ph0, &pf0, &lp0, true);
            let mut t_gpp = PpColTables::new(nlev);
            t_gpp.fill_from_gphpre_with_prefix(&ph0, &pf0, &lp0, &prefix, true);
            let mut t_full = PpColTables::new(nlev);
            t_full.fill_full_with_prefix(&ph0, &pf0, &prefix, true);

            // fill_full_with_prefix is 0.0 bit-exact!
            assert_eq!(t_ref.ln_presh, t_full.ln_presh);
            assert_eq!(t_ref.ln_presf, t_full.ln_presf);
            assert_eq!(t_ref.inv_dp_f, t_full.inv_dp_f);
            assert_eq!(t_ref.inv_dlnp_f, t_full.inv_dlnp_f);
            assert_eq!(t_ref.inv_dp_h, t_full.inv_dp_h);
            assert_eq!(t_ref.inv_dlnp_h, t_full.inv_dlnp_h);

            // fill_from_gphpre_full and fill_from_gphpre_with_prefix <= 1e-14 on L137!
            let max_ln_gp = t_ref
                .ln_presh
                .iter()
                .zip(t_gp.ln_presh.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_ln_gpp = t_ref
                .ln_presh
                .iter()
                .zip(t_gpp.ln_presh.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_ln_gp <= 1e-14,
                "fill_from_gphpre_full ln_presh max diff {max_ln_gp:.3e} > 1e-14"
            );
            assert!(
                max_ln_gpp <= 1e-14,
                "fill_from_gphpre_with_prefix ln_presh max diff {max_ln_gpp:.3e} > 1e-14"
            );
            assert_eq!(t_ref.ln_presf, t_gpp.ln_presf);
            assert_eq!(t_ref.inv_dp_f, t_gpp.inv_dp_f);
            assert_eq!(t_ref.inv_dlnp_f, t_gpp.inv_dlnp_f);

            // PP_PRESSURE_FLOOR specialized channel fillers: 0.0 bit-exact!
            let prefix_pp = HybridTopPrefix::build_pp(&ak, &bk);
            let mut ph_pp0 = vec![0.0; nlev + 1];
            let mut pf_pp0 = vec![0.0; nlev];
            let mut ph_pp1 = vec![0.0; nlev + 1];
            let mut pf_pp1 = vec![0.0; nlev];
            compute_pp_pressures_col(&ak, &bk, ps, &mut ph_pp0, &mut pf_pp0);
            compute_pp_pressures_col_with_prefix(
                &ak,
                &bk,
                ps,
                &prefix_pp,
                &mut ph_pp1,
                &mut pf_pp1,
            );
            assert_eq!(ph_pp0, ph_pp1);
            assert_eq!(pf_pp0, pf_pp1);

            let mut tp_ref = PpColTables::new(nlev);
            tp_ref.fill_from_pressures(&ph_pp0, &pf_pp0);
            let mut tp_lin = PpColTables::new(nlev);
            tp_lin.fill_linear_p_with_prefix(&ph_pp1, &pf_pp1, &prefix_pp);
            let mut tp_ln = PpColTables::new(nlev);
            tp_ln.fill_ln_p_full_with_prefix(&ph_pp1, &pf_pp1, &prefix_pp);
            let mut tp_ppt = PpColTables::new(nlev);
            tp_ppt.fill_for_ppt_with_prefix(&ph_pp1, &pf_pp1, &prefix_pp);

            assert_eq!(tp_ref.inv_dp_f, tp_lin.inv_dp_f);
            assert_eq!(tp_ref.ln_presf, tp_ln.ln_presf);
            assert_eq!(tp_ref.inv_dlnp_f, tp_ln.inv_dlnp_f);
            assert_eq!(tp_ref.ln_presh, tp_ppt.ln_presh);
            assert_eq!(tp_ref.ln_presf, tp_ppt.ln_presf);
            assert_eq!(tp_ref.inv_dp_f, tp_ppt.inv_dp_f);
        }
    }

    #[test]
    fn test_phase6_pp2dint_tiled_linear_and_logp_parity() {
        let ak = [0.0, 5_000.0, 20_000.0, 35_000.0, 20_000.0, 0.0];
        let bk = [0.0, 0.0, 0.0, 0.15, 0.6, 1.0];
        let nlev = 5;
        let ncol = 300; // > VERTICAL_TILE_COLS (256) to exercise tiled Rayon execution
        let ps: Vec<f64> = (0..ncol).map(|j| 95_000.0 + 25.0 * (j as f64)).collect();

        // Target levels span: above top full level (upward linear extrapolation), interior, and below surface (clamp)
        let levels = [500.0, 2_500.0, 15_000.0, 55_000.0, 108_000.0];
        let nout = levels.len();

        let mut all_presh = vec![0.0_f64; ncol * (nlev + 1)];
        let mut all_presf = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            compute_pp_pressures_col(
                &ak,
                &bk,
                ps[j],
                &mut all_presh[j * (nlev + 1)..(j + 1) * (nlev + 1)],
                &mut all_presf[j * nlev..(j + 1) * nlev],
            );
        }
        let state = ppinit(&all_presh, &all_presf, ncol, nlev).unwrap();
        // Exact linear-in-P field and exact linear-in-ln(P) field
        let mut vals_lin_p = vec![0.0_f64; ncol * nlev];
        let mut vals_ln_p = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            let slope = 1.0e-4 * (1.0 + 0.002 * (j as f64));
            let offset = 10.0 + 0.01 * (j as f64);
            for k in 0..nlev {
                let p = state.presf[j * nlev + k];
                vals_lin_p[j * nlev + k] = offset + slope * p;
                vals_ln_p[j * nlev + k] = offset + 2.5 * p.ln();
            }
        }

        // 1. Parity with legacy `pp2dint` (log_pressure = false)
        let mut targets_2d = vec![0.0_f64; ncol * nout];
        for j in 0..ncol {
            targets_2d[j * nout..(j + 1) * nout].copy_from_slice(&levels);
        }
        let brackets = ppflev(&state, &targets_2d, nout).unwrap();
        let legacy = pp2dint(&state, &brackets, &vals_lin_p, &targets_2d).unwrap();
        let tiled_1d =
            pressure_pp2dint(&vals_lin_p, ncol, nlev, &ak, &bk, &ps, &levels, false).unwrap();
        let tiled_2d = column_pressure_pp2dint(
            &vals_lin_p,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            &targets_2d,
            false,
        )
        .unwrap();
        assert_eq!(tiled_1d, tiled_2d, "1D vs broadcast 2D pp2dint mismatch");
        for i in 0..legacy.len() {
            assert!(
                (tiled_1d[i] - legacy[i]).abs() <= 1e-13 * legacy[i].abs().max(1.0),
                "tiled vs legacy pp2dint diff at {i}: {} vs {}",
                tiled_1d[i],
                legacy[i]
            );
        }

        // Verify upward linear extrapolation at levels[0] = 500 Pa (above top full level = 2500 Pa):
        // PP2DINT extrapolates linearly to exact `offset + slope * 500.0`, unlike PPQ which clamps to top!
        let ppq_out = pressure_ppq(&vals_lin_p, ncol, nlev, &ak, &bk, &ps, &levels).unwrap();
        for j in 0..ncol {
            let slope = 1.0e-4 * (1.0 + 0.002 * (j as f64));
            let offset = 10.0 + 0.01 * (j as f64);
            let expected_top = offset + slope * levels[0];
            assert!(
                (tiled_1d[j * nout] - expected_top).abs() <= 1e-12,
                "upward extrapolation failed at col {j}"
            );
            assert!(
                (tiled_1d[j * nout] - ppq_out[j * nout]).abs() > 0.1,
                "pp2dint must extrapolate above top rather than clamp like ppq"
            );
            // Below-surface clamp at levels[4] = 108_000 Pa
            assert_eq!(
                tiled_1d[j * nout + 4],
                vals_lin_p[j * nlev + (nlev - 1)],
                "below-surface clamp failed at col {j}"
            );
        }

        // 2. Exact linear-in-ln(P) reconstruction (including upward extrapolation!) for log_pressure = true
        let log_1d =
            pressure_pp2dint(&vals_ln_p, ncol, nlev, &ak, &bk, &ps, &levels, true).unwrap();
        let log_2d = column_pressure_pp2dint(
            &vals_ln_p,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            &targets_2d,
            true,
        )
        .unwrap();
        for j in 0..ncol {
            let offset = 10.0 + 0.01 * (j as f64);
            for (l, &p_t) in levels.iter().enumerate() {
                let idx = j * nout + l;
                assert!(
                    (log_1d[idx] - log_2d[idx]).abs() <= 1e-13 * log_1d[idx].abs().max(1.0),
                    "log_pressure 1D vs 2D diff at ({j}, {l})"
                );
                if l < 4 {
                    let expected = offset + 2.5 * p_t.ln();
                    assert!(
                        (log_1d[idx] - expected).abs() <= 1e-12,
                        "log_pressure exact linear-in-lnP failed at ({j}, {l}): got={}, exp={}",
                        log_1d[idx],
                        expected
                    );
                } else {
                    assert_eq!(log_1d[idx], vals_ln_p[j * nlev + (nlev - 1)]);
                }
            }
        }

        // 3. Native f32 path check
        let vals_f32: Vec<f32> = vals_lin_p.iter().map(|&x| x as f32).collect();
        let tiled_f32 =
            pressure_pp2dint(&vals_f32, ncol, nlev, &ak, &bk, &ps, &levels, false).unwrap();
        for i in 0..tiled_f32.len() {
            assert!((tiled_f32[i] as f64 - tiled_1d[i]).abs() <= 1e-4);
        }
    }
}
